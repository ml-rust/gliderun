//! Multi-turn run lifecycle: routing, instant fast path, planning stream, execution, and recovery.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Instant;

use axp_cu::reactive::{
    ExecutionTier, OcrEngine, PolicyState, RegionKind, SceneConfig, SceneInput, TieredOutcome,
    TrajectoryRecord, analyze_scene, candidates_from_a11y,
};
use axp_cu::{
    A11yFilter, A11yReader, CompactA11ySnapshot, InputInjector, PatchVerifyConfig, RawFrame,
    ScreenCapture, TakeoverConfig, UserTakeoverMonitor, WindowInfo, compact_a11y_snapshot,
    verify_patch,
};
use base64::Engine;

use crate::action::Action;
use crate::error::{GlideError, GlideResult};
use crate::execution::{ActionOutcome, Preconditions, ProposalOrigin, format_focused_node_id};
use crate::memory::candidate_to_actions_for_display;
use crate::perception::{
    CoordTransform, SurfaceKind, compute_structural_hash, resolve_target_info_with_ocr_and_focused,
    translate_action_from_multi_surface,
};
use crate::provider::{PlanContext, ProviderSpec};
use crate::router::{RouteTier, classify_intent};
use crate::safety::{SafetyBlockKind, SafetyContext, evaluate_action};
use crate::state::{
    JournalEntry, RecoveryLevel, RunPhase, RunState, StepOutcomeKind, format_action_dsl,
    format_action_human,
};
use crate::supervisor::{RecoveryEngine, SupervisorOutcome, SupervisorStepInput};
use crate::system1::{System1TurnContext, extract_prompt_type_payload};
use crate::trace::{TraceEvent, now_timestamp_ms};
use gliderun_types::ObservationIdentity;

use super::GlideRunner;
use super::config::*;
use super::observe::*;
use super::ocr::{default_ocr_engine_from_env, run_cached_ocr};

impl GlideRunner {
    /// Runs a prompt with an explicit [`crate::session::InputSource`], streaming [`RunEvent`]s.
    pub async fn run_with_events_and_source<F>(
        &self,
        prompt: &str,
        input_source: crate::session::InputSource,
        mut on_event: F,
    ) -> GlideResult<RunOutcome>
    where
        F: FnMut(&RunEvent),
    {
        let trimmed = prompt.trim();
        let mut partial_steps: Vec<String> = Vec::new();
        let run_id = self.run_id_override.unwrap_or_else(now_timestamp_ms);
        let mut trace_guard = RunTraceGuard::new(run_id, self.trace_bus.clone());
        let turns_started = trace_guard.turns_started();
        let mut terminal_cancel_reason: Option<String> = None;
        let result = self
            .run_with_events_and_source_inner(
                trimmed,
                input_source,
                run_id,
                &turns_started,
                &mut terminal_cancel_reason,
                |ev| {
                    if let RunEvent::StepCompleted(step) = ev {
                        partial_steps.push(step.action.describe());
                    }
                    on_event(ev);
                },
            )
            .await;
        match &result {
            Ok(outcome) if outcome.done_summary.as_deref() == Some("Cancelled by user") => {
                trace_guard.finish(
                    crate::session::TurnOutcome::Cancelled,
                    outcome.turns,
                    Some(
                        terminal_cancel_reason
                            .clone()
                            .unwrap_or_else(|| "user_stop".to_string()),
                    ),
                );
                if !trimmed.is_empty() {
                    self.record_session_turn(
                        trimmed,
                        None,
                        partial_steps,
                        input_source,
                        crate::session::TurnOutcome::Cancelled,
                    )
                    .await;
                }
            }
            Ok(outcome) => {
                trace_guard.finish(
                    crate::session::TurnOutcome::Completed,
                    outcome.turns,
                    Some("completed".to_string()),
                );
            }
            Err(GlideError::Cancelled) => {
                trace_guard.finish(
                    crate::session::TurnOutcome::Cancelled,
                    0,
                    Some(
                        terminal_cancel_reason
                            .clone()
                            .unwrap_or_else(|| "user_stop".to_string()),
                    ),
                );
                if !trimmed.is_empty() {
                    self.record_session_turn(
                        trimmed,
                        None,
                        partial_steps,
                        input_source,
                        crate::session::TurnOutcome::Cancelled,
                    )
                    .await;
                }
            }
            Err(err) => {
                trace_guard.finish(
                    crate::session::TurnOutcome::Failed,
                    0,
                    Some(err.to_string()),
                );
                if !trimmed.is_empty() {
                    self.record_session_turn(
                        trimmed,
                        Some(err.to_string()),
                        partial_steps,
                        input_source,
                        crate::session::TurnOutcome::Failed,
                    )
                    .await;
                }
            }
        }
        result
    }

    pub(super) async fn await_ask_user<F>(
        &self,
        handler: &dyn AskUserHandler,
        req: &AskUserRequest,
        turn: usize,
        monitor: Option<&UserTakeoverMonitor>,
        terminal_cancel_reason: &mut Option<String>,
        on_event: &mut F,
    ) -> GlideResult<AskUserReply>
    where
        F: FnMut(&RunEvent),
    {
        on_event(&RunEvent::AwaitingUser(req.clone()));
        if let Some(m) = monitor {
            m.set_suspended(true);
        }
        let reply = if let Some(timeout_ms) = self.config.ask_user_timeout_ms {
            let timeout = tokio::time::sleep(std::time::Duration::from_millis(timeout_ms));
            tokio::pin!(timeout);
            tokio::select! {
                res = handler.ask_user(req) => res,
                _ = self.cancel_signal.cancelled() => Err(GlideError::Cancelled),
                _ = &mut timeout => {
                    handler.on_timeout(&req.id);
                    self.emit_trace(TraceEvent::UserDecision {
                        timestamp_ms: now_timestamp_ms(),
                        turn,
                        kind: "ask_user".to_string(),
                        decision: "timeout".to_string(),
                        detail: None,
                    });
                    on_event(&RunEvent::Interrupted {
                        reason: "ask_user_timeout".to_string(),
                    });
                    *terminal_cancel_reason = Some("ask_user_timeout".to_string());
                    Err(GlideError::Cancelled)
                }
            }
        } else {
            tokio::select! {
                res = handler.ask_user(req) => res,
                _ = self.cancel_signal.cancelled() => Err(GlideError::Cancelled),
            }
        };
        if let Some(m) = monitor {
            m.set_suspended(false);
            m.clear_expected_cursor();
        }
        reply
    }

    async fn run_with_events_and_source_inner<F>(
        &self,
        trimmed: &str,
        input_source: crate::session::InputSource,
        run_id: u64,
        turns_started: &AtomicUsize,
        terminal_cancel_reason: &mut Option<String>,
        mut on_event: F,
    ) -> GlideResult<RunOutcome>
    where
        F: FnMut(&RunEvent),
    {
        if trimmed.is_empty() {
            return Err(GlideError::InvalidInput("prompt cannot be empty".into()));
        }

        self.emit_trace(TraceEvent::RunStarted {
            run_id,
            prompt: trimmed.to_string(),
            input_source,
            mode: self.mode,
            provider: self.provider.provider.clone(),
            timestamp_ms: now_timestamp_ms(),
        });

        if self.cancel_signal.is_cancelled() {
            return Err(GlideError::Cancelled);
        }

        let _hub_active_guard = self.screen_hub.as_ref().map(|h| h.acquire_active_guard());

        let initial_scope = self.resolve_current_scope();
        // Tier-0 deterministic intent classification (<1ms, zero LLM).
        let route = classify_intent(trimmed);
        if let Some(instant_outcome) = self
            .try_run_instant_fast_path(
                trimmed,
                input_source,
                &initial_scope,
                &route,
                turns_started,
                &mut on_event,
            )
            .await?
        {
            return Ok(instant_outcome);
        }

        let ocr_engine = self.init_ocr_engine().await;
        let providers_cfg_once = crate::config::load_providers_config(None).ok().flatten();
        let (planner, model, tier_tag) =
            self.resolve_run_planner(&route, providers_cfg_once.as_ref())?;
        let source = format!("{tier_tag} ({}:{model})", planner.id());
        let max_turns = self.config.max_turns.max(1);

        let mut steps = Vec::new();
        let mut history = Vec::new();
        let mut done_summary = None;
        let mut turns_completed = 0;
        let mut expected_cursor: Option<(i32, i32)> = None;
        let takeover = AtomicBool::new(false);
        let mut last_frame_hash: Option<u64> = None;
        let mut last_acted_surface_id: Option<String> = None;
        let mut cached_a11y_window_id: Option<String> = None;
        let mut prev_a11y_snapshot: Option<(String, u64, CompactA11ySnapshot)> = None;
        let mut last_mutation_at: Option<Instant> = None;
        let approve_all = AtomicBool::new(false);
        let mut monitor = self.maybe_init_takeover_monitor(&initial_scope);
        let mut last_turn_scope: Option<ExecutionScope> = Some(initial_scope);
        let mut repeat_obs_hash: u64 = 1;
        let mut recent_copy_window: Option<String> = None;
        let mut last_targeted_editable_node_id: Option<String> = None;
        let mut run_state = self
            .initial_run_state
            .clone()
            .unwrap_or_else(|| RunState::new(trimmed));
        if run_state.goal.trim().is_empty() {
            run_state.goal = trimmed.to_string();
        }
        let mut supervisor = RecoveryEngine::new();
        let mut last_structural_hash: Option<u64> = None;
        let mut prev_turn_a11y_clean = false;
        let mut prev_window_info: Option<WindowInfo> = None;
        let mut prev_scene_frame: Option<(String, Arc<RawFrame>)> = None;
        let mut step_counter: usize = 0;
        let mut actions_since_ask: Option<usize> = None;
        let mut anti_ping_pong_used = false;
        let mut consecutive_stale_aborts = 0u32;
        let mut guide_replans: usize = 0;
        const MAX_GUIDE_REPLANS: usize = 2;
        let prompt_lower = trimmed.to_ascii_lowercase();

        for turn in 1..=max_turns {
            if self.cancel_signal.is_cancelled() {
                let _ = self.backend.release_all_inputs().await;
                return Err(GlideError::Cancelled);
            }

            let turn_scope = self.resolve_current_scope();
            if last_turn_scope.as_ref() != Some(&turn_scope) {
                last_frame_hash = None;
                last_acted_surface_id = None;
                cached_a11y_window_id = None;
                prev_a11y_snapshot = None;
                prev_scene_frame = None;
                last_targeted_editable_node_id = None;
                last_structural_hash = None;
                prev_turn_a11y_clean = false;
                let allow_focus_fallback = Self::background_scope_for(&turn_scope)
                    .map(|(_, _, _, allow)| allow)
                    .unwrap_or(false);
                let want_monitor = self.backend.is_native_os()
                    && !(Self::is_background_window_for(&turn_scope) && !allow_focus_fallback);
                if want_monitor != monitor.is_some() {
                    monitor = if want_monitor {
                        UserTakeoverMonitor::start(
                            Arc::clone(&self.backend),
                            TakeoverConfig::default(),
                        )
                        .ok()
                    } else {
                        None
                    };
                }
                last_turn_scope = Some(turn_scope.clone());
            }

            let mut turn_executed_count = 0usize;
            let mut turn_all_actions_clean = true;
            run_state.begin_turn(turn);
            run_state.phase = RunPhase::Planning;
            if turn == 1
                && !Self::is_background_window_for(&turn_scope)
                && !matches!(self.mode, ExecutionMode::DryRun | ExecutionMode::Guide)
            {
                let _ = self.ensure_non_gliderun_focus(&prompt_lower).await;
                last_mutation_at = Some(Instant::now());
            }
            let pinned_win = if Self::is_background_window_for(&turn_scope) {
                verify_pinned_window(&self.backend, &turn_scope).await?
            } else {
                None
            };
            let observe_started_at = Instant::now();
            let (
                mut observation,
                a11y_count,
                raw_a11y,
                compact_a11y,
                raw_frame,
                fallback_frame,
                focused_node,
                focused_probe_ok,
                a11y_tree_ok,
                mut active_win,
                resolved_monitor_id,
                observed_watch,
                composite_layout,
                multi_surface_layout,
                single_monitor,
            ) = tokio::select! {
                biased;
                _ = self.cancel_signal.cancelled() => {
                    let _ = self.backend.release_all_inputs().await;
                    return Err(GlideError::Cancelled);
                }
                res = self.observe(
                    turn,
                    &history,
                    last_frame_hash,
                    last_mutation_at,
                    pinned_win,
                    last_acted_surface_id.as_deref(),
                    &turn_scope,
                ) => res,
            };
            if matches!(turn_scope, ExecutionScope::Windows { .. })
                && let Some(first) = multi_surface_layout
                    .as_ref()
                    .and_then(|l| l.entries.first())
                && matches!(first.kind, SurfaceKind::Window { .. })
            {
                cached_a11y_window_id = Some(first.os_id.clone());
            }
            let is_multi_surface = composite_layout.is_some() || multi_surface_layout.is_some();
            let is_all_monitors = is_multi_surface;

            let turn_display = raw_frame.as_ref().and_then(|r| r.display);
            let display_for_a11y = turn_display
                .as_ref()
                .filter(|d| d.input_space == axp_cu::InputCoordSpace::LogicalPoints);
            let mut candidates = compact_a11y
                .as_ref()
                .map(|snap| candidates_from_a11y(snap, display_for_a11y))
                .unwrap_or_default();
            if let Some(layout) = composite_layout.as_ref() {
                for cand in &mut candidates {
                    if let Some(b) = cand.bbox {
                        let mapped = layout.desktop_a11y_rect_to_composite_rects(
                            b.x.round() as i32,
                            b.y.round() as i32,
                            b.width.round() as i32,
                            b.height.round() as i32,
                        );
                        if let Some(r) = mapped.first() {
                            cand.bbox = Some(axp_cu::reactive::BoundingBox {
                                x: r.x as f32,
                                y: r.y as f32,
                                width: r.width as f32,
                                height: r.height as f32,
                            });
                        } else {
                            cand.bbox = None;
                        }
                    }
                }
            }

            let mut cursor_st = None;
            if raw_frame.is_some() || !candidates.is_empty() || self.config.cdp.enabled {
                let (active_win_res, cursor_res) =
                    tokio::join!(self.backend.active_window(), self.backend.cursor_state());
                if active_win.is_none() {
                    active_win = active_win_res.ok().flatten();
                }
                cursor_st = cursor_res.ok().flatten();
            }

            // Run CDP extraction BEFORE masking, OCR, and JPEG encoding so password rects are included.
            let mut cdp_secure_rects: Vec<axp_cu::Rect> = Vec::new();
            let mut cdp_inspected = false;
            if !is_all_monitors
                && self.config.cdp.enabled
                && let Some(win) = active_win.as_ref()
                && let Some(cdp) = crate::cdp::try_extract_cdp_candidates(
                    &self.config.cdp,
                    win,
                    raw_a11y.as_ref(),
                    turn_display.as_ref(),
                )
                .await
            {
                cdp_inspected = true;
                let summary = cdp.sanitized_summary().to_string();
                cdp_secure_rects = cdp.secure_rects;
                candidates.extend(cdp.candidates);
                if !summary.is_empty() {
                    match observation.a11y_json.as_mut() {
                        Some(existing) if !existing.is_empty() => {
                            existing.push('\n');
                            existing.push_str(&summary);
                        }
                        _ => {
                            observation.a11y_json = Some(summary);
                        }
                    }
                }
            }

            // Snapshot previous turn's structural hash BEFORE the progressive pre-pass overwrites it.
            let prev_structural_hash = last_structural_hash;

            // Progressive Local System-1 Fast Pre-Pass: evaluate local A11y+CDP candidates
            // BEFORE heavy visual encoding (secure masking, JPEG, Base64, OCR, full analyze_scene).
            let is_guide = self.mode == ExecutionMode::Guide;
            let mut progressive_prepass_attempted = false;
            let mut prepass_candidates_len = 0usize;
            let mut prepass_hit = false;
            let mut prepass_frame_hash: Option<u64> = None;
            let mut prepass_frame_dims: Option<(u32, u32)> = None;
            let mut system1_actions = None;
            if self.config.progressive_perception
                && !is_guide
                && self.config.system1_provider.is_none()
                && run_state.active_directive.is_none()
                && !candidates.is_empty()
                && let Some(controller) = &self.tiered
            {
                if active_win.is_none() {
                    active_win = self.backend.active_window().await.ok().flatten();
                }
                if let Some(win) = &active_win {
                    if prev_window_info
                        .as_ref()
                        .is_some_and(|prev| window_identity_changed(prev, win))
                    {
                        run_state.on_window_changed();
                        prev_a11y_snapshot = None;
                    }
                    prev_window_info = Some(win.clone());
                }

                let turn_struct_hash =
                    compute_structural_hash(raw_frame.as_deref(), active_win.as_ref(), a11y_count)
                        .or(last_structural_hash);
                last_structural_hash = turn_struct_hash;

                let mut foreground_modal_bounds = None;
                let mut modal_text_context = String::new();
                let scene_input = SceneInput {
                    frame: None,
                    active_window: active_win.as_ref(),
                    cursor: cursor_st.as_ref(),
                    dirty_rects: &[],
                };
                let scene =
                    analyze_scene(&scene_input, candidates.clone(), &SceneConfig::default());
                let compact_scene = scene.to_compact_lines(8);
                if !compact_scene.is_empty() {
                    observation.scene_lines = Some(compact_scene);
                }
                observation.modal_detected = scene.modal_detected;
                if let Some(modal_region) = scene
                    .regions
                    .iter()
                    .find(|r| r.kind == RegionKind::ForegroundModal)
                {
                    foreground_modal_bounds = Some(modal_region.bounds);
                    let mut modal_labels = Vec::new();
                    for cid in &modal_region.candidate_ids {
                        if let Some(label) = scene
                            .candidates
                            .iter()
                            .find(|c| &c.id == cid)
                            .and_then(|c| c.label.as_deref())
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                        {
                            modal_labels.push(label.to_string());
                        }
                    }
                    modal_text_context = modal_labels.join(" ");
                }
                let prepass_candidates = scene.candidates;
                prepass_frame_dims = raw_frame.as_ref().map(|raw| {
                    CoordTransform::new(raw.display, (raw.width, raw.height)).model_screen_dims()
                });
                let raw_frame_hash = raw_frame.as_ref().map(|r| fnv1a_hash(&r.bytes));
                let prompt_type_payload = extract_prompt_type_payload(trimmed);
                let dead_end_keys: std::collections::HashSet<String> = run_state
                    .dead_ends
                    .iter()
                    .filter(|d| d.structural_hash == turn_struct_hash)
                    .map(|d| d.action_key.clone())
                    .collect();
                {
                    let mut ctx_guard = self.system1_ctx.write().unwrap_or_else(|e| e.into_inner());
                    *ctx_guard = System1TurnContext {
                        structural_hash: turn_struct_hash,
                        dead_end_keys,
                        foreground_modal_bounds,
                        modal_text_context,
                        prompt_type_payload: prompt_type_payload.clone(),
                        display: turn_display,
                    };
                }

                progressive_prepass_attempted = true;
                prepass_candidates_len = candidates.len();

                let mut policy_state = PolicyState::new(trimmed);
                if let Some(raw) = raw_frame.as_deref() {
                    policy_state = policy_state.with_frame(raw);
                }
                if let Some(snap) = compact_a11y.as_ref() {
                    policy_state = policy_state.with_a11y(snap);
                }
                if let Some(win) = active_win.as_ref() {
                    policy_state = policy_state.with_active_window(win);
                }
                if let Ok(outcome) = controller.step(&policy_state, &prepass_candidates).await {
                    match outcome {
                        TieredOutcome::Act {
                            tier,
                            candidate,
                            decision,
                            ..
                        } => {
                            let mapped = candidate_to_actions_for_display(
                                &candidate,
                                turn_display.as_ref(),
                                prompt_type_payload.as_deref(),
                            );
                            if !mapped.is_empty() {
                                let mut drifted = false;
                                if !is_all_monitors
                                    && (self.backend.is_native_os() || self.screen_hub.is_some())
                                    && self.mode != ExecutionMode::DryRun
                                    && let Some(obs_frame) = raw_frame.as_ref()
                                {
                                    let check_frame: Option<Arc<RawFrame>> = match self
                                        .screen_hub
                                        .as_ref()
                                        .and_then(|hub| {
                                            hub.latest_since(observe_started_at).filter(|st| {
                                                st.last_verified_at > observe_started_at
                                            })
                                        })
                                        .and_then(|st| st.frame)
                                        .map(|f| Arc::clone(&f.frame))
                                    {
                                        Some(f) => Some(f),
                                        None => match &turn_scope {
                                            ExecutionScope::BackgroundWindow {
                                                window_id: wid,
                                                ..
                                            } => self
                                                .backend
                                                .capture_window_raw(wid)
                                                .await
                                                .ok()
                                                .flatten()
                                                .map(Arc::new),
                                            _ => match resolved_monitor_id.as_deref() {
                                                Some(id) => self
                                                    .backend
                                                    .capture_monitor_raw(id)
                                                    .await
                                                    .ok()
                                                    .flatten()
                                                    .map(Arc::new),
                                                None => self
                                                    .backend
                                                    .capture_raw()
                                                    .await
                                                    .ok()
                                                    .flatten()
                                                    .map(Arc::new),
                                            },
                                        },
                                    };
                                    if let Some(check) = check_frame.as_ref() {
                                        let tf = CoordTransform::new(
                                            obs_frame.display,
                                            (obs_frame.width, obs_frame.height),
                                        );
                                        let max_x = obs_frame.width.saturating_sub(1);
                                        let max_y = obs_frame.height.saturating_sub(1);
                                        let (px, py) = match mapped.first() {
                                            Some(
                                                Action::Click { x, y, .. }
                                                | Action::Scroll { x, y, .. },
                                            ) => tf.input_to_frame_px(*x, *y).unwrap_or((
                                                obs_frame.width / 2,
                                                obs_frame.height / 2,
                                            )),
                                            Some(Action::Drag { from_x, from_y, .. }) => {
                                                tf.input_to_frame_px(*from_x, *from_y).unwrap_or((
                                                    obs_frame.width / 2,
                                                    obs_frame.height / 2,
                                                ))
                                            }
                                            _ => candidate
                                                .bbox
                                                .map(|b| {
                                                    let cx = (b.x + b.width * 0.5).round().max(0.0)
                                                        as u32;
                                                    let cy = (b.y + b.height * 0.5).round().max(0.0)
                                                        as u32;
                                                    (cx.min(max_x), cy.min(max_y))
                                                })
                                                .unwrap_or((
                                                    obs_frame.width / 2,
                                                    obs_frame.height / 2,
                                                )),
                                        };
                                        if let Ok(res) = verify_patch(
                                            obs_frame,
                                            check,
                                            px.min(max_x),
                                            py.min(max_y),
                                            PatchVerifyConfig::default(),
                                        ) && !res.unchanged
                                        {
                                            drifted = true;
                                            let target_label = candidate
                                                .label
                                                .clone()
                                                .unwrap_or_else(|| candidate.id.clone());
                                            let reason = format!(
                                                "screen drifted before act (changed_ratio={:.3}, max_delta={})",
                                                res.changed_ratio, res.max_delta
                                            );
                                            self.emit_trace(TraceEvent::DriftDetected {
                                                turn,
                                                target_label,
                                                reason,
                                                timestamp_ms: now_timestamp_ms(),
                                            });
                                            if let Some(logger) = &self.trajectory_logger {
                                                let _ = logger.append(&TrajectoryRecord {
                                                    step: turn as u64,
                                                    goal: trimmed.to_string(),
                                                    frame_hash: raw_frame_hash,
                                                    frame_dims: prepass_frame_dims,
                                                    candidates: prepass_candidates.clone(),
                                                    chosen_id: Some(candidate.id.clone()),
                                                    tier,
                                                    escalated: true,
                                                    changed: Some(true),
                                                    changed_ratio: Some(res.changed_ratio),
                                                    latency_ms: decision.latency_ms,
                                                });
                                            }
                                        }
                                    }
                                }
                                if !drifted {
                                    candidates = prepass_candidates;
                                    prepass_frame_hash = raw_frame_hash;
                                    last_frame_hash = raw_frame_hash;
                                    prepass_hit = true;
                                    system1_actions = Some((
                                        mapped,
                                        format!("system1-policy ({tier:?})"),
                                        tier,
                                        Some(candidate.id),
                                        decision.latency_ms,
                                    ));
                                }
                            }
                        }
                        TieredOutcome::Done { tier, decision, .. } => {
                            candidates = prepass_candidates;
                            prepass_frame_hash = raw_frame_hash;
                            last_frame_hash = raw_frame_hash;
                            prepass_hit = true;
                            system1_actions = Some((
                                vec![Action::Done {
                                    summary: "goal completed by System-1 policy".into(),
                                }],
                                format!("system1-policy ({tier:?})"),
                                tier,
                                None,
                                decision.latency_ms,
                            ));
                        }
                        TieredOutcome::Escalate { .. } => {}
                    }
                }
            }

            let (frame_hash, frame_dims) = if prepass_hit {
                prev_scene_frame = None;
                let wm = run_state.render_prompt_window(last_structural_hash);
                if !wm.is_empty() {
                    observation.working_memory = Some(wm);
                }
                on_event(&RunEvent::TurnStarted {
                    turn,
                    has_screen: false,
                    a11y_nodes: a11y_count,
                });
                turns_started.fetch_add(1, Ordering::Relaxed);
                self.emit_trace(TraceEvent::TurnStarted {
                    turn,
                    structural_hash: last_structural_hash,
                    timestamp_ms: now_timestamp_ms(),
                });
                if let Some(m) = monitor.as_ref() {
                    m.disarm_cursor_drift();
                }
                if !Self::is_background_window_for(&turn_scope)
                    && self.mode != ExecutionMode::DryRun
                {
                    let _ = self.ensure_non_gliderun_focus(&prompt_lower).await;
                }
                (prepass_frame_hash, prepass_frame_dims)
            } else {
                // Determine if any configured provider may send frames remotely.
                let primary_remote = crate::secure_mask::is_remote_provider(
                    &self.provider,
                    providers_cfg_once.as_ref(),
                );
                let fallback_remote = self.config.fallback_provider.as_ref().is_some_and(|s| {
                    crate::secure_mask::is_remote_provider(s, providers_cfg_once.as_ref())
                });
                let system1_remote = self.config.system1_provider.as_deref().is_some_and(|p| {
                    ProviderSpec::parse(p)
                        .map(|s| {
                            crate::secure_mask::is_remote_provider(&s, providers_cfg_once.as_ref())
                        })
                        .unwrap_or(true)
                });
                let any_remote = primary_remote || fallback_remote || system1_remote;
                let is_native_os = self.backend.is_native_os();

                let raw_dims = raw_frame
                    .as_ref()
                    .map(|r| (r.width, r.height))
                    .or_else(|| fallback_frame.as_ref().and_then(|f| f.width.zip(f.height)));
                let secure_rects_px = if self.config.privacy.mask_secure_fields {
                    if let Some(layout) = composite_layout.as_ref() {
                        crate::secure_mask::collect_secure_rects_composite(
                            layout,
                            focused_node.as_ref(),
                            raw_a11y.as_ref(),
                        )
                    } else {
                        crate::secure_mask::collect_secure_rects_px(
                            focused_node.as_ref(),
                            raw_a11y.as_ref(),
                            &cdp_secure_rects,
                            turn_display.as_ref(),
                            raw_dims,
                        )
                    }
                } else {
                    Vec::new()
                };
                let any_secure_field = self.config.privacy.mask_secure_fields
                    && crate::secure_mask::has_any_secure_field(
                        focused_node.as_ref(),
                        raw_a11y.as_ref(),
                        &cdp_secure_rects,
                    );

                // Compute unmasked structural hash BEFORE applying mask overlay so masked secure
                // pixels do not falsely compare different against unmasked prev_structural_hash.
                let current_structural_hash =
                    compute_structural_hash(raw_frame.as_deref(), active_win.as_ref(), a11y_count);

                let mut held_frame = false;
                let truncation_decision = crate::secure_mask::evaluate_truncation_fail_closed(
                    &crate::secure_mask::TruncationContext {
                        raw_a11y_present: a11y_tree_ok,
                        raw_a11y_truncated: raw_a11y.as_ref().is_some_and(|r| r.truncated),
                        cdp_inspected,
                        focused_probe_ok,
                        focused_node: focused_node.as_ref(),
                        active_window_title: active_win.as_ref().map(|w| w.title.as_str()),
                        active_window_app: active_win.as_ref().and_then(|w| w.app_name.as_deref()),
                        active_window_safe_for_degraded_a11y:
                            crate::secure_mask::is_active_window_safe_for_degraded_a11y(
                                active_win.as_ref(),
                            ),
                    },
                );
                if any_remote
                    && is_native_os
                    && self.config.privacy.fail_closed_remote_frames
                    && let crate::secure_mask::TruncationDecision::FailClosed(reason) =
                        truncation_decision
                {
                    held_frame = true;
                    self.emit_trace(TraceEvent::SecureFieldMasked {
                        turn,
                        masked_rects: 0,
                        held_frame: true,
                        reason: reason.into(),
                        timestamp_ms: now_timestamp_ms(),
                    });
                }
                let mut mask_overlay = crate::secure_mask::MaskedFrameOverlay::default();
                if held_frame {
                    // already handled above
                } else if any_remote
                    && is_native_os
                    && raw_frame.is_none()
                    && fallback_frame.is_some()
                    && any_secure_field
                {
                    held_frame = true;
                    self.emit_trace(TraceEvent::SecureFieldMasked {
                        turn,
                        masked_rects: secure_rects_px.len(),
                        held_frame: true,
                        reason: "fallback_frame_secure_field".into(),
                        timestamp_ms: now_timestamp_ms(),
                    });
                } else if let Some(raw) = raw_frame.as_ref()
                    && !secure_rects_px.is_empty()
                {
                    mask_overlay = crate::secure_mask::MaskedFrameOverlay::from_rects(
                        raw.width,
                        raw.height,
                        &secure_rects_px,
                        self.config.privacy.mask_padding_px,
                    );
                    if !mask_overlay.is_empty() {
                        self.emit_trace(TraceEvent::SecureFieldMasked {
                            turn,
                            masked_rects: mask_overlay.rect_count(),
                            held_frame: false,
                            reason: "masked_raw_frame".into(),
                            timestamp_ms: now_timestamp_ms(),
                        });
                    }
                }

                let a11y_truncated = raw_a11y.as_ref().is_some_and(|r| r.truncated);
                let skip_followup_jpeg = !held_frame
                    && should_skip_followup_vision(
                        self.config.progressive_perception,
                        turn,
                        prev_turn_a11y_clean,
                        run_state.recovery_level,
                        self.mode,
                        &turn_scope,
                        a11y_count,
                        a11y_truncated,
                        prev_structural_hash,
                        current_structural_hash,
                    );

                // Encode JPEG AFTER masking (and only when not held or skipped as a clean A11y follow-up).
                let mut frame_hash = None;
                if skip_followup_jpeg {
                    if let Some(raw) = raw_frame.as_ref() {
                        let (mw, mh) = CoordTransform::new(raw.display, (raw.width, raw.height))
                            .model_screen_dims();
                        observation.screen_width = Some(mw);
                        observation.screen_height = Some(mh);
                    } else if let Some(fb) = fallback_frame.as_ref() {
                        observation.screen_width = fb.width;
                        observation.screen_height = fb.height;
                    }
                    observation.screen_base64 = None;
                } else if !held_frame {
                    if let Some(raw) = raw_frame.as_ref() {
                        let raw_arc = Arc::clone(raw);
                        let overlay_for_encode = mask_overlay.clone();
                        if let Ok(Ok(encoded)) = tokio::task::spawn_blocking(move || {
                            overlay_for_encode.encode_resized_jpeg(&raw_arc, 1280, 75)
                        })
                        .await
                            && !encoded.bytes.is_empty()
                        {
                            let h_val = fnv1a_hash(&encoded.bytes);
                            frame_hash = Some(h_val);
                            if last_frame_hash == Some(h_val) && !history.is_empty() {
                                observation.screen_unchanged = true;
                            }
                            let (mw, mh) =
                                CoordTransform::new(raw.display, (raw.width, raw.height))
                                    .model_screen_dims();
                            observation.screen_width = Some(mw);
                            observation.screen_height = Some(mh);
                            observation.screen_mime = Some(encoded.mime_type);
                            observation.screen_base64 = Some(
                                base64::engine::general_purpose::STANDARD.encode(&encoded.bytes),
                            );
                        }
                    } else if let Some(fb) = fallback_frame.as_ref()
                        && !fb.bytes.is_empty()
                    {
                        let h_val = fnv1a_hash(&fb.bytes);
                        frame_hash = Some(h_val);
                        if last_frame_hash == Some(h_val) && !history.is_empty() {
                            observation.screen_unchanged = true;
                        }
                        observation.screen_width = fb.width;
                        observation.screen_height = fb.height;
                        observation.screen_mime = Some(fb.mime_type.clone());
                        observation.screen_base64 =
                            Some(base64::engine::general_purpose::STANDARD.encode(&fb.bytes));
                    }
                }
                if !skip_followup_jpeg {
                    last_frame_hash = frame_hash;
                }

                let wm = run_state.render_prompt_window(last_structural_hash);
                if !wm.is_empty() {
                    observation.working_memory = Some(wm);
                }
                let has_screen = observation.screen_base64.is_some();
                let frame_dims = observation.screen_width.zip(observation.screen_height);
                on_event(&RunEvent::TurnStarted {
                    turn,
                    has_screen,
                    a11y_nodes: a11y_count,
                });
                turns_started.fetch_add(1, Ordering::Relaxed);
                self.emit_trace(TraceEvent::TurnStarted {
                    turn,
                    structural_hash: last_structural_hash,
                    timestamp_ms: now_timestamp_ms(),
                });

                // Compute zero-copy surface DirtyRects BEFORE OCR so OcrResultCache can perform
                // DirtyRect-aware PartialReuse and analyze_scene reuses the same rects.
                let dirty_rects = match raw_frame.as_ref() {
                    Some(frame) => {
                        let surface_key = scene_surface_key(
                            composite_layout.as_ref(),
                            multi_surface_layout.as_ref(),
                            resolved_monitor_id.as_deref(),
                        );
                        let prev = prev_scene_frame.take();
                        let pixel_count = u64::from(frame.width) * u64::from(frame.height);
                        let curr_arc = Arc::clone(frame);
                        let (rects, curr_frame) = if pixel_count > 1_000_000 {
                            let key_for_task = surface_key.clone();
                            tokio::task::spawn_blocking(move || {
                                let prev_ref = prev.as_ref().map(|(k, f)| (k.as_str(), f.as_ref()));
                                let rects = crate::perception::compute_surface_frame_delta(
                                    prev_ref,
                                    &key_for_task,
                                    curr_arc.as_ref(),
                                );
                                (rects, curr_arc)
                            })
                            .await
                            .unwrap_or_else(|_| (Vec::new(), Arc::clone(frame)))
                        } else {
                            let prev_ref = prev.as_ref().map(|(k, f)| (k.as_str(), f.as_ref()));
                            let rects = crate::perception::compute_surface_frame_delta(
                                prev_ref,
                                &surface_key,
                                curr_arc.as_ref(),
                            );
                            (rects, curr_arc)
                        };
                        prev_scene_frame = Some((surface_key, curr_frame));
                        rects
                    }
                    None => {
                        prev_scene_frame = None;
                        Vec::new()
                    }
                };

                // Build ActionCandidates from a11y + cached pure-Rust local OCR (axp-cu) on masked frame.
                if !held_frame
                    && !skip_followup_jpeg
                    && let (Some(ocr), Some(raw)) = (&ocr_engine, raw_frame.as_ref())
                {
                    let masked_for_ocr = mask_overlay.mask_arc(raw);
                    let ocr_frame_hash =
                        frame_hash.unwrap_or_else(|| axp_cu::hash_frame(&masked_for_ocr.bytes));
                    let ocr_window_id = active_win.as_ref().and_then(|w| w.window_id.as_deref());
                    candidates = run_cached_ocr(
                        &self.ocr_cache,
                        ocr.as_ref(),
                        masked_for_ocr.as_ref(),
                        candidates,
                        ocr_frame_hash,
                        ocr_window_id,
                        &dirty_rects,
                    )
                    .await;
                }

                if let Some(m) = monitor.as_ref() {
                    m.disarm_cursor_drift();
                }
                if !Self::is_background_window_for(&turn_scope)
                    && !matches!(self.mode, ExecutionMode::DryRun | ExecutionMode::Guide)
                {
                    let _ = self.ensure_non_gliderun_focus(&prompt_lower).await;
                }
                let mut foreground_modal_bounds = None;
                let mut modal_text_context = String::new();
                if let Some(layout) = composite_layout.as_ref() {
                    let summary = layout.composite_prompt_summary();
                    match observation.a11y_json.as_mut() {
                        Some(existing) if !existing.is_empty() => {
                            existing.push('\n');
                            existing.push_str(&summary);
                        }
                        _ => {
                            observation.a11y_json = Some(summary);
                        }
                    }
                }
                let a11y_key = a11y_surface_key(
                    &turn_scope,
                    active_win.as_ref(),
                    cached_a11y_window_id.as_deref(),
                );
                if observation.a11y_json.is_some() {
                    if let Some(surface_key) = a11y_key.as_deref() {
                        if let Some(delta_line) = summarize_a11y_delta_for_turn(
                            &mut prev_a11y_snapshot,
                            surface_key,
                            turn as u64,
                            compact_a11y.as_ref(),
                        ) && let Some(existing) = observation.a11y_json.as_mut()
                        {
                            existing.push('\n');
                            existing.push_str(&delta_line);
                        }
                    } else {
                        prev_a11y_snapshot = None;
                    }
                } else {
                    prev_a11y_snapshot = None;
                }
                if raw_frame.is_some() || !candidates.is_empty() {
                    let scene_active_win = match (composite_layout.as_ref(), active_win.as_ref()) {
                        (Some(layout), Some(w)) => {
                            let mut mapped_win = w.clone();
                            if let Some(b) = w.bounds {
                                mapped_win.bounds = layout
                                    .desktop_a11y_rect_to_composite_rects(
                                        b.x,
                                        b.y,
                                        b.width as i32,
                                        b.height as i32,
                                    )
                                    .into_iter()
                                    .next();
                            }
                            Some(mapped_win)
                        }
                        (_, w) => w.cloned(),
                    };
                    let scene_cursor = match (composite_layout.as_ref(), cursor_st.as_ref()) {
                        (Some(layout), Some(c)) => layout
                            .desktop_point_to_composite_px(c.x, c.y)
                            .map(|(cx, cy)| {
                                let mut mapped_c = *c;
                                mapped_c.x = cx.round() as i32;
                                mapped_c.y = cy.round() as i32;
                                mapped_c
                            }),
                        (_, c) => c.cloned(),
                    };
                    let scene_input = SceneInput {
                        frame: raw_frame.as_deref(),
                        active_window: scene_active_win.as_ref(),
                        cursor: scene_cursor.as_ref(),
                        dirty_rects: &dirty_rects,
                    };
                    let scene = analyze_scene(&scene_input, candidates, &SceneConfig::default());
                    let compact_scene = scene.to_compact_lines(8);
                    if !compact_scene.is_empty() {
                        observation.scene_lines = Some(compact_scene);
                    }
                    observation.modal_detected = scene.modal_detected;
                    if let Some(modal_region) = scene
                        .regions
                        .iter()
                        .find(|r| r.kind == RegionKind::ForegroundModal)
                    {
                        foreground_modal_bounds = Some(modal_region.bounds);
                        let mut modal_labels = Vec::new();
                        for cid in &modal_region.candidate_ids {
                            if let Some(label) = scene
                                .candidates
                                .iter()
                                .find(|c| &c.id == cid)
                                .and_then(|c| c.label.as_deref())
                                .map(str::trim)
                                .filter(|s| !s.is_empty())
                            {
                                modal_labels.push(label.to_string());
                            }
                        }
                        modal_text_context = modal_labels.join(" ");
                    }
                    candidates = scene.candidates;
                }
                if active_win.is_none() {
                    active_win = self.backend.active_window().await.ok().flatten();
                }
                if let Some(win) = &active_win {
                    if prev_window_info
                        .as_ref()
                        .is_some_and(|prev| window_identity_changed(prev, win))
                    {
                        run_state.on_window_changed();
                        prev_a11y_snapshot = None;
                    }
                    prev_window_info = Some(win.clone());
                }

                let turn_struct_hash =
                    compute_structural_hash(raw_frame.as_deref(), active_win.as_ref(), a11y_count)
                        .or(last_structural_hash);
                last_structural_hash = turn_struct_hash;

                let prompt_type_payload = extract_prompt_type_payload(trimmed);
                let dead_end_keys: std::collections::HashSet<String> = run_state
                    .dead_ends
                    .iter()
                    .filter(|d| d.structural_hash == turn_struct_hash)
                    .map(|d| d.action_key.clone())
                    .collect();
                {
                    let mut ctx_guard = self.system1_ctx.write().unwrap_or_else(|e| e.into_inner());
                    *ctx_guard = System1TurnContext {
                        structural_hash: turn_struct_hash,
                        dead_end_keys,
                        foreground_modal_bounds,
                        modal_text_context,
                        prompt_type_payload: prompt_type_payload.clone(),
                        display: turn_display,
                    };
                }

                // Non-autoregressive System-1 policy evaluation via axp-cu-reactive TieredController.
                // Skip if the progressive pre-pass already ran on the same candidate set.
                if let Some(controller) = &self.tiered
                    && !candidates.is_empty()
                    && run_state.active_directive.is_none()
                    && (!progressive_prepass_attempted || candidates.len() > prepass_candidates_len)
                {
                    let mut policy_state = PolicyState::new(trimmed);
                    if let Some(raw) = raw_frame.as_deref() {
                        policy_state = policy_state.with_frame(raw);
                    }
                    if let Some(snap) = compact_a11y.as_ref() {
                        policy_state = policy_state.with_a11y(snap);
                    }
                    if let Some(win) = active_win.as_ref() {
                        policy_state = policy_state.with_active_window(win);
                    }
                    if let Ok(outcome) = controller.step(&policy_state, &candidates).await {
                        match outcome {
                            TieredOutcome::Act {
                                tier,
                                candidate,
                                decision,
                                ..
                            } => {
                                let mapped = candidate_to_actions_for_display(
                                    &candidate,
                                    turn_display.as_ref(),
                                    prompt_type_payload.as_deref(),
                                );
                                let mapped = if self.mode == ExecutionMode::Guide {
                                    convert_tier1_for_guide(mapped, &candidate).unwrap_or_default()
                                } else {
                                    mapped
                                };
                                if !mapped.is_empty() {
                                    let mut drifted = false;
                                    if !is_all_monitors
                                        && (self.backend.is_native_os()
                                            || self.screen_hub.is_some())
                                        && !matches!(
                                            self.mode,
                                            ExecutionMode::DryRun | ExecutionMode::Guide
                                        )
                                        && let Some(obs_frame) = raw_frame.as_ref()
                                    {
                                        let check_frame: Option<Arc<RawFrame>> = match self
                                            .screen_hub
                                            .as_ref()
                                            .and_then(|hub| {
                                                hub.latest_since(observe_started_at).filter(|st| {
                                                    st.last_verified_at > observe_started_at
                                                })
                                            })
                                            .and_then(|st| st.frame)
                                            .map(|f| Arc::clone(&f.frame))
                                        {
                                            Some(f) => Some(f),
                                            None => match &turn_scope {
                                                ExecutionScope::BackgroundWindow {
                                                    window_id: wid,
                                                    ..
                                                } => self
                                                    .backend
                                                    .capture_window_raw(wid)
                                                    .await
                                                    .ok()
                                                    .flatten()
                                                    .map(Arc::new),
                                                _ => match resolved_monitor_id.as_deref() {
                                                    Some(id) => self
                                                        .backend
                                                        .capture_monitor_raw(id)
                                                        .await
                                                        .ok()
                                                        .flatten()
                                                        .map(Arc::new),
                                                    None => self
                                                        .backend
                                                        .capture_raw()
                                                        .await
                                                        .ok()
                                                        .flatten()
                                                        .map(Arc::new),
                                                },
                                            },
                                        };
                                        if let Some(check) = check_frame.as_ref() {
                                            let tf = CoordTransform::new(
                                                obs_frame.display,
                                                (obs_frame.width, obs_frame.height),
                                            );
                                            let max_x = obs_frame.width.saturating_sub(1);
                                            let max_y = obs_frame.height.saturating_sub(1);
                                            let (px, py) = match mapped.first() {
                                                Some(
                                                    Action::Click { x, y, .. }
                                                    | Action::Scroll { x, y, .. },
                                                ) => tf.input_to_frame_px(*x, *y).unwrap_or((
                                                    obs_frame.width / 2,
                                                    obs_frame.height / 2,
                                                )),
                                                Some(Action::Drag { from_x, from_y, .. }) => tf
                                                    .input_to_frame_px(*from_x, *from_y)
                                                    .unwrap_or((
                                                        obs_frame.width / 2,
                                                        obs_frame.height / 2,
                                                    )),
                                                _ => candidate
                                                    .bbox
                                                    .map(|b| {
                                                        let cx =
                                                            (b.x + b.width * 0.5).round().max(0.0)
                                                                as u32;
                                                        let cy =
                                                            (b.y + b.height * 0.5).round().max(0.0)
                                                                as u32;
                                                        (cx.min(max_x), cy.min(max_y))
                                                    })
                                                    .unwrap_or((
                                                        obs_frame.width / 2,
                                                        obs_frame.height / 2,
                                                    )),
                                            };
                                            if let Ok(res) = verify_patch(
                                                obs_frame,
                                                check,
                                                px.min(max_x),
                                                py.min(max_y),
                                                PatchVerifyConfig::default(),
                                            ) && !res.unchanged
                                            {
                                                drifted = true;
                                                let target_label = candidate
                                                    .label
                                                    .clone()
                                                    .unwrap_or_else(|| candidate.id.clone());
                                                let reason = format!(
                                                    "screen drifted before act (changed_ratio={:.3}, max_delta={})",
                                                    res.changed_ratio, res.max_delta
                                                );
                                                self.emit_trace(TraceEvent::DriftDetected {
                                                    turn,
                                                    target_label,
                                                    reason,
                                                    timestamp_ms: now_timestamp_ms(),
                                                });
                                                if let Some(logger) = &self.trajectory_logger {
                                                    let _ = logger.append(&TrajectoryRecord {
                                                        step: turn as u64,
                                                        goal: trimmed.to_string(),
                                                        frame_hash,
                                                        frame_dims,
                                                        candidates: candidates.clone(),
                                                        chosen_id: Some(candidate.id.clone()),
                                                        tier,
                                                        escalated: true,
                                                        changed: Some(true),
                                                        changed_ratio: Some(res.changed_ratio),
                                                        latency_ms: decision.latency_ms,
                                                    });
                                                }
                                            }
                                        }
                                    }
                                    if !drifted {
                                        system1_actions = Some((
                                            mapped,
                                            format!("system1-policy ({tier:?})"),
                                            tier,
                                            Some(candidate.id),
                                            decision.latency_ms,
                                        ));
                                    }
                                }
                            }
                            TieredOutcome::Done { tier, decision, .. } => {
                                system1_actions = Some((
                                    vec![Action::Done {
                                        summary: "goal completed by System-1 policy".into(),
                                    }],
                                    format!("system1-policy ({tier:?})"),
                                    tier,
                                    None,
                                    decision.latency_ms,
                                ));
                            }
                            TieredOutcome::Escalate { .. } => {}
                        }
                    }
                }

                (frame_hash, frame_dims)
            };

            turns_completed = turn;
            let mut finished = false;
            let mut frozen_turn_obs = self.snapshot_turn_observation(
                observed_watch.1,
                active_win.as_ref(),
                last_acted_surface_id.as_deref(),
                raw_a11y.as_ref(),
                observation.modal_detected,
            );
            let frozen_app_generations = self
                .axp_native
                .as_ref()
                .map(|r| r.snapshot_generations())
                .unwrap_or_default();

            if let Some((actions, step_source, tier_used, chosen_id, latency_ms)) = system1_actions
            {
                on_event(&RunEvent::Planned {
                    turn,
                    source: step_source,
                    count: actions.len(),
                });

                if actions.is_empty() {
                    if let Some(logger) = &self.trajectory_logger {
                        let _ = logger.append(&TrajectoryRecord {
                            step: turn as u64,
                            goal: trimmed.to_string(),
                            frame_hash,
                            frame_dims,
                            candidates,
                            chosen_id,
                            tier: tier_used,
                            escalated: false,
                            changed: None,
                            changed_ratio: None,
                            latency_ms,
                        });
                    }
                    break;
                }

                let mut turn_changed: Option<bool> = None;
                let mut turn_changed_ratio: Option<f32> = None;
                let mut last_post_frame: Option<Arc<RawFrame>> = raw_frame.clone();
                let actions_len = actions.len();
                let (fw, fh) = frame_dims.unwrap_or((1280, 720));
                run_state.phase = RunPhase::Executing;
                self.emit_trace(TraceEvent::PhaseChanged {
                    turn,
                    phase: run_state.phase,
                    recovery_level: run_state.recovery_level,
                    timestamp_ms: now_timestamp_ms(),
                });

                for (idx, action) in actions.into_iter().enumerate() {
                    if self.cancel_signal.is_cancelled() {
                        let _ = self.backend.release_all_inputs().await;
                        return Err(GlideError::Cancelled);
                    }
                    let action = if !matches!(action, Action::Done { .. } | Action::AskUser { .. })
                    {
                        if let Some(layout) = multi_surface_layout.as_ref() {
                            if let Some(sref) = extract_action_surface_ref(&action)
                                && let Some(entry) = layout.resolve(Some(sref))
                            {
                                last_acted_surface_id = Some(entry.os_id.clone());
                                if matches!(
                                    action,
                                    Action::Click { .. }
                                        | Action::A11yInvoke { .. }
                                        | Action::A11ySetValue { .. }
                                ) && matches!(
                                    &turn_scope,
                                    ExecutionScope::Windows {
                                        allow_focus_fallback: false,
                                        ..
                                    }
                                ) && cached_a11y_window_id.as_deref()
                                    != Some(entry.os_id.as_str())
                                {
                                    let _ = tokio::time::timeout(
                                        A11Y_READ_TIMEOUT,
                                        self.backend.read_a11y_for_window(&entry.os_id),
                                    )
                                    .await;
                                    cached_a11y_window_id = Some(entry.os_id.clone());
                                }
                            }
                            translate_action_from_multi_surface(layout, action)
                        } else if let Some(layout) = composite_layout.as_ref() {
                            translate_action_from_composite(layout, action)
                        } else if let Some(mon) = single_monitor.as_ref()
                            && matches!(action, Action::Annotate { .. })
                        {
                            let mut action = action;
                            if let Action::Annotate { surface, .. } = &mut action
                                && surface.is_none()
                            {
                                *surface = Some(format!("monitor:{}", mon.id));
                            }
                            action
                        } else {
                            action
                        }
                    } else {
                        action
                    };
                    let focused = if matches!(action, Action::TypeText { .. }) {
                        tokio::time::timeout(FOCUSED_NODE_TIMEOUT, self.backend.focused_node())
                            .await
                            .ok()
                            .and_then(Result::ok)
                            .flatten()
                    } else {
                        None
                    };
                    let planned_target = resolve_target_info_with_ocr_and_focused(
                        &action,
                        compact_a11y.as_ref(),
                        raw_a11y.as_ref(),
                        turn_display.as_ref(),
                        &candidates,
                        focused.as_ref(),
                    );
                    step_counter += 1;
                    self.emit_trace(TraceEvent::ActionPlanned {
                        turn,
                        step: step_counter,
                        dsl: format_action_human(&action, planned_target.as_ref()),
                        timestamp_ms: now_timestamp_ms(),
                    });

                    if let Action::Done { summary: text } | Action::AskUser { question: text } =
                        &action
                    {
                        let step = StepReport {
                            turn,
                            description: action.describe(),
                            safety: evaluate_action(&action, trimmed),
                            executed: self.mode != ExecutionMode::DryRun,
                            output: text.clone(),
                            action: action.clone(),
                            outcome: None,
                        };
                        done_summary = Some(text.clone());
                        on_event(&RunEvent::StepCompleted(step.clone()));
                        steps.push(step);
                        finished = true;
                        break;
                    }

                    let step_started = Instant::now();
                    let needs_pre = action_needs_pre_frame(&action);
                    let app_generation = match &action {
                        Action::AxpInvoke { app_id, .. } => frozen_app_generations
                            .get(&app_id.trim().to_ascii_lowercase())
                            .copied(),
                        _ => None,
                    };
                    let turn_preconditions = build_turn_preconditions(
                        &turn_scope,
                        active_win.as_ref(),
                        observation.modal_detected,
                        frozen_turn_obs.clone(),
                        app_generation,
                    );
                    let (exec, _exec_outcome) = match self
                        .run_step_with_preconditions(
                            turn,
                            action,
                            ProposalOrigin::System1,
                            turn_preconditions,
                            &approve_all,
                            &mut expected_cursor,
                            &takeover,
                            &mut last_targeted_editable_node_id,
                            StepSafetyInput {
                                step: step_counter,
                                prompt_context: trimmed,
                                raw_a11y: raw_a11y.as_ref(),
                                compact_a11y: compact_a11y.as_ref(),
                                active_window: active_win.as_ref(),
                                modal_detected: observation.modal_detected,
                                recent_copy_window: &mut recent_copy_window,
                                recent_typed_in_shell: (!run_state
                                    .recent_typed_in_shell
                                    .is_empty())
                                .then_some(run_state.recent_typed_in_shell.as_str()),
                                user_clarifications: &run_state.user_clarifications,
                                monitor: monitor.as_ref(),
                                reused_pre_frame: if needs_pre {
                                    last_post_frame.as_deref().cloned()
                                } else {
                                    None
                                },
                                ocr_candidates: &candidates,
                                display: turn_display.as_ref(),
                                skip_settle: false,
                                monitor_id: resolved_monitor_id.as_deref(),
                            },
                        )
                        .await
                    {
                        Ok(res) => res,
                        Err(GlideError::Cancelled) if takeover.load(Ordering::Relaxed) => {
                            on_event(&RunEvent::Interrupted {
                                reason: "user takeover".into(),
                            });
                            return Err(GlideError::Cancelled);
                        }
                        Err(err) => return Err(err),
                    };
                    if let Some(c) = exec.changed {
                        turn_changed = Some(turn_changed.unwrap_or(false) || c);
                        if c {
                            repeat_obs_hash = repeat_obs_hash.wrapping_add(1);
                        }
                    }
                    if let Some(r) = exec.changed_ratio {
                        turn_changed_ratio = Some(turn_changed_ratio.map_or(r, |prev| prev.max(r)));
                    }
                    if let Some(pf) = exec.post_frame {
                        last_post_frame = Some(Arc::new(pf));
                    }
                    let step = exec.step;
                    let step_action = step.action.clone();
                    let step_risk = step.safety.risk;
                    let step_block_kind = step.safety.block_kind;
                    let step_executed = step.executed;
                    let step_output = step.output.clone();
                    if step_executed && matches!(&step_action, Action::Annotate { .. }) {
                        run_state.active_directive = None;
                        guide_replans = 0;
                    }
                    if step_executed
                        && crate::safety::is_terminal_window(&SafetyContext {
                            active_window_title: active_win.as_ref().map(|w| w.title.as_str()),
                            active_window_app: active_win
                                .as_ref()
                                .and_then(|w| w.app_name.as_deref()),
                            ..SafetyContext::default()
                        })
                    {
                        match &step_action {
                            Action::TypeText { text, press_enter } => {
                                run_state.push_typed_in_shell(text, *press_enter);
                            }
                            Action::A11ySetValue { text, .. } => {
                                run_state.push_typed_in_shell(text, false);
                            }
                            _ => {}
                        }
                    }
                    let out_preview = crate::safety::sanitize_untrusted_text(&step_output, 100);
                    history.push(format!("{} => {out_preview}", step.description));
                    if history.len() > 20 {
                        history.remove(0);
                    }
                    on_event(&RunEvent::StepCompleted(step.clone()));
                    let post_win = self.backend.active_window().await.ok().flatten();
                    let post_struct_hash = compute_structural_hash(
                        last_post_frame.as_deref(),
                        post_win.as_ref(),
                        a11y_count,
                    );
                    let obs_hash = post_struct_hash.unwrap_or(repeat_obs_hash);
                    let window_changed = match (&active_win, &post_win) {
                        (Some(a), Some(b)) => window_identity_changed(a, b),
                        _ => false,
                    };
                    let step_outcome = match &exec.outcome {
                        ActionOutcome::Succeeded { changed, .. } => {
                            if *changed == Some(false) {
                                StepOutcomeKind::NoOp
                            } else {
                                StepOutcomeKind::Succeeded
                            }
                        }
                        ActionOutcome::Rejected { .. } => StepOutcomeKind::Denied,
                        ActionOutcome::Failed { .. }
                        | ActionOutcome::UnknownEffect { .. }
                        | ActionOutcome::PreconditionChanged { .. }
                        | ActionOutcome::Cancelled { .. } => StepOutcomeKind::Failed,
                    };
                    let step_dsl = format_action_human(&step_action, exec.target.as_ref());
                    self.emit_trace(TraceEvent::ActionExecuted {
                        turn,
                        step: step_counter,
                        dsl: step_dsl.clone(),
                        outcome: step_outcome,
                        patch_changed: exec.changed,
                        patch_delta: exec.changed_ratio,
                        latency_ms: step_started.elapsed().as_millis() as u64,
                        timestamp_ms: now_timestamp_ms(),
                    });
                    if step_executed {
                        turn_executed_count += 1;
                    }
                    if step_outcome != StepOutcomeKind::Succeeded
                        || !is_semantic_text_action(&step_action)
                    {
                        turn_all_actions_clean = false;
                    }
                    let pre_step_struct_hash = last_structural_hash;
                    run_state.record_step(JournalEntry {
                        step: steps.len(),
                        turn,
                        action_dsl: step_dsl,
                        target_summary: None,
                        risk: step_risk,
                        structural_hash_before: pre_step_struct_hash,
                        structural_hash_after: post_struct_hash,
                        patch_changed: exec.changed,
                        patch_delta: exec.changed_ratio,
                        window_before: active_win
                            .as_ref()
                            .map(|w| crate::safety::sanitize_untrusted_text(&w.title, 120)),
                        window_after: post_win
                            .as_ref()
                            .map(|w| crate::safety::sanitize_untrusted_text(&w.title, 120)),
                        latency_ms: step_started.elapsed().as_millis() as u64,
                        outcome: step_outcome,
                    });
                    if let Some(pw) = post_win.as_ref() {
                        prev_window_info = Some(pw.clone());
                        active_win = Some(pw.clone());
                    }
                    if step_executed && may_move_focus(&step_action) {
                        self.observe_focus_again(active_win.as_ref(), &mut frozen_turn_obs)
                            .await;
                    }
                    last_structural_hash = post_struct_hash;
                    last_mutation_at = Some(Instant::now());
                    steps.push(step);

                    if step_block_kind == Some(SafetyBlockKind::GuideMutationForbidden) {
                        let action_key = crate::state::normalized_action_key(&step_action);
                        run_state.record_dead_end(action_key, pre_step_struct_hash, &step_output);
                        if guide_replans < MAX_GUIDE_REPLANS {
                            guide_replans += 1;
                            run_state.active_directive = Some(crate::state::CoachDirective {
                                level: RecoveryLevel::L1Nudge,
                                reason: "guide_mutation_forbidden".into(),
                                constraint: "Guide mode is read-only. You MUST NOT mutate the desktop. Emit annotate or clear_annotations to show the user where to act, or done/ask_user.".into(),
                                bump_thinking: false,
                            });
                            self.emit_trace(TraceEvent::SupervisorDecision {
                                turn,
                                kind: "replan".to_string(),
                                level: run_state.recovery_level,
                                reason: format!(
                                    "guide_mutation_forbidden ({guide_replans}/{MAX_GUIDE_REPLANS})"
                                ),
                                timestamp_ms: now_timestamp_ms(),
                            });
                        } else {
                            run_state.phase = RunPhase::Aborted;
                            self.emit_trace(TraceEvent::SupervisorDecision {
                                turn,
                                kind: "abort".to_string(),
                                level: run_state.recovery_level,
                                reason: "guide_mutation_replan_limit_reached".to_string(),
                                timestamp_ms: now_timestamp_ms(),
                            });
                            done_summary = Some("Guide mode stopped: planner attempted mutations repeatedly instead of emitting annotations.".into());
                            finished = true;
                        }
                        break;
                    }

                    match &exec.outcome {
                        ActionOutcome::PreconditionChanged { reason } => {
                            self.emit_trace(TraceEvent::SupervisorDecision {
                                turn,
                                kind: "precondition_changed".to_string(),
                                level: run_state.recovery_level,
                                reason: reason.clone(),
                                timestamp_ms: now_timestamp_ms(),
                            });
                            break;
                        }
                        ActionOutcome::UnknownEffect { reason, .. } => {
                            if let Some(summary) = self
                                .handle_unknown_effect_reconcile(
                                    turn,
                                    step_counter,
                                    reason,
                                    &mut run_state,
                                    monitor.as_ref(),
                                    terminal_cancel_reason,
                                    &mut on_event,
                                )
                                .await?
                            {
                                done_summary = Some(summary);
                                finished = true;
                            } else {
                                actions_since_ask = Some(0);
                                anti_ping_pong_used = false;
                            }
                            break;
                        }
                        ActionOutcome::Failed { .. } | ActionOutcome::Rejected { .. } => {
                            let action_key = crate::state::normalized_action_key(&step_action);
                            run_state.record_dead_end(
                                action_key,
                                pre_step_struct_hash,
                                &step_output,
                            );
                            break;
                        }
                        ActionOutcome::Succeeded {
                            changed: Some(false),
                            ..
                        } => {
                            let action_key = crate::state::normalized_action_key(&step_action);
                            run_state.record_dead_end(
                                action_key,
                                pre_step_struct_hash,
                                &step_output,
                            );
                        }
                        ActionOutcome::Succeeded { .. } | ActionOutcome::Cancelled { .. } => {}
                    }

                    let cand = action_to_candidate(&step_action);
                    let remaining_in_batch = idx + 1 < actions_len;
                    match supervisor.evaluate_step(
                        &mut run_state,
                        &SupervisorStepInput {
                            action: &step_action,
                            action_candidate: cand.as_ref(),
                            frame_dims: (fw, fh),
                            obs_hash,
                            structural_hash: post_struct_hash,
                            patch_changed: exec.changed,
                            window_changed,
                            target_editable: exec.target_editable,
                            remaining_in_batch,
                        },
                    ) {
                        SupervisorOutcome::Continue => {}
                        SupervisorOutcome::FlushBatch { .. } => {
                            run_state.phase = RunPhase::Recovering;
                            self.emit_trace(TraceEvent::SupervisorDecision {
                                turn,
                                kind: "flush_batch".to_string(),
                                level: run_state.recovery_level,
                                reason: "flushing remaining batch".to_string(),
                                timestamp_ms: now_timestamp_ms(),
                            });
                            break;
                        }
                        SupervisorOutcome::Replan(reason) => {
                            run_state.phase = RunPhase::Recovering;
                            self.emit_trace(TraceEvent::SupervisorDecision {
                                turn,
                                kind: "replan".to_string(),
                                level: run_state.recovery_level,
                                reason: reason.reason,
                                timestamp_ms: now_timestamp_ms(),
                            });
                            break;
                        }
                        SupervisorOutcome::AskUser {
                            question,
                            diagnosis,
                        } => {
                            run_state.phase = RunPhase::AwaitingUser;
                            self.emit_trace(TraceEvent::SupervisorDecision {
                                turn,
                                kind: "ask_user".to_string(),
                                level: run_state.recovery_level,
                                reason: diagnosis,
                                timestamp_ms: now_timestamp_ms(),
                            });
                            done_summary = Some(question);
                            finished = true;
                            break;
                        }
                        SupervisorOutcome::Abort { reason } => {
                            run_state.phase = RunPhase::Aborted;
                            self.emit_trace(TraceEvent::SupervisorDecision {
                                turn,
                                kind: "abort".to_string(),
                                level: run_state.recovery_level,
                                reason: reason.clone(),
                                timestamp_ms: now_timestamp_ms(),
                            });
                            done_summary = Some(reason);
                            finished = true;
                            break;
                        }
                    }
                }

                if let Some(logger) = &self.trajectory_logger {
                    let _ = logger.append(&TrajectoryRecord {
                        step: turn as u64,
                        goal: trimmed.to_string(),
                        frame_hash,
                        frame_dims,
                        candidates,
                        chosen_id,
                        tier: tier_used,
                        escalated: false,
                        changed: turn_changed,
                        changed_ratio: turn_changed_ratio,
                        latency_ms,
                    });
                }
            } else {
                let conversation_history = self
                    .session
                    .as_ref()
                    .and_then(|s| s.lock().ok())
                    .map(|g| g.recent_turns(8))
                    .unwrap_or_default();
                let modal_detected = observation.modal_detected;
                let thinking_override = if run_state.recovery_level >= RecoveryLevel::L2Pivot {
                    self.config.l2_thinking_override
                } else {
                    self.config.model_thinking_override
                };
                let (turn_planner, turn_model) = if run_state.recovery_level
                    >= RecoveryLevel::L2Pivot
                    && let Some(fallback_spec) = self.config.fallback_provider.as_ref()
                {
                    self.ensure_provider_allowed(fallback_spec, providers_cfg_once.as_ref())?;
                    if let Ok((fb_planner, fb_model)) = self.planners.resolve(fallback_spec) {
                        (fb_planner, fb_model)
                    } else {
                        (planner.clone(), model.clone())
                    }
                } else {
                    (planner.clone(), model.clone())
                };
                let axp_capabilities = match self.axp_native.as_ref() {
                    Some(reg) => reg.snapshot_capabilities_for_planning(),
                    None => Vec::new(),
                };
                let ctx = PlanContext {
                    prompt: trimmed.to_string(),
                    observation,
                    conversation_history,
                    thinking_override,
                    input_source,
                    session_id: self
                        .session
                        .as_ref()
                        .and_then(|s| s.lock().ok().map(|guard| guard.session_id().to_string())),
                    preferred_languages: self.config.preferred_languages.clone(),
                    response_language_policy: self.config.response_language_policy,
                    axp_capabilities,
                };
                let (tx, mut rx) = tokio::sync::mpsc::channel::<Action>(32);
                let started = std::time::Instant::now();
                let plan_fut = turn_planner.plan_stream(&turn_model, &ctx, tx);
                let mut count = 0usize;
                let mut turn_changed: Option<bool> = None;
                let mut turn_changed_ratio: Option<f32> = None;
                let mut last_post_frame: Option<Arc<RawFrame>> = raw_frame.clone();
                let mut takeover_rx = monitor.as_ref().map(UserTakeoverMonitor::subscribe);
                let mut stale_aborted = false;
                let mut hub_rx = self.screen_hub.as_ref().map(|h| h.subscribe());
                let (mut watch_win_id, mut watch_frame_seq) = observed_watch;
                let observed_luma = raw_frame.as_ref().and_then(|rf| {
                    axp_cu::LumaGrid::from_raw(&rf.bytes, rf.width, rf.height, rf.format).ok()
                });
                let mut watch_armed = !Self::is_background_window_for(&turn_scope)
                    && !is_multi_surface
                    && self.screen_hub.is_some()
                    && !matches!(self.mode, ExecutionMode::DryRun | ExecutionMode::Guide)
                    && consecutive_stale_aborts < 3;
                let stop_dispatch_flag = Arc::new(AtomicBool::new(false));
                let stop_dispatch_notify = Arc::new(tokio::sync::Notify::new());
                let exec_stop_flag = Arc::clone(&stop_dispatch_flag);
                let exec_stop_notify = Arc::clone(&stop_dispatch_notify);
                let inner_res: GlideResult<()> = {
                    let exec_fut = async {
                        let mut preserved_in_turn = false;
                        run_state.phase = RunPhase::Executing;
                        self.emit_trace(TraceEvent::PhaseChanged {
                            turn,
                            phase: run_state.phase,
                            recovery_level: run_state.recovery_level,
                            timestamp_ms: now_timestamp_ms(),
                        });
                        loop {
                            if exec_stop_flag.load(Ordering::Acquire)
                                || self.cancel_signal.is_cancelled()
                            {
                                break;
                            }
                            let action = tokio::select! {
                                biased;
                                _ = exec_stop_notify.notified() => {
                                    break;
                                }
                                _ = self.cancel_signal.cancelled() => {
                                    break;
                                }
                                changed = async {
                                    match hub_rx.as_mut() {
                                        Some(hrx) => hrx.changed().await,
                                        None => std::future::pending().await,
                                    }
                                }, if watch_armed && hub_rx.is_some() => {
                                    if changed.is_ok()
                                        && let Some(hub) = self.screen_hub.as_ref()
                                    {
                                        let st = hub.latest();
                                        let win_changed = st.active_window_id != watch_win_id;
                                        let seq_advanced = st.frame_seq > watch_frame_seq;
                                        let frame_changed = seq_advanced
                                            && match (observed_luma.as_ref(), st.frame.as_ref()) {
                                                (Some(base), Some(cur)) => {
                                                    axp_cu::LumaGrid::from_raw(
                                                        &cur.frame.bytes,
                                                        cur.frame.width,
                                                        cur.frame.height,
                                                        cur.frame.format,
                                                    )
                                                    .ok()
                                                    .map(|g| {
                                                        base.max_abs_diff(&g)
                                                            > axp_cu::DEFAULT_LUMA_THRESHOLD
                                                    })
                                                    .unwrap_or(true)
                                                }
                                                _ => true,
                                            };
                                        if win_changed || frame_changed {
                                            let reason = if win_changed {
                                                format!(
                                                    "active_window_changed ({:?} -> {:?})",
                                                    watch_win_id, st.active_window_id
                                                )
                                            } else {
                                                format!(
                                                    "frame_seq_advanced ({} -> {})",
                                                    watch_frame_seq, st.frame_seq
                                                )
                                            };
                                            stale_aborted = true;
                                            consecutive_stale_aborts =
                                                consecutive_stale_aborts.saturating_add(1);
                                            self.emit_trace(TraceEvent::StalePlanAborted {
                                                turn,
                                                reason,
                                                actions_executed: count,
                                                timestamp_ms: now_timestamp_ms(),
                                            });
                                            break;
                                        }
                                    }
                                    continue;
                                }
                                act = rx.recv() => act,
                            };
                            let Some(action) = action else {
                                break;
                            };
                            if self.cancel_signal.is_cancelled() {
                                let _ = self.backend.release_all_inputs().await;
                                return Err(GlideError::Cancelled);
                            }
                            count += 1;
                            let focused = if matches!(action, Action::TypeText { .. }) {
                                tokio::time::timeout(
                                    FOCUSED_NODE_TIMEOUT,
                                    self.backend.focused_node(),
                                )
                                .await
                                .ok()
                                .and_then(Result::ok)
                                .flatten()
                            } else {
                                None
                            };
                            let planned_target = resolve_target_info_with_ocr_and_focused(
                                &action,
                                compact_a11y.as_ref(),
                                raw_a11y.as_ref(),
                                turn_display.as_ref(),
                                &candidates,
                                focused.as_ref(),
                            );
                            if matches!(&action, Action::AskUser { .. })
                                && actions_since_ask == Some(0)
                                && !anti_ping_pong_used
                            {
                                anti_ping_pong_used = true;
                                run_state.active_directive = Some(crate::state::CoachDirective {
                                    level: crate::state::RecoveryLevel::L1Nudge,
                                    reason: "anti_ping_pong".into(),
                                    constraint: "You just asked the user and received their reply; act immediately using their answer instead of asking another question.".into(),
                                    bump_thinking: false,
                                });
                                self.emit_trace(TraceEvent::SupervisorDecision {
                                    turn,
                                    kind: "anti_ping_pong".to_string(),
                                    level: run_state.recovery_level,
                                    reason: "blocked back-to-back AskUser after user reply"
                                        .to_string(),
                                    timestamp_ms: now_timestamp_ms(),
                                });
                                break;
                            }

                            step_counter += 1;
                            self.emit_trace(TraceEvent::ActionPlanned {
                                turn,
                                step: step_counter,
                                dsl: format_action_human(&action, planned_target.as_ref()),
                                timestamp_ms: now_timestamp_ms(),
                            });

                            if let Action::Done { summary: text } = &action {
                                let step = StepReport {
                                    turn,
                                    description: action.describe(),
                                    safety: evaluate_action(&action, trimmed),
                                    executed: self.mode != ExecutionMode::DryRun,
                                    output: text.clone(),
                                    action: action.clone(),
                                    outcome: None,
                                };
                                done_summary = Some(text.clone());
                                on_event(&RunEvent::StepCompleted(step.clone()));
                                steps.push(step);
                                finished = true;
                                break;
                            }

                            if let Action::AskUser { question } = &action {
                                let step = StepReport {
                                    turn,
                                    description: action.describe(),
                                    safety: evaluate_action(&action, trimmed),
                                    executed: self.mode != ExecutionMode::DryRun,
                                    output: question.clone(),
                                    action: action.clone(),
                                    outcome: None,
                                };
                                on_event(&RunEvent::StepCompleted(step.clone()));
                                steps.push(step);
                                if let Some(handler) = &self.ask_user_handler {
                                    let req = AskUserRequest {
                                        id: format!("ask-{turn}-{count}"),
                                        question: question.clone(),
                                        diagnosis: None,
                                        turn,
                                    };
                                    let reply = self
                                        .await_ask_user(
                                            handler.as_ref(),
                                            &req,
                                            turn,
                                            monitor.as_ref(),
                                            terminal_cancel_reason,
                                            &mut on_event,
                                        )
                                        .await;
                                    match reply? {
                                        AskUserReply::Reply { text } => {
                                            self.emit_trace(TraceEvent::UserDecision {
                                                timestamp_ms: now_timestamp_ms(),
                                                turn,
                                                kind: "ask_user".to_string(),
                                                decision: "reply".to_string(),
                                                detail: Some(crate::sanitize_untrusted_text(
                                                    &text, 160,
                                                )),
                                            });
                                            run_state.on_user_clarification(question.clone(), text);
                                            actions_since_ask = Some(0);
                                            anti_ping_pong_used = false;
                                            break;
                                        }
                                        AskUserReply::ResumedAfterManualAction => {
                                            self.emit_trace(TraceEvent::UserDecision {
                                                timestamp_ms: now_timestamp_ms(),
                                                turn,
                                                kind: "ask_user".to_string(),
                                                decision: "resumed_after_manual_action".to_string(),
                                                detail: None,
                                            });
                                            run_state.on_user_clarification(
                                                question.clone(),
                                                "User adjusted the screen manually",
                                            );
                                            actions_since_ask = Some(0);
                                            anti_ping_pong_used = false;
                                            break;
                                        }
                                        AskUserReply::Cancel => {
                                            self.emit_trace(TraceEvent::UserDecision {
                                                timestamp_ms: now_timestamp_ms(),
                                                turn,
                                                kind: "ask_user".to_string(),
                                                decision: "cancel".to_string(),
                                                detail: None,
                                            });
                                            run_state.phase = RunPhase::Aborted;
                                            done_summary = Some("Cancelled by user".into());
                                            finished = true;
                                            break;
                                        }
                                    }
                                } else {
                                    done_summary = Some(question.clone());
                                    finished = true;
                                    break;
                                }
                            }

                            let step_started = Instant::now();
                            let needs_pre = action_needs_pre_frame(&action);
                            let mut skip_settle = matches!(
                                &action,
                                Action::Hotkey { .. }
                                    | Action::TypeText {
                                        press_enter: false,
                                        ..
                                    }
                            ) && !rx.is_empty();
                            // Disarm replan_watch across our own action + settle so self-inflicted
                            // screen mutations never trigger a false StalePlanAborted.
                            watch_armed = false;
                            let action = if let Some(layout) = multi_surface_layout.as_ref() {
                                if let Some(sref) = extract_action_surface_ref(&action)
                                    && let Some(entry) = layout.resolve(Some(sref))
                                {
                                    last_acted_surface_id = Some(entry.os_id.clone());
                                    if matches!(
                                        action,
                                        Action::Click { .. }
                                            | Action::A11yInvoke { .. }
                                            | Action::A11ySetValue { .. }
                                    ) && matches!(
                                        &turn_scope,
                                        ExecutionScope::Windows {
                                            allow_focus_fallback: false,
                                            ..
                                        }
                                    ) && cached_a11y_window_id.as_deref()
                                        != Some(entry.os_id.as_str())
                                    {
                                        let _ = tokio::time::timeout(
                                            A11Y_READ_TIMEOUT,
                                            self.backend.read_a11y_for_window(&entry.os_id),
                                        )
                                        .await;
                                        cached_a11y_window_id = Some(entry.os_id.clone());
                                    }
                                }
                                translate_action_from_multi_surface(layout, action)
                            } else if let Some(layout) = composite_layout.as_ref() {
                                translate_action_from_composite(layout, action)
                            } else if let Some(mon) = single_monitor.as_ref()
                                && matches!(action, Action::Annotate { .. })
                                && let Some((obs_w, obs_h)) = frame_dims
                            {
                                translate_single_monitor_annotate(action, mon, obs_w, obs_h)
                            } else {
                                action
                            };
                            let app_generation = match &action {
                                Action::AxpInvoke { app_id, .. } => frozen_app_generations
                                    .get(&app_id.trim().to_ascii_lowercase())
                                    .copied(),
                                _ => None,
                            };
                            let turn_preconditions = build_turn_preconditions(
                                &turn_scope,
                                active_win.as_ref(),
                                modal_detected,
                                frozen_turn_obs.clone(),
                                app_generation,
                            );
                            let (exec, _exec_outcome) = match self
                                .run_step_with_preconditions(
                                    turn,
                                    action,
                                    ProposalOrigin::Planner,
                                    turn_preconditions,
                                    &approve_all,
                                    &mut expected_cursor,
                                    &takeover,
                                    &mut last_targeted_editable_node_id,
                                    StepSafetyInput {
                                        step: step_counter,
                                        skip_settle,
                                        prompt_context: trimmed,
                                        raw_a11y: raw_a11y.as_ref(),
                                        compact_a11y: compact_a11y.as_ref(),
                                        active_window: active_win.as_ref(),
                                        modal_detected,
                                        recent_copy_window: &mut recent_copy_window,
                                        recent_typed_in_shell: (!run_state
                                            .recent_typed_in_shell
                                            .is_empty())
                                        .then_some(run_state.recent_typed_in_shell.as_str()),
                                        user_clarifications: &run_state.user_clarifications,
                                        monitor: monitor.as_ref(),
                                        reused_pre_frame: if needs_pre && !skip_settle {
                                            last_post_frame.take().map(|a| {
                                                Arc::try_unwrap(a).unwrap_or_else(|shared| {
                                                    shared.as_ref().clone()
                                                })
                                            })
                                        } else {
                                            None
                                        },
                                        ocr_candidates: &candidates,
                                        display: turn_display.as_ref(),
                                        monitor_id: resolved_monitor_id.as_deref(),
                                    },
                                )
                                .await
                            {
                                Ok(res) => res,
                                Err(GlideError::Cancelled) if preserved_in_turn => {
                                    break;
                                }
                                Err(err) => return Err(err),
                            };
                            if exec.step.executed
                                || matches!(exec.outcome, ActionOutcome::UnknownEffect { .. })
                            {
                                preserved_in_turn = true;
                            }
                            if let Some(c) = exec.changed {
                                turn_changed = Some(turn_changed.unwrap_or(false) || c);
                            }
                            if let Some(r) = exec.changed_ratio {
                                turn_changed_ratio =
                                    Some(turn_changed_ratio.map_or(r, |prev| prev.max(r)));
                            }
                            if let Some(pf) = exec.post_frame {
                                last_post_frame = Some(Arc::new(pf));
                            }
                            let step = exec.step;
                            if step.executed
                                && crate::safety::is_terminal_window(&SafetyContext {
                                    active_window_title: active_win
                                        .as_ref()
                                        .map(|w| w.title.as_str()),
                                    active_window_app: active_win
                                        .as_ref()
                                        .and_then(|w| w.app_name.as_deref()),
                                    ..SafetyContext::default()
                                })
                            {
                                match &step.action {
                                    Action::TypeText { text, press_enter } => {
                                        run_state.push_typed_in_shell(text, *press_enter);
                                    }
                                    Action::A11ySetValue { text, .. } => {
                                        run_state.push_typed_in_shell(text, false);
                                    }
                                    _ => {}
                                }
                            }
                            let out_preview =
                                crate::safety::sanitize_untrusted_text(&step.output, 100);
                            history.push(format!("{} => {out_preview}", step.description));
                            if history.len() > 20 {
                                history.remove(0);
                            }
                            on_event(&RunEvent::StepCompleted(step.clone()));
                            let step_action = step.action.clone();
                            let step_risk = step.safety.risk;
                            let step_block_kind = step.safety.block_kind;
                            let step_executed = step.executed;
                            if step_executed && matches!(&step_action, Action::Annotate { .. }) {
                                run_state.active_directive = None;
                                guide_replans = 0;
                            }
                            steps.push(step);

                            if exec.changed == Some(true) {
                                repeat_obs_hash = repeat_obs_hash.wrapping_add(1);
                            }
                            let (fw, fh) = frame_dims.unwrap_or((1280, 720));
                            let post_win = self.backend.active_window().await.ok().flatten();
                            let post_struct_hash = compute_structural_hash(
                                last_post_frame.as_deref(),
                                post_win.as_ref(),
                                a11y_count,
                            );
                            let obs_hash = post_struct_hash.unwrap_or(repeat_obs_hash);
                            let window_changed = match (&active_win, &post_win) {
                                (Some(a), Some(b)) => window_identity_changed(a, b),
                                _ => false,
                            };

                            let step_outcome = match &exec.outcome {
                                ActionOutcome::Succeeded { changed, .. } => {
                                    if *changed == Some(false) {
                                        StepOutcomeKind::NoOp
                                    } else {
                                        StepOutcomeKind::Succeeded
                                    }
                                }
                                ActionOutcome::Rejected { .. } => StepOutcomeKind::Denied,
                                ActionOutcome::Failed { .. }
                                | ActionOutcome::UnknownEffect { .. }
                                | ActionOutcome::PreconditionChanged { .. }
                                | ActionOutcome::Cancelled { .. } => StepOutcomeKind::Failed,
                            };
                            if matches!(
                                exec.outcome,
                                ActionOutcome::Failed { .. }
                                    | ActionOutcome::UnknownEffect { .. }
                                    | ActionOutcome::PreconditionChanged { .. }
                            ) {
                                skip_settle = false;
                            }
                            let step_dsl = format_action_human(&step_action, exec.target.as_ref());
                            if step_executed && let Some(count) = actions_since_ask.as_mut() {
                                *count += 1;
                                if *count > 0 {
                                    anti_ping_pong_used = false;
                                }
                            }
                            self.emit_trace(TraceEvent::ActionExecuted {
                                turn,
                                step: step_counter,
                                dsl: step_dsl.clone(),
                                outcome: step_outcome,
                                patch_changed: exec.changed,
                                patch_delta: exec.changed_ratio,
                                latency_ms: step_started.elapsed().as_millis() as u64,
                                timestamp_ms: now_timestamp_ms(),
                            });
                            if step_executed {
                                turn_executed_count += 1;
                            }
                            if step_outcome != StepOutcomeKind::Succeeded
                                || !is_semantic_text_action(&step_action)
                            {
                                turn_all_actions_clean = false;
                            }
                            run_state.record_step(JournalEntry {
                                step: steps.len(),
                                turn,
                                action_dsl: step_dsl,
                                target_summary: None,
                                risk: step_risk,
                                structural_hash_before: last_structural_hash,
                                structural_hash_after: post_struct_hash,
                                patch_changed: exec.changed,
                                patch_delta: exec.changed_ratio,
                                window_before: active_win
                                    .as_ref()
                                    .map(|w| crate::safety::sanitize_untrusted_text(&w.title, 120)),
                                window_after: post_win
                                    .as_ref()
                                    .map(|w| crate::safety::sanitize_untrusted_text(&w.title, 120)),
                                latency_ms: step_started.elapsed().as_millis() as u64,
                                outcome: step_outcome,
                            });
                            let pre_step_struct_hash = last_structural_hash;
                            if let Some(pw) = post_win.as_ref() {
                                prev_window_info = Some(pw.clone());
                                active_win = Some(pw.clone());
                            }
                            if step_executed && may_move_focus(&step_action) {
                                self.observe_focus_again(active_win.as_ref(), &mut frozen_turn_obs)
                                    .await;
                            }
                            last_structural_hash = post_struct_hash;
                            last_mutation_at = Some(Instant::now());

                            if step_block_kind == Some(SafetyBlockKind::GuideMutationForbidden) {
                                let blocked_output =
                                    steps.last().map(|s| s.output.as_str()).unwrap_or_default();
                                let action_key = crate::state::normalized_action_key(&step_action);
                                run_state.record_dead_end(
                                    action_key,
                                    pre_step_struct_hash,
                                    blocked_output,
                                );
                                if guide_replans < MAX_GUIDE_REPLANS {
                                    guide_replans += 1;
                                    run_state.active_directive = Some(crate::CoachDirective {
                                        level: crate::RecoveryLevel::L1Nudge,
                                        reason: "guide_mutation_forbidden".into(),
                                        constraint: "Guide mode is read-only. You MUST NOT mutate the desktop. Emit annotate or clear_annotations to show the user where to act, or done/ask_user.".into(),
                                        bump_thinking: false,
                                    });
                                    self.emit_trace(TraceEvent::SupervisorDecision {
                                        turn,
                                        kind: "replan".to_string(),
                                        level: run_state.recovery_level,
                                        reason: format!("guide_mutation_forbidden ({guide_replans}/{MAX_GUIDE_REPLANS})"),
                                        timestamp_ms: now_timestamp_ms(),
                                    });
                                } else {
                                    run_state.phase = RunPhase::Aborted;
                                    self.emit_trace(TraceEvent::SupervisorDecision {
                                        turn,
                                        kind: "abort".to_string(),
                                        level: run_state.recovery_level,
                                        reason: "guide_mutation_replan_limit_reached".to_string(),
                                        timestamp_ms: now_timestamp_ms(),
                                    });
                                    done_summary = Some("Guide mode stopped: planner attempted mutations repeatedly instead of emitting annotations.".into());
                                    finished = true;
                                }
                                break;
                            }

                            match &exec.outcome {
                                ActionOutcome::PreconditionChanged { reason } => {
                                    self.emit_trace(TraceEvent::SupervisorDecision {
                                        turn,
                                        kind: "precondition_changed".to_string(),
                                        level: run_state.recovery_level,
                                        reason: reason.clone(),
                                        timestamp_ms: now_timestamp_ms(),
                                    });
                                    break;
                                }
                                ActionOutcome::UnknownEffect { reason, .. } => {
                                    if exec_stop_flag.load(Ordering::Acquire)
                                        || self.cancel_signal.is_cancelled()
                                    {
                                        self.emit_trace(TraceEvent::SupervisorDecision {
                                            turn,
                                            kind: "unknown_effect_reconcile".to_string(),
                                            level: run_state.recovery_level,
                                            reason: reason.clone(),
                                            timestamp_ms: now_timestamp_ms(),
                                        });
                                        run_state.phase = RunPhase::AwaitingUser;
                                        done_summary = Some(format!(
                                            "Stopped for reconciliation after uncertain action effect: {reason}"
                                        ));
                                        finished = true;
                                        break;
                                    }
                                    if let Some(summary) = self
                                        .handle_unknown_effect_reconcile(
                                            turn,
                                            step_counter,
                                            reason,
                                            &mut run_state,
                                            monitor.as_ref(),
                                            terminal_cancel_reason,
                                            &mut on_event,
                                        )
                                        .await?
                                    {
                                        done_summary = Some(summary);
                                        finished = true;
                                    } else {
                                        actions_since_ask = Some(0);
                                        anti_ping_pong_used = false;
                                    }
                                    break;
                                }
                                ActionOutcome::Failed { reason } => {
                                    let action_key =
                                        crate::state::normalized_action_key(&step_action);
                                    run_state.record_dead_end(
                                        action_key,
                                        pre_step_struct_hash,
                                        reason,
                                    );
                                    let dir = crate::CoachDirective {
                                        level: crate::RecoveryLevel::L1Nudge,
                                        reason: reason.clone(),
                                        constraint: "Previous action failed with invalid or unsupported input; choose a different valid action.".into(),
                                        bump_thinking: false,
                                    };
                                    run_state.active_directive = Some(dir);
                                    break;
                                }
                                ActionOutcome::Succeeded { .. }
                                | ActionOutcome::Rejected { .. }
                                | ActionOutcome::Cancelled { .. } => {}
                            }

                            if exec_stop_flag.load(Ordering::Acquire)
                                || self.cancel_signal.is_cancelled()
                            {
                                if preserved_in_turn {
                                    finished = true;
                                }
                                break;
                            }

                            let cand = action_to_candidate(&step_action);
                            let remaining_in_batch = !rx.is_empty();
                            if !skip_settle {
                                match supervisor.evaluate_step(
                                    &mut run_state,
                                    &SupervisorStepInput {
                                        action: &step_action,
                                        action_candidate: cand.as_ref(),
                                        frame_dims: (fw, fh),
                                        obs_hash,
                                        structural_hash: post_struct_hash,
                                        patch_changed: exec.changed,
                                        window_changed,
                                        target_editable: exec.target_editable,
                                        remaining_in_batch,
                                    },
                                ) {
                                    SupervisorOutcome::Continue => {}
                                    SupervisorOutcome::FlushBatch { .. } => {
                                        run_state.phase = RunPhase::Recovering;
                                        self.emit_trace(TraceEvent::SupervisorDecision {
                                            turn,
                                            kind: "flush_batch".to_string(),
                                            level: run_state.recovery_level,
                                            reason: "flushing remaining batch".to_string(),
                                            timestamp_ms: now_timestamp_ms(),
                                        });
                                        self.emit_trace(TraceEvent::PhaseChanged {
                                            turn,
                                            phase: run_state.phase,
                                            recovery_level: run_state.recovery_level,
                                            timestamp_ms: now_timestamp_ms(),
                                        });
                                        break;
                                    }
                                    SupervisorOutcome::Replan(reason) => {
                                        run_state.phase = RunPhase::Recovering;
                                        self.emit_trace(TraceEvent::SupervisorDecision {
                                            turn,
                                            kind: "replan".to_string(),
                                            level: run_state.recovery_level,
                                            reason: reason.reason,
                                            timestamp_ms: now_timestamp_ms(),
                                        });
                                        self.emit_trace(TraceEvent::PhaseChanged {
                                            turn,
                                            phase: run_state.phase,
                                            recovery_level: run_state.recovery_level,
                                            timestamp_ms: now_timestamp_ms(),
                                        });
                                        break;
                                    }
                                    SupervisorOutcome::AskUser {
                                        question,
                                        diagnosis,
                                    } => {
                                        self.emit_trace(TraceEvent::SupervisorDecision {
                                            turn,
                                            kind: "ask_user".to_string(),
                                            level: run_state.recovery_level,
                                            reason: diagnosis.clone(),
                                            timestamp_ms: now_timestamp_ms(),
                                        });
                                        if let Some(handler) = &self.ask_user_handler {
                                            run_state.phase = RunPhase::AwaitingUser;
                                            self.emit_trace(TraceEvent::PhaseChanged {
                                                turn,
                                                phase: run_state.phase,
                                                recovery_level: run_state.recovery_level,
                                                timestamp_ms: now_timestamp_ms(),
                                            });
                                            let req = AskUserRequest {
                                                id: format!("ask-{turn}-{count}"),
                                                question: question.clone(),
                                                diagnosis: Some(diagnosis),
                                                turn,
                                            };
                                            let reply = self
                                                .await_ask_user(
                                                    handler.as_ref(),
                                                    &req,
                                                    turn,
                                                    monitor.as_ref(),
                                                    terminal_cancel_reason,
                                                    &mut on_event,
                                                )
                                                .await;
                                            match reply? {
                                                AskUserReply::Reply { text } => {
                                                    self.emit_trace(TraceEvent::UserDecision {
                                                        timestamp_ms: now_timestamp_ms(),
                                                        turn,
                                                        kind: "ask_user".to_string(),
                                                        decision: "reply".to_string(),
                                                        detail: Some(
                                                            crate::sanitize_untrusted_text(
                                                                &text, 160,
                                                            ),
                                                        ),
                                                    });
                                                    run_state.on_user_clarification(question, text);
                                                    actions_since_ask = Some(0);
                                                    anti_ping_pong_used = false;
                                                    break;
                                                }
                                                AskUserReply::ResumedAfterManualAction => {
                                                    self.emit_trace(TraceEvent::UserDecision {
                                                        timestamp_ms: now_timestamp_ms(),
                                                        turn,
                                                        kind: "ask_user".to_string(),
                                                        decision: "resumed_after_manual_action"
                                                            .to_string(),
                                                        detail: None,
                                                    });
                                                    run_state.on_user_clarification(
                                                        question,
                                                        "User adjusted the screen manually",
                                                    );
                                                    actions_since_ask = Some(0);
                                                    anti_ping_pong_used = false;
                                                    break;
                                                }
                                                AskUserReply::Cancel => {
                                                    self.emit_trace(TraceEvent::UserDecision {
                                                        timestamp_ms: now_timestamp_ms(),
                                                        turn,
                                                        kind: "ask_user".to_string(),
                                                        decision: "cancel".to_string(),
                                                        detail: None,
                                                    });
                                                    run_state.phase = RunPhase::Aborted;
                                                    done_summary = Some("Cancelled by user".into());
                                                    finished = true;
                                                    break;
                                                }
                                            }
                                        } else {
                                            run_state.phase = RunPhase::AwaitingUser;
                                            done_summary = Some(question);
                                            finished = true;
                                            break;
                                        }
                                    }
                                    SupervisorOutcome::Abort { reason } => {
                                        run_state.phase = RunPhase::Aborted;
                                        self.emit_trace(TraceEvent::SupervisorDecision {
                                            turn,
                                            kind: "abort".to_string(),
                                            level: run_state.recovery_level,
                                            reason: reason.clone(),
                                            timestamp_ms: now_timestamp_ms(),
                                        });
                                        self.emit_trace(TraceEvent::PhaseChanged {
                                            turn,
                                            phase: run_state.phase,
                                            recovery_level: run_state.recovery_level,
                                            timestamp_ms: now_timestamp_ms(),
                                        });
                                        done_summary = Some(format!("Stopped: {reason}"));
                                        finished = true;
                                        break;
                                    }
                                }
                            }
                            if step_executed {
                                consecutive_stale_aborts = 0;
                            }
                            if let Some(hub) = self.screen_hub.as_ref() {
                                let st = hub.latest();
                                watch_win_id = st.active_window_id;
                                watch_frame_seq = st.frame_seq;
                                if let Some(hrx) = hub_rx.as_mut() {
                                    hrx.mark_unchanged();
                                }
                                watch_armed = !Self::is_background_window_for(&turn_scope)
                                    && !is_multi_surface
                                    && !matches!(
                                        self.mode,
                                        ExecutionMode::DryRun | ExecutionMode::Guide
                                    )
                                    && consecutive_stale_aborts < 3;
                            }
                        }
                        Ok::<bool, GlideError>(preserved_in_turn)
                    };
                    let (exec_res, cancel_requested, mut deferred_plan_err) = {
                        tokio::pin!(plan_fut);
                        tokio::pin!(exec_fut);
                        let mut plan_done = false;
                        let mut cancel_requested = self.cancel_signal.is_cancelled();
                        let mut deferred_plan_err: Option<GlideError> = None;
                        let exec_res = loop {
                            tokio::select! {
                                biased;
                                _ = self.cancel_signal.cancelled(), if !cancel_requested => {
                                    cancel_requested = true;
                                    plan_done = true;
                                    stop_dispatch_flag.store(true, Ordering::Release);
                                    stop_dispatch_notify.notify_waiters();
                                }
                                res = &mut plan_fut, if !plan_done => {
                                    if let Err(err) = res {
                                        deferred_plan_err = Some(err);
                                        stop_dispatch_flag.store(true, Ordering::Release);
                                        stop_dispatch_notify.notify_waiters();
                                        if !self.phase_tracker.is_dispatching_or_later() {
                                            self.cancel_signal.cancel();
                                        }
                                    }
                                    plan_done = true;
                                }
                                res = &mut exec_fut => {
                                    break res;
                                }
                                Some(Ok(())) = async {
                                    match takeover_rx.as_mut() {
                                        Some(rx) => Some(rx.changed().await),
                                        None => std::future::pending().await,
                                    }
                                }, if !cancel_requested => {
                                    if monitor.as_ref().and_then(|m| m.latest()).is_some() {
                                        takeover.store(true, Ordering::Relaxed);
                                        self.cancel_signal.cancel();
                                        cancel_requested = true;
                                        plan_done = true;
                                        stop_dispatch_flag.store(true, Ordering::Release);
                                        stop_dispatch_notify.notify_waiters();
                                    }
                                }
                            }
                        };
                        (exec_res, cancel_requested, deferred_plan_err)
                    };
                    if cancel_requested || self.cancel_signal.is_cancelled() {
                        let _ = self.backend.release_all_inputs().await;
                    }
                    match exec_res {
                        Ok(true) => {
                            let had_plan_err = deferred_plan_err.is_some();
                            if done_summary.is_none() {
                                if let Some(err) = deferred_plan_err.take() {
                                    done_summary =
                                        Some(format!("Stopped after planner error: {err}"));
                                } else if cancel_requested || self.cancel_signal.is_cancelled() {
                                    done_summary = Some("Cancelled by user".into());
                                }
                            }
                            if had_plan_err || cancel_requested || self.cancel_signal.is_cancelled()
                            {
                                if takeover.load(Ordering::Relaxed) {
                                    on_event(&RunEvent::Interrupted {
                                        reason: "user takeover".into(),
                                    });
                                }
                                finished = true;
                            }
                            Ok(())
                        }
                        Ok(false) => {
                            if let Some(err) = deferred_plan_err {
                                Err(err)
                            } else if cancel_requested || self.cancel_signal.is_cancelled() {
                                Err(GlideError::Cancelled)
                            } else {
                                Ok(())
                            }
                        }
                        Err(err) => Err(err),
                    }
                };
                if let Err(err) = inner_res {
                    if matches!(err, GlideError::Cancelled) {
                        let _ = self.backend.release_all_inputs().await;
                        if takeover.load(Ordering::Relaxed) {
                            on_event(&RunEvent::Interrupted {
                                reason: "user takeover".into(),
                            });
                        }
                    }
                    return Err(err);
                }
                let latency_ms = started.elapsed().as_millis() as u64;

                if let Some(logger) = &self.trajectory_logger {
                    let _ = logger.append(&TrajectoryRecord {
                        step: turn as u64,
                        goal: trimmed.to_string(),
                        frame_hash,
                        frame_dims,
                        candidates,
                        chosen_id: None,
                        tier: ExecutionTier::Tier2Escalate,
                        escalated: true,
                        changed: turn_changed,
                        changed_ratio: turn_changed_ratio,
                        latency_ms,
                    });
                }

                on_event(&RunEvent::Planned {
                    turn,
                    source: format!("{}:{turn_model}", turn_planner.id()),
                    count,
                });

                if count == 0 && !stale_aborted {
                    break;
                }
            }

            prev_turn_a11y_clean = run_state.recovery_level == RecoveryLevel::L0Healthy
                && turn_executed_count > 0
                && turn_all_actions_clean;

            if finished || self.mode == ExecutionMode::DryRun {
                break;
            }
        }

        if !matches!(run_state.phase, RunPhase::Aborted | RunPhase::AwaitingUser) {
            run_state.phase = RunPhase::Done;
            self.emit_trace(TraceEvent::PhaseChanged {
                turn: turns_completed,
                phase: run_state.phase,
                recovery_level: run_state.recovery_level,
                timestamp_ms: now_timestamp_ms(),
            });
        }
        let step_descriptions: Vec<String> = steps
            .iter()
            .map(|s| crate::session::describe_action_redacted(&s.action))
            .collect();
        let turn_outcome = if run_state.phase == RunPhase::Aborted
            || done_summary.as_deref() == Some("Cancelled by user")
        {
            crate::session::TurnOutcome::Cancelled
        } else {
            crate::session::TurnOutcome::Completed
        };
        self.record_session_turn(
            trimmed,
            done_summary.clone(),
            step_descriptions,
            input_source,
            turn_outcome,
        )
        .await;

        on_event(&RunEvent::Finished {
            turns: turns_completed,
            summary: done_summary.clone(),
        });

        Ok(RunOutcome {
            prompt: trimmed.to_string(),
            source,
            mode: self.mode,
            backend: self.backend.label().to_string(),
            turns: turns_completed,
            done_summary,
            steps,
        })
    }

    pub(super) async fn record_session_turn(
        &self,
        prompt: &str,
        assistant_reply: Option<String>,
        actions: Vec<String>,
        source: crate::session::InputSource,
        outcome: crate::session::TurnOutcome,
    ) {
        let Some(session) = &self.session else {
            return;
        };
        let active_app = self
            .backend
            .active_window()
            .await
            .ok()
            .flatten()
            .and_then(|w| {
                w.app_name.or_else(|| {
                    let t = w.title.trim();
                    if t.is_empty() {
                        None
                    } else {
                        Some(t.to_string())
                    }
                })
            });
        if let Ok(mut guard) = session.lock() {
            guard.record_turn_with_meta(
                prompt.to_string(),
                assistant_reply,
                actions,
                active_app,
                source,
                outcome,
            );
        }
    }

    async fn try_run_instant_fast_path<F>(
        &self,
        trimmed: &str,
        input_source: crate::session::InputSource,
        initial_scope: &ExecutionScope,
        route: &crate::router::RouteDecision,
        turns_started: &AtomicUsize,
        on_event: &mut F,
    ) -> GlideResult<Option<RunOutcome>>
    where
        F: FnMut(&RunEvent),
    {
        if Self::is_background_window_for(initial_scope) || route.tier != RouteTier::Rule {
            return Ok(None);
        }
        let Some(instant_action) = route.instant_action.clone() else {
            return Ok(None);
        };
        if self.mode == ExecutionMode::Guide && is_mutating_action(&instant_action) {
            return Ok(None);
        }

        turns_started.fetch_add(1, Ordering::Relaxed);
        self.emit_trace(TraceEvent::TurnStarted {
            turn: 1,
            structural_hash: None,
            timestamp_ms: now_timestamp_ms(),
        });
        let source = "instant (tier0)".to_string();
        on_event(&RunEvent::Planned {
            turn: 1,
            source: source.clone(),
            count: 1,
        });
        self.emit_trace(TraceEvent::PhaseChanged {
            turn: 1,
            phase: RunPhase::Executing,
            recovery_level: RecoveryLevel::L0Healthy,
            timestamp_ms: now_timestamp_ms(),
        });
        self.emit_trace(TraceEvent::ActionPlanned {
            turn: 1,
            step: 1,
            dsl: format_action_dsl(&instant_action),
            timestamp_ms: now_timestamp_ms(),
        });
        let approve_all = AtomicBool::new(false);
        let mut expected_cursor: Option<(i32, i32)> = None;
        let takeover = AtomicBool::new(false);
        let mut recent_copy_window: Option<String> = None;
        let mut last_targeted_editable_node_id: Option<String> = None;
        let step_started = Instant::now();
        let exec = self
            .run_step(
                1,
                instant_action,
                &approve_all,
                &mut expected_cursor,
                &takeover,
                &mut last_targeted_editable_node_id,
                initial_scope,
                StepSafetyInput {
                    step: 1,
                    skip_settle: true,
                    prompt_context: trimmed,
                    raw_a11y: None,
                    compact_a11y: None,
                    active_window: None,
                    modal_detected: false,
                    recent_copy_window: &mut recent_copy_window,
                    recent_typed_in_shell: None,
                    user_clarifications: &[],
                    monitor: None,
                    reused_pre_frame: None,
                    ocr_candidates: &[],
                    display: None,
                    monitor_id: if self.scope_override.is_none() {
                        self.config.monitor_id.as_deref()
                    } else {
                        None
                    },
                },
            )
            .await?;
        let step_outcome = if !exec.step.executed {
            StepOutcomeKind::Denied
        } else if exec.changed == Some(false) {
            StepOutcomeKind::NoOp
        } else {
            StepOutcomeKind::Succeeded
        };
        self.emit_trace(TraceEvent::ActionExecuted {
            turn: 1,
            step: 1,
            dsl: format_action_human(&exec.step.action, exec.target.as_ref()),
            outcome: step_outcome,
            patch_changed: exec.changed,
            patch_delta: exec.changed_ratio,
            latency_ms: step_started.elapsed().as_millis() as u64,
            timestamp_ms: now_timestamp_ms(),
        });
        let step = exec.step;
        on_event(&RunEvent::StepCompleted(step.clone()));
        self.record_session_turn(
            trimmed,
            None,
            vec![crate::session::describe_action_redacted(&step.action)],
            input_source,
            crate::session::TurnOutcome::Completed,
        )
        .await;
        self.emit_trace(TraceEvent::PhaseChanged {
            turn: 1,
            phase: RunPhase::Done,
            recovery_level: RecoveryLevel::L0Healthy,
            timestamp_ms: now_timestamp_ms(),
        });
        on_event(&RunEvent::Finished {
            turns: 1,
            summary: None,
        });
        Ok(Some(RunOutcome {
            prompt: trimmed.to_string(),
            source,
            mode: self.mode,
            backend: self.backend.label().to_string(),
            turns: 1,
            done_summary: None,
            steps: vec![step],
        }))
    }

    async fn init_ocr_engine(&self) -> Option<Arc<dyn OcrEngine>> {
        match &self.ocr {
            OcrSlot::Uninitialized => tokio::task::spawn_blocking(default_ocr_engine_from_env)
                .await
                .ok()
                .flatten(),
            OcrSlot::Ready(engine) => engine.clone(),
        }
    }

    fn resolve_run_planner(
        &self,
        route: &crate::router::RouteDecision,
        providers_cfg_once: Option<&crate::config::ProvidersConfig>,
    ) -> GlideResult<(Arc<dyn crate::provider::Planner>, String, &'static str)> {
        let system1_resolved = if route.tier == RouteTier::System1 {
            self.config
                .system1_provider
                .as_deref()
                .and_then(|id| ProviderSpec::parse(id).ok())
                .filter(|spec| {
                    self.ensure_provider_allowed(spec, providers_cfg_once)
                        .is_ok()
                })
                .and_then(|spec| self.planners.resolve(&spec).ok())
        } else {
            None
        };
        if let Some((p, m)) = system1_resolved {
            Ok((p, m, "system1"))
        } else {
            self.ensure_provider_allowed(&self.provider, providers_cfg_once)?;
            let (p, m) = self.planners.resolve(&self.provider)?;
            Ok((p, m, "provider"))
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn handle_unknown_effect_reconcile<F>(
        &self,
        turn: usize,
        step_counter: usize,
        reason: &str,
        run_state: &mut RunState,
        monitor: Option<&UserTakeoverMonitor>,
        terminal_cancel_reason: &mut Option<String>,
        on_event: &mut F,
    ) -> GlideResult<Option<String>>
    where
        F: FnMut(&RunEvent),
    {
        self.emit_trace(TraceEvent::SupervisorDecision {
            turn,
            kind: "unknown_effect_reconcile".to_string(),
            level: run_state.recovery_level,
            reason: reason.to_string(),
            timestamp_ms: now_timestamp_ms(),
        });
        let obs_note = if matches!(*self.backend, crate::backend::DesktopBackend::Demo) {
            "demo backend (no live observation)".to_string()
        } else {
            let win = self.backend.active_window().await.ok().flatten();
            let a11y_nodes = tokio::time::timeout(A11Y_READ_TIMEOUT, self.backend.read_a11y())
                .await
                .ok()
                .and_then(Result::ok)
                .map(|s| compact_a11y_snapshot(&s, A11yFilter::default()).nodes.len());
            let win_label = win
                .as_ref()
                .map(|w| crate::safety::sanitize_untrusted_text(&w.title, 80))
                .unwrap_or_else(|| "none".to_string());
            match a11y_nodes {
                Some(n) => format!("active_window={win_label}, a11y_nodes={n}"),
                None => format!("active_window={win_label}, a11y=unavailable"),
            }
        };
        if let Some(handler) = &self.ask_user_handler {
            run_state.phase = RunPhase::AwaitingUser;
            self.emit_trace(TraceEvent::PhaseChanged {
                turn,
                phase: run_state.phase,
                recovery_level: run_state.recovery_level,
                timestamp_ms: now_timestamp_ms(),
            });
            let question = format!(
                "An action had an uncertain effect ({reason}; observed: {obs_note}). Please check the screen and confirm how to proceed."
            );
            let req = AskUserRequest {
                id: format!("reconcile-{turn}-{step_counter}"),
                question: question.clone(),
                diagnosis: Some(obs_note),
                turn,
            };
            match self
                .await_ask_user(
                    handler.as_ref(),
                    &req,
                    turn,
                    monitor,
                    terminal_cancel_reason,
                    on_event,
                )
                .await?
            {
                AskUserReply::Reply { text } => {
                    self.emit_trace(TraceEvent::UserDecision {
                        timestamp_ms: now_timestamp_ms(),
                        turn,
                        kind: "unknown_effect_reconcile".to_string(),
                        decision: "reply".to_string(),
                        detail: Some(crate::sanitize_untrusted_text(&text, 160)),
                    });
                    run_state.on_user_clarification(question, text);
                    return Ok(None);
                }
                AskUserReply::ResumedAfterManualAction => {
                    self.emit_trace(TraceEvent::UserDecision {
                        timestamp_ms: now_timestamp_ms(),
                        turn,
                        kind: "unknown_effect_reconcile".to_string(),
                        decision: "resumed_after_manual_action".to_string(),
                        detail: None,
                    });
                    run_state
                        .on_user_clarification(question, "User reconciled the screen manually");
                    return Ok(None);
                }
                AskUserReply::Cancel => {
                    self.emit_trace(TraceEvent::UserDecision {
                        timestamp_ms: now_timestamp_ms(),
                        turn,
                        kind: "unknown_effect_reconcile".to_string(),
                        decision: "cancel".to_string(),
                        detail: None,
                    });
                    run_state.phase = RunPhase::Aborted;
                    return Ok(Some("Cancelled by user".into()));
                }
            }
        }
        run_state.phase = RunPhase::AwaitingUser;
        Ok(Some(format!(
            "Stopped for reconciliation after uncertain action effect: {reason}"
        )))
    }

    pub(super) fn snapshot_turn_observation(
        &self,
        frame_seq: u64,
        active_win: Option<&WindowInfo>,
        surface_id: Option<&str>,
        raw_a11y: Option<&axp_cu::A11ySnapshot>,
        modal_detected: bool,
    ) -> ObservationIdentity {
        if let Some(hub) = self.screen_hub.as_ref() {
            let hub_obs = hub.latest_observation_identity();
            if hub_obs.revision > 0 {
                return hub_obs;
            }
        }
        let mut layout_rects = Vec::new();
        let mut modal_bounds = Vec::new();
        let mut focused_node_id: Option<String> = None;
        let mut focused_role_or_name: Option<String> = None;
        let mut a11y_modal = false;
        if let Some(snap) = raw_a11y {
            for node in &snap.nodes {
                let rect = (node.w > 0 && node.h > 0).then_some(axp_cu::Rect {
                    x: node.x,
                    y: node.y,
                    width: node.w as u32,
                    height: node.h as u32,
                });
                if let Some(r) = rect {
                    layout_rects.push(r);
                }
                if matches!(
                    node.role.to_ascii_lowercase().as_str(),
                    "dialog" | "alertdialog"
                ) {
                    a11y_modal = true;
                    if let Some(r) = rect {
                        modal_bounds.push(r);
                    }
                }
                if node.focused && focused_node_id.is_none() {
                    focused_node_id = Some(format!(
                        "{}:{}:{},{},{}x{}",
                        node.role, node.name, node.x, node.y, node.w, node.h
                    ));
                    focused_role_or_name = Some(format!("{}:{}", node.role, node.name));
                }
            }
        }
        self.obs_tracker
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .update(
                frame_seq,
                active_win,
                surface_id,
                &layout_rects,
                focused_node_id.as_deref(),
                focused_role_or_name.as_deref(),
                &modal_bounds,
                modal_detected || a11y_modal,
            )
    }

    /// Ties the rest of the turn to the control that has the focus now. If it cannot be read, the
    /// turn stays tied to the control seen before, so text is refused rather than typed blindly.
    async fn observe_focus_again(
        &self,
        active_win: Option<&WindowInfo>,
        turn_obs: &mut ObservationIdentity,
    ) {
        let focused = tokio::time::timeout(FOCUSED_NODE_TIMEOUT, self.backend.focused_node()).await;
        let Ok(Ok(Some(node))) = focused else {
            return;
        };
        let node_id = format_focused_node_id(&node);
        let role_or_name = format!("{}:{}", node.role, node.name);
        let now = match self.screen_hub.as_ref() {
            Some(hub) => hub.observe_focus(active_win, &node_id, &role_or_name),
            None => self
                .obs_tracker
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .observe_focus(active_win, &node_id, &role_or_name),
        };
        turn_obs.focus_revision = now.focus_revision;
        turn_obs.focused_node_id = now.focused_node_id;
    }

    fn maybe_init_takeover_monitor(&self, scope: &ExecutionScope) -> Option<UserTakeoverMonitor> {
        let allow_focus_fallback = Self::background_scope_for(scope)
            .map(|(_, _, _, allow)| allow)
            .unwrap_or(false);
        if self.backend.is_native_os()
            && !(Self::is_background_window_for(scope) && !allow_focus_fallback)
        {
            UserTakeoverMonitor::start(Arc::clone(&self.backend), TakeoverConfig::default()).ok()
        } else {
            None
        }
    }
}

/// Steps after which another control may have the focus. Plain typing is not one of them.
fn may_move_focus(action: &Action) -> bool {
    match action {
        Action::TypeText { text, press_enter } => *press_enter || text.contains(['\t', '\n']),
        Action::Click { .. }
        | Action::Drag { .. }
        | Action::Hotkey { .. }
        | Action::A11yInvoke { .. }
        | Action::A11ySetValue { .. }
        | Action::AxpInvoke { .. }
        | Action::OpenTarget { .. } => true,
        _ => false,
    }
}

fn build_turn_preconditions(
    turn_scope: &ExecutionScope,
    active_win: Option<&WindowInfo>,
    modal_detected: bool,
    mut observation: ObservationIdentity,
    app_generation: Option<u64>,
) -> Preconditions {
    let pinned_window_id = match turn_scope {
        ExecutionScope::BackgroundWindow { window_id, .. } => Some(window_id.clone()),
        ExecutionScope::Windows { windows, .. } => windows.first().map(|w| w.window_id.clone()),
        ExecutionScope::FullDesktop
        | ExecutionScope::AllMonitors
        | ExecutionScope::Monitor { .. }
        | ExecutionScope::Monitors { .. } => None,
    };
    let is_background = matches!(
        turn_scope,
        ExecutionScope::BackgroundWindow { .. } | ExecutionScope::Windows { .. }
    );
    let expected_window_id = if is_background {
        None
    } else {
        active_win.and_then(|w| w.window_id.clone())
    };
    if app_generation.is_some() {
        observation.app_generation = app_generation;
    }
    Preconditions {
        expected_frame_seq: None,
        expected_window_id,
        pinned_window_id,
        execution_scope: turn_scope.clone(),
        require_no_modal: !modal_detected,
        observation: Some(observation),
    }
}
