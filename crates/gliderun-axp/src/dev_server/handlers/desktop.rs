//! Desktop automation control-plane tool handlers (`run`, `observe`, `act`, `annotate`, `stop`, `status`, `confirm`, `ask_user`, `monitors`).

use std::net::SocketAddr;
use std::sync::Arc;

use axp_core::{CapToken, InProcessFuture, InProcessProviderBuilder, InvocationContext};
use axp_cu::{A11yFilter, A11yReader, ScreenCapture, WindowManager, compact_a11y_snapshot};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use serde::Deserialize;
use serde_json::{Value, json};

use gliderun_core::backend::{BackendKind, DesktopBackend};
use gliderun_core::runner::{AskUserReply, ConfirmDecision, RunConfig};
use gliderun_types::ExecutionMode;
use gliderun_types::action::Action;
use gliderun_types::error::GlideError;

use super::super::mode_allowed;
use super::super::state::{
    DevServerState, RunExecParams, axp_exec_err, axp_invalid_params, execute_run, json_out,
    json_out_with_ctx, json_value_with_ctx,
};
use super::super::tools::{
    AskUserArgs, ConfirmArgs, RunArgs, parse_backend, parse_mode, tool_annotations,
};

pub(super) fn register(
    builder: InProcessProviderBuilder,
    state: Arc<DevServerState>,
    effective_max: ExecutionMode,
) -> InProcessProviderBuilder {
    let run_state = Arc::clone(&state);
    let observe_state = Arc::clone(&state);
    let act_state = Arc::clone(&state);
    let stop_state = Arc::clone(&state);
    let status_state = Arc::clone(&state);
    let confirm_state = Arc::clone(&state);
    let ask_state = Arc::clone(&state);

    builder
        .capability_with_meta(
            "gliderun.run",
            "Execute a desktop automation prompt with optional mode and backend",
            "run(prompt: string, mode?: string, provider?: string, backend?: string, monitor_id?: string, max_turns?: integer, l2_thinking_override?: string, fallback_provider?: string, yes?: bool, wait?: bool, use_session?: bool)",
            json!({
                "type": "object",
                "properties": {
                    "prompt": { "type": "string" },
                    "mode": { "type": "string", "enum": ["dry_run", "confirm", "guide", "live"] },
                    "provider": { "type": "string" },
                    "backend": { "type": "string", "enum": ["demo", "auto", "linux", "macos", "windows"] },
                    "monitor_id": { "type": "string" },
                    "window_id": { "type": "string" },
                    "allow_focus_fallback": { "type": "boolean" },
                    "max_turns": { "type": "integer", "minimum": 1 },
                    "l2_thinking_override": { "type": "string", "enum": ["off", "minimal", "low", "medium", "high", "default"] },
                    "fallback_provider": { "type": "string" },
                    "trust_policy": { "type": "object" },
                    "yes": { "type": "boolean" },
                    "wait": { "type": "boolean" },
                    "use_session": { "type": "boolean" },
                    "scripted": {
                        "type": "object",
                        "properties": {
                            "delay_ms": { "type": "integer", "minimum": 0 },
                            "turns": { "type": "array" },
                            "repeat_last": { "type": "boolean" },
                            "semantic_judge_mode": { "type": "string", "enum": ["confirm_strict", "safe"] }
                        },
                        "additionalProperties": false
                    },
                    "ask_user_timeout_ms": { "type": "integer", "minimum": 1 }
                },
                "required": ["prompt"],
                "additionalProperties": false
            }),
            None,
            Some(tool_annotations("gliderun.run")),
            move |args: &Value, ctx: InvocationContext| -> InProcessFuture<'_> {
                let state = Arc::clone(&run_state);
                let axp_session_id = ctx.session_id.0.clone();
                let axp_job_id = ctx.job_id.0.clone();
                Box::pin(async move {
                    let parsed: RunArgs = serde_json::from_value(args.clone())
                        .map_err(|e| axp_invalid_params(format!("invalid run args: {e}")))?;
                    let mode = parse_mode(parsed.mode.as_deref())?;
                    if !mode_allowed(effective_max, mode) {
                        return Err(axp_exec_err(format!(
                            "mode {mode:?} exceeds server max_mode {effective_max:?}"
                        )));
                    }
                    let backend_kind = parse_backend(parsed.backend.as_deref())?;
                    let run_id = format!(
                        "run-{}",
                        CapToken::generate()
                            .map(|t| t.expose().to_owned())
                            .unwrap_or_else(|_| "0".into())
                    );

                    {
                        let mut inner = state.inner.lock().unwrap_or_else(|e| e.into_inner());
                        if inner.status != "idle" {
                            return Err(axp_exec_err(format!(
                                "another run is already active (state={})",
                                inner.status
                            )));
                        }
                        inner.status = "running";
                        inner.status_rev += 1;
                        inner.run_id = Some(run_id.clone());
                        inner.last_error = None;
                    }

                    if parsed.wait {
                        let outcome = execute_run(
                            state,
                            RunExecParams {
                                run_id,
                                prompt: parsed.prompt,
                                mode,
                                provider: parsed.provider,
                                backend_kind,
                                monitor_id: parsed.monitor_id,
                                window_id: parsed.window_id,
                                allow_focus_fallback: parsed.allow_focus_fallback,
                                max_turns: parsed.max_turns,
                                l2_thinking_override: parsed.l2_thinking_override,
                                fallback_provider: parsed.fallback_provider,
                                ask_user_timeout_ms: parsed.ask_user_timeout_ms,
                                auto_yes: parsed.yes,
                                use_session: parsed.use_session,
                                scripted: parsed.scripted,
                                trust_policy: parsed.trust_policy,
                            },
                        )
                        .await
                        .map_err(axp_exec_err)?;
                        json_out_with_ctx(&outcome, &axp_session_id, &axp_job_id)
                    } else {
                        let bg_state = Arc::clone(&state);
                        let bg_run_id = run_id.clone();
                        tokio::spawn(async move {
                            let _ = execute_run(
                                bg_state,
                                RunExecParams {
                                    run_id: bg_run_id,
                                    prompt: parsed.prompt,
                                    mode,
                                    provider: parsed.provider,
                                    backend_kind,
                                    monitor_id: parsed.monitor_id,
                                    window_id: parsed.window_id,
                                    allow_focus_fallback: parsed.allow_focus_fallback,
                                    max_turns: parsed.max_turns,
                                    l2_thinking_override: parsed.l2_thinking_override,
                                    fallback_provider: parsed.fallback_provider,
                                    ask_user_timeout_ms: parsed.ask_user_timeout_ms,
                                    auto_yes: parsed.yes,
                                    use_session: parsed.use_session,
                                    scripted: parsed.scripted,
                                    trust_policy: parsed.trust_policy,
                                },
                            )
                            .await;
                        });
                        json_out_with_ctx(
                            &json!({
                                "started": true,
                                "run_id": run_id,
                            }),
                            &axp_session_id,
                            &axp_job_id,
                        )
                    }
                })
            },
        )
        .capability_with_meta(
            "gliderun.observe",
            "Observe the current desktop state without mutating input or invoking a planner",
            "observe(backend?: string, include_ocr?: bool, include_screenshot?: bool) -> ObservationSnapshot",
            json!({
                "type": "object",
                "properties": {
                    "backend": { "type": "string", "enum": ["demo", "auto", "linux", "macos", "windows"] },
                    "window_id": { "type": "string" },
                    "monitor_id": { "type": "string" },
                    "include_ocr": { "type": "boolean" },
                    "include_screenshot": { "type": "boolean" }
                },
                "additionalProperties": false
            }),
            None,
            Some(tool_annotations("gliderun.observe")),
            move |args: &Value, ctx: InvocationContext| -> InProcessFuture<'_> {
                let state = Arc::clone(&observe_state);
                let axp_session_id = ctx.session_id.0.clone();
                let axp_job_id = ctx.job_id.0.clone();
                Box::pin(async move {
                    #[derive(Deserialize, Default)]
                    struct ObserveArgs {
                        backend: Option<String>,
                        window_id: Option<String>,
                        monitor_id: Option<String>,
                        #[serde(default)]
                        include_ocr: bool,
                        #[serde(default)]
                        include_screenshot: bool,
                    }
                    let parsed: ObserveArgs = serde_json::from_value(args.clone())
                        .map_err(|e| axp_invalid_params(format!("invalid observe args: {e}")))?;
                    let backend_kind = parse_backend(parsed.backend.as_deref())?;
                    if backend_kind == BackendKind::Demo {
                        let screenshot_base64 = if parsed.include_screenshot {
                            let backend = DesktopBackend::Demo;
                            backend
                                .capture_screen()
                                .await
                                .ok()
                                .map(|shot| BASE64.encode(&shot.bytes))
                        } else {
                            None
                        };
                        let ocr_candidates: Option<Vec<Value>> = if parsed.include_ocr {
                            Some(Vec::new())
                        } else {
                            None
                        };
                        return json_out_with_ctx(
                            &json!({
                                "frame_seq": Value::Null,
                                "active_window": Value::Null,
                                "compact_a11y": Value::Null,
                                "scene_lines": Value::Null,
                                "modal_detected": false,
                                "ocr_candidates": ocr_candidates,
                                "screenshot_base64": screenshot_base64,
                            }),
                            &axp_session_id,
                            &axp_job_id,
                        );
                    }

                    let backend = DesktopBackend::resolve(backend_kind)
                        .map_err(|e| axp_exec_err(e.to_string()))?;
                    let is_demo = matches!(backend, DesktopBackend::Demo);
                    let is_all_monitors = parsed.monitor_id.as_deref().is_some_and(|m| {
                        let t = m.trim();
                        t.eq_ignore_ascii_case(gliderun_types::domain::ALL_MONITORS_SENTINEL)
                            || t.eq_ignore_ascii_case("all")
                    });
                    let hub = if is_demo
                        || parsed.window_id.is_some()
                        || parsed.monitor_id.is_some()
                    {
                        None
                    } else {
                        state.screen_hub_for_backend(backend_kind)
                    };
                    let frame_seq = hub.as_ref().map(|h| h.latest().frame_seq);
                    let active_window = if is_demo {
                        None
                    } else if let Some(win_id) = &parsed.window_id {
                        backend
                            .list_windows()
                            .await
                            .ok()
                            .and_then(|ws| {
                                ws.into_iter().find(|w| {
                                    axp_cu::window_id_matches(
                                        w.window_id.as_deref().unwrap_or(""),
                                        win_id,
                                    )
                                })
                            })
                    } else {
                        backend.active_window().await.ok().flatten()
                    };
                    let privacy = gliderun_providers::config::load_runtime_config(None)
                        .ok()
                        .flatten()
                        .unwrap_or_default()
                        .privacy;
                    let raw_a11y = if is_demo {
                        None
                    } else {
                        let a11y_res = if let Some(win_id) = &parsed.window_id {
                            tokio::time::timeout(
                                gliderun_core::runner::A11Y_READ_TIMEOUT,
                                backend.read_a11y_for_window(win_id),
                            )
                            .await
                        } else {
                            tokio::time::timeout(
                                gliderun_core::runner::A11Y_READ_TIMEOUT,
                                backend.read_a11y(),
                            )
                            .await
                        };
                        a11y_res.ok().and_then(Result::ok)
                    };
                    let compact_a11y = raw_a11y.clone().map(|mut raw| {
                        let _ = gliderun_core::secure_mask::redact_secure_a11y_snapshot(&mut raw);
                        compact_a11y_snapshot(
                            &raw,
                            A11yFilter {
                                interactive_only: true,
                                drop_empty_labels: true,
                                max_text_len: 120,
                                max_nodes: Some(120),
                            },
                        )
                    });
                    let raw_frame = hub
                        .as_ref()
                        .and_then(|h| h.latest().frame)
                        .map(|f| f.frame.as_ref().clone());
                    let scene_input = axp_cu::reactive::SceneInput {
                        frame: raw_frame.as_ref(),
                        active_window: active_window.as_ref(),
                        cursor: None,
                        dirty_rects: &[],
                    };
                    let scene = axp_cu::reactive::analyze_scene(
                        &scene_input,
                        Vec::new(),
                        &axp_cu::reactive::SceneConfig::default(),
                    );
                    let compact_scene = scene.to_compact_lines(8);
                    let scene_lines = if compact_scene.is_empty() {
                        None
                    } else {
                        Some(compact_scene)
                    };
                    let modal_detected = scene.modal_detected;
                    let mut masked_frame_for_ocr: Option<axp_cu::RawFrame> = None;
                    let screenshot_base64 = if parsed.include_screenshot {
                        let (focused_node, focused_probe_ok) = if is_demo {
                            (None, false)
                        } else if parsed.window_id.is_some() {
                            (
                                raw_a11y.as_ref().and_then(|a| a.focused_node().cloned()),
                                raw_a11y.is_some(),
                            )
                        } else if cfg!(target_os = "linux") && raw_a11y.is_some() {
                            (
                                raw_a11y.as_ref().and_then(|a| a.focused_node().cloned()),
                                true,
                            )
                        } else {
                            match tokio::time::timeout(
                                gliderun_core::runner::FOCUSED_NODE_TIMEOUT,
                                backend.focused_node(),
                            )
                            .await
                            {
                                Ok(Ok(node)) => (node, true),
                                _ => (None, false),
                            }
                        };
                        if !is_demo
                            && privacy.mask_secure_fields
                            && privacy.fail_closed_remote_frames
                        {
                            let decision = gliderun_core::secure_mask::evaluate_truncation_fail_closed(
                                &gliderun_core::secure_mask::TruncationContext {
                                    raw_a11y_present: raw_a11y.is_some(),
                                    raw_a11y_truncated: raw_a11y
                                        .as_ref()
                                        .is_some_and(|a| a.truncated),
                                    cdp_inspected: false,
                                    focused_probe_ok,
                                    focused_node: focused_node.as_ref(),
                                    active_window_title: active_window
                                        .as_ref()
                                        .map(|w| w.title.as_str()),
                                    active_window_app: active_window
                                        .as_ref()
                                        .and_then(|w| w.app_name.as_deref()),
                                    active_window_safe_for_degraded_a11y:
                                        gliderun_core::secure_mask::is_active_window_safe_for_degraded_a11y(
                                            active_window.as_ref(),
                                        ),
                                },
                            );
                            if let gliderun_core::secure_mask::TruncationDecision::FailClosed(reason) =
                                decision
                            {
                                return Err(axp_exec_err(format!(
                                    "screenshot withheld: {reason}"
                                )));
                            }
                        }
                        let mut composite_layout: Option<
                            gliderun_types::domain::CompositeMonitorLayout,
                        > = None;
                        let raw_shot_res = if let Some(win_id) = &parsed.window_id {
                            backend.capture_window_raw(win_id).await
                        } else if is_all_monitors {
                            match gliderun_core::runner::capture_all_monitors_composite(&backend, 2560).await
                            {
                                Ok((frame, layout)) => {
                                    composite_layout = Some(layout);
                                    Ok(Some(frame))
                                }
                                Err(e) => Err(axp_cu::CuError::Backend(e.to_string())),
                            }
                        } else if let Some(mon_id) = parsed.monitor_id.as_deref() {
                            backend.capture_monitor_raw(mon_id).await
                        } else {
                            backend.capture_raw().await
                        };
                        match raw_shot_res {
                            Ok(Some(mut raw)) => {
                                if privacy.mask_secure_fields {
                                    let rects = if let Some(layout) = composite_layout.as_ref() {
                                        gliderun_core::secure_mask::collect_secure_rects_composite(
                                            layout,
                                            focused_node.as_ref(),
                                            raw_a11y.as_ref(),
                                        )
                                    } else {
                                        gliderun_core::secure_mask::collect_secure_rects_px(
                                            focused_node.as_ref(),
                                            raw_a11y.as_ref(),
                                            &[],
                                            raw.display.as_ref(),
                                            Some((raw.width, raw.height)),
                                        )
                                    };
                                    if !rects.is_empty() {
                                        let _ = gliderun_core::secure_mask::mask_raw_frame_rects(
                                            &mut raw,
                                            &rects,
                                            privacy.mask_padding_px,
                                        );
                                    }
                                }
                                if parsed.include_ocr {
                                    masked_frame_for_ocr = Some(raw.clone());
                                }
                                let encoded = tokio::task::spawn_blocking(move || {
                                    axp_cu::encode_resized_jpeg(&raw, 1280, 75)
                                })
                                .await
                                .map_err(|e| axp_exec_err(format!("jpeg encode join error: {e}")))?
                                .map_err(|e| axp_exec_err(format!("jpeg encode error: {e}")))?;
                                if encoded.bytes.is_empty() {
                                    None
                                } else {
                                    Some(BASE64.encode(&encoded.bytes))
                                }
                            }
                            Ok(None) | Err(_) => None,
                        }
                    } else {
                        None
                    };
                    let ocr_candidates: Option<Vec<Value>> = if parsed.include_ocr {
                        let ocr_dir = gliderun_providers::ocr_install::install_ocr_dir().ok().filter(|dir| {
                            dir.join("det.onnx").is_file()
                                && dir.join("rec.onnx").is_file()
                                && dir.join("dict.txt").is_file()
                        });
                        let Some(models_dir) = ocr_dir else {
                            return Err(axp_exec_err(
                                "OCR requested but local OCR models are not installed",
                            ));
                        };
                        let ocr_frame = masked_frame_for_ocr.or(raw_frame.clone());
                        if let Some(frame) = ocr_frame {
                            let cfg = axp_cu::reactive::QppOcrConfig {
                                models_dir,
                                tier: axp_cu::reactive::QppOcrTier::Tiny,
                                ..axp_cu::reactive::QppOcrConfig::default()
                            };
                            let engine = tokio::task::spawn_blocking(move || {
                                axp_cu::reactive::QppOcrEngine::new(cfg)
                                    .map_err(|e| format!("ocr init error: {e}"))
                            })
                            .await
                            .map_err(|e| axp_exec_err(format!("ocr join error: {e}")))?
                            .map_err(axp_exec_err)?;
                            let lines = axp_cu::reactive::extract_and_merge_ocr(
                                &engine,
                                &frame,
                                Vec::new(),
                                0.5,
                            )
                            .await
                            .map_err(|e| axp_exec_err(format!("ocr run error: {e}")))?;
                            let vals = lines
                                .into_iter()
                                .filter_map(|l| serde_json::to_value(l).ok())
                                .collect();
                            Some(vals)
                        } else {
                            Some(Vec::new())
                        }
                    } else {
                        None
                    };
                    json_value_with_ctx(
                        json!({
                            "frame_seq": frame_seq,
                            "active_window": active_window,
                            "compact_a11y": compact_a11y,
                            "scene_lines": scene_lines,
                            "modal_detected": modal_detected,
                            "ocr_candidates": ocr_candidates,
                            "screenshot_base64": screenshot_base64,
                        }),
                        &axp_session_id,
                        &axp_job_id,
                    )
                })
            },
        )
        .capability_with_meta(
            "gliderun.act",
            "Execute a bounded batch (1..=8) of direct desktop actions through the safety gate",
            "act(actions: Action[], mode?: string, backend?: string, expected_frame_seq?: u64, wait_for_confirm?: bool, wait?: bool) -> RunOutcome | ConfirmationRequired",
            json!({
                "type": "object",
                "properties": {
                    "actions": {
                        "type": "array",
                        "minItems": 1,
                        "maxItems": 8
                    },
                    "mode": { "type": "string", "enum": ["dry_run", "confirm", "guide", "live"] },
                    "backend": { "type": "string", "enum": ["demo", "auto", "linux", "macos", "windows"] },
                    "expected_frame_seq": { "type": "integer", "minimum": 0 },
                    "window_id": { "type": "string" },
                    "allow_focus_fallback": { "type": "boolean" },
                    "wait_for_confirm": { "type": "boolean" },
                    "wait": { "type": "boolean" }
                },
                "required": ["actions"],
                "additionalProperties": false
            }),
            None,
            Some(tool_annotations("gliderun.act")),
            move |args: &Value, ctx: InvocationContext| -> InProcessFuture<'_> {
                let state = Arc::clone(&act_state);
                let axp_session_id = ctx.session_id.0.clone();
                let axp_job_id = ctx.job_id.0.clone();
                Box::pin(async move {
                    #[derive(Deserialize)]
                    struct ActArgs {
                        actions: Vec<Action>,
                        mode: Option<String>,
                        backend: Option<String>,
                        expected_frame_seq: Option<u64>,
                        window_id: Option<String>,
                        #[serde(default)]
                        allow_focus_fallback: bool,
                        #[serde(default)]
                        wait_for_confirm: bool,
                        #[serde(default = "default_true")]
                        wait: bool,
                    }
                    fn default_true() -> bool {
                        true
                    }
                    let parsed: ActArgs = serde_json::from_value(args.clone())
                        .map_err(|e| axp_invalid_params(format!("invalid act args: {e}")))?;
                    if parsed.actions.is_empty() || parsed.actions.len() > 8 {
                        return Err(axp_invalid_params(format!(
                            "actions must contain 1..=8 items, got {}",
                            parsed.actions.len()
                        )));
                    }
                    {
                        let inner = state.inner.lock().unwrap_or_else(|e| e.into_inner());
                        if inner.status != "idle"
                            || state.supervisor.snapshot().active_run_id.is_some()
                        {
                            return Err(axp_exec_err(format!(
                                "cannot execute act while server status is '{}'",
                                inner.status
                            )));
                        }
                    }
                    let mode = parse_mode(parsed.mode.as_deref())?;
                    if !mode_allowed(effective_max, mode) {
                        return Err(axp_exec_err(format!(
                            "mode {mode:?} exceeds server max_mode {effective_max:?}"
                        )));
                    }
                    let backend_kind = parse_backend(parsed.backend.as_deref())?;
                    let scope = if let Some(win_id) = &parsed.window_id {
                        let backend = DesktopBackend::resolve(backend_kind)
                            .map_err(|e| axp_exec_err(e.to_string()))?;
                        gliderun_core::runner::resolve_background_window_scope(
                            &backend,
                            win_id,
                            parsed.allow_focus_fallback,
                        )
                        .await
                        .map_err(|e| axp_exec_err(e.to_string()))?
                    } else {
                        gliderun_types::domain::ExecutionScope::FullDesktop
                    };
                    let hub_eligible =
                        gliderun_core::runner::is_single_monitor_hub_eligible(&scope, None);
                    let screen_hub = if hub_eligible {
                        state.screen_hub_for_backend(backend_kind)
                    } else {
                        None
                    };
                    let spec = gliderun_core::task_runtime::ActionBatchSpec {
                        actions: parsed.actions,
                        mode,
                        backend: backend_kind,
                        expected_frame_seq: parsed.expected_frame_seq,
                        wait_for_confirm: parsed.wait_for_confirm,
                        submission_policy: gliderun_types::SubmissionPolicy::ReplaceForeground,
                        screen_hub,
                        capture_guard: None,
                        trace_bus: None,
                        semantic_judge: Some(Arc::new(gliderun_policy::safety::HeuristicSemanticSafetyJudge)),
                        use_session: false,
                        initial_run_state: None,
                        target_window: parsed.window_id,
                        config: {
                            let rv = gliderun_providers::config::load_runtime_config(None)
                                .ok()
                                .flatten()
                                .map(|cfg| cfg.voice)
                                .unwrap_or_default();
                            RunConfig {
                                scope,
                                trust_policy: gliderun_policy::safety::TrustPolicy::load_default(),
                                preferred_languages: rv.preferred_languages,
                                response_language_policy: rv.response_language_policy,
                                ..RunConfig::default()
                            }
                        },
                    };
                    let handle = state
                        .supervisor
                        .submit_computer_use_actions(spec)
                        .map_err(|e| axp_exec_err(e.to_string()))?;
                    let run_id = handle.run_id;
                    if !parsed.wait {
                        return json_out_with_ctx(
                            &json!({
                                "started": true,
                                "run_id": run_id,
                            }),
                            &axp_session_id,
                            &axp_job_id,
                        );
                    }
                    let res = handle.wait().await;
                    match res {
                        Ok(outcome) => json_out_with_ctx(&outcome, &axp_session_id, &axp_job_id),
                        Err(GlideError::ConfirmationRequired {
                            action_summary,
                            risk,
                            reason,
                        }) if !parsed.wait_for_confirm => json_out_with_ctx(
                            &json!({
                                "confirmation_required": true,
                                "action_summary": action_summary,
                                "risk": risk,
                                "reason": reason,
                            }),
                            &axp_session_id,
                            &axp_job_id,
                        ),
                        Err(err) => Err(axp_exec_err(err.to_string())),
                    }
                })
            },
        )
        .capability_with_meta(
            "gliderun.annotate",
            "Forward a screen annotation overlay payload to the running desktop UI bridge",
            "annotate(payload: object) -> { rendered: bool, reason?: string }",
            json!({
                "type": "object",
                "properties": {
                    "action": { "type": "object" },
                    "actions": {
                        "type": "array",
                        "minItems": 1,
                        "maxItems": 16,
                        "items": { "type": "object" }
                    },
                    "clear": { "type": "boolean" }
                },
                "additionalProperties": true
            }),
            None,
            Some(tool_annotations("gliderun.annotate")),
            move |args: &Value, ctx: InvocationContext| -> InProcessFuture<'_> {
                let args = args.clone();
                let axp_session_id = ctx.session_id.0.clone();
                let axp_job_id = ctx.job_id.0.clone();
                Box::pin(async move {
                    const MAX_ANNOTATE_LINE_BYTES: usize = 64 * 1024;
                    fn ui_bridge_token_path() -> std::path::PathBuf {
                        #[cfg(unix)]
                        if let Some(runtime_dir) = std::env::var_os("XDG_RUNTIME_DIR")
                            && !runtime_dir.is_empty()
                        {
                            let dir = std::path::PathBuf::from(runtime_dir).join("gliderun");
                            if dir.is_absolute() {
                                return dir.join("ui-bridge.token");
                            }
                        }
                        let home = std::env::var_os("HOME")
                            .or_else(|| std::env::var_os("USERPROFILE"))
                            .map(std::path::PathBuf::from)
                            .unwrap_or_else(|| std::path::PathBuf::from("."));
                        home.join(".config").join("gliderun").join("ui-bridge.token")
                    }
                    let mut obj = match args {
                        Value::Object(map) => map,
                        _ => serde_json::Map::new(),
                    };
                    if let Some(action_val) = obj.get("action") {
                        let action: Action = serde_json::from_value(action_val.clone())
                            .map_err(|e| {
                                axp_invalid_params(format!("invalid annotate action: {e}"))
                            })?;
                        if !matches!(action, Action::Annotate { .. } | Action::ClearAnnotations) {
                            return Err(axp_invalid_params(
                                "annotate action may only be annotate or clear_annotations",
                            ));
                        }
                    }
                    if let Some(actions_val) = obj.get("actions") {
                        let actions: Vec<Action> = serde_json::from_value(actions_val.clone())
                            .map_err(|e| {
                                axp_invalid_params(format!("invalid annotate actions: {e}"))
                            })?;
                        if actions.is_empty() || actions.len() > 16 {
                            return Err(axp_invalid_params(
                                "annotate actions must contain between 1 and 16 items",
                            ));
                        }
                        if actions.iter().any(|a| {
                            !matches!(a, Action::Annotate { .. } | Action::ClearAnnotations)
                        }) {
                            return Err(axp_invalid_params(
                                "annotate actions may only contain annotate or clear_annotations",
                            ));
                        }
                    }
                    let port: u16 = std::env::var("GLIDERUN_UI_PORT")
                        .ok()
                        .and_then(|v| v.parse().ok())
                        .unwrap_or(47891);
                    obj.insert("kind".to_string(), Value::String("annotation".to_string()));
                    let check_line = serde_json::to_string(&Value::Object(obj.clone()))
                        .map_err(|e| axp_exec_err(format!("failed to serialize annotation: {e}")))?;
                    if check_line.len() + 1 > MAX_ANNOTATE_LINE_BYTES {
                        return Err(axp_invalid_params(format!(
                            "annotation payload exceeds {} bytes",
                            MAX_ANNOTATE_LINE_BYTES
                        )));
                    }
                    let token_path = ui_bridge_token_path();
                    let Ok(token) = std::fs::read_to_string(&token_path) else {
                        return json_out_with_ctx(
                            &json!({
                                "rendered": false,
                                "reason": "desktop_overlay_not_running",
                            }),
                            &axp_session_id,
                            &axp_job_id,
                        );
                    };
                    let token = token.trim().to_string();
                    if token.is_empty() {
                        return json_out_with_ctx(
                            &json!({
                                "rendered": false,
                                "reason": "desktop_overlay_not_running",
                            }),
                            &axp_session_id,
                            &axp_job_id,
                        );
                    }
                    obj.insert("token".to_string(), Value::String(token));
                    let line = serde_json::to_string(&Value::Object(obj))
                        .map_err(|e| axp_exec_err(format!("failed to serialize annotation: {e}")))?;
                    if line.len() + 1 > MAX_ANNOTATE_LINE_BYTES {
                        return Err(axp_invalid_params(format!(
                            "annotation payload exceeds {} bytes",
                            MAX_ANNOTATE_LINE_BYTES
                        )));
                    }
                    let addr = SocketAddr::from(([127, 0, 0, 1], port));
                    let connect = tokio::time::timeout(
                        std::time::Duration::from_millis(400),
                        tokio::net::TcpStream::connect(addr),
                    )
                    .await;
                    let Ok(Ok(mut stream)) = connect else {
                        return json_out_with_ctx(
                            &json!({
                                "rendered": false,
                                "reason": "desktop_overlay_not_running",
                            }),
                            &axp_session_id,
                            &axp_job_id,
                        );
                    };
                    use tokio::io::AsyncWriteExt as _;
                    let write_res = tokio::time::timeout(
                        std::time::Duration::from_millis(400),
                        stream.write_all(format!("{line}\n").as_bytes()),
                    )
                    .await;
                    if !matches!(write_res, Ok(Ok(()))) {
                        return json_out_with_ctx(
                            &json!({
                                "rendered": false,
                                "reason": "desktop_overlay_not_running",
                            }),
                            &axp_session_id,
                            &axp_job_id,
                        );
                    }
                    json_value_with_ctx(json!({ "rendered": true }), &axp_session_id, &axp_job_id)
                })
            },
        )
        .capability_with_meta(
            "gliderun.stop",
            "Cancel the active automation run and clear pending prompts",
            "stop() -> { stopped: bool, run_id?: string }",
            json!({
                "type": "object",
                "properties": {},
                "additionalProperties": false
            }),
            None,
            Some(tool_annotations("gliderun.stop")),
            move |_args: &Value, ctx: InvocationContext| -> InProcessFuture<'_> {
                let state = Arc::clone(&stop_state);
                let axp_session_id = ctx.session_id.0.clone();
                let axp_job_id = ctx.job_id.0.clone();
                Box::pin(async move {
                    let sup_stopped = state.supervisor.cancel(None);
                    let (stopped, run_id) = {
                        let mut inner = state.inner.lock().unwrap_or_else(|e| e.into_inner());
                        let run_id = inner.run_id.clone();
                        let stopped = sup_stopped;
                        if let Some((_, _, tx)) = inner.pending_confirm.take() {
                            let _ = tx.send(ConfirmDecision::Deny);
                        }
                        if let Some((_, _, tx)) = inner.pending_ask_user.take() {
                            let _ = tx.send(AskUserReply::Cancel);
                        }
                        inner.live_active = false;
                        inner.status_rev += 1;
                        (stopped, run_id)
                    };
                    let live_handle = {
                        let mut guard = state.live_session.lock().await;
                        guard.take()
                    };
                    let mut live_closed = false;
                    if let Some(handle) = live_handle {
                        let sess = handle.lock().await;
                        let _ = sess.close().await;
                        live_closed = true;
                    }
                    json_out_with_ctx(
                        &json!({
                            "stopped": stopped || live_closed,
                            "run_id": run_id,
                            "live_closed": live_closed,
                        }),
                        &axp_session_id,
                        &axp_job_id,
                    )
                })
            },
        )
        .capability_with_meta(
            "gliderun.status",
            "Return current run state, pending prompts, and last outcome",
            "status() -> StatusSnapshot",
            json!({
                "type": "object",
                "properties": {},
                "additionalProperties": false
            }),
            None,
            Some(tool_annotations("gliderun.status")),
            move |_args: &Value, _ctx: InvocationContext| -> InProcessFuture<'_> {
                let state = Arc::clone(&status_state);
                Box::pin(async move { json_out(&state.snapshot_status()) })
            },
        )
        .capability_with_meta(
            "gliderun.confirm",
            "Resolve a pending safety confirmation prompt",
            "confirm(id: string, decision: string) -> { resolved: bool }",
            json!({
                "type": "object",
                "properties": {
                    "id": { "type": "string" },
                    "decision": { "type": "string", "enum": ["approve", "deny", "approve_all"] }
                },
                "required": ["id", "decision"],
                "additionalProperties": false
            }),
            None,
            Some(tool_annotations("gliderun.confirm")),
            move |args: &Value, ctx: InvocationContext| -> InProcessFuture<'_> {
                let state = Arc::clone(&confirm_state);
                let axp_session_id = ctx.session_id.0.clone();
                let axp_job_id = ctx.job_id.0.clone();
                Box::pin(async move {
                    let parsed: ConfirmArgs = serde_json::from_value(args.clone())
                        .map_err(|e| axp_invalid_params(format!("invalid confirm args: {e}")))?;
                    let decision = match parsed.decision.as_str() {
                        "approve" => ConfirmDecision::Approve,
                        "deny" => ConfirmDecision::Deny,
                        "approve_all" => ConfirmDecision::ApproveAll,
                        other => {
                            return Err(axp_invalid_params(format!("invalid decision: {other}")));
                        }
                    };
                    if state.supervisor.respond_confirm(&parsed.id, decision) {
                        return json_out_with_ctx(
                            &json!({ "resolved": true }),
                            &axp_session_id,
                            &axp_job_id,
                        );
                    }
                    let tx = {
                        let mut inner = state.inner.lock().unwrap_or_else(|e| e.into_inner());
                        match inner.pending_confirm.take() {
                            Some((pending_id, _, tx)) if pending_id == parsed.id => tx,
                            Some(other) => {
                                inner.pending_confirm = Some(other);
                                return Err(axp_exec_err(format!(
                                    "no pending confirm with id {}",
                                    parsed.id
                                )));
                            }
                            None => {
                                return Err(axp_exec_err("no pending confirm request"));
                            }
                        }
                    };
                    let resolved = tx.send(decision).is_ok();
                    json_out_with_ctx(
                        &json!({ "resolved": resolved }),
                        &axp_session_id,
                        &axp_job_id,
                    )
                })
            },
        )
        .capability_with_meta(
            "gliderun.ask_user",
            "Resolve a pending interactive user question",
            "ask_user(id: string, kind: string, text?: string) -> { resolved: bool }",
            json!({
                "type": "object",
                "properties": {
                    "id": { "type": "string" },
                    "kind": { "type": "string", "enum": ["reply", "resumed_after_manual_action", "cancel"] },
                    "text": { "type": "string" }
                },
                "required": ["id", "kind"],
                "additionalProperties": false
            }),
            None,
            Some(tool_annotations("gliderun.ask_user")),
            move |args: &Value, ctx: InvocationContext| -> InProcessFuture<'_> {
                let state = Arc::clone(&ask_state);
                let axp_session_id = ctx.session_id.0.clone();
                let axp_job_id = ctx.job_id.0.clone();
                Box::pin(async move {
                    let parsed: AskUserArgs = serde_json::from_value(args.clone())
                        .map_err(|e| axp_invalid_params(format!("invalid ask_user args: {e}")))?;
                    let reply = match parsed.kind.as_str() {
                        "reply" => AskUserReply::Reply {
                            text: parsed.text.unwrap_or_default(),
                        },
                        "resumed_after_manual_action" => AskUserReply::ResumedAfterManualAction,
                        "cancel" => AskUserReply::Cancel,
                        other => {
                            return Err(axp_invalid_params(format!("invalid ask_user kind: {other}")));
                        }
                    };
                    if state.supervisor.respond_ask_user(&parsed.id, reply.clone()) {
                        return json_out_with_ctx(
                            &json!({ "resolved": true }),
                            &axp_session_id,
                            &axp_job_id,
                        );
                    }
                    let tx = {
                        let mut inner = state.inner.lock().unwrap_or_else(|e| e.into_inner());
                        match inner.pending_ask_user.take() {
                            Some((pending_id, _, tx)) if pending_id == parsed.id => tx,
                            Some(other) => {
                                inner.pending_ask_user = Some(other);
                                return Err(axp_exec_err(format!(
                                    "no pending ask_user with id {}",
                                    parsed.id
                                )));
                            }
                            None => {
                                return Err(axp_exec_err("no pending ask_user request"));
                            }
                        }
                    };
                    let resolved = tx.send(reply).is_ok();
                    json_out_with_ctx(
                        &json!({ "resolved": resolved }),
                        &axp_session_id,
                        &axp_job_id,
                    )
                })
            },
        )
        .capability_with_meta(
            "gliderun.monitors",
            "Enumerate available display monitors for the selected backend",
            "monitors(backend?: string) -> [MonitorInfo]",
            json!({
                "type": "object",
                "properties": {
                    "backend": { "type": "string", "enum": ["demo", "auto", "linux", "macos", "windows"] }
                },
                "additionalProperties": false
            }),
            None,
            Some(tool_annotations("gliderun.monitors")),
            move |args: &Value, _ctx: InvocationContext| -> InProcessFuture<'_> {
                Box::pin(async move {
                    #[derive(Deserialize)]
                    struct Args {
                        backend: Option<String>,
                    }
                    let parsed: Args = serde_json::from_value(args.clone())
                        .map_err(|e| axp_invalid_params(format!("invalid monitors args: {e}")))?;
                    let kind = parse_backend(parsed.backend.as_deref())?;
                    let backend =
                        DesktopBackend::resolve(kind).map_err(|e| axp_exec_err(e.to_string()))?;
                    let list = ScreenCapture::list_monitors(&backend)
                        .await
                        .map_err(|e| axp_exec_err(e.to_string()))?;
                    json_out(&list)
                })
            },
        )
}
