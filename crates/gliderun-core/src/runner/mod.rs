//! End-to-end multi-turn execution loop connecting voice, instant commands,
//! `axp-cu` vision + accessibility observation, pluggable planners, and the safety gate.

mod batch;
mod config;
mod lifecycle;
mod observe;
mod ocr;
#[cfg(test)]
mod tests;

use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use axp_cu::InputInjector;
use axp_cu::reactive::{ActionPolicy, OcrEngine, TieredConfig, TieredController};

use crate::axp_native::AxpNativeRegistry;
use crate::backend::DesktopBackend;
use crate::error::{GlideError, GlideResult};
use crate::execution::{ActionExecutor, ExecutionPhaseTracker, ResourceScheduler};
use crate::memory::TrajectoryLogger;
use crate::provider::{PlannerRegistry, ProviderSpec};
use crate::safety::SemanticSafetyJudge;
use crate::screen_hub::WarmScreenHub;
use crate::state::RunState;
use crate::system1::{CompositeSystem1Policy, System1TurnContext};
use crate::task_runtime::DesktopControlLease;
use crate::trace::{TraceBus, TraceEvent};
use crate::voice::{TranscribeRequest, VoiceRegistry};

use config::OcrSlot;
pub(crate) use config::ScopeCapture;
pub use config::{
    A11Y_READ_TIMEOUT, ALL_MONITORS_SENTINEL, AskUserHandler, AskUserReply, AskUserRequest,
    CancelSignal, CaptureVisibilityGuard, ConfirmDecision, ConfirmHandler, ConfirmRequest,
    ExecutionMode, ExecutionScope, FOCUSED_NODE_TIMEOUT, PinnedWindowTarget, RunConfig, RunEvent,
    RunOutcome, StepReport,
};
#[cfg(test)]
pub(crate) use observe::action_to_candidate;
pub(crate) use observe::{
    BackgroundActionTranslation, action_needs_pre_frame, is_copy_or_cut_hotkey,
    post_action_check_for, translate_action_for_background_window,
};
pub use observe::{
    capture_all_monitors_composite, capture_monitors_subset_composite, effective_drag_duration_ms,
    is_gliderun_protected_window, is_gliderun_window, is_single_monitor_hub_eligible,
    normalize_scope_and_monitor, resolve_background_window_scope, settle_timeout_ms,
    translate_single_monitor_annotate, verify_pinned_window, verify_pinned_windows,
};
pub use ocr::{default_ocr_models_dir, load_default_ocr_engine};

pub struct GlideRunner {
    backend: Arc<DesktopBackend>,
    provider: ProviderSpec,
    mode: ExecutionMode,
    config: RunConfig,
    planners: Arc<PlannerRegistry>,
    voice: Arc<VoiceRegistry>,
    cancel_signal: CancelSignal,
    tiered: Option<TieredController>,
    custom_tiered: bool,
    system1_ctx: Arc<std::sync::RwLock<System1TurnContext>>,
    screen_hub: Option<Arc<WarmScreenHub>>,
    capture_guard: Option<Arc<dyn CaptureVisibilityGuard>>,
    ocr: OcrSlot,
    ocr_cache: std::sync::Mutex<crate::perception::OcrResultCache>,
    trajectory_logger: Option<TrajectoryLogger>,
    confirm_handler: Option<Arc<dyn ConfirmHandler>>,
    ask_user_handler: Option<Arc<dyn AskUserHandler>>,
    session: Option<crate::session::SharedSession>,
    preferred_target_window: Option<String>,
    trace_bus: Option<TraceBus>,
    initial_run_state: Option<RunState>,
    semantic_judge: Option<Arc<dyn SemanticSafetyJudge>>,
    run_id_override: Option<u64>,
    scope_override: Option<Arc<std::sync::RwLock<ExecutionScope>>>,
    desktop_lease: DesktopControlLease,
    scheduler: Option<ResourceScheduler>,
    axp_native: Option<Arc<AxpNativeRegistry>>,
    obs_tracker: std::sync::Mutex<crate::perception::ObservationRevisionTracker>,
    phase_tracker: ExecutionPhaseTracker,
}

impl GlideRunner {
    /// Creates a runner using built-in planners plus `~/.config/gliderun/providers.toml` if present.
    pub fn new(backend: DesktopBackend, provider: ProviderSpec, mode: ExecutionMode) -> Self {
        let planners =
            PlannerRegistry::load_default().unwrap_or_else(|_| PlannerRegistry::with_defaults());
        Self::with_registries(
            backend,
            provider,
            mode,
            Arc::new(planners),
            Arc::new(VoiceRegistry::with_defaults()),
        )
    }

    /// Creates a runner with a shared `Arc<DesktopBackend>` and caller-supplied registries.
    pub fn from_shared_backend(
        backend: Arc<DesktopBackend>,
        planners: Arc<PlannerRegistry>,
        voice: Arc<VoiceRegistry>,
        provider: ProviderSpec,
        mode: ExecutionMode,
    ) -> Self {
        let config = RunConfig::default();
        let trajectory_logger = if config.record_trajectories {
            TrajectoryLogger::default_location()
        } else {
            None
        };
        let system1_ctx = Arc::new(std::sync::RwLock::new(System1TurnContext::default()));
        let min_action_prob = if config.system1.act_threshold.is_finite() {
            config.system1.act_threshold.clamp(0.0, 1.0)
        } else {
            0.82
        };
        let default_policy = Arc::new(CompositeSystem1Policy::new(
            Arc::clone(&system1_ctx),
            &config.system1,
        ));
        Self {
            backend,
            provider,
            mode,
            config,
            planners,
            voice,
            cancel_signal: CancelSignal::new(),
            tiered: Some(
                TieredController::new(TieredConfig {
                    min_action_prob,
                    ..TieredConfig::default()
                })
                .with_tier0(default_policy),
            ),
            custom_tiered: false,
            system1_ctx,
            screen_hub: None,
            capture_guard: None,
            ocr: OcrSlot::Uninitialized,
            ocr_cache: std::sync::Mutex::new(
                crate::perception::OcrResultCache::with_default_capacity(),
            ),
            trajectory_logger,
            confirm_handler: None,
            ask_user_handler: None,
            semantic_judge: None,
            session: None,
            preferred_target_window: None,
            trace_bus: None,
            initial_run_state: None,
            run_id_override: None,
            scope_override: None,
            desktop_lease: DesktopControlLease::new(),
            scheduler: None,
            axp_native: None,
            obs_tracker: std::sync::Mutex::new(
                crate::perception::ObservationRevisionTracker::default(),
            ),
            phase_tracker: ExecutionPhaseTracker::new(),
        }
    }

    /// Attaches a shared [`ResourceScheduler`] (and syncs its `desktop_lease`).
    #[must_use]
    pub fn with_scheduler(mut self, scheduler: ResourceScheduler) -> Self {
        self.desktop_lease = scheduler.desktop_lease().clone();
        self.scheduler = Some(scheduler);
        self
    }

    /// Attaches an outbound [`AxpNativeRegistry`] for dispatching [`Action::AxpInvoke`].
    #[must_use]
    pub fn with_axp_native(mut self, registry: Arc<AxpNativeRegistry>) -> Self {
        self.axp_native = Some(registry);
        self
    }

    /// Attaches a shared [`DesktopControlLease`] so step execution acquires and
    /// releases physical OS ownership without holding it across LLM planning waits.
    #[must_use]
    pub fn with_desktop_lease(mut self, lease: DesktopControlLease) -> Self {
        self.desktop_lease = lease;
        self
    }

    /// Returns `(exact_hits, partial_hits, misses)` for this runner's [`OcrResultCache`].
    #[must_use]
    pub fn ocr_cache_stats(&self) -> (u64, u64, u64) {
        self.ocr_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .stats()
    }

    /// Returns an [`ActionExecutor`] backed by this runner's backend, lease, scheduler, and AXP registry.
    #[must_use]
    pub fn action_executor(&self) -> ActionExecutor {
        let mut exec = ActionExecutor::new(Arc::clone(&self.backend), self.desktop_lease.clone())
            .with_phase_tracker(self.phase_tracker.clone());
        if let Some(sched) = &self.scheduler {
            exec = exec.with_scheduler(sched.clone());
        }
        if let Some(reg) = &self.axp_native {
            exec = exec.with_axp_native(Arc::clone(reg));
        }
        exec
    }

    fn ensure_provider_allowed(
        &self,
        spec: &ProviderSpec,
        providers_cfg: Option<&crate::config::ProvidersConfig>,
    ) -> GlideResult<()> {
        if self.config.routing_profile == crate::config::RoutingProfile::Local
            && crate::secure_mask::is_remote_provider(spec, providers_cfg)
        {
            return Err(GlideError::Blocked(format!(
                "RoutingProfile::Local forbids remote provider `{}`",
                spec.provider
            )));
        }
        Ok(())
    }

    /// Overrides the generated `run_id` for trace correlation.
    #[must_use]
    pub fn with_run_id(mut self, run_id: u64) -> Self {
        self.run_id_override = Some(run_id);
        self
    }

    /// Seeds an initial [`RunState`] for mid-session or resumed runs.
    #[must_use]
    pub fn with_initial_run_state(mut self, state: RunState) -> Self {
        self.initial_run_state = Some(state);
        self
    }

    /// Creates a runner with caller-supplied planner and voice registries.
    pub fn with_registries(
        backend: DesktopBackend,
        provider: ProviderSpec,
        mode: ExecutionMode,
        planners: Arc<PlannerRegistry>,
        voice: Arc<VoiceRegistry>,
    ) -> Self {
        Self::from_shared_backend(Arc::new(backend), planners, voice, provider, mode)
    }

    /// Attaches an interactive [`ConfirmHandler`] for `ExecutionMode::Confirm`.
    pub fn with_confirm_handler(mut self, handler: Arc<dyn ConfirmHandler>) -> Self {
        self.confirm_handler = Some(handler);
        self
    }

    /// Attaches an interactive [`AskUserHandler`] for `Action::AskUser` and L3 escalations.
    pub fn with_ask_user_handler(mut self, handler: Arc<dyn AskUserHandler>) -> Self {
        self.ask_user_handler = Some(handler);
        self
    }

    /// Attaches a shared [`crate::session::ConversationSession`] for multi-turn memory.
    #[must_use]
    pub fn with_session(mut self, session: crate::session::SharedSession) -> Self {
        self.session = Some(session);
        self
    }

    /// Sets a preferred target window title or ID to focus before falling back to window enumeration.
    #[must_use]
    pub fn with_target_window(mut self, target: Option<String>) -> Self {
        self.preferred_target_window = target;
        self
    }

    /// Overrides the [`TrustPolicy`] used by the safety gate for this runner.
    #[must_use]
    pub fn with_trust_policy(mut self, policy: crate::safety::TrustPolicy) -> Self {
        self.config.trust_policy = policy;
        self
    }

    /// Attaches a passive [`TraceBus`] for real-time trace event observation.
    #[must_use]
    pub fn with_trace_bus(mut self, bus: TraceBus) -> Self {
        self.trace_bus = Some(bus);
        self
    }

    /// Attaches an optional semantic safety judge for ambiguous deterministically-`Safe` actions.
    pub fn with_semantic_judge(mut self, judge: Arc<dyn SemanticSafetyJudge>) -> Self {
        self.semantic_judge = Some(judge);
        self
    }

    fn emit_trace(&self, event: TraceEvent) {
        if let Some(bus) = &self.trace_bus {
            bus.emit(event);
        }
    }

    /// Attaches a custom local [`OcrEngine`] (e.g. [`QppOcrEngine`] or a test mock)
    /// for visual text extraction when accessibility trees are sparse.
    #[must_use]
    pub fn with_ocr_engine(mut self, engine: Arc<dyn OcrEngine>) -> Self {
        self.ocr = OcrSlot::Ready(Some(engine));
        self
    }

    /// Attaches a pre-resolved/cached [`OcrEngine`] (including `None` if unavailable),
    /// bypassing lazy default ONNX initialization.
    #[must_use]
    pub fn with_cached_ocr(mut self, engine: Option<Arc<dyn OcrEngine>>) -> Self {
        self.ocr = OcrSlot::Ready(engine);
        self
    }

    /// Overrides the multi-turn [`RunConfig`].
    #[must_use]
    pub fn with_config(mut self, config: RunConfig) -> Self {
        if config.record_trajectories && self.trajectory_logger.is_none() {
            self.trajectory_logger = TrajectoryLogger::default_location();
        }
        if !config.system1.enabled {
            self.tiered = None;
            self.custom_tiered = false;
        } else if !self.custom_tiered {
            let t = config.system1.act_threshold;
            let min_action_prob = if t.is_finite() {
                t.clamp(0.0, 1.0)
            } else {
                0.82
            };
            self.tiered = Some(
                TieredController::new(TieredConfig {
                    min_action_prob,
                    ..TieredConfig::default()
                })
                .with_tier0(Arc::new(CompositeSystem1Policy::new(
                    Arc::clone(&self.system1_ctx),
                    &config.system1,
                ))),
            );
        }
        let (scope, monitor_id) = normalize_scope_and_monitor(config.scope, config.monitor_id);
        self.config = RunConfig {
            scope,
            monitor_id,
            ..config
        };
        self
    }

    /// Overrides the [`ExecutionScope`] (`FullDesktop`, `AllMonitors`, `Monitor`, or pinned `BackgroundWindow`).
    #[must_use]
    pub fn with_scope(mut self, scope: ExecutionScope) -> Self {
        let (norm_scope, norm_monitor) =
            normalize_scope_and_monitor(scope, self.config.monitor_id.take());
        self.config.scope = norm_scope;
        self.config.monitor_id = norm_monitor;
        self
    }

    /// Attaches a live [`ExecutionScope`] handle snapshotted once at the start of each turn.
    #[must_use]
    pub fn with_scope_override(mut self, scope: Arc<std::sync::RwLock<ExecutionScope>>) -> Self {
        self.scope_override = Some(scope);
        self
    }

    fn resolve_current_scope(&self) -> ExecutionScope {
        if let Some(handle) = &self.scope_override {
            handle.read().unwrap_or_else(|e| e.into_inner()).clone()
        } else {
            self.config.scope.clone()
        }
    }

    fn is_background_window_for(scope: &ExecutionScope) -> bool {
        matches!(
            scope,
            ExecutionScope::BackgroundWindow { .. } | ExecutionScope::Windows { .. }
        )
    }

    fn background_scope_for(scope: &ExecutionScope) -> Option<(&str, u32, Option<u64>, bool)> {
        match scope {
            ExecutionScope::BackgroundWindow {
                window_id,
                pid,
                process_start_time_ms,
                allow_focus_fallback,
            } => Some((
                window_id.as_str(),
                *pid,
                *process_start_time_ms,
                *allow_focus_fallback,
            )),
            ExecutionScope::Windows {
                windows,
                allow_focus_fallback,
            } => windows.first().map(|w| {
                (
                    w.window_id.as_str(),
                    w.pid,
                    w.process_start_time_ms,
                    *allow_focus_fallback,
                )
            }),
            ExecutionScope::FullDesktop
            | ExecutionScope::AllMonitors
            | ExecutionScope::Monitor { .. }
            | ExecutionScope::Monitors { .. } => None,
        }
    }

    /// Returns `true` when this runner is pinned to a background window scope (single or multi).
    pub fn is_background_window(&self) -> bool {
        Self::is_background_window_for(&self.config.scope)
    }

    /// Returns `(window_id, pid, process_start_time_ms, allow_focus_fallback)` when pinned
    /// to a single or multi-window scope (for `Windows`, returns the first pinned target).
    pub fn background_scope(&self) -> Option<(&str, u32, Option<u64>, bool)> {
        Self::background_scope_for(&self.config.scope)
    }

    /// Attaches a shared [`WarmScreenHub`] to reuse fresh captured frames during `observe`.
    #[must_use]
    pub fn with_screen_hub(mut self, hub: Arc<WarmScreenHub>) -> Self {
        self.screen_hub = Some(hub);
        self
    }

    /// Attaches a [`CaptureVisibilityGuard`] invoked around direct observation captures.
    #[must_use]
    pub fn with_capture_guard(mut self, guard: Arc<dyn CaptureVisibilityGuard>) -> Self {
        self.capture_guard = Some(guard);
        self
    }

    /// Attaches a model-agnostic `axp-cu-reactive` System-1 [`ActionPolicy`]
    /// (e.g. a local JEPA / typed-decision model or [`axp_cu::reactive::LabelMatchPolicy`]).
    #[must_use]
    pub fn with_system1_policy(mut self, policy: Arc<dyn ActionPolicy>) -> Self {
        let min_action_prob = if self.config.system1.act_threshold.is_finite() {
            self.config.system1.act_threshold.clamp(0.0, 1.0)
        } else {
            0.82
        };
        self.tiered = Some(
            TieredController::new(TieredConfig {
                min_action_prob,
                ..TieredConfig::default()
            })
            .with_tier0(Arc::new(CompositeSystem1Policy::new(
                Arc::clone(&self.system1_ctx),
                &self.config.system1,
            )))
            .with_tier1(policy),
        );
        self.custom_tiered = true;
        self
    }

    /// Attaches a custom [`TieredController`] (Tier-0 + Tier-1 policies and thresholds).
    #[must_use]
    pub fn with_tiered_controller(mut self, controller: TieredController) -> Self {
        self.tiered = Some(controller);
        self.custom_tiered = true;
        self
    }

    /// Attaches a local JSONL [`TrajectoryLogger`] for offline System-1 dataset collection.
    #[must_use]
    pub fn with_trajectory_logger(mut self, logger: TrajectoryLogger) -> Self {
        self.trajectory_logger = Some(logger);
        self
    }

    /// Attaches an external cancellation flag (e.g. wired to `Esc` or Stop button).
    #[must_use]
    pub fn with_cancel_flag(mut self, cancel: Arc<AtomicBool>) -> Self {
        self.cancel_signal = CancelSignal::from_flag(cancel);
        self
    }

    /// Attaches an external [`CancelSignal`] for instant async cancellation.
    #[must_use]
    pub fn with_cancel_signal(mut self, signal: CancelSignal) -> Self {
        self.cancel_signal = signal;
        self
    }

    /// Returns a clone of the runner's cancellation handle.
    pub fn cancel_handle(&self) -> Arc<AtomicBool> {
        self.cancel_signal.flag()
    }

    /// Returns a clone of the runner's [`CancelSignal`].
    pub fn cancel_signal(&self) -> CancelSignal {
        self.cancel_signal.clone()
    }

    /// Transcribes an audio file with the chosen voice engine and executes the resulting prompt.
    pub async fn run_audio(
        &self,
        voice_engine_id: Option<&str>,
        req: &TranscribeRequest,
    ) -> GlideResult<RunOutcome> {
        let engine = match voice_engine_id {
            Some(id) => self.voice.get(id)?,
            None => self.voice.default_engine()?,
        };
        let transcript = tokio::select! {
            biased;
            _ = self.cancel_signal.cancelled() => {
                let _ = self.backend.release_all_inputs().await;
                return Err(GlideError::Cancelled);
            }
            res = engine.transcribe(req) => res?,
        };
        if transcript.text.trim().is_empty() {
            return Err(GlideError::InvalidInput(format!(
                "voice engine `{}` returned an empty transcript",
                transcript.engine
            )));
        }
        self.run_with_events_and_source(
            &transcript.text,
            crate::session::InputSource::Voice,
            |_| {},
        )
        .await
    }

    /// Runs a single prompt end-to-end without an event callback.
    pub async fn run(&self, prompt: &str) -> GlideResult<RunOutcome> {
        self.run_with_events(prompt, |_| {}).await
    }

    /// Runs a prompt through instant parsing or the multi-turn observe -> plan -> act loop,
    /// streaming [`RunEvent`]s to `on_event`.
    pub async fn run_with_events<F>(&self, prompt: &str, on_event: F) -> GlideResult<RunOutcome>
    where
        F: FnMut(&RunEvent),
    {
        self.run_with_events_and_source(prompt, self.config.input_source, on_event)
            .await
    }
}
