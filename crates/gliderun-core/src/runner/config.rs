//! Run configuration, callback traits, cancellation signal, and event/result types.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use axp_cu::reactive::OcrEngine;
use axp_cu::{A11ySnapshot, CompactA11ySnapshot, RawFrame, UserTakeoverMonitor, WindowInfo};
use serde::{Deserialize, Serialize};

use crate::action::Action;
use crate::backend::DesktopBackend;
use crate::config::{ActionSpeed, CdpConfig, System1Config};
use crate::error::GlideResult;
use crate::provider::ProviderSpec;
use crate::safety::SafetyDecision;
use crate::trace::{TraceBus, TraceEvent, now_timestamp_ms};

pub use gliderun_types::{
    ALL_MONITORS_SENTINEL, ExecutionMode, ExecutionScope, PinnedWindowTarget,
};

/// Timeout for accessibility tree reads (`read_a11y`, `read_a11y_for_window`).
pub const A11Y_READ_TIMEOUT: std::time::Duration = std::time::Duration::from_millis(2500);

/// Timeout for single focused-node accessibility probes (`focused_node`).
pub const FOCUSED_NODE_TIMEOUT: std::time::Duration = std::time::Duration::from_millis(500);

/// Optional guard invoked around direct observation captures so overlay windows
/// (such as annotations) can be temporarily hidden on compositors that lack content protection.
pub trait CaptureVisibilityGuard: Send + Sync {
    fn before_observation_capture(&self) -> axp_cu::BoxFuture<'_, ()>;
    fn after_observation_capture(&self) -> axp_cu::BoxFuture<'_, ()>;
    fn should_bypass_warm_cache(&self) -> bool {
        false
    }
}

/// Decision returned by a [`ConfirmHandler`] for a `Confirm`-risk action.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConfirmDecision {
    /// Execute this action.
    Approve,
    /// Skip this action without aborting the run.
    Deny,
    /// Execute this action and automatically approve all remaining `Confirm` actions in this run.
    ApproveAll,
}

/// Request payload passed to [`ConfirmHandler::confirm`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConfirmRequest {
    pub id: String,
    pub turn: usize,
    pub action: Action,
    pub description: String,
    pub safety: SafetyDecision,
}

/// Interactive confirmation callback for `ExecutionMode::Confirm`.
pub trait ConfirmHandler: Send + Sync {
    fn confirm<'a>(
        &'a self,
        req: &'a ConfirmRequest,
    ) -> axp_cu::BoxFuture<'a, GlideResult<ConfirmDecision>>;
}

/// Request payload passed to [`AskUserHandler::ask_user`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AskUserRequest {
    pub id: String,
    pub question: String,
    pub diagnosis: Option<String>,
    pub turn: usize,
}

/// User response to an [`AskUserRequest`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum AskUserReply {
    Reply { text: String },
    ResumedAfterManualAction,
    Cancel,
}

/// Interactive callback for `Action::AskUser` and L3 supervisor escalations.
pub trait AskUserHandler: Send + Sync {
    fn ask_user<'a>(
        &'a self,
        req: &'a AskUserRequest,
    ) -> axp_cu::BoxFuture<'a, GlideResult<AskUserReply>>;

    /// Optional synchronous cleanup hook invoked when `ask_user` times out.
    fn on_timeout(&self, _id: &str) {}
}

/// Runtime parameters controlling the multi-turn observation loop.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunConfig {
    /// Maximum observe -> plan -> act iterations before stopping.
    pub max_turns: usize,
    /// Capture JPEG screenshots via `axp-cu` before planning.
    pub observe_screen: bool,
    /// Capture compact accessibility snapshots via `axp-cu` before planning.
    pub observe_a11y: bool,
    /// Upper bound on interactive accessibility nodes included per turn.
    pub max_a11y_nodes: usize,
    /// Optional spoken TTS replies (off by default).
    pub speak_replies: bool,
    /// When true and compact a11y nodes are available, skip uploading the screenshot
    /// on turn 1 to cut latency and token cost (falls back to vision automatically if a11y is empty).
    pub a11y_first: bool,
    /// Optional fast local System-1 provider id (e.g. `"blazr"` or `"ollama"`)
    /// used for quick questions and ambiguous prompt triage before System 2.
    pub system1_provider: Option<String>,
    /// Record compact [`TrajectoryRecord`] entries to local JSONL for offline System-1 training.
    pub record_trajectories: bool,
    /// Optional monitor identifier for multi-monitor capture (`capture_monitor` / `capture_monitor_raw`).
    pub monitor_id: Option<String>,
    /// Optional fallback provider to escalate to when recovery reaches `L2Pivot` or higher.
    #[serde(default)]
    pub fallback_provider: Option<ProviderSpec>,
    /// Optional thinking-level override applied on normal turns (`< L2Pivot`).
    #[serde(default)]
    pub model_thinking_override: Option<crate::provider::ThinkingLevel>,
    /// Optional thinking-level override applied when recovery reaches `L2Pivot` or higher.
    #[serde(default)]
    pub l2_thinking_override: Option<crate::provider::ThinkingLevel>,
    /// When true, attempt local System-1 policies on A11y+CDP candidates before
    /// heavy JPEG/Base64/OCR encoding.
    #[serde(default = "default_true")]
    pub progressive_perception: bool,
    /// Rust-owned trust policy for web URL safety evaluation.
    #[serde(default)]
    pub trust_policy: crate::safety::TrustPolicy,
    /// Origin of the user prompt (`Typed`, `Voice`, or `Api`).
    #[serde(default)]
    pub input_source: crate::session::InputSource,
    /// Optional timeout in milliseconds for `AskUser` prompts (`None` disables timeout).
    #[serde(default = "default_ask_user_timeout_ms")]
    pub ask_user_timeout_ms: Option<u64>,
    /// System-1 tiered action policy settings.
    #[serde(default)]
    pub system1: System1Config,
    /// Action execution pacing preset.
    #[serde(default)]
    pub action_speed: ActionSpeed,
    /// Optional CDP bridge settings.
    #[serde(default)]
    pub cdp: CdpConfig,
    /// Privacy and secure-field masking settings.
    #[serde(default)]
    pub privacy: crate::config::PrivacyConfig,
    /// Execution scope (`FullDesktop`, `AllMonitors`, `Monitor`, `Monitors`, `BackgroundWindow`, or `Windows`).
    #[serde(default)]
    pub scope: ExecutionScope,
    /// Multi-display capture strategy when multiple displays are selected.
    #[serde(default)]
    pub all_displays_mode: crate::config::AllDisplaysMode,
    /// Ranked BCP-47 preferred languages copied from `RuntimeConfig.voice`.
    #[serde(default)]
    pub preferred_languages: Vec<String>,
    /// Assistant reply language policy copied from `RuntimeConfig.voice`.
    #[serde(default)]
    pub response_language_policy: crate::config::ResponseLanguagePolicy,
    /// High-level local vs. hybrid vs. cloud routing profile copied from `RuntimeConfig.execution`.
    #[serde(default)]
    pub routing_profile: crate::config::RoutingProfile,
}

impl RunConfig {
    /// Builds a [`RunConfig`] from [`crate::config::RuntimeConfig`] so CLI, Tauri,
    /// and server surfaces share identical config mapping without drifting.
    #[must_use]
    pub fn from_runtime(
        runtime_cfg: &crate::config::RuntimeConfig,
        scope: ExecutionScope,
        monitor_id: Option<String>,
        trust_policy: crate::safety::TrustPolicy,
        input_source: crate::session::InputSource,
    ) -> Self {
        let fallback_provider = runtime_cfg
            .execution
            .fallback_provider
            .as_deref()
            .and_then(|raw| ProviderSpec::parse(raw).ok());
        let progressive_perception = runtime_cfg.execution.progressive_perception
            && !matches!(
                runtime_cfg.execution.routing_profile,
                crate::config::RoutingProfile::Cloud
            );
        Self {
            max_turns: runtime_cfg.execution.max_turns,
            monitor_id,
            scope,
            system1: runtime_cfg.system1.clone(),
            system1_provider: runtime_cfg.execution.system1_provider.clone(),
            fallback_provider,
            progressive_perception,
            trust_policy,
            input_source,
            action_speed: runtime_cfg.execution.speed,
            cdp: runtime_cfg.cdp.clone(),
            privacy: runtime_cfg.privacy.clone(),
            all_displays_mode: runtime_cfg.execution.all_displays_mode,
            preferred_languages: runtime_cfg.voice.preferred_languages.clone(),
            response_language_policy: runtime_cfg.voice.response_language_policy,
            routing_profile: runtime_cfg.execution.routing_profile,
            ..Self::default()
        }
    }
}

pub(super) struct FallbackFrame {
    pub(super) bytes: Vec<u8>,
    pub(super) mime_type: String,
    pub(super) width: Option<u32>,
    pub(super) height: Option<u32>,
}

fn default_true() -> bool {
    true
}

fn default_ask_user_timeout_ms() -> Option<u64> {
    Some(45_000)
}

impl Default for RunConfig {
    fn default() -> Self {
        Self {
            max_turns: crate::config::DEFAULT_MAX_TURNS,
            observe_screen: true,
            observe_a11y: true,
            max_a11y_nodes: 80,
            speak_replies: false,
            a11y_first: false,
            system1_provider: None,
            record_trajectories: false,
            monitor_id: None,
            fallback_provider: None,
            model_thinking_override: None,
            l2_thinking_override: None,
            progressive_perception: true,
            trust_policy: crate::safety::TrustPolicy::default(),
            input_source: crate::session::InputSource::Typed,
            ask_user_timeout_ms: default_ask_user_timeout_ms(),
            system1: System1Config::default(),
            action_speed: ActionSpeed::default(),
            cdp: CdpConfig::default(),
            privacy: crate::config::PrivacyConfig::default(),
            scope: ExecutionScope::FullDesktop,
            all_displays_mode: crate::config::AllDisplaysMode::default(),
            preferred_languages: Vec::new(),
            response_language_policy: crate::config::ResponseLanguagePolicy::default(),
            routing_profile: crate::config::RoutingProfile::default(),
        }
    }
}

/// Outcome of a single planned step.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StepReport {
    pub turn: usize,
    pub action: Action,
    pub description: String,
    pub safety: SafetyDecision,
    pub executed: bool,
    pub output: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub outcome: Option<gliderun_types::ActionOutcome>,
}

/// Streaming event emitted during a run (shared by CLI and Tauri UI).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[allow(clippy::large_enum_variant)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum RunEvent {
    TurnStarted {
        turn: usize,
        has_screen: bool,
        a11y_nodes: usize,
    },
    Planned {
        turn: usize,
        source: String,
        count: usize,
    },
    StepCompleted(StepReport),
    AwaitingUser(AskUserRequest),
    Interrupted {
        reason: String,
    },
    Finished {
        turns: usize,
        summary: Option<String>,
    },
}

#[derive(Debug)]
pub(super) struct StepExec {
    pub(super) step: StepReport,
    pub(super) outcome: gliderun_types::ActionOutcome,
    pub(super) changed: Option<bool>,
    pub(super) changed_ratio: Option<f32>,
    pub(super) post_frame: Option<RawFrame>,
    pub(super) target_editable: Option<bool>,
    pub(super) target: Option<crate::safety::TargetInfo>,
}

pub(crate) struct ScopeCapture<'a> {
    pub(crate) inner: &'a DesktopBackend,
    pub(crate) monitor_id: Option<&'a str>,
    pub(crate) window_id: Option<&'a str>,
}

impl axp_cu::ScreenCapture for ScopeCapture<'_> {
    fn capture_screen(&self) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::Screenshot>> {
        if let Some(wid) = self.window_id {
            return self.inner.capture_window(wid);
        }
        match self.monitor_id {
            Some(id) => Box::pin(self.inner.capture_monitor(id)),
            None => self.inner.capture_screen(),
        }
    }

    fn capture_raw(&self) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<Option<RawFrame>>> {
        if let Some(wid) = self.window_id {
            return self.inner.capture_window_raw(wid);
        }
        match self.monitor_id {
            Some(id) => Box::pin(async move { self.inner.capture_monitor_raw(id).await }),
            None => self.inner.capture_raw(),
        }
    }
}

pub(super) struct StepSafetyInput<'a> {
    pub(super) step: usize,
    pub(super) skip_settle: bool,
    pub(super) prompt_context: &'a str,
    pub(super) raw_a11y: Option<&'a A11ySnapshot>,
    pub(super) compact_a11y: Option<&'a CompactA11ySnapshot>,
    pub(super) active_window: Option<&'a WindowInfo>,
    pub(super) modal_detected: bool,
    pub(super) recent_copy_window: &'a mut Option<String>,
    pub(super) recent_typed_in_shell: Option<&'a str>,
    pub(super) user_clarifications: &'a [(String, String)],
    pub(super) monitor: Option<&'a UserTakeoverMonitor>,
    pub(super) reused_pre_frame: Option<RawFrame>,
    pub(super) ocr_candidates: &'a [axp_cu::reactive::ActionCandidate],
    pub(super) display: Option<&'a axp_cu::DisplayGeometry>,
    pub(super) monitor_id: Option<&'a str>,
}

/// Final result of running a user prompt.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunOutcome {
    pub prompt: String,
    pub source: String,
    pub mode: ExecutionMode,
    pub backend: String,
    pub turns: usize,
    pub done_summary: Option<String>,
    pub steps: Vec<StepReport>,
}

/// Orchestrates Gliderun prompt execution against a [`DesktopBackend`] using
/// pluggable [`PlannerRegistry`] and [`VoiceRegistry`] harnesses.
pub(super) enum OcrSlot {
    Uninitialized,
    Ready(Option<Arc<dyn OcrEngine>>),
}

/// Race-free cancellation signal pairing an atomic flag with a `tokio::sync::Notify`.
#[derive(Debug, Clone, Default)]
pub struct CancelSignal {
    flag: Arc<AtomicBool>,
    notify: Arc<tokio::sync::Notify>,
}

impl CancelSignal {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn from_flag(flag: Arc<AtomicBool>) -> Self {
        Self {
            flag,
            notify: Arc::new(tokio::sync::Notify::new()),
        }
    }

    pub fn flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.flag)
    }

    pub fn cancel(&self) {
        self.flag.store(true, Ordering::SeqCst);
        self.notify.notify_waiters();
    }

    pub fn is_cancelled(&self) -> bool {
        self.flag.load(Ordering::SeqCst)
    }

    pub async fn cancelled(&self) {
        let notified = self.notify.notified();
        tokio::pin!(notified);
        notified.as_mut().enable();
        if self.is_cancelled() {
            return;
        }
        notified.await;
    }
}

pub(super) struct RunTraceGuard {
    run_id: u64,
    trace_bus: Option<TraceBus>,
    turns_started: Arc<AtomicUsize>,
    finished: bool,
}

impl RunTraceGuard {
    pub(super) fn new(run_id: u64, trace_bus: Option<TraceBus>) -> Self {
        Self {
            run_id,
            trace_bus,
            turns_started: Arc::new(AtomicUsize::new(0)),
            finished: false,
        }
    }

    pub(super) fn turns_started(&self) -> Arc<AtomicUsize> {
        Arc::clone(&self.turns_started)
    }

    pub(super) fn finish(
        &mut self,
        outcome: crate::session::TurnOutcome,
        turns: usize,
        reason: Option<String>,
    ) {
        if self.finished {
            return;
        }
        self.finished = true;
        let effective_turns = if turns > 0 {
            turns
        } else {
            self.turns_started.load(Ordering::Relaxed)
        };
        if let Some(bus) = self.trace_bus.as_ref() {
            bus.emit(TraceEvent::RunFinished {
                run_id: self.run_id,
                outcome,
                turns: effective_turns,
                reason,
                timestamp_ms: now_timestamp_ms(),
            });
        }
    }
}

impl Drop for RunTraceGuard {
    fn drop(&mut self) {
        if !self.finished {
            let turns = self.turns_started.load(Ordering::Relaxed);
            self.finish(
                crate::session::TurnOutcome::Cancelled,
                turns,
                Some("aborted".to_string()),
            );
        }
    }
}
