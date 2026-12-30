//! Optional headless AXP / MCP dev server for Gliderun (`--features dev-server`).

use std::collections::VecDeque;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, Weak};

use axp_core::{
    AxpRuntime, CapToken, Error as AxpError, InProcessFuture, InProcessOutput, InProcessProvider,
    InvocationContext, StateProvider,
};
use axp_cu::{
    A11yFilter, A11yReader, BoxFuture, ScreenCapture, WindowManager, compact_a11y_snapshot,
};
use axp_proto::{CapabilityAnnotations, EnforcementTier, StateEntry, StateSummary};
use axp_transport::{AppState, BasePath, LocalEndpointGuard, ServerPolicy, serve_with_shutdown};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::oneshot;

use gliderun_core::backend::{BackendKind, DesktopBackend};
use gliderun_core::doctor::{run_doctor, run_doctor_async_with_registry};
use gliderun_core::runner::{
    AskUserReply, AskUserRequest, ConfirmDecision, ConfirmRequest, RunConfig, RunOutcome,
};
use gliderun_core::session::{ConversationSession, SharedSession};
use gliderun_core::state::{DeadEnd, RunState};
use gliderun_core::trace::{TraceBus, TraceEvent};
use gliderun_policy::safety::{SafetyContext, evaluate_action_with_context};
use gliderun_providers::config::{ProvidersConfig, default_config_path, load_providers_config};
use gliderun_providers::config_ops::{self, SaveProviderRequest};
use gliderun_providers::live::{LiveRegistry, LiveSession, LiveSessionConfig};
use gliderun_providers::provider::{
    PlanContext, Planner, PlannerRegistry, ProviderSpec, ProviderStatus,
};
use gliderun_providers::voice::{SpeakOptions, TranscribeRequest, VoiceRegistry};
use gliderun_types::ExecutionMode;
use gliderun_types::action::Action;
use gliderun_types::domain::TargetInfo;
use gliderun_types::error::{GlideError, GlideResult};

const MAX_TRACE_EVENTS: usize = 512;

pub(crate) const TOOL_NAMES: [&str; 40] = [
    "gliderun.doctor",
    "gliderun.run",
    "gliderun.observe",
    "gliderun.act",
    "gliderun.annotate",
    "gliderun.stop",
    "gliderun.status",
    "gliderun.confirm",
    "gliderun.ask_user",
    "gliderun.trace",
    "gliderun.safety_eval",
    "gliderun.config",
    "gliderun.providers",
    "gliderun.voice_engines",
    "gliderun.voice_status",
    "gliderun.tts_voices",
    "gliderun.live_providers",
    "gliderun.monitors",
    "gliderun.version",
    "gliderun.provider_get",
    "gliderun.provider_save",
    "gliderun.provider_delete",
    "gliderun.provider_set_disabled",
    "gliderun.provider_test",
    "gliderun.provider_models",
    "gliderun.voice_provider_save",
    "gliderun.credential_set",
    "gliderun.run_audio",
    "gliderun.speak",
    "gliderun.live_start",
    "gliderun.live_audio",
    "gliderun.live_stop",
    "gliderun.session_info",
    "gliderun.session_reset",
    "gliderun.session_seed",
    "gliderun.run_state_seed",
    "gliderun.install_models",
    "gliderun.export_session_log",
    "gliderun.trust_policy_get",
    "gliderun.trust_policy_save",
];

pub(crate) const CONFIG_WRITE_TOOLS: [&str; 7] = [
    "gliderun.trust_policy_save",
    "gliderun.provider_save",
    "gliderun.provider_delete",
    "gliderun.provider_set_disabled",
    "gliderun.voice_provider_save",
    "gliderun.credential_set",
    "gliderun.install_models",
];

/// Return behavioral [`CapabilityAnnotations`] for a `gliderun.*` tool.
pub(crate) fn tool_annotations(name: &str) -> CapabilityAnnotations {
    if CONFIG_WRITE_TOOLS.contains(&name) {
        return CapabilityAnnotations::new()
            .with_read_only(false)
            .with_destructive(true)
            .with_idempotent(false);
    }
    match name {
        "gliderun.doctor"
        | "gliderun.observe"
        | "gliderun.status"
        | "gliderun.trace"
        | "gliderun.safety_eval"
        | "gliderun.config"
        | "gliderun.providers"
        | "gliderun.voice_engines"
        | "gliderun.voice_status"
        | "gliderun.tts_voices"
        | "gliderun.live_providers"
        | "gliderun.monitors"
        | "gliderun.version"
        | "gliderun.provider_get"
        | "gliderun.provider_test"
        | "gliderun.provider_models"
        | "gliderun.session_info"
        | "gliderun.trust_policy_get" => CapabilityAnnotations::new()
            .with_read_only(true)
            .with_destructive(false)
            .with_idempotent(true),
        "gliderun.session_reset" | "gliderun.export_session_log" => CapabilityAnnotations::new()
            .with_read_only(false)
            .with_destructive(true)
            .with_idempotent(false),
        "gliderun.stop" => CapabilityAnnotations::new()
            .with_read_only(false)
            .with_destructive(false)
            .with_idempotent(true),
        _ => CapabilityAnnotations::new()
            .with_read_only(false)
            .with_destructive(false)
            .with_idempotent(false),
    }
}

/// Resolve the effective maximum [`ExecutionMode`] given the configured cap
/// and the `allow_live` override.
#[must_use]
pub fn effective_max_mode(max_mode: ExecutionMode, allow_live: bool) -> ExecutionMode {
    match max_mode {
        ExecutionMode::Live if !allow_live => ExecutionMode::Confirm,
        ExecutionMode::Confirm if allow_live => ExecutionMode::Live,
        other => other,
    }
}

/// Return `true` when `requested` is permitted under `max_mode`.
#[must_use]
pub fn mode_allowed(max_mode: ExecutionMode, requested: ExecutionMode) -> bool {
    match max_mode {
        ExecutionMode::DryRun => requested == ExecutionMode::DryRun,
        ExecutionMode::Guide => matches!(requested, ExecutionMode::DryRun | ExecutionMode::Guide),
        ExecutionMode::Confirm => matches!(
            requested,
            ExecutionMode::DryRun | ExecutionMode::Guide | ExecutionMode::Confirm
        ),
        ExecutionMode::Live => true,
    }
}

/// Configuration for the headless AXP / MCP dev server.
#[derive(Debug, Clone)]
pub struct DevServerConfig {
    /// Socket address to bind (defaults to `127.0.0.1:0`).
    pub bind: SocketAddr,
    /// Optional bearer token for `session.open` and MCP requests.
    /// When `None`, a random hex token is generated automatically.
    pub bootstrap_token: Option<String>,
    /// Whether to publish a local discovery manifest via [`LocalEndpointGuard`].
    pub publish_discovery: bool,
    /// Application name used for local discovery.
    pub app_name: String,
    /// Maximum execution mode permitted on this server (defaults to `ExecutionMode::Confirm`).
    pub max_mode: ExecutionMode,
    /// Whether `ExecutionMode::Live` is permitted (defaults to `false`).
    pub allow_live: bool,
    /// Whether config-mutating and model-install tools are permitted (defaults to `false`).
    pub allow_config_write: bool,
}

impl Default for DevServerConfig {
    fn default() -> Self {
        Self {
            bind: SocketAddr::from(([127, 0, 0, 1], 0)),
            bootstrap_token: None,
            publish_discovery: false,
            app_name: "gliderun".to_string(),
            max_mode: ExecutionMode::Confirm,
            allow_live: false,
            allow_config_write: false,
        }
    }
}

/// Handle to a running dev server instance.
#[derive(Debug, Clone)]
pub struct RunningDevServer {
    pub addr: SocketAddr,
    pub bootstrap_token: String,
    pub state: Arc<DevServerState>,
}

type SharedLiveSession = Arc<tokio::sync::Mutex<Box<dyn LiveSession>>>;

/// Thread-safe shared state for the Gliderun dev server.
pub struct DevServerState {
    inner: Mutex<DevServerStateInner>,
    session: SharedSession,
    live_session: tokio::sync::Mutex<Option<SharedLiveSession>>,
    pub(crate) supervisor: Arc<gliderun_core::task_runtime::TaskSupervisor>,
    screen_hub: Mutex<Option<(BackendKind, Arc<gliderun_core::screen_hub::WarmScreenHub>)>>,
}

impl Drop for DevServerState {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.screen_hub.lock()
            && let Some((_, hub)) = guard.take()
        {
            hub.stop();
        }
    }
}

impl std::fmt::Debug for DevServerState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DevServerState")
            .field("inner", &self.inner)
            .finish_non_exhaustive()
    }
}

impl Default for DevServerState {
    fn default() -> Self {
        let session = Arc::new(Mutex::new(ConversationSession::new_in_memory()));
        let supervisor = Arc::new(gliderun_core::task_runtime::TaskSupervisor::new(
            Arc::clone(&session),
            None,
        ));
        Self {
            inner: Mutex::new(DevServerStateInner::default()),
            session,
            live_session: tokio::sync::Mutex::new(None),
            supervisor,
            screen_hub: Mutex::new(None),
        }
    }
}

#[derive(Debug)]
struct DevServerStateInner {
    status: &'static str,
    status_rev: u64,
    run_id: Option<String>,
    pending_confirm: Option<(String, ConfirmRequest, oneshot::Sender<ConfirmDecision>)>,
    pending_ask_user: Option<(String, AskUserRequest, oneshot::Sender<AskUserReply>)>,
    trace_events: VecDeque<TraceEvent>,
    trace_offset: usize,
    trace_rev: u64,
    session_rev: u64,
    run_state_rev: u64,
    config_rev: u64,
    seeded_run_state: Option<RunState>,
    live_active: bool,
    last_outcome: Option<RunOutcome>,
    last_error: Option<String>,
}

impl Default for DevServerStateInner {
    fn default() -> Self {
        Self {
            status: "idle",
            status_rev: 1,
            run_id: None,
            pending_confirm: None,
            pending_ask_user: None,
            trace_events: VecDeque::with_capacity(MAX_TRACE_EVENTS),
            trace_offset: 0,
            trace_rev: 1,
            session_rev: 1,
            run_state_rev: 1,
            config_rev: 1,
            seeded_run_state: None,
            live_active: false,
            last_outcome: None,
            last_error: None,
        }
    }
}

impl DevServerState {
    /// Create a new idle [`DevServerState`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Return a handle to the shared conversation session.
    pub fn session(&self) -> SharedSession {
        Arc::clone(&self.session)
    }

    /// Stop background resources owned by this state (e.g. [`WarmScreenHub`]).
    pub fn shutdown(&self) {
        let _ = self.supervisor.cancel(None);
        if let Some((_, hub)) = self
            .screen_hub
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            hub.stop();
        }
    }

    /// Lazily start and return a [`WarmScreenHub`] for native backends.
    /// Always returns `None` for [`BackendKind::Demo`].
    pub(crate) fn screen_hub_for_backend(
        &self,
        backend_kind: BackendKind,
    ) -> Option<Arc<gliderun_core::screen_hub::WarmScreenHub>> {
        if backend_kind == BackendKind::Demo {
            return None;
        }
        let mut guard = self.screen_hub.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((cached_kind, hub)) = guard.as_ref() {
            if *cached_kind == backend_kind {
                return Some(Arc::clone(hub));
            }
            if let Some((_, old_hub)) = guard.take() {
                old_hub.stop();
            }
        }
        let backend = DesktopBackend::resolve(backend_kind).ok()?;
        if matches!(backend, DesktopBackend::Demo) {
            return None;
        }
        let hub = Arc::new(gliderun_core::screen_hub::WarmScreenHub::start(Arc::new(
            backend,
        )));
        *guard = Some((backend_kind, Arc::clone(&hub)));
        Some(hub)
    }

    fn session_snapshot(&self) -> Value {
        match self.session.lock() {
            Ok(guard) => guard.snapshot(),
            Err(poisoned) => poisoned.into_inner().snapshot(),
        }
    }

    fn bump_config_rev(&self) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.config_rev += 1;
    }

    fn trace_events_snapshot(&self) -> Vec<gliderun_core::TraceEvent> {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.trace_events.iter().cloned().collect()
    }

    fn push_trace(&self, event: TraceEvent) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if inner.trace_events.len() >= MAX_TRACE_EVENTS {
            inner.trace_events.pop_front();
            inner.trace_offset += 1;
        }
        inner.trace_events.push_back(event);
        inner.trace_rev += 1;
    }

    fn snapshot_status(&self) -> Value {
        let sup_confirm = self.supervisor.pending_confirm_snapshot();
        let sup_ask = self.supervisor.pending_ask_user_snapshot();
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let pending_confirm = sup_confirm
            .map(|req| {
                json!({
                    "id": req.id,
                    "turn": req.turn,
                    "description": req.description,
                    "safety": req.safety,
                })
            })
            .or_else(|| {
                inner.pending_confirm.as_ref().map(|(id, req, _)| {
                    json!({
                        "id": id,
                        "turn": req.turn,
                        "description": req.description,
                        "safety": req.safety,
                    })
                })
            });
        let pending_ask_user = sup_ask
            .map(|req| {
                json!({
                    "id": req.id,
                    "turn": req.turn,
                    "question": req.question,
                })
            })
            .or_else(|| {
                inner.pending_ask_user.as_ref().map(|(id, req, _)| {
                    json!({
                        "id": id,
                        "turn": req.turn,
                        "question": req.question,
                    })
                })
            });
        json!({
            "state": inner.status,
            "version": env!("CARGO_PKG_VERSION"),
            "live_active": inner.live_active,
            "run_id": inner.run_id,
            "pending_confirm": pending_confirm,
            "pending_ask_user": pending_ask_user,
            "last_outcome": inner.last_outcome,
            "last_error": inner.last_error,
            "trace_count": inner.trace_offset + inner.trace_events.len(),
        })
    }

    fn read_trace(&self, since_index: Option<usize>, limit: Option<usize>) -> Value {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let start_abs = since_index.unwrap_or(inner.trace_offset);
        let skip = start_abs.saturating_sub(inner.trace_offset);
        let max_items = limit.unwrap_or(usize::MAX);
        let events: Vec<TraceEvent> = inner
            .trace_events
            .iter()
            .skip(skip)
            .take(max_items)
            .cloned()
            .collect();
        let next_index = inner.trace_offset + inner.trace_events.len();
        json!({
            "events": events,
            "next_index": next_index,
        })
    }

    fn status_snapshot(&self) -> Value {
        self.snapshot_status()
    }

    fn trace_since(&self, since_index: usize) -> (Vec<TraceEvent>, usize) {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let skip = since_index.saturating_sub(inner.trace_offset);
        let events: Vec<TraceEvent> = inner.trace_events.iter().skip(skip).cloned().collect();
        let next_offset = inner.trace_offset + inner.trace_events.len();
        (events, next_offset)
    }
}

fn axp_invalid_params(msg: impl Into<String>) -> AxpError {
    AxpError::InvalidParams { reason: msg.into() }
}

fn axp_exec_err(msg: impl Into<String>) -> AxpError {
    AxpError::ExecutionFailed { reason: msg.into() }
}

fn json_out<T: Serialize>(value: &T) -> axp_core::Result<InProcessOutput> {
    InProcessOutput::json(value)
}

fn json_value_with_ctx(
    mut v: Value,
    axp_session_id: &str,
    axp_job_id: &str,
) -> axp_core::Result<InProcessOutput> {
    if let Some(map) = v.as_object_mut() {
        map.insert(
            "axp_session_id".to_string(),
            Value::String(axp_session_id.to_string()),
        );
        map.insert(
            "axp_job_id".to_string(),
            Value::String(axp_job_id.to_string()),
        );
    }
    InProcessOutput::json(&v)
}

fn json_out_with_ctx<T: Serialize>(
    value: &T,
    axp_session_id: &str,
    axp_job_id: &str,
) -> axp_core::Result<InProcessOutput> {
    let v = serde_json::to_value(value).map_err(|e| axp_exec_err(e.to_string()))?;
    json_value_with_ctx(v, axp_session_id, axp_job_id)
}

const STATE_URI_STATUS: &str = "gliderun://status";
const STATE_URI_TRACE: &str = "gliderun://trace";
const STATE_URI_SESSION: &str = "gliderun://session";
const STATE_URI_RUN_STATE: &str = "gliderun://run_state";
const STATE_URI_CONFIG: &str = "gliderun://config";

pub(crate) struct DevServerStateProvider(pub(crate) Weak<DevServerState>);

impl StateProvider for DevServerStateProvider {
    fn list(&self, prefix: Option<&str>) -> Vec<StateSummary> {
        let Some(state) = self.0.upgrade() else {
            return Vec::new();
        };
        let (status_rev, trace_rev, session_rev, run_state_rev, config_rev) = {
            let inner = state.inner.lock().unwrap_or_else(|e| e.into_inner());
            (
                inner.status_rev,
                inner.trace_rev,
                inner.session_rev,
                inner.run_state_rev,
                inner.config_rev,
            )
        };
        let uris = [
            (STATE_URI_STATUS, status_rev),
            (STATE_URI_TRACE, trace_rev),
            (STATE_URI_SESSION, session_rev),
            (STATE_URI_RUN_STATE, run_state_rev),
            (STATE_URI_CONFIG, config_rev),
        ];
        uris.into_iter()
            .filter(|(uri, _)| prefix.is_none_or(|p| uri.starts_with(p)))
            .map(|(uri, revision)| StateSummary::new(uri, "application/json", revision))
            .collect()
    }

    fn read(&self, uri: &str) -> Option<StateEntry> {
        let state = self.0.upgrade()?;
        let (value, revision) = match uri {
            STATE_URI_STATUS => {
                let rev = state
                    .inner
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .status_rev;
                (state.status_snapshot(), rev)
            }
            STATE_URI_TRACE => {
                let rev = state
                    .inner
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .trace_rev;
                let (events, next_offset) = state.trace_since(0);
                (
                    json!({
                        "events": events,
                        "next_offset": next_offset,
                    }),
                    rev,
                )
            }
            STATE_URI_SESSION => {
                let rev = state
                    .inner
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .session_rev;
                (state.session_snapshot(), rev)
            }
            STATE_URI_RUN_STATE => {
                let inner = state.inner.lock().unwrap_or_else(|e| e.into_inner());
                let val = serde_json::to_value(&inner.seeded_run_state).unwrap_or(Value::Null);
                (val, inner.run_state_rev)
            }
            STATE_URI_CONFIG => {
                let rev = state
                    .inner
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .config_rev;
                let cfg = load_providers_config(None).ok().flatten();
                (
                    json!({
                        "config_path": default_config_path(),
                        "config": cfg,
                    }),
                    rev,
                )
            }
            _ => return None,
        };
        Some(StateEntry::new(uri, "application/json", revision, value))
    }
}

#[derive(Debug, Deserialize)]
struct DoctorArgs {
    #[serde(default)]
    async_probe: bool,
}

#[derive(Debug, Clone, Default, Deserialize)]
struct ScriptedPlanConfig {
    #[serde(default)]
    delay_ms: u64,
    #[serde(default)]
    turns: Vec<Vec<Action>>,
    #[serde(default)]
    repeat_last: bool,
    #[serde(default)]
    semantic_judge_mode: Option<String>,
}

struct DevSemanticJudge {
    mode: String,
}

impl gliderun_policy::safety::SemanticSafetyJudge for DevSemanticJudge {
    fn judge<'a>(
        &'a self,
        _action: &'a Action,
        _ctx: &'a gliderun_policy::safety::SafetyContext<'a>,
    ) -> axp_cu::BoxFuture<'a, gliderun_types::domain::SemanticJudgeVerdict> {
        let mode = self.mode.clone();
        Box::pin(async move {
            if mode == "confirm_strict" {
                gliderun_types::domain::SemanticJudgeVerdict::ConfirmStrict {
                    reason: "dev semantic judge flagged action".into(),
                }
            } else {
                gliderun_types::domain::SemanticJudgeVerdict::Safe
            }
        })
    }
}

struct ScriptedDevPlanner {
    config: ScriptedPlanConfig,
    turn_idx: AtomicUsize,
}

impl ScriptedDevPlanner {
    fn new(config: ScriptedPlanConfig) -> Self {
        Self {
            config,
            turn_idx: AtomicUsize::new(0),
        }
    }
}

impl Planner for ScriptedDevPlanner {
    fn id(&self) -> &str {
        "dev-scripted"
    }

    fn default_model(&self) -> &str {
        "scripted"
    }

    fn status(&self) -> ProviderStatus {
        ProviderStatus {
            id: "dev-scripted".into(),
            aliases: Vec::new(),
            default_model: "scripted".into(),
            kind: "scripted".into(),
            available: true,
            source: "dev-server".into(),
            detail_hint: None,
        }
    }

    fn plan<'a>(
        &'a self,
        _model: &'a str,
        _ctx: &'a PlanContext,
    ) -> BoxFuture<'a, GlideResult<Vec<Action>>> {
        Box::pin(async move {
            if self.config.delay_ms > 0 {
                tokio::time::sleep(std::time::Duration::from_millis(self.config.delay_ms)).await;
            }
            let idx = self.turn_idx.fetch_add(1, Ordering::SeqCst);
            let actions = if let Some(turn) = self.config.turns.get(idx) {
                turn.clone()
            } else if self.config.repeat_last {
                self.config.turns.last().cloned().unwrap_or_else(|| {
                    vec![Action::Done {
                        summary: "scripted complete".into(),
                    }]
                })
            } else {
                vec![Action::Done {
                    summary: "scripted complete".into(),
                }]
            };
            Ok(actions)
        })
    }
}

#[derive(Debug, Deserialize)]
struct RunArgs {
    prompt: String,
    mode: Option<String>,
    provider: Option<String>,
    backend: Option<String>,
    monitor_id: Option<String>,
    window_id: Option<String>,
    #[serde(default)]
    allow_focus_fallback: bool,
    max_turns: Option<usize>,
    l2_thinking_override: Option<String>,
    fallback_provider: Option<String>,
    trust_policy: Option<gliderun_policy::safety::TrustPolicy>,
    ask_user_timeout_ms: Option<u64>,
    #[serde(default)]
    yes: bool,
    #[serde(default = "default_true")]
    wait: bool,
    #[serde(default = "default_true")]
    use_session: bool,
    #[serde(default)]
    scripted: Option<ScriptedPlanConfig>,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Deserialize)]
struct ConfirmArgs {
    id: String,
    decision: String,
}

#[derive(Debug, Deserialize)]
struct AskUserArgs {
    id: String,
    kind: String,
    text: Option<String>,
}

#[derive(Debug, Deserialize)]
struct TraceArgs {
    since_index: Option<usize>,
    limit: Option<usize>,
}

#[derive(Debug, Deserialize)]
struct SafetyEvalArgs {
    action: Action,
    prompt_context: Option<String>,
    target: Option<TargetInfo>,
    active_window_title: Option<String>,
    active_window_app: Option<String>,
    #[serde(default)]
    modal_detected: bool,
    #[serde(default)]
    trust_policy: Option<gliderun_policy::safety::TrustPolicy>,
}

#[derive(Debug, Deserialize)]
struct ConfigArgs {
    #[serde(default)]
    include_voice: bool,
}

fn parse_mode(raw: Option<&str>) -> Result<ExecutionMode, AxpError> {
    match raw.unwrap_or("dry_run") {
        "dry_run" => Ok(ExecutionMode::DryRun),
        "confirm" => Ok(ExecutionMode::Confirm),
        "guide" => Ok(ExecutionMode::Guide),
        "live" => Ok(ExecutionMode::Live),
        other => Err(axp_invalid_params(format!(
            "unsupported execution mode: {other}"
        ))),
    }
}

fn parse_backend(raw: Option<&str>) -> Result<BackendKind, AxpError> {
    match raw.unwrap_or("demo") {
        "demo" => Ok(BackendKind::Demo),
        "auto" => Ok(BackendKind::Auto),
        "linux" => Ok(BackendKind::Linux),
        "macos" => Ok(BackendKind::Macos),
        "windows" => Ok(BackendKind::Windows),
        other => Err(axp_invalid_params(format!("unsupported backend: {other}"))),
    }
}

struct RunExecParams {
    run_id: String,
    prompt: String,
    mode: ExecutionMode,
    provider: Option<String>,
    backend_kind: BackendKind,
    monitor_id: Option<String>,
    window_id: Option<String>,
    allow_focus_fallback: bool,
    max_turns: Option<usize>,
    l2_thinking_override: Option<String>,
    fallback_provider: Option<String>,
    ask_user_timeout_ms: Option<u64>,
    auto_yes: bool,
    use_session: bool,
    scripted: Option<ScriptedPlanConfig>,
    trust_policy: Option<gliderun_policy::safety::TrustPolicy>,
}

struct RunActiveGuard {
    state: Arc<DevServerState>,
    run_id: String,
    armed: bool,
}

impl Drop for RunActiveGuard {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        let mut inner = self.state.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.status = "idle";
        inner.pending_confirm = None;
        inner.pending_ask_user = None;
        if inner.run_id.as_deref() == Some(self.run_id.as_str()) {
            inner.run_id = None;
        }
        inner.status_rev += 1;
    }
}

async fn execute_run(
    state: Arc<DevServerState>,
    params: RunExecParams,
) -> Result<RunOutcome, String> {
    let mut active_guard = RunActiveGuard {
        state: Arc::clone(&state),
        run_id: params.run_id.clone(),
        armed: true,
    };
    let trace_bus = TraceBus::new(256);
    let mut rx = trace_bus.subscribe();

    let state_for_trace = Arc::clone(&state);
    let trace_task = tokio::spawn(async move {
        loop {
            match rx.recv().await {
                Ok(ev) => state_for_trace.push_trace(ev),
                Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
                Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
            }
        }
    });

    let semantic_judge_mode = params
        .scripted
        .as_ref()
        .and_then(|s| s.semantic_judge_mode.clone());
    let (provider_spec, custom_planners) =
        if params.scripted.is_some() || params.provider.as_deref() == Some("dev-scripted") {
            let scripted_cfg = params.scripted.unwrap_or_default();
            let mut planners = PlannerRegistry::with_defaults();
            planners.register(Arc::new(ScriptedDevPlanner::new(scripted_cfg)));
            (
                ProviderSpec {
                    provider: "dev-scripted".into(),
                    model: Some("scripted".into()),
                },
                Some(Arc::new(planners)),
            )
        } else {
            let spec = match params.provider.as_deref() {
                Some(name) => ProviderSpec::parse(name).map_err(|e| e.to_string())?,
                None => ProviderSpec::demo(),
            };
            (spec, None)
        };
    let semantic_judge: Option<Arc<dyn gliderun_policy::safety::SemanticSafetyJudge>> =
        Some(match semantic_judge_mode {
            Some(mode) => Arc::new(DevSemanticJudge { mode }),
            None => Arc::new(gliderun_policy::safety::HeuristicSemanticSafetyJudge),
        });
    let l2_thinking_override = params
        .l2_thinking_override
        .as_deref()
        .map(gliderun_providers::config_ops::parse_thinking_level)
        .transpose()
        .map_err(|e| e.to_string())?;
    let fallback_provider = params
        .fallback_provider
        .as_deref()
        .map(ProviderSpec::parse)
        .transpose()
        .map_err(|e| e.to_string())?;
    let scope = if let Some(win_id) = &params.window_id {
        let backend = DesktopBackend::resolve(params.backend_kind).map_err(|e| e.to_string())?;
        gliderun_core::runner::resolve_background_window_scope(
            &backend,
            win_id,
            params.allow_focus_fallback,
        )
        .await
        .map_err(|e| e.to_string())?
    } else {
        gliderun_types::domain::ExecutionScope::FullDesktop
    };
    let (scope, monitor_id) =
        gliderun_core::runner::normalize_scope_and_monitor(scope, params.monitor_id);
    let hub_eligible =
        gliderun_core::runner::is_single_monitor_hub_eligible(&scope, monitor_id.as_deref());
    let defaults = RunConfig::default();
    let runtime_max_turns = gliderun_providers::config::load_runtime_config(None)
        .ok()
        .flatten()
        .map(|cfg| cfg.execution.max_turns)
        .unwrap_or(defaults.max_turns);
    let runtime_voice = gliderun_providers::config::load_runtime_config(None)
        .ok()
        .flatten()
        .map(|cfg| cfg.voice)
        .unwrap_or_default();
    let config = RunConfig {
        max_turns: params.max_turns.unwrap_or(runtime_max_turns),
        monitor_id,
        scope,
        fallback_provider,
        l2_thinking_override,
        ask_user_timeout_ms: params.ask_user_timeout_ms.or(defaults.ask_user_timeout_ms),
        preferred_languages: runtime_voice.preferred_languages,
        response_language_policy: runtime_voice.response_language_policy,
        ..defaults
    };
    let effective_policy = params.trust_policy.unwrap_or_else(|| {
        gliderun_policy::safety::load_trust_policy(
            &gliderun_policy::safety::default_safety_config_path(),
        )
    });
    let seeded_state = {
        let mut inner = state.inner.lock().unwrap_or_else(|e| e.into_inner());
        let taken = inner.seeded_run_state.take();
        if taken.is_some() {
            inner.run_state_rev += 1;
        }
        taken
    };
    let screen_hub = if hub_eligible {
        state.screen_hub_for_backend(params.backend_kind)
    } else {
        None
    };
    // `auto_yes` is intentionally ignored here: `Confirm`-risk actions always
    // require explicit user approval via `gliderun.confirm`.
    let _ = params.auto_yes;
    let spec = gliderun_core::task_runtime::RunSpec {
        prompt: params.prompt,
        source: gliderun_types::domain::InputSource::Typed,
        kind: gliderun_core::task_runtime::TaskKind::ComputerUse,
        mode: params.mode,
        provider: provider_spec,
        backend_kind: params.backend_kind,
        scope: config.scope.clone(),
        scope_override: None,
        config,
        trust_policy: Some(effective_policy),
        target_window: None,
        use_session: params.use_session,
        initial_run_state: seeded_state,
        semantic_judge,
        custom_planners,
        voice: None,
        cached_ocr: None,
        trace_bus: Some(trace_bus),
        screen_hub,
        capture_guard: None,
    };

    let handle = state
        .supervisor
        .submit_computer_use(spec)
        .map_err(|e| e.to_string())?;
    let result = handle.wait().await;
    let _ = trace_task.await;

    active_guard.armed = false;
    let mut inner = state.inner.lock().unwrap_or_else(|e| e.into_inner());
    inner.status = "idle";
    inner.status_rev += 1;
    inner.pending_confirm = None;
    inner.pending_ask_user = None;
    if inner.run_id.as_deref() == Some(params.run_id.as_str()) {
        inner.run_id = None;
    }

    match result {
        Ok(outcome) => {
            inner.last_outcome = Some(outcome.clone());
            inner.last_error = None;
            Ok(outcome)
        }
        Err(err) => {
            let msg = err.to_string();
            inner.last_error = Some(msg.clone());
            Err(msg)
        }
    }
}

fn canonicalize_with_ancestor(path: &std::path::Path) -> std::io::Result<std::path::PathBuf> {
    let mut suffix_parts: Vec<std::ffi::OsString> = Vec::new();
    let mut cur = path;
    while !cur.exists() {
        let Some(name) = cur.file_name() else {
            break;
        };
        suffix_parts.push(name.to_os_string());
        let Some(parent) = cur.parent() else {
            break;
        };
        cur = parent;
    }
    let mut resolved = std::fs::canonicalize(cur)?;
    for part in suffix_parts.into_iter().rev() {
        resolved.push(part);
    }
    Ok(resolved)
}

fn resolve_safe_export_path(raw: &std::path::Path) -> Result<std::path::PathBuf, AxpError> {
    use std::path::Component;

    if raw.as_os_str().is_empty() {
        return Err(axp_invalid_params("export path cannot be empty"));
    }
    for comp in raw.components() {
        if matches!(comp, Component::ParentDir) {
            return Err(axp_invalid_params(
                "export path must not contain parent directory traversal (`..`)",
            ));
        }
    }

    let sessions_dir = gliderun_core::trace::default_sessions_dir();
    let candidate = if raw.is_relative() {
        sessions_dir.join(raw)
    } else {
        raw.to_path_buf()
    };

    let resolved = canonicalize_with_ancestor(&candidate)
        .map_err(|e| axp_invalid_params(format!("invalid export path ancestor: {e}")))?;
    let canon_sessions = canonicalize_with_ancestor(&sessions_dir)
        .map_err(|e| axp_exec_err(format!("failed to resolve sessions directory: {e}")))?;
    let canon_temp = canonicalize_with_ancestor(&std::env::temp_dir())
        .map_err(|e| axp_exec_err(format!("failed to resolve temp directory: {e}")))?;

    let in_sessions = resolved.starts_with(&canon_sessions) && resolved != canon_sessions;
    let in_temp = resolved.starts_with(&canon_temp) && resolved != canon_temp;
    if !in_sessions && !in_temp {
        return Err(axp_invalid_params(
            "export path must reside inside the Gliderun sessions directory or system temp directory",
        ));
    }

    Ok(resolved)
}

/// Build the `gliderun` [`InProcessProvider`] exposing all control-plane tools.
pub fn build_gliderun_provider(
    state: Arc<DevServerState>,
    allow_live: bool,
) -> Result<InProcessProvider, String> {
    build_gliderun_provider_with_options(state, allow_live, false)
}

/// Build the `gliderun` [`InProcessProvider`] with explicit live and config-write permissions.
pub fn build_gliderun_provider_with_options(
    state: Arc<DevServerState>,
    allow_live: bool,
    allow_config_write: bool,
) -> Result<InProcessProvider, String> {
    build_gliderun_provider_with_max_mode(
        state,
        allow_live,
        allow_config_write,
        ExecutionMode::Confirm,
    )
}

/// Build the `gliderun` [`InProcessProvider`] with explicit mode-cap, live, and config-write permissions.
pub(crate) fn build_gliderun_provider_with_max_mode(
    state: Arc<DevServerState>,
    allow_live: bool,
    allow_config_write: bool,
    max_mode: ExecutionMode,
) -> Result<InProcessProvider, String> {
    let effective_max = effective_max_mode(max_mode, allow_live);
    let doctor_state = Arc::clone(&state);
    let run_state = Arc::clone(&state);
    let observe_state = Arc::clone(&state);
    let act_state = Arc::clone(&state);
    let stop_state = Arc::clone(&state);
    let status_state = Arc::clone(&state);
    let confirm_state = Arc::clone(&state);
    let ask_state = Arc::clone(&state);
    let trace_state = Arc::clone(&state);
    let export_log_state = Arc::clone(&state);

    let provider = InProcessProvider::builder("gliderun")
        .capability_with_meta(
            "gliderun.doctor",
            "Run environment, backend, and provider health diagnostics",
            "doctor(async_probe?: bool) -> DoctorReport",
            json!({
                "type": "object",
                "properties": {
                    "async_probe": { "type": "boolean" }
                },
                "additionalProperties": false
            }),
            None,
            Some(tool_annotations("gliderun.doctor")),
            move |args: &Value, _ctx: InvocationContext| -> InProcessFuture<'_> {
                let _state = Arc::clone(&doctor_state);
                Box::pin(async move {
                    let parsed: DoctorArgs = serde_json::from_value(args.clone())
                        .map_err(|e| axp_invalid_params(format!("invalid doctor args: {e}")))?;
                    let report = if parsed.async_probe {
                        let cfg = load_providers_config(None).ok().flatten();
                        let reg = PlannerRegistry::load_default()
                            .unwrap_or_else(|_| PlannerRegistry::with_defaults());
                        let voice = VoiceRegistry::with_defaults_and_config(cfg.as_ref());
                        run_doctor_async_with_registry(&reg, &voice).await
                    } else {
                        run_doctor()
                    };
                    json_out(&report)
                })
            },
        )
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
            "gliderun.trace",
            "Read buffered execution trace events from the ring buffer",
            "trace(since_index?: integer, limit?: integer) -> { events: TraceEvent[], next_index: integer }",
            json!({
                "type": "object",
                "properties": {
                    "since_index": { "type": "integer", "minimum": 0 },
                    "limit": { "type": "integer", "minimum": 1 }
                },
                "additionalProperties": false
            }),
            None,
            Some(tool_annotations("gliderun.trace")),
            move |args: &Value, _ctx: InvocationContext| -> InProcessFuture<'_> {
                let state = Arc::clone(&trace_state);
                Box::pin(async move {
                    let parsed: TraceArgs = serde_json::from_value(args.clone())
                        .map_err(|e| axp_invalid_params(format!("invalid trace args: {e}")))?;
                    json_out(&state.read_trace(parsed.since_index, parsed.limit))
                })
            },
        )
        .capability_with_meta(
            "gliderun.safety_eval",
            "Evaluate an action against the default-safe policy gate",
            "safety_eval(action: Action, prompt_context?: string, target?: TargetInfo, active_window_title?: string, active_window_app?: string, modal_detected?: bool) -> SafetyDecision",
            json!({
                "type": "object",
                "properties": {
                    "action": { "type": "object" },
                    "prompt_context": { "type": "string" },
                    "target": { "type": "object" },
                    "active_window_title": { "type": "string" },
                    "active_window_app": { "type": "string" },
                    "modal_detected": { "type": "boolean" },
                    "trust_policy": { "type": "object" }
                },
                "required": ["action"],
                "additionalProperties": false
            }),
            None,
            Some(tool_annotations("gliderun.safety_eval")),
            move |args: &Value, _ctx: InvocationContext| -> InProcessFuture<'_> {
                Box::pin(async move {
                    let parsed: SafetyEvalArgs = serde_json::from_value(args.clone())
                        .map_err(|e| axp_invalid_params(format!("invalid safety_eval args: {e}")))?;
                    let ctx = SafetyContext {
                        prompt_context: parsed.prompt_context.as_deref().unwrap_or(""),
                        target: parsed.target.as_ref(),
                        active_window_title: parsed.active_window_title.as_deref(),
                        active_window_app: parsed.active_window_app.as_deref(),
                        modal_detected: parsed.modal_detected,
                        recent_copy_window: None,
                        recent_typed_in_shell: None,
                        user_clarifications: &[],
                        trust_policy: parsed
                            .trust_policy
                            .unwrap_or_else(gliderun_policy::safety::TrustPolicy::load_default),
                        execution_mode: ExecutionMode::Confirm,
                    };
                    let decision = evaluate_action_with_context(&parsed.action, &ctx);
                    json_out(&decision)
                })
            },
        )
        .capability_with_meta(
            "gliderun.trust_policy_get",
            "Return the active Rust-owned TrustPolicy from safety.toml",
            "trust_policy_get() -> TrustPolicy",
            json!({
                "type": "object",
                "properties": {},
                "additionalProperties": false
            }),
            None,
            Some(tool_annotations("gliderun.trust_policy_get")),
            |_args: &Value, _ctx: InvocationContext| -> InProcessFuture<'_> {
                Box::pin(async move {
                    let policy = gliderun_policy::safety::TrustPolicy::load_default();
                    json_out(&policy)
                })
            },
        )
        .capability_with_meta(
            "gliderun.trust_policy_save",
            "Save TrustPolicy to safety.toml (requires --allow-config-write)",
            "trust_policy_save(preset?: string, trusted_hosts?: string[]) -> TrustPolicy",
            json!({
                "type": "object",
                "properties": {
                    "preset": { "type": "string", "enum": ["smooth", "balanced", "strict"] },
                    "trusted_hosts": { "type": "array", "items": { "type": "string" } }
                },
                "additionalProperties": false
            }),
            None,
            Some(tool_annotations("gliderun.trust_policy_save")),
            move |args: &Value, _ctx: InvocationContext| -> InProcessFuture<'_> {
                Box::pin(async move {
                    if !allow_config_write {
                        return Err(axp_invalid_params(
                            "trust_policy_save requires --allow-config-write",
                        ));
                    }
                    let mut policy = gliderun_policy::safety::TrustPolicy::load_default();
                    if let Some(preset_val) = args.get("preset") {
                        let preset: gliderun_types::domain::SafetyPreset =
                            serde_json::from_value(preset_val.clone()).map_err(|e| {
                                axp_invalid_params(format!("invalid preset: {e}"))
                            })?;
                        policy.preset = preset;
                    }
                    if let Some(hosts_val) = args.get("trusted_hosts") {
                        let hosts: Vec<String> =
                            serde_json::from_value(hosts_val.clone()).map_err(|e| {
                                axp_invalid_params(format!("invalid trusted_hosts: {e}"))
                            })?;
                        policy.trusted_hosts = hosts;
                    }
                    policy
                        .save_default()
                        .map_err(axp_invalid_params)?;
                    let reloaded = gliderun_policy::safety::TrustPolicy::load_default();
                    json_out(&reloaded)
                })
            },
        )
        .capability_with_meta(
            "gliderun.config",
            "Inspect loaded configuration, providers, and voice engines",
            "config(include_voice?: bool) -> ConfigSnapshot",
            json!({
                "type": "object",
                "properties": {
                    "include_voice": { "type": "boolean" }
                },
                "additionalProperties": false
            }),
            None,
            Some(tool_annotations("gliderun.config")),
            move |args: &Value, _ctx: InvocationContext| -> InProcessFuture<'_> {
                Box::pin(async move {
                    let parsed: ConfigArgs = serde_json::from_value(args.clone())
                        .map_err(|e| axp_invalid_params(format!("invalid config args: {e}")))?;
                    let cfg: Option<ProvidersConfig> =
                        load_providers_config(None).map_err(|e| axp_exec_err(e.to_string()))?;
                    let reg = PlannerRegistry::load_default()
                        .unwrap_or_else(|_| PlannerRegistry::with_defaults());
                    let providers: Vec<String> =
                        reg.statuses().into_iter().map(|p| p.id).collect();
                    let voice_engines: Vec<String> = if parsed.include_voice {
                        let vr = VoiceRegistry::with_defaults_and_config(cfg.as_ref());
                        vr.statuses().into_iter().map(|v| v.id).collect()
                    } else {
                        Vec::new()
                    };
                    json_out(&json!({
                        "config_path": default_config_path(),
                        "config": cfg,
                        "providers": providers,
                        "voice_engines": voice_engines,
                    }))
                })
            },
        )
        .capability_with_meta(
            "gliderun.providers",
            "List all configured and builtin planner backends with availability",
            "providers() -> [ProviderStatus]",
            json!({ "type": "object", "properties": {}, "additionalProperties": false }),
            None,
            Some(tool_annotations("gliderun.providers")),
            move |_args: &Value, _ctx: InvocationContext| -> InProcessFuture<'_> {
                Box::pin(async move {
                    let reg = PlannerRegistry::load_default()
                        .unwrap_or_else(|_| PlannerRegistry::with_defaults());
                    let statuses = reg.probe_statuses().await;
                    json_out(&statuses)
                })
            },
        )
        .capability_with_meta(
            "gliderun.voice_engines",
            "List all speech-to-text and text-to-speech engines",
            "voice_engines() -> [VoiceStatus]",
            json!({ "type": "object", "properties": {}, "additionalProperties": false }),
            None,
            Some(tool_annotations("gliderun.voice_engines")),
            move |_args: &Value, _ctx: InvocationContext| -> InProcessFuture<'_> {
                Box::pin(async move {
                    let cfg = load_providers_config(None).ok().flatten();
                    let reg = VoiceRegistry::with_defaults_and_config(cfg.as_ref());
                    json_out(&reg.statuses())
                })
            },
        )
        .capability_with_meta(
            "gliderun.voice_status",
            "Report installed voice model status (VAD, Whisper, Smart Turn v3) and engines",
            "voice_status() -> VoiceSetupStatus",
            json!({ "type": "object", "properties": {}, "additionalProperties": false }),
            None,
            Some(tool_annotations("gliderun.voice_status")),
            move |_args: &Value, _ctx: InvocationContext| -> InProcessFuture<'_> {
                Box::pin(async move { json_out(&config_ops::get_voice_setup_status()) })
            },
        )
        .capability_with_meta(
            "gliderun.live_providers",
            "List all realtime audio and vision backends",
            "live_providers() -> [ProviderStatus]",
            json!({ "type": "object", "properties": {}, "additionalProperties": false }),
            None,
            Some(tool_annotations("gliderun.live_providers")),
            move |_args: &Value, _ctx: InvocationContext| -> InProcessFuture<'_> {
                Box::pin(async move {
                    let reg = LiveRegistry::with_defaults();
                    json_out(&reg.statuses())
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
        .capability_with_meta(
            "gliderun.version",
            "Return the current crate package version string",
            "version() -> { version: string }",
            json!({ "type": "object", "properties": {}, "additionalProperties": false }),
            None,
            Some(tool_annotations("gliderun.version")),
            move |_args: &Value, _ctx: InvocationContext| -> InProcessFuture<'_> {
                Box::pin(async move {
                    json_out(&json!({ "version": env!("CARGO_PKG_VERSION") }))
                })
            },
        )
        .capability_with_meta(
            "gliderun.provider_get",
            "Fetch detailed configuration for a single planner backend",
            "provider_get(id: string) -> ProviderConfigDetail",
            json!({
                "type": "object",
                "properties": { "id": { "type": "string" } },
                "required": ["id"],
                "additionalProperties": false
            }),
            None,
            Some(tool_annotations("gliderun.provider_get")),
            move |args: &Value, _ctx: InvocationContext| -> InProcessFuture<'_> {
                Box::pin(async move {
                    #[derive(Deserialize)]
                    struct Args {
                        id: String,
                    }
                    let parsed: Args = serde_json::from_value(args.clone())
                        .map_err(|e| axp_invalid_params(format!("invalid args: {e}")))?;
                    let detail = config_ops::get_provider_config_detail(&parsed.id)
                        .map_err(|e| axp_exec_err(e.to_string()))?;
                    json_out(&detail)
                })
            },
        )
        .capability_with_meta(
            "gliderun.provider_save",
            "Create or update a planner backend configuration entry",
            "provider_save(req: SaveProviderRequest) -> { id: string }",
            json!({ "type": "object", "additionalProperties": true }),
            None,
            Some(tool_annotations("gliderun.provider_save")),
            {
                let state = Arc::clone(&state);
                move |args: &Value, _ctx: InvocationContext| -> InProcessFuture<'_> {
                    let state = Arc::clone(&state);
                    Box::pin(async move {
                        if !allow_config_write {
                            return Err(axp_exec_err(
                                "config write operations are disabled on this dev server; start with --allow-config-write",
                            ));
                        }
                        let req: SaveProviderRequest = serde_json::from_value(args.clone())
                            .map_err(|e| axp_invalid_params(format!("invalid save args: {e}")))?;
                        let id = config_ops::upsert_provider_config(req)
                            .map_err(|e| axp_exec_err(e.to_string()))?;
                        state.bump_config_rev();
                        json_out(&json!({ "id": id }))
                    })
                }
            },
        )
        .capability_with_meta(
            "gliderun.provider_delete",
            "Remove a custom planner backend from configuration",
            "provider_delete(id: string) -> { deleted: string }",
            json!({
                "type": "object",
                "properties": { "id": { "type": "string" } },
                "required": ["id"],
                "additionalProperties": false
            }),
            None,
            Some(tool_annotations("gliderun.provider_delete")),
            {
                let state = Arc::clone(&state);
                move |args: &Value, _ctx: InvocationContext| -> InProcessFuture<'_> {
                    let state = Arc::clone(&state);
                    Box::pin(async move {
                        if !allow_config_write {
                            return Err(axp_exec_err(
                                "config write operations are disabled on this dev server; start with --allow-config-write",
                            ));
                        }
                        #[derive(Deserialize)]
                        struct Args {
                            id: String,
                        }
                        let parsed: Args = serde_json::from_value(args.clone())
                            .map_err(|e| axp_invalid_params(format!("invalid args: {e}")))?;
                        let deleted = config_ops::delete_provider_config(&parsed.id)
                            .map_err(|e| axp_exec_err(e.to_string()))?;
                        state.bump_config_rev();
                        json_out(&json!({ "deleted": deleted }))
                    })
                }
            },
        )
        .capability_with_meta(
            "gliderun.provider_set_disabled",
            "Enable or disable a configured planner backend",
            "provider_set_disabled(id: string, disabled: bool) -> { ok: bool }",
            json!({
                "type": "object",
                "properties": {
                    "id": { "type": "string" },
                    "disabled": { "type": "boolean" }
                },
                "required": ["id", "disabled"],
                "additionalProperties": false
            }),
            None,
            Some(tool_annotations("gliderun.provider_set_disabled")),
            {
                let state = Arc::clone(&state);
                move |args: &Value, _ctx: InvocationContext| -> InProcessFuture<'_> {
                    let state = Arc::clone(&state);
                    Box::pin(async move {
                        if !allow_config_write {
                            return Err(axp_exec_err(
                                "config write operations are disabled on this dev server; start with --allow-config-write",
                            ));
                        }
                        #[derive(Deserialize)]
                        struct Args {
                            id: String,
                            disabled: bool,
                        }
                        let parsed: Args = serde_json::from_value(args.clone())
                            .map_err(|e| axp_invalid_params(format!("invalid args: {e}")))?;
                        config_ops::set_provider_disabled(&parsed.id, parsed.disabled)
                            .map_err(|e| axp_exec_err(e.to_string()))?;
                        state.bump_config_rev();
                        json_out(&json!({ "ok": true }))
                    })
                }
            },
        )
        .capability_with_meta(
            "gliderun.provider_test",
            "Run a quick readiness and latency probe against a planner",
            "provider_test(provider: string) -> { ok: bool, latency_ms: u64 }",
            json!({
                "type": "object",
                "properties": { "provider": { "type": "string" } },
                "required": ["provider"],
                "additionalProperties": false
            }),
            None,
            Some(tool_annotations("gliderun.provider_test")),
            move |args: &Value, _ctx: InvocationContext| -> InProcessFuture<'_> {
                Box::pin(async move {
                    #[derive(Deserialize)]
                    struct Args {
                        provider: String,
                    }
                    let parsed: Args = serde_json::from_value(args.clone())
                        .map_err(|e| axp_invalid_params(format!("invalid args: {e}")))?;
                    let spec = ProviderSpec::parse(&parsed.provider)
                        .map_err(|e| axp_invalid_params(e.to_string()))?;
                    let reg = PlannerRegistry::load_default()
                        .unwrap_or_else(|_| PlannerRegistry::with_defaults());
                    let ms = reg
                        .test_provider(&spec)
                        .await
                        .map_err(|e| axp_exec_err(e.to_string()))?;
                    let latency_ms = u64::try_from(ms).unwrap_or(u64::MAX);
                    json_out(&json!({ "ok": true, "latency_ms": latency_ms }))
                })
            },
        )
        .capability_with_meta(
            "gliderun.provider_models",
            "Query available model identifiers from a planner endpoint",
            "provider_models(provider_id: string, endpoint?: string, api_key_env?: string) -> [string]",
            json!({
                "type": "object",
                "properties": {
                    "provider_id": { "type": "string" },
                    "endpoint": { "type": "string" },
                    "api_key_env": { "type": "string" }
                },
                "required": ["provider_id"],
                "additionalProperties": false
            }),
            None,
            Some(tool_annotations("gliderun.provider_models")),
            move |args: &Value, _ctx: InvocationContext| -> InProcessFuture<'_> {
                Box::pin(async move {
                    #[derive(Deserialize)]
                    struct Args {
                        provider_id: String,
                        endpoint: Option<String>,
                        api_key_env: Option<String>,
                    }
                    let parsed: Args = serde_json::from_value(args.clone())
                        .map_err(|e| axp_invalid_params(format!("invalid args: {e}")))?;
                    let models = config_ops::fetch_provider_models(
                        &parsed.provider_id,
                        parsed.endpoint.as_deref(),
                        parsed.api_key_env.as_deref(),
                    )
                    .await
                    .map_err(|e| axp_exec_err(e.to_string()))?;
                    json_out(&models)
                })
            },
        )
        .capability_with_meta(
            "gliderun.voice_provider_save",
            "Create or update a speech backend configuration entry",
            "voice_provider_save(id, endpoint, tts_model, stt_model, default_voice, api_key_env?, api_key?) -> { id: string }",
            json!({
                "type": "object",
                "properties": {
                    "id": { "type": "string" },
                    "endpoint": { "type": "string" },
                    "tts_model": { "type": "string" },
                    "stt_model": { "type": "string" },
                    "default_voice": { "type": "string" },
                    "api_key_env": { "type": "string" },
                    "api_key": { "type": "string" }
                },
                "required": ["id", "endpoint", "tts_model", "stt_model", "default_voice"],
                "additionalProperties": false
            }),
            None,
            Some(tool_annotations("gliderun.voice_provider_save")),
            {
                let state = Arc::clone(&state);
                move |args: &Value, _ctx: InvocationContext| -> InProcessFuture<'_> {
                    let state = Arc::clone(&state);
                    Box::pin(async move {
                        if !allow_config_write {
                            return Err(axp_exec_err(
                                "config write operations are disabled on this dev server; start with --allow-config-write",
                            ));
                        }
                        #[derive(Deserialize)]
                        struct Args {
                            id: String,
                            endpoint: String,
                            tts_model: String,
                            stt_model: String,
                            default_voice: String,
                            api_key_env: Option<String>,
                            api_key: Option<String>,
                        }
                        let parsed: Args = serde_json::from_value(args.clone())
                            .map_err(|e| axp_invalid_params(format!("invalid args: {e}")))?;
                        let id = config_ops::upsert_voice_provider(
                            parsed.id,
                            parsed.endpoint,
                            parsed.tts_model,
                            parsed.stt_model,
                            parsed.default_voice,
                            parsed.api_key_env,
                            parsed.api_key,
                        )
                        .map_err(|e| axp_exec_err(e.to_string()))?;
                        state.bump_config_rev();
                        json_out(&json!({ "id": id }))
                    })
                }
            },
        )
        .capability_with_meta(
            "gliderun.credential_set",
            "Store or clear a secret environment credential",
            "credential_set(env_name: string, secret: string) -> { ok: bool }",
            json!({
                "type": "object",
                "properties": {
                    "env_name": { "type": "string" },
                    "secret": { "type": "string" }
                },
                "required": ["env_name", "secret"],
                "additionalProperties": false
            }),
            None,
            Some(tool_annotations("gliderun.credential_set")),
            move |args: &Value, _ctx: InvocationContext| -> InProcessFuture<'_> {
                Box::pin(async move {
                    if !allow_config_write {
                        return Err(axp_exec_err(
                            "config write operations are disabled on this dev server; start with --allow-config-write",
                        ));
                    }
                    #[derive(Deserialize)]
                    struct Args {
                        env_name: String,
                        secret: String,
                    }
                    let parsed: Args = serde_json::from_value(args.clone())
                        .map_err(|e| axp_invalid_params(format!("invalid args: {e}")))?;
                    config_ops::set_or_clear_credential(&parsed.env_name, &parsed.secret)
                        .map_err(|e| axp_exec_err(e.to_string()))?;
                    json_out(&json!({ "ok": true }))
                })
            },
        )
        .capability_with_meta(
            "gliderun.run_audio",
            "Transcribe an audio file or WAV payload and execute the prompt",
            "run_audio(audio_path?, wav_base64?, voice_engine?, model_dir?, language?, mode?, provider?, backend?, monitor_id?) -> RunOutcome",
            json!({
                "type": "object",
                "properties": {
                    "audio_path": { "type": "string" },
                    "wav_base64": { "type": "string" },
                    "voice_engine": { "type": "string" },
                    "model_dir": { "type": "string" },
                    "language": { "type": "string" },
                    "mode": { "type": "string", "enum": ["dry_run", "confirm", "guide", "live"] },
                    "provider": { "type": "string" },
                    "backend": { "type": "string", "enum": ["demo", "auto", "linux", "macos", "windows"] },
                    "monitor_id": { "type": "string" }
                },
                "additionalProperties": false
            }),
            None,
            Some(tool_annotations("gliderun.run_audio")),
            {
                let state = Arc::clone(&state);
                move |args, ctx| {
                    let state = Arc::clone(&state);
                    let axp_session_id = ctx.session_id.0.clone();
                    let axp_job_id = ctx.job_id.0.clone();
                    Box::pin(async move {
                    #[derive(Deserialize)]
                    struct Args {
                        audio_path: Option<String>,
                        wav_base64: Option<String>,
                        voice_engine: Option<String>,
                        model_dir: Option<String>,
                        language: Option<String>,
                        mode: Option<String>,
                        provider: Option<String>,
                        backend: Option<String>,
                        monitor_id: Option<String>,
                    }
                    let parsed: Args = serde_json::from_value(args.clone())
                        .map_err(|e| axp_invalid_params(format!("invalid args: {e}")))?;
                    let mode = parse_mode(parsed.mode.as_deref())?;
                    if !mode_allowed(effective_max, mode) {
                        return Err(axp_exec_err(format!(
                            "mode {mode:?} exceeds server max_mode {effective_max:?}"
                        )));
                    }
                    let backend_kind = parse_backend(parsed.backend.as_deref())?;
                    let provider_spec = match parsed.provider.as_deref() {
                        Some(name) => ProviderSpec::parse(name)
                            .map_err(|e| axp_invalid_params(e.to_string()))?,
                        None => ProviderSpec::demo(),
                    };

                    let mut temp_path: Option<std::path::PathBuf> = None;
                    let resolved_audio_path = if let Some(b64) = parsed.wav_base64.as_deref() {
                        let bytes = BASE64
                            .decode(b64.trim())
                            .map_err(|e| axp_invalid_params(format!("invalid wav_base64: {e}")))?;
                        let nanos = std::time::SystemTime::now()
                            .duration_since(std::time::UNIX_EPOCH)
                            .map(|d| d.as_nanos())
                            .unwrap_or(0);
                        let path = std::env::temp_dir()
                            .join(format!("gliderun-audio-{}-{nanos}.wav", std::process::id()));
                        tokio::fs::write(&path, &bytes)
                            .await
                            .map_err(|e| axp_exec_err(format!("failed to write temp WAV: {e}")))?;
                        let s = path.to_string_lossy().into_owned();
                        temp_path = Some(path);
                        s
                    } else if let Some(p) = parsed.audio_path {
                        p
                    } else {
                        return Err(axp_invalid_params(
                            "either audio_path or wav_base64 must be provided",
                        ));
                    };

                    struct TempFileGuard(std::path::PathBuf);
                    impl Drop for TempFileGuard {
                        fn drop(&mut self) {
                            let _ = std::fs::remove_file(&self.0);
                        }
                    }
                    let _temp_guard = temp_path.map(TempFileGuard);
                    let runtime_voice = gliderun_providers::config::load_runtime_config(None)
                        .ok()
                        .flatten()
                        .map(|cfg| cfg.voice)
                        .unwrap_or_default();
                    let req = TranscribeRequest {
                        audio_path: resolved_audio_path,
                        model_dir: parsed.model_dir,
                        language: parsed.language,
                        preferred_languages: runtime_voice.preferred_languages.clone(),
                    };
                    let voice_reg = VoiceRegistry::with_defaults();
                    let engine = match parsed.voice_engine.as_deref() {
                        Some(id) => voice_reg.get(id).map_err(|e| axp_exec_err(e.to_string()))?,
                        None => voice_reg
                            .default_stt_engine()
                            .ok_or_else(|| axp_exec_err("no available STT voice engine"))?,
                    };
                    let transcript = engine
                        .transcribe(&req)
                        .await
                        .map_err(|e| axp_exec_err(e.to_string()))?;
                    if transcript.text.trim().is_empty() {
                        return Err(axp_exec_err(format!(
                            "voice engine `{}` returned an empty transcript",
                            transcript.engine
                        )));
                    }

                    let run_id = format!(
                        "audio-{}",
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
                        inner.run_id = Some(run_id.clone());
                        inner.last_error = None;
                        inner.last_outcome = None;
                        inner.trace_events.clear();
                        inner.trace_rev += 1;
                        inner.status_rev += 1;
                    }
                    let active_guard = RunActiveGuard {
                        state: Arc::clone(&state),
                        run_id,
                        armed: true,
                    };
                    let trace_bus = TraceBus::new(256);
                    let mut rx = trace_bus.subscribe();
                    let state_for_trace = Arc::clone(&state);
                    let trace_task = tokio::spawn(async move {
                        loop {
                            match rx.recv().await {
                                Ok(ev) => state_for_trace.push_trace(ev),
                                Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => {
                                    continue;
                                }
                                Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
                            }
                        }
                    });
                    let config = RunConfig {
                        monitor_id: parsed.monitor_id,
                        preferred_languages: runtime_voice.preferred_languages,
                        response_language_policy: runtime_voice.response_language_policy,
                        ..Default::default()
                    };
                    let screen_hub = state.screen_hub_for_backend(backend_kind);
                    let spec = gliderun_core::task_runtime::RunSpec {
                        prompt: transcript.text,
                        source: gliderun_types::domain::InputSource::Voice,
                        kind: gliderun_core::task_runtime::TaskKind::ComputerUse,
                        mode,
                        provider: provider_spec,
                        backend_kind,
                        scope: config.scope.clone(),
                        scope_override: None,
                        config,
                        trust_policy: Some(gliderun_policy::safety::TrustPolicy::load_default()),
                        target_window: None,
                        use_session: true,
                        initial_run_state: None,
                        semantic_judge: None,
                        custom_planners: None,
                        voice: None,
                        cached_ocr: None,
                        trace_bus: Some(trace_bus),
                        screen_hub,
                        capture_guard: None,
                    };
                    let handle = state
                        .supervisor
                        .submit_computer_use(spec)
                        .map_err(|e| axp_exec_err(e.to_string()))?;
                    let res = handle.wait().await;
                    let _ = trace_task.await;
                    drop(active_guard);
                    let outcome = match res {
                        Ok(o) => {
                            let mut inner = state.inner.lock().unwrap_or_else(|e| e.into_inner());
                            inner.last_outcome = Some(o.clone());
                            o
                        }
                        Err(err) => {
                            let msg = err.to_string();
                            let mut inner = state.inner.lock().unwrap_or_else(|e| e.into_inner());
                            inner.last_error = Some(msg.clone());
                            return Err(axp_exec_err(msg));
                        }
                    };
                    json_out_with_ctx(&outcome, &axp_session_id, &axp_job_id)
                    })
                }
            },
        )
        .capability_with_meta(
            "gliderun.tts_voices",
            "List available voices for a TTS engine",
            "tts_voices(engine_id?: string) -> { engine: string, voices: VoiceInfo[] }",
            json!({
                "type": "object",
                "properties": {
                    "engine_id": { "type": "string" }
                },
                "additionalProperties": false
            }),
            None,
            Some(tool_annotations("gliderun.tts_voices")),
            move |args: &Value, _ctx: InvocationContext| -> InProcessFuture<'_> {
                Box::pin(async move {
                    #[derive(Deserialize)]
                    struct Args {
                        engine_id: Option<String>,
                    }
                    let parsed: Args = serde_json::from_value(args.clone())
                        .map_err(|e| axp_invalid_params(format!("invalid args: {e}")))?;
                    let cfg = load_providers_config(None).ok().flatten();
                    let reg = VoiceRegistry::with_defaults_and_config(cfg.as_ref());
                    let engine = match parsed.engine_id.as_deref() {
                        Some(id) => reg.get(id).map_err(|e| axp_exec_err(e.to_string()))?,
                        None => reg
                            .default_tts_engine()
                            .ok_or_else(|| axp_exec_err("no available TTS voice engine"))?,
                    };
                    let voices = engine
                        .list_voices()
                        .await
                        .map_err(|e| axp_exec_err(e.to_string()))?;
                    json_out(&json!({
                        "engine": engine.id(),
                        "voices": voices,
                    }))
                })
            },
        )
        .capability_with_meta(
            "gliderun.speak",
            "Synthesize text into base64-encoded WAV audio",
            "speak(text: string, engine_id?: string, engine?: string, voice?: string, style?: string, speed?: f32) -> { wav_base64: string, engine: string, speed_applied: bool }",
            json!({
                "type": "object",
                "properties": {
                    "text": { "type": "string" },
                    "engine_id": { "type": "string" },
                    "engine": { "type": "string" },
                    "voice": { "type": "string" },
                    "style": { "type": "string" },
                    "speed": { "type": "number" }
                },
                "required": ["text"],
                "additionalProperties": false
            }),
            None,
            Some(tool_annotations("gliderun.speak")),
            move |args: &Value, _ctx: InvocationContext| -> InProcessFuture<'_> {
                Box::pin(async move {
                    #[derive(Deserialize)]
                    struct Args {
                        text: String,
                        engine_id: Option<String>,
                        engine: Option<String>,
                        voice: Option<String>,
                        style: Option<String>,
                        speed: Option<f32>,
                    }
                    let parsed: Args = serde_json::from_value(args.clone())
                        .map_err(|e| axp_invalid_params(format!("invalid args: {e}")))?;
                    let cfg = load_providers_config(None).ok().flatten();
                    let reg = VoiceRegistry::with_defaults_and_config(cfg.as_ref());
                    let engine = match parsed.engine_id.as_deref() {
                        Some(id) => reg.get(id).map_err(|e| axp_exec_err(e.to_string()))?,
                        None => reg
                            .default_tts_engine()
                            .ok_or_else(|| axp_exec_err("no available TTS voice engine"))?,
                    };
                    let opts = SpeakOptions {
                        voice: parsed.voice,
                        style: parsed.style,
                        speed: parsed.speed,
                        engine: parsed.engine,
                    };
                    let out = engine
                        .speak_detailed(&parsed.text, &opts)
                        .await
                        .map_err(|e| axp_exec_err(e.to_string()))?;
                    json_out(&json!({
                        "wav_base64": BASE64.encode(&out.wav_bytes),
                        "engine": out.engine,
                        "speed_applied": out.speed_applied,
                    }))
                })
            },
        )
        .capability_with_meta(
            "gliderun.live_start",
            "Connect and store a bidirectional realtime audio session",
            "live_start(provider?: string, model?: string, system_prompt?: string, sample_rate_hz?: u32) -> { started: bool }",
            json!({
                "type": "object",
                "properties": {
                    "provider": { "type": "string" },
                    "model": { "type": "string" },
                    "system_prompt": { "type": "string" },
                    "sample_rate_hz": { "type": "integer", "minimum": 8000 }
                },
                "additionalProperties": false
            }),
            None,
            Some(tool_annotations("gliderun.live_start")),
            {
                let state = Arc::clone(&state);
                move |args: &Value, ctx: InvocationContext| -> InProcessFuture<'_> {
                    let state = Arc::clone(&state);
                    let axp_session_id = ctx.session_id.0.clone();
                    let axp_job_id = ctx.job_id.0.clone();
                    Box::pin(async move {
                        if !mode_allowed(effective_max, ExecutionMode::Live) {
                            return Err(axp_invalid_params(
                                "live sessions are disabled; start dev-server with --allow-live and --max-mode live",
                            ));
                        }
                        #[derive(Deserialize)]
                        struct Args {
                            provider: Option<String>,
                            model: Option<String>,
                            system_prompt: Option<String>,
                            sample_rate_hz: Option<u32>,
                        }
                        let parsed: Args = serde_json::from_value(args.clone())
                            .map_err(|e| axp_invalid_params(format!("invalid args: {e}")))?;
                        let reg = LiveRegistry::with_defaults();
                        let provider_id = parsed.provider.as_deref().unwrap_or("gemini-live");
                        let provider = reg
                            .resolve(provider_id)
                            .map_err(|e| axp_exec_err(e.to_string()))?;
                        let runtime_voice = gliderun_providers::config::load_runtime_config(None)
                            .ok()
                            .flatten()
                            .map(|cfg| cfg.voice)
                            .unwrap_or_default();
                        let cfg = LiveSessionConfig {
                            model: parsed
                                .model
                                .unwrap_or_else(|| provider.default_model().to_string()),
                            system_prompt: gliderun_providers::live::append_language_directive(
                                parsed.system_prompt,
                                &runtime_voice,
                            ),
                            speak_replies: false,
                            sample_rate_hz: parsed.sample_rate_hz.unwrap_or(16000),
                        };
                        let sess = provider
                            .connect(&cfg)
                            .await
                            .map_err(|e| axp_exec_err(e.to_string()))?;
                        {
                            let mut guard = state.live_session.lock().await;
                            *guard = Some(Arc::new(tokio::sync::Mutex::new(sess)));
                        }
                        {
                            let mut inner = state.inner.lock().unwrap_or_else(|e| e.into_inner());
                            inner.live_active = true;
                            inner.status_rev += 1;
                        }
                        json_out_with_ctx(
                            &json!({ "started": true, "provider": provider_id }),
                            &axp_session_id,
                            &axp_job_id,
                        )
                    })
                }
            },
        )
        .capability_with_meta(
            "gliderun.live_audio",
            "Stream a base64-encoded PCM16 audio chunk into the active session",
            "live_audio(pcm16_b64: string) -> { sent_bytes: usize }",
            json!({
                "type": "object",
                "properties": { "pcm16_b64": { "type": "string" } },
                "required": ["pcm16_b64"],
                "additionalProperties": false
            }),
            None,
            Some(tool_annotations("gliderun.live_audio")),
            {
                let state = Arc::clone(&state);
                move |args: &Value, _ctx: InvocationContext| -> InProcessFuture<'_> {
                    let state = Arc::clone(&state);
                    Box::pin(async move {
                        #[derive(Deserialize)]
                        struct Args {
                            pcm16_b64: String,
                        }
                        let parsed: Args = serde_json::from_value(args.clone())
                            .map_err(|e| axp_invalid_params(format!("invalid args: {e}")))?;
                        let bytes = BASE64
                            .decode(parsed.pcm16_b64.trim())
                            .map_err(|e| axp_invalid_params(format!("invalid pcm16_b64: {e}")))?;
                        let handle = {
                            let guard = state.live_session.lock().await;
                            guard.clone()
                        };
                        let Some(handle) = handle else {
                            return Err(axp_exec_err("no active live session"));
                        };
                        let sess = handle.lock().await;
                        sess.send_audio(&bytes)
                            .await
                            .map_err(|e| axp_exec_err(e.to_string()))?;
                        json_out(&json!({ "sent_bytes": bytes.len() }))
                    })
                }
            },
        )
        .capability_with_meta(
            "gliderun.live_stop",
            "Close the active realtime audio and vision session",
            "live_stop() -> { closed: bool }",
            json!({ "type": "object", "properties": {}, "additionalProperties": false }),
            None,
            Some(tool_annotations("gliderun.live_stop")),
            {
                let state = Arc::clone(&state);
                move |_args: &Value, _ctx: InvocationContext| -> InProcessFuture<'_> {
                    let state = Arc::clone(&state);
                    Box::pin(async move {
                        let handle = {
                            let mut guard = state.live_session.lock().await;
                            guard.take()
                        };
                        let closed = if let Some(handle) = handle {
                            let sess = handle.lock().await;
                            let _ = sess.close().await;
                            true
                        } else {
                            false
                        };
                        {
                            let mut inner = state.inner.lock().unwrap_or_else(|e| e.into_inner());
                            inner.live_active = false;
                            inner.status_rev += 1;
                        }
                        json_out(&json!({ "closed": closed }))
                    })
                }
            },
        )
        .capability_with_meta(
            "gliderun.session_info",
            "Return the current conversation turn history snapshot",
            "session_info() -> Value",
            json!({ "type": "object", "properties": {}, "additionalProperties": false }),
            None,
            Some(tool_annotations("gliderun.session_info")),
            {
                let state = Arc::clone(&state);
                move |_args: &Value, _ctx: InvocationContext| -> InProcessFuture<'_> {
                    let state = Arc::clone(&state);
                    Box::pin(async move { json_out(&state.session_snapshot()) })
                }
            },
        )
        .capability_with_meta(
            "gliderun.session_reset",
            "Clear all conversation turns and start a fresh ID",
            "session_reset() -> { session_id: string }",
            json!({ "type": "object", "properties": {}, "additionalProperties": false }),
            None,
            Some(tool_annotations("gliderun.session_reset")),
            {
                let state = Arc::clone(&state);
                move |_args: &Value, _ctx: InvocationContext| -> InProcessFuture<'_> {
                    let state = Arc::clone(&state);
                    Box::pin(async move {
                        let session_id = match state.session.lock() {
                            Ok(mut guard) => guard.reset(),
                            Err(poisoned) => poisoned.into_inner().reset(),
                        };
                        {
                            let mut inner = state.inner.lock().unwrap_or_else(|e| e.into_inner());
                            inner.session_rev += 1;
                        }
                        json_out(&json!({ "session_id": session_id }))
                    })
                }
            },
        )
        .capability_with_meta(
            "gliderun.session_seed",
            "Populate prior conversation turns for multi-turn testing",
            "session_seed(turns: [{ user: string, assistant: string }]) -> Value",
            json!({
                "type": "object",
                "properties": {
                    "turns": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "user": { "type": "string" },
                                "assistant": { "type": "string" }
                            },
                            "required": ["user", "assistant"],
                            "additionalProperties": false
                        }
                    }
                },
                "required": ["turns"],
                "additionalProperties": false
            }),
            None,
            Some(tool_annotations("gliderun.session_seed")),
            {
                let state = Arc::clone(&state);
                move |args: &Value, _ctx: InvocationContext| -> InProcessFuture<'_> {
                    let state = Arc::clone(&state);
                    Box::pin(async move {
                        #[derive(Deserialize)]
                        struct TurnInput {
                            user: String,
                            assistant: String,
                        }
                        #[derive(Deserialize)]
                        struct Args {
                            turns: Vec<TurnInput>,
                        }
                        let parsed: Args = serde_json::from_value(args.clone())
                            .map_err(|e| axp_invalid_params(format!("invalid args: {e}")))?;
                        let pairs: Vec<(String, String)> = parsed
                            .turns
                            .into_iter()
                            .map(|t| (t.user, t.assistant))
                            .collect();
                        let snap = match state.session.lock() {
                            Ok(mut guard) => {
                                guard.seed_turns(pairs);
                                guard.snapshot()
                            }
                            Err(poisoned) => {
                                let mut guard = poisoned.into_inner();
                                guard.seed_turns(pairs);
                                guard.snapshot()
                            }
                        };
                        {
                            let mut inner = state.inner.lock().unwrap_or_else(|e| e.into_inner());
                            inner.session_rev += 1;
                        }
                        json_out(&snap)
                    })
                }
            },
        )
        .capability_with_meta(
            "gliderun.run_state_seed",
            "Inject an initial execution checkpoint for mid-run testing",
            "run_state_seed(goal: string, user_clarifications?: [string], dead_ends?: [{ action_key, structural_hash, reason }], phase?: string) -> { seeded: bool, run_state: RunState }",
            json!({
                "type": "object",
                "properties": {
                    "goal": { "type": "string" },
                    "user_clarifications": { "type": "array", "items": { "type": "string" } },
                    "dead_ends": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "action_key": { "type": "string" },
                                "structural_hash": { "type": "integer" },
                                "reason": { "type": "string" }
                            },
                            "required": ["action_key", "structural_hash", "reason"],
                            "additionalProperties": false
                        }
                    },
                    "phase": { "type": "string" }
                },
                "required": ["goal"],
                "additionalProperties": false
            }),
            None,
            Some(tool_annotations("gliderun.run_state_seed")),
            {
                let state = Arc::clone(&state);
                move |args: &Value, _ctx: InvocationContext| -> InProcessFuture<'_> {
                    let state = Arc::clone(&state);
                    Box::pin(async move {
                        #[derive(Deserialize)]
                        struct DeadEndInput {
                            action_key: String,
                            structural_hash: u64,
                            reason: String,
                        }
                        #[derive(Deserialize)]
                        struct Args {
                            goal: String,
                            #[serde(default)]
                            user_clarifications: Vec<String>,
                            #[serde(default)]
                            dead_ends: Vec<DeadEndInput>,
                            phase: Option<String>,
                        }
                        let parsed: Args = serde_json::from_value(args.clone())
                            .map_err(|e| axp_invalid_params(format!("invalid args: {e}")))?;
                        let mut rs = RunState::new(parsed.goal);
                        if let Some(phase_str) = parsed.phase.as_deref() {
                            rs.phase = serde_json::from_value(Value::String(phase_str.to_string()))
                                .map_err(|e| {
                                    axp_invalid_params(format!("invalid phase `{phase_str}`: {e}"))
                                })?;
                        }
                        rs.user_clarifications = parsed
                            .user_clarifications
                            .into_iter()
                            .enumerate()
                            .map(|(i, c)| (format!("q{}", i + 1), c))
                            .collect();
                        rs.dead_ends = parsed
                            .dead_ends
                            .into_iter()
                            .map(|d| DeadEnd {
                                action_key: d.action_key,
                                structural_hash: Some(d.structural_hash),
                                reason: d.reason,
                                recorded_turn: 0,
                                ttl_turns: 4,
                            })
                            .collect();
                        let val = serde_json::to_value(&rs)
                            .map_err(|e| axp_exec_err(e.to_string()))?;
                        {
                            let mut inner = state.inner.lock().unwrap_or_else(|e| e.into_inner());
                            inner.seeded_run_state = Some(rs);
                            inner.run_state_rev += 1;
                        }
                        json_out(&json!({ "seeded": true, "run_state": val }))
                    })
                }
            },
        )
        .capability_with_meta(
            "gliderun.install_models",
            "Download and install local OCR, VAD, Whisper, Smart Turn v3, or TTS weights",
            "install_models(kind: \"ocr\" | \"vad\" | \"whisper\" | \"smart_turn\" | \"tts\", model?: string, dir?: string) -> { path: string }",
            json!({
                "type": "object",
                "properties": {
                    "kind": { "type": "string", "enum": ["ocr", "vad", "whisper", "smart_turn", "tts"] },
                    "model": { "type": "string" },
                    "dir": { "type": "string" }
                },
                "required": ["kind"],
                "additionalProperties": false
            }),
            None,
            Some(tool_annotations("gliderun.install_models")),
            move |args: &Value, _ctx: InvocationContext| -> InProcessFuture<'_> {
                Box::pin(async move {
                    if !allow_config_write {
                        return Err(axp_exec_err(
                            "config write operations are disabled on this dev server; start with --allow-config-write",
                        ));
                    }
                    #[derive(Deserialize)]
                    struct Args {
                        kind: String,
                        model: Option<String>,
                        dir: Option<String>,
                    }
                    let parsed: Args = serde_json::from_value(args.clone())
                        .map_err(|e| axp_invalid_params(format!("invalid args: {e}")))?;
                    let dir_opt = parsed
                        .dir
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(std::path::Path::new);
                    let path = config_ops::install_model_by_kind(
                        &parsed.kind,
                        parsed.model.as_deref(),
                        dir_opt,
                    )
                    .await
                    .map_err(|e| match e {
                        GlideError::InvalidInput(msg) => axp_invalid_params(msg),
                        other => axp_exec_err(other.to_string()),
                    })?;
                    json_out(&json!({ "path": path.display().to_string() }))
                })
            },
        )
        .capability_with_meta(
            "gliderun.export_session_log",
            "Write buffered trace events to a JSONL or plain-text file",
            "export_session_log(format?: \"jsonl\" | \"txt\", path?: string) -> { path: string, format: string, event_count: integer }",
            json!({
                "type": "object",
                "properties": {
                    "format": { "type": "string", "enum": ["jsonl", "txt"] },
                    "path": { "type": "string" }
                },
                "additionalProperties": false
            }),
            None,
            Some(tool_annotations("gliderun.export_session_log")),
            move |args: &Value, _ctx: InvocationContext| -> InProcessFuture<'_> {
                let state = Arc::clone(&export_log_state);
                Box::pin(async move {
                    #[derive(Deserialize)]
                    struct Args {
                        format: Option<String>,
                        path: Option<String>,
                    }
                    let parsed: Args = serde_json::from_value(args.clone())
                        .map_err(|e| axp_invalid_params(format!("invalid args: {e}")))?;
                    let fmt = parsed
                        .format
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .unwrap_or("jsonl")
                        .to_ascii_lowercase();
                    let safe_path = parsed
                        .path
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(|raw| resolve_safe_export_path(std::path::Path::new(raw)))
                        .transpose()?;
                    let events = state.trace_events_snapshot();
                    let event_count = events.len();
                    let path = gliderun_core::trace::export_session_log_to_file(
                        &events,
                        &fmt,
                        safe_path.as_deref(),
                    )
                    .map_err(|e| axp_exec_err(e.to_string()))?;
                    json_out(&json!({
                        "path": path.display().to_string(),
                        "format": fmt,
                        "event_count": event_count,
                    }))
                })
            },
        )
        .build()
        .map_err(|e| e.to_string())?;

    Ok(provider)
}

/// Build [`AppState`], shared [`DevServerState`], and resolved bootstrap token.
pub async fn build_dev_app_state(
    config: &DevServerConfig,
) -> GlideResult<(AppState, Arc<DevServerState>, String)> {
    let state = Arc::new(DevServerState::new());
    let provider = build_gliderun_provider_with_max_mode(
        Arc::clone(&state),
        config.allow_live,
        config.allow_config_write,
        config.max_mode,
    )
    .map_err(|e| GlideError::InvalidInput(format!("failed to build AXP provider: {e}")))?;

    let runtime = AxpRuntime::new();
    runtime
        .register_provider(Arc::new(provider))
        .map_err(|e| GlideError::InvalidInput(format!("failed to register AXP provider: {e}")))?;
    runtime.state().register_provider(
        "gliderun-dev",
        Arc::new(DevServerStateProvider(Arc::downgrade(&state))),
    );
    {
        let mut rx = state.supervisor.subscribe();
        let runtime_state = runtime.state().clone();
        let dev_state = Arc::downgrade(&state);
        tokio::spawn(async move {
            while let Ok(ev) = rx.recv().await {
                let mut status_rev = 0u64;
                let mut trace_rev = None;
                let mut notify_session = false;
                if let Some(ds) = dev_state.upgrade() {
                    match &ev {
                        gliderun_core::task_runtime::WorkerEvent::StatusChanged {
                            phase, ..
                        } => {
                            let status_str = match phase {
                                gliderun_core::task_runtime::TaskPhase::Idle
                                | gliderun_core::task_runtime::TaskPhase::Completed
                                | gliderun_core::task_runtime::TaskPhase::Cancelled
                                | gliderun_core::task_runtime::TaskPhase::Failed => "idle",
                                gliderun_core::task_runtime::TaskPhase::Thinking
                                | gliderun_core::task_runtime::TaskPhase::Working => "running",
                                gliderun_core::task_runtime::TaskPhase::AwaitingConfirm => {
                                    "awaiting_confirm"
                                }
                                gliderun_core::task_runtime::TaskPhase::AwaitingAskUser => {
                                    "awaiting_user"
                                }
                            };
                            if let Ok(mut inner) = ds.inner.lock() {
                                inner.status = status_str;
                                inner.status_rev += 1;
                                status_rev = inner.status_rev;
                            }
                        }
                        gliderun_core::task_runtime::WorkerEvent::StepSummary { .. } => {
                            if let Ok(inner) = ds.inner.lock() {
                                trace_rev = Some(inner.trace_rev);
                            }
                        }
                        gliderun_core::task_runtime::WorkerEvent::RunFinished { .. }
                        | gliderun_core::task_runtime::WorkerEvent::RunFailed { .. }
                        | gliderun_core::task_runtime::WorkerEvent::RunCancelled { .. } => {
                            notify_session = true;
                            if let Ok(mut inner) = ds.inner.lock() {
                                inner.status = "idle";
                                inner.status_rev += 1;
                                status_rev = inner.status_rev;
                                trace_rev = Some(inner.trace_rev);
                            }
                        }
                        _ => {}
                    }
                }
                runtime_state.notify_changed("gliderun://status", "application/json", status_rev);
                if let Some(rev) = trace_rev {
                    runtime_state.notify_changed("gliderun://trace", "application/json", rev);
                }
                if notify_session {
                    runtime_state.notify_changed(
                        "gliderun://session",
                        "application/json",
                        status_rev,
                    );
                }
            }
        });
    }

    let token = match config.bootstrap_token.as_deref().filter(|t| !t.is_empty()) {
        Some(t) => t.to_string(),
        None => CapToken::generate()
            .map_err(|e| GlideError::InvalidInput(format!("failed to generate token: {e}")))?
            .expose()
            .to_owned(),
    };

    let grants: Vec<axp_proto::Capability> = TOOL_NAMES
        .iter()
        .map(|name| axp_proto::Capability(format!("tool:{name}")))
        .collect();

    let policy = ServerPolicy::default()
        .with_enabled_profiles(["axp.core", "axp.execution", "axp.state", "axp.artifact"])
        .with_allow_dev_none(true)
        .with_default_sandbox_tier(EnforcementTier::DevNone)
        .with_allow_in_process_providers(true)
        .with_allow_workspace_resources(false)
        .with_default_workspace_empty()
        .with_max_sessions(64)
        .with_default_capabilities_wire(&grants)
        .map_err(|e| GlideError::InvalidInput(format!("invalid default capabilities: {e}")))?
        .with_bootstrap_token(&token)
        .map_err(|e| GlideError::InvalidInput(format!("invalid bootstrap token: {e}")))?
        .with_title("Gliderun Dev Server")
        .map_err(|e| GlideError::InvalidInput(format!("invalid server title: {e}")))?
        .with_summary("Headless AXP and MCP control-plane server for Gliderun")
        .map_err(|e| GlideError::InvalidInput(format!("invalid server summary: {e}")))?
        .with_mcp_server_name("gliderun")
        .map_err(|e| GlideError::InvalidInput(format!("invalid mcp server name: {e}")))?
        .with_quickstart([
            "Call gliderun.doctor to inspect environment, backend, and provider readiness.",
            "Call gliderun.observe to read the current desktop state before acting.",
            "Call gliderun.act or gliderun.run to execute desktop automation through the safety gate.",
        ])
        .map_err(|e| GlideError::InvalidInput(format!("invalid quickstart: {e}")))?;

    let app_state = AppState::with_runtime(runtime)
        .try_with_policy(policy)
        .map_err(GlideError::InvalidInput)?;
    Ok((app_state, state, token))
}

/// Bind and serve the Gliderun AXP / MCP dev server until `shutdown` resolves.
pub async fn serve_dev_server(
    config: DevServerConfig,
    shutdown: impl Future<Output = ()> + Send + 'static,
) -> GlideResult<()> {
    if !config.bind.ip().is_loopback() {
        return Err(GlideError::InvalidInput(format!(
            "refusing to bind dev server with DevNone sandbox to non-loopback address {}",
            config.bind
        )));
    }
    let (app_state, _state, token) = build_dev_app_state(&config).await?;
    let listener = tokio::net::TcpListener::bind(config.bind)
        .await
        .map_err(|e| GlideError::InvalidInput(format!("failed to bind {}: {e}", config.bind)))?;
    let addr = listener
        .local_addr()
        .map_err(|e| GlideError::InvalidInput(format!("failed to read local_addr: {e}")))?;

    let _guard = if config.publish_discovery {
        Some(
            LocalEndpointGuard::publish(
                &config.app_name,
                addr,
                &BasePath::default(),
                Some(token.clone()),
                Some("Gliderun Dev Server".to_string()),
                axp_proto::PROTOCOL_VERSION_0_2,
            )
            .map_err(|e| GlideError::InvalidInput(format!("failed to publish discovery: {e}")))?,
        )
    } else {
        None
    };

    let url = format!("http://{addr}");
    let mcp_url = format!("{url}/mcp");
    let startup_line = json!({
        "url": url,
        "mcp_url": mcp_url,
        "token": token,
        "allow_live": config.allow_live,
        "allow_config_write": config.allow_config_write,
    });
    println!("{startup_line}");

    serve_with_shutdown(listener, app_state, shutdown)
        .await
        .map_err(|e| GlideError::InvalidInput(format!("dev server error: {e}")))?;

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use axp_transport::{JsonRpcRequest, dispatch};

    #[tokio::test]
    async fn dev_app_state_registers_all_nine_tools_and_state() {
        let config = DevServerConfig {
            publish_discovery: false,
            ..DevServerConfig::default()
        };
        let (app_state, _state, token) = build_dev_app_state(&config)
            .await
            .expect("build_dev_app_state");
        assert!(!token.is_empty());

        let unauth_req = JsonRpcRequest {
            jsonrpc: "2.0".to_string(),
            id: Some(json!(0)),
            method: "session.open".to_string(),
            params: json!({}),
        };
        let unauth_resp = dispatch(&app_state, unauth_req).await;
        let unauth_val = serde_json::to_value(&unauth_resp).expect("serialize unauth_resp");
        assert_eq!(unauth_val["error"]["code"].as_i64(), Some(-32004));

        let listener = tokio::net::TcpListener::bind(SocketAddr::from(([127, 0, 0, 1], 0)))
            .await
            .expect("bind");
        let addr = listener.local_addr().expect("local_addr");
        let (tx, rx) = oneshot::channel::<()>();
        let server_state = app_state.clone();
        let server_task = tokio::spawn(async move {
            let _ = serve_with_shutdown(listener, server_state, async {
                let _ = rx.await;
            })
            .await;
        });

        let open_val: Value = reqwest::Client::new()
            .post(format!("http://{addr}"))
            .bearer_auth(&token)
            .json(&json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "session.open",
                "params": { "protocol_version": axp_proto::PROTOCOL_VERSION }
            }))
            .send()
            .await
            .expect("session.open")
            .json()
            .await
            .expect("json");
        assert!(
            open_val.get("error").is_none(),
            "session.open error: {open_val}"
        );
        let session_id = open_val["result"]["session_id"]
            .as_str()
            .expect("session_id")
            .to_string();
        let cap_token = open_val["result"]["cap_token"]
            .as_str()
            .expect("cap_token")
            .to_string();

        let _ = tx.send(());
        let _ = server_task.await;

        let cap_req = JsonRpcRequest {
            jsonrpc: "2.0".to_string(),
            id: Some(json!(2)),
            method: "axp.index".to_string(),
            params: json!({
                "session_id": session_id,
                "cap_token": cap_token,
            }),
        };
        let cap_resp = dispatch(&app_state, cap_req).await;
        let cap_val = serde_json::to_value(&cap_resp).expect("serialize cap_resp");
        assert!(cap_val.get("error").is_none(), "axp.index error: {cap_val}");
        let entries = cap_val["result"]["entries"]
            .as_array()
            .expect("entries array");
        for name in TOOL_NAMES {
            assert!(
                entries.iter().any(|c| c["name"].as_str() == Some(name)),
                "missing capability {name}"
            );
        }

        let state_req = JsonRpcRequest {
            jsonrpc: "2.0".to_string(),
            id: Some(json!(3)),
            method: "state.read".to_string(),
            params: json!({
                "session_id": session_id,
                "cap_token": cap_token,
                "uri": STATE_URI_STATUS,
            }),
        };
        let state_resp = dispatch(&app_state, state_req).await;
        let state_val = serde_json::to_value(&state_resp).expect("serialize state_resp");
        assert!(
            state_val.get("error").is_none(),
            "state.read error: {state_val}"
        );
        assert_eq!(state_val["result"]["uri"].as_str(), Some(STATE_URI_STATUS));
        assert!(
            state_val["result"].to_string().contains("idle"),
            "expected idle status in {state_val}"
        );
    }

    #[tokio::test]
    async fn ephemeral_server_runs_doctor_safety_eval_run_and_trace() {
        let config = DevServerConfig {
            bind: SocketAddr::from(([127, 0, 0, 1], 0)),
            bootstrap_token: Some("test-token-123456".to_string()),
            publish_discovery: false,
            ..DevServerConfig::default()
        };
        let (app_state, _state, token) = build_dev_app_state(&config)
            .await
            .expect("build_dev_app_state");

        let listener = tokio::net::TcpListener::bind(config.bind)
            .await
            .expect("bind");
        let addr = listener.local_addr().expect("local_addr");
        let (tx, rx) = oneshot::channel::<()>();

        let server_task = tokio::spawn(async move {
            let _ = serve_with_shutdown(listener, app_state, async {
                let _ = rx.await;
            })
            .await;
        });

        let client = reqwest::Client::new();
        let base_url = format!("http://{addr}");

        let unauth_resp: Value = client
            .post(&base_url)
            .json(&json!({
                "jsonrpc": "2.0",
                "id": 0,
                "method": "session.open",
                "params": { "protocol_version": axp_proto::PROTOCOL_VERSION }
            }))
            .send()
            .await
            .expect("unauthenticated session.open")
            .json()
            .await
            .expect("json");
        assert_eq!(unauth_resp["error"]["code"].as_i64(), Some(-32004));

        let open_resp: Value = client
            .post(&base_url)
            .bearer_auth(&token)
            .json(&json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "session.open",
                "params": { "protocol_version": axp_proto::PROTOCOL_VERSION }
            }))
            .send()
            .await
            .expect("session.open")
            .json()
            .await
            .expect("json");
        let session_id = open_resp["result"]["session_id"]
            .as_str()
            .expect("session_id")
            .to_string();
        let cap_token = open_resp["result"]["cap_token"]
            .as_str()
            .expect("cap_token")
            .to_string();

        // 1. gliderun.doctor
        let doc_resp: Value = client
            .post(&base_url)
            .json(&json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "job.start",
                "params": {
                    "session_id": session_id,
                    "cap_token": cap_token,
                    "kind": "capability",
                    "name": "gliderun.doctor",
                    "params": {},
                    "wait_ms": 5000
                }
            }))
            .send()
            .await
            .expect("doctor")
            .json()
            .await
            .expect("json");
        assert!(doc_resp["error"].is_null(), "doctor error: {doc_resp}");

        // 2. gliderun.safety_eval
        let safety_resp: Value = client
            .post(&base_url)
            .json(&json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "job.start",
                "params": {
                    "session_id": session_id,
                    "cap_token": cap_token,
                    "kind": "capability",
                    "name": "gliderun.safety_eval",
                    "params": {
                        "action": { "kind": "click", "x": 400, "y": 300, "button": "left", "double": false },
                        "prompt_context": "How much is the Ocean Suite?",
                        "target": { "role": "button", "name": "Share my contacts", "source": "a11y_hit_test" },
                        "active_window_title": "Hotel Guest Portal"
                    },
                    "wait_ms": 5000
                }
            }))
            .send()
            .await
            .expect("safety_eval")
            .json()
            .await
            .expect("json");
        assert!(
            safety_resp["error"].is_null(),
            "safety_eval error: {safety_resp}"
        );
        assert!(
            safety_resp["result"].to_string().contains("confirm_strict"),
            "expected confirm_strict in {safety_resp}"
        );

        // 3. gliderun.run (demo backend, instant command)
        let run_resp: Value = client
            .post(&base_url)
            .json(&json!({
                "jsonrpc": "2.0",
                "id": 4,
                "method": "job.start",
                "params": {
                    "session_id": session_id,
                    "cap_token": cap_token,
                    "kind": "capability",
                    "name": "gliderun.run",
                    "params": {
                        "prompt": "scroll down",
                        "backend": "demo",
                        "mode": "dry_run",
                        "wait": true
                    },
                    "wait_ms": 5000
                }
            }))
            .send()
            .await
            .expect("run")
            .json()
            .await
            .expect("json");
        assert!(run_resp["error"].is_null(), "run error: {run_resp}");

        // 4. gliderun.trace
        let trace_resp: Value = client
            .post(&base_url)
            .json(&json!({
                "jsonrpc": "2.0",
                "id": 5,
                "method": "job.start",
                "params": {
                    "session_id": session_id,
                    "cap_token": cap_token,
                    "kind": "capability",
                    "name": "gliderun.trace",
                    "params": {},
                    "wait_ms": 5000
                }
            }))
            .send()
            .await
            .expect("trace")
            .json()
            .await
            .expect("json");
        assert!(trace_resp["error"].is_null(), "trace error: {trace_resp}");

        // 5. state.list returns all 5 gliderun://* URIs
        let list_resp: Value = client
            .post(&base_url)
            .json(&json!({
                "jsonrpc": "2.0",
                "id": 6,
                "method": "state.list",
                "params": {
                    "session_id": session_id,
                    "cap_token": cap_token,
                    "prefix": "gliderun://"
                }
            }))
            .send()
            .await
            .expect("state.list")
            .json()
            .await
            .expect("json");
        assert!(
            list_resp["error"].is_null(),
            "state.list error: {list_resp}"
        );
        let entries = list_resp["result"]["entries"]
            .as_array()
            .expect("state.list entries");
        for uri in [
            "gliderun://status",
            "gliderun://trace",
            "gliderun://session",
            "gliderun://run_state",
            "gliderun://config",
        ] {
            assert!(
                entries.iter().any(|e| e["uri"].as_str() == Some(uri)),
                "missing state uri {uri}"
            );
        }

        // 6. Mid-session seeding: session_seed -> state.read -> run_state_seed -> state.read -> session_reset
        let seed_sess_resp: Value = client
            .post(&base_url)
            .json(&json!({
                "jsonrpc": "2.0",
                "id": 7,
                "method": "job.start",
                "params": {
                    "session_id": session_id,
                    "cap_token": cap_token,
                    "kind": "capability",
                    "name": "gliderun.session_seed",
                    "params": {
                        "turns": [
                            { "user": "open browser", "assistant": "Opened browser." },
                            { "user": "go to example.com", "assistant": "Navigated to example.com." }
                        ]
                    },
                    "wait_ms": 5000
                }
            }))
            .send()
            .await
            .expect("session_seed")
            .json()
            .await
            .expect("json");
        assert!(
            seed_sess_resp["error"].is_null(),
            "session_seed error: {seed_sess_resp}"
        );

        let read_sess_resp: Value = client
            .post(&base_url)
            .json(&json!({
                "jsonrpc": "2.0",
                "id": 8,
                "method": "state.read",
                "params": {
                    "session_id": session_id,
                    "cap_token": cap_token,
                    "uri": "gliderun://session"
                }
            }))
            .send()
            .await
            .expect("state.read session")
            .json()
            .await
            .expect("json");
        // 1 from run + 2 seeded
        assert_eq!(
            read_sess_resp["result"]["value"]["turn_count"].as_u64(),
            Some(3)
        );

        let seed_rs_resp: Value = client
            .post(&base_url)
            .json(&json!({
                "jsonrpc": "2.0",
                "id": 9,
                "method": "job.start",
                "params": {
                    "session_id": session_id,
                    "cap_token": cap_token,
                    "kind": "capability",
                    "name": "gliderun.run_state_seed",
                    "params": {
                        "goal": "submit expense report",
                        "user_clarifications": ["use corporate card"],
                        "dead_ends": [{
                            "action_key": "click(999, 999)",
                            "structural_hash": 42,
                            "reason": "disabled button"
                        }],
                        "phase": "planning"
                    },
                    "wait_ms": 5000
                }
            }))
            .send()
            .await
            .expect("run_state_seed")
            .json()
            .await
            .expect("json");
        assert!(
            seed_rs_resp["error"].is_null(),
            "run_state_seed error: {seed_rs_resp}"
        );

        let read_rs_resp: Value = client
            .post(&base_url)
            .json(&json!({
                "jsonrpc": "2.0",
                "id": 10,
                "method": "state.read",
                "params": {
                    "session_id": session_id,
                    "cap_token": cap_token,
                    "uri": "gliderun://run_state"
                }
            }))
            .send()
            .await
            .expect("state.read run_state")
            .json()
            .await
            .expect("json");
        assert_eq!(
            read_rs_resp["result"]["value"]["goal"].as_str(),
            Some("submit expense report")
        );
        assert_eq!(
            read_rs_resp["result"]["value"]["dead_ends"]
                .as_array()
                .map(|a| a.len()),
            Some(1)
        );

        let reset_sess_resp: Value = client
            .post(&base_url)
            .json(&json!({
                "jsonrpc": "2.0",
                "id": 11,
                "method": "job.start",
                "params": {
                    "session_id": session_id,
                    "cap_token": cap_token,
                    "kind": "capability",
                    "name": "gliderun.session_reset",
                    "params": {},
                    "wait_ms": 5000
                }
            }))
            .send()
            .await
            .expect("session_reset")
            .json()
            .await
            .expect("json");
        assert!(
            reset_sess_resp["error"].is_null(),
            "session_reset error: {reset_sess_resp}"
        );

        let read_sess_after: Value = client
            .post(&base_url)
            .json(&json!({
                "jsonrpc": "2.0",
                "id": 12,
                "method": "state.read",
                "params": {
                    "session_id": session_id,
                    "cap_token": cap_token,
                    "uri": "gliderun://session"
                }
            }))
            .send()
            .await
            .expect("state.read session after reset")
            .json()
            .await
            .expect("json");
        assert_eq!(
            read_sess_after["result"]["value"]["turn_count"].as_u64(),
            Some(0)
        );

        // 7. Discovery & config tools
        for (idx, (tool, params)) in [
            ("gliderun.version", json!({})),
            ("gliderun.providers", json!({})),
            ("gliderun.voice_engines", json!({})),
            ("gliderun.voice_status", json!({})),
            ("gliderun.live_providers", json!({})),
            ("gliderun.monitors", json!({ "backend": "demo" })),
            ("gliderun.provider_get", json!({ "id": "openai" })),
        ]
        .into_iter()
        .enumerate()
        {
            let resp: Value = client
                .post(&base_url)
                .json(&json!({
                    "jsonrpc": "2.0",
                    "id": 20 + idx,
                    "method": "job.start",
                    "params": {
                        "session_id": session_id,
                        "cap_token": cap_token,
                        "kind": "capability",
                        "name": tool,
                        "params": params,
                        "wait_ms": 5000
                    }
                }))
                .send()
                .await
                .expect(tool)
                .json()
                .await
                .expect("json");
            assert!(resp["error"].is_null(), "{tool} error: {resp}");
        }

        let _ = tx.send(());
        let _ = server_task.await;
    }

    async fn open_test_session(app_state: &AppState, token: &str) -> (String, String) {
        let open_req = JsonRpcRequest {
            jsonrpc: "2.0".to_string(),
            id: Some(json!(1)),
            method: "session.open".to_string(),
            params: json!({}),
        };
        // session.open requires bearer header over HTTP or we can spin up ephemeral listener
        let listener = tokio::net::TcpListener::bind(SocketAddr::from(([127, 0, 0, 1], 0)))
            .await
            .expect("bind");
        let addr = listener.local_addr().expect("local_addr");
        let (tx, rx) = oneshot::channel::<()>();
        let server_state = app_state.clone();
        let server_task = tokio::spawn(async move {
            let _ = serve_with_shutdown(listener, server_state, async {
                let _ = rx.await;
            })
            .await;
        });
        let _ = open_req;
        let open_val: Value = reqwest::Client::new()
            .post(format!("http://{addr}"))
            .bearer_auth(token)
            .json(&json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "session.open",
                "params": { "protocol_version": axp_proto::PROTOCOL_VERSION }
            }))
            .send()
            .await
            .expect("session.open")
            .json()
            .await
            .expect("json");
        let _ = tx.send(());
        let _ = server_task.await;
        (
            open_val["result"]["session_id"]
                .as_str()
                .expect("session_id")
                .to_string(),
            open_val["result"]["cap_token"]
                .as_str()
                .expect("cap_token")
                .to_string(),
        )
    }

    #[tokio::test]
    async fn export_session_log_rejects_parent_dir_traversal_and_outside_paths() {
        let config = DevServerConfig::default();
        assert!(!config.publish_discovery);
        assert!(!config.allow_config_write);

        let (app_state, _state, token) = build_dev_app_state(&config)
            .await
            .expect("build_dev_app_state");
        let (session_id, cap_token) = open_test_session(&app_state, &token).await;

        for bad_path in [
            "../escape.jsonl",
            "/tmp/../etc/passwd",
            "/etc/gliderun-forbidden.jsonl",
        ] {
            let resp = dispatch(
                &app_state,
                JsonRpcRequest {
                    jsonrpc: "2.0".to_string(),
                    id: Some(json!(10)),
                    method: "job.start".to_string(),
                    params: json!({
                        "session_id": session_id,
                        "cap_token": cap_token,
                        "kind": "capability",
                        "name": "gliderun.export_session_log",
                        "params": { "format": "jsonl", "path": bad_path },
                        "wait_ms": 5000
                    }),
                },
            )
            .await;
            let val = serde_json::to_value(&resp).expect("serialize");
            let failed = val.get("error").is_some_and(|e| !e.is_null())
                || val["result"]["status"]["status"].as_str() == Some("failed");
            assert!(failed, "expected rejection for {bad_path}, got {val}");
        }

        let allowed_path = std::env::temp_dir().join(format!(
            "gliderun-dev-export-ok-{}.jsonl",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&allowed_path);
        let ok_resp = dispatch(
            &app_state,
            JsonRpcRequest {
                jsonrpc: "2.0".to_string(),
                id: Some(json!(11)),
                method: "job.start".to_string(),
                params: json!({
                    "session_id": session_id,
                    "cap_token": cap_token,
                    "kind": "capability",
                    "name": "gliderun.export_session_log",
                    "params": { "format": "jsonl", "path": allowed_path.to_string_lossy() },
                    "wait_ms": 5000
                }),
            },
        )
        .await;
        let ok_val = serde_json::to_value(&ok_resp).expect("serialize");
        assert!(ok_val["error"].is_null(), "unexpected error: {ok_val}");
        assert_eq!(
            ok_val["result"]["status"]["status"].as_str(),
            Some("exited")
        );
        let _ = std::fs::remove_file(&allowed_path);
    }

    #[tokio::test]
    async fn config_write_tools_denied_when_allow_config_write_is_false() {
        let config = DevServerConfig::default();
        assert!(!config.allow_config_write);
        let (app_state, _state, token) = build_dev_app_state(&config)
            .await
            .expect("build_dev_app_state");
        let (session_id, cap_token) = open_test_session(&app_state, &token).await;

        let calls = [
            (
                "gliderun.provider_save",
                json!({ "id": "x", "api": "openai", "endpoint": "http://127.0.0.1:9999" }),
            ),
            ("gliderun.provider_delete", json!({ "id": "x" })),
            (
                "gliderun.provider_set_disabled",
                json!({ "id": "openai", "disabled": true }),
            ),
            (
                "gliderun.voice_provider_save",
                json!({
                    "id": "v",
                    "endpoint": "http://127.0.0.1:9999",
                    "tts_model": "tts-1",
                    "stt_model": "whisper-1",
                    "default_voice": "alloy"
                }),
            ),
            (
                "gliderun.credential_set",
                json!({ "env_name": "TEST_KEY", "secret": "val" }),
            ),
            ("gliderun.install_models", json!({ "kind": "vad" })),
            ("gliderun.install_models", json!({ "kind": "smart_turn" })),
        ];

        for (idx, (tool, params)) in calls.into_iter().enumerate() {
            let resp = dispatch(
                &app_state,
                JsonRpcRequest {
                    jsonrpc: "2.0".to_string(),
                    id: Some(json!(100 + idx)),
                    method: "job.start".to_string(),
                    params: json!({
                        "session_id": session_id,
                        "cap_token": cap_token,
                        "kind": "capability",
                        "name": tool,
                        "params": params,
                        "wait_ms": 5000
                    }),
                },
            )
            .await;
            let val = serde_json::to_value(&resp).expect("serialize");
            let failed = val.get("error").is_some_and(|e| !e.is_null())
                || val["result"]["status"]["status"].as_str() == Some("failed");
            assert!(
                failed,
                "expected {tool} to be denied when allow_config_write == false, got {val}"
            );
        }
    }

    #[test]
    fn mode_clamping_matrix_is_strict() {
        assert_eq!(
            effective_max_mode(ExecutionMode::DryRun, false),
            ExecutionMode::DryRun
        );
        assert_eq!(
            effective_max_mode(ExecutionMode::DryRun, true),
            ExecutionMode::DryRun
        );
        assert_eq!(
            effective_max_mode(ExecutionMode::Guide, false),
            ExecutionMode::Guide
        );
        assert_eq!(
            effective_max_mode(ExecutionMode::Guide, true),
            ExecutionMode::Guide
        );
        assert_eq!(
            effective_max_mode(ExecutionMode::Confirm, false),
            ExecutionMode::Confirm
        );
        assert_eq!(
            effective_max_mode(ExecutionMode::Confirm, true),
            ExecutionMode::Live
        );
        assert_eq!(
            effective_max_mode(ExecutionMode::Live, false),
            ExecutionMode::Confirm
        );
        assert_eq!(
            effective_max_mode(ExecutionMode::Live, true),
            ExecutionMode::Live
        );

        assert!(mode_allowed(ExecutionMode::DryRun, ExecutionMode::DryRun));
        assert!(!mode_allowed(ExecutionMode::DryRun, ExecutionMode::Guide));
        assert!(!mode_allowed(ExecutionMode::DryRun, ExecutionMode::Confirm));
        assert!(!mode_allowed(ExecutionMode::DryRun, ExecutionMode::Live));

        assert!(mode_allowed(ExecutionMode::Guide, ExecutionMode::DryRun));
        assert!(mode_allowed(ExecutionMode::Guide, ExecutionMode::Guide));
        assert!(!mode_allowed(ExecutionMode::Guide, ExecutionMode::Confirm));
        assert!(!mode_allowed(ExecutionMode::Guide, ExecutionMode::Live));

        assert!(mode_allowed(ExecutionMode::Confirm, ExecutionMode::DryRun));
        assert!(mode_allowed(ExecutionMode::Confirm, ExecutionMode::Guide));
        assert!(mode_allowed(ExecutionMode::Confirm, ExecutionMode::Confirm));
        assert!(!mode_allowed(ExecutionMode::Confirm, ExecutionMode::Live));

        assert!(mode_allowed(ExecutionMode::Live, ExecutionMode::DryRun));
        assert!(mode_allowed(ExecutionMode::Live, ExecutionMode::Guide));
        assert!(mode_allowed(ExecutionMode::Live, ExecutionMode::Confirm));
        assert!(mode_allowed(ExecutionMode::Live, ExecutionMode::Live));
    }

    #[test]
    fn tool_names_has_40_tools() {
        assert_eq!(TOOL_NAMES.len(), 40);
        assert!(TOOL_NAMES.contains(&"gliderun.observe"));
        assert!(TOOL_NAMES.contains(&"gliderun.act"));
        assert!(TOOL_NAMES.contains(&"gliderun.annotate"));
        assert!(TOOL_NAMES.contains(&"gliderun.tts_voices"));
    }

    #[tokio::test]
    async fn observe_demo_returns_null_frame_seq() {
        let config = DevServerConfig::default();
        let (app_state, _state, token) = build_dev_app_state(&config)
            .await
            .expect("build_dev_app_state");
        let (session_id, cap_token) = open_test_session(&app_state, &token).await;

        let resp = dispatch(
            &app_state,
            JsonRpcRequest {
                jsonrpc: "2.0".to_string(),
                id: Some(json!(201)),
                method: "job.start".to_string(),
                params: json!({
                    "session_id": session_id,
                    "cap_token": cap_token,
                    "kind": "capability",
                    "name": "gliderun.observe",
                    "params": { "backend": "demo" },
                    "wait_ms": 5000
                }),
            },
        )
        .await;
        let val = serde_json::to_value(&resp).expect("serialize");
        assert_eq!(
            val["result"]["status"]["status"], "exited",
            "expected exited job status, got {val}"
        );
        let output = &val["result"]["result"];
        assert!(
            output.is_object(),
            "expected object result for demo observe, got {val}"
        );
        assert!(
            output["frame_seq"].is_null(),
            "expected frame_seq == null for demo backend, got {val}"
        );
    }

    #[tokio::test]
    async fn act_returns_structured_confirmation_when_wait_for_confirm_false() {
        let config = DevServerConfig::default();
        let (app_state, _state, token) = build_dev_app_state(&config)
            .await
            .expect("build_dev_app_state");
        let (session_id, cap_token) = open_test_session(&app_state, &token).await;

        let resp = dispatch(
            &app_state,
            JsonRpcRequest {
                jsonrpc: "2.0".to_string(),
                id: Some(json!(202)),
                method: "job.start".to_string(),
                params: json!({
                    "session_id": session_id,
                    "cap_token": cap_token,
                    "kind": "capability",
                    "name": "gliderun.act",
                    "params": {
                        "backend": "demo",
                        "mode": "confirm",
                        "wait_for_confirm": false,
                        "actions": [
                            { "kind": "hotkey", "keys": ["cmd", "q"] }
                        ]
                    },
                    "wait_ms": 5000
                }),
            },
        )
        .await;
        let val = serde_json::to_value(&resp).expect("serialize");
        let output = &val["result"]["result"];
        assert_eq!(
            output["confirmation_required"],
            json!(true),
            "expected structured confirmation_required, got {val}"
        );
        assert!(output["action_summary"].is_string());
        assert!(output["risk"].is_string());
        assert!(output["reason"].is_string());
    }

    #[tokio::test]
    async fn act_rejects_mode_above_max_mode() {
        let config = DevServerConfig {
            max_mode: ExecutionMode::DryRun,
            allow_live: false,
            ..DevServerConfig::default()
        };
        let (app_state, _state, token) = build_dev_app_state(&config)
            .await
            .expect("build_dev_app_state");
        let (session_id, cap_token) = open_test_session(&app_state, &token).await;

        let resp = dispatch(
            &app_state,
            JsonRpcRequest {
                jsonrpc: "2.0".to_string(),
                id: Some(json!(203)),
                method: "job.start".to_string(),
                params: json!({
                    "session_id": session_id,
                    "cap_token": cap_token,
                    "kind": "capability",
                    "name": "gliderun.act",
                    "params": {
                        "backend": "demo",
                        "mode": "confirm",
                        "actions": [
                            { "kind": "label", "text": "hi" }
                        ]
                    },
                    "wait_ms": 5000
                }),
            },
        )
        .await;
        let val = serde_json::to_value(&resp).expect("serialize");
        let failed = val.get("error").is_some_and(|e| !e.is_null())
            || val["result"]["status"]["status"].as_str() == Some("failed");
        assert!(
            failed,
            "expected confirm mode rejected under max_mode=DryRun, got {val}"
        );
    }

    async fn call_annotate_for_test(params: Value) -> Value {
        let config = DevServerConfig::default();
        let (app_state, _state, token) = build_dev_app_state(&config)
            .await
            .expect("build_dev_app_state");
        let (session_id, cap_token) = open_test_session(&app_state, &token).await;

        let resp = dispatch(
            &app_state,
            JsonRpcRequest {
                jsonrpc: "2.0".to_string(),
                id: Some(json!(302)),
                method: "job.start".to_string(),
                params: json!({
                    "session_id": session_id,
                    "cap_token": cap_token,
                    "kind": "capability",
                    "name": "gliderun.annotate",
                    "params": params,
                    "wait_ms": 5000
                }),
            },
        )
        .await;
        serde_json::to_value(&resp).expect("serialize")
    }

    fn annotate_failed(val: &Value) -> bool {
        val.get("error").is_some_and(|e| !e.is_null())
            || val["result"]["status"]["status"].as_str() == Some("failed")
    }

    #[tokio::test]
    async fn annotate_batch_accepts_one_to_sixteen_annotations() {
        let actions: Vec<Value> = (0..16)
            .map(
                |i| json!({ "kind": "annotate", "shape": "circle", "x": i, "y": i, "label": "ok" }),
            )
            .collect();
        let val = call_annotate_for_test(json!({ "actions": actions })).await;
        assert!(
            !annotate_failed(&val),
            "expected 16 annotations to be accepted, got {val}"
        );
    }

    #[tokio::test]
    async fn annotate_batch_rejects_over_sixteen() {
        let actions: Vec<Value> = (0..17)
            .map(
                |i| json!({ "kind": "annotate", "shape": "circle", "x": i, "y": i, "label": "no" }),
            )
            .collect();
        let val = call_annotate_for_test(json!({ "actions": actions })).await;
        assert!(
            annotate_failed(&val),
            "expected >16 annotations to be rejected, got {val}"
        );
    }

    #[tokio::test]
    async fn annotate_batch_rejects_non_annotation_action() {
        let val = call_annotate_for_test(json!({
            "actions": [
                { "kind": "click", "x": 10, "y": 20 }
            ]
        }))
        .await;
        assert!(
            annotate_failed(&val),
            "expected Action::Click in annotate batch to be rejected, got {val}"
        );
    }

    #[tokio::test]
    async fn annotate_rejects_payload_over_64_kib() {
        let huge_label = "x".repeat(65 * 1024);
        let val = call_annotate_for_test(json!({
            "actions": [
                { "kind": "annotate", "shape": "circle", "x": 0, "y": 0, "label": huge_label }
            ]
        }))
        .await;
        assert!(
            annotate_failed(&val),
            "expected >64 KiB annotation payload to be rejected, got {val}"
        );
    }

    #[test]
    fn tool_annotations_classify_read_only_destructive_and_mutating() {
        let observe = tool_annotations("gliderun.observe");
        assert!(observe.read_only);
        assert!(!observe.destructive);
        assert!(observe.idempotent);

        let delete = tool_annotations("gliderun.provider_delete");
        assert!(!delete.read_only);
        assert!(delete.destructive);

        let act = tool_annotations("gliderun.act");
        assert!(!act.read_only);
        assert!(!act.destructive);

        let export = tool_annotations("gliderun.export_session_log");
        assert!(!export.read_only);
        assert!(export.destructive);

        let stop = tool_annotations("gliderun.stop");
        assert!(!stop.read_only);
        assert!(!stop.destructive);
        assert!(stop.idempotent);

        let reset = tool_annotations("gliderun.session_reset");
        assert!(!reset.read_only);
        assert!(reset.destructive);
    }

    #[test]
    fn built_provider_surfaces_capability_annotations() {
        use axp_core::Provider;

        let state = Arc::new(DevServerState::new());
        let provider = build_gliderun_provider(state, false).expect("build provider");

        let doctor = provider
            .describe("gliderun.doctor")
            .expect("describe gliderun.doctor");
        let doctor_ann = doctor.annotations.expect("doctor annotations");
        assert!(doctor_ann.read_only);
        assert!(!doctor_ann.destructive);
        assert!(doctor_ann.idempotent);

        let status = provider
            .describe("gliderun.status")
            .expect("describe gliderun.status");
        let status_ann = status.annotations.expect("status annotations");
        assert!(status_ann.read_only);
        assert!(!status_ann.destructive);
        assert!(status_ann.idempotent);

        let delete = provider
            .describe("gliderun.provider_delete")
            .expect("describe gliderun.provider_delete");
        let delete_ann = delete.annotations.expect("provider_delete annotations");
        assert!(!delete_ann.read_only);
        assert!(delete_ann.destructive);
        assert!(!delete_ann.idempotent);
    }

    #[test]
    fn axp_protocol_version_is_1_0() {
        assert_eq!(axp_proto::PROTOCOL_VERSION, "1.0.0");
    }

    #[tokio::test]
    async fn observe_and_annotate_include_axp_session_and_job_correlation() {
        let config = DevServerConfig::default();
        let (app_state, _state, token) = build_dev_app_state(&config)
            .await
            .expect("build_dev_app_state");
        let (session_id, cap_token) = open_test_session(&app_state, &token).await;

        for (id, (name, params)) in [
            ("gliderun.observe", json!({ "backend": "demo" })),
            (
                "gliderun.annotate",
                json!({ "action": { "kind": "clear_annotations" } }),
            ),
        ]
        .into_iter()
        .enumerate()
        {
            let resp = dispatch(
                &app_state,
                JsonRpcRequest {
                    jsonrpc: "2.0".to_string(),
                    id: Some(json!(300 + id)),
                    method: "job.start".to_string(),
                    params: json!({
                        "session_id": session_id,
                        "cap_token": cap_token,
                        "kind": "capability",
                        "name": name,
                        "params": params,
                        "wait_ms": 5000
                    }),
                },
            )
            .await;
            let val = serde_json::to_value(&resp).expect("serialize");
            assert_eq!(
                val["result"]["status"]["status"], "exited",
                "{name} should exit cleanly, got {val}"
            );
            let job_id = val["result"]["job_id"].as_str().expect("job_id string");
            let result = &val["result"]["result"];
            let axp_session_id = result["axp_session_id"]
                .as_str()
                .expect("axp_session_id string");
            let axp_job_id = result["axp_job_id"].as_str().expect("axp_job_id string");
            assert!(!axp_session_id.is_empty(), "{name} axp_session_id empty");
            assert!(!axp_job_id.is_empty(), "{name} axp_job_id empty");
            assert_eq!(axp_session_id, session_id);
            assert_eq!(axp_job_id, job_id);
        }
    }
}
