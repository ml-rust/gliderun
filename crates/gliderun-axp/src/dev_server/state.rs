//! Shared dev-server state, AXP `StateProvider`, JSON response helpers, and run execution.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex, Weak};

use axp_core::{Error as AxpError, InProcessOutput, StateProvider};
use axp_proto::{StateEntry, StateSummary};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::oneshot;

use gliderun_core::backend::{BackendKind, DesktopBackend};
use gliderun_core::runner::{
    AskUserReply, AskUserRequest, ConfirmDecision, ConfirmRequest, RunConfig, RunOutcome,
};
use gliderun_core::session::{ConversationSession, SharedSession};
use gliderun_core::state::RunState;
use gliderun_core::trace::{TraceBus, TraceEvent};
use gliderun_providers::config::{default_config_path, load_providers_config};
use gliderun_providers::live::LiveSession;
use gliderun_providers::provider::{PlannerRegistry, ProviderSpec};
use gliderun_types::ExecutionMode;

use super::tools::{DevSemanticJudge, ScriptedDevPlanner, ScriptedPlanConfig};

const MAX_TRACE_EVENTS: usize = 512;

type SharedLiveSession = Arc<tokio::sync::Mutex<Box<dyn LiveSession>>>;

/// Thread-safe shared state for the Gliderun dev server.
pub struct DevServerState {
    pub(in crate::dev_server) inner: Mutex<DevServerStateInner>,
    pub(in crate::dev_server) session: SharedSession,
    pub(in crate::dev_server) live_session: tokio::sync::Mutex<Option<SharedLiveSession>>,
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
        let runtime_cfg = gliderun_providers::config::load_runtime_config(None)
            .ok()
            .flatten()
            .unwrap_or_default();
        let axp_native = crate::outbound::build_axp_native_registry(&runtime_cfg);
        Self::with_axp_native(axp_native)
    }
}

impl DevServerState {
    /// Constructs a [`DevServerState`] wired to a caller-supplied [`AxpNativeRegistry`].
    #[must_use]
    pub fn with_axp_native(axp_native: Arc<gliderun_core::AxpNativeRegistry>) -> Self {
        let session = Arc::new(Mutex::new(ConversationSession::new_in_memory()));
        let supervisor = Arc::new(
            gliderun_core::task_runtime::TaskSupervisor::new(Arc::clone(&session), None)
                .with_axp_native(axp_native),
        );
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
pub(in crate::dev_server) struct DevServerStateInner {
    pub(in crate::dev_server) status: &'static str,
    pub(in crate::dev_server) status_rev: u64,
    pub(in crate::dev_server) run_id: Option<String>,
    pub(in crate::dev_server) pending_confirm:
        Option<(String, ConfirmRequest, oneshot::Sender<ConfirmDecision>)>,
    pub(in crate::dev_server) pending_ask_user:
        Option<(String, AskUserRequest, oneshot::Sender<AskUserReply>)>,
    pub(in crate::dev_server) trace_events: VecDeque<TraceEvent>,
    pub(in crate::dev_server) trace_offset: usize,
    pub(in crate::dev_server) trace_rev: u64,
    pub(in crate::dev_server) session_rev: u64,
    pub(in crate::dev_server) run_state_rev: u64,
    pub(in crate::dev_server) config_rev: u64,
    pub(in crate::dev_server) seeded_run_state: Option<RunState>,
    pub(in crate::dev_server) live_active: bool,
    pub(in crate::dev_server) last_outcome: Option<RunOutcome>,
    pub(in crate::dev_server) last_error: Option<String>,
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

    pub(in crate::dev_server) fn session_snapshot(&self) -> Value {
        match self.session.lock() {
            Ok(guard) => guard.snapshot(),
            Err(poisoned) => poisoned.into_inner().snapshot(),
        }
    }

    pub(in crate::dev_server) fn bump_config_rev(&self) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.config_rev += 1;
    }

    pub(in crate::dev_server) fn trace_events_snapshot(&self) -> Vec<gliderun_core::TraceEvent> {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.trace_events.iter().cloned().collect()
    }

    pub(in crate::dev_server) fn push_trace(&self, event: TraceEvent) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if inner.trace_events.len() >= MAX_TRACE_EVENTS {
            inner.trace_events.pop_front();
            inner.trace_offset += 1;
        }
        inner.trace_events.push_back(event);
        inner.trace_rev += 1;
    }

    pub(in crate::dev_server) fn snapshot_status(&self) -> Value {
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

    pub(in crate::dev_server) fn read_trace(
        &self,
        since_index: Option<usize>,
        limit: Option<usize>,
    ) -> Value {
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

pub(in crate::dev_server) fn axp_invalid_params(msg: impl Into<String>) -> AxpError {
    AxpError::InvalidParams { reason: msg.into() }
}

pub(in crate::dev_server) fn axp_exec_err(msg: impl Into<String>) -> AxpError {
    AxpError::ExecutionFailed { reason: msg.into() }
}

pub(in crate::dev_server) fn json_out<T: Serialize>(
    value: &T,
) -> axp_core::Result<InProcessOutput> {
    InProcessOutput::json(value)
}

pub(in crate::dev_server) fn json_value_with_ctx(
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

pub(in crate::dev_server) fn json_out_with_ctx<T: Serialize>(
    value: &T,
    axp_session_id: &str,
    axp_job_id: &str,
) -> axp_core::Result<InProcessOutput> {
    let v = serde_json::to_value(value).map_err(|e| axp_exec_err(e.to_string()))?;
    json_value_with_ctx(v, axp_session_id, axp_job_id)
}

pub(in crate::dev_server) const STATE_URI_STATUS: &str = "gliderun://status";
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
pub(in crate::dev_server) struct RunExecParams {
    pub(in crate::dev_server) run_id: String,
    pub(in crate::dev_server) prompt: String,
    pub(in crate::dev_server) mode: ExecutionMode,
    pub(in crate::dev_server) provider: Option<String>,
    pub(in crate::dev_server) backend_kind: BackendKind,
    pub(in crate::dev_server) monitor_id: Option<String>,
    pub(in crate::dev_server) window_id: Option<String>,
    pub(in crate::dev_server) allow_focus_fallback: bool,
    pub(in crate::dev_server) max_turns: Option<usize>,
    pub(in crate::dev_server) l2_thinking_override: Option<String>,
    pub(in crate::dev_server) fallback_provider: Option<String>,
    pub(in crate::dev_server) ask_user_timeout_ms: Option<u64>,
    pub(in crate::dev_server) auto_yes: bool,
    pub(in crate::dev_server) use_session: bool,
    pub(in crate::dev_server) scripted: Option<ScriptedPlanConfig>,
    pub(in crate::dev_server) trust_policy: Option<gliderun_policy::safety::TrustPolicy>,
}

pub(in crate::dev_server) struct RunActiveGuard {
    pub(in crate::dev_server) state: Arc<DevServerState>,
    pub(in crate::dev_server) run_id: String,
    pub(in crate::dev_server) armed: bool,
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

pub(in crate::dev_server) async fn execute_run(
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
        submission_policy: gliderun_types::SubmissionPolicy::ReplaceForeground,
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

pub(in crate::dev_server) fn resolve_safe_export_path(
    raw: &std::path::Path,
) -> Result<std::path::PathBuf, AxpError> {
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
