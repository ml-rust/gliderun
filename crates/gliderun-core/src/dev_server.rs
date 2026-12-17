//! Optional headless AXP / MCP dev server for Gliderun (`--features dev-server`).

use std::collections::VecDeque;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, Weak};

use axp_core::{
    AxpRuntime, CapToken, CapabilitySet, Error as AxpError, InProcessFuture, InProcessOutput,
    InProcessProvider, InvocationContext, RuntimeCapability, StateProvider,
};
use axp_proto::{EnforcementTier, StateEntry, StateSummary};
use axp_transport::{AppState, BasePath, LocalEndpointGuard, ServerPolicy, serve_with_shutdown};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::oneshot;

use crate::ExecutionMode;
use crate::action::Action;
use crate::backend::{BackendKind, DesktopBackend};
use crate::config::{ProvidersConfig, default_config_path, load_providers_config};
use crate::doctor::{run_doctor, run_doctor_async_with_registry};
use crate::error::{GlideError, GlideResult};
use crate::provider::{PlannerRegistry, ProviderSpec};
use crate::runner::{
    AskUserHandler, AskUserReply, AskUserRequest, ConfirmDecision, ConfirmHandler, ConfirmRequest,
    GlideRunner, RunConfig, RunOutcome,
};
use crate::safety::{SafetyContext, TargetInfo, evaluate_action_with_context};
use crate::trace::{TraceBus, TraceEvent};
use crate::voice::VoiceRegistry;

const MAX_TRACE_EVENTS: usize = 512;

const TOOL_NAMES: [&str; 9] = [
    "gliderun.doctor",
    "gliderun.run",
    "gliderun.stop",
    "gliderun.status",
    "gliderun.confirm",
    "gliderun.ask_user",
    "gliderun.trace",
    "gliderun.safety_eval",
    "gliderun.config",
];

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
    /// Whether `ExecutionMode::Live` is permitted (defaults to `false`).
    pub allow_live: bool,
}

impl Default for DevServerConfig {
    fn default() -> Self {
        Self {
            bind: SocketAddr::from(([127, 0, 0, 1], 0)),
            bootstrap_token: None,
            publish_discovery: true,
            app_name: "gliderun".to_string(),
            allow_live: false,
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

/// Thread-safe shared state for the Gliderun dev server.
#[derive(Debug, Default)]
pub struct DevServerState {
    inner: Mutex<DevServerStateInner>,
}

#[derive(Debug)]
struct DevServerStateInner {
    status: &'static str,
    status_rev: u64,
    run_id: Option<String>,
    cancel: Option<Arc<AtomicBool>>,
    pending_confirm: Option<(String, ConfirmRequest, oneshot::Sender<ConfirmDecision>)>,
    pending_ask_user: Option<(String, AskUserRequest, oneshot::Sender<AskUserReply>)>,
    trace_events: VecDeque<TraceEvent>,
    trace_offset: usize,
    trace_rev: u64,
    last_outcome: Option<RunOutcome>,
    last_error: Option<String>,
}

impl Default for DevServerStateInner {
    fn default() -> Self {
        Self {
            status: "idle",
            status_rev: 1,
            run_id: None,
            cancel: None,
            pending_confirm: None,
            pending_ask_user: None,
            trace_events: VecDeque::with_capacity(MAX_TRACE_EVENTS),
            trace_offset: 0,
            trace_rev: 1,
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
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let pending_confirm = inner.pending_confirm.as_ref().map(|(id, req, _)| {
            json!({
                "id": id,
                "turn": req.turn,
                "description": req.description,
                "safety": req.safety,
            })
        });
        let pending_ask_user = inner.pending_ask_user.as_ref().map(|(id, req, _)| {
            json!({
                "id": id,
                "turn": req.turn,
                "question": req.question,
            })
        });
        json!({
            "state": inner.status,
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

struct DevServerBridge {
    state: Arc<DevServerState>,
}

struct PendingConfirmGuard {
    state: Arc<DevServerState>,
}

impl Drop for PendingConfirmGuard {
    fn drop(&mut self) {
        let mut inner = self.state.inner.lock().unwrap_or_else(|e| e.into_inner());
        if inner.status == "awaiting_confirm" {
            inner.status = "running";
            inner.status_rev += 1;
        }
        inner.pending_confirm = None;
    }
}

struct PendingAskUserGuard {
    state: Arc<DevServerState>,
}

impl Drop for PendingAskUserGuard {
    fn drop(&mut self) {
        let mut inner = self.state.inner.lock().unwrap_or_else(|e| e.into_inner());
        if inner.status == "awaiting_user" {
            inner.status = "running";
            inner.status_rev += 1;
        }
        inner.pending_ask_user = None;
    }
}

impl ConfirmHandler for DevServerBridge {
    fn confirm<'a>(
        &'a self,
        req: &'a ConfirmRequest,
    ) -> crate::BoxFuture<'a, GlideResult<ConfirmDecision>> {
        Box::pin(async move {
            let (tx, rx) = oneshot::channel();
            let id = format!("confirm-{}", req.turn);
            {
                let mut inner = self.state.inner.lock().unwrap_or_else(|e| e.into_inner());
                inner.status = "awaiting_confirm";
                inner.status_rev += 1;
                inner.pending_confirm = Some((id, req.clone(), tx));
            }
            let _guard = PendingConfirmGuard {
                state: Arc::clone(&self.state),
            };
            let decision = rx.await.unwrap_or(ConfirmDecision::Deny);
            Ok(decision)
        })
    }
}

impl AskUserHandler for DevServerBridge {
    fn ask_user<'a>(
        &'a self,
        req: &'a AskUserRequest,
    ) -> axp_cu::BoxFuture<'a, GlideResult<AskUserReply>> {
        Box::pin(async move {
            let (tx, rx) = oneshot::channel();
            let id = format!("ask-{}", req.turn);
            {
                let mut inner = self.state.inner.lock().unwrap_or_else(|e| e.into_inner());
                inner.status = "awaiting_user";
                inner.status_rev += 1;
                inner.pending_ask_user = Some((id, req.clone(), tx));
            }
            let _guard = PendingAskUserGuard {
                state: Arc::clone(&self.state),
            };
            let reply = rx.await.unwrap_or(AskUserReply::Cancel);
            Ok(reply)
        })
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

const STATE_URI_STATUS: &str = "gliderun://status";
const STATE_URI_TRACE: &str = "gliderun://trace";

struct DevServerStateProvider(Weak<DevServerState>);

impl StateProvider for DevServerStateProvider {
    fn list(&self, prefix: Option<&str>) -> Vec<StateSummary> {
        let Some(state) = self.0.upgrade() else {
            return Vec::new();
        };
        let (status_rev, trace_rev) = {
            let inner = state.inner.lock().unwrap_or_else(|e| e.into_inner());
            (inner.status_rev, inner.trace_rev)
        };
        let uris = [(STATE_URI_STATUS, status_rev), (STATE_URI_TRACE, trace_rev)];
        uris.into_iter()
            .filter(|(uri, _)| prefix.is_none_or(|p| uri.starts_with(p)))
            .map(|(uri, revision)| StateSummary {
                uri: uri.to_string(),
                content_type: "application/json".to_string(),
                revision,
            })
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
            _ => return None,
        };
        Some(StateEntry {
            uri: uri.to_string(),
            content_type: "application/json".to_string(),
            revision,
            value,
        })
    }
}

#[derive(Debug, Deserialize)]
struct DoctorArgs {
    #[serde(default)]
    async_probe: bool,
}

#[derive(Debug, Deserialize)]
struct RunArgs {
    prompt: String,
    mode: Option<String>,
    provider: Option<String>,
    backend: Option<String>,
    max_turns: Option<usize>,
    #[serde(default)]
    yes: bool,
    #[serde(default = "default_true")]
    wait: bool,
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
    max_turns: Option<usize>,
    auto_yes: bool,
    cancel: Arc<AtomicBool>,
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
        inner.cancel = None;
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
    let provider_spec = match params.provider.as_deref() {
        Some(name) => ProviderSpec::parse(name).map_err(|e| e.to_string())?,
        None => ProviderSpec::demo(),
    };
    let backend = DesktopBackend::resolve(params.backend_kind).map_err(|e| e.to_string())?;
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

    let mut runner = GlideRunner::new(backend, provider_spec, params.mode)
        .with_trace_bus(trace_bus)
        .with_cancel_flag(params.cancel);
    if let Some(turns) = params.max_turns {
        runner = runner.with_config(RunConfig {
            max_turns: turns,
            ..Default::default()
        });
    }
    if !params.auto_yes {
        let bridge = Arc::new(DevServerBridge {
            state: Arc::clone(&state),
        });
        runner = runner
            .with_confirm_handler(Arc::clone(&bridge) as Arc<dyn ConfirmHandler>)
            .with_ask_user_handler(bridge as Arc<dyn AskUserHandler>);
    }

    let result = runner.run(&params.prompt).await;
    drop(runner);
    let _ = trace_task.await;

    active_guard.armed = false;
    let mut inner = state.inner.lock().unwrap_or_else(|e| e.into_inner());
    inner.status = "idle";
    inner.status_rev += 1;
    inner.cancel = None;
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

/// Build the `gliderun` [`InProcessProvider`] exposing all 9 control-plane tools.
pub fn build_gliderun_provider(
    state: Arc<DevServerState>,
    allow_live: bool,
) -> Result<InProcessProvider, String> {
    let doctor_state = Arc::clone(&state);
    let run_state = Arc::clone(&state);
    let stop_state = Arc::clone(&state);
    let status_state = Arc::clone(&state);
    let confirm_state = Arc::clone(&state);
    let ask_state = Arc::clone(&state);
    let trace_state = Arc::clone(&state);

    let provider = InProcessProvider::builder("gliderun")
        .capability(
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
        .capability(
            "gliderun.run",
            "Execute a desktop automation prompt with optional mode and backend",
            "run(prompt: string, mode?: string, provider?: string, backend?: string, max_turns?: integer, yes?: bool, wait?: bool)",
            json!({
                "type": "object",
                "properties": {
                    "prompt": { "type": "string" },
                    "mode": { "type": "string", "enum": ["dry_run", "confirm", "live"] },
                    "provider": { "type": "string" },
                    "backend": { "type": "string", "enum": ["demo", "auto", "linux", "macos", "windows"] },
                    "max_turns": { "type": "integer", "minimum": 1 },
                    "yes": { "type": "boolean" },
                    "wait": { "type": "boolean" }
                },
                "required": ["prompt"],
                "additionalProperties": false
            }),
            move |args: &Value, _ctx: InvocationContext| -> InProcessFuture<'_> {
                let state = Arc::clone(&run_state);
                Box::pin(async move {
                    let parsed: RunArgs = serde_json::from_value(args.clone())
                        .map_err(|e| axp_invalid_params(format!("invalid run args: {e}")))?;
                    let mode = parse_mode(parsed.mode.as_deref())?;
                    if mode == ExecutionMode::Live && !allow_live {
                        return Err(axp_exec_err(
                            "ExecutionMode::Live is disabled on this dev server",
                        ));
                    }
                    let backend_kind = parse_backend(parsed.backend.as_deref())?;
                    let cancel = Arc::new(AtomicBool::new(false));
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
                        inner.cancel = Some(Arc::clone(&cancel));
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
                                max_turns: parsed.max_turns,
                                auto_yes: parsed.yes,
                                cancel,
                            },
                        )
                        .await
                        .map_err(axp_exec_err)?;
                        json_out(&outcome)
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
                                    max_turns: parsed.max_turns,
                                    auto_yes: parsed.yes,
                                    cancel,
                                },
                            )
                            .await;
                        });
                        json_out(&json!({
                            "started": true,
                            "run_id": run_id,
                        }))
                    }
                })
            },
        )
        .capability(
            "gliderun.stop",
            "Cancel the active automation run and clear pending prompts",
            "stop() -> { stopped: bool, run_id?: string }",
            json!({
                "type": "object",
                "properties": {},
                "additionalProperties": false
            }),
            move |_args: &Value, _ctx: InvocationContext| -> InProcessFuture<'_> {
                let state = Arc::clone(&stop_state);
                Box::pin(async move {
                    let mut inner = state.inner.lock().unwrap_or_else(|e| e.into_inner());
                    let run_id = inner.run_id.clone();
                    let stopped = if let Some(flag) = inner.cancel.as_ref() {
                        flag.store(true, Ordering::SeqCst);
                        true
                    } else {
                        false
                    };
                    if let Some((_, _, tx)) = inner.pending_confirm.take() {
                        let _ = tx.send(ConfirmDecision::Deny);
                    }
                    if let Some((_, _, tx)) = inner.pending_ask_user.take() {
                        let _ = tx.send(AskUserReply::Cancel);
                    }
                    inner.status_rev += 1;
                    json_out(&json!({
                        "stopped": stopped,
                        "run_id": run_id,
                    }))
                })
            },
        )
        .capability(
            "gliderun.status",
            "Return current run state, pending prompts, and last outcome",
            "status() -> StatusSnapshot",
            json!({
                "type": "object",
                "properties": {},
                "additionalProperties": false
            }),
            move |_args: &Value, _ctx: InvocationContext| -> InProcessFuture<'_> {
                let state = Arc::clone(&status_state);
                Box::pin(async move { json_out(&state.snapshot_status()) })
            },
        )
        .capability(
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
            move |args: &Value, _ctx: InvocationContext| -> InProcessFuture<'_> {
                let state = Arc::clone(&confirm_state);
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
                    json_out(&json!({ "resolved": resolved }))
                })
            },
        )
        .capability(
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
            move |args: &Value, _ctx: InvocationContext| -> InProcessFuture<'_> {
                let state = Arc::clone(&ask_state);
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
                    json_out(&json!({ "resolved": resolved }))
                })
            },
        )
        .capability(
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
            move |args: &Value, _ctx: InvocationContext| -> InProcessFuture<'_> {
                let state = Arc::clone(&trace_state);
                Box::pin(async move {
                    let parsed: TraceArgs = serde_json::from_value(args.clone())
                        .map_err(|e| axp_invalid_params(format!("invalid trace args: {e}")))?;
                    json_out(&state.read_trace(parsed.since_index, parsed.limit))
                })
            },
        )
        .capability(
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
                    "modal_detected": { "type": "boolean" }
                },
                "required": ["action"],
                "additionalProperties": false
            }),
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
                        user_clarifications: &[],
                    };
                    let decision = evaluate_action_with_context(&parsed.action, &ctx);
                    json_out(&decision)
                })
            },
        )
        .capability(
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
        .build()
        .map_err(|e| e.to_string())?;

    Ok(provider)
}

/// Build [`AppState`], shared [`DevServerState`], and resolved bootstrap token.
pub async fn build_dev_app_state(
    config: &DevServerConfig,
) -> GlideResult<(AppState, Arc<DevServerState>, String)> {
    let state = Arc::new(DevServerState::new());
    let provider = build_gliderun_provider(Arc::clone(&state), config.allow_live)
        .map_err(|e| GlideError::InvalidInput(format!("failed to build AXP provider: {e}")))?;

    let runtime = AxpRuntime::new();
    runtime
        .register_provider(Arc::new(provider))
        .map_err(|e| GlideError::InvalidInput(format!("failed to register AXP provider: {e}")))?;
    runtime.state().register_provider(
        "gliderun-dev",
        Arc::new(DevServerStateProvider(Arc::downgrade(&state))),
    );

    let token = match config.bootstrap_token.as_deref().filter(|t| !t.is_empty()) {
        Some(t) => t.to_string(),
        None => CapToken::generate()
            .map_err(|e| GlideError::InvalidInput(format!("failed to generate token: {e}")))?
            .expose()
            .to_owned(),
    };

    let grants: Vec<RuntimeCapability> = TOOL_NAMES
        .iter()
        .map(|name| RuntimeCapability::Tool((*name).to_string()))
        .collect();

    let policy = ServerPolicy::default()
        .with_enabled_profiles(["axp.core", "axp.execution", "axp.state"])
        .with_allow_dev_none(true)
        .with_default_sandbox_tier(EnforcementTier::DevNone)
        .with_allow_in_process_providers(true)
        .with_default_workspace_shared(std::env::temp_dir())
        .map_err(|e| GlideError::InvalidInput(format!("invalid default workspace: {e}")))?
        .with_default_capabilities(CapabilitySet::new(grants))
        .with_bootstrap_token(&token)
        .map_err(|e| GlideError::InvalidInput(format!("invalid bootstrap token: {e}")))?
        .with_title("Gliderun Dev Server")
        .map_err(|e| GlideError::InvalidInput(format!("invalid server title: {e}")))?
        .with_summary("Headless AXP and MCP control-plane server for Gliderun")
        .map_err(|e| GlideError::InvalidInput(format!("invalid server summary: {e}")))?;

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
                "params": {}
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
                "params": {}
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
                "params": {}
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

        let _ = tx.send(());
        let _ = server_task.await;
    }
}
