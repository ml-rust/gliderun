//! Persistent `codex app-server --listen stdio://` actor for [`crate::provider::CodexPlanner`].
//!
//! Keeps a single warm `codex app-server` child process alive across turns in a
//! channel-driven background Tokio task (never holding a `Mutex` across `.await`),
//! streams `item/agentMessage/delta` notifications into `StreamingActionParser`,
//! auto-declines all `ServerRequest`s, and cleanly cancels in-flight turns via
//! `turn/interrupt` on `Drop`.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Stdio;

use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::sync::{mpsc, oneshot};

use crate::error::{GlideError, GlideResult};

const DISABLE_TOOL_FLAGS: &[&str] = &[
    "--disable",
    "shell_tool",
    "--disable",
    "unified_exec",
    "--disable",
    "computer_use",
    "--disable",
    "browser_use",
    "--disable",
    "apps",
    "--disable",
    "plugins",
    "--disable",
    "image_generation",
    "--disable",
    "view_image",
    "--disable",
    "sleep_tool",
    "--disable",
    "hooks",
    "-c",
    "mcp_servers={}",
];

/// Configuration for spawning `codex app-server`.
#[derive(Debug, Clone)]
pub struct CodexAppServerConfig {
    pub binary: PathBuf,
    pub codex_home: Option<PathBuf>,
    pub system_prompt: String,
    pub developer_instructions: String,
    /// Optional custom args for testing with a mock stdio process.
    pub custom_args: Option<Vec<String>>,
}

/// Commands sent to the background `CodexAppServerActor`.
pub enum ActorCmd {
    PlanTurn {
        model: String,
        effort: Option<String>,
        user_prompt: String,
        image_data_urls: Vec<String>,
        delta_tx: mpsc::UnboundedSender<GlideResult<String>>,
        ack_tx: oneshot::Sender<GlideResult<(String, String)>>,
        cancelled: std::sync::Arc<std::sync::atomic::AtomicBool>,
    },
    CancelTurn {
        thread_id: String,
        turn_id: String,
    },
    ResetSession,
    Prewarm,
}

/// Drop guard that sends `turn/interrupt` (with both `threadId` and `turnId`)
/// if the turn is cancelled or dropped before `turn/completed`.
pub struct TurnCancelGuard {
    cmd_tx: mpsc::Sender<ActorCmd>,
    thread_id: String,
    turn_id: String,
    completed: bool,
}

impl TurnCancelGuard {
    pub fn new(cmd_tx: mpsc::Sender<ActorCmd>, thread_id: String, turn_id: String) -> Self {
        Self {
            cmd_tx,
            thread_id,
            turn_id,
            completed: false,
        }
    }

    pub fn mark_completed(&mut self) {
        self.completed = true;
    }
}

impl Drop for TurnCancelGuard {
    fn drop(&mut self) {
        if !self.completed {
            let _ = self.cmd_tx.try_send(ActorCmd::CancelTurn {
                thread_id: std::mem::take(&mut self.thread_id),
                turn_id: std::mem::take(&mut self.turn_id),
            });
        }
    }
}

/// Handle to the background `CodexAppServerActor`.
#[derive(Clone)]
pub struct CodexAppServerHandle {
    cmd_tx: mpsc::Sender<ActorCmd>,
}

impl CodexAppServerHandle {
    /// Spawns the background actor task and returns its handle.
    pub fn spawn(config: CodexAppServerConfig) -> Self {
        let (cmd_tx, cmd_rx) = mpsc::channel(64);
        tokio::spawn(run_actor(config, cmd_rx));
        Self { cmd_tx }
    }

    /// Starts a turn on the warm `app-server` process.
    /// Returns `(delta_rx, TurnCancelGuard)` on success.
    pub async fn start_turn(
        &self,
        model: String,
        effort: Option<String>,
        user_prompt: String,
        image_data_urls: Vec<String>,
    ) -> GlideResult<(
        mpsc::UnboundedReceiver<GlideResult<String>>,
        TurnCancelGuard,
    )> {
        struct PendingCancelGuard {
            cancelled: std::sync::Arc<std::sync::atomic::AtomicBool>,
            armed: bool,
        }
        impl Drop for PendingCancelGuard {
            fn drop(&mut self) {
                if self.armed {
                    self.cancelled
                        .store(true, std::sync::atomic::Ordering::Release);
                }
            }
        }

        let (delta_tx, delta_rx) = mpsc::unbounded_channel();
        let (ack_tx, ack_rx) = oneshot::channel();
        let cancelled = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        self.cmd_tx
            .send(ActorCmd::PlanTurn {
                model,
                effort,
                user_prompt,
                image_data_urls,
                delta_tx,
                ack_tx,
                cancelled: cancelled.clone(),
            })
            .await
            .map_err(|_| GlideError::Provider("codex app-server actor closed".into()))?;

        let mut pending_guard = PendingCancelGuard {
            cancelled,
            armed: true,
        };
        let (thread_id, turn_id) = ack_rx
            .await
            .map_err(|_| GlideError::Provider("codex app-server actor dropped ack".into()))??;
        pending_guard.armed = false;

        let guard = TurnCancelGuard::new(self.cmd_tx.clone(), thread_id, turn_id);
        Ok((delta_rx, guard))
    }

    /// Clears the cached `thread_id` while keeping the warm child process alive.
    pub fn reset_session(&self) {
        let _ = self.cmd_tx.try_send(ActorCmd::ResetSession);
    }

    /// Eagerly starts the background `app-server` process and JSON-RPC handshake
    /// without starting a thread or turn. Idempotent and non-blocking.
    pub fn prewarm(&self) {
        let _ = self.cmd_tx.try_send(ActorCmd::Prewarm);
    }
}

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new() -> std::io::Result<Self> {
        static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("gliderun-codex-cwd-{}-{n}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        Ok(Self(dir))
    }

    fn path(&self) -> &std::path::Path {
        &self.0
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

struct ActiveProcess {
    child: Child,
    stdin: ChildStdin,
    stdout_lines: tokio::io::Lines<BufReader<ChildStdout>>,
    _temp_cwd: TempDirGuard,
}

struct ActorState {
    config: CodexAppServerConfig,
    proc: Option<ActiveProcess>,
    next_id: u64,
    cached_thread_id: Option<String>,
    pending_rpc: HashMap<u64, oneshot::Sender<GlideResult<Value>>>,
    active_turns: HashMap<(String, String), mpsc::UnboundedSender<GlideResult<String>>>,
    pending_turn_tx: Option<(String, mpsc::UnboundedSender<GlideResult<String>>)>,
}

impl ActorState {
    fn new(config: CodexAppServerConfig) -> Self {
        Self {
            config,
            proc: None,
            next_id: 1,
            cached_thread_id: None,
            pending_rpc: HashMap::new(),
            active_turns: HashMap::new(),
            pending_turn_tx: None,
        }
    }

    fn alloc_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id = self.next_id.saturating_add(1);
        id
    }

    fn clear_process(&mut self, reason: &str) {
        self.proc = None;
        self.cached_thread_id = None;
        for (_, tx) in self.pending_rpc.drain() {
            let _ = tx.send(Err(GlideError::Provider(reason.to_string())));
        }
        if let Some((_, tx)) = self.pending_turn_tx.take() {
            let _ = tx.send(Err(GlideError::Provider(reason.to_string())));
        }
        for (_, tx) in self.active_turns.drain() {
            let _ = tx.send(Err(GlideError::Provider(reason.to_string())));
        }
    }

    async fn send_json(&mut self, val: &Value) -> GlideResult<()> {
        let proc = self
            .proc
            .as_mut()
            .ok_or_else(|| GlideError::Provider("codex app-server not running".into()))?;
        let mut line = serde_json::to_string(val)
            .map_err(|e| GlideError::Provider(format!("json encode: {e}")))?;
        line.push('\n');
        proc.stdin
            .write_all(line.as_bytes())
            .await
            .map_err(|e| GlideError::Provider(format!("codex app-server stdin write: {e}")))?;
        proc.stdin
            .flush()
            .await
            .map_err(|e| GlideError::Provider(format!("codex app-server stdin flush: {e}")))?;
        Ok(())
    }

    async fn ensure_started(&mut self) -> GlideResult<()> {
        if self.proc.is_some() {
            return Ok(());
        }

        if let Some(custom_args) = self.config.custom_args.clone() {
            return self.spawn_and_handshake(&custom_args).await;
        }

        let mut full_args = vec![
            "app-server".to_string(),
            "--listen".to_string(),
            "stdio://".to_string(),
        ];
        full_args.extend(DISABLE_TOOL_FLAGS.iter().map(|s| (*s).to_string()));

        match self.spawn_and_handshake(&full_args).await {
            Ok(()) => Ok(()),
            Err(err) => {
                let msg = err.to_string().to_ascii_lowercase();
                let is_flag_error = msg.contains("--disable")
                    || msg.contains("unexpected argument")
                    || msg.contains("unrecognized")
                    || msg.contains("unknown flag");
                if !is_flag_error {
                    return Err(err);
                }
                // Fallback to bare `codex app-server --listen stdio://` for older CLI versions.
                let bare_args = vec![
                    "app-server".to_string(),
                    "--listen".to_string(),
                    "stdio://".to_string(),
                ];
                self.spawn_and_handshake(&bare_args).await
            }
        }
    }

    async fn spawn_and_handshake(&mut self, args: &[String]) -> GlideResult<()> {
        let temp_cwd = TempDirGuard::new()
            .map_err(|e| GlideError::Provider(format!("temp cwd failed: {e}")))?;

        let mut cmd = build_command(
            &self.config.binary,
            args,
            temp_cwd.path(),
            self.config.codex_home.as_deref(),
        );
        let mut child = cmd
            .spawn()
            .map_err(|e| GlideError::Provider(format!("spawn codex app-server: {e}")))?;

        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| GlideError::Provider("codex app-server missing stdin".into()))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| GlideError::Provider("codex app-server missing stdout".into()))?;
        let stderr_buf: std::sync::Arc<std::sync::Mutex<String>> =
            std::sync::Arc::new(std::sync::Mutex::new(String::new()));
        if let Some(stderr) = child.stderr.take() {
            let buf = std::sync::Arc::clone(&stderr_buf);
            tokio::spawn(async move {
                let mut reader = BufReader::new(stderr).lines();
                while let Ok(Some(line)) = reader.next_line().await {
                    if let Ok(mut guard) = buf.lock()
                        && guard.len() < 4096
                    {
                        if !guard.is_empty() {
                            guard.push('\n');
                        }
                        guard.push_str(&line);
                    }
                }
            });
        }

        self.proc = Some(ActiveProcess {
            child,
            stdin,
            stdout_lines: BufReader::new(stdout).lines(),
            _temp_cwd: temp_cwd,
        });

        let init_id = self.alloc_id();
        let init_req = json!({
            "jsonrpc": "2.0",
            "id": init_id,
            "method": "initialize",
            "params": {
                "clientInfo": {
                    "name": "gliderun",
                    "version": env!("CARGO_PKG_VERSION"),
                },
                "capabilities": {
                    "experimentalApi": true
                }
            }
        });
        if let Err(e) = self.send_json(&init_req).await {
            self.clear_process("initialize write failed");
            return Err(e);
        }

        // Wait for initialize response
        loop {
            let line = match tokio::time::timeout(
                std::time::Duration::from_secs(15),
                self.read_next_line(),
            )
            .await
            {
                Ok(Ok(Some(l))) => l,
                Ok(Ok(None)) => {
                    tokio::time::sleep(std::time::Duration::from_millis(20)).await;
                    let detail = stderr_buf
                        .lock()
                        .ok()
                        .map(|g| g.trim().to_string())
                        .unwrap_or_default();
                    self.clear_process("codex app-server exited during initialize");
                    let msg = if detail.is_empty() {
                        "codex app-server exited during initialize".to_string()
                    } else {
                        format!("codex app-server exited during initialize: {detail}")
                    };
                    return Err(GlideError::Provider(msg));
                }
                Ok(Err(e)) => {
                    self.clear_process("initialize read failed");
                    return Err(e);
                }
                Err(_) => {
                    self.clear_process("initialize timed out after 15s");
                    return Err(GlideError::Provider(
                        "codex app-server initialize timed out after 15s".into(),
                    ));
                }
            };
            if let Ok(frame) = serde_json::from_str::<Value>(&line) {
                if frame.get("id").and_then(Value::as_u64) == Some(init_id) {
                    if let Some(err) = frame.get("error") {
                        self.clear_process("initialize returned error");
                        return Err(GlideError::Provider(format!(
                            "codex app-server initialize error: {err}"
                        )));
                    }
                    break;
                }
                self.handle_incoming_frame(frame).await;
            }
        }

        let initialized_notif = json!({
            "jsonrpc": "2.0",
            "method": "initialized"
        });
        self.send_json(&initialized_notif).await?;
        Ok(())
    }

    async fn read_next_line(&mut self) -> GlideResult<Option<String>> {
        let proc = self
            .proc
            .as_mut()
            .ok_or_else(|| GlideError::Provider("codex app-server not running".into()))?;
        proc.stdout_lines
            .next_line()
            .await
            .map_err(|e| GlideError::Provider(format!("codex app-server stdout read: {e}")))
    }

    async fn rpc_call(&mut self, method: &str, params: Value) -> GlideResult<Value> {
        let id = self.alloc_id();
        let req = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params,
        });
        let (tx, mut rx) = oneshot::channel();
        self.pending_rpc.insert(id, tx);
        if let Err(e) = self.send_json(&req).await {
            self.pending_rpc.remove(&id);
            return Err(e);
        }

        loop {
            if let Ok(res) = rx.try_recv() {
                return res;
            }
            match tokio::time::timeout(std::time::Duration::from_secs(15), self.read_next_line())
                .await
            {
                Ok(Ok(Some(line))) => {
                    if let Ok(frame) = serde_json::from_str::<Value>(&line) {
                        self.handle_incoming_frame(frame).await;
                    }
                }
                Ok(Ok(None)) => {
                    self.clear_process("codex app-server exited unexpectedly");
                    return Err(GlideError::Provider(
                        "codex app-server exited unexpectedly".into(),
                    ));
                }
                Ok(Err(e)) => {
                    self.clear_process("codex app-server read error");
                    return Err(e);
                }
                Err(_) => {
                    self.pending_rpc.remove(&id);
                    self.clear_process("codex app-server rpc_call timed out after 15s");
                    return Err(GlideError::Provider(format!(
                        "codex app-server {method} timed out after 15s"
                    )));
                }
            }
        }
    }

    async fn ensure_thread(&mut self, model: &str) -> GlideResult<String> {
        if let Some(tid) = &self.cached_thread_id {
            return Ok(tid.clone());
        }
        let cwd_str = self
            .proc
            .as_ref()
            .map(|p| p._temp_cwd.path().to_string_lossy().to_string())
            .unwrap_or_else(|| "/tmp".to_string());

        let mut params = json!({
            "sandbox": "read-only",
            "approvalPolicy": "never",
            "ephemeral": true,
            "cwd": cwd_str,
            "config": { "web_search": "disabled" },
            "baseInstructions": self.config.system_prompt,
            "developerInstructions": self.config.developer_instructions,
        });
        if !model.trim().is_empty() && model != "default" {
            params["model"] = json!(model);
        }

        let res = self.rpc_call("thread/start", params).await?;
        let thread_id = res
            .pointer("/thread/id")
            .and_then(Value::as_str)
            .or_else(|| res.get("threadId").and_then(Value::as_str))
            .ok_or_else(|| GlideError::Provider("thread/start missing thread.id".into()))?
            .to_string();
        self.cached_thread_id = Some(thread_id.clone());
        Ok(thread_id)
    }

    async fn handle_plan_turn(
        &mut self,
        model: String,
        effort: Option<String>,
        user_prompt: String,
        image_data_urls: Vec<String>,
        delta_tx: mpsc::UnboundedSender<GlideResult<String>>,
    ) -> GlideResult<(String, String)> {
        self.ensure_started().await?;
        let thread_id = self.ensure_thread(&model).await?;

        let mut input = vec![json!({
            "type": "text",
            "text": user_prompt,
        })];
        for url in image_data_urls {
            input.push(json!({
                "type": "image",
                "url": url,
            }));
        }

        let mut params = json!({
            "threadId": thread_id,
            "sandboxPolicy": {
                "type": "readOnly",
                "networkAccess": false,
            },
            "approvalPolicy": "never",
            "input": input,
        });
        if !model.trim().is_empty() && model != "default" {
            params["model"] = json!(model);
        }
        let has_effort =
            if let Some(eff) = effort.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                params["effort"] = json!(eff);
                true
            } else {
                false
            };

        self.pending_turn_tx = Some((thread_id.clone(), delta_tx));
        let res = match self.rpc_call("turn/start", params.clone()).await {
            Ok(res) => res,
            Err(err) => {
                let err_msg = err.to_string();
                let is_effort_err = has_effort
                    && (err_msg.contains("-32602")
                        || err_msg.to_ascii_lowercase().contains("effort"));
                if is_effort_err {
                    if let Some(obj) = params.as_object_mut() {
                        obj.remove("effort");
                    }
                    match self.rpc_call("turn/start", params).await {
                        Ok(res) => res,
                        Err(retry_err) => {
                            self.pending_turn_tx = None;
                            return Err(retry_err);
                        }
                    }
                } else {
                    self.pending_turn_tx = None;
                    return Err(err);
                }
            }
        };
        let turn_id = res
            .pointer("/turn/id")
            .and_then(Value::as_str)
            .or_else(|| res.get("turnId").and_then(Value::as_str))
            .ok_or_else(|| {
                self.pending_turn_tx = None;
                GlideError::Provider("turn/start missing turn.id".into())
            })?
            .to_string();

        if let Some((_, tx)) = self.pending_turn_tx.take() {
            self.active_turns
                .insert((thread_id.clone(), turn_id.clone()), tx);
        }
        Ok((thread_id, turn_id))
    }

    async fn handle_incoming_frame(&mut self, frame: Value) {
        let id = frame.get("id").cloned();
        let method = frame
            .get("method")
            .and_then(Value::as_str)
            .map(str::to_string);

        match (id, method) {
            // ServerRequest: has both `id` and `method`
            (Some(req_id), Some(req_method)) => {
                let reply = build_server_request_reply(&req_id, &req_method);
                let _ = self.send_json(&reply).await;
            }
            // JSON-RPC Response: has `id`, no `method`
            (Some(resp_id), None) => {
                if let Some(num_id) = resp_id.as_u64()
                    && let Some(tx) = self.pending_rpc.remove(&num_id)
                {
                    if let Some(err) = frame.get("error") {
                        let _ = tx.send(Err(GlideError::Provider(format!(
                            "codex app-server rpc error: {err}"
                        ))));
                    } else {
                        let result = frame.get("result").cloned().unwrap_or(Value::Null);
                        let _ = tx.send(Ok(result));
                    }
                }
            }
            // Notification: has `method`, no `id`
            (None, Some(notif_method)) => {
                let params = frame.get("params").unwrap_or(&Value::Null);
                let thread_id = params
                    .get("threadId")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string();
                let turn_id = params
                    .get("turnId")
                    .and_then(Value::as_str)
                    .or_else(|| params.pointer("/turn/id").and_then(Value::as_str))
                    .unwrap_or_default()
                    .to_string();

                if notif_method == "item/agentMessage/delta" {
                    if let Some(delta) = params.get("delta").and_then(Value::as_str) {
                        let tx = self
                            .active_turns
                            .get(&(thread_id.clone(), turn_id))
                            .or_else(|| {
                                self.pending_turn_tx
                                    .as_ref()
                                    .filter(|(tid, _)| tid == &thread_id)
                                    .map(|(_, tx)| tx)
                            });
                        if let Some(tx) = tx {
                            let _ = tx.send(Ok(delta.to_string()));
                        }
                    }
                } else if notif_method == "turn/completed" {
                    let tx = self
                        .active_turns
                        .remove(&(thread_id.clone(), turn_id))
                        .or_else(|| {
                            self.pending_turn_tx
                                .take_if(|(tid, _)| tid == &thread_id)
                                .map(|(_, tx)| tx)
                        });
                    if let Some(tx) = tx {
                        let status = params
                            .pointer("/turn/status")
                            .and_then(Value::as_str)
                            .unwrap_or_default();
                        if status == "failed" || status == "interrupted" {
                            let msg = params
                                .pointer("/turn/error/message")
                                .and_then(Value::as_str)
                                .filter(|s| !s.is_empty())
                                .unwrap_or(status);
                            let _ = tx.send(Err(GlideError::Provider(format!(
                                "codex turn {status}: {msg}"
                            ))));
                        }
                    }
                } else if notif_method == "turn/failed"
                    || (notif_method == "error"
                        && !params
                            .get("willRetry")
                            .and_then(Value::as_bool)
                            .unwrap_or(false))
                {
                    let tx = self
                        .active_turns
                        .remove(&(thread_id.clone(), turn_id))
                        .or_else(|| {
                            self.pending_turn_tx
                                .take_if(|(tid, _)| tid == &thread_id)
                                .map(|(_, tx)| tx)
                        });
                    if let Some(tx) = tx {
                        let msg = params
                            .pointer("/error/message")
                            .and_then(Value::as_str)
                            .or_else(|| params.get("message").and_then(Value::as_str))
                            .unwrap_or("codex turn failed");
                        let _ = tx.send(Err(GlideError::Provider(msg.to_string())));
                    }
                }
            }
            (None, None) => {}
        }
    }
}

fn build_server_request_reply(id: &Value, method: &str) -> Value {
    if method == "applyPatchApproval" || method == "execCommandApproval" {
        return json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": { "decision": "denied" }
        });
    }
    let lower = method.to_ascii_lowercase();
    if lower.contains("approval") {
        json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": { "decision": "decline" }
        })
    } else if lower.contains("requestuserinput") {
        json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": { "answers": {} }
        })
    } else if lower.contains("elicitation") {
        json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": { "action": "decline" }
        })
    } else if lower.contains("permissions") {
        json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": { "permissions": {} }
        })
    } else {
        json!({
            "jsonrpc": "2.0",
            "id": id,
            "error": { "code": -32601, "message": "Method not found" }
        })
    }
}

fn build_command(binary: &Path, args: &[String], cwd: &Path, codex_home: Option<&Path>) -> Command {
    #[cfg(windows)]
    let mut cmd = {
        let is_batch = binary
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("cmd") || e.eq_ignore_ascii_case("bat"));
        let mut c = if is_batch {
            let mut c = Command::new("cmd");
            c.arg("/C").arg(binary);
            c
        } else {
            Command::new(binary)
        };
        c.creation_flags(0x0800_0000);
        c
    };

    #[cfg(not(windows))]
    let mut cmd = Command::new(binary);

    cmd.args(args)
        .current_dir(cwd)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);

    if let Some(home) = codex_home {
        cmd.env("CODEX_HOME", home);
    }
    if let Some(key) = crate::config::resolve_secret("OPENAI_API_KEY")
        && !key.trim().is_empty()
    {
        cmd.env("OPENAI_API_KEY", key);
    }
    cmd
}

async fn run_actor(config: CodexAppServerConfig, mut cmd_rx: mpsc::Receiver<ActorCmd>) {
    let mut state = ActorState::new(config);

    loop {
        if state.proc.is_some() {
            let next_line_fut = async {
                if let Some(proc) = state.proc.as_mut() {
                    proc.stdout_lines.next_line().await
                } else {
                    std::future::pending().await
                }
            };

            tokio::select! {
                cmd = cmd_rx.recv() => {
                    match cmd {
                        Some(ActorCmd::PlanTurn { model, effort, user_prompt, image_data_urls, delta_tx, ack_tx, cancelled }) => {
                            let res = state.handle_plan_turn(model, effort, user_prompt, image_data_urls, delta_tx).await;
                            if let Ok((thread_id, turn_id)) = &res
                                && cancelled.load(std::sync::atomic::Ordering::Acquire)
                            {
                                state.active_turns.remove(&(thread_id.clone(), turn_id.clone()));
                                let id = state.alloc_id();
                                let req = json!({
                                    "jsonrpc": "2.0",
                                    "id": id,
                                    "method": "turn/interrupt",
                                    "params": {
                                        "threadId": thread_id,
                                        "turnId": turn_id,
                                    }
                                });
                                let _ = state.send_json(&req).await;
                            }
                            let _ = ack_tx.send(res);
                        }
                        Some(ActorCmd::CancelTurn { thread_id, turn_id }) => {
                            state.active_turns.remove(&(thread_id.clone(), turn_id.clone()));
                            let id = state.alloc_id();
                            let req = json!({
                                "jsonrpc": "2.0",
                                "id": id,
                                "method": "turn/interrupt",
                                "params": {
                                    "threadId": thread_id,
                                    "turnId": turn_id,
                                }
                            });
                            let _ = state.send_json(&req).await;
                        }
                        Some(ActorCmd::ResetSession) => {
                            state.cached_thread_id = None;
                        }
                        Some(ActorCmd::Prewarm) => {}
                        None => break,
                    }
                }
                line_res = next_line_fut => {
                    match line_res {
                        Ok(Some(line)) => {
                            if let Ok(frame) = serde_json::from_str::<Value>(&line) {
                                state.handle_incoming_frame(frame).await;
                            }
                        }
                        Ok(None) => {
                            state.clear_process("codex app-server exited");
                        }
                        Err(_) => {
                            state.clear_process("codex app-server stdout error");
                        }
                    }
                }
            }
        } else {
            match cmd_rx.recv().await {
                Some(ActorCmd::PlanTurn {
                    model,
                    effort,
                    user_prompt,
                    image_data_urls,
                    delta_tx,
                    ack_tx,
                    cancelled,
                }) => {
                    if cancelled.load(std::sync::atomic::Ordering::Acquire) {
                        let _ = ack_tx.send(Err(GlideError::Cancelled));
                    } else {
                        let res = state
                            .handle_plan_turn(model, effort, user_prompt, image_data_urls, delta_tx)
                            .await;
                        if let Ok((tid, turn_id)) = &res
                            && cancelled.load(std::sync::atomic::Ordering::Acquire)
                        {
                            state.active_turns.remove(&(tid.clone(), turn_id.clone()));
                            let id = state.alloc_id();
                            let req = json!({
                                "jsonrpc": "2.0",
                                "id": id,
                                "method": "turn/interrupt",
                                "params": {
                                    "threadId": tid,
                                    "turnId": turn_id,
                                }
                            });
                            let _ = state.send_json(&req).await;
                        }
                        let _ = ack_tx.send(res);
                    }
                }
                Some(ActorCmd::CancelTurn { .. }) => {}
                Some(ActorCmd::ResetSession) => {
                    state.cached_thread_id = None;
                }
                Some(ActorCmd::Prewarm) => {
                    if let Err(e) = state.ensure_started().await {
                        eprintln!("codex app-server prewarm failed: {e}");
                    }
                }
                None => break,
            }
        }
    }

    if let Some(mut proc) = state.proc.take() {
        let _ = proc.child.kill().await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    struct TempFileGuard(PathBuf);
    #[cfg(unix)]
    impl Drop for TempFileGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn mock_app_server_multi_turn_cancel_decline_and_reset() {
        // Create a mock python3 stdio app-server script
        let script = r#"
import json, sys

turn_counter = 0
for raw in sys.stdin:
    raw = raw.strip()
    if not raw:
        continue
    msg = json.loads(raw)
    mid = msg.get("id")
    method = msg.get("method")
    params = msg.get("params", {})

    if method == "initialize":
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"serverInfo": {"name": "mock"}}}), flush=True)
    elif method == "initialized":
        pass
    elif method == "thread/start":
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"thread": {"id": f"th_{mid}"}}}), flush=True)
    elif method == "turn/start":
        turn_counter += 1
        tid = params["threadId"]
        turn_id = f"turn_{turn_counter}"
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"turn": {"id": turn_id}}}), flush=True)
        # Emit a ServerRequest approval that must be auto-declined
        print(json.dumps({"jsonrpc": "2.0", "id": 900 + turn_counter, "method": "execCommandApproval", "params": {"command": "rm -rf /"}}), flush=True)
        # Emit delta and completion
        print(json.dumps({"jsonrpc": "2.0", "method": "item/agentMessage/delta", "params": {"threadId": tid, "turnId": turn_id, "delta": "{\"type\":\"done\"}\n"}}), flush=True)
        print(json.dumps({"jsonrpc": "2.0", "method": "turn/completed", "params": {"threadId": tid, "turn": {"id": turn_id}}}), flush=True)
    elif method == "turn/interrupt":
        assert "threadId" in params and "turnId" in params
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {}}), flush=True)
"#;
        let tmp_path = std::env::temp_dir().join(format!(
            "gliderun-mock-app-server-{}.py",
            std::process::id()
        ));
        std::fs::write(&tmp_path, script.as_bytes()).expect("write script");
        let _tmp = TempFileGuard(tmp_path.clone());
        let path = tmp_path.to_string_lossy().to_string();

        let handle = CodexAppServerHandle::spawn(CodexAppServerConfig {
            binary: PathBuf::from("python3"),
            codex_home: None,
            system_prompt: "sys".to_string(),
            developer_instructions: "dev".to_string(),
            custom_args: Some(vec![path]),
        });

        // Turn 1
        let (mut rx1, mut guard1) = handle
            .start_turn("default".to_string(), None, "hello".to_string(), Vec::new())
            .await
            .expect("turn 1");
        let mut out1 = String::new();
        while let Some(chunk) = rx1.recv().await {
            out1.push_str(&chunk.expect("delta"));
        }
        guard1.mark_completed();
        assert!(out1.contains("\"done\""));

        // Turn 2 reuses thread, then drop guard without mark_completed to exercise turn/interrupt
        let (mut rx2, guard2) = handle
            .start_turn(
                "default".to_string(),
                None,
                "hello 2".to_string(),
                Vec::new(),
            )
            .await
            .expect("turn 2");
        drop(guard2);
        while rx2.recv().await.is_some() {}

        // Reset session clears cached thread_id
        handle.reset_session();
        let (mut rx3, mut guard3) = handle
            .start_turn(
                "default".to_string(),
                None,
                "hello 3".to_string(),
                Vec::new(),
            )
            .await
            .expect("turn 3");
        let mut out3 = String::new();
        while let Some(chunk) = rx3.recv().await {
            out3.push_str(&chunk.expect("delta"));
        }
        guard3.mark_completed();
        assert!(out3.contains("\"done\""));
    }

    #[test]
    fn server_request_replies_match_contract() {
        let id = json!(42);
        assert_eq!(
            build_server_request_reply(&id, "execCommandApproval")["result"]["decision"],
            "denied"
        );
        assert_eq!(
            build_server_request_reply(&id, "requestUserInput")["result"]["answers"],
            json!({})
        );
        assert_eq!(
            build_server_request_reply(&id, "elicitation")["result"]["action"],
            "decline"
        );
        assert_eq!(
            build_server_request_reply(&id, "permissions")["result"]["permissions"],
            json!({})
        );
        assert_eq!(
            build_server_request_reply(&id, "tool/call")["error"]["code"],
            -32601
        );
    }

    #[tokio::test]
    async fn prewarm_is_idempotent_and_non_blocking() {
        let handle = CodexAppServerHandle::spawn(CodexAppServerConfig {
            binary: PathBuf::from("gliderun-nonexistent-codex-binary-for-prewarm-test"),
            codex_home: None,
            system_prompt: "sys".to_string(),
            developer_instructions: "dev".to_string(),
            custom_args: None,
        });
        handle.prewarm();
        handle.prewarm();
        tokio::task::yield_now().await;
        // Actor stays alive after failed prewarm and subsequent calls remain safe.
        handle.reset_session();
        handle.prewarm();
    }
}
