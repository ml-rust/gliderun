//! Thin stdio JSON-RPC 2.0 adapter over the in-process AXP runtime (`--features dev-server`).
//!
//! Uses a dedicated reader thread (`std::io::BufRead`) and spawns every incoming JSON-RPC
//! request onto its own Tokio task so control-plane calls (`gliderun.stop`, `gliderun.confirm`,
//! `gliderun.ask_user`, `gliderun.status`, `gliderun.observe`, `gliderun.annotate`,
//! `notifications/cancelled`) never deadlock behind a blocked `gliderun.run` or `gliderun.act`.

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::sync::{Arc, Mutex};

use axp_core::{AxpRuntime, CapabilitySet, RuntimeCapability, SessionOptions};
use axp_proto::{EnforcementTier, JobId, JobPayload, JobStartRequest, JobStatusProto, SessionId};
use serde_json::{Value, json};
use tokio::sync::mpsc;

use crate::dev_server::{
    CONFIG_WRITE_TOOLS, DevServerConfig, DevServerState, DevServerStateProvider, TOOL_NAMES,
    build_gliderun_provider_with_max_mode,
};
use crate::error::{GlideError, GlideResult};

const DESCRIBE_BATCH_SIZE: usize = 32;
const WAIT_CHUNK_MS: u64 = 5_000;
const INSTANT_WAIT_MS: u64 = 250;
const MCP_PROTOCOL_VERSION: &str = "2024-11-05";

fn is_instant_tool(tool_name: &str) -> bool {
    matches!(
        tool_name,
        "gliderun.status"
            | "gliderun.version"
            | "gliderun.config"
            | "gliderun.providers"
            | "gliderun.voice_engines"
            | "gliderun.voice_status"
            | "gliderun.tts_voices"
            | "gliderun.live_providers"
            | "gliderun.monitors"
            | "gliderun.trust_policy_get"
            | "gliderun.session_info"
            | "gliderun.safety_eval"
            | "gliderun.stop"
            | "gliderun.confirm"
            | "gliderun.ask_user"
            | "gliderun.annotate"
    )
}

/// Serve AXP/MCP JSON-RPC 2.0 over process `stdin` / `stdout` until EOF.
pub async fn serve_stdio(config: DevServerConfig) -> GlideResult<()> {
    serve_stdio_io(config, std::io::stdin(), std::io::stdout()).await
}

/// Serve AXP/MCP JSON-RPC 2.0 over arbitrary blocking `reader` / `writer` streams until EOF.
pub async fn serve_stdio_io<R, W>(
    config: DevServerConfig,
    reader: R,
    mut writer: W,
) -> GlideResult<()>
where
    R: Read + Send + 'static,
    W: Write + Send + 'static,
{
    let state = Arc::new(DevServerState::new());
    let provider = build_gliderun_provider_with_max_mode(
        Arc::clone(&state),
        config.allow_live,
        config.allow_config_write,
        config.max_mode,
    )
    .map_err(|e| GlideError::InvalidInput(format!("failed to build AXP provider: {e}")))?;

    let runtime = Arc::new(AxpRuntime::new());
    runtime
        .register_provider(Arc::new(provider))
        .map_err(|e| GlideError::InvalidInput(format!("failed to register AXP provider: {e}")))?;
    runtime.state().register_provider(
        "gliderun-dev",
        Arc::new(DevServerStateProvider(Arc::downgrade(&state))),
    );

    let grants: Vec<RuntimeCapability> = TOOL_NAMES
        .iter()
        .filter(|name| config.allow_config_write || !CONFIG_WRITE_TOOLS.contains(name))
        .map(|name| RuntimeCapability::Tool((*name).to_string()))
        .collect();

    let (session_id, cap_token) = runtime
        .open_session(
            None,
            EnforcementTier::DevNone,
            CapabilitySet::new(grants),
            SessionOptions {
                allow_in_process_providers: true,
                durable: false,
                ..SessionOptions::default()
            },
        )
        .map_err(|e| GlideError::InvalidInput(format!("failed to open AXP session: {e}")))?;
    let cap_token_str = cap_token.expose().to_owned();

    let (line_tx, mut line_rx) = mpsc::channel::<String>(128);
    let reader_handle = std::thread::spawn(move || {
        let mut buf_reader = BufReader::new(reader);
        let mut line = String::new();
        loop {
            line.clear();
            match buf_reader.read_line(&mut line) {
                Ok(0) => break,
                Ok(_) => {
                    let trimmed = line.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    if line_tx.blocking_send(trimmed.to_string()).is_err() {
                        break;
                    }
                }
                Err(_) => break,
            }
        }
    });

    let (out_tx, mut out_rx) = mpsc::unbounded_channel::<String>();
    let writer_handle = std::thread::spawn(move || {
        while let Some(msg) = out_rx.blocking_recv() {
            if writer.write_all(msg.as_bytes()).is_err() {
                break;
            }
            if writer.write_all(b"\n").is_err() {
                break;
            }
            if writer.flush().is_err() {
                break;
            }
        }
    });

    let active_jobs: Arc<Mutex<HashMap<String, (JobId, bool)>>> =
        Arc::new(Mutex::new(HashMap::new()));
    let mut in_flight = Vec::new();

    while let Some(raw_line) = line_rx.recv().await {
        let msg: Value = match serde_json::from_str(&raw_line) {
            Ok(v) => v,
            Err(err) => {
                let resp = jsonrpc_error(Value::Null, -32700, format!("parse error: {err}"));
                send_json(&out_tx, &resp);
                continue;
            }
        };

        let runtime = Arc::clone(&runtime);
        let state = Arc::clone(&state);
        let session_id = session_id.clone();
        let cap_token_str = cap_token_str.clone();
        let out_tx = out_tx.clone();
        let active_jobs = Arc::clone(&active_jobs);

        let task = tokio::spawn(async move {
            handle_message(
                msg,
                runtime,
                state,
                session_id,
                cap_token_str,
                out_tx,
                active_jobs,
            )
            .await;
        });
        in_flight.push(task);
        in_flight.retain(|t| !t.is_finished());
    }

    // Clean EOF shutdown: cancel active runs, stop WarmScreenHub, close AXP session.
    state.shutdown();
    {
        let jobs: Vec<JobId> = active_jobs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .drain()
            .map(|(_, (j, _))| j)
            .collect();
        for job_id in jobs {
            let _ = runtime.cancel_job(&session_id, &job_id);
        }
    }
    let _ = runtime.close_session_async(&session_id).await;
    for task in in_flight {
        let _ = task.await;
    }

    drop(out_tx);
    let _ = reader_handle.join();
    let _ = writer_handle.join();
    Ok(())
}

async fn handle_message(
    msg: Value,
    runtime: Arc<AxpRuntime>,
    state: Arc<DevServerState>,
    session_id: SessionId,
    cap_token: String,
    out_tx: mpsc::UnboundedSender<String>,
    active_jobs: Arc<Mutex<HashMap<String, (JobId, bool)>>>,
) {
    let method = match msg.get("method").and_then(Value::as_str) {
        Some(m) => m,
        None => {
            if let Some(id) = msg.get("id").cloned() {
                send_json(&out_tx, &jsonrpc_error(id, -32600, "missing method"));
            }
            return;
        }
    };
    let id = msg.get("id").cloned();
    let params = msg.get("params").cloned().unwrap_or(Value::Null);

    match method {
        "notifications/initialized" => {}
        "notifications/cancelled" => {
            let mut cancel_desktop_run = false;
            if let Some(req_id) = params.get("requestId") {
                let key = request_id_key(req_id);
                let entry = active_jobs
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .remove(&key);
                if let Some((job_id, is_desktop_run)) = entry {
                    let _ = runtime.cancel_job(&session_id, &job_id);
                    cancel_desktop_run = is_desktop_run;
                }
            }
            if cancel_desktop_run {
                let _ = state.supervisor.cancel(None);
            }
        }
        "initialize" => {
            if let Some(id) = id {
                let result = json!({
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {
                        "tools": { "listChanged": false }
                    },
                    "serverInfo": {
                        "name": "gliderun",
                        "version": env!("CARGO_PKG_VERSION"),
                    }
                });
                send_json(&out_tx, &jsonrpc_result(id, result));
            }
        }
        "ping" => {
            if let Some(id) = id {
                send_json(&out_tx, &jsonrpc_result(id, json!({})));
            }
        }
        "tools/list" => {
            let Some(id) = id else {
                return;
            };
            match list_tools(&runtime, &session_id) {
                Ok(tools) => send_json(&out_tx, &jsonrpc_result(id, json!({ "tools": tools }))),
                Err(err) => send_json(&out_tx, &jsonrpc_error(id, -32603, err)),
            }
        }
        "tools/call" => {
            let Some(id) = id else {
                return;
            };
            let tool_name = match params.get("name").and_then(Value::as_str) {
                Some(n) => n.to_string(),
                None => {
                    send_json(&out_tx, &jsonrpc_error(id, -32602, "missing tool name"));
                    return;
                }
            };
            let arguments = params
                .get("arguments")
                .cloned()
                .unwrap_or_else(|| json!({}));

            let is_desktop_run = matches!(
                tool_name.as_str(),
                "gliderun.run" | "gliderun.run_audio" | "gliderun.act"
            );
            let key = request_id_key(&id);

            let req = JobStartRequest::new(
                session_id.clone(),
                cap_token,
                JobPayload::Capability {
                    name: tool_name.clone(),
                    params: arguments,
                },
            );

            let final_resp = if is_instant_tool(&tool_name) {
                let req = req.with_wait_ms(INSTANT_WAIT_MS);
                let resp = match runtime.start_job_response(&req).await {
                    Ok(r) => r,
                    Err(err) => {
                        let payload = mcp_error_result(&err.to_string());
                        send_json(&out_tx, &jsonrpc_result(id, payload));
                        return;
                    }
                };
                match &resp.status {
                    None
                    | Some(JobStatusProto::Pending)
                    | Some(JobStatusProto::Running)
                    | Some(JobStatusProto::AwaitingApproval { .. }) => {
                        let job_id = resp.job_id.clone();
                        active_jobs
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .insert(key.clone(), (job_id.clone(), false));
                        let res = loop {
                            match runtime
                                .wait_job_response(&session_id, &job_id, WAIT_CHUNK_MS)
                                .await
                            {
                                Ok(resp) => match &resp.status {
                                    None
                                    | Some(JobStatusProto::Pending)
                                    | Some(JobStatusProto::Running)
                                    | Some(JobStatusProto::AwaitingApproval { .. }) => continue,
                                    Some(_) => break Ok(resp),
                                },
                                Err(err) => break Err(err.to_string()),
                            }
                        };
                        active_jobs
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .remove(&key);
                        res
                    }
                    Some(_) => Ok(resp),
                }
            } else {
                let job_id = match runtime.start_job(&req).await {
                    Ok(jid) => jid,
                    Err(err) => {
                        let payload = mcp_error_result(&err.to_string());
                        send_json(&out_tx, &jsonrpc_result(id, payload));
                        return;
                    }
                };
                active_jobs
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(key.clone(), (job_id.clone(), is_desktop_run));

                let res = loop {
                    match runtime
                        .wait_job_response(&session_id, &job_id, WAIT_CHUNK_MS)
                        .await
                    {
                        Ok(resp) => match &resp.status {
                            None
                            | Some(JobStatusProto::Pending)
                            | Some(JobStatusProto::Running)
                            | Some(JobStatusProto::AwaitingApproval { .. }) => continue,
                            Some(_) => break Ok(resp),
                        },
                        Err(err) => break Err(err.to_string()),
                    }
                };
                active_jobs
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .remove(&key);
                res
            };

            match final_resp {
                Ok(resp) => {
                    let payload = match resp.status {
                        Some(JobStatusProto::Exited { code: 0 }) => {
                            let val = resp.result.unwrap_or(Value::Null);
                            let text =
                                serde_json::to_string(&val).unwrap_or_else(|_| "null".to_string());
                            json!({
                                "content": [{ "type": "text", "text": text }],
                                "structuredContent": val,
                                "isError": false
                            })
                        }
                        Some(JobStatusProto::Failed { reason, .. }) => mcp_error_result(&reason),
                        Some(JobStatusProto::Killed) => mcp_error_result("job cancelled"),
                        Some(JobStatusProto::Interrupted) => mcp_error_result("job interrupted"),
                        Some(JobStatusProto::Exited { code }) => {
                            mcp_error_result(&format!("job exited with code {code}"))
                        }
                        _ => mcp_error_result("job terminated unexpectedly"),
                    };
                    send_json(&out_tx, &jsonrpc_result(id, payload));
                }
                Err(err) => send_json(&out_tx, &jsonrpc_result(id, mcp_error_result(&err))),
            }
        }
        other => {
            if let Some(id) = id {
                send_json(
                    &out_tx,
                    &jsonrpc_error(id, -32601, format!("method not found: {other}")),
                );
            }
        }
    }
}

fn list_tools(runtime: &AxpRuntime, session_id: &SessionId) -> Result<Vec<Value>, String> {
    let index = runtime.index(session_id).map_err(|e| e.to_string())?;
    let mut details = std::collections::BTreeMap::new();
    let names: Vec<String> = index.entries.iter().map(|e| e.name.clone()).collect();
    for chunk in names.chunks(DESCRIBE_BATCH_SIZE) {
        let batch = runtime
            .describe_batch(session_id, chunk)
            .map_err(|e| e.to_string())?;
        details.extend(batch.capabilities);
    }
    let tools = index
        .entries
        .into_iter()
        .map(|entry| {
            let input_schema = details
                .get(&entry.name)
                .map(|d| d.schema.clone())
                .unwrap_or_else(|| json!({ "type": "object" }));
            json!({
                "name": entry.name,
                "description": entry.desc,
                "inputSchema": input_schema,
            })
        })
        .collect();
    Ok(tools)
}

fn request_id_key(id: &Value) -> String {
    serde_json::to_string(id).unwrap_or_else(|_| "null".to_string())
}

fn jsonrpc_result(id: Value, result: Value) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "result": result,
    })
}

fn jsonrpc_error(id: Value, code: i64, message: impl Into<String>) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": {
            "code": code,
            "message": message.into(),
        }
    })
}

fn mcp_error_result(message: &str) -> Value {
    json!({
        "content": [{ "type": "text", "text": message }],
        "isError": true
    })
}

fn send_json(tx: &mpsc::UnboundedSender<String>, value: &Value) {
    if let Ok(line) = serde_json::to_string(value) {
        let _ = tx.send(line);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct PipeReader(std::sync::mpsc::Receiver<Vec<u8>>, Vec<u8>, usize);

    impl Read for PipeReader {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            while self.2 >= self.1.len() {
                match self.0.recv() {
                    Ok(chunk) => {
                        self.1 = chunk;
                        self.2 = 0;
                    }
                    Err(_) => return Ok(0),
                }
            }
            let n = (self.1.len() - self.2).min(buf.len());
            buf[..n].copy_from_slice(&self.1[self.2..self.2 + n]);
            self.2 += n;
            Ok(n)
        }
    }

    struct PipeWriter(mpsc::UnboundedSender<Vec<u8>>);

    impl Write for PipeWriter {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0
                .send(buf.to_vec())
                .map_err(|_| std::io::Error::new(std::io::ErrorKind::BrokenPipe, "closed"))?;
            Ok(buf.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    async fn read_json_line(
        rx: &mut mpsc::UnboundedReceiver<Vec<u8>>,
        pending: &mut String,
    ) -> Value {
        loop {
            if let Some(pos) = pending.find('\n') {
                let line = pending[..pos].to_string();
                pending.drain(..=pos);
                let trimmed = line.trim();
                if !trimmed.is_empty() {
                    return serde_json::from_str(trimmed).expect("valid json-rpc line");
                }
            }
            let chunk = tokio::time::timeout(std::time::Duration::from_secs(5), rx.recv())
                .await
                .expect("expected json-rpc response")
                .expect("response channel closed");
            pending.push_str(&String::from_utf8_lossy(&chunk));
        }
    }

    fn send_line(tx: &std::sync::mpsc::Sender<Vec<u8>>, val: &Value) {
        let mut s = serde_json::to_string(val).expect("serialize");
        s.push('\n');
        tx.send(s.into_bytes()).expect("send line");
    }

    #[tokio::test]
    async fn stdio_initialize_list_mode_clamp_and_eof() {
        let (in_tx, in_rx) = std::sync::mpsc::channel();
        let (out_tx, mut out_rx) = mpsc::unbounded_channel();
        let config = DevServerConfig {
            allow_config_write: false,
            allow_live: false,
            ..DevServerConfig::default()
        };
        let server = tokio::spawn(serve_stdio_io(
            config,
            PipeReader(in_rx, Vec::new(), 0),
            PipeWriter(out_tx),
        ));
        let mut buf = String::new();

        send_line(
            &in_tx,
            &json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize" }),
        );
        let init = read_json_line(&mut out_rx, &mut buf).await;
        assert_eq!(init["id"], 1);
        assert_eq!(init["result"]["serverInfo"]["name"], "gliderun");

        send_line(
            &in_tx,
            &json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/list" }),
        );
        let list = read_json_line(&mut out_rx, &mut buf).await;
        let tools = list["result"]["tools"].as_array().expect("tools array");
        assert_eq!(tools.len(), 40 - CONFIG_WRITE_TOOLS.len());

        send_line(
            &in_tx,
            &json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "gliderun.act",
                    "arguments": {
                        "backend": "demo",
                        "mode": "live",
                        "actions": [{ "kind": "label", "text": "nope" }]
                    }
                }
            }),
        );
        let denied = read_json_line(&mut out_rx, &mut buf).await;
        assert_eq!(denied["result"]["isError"], true);

        drop(in_tx);
        server.await.expect("join").expect("clean eof");
    }

    #[tokio::test]
    async fn stdio_split_plane_confirm_and_stop_do_not_deadlock() {
        let (in_tx, in_rx) = std::sync::mpsc::channel();
        let (out_tx, mut out_rx) = mpsc::unbounded_channel();
        let config = DevServerConfig {
            allow_config_write: true,
            ..DevServerConfig::default()
        };
        let server = tokio::spawn(serve_stdio_io(
            config,
            PipeReader(in_rx, Vec::new(), 0),
            PipeWriter(out_tx),
        ));
        let mut buf = String::new();

        // Full catalog includes config write tools.
        send_line(
            &in_tx,
            &json!({ "jsonrpc": "2.0", "id": 10, "method": "tools/list" }),
        );
        let list = read_json_line(&mut out_rx, &mut buf).await;
        assert_eq!(list["result"]["tools"].as_array().expect("tools").len(), 40);

        // Start a blocked run awaiting confirmation.
        send_line(
            &in_tx,
            &json!({
                "jsonrpc": "2.0",
                "id": 20,
                "method": "tools/call",
                "params": {
                    "name": "gliderun.act",
                    "arguments": {
                        "backend": "demo",
                        "mode": "confirm",
                        "wait_for_confirm": true,
                        "wait": true,
                        "actions": [{ "kind": "hotkey", "keys": ["cmd", "q"] }]
                    }
                }
            }),
        );

        // Poll gliderun.status until pending_confirm appears (proves non-blocking control plane).
        let confirm_id = loop {
            send_line(
                &in_tx,
                &json!({
                    "jsonrpc": "2.0",
                    "id": 21,
                    "method": "tools/call",
                    "params": { "name": "gliderun.status", "arguments": {} }
                }),
            );
            let status = read_json_line(&mut out_rx, &mut buf).await;
            if status["id"] == 21
                && let Some(cid) =
                    status["result"]["structuredContent"]["pending_confirm"]["id"].as_str()
            {
                break cid.to_string();
            }
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        };

        // Resolve confirmation without deadlocking behind id=20.
        send_line(
            &in_tx,
            &json!({
                "jsonrpc": "2.0",
                "id": 22,
                "method": "tools/call",
                "params": {
                    "name": "gliderun.confirm",
                    "arguments": { "id": confirm_id, "decision": "approve" }
                }
            }),
        );

        let mut got_20 = false;
        let mut got_22 = false;
        while !(got_20 && got_22) {
            let msg = read_json_line(&mut out_rx, &mut buf).await;
            if msg["id"] == 20 {
                assert_eq!(msg["result"]["isError"], false);
                got_20 = true;
            } else if msg["id"] == 22 {
                assert_eq!(msg["result"]["isError"], false);
                got_22 = true;
            }
        }

        // Verify gliderun.stop returns cleanly even while idle/after preempting.
        send_line(
            &in_tx,
            &json!({
                "jsonrpc": "2.0",
                "id": 30,
                "method": "tools/call",
                "params": { "name": "gliderun.stop", "arguments": {} }
            }),
        );
        let stop = read_json_line(&mut out_rx, &mut buf).await;
        assert_eq!(stop["id"], 30);
        assert_eq!(stop["result"]["isError"], false);

        drop(in_tx);
        server.await.expect("join").expect("clean eof");
    }

    #[tokio::test]
    async fn stdio_fast_tool_completes_via_start_job_response() {
        let (in_tx, in_rx) = std::sync::mpsc::channel();
        let (out_tx, mut out_rx) = mpsc::unbounded_channel();
        let config = DevServerConfig::default();
        let server = tokio::spawn(serve_stdio_io(
            config,
            PipeReader(in_rx, Vec::new(), 0),
            PipeWriter(out_tx),
        ));
        let mut buf = String::new();

        send_line(
            &in_tx,
            &json!({
                "jsonrpc": "2.0",
                "id": 40,
                "method": "tools/call",
                "params": {
                    "name": "gliderun.annotate",
                    "arguments": {
                        "action": { "kind": "clear_annotations" }
                    }
                }
            }),
        );
        let resp = read_json_line(&mut out_rx, &mut buf).await;
        assert_eq!(resp["id"], 40);
        assert_eq!(resp["result"]["isError"], false);
        let content = &resp["result"]["structuredContent"];
        assert!(
            content["axp_session_id"]
                .as_str()
                .is_some_and(|s| !s.is_empty())
        );
        assert!(
            content["axp_job_id"]
                .as_str()
                .is_some_and(|s| !s.is_empty())
        );

        drop(in_tx);
        server.await.expect("join").expect("clean eof");
    }
}
