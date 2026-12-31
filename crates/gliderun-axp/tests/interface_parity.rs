//! Cross-interface parity integration tests verifying that headless `dev_server`
//! JSON-RPC, CLI (`RunConfig::from_runtime` + `GlideRunner`), and desktop live
//! (`TaskSupervisor::execute_live_action` + `LiveToolOutcome`) enforce identical
//! safety, confirmation, and outbound AXP Native behavior.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use axp_transport::serve_with_shutdown;
use gliderun_axp::{DevServerConfig, build_axp_native_registry, build_dev_app_state};
use gliderun_core::backend::{BackendKind, DesktopBackend};
use gliderun_core::live_orchestrator::LiveToolOutcome;
use gliderun_core::runner::{GlideRunner, RunConfig};
use gliderun_core::session::{ConversationSession, InputSource};
use gliderun_core::task_runtime::{LiveActionSpec, TaskSupervisor};
use gliderun_core::{
    Action, ActionOutcome, ActionSpeed, ExecutionMode, ExecutionScope, PlannerRegistry,
    ProviderSpec, RiskLevel, TrustPolicy, VoiceRegistry,
};
use gliderun_types::{AxpEndpointConfig, RuntimeConfig};
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio::sync::oneshot;

async fn spawn_axp_rpc_server() -> (String, Arc<AtomicUsize>, tokio::task::JoinHandle<()>) {
    let invoke_count = Arc::new(AtomicUsize::new(0));
    let count_clone = Arc::clone(&invoke_count);
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind loopback AXP mock server");
    let addr = listener.local_addr().expect("local_addr");
    let handle = tokio::spawn(async move {
        loop {
            let Ok((mut stream, _)) = listener.accept().await else {
                break;
            };
            let count = Arc::clone(&count_clone);
            tokio::spawn(async move {
                let mut buf = Vec::new();
                let mut chunk = [0u8; 4096];
                let header_end = loop {
                    let Ok(n) = stream.read(&mut chunk).await else {
                        return;
                    };
                    if n == 0 {
                        return;
                    }
                    buf.extend_from_slice(&chunk[..n]);
                    if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                        break pos + 4;
                    }
                };
                let headers = String::from_utf8_lossy(&buf[..header_end]).to_string();
                let content_len = headers
                    .lines()
                    .find_map(|line| {
                        let lower = line.to_ascii_lowercase();
                        lower
                            .strip_prefix("content-length:")
                            .and_then(|v| v.trim().parse::<usize>().ok())
                    })
                    .unwrap_or(0);
                while buf.len() < header_end + content_len {
                    let Ok(n) = stream.read(&mut chunk).await else {
                        return;
                    };
                    if n == 0 {
                        break;
                    }
                    buf.extend_from_slice(&chunk[..n]);
                }
                let body: Value =
                    serde_json::from_slice(&buf[header_end..header_end + content_len])
                        .unwrap_or_else(|_| json!({}));
                let id = body.get("id").cloned().unwrap_or(json!(1));
                let method = body.get("method").and_then(Value::as_str).unwrap_or("");
                let result = match method {
                    "axp.capabilities.list" => json!({
                        "capabilities": [{
                            "app_id": "notes",
                            "capability": "docs",
                            "operation": "get_note",
                            "description": "Read a note by ID",
                            "read_only": true,
                            "destructive": false,
                            "idempotent": true,
                            "input_schema": null
                        }]
                    }),
                    "axp.invoke" => {
                        count.fetch_add(1, Ordering::SeqCst);
                        json!({
                            "ok": true,
                            "output": { "id": "n-1", "title": "Parity Note" },
                            "state_changed": false,
                            "error": null
                        })
                    }
                    _ => json!(null),
                };
                let resp_body = json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "result": result,
                })
                .to_string();
                let resp = format!(
                    "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
                    resp_body.len(),
                    resp_body
                );
                let _ = stream.write_all(resp.as_bytes()).await;
            });
        }
    });
    (format!("http://{addr}/rpc"), invoke_count, handle)
}

async fn open_dev_session_http(
    client: &reqwest::Client,
    base_url: &str,
    token: &str,
) -> (String, String) {
    let val: Value = client
        .post(base_url)
        .bearer_auth(token)
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "session.open",
            "params": {
                "protocol_version": axp_proto::PROTOCOL_VERSION,
            },
        }))
        .send()
        .await
        .expect("HTTP session.open")
        .json()
        .await
        .expect("session.open JSON");
    assert!(
        val.get("error").is_none(),
        "session.open returned error: {val}"
    );
    let sid = val["result"]["session_id"]
        .as_str()
        .expect("session_id")
        .to_string();
    let cap = val["result"]["cap_token"]
        .as_str()
        .expect("cap_token")
        .to_string();
    (sid, cap)
}

async fn call_dev_tool_http(
    client: &reqwest::Client,
    base_url: &str,
    session_id: &str,
    cap_token: &str,
    name: &str,
    params: Value,
) -> Value {
    client
        .post(base_url)
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "job.start",
            "params": {
                "session_id": session_id,
                "cap_token": cap_token,
                "kind": "capability",
                "name": name,
                "params": params,
                "wait_ms": 5000,
            },
        }))
        .send()
        .await
        .expect("HTTP job.start")
        .json()
        .await
        .expect("job.start JSON")
}

#[tokio::test]
async fn cli_desktop_and_headless_enforce_identical_safety_and_axp_outcomes() {
    let (endpoint_url, invoke_count, server) = spawn_axp_rpc_server().await;
    let runtime_cfg = RuntimeConfig {
        axp_endpoints: vec![AxpEndpointConfig {
            app_id: "notes".into(),
            endpoint_url,
            bearer_token_env: None,
            timeout_ms: Some(2_000),
        }],
        ..RuntimeConfig::default()
    };
    let trust_policy = TrustPolicy::default();
    let axp_registry = build_axp_native_registry(&runtime_cfg);
    // Warm capability cache so read-only resource classification is fresh.
    let caps = axp_registry
        .refresh_app("notes")
        .await
        .expect("refresh notes");
    assert_eq!(caps.len(), 1);

    let (dev_app_state, _dev_state, dev_token) = build_dev_app_state(&DevServerConfig {
        bind: "127.0.0.1:0".parse().expect("loopback bind"),
        publish_discovery: false,
        ..DevServerConfig::default()
    })
    .await
    .expect("build_dev_app_state");
    let dev_listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind dev_server loopback");
    let dev_addr = dev_listener.local_addr().expect("dev_addr");
    let (dev_shutdown_tx, dev_shutdown_rx) = oneshot::channel::<()>();
    let dev_server_task = tokio::spawn(async move {
        let _ = serve_with_shutdown(dev_listener, dev_app_state, async {
            let _ = dev_shutdown_rx.await;
        })
        .await;
    });
    let dev_http = reqwest::Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(5))
        .build()
        .expect("reqwest no_proxy client");
    let dev_base_url = format!("http://{dev_addr}");
    let (session_id, cap_token) = open_dev_session_http(&dev_http, &dev_base_url, &dev_token).await;

    let run_cfg = RunConfig::from_runtime(
        &runtime_cfg,
        ExecutionScope::FullDesktop,
        None,
        trust_policy.clone(),
        InputSource::Typed,
    );
    let cli_runner = GlideRunner::from_shared_backend(
        Arc::new(DesktopBackend::Demo),
        Arc::new(PlannerRegistry::new()),
        Arc::new(VoiceRegistry::new()),
        ProviderSpec::demo(),
        ExecutionMode::Confirm,
    )
    .with_config(run_cfg)
    .with_axp_native(Arc::clone(&axp_registry));

    let desktop_session = Arc::new(std::sync::Mutex::new(ConversationSession::new_in_memory()));
    let desktop_sup = TaskSupervisor::new(desktop_session, Some(Arc::new(DesktopBackend::Demo)))
        .with_axp_native(Arc::clone(&axp_registry));

    let make_live_spec = |action: Action| LiveActionSpec {
        action,
        mode: ExecutionMode::Live,
        trust_policy: trust_policy.clone(),
        prompt_context: "parity test".into(),
        scope: ExecutionScope::FullDesktop,
        expected_frame_seq: None,
        expected_window_id: None,
        require_no_modal: false,
        modal_detected: false,
        active_window: None,
        raw_a11y: None,
        compact_a11y: None,
        ocr_candidates: Vec::new(),
        display: None,
        target: None,
        semantic_judge: None,
        screen_hub: None,
        trace_bus: None,
        action_speed: ActionSpeed::Fast,
        recent_typed_in_shell: None,
        user_clarifications: Vec::new(),
        monitor_id: None,
        preferred_target_window: None,
        wait_for_confirm: false,
        skip_settle: true,
        cancel_signal: None,
        dispatch_timeout: None,
        lease_timeout: Some(Duration::from_millis(500)),
        backend_kind: BackendKind::Demo,
    };

    // 1. Destructive OpenTarget (`javascript:alert(1)`) -> blocked across all 3 interfaces.
    let js_action = Action::OpenTarget {
        target: "javascript:alert(1)".into(),
    };
    let dev_js = call_dev_tool_http(
        &dev_http,
        &dev_base_url,
        &session_id,
        &cap_token,
        "gliderun.safety_eval",
        json!({ "action": js_action, "prompt_context": "parity test" }),
    )
    .await;
    assert!(
        dev_js.to_string().to_lowercase().contains("blocked"),
        "dev_server safety_eval must block javascript: URI, got {dev_js}"
    );
    let cli_js = cli_runner
        .run_actions(vec![js_action.clone()], None, |_| {})
        .await;
    assert!(
        cli_js.is_err()
            || cli_js
                .as_ref()
                .is_ok_and(|o| o.steps.iter().all(|s| !s.executed)),
        "CLI runner must block javascript: URI, got {cli_js:?}"
    );
    let desktop_js = LiveToolOutcome::from_action_result(
        &js_action,
        desktop_sup
            .execute_live_action(make_live_spec(js_action.clone()))
            .await,
    );
    assert!(!desktop_js.executed);
    assert_eq!(desktop_js.outcome_tag, "rejected");

    // 2. RiskLevel::Confirm mutating AXP op with no confirm handler -> rejected / not executed across all 3.
    let confirm_action = Action::AxpInvoke {
        app_id: "notes".into(),
        capability: "docs".into(),
        operation: "update_note".into(),
        params: json!({ "id": "n-1" }),
    };
    let dev_confirm = call_dev_tool_http(
        &dev_http,
        &dev_base_url,
        &session_id,
        &cap_token,
        "gliderun.safety_eval",
        json!({ "action": confirm_action, "prompt_context": "parity test" }),
    )
    .await;
    assert!(
        dev_confirm.to_string().to_lowercase().contains("confirm"),
        "dev_server safety_eval must classify mutating AxpInvoke as confirm, got {dev_confirm}"
    );
    let dev_act_confirm = call_dev_tool_http(
        &dev_http,
        &dev_base_url,
        &session_id,
        &cap_token,
        "gliderun.act",
        json!({
            "backend": "demo",
            "mode": "confirm",
            "wait_for_confirm": false,
            "actions": [confirm_action],
        }),
    )
    .await;
    assert!(
        dev_act_confirm.get("error").is_some()
            || dev_act_confirm
                .to_string()
                .to_lowercase()
                .contains("confirm")
            || dev_act_confirm
                .to_string()
                .to_lowercase()
                .contains("failed"),
        "dev_server act must not execute Confirm without approval, got {dev_act_confirm}"
    );
    let cli_confirm = cli_runner
        .run_actions(vec![confirm_action.clone()], None, |_| {})
        .await;
    assert!(
        cli_confirm.is_err()
            || cli_confirm
                .as_ref()
                .is_ok_and(|o| o.steps.iter().all(|s| !s.executed)),
        "CLI runner must not execute Confirm without handler, got {cli_confirm:?}"
    );
    let desktop_confirm_res = desktop_sup
        .execute_live_action(make_live_spec(confirm_action.clone()))
        .await
        .expect("desktop execute_live_action");
    assert!(
        matches!(
            desktop_confirm_res.outcome,
            ActionOutcome::Rejected {
                risk: RiskLevel::Confirm,
                ..
            }
        ),
        "desktop live must reject Confirm without handler, got {:?}",
        desktop_confirm_res.outcome
    );
    assert_eq!(invoke_count.load(Ordering::SeqCst), 0);

    // 3. Safe read-only Action::AxpInvoke against real loopback HTTP JSON-RPC AXP mock server.
    let read_action = Action::AxpInvoke {
        app_id: "notes".into(),
        capability: "docs".into(),
        operation: "get_note".into(),
        params: json!({ "id": "n-1" }),
    };
    let dev_read_safety = call_dev_tool_http(
        &dev_http,
        &dev_base_url,
        &session_id,
        &cap_token,
        "gliderun.safety_eval",
        json!({ "action": read_action, "prompt_context": "parity test" }),
    )
    .await;
    assert!(
        dev_read_safety.to_string().to_lowercase().contains("safe"),
        "dev_server safety_eval must classify read-only AxpInvoke as safe, got {dev_read_safety}"
    );
    let cli_read = cli_runner
        .run_actions(vec![read_action.clone()], None, |_| {})
        .await
        .expect("CLI read-only AxpInvoke");
    assert_eq!(cli_read.steps.len(), 1);
    assert!(cli_read.steps[0].executed);
    assert!(cli_read.steps[0].output.contains("Parity Note"));

    let desktop_read = LiveToolOutcome::from_action_result(
        &read_action,
        desktop_sup
            .execute_live_action(make_live_spec(read_action.clone()))
            .await,
    );
    assert!(desktop_read.executed);
    assert_eq!(desktop_read.outcome_tag, "succeeded");
    assert!(desktop_read.output.contains("Parity Note"));
    assert_eq!(invoke_count.load(Ordering::SeqCst), 2);

    let _ = dev_shutdown_tx.send(());
    let _ = dev_server_task.await;
    server.abort();
}
