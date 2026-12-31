//! Cross-interface parity integration tests verifying that headless HTTP `dev_server`
//! JSON-RPC (`gliderun.safety_eval`, `gliderun.act`), CLI (`RunConfig::from_runtime` +
//! `GlideRunner`), and desktop live (`TaskSupervisor::execute_live_action` +
//! `LiveToolOutcome`) enforce identical safety, confirmation, mutation-state, and
//! outbound AXP Native cancellation behavior.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axp_transport::serve_with_shutdown;
use gliderun_axp::{
    DevServerConfig, DevServerState, build_axp_native_registry, build_dev_app_state_with_state,
};
use gliderun_core::backend::{BackendKind, DesktopBackend};
use gliderun_core::live_orchestrator::LiveToolOutcome;
use gliderun_core::runner::{
    CancelSignal, ConfirmDecision, ConfirmHandler, ConfirmRequest, GlideRunner, RunConfig,
};
use gliderun_core::session::{ConversationSession, InputSource};
use gliderun_core::task_runtime::{LiveActionSpec, TaskSupervisor};
use gliderun_core::{
    Action, ActionOutcome, ActionSpeed, ExecutionMode, ExecutionScope, GlideResult,
    PlannerRegistry, ProviderSpec, RiskLevel, TrustPolicy, VoiceRegistry,
};
use gliderun_types::{AxpEndpointConfig, RuntimeConfig};
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio::sync::{Notify, oneshot};

struct MockAxpState {
    items: Mutex<Vec<String>>,
    read_count: AtomicUsize,
    committed_mutations: AtomicUsize,
    hold_next_mutation: AtomicBool,
    mutation_committed_notify: Notify,
    release_held_mutation: Notify,
}

impl MockAxpState {
    fn new() -> Self {
        Self {
            items: Mutex::new(Vec::new()),
            read_count: AtomicUsize::new(0),
            committed_mutations: AtomicUsize::new(0),
            hold_next_mutation: AtomicBool::new(false),
            mutation_committed_notify: Notify::new(),
            release_held_mutation: Notify::new(),
        }
    }

    fn reset_items(&self) {
        self.items.lock().expect("items lock").clear();
    }

    fn snapshot_items(&self) -> Vec<String> {
        self.items.lock().expect("items lock").clone()
    }
}

async fn spawn_axp_rpc_server(state: Arc<MockAxpState>) -> (String, tokio::task::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind loopback AXP mock server");
    let addr = listener.local_addr().expect("local_addr");
    let handle = tokio::spawn(async move {
        loop {
            let Ok((mut stream, _)) = listener.accept().await else {
                break;
            };
            let state = Arc::clone(&state);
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
                        "capabilities": [
                            {
                                "app_id": "notes",
                                "capability": "docs",
                                "operation": "get_items",
                                "description": "Read items list",
                                "read_only": true,
                                "destructive": false,
                                "idempotent": true,
                                "input_schema": null
                            },
                            {
                                "app_id": "notes",
                                "capability": "docs",
                                "operation": "append_item",
                                "description": "Append an item",
                                "read_only": false,
                                "destructive": false,
                                "idempotent": false,
                                "input_schema": null
                            }
                        ]
                    }),
                    "axp.invoke" => {
                        let op = body["params"]["operation"].as_str().unwrap_or("");
                        match op {
                            "get_items" => {
                                state.read_count.fetch_add(1, Ordering::SeqCst);
                                let items = state.snapshot_items();
                                json!({
                                    "ok": true,
                                    "output": { "items": items },
                                    "state_changed": false,
                                    "error": null
                                })
                            }
                            "append_item" => {
                                let item = body["params"]["params"]["item"]
                                    .as_str()
                                    .unwrap_or("default")
                                    .to_string();
                                state.items.lock().expect("items lock").push(item.clone());
                                state.committed_mutations.fetch_add(1, Ordering::SeqCst);
                                state.mutation_committed_notify.notify_waiters();
                                if state.hold_next_mutation.swap(false, Ordering::SeqCst) {
                                    state.release_held_mutation.notified().await;
                                }
                                let items = state.snapshot_items();
                                json!({
                                    "ok": true,
                                    "output": { "items": items },
                                    "state_changed": true,
                                    "error": null
                                })
                            }
                            _ => json!({
                                "ok": false,
                                "output": null,
                                "state_changed": false,
                                "error": format!("unknown op: {op}")
                            }),
                        }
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
    (format!("http://{addr}/rpc"), handle)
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

struct AutoApproveConfirm;

impl ConfirmHandler for AutoApproveConfirm {
    fn confirm<'a>(
        &'a self,
        _req: &'a ConfirmRequest,
    ) -> axp_cu::BoxFuture<'a, GlideResult<ConfirmDecision>> {
        Box::pin(async move { Ok(ConfirmDecision::Approve) })
    }
}

fn make_live_spec(
    action: Action,
    mode: ExecutionMode,
    trust_policy: TrustPolicy,
    cancel_signal: Option<CancelSignal>,
) -> LiveActionSpec {
    LiveActionSpec {
        action,
        mode,
        trust_policy,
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
        cancel_signal,
        dispatch_timeout: None,
        lease_timeout: Some(Duration::from_millis(500)),
        backend_kind: BackendKind::Demo,
    }
}

#[tokio::test]
async fn cli_desktop_and_headless_enforce_identical_safety_and_axp_outcomes() {
    let mock_state = Arc::new(MockAxpState::new());
    let (endpoint_url, server) = spawn_axp_rpc_server(Arc::clone(&mock_state)).await;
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
    let caps = axp_registry
        .refresh_app("notes")
        .await
        .expect("refresh notes");
    assert_eq!(caps.len(), 2);

    let dev_state = Arc::new(DevServerState::with_axp_native(Arc::clone(&axp_registry)));
    let (dev_app_state, _dev_state, dev_token) = build_dev_app_state_with_state(
        &DevServerConfig {
            bind: "127.0.0.1:0".parse().expect("loopback bind"),
            publish_discovery: false,
            allow_live: false,
            max_mode: ExecutionMode::Confirm,
            ..DevServerConfig::default()
        },
        dev_state,
    )
    .await
    .expect("build_dev_app_state_with_state");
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

    let desktop_session = Arc::new(Mutex::new(ConversationSession::new_in_memory()));
    let desktop_sup = TaskSupervisor::new(desktop_session, Some(Arc::new(DesktopBackend::Demo)))
        .with_axp_native(Arc::clone(&axp_registry));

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
            .execute_live_action(make_live_spec(
                js_action.clone(),
                ExecutionMode::Confirm,
                trust_policy.clone(),
                None,
            ))
            .await,
    );
    assert!(!desktop_js.executed);
    assert_eq!(desktop_js.outcome_tag, "rejected");

    // 2. Mutating AXP op with no confirm handler -> rejected / not executed across all 3.
    let confirm_action = Action::AxpInvoke {
        app_id: "notes".into(),
        capability: "docs".into(),
        operation: "append_item".into(),
        params: json!({ "item": "nope" }),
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
        .execute_live_action(make_live_spec(
            confirm_action,
            ExecutionMode::Confirm,
            trust_policy.clone(),
            None,
        ))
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
    assert_eq!(mock_state.committed_mutations.load(Ordering::SeqCst), 0);

    // 3. Verified read-only `get_items` executed across ALL 3 interfaces via real execution paths.
    let read_action = Action::AxpInvoke {
        app_id: "notes".into(),
        capability: "docs".into(),
        operation: "get_items".into(),
        params: json!({}),
    };
    let dev_read_act = call_dev_tool_http(
        &dev_http,
        &dev_base_url,
        &session_id,
        &cap_token,
        "gliderun.act",
        json!({
            "backend": "demo",
            "mode": "confirm",
            "wait_for_confirm": false,
            "actions": [read_action],
        }),
    )
    .await;
    assert!(
        dev_read_act.get("error").is_none(),
        "dev_server act read-only AxpInvoke failed: {dev_read_act}"
    );
    let cli_read = cli_runner
        .run_actions(vec![read_action.clone()], None, |_| {})
        .await
        .expect("CLI read-only AxpInvoke");
    assert_eq!(cli_read.steps.len(), 1);
    assert!(cli_read.steps[0].executed);

    let desktop_read = LiveToolOutcome::from_action_result(
        &read_action,
        desktop_sup
            .execute_live_action(make_live_spec(
                read_action.clone(),
                ExecutionMode::Confirm,
                trust_policy,
                None,
            ))
            .await,
    );
    assert!(desktop_read.executed);
    assert_eq!(desktop_read.outcome_tag, "succeeded");
    assert_eq!(mock_state.read_count.load(Ordering::SeqCst), 3);

    let _ = dev_shutdown_tx.send(());
    let _ = dev_server_task.await;
    server.abort();
}

#[tokio::test]
async fn t25_identical_mutation_across_cli_desktop_and_headless_produces_identical_app_state() {
    let mock_state = Arc::new(MockAxpState::new());
    let (endpoint_url, server) = spawn_axp_rpc_server(Arc::clone(&mock_state)).await;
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
    let _ = axp_registry.refresh_app("notes").await.expect("warm notes");

    let mutation = Action::AxpInvoke {
        app_id: "notes".into(),
        capability: "docs".into(),
        operation: "append_item".into(),
        params: json!({ "item": "shared-entry" }),
    };

    // 1. CLI runner with approving ConfirmHandler
    mock_state.reset_items();
    let cli_runner = GlideRunner::from_shared_backend(
        Arc::new(DesktopBackend::Demo),
        Arc::new(PlannerRegistry::new()),
        Arc::new(VoiceRegistry::new()),
        ProviderSpec::demo(),
        ExecutionMode::Confirm,
    )
    .with_config(RunConfig::from_runtime(
        &runtime_cfg,
        ExecutionScope::FullDesktop,
        None,
        trust_policy.clone(),
        InputSource::Typed,
    ))
    .with_axp_native(Arc::clone(&axp_registry))
    .with_confirm_handler(Arc::new(AutoApproveConfirm));
    let cli_out = cli_runner
        .run_actions(vec![mutation.clone()], None, |_| {})
        .await
        .expect("CLI mutation succeeds");
    assert!(cli_out.steps[0].executed);
    let cli_items = mock_state.snapshot_items();

    // 2. Desktop live supervisor with confirm approval via supervisor event stream
    mock_state.reset_items();
    let desktop_session = Arc::new(Mutex::new(ConversationSession::new_in_memory()));
    let desktop_sup = Arc::new(
        TaskSupervisor::new(desktop_session, Some(Arc::new(DesktopBackend::Demo)))
            .with_axp_native(Arc::clone(&axp_registry)),
    );
    let mut rx = desktop_sup.subscribe();
    let sup_approver = Arc::clone(&desktop_sup);
    let approver = tokio::spawn(async move {
        while let Ok(ev) = rx.recv().await {
            if let gliderun_core::task_runtime::WorkerEvent::ConfirmRequested { req, .. } = ev {
                let _ = sup_approver.respond_confirm(&req.id, ConfirmDecision::Approve);
                break;
            }
        }
    });
    let mut live_spec =
        make_live_spec(mutation.clone(), ExecutionMode::Confirm, trust_policy, None);
    live_spec.wait_for_confirm = true;
    let desktop_out = LiveToolOutcome::from_action_result(
        &mutation,
        desktop_sup.execute_live_action(live_spec).await,
    );
    let _ = approver.await;
    assert!(
        desktop_out.executed,
        "desktop mutation failed: {desktop_out:?}"
    );
    let desktop_items = mock_state.snapshot_items();

    // 3. Headless HTTP dev_server with allow_live: true executing in Live mode
    mock_state.reset_items();
    let dev_state = Arc::new(DevServerState::with_axp_native(Arc::clone(&axp_registry)));
    let (dev_app_state, _ds, dev_token) = build_dev_app_state_with_state(
        &DevServerConfig {
            bind: "127.0.0.1:0".parse().expect("loopback bind"),
            publish_discovery: false,
            allow_live: true,
            max_mode: ExecutionMode::Live,
            ..DevServerConfig::default()
        },
        dev_state,
    )
    .await
    .expect("build dev state");
    let dev_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let dev_addr = dev_listener.local_addr().expect("addr");
    let (tx, rx_stop) = oneshot::channel::<()>();
    let dev_task = tokio::spawn(async move {
        let _ = serve_with_shutdown(dev_listener, dev_app_state, async {
            let _ = rx_stop.await;
        })
        .await;
    });
    let dev_http = reqwest::Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(5))
        .build()
        .expect("http client");
    let dev_url = format!("http://{dev_addr}");
    let (sid, cap) = open_dev_session_http(&dev_http, &dev_url, &dev_token).await;
    let dev_res = call_dev_tool_http(
        &dev_http,
        &dev_url,
        &sid,
        &cap,
        "gliderun.act",
        json!({
            "backend": "demo",
            "mode": "live",
            "wait_for_confirm": false,
            "actions": [mutation],
        }),
    )
    .await;
    assert!(
        dev_res.get("error").is_none(),
        "dev_server mutation failed: {dev_res}"
    );
    let dev_items = mock_state.snapshot_items();

    assert_eq!(cli_items, vec!["shared-entry".to_string()]);
    assert_eq!(desktop_items, cli_items);
    assert_eq!(dev_items, cli_items);

    let _ = tx.send(());
    let _ = dev_task.await;
    server.abort();
}

#[tokio::test]
async fn t26_cancellation_during_real_outbound_http_mutation_preserves_uncertain_effect() {
    let mock_state = Arc::new(MockAxpState::new());
    mock_state.hold_next_mutation.store(true, Ordering::SeqCst);
    let (endpoint_url, server) = spawn_axp_rpc_server(Arc::clone(&mock_state)).await;
    let runtime_cfg = RuntimeConfig {
        axp_endpoints: vec![AxpEndpointConfig {
            app_id: "notes".into(),
            endpoint_url,
            bearer_token_env: None,
            timeout_ms: Some(5_000),
        }],
        ..RuntimeConfig::default()
    };
    let axp_registry = build_axp_native_registry(&runtime_cfg);
    let _ = axp_registry.refresh_app("notes").await.expect("warm notes");

    let cancel = CancelSignal::new();
    let cancel_trigger = cancel.clone();
    let runner = GlideRunner::from_shared_backend(
        Arc::new(DesktopBackend::Demo),
        Arc::new(PlannerRegistry::new()),
        Arc::new(VoiceRegistry::new()),
        ProviderSpec::demo(),
        ExecutionMode::Confirm,
    )
    .with_axp_native(axp_registry)
    .with_confirm_handler(Arc::new(AutoApproveConfirm))
    .with_cancel_signal(cancel);

    let state_wait = Arc::clone(&mock_state);
    let canceller = tokio::spawn(async move {
        state_wait.mutation_committed_notify.notified().await;
        cancel_trigger.cancel();
    });

    let out = runner
        .run_actions(
            vec![Action::AxpInvoke {
                app_id: "notes".into(),
                capability: "docs".into(),
                operation: "append_item".into(),
                params: json!({ "item": "in-flight" }),
            }],
            None,
            |_| {},
        )
        .await
        .expect("run_actions must preserve UnknownEffect instead of losing outcome");
    let _ = canceller.await;

    assert_eq!(mock_state.committed_mutations.load(Ordering::SeqCst), 1);
    assert_eq!(out.steps.len(), 1);
    assert!(
        matches!(
            out.steps[0].outcome,
            Some(ActionOutcome::UnknownEffect {
                requires_reconcile: true,
                ..
            })
        ),
        "expected UnknownEffect(requires_reconcile: true), got {:?}",
        out.steps[0].outcome
    );

    mock_state.release_held_mutation.notify_waiters();
    server.abort();
}
