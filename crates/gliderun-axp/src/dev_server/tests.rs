//! Unit and integration tests for `dev_server`.

use std::net::SocketAddr;
use std::sync::Arc;

use axp_transport::{AppState, JsonRpcRequest, dispatch, serve_with_shutdown};
use serde_json::{Value, json};
use tokio::sync::oneshot;

use gliderun_types::ExecutionMode;

use super::state::{DevServerState, STATE_URI_STATUS};
use super::tools::{TOOL_NAMES, tool_annotations};
use super::{
    DevServerConfig, build_dev_app_state, build_gliderun_provider, effective_max_mode, mode_allowed,
};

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
        .map(|i| json!({ "kind": "annotate", "shape": "circle", "x": i, "y": i, "label": "ok" }))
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
        .map(|i| json!({ "kind": "annotate", "shape": "circle", "x": i, "y": i, "label": "no" }))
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
