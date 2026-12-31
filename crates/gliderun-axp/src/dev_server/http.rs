//! HTTP/AXP transport state builder and server entrypoint.

use std::sync::Arc;

use axp_core::{AxpRuntime, CapToken};
use axp_proto::EnforcementTier;
use axp_transport::{AppState, BasePath, LocalEndpointGuard, ServerPolicy, serve_with_shutdown};
use gliderun_types::error::{GlideError, GlideResult};
use serde_json::json;

use super::state::{DevServerState, DevServerStateProvider};
use super::tools::TOOL_NAMES;
use super::{DevServerConfig, build_gliderun_provider_with_max_mode};

/// Build [`AppState`], shared [`DevServerState`], and resolved bootstrap token.
pub async fn build_dev_app_state(
    config: &DevServerConfig,
) -> GlideResult<(AppState, Arc<DevServerState>, String)> {
    build_dev_app_state_with_state(config, Arc::new(DevServerState::new())).await
}

/// Build [`AppState`] using an explicit [`DevServerState`] (e.g. with a pre-wired AXP registry).
pub async fn build_dev_app_state_with_state(
    config: &DevServerConfig,
    state: Arc<DevServerState>,
) -> GlideResult<(AppState, Arc<DevServerState>, String)> {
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
