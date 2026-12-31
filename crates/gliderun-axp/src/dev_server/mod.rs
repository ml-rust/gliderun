//! Optional headless AXP / MCP dev server for Gliderun.

mod handlers;
mod http;
mod state;
mod tools;

#[cfg(test)]
mod tests;

use std::net::SocketAddr;
use std::sync::Arc;

use axp_core::InProcessProvider;
use gliderun_types::ExecutionMode;

pub use http::{build_dev_app_state, build_dev_app_state_with_state, serve_dev_server};
pub use state::DevServerState;
pub(crate) use state::DevServerStateProvider;
pub(crate) use tools::{CONFIG_WRITE_TOOLS, TOOL_NAMES};

/// Compute the effective maximum execution mode given an explicit `max_mode`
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
    /// Whether to publish a local discovery manifest via `axp_transport::LocalEndpointGuard`.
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
    let builder = InProcessProvider::builder("gliderun");
    let builder = handlers::register_all(builder, state, allow_config_write, effective_max);
    builder.build().map_err(|e| e.to_string())
}
