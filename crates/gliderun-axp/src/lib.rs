//! Headless AXP / MCP HTTP server and stdio JSON-RPC 2.0 adapter for Gliderun.

pub mod axp_stdio;
pub mod dev_server;
pub mod outbound;

pub use axp_stdio::{serve_stdio, serve_stdio_io};
pub use dev_server::{
    DevServerConfig, DevServerState, RunningDevServer, build_dev_app_state,
    build_dev_app_state_with_state, build_gliderun_provider, build_gliderun_provider_with_options,
    effective_max_mode, mode_allowed, serve_dev_server,
};
pub use outbound::{HttpAxpNativeClient, build_axp_native_registry};
