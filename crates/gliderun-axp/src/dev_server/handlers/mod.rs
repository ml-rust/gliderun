//! Domain-grouped AXP tool handler registration for `dev_server`.

mod desktop;
mod diagnostics;
mod providers;
mod voice;

use std::sync::Arc;

use axp_core::InProcessProviderBuilder;
use gliderun_types::ExecutionMode;

use super::state::DevServerState;

pub(super) fn register_all(
    builder: InProcessProviderBuilder,
    state: Arc<DevServerState>,
    allow_config_write: bool,
    effective_max: ExecutionMode,
) -> InProcessProviderBuilder {
    let builder = diagnostics::register(builder, Arc::clone(&state), allow_config_write);
    let builder = desktop::register(builder, Arc::clone(&state), effective_max);
    let builder = providers::register(builder, Arc::clone(&state), allow_config_write);
    voice::register(builder, state, effective_max)
}
