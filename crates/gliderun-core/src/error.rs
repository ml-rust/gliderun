//! Error types for Gliderun.

use thiserror::Error;

/// Unified error type returned by `gliderun-core`.
#[derive(Debug, Error)]
pub enum GlideError {
    /// Underlying `axp-cu` backend error.
    #[error("computer-use backend error: {0}")]
    Backend(#[from] axp_cu::CuError),

    /// Trajectory storage or encoding failed.
    #[error("trajectory error: {0}")]
    Trajectory(String),

    /// Invalid user input or configuration.
    #[error("invalid input: {0}")]
    InvalidInput(String),

    /// Provider configuration or network error.
    #[error("provider error: {0}")]
    Provider(String),

    /// Action was blocked by the safety gate.
    #[error("action blocked by safety gate: {0}")]
    Blocked(String),

    /// Action requires user confirmation before executing.
    #[error("confirmation required: {action_summary}: {reason}")]
    ConfirmationRequired {
        action_summary: String,
        risk: crate::safety::RiskLevel,
        reason: String,
    },

    /// Run was cancelled by the user (e.g. Esc or Stop button).
    #[error("run cancelled by user")]
    Cancelled,
}

/// Convenience result alias for `gliderun-core`.
pub type GlideResult<T> = Result<T, GlideError>;
