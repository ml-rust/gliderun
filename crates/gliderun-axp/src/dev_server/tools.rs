//! AXP/MCP tool catalog, annotations, request argument schemas, and scripted dev helpers.

use std::sync::atomic::{AtomicUsize, Ordering};

use axp_core::Error as AxpError;
use axp_cu::BoxFuture;
use axp_proto::CapabilityAnnotations;
use serde::Deserialize;

use gliderun_core::backend::BackendKind;
use gliderun_providers::provider::{PlanContext, Planner, ProviderStatus};
use gliderun_types::ExecutionMode;
use gliderun_types::action::Action;
use gliderun_types::domain::TargetInfo;
use gliderun_types::error::GlideResult;

use super::state::axp_invalid_params;

pub(crate) const TOOL_NAMES: [&str; 40] = [
    "gliderun.doctor",
    "gliderun.run",
    "gliderun.observe",
    "gliderun.act",
    "gliderun.annotate",
    "gliderun.stop",
    "gliderun.status",
    "gliderun.confirm",
    "gliderun.ask_user",
    "gliderun.trace",
    "gliderun.safety_eval",
    "gliderun.config",
    "gliderun.providers",
    "gliderun.voice_engines",
    "gliderun.voice_status",
    "gliderun.tts_voices",
    "gliderun.live_providers",
    "gliderun.monitors",
    "gliderun.version",
    "gliderun.provider_get",
    "gliderun.provider_save",
    "gliderun.provider_delete",
    "gliderun.provider_set_disabled",
    "gliderun.provider_test",
    "gliderun.provider_models",
    "gliderun.voice_provider_save",
    "gliderun.credential_set",
    "gliderun.run_audio",
    "gliderun.speak",
    "gliderun.live_start",
    "gliderun.live_audio",
    "gliderun.live_stop",
    "gliderun.session_info",
    "gliderun.session_reset",
    "gliderun.session_seed",
    "gliderun.run_state_seed",
    "gliderun.install_models",
    "gliderun.export_session_log",
    "gliderun.trust_policy_get",
    "gliderun.trust_policy_save",
];

pub(crate) const CONFIG_WRITE_TOOLS: [&str; 7] = [
    "gliderun.trust_policy_save",
    "gliderun.provider_save",
    "gliderun.provider_delete",
    "gliderun.provider_set_disabled",
    "gliderun.voice_provider_save",
    "gliderun.credential_set",
    "gliderun.install_models",
];

/// Return behavioral [`CapabilityAnnotations`] for a `gliderun.*` tool.
pub(crate) fn tool_annotations(name: &str) -> CapabilityAnnotations {
    if CONFIG_WRITE_TOOLS.contains(&name) {
        return CapabilityAnnotations::new()
            .with_read_only(false)
            .with_destructive(true)
            .with_idempotent(false);
    }
    match name {
        "gliderun.doctor"
        | "gliderun.observe"
        | "gliderun.status"
        | "gliderun.trace"
        | "gliderun.safety_eval"
        | "gliderun.config"
        | "gliderun.providers"
        | "gliderun.voice_engines"
        | "gliderun.voice_status"
        | "gliderun.tts_voices"
        | "gliderun.live_providers"
        | "gliderun.monitors"
        | "gliderun.version"
        | "gliderun.provider_get"
        | "gliderun.provider_test"
        | "gliderun.provider_models"
        | "gliderun.session_info"
        | "gliderun.trust_policy_get" => CapabilityAnnotations::new()
            .with_read_only(true)
            .with_destructive(false)
            .with_idempotent(true),
        "gliderun.session_reset" | "gliderun.export_session_log" => CapabilityAnnotations::new()
            .with_read_only(false)
            .with_destructive(true)
            .with_idempotent(false),
        "gliderun.stop" => CapabilityAnnotations::new()
            .with_read_only(false)
            .with_destructive(false)
            .with_idempotent(true),
        _ => CapabilityAnnotations::new()
            .with_read_only(false)
            .with_destructive(false)
            .with_idempotent(false),
    }
}

/// Resolve the effective maximum [`ExecutionMode`] given the configured cap
#[derive(Debug, Deserialize)]
pub(in crate::dev_server) struct DoctorArgs {
    #[serde(default)]
    pub(in crate::dev_server) async_probe: bool,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub(in crate::dev_server) struct ScriptedPlanConfig {
    #[serde(default)]
    pub(in crate::dev_server) delay_ms: u64,
    #[serde(default)]
    pub(in crate::dev_server) turns: Vec<Vec<Action>>,
    #[serde(default)]
    pub(in crate::dev_server) repeat_last: bool,
    #[serde(default)]
    pub(in crate::dev_server) semantic_judge_mode: Option<String>,
}

pub(in crate::dev_server) struct DevSemanticJudge {
    pub(in crate::dev_server) mode: String,
}

impl gliderun_policy::safety::SemanticSafetyJudge for DevSemanticJudge {
    fn judge<'a>(
        &'a self,
        _action: &'a Action,
        _ctx: &'a gliderun_policy::safety::SafetyContext<'a>,
    ) -> axp_cu::BoxFuture<'a, gliderun_types::domain::SemanticJudgeVerdict> {
        let mode = self.mode.clone();
        Box::pin(async move {
            if mode == "confirm_strict" {
                gliderun_types::domain::SemanticJudgeVerdict::ConfirmStrict {
                    reason: "dev semantic judge flagged action".into(),
                }
            } else {
                gliderun_types::domain::SemanticJudgeVerdict::Safe
            }
        })
    }
}

pub(in crate::dev_server) struct ScriptedDevPlanner {
    config: ScriptedPlanConfig,
    turn_idx: AtomicUsize,
}

impl ScriptedDevPlanner {
    pub(in crate::dev_server) fn new(config: ScriptedPlanConfig) -> Self {
        Self {
            config,
            turn_idx: AtomicUsize::new(0),
        }
    }
}

impl Planner for ScriptedDevPlanner {
    fn id(&self) -> &str {
        "dev-scripted"
    }

    fn default_model(&self) -> &str {
        "scripted"
    }

    fn status(&self) -> ProviderStatus {
        ProviderStatus {
            id: "dev-scripted".into(),
            aliases: Vec::new(),
            default_model: "scripted".into(),
            kind: "scripted".into(),
            available: true,
            source: "dev-server".into(),
            detail_hint: None,
        }
    }

    fn plan<'a>(
        &'a self,
        _model: &'a str,
        _ctx: &'a PlanContext,
    ) -> BoxFuture<'a, GlideResult<Vec<Action>>> {
        Box::pin(async move {
            if self.config.delay_ms > 0 {
                tokio::time::sleep(std::time::Duration::from_millis(self.config.delay_ms)).await;
            }
            let idx = self.turn_idx.fetch_add(1, Ordering::SeqCst);
            let actions = if let Some(turn) = self.config.turns.get(idx) {
                turn.clone()
            } else if self.config.repeat_last {
                self.config.turns.last().cloned().unwrap_or_else(|| {
                    vec![Action::Done {
                        summary: "scripted complete".into(),
                    }]
                })
            } else {
                vec![Action::Done {
                    summary: "scripted complete".into(),
                }]
            };
            Ok(actions)
        })
    }
}

#[derive(Debug, Deserialize)]
pub(in crate::dev_server) struct RunArgs {
    pub(in crate::dev_server) prompt: String,
    pub(in crate::dev_server) mode: Option<String>,
    pub(in crate::dev_server) provider: Option<String>,
    pub(in crate::dev_server) backend: Option<String>,
    pub(in crate::dev_server) monitor_id: Option<String>,
    pub(in crate::dev_server) window_id: Option<String>,
    #[serde(default)]
    pub(in crate::dev_server) allow_focus_fallback: bool,
    pub(in crate::dev_server) max_turns: Option<usize>,
    pub(in crate::dev_server) l2_thinking_override: Option<String>,
    pub(in crate::dev_server) fallback_provider: Option<String>,
    pub(in crate::dev_server) trust_policy: Option<gliderun_policy::safety::TrustPolicy>,
    pub(in crate::dev_server) ask_user_timeout_ms: Option<u64>,
    #[serde(default)]
    pub(in crate::dev_server) yes: bool,
    #[serde(default = "default_true")]
    pub(in crate::dev_server) wait: bool,
    #[serde(default = "default_true")]
    pub(in crate::dev_server) use_session: bool,
    #[serde(default)]
    pub(in crate::dev_server) scripted: Option<ScriptedPlanConfig>,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Deserialize)]
pub(in crate::dev_server) struct ConfirmArgs {
    pub(in crate::dev_server) id: String,
    pub(in crate::dev_server) decision: String,
}

#[derive(Debug, Deserialize)]
pub(in crate::dev_server) struct AskUserArgs {
    pub(in crate::dev_server) id: String,
    pub(in crate::dev_server) kind: String,
    pub(in crate::dev_server) text: Option<String>,
}

#[derive(Debug, Deserialize)]
pub(in crate::dev_server) struct TraceArgs {
    pub(in crate::dev_server) since_index: Option<usize>,
    pub(in crate::dev_server) limit: Option<usize>,
}

#[derive(Debug, Deserialize)]
pub(in crate::dev_server) struct SafetyEvalArgs {
    pub(in crate::dev_server) action: Action,
    pub(in crate::dev_server) prompt_context: Option<String>,
    pub(in crate::dev_server) target: Option<TargetInfo>,
    pub(in crate::dev_server) active_window_title: Option<String>,
    pub(in crate::dev_server) active_window_app: Option<String>,
    #[serde(default)]
    pub(in crate::dev_server) modal_detected: bool,
    #[serde(default)]
    pub(in crate::dev_server) trust_policy: Option<gliderun_policy::safety::TrustPolicy>,
}

#[derive(Debug, Deserialize)]
pub(in crate::dev_server) struct ConfigArgs {
    #[serde(default)]
    pub(in crate::dev_server) include_voice: bool,
}

pub(in crate::dev_server) fn parse_mode(raw: Option<&str>) -> Result<ExecutionMode, AxpError> {
    match raw.unwrap_or("dry_run") {
        "dry_run" => Ok(ExecutionMode::DryRun),
        "confirm" => Ok(ExecutionMode::Confirm),
        "guide" => Ok(ExecutionMode::Guide),
        "live" => Ok(ExecutionMode::Live),
        other => Err(axp_invalid_params(format!(
            "unsupported execution mode: {other}"
        ))),
    }
}

pub(in crate::dev_server) fn parse_backend(raw: Option<&str>) -> Result<BackendKind, AxpError> {
    match raw.unwrap_or("demo") {
        "demo" => Ok(BackendKind::Demo),
        "auto" => Ok(BackendKind::Auto),
        "linux" => Ok(BackendKind::Linux),
        "macos" => Ok(BackendKind::Macos),
        "windows" => Ok(BackendKind::Windows),
        other => Err(axp_invalid_params(format!("unsupported backend: {other}"))),
    }
}
