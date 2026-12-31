//! Diagnostics, safety evaluation, session, run-state, and trace export tool handlers.

use std::sync::Arc;

use axp_core::{InProcessFuture, InProcessProviderBuilder, InvocationContext};
use serde::Deserialize;
use serde_json::{Value, json};

use gliderun_core::doctor::{run_doctor, run_doctor_async_with_registry};
use gliderun_core::state::{DeadEnd, RunState};
use gliderun_policy::safety::{SafetyContext, evaluate_action_with_context};
use gliderun_providers::config::{ProvidersConfig, default_config_path, load_providers_config};
use gliderun_providers::provider::PlannerRegistry;
use gliderun_providers::voice::VoiceRegistry;
use gliderun_types::ExecutionMode;

use super::super::state::{
    DevServerState, axp_exec_err, axp_invalid_params, json_out, resolve_safe_export_path,
};
use super::super::tools::{ConfigArgs, DoctorArgs, SafetyEvalArgs, TraceArgs, tool_annotations};

pub(super) fn register(
    builder: InProcessProviderBuilder,
    state: Arc<DevServerState>,
    allow_config_write: bool,
) -> InProcessProviderBuilder {
    let doctor_state = Arc::clone(&state);
    let trace_state = Arc::clone(&state);
    let safety_state = Arc::clone(&state);
    let export_log_state = Arc::clone(&state);

    builder
        .capability_with_meta(
            "gliderun.doctor",
            "Run environment, backend, and provider health diagnostics",
            "doctor(async_probe?: bool) -> DoctorReport",
            json!({
                "type": "object",
                "properties": {
                    "async_probe": { "type": "boolean" }
                },
                "additionalProperties": false
            }),
            None,
            Some(tool_annotations("gliderun.doctor")),
            move |args: &Value, _ctx: InvocationContext| -> InProcessFuture<'_> {
                let _state = Arc::clone(&doctor_state);
                Box::pin(async move {
                    let parsed: DoctorArgs = serde_json::from_value(args.clone())
                        .map_err(|e| axp_invalid_params(format!("invalid doctor args: {e}")))?;
                    let report = if parsed.async_probe {
                        let cfg = load_providers_config(None).ok().flatten();
                        let reg = PlannerRegistry::load_default()
                            .unwrap_or_else(|_| PlannerRegistry::with_defaults());
                        let voice = VoiceRegistry::with_defaults_and_config(cfg.as_ref());
                        run_doctor_async_with_registry(&reg, &voice).await
                    } else {
                        run_doctor()
                    };
                    json_out(&report)
                })
            },
        )
        .capability_with_meta(
            "gliderun.trace",
            "Read buffered execution trace events from the ring buffer",
            "trace(since_index?: integer, limit?: integer) -> { events: TraceEvent[], next_index: integer }",
            json!({
                "type": "object",
                "properties": {
                    "since_index": { "type": "integer", "minimum": 0 },
                    "limit": { "type": "integer", "minimum": 1 }
                },
                "additionalProperties": false
            }),
            None,
            Some(tool_annotations("gliderun.trace")),
            move |args: &Value, _ctx: InvocationContext| -> InProcessFuture<'_> {
                let state = Arc::clone(&trace_state);
                Box::pin(async move {
                    let parsed: TraceArgs = serde_json::from_value(args.clone())
                        .map_err(|e| axp_invalid_params(format!("invalid trace args: {e}")))?;
                    json_out(&state.read_trace(parsed.since_index, parsed.limit))
                })
            },
        )
        .capability_with_meta(
            "gliderun.safety_eval",
            "Evaluate an action against the default-safe policy gate",
            "safety_eval(action: Action, prompt_context?: string, target?: TargetInfo, active_window_title?: string, active_window_app?: string, modal_detected?: bool) -> SafetyDecision",
            json!({
                "type": "object",
                "properties": {
                    "action": { "type": "object" },
                    "prompt_context": { "type": "string" },
                    "target": { "type": "object" },
                    "active_window_title": { "type": "string" },
                    "active_window_app": { "type": "string" },
                    "modal_detected": { "type": "boolean" },
                    "trust_policy": { "type": "object" }
                },
                "required": ["action"],
                "additionalProperties": false
            }),
            None,
            Some(tool_annotations("gliderun.safety_eval")),
            move |args: &Value, _ctx: InvocationContext| -> InProcessFuture<'_> {
                let state = Arc::clone(&safety_state);
                Box::pin(async move {
                    let parsed: SafetyEvalArgs = serde_json::from_value(args.clone())
                        .map_err(|e| axp_invalid_params(format!("invalid safety_eval args: {e}")))?;
                    let axp_effect_class = match &parsed.action {
                        gliderun_types::Action::AxpInvoke {
                            app_id,
                            capability,
                            operation,
                            ..
                        } => Some(
                            state
                                .supervisor
                                .axp_native()
                                .map(|r| r.effect_class_for_axp(app_id, capability, operation))
                                .unwrap_or(gliderun_types::EffectClass::Unknown),
                        ),
                        _ => None,
                    };
                    let ctx = SafetyContext {
                        prompt_context: parsed.prompt_context.as_deref().unwrap_or(""),
                        target: parsed.target.as_ref(),
                        active_window_title: parsed.active_window_title.as_deref(),
                        active_window_app: parsed.active_window_app.as_deref(),
                        modal_detected: parsed.modal_detected,
                        recent_copy_window: None,
                        recent_typed_in_shell: None,
                        user_clarifications: &[],
                        trust_policy: parsed
                            .trust_policy
                            .unwrap_or_else(gliderun_policy::safety::TrustPolicy::load_default),
                        execution_mode: ExecutionMode::Confirm,
                        axp_effect_class,
                    };
                    let decision = evaluate_action_with_context(&parsed.action, &ctx);
                    json_out(&decision)
                })
            },
        )
        .capability_with_meta(
            "gliderun.trust_policy_get",
            "Return the active Rust-owned TrustPolicy from safety.toml",
            "trust_policy_get() -> TrustPolicy",
            json!({
                "type": "object",
                "properties": {},
                "additionalProperties": false
            }),
            None,
            Some(tool_annotations("gliderun.trust_policy_get")),
            |_args: &Value, _ctx: InvocationContext| -> InProcessFuture<'_> {
                Box::pin(async move {
                    let policy = gliderun_policy::safety::TrustPolicy::load_default();
                    json_out(&policy)
                })
            },
        )
        .capability_with_meta(
            "gliderun.trust_policy_save",
            "Save TrustPolicy to safety.toml (requires --allow-config-write)",
            "trust_policy_save(preset?: string, trusted_hosts?: string[]) -> TrustPolicy",
            json!({
                "type": "object",
                "properties": {
                    "preset": { "type": "string", "enum": ["smooth", "balanced", "strict"] },
                    "trusted_hosts": { "type": "array", "items": { "type": "string" } }
                },
                "additionalProperties": false
            }),
            None,
            Some(tool_annotations("gliderun.trust_policy_save")),
            move |args: &Value, _ctx: InvocationContext| -> InProcessFuture<'_> {
                Box::pin(async move {
                    if !allow_config_write {
                        return Err(axp_invalid_params(
                            "trust_policy_save requires --allow-config-write",
                        ));
                    }
                    let mut policy = gliderun_policy::safety::TrustPolicy::load_default();
                    if let Some(preset_val) = args.get("preset") {
                        let preset: gliderun_types::domain::SafetyPreset =
                            serde_json::from_value(preset_val.clone()).map_err(|e| {
                                axp_invalid_params(format!("invalid preset: {e}"))
                            })?;
                        policy.preset = preset;
                    }
                    if let Some(hosts_val) = args.get("trusted_hosts") {
                        let hosts: Vec<String> =
                            serde_json::from_value(hosts_val.clone()).map_err(|e| {
                                axp_invalid_params(format!("invalid trusted_hosts: {e}"))
                            })?;
                        policy.trusted_hosts = hosts;
                    }
                    policy
                        .save_default()
                        .map_err(axp_invalid_params)?;
                    let reloaded = gliderun_policy::safety::TrustPolicy::load_default();
                    json_out(&reloaded)
                })
            },
        )
        .capability_with_meta(
            "gliderun.config",
            "Inspect loaded configuration, providers, and voice engines",
            "config(include_voice?: bool) -> ConfigSnapshot",
            json!({
                "type": "object",
                "properties": {
                    "include_voice": { "type": "boolean" }
                },
                "additionalProperties": false
            }),
            None,
            Some(tool_annotations("gliderun.config")),
            move |args: &Value, _ctx: InvocationContext| -> InProcessFuture<'_> {
                Box::pin(async move {
                    let parsed: ConfigArgs = serde_json::from_value(args.clone())
                        .map_err(|e| axp_invalid_params(format!("invalid config args: {e}")))?;
                    let cfg: Option<ProvidersConfig> =
                        load_providers_config(None).map_err(|e| axp_exec_err(e.to_string()))?;
                    let reg = PlannerRegistry::load_default()
                        .unwrap_or_else(|_| PlannerRegistry::with_defaults());
                    let providers: Vec<String> =
                        reg.statuses().into_iter().map(|p| p.id).collect();
                    let voice_engines: Vec<String> = if parsed.include_voice {
                        let vr = VoiceRegistry::with_defaults_and_config(cfg.as_ref());
                        vr.statuses().into_iter().map(|v| v.id).collect()
                    } else {
                        Vec::new()
                    };
                    json_out(&json!({
                        "config_path": default_config_path(),
                        "config": cfg,
                        "providers": providers,
                        "voice_engines": voice_engines,
                    }))
                })
            },
        )
        .capability_with_meta(
            "gliderun.version",
            "Return the current crate package version string",
            "version() -> { version: string }",
            json!({ "type": "object", "properties": {}, "additionalProperties": false }),
            None,
            Some(tool_annotations("gliderun.version")),
            move |_args: &Value, _ctx: InvocationContext| -> InProcessFuture<'_> {
                Box::pin(async move {
                    json_out(&json!({ "version": env!("CARGO_PKG_VERSION") }))
                })
            },
        )
        .capability_with_meta(
            "gliderun.session_info",
            "Return the current conversation turn history snapshot",
            "session_info() -> Value",
            json!({ "type": "object", "properties": {}, "additionalProperties": false }),
            None,
            Some(tool_annotations("gliderun.session_info")),
            {
                let state = Arc::clone(&state);
                move |_args: &Value, _ctx: InvocationContext| -> InProcessFuture<'_> {
                    let state = Arc::clone(&state);
                    Box::pin(async move { json_out(&state.session_snapshot()) })
                }
            },
        )
        .capability_with_meta(
            "gliderun.session_reset",
            "Clear all conversation turns and start a fresh ID",
            "session_reset() -> { session_id: string }",
            json!({ "type": "object", "properties": {}, "additionalProperties": false }),
            None,
            Some(tool_annotations("gliderun.session_reset")),
            {
                let state = Arc::clone(&state);
                move |_args: &Value, _ctx: InvocationContext| -> InProcessFuture<'_> {
                    let state = Arc::clone(&state);
                    Box::pin(async move {
                        let session_id = match state.session.lock() {
                            Ok(mut guard) => guard.reset(),
                            Err(poisoned) => poisoned.into_inner().reset(),
                        };
                        {
                            let mut inner = state.inner.lock().unwrap_or_else(|e| e.into_inner());
                            inner.session_rev += 1;
                        }
                        json_out(&json!({ "session_id": session_id }))
                    })
                }
            },
        )
        .capability_with_meta(
            "gliderun.session_seed",
            "Populate prior conversation turns for multi-turn testing",
            "session_seed(turns: [{ user: string, assistant: string }]) -> Value",
            json!({
                "type": "object",
                "properties": {
                    "turns": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "user": { "type": "string" },
                                "assistant": { "type": "string" }
                            },
                            "required": ["user", "assistant"],
                            "additionalProperties": false
                        }
                    }
                },
                "required": ["turns"],
                "additionalProperties": false
            }),
            None,
            Some(tool_annotations("gliderun.session_seed")),
            {
                let state = Arc::clone(&state);
                move |args: &Value, _ctx: InvocationContext| -> InProcessFuture<'_> {
                    let state = Arc::clone(&state);
                    Box::pin(async move {
                        #[derive(Deserialize)]
                        struct TurnInput {
                            user: String,
                            assistant: String,
                        }
                        #[derive(Deserialize)]
                        struct Args {
                            turns: Vec<TurnInput>,
                        }
                        let parsed: Args = serde_json::from_value(args.clone())
                            .map_err(|e| axp_invalid_params(format!("invalid args: {e}")))?;
                        let pairs: Vec<(String, String)> = parsed
                            .turns
                            .into_iter()
                            .map(|t| (t.user, t.assistant))
                            .collect();
                        let snap = match state.session.lock() {
                            Ok(mut guard) => {
                                guard.seed_turns(pairs);
                                guard.snapshot()
                            }
                            Err(poisoned) => {
                                let mut guard = poisoned.into_inner();
                                guard.seed_turns(pairs);
                                guard.snapshot()
                            }
                        };
                        {
                            let mut inner = state.inner.lock().unwrap_or_else(|e| e.into_inner());
                            inner.session_rev += 1;
                        }
                        json_out(&snap)
                    })
                }
            },
        )
        .capability_with_meta(
            "gliderun.run_state_seed",
            "Inject an initial execution checkpoint for mid-run testing",
            "run_state_seed(goal: string, user_clarifications?: [string], dead_ends?: [{ action_key, structural_hash, reason }], phase?: string) -> { seeded: bool, run_state: RunState }",
            json!({
                "type": "object",
                "properties": {
                    "goal": { "type": "string" },
                    "user_clarifications": { "type": "array", "items": { "type": "string" } },
                    "dead_ends": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "action_key": { "type": "string" },
                                "structural_hash": { "type": "integer" },
                                "reason": { "type": "string" }
                            },
                            "required": ["action_key", "structural_hash", "reason"],
                            "additionalProperties": false
                        }
                    },
                    "phase": { "type": "string" }
                },
                "required": ["goal"],
                "additionalProperties": false
            }),
            None,
            Some(tool_annotations("gliderun.run_state_seed")),
            {
                let state = Arc::clone(&state);
                move |args: &Value, _ctx: InvocationContext| -> InProcessFuture<'_> {
                    let state = Arc::clone(&state);
                    Box::pin(async move {
                        #[derive(Deserialize)]
                        struct DeadEndInput {
                            action_key: String,
                            structural_hash: u64,
                            reason: String,
                        }
                        #[derive(Deserialize)]
                        struct Args {
                            goal: String,
                            #[serde(default)]
                            user_clarifications: Vec<String>,
                            #[serde(default)]
                            dead_ends: Vec<DeadEndInput>,
                            phase: Option<String>,
                        }
                        let parsed: Args = serde_json::from_value(args.clone())
                            .map_err(|e| axp_invalid_params(format!("invalid args: {e}")))?;
                        let mut rs = RunState::new(parsed.goal);
                        if let Some(phase_str) = parsed.phase.as_deref() {
                            rs.phase = serde_json::from_value(Value::String(phase_str.to_string()))
                                .map_err(|e| {
                                    axp_invalid_params(format!("invalid phase `{phase_str}`: {e}"))
                                })?;
                        }
                        rs.user_clarifications = parsed
                            .user_clarifications
                            .into_iter()
                            .enumerate()
                            .map(|(i, c)| (format!("q{}", i + 1), c))
                            .collect();
                        rs.dead_ends = parsed
                            .dead_ends
                            .into_iter()
                            .map(|d| DeadEnd {
                                action_key: d.action_key,
                                structural_hash: Some(d.structural_hash),
                                reason: d.reason,
                                recorded_turn: 0,
                                ttl_turns: 4,
                            })
                            .collect();
                        let val = serde_json::to_value(&rs)
                            .map_err(|e| axp_exec_err(e.to_string()))?;
                        {
                            let mut inner = state.inner.lock().unwrap_or_else(|e| e.into_inner());
                            inner.seeded_run_state = Some(rs);
                            inner.run_state_rev += 1;
                        }
                        json_out(&json!({ "seeded": true, "run_state": val }))
                    })
                }
            },
        )
        .capability_with_meta(
            "gliderun.export_session_log",
            "Write buffered trace events to a JSONL or plain-text file",
            "export_session_log(format?: \"jsonl\" | \"txt\", path?: string) -> { path: string, format: string, event_count: integer }",
            json!({
                "type": "object",
                "properties": {
                    "format": { "type": "string", "enum": ["jsonl", "txt"] },
                    "path": { "type": "string" }
                },
                "additionalProperties": false
            }),
            None,
            Some(tool_annotations("gliderun.export_session_log")),
            move |args: &Value, _ctx: InvocationContext| -> InProcessFuture<'_> {
                let state = Arc::clone(&export_log_state);
                Box::pin(async move {
                    #[derive(Deserialize)]
                    struct Args {
                        format: Option<String>,
                        path: Option<String>,
                    }
                    let parsed: Args = serde_json::from_value(args.clone())
                        .map_err(|e| axp_invalid_params(format!("invalid args: {e}")))?;
                    let fmt = parsed
                        .format
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .unwrap_or("jsonl")
                        .to_ascii_lowercase();
                    let safe_path = parsed
                        .path
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(|raw| resolve_safe_export_path(std::path::Path::new(raw)))
                        .transpose()?;
                    let events = state.trace_events_snapshot();
                    let event_count = events.len();
                    let path = gliderun_core::trace::export_session_log_to_file(
                        &events,
                        &fmt,
                        safe_path.as_deref(),
                    )
                    .map_err(|e| axp_exec_err(e.to_string()))?;
                    json_out(&json!({
                        "path": path.display().to_string(),
                        "format": fmt,
                        "event_count": event_count,
                    }))
                })
            },
        )
}
