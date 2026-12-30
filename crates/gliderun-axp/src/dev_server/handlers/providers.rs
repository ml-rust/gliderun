//! Provider, credential, and local model-installer tool handlers.

use std::sync::Arc;

use axp_core::{InProcessFuture, InProcessProviderBuilder, InvocationContext};
use serde::Deserialize;
use serde_json::{Value, json};

use gliderun_providers::config_ops::{self, SaveProviderRequest};
use gliderun_providers::provider::{PlannerRegistry, ProviderSpec};
use gliderun_types::error::GlideError;

use super::super::state::{DevServerState, axp_exec_err, axp_invalid_params, json_out};
use super::super::tools::tool_annotations;

pub(super) fn register(
    builder: InProcessProviderBuilder,
    state: Arc<DevServerState>,
    allow_config_write: bool,
) -> InProcessProviderBuilder {
    builder
        .capability_with_meta(
            "gliderun.providers",
            "List all configured and builtin planner backends with availability",
            "providers() -> [ProviderStatus]",
            json!({ "type": "object", "properties": {}, "additionalProperties": false }),
            None,
            Some(tool_annotations("gliderun.providers")),
            move |_args: &Value, _ctx: InvocationContext| -> InProcessFuture<'_> {
                Box::pin(async move {
                    let reg = PlannerRegistry::load_default()
                        .unwrap_or_else(|_| PlannerRegistry::with_defaults());
                    let statuses = reg.probe_statuses().await;
                    json_out(&statuses)
                })
            },
        )
        .capability_with_meta(
            "gliderun.provider_get",
            "Fetch detailed configuration for a single planner backend",
            "provider_get(id: string) -> ProviderConfigDetail",
            json!({
                "type": "object",
                "properties": { "id": { "type": "string" } },
                "required": ["id"],
                "additionalProperties": false
            }),
            None,
            Some(tool_annotations("gliderun.provider_get")),
            move |args: &Value, _ctx: InvocationContext| -> InProcessFuture<'_> {
                Box::pin(async move {
                    #[derive(Deserialize)]
                    struct Args {
                        id: String,
                    }
                    let parsed: Args = serde_json::from_value(args.clone())
                        .map_err(|e| axp_invalid_params(format!("invalid args: {e}")))?;
                    let detail = config_ops::get_provider_config_detail(&parsed.id)
                        .map_err(|e| axp_exec_err(e.to_string()))?;
                    json_out(&detail)
                })
            },
        )
        .capability_with_meta(
            "gliderun.provider_save",
            "Create or update a planner backend configuration entry",
            "provider_save(req: SaveProviderRequest) -> { id: string }",
            json!({ "type": "object", "additionalProperties": true }),
            None,
            Some(tool_annotations("gliderun.provider_save")),
            {
                let state = Arc::clone(&state);
                move |args: &Value, _ctx: InvocationContext| -> InProcessFuture<'_> {
                    let state = Arc::clone(&state);
                    Box::pin(async move {
                        if !allow_config_write {
                            return Err(axp_exec_err(
                                "config write operations are disabled on this dev server; start with --allow-config-write",
                            ));
                        }
                        let req: SaveProviderRequest = serde_json::from_value(args.clone())
                            .map_err(|e| axp_invalid_params(format!("invalid save args: {e}")))?;
                        let id = config_ops::upsert_provider_config(req)
                            .map_err(|e| axp_exec_err(e.to_string()))?;
                        state.bump_config_rev();
                        json_out(&json!({ "id": id }))
                    })
                }
            },
        )
        .capability_with_meta(
            "gliderun.provider_delete",
            "Remove a custom planner backend from configuration",
            "provider_delete(id: string) -> { deleted: string }",
            json!({
                "type": "object",
                "properties": { "id": { "type": "string" } },
                "required": ["id"],
                "additionalProperties": false
            }),
            None,
            Some(tool_annotations("gliderun.provider_delete")),
            {
                let state = Arc::clone(&state);
                move |args: &Value, _ctx: InvocationContext| -> InProcessFuture<'_> {
                    let state = Arc::clone(&state);
                    Box::pin(async move {
                        if !allow_config_write {
                            return Err(axp_exec_err(
                                "config write operations are disabled on this dev server; start with --allow-config-write",
                            ));
                        }
                        #[derive(Deserialize)]
                        struct Args {
                            id: String,
                        }
                        let parsed: Args = serde_json::from_value(args.clone())
                            .map_err(|e| axp_invalid_params(format!("invalid args: {e}")))?;
                        let deleted = config_ops::delete_provider_config(&parsed.id)
                            .map_err(|e| axp_exec_err(e.to_string()))?;
                        state.bump_config_rev();
                        json_out(&json!({ "deleted": deleted }))
                    })
                }
            },
        )
        .capability_with_meta(
            "gliderun.provider_set_disabled",
            "Enable or disable a configured planner backend",
            "provider_set_disabled(id: string, disabled: bool) -> { ok: bool }",
            json!({
                "type": "object",
                "properties": {
                    "id": { "type": "string" },
                    "disabled": { "type": "boolean" }
                },
                "required": ["id", "disabled"],
                "additionalProperties": false
            }),
            None,
            Some(tool_annotations("gliderun.provider_set_disabled")),
            {
                let state = Arc::clone(&state);
                move |args: &Value, _ctx: InvocationContext| -> InProcessFuture<'_> {
                    let state = Arc::clone(&state);
                    Box::pin(async move {
                        if !allow_config_write {
                            return Err(axp_exec_err(
                                "config write operations are disabled on this dev server; start with --allow-config-write",
                            ));
                        }
                        #[derive(Deserialize)]
                        struct Args {
                            id: String,
                            disabled: bool,
                        }
                        let parsed: Args = serde_json::from_value(args.clone())
                            .map_err(|e| axp_invalid_params(format!("invalid args: {e}")))?;
                        config_ops::set_provider_disabled(&parsed.id, parsed.disabled)
                            .map_err(|e| axp_exec_err(e.to_string()))?;
                        state.bump_config_rev();
                        json_out(&json!({ "ok": true }))
                    })
                }
            },
        )
        .capability_with_meta(
            "gliderun.provider_test",
            "Run a quick readiness and latency probe against a planner",
            "provider_test(provider: string) -> { ok: bool, latency_ms: u64 }",
            json!({
                "type": "object",
                "properties": { "provider": { "type": "string" } },
                "required": ["provider"],
                "additionalProperties": false
            }),
            None,
            Some(tool_annotations("gliderun.provider_test")),
            move |args: &Value, _ctx: InvocationContext| -> InProcessFuture<'_> {
                Box::pin(async move {
                    #[derive(Deserialize)]
                    struct Args {
                        provider: String,
                    }
                    let parsed: Args = serde_json::from_value(args.clone())
                        .map_err(|e| axp_invalid_params(format!("invalid args: {e}")))?;
                    let spec = ProviderSpec::parse(&parsed.provider)
                        .map_err(|e| axp_invalid_params(e.to_string()))?;
                    let reg = PlannerRegistry::load_default()
                        .unwrap_or_else(|_| PlannerRegistry::with_defaults());
                    let ms = reg
                        .test_provider(&spec)
                        .await
                        .map_err(|e| axp_exec_err(e.to_string()))?;
                    let latency_ms = u64::try_from(ms).unwrap_or(u64::MAX);
                    json_out(&json!({ "ok": true, "latency_ms": latency_ms }))
                })
            },
        )
        .capability_with_meta(
            "gliderun.provider_models",
            "Query available model identifiers from a planner endpoint",
            "provider_models(provider_id: string, endpoint?: string, api_key_env?: string) -> [string]",
            json!({
                "type": "object",
                "properties": {
                    "provider_id": { "type": "string" },
                    "endpoint": { "type": "string" },
                    "api_key_env": { "type": "string" }
                },
                "required": ["provider_id"],
                "additionalProperties": false
            }),
            None,
            Some(tool_annotations("gliderun.provider_models")),
            move |args: &Value, _ctx: InvocationContext| -> InProcessFuture<'_> {
                Box::pin(async move {
                    #[derive(Deserialize)]
                    struct Args {
                        provider_id: String,
                        endpoint: Option<String>,
                        api_key_env: Option<String>,
                    }
                    let parsed: Args = serde_json::from_value(args.clone())
                        .map_err(|e| axp_invalid_params(format!("invalid args: {e}")))?;
                    let models = config_ops::fetch_provider_models(
                        &parsed.provider_id,
                        parsed.endpoint.as_deref(),
                        parsed.api_key_env.as_deref(),
                    )
                    .await
                    .map_err(|e| axp_exec_err(e.to_string()))?;
                    json_out(&models)
                })
            },
        )
        .capability_with_meta(
            "gliderun.voice_provider_save",
            "Create or update a speech backend configuration entry",
            "voice_provider_save(id, endpoint, tts_model, stt_model, default_voice, api_key_env?, api_key?) -> { id: string }",
            json!({
                "type": "object",
                "properties": {
                    "id": { "type": "string" },
                    "endpoint": { "type": "string" },
                    "tts_model": { "type": "string" },
                    "stt_model": { "type": "string" },
                    "default_voice": { "type": "string" },
                    "api_key_env": { "type": "string" },
                    "api_key": { "type": "string" }
                },
                "required": ["id", "endpoint", "tts_model", "stt_model", "default_voice"],
                "additionalProperties": false
            }),
            None,
            Some(tool_annotations("gliderun.voice_provider_save")),
            {
                let state = Arc::clone(&state);
                move |args: &Value, _ctx: InvocationContext| -> InProcessFuture<'_> {
                    let state = Arc::clone(&state);
                    Box::pin(async move {
                        if !allow_config_write {
                            return Err(axp_exec_err(
                                "config write operations are disabled on this dev server; start with --allow-config-write",
                            ));
                        }
                        #[derive(Deserialize)]
                        struct Args {
                            id: String,
                            endpoint: String,
                            tts_model: String,
                            stt_model: String,
                            default_voice: String,
                            api_key_env: Option<String>,
                            api_key: Option<String>,
                        }
                        let parsed: Args = serde_json::from_value(args.clone())
                            .map_err(|e| axp_invalid_params(format!("invalid args: {e}")))?;
                        let id = config_ops::upsert_voice_provider(
                            parsed.id,
                            parsed.endpoint,
                            parsed.tts_model,
                            parsed.stt_model,
                            parsed.default_voice,
                            parsed.api_key_env,
                            parsed.api_key,
                        )
                        .map_err(|e| axp_exec_err(e.to_string()))?;
                        state.bump_config_rev();
                        json_out(&json!({ "id": id }))
                    })
                }
            },
        )
        .capability_with_meta(
            "gliderun.credential_set",
            "Store or clear a secret environment credential",
            "credential_set(env_name: string, secret: string) -> { ok: bool }",
            json!({
                "type": "object",
                "properties": {
                    "env_name": { "type": "string" },
                    "secret": { "type": "string" }
                },
                "required": ["env_name", "secret"],
                "additionalProperties": false
            }),
            None,
            Some(tool_annotations("gliderun.credential_set")),
            move |args: &Value, _ctx: InvocationContext| -> InProcessFuture<'_> {
                Box::pin(async move {
                    if !allow_config_write {
                        return Err(axp_exec_err(
                            "config write operations are disabled on this dev server; start with --allow-config-write",
                        ));
                    }
                    #[derive(Deserialize)]
                    struct Args {
                        env_name: String,
                        secret: String,
                    }
                    let parsed: Args = serde_json::from_value(args.clone())
                        .map_err(|e| axp_invalid_params(format!("invalid args: {e}")))?;
                    config_ops::set_or_clear_credential(&parsed.env_name, &parsed.secret)
                        .map_err(|e| axp_exec_err(e.to_string()))?;
                    json_out(&json!({ "ok": true }))
                })
            },
        )
        .capability_with_meta(
            "gliderun.install_models",
            "Download and install local OCR, VAD, Whisper, Smart Turn v3, or TTS weights",
            "install_models(kind: \"ocr\" | \"vad\" | \"whisper\" | \"smart_turn\" | \"tts\", model?: string, dir?: string) -> { path: string }",
            json!({
                "type": "object",
                "properties": {
                    "kind": { "type": "string", "enum": ["ocr", "vad", "whisper", "smart_turn", "tts"] },
                    "model": { "type": "string" },
                    "dir": { "type": "string" }
                },
                "required": ["kind"],
                "additionalProperties": false
            }),
            None,
            Some(tool_annotations("gliderun.install_models")),
            move |args: &Value, _ctx: InvocationContext| -> InProcessFuture<'_> {
                Box::pin(async move {
                    if !allow_config_write {
                        return Err(axp_exec_err(
                            "config write operations are disabled on this dev server; start with --allow-config-write",
                        ));
                    }
                    #[derive(Deserialize)]
                    struct Args {
                        kind: String,
                        model: Option<String>,
                        dir: Option<String>,
                    }
                    let parsed: Args = serde_json::from_value(args.clone())
                        .map_err(|e| axp_invalid_params(format!("invalid args: {e}")))?;
                    let dir_opt = parsed
                        .dir
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(std::path::Path::new);
                    let path = config_ops::install_model_by_kind(
                        &parsed.kind,
                        parsed.model.as_deref(),
                        dir_opt,
                    )
                    .await
                    .map_err(|e| match e {
                        GlideError::InvalidInput(msg) => axp_invalid_params(msg),
                        other => axp_exec_err(other.to_string()),
                    })?;
                    json_out(&json!({ "path": path.display().to_string() }))
                })
            },
        )
}
