//! Outbound HTTP JSON-RPC 2.0 client implementing [`gliderun_core::AxpNativeClient`].

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use axp_cu::BoxFuture;
use serde::Deserialize;
use serde_json::{Value, json};

use gliderun_core::{AxpNativeClient, AxpNativeRegistry};
use gliderun_types::{
    AxpCapabilityDescriptor, AxpInvokeResult, GlideError, GlideResult, RuntimeConfig,
};

const METHOD_CAPABILITIES_LIST: &str = "axp.capabilities.list";
const METHOD_INVOKE: &str = "axp.invoke";
const DEFAULT_AXP_ENDPOINT_TIMEOUT_MS: u64 = 5_000;

/// HTTP JSON-RPC 2.0 client for talking to an AXP Native application provider.
pub struct HttpAxpNativeClient {
    app_id: String,
    endpoint_url: String,
    bearer_token: Option<String>,
    http: reqwest::Client,
    next_id: AtomicU64,
}

impl HttpAxpNativeClient {
    /// Creates a new outbound client targeting an AXP Native HTTP JSON-RPC 2.0 endpoint.
    pub fn new(
        app_id: impl Into<String>,
        endpoint_url: impl Into<String>,
        bearer_token: Option<String>,
        timeout: Duration,
    ) -> GlideResult<Self> {
        let app_id = app_id.into().trim().to_string();
        if app_id.is_empty() {
            return Err(GlideError::InvalidInput(
                "AXP Native client app_id must not be empty".into(),
            ));
        }
        let endpoint_url = endpoint_url.into().trim().to_string();
        if endpoint_url.is_empty() {
            return Err(GlideError::InvalidInput(
                "AXP Native client endpoint_url must not be empty".into(),
            ));
        }
        let bearer_token = bearer_token
            .map(|t| t.trim().to_string())
            .filter(|t| !t.is_empty());

        let mut builder = reqwest::Client::builder()
            .user_agent("gliderun-axp/0.1")
            .timeout(timeout)
            .tcp_nodelay(true);
        if is_loopback_endpoint(&endpoint_url) {
            builder = builder.no_proxy();
        }
        let http = builder
            .build()
            .map_err(|err| GlideError::Provider(format!("AXP HTTP client init failed: {err}")))?;

        Ok(Self {
            app_id,
            endpoint_url,
            bearer_token,
            http,
            next_id: AtomicU64::new(1),
        })
    }

    async fn call_rpc(&self, method: &str, params: Value) -> GlideResult<Value> {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let payload = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params,
        });

        let mut req = self.http.post(&self.endpoint_url).json(&payload);
        if let Some(token) = &self.bearer_token {
            req = req.bearer_auth(token);
        }

        let resp = req.send().await.map_err(|err| {
            GlideError::Provider(format!(
                "AXP request to {} ({method}) failed: {err}",
                self.endpoint_url
            ))
        })?;

        let status = resp.status();
        if !status.is_success() {
            let body = resp.text().await.unwrap_or_default();
            return Err(GlideError::Provider(format!(
                "AXP endpoint {} returned HTTP {status}: {body}",
                self.endpoint_url
            )));
        }

        let rpc: JsonRpcResponse = resp.json().await.map_err(|err| {
            GlideError::Provider(format!(
                "invalid JSON-RPC response from {} ({method}): {err}",
                self.endpoint_url
            ))
        })?;

        if let Some(err) = rpc.error {
            return Err(GlideError::Provider(format!(
                "AXP RPC error {} from {} ({method}): {}",
                err.code, self.endpoint_url, err.message
            )));
        }

        rpc.result.ok_or_else(|| {
            GlideError::Provider(format!(
                "AXP RPC response from {} ({method}) missing result",
                self.endpoint_url
            ))
        })
    }
}

#[derive(Debug, Deserialize)]
struct JsonRpcResponse {
    #[serde(default)]
    result: Option<Value>,
    #[serde(default)]
    error: Option<JsonRpcError>,
}

#[derive(Debug, Deserialize)]
struct JsonRpcError {
    code: i64,
    message: String,
}

#[derive(Debug, Deserialize)]
struct CapabilitiesEnvelope {
    capabilities: Vec<AxpCapabilityDescriptor>,
}

fn is_loopback_endpoint(url: &str) -> bool {
    let lower = url.to_ascii_lowercase();
    let rest = lower
        .strip_prefix("http://")
        .or_else(|| lower.strip_prefix("https://"))
        .unwrap_or(&lower);
    let authority = rest.split('/').next().unwrap_or(rest);
    if authority.starts_with("[::1]") {
        return true;
    }
    let host = authority.split(':').next().unwrap_or(authority);
    host == "localhost" || host == "127.0.0.1" || host == "::1" || host.starts_with("127.")
}

impl AxpNativeClient for HttpAxpNativeClient {
    fn app_id(&self) -> &str {
        &self.app_id
    }

    fn discover_capabilities(&self) -> BoxFuture<'_, GlideResult<Vec<AxpCapabilityDescriptor>>> {
        Box::pin(async move {
            let result = self.call_rpc(METHOD_CAPABILITIES_LIST, json!({})).await?;
            let mut caps = if result.is_array() {
                serde_json::from_value::<Vec<AxpCapabilityDescriptor>>(result)
            } else {
                serde_json::from_value::<CapabilitiesEnvelope>(result).map(|e| e.capabilities)
            }
            .map_err(|err| {
                GlideError::Provider(format!(
                    "invalid AXP capabilities payload from {}: {err}",
                    self.endpoint_url
                ))
            })?;
            for cap in &mut caps {
                if cap.app_id.trim().is_empty() {
                    cap.app_id = self.app_id.clone();
                }
            }
            Ok(caps)
        })
    }

    fn invoke(
        &self,
        capability: &str,
        operation: &str,
        params: Value,
    ) -> BoxFuture<'_, GlideResult<AxpInvokeResult>> {
        let capability = capability.to_string();
        let operation = operation.to_string();
        Box::pin(async move {
            let result = self
                .call_rpc(
                    METHOD_INVOKE,
                    json!({
                        "capability": capability,
                        "operation": operation,
                        "params": params,
                    }),
                )
                .await?;
            serde_json::from_value::<AxpInvokeResult>(result).map_err(|err| {
                GlideError::Provider(format!(
                    "invalid AXP invoke result from {}: {err}",
                    self.endpoint_url
                ))
            })
        })
    }
}

/// Builds an [`AxpNativeRegistry`] from configured [`RuntimeConfig::axp_endpoints`].
///
/// Malformed endpoint entries are logged and skipped instead of panicking.
#[must_use]
pub fn build_axp_native_registry(runtime_cfg: &RuntimeConfig) -> Arc<AxpNativeRegistry> {
    let registry = AxpNativeRegistry::new();
    for ep in &runtime_cfg.axp_endpoints {
        let token = ep
            .bearer_token_env
            .as_deref()
            .map(str::trim)
            .filter(|name| !name.is_empty())
            .and_then(|name| std::env::var(name).ok())
            .filter(|v| !v.trim().is_empty());
        let timeout = Duration::from_millis(
            ep.timeout_ms
                .filter(|ms| *ms > 0)
                .unwrap_or(DEFAULT_AXP_ENDPOINT_TIMEOUT_MS),
        );
        match HttpAxpNativeClient::new(&ep.app_id, &ep.endpoint_url, token, timeout) {
            Ok(client) => {
                registry.register(Arc::new(client));
            }
            Err(err) => {
                eprintln!(
                    "gliderun-axp: skipping invalid axp_endpoint {:?} ({:?}): {err}",
                    ep.app_id, ep.endpoint_url
                );
            }
        }
    }
    let registry = Arc::new(registry);
    registry.trigger_background_refresh();
    registry
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    async fn spawn_one_shot_rpc_server<F>(handler: F) -> (String, tokio::task::JoinHandle<()>)
    where
        F: FnOnce(Option<String>, Value) -> (u16, Value) + Send + 'static,
    {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind loopback");
        let addr = listener.local_addr().expect("local_addr");
        let handle = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.expect("accept");
            let mut buf = Vec::new();
            let mut tmp = [0u8; 4096];
            let header_end = loop {
                let n = stream.read(&mut tmp).await.expect("read headers");
                assert!(n > 0, "unexpected EOF before headers");
                buf.extend_from_slice(&tmp[..n]);
                if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                    break pos + 4;
                }
            };
            let headers = String::from_utf8_lossy(&buf[..header_end]).to_string();
            let mut content_len = 0usize;
            let mut auth_header = None;
            for line in headers.lines() {
                let lower = line.to_ascii_lowercase();
                if let Some(val) = lower.strip_prefix("content-length:") {
                    content_len = val.trim().parse().expect("content-length");
                }
                if lower.starts_with("authorization:")
                    && let Some((_, val)) = line.split_once(':')
                {
                    auth_header = Some(val.trim().to_string());
                }
            }
            while buf.len() < header_end + content_len {
                let n = stream.read(&mut tmp).await.expect("read body");
                assert!(n > 0, "unexpected EOF in body");
                buf.extend_from_slice(&tmp[..n]);
            }
            let req_val: Value = serde_json::from_slice(&buf[header_end..header_end + content_len])
                .expect("parse json-rpc request");
            let (status, resp_val) = handler(auth_header, req_val);
            let body = serde_json::to_vec(&resp_val).expect("serialize response");
            let reason = if status == 200 { "OK" } else { "ERROR" };
            let resp = format!(
                "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            );
            stream.write_all(resp.as_bytes()).await.expect("write head");
            stream.write_all(&body).await.expect("write body");
        });
        (format!("http://{addr}/rpc"), handle)
    }

    #[test]
    fn validates_empty_fields_and_detects_loopback() {
        assert!(
            HttpAxpNativeClient::new(
                "",
                "http://127.0.0.1:8080/rpc",
                None,
                Duration::from_secs(1)
            )
            .is_err()
        );
        assert!(HttpAxpNativeClient::new("notes", "  ", None, Duration::from_secs(1)).is_err());
        assert!(is_loopback_endpoint("http://127.0.0.1:9999/rpc"));
        assert!(is_loopback_endpoint("http://localhost:9999/rpc"));
        assert!(is_loopback_endpoint("http://[::1]:9999/rpc"));
        assert!(!is_loopback_endpoint("https://example.com/rpc"));
    }

    #[tokio::test]
    async fn discover_capabilities_supports_array_and_envelope_with_auth() {
        let (url, server) = spawn_one_shot_rpc_server(|auth, req| {
            assert_eq!(auth.as_deref(), Some("Bearer secret-tok"));
            assert_eq!(req["jsonrpc"], "2.0");
            assert_eq!(req["method"], "axp.capabilities.list");
            (
                200,
                json!({
                    "jsonrpc": "2.0",
                    "id": req["id"],
                    "result": {
                        "capabilities": [{
                            "app_id": "",
                            "capability": "docs",
                            "operation": "get_note",
                            "description": "Read a note",
                            "read_only": true,
                            "destructive": false,
                            "idempotent": true,
                            "input_schema": {"type": "object"}
                        }]
                    }
                }),
            )
        })
        .await;

        let client = HttpAxpNativeClient::new(
            "notes",
            url,
            Some("secret-tok".into()),
            Duration::from_secs(5),
        )
        .expect("client");
        assert_eq!(client.app_id(), "notes");
        let caps = client.discover_capabilities().await.expect("discover");
        server.await.expect("server");
        assert_eq!(caps.len(), 1);
        assert_eq!(caps[0].app_id, "notes");
        assert_eq!(caps[0].capability, "docs");
        assert_eq!(caps[0].operation, "get_note");
        assert!(caps[0].read_only);

        let (arr_url, arr_server) = spawn_one_shot_rpc_server(|auth, req| {
            assert_eq!(auth, None);
            assert_eq!(req["method"], "axp.capabilities.list");
            (
                200,
                json!({
                    "jsonrpc": "2.0",
                    "id": req["id"],
                    "result": [{
                        "app_id": "notes-v2",
                        "capability": "tags",
                        "operation": "list_tags",
                        "description": "List tags",
                        "read_only": true,
                        "destructive": false,
                        "idempotent": true,
                        "input_schema": null
                    }]
                }),
            )
        })
        .await;
        let arr_client = HttpAxpNativeClient::new("notes", arr_url, None, Duration::from_secs(5))
            .expect("arr_client");
        let arr_caps = arr_client
            .discover_capabilities()
            .await
            .expect("discover array");
        arr_server.await.expect("arr_server");
        assert_eq!(arr_caps.len(), 1);
        assert_eq!(arr_caps[0].app_id, "notes-v2");
        assert_eq!(arr_caps[0].operation, "list_tags");
    }

    #[tokio::test]
    async fn invoke_returns_structured_result_and_surfaces_rpc_and_http_errors() {
        let (url, server) = spawn_one_shot_rpc_server(|auth, req| {
            assert_eq!(auth, None);
            assert_eq!(req["method"], "axp.invoke");
            assert_eq!(req["params"]["capability"], "docs");
            assert_eq!(req["params"]["operation"], "update_note");
            assert_eq!(req["params"]["params"]["id"], "42");
            (
                200,
                json!({
                    "jsonrpc": "2.0",
                    "id": req["id"],
                    "result": {
                        "ok": true,
                        "output": {"updated": true},
                        "state_changed": true,
                        "error": null
                    }
                }),
            )
        })
        .await;

        let client =
            HttpAxpNativeClient::new("notes", url, None, Duration::from_secs(5)).expect("client");
        let res = client
            .invoke("docs", "update_note", json!({"id": "42"}))
            .await
            .expect("invoke");
        server.await.expect("server");
        assert!(res.ok);
        assert!(res.state_changed);
        assert_eq!(res.output, json!({"updated": true}));
        assert_eq!(res.error, None);

        let (err_url, err_server) = spawn_one_shot_rpc_server(|_, req| {
            (
                200,
                json!({
                    "jsonrpc": "2.0",
                    "id": req["id"],
                    "error": { "code": -32001, "message": "capability denied" }
                }),
            )
        })
        .await;
        let err_client = HttpAxpNativeClient::new("notes", err_url, None, Duration::from_secs(5))
            .expect("err_client");
        let err = err_client
            .invoke("docs", "delete_note", json!({}))
            .await
            .expect_err("expected RPC error");
        err_server.await.expect("err_server");
        assert!(err.to_string().contains("capability denied"));

        let (http_url, http_server) =
            spawn_one_shot_rpc_server(|_, _| (500, json!({"error": "internal server error"})))
                .await;
        let http_client = HttpAxpNativeClient::new("notes", http_url, None, Duration::from_secs(5))
            .expect("http_client");
        let http_err = http_client
            .discover_capabilities()
            .await
            .expect_err("expected HTTP error");
        http_server.await.expect("http_server");
        assert!(http_err.to_string().contains("500"));
    }

    #[tokio::test]
    async fn invoke_times_out_when_endpoint_stalls() {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind loopback");
        let addr = listener.local_addr().expect("local_addr");
        let server = tokio::spawn(async move {
            let (_stream, _) = listener.accept().await.expect("accept");
            tokio::time::sleep(Duration::from_millis(500)).await;
        });

        let client = HttpAxpNativeClient::new(
            "notes",
            format!("http://{addr}/rpc"),
            None,
            Duration::from_millis(80),
        )
        .expect("client");
        let err = client
            .invoke("docs", "get_note", json!({}))
            .await
            .expect_err("expected timeout");
        server.abort();
        assert!(matches!(err, GlideError::Provider(_)));
    }

    #[test]
    fn build_axp_native_registry_registers_valid_endpoints_and_skips_invalid() {
        let cfg = RuntimeConfig {
            axp_endpoints: vec![
                gliderun_types::AxpEndpointConfig {
                    app_id: "notes".into(),
                    endpoint_url: "http://127.0.0.1:9999/rpc".into(),
                    bearer_token_env: Some("GLIDERUN_TEST_NONEXISTENT_TOKEN_VAR".into()),
                    timeout_ms: Some(1_500),
                },
                gliderun_types::AxpEndpointConfig {
                    app_id: "   ".into(),
                    endpoint_url: "http://127.0.0.1:9998/rpc".into(),
                    bearer_token_env: None,
                    timeout_ms: None,
                },
            ],
            ..RuntimeConfig::default()
        };
        let registry = build_axp_native_registry(&cfg);
        assert!(registry.has_app("notes"));
        assert!(!registry.has_app(""));
    }
}
