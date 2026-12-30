//! Outbound AXP Native client trait and registry for structured app invocation.

use std::collections::HashMap;
use std::sync::{Arc, RwLock};

use gliderun_types::{
    AxpCapabilityDescriptor, AxpInvokeResult, ExecutionMechanism, GlideError, GlideResult,
    select_best_mechanism,
};

/// Client speaking outbound AXP Native capability discovery and invocation for one app.
pub trait AxpNativeClient: Send + Sync {
    fn app_id(&self) -> &str;

    fn discover_capabilities(
        &self,
    ) -> axp_cu::BoxFuture<'_, GlideResult<Vec<AxpCapabilityDescriptor>>>;

    fn invoke(
        &self,
        capability: &str,
        operation: &str,
        params: serde_json::Value,
    ) -> axp_cu::BoxFuture<'_, GlideResult<AxpInvokeResult>>;
}

/// Thread-safe registry of outbound [`AxpNativeClient`] adapters keyed by `app_id`.
#[derive(Default)]
pub struct AxpNativeRegistry {
    clients: RwLock<HashMap<String, Arc<dyn AxpNativeClient>>>,
}

impl AxpNativeRegistry {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register(&self, client: Arc<dyn AxpNativeClient>) {
        let key = client.app_id().trim().to_ascii_lowercase();
        if key.is_empty() {
            return;
        }
        let mut guard = self.clients.write().unwrap_or_else(|e| e.into_inner());
        guard.insert(key, client);
    }

    pub fn unregister(&self, app_id: &str) -> bool {
        let key = app_id.trim().to_ascii_lowercase();
        let mut guard = self.clients.write().unwrap_or_else(|e| e.into_inner());
        guard.remove(&key).is_some()
    }

    #[must_use]
    pub fn has_app(&self, app_id: &str) -> bool {
        let key = app_id.trim().to_ascii_lowercase();
        let guard = self.clients.read().unwrap_or_else(|e| e.into_inner());
        guard.contains_key(&key)
    }

    fn get(&self, app_id: &str) -> Option<Arc<dyn AxpNativeClient>> {
        let key = app_id.trim().to_ascii_lowercase();
        let guard = self.clients.read().unwrap_or_else(|e| e.into_inner());
        guard.get(&key).cloned()
    }

    pub async fn discover_all(&self) -> Vec<AxpCapabilityDescriptor> {
        let clients: Vec<Arc<dyn AxpNativeClient>> = {
            let guard = self.clients.read().unwrap_or_else(|e| e.into_inner());
            guard.values().cloned().collect()
        };
        let mut out = Vec::new();
        for client in clients {
            if let Ok(caps) = client.discover_capabilities().await {
                out.extend(caps);
            }
        }
        out
    }

    pub async fn discover_for_app(
        &self,
        app_id: &str,
    ) -> GlideResult<Vec<AxpCapabilityDescriptor>> {
        let client = self.get(app_id).ok_or_else(|| {
            GlideError::InvalidInput(format!("AXP Native app `{app_id}` is not registered"))
        })?;
        client.discover_capabilities().await
    }

    pub async fn invoke(
        &self,
        app_id: &str,
        capability: &str,
        operation: &str,
        params: serde_json::Value,
    ) -> GlideResult<AxpInvokeResult> {
        let client = self.get(app_id).ok_or_else(|| {
            GlideError::InvalidInput(format!("AXP Native app `{app_id}` is not registered"))
        })?;
        client.invoke(capability, operation, params).await
    }

    /// Selects the highest-priority [`ExecutionMechanism`] available for the current target.
    #[must_use]
    pub fn select_mechanism(
        &self,
        app_id: Option<&str>,
        has_deterministic: bool,
        has_structured_api: bool,
        has_cdp: bool,
        has_a11y: bool,
        has_ocr: bool,
    ) -> ExecutionMechanism {
        let mut available = Vec::with_capacity(7);
        if has_deterministic {
            available.push(ExecutionMechanism::Deterministic);
        }
        if app_id.is_some_and(|id| self.has_app(id)) {
            available.push(ExecutionMechanism::AxpNative);
        }
        if has_structured_api {
            available.push(ExecutionMechanism::StructuredApi);
        }
        if has_cdp {
            available.push(ExecutionMechanism::BrowserCdp);
        }
        if has_a11y {
            available.push(ExecutionMechanism::Accessibility);
        }
        if has_ocr {
            available.push(ExecutionMechanism::Ocr);
        }
        available.push(ExecutionMechanism::VisualCoordinate);
        select_best_mechanism(&available).unwrap_or(ExecutionMechanism::VisualCoordinate)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockAxpClient {
        id: String,
        caps: Vec<AxpCapabilityDescriptor>,
        result: AxpInvokeResult,
    }

    impl AxpNativeClient for MockAxpClient {
        fn app_id(&self) -> &str {
            &self.id
        }

        fn discover_capabilities(
            &self,
        ) -> axp_cu::BoxFuture<'_, GlideResult<Vec<AxpCapabilityDescriptor>>> {
            let caps = self.caps.clone();
            Box::pin(async move { Ok(caps) })
        }

        fn invoke(
            &self,
            _capability: &str,
            _operation: &str,
            _params: serde_json::Value,
        ) -> axp_cu::BoxFuture<'_, GlideResult<AxpInvokeResult>> {
            let res = self.result.clone();
            Box::pin(async move { Ok(res) })
        }
    }

    fn sample_cap(app_id: &str) -> AxpCapabilityDescriptor {
        AxpCapabilityDescriptor {
            app_id: app_id.into(),
            capability: "files".into(),
            operation: "list_dir".into(),
            description: "List directory entries".into(),
            read_only: true,
            destructive: false,
            idempotent: true,
            input_schema: None,
        }
    }

    #[tokio::test]
    async fn registry_registers_discovers_invokes_and_unregisters() {
        let reg = AxpNativeRegistry::new();
        assert!(!reg.has_app("notes"));

        reg.register(Arc::new(MockAxpClient {
            id: "Notes".into(),
            caps: vec![sample_cap("notes")],
            result: AxpInvokeResult {
                ok: true,
                output: serde_json::json!({ "count": 3 }),
                state_changed: false,
                error: None,
            },
        }));

        assert!(reg.has_app("notes"));
        assert!(reg.has_app("NOTES"));

        let all = reg.discover_all().await;
        assert_eq!(all.len(), 1);
        assert_eq!(all[0].app_id, "notes");

        let by_app = reg.discover_for_app("notes").await.expect("discover app");
        assert_eq!(by_app.len(), 1);

        let res = reg
            .invoke("notes", "files", "list_dir", serde_json::json!({}))
            .await
            .expect("invoke ok");
        assert!(res.ok);
        assert_eq!(res.output["count"], 3);

        assert!(reg.unregister("NOTES"));
        assert!(!reg.has_app("notes"));
        assert!(reg.discover_for_app("notes").await.is_err());
    }

    #[test]
    fn select_mechanism_prefers_deterministic_then_axp_native_over_cu() {
        let reg = AxpNativeRegistry::new();
        reg.register(Arc::new(MockAxpClient {
            id: "mail".into(),
            caps: vec![],
            result: AxpInvokeResult {
                ok: true,
                output: serde_json::Value::Null,
                state_changed: false,
                error: None,
            },
        }));

        assert_eq!(
            reg.select_mechanism(Some("mail"), true, true, true, true, true),
            ExecutionMechanism::Deterministic
        );
        assert_eq!(
            reg.select_mechanism(Some("mail"), false, true, true, true, true),
            ExecutionMechanism::AxpNative
        );
        assert_eq!(
            reg.select_mechanism(Some("unknown"), false, false, true, true, true),
            ExecutionMechanism::BrowserCdp
        );
        assert_eq!(
            reg.select_mechanism(None, false, false, false, false, false),
            ExecutionMechanism::VisualCoordinate
        );
    }
}
