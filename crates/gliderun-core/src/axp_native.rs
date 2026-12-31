//! Outbound AXP Native client trait and registry for structured app invocation.

use std::collections::HashMap;
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};

use tokio::sync::Semaphore;
use tokio::task::JoinSet;

use gliderun_types::{
    AxpCapabilityDescriptor, AxpInvokeResult, ExecutionMechanism, GlideError, GlideResult,
    ResourceRequirement, select_best_mechanism,
};

/// Default maximum concurrent outbound discovery RPCs.
pub const DEFAULT_DISCOVERY_CONCURRENCY: usize = 8;
/// Default per-endpoint timeout for outbound capability discovery.
pub const DEFAULT_DISCOVERY_TIMEOUT: Duration = Duration::from_secs(2);
/// Default TTL for cached per-app AXP capability descriptors.
pub const DEFAULT_CAPABILITY_CACHE_TTL: Duration = Duration::from_secs(30);

const AXP_READ_ONLY_PREFIXES: &[&str] = &[
    "get_",
    "list_",
    "read_",
    "query_",
    "search_",
    "inspect_",
    "describe_",
    "status_",
];

const AXP_STRICT_TOKENS: &[&str] = &[
    "delete",
    "remove",
    "drop",
    "wipe",
    "format",
    "pay",
    "purchase",
    "transfer",
    "send_money",
    "exec",
    "shell",
    "eval",
    "sudo",
];

/// Aggregate result of a concurrent capability discovery sweep across registered apps.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DiscoveryReport {
    pub capabilities: Vec<AxpCapabilityDescriptor>,
    pub errors: Vec<(String, String)>,
}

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

struct CacheEntry {
    capabilities: Vec<AxpCapabilityDescriptor>,
    fetched_at: Instant,
}

/// Thread-safe registry of outbound [`AxpNativeClient`] adapters keyed by `app_id`,
/// with bounded concurrent capability discovery and TTL caching.
pub struct AxpNativeRegistry {
    clients: RwLock<HashMap<String, Arc<dyn AxpNativeClient>>>,
    cache: RwLock<HashMap<String, CacheEntry>>,
    discovery_concurrency: usize,
    discovery_timeout: Duration,
    cache_ttl: Duration,
}

impl Default for AxpNativeRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl AxpNativeRegistry {
    #[must_use]
    pub fn new() -> Self {
        Self {
            clients: RwLock::new(HashMap::new()),
            cache: RwLock::new(HashMap::new()),
            discovery_concurrency: DEFAULT_DISCOVERY_CONCURRENCY,
            discovery_timeout: DEFAULT_DISCOVERY_TIMEOUT,
            cache_ttl: DEFAULT_CAPABILITY_CACHE_TTL,
        }
    }

    /// Overrides bounded discovery concurrency, per-endpoint timeout, and capability cache TTL.
    #[must_use]
    pub fn with_discovery_config(
        mut self,
        concurrency: usize,
        timeout: Duration,
        cache_ttl: Duration,
    ) -> Self {
        self.discovery_concurrency = concurrency.max(1);
        self.discovery_timeout = timeout;
        self.cache_ttl = cache_ttl;
        self
    }

    pub fn register(&self, client: Arc<dyn AxpNativeClient>) {
        let key = client.app_id().trim().to_ascii_lowercase();
        if key.is_empty() {
            return;
        }
        {
            let mut guard = self.clients.write().unwrap_or_else(|e| e.into_inner());
            guard.insert(key.clone(), client);
        }
        self.invalidate_app(&key);
    }

    pub fn unregister(&self, app_id: &str) -> bool {
        let key = app_id.trim().to_ascii_lowercase();
        let removed = {
            let mut guard = self.clients.write().unwrap_or_else(|e| e.into_inner());
            guard.remove(&key).is_some()
        };
        self.invalidate_app(&key);
        removed
    }

    pub fn invalidate_app(&self, app_id: &str) {
        let key = app_id.trim().to_ascii_lowercase();
        let mut cache = self.cache.write().unwrap_or_else(|e| e.into_inner());
        cache.remove(&key);
    }

    pub fn invalidate_all(&self) {
        let mut cache = self.cache.write().unwrap_or_else(|e| e.into_inner());
        cache.clear();
    }

    #[must_use]
    pub fn cached_capabilities_for_app(
        &self,
        app_id: &str,
    ) -> Option<Vec<AxpCapabilityDescriptor>> {
        let key = app_id.trim().to_ascii_lowercase();
        let cache = self.cache.read().unwrap_or_else(|e| e.into_inner());
        let entry = cache.get(&key)?;
        if entry.fetched_at.elapsed() < self.cache_ttl {
            Some(entry.capabilities.clone())
        } else {
            None
        }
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

    fn snapshot_clients(&self) -> Vec<(String, Arc<dyn AxpNativeClient>)> {
        let guard = self.clients.read().unwrap_or_else(|e| e.into_inner());
        guard
            .iter()
            .map(|(k, v)| (k.clone(), Arc::clone(v)))
            .collect()
    }

    fn store_cache_if_registered(&self, key: &str, capabilities: Vec<AxpCapabilityDescriptor>) {
        if !self.has_app(key) {
            return;
        }
        let mut cache = self.cache.write().unwrap_or_else(|e| e.into_inner());
        cache.insert(
            key.to_string(),
            CacheEntry {
                capabilities,
                fetched_at: Instant::now(),
            },
        );
    }

    async fn discover_clients_bounded(
        &self,
        clients: Vec<(String, Arc<dyn AxpNativeClient>)>,
    ) -> DiscoveryReport {
        if clients.is_empty() {
            return DiscoveryReport::default();
        }
        let sem = Arc::new(Semaphore::new(self.discovery_concurrency.max(1)));
        let timeout = self.discovery_timeout;
        let mut join_set = JoinSet::new();

        for (key, client) in clients {
            let sem = Arc::clone(&sem);
            join_set.spawn(async move {
                let Ok(_permit) = sem.acquire_owned().await else {
                    return (key, Err("discovery semaphore closed".to_string()));
                };
                match tokio::time::timeout(timeout, client.discover_capabilities()).await {
                    Ok(Ok(caps)) => (key, Ok(caps)),
                    Ok(Err(err)) => (key, Err(err.to_string())),
                    Err(_) => (
                        key,
                        Err(format!(
                            "AXP discovery timed out after {}ms",
                            timeout.as_millis()
                        )),
                    ),
                }
            });
        }

        let mut report = DiscoveryReport::default();
        while let Some(joined) = join_set.join_next().await {
            match joined {
                Ok((key, Ok(caps))) => {
                    self.store_cache_if_registered(&key, caps.clone());
                    report.capabilities.extend(caps);
                }
                Ok((key, Err(err))) => {
                    report.errors.push((key, err));
                }
                Err(err) => {
                    report.errors.push((
                        "unknown".to_string(),
                        format!("discovery task error: {err}"),
                    ));
                }
            }
        }
        sort_capabilities(&mut report.capabilities);
        report.errors.sort_by(|a, b| a.0.cmp(&b.0));
        report
    }

    /// Discovers capabilities across all registered apps concurrently with per-endpoint timeouts,
    /// isolating failures and returning both capabilities and per-app errors.
    pub async fn discover_all_report(&self) -> DiscoveryReport {
        let clients = self.snapshot_clients();
        self.discover_clients_bounded(clients).await
    }

    /// Discovers capabilities across all registered apps concurrently (updates cache).
    pub async fn discover_all(&self) -> Vec<AxpCapabilityDescriptor> {
        self.discover_all_report().await.capabilities
    }

    /// Returns cached non-expired capabilities for registered apps, concurrently discovering
    /// only missing or expired entries.
    pub async fn discover_all_cached(&self) -> Vec<AxpCapabilityDescriptor> {
        let clients = self.snapshot_clients();
        let mut capabilities = Vec::new();
        let mut stale = Vec::new();

        for (key, client) in clients {
            if let Some(cached) = self.cached_capabilities_for_app(&key) {
                capabilities.extend(cached);
            } else {
                stale.push((key, client));
            }
        }

        if !stale.is_empty() {
            let report = self.discover_clients_bounded(stale).await;
            capabilities.extend(report.capabilities);
        }
        sort_capabilities(&mut capabilities);
        capabilities
    }

    pub async fn discover_for_app(
        &self,
        app_id: &str,
    ) -> GlideResult<Vec<AxpCapabilityDescriptor>> {
        let key = app_id.trim().to_ascii_lowercase();
        let client = self.get(&key).ok_or_else(|| {
            GlideError::InvalidInput(format!("AXP Native app `{app_id}` is not registered"))
        })?;
        let caps = match tokio::time::timeout(
            self.discovery_timeout,
            client.discover_capabilities(),
        )
        .await
        {
            Ok(Ok(caps)) => caps,
            Ok(Err(err)) => return Err(err),
            Err(_) => {
                return Err(GlideError::Provider(format!(
                    "AXP discovery for `{app_id}` timed out after {}ms",
                    self.discovery_timeout.as_millis()
                )));
            }
        };
        self.store_cache_if_registered(&key, caps.clone());
        Ok(caps)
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

    /// Classifies the lock requirement for an outbound AXP Native operation using cached
    /// capability metadata first and falling back to a conservative read-only heuristic.
    #[must_use]
    pub fn resource_requirement_for_axp(
        &self,
        app_id: &str,
        capability: &str,
        operation: &str,
    ) -> ResourceRequirement {
        let norm_app = app_id.trim().to_ascii_lowercase();
        let norm_cap = capability.trim().to_ascii_lowercase();
        let norm_op = operation.trim().to_ascii_lowercase();

        if let Some(caps) = self.cached_capabilities_for_app(&norm_app)
            && let Some(desc) = caps.iter().find(|c| {
                c.capability.trim().eq_ignore_ascii_case(&norm_cap)
                    && c.operation.trim().eq_ignore_ascii_case(&norm_op)
            })
        {
            return if desc.read_only && !desc.destructive {
                ResourceRequirement::AppShared(norm_app)
            } else {
                ResourceRequirement::AppExclusive(norm_app)
            };
        }

        if !has_strict_token(&norm_app, capability, operation) && is_read_only_op(&norm_op) {
            ResourceRequirement::AppShared(norm_app)
        } else {
            ResourceRequirement::AppExclusive(norm_app)
        }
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

fn sort_capabilities(caps: &mut [AxpCapabilityDescriptor]) {
    caps.sort_by(|a, b| {
        (&a.app_id, &a.capability, &a.operation).cmp(&(&b.app_id, &b.capability, &b.operation))
    });
}

fn is_read_only_op(op_lower: &str) -> bool {
    op_lower == "status"
        || AXP_READ_ONLY_PREFIXES
            .iter()
            .any(|&prefix| op_lower.starts_with(prefix))
}

fn contains_ascii_word_token(haystack_lower: &str, token: &str) -> bool {
    let hb = haystack_lower.as_bytes();
    let tb = token.as_bytes();
    if tb.is_empty() || tb.len() > hb.len() {
        return false;
    }
    let mut start = 0;
    while start + tb.len() <= hb.len() {
        if let Some(rel) = haystack_lower[start..].find(token) {
            let idx = start + rel;
            let end = idx + tb.len();
            let left_ok = idx == 0 || !hb[idx - 1].is_ascii_alphanumeric();
            let right_ok = end == hb.len() || !hb[end].is_ascii_alphanumeric();
            if left_ok && right_ok {
                return true;
            }
            start = idx + 1;
        } else {
            break;
        }
    }
    false
}

fn split_camel_lower(input: &str) -> String {
    let mut out = String::with_capacity(input.len() + 4);
    let mut prev_lower_or_digit = false;
    for ch in input.chars() {
        if ch.is_ascii_uppercase() && prev_lower_or_digit {
            out.push(' ');
        }
        out.push(ch.to_ascii_lowercase());
        prev_lower_or_digit = ch.is_ascii_lowercase() || ch.is_ascii_digit();
    }
    out
}

fn has_strict_token(app_id: &str, capability: &str, operation: &str) -> bool {
    for field in [app_id, capability, operation] {
        let lower = field.to_ascii_lowercase();
        let split = split_camel_lower(field);
        for &tok in AXP_STRICT_TOKENS {
            if contains_ascii_word_token(&lower, tok)
                || contains_ascii_word_token(&split, tok)
                || (tok == "send_money" && contains_ascii_word_token(&split, "send money"))
            {
                return true;
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct MockAxpClient {
        id: String,
        caps: Vec<AxpCapabilityDescriptor>,
        result: AxpInvokeResult,
        delay: Duration,
        fail_msg: Option<String>,
        discover_calls: Arc<AtomicUsize>,
    }

    impl MockAxpClient {
        fn new(id: &str, caps: Vec<AxpCapabilityDescriptor>, result: AxpInvokeResult) -> Self {
            Self {
                id: id.into(),
                caps,
                result,
                delay: Duration::ZERO,
                fail_msg: None,
                discover_calls: Arc::new(AtomicUsize::new(0)),
            }
        }
    }

    impl AxpNativeClient for MockAxpClient {
        fn app_id(&self) -> &str {
            &self.id
        }

        fn discover_capabilities(
            &self,
        ) -> axp_cu::BoxFuture<'_, GlideResult<Vec<AxpCapabilityDescriptor>>> {
            self.discover_calls.fetch_add(1, Ordering::SeqCst);
            let caps = self.caps.clone();
            let delay = self.delay;
            let fail_msg = self.fail_msg.clone();
            Box::pin(async move {
                if !delay.is_zero() {
                    tokio::time::sleep(delay).await;
                }
                if let Some(msg) = fail_msg {
                    return Err(GlideError::Provider(msg));
                }
                Ok(caps)
            })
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

    fn sample_cap(
        app_id: &str,
        op: &str,
        read_only: bool,
        destructive: bool,
    ) -> AxpCapabilityDescriptor {
        AxpCapabilityDescriptor {
            app_id: app_id.into(),
            capability: "files".into(),
            operation: op.into(),
            description: "Operation".into(),
            read_only,
            destructive,
            idempotent: read_only,
            input_schema: None,
        }
    }

    fn ok_result() -> AxpInvokeResult {
        AxpInvokeResult {
            ok: true,
            output: serde_json::json!({ "count": 3 }),
            state_changed: false,
            error: None,
        }
    }

    #[tokio::test]
    async fn registry_registers_discovers_invokes_and_unregisters() {
        let reg = AxpNativeRegistry::new();
        assert!(!reg.has_app("notes"));

        reg.register(Arc::new(MockAxpClient::new(
            "Notes",
            vec![sample_cap("notes", "list_dir", true, false)],
            ok_result(),
        )));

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
        assert!(reg.cached_capabilities_for_app("notes").is_none());
        assert!(reg.discover_for_app("notes").await.is_err());
    }

    #[tokio::test]
    async fn concurrent_discovery_isolates_failures_and_timeouts() {
        let reg = AxpNativeRegistry::new().with_discovery_config(
            4,
            Duration::from_millis(120),
            Duration::from_secs(30),
        );

        let mut slow_a = MockAxpClient::new(
            "alpha",
            vec![sample_cap("alpha", "get_a", true, false)],
            ok_result(),
        );
        slow_a.delay = Duration::from_millis(60);

        let mut slow_b = MockAxpClient::new(
            "beta",
            vec![sample_cap("beta", "get_b", true, false)],
            ok_result(),
        );
        slow_b.delay = Duration::from_millis(60);

        let mut hung = MockAxpClient::new(
            "gamma",
            vec![sample_cap("gamma", "get_c", true, false)],
            ok_result(),
        );
        hung.delay = Duration::from_millis(400);

        let mut broken = MockAxpClient::new("delta", vec![], ok_result());
        broken.fail_msg = Some("connection refused".into());

        reg.register(Arc::new(slow_a));
        reg.register(Arc::new(slow_b));
        reg.register(Arc::new(hung));
        reg.register(Arc::new(broken));

        let report = reg.discover_all_report().await;
        assert_eq!(report.capabilities.len(), 2);
        assert_eq!(report.capabilities[0].app_id, "alpha");
        assert_eq!(report.capabilities[1].app_id, "beta");
        assert_eq!(report.errors.len(), 2);
        assert_eq!(report.errors[0].0, "delta");
        assert!(report.errors[0].1.contains("connection refused"));
        assert_eq!(report.errors[1].0, "gamma");
        assert!(report.errors[1].1.contains("timed out"));
    }

    #[tokio::test]
    async fn capability_cache_hits_expires_and_invalidates() {
        let reg = AxpNativeRegistry::new().with_discovery_config(
            4,
            Duration::from_secs(1),
            Duration::from_millis(60),
        );
        let calls = Arc::new(AtomicUsize::new(0));
        let mut client = MockAxpClient::new(
            "notes",
            vec![sample_cap("notes", "custom_reader", true, false)],
            ok_result(),
        );
        client.discover_calls = Arc::clone(&calls);
        reg.register(Arc::new(client));

        let first = reg.discover_all_cached().await;
        assert_eq!(first.len(), 1);
        assert_eq!(calls.load(Ordering::SeqCst), 1);

        let second = reg.discover_all_cached().await;
        assert_eq!(second.len(), 1);
        assert_eq!(calls.load(Ordering::SeqCst), 1);

        // Explicit invalidation forces refetch.
        reg.invalidate_app("notes");
        let _ = reg.discover_all_cached().await;
        assert_eq!(calls.load(Ordering::SeqCst), 2);

        // TTL expiry forces refetch.
        tokio::time::sleep(Duration::from_millis(80)).await;
        assert!(reg.cached_capabilities_for_app("notes").is_none());
        let _ = reg.discover_all_cached().await;
        assert_eq!(calls.load(Ordering::SeqCst), 3);
    }

    #[tokio::test]
    async fn resource_requirement_uses_cache_then_read_only_heuristic() {
        let reg = AxpNativeRegistry::new();
        reg.register(Arc::new(MockAxpClient::new(
            "notes",
            vec![
                sample_cap("notes", "fetch_summary", true, false),
                sample_cap("notes", "get_and_wipe", true, true),
            ],
            ok_result(),
        )));
        let _ = reg.discover_all().await;

        // Cached descriptor overrides heuristic.
        assert_eq!(
            reg.resource_requirement_for_axp("Notes", "files", "fetch_summary"),
            ResourceRequirement::AppShared("notes".into())
        );
        assert_eq!(
            reg.resource_requirement_for_axp("notes", "files", "get_and_wipe"),
            ResourceRequirement::AppExclusive("notes".into())
        );

        // Uncached fallback heuristic.
        assert_eq!(
            reg.resource_requirement_for_axp("mail", "inbox", "list_threads"),
            ResourceRequirement::AppShared("mail".into())
        );
        assert_eq!(
            reg.resource_requirement_for_axp("mail", "inbox", "get_payload"),
            ResourceRequirement::AppShared("mail".into())
        );
        assert_eq!(
            reg.resource_requirement_for_axp("mail", "inbox", "delete_thread"),
            ResourceRequirement::AppExclusive("mail".into())
        );
        assert_eq!(
            reg.resource_requirement_for_axp("mail", "inbox", "create_draft"),
            ResourceRequirement::AppExclusive("mail".into())
        );
    }

    #[test]
    fn select_mechanism_prefers_deterministic_then_axp_native_over_cu() {
        let reg = AxpNativeRegistry::new();
        reg.register(Arc::new(MockAxpClient::new("mail", vec![], ok_result())));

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
