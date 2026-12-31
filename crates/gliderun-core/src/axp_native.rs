//! Outbound AXP Native client trait and registry for structured app invocation.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

use tokio::sync::Semaphore;
use tokio::task::JoinSet;

use gliderun_types::{
    AxpCapabilityDescriptor, AxpInvokeResult, EffectClass, ExecutionMechanism, GlideError,
    GlideResult, ResourceRequirement, select_best_mechanism,
};

/// Default maximum concurrent outbound discovery RPCs.
pub const DEFAULT_DISCOVERY_CONCURRENCY: usize = 8;
/// Default per-endpoint timeout for outbound capability discovery.
pub const DEFAULT_DISCOVERY_TIMEOUT: Duration = Duration::from_secs(2);
/// Default TTL for cached per-app AXP capability descriptors.
pub const DEFAULT_CAPABILITY_CACHE_TTL: Duration = Duration::from_secs(30);
/// Base delay for negative-cache exponential backoff after discovery errors/timeouts.
pub const DEFAULT_NEGATIVE_BACKOFF_BASE: Duration = Duration::from_secs(1);
/// Maximum delay for negative-cache exponential backoff.
pub const DEFAULT_NEGATIVE_BACKOFF_MAX: Duration = Duration::from_secs(60);

/// Error returned by [`AxpNativeRegistry::invoke_for_generation`].
#[derive(Debug)]
pub enum GenerationInvokeError {
    GenerationMismatch {
        app_id: String,
        expected: u64,
        actual: Option<u64>,
    },
    NotRegistered(String),
    Transport(GlideError),
}

impl std::fmt::Display for GenerationInvokeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::GenerationMismatch {
                app_id,
                expected,
                actual,
            } => write!(
                f,
                "AXP app `{app_id}` generation mismatch: expected {expected}, actual {}",
                actual
                    .map(|g| g.to_string())
                    .unwrap_or_else(|| "none".to_string())
            ),
            Self::NotRegistered(app_id) => {
                write!(f, "AXP Native app `{app_id}` is not registered")
            }
            Self::Transport(err) => write!(f, "{err}"),
        }
    }
}

impl std::error::Error for GenerationInvokeError {}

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

struct RegisteredClient {
    client: Arc<dyn AxpNativeClient>,
    generation: u64,
}

struct CacheEntry {
    generation: u64,
    capabilities: Vec<AxpCapabilityDescriptor>,
    fetched_at: Option<Instant>,
    consecutive_failures: u32,
    next_retry_at: Option<Instant>,
}

/// Thread-safe registry of outbound [`AxpNativeClient`] adapters keyed by `app_id`,
/// with registration generations, bounded concurrent capability discovery,
/// stale-while-revalidate caching, negative exponential backoff, and in-flight dedup.
///
/// Lock order invariant: always acquire `clients` -> `cache` -> `in_flight` (never reverse).
pub struct AxpNativeRegistry {
    clients: RwLock<HashMap<String, RegisteredClient>>,
    cache: RwLock<HashMap<String, CacheEntry>>,
    in_flight: Mutex<HashSet<(String, u64)>>,
    next_generation: AtomicU64,
    discovery_concurrency: usize,
    discovery_timeout: Duration,
    cache_ttl: Duration,
    backoff_base: Duration,
    backoff_max: Duration,
}

impl Default for AxpNativeRegistry {
    fn default() -> Self {
        Self::new()
    }
}

struct InFlightBatchGuard {
    registry: Arc<AxpNativeRegistry>,
    keys: Vec<(String, u64)>,
}

impl Drop for InFlightBatchGuard {
    fn drop(&mut self) {
        let mut inflight = self
            .registry
            .in_flight
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        for pair in self.keys.drain(..) {
            inflight.remove(&pair);
        }
    }
}

struct InFlightSingleGuard<'a> {
    registry: &'a AxpNativeRegistry,
    key: (String, u64),
}

impl Drop for InFlightSingleGuard<'_> {
    fn drop(&mut self) {
        let mut inflight = self
            .registry
            .in_flight
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        inflight.remove(&self.key);
    }
}

impl AxpNativeRegistry {
    #[must_use]
    pub fn new() -> Self {
        Self {
            clients: RwLock::new(HashMap::new()),
            cache: RwLock::new(HashMap::new()),
            in_flight: Mutex::new(HashSet::new()),
            next_generation: AtomicU64::new(0),
            discovery_concurrency: DEFAULT_DISCOVERY_CONCURRENCY,
            discovery_timeout: DEFAULT_DISCOVERY_TIMEOUT,
            cache_ttl: DEFAULT_CAPABILITY_CACHE_TTL,
            backoff_base: DEFAULT_NEGATIVE_BACKOFF_BASE,
            backoff_max: DEFAULT_NEGATIVE_BACKOFF_MAX,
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

    /// Overrides negative-cache exponential backoff base and cap durations.
    #[must_use]
    pub fn with_backoff(mut self, base: Duration, max: Duration) -> Self {
        self.backoff_base = base;
        self.backoff_max = max.max(base);
        self
    }

    /// Registers `client` with a new monotonic registration generation and clears
    /// any previous cache entry for its `app_id` atomically under lock order `clients -> cache`.
    pub fn register(&self, client: Arc<dyn AxpNativeClient>) -> u64 {
        let key = client.app_id().trim().to_ascii_lowercase();
        if key.is_empty() {
            return 0;
        }
        let generation = self.next_generation.fetch_add(1, Ordering::AcqRel) + 1;
        let mut clients = self.clients.write().unwrap_or_else(|e| e.into_inner());
        let mut cache = self.cache.write().unwrap_or_else(|e| e.into_inner());
        clients.insert(key.clone(), RegisteredClient { client, generation });
        cache.remove(&key);
        generation
    }

    /// Unregisters `app_id` and removes its cache entry atomically under lock order `clients -> cache`.
    pub fn unregister(&self, app_id: &str) -> bool {
        let key = app_id.trim().to_ascii_lowercase();
        let mut clients = self.clients.write().unwrap_or_else(|e| e.into_inner());
        let mut cache = self.cache.write().unwrap_or_else(|e| e.into_inner());
        let removed = clients.remove(&key).is_some();
        cache.remove(&key);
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

    /// Returns the monotonic registration generation currently bound to `app_id`.
    #[must_use]
    pub fn app_generation(&self, app_id: &str) -> Option<u64> {
        let key = app_id.trim().to_ascii_lowercase();
        let clients = self.clients.read().unwrap_or_else(|e| e.into_inner());
        clients.get(&key).map(|r| r.generation)
    }

    /// Snapshots `(normalized_app_id -> registration_gen)` for all registered apps.
    #[must_use]
    pub fn snapshot_generations(&self) -> HashMap<String, u64> {
        let clients = self.clients.read().unwrap_or_else(|e| e.into_inner());
        clients
            .iter()
            .map(|(k, r)| (k.clone(), r.generation))
            .collect()
    }

    /// Returns cached **fresh** (non-expired) capabilities for the current registration
    /// generation of `app_id`. Acquires `clients.read() -> cache.read()` atomically.
    #[must_use]
    pub fn cached_capabilities_for_app(
        &self,
        app_id: &str,
    ) -> Option<Vec<AxpCapabilityDescriptor>> {
        let key = app_id.trim().to_ascii_lowercase();
        let clients = self.clients.read().unwrap_or_else(|e| e.into_inner());
        let reg = clients.get(&key)?;
        let cache = self.cache.read().unwrap_or_else(|e| e.into_inner());
        let entry = cache.get(&key)?;
        if entry.generation == reg.generation
            && entry
                .fetched_at
                .is_some_and(|ts| ts.elapsed() < self.cache_ttl)
        {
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

    fn get_with_generation(&self, app_id: &str) -> Option<(String, Arc<dyn AxpNativeClient>, u64)> {
        let key = app_id.trim().to_ascii_lowercase();
        let guard = self.clients.read().unwrap_or_else(|e| e.into_inner());
        let reg = guard.get(&key)?;
        Some((key, Arc::clone(&reg.client), reg.generation))
    }

    fn snapshot_clients(&self) -> Vec<(String, Arc<dyn AxpNativeClient>, u64)> {
        let guard = self.clients.read().unwrap_or_else(|e| e.into_inner());
        guard
            .iter()
            .map(|(k, v)| (k.clone(), Arc::clone(&v.client), v.generation))
            .collect()
    }

    fn store_success_if_current(
        &self,
        key: &str,
        expected_gen: u64,
        capabilities: Vec<AxpCapabilityDescriptor>,
    ) -> bool {
        let clients = self.clients.read().unwrap_or_else(|e| e.into_inner());
        if clients.get(key).map(|r| r.generation) != Some(expected_gen) {
            return false;
        }
        let mut cache = self.cache.write().unwrap_or_else(|e| e.into_inner());
        cache.insert(
            key.to_string(),
            CacheEntry {
                generation: expected_gen,
                capabilities,
                fetched_at: Some(Instant::now()),
                consecutive_failures: 0,
                next_retry_at: None,
            },
        );
        true
    }

    fn compute_backoff(&self, consecutive_failures: u32) -> Duration {
        let exp = consecutive_failures.saturating_sub(1).min(16);
        let factor = 1u32 << exp;
        self.backoff_base
            .checked_mul(factor)
            .map(|d| d.min(self.backoff_max))
            .unwrap_or(self.backoff_max)
    }

    fn store_failure_if_current(&self, key: &str, expected_gen: u64) {
        let clients = self.clients.read().unwrap_or_else(|e| e.into_inner());
        if clients.get(key).map(|r| r.generation) != Some(expected_gen) {
            return;
        }
        let mut cache = self.cache.write().unwrap_or_else(|e| e.into_inner());
        let now = Instant::now();
        if let Some(entry) = cache.get_mut(key)
            && entry.generation == expected_gen
        {
            entry.consecutive_failures = entry.consecutive_failures.saturating_add(1);
            entry.next_retry_at = Some(now + self.compute_backoff(entry.consecutive_failures));
            return;
        }
        cache.insert(
            key.to_string(),
            CacheEntry {
                generation: expected_gen,
                capabilities: Vec::new(),
                fetched_at: None,
                consecutive_failures: 1,
                next_retry_at: Some(now + self.compute_backoff(1)),
            },
        );
    }

    async fn discover_clients_bounded(
        &self,
        clients: Vec<(String, Arc<dyn AxpNativeClient>, u64)>,
    ) -> DiscoveryReport {
        if clients.is_empty() {
            return DiscoveryReport::default();
        }
        let sem = Arc::new(Semaphore::new(self.discovery_concurrency.max(1)));
        let timeout = self.discovery_timeout;
        let mut join_set = JoinSet::new();

        for (key, client, generation) in clients {
            let sem = Arc::clone(&sem);
            join_set.spawn(async move {
                let Ok(_permit) = sem.acquire_owned().await else {
                    return (
                        key,
                        generation,
                        Err("discovery semaphore closed".to_string()),
                    );
                };
                match tokio::time::timeout(timeout, client.discover_capabilities()).await {
                    Ok(Ok(caps)) => (key, generation, Ok(caps)),
                    Ok(Err(err)) => (key, generation, Err(err.to_string())),
                    Err(_) => (
                        key,
                        generation,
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
                Ok((key, generation, Ok(caps))) => {
                    if self.store_success_if_current(&key, generation, caps.clone()) {
                        report.capabilities.extend(caps);
                    }
                }
                Ok((key, generation, Err(err))) => {
                    self.store_failure_if_current(&key, generation);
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

    /// Synchronous, zero-await capability snapshot for the planning critical path.
    ///
    /// Returns cached capabilities (fresh or stale-while-revalidate) for currently registered
    /// app generations, and spawns a deduplicated, backoff-aware bounded background refresh
    /// for any missing/expired endpoints.
    #[must_use]
    pub fn snapshot_capabilities_for_planning(self: &Arc<Self>) -> Vec<AxpCapabilityDescriptor> {
        let now = Instant::now();
        let mut capabilities = Vec::new();
        let mut candidates = Vec::new();

        {
            let clients = self.clients.read().unwrap_or_else(|e| e.into_inner());
            let cache = self.cache.read().unwrap_or_else(|e| e.into_inner());
            let mut inflight = self.in_flight.lock().unwrap_or_else(|e| e.into_inner());

            for (key, reg) in clients.iter() {
                let mut needs_refresh = true;
                if let Some(entry) = cache.get(key)
                    && entry.generation == reg.generation
                {
                    if !entry.capabilities.is_empty() {
                        capabilities.extend(entry.capabilities.iter().cloned());
                    }
                    let is_fresh = entry
                        .fetched_at
                        .is_some_and(|ts| now.saturating_duration_since(ts) < self.cache_ttl);
                    let in_backoff = entry.next_retry_at.is_some_and(|retry| now < retry);
                    needs_refresh = !is_fresh && !in_backoff;
                }
                if needs_refresh && inflight.insert((key.clone(), reg.generation)) {
                    candidates.push((key.clone(), Arc::clone(&reg.client), reg.generation));
                }
            }
        }

        if !candidates.is_empty() {
            let claimed_keys: Vec<(String, u64)> =
                candidates.iter().map(|(k, _, g)| (k.clone(), *g)).collect();
            if let Ok(handle) = tokio::runtime::Handle::try_current() {
                let reg = Arc::clone(self);
                let guard = InFlightBatchGuard {
                    registry: Arc::clone(self),
                    keys: claimed_keys,
                };
                handle.spawn(async move {
                    let _guard = guard;
                    let _ = reg.discover_clients_bounded(candidates).await;
                });
            } else {
                let mut inflight = self.in_flight.lock().unwrap_or_else(|e| e.into_inner());
                for pair in claimed_keys {
                    inflight.remove(&pair);
                }
            }
        }

        sort_capabilities(&mut capabilities);
        capabilities
    }

    /// Triggers a non-blocking, deduplicated background refresh for stale/missing apps.
    pub fn trigger_background_refresh(self: &Arc<Self>) {
        let _ = self.snapshot_capabilities_for_planning();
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
    /// only missing or expired entries (respecting negative backoff).
    pub async fn discover_all_cached(&self) -> Vec<AxpCapabilityDescriptor> {
        let now = Instant::now();
        let mut capabilities = Vec::new();
        let mut stale = Vec::new();

        {
            let clients = self.clients.read().unwrap_or_else(|e| e.into_inner());
            let cache = self.cache.read().unwrap_or_else(|e| e.into_inner());
            for (key, reg) in clients.iter() {
                if let Some(entry) = cache.get(key)
                    && entry.generation == reg.generation
                {
                    let is_fresh = entry
                        .fetched_at
                        .is_some_and(|ts| now.saturating_duration_since(ts) < self.cache_ttl);
                    if is_fresh {
                        capabilities.extend(entry.capabilities.iter().cloned());
                        continue;
                    }
                    if entry.next_retry_at.is_some_and(|retry| now < retry) {
                        continue;
                    }
                }
                stale.push((key.clone(), Arc::clone(&reg.client), reg.generation));
            }
        }

        if !stale.is_empty() {
            let report = self.discover_clients_bounded(stale).await;
            capabilities.extend(report.capabilities);
        }
        sort_capabilities(&mut capabilities);
        capabilities
    }

    /// Performs targeted, timeout-bounded capability discovery for one registered app,
    /// updating the cache only if the app's registration generation has not changed.
    pub async fn refresh_app(&self, app_id: &str) -> GlideResult<Vec<AxpCapabilityDescriptor>> {
        let Some((key, client, generation)) = self.get_with_generation(app_id) else {
            return Err(GlideError::InvalidInput(format!(
                "AXP Native app `{app_id}` is not registered"
            )));
        };
        let _guard = {
            let mut inflight = self.in_flight.lock().unwrap_or_else(|e| e.into_inner());
            inflight.insert((key.clone(), generation));
            InFlightSingleGuard {
                registry: self,
                key: (key.clone(), generation),
            }
        };
        let caps = match tokio::time::timeout(
            self.discovery_timeout,
            client.discover_capabilities(),
        )
        .await
        {
            Ok(Ok(caps)) => caps,
            Ok(Err(err)) => {
                self.store_failure_if_current(&key, generation);
                return Err(err);
            }
            Err(_) => {
                self.store_failure_if_current(&key, generation);
                return Err(GlideError::Provider(format!(
                    "AXP discovery for `{app_id}` timed out after {}ms",
                    self.discovery_timeout.as_millis()
                )));
            }
        };
        let _ = self.store_success_if_current(&key, generation, caps.clone());
        Ok(caps)
    }

    pub async fn discover_for_app(
        &self,
        app_id: &str,
    ) -> GlideResult<Vec<AxpCapabilityDescriptor>> {
        self.refresh_app(app_id).await
    }

    pub async fn invoke(
        &self,
        app_id: &str,
        capability: &str,
        operation: &str,
        params: serde_json::Value,
    ) -> GlideResult<AxpInvokeResult> {
        let Some((_key, client, _gen)) = self.get_with_generation(app_id) else {
            return Err(GlideError::InvalidInput(format!(
                "AXP Native app `{app_id}` is not registered"
            )));
        };
        client.invoke(capability, operation, params).await
    }

    /// Invokes an operation strictly on the client instance bound to `expected_generation`.
    ///
    /// Verifies registration and generation under a single `clients.read()` acquisition
    /// and clones that exact `Arc<dyn AxpNativeClient>` before dropping the lock, so a
    /// replacement app registered concurrently never receives the call.
    pub async fn invoke_for_generation(
        &self,
        app_id: &str,
        expected_generation: u64,
        capability: &str,
        operation: &str,
        params: serde_json::Value,
    ) -> Result<AxpInvokeResult, GenerationInvokeError> {
        let key = app_id.trim().to_ascii_lowercase();
        let client = {
            let guard = self.clients.read().unwrap_or_else(|e| e.into_inner());
            let Some(reg) = guard.get(&key) else {
                return Err(GenerationInvokeError::NotRegistered(app_id.to_string()));
            };
            if reg.generation != expected_generation {
                return Err(GenerationInvokeError::GenerationMismatch {
                    app_id: app_id.to_string(),
                    expected: expected_generation,
                    actual: Some(reg.generation),
                });
            }
            Arc::clone(&reg.client)
        };
        client
            .invoke(capability, operation, params)
            .await
            .map_err(GenerationInvokeError::Transport)
    }

    /// Classifies the [`EffectClass`] for an outbound AXP Native operation.
    ///
    /// Returns [`EffectClass::from_descriptor`] **only** when a fresh (non-expired)
    /// cached descriptor matches `(capability, operation)` for the current registration
    /// generation. Missing, expired, or unregistered operations return [`EffectClass::Unknown`].
    #[must_use]
    pub fn effect_class_for_axp(
        &self,
        app_id: &str,
        capability: &str,
        operation: &str,
    ) -> EffectClass {
        let norm_app = app_id.trim().to_ascii_lowercase();
        let norm_cap = capability.trim().to_ascii_lowercase();
        let norm_op = operation.trim().to_ascii_lowercase();

        if let Some(caps) = self.cached_capabilities_for_app(&norm_app)
            && let Some(desc) = caps.iter().find(|c| {
                c.capability.trim().eq_ignore_ascii_case(&norm_cap)
                    && c.operation.trim().eq_ignore_ascii_case(&norm_op)
            })
        {
            return EffectClass::from_descriptor(desc);
        }

        EffectClass::Unknown
    }

    /// Classifies the lock requirement for an outbound AXP Native operation using
    /// [`Self::effect_class_for_axp`] as the single source of truth.
    #[must_use]
    pub fn resource_requirement_for_axp(
        &self,
        app_id: &str,
        capability: &str,
        operation: &str,
    ) -> ResourceRequirement {
        let norm_app = app_id.trim().to_ascii_lowercase();
        match self.effect_class_for_axp(&norm_app, capability, operation) {
            EffectClass::ReadOnly => ResourceRequirement::AppShared(norm_app),
            EffectClass::Mutating | EffectClass::Destructive | EffectClass::Unknown => {
                ResourceRequirement::AppExclusive(norm_app)
            }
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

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

        let reg_gen = reg.register(Arc::new(MockAxpClient::new(
            "Notes",
            vec![sample_cap("notes", "list_dir", true, false)],
            ok_result(),
        )));
        assert!(reg_gen > 0);
        assert_eq!(reg.app_generation("notes"), Some(reg_gen));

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
        assert_eq!(reg.app_generation("notes"), None);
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
    async fn unknown_read_prefixed_op_gets_exclusive_resource() {
        let reg = AxpNativeRegistry::new().with_discovery_config(
            4,
            Duration::from_secs(1),
            Duration::from_millis(50),
        );

        // Uncached read-prefixed operations MUST conservatively get AppExclusive.
        assert_eq!(
            reg.resource_requirement_for_axp("billing", "invoices", "get_next_invoice_number"),
            ResourceRequirement::AppExclusive("billing".into())
        );
        assert_eq!(
            reg.resource_requirement_for_axp("auth", "sessions", "get_or_create_session"),
            ResourceRequirement::AppExclusive("auth".into())
        );

        reg.register(Arc::new(MockAxpClient::new(
            "notes",
            vec![
                sample_cap("notes", "fetch_summary", true, false),
                sample_cap("notes", "get_and_wipe", true, true),
            ],
            ok_result(),
        )));
        let _ = reg.discover_all().await;

        // Fresh verified read_only && !destructive descriptor gets AppShared.
        assert_eq!(
            reg.resource_requirement_for_axp("Notes", "files", "fetch_summary"),
            ResourceRequirement::AppShared("notes".into())
        );
        // Destructive descriptor gets AppExclusive.
        assert_eq!(
            reg.resource_requirement_for_axp("notes", "files", "get_and_wipe"),
            ResourceRequirement::AppExclusive("notes".into())
        );
        // Expired cache degrades conservatively to AppExclusive.
        tokio::time::sleep(Duration::from_millis(70)).await;
        assert_eq!(
            reg.resource_requirement_for_axp("notes", "files", "fetch_summary"),
            ResourceRequirement::AppExclusive("notes".into())
        );
    }

    #[tokio::test]
    async fn app_restart_generation_discards_stale_in_flight_discovery() {
        let reg = Arc::new(AxpNativeRegistry::new());
        let mut instance_a = MockAxpClient::new(
            "notes",
            vec![sample_cap("notes", "stale_from_a", true, false)],
            ok_result(),
        );
        instance_a.delay = Duration::from_millis(120);

        let instance_b = MockAxpClient::new(
            "notes",
            vec![sample_cap("notes", "fresh_from_b", true, false)],
            ok_result(),
        );

        let gen_a = reg.register(Arc::new(instance_a));
        let reg_bg = Arc::clone(&reg);
        let stale_task = tokio::spawn(async move { reg_bg.discover_for_app("notes").await });

        // Wait briefly so A's discovery is in flight, then restart with instance B.
        tokio::time::sleep(Duration::from_millis(25)).await;
        let gen_b = reg.register(Arc::new(instance_b));
        assert!(gen_b > gen_a);

        let _ = stale_task.await.expect("stale task join");

        // Instance A's stale result must NOT have populated instance B's cache.
        assert!(reg.cached_capabilities_for_app("notes").is_none());

        // Discovering now captures instance B's descriptors.
        let fresh = reg.refresh_app("notes").await.expect("refresh b");
        assert_eq!(fresh.len(), 1);
        assert_eq!(fresh[0].operation, "fresh_from_b");
    }

    #[tokio::test]
    async fn twenty_unavailable_endpoints_keep_planning_snapshot_instant() {
        let reg = Arc::new(
            AxpNativeRegistry::new()
                .with_discovery_config(8, Duration::from_millis(250), Duration::from_secs(30))
                .with_backoff(Duration::from_secs(5), Duration::from_secs(60)),
        );

        reg.register(Arc::new(MockAxpClient::new(
            "warm-app",
            vec![sample_cap("warm-app", "list_items", true, false)],
            ok_result(),
        )));
        let _ = reg.refresh_app("warm-app").await.expect("warm discovery");

        let dead_calls = Arc::new(AtomicUsize::new(0));
        for i in 0..20 {
            let mut dead = MockAxpClient::new(&format!("dead-{i}"), vec![], ok_result());
            dead.delay = Duration::from_millis(100);
            dead.fail_msg = Some("unreachable".into());
            dead.discover_calls = Arc::clone(&dead_calls);
            reg.register(Arc::new(dead));
        }

        // First call returns warm capabilities instantly without blocking on dead endpoints.
        let t0 = Instant::now();
        let snap1 = reg.snapshot_capabilities_for_planning();
        let elapsed1 = t0.elapsed();
        assert!(elapsed1 < Duration::from_millis(50), "elapsed={elapsed1:?}");
        assert_eq!(snap1.len(), 1);
        assert_eq!(snap1[0].app_id, "warm-app");

        // Second immediate call deduplicates in-flight probes and still returns instantaneously.
        let snap2 = reg.snapshot_capabilities_for_planning();
        assert_eq!(snap2.len(), 1);

        // Wait for background sweep to finish and populate negative backoff entries.
        tokio::time::sleep(Duration::from_millis(450)).await;
        let calls_after_first_sweep = dead_calls.load(Ordering::SeqCst);
        assert_eq!(calls_after_first_sweep, 20);

        // Negative backoff suppresses immediate re-probing.
        let _ = reg.snapshot_capabilities_for_planning();
        tokio::time::sleep(Duration::from_millis(60)).await;
        assert_eq!(dead_calls.load(Ordering::SeqCst), calls_after_first_sweep);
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

    #[tokio::test]
    async fn effect_class_and_resource_requirement_agree_strictly() {
        let reg = AxpNativeRegistry::new().with_discovery_config(
            4,
            Duration::from_secs(1),
            Duration::from_millis(50),
        );
        assert_eq!(
            reg.effect_class_for_axp("notes", "files", "get_note"),
            EffectClass::Unknown
        );
        assert_eq!(
            reg.resource_requirement_for_axp("notes", "files", "get_note"),
            ResourceRequirement::AppExclusive("notes".into())
        );

        let reg_gen = reg.register(Arc::new(MockAxpClient::new(
            "Notes",
            vec![
                sample_cap("notes", "get_note", true, false),
                sample_cap("notes", "update_note", false, false),
                sample_cap("notes", "wipe_notes", true, true),
            ],
            ok_result(),
        )));
        let gens = reg.snapshot_generations();
        assert_eq!(gens.get("notes"), Some(&reg_gen));

        let _ = reg.discover_all().await;
        assert_eq!(
            reg.effect_class_for_axp("notes", "files", "get_note"),
            EffectClass::ReadOnly
        );
        assert_eq!(
            reg.resource_requirement_for_axp("notes", "files", "get_note"),
            ResourceRequirement::AppShared("notes".into())
        );
        assert_eq!(
            reg.effect_class_for_axp("notes", "files", "update_note"),
            EffectClass::Mutating
        );
        assert_eq!(
            reg.resource_requirement_for_axp("notes", "files", "update_note"),
            ResourceRequirement::AppExclusive("notes".into())
        );
        assert_eq!(
            reg.effect_class_for_axp("notes", "files", "wipe_notes"),
            EffectClass::Destructive
        );
        assert_eq!(
            reg.resource_requirement_for_axp("notes", "files", "wipe_notes"),
            ResourceRequirement::AppExclusive("notes".into())
        );

        tokio::time::sleep(Duration::from_millis(70)).await;
        assert_eq!(
            reg.effect_class_for_axp("notes", "files", "get_note"),
            EffectClass::Unknown
        );
        assert_eq!(
            reg.resource_requirement_for_axp("notes", "files", "get_note"),
            ResourceRequirement::AppExclusive("notes".into())
        );
    }

    #[tokio::test]
    async fn invoke_for_generation_rejects_replacement_with_zero_calls() {
        struct CountingAxpClient {
            id: String,
            calls: Arc<AtomicUsize>,
        }
        impl AxpNativeClient for CountingAxpClient {
            fn app_id(&self) -> &str {
                &self.id
            }
            fn discover_capabilities(
                &self,
            ) -> axp_cu::BoxFuture<'_, GlideResult<Vec<AxpCapabilityDescriptor>>> {
                Box::pin(async { Ok(vec![]) })
            }
            fn invoke(
                &self,
                _capability: &str,
                _operation: &str,
                _params: serde_json::Value,
            ) -> axp_cu::BoxFuture<'_, GlideResult<AxpInvokeResult>> {
                self.calls.fetch_add(1, Ordering::SeqCst);
                Box::pin(async { Ok(ok_result()) })
            }
        }

        let reg = AxpNativeRegistry::new();
        let calls_a = Arc::new(AtomicUsize::new(0));
        let calls_b = Arc::new(AtomicUsize::new(0));
        let gen_a = reg.register(Arc::new(CountingAxpClient {
            id: "notes".into(),
            calls: Arc::clone(&calls_a),
        }));
        let gen_b = reg.register(Arc::new(CountingAxpClient {
            id: "notes".into(),
            calls: Arc::clone(&calls_b),
        }));
        assert!(gen_b > gen_a);

        // Stale gen_a call must fail with GenerationMismatch and ZERO calls to instance B.
        let err = reg
            .invoke_for_generation("notes", gen_a, "files", "list_dir", serde_json::json!({}))
            .await
            .expect_err("stale generation must fail");
        assert!(matches!(
            err,
            GenerationInvokeError::GenerationMismatch {
                expected,
                actual: Some(actual),
                ..
            } if expected == gen_a && actual == gen_b
        ));
        assert_eq!(calls_a.load(Ordering::SeqCst), 0);
        assert_eq!(calls_b.load(Ordering::SeqCst), 0);

        // Current gen_b succeeds.
        let ok = reg
            .invoke_for_generation("notes", gen_b, "files", "list_dir", serde_json::json!({}))
            .await
            .expect("current generation succeeds");
        assert!(ok.ok);
        assert_eq!(calls_b.load(Ordering::SeqCst), 1);

        // Unregistered app returns NotRegistered.
        let missing = reg
            .invoke_for_generation("missing", 1, "files", "list_dir", serde_json::json!({}))
            .await
            .expect_err("missing app must fail");
        assert!(matches!(missing, GenerationInvokeError::NotRegistered(_)));
    }
}
