//! Smart Turn v3 model resolution, SHA-256 verified installation, and cached loader.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};

use gliderun_types::{GlideError, GlideResult};

/// Release asset URL for the FP16 Safetensors Smart Turn v3.2 checkpoint.
pub const SMART_TURN_MODEL_URL: &str =
    "https://github.com/ml-rust/gliderun/releases/download/models-v1/smart-turn-v3.2.safetensors";

/// Filename of the installed Smart Turn v3.2 checkpoint.
pub const SMART_TURN_MODEL_FILENAME: &str = "smart-turn-v3.2.safetensors";

/// Expected lowercase SHA-256 digest for `smart-turn-v3.2.safetensors`.
pub const SMART_TURN_MODEL_SHA256: &str =
    "cbaed279df6310db4150a37d5e6042aa6cae8b925dda5e6421ad9d8dd6f0a160";

/// Optional environment variable overriding the Smart Turn model file or directory path.
pub const SMART_TURN_ENV_VAR: &str = "GLIDERUN_SMART_TURN_MODEL";

/// Availability and path status for the local Smart Turn v3 checkpoint.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SmartTurnStatus {
    pub installed: bool,
    pub feature_enabled: bool,
    pub path: Option<String>,
    pub default_path: String,
    pub detail: String,
}

/// Feature-independent turn-end prediction produced by [`SharedSmartTurn`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SmartTurnPrediction {
    pub probability: f32,
    pub complete: bool,
}

/// Returns the default Smart Turn v3 model directory:
/// `<local_data_dir>/gliderun/voice/smart-turn`.
pub fn default_smart_turn_dir() -> GlideResult<PathBuf> {
    #[cfg(windows)]
    {
        if let Ok(local_app_data) = std::env::var("LOCALAPPDATA") {
            let trimmed = local_app_data.trim();
            if !trimmed.is_empty() {
                return Ok(PathBuf::from(trimmed)
                    .join("gliderun")
                    .join("voice")
                    .join("smart-turn"));
            }
        }
        if let Ok(user_profile) = std::env::var("USERPROFILE") {
            let trimmed = user_profile.trim();
            if !trimmed.is_empty() {
                return Ok(PathBuf::from(trimmed)
                    .join(".local")
                    .join("share")
                    .join("gliderun")
                    .join("voice")
                    .join("smart-turn"));
            }
        }
    }
    #[cfg(not(windows))]
    {
        if let Ok(xdg_data_home) = std::env::var("XDG_DATA_HOME") {
            let trimmed = xdg_data_home.trim();
            if !trimmed.is_empty() {
                return Ok(PathBuf::from(trimmed)
                    .join("gliderun")
                    .join("voice")
                    .join("smart-turn"));
            }
        }
        if let Ok(home) = std::env::var("HOME") {
            let trimmed = home.trim();
            if !trimmed.is_empty() {
                return Ok(PathBuf::from(trimmed)
                    .join(".local")
                    .join("share")
                    .join("gliderun")
                    .join("voice")
                    .join("smart-turn"));
            }
        }
    }
    Err(GlideError::InvalidInput(
        "could not determine default Smart Turn model directory".into(),
    ))
}

/// Returns the default Smart Turn v3 `.safetensors` file path:
/// `<local_data_dir>/gliderun/voice/smart-turn/smart-turn-v3.2.safetensors`.
pub fn default_smart_turn_path() -> GlideResult<PathBuf> {
    default_smart_turn_dir().map(|dir| dir.join(SMART_TURN_MODEL_FILENAME))
}

fn resolve_smart_turn_in_path(path: &Path) -> Option<PathBuf> {
    if path.is_file() {
        return Some(path.to_path_buf());
    }
    if path.is_dir() {
        let candidate = path.join(SMART_TURN_MODEL_FILENAME);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

/// Resolves an installed Smart Turn v3 `.safetensors` file, checking
/// `GLIDERUN_SMART_TURN_MODEL` first and then [`default_smart_turn_path`].
pub fn resolve_smart_turn_path() -> Option<PathBuf> {
    if let Ok(raw) = std::env::var(SMART_TURN_ENV_VAR) {
        let trimmed = raw.trim();
        if !trimmed.is_empty()
            && let Some(found) = resolve_smart_turn_in_path(Path::new(trimmed))
        {
            return Some(found);
        }
    }
    default_smart_turn_path().ok().filter(|p| p.is_file())
}

/// Returns `true` if a Smart Turn v3 checkpoint file is available locally.
pub fn has_smart_turn_model() -> bool {
    resolve_smart_turn_path().is_some()
}

/// Returns current Smart Turn v3 installation and runtime feature status.
pub fn smart_turn_status() -> SmartTurnStatus {
    let feature_enabled = cfg!(feature = "plugin-voice-smart-turn");
    let default_path = default_smart_turn_path()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|_| {
            format!("~/.local/share/gliderun/voice/smart-turn/{SMART_TURN_MODEL_FILENAME}")
        });

    match resolve_smart_turn_path() {
        Some(path) => {
            let path_str = path.display().to_string();
            let detail = if feature_enabled {
                format!("ready ({path_str})")
            } else {
                format!(
                    "model installed at {path_str} (build with `plugin-voice-smart-turn` to enable)"
                )
            };
            SmartTurnStatus {
                installed: true,
                feature_enabled,
                path: Some(path_str),
                default_path,
                detail,
            }
        }
        None => SmartTurnStatus {
            installed: false,
            feature_enabled,
            path: None,
            default_path: default_path.clone(),
            detail: format!(
                "not installed — expected at {default_path}; run `gliderun smart-turn install`"
            ),
        },
    }
}

/// Downloads `smart-turn-v3.2.safetensors` from `models-v1` into `target_dir` (or
/// [`default_smart_turn_dir`] when `None`), verifies its SHA-256 checksum, and
/// atomically installs it. Returns the installed file path.
pub async fn install_smart_turn(target_dir: Option<&Path>) -> GlideResult<PathBuf> {
    use sha2::{Digest, Sha256};
    use std::sync::atomic::{AtomicU64, Ordering};

    static STAGING_SEQ: AtomicU64 = AtomicU64::new(0);

    let (install_dir, dest_path) = match target_dir {
        Some(p)
            if p.extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("safetensors")) =>
        {
            let parent = p
                .parent()
                .filter(|d| !d.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new("."))
                .to_path_buf();
            (parent, p.to_path_buf())
        }
        Some(p) => (p.to_path_buf(), p.join(SMART_TURN_MODEL_FILENAME)),
        None => {
            let dir = default_smart_turn_dir()?;
            let dest = dir.join(SMART_TURN_MODEL_FILENAME);
            (dir, dest)
        }
    };

    let seq = STAGING_SEQ.fetch_add(1, Ordering::Relaxed);
    let staging_parent = install_dir.parent().unwrap_or(&install_dir);
    let staging = staging_parent.join(format!(
        ".smart-turn-staging-{}-{}",
        std::process::id(),
        seq
    ));
    std::fs::create_dir_all(&staging).map_err(|err| {
        GlideError::Provider(format!(
            "failed to create Smart Turn staging directory {}: {err}",
            staging.display()
        ))
    })?;

    let result: GlideResult<()> = async {
        let client = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(120))
            .build()
            .map_err(|err| GlideError::Provider(format!("failed to build HTTP client: {err}")))?;

        let resp = client.get(SMART_TURN_MODEL_URL).send().await.map_err(|err| {
            GlideError::Provider(format!("failed to download {SMART_TURN_MODEL_URL}: {err}"))
        })?;
        if !resp.status().is_success() {
            return Err(GlideError::Provider(format!(
                "download failed for {SMART_TURN_MODEL_URL}: HTTP {}",
                resp.status()
            )));
        }
        let bytes = resp.bytes().await.map_err(|err| {
            GlideError::Provider(format!(
                "failed to read response body from {SMART_TURN_MODEL_URL}: {err}"
            ))
        })?;
        if bytes.is_empty() {
            return Err(GlideError::Provider(format!(
                "downloaded empty response body from {SMART_TURN_MODEL_URL}"
            )));
        }

        let actual_sha256: String = Sha256::digest(&bytes)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        if actual_sha256 != SMART_TURN_MODEL_SHA256 {
            return Err(GlideError::Provider(format!(
                "SHA-256 checksum mismatch for {SMART_TURN_MODEL_FILENAME}: expected {SMART_TURN_MODEL_SHA256}, got {actual_sha256}"
            )));
        }

        let stg_path = staging.join(SMART_TURN_MODEL_FILENAME);
        std::fs::write(&stg_path, &bytes).map_err(|err| {
            GlideError::Provider(format!(
                "failed to write temporary file {}: {err}",
                stg_path.display()
            ))
        })?;

        std::fs::create_dir_all(&install_dir).map_err(|err| {
            GlideError::Provider(format!(
                "failed to create Smart Turn directory {}: {err}",
                install_dir.display()
            ))
        })?;

        #[cfg(windows)]
        if dest_path.exists() {
            let _ = std::fs::remove_file(&dest_path);
        }
        std::fs::rename(&stg_path, &dest_path).map_err(|err| {
            GlideError::Provider(format!(
                "failed to move {} to {}: {err}",
                stg_path.display(),
                dest_path.display()
            ))
        })?;

        Ok(())
    }
    .await;

    let _ = std::fs::remove_dir_all(&staging);
    result?;
    Ok(dest_path)
}

#[derive(Default)]
struct SharedSmartTurnInner {
    #[cfg(feature = "plugin-voice-smart-turn")]
    detector: Option<Arc<axp_cu_plugin_voice::SmartTurnDetector>>,
    attempted_path: Option<PathBuf>,
    last_warning: Option<String>,
}

/// Thread-safe cached loader for [`axp_cu_plugin_voice::SmartTurnDetector`].
///
/// Gracefully returns `None` (plus an optional warning message) when the
/// `plugin-voice-smart-turn` feature is disabled, no checkpoint is installed,
/// or `wgpu`/backend initialization fails.
#[derive(Clone)]
pub struct SharedSmartTurn {
    inner: Arc<Mutex<SharedSmartTurnInner>>,
    #[cfg_attr(not(feature = "plugin-voice-smart-turn"), allow(dead_code))]
    threshold: f32,
    explicit_path: Option<Option<PathBuf>>,
}

impl Default for SharedSmartTurn {
    fn default() -> Self {
        Self::new()
    }
}

impl SharedSmartTurn {
    /// Creates a cached loader resolving the model path via [`resolve_smart_turn_path`].
    pub fn new() -> Self {
        Self {
            inner: Arc::new(Mutex::new(SharedSmartTurnInner::default())),
            threshold: 0.5,
            explicit_path: None,
        }
    }

    /// Creates a cached loader with a custom completion threshold in `[0.0, 1.0]`.
    pub fn with_threshold(threshold: f32) -> Self {
        Self {
            inner: Arc::new(Mutex::new(SharedSmartTurnInner::default())),
            threshold,
            explicit_path: None,
        }
    }

    /// Creates a cached loader pinned to a specific optional model path (or `None` to disable loading).
    pub fn with_path(path: Option<PathBuf>) -> Self {
        Self {
            inner: Arc::new(Mutex::new(SharedSmartTurnInner::default())),
            threshold: 0.5,
            explicit_path: Some(path),
        }
    }

    /// Clears any cached detector or cached load failure so the next call retries loading.
    pub fn invalidate(&self) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        #[cfg(feature = "plugin-voice-smart-turn")]
        {
            guard.detector = None;
        }
        guard.attempted_path = None;
        guard.last_warning = None;
    }

    fn resolve_target_path(&self) -> Option<PathBuf> {
        match &self.explicit_path {
            Some(path) => path.clone(),
            None => resolve_smart_turn_path(),
        }
    }

    /// Returns the cached `SmartTurnDetector` when available, or `(None, Some(warning))`
    /// if loading failed (e.g. `wgpu` backend error).
    #[cfg(feature = "plugin-voice-smart-turn")]
    pub fn get_or_load(
        &self,
    ) -> (
        Option<Arc<axp_cu_plugin_voice::SmartTurnDetector>>,
        Option<String>,
    ) {
        let Some(path) = self.resolve_target_path() else {
            let mut guard = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.detector = None;
            guard.attempted_path = None;
            guard.last_warning = None;
            return (None, None);
        };

        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.attempted_path.as_ref() == Some(&path) {
            return (guard.detector.clone(), guard.last_warning.clone());
        }

        let cfg = axp_cu_plugin_voice::SmartTurnConfig {
            threshold: self.threshold,
            ..axp_cu_plugin_voice::SmartTurnConfig::default()
        };
        match axp_cu_plugin_voice::SmartTurnDetector::load(&path, cfg) {
            Ok(det) => {
                let arc = Arc::new(det);
                guard.detector = Some(Arc::clone(&arc));
                guard.attempted_path = Some(path);
                guard.last_warning = None;
                (Some(arc), None)
            }
            Err(err) => {
                let warn = format!(
                    "smart-turn load failed for {} (falling back to VAD-only): {err}",
                    path.display()
                );
                guard.detector = None;
                guard.attempted_path = Some(path);
                guard.last_warning = Some(warn.clone());
                (None, Some(warn))
            }
        }
    }

    /// Runs Smart Turn v3 inference if loaded, gracefully returning `(None, Some(warning))`
    /// if loading or inference fails, or `(None, None)` if unavailable/disabled.
    pub fn predict_turn_end(
        &self,
        pcm_16k_mono: &[f32],
    ) -> (Option<SmartTurnPrediction>, Option<String>) {
        #[cfg(feature = "plugin-voice-smart-turn")]
        {
            let (detector, warning) = self.get_or_load();
            let Some(detector) = detector else {
                return (None, warning);
            };
            match detector.predict_turn_end(pcm_16k_mono) {
                Ok(pred) => (
                    Some(SmartTurnPrediction {
                        probability: pred.probability,
                        complete: pred.complete,
                    }),
                    None,
                ),
                Err(err) => (
                    None,
                    Some(format!(
                        "smart-turn inference failed (falling back to VAD-only): {err}"
                    )),
                ),
            }
        }
        #[cfg(not(feature = "plugin-voice-smart-turn"))]
        {
            let _ = pcm_16k_mono;
            let _ = self.resolve_target_path();
            (None, None)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_smart_turn_path_ends_with_expected_segments() {
        let path = default_smart_turn_path().expect("default_smart_turn_path");
        assert_eq!(
            path.file_name().and_then(|n| n.to_str()),
            Some(SMART_TURN_MODEL_FILENAME)
        );
        assert_eq!(
            path.parent()
                .and_then(|p| p.file_name())
                .and_then(|n| n.to_str()),
            Some("smart-turn")
        );
        assert_eq!(
            path.parent()
                .and_then(|p| p.parent())
                .and_then(|p| p.file_name())
                .and_then(|n| n.to_str()),
            Some("voice")
        );
    }

    #[test]
    fn shared_smart_turn_missing_path_returns_none_gracefully() {
        let missing = PathBuf::from("/nonexistent/gliderun-smart-turn-missing.safetensors");
        let shared = SharedSmartTurn::with_path(Some(missing));
        let (pred, warn) = shared.predict_turn_end(&[0.0f32; 1600]);
        assert!(pred.is_none());
        if cfg!(feature = "plugin-voice-smart-turn") {
            assert!(warn.is_some());
        } else {
            assert!(warn.is_none());
        }
    }

    #[test]
    fn shared_smart_turn_corrupt_file_returns_warning_without_panic() {
        let tmp = std::env::temp_dir().join(format!(
            "gliderun-smart-turn-corrupt-{}.safetensors",
            std::process::id()
        ));
        std::fs::write(&tmp, b"not-a-valid-safetensors-file").expect("write corrupt file");
        let shared = SharedSmartTurn::with_path(Some(tmp.clone()));
        let (pred, warn) = shared.predict_turn_end(&[0.0f32; 1600]);
        assert!(pred.is_none());
        if cfg!(feature = "plugin-voice-smart-turn") {
            assert!(
                warn.as_deref()
                    .is_some_and(|w| w.contains("smart-turn load failed")),
                "unexpected warning: {warn:?}"
            );
        }
        let _ = std::fs::remove_file(&tmp);
    }
}
