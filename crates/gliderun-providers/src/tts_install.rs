//! Local neural TTS model resolution, installation, and availability checks.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use tokio::io::AsyncWriteExt;

use gliderun_types::{GlideError, GlideResult};

/// Optional environment variable overriding the local neural TTS model file or directory path.
pub const TTS_MODEL_ENV_VAR: &str = "GLIDERUN_TTS_MODEL_PATH";

/// Supported local neural TTS model variants.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum TtsModelKind {
    Kokoro82m,
    VitsEn,
    VoxCpm2,
}

impl TtsModelKind {
    /// Parses a canonical model identifier (`"kokoro-82m"`, `"vits-en"`, `"voxcpm2"`).
    pub fn from_id(id: &str) -> Option<Self> {
        match id.trim().to_ascii_lowercase().as_str() {
            "kokoro-82m" => Some(Self::Kokoro82m),
            "vits-en" => Some(Self::VitsEn),
            "voxcpm2" => Some(Self::VoxCpm2),
            _ => None,
        }
    }

    /// Parses a loose model alias (`"kokoro"`, `"vits"`, `"voxcpm"`, etc.).
    pub fn from_str_loose(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "kokoro" | "kokoro-82m" | "kokoro82m" => Some(Self::Kokoro82m),
            "vits" | "vits-en" | "mms-tts-eng" | "mms" => Some(Self::VitsEn),
            "voxcpm" | "voxcpm2" | "voxcpm-2" | "voxcpm-0.5b" => Some(Self::VoxCpm2),
            _ => None,
        }
    }

    /// Canonical identifier.
    pub const fn id(self) -> &'static str {
        match self {
            Self::Kokoro82m => "kokoro-82m",
            Self::VitsEn => "vits-en",
            Self::VoxCpm2 => "voxcpm2",
        }
    }

    /// Human-readable model name.
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Kokoro82m => "Kokoro 82M",
            Self::VitsEn => "VITS English (MMS)",
            Self::VoxCpm2 => "VoxCPM2",
        }
    }

    /// Approximate download size label.
    pub const fn size_label(self) -> &'static str {
        match self {
            Self::Kokoro82m => "~327 MB",
            Self::VitsEn => "~145 MB",
            Self::VoxCpm2 => "~1.0 GB",
        }
    }

    /// Backend engine name matching `axp-cu-plugin-voice`.
    pub const fn engine_name(self) -> &'static str {
        match self {
            Self::Kokoro82m => "kokoro",
            Self::VitsEn => "vits",
            Self::VoxCpm2 => "voxcpm2",
        }
    }

    /// Default subdirectory name under [`default_tts_models_dir`].
    pub const fn subdir_name(self) -> &'static str {
        self.id()
    }

    /// Direct Hugging Face download URLs as `(relative_filename, url)` pairs.
    pub const fn download_files(self) -> &'static [(&'static str, &'static str)] {
        match self {
            Self::Kokoro82m => &[
                (
                    "config.json",
                    "https://huggingface.co/hexgrad/Kokoro-82M/resolve/main/config.json",
                ),
                (
                    "kokoro-v1_0.pth",
                    "https://huggingface.co/hexgrad/Kokoro-82M/resolve/main/kokoro-v1_0.pth",
                ),
                (
                    "voices/af_heart.pt",
                    "https://huggingface.co/hexgrad/Kokoro-82M/resolve/main/voices/af_heart.pt",
                ),
                (
                    "g2p/tagger/tagger.safetensors",
                    "https://huggingface.co/fs90/kokoro-g2p/resolve/main/tagger/tagger.safetensors",
                ),
                (
                    "g2p/tagger/tagger.json",
                    "https://huggingface.co/fs90/kokoro-g2p/resolve/main/tagger/tagger.json",
                ),
            ],
            Self::VitsEn => &[
                (
                    "config.json",
                    "https://huggingface.co/facebook/mms-tts-eng/resolve/main/config.json",
                ),
                (
                    "vocab.json",
                    "https://huggingface.co/facebook/mms-tts-eng/resolve/main/vocab.json",
                ),
                (
                    "tokenizer_config.json",
                    "https://huggingface.co/facebook/mms-tts-eng/resolve/main/tokenizer_config.json",
                ),
                (
                    "model.safetensors",
                    "https://huggingface.co/facebook/mms-tts-eng/resolve/main/model.safetensors",
                ),
            ],
            Self::VoxCpm2 => &[
                (
                    "config.json",
                    "https://huggingface.co/openbmb/VoxCPM-0.5B/resolve/main/config.json",
                ),
                (
                    "audiovae.pth",
                    "https://huggingface.co/openbmb/VoxCPM-0.5B/resolve/main/audiovae.pth",
                ),
                (
                    "tokenizer.json",
                    "https://huggingface.co/openbmb/VoxCPM-0.5B/resolve/main/tokenizer.json",
                ),
                (
                    "model.safetensors",
                    "https://huggingface.co/openbmb/VoxCPM-0.5B/resolve/main/model.safetensors",
                ),
            ],
        }
    }
}

/// Availability and path status for local neural TTS.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TtsStatus {
    pub compiled: bool,
    pub compiled_engines: Vec<String>,
    pub installed: bool,
    pub model_path: Option<String>,
    pub default_dir: String,
    pub detail: String,
}

/// Returns the list of TTS engine identifiers compiled into this binary.
pub fn compiled_tts_engines() -> Vec<String> {
    let mut engines = Vec::new();
    if cfg!(feature = "plugin-voice-kokoro") {
        engines.push("kokoro".to_string());
    }
    if cfg!(feature = "plugin-voice-tts") {
        engines.push("vits".to_string());
    }
    if cfg!(feature = "plugin-voice-voxcpm") {
        engines.push("voxcpm2".to_string());
    }
    engines
}

/// Returns the default local neural TTS models directory (`.../models/tts`).
pub fn default_tts_models_dir() -> PathBuf {
    #[cfg(windows)]
    {
        if let Ok(local_app_data) = std::env::var("LOCALAPPDATA") {
            let trimmed = local_app_data.trim();
            if !trimmed.is_empty() {
                return PathBuf::from(trimmed)
                    .join("gliderun")
                    .join("models")
                    .join("tts");
            }
        }
        if let Ok(user_profile) = std::env::var("USERPROFILE") {
            let trimmed = user_profile.trim();
            if !trimmed.is_empty() {
                return PathBuf::from(trimmed)
                    .join(".local")
                    .join("share")
                    .join("gliderun")
                    .join("models")
                    .join("tts");
            }
        }
        PathBuf::from("models").join("tts")
    }
    #[cfg(target_os = "macos")]
    {
        if let Ok(home) = std::env::var("HOME") {
            let trimmed = home.trim();
            if !trimmed.is_empty() {
                return PathBuf::from(trimmed)
                    .join("Library")
                    .join("Application Support")
                    .join("gliderun")
                    .join("models")
                    .join("tts");
            }
        }
        PathBuf::from("models").join("tts")
    }
    #[cfg(not(any(windows, target_os = "macos")))]
    {
        if let Ok(xdg) = std::env::var("XDG_DATA_HOME") {
            let trimmed = xdg.trim();
            if !trimmed.is_empty() {
                return PathBuf::from(trimmed)
                    .join("gliderun")
                    .join("models")
                    .join("tts");
            }
        }
        if let Ok(home) = std::env::var("HOME") {
            let trimmed = home.trim();
            if !trimmed.is_empty() {
                return PathBuf::from(trimmed)
                    .join(".local")
                    .join("share")
                    .join("gliderun")
                    .join("models")
                    .join("tts");
            }
        }
        PathBuf::from("models").join("tts")
    }
}

fn has_valid_json_object(path: &Path) -> bool {
    path.is_file()
        && std::fs::read(path)
            .ok()
            .and_then(|bytes| serde_json::from_slice::<serde_json::Value>(&bytes).ok())
            .is_some_and(|val| val.is_object())
}

fn has_any_file_in_dir(dir: &Path) -> bool {
    std::fs::read_dir(dir).ok().is_some_and(|mut entries| {
        entries.any(|entry| entry.ok().is_some_and(|e| e.path().is_file()))
    })
}

/// Detects the TTS engine layout at `path`, returning `"kokoro"`, `"vits"`, or `"voxcpm2"`.
///
/// - File with `.gguf` or `.tcf` extension -> `Some("voxcpm2")`.
/// - Kokoro dir: valid JSON object `config.json` + (`kokoro-v1_0.pth` or `model.safetensors`)
///   + `g2p/tagger/tagger.safetensors` + `g2p/tagger/tagger.json` + at least one file in `voices/`.
/// - VITS dir: valid JSON object `config.json` + `vocab.json` + `model.safetensors`.
/// - VoxCPM2 dir: (`audiovae.safetensors` or `audiovae.pth`) + `tokenizer.json`
///   + (`model.safetensors` or `pytorch_model.bin` or `model.safetensors.index.json`).
pub fn detect_tts_model_engine(path: &Path) -> Option<&'static str> {
    if path.is_file() {
        let is_vox_file = path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf") || ext.eq_ignore_ascii_case("tcf"));
        return is_vox_file.then_some("voxcpm2");
    }
    if !path.is_dir() {
        return None;
    }

    let has_config = has_valid_json_object(&path.join("config.json"));
    let has_model_safetensors = path.join("model.safetensors").is_file();

    let is_kokoro = has_config
        && (path.join("kokoro-v1_0.pth").is_file() || has_model_safetensors)
        && path.join("g2p/tagger/tagger.safetensors").is_file()
        && path.join("g2p/tagger/tagger.json").is_file()
        && has_any_file_in_dir(&path.join("voices"));
    if is_kokoro {
        return Some("kokoro");
    }

    let is_vits = has_config && path.join("vocab.json").is_file() && has_model_safetensors;
    if is_vits {
        return Some("vits");
    }

    let has_audiovae =
        path.join("audiovae.safetensors").is_file() || path.join("audiovae.pth").is_file();
    let has_vox_weights = has_model_safetensors
        || path.join("pytorch_model.bin").is_file()
        || path.join("model.safetensors.index.json").is_file();
    if has_audiovae && path.join("tokenizer.json").is_file() && has_vox_weights {
        return Some("voxcpm2");
    }

    None
}

/// Structural check matching `axp-cu-plugin-voice` TTS model layout.
pub fn has_tts_model(path: &Path) -> bool {
    detect_tts_model_engine(path).is_some()
}

fn normalize_engine_filter(engine: Option<&str>) -> Option<&'static str> {
    let raw = engine?.trim();
    if raw.is_empty() {
        return None;
    }
    match raw.to_ascii_lowercase().as_str() {
        "auto" | "axp-tts" | "system" | "" => None,
        "kokoro" | "kokoro-82m" | "kokoro82m" => Some("kokoro"),
        "vits" | "vits-en" | "mms-tts-eng" | "mms" => Some("vits"),
        "voxcpm" | "voxcpm2" | "voxcpm-2" | "voxcpm-0.5b" => Some("voxcpm2"),
        _ => Some(""),
    }
}

fn matches_engine(path: &Path, target_engine: Option<&str>) -> bool {
    let Some(detected) = detect_tts_model_engine(path) else {
        return false;
    };
    match target_engine {
        None => true,
        Some(expected) => detected == expected,
    }
}

fn resolve_tts_model_in_root_for_engine(
    root: &Path,
    target_engine: Option<&str>,
) -> Option<PathBuf> {
    if matches_engine(root, target_engine) {
        return Some(root.to_path_buf());
    }
    if !root.is_dir() {
        return None;
    }
    for subdir in [
        TtsModelKind::Kokoro82m.subdir_name(),
        TtsModelKind::VitsEn.subdir_name(),
        TtsModelKind::VoxCpm2.subdir_name(),
    ] {
        let candidate = root.join(subdir);
        if matches_engine(&candidate, target_engine) {
            return Some(candidate);
        }
    }
    let entries = std::fs::read_dir(root).ok()?;
    for entry in entries.flatten() {
        let candidate = entry.path();
        if matches_engine(&candidate, target_engine) {
            return Some(candidate);
        }
    }
    None
}

/// Resolves a local neural TTS model path matching `engine` (normalizing `"voxcpm"` -> `"voxcpm2"`,
/// `"auto"` / `None` -> any valid model), checking `GLIDERUN_TTS_MODEL_PATH` first and then
/// [`default_tts_models_dir`] (including known variant subdirectories).
pub fn resolve_tts_model_path_for_engine(engine: Option<&str>) -> Option<PathBuf> {
    let normalized = normalize_engine_filter(engine);
    if let Ok(raw) = std::env::var(TTS_MODEL_ENV_VAR) {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            let p = PathBuf::from(trimmed);
            if let Some(found) = resolve_tts_model_in_root_for_engine(&p, normalized) {
                return Some(found);
            }
        }
    }
    resolve_tts_model_in_root_for_engine(&default_tts_models_dir(), normalized)
}

/// Resolves a local neural TTS model path, checking `GLIDERUN_TTS_MODEL_PATH` first
/// and then [`default_tts_models_dir`] (including known variant subdirectories).
pub fn resolve_tts_model_path() -> Option<PathBuf> {
    resolve_tts_model_path_for_engine(None)
}

/// Returns current local neural TTS compilation and installation status.
pub fn tts_status() -> TtsStatus {
    let compiled_engines = compiled_tts_engines();
    let compiled = !compiled_engines.is_empty();
    let default_dir = default_tts_models_dir();
    let resolved = resolve_tts_model_path();
    let installed = resolved.is_some();
    let engines_label = if compiled_engines.is_empty() {
        "none".to_string()
    } else {
        compiled_engines.join("/")
    };
    let detail = if !compiled {
        "local neural TTS not compiled (enable plugin-voice-tts / plugin-voice-kokoro / plugin-voice-voxcpm)".to_string()
    } else if let Some(path) = &resolved {
        format!(
            "local neural TTS ({engines_label}) ready ({})",
            path.display()
        )
    } else {
        format!(
            "local neural TTS ({engines_label}) — Set {TTS_MODEL_ENV_VAR} or place a Kokoro/VITS/VoxCPM2 model in {}",
            default_dir.display()
        )
    };
    TtsStatus {
        compiled,
        compiled_engines,
        installed,
        model_path: resolved.map(|p| p.display().to_string()),
        default_dir: default_dir.display().to_string(),
        detail,
    }
}

/// Downloads the files for `kind` into `<dest_dir>/<subdir>` (or `<default_tts_models_dir>/<subdir>`
/// when `dest_dir` is `None`). Each file streams to a `.part` file, validates non-empty length,
/// and atomically renames into place.
pub async fn install_tts_models<F>(
    kind: TtsModelKind,
    dest_dir: Option<&Path>,
    mut progress_cb: F,
) -> GlideResult<PathBuf>
where
    F: FnMut(&str, u64, Option<u64>),
{
    let base_dir = dest_dir
        .map(PathBuf::from)
        .unwrap_or_else(default_tts_models_dir);
    let target_dir = base_dir.join(kind.subdir_name());
    tokio::fs::create_dir_all(&target_dir).await.map_err(|e| {
        GlideError::Provider(format!(
            "failed to create TTS model directory `{}`: {e}",
            target_dir.display()
        ))
    })?;

    let client = reqwest::Client::builder()
        .build()
        .map_err(|e| GlideError::Provider(format!("failed to create HTTP client: {e}")))?;

    for (filename, url) in kind.download_files() {
        let final_path = target_dir.join(filename);
        let part_path = target_dir.join(format!("{filename}.part"));
        if filename.contains('/')
            && let Some(parent) = final_path.parent()
        {
            tokio::fs::create_dir_all(parent).await.map_err(|e| {
                GlideError::Provider(format!(
                    "failed to create TTS model subdirectory `{}`: {e}",
                    parent.display()
                ))
            })?;
        }

        let mut resp = client
            .get(*url)
            .send()
            .await
            .map_err(|e| GlideError::Provider(format!("failed to download `{url}`: {e}")))?;
        if !resp.status().is_success() {
            return Err(GlideError::Provider(format!(
                "failed to download `{url}`: HTTP {}",
                resp.status()
            )));
        }

        let total = resp.content_length();
        let mut file = tokio::fs::File::create(&part_path).await.map_err(|e| {
            GlideError::Provider(format!(
                "failed to create temp file `{}`: {e}",
                part_path.display()
            ))
        })?;

        let mut downloaded: u64 = 0;
        while let Some(chunk) = resp.chunk().await.map_err(|e| {
            GlideError::Provider(format!("stream error downloading `{filename}`: {e}"))
        })? {
            file.write_all(&chunk).await.map_err(|e| {
                GlideError::Provider(format!(
                    "failed writing temp file `{}`: {e}",
                    part_path.display()
                ))
            })?;
            downloaded = downloaded.saturating_add(chunk.len() as u64);
            progress_cb(filename, downloaded, total);
        }
        file.flush().await.map_err(|e| {
            GlideError::Provider(format!(
                "failed flushing temp file `{}`: {e}",
                part_path.display()
            ))
        })?;
        drop(file);

        if downloaded == 0 {
            let _ = tokio::fs::remove_file(&part_path).await;
            return Err(GlideError::Provider(format!(
                "downloaded file `{filename}` from `{url}` was empty"
            )));
        }

        tokio::fs::rename(&part_path, &final_path)
            .await
            .map_err(|e| {
                GlideError::Provider(format!(
                    "failed to finalize `{}` -> `{}`: {e}",
                    part_path.display(),
                    final_path.display()
                ))
            })?;
    }

    Ok(target_dir)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(name: &str) -> PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "gliderun-tts-test-{name}-{}-{nanos}",
            std::process::id()
        ));
        let _ = std::fs::create_dir_all(&dir);
        dir
    }

    #[test]
    fn has_tts_model_rejects_empty_and_noise() {
        let dir = temp_dir("empty");
        assert!(!has_tts_model(&dir));
        let _ = std::fs::write(dir.join(".DS_Store"), b"noise");
        assert!(!has_tts_model(&dir));
        let _ = std::fs::write(dir.join("config.json"), b"not json");
        assert!(!has_tts_model(&dir));
        let _ = std::fs::write(dir.join("config.json"), b"[1,2,3]");
        assert!(!has_tts_model(&dir));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn has_tts_model_accepts_gguf_and_tcf() {
        let dir = temp_dir("files");
        let gguf = dir.join("model.gguf");
        let tcf = dir.join("voice.tcf");
        let other = dir.join("model.bin");
        let _ = std::fs::write(&gguf, b"x");
        let _ = std::fs::write(&tcf, b"x");
        let _ = std::fs::write(&other, b"x");
        assert!(has_tts_model(&gguf));
        assert!(has_tts_model(&tcf));
        assert!(!has_tts_model(&other));
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn write_complete_kokoro(dir: &Path) {
        let _ = std::fs::create_dir_all(dir.join("g2p").join("tagger"));
        let _ = std::fs::create_dir_all(dir.join("voices"));
        let _ = std::fs::write(dir.join("config.json"), br#"{"model":"kokoro"}"#);
        let _ = std::fs::write(dir.join("kokoro-v1_0.pth"), b"w");
        let _ = std::fs::write(dir.join("g2p/tagger/tagger.safetensors"), b"t");
        let _ = std::fs::write(dir.join("g2p/tagger/tagger.json"), b"{}");
        let _ = std::fs::write(dir.join("voices/af_heart.pt"), b"v");
    }

    fn write_complete_vits(dir: &Path) {
        let _ = std::fs::create_dir_all(dir);
        let _ = std::fs::write(dir.join("config.json"), br#"{"model":"vits"}"#);
        let _ = std::fs::write(dir.join("vocab.json"), b"{}");
        let _ = std::fs::write(dir.join("model.safetensors"), b"w");
    }

    fn write_complete_voxcpm2(dir: &Path) {
        let _ = std::fs::create_dir_all(dir);
        let _ = std::fs::write(dir.join("audiovae.pth"), b"a");
        let _ = std::fs::write(dir.join("tokenizer.json"), b"{}");
        let _ = std::fs::write(dir.join("model.safetensors"), b"w");
    }

    #[test]
    fn has_tts_model_requires_complete_layouts() {
        let bare_cfg = temp_dir("bare-cfg");
        let _ = std::fs::write(bare_cfg.join("config.json"), br#"{"model":"kokoro"}"#);
        assert!(!has_tts_model(&bare_cfg));
        assert_eq!(detect_tts_model_engine(&bare_cfg), None);
        let _ = std::fs::remove_dir_all(&bare_cfg);

        let kokoro_dir = temp_dir("kokoro-complete");
        write_complete_kokoro(&kokoro_dir);
        assert!(has_tts_model(&kokoro_dir));
        assert_eq!(detect_tts_model_engine(&kokoro_dir), Some("kokoro"));
        let _ = std::fs::remove_dir_all(&kokoro_dir);

        let vits_dir = temp_dir("vits-complete");
        write_complete_vits(&vits_dir);
        assert!(has_tts_model(&vits_dir));
        assert_eq!(detect_tts_model_engine(&vits_dir), Some("vits"));
        let _ = std::fs::remove_dir_all(&vits_dir);

        let vox_dir = temp_dir("vox-complete");
        write_complete_voxcpm2(&vox_dir);
        assert!(has_tts_model(&vox_dir));
        assert_eq!(detect_tts_model_engine(&vox_dir), Some("voxcpm2"));
        let _ = std::fs::remove_dir_all(&vox_dir);
    }

    #[test]
    fn resolve_tts_model_in_root_selects_requested_engine() {
        let parent = temp_dir("nested");
        let kokoro = parent.join("kokoro-82m");
        let vits = parent.join("vits-en");
        write_complete_kokoro(&kokoro);
        write_complete_vits(&vits);
        assert_eq!(
            resolve_tts_model_in_root_for_engine(&parent, None),
            Some(kokoro)
        );
        assert_eq!(
            resolve_tts_model_in_root_for_engine(&parent, Some("vits")),
            Some(vits)
        );
        assert_eq!(
            resolve_tts_model_in_root_for_engine(&parent, Some("voxcpm2")),
            None
        );
        let _ = std::fs::remove_dir_all(&parent);
    }

    #[test]
    fn model_kind_parsing() {
        assert_eq!(
            TtsModelKind::from_id("kokoro-82m"),
            Some(TtsModelKind::Kokoro82m)
        );
        assert_eq!(
            TtsModelKind::from_str_loose("kokoro"),
            Some(TtsModelKind::Kokoro82m)
        );
        assert_eq!(
            TtsModelKind::from_str_loose("vits"),
            Some(TtsModelKind::VitsEn)
        );
        assert_eq!(
            TtsModelKind::from_str_loose("voxcpm2"),
            Some(TtsModelKind::VoxCpm2)
        );
        assert_eq!(TtsModelKind::from_id("unknown"), None);
    }

    #[test]
    fn normalize_engine_filter_maps_provider_ids_to_auto() {
        assert_eq!(normalize_engine_filter(None), None);
        assert_eq!(normalize_engine_filter(Some("")), None);
        assert_eq!(normalize_engine_filter(Some("auto")), None);
        assert_eq!(normalize_engine_filter(Some("axp-tts")), None);
        assert_eq!(normalize_engine_filter(Some("system")), None);
        assert_eq!(normalize_engine_filter(Some("kokoro")), Some("kokoro"));
    }
}
