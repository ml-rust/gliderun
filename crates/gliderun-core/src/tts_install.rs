//! Local neural TTS model resolution, installation, and availability checks.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use tokio::io::AsyncWriteExt;

use crate::error::{GlideError, GlideResult};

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

/// Structural check matching `axp-cu-plugin-voice` TTS model layout.
///
/// - If `path` is a file: extension must be `.gguf` or `.tcf`.
/// - If `path` is a directory:
///   - `config.json` is a valid JSON object, OR
///   - (`audiovae.safetensors` or `audiovae.pth` is a file) AND (`tokenizer.json` is a file), OR
///   - `vocab.json` is a file, OR
///   - `g2p/tagger` is a directory.
pub fn has_tts_model(path: &Path) -> bool {
    if path.is_file() {
        return path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|ext| {
                ext.eq_ignore_ascii_case("gguf") || ext.eq_ignore_ascii_case("tcf")
            });
    }
    if !path.is_dir() {
        return false;
    }

    let config_path = path.join("config.json");
    if config_path.is_file()
        && let Ok(bytes) = std::fs::read(&config_path)
        && let Ok(val) = serde_json::from_slice::<serde_json::Value>(&bytes)
        && val.is_object()
    {
        return true;
    }

    let has_audiovae =
        path.join("audiovae.safetensors").is_file() || path.join("audiovae.pth").is_file();
    if has_audiovae && path.join("tokenizer.json").is_file() {
        return true;
    }

    if path.join("vocab.json").is_file() || path.join("g2p").join("tagger").is_dir() {
        return true;
    }

    false
}

fn resolve_tts_model_in_root(root: &Path) -> Option<PathBuf> {
    if has_tts_model(root) {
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
        if has_tts_model(&candidate) {
            return Some(candidate);
        }
    }
    let entries = std::fs::read_dir(root).ok()?;
    for entry in entries.flatten() {
        let candidate = entry.path();
        if has_tts_model(&candidate) {
            return Some(candidate);
        }
    }
    None
}

/// Resolves a local neural TTS model path, checking `GLIDERUN_TTS_MODEL_PATH` first
/// and then [`default_tts_models_dir`] (including known variant subdirectories).
pub fn resolve_tts_model_path() -> Option<PathBuf> {
    if let Ok(raw) = std::env::var(TTS_MODEL_ENV_VAR) {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            let p = PathBuf::from(trimmed);
            if let Some(found) = resolve_tts_model_in_root(&p) {
                return Some(found);
            }
        }
    }
    resolve_tts_model_in_root(&default_tts_models_dir())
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

    #[test]
    fn has_tts_model_accepts_valid_config_vocab_and_audiovae() {
        let cfg_dir = temp_dir("cfg");
        let _ = std::fs::write(cfg_dir.join("config.json"), br#"{"model":"kokoro"}"#);
        assert!(has_tts_model(&cfg_dir));
        let _ = std::fs::remove_dir_all(&cfg_dir);

        let vocab_dir = temp_dir("vocab");
        let _ = std::fs::write(vocab_dir.join("vocab.json"), b"{}");
        assert!(has_tts_model(&vocab_dir));
        let _ = std::fs::remove_dir_all(&vocab_dir);

        let vox_dir = temp_dir("vox");
        let _ = std::fs::write(vox_dir.join("audiovae.safetensors"), b"x");
        assert!(!has_tts_model(&vox_dir));
        let _ = std::fs::write(vox_dir.join("tokenizer.json"), b"{}");
        assert!(has_tts_model(&vox_dir));
        let _ = std::fs::remove_dir_all(&vox_dir);

        let g2p_dir = temp_dir("g2p");
        let _ = std::fs::create_dir_all(g2p_dir.join("g2p").join("tagger"));
        assert!(has_tts_model(&g2p_dir));
        let _ = std::fs::remove_dir_all(&g2p_dir);
    }

    #[test]
    fn resolve_tts_model_in_root_finds_nested_variant() {
        let parent = temp_dir("nested");
        let kokoro = parent.join("kokoro-82m");
        let _ = std::fs::create_dir_all(&kokoro);
        let _ = std::fs::write(kokoro.join("config.json"), br#"{"ok":true}"#);
        assert_eq!(resolve_tts_model_in_root(&parent), Some(kokoro));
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
}
