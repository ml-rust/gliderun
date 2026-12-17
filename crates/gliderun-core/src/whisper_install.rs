//! One-click installation of OpenAI Whisper weights for local `voxr` Whisper STT.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};

use crate::error::{GlideError, GlideResult};

const WHISPER_FILES: [&str; 4] = [
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "model.safetensors",
];

/// Supported OpenAI Whisper model variants for local `voxr` STT.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum WhisperModelKind {
    Tiny,
    Base,
    BaseEn,
    Small,
}

impl WhisperModelKind {
    /// Parses a Whisper model name loosely, defaulting to [`Self::BaseEn`].
    pub fn from_str_loose(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "tiny" | "whisper-tiny" => Self::Tiny,
            "base" | "whisper-base" => Self::Base,
            "small" | "whisper-small" => Self::Small,
            _ => Self::BaseEn,
        }
    }

    /// Returns the Hugging Face repository ID for this Whisper model.
    pub fn hf_repo(&self) -> &'static str {
        match self {
            Self::Tiny => "openai/whisper-tiny",
            Self::Base => "openai/whisper-base",
            Self::BaseEn => "openai/whisper-base.en",
            Self::Small => "openai/whisper-small",
        }
    }

    /// Returns the local directory slug for this Whisper model.
    pub fn dir_slug(&self) -> &'static str {
        match self {
            Self::Tiny => "whisper-tiny",
            Self::Base => "whisper-base",
            Self::BaseEn => "whisper-base.en",
            Self::Small => "whisper-small",
        }
    }
}

/// Returns the default local Whisper model directory for `kind`:
/// `~/.local/share/gliderun/whisper/<dir_slug>` on Unix, or
/// `%LOCALAPPDATA%\gliderun\whisper\<dir_slug>` on Windows.
pub fn install_whisper_dir_for(kind: WhisperModelKind) -> GlideResult<PathBuf> {
    let slug = kind.dir_slug();
    #[cfg(windows)]
    {
        if let Ok(local_app_data) = std::env::var("LOCALAPPDATA") {
            let trimmed = local_app_data.trim();
            if !trimmed.is_empty() {
                return Ok(PathBuf::from(trimmed)
                    .join("gliderun")
                    .join("whisper")
                    .join(slug));
            }
        }
        if let Ok(user_profile) = std::env::var("USERPROFILE") {
            let trimmed = user_profile.trim();
            if !trimmed.is_empty() {
                return Ok(PathBuf::from(trimmed)
                    .join(".local")
                    .join("share")
                    .join("gliderun")
                    .join("whisper")
                    .join(slug));
            }
        }
    }
    #[cfg(not(windows))]
    {
        if let Ok(home) = std::env::var("HOME") {
            let trimmed = home.trim();
            if !trimmed.is_empty() {
                return Ok(PathBuf::from(trimmed)
                    .join(".local/share/gliderun/whisper")
                    .join(slug));
            }
        }
    }
    Err(GlideError::InvalidInput(
        "could not determine default Whisper install directory".into(),
    ))
}

/// Returns the default local Whisper tiny model directory:
/// `~/.local/share/gliderun/whisper/whisper-tiny` on Unix, or
/// `%LOCALAPPDATA%\gliderun\whisper\whisper-tiny` on Windows.
pub fn install_whisper_dir() -> GlideResult<PathBuf> {
    install_whisper_dir_for(WhisperModelKind::Tiny)
}

fn is_gguf_file(path: &Path) -> bool {
    path.is_file()
        && path
            .extension()
            .and_then(|ext| ext.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
}

/// Returns `true` if `path` is a `.gguf` file, a SafeTensors Whisper directory,
/// or a directory containing a single `.gguf` file.
pub fn has_whisper_models(path: &Path) -> bool {
    if is_gguf_file(path) {
        return true;
    }
    if WHISPER_FILES.iter().all(|file| path.join(file).is_file()) {
        return true;
    }
    if path.is_dir()
        && let Ok(entries) = std::fs::read_dir(path)
    {
        let mut gguf_count = 0usize;
        for entry in entries.flatten() {
            if is_gguf_file(&entry.path()) {
                gguf_count += 1;
                if gguf_count > 1 {
                    return false;
                }
            }
        }
        return gguf_count == 1;
    }
    false
}

/// Returns the resolved Whisper model directory if all required files are present.
/// Checks `AXP_CU_VOICE_WHISPER_DIR` first, then `BaseEn`, `Base`, `Small`, and `Tiny`.
pub fn default_whisper_models_dir() -> Option<PathBuf> {
    if let Ok(env_dir) = std::env::var("AXP_CU_VOICE_WHISPER_DIR") {
        let trimmed = env_dir.trim();
        if !trimmed.is_empty() {
            let p = PathBuf::from(trimmed);
            if has_whisper_models(&p) {
                return Some(p);
            }
        }
    }
    for kind in [
        WhisperModelKind::BaseEn,
        WhisperModelKind::Base,
        WhisperModelKind::Small,
        WhisperModelKind::Tiny,
    ] {
        if let Ok(dir) = install_whisper_dir_for(kind)
            && has_whisper_models(&dir)
        {
            return Some(dir);
        }
    }
    None
}

async fn download_to_file(client: &reqwest::Client, url: &str, dest: &Path) -> GlideResult<()> {
    let resp = client
        .get(url)
        .send()
        .await
        .map_err(|err| GlideError::Provider(format!("failed to download {url}: {err}")))?;
    if !resp.status().is_success() {
        return Err(GlideError::Provider(format!(
            "download failed for {url}: HTTP {}",
            resp.status()
        )));
    }
    let bytes = resp.bytes().await.map_err(|err| {
        GlideError::Provider(format!("failed to read response body from {url}: {err}"))
    })?;
    if bytes.is_empty() {
        return Err(GlideError::Provider(format!(
            "downloaded empty response body from {url}"
        )));
    }
    std::fs::write(dest, &bytes).map_err(|err| {
        GlideError::Provider(format!(
            "failed to write temporary file {}: {err}",
            dest.display()
        ))
    })
}

/// Downloads the specified Whisper model (`config.json`, `generation_config.json`,
/// `tokenizer.json`, `model.safetensors`) into `target_dir` (or
/// [`install_whisper_dir_for`] when `None`) using atomic staging.
pub async fn install_whisper_model(
    kind: WhisperModelKind,
    target_dir: Option<&Path>,
) -> GlideResult<PathBuf> {
    static STAGING_SEQ: AtomicU64 = AtomicU64::new(0);

    let models_dir = match target_dir {
        Some(p) => p.to_path_buf(),
        None => install_whisper_dir_for(kind)?,
    };
    let seq = STAGING_SEQ.fetch_add(1, Ordering::Relaxed);
    let staging_parent = models_dir.parent().unwrap_or(&models_dir);
    let staging = staging_parent.join(format!(".staging-{}-{}", std::process::id(), seq));
    std::fs::create_dir_all(&staging).map_err(|err| {
        GlideError::Provider(format!(
            "failed to create Whisper staging directory {}: {err}",
            staging.display()
        ))
    })?;

    let result: GlideResult<()> = async {
        let client = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(300))
            .build()
            .map_err(|err| GlideError::Provider(format!("failed to build HTTP client: {err}")))?;

        let repo = kind.hf_repo();
        let mut staged = Vec::with_capacity(WHISPER_FILES.len());
        for file in WHISPER_FILES {
            let url = format!("https://huggingface.co/{repo}/resolve/main/{file}");
            let stg_path = staging.join(file);
            download_to_file(&client, &url, &stg_path).await?;
            staged.push((stg_path, models_dir.join(file)));
        }

        std::fs::create_dir_all(&models_dir).map_err(|err| {
            GlideError::Provider(format!(
                "failed to create Whisper directory {}: {err}",
                models_dir.display()
            ))
        })?;

        for (src, dst) in staged {
            #[cfg(windows)]
            if dst.exists() {
                let _ = std::fs::remove_file(&dst);
            }
            std::fs::rename(&src, &dst).map_err(|err| {
                GlideError::Provider(format!(
                    "failed to move {} to {}: {err}",
                    src.display(),
                    dst.display()
                ))
            })?;
        }

        Ok(())
    }
    .await;

    let _ = std::fs::remove_dir_all(&staging);
    result?;
    Ok(models_dir)
}

/// Downloads `openai/whisper-tiny` (`config.json`, `generation_config.json`, `tokenizer.json`,
/// `model.safetensors`) into `target_dir` (or [`install_whisper_dir`] when `None`) using atomic staging.
pub async fn install_whisper_tiny(target_dir: Option<&Path>) -> GlideResult<PathBuf> {
    install_whisper_model(WhisperModelKind::Tiny, target_dir).await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn has_whisper_models_checks_required_files() {
        let tmp =
            std::env::temp_dir().join(format!("gliderun-whisper-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).expect("create temp dir");

        assert!(!has_whisper_models(&tmp));

        std::fs::write(tmp.join("config.json"), b"{}").expect("write config");
        std::fs::write(tmp.join("tokenizer.json"), b"{}").expect("write tokenizer");
        std::fs::write(tmp.join("model.safetensors"), b"weights").expect("write weights");
        assert!(!has_whisper_models(&tmp));

        std::fs::write(tmp.join("generation_config.json"), b"{}").expect("write gen config");
        assert!(has_whisper_models(&tmp));

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn has_whisper_models_accepts_direct_gguf_and_single_gguf_dir() {
        let tmp =
            std::env::temp_dir().join(format!("gliderun-whisper-gguf-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).expect("create temp dir");

        let gguf = tmp.join("ggml-tiny.GGUF");
        std::fs::write(&gguf, b"gguf").expect("write gguf");
        assert!(has_whisper_models(&gguf));
        assert!(has_whisper_models(&tmp));

        let second = tmp.join("ggml-base.gguf");
        std::fs::write(&second, b"gguf2").expect("write second gguf");
        assert!(!has_whisper_models(&tmp));

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn whisper_model_kind_from_str_loose_and_metadata() {
        assert_eq!(
            WhisperModelKind::from_str_loose("tiny"),
            WhisperModelKind::Tiny
        );
        assert_eq!(
            WhisperModelKind::from_str_loose("whisper-tiny"),
            WhisperModelKind::Tiny
        );
        assert_eq!(
            WhisperModelKind::from_str_loose("BASE"),
            WhisperModelKind::Base
        );
        assert_eq!(
            WhisperModelKind::from_str_loose("whisper-base"),
            WhisperModelKind::Base
        );
        assert_eq!(
            WhisperModelKind::from_str_loose("small"),
            WhisperModelKind::Small
        );
        assert_eq!(
            WhisperModelKind::from_str_loose("whisper-small"),
            WhisperModelKind::Small
        );
        assert_eq!(
            WhisperModelKind::from_str_loose("base.en"),
            WhisperModelKind::BaseEn
        );
        assert_eq!(
            WhisperModelKind::from_str_loose("base-en"),
            WhisperModelKind::BaseEn
        );
        assert_eq!(
            WhisperModelKind::from_str_loose("whisper-base.en"),
            WhisperModelKind::BaseEn
        );
        assert_eq!(
            WhisperModelKind::from_str_loose("unknown"),
            WhisperModelKind::BaseEn
        );

        assert_eq!(WhisperModelKind::BaseEn.hf_repo(), "openai/whisper-base.en");
        assert_eq!(WhisperModelKind::BaseEn.dir_slug(), "whisper-base.en");
    }

    #[test]
    fn install_whisper_dir_ends_with_whisper_tiny() {
        let dir = install_whisper_dir().expect("install_whisper_dir should succeed");
        assert!(!dir.as_os_str().is_empty());
        assert_eq!(
            dir.file_name().and_then(|n| n.to_str()),
            Some("whisper-tiny")
        );
    }
}
