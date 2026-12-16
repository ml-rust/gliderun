//! One-click installation of `openai/whisper-tiny` weights for local `voxr` Whisper STT.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::error::{GlideError, GlideResult};

const CONFIG_URL: &str = "https://huggingface.co/openai/whisper-tiny/resolve/main/config.json";
const TOKENIZER_URL: &str =
    "https://huggingface.co/openai/whisper-tiny/resolve/main/tokenizer.json";
const WEIGHTS_URL: &str =
    "https://huggingface.co/openai/whisper-tiny/resolve/main/model.safetensors";

/// Returns the default local Whisper model directory:
/// `~/.local/share/gliderun/whisper/whisper-tiny` on Unix, or
/// `%LOCALAPPDATA%\gliderun\whisper\whisper-tiny` on Windows.
pub fn install_whisper_dir() -> GlideResult<PathBuf> {
    #[cfg(windows)]
    {
        if let Ok(local_app_data) = std::env::var("LOCALAPPDATA") {
            let trimmed = local_app_data.trim();
            if !trimmed.is_empty() {
                return Ok(PathBuf::from(trimmed)
                    .join("gliderun")
                    .join("whisper")
                    .join("whisper-tiny"));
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
                    .join("whisper-tiny"));
            }
        }
    }
    #[cfg(not(windows))]
    {
        if let Ok(home) = std::env::var("HOME") {
            let trimmed = home.trim();
            if !trimmed.is_empty() {
                return Ok(
                    PathBuf::from(trimmed).join(".local/share/gliderun/whisper/whisper-tiny")
                );
            }
        }
    }
    Err(GlideError::InvalidInput(
        "could not determine default Whisper install directory".into(),
    ))
}

/// Returns `true` if `dir` contains `config.json`, `tokenizer.json`, and `model.safetensors`.
pub fn has_whisper_models(dir: &Path) -> bool {
    dir.join("config.json").is_file()
        && dir.join("tokenizer.json").is_file()
        && dir.join("model.safetensors").is_file()
}

/// Returns the resolved Whisper model directory if all required files are present.
/// Checks `AXP_CU_VOICE_WHISPER_DIR` first, then [`install_whisper_dir`].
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
    if let Ok(dir) = install_whisper_dir()
        && has_whisper_models(&dir)
    {
        return Some(dir);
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

/// Downloads `openai/whisper-tiny` (`config.json`, `tokenizer.json`, `model.safetensors`)
/// into `target_dir` (or [`install_whisper_dir`] when `None`) using atomic staging.
pub async fn install_whisper_tiny(target_dir: Option<&Path>) -> GlideResult<PathBuf> {
    static STAGING_SEQ: AtomicU64 = AtomicU64::new(0);

    let models_dir = match target_dir {
        Some(p) => p.to_path_buf(),
        None => install_whisper_dir()?,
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

        let stg_config = staging.join("config.json");
        let stg_tokenizer = staging.join("tokenizer.json");
        let stg_weights = staging.join("model.safetensors");

        download_to_file(&client, CONFIG_URL, &stg_config).await?;
        download_to_file(&client, TOKENIZER_URL, &stg_tokenizer).await?;
        download_to_file(&client, WEIGHTS_URL, &stg_weights).await?;

        std::fs::create_dir_all(&models_dir).map_err(|err| {
            GlideError::Provider(format!(
                "failed to create Whisper directory {}: {err}",
                models_dir.display()
            ))
        })?;

        for (src, dst) in [
            (stg_config, models_dir.join("config.json")),
            (stg_tokenizer, models_dir.join("tokenizer.json")),
            (stg_weights, models_dir.join("model.safetensors")),
        ] {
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
        assert!(!has_whisper_models(&tmp));

        std::fs::write(tmp.join("model.safetensors"), b"weights").expect("write weights");
        assert!(has_whisper_models(&tmp));

        let _ = std::fs::remove_dir_all(&tmp);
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
