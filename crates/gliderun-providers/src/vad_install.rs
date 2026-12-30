//! Local Silero VAD model locator, installer, and 16 kHz mono PCM16 WAV parser.

use std::path::{Path, PathBuf};

use gliderun_types::{GlideError, GlideResult};

const VAD_FILE_CANDIDATES: [&str; 2] = ["silero_vad_16k.safetensors", "model.safetensors"];

/// Returns the default Silero VAD model directory:
/// `~/.local/share/gliderun/vad` on Unix, or `%LOCALAPPDATA%\gliderun\vad` on Windows.
pub fn default_vad_model_dir() -> GlideResult<PathBuf> {
    #[cfg(windows)]
    {
        if let Ok(local_app_data) = std::env::var("LOCALAPPDATA") {
            let trimmed = local_app_data.trim();
            if !trimmed.is_empty() {
                return Ok(PathBuf::from(trimmed).join("gliderun").join("vad"));
            }
        }
        if let Ok(user_profile) = std::env::var("USERPROFILE") {
            let trimmed = user_profile.trim();
            if !trimmed.is_empty() {
                return Ok(PathBuf::from(trimmed)
                    .join(".local")
                    .join("share")
                    .join("gliderun")
                    .join("vad"));
            }
        }
    }
    #[cfg(not(windows))]
    {
        if let Ok(home) = std::env::var("HOME") {
            let trimmed = home.trim();
            if !trimmed.is_empty() {
                return Ok(PathBuf::from(trimmed).join(".local/share/gliderun/vad"));
            }
        }
    }
    Err(GlideError::InvalidInput(
        "could not determine default VAD model directory".into(),
    ))
}

fn find_vad_file_in_dir(dir: &Path) -> Option<PathBuf> {
    for name in VAD_FILE_CANDIDATES {
        let candidate = dir.join(name);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

/// Resolves the Silero VAD `.safetensors` model path if installed.
///
/// Checks `AXP_CU_VOICE_VAD_MODEL` (file or directory) first, then [`default_vad_model_dir`]
/// for `silero_vad_16k.safetensors` or `model.safetensors`.
#[must_use]
pub fn default_vad_model_path() -> Option<PathBuf> {
    if let Ok(raw) = std::env::var("AXP_CU_VOICE_VAD_MODEL") {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            let path = PathBuf::from(trimmed);
            if path.is_file() {
                return Some(path);
            }
            if path.is_dir()
                && let Some(found) = find_vad_file_in_dir(&path)
            {
                return Some(found);
            }
        }
    }
    default_vad_model_dir()
        .ok()
        .and_then(|dir| find_vad_file_in_dir(&dir))
}

/// Returns `true` if a Silero VAD model file is available locally.
#[must_use]
pub fn has_vad_model() -> bool {
    default_vad_model_path().is_some()
}

const VAD_MODEL_URL: &str =
    "https://github.com/ml-rust/gliderun/releases/download/models-v1/silero_vad_16k.safetensors";
const VAD_MODEL_FILENAME: &str = "silero_vad_16k.safetensors";
const VAD_MODEL_SHA256: &str = "ee977668cb432429d61f9a9ee35a80cceb0d7d9b61698edeb96cab4d6cd70cce";

/// Downloads `silero_vad_16k.safetensors` from `models-v1` into `target_dir` (or
/// [`default_vad_model_dir`] when `None`), verifies its SHA-256 checksum, and atomically
/// installs it. Returns the installed file path.
pub async fn install_vad_model(target_dir: Option<&Path>) -> GlideResult<PathBuf> {
    use sha2::{Digest, Sha256};
    use std::sync::atomic::{AtomicU64, Ordering};

    static STAGING_SEQ: AtomicU64 = AtomicU64::new(0);

    let vad_dir = match target_dir {
        Some(p) => p.to_path_buf(),
        None => default_vad_model_dir()?,
    };
    let seq = STAGING_SEQ.fetch_add(1, Ordering::Relaxed);
    let staging_parent = vad_dir.parent().unwrap_or(&vad_dir);
    let staging = staging_parent.join(format!(".vad-staging-{}-{}", std::process::id(), seq));
    std::fs::create_dir_all(&staging).map_err(|err| {
        GlideError::Provider(format!(
            "failed to create VAD staging directory {}: {err}",
            staging.display()
        ))
    })?;

    let dest_path = vad_dir.join(VAD_MODEL_FILENAME);

    let result: GlideResult<()> = async {
        let client = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(120))
            .build()
            .map_err(|err| GlideError::Provider(format!("failed to build HTTP client: {err}")))?;

        let resp = client.get(VAD_MODEL_URL).send().await.map_err(|err| {
            GlideError::Provider(format!("failed to download {VAD_MODEL_URL}: {err}"))
        })?;
        if !resp.status().is_success() {
            return Err(GlideError::Provider(format!(
                "download failed for {VAD_MODEL_URL}: HTTP {}",
                resp.status()
            )));
        }
        let bytes = resp.bytes().await.map_err(|err| {
            GlideError::Provider(format!(
                "failed to read response body from {VAD_MODEL_URL}: {err}"
            ))
        })?;
        if bytes.is_empty() {
            return Err(GlideError::Provider(format!(
                "downloaded empty response body from {VAD_MODEL_URL}"
            )));
        }

        let actual_sha256: String = Sha256::digest(&bytes)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        if actual_sha256 != VAD_MODEL_SHA256 {
            return Err(GlideError::Provider(format!(
                "SHA-256 checksum mismatch for {VAD_MODEL_FILENAME}: expected {VAD_MODEL_SHA256}, got {actual_sha256}"
            )));
        }

        let stg_path = staging.join(VAD_MODEL_FILENAME);
        std::fs::write(&stg_path, &bytes).map_err(|err| {
            GlideError::Provider(format!(
                "failed to write temporary file {}: {err}",
                stg_path.display()
            ))
        })?;

        std::fs::create_dir_all(&vad_dir).map_err(|err| {
            GlideError::Provider(format!(
                "failed to create VAD directory {}: {err}",
                vad_dir.display()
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

/// Parses a standard 16 kHz, 16-bit, mono PCM WAV buffer and returns its raw PCM `data` payload.
///
/// Returns `None` if `wav_bytes` is not a valid 16 kHz mono PCM16 RIFF/WAVE buffer.
#[must_use]
pub fn parse_wav_pcm16_16k_mono(wav_bytes: &[u8]) -> Option<&[u8]> {
    if wav_bytes.len() < 12 || &wav_bytes[0..4] != b"RIFF" || &wav_bytes[8..12] != b"WAVE" {
        return None;
    }

    let mut offset = 12usize;
    let mut fmt_ok = false;
    let mut data_slice: Option<&[u8]> = None;

    while offset + 8 <= wav_bytes.len() {
        let chunk_id = &wav_bytes[offset..offset + 4];
        let chunk_size = u32::from_le_bytes([
            wav_bytes[offset + 4],
            wav_bytes[offset + 5],
            wav_bytes[offset + 6],
            wav_bytes[offset + 7],
        ]) as usize;
        let payload_start = offset + 8;
        let payload_end = payload_start
            .saturating_add(chunk_size)
            .min(wav_bytes.len());
        let payload = &wav_bytes[payload_start..payload_end];

        if chunk_id == b"fmt " {
            if payload.len() < 16 {
                return None;
            }
            let audio_format = u16::from_le_bytes([payload[0], payload[1]]);
            let channels = u16::from_le_bytes([payload[2], payload[3]]);
            let sample_rate = u32::from_le_bytes([payload[4], payload[5], payload[6], payload[7]]);
            let bits_per_sample = u16::from_le_bytes([payload[14], payload[15]]);
            if audio_format != 1 || channels != 1 || sample_rate != 16_000 || bits_per_sample != 16
            {
                return None;
            }
            fmt_ok = true;
        } else if chunk_id == b"data" {
            data_slice = Some(payload);
        }

        let padded = (chunk_size.saturating_add(1)) & !1;
        let next = payload_start.saturating_add(padded);
        if next <= offset {
            break;
        }
        offset = next;
    }

    if fmt_ok { data_slice } else { None }
}
