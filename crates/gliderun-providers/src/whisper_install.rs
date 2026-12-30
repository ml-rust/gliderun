//! One-click installation of OpenAI Whisper weights for local `voxr` Whisper STT.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use gliderun_types::{GlideError, GlideResult};

const MODELS_V1_BASE_URL: &str = "https://github.com/ml-rust/gliderun/releases/download/models-v1";

const WHISPER_METADATA_FILES: [&str; 4] = [
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "preprocessor_config.json",
];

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
    TinyQ8,
    TinyEnQ8,
    BaseQ6,
    BaseEnQ6,
    SmallQ6,
    SmallEnQ6,
    LargeV3TurboQ6,
}

impl WhisperModelKind {
    /// Parses an exact Whisper model ID.
    pub fn from_id(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "tiny" | "whisper-tiny" => Some(Self::Tiny),
            "base" | "whisper-base" => Some(Self::Base),
            "base.en" | "base-en" | "whisper-base.en" => Some(Self::BaseEn),
            "small" | "whisper-small" => Some(Self::Small),
            "tiny-q8" | "whisper-tiny-q8_0" => Some(Self::TinyQ8),
            "tiny.en-q8" | "whisper-tiny.en-q8_0" => Some(Self::TinyEnQ8),
            "base-q6" | "whisper-base-q6_k" => Some(Self::BaseQ6),
            "base.en-q6" | "whisper-base.en-q6_k" => Some(Self::BaseEnQ6),
            "small-q6" | "whisper-small-q6_k" => Some(Self::SmallQ6),
            "small.en-q6" | "small-en-q6" | "whisper-small.en-q6_k" => Some(Self::SmallEnQ6),
            "large-v3-turbo-q6" | "turbo-q6" | "whisper-large-v3-turbo-q6_k" => {
                Some(Self::LargeV3TurboQ6)
            }
            _ => None,
        }
    }

    /// Parses a Whisper model name loosely, defaulting to [`Self::BaseEn`].
    pub fn from_str_loose(s: &str) -> Self {
        Self::from_id(s).unwrap_or(Self::BaseEn)
    }

    /// Returns the canonical model ID.
    pub fn id(&self) -> &'static str {
        match self {
            Self::Tiny => "tiny",
            Self::Base => "base",
            Self::BaseEn => "base.en",
            Self::Small => "small",
            Self::TinyQ8 => "tiny-q8",
            Self::TinyEnQ8 => "tiny.en-q8",
            Self::BaseQ6 => "base-q6",
            Self::BaseEnQ6 => "base.en-q6",
            Self::SmallQ6 => "small-q6",
            Self::SmallEnQ6 => "small.en-q6",
            Self::LargeV3TurboQ6 => "large-v3-turbo-q6",
        }
    }

    /// Returns a human-readable display name.
    pub fn display_name(&self) -> &'static str {
        match self {
            Self::Tiny => "Whisper Tiny (~150 MB)",
            Self::Base => "Whisper Base Multilingual (~290 MB)",
            Self::BaseEn => "Whisper Base English (~290 MB)",
            Self::Small => "Whisper Small (~970 MB)",
            Self::TinyQ8 => "Whisper Tiny (Multi) Q8_0 (~40 MB)",
            Self::TinyEnQ8 => "Whisper Tiny English Q8_0 (~42 MB)",
            Self::BaseQ6 => "Whisper Base Multilingual Q6_K (~63 MB)",
            Self::BaseEnQ6 => "Whisper Base English Q6_K (~63 MB)",
            Self::SmallQ6 => "Whisper Small (Multi) Q6_K (~196 MB)",
            Self::SmallEnQ6 => "Whisper Small (EN) Q6_K (~196 MB)",
            Self::LargeV3TurboQ6 => "Whisper Large-v3 Turbo (Multi) Q6_K (~652 MB)",
        }
    }

    /// Returns the Hugging Face repository ID for this Whisper model.
    pub fn hf_repo(&self) -> &'static str {
        match self {
            Self::Tiny => "openai/whisper-tiny",
            Self::Base => "openai/whisper-base",
            Self::BaseEn => "openai/whisper-base.en",
            Self::Small => "openai/whisper-small",
            Self::TinyQ8 => "openai/whisper-tiny",
            Self::TinyEnQ8 => "openai/whisper-tiny.en",
            Self::BaseQ6 => "openai/whisper-base",
            Self::BaseEnQ6 => "openai/whisper-base.en",
            Self::SmallQ6 => "openai/whisper-small",
            Self::SmallEnQ6 => "openai/whisper-small.en",
            Self::LargeV3TurboQ6 => "openai/whisper-large-v3-turbo",
        }
    }

    /// Returns the local directory slug for this Whisper model.
    pub fn dir_slug(&self) -> &'static str {
        match self {
            Self::Tiny => "whisper-tiny",
            Self::Base => "whisper-base",
            Self::BaseEn => "whisper-base.en",
            Self::Small => "whisper-small",
            Self::TinyQ8 => "whisper-tiny-q8_0",
            Self::TinyEnQ8 => "whisper-tiny.en-q8_0",
            Self::BaseQ6 => "whisper-base-q6_k",
            Self::BaseEnQ6 => "whisper-base.en-q6_k",
            Self::SmallQ6 => "whisper-small-q6_k",
            Self::SmallEnQ6 => "whisper-small.en-q6_k",
            Self::LargeV3TurboQ6 => "whisper-large-v3-turbo-q6_k",
        }
    }

    /// Returns `(gguf_filename, expected_sha256_hex)` for quantized GGUF variants.
    pub fn gguf_asset(&self) -> Option<(&'static str, &'static str)> {
        match self {
            Self::BaseEnQ6 => Some((
                "whisper-base.en-q6_k.gguf",
                "13add94d8e53a61e7c576f87172918b0cd5723b819f9d6d7b5faab38cd5df732",
            )),
            Self::BaseQ6 => Some((
                "whisper-base-q6_k.gguf",
                "8de16d9708ab142fe46e49eb63f2f892f5f2c82d4c165353381fcd0c988726a6",
            )),
            Self::TinyQ8 => Some((
                "whisper-tiny-q8_0.gguf",
                "bdb1d77ead6f608aba31cb20359094c0f811805048208ef5045beee4ec451158",
            )),
            Self::TinyEnQ8 => Some((
                "whisper-tiny.en-q8_0.gguf",
                "04dc65ad0469e93b0fd144b1238e5d532615f7c0740312d7c78d016c6d2263a1",
            )),
            Self::SmallQ6 => Some((
                "whisper-small-q6_k.gguf",
                "7053a357c071c919755a96049ac0b9462739b1ff187c4ab881cab0091f19796e",
            )),
            Self::SmallEnQ6 => Some((
                "whisper-small.en-q6_k.gguf",
                "6377f57f42e0f78447c1bf6cffb52a443ded9e2f5ec5826990679241bd28e4f6",
            )),
            Self::LargeV3TurboQ6 => Some((
                "whisper-large-v3-turbo-q6_k.gguf",
                "dc78ab6f5688061356ff02b907ddcd3f931efe3fa4c40686fe1a6364770dc2dc",
            )),
            Self::Tiny | Self::Base | Self::BaseEn | Self::Small => None,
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

static PREFERRED_WHISPER_MODEL: std::sync::RwLock<Option<WhisperModelKind>> =
    std::sync::RwLock::new(None);

/// Sets the preferred Whisper model variant checked after `AXP_CU_VOICE_WHISPER_DIR`.
pub fn set_preferred_whisper_model(kind: Option<WhisperModelKind>) {
    if let Ok(mut slot) = PREFERRED_WHISPER_MODEL.write() {
        *slot = kind;
    }
}

/// Returns `true` if `kind` is installed in its default Whisper model directory.
pub fn is_whisper_model_installed(kind: WhisperModelKind) -> bool {
    install_whisper_dir_for(kind)
        .ok()
        .is_some_and(|d| has_whisper_models(&d))
}

/// Returns `true` if `path` indicates a Whisper `large-v3` or `turbo` model capable of
/// Cantonese (`yue`) decoding.
#[must_use]
pub fn whisper_model_supports_cantonese(path: &Path) -> bool {
    let s = path.to_string_lossy().to_ascii_lowercase();
    s.contains("large-v3") || s.contains("turbo")
}

/// Returns `true` if `path` indicates an English-only (`.en`) Whisper model.
#[must_use]
pub fn whisper_model_is_english_only(path: &Path) -> bool {
    let s = path.to_string_lossy().to_ascii_lowercase();
    s.contains(".en")
}

/// Returns the resolved Whisper model directory if all required files are present.
/// Checks `AXP_CU_VOICE_WHISPER_DIR` first, then `PREFERRED_WHISPER_MODEL`, then quantized
/// variants preferring multilingual models when `preferred_languages` includes any non-English
/// language code, then legacy F32 variants.
pub fn default_whisper_models_dir_for_languages(preferred_languages: &[String]) -> Option<PathBuf> {
    if let Ok(env_dir) = std::env::var("AXP_CU_VOICE_WHISPER_DIR") {
        let trimmed = env_dir.trim();
        if !trimmed.is_empty() {
            let p = PathBuf::from(trimmed);
            if has_whisper_models(&p) {
                return Some(p);
            }
        }
    }
    if let Ok(slot) = PREFERRED_WHISPER_MODEL.read()
        && let Some(kind) = *slot
        && let Ok(dir) = install_whisper_dir_for(kind)
        && has_whisper_models(&dir)
    {
        return Some(dir);
    }
    let needs_multilingual = preferred_languages.iter().any(|code| {
        let lower = code.trim().to_ascii_lowercase();
        !lower.is_empty() && lower != "en" && !lower.starts_with("en-")
    });
    let candidates: &[WhisperModelKind] = if needs_multilingual {
        &[
            WhisperModelKind::LargeV3TurboQ6,
            WhisperModelKind::SmallQ6,
            WhisperModelKind::BaseQ6,
            WhisperModelKind::TinyQ8,
            WhisperModelKind::SmallEnQ6,
            WhisperModelKind::BaseEnQ6,
            WhisperModelKind::TinyEnQ8,
            WhisperModelKind::Base,
            WhisperModelKind::Small,
            WhisperModelKind::Tiny,
            WhisperModelKind::BaseEn,
        ]
    } else {
        &[
            WhisperModelKind::LargeV3TurboQ6,
            WhisperModelKind::SmallEnQ6,
            WhisperModelKind::SmallQ6,
            WhisperModelKind::BaseEnQ6,
            WhisperModelKind::BaseQ6,
            WhisperModelKind::TinyEnQ8,
            WhisperModelKind::TinyQ8,
            WhisperModelKind::BaseEn,
            WhisperModelKind::Base,
            WhisperModelKind::Small,
            WhisperModelKind::Tiny,
        ]
    };
    for &kind in candidates {
        if let Ok(dir) = install_whisper_dir_for(kind)
            && has_whisper_models(&dir)
        {
            return Some(dir);
        }
    }
    None
}

/// Returns the resolved Whisper model directory if all required files are present.
/// Checks `AXP_CU_VOICE_WHISPER_DIR` first, then `PREFERRED_WHISPER_MODEL`, then quantized
/// variants (`LargeV3TurboQ6`, `SmallEnQ6`, `SmallQ6`, `BaseEnQ6`, `BaseQ6`, `TinyEnQ8`,
/// `TinyQ8`), then legacy F32 variants.
pub fn default_whisper_models_dir() -> Option<PathBuf> {
    default_whisper_models_dir_for_languages(&[])
}

async fn download_to_file(client: &reqwest::Client, url: &str, dest: &Path) -> GlideResult<String> {
    use tokio::io::AsyncWriteExt;

    let mut resp = client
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
    let mut file = tokio::fs::File::create(dest).await.map_err(|err| {
        GlideError::Provider(format!(
            "failed to create temporary file {}: {err}",
            dest.display()
        ))
    })?;
    let mut hasher = Sha256::new();
    let mut total_bytes: u64 = 0;
    while let Some(chunk) = resp.chunk().await.map_err(|err| {
        GlideError::Provider(format!("failed to read response chunk from {url}: {err}"))
    })? {
        hasher.update(&chunk);
        total_bytes += chunk.len() as u64;
        file.write_all(&chunk).await.map_err(|err| {
            GlideError::Provider(format!(
                "failed to write temporary file {}: {err}",
                dest.display()
            ))
        })?;
    }
    if total_bytes == 0 {
        return Err(GlideError::Provider(format!(
            "downloaded empty response body from {url}"
        )));
    }
    file.flush().await.map_err(|err| {
        GlideError::Provider(format!(
            "failed to flush temporary file {}: {err}",
            dest.display()
        ))
    })?;
    let digest: String = hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    Ok(digest)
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
            .connect_timeout(std::time::Duration::from_secs(30))
            .read_timeout(std::time::Duration::from_secs(60))
            .build()
            .map_err(|err| GlideError::Provider(format!("failed to build HTTP client: {err}")))?;

        let repo = kind.hf_repo();
        let mut staged = Vec::with_capacity(WHISPER_FILES.len());
        if let Some((gguf_file, expected_sha256)) = kind.gguf_asset() {
            for file in WHISPER_METADATA_FILES {
                let url = format!("https://huggingface.co/{repo}/resolve/main/{file}");
                let stg_path = staging.join(file);
                let _ = download_to_file(&client, &url, &stg_path).await?;
                staged.push((stg_path, models_dir.join(file)));
            }
            let gguf_url = format!("{MODELS_V1_BASE_URL}/{gguf_file}");
            let stg_gguf = staging.join(gguf_file);
            let actual_sha256 = download_to_file(&client, &gguf_url, &stg_gguf).await?;
            if actual_sha256 != expected_sha256 {
                return Err(GlideError::Provider(format!(
                    "SHA-256 checksum mismatch for {gguf_file}: expected {expected_sha256}, got {actual_sha256}"
                )));
            }
            staged.push((stg_gguf, models_dir.join(gguf_file)));
        } else {
            for file in WHISPER_FILES {
                let url = format!("https://huggingface.co/{repo}/resolve/main/{file}");
                let stg_path = staging.join(file);
                let _ = download_to_file(&client, &url, &stg_path).await?;
                staged.push((stg_path, models_dir.join(file)));
            }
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

        assert_eq!(
            WhisperModelKind::from_id("base.en-q6"),
            Some(WhisperModelKind::BaseEnQ6)
        );
        assert_eq!(
            WhisperModelKind::from_id("base-q6"),
            Some(WhisperModelKind::BaseQ6)
        );
        assert_eq!(
            WhisperModelKind::from_id("tiny.en-q8"),
            Some(WhisperModelKind::TinyEnQ8)
        );
        assert_eq!(WhisperModelKind::BaseEnQ6.id(), "base.en-q6");
        assert_eq!(
            WhisperModelKind::BaseEnQ6.dir_slug(),
            "whisper-base.en-q6_k"
        );
        assert_eq!(WhisperModelKind::BaseQ6.id(), "base-q6");
        assert_eq!(WhisperModelKind::BaseQ6.dir_slug(), "whisper-base-q6_k");
        assert_eq!(WhisperModelKind::TinyEnQ8.id(), "tiny.en-q8");
        assert_eq!(
            WhisperModelKind::TinyEnQ8.dir_slug(),
            "whisper-tiny.en-q8_0"
        );

        assert_eq!(
            WhisperModelKind::from_id("tiny-q8"),
            Some(WhisperModelKind::TinyQ8)
        );
        assert_eq!(
            WhisperModelKind::from_id("whisper-tiny-q8_0"),
            Some(WhisperModelKind::TinyQ8)
        );
        assert_eq!(WhisperModelKind::TinyQ8.id(), "tiny-q8");
        assert_eq!(WhisperModelKind::TinyQ8.dir_slug(), "whisper-tiny-q8_0");
        assert_eq!(WhisperModelKind::TinyQ8.hf_repo(), "openai/whisper-tiny");

        assert_eq!(
            WhisperModelKind::from_id("small.en-q6"),
            Some(WhisperModelKind::SmallEnQ6)
        );
        assert_eq!(
            WhisperModelKind::from_id("small-en-q6"),
            Some(WhisperModelKind::SmallEnQ6)
        );
        assert_eq!(
            WhisperModelKind::from_id("whisper-small.en-q6_k"),
            Some(WhisperModelKind::SmallEnQ6)
        );
        assert_eq!(WhisperModelKind::SmallEnQ6.id(), "small.en-q6");
        assert_eq!(
            WhisperModelKind::SmallEnQ6.dir_slug(),
            "whisper-small.en-q6_k"
        );
        assert_eq!(
            WhisperModelKind::SmallEnQ6.hf_repo(),
            "openai/whisper-small.en"
        );

        assert_eq!(
            WhisperModelKind::from_id("small-q6"),
            Some(WhisperModelKind::SmallQ6)
        );
        assert_eq!(
            WhisperModelKind::from_id("whisper-small-q6_k"),
            Some(WhisperModelKind::SmallQ6)
        );
        assert_eq!(WhisperModelKind::SmallQ6.id(), "small-q6");
        assert_eq!(WhisperModelKind::SmallQ6.dir_slug(), "whisper-small-q6_k");
        assert_eq!(WhisperModelKind::SmallQ6.hf_repo(), "openai/whisper-small");

        assert_eq!(
            WhisperModelKind::from_id("large-v3-turbo-q6"),
            Some(WhisperModelKind::LargeV3TurboQ6)
        );
        assert_eq!(
            WhisperModelKind::from_id("turbo-q6"),
            Some(WhisperModelKind::LargeV3TurboQ6)
        );
        assert_eq!(
            WhisperModelKind::from_id("whisper-large-v3-turbo-q6_k"),
            Some(WhisperModelKind::LargeV3TurboQ6)
        );
        assert_eq!(WhisperModelKind::LargeV3TurboQ6.id(), "large-v3-turbo-q6");
        assert_eq!(
            WhisperModelKind::LargeV3TurboQ6.dir_slug(),
            "whisper-large-v3-turbo-q6_k"
        );
        assert_eq!(
            WhisperModelKind::LargeV3TurboQ6.hf_repo(),
            "openai/whisper-large-v3-turbo"
        );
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
