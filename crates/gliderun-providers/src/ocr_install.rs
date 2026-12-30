//! One-click installation of PP-OCRv6 Tiny ONNX models for local `qppocr` OCR.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use axp_cu::reactive::{QppOcrConfig, QppOcrEngine, QppOcrTier};

use gliderun_types::{GlideError, GlideResult};

const DET_URL: &str =
    "https://huggingface.co/PaddlePaddle/PP-OCRv6_tiny_det_onnx/resolve/main/inference.onnx";
const REC_URL: &str =
    "https://huggingface.co/PaddlePaddle/PP-OCRv6_tiny_rec_onnx/resolve/main/inference.onnx";
const YML_URL: &str =
    "https://huggingface.co/PaddlePaddle/PP-OCRv6_tiny_rec_onnx/resolve/main/inference.yml";

/// Returns the default local OCR model directory:
/// `~/.local/share/gliderun/ocr` on Unix, or `%LOCALAPPDATA%\gliderun\ocr` on Windows.
pub fn install_ocr_dir() -> GlideResult<PathBuf> {
    #[cfg(windows)]
    {
        if let Ok(local_app_data) = std::env::var("LOCALAPPDATA") {
            let trimmed = local_app_data.trim();
            if !trimmed.is_empty() {
                return Ok(PathBuf::from(trimmed).join("gliderun").join("ocr"));
            }
        }
    }
    #[cfg(not(windows))]
    {
        if let Ok(home) = std::env::var("HOME") {
            let trimmed = home.trim();
            if !trimmed.is_empty() {
                return Ok(PathBuf::from(trimmed).join(".local/share/gliderun/ocr"));
            }
        }
    }
    Err(GlideError::InvalidInput(
        "could not determine default OCR install directory".into(),
    ))
}

fn unescape_double_quoted(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut chars = raw.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('n') => out.push('\n'),
                Some('r') => out.push('\r'),
                Some('t') => out.push('\t'),
                Some('\\') => out.push('\\'),
                Some('"') => out.push('"'),
                Some(other) => {
                    out.push('\\');
                    out.push(other);
                }
                None => out.push('\\'),
            }
        } else {
            out.push(c);
        }
    }
    out
}

fn parse_yaml_list_scalar(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if trimmed.starts_with('\'') && trimmed.ends_with('\'') && trimmed.len() >= 2 {
        let inner = &trimmed[1..trimmed.len() - 1];
        return Some(inner.replace("''", "'"));
    }
    if trimmed.starts_with('"') && trimmed.ends_with('"') && trimmed.len() >= 2 {
        let inner = &trimmed[1..trimmed.len() - 1];
        return Some(unescape_double_quoted(inner));
    }
    Some(trimmed.to_string())
}

/// Extracts `character_dict:` list items from a PaddleOCR `inference.yml` into a
/// newline-joined `dict.txt` string.
pub fn extract_dict_from_inference_yml(yml: &str) -> GlideResult<String> {
    let mut in_dict = false;
    let mut key_indent: usize = 0;
    let mut items: Vec<String> = Vec::new();

    for raw_line in yml.lines() {
        let line = raw_line.trim_end_matches('\r');
        let trimmed_start = line.trim_start();
        if trimmed_start.is_empty() || trimmed_start.starts_with('#') {
            continue;
        }
        let indent = line.len() - trimmed_start.len();

        if !in_dict {
            if let Some(rest) = trimmed_start.strip_prefix("character_dict:") {
                let after = rest.trim();
                if after.is_empty() || after.starts_with('#') {
                    in_dict = true;
                    key_indent = indent;
                }
            }
            continue;
        }

        if let Some(after_dash) = trimmed_start.strip_prefix("- ") {
            if let Some(val) = parse_yaml_list_scalar(after_dash) {
                items.push(val);
            }
        } else if trimmed_start == "-" {
            continue;
        } else if indent <= key_indent || !trimmed_start.starts_with('-') {
            break;
        }
    }

    if items.is_empty() {
        return Err(GlideError::Provider(
            "inference.yml contained no character_dict entries".into(),
        ));
    }

    Ok(items.join("\n"))
}

fn atomic_write_bytes(dest: &Path, bytes: &[u8]) -> GlideResult<()> {
    let part_path = PathBuf::from(format!("{}.part", dest.display()));
    std::fs::write(&part_path, bytes).map_err(|err| {
        GlideError::Provider(format!(
            "failed to write temporary file {}: {err}",
            part_path.display()
        ))
    })?;
    std::fs::rename(&part_path, dest).map_err(|err| {
        let _ = std::fs::remove_file(&part_path);
        GlideError::Provider(format!(
            "failed to move {} into place at {}: {err}",
            part_path.display(),
            dest.display()
        ))
    })?;
    Ok(())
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
    atomic_write_bytes(dest, &bytes)
}

/// Downloads and verifies PP-OCRv6 Tiny ONNX models (`det.onnx`, `rec.onnx`, `inference.yml`,
/// and extracted `dict.txt`) into `dest` (or [`install_ocr_dir`] when `None`).
pub async fn install_tiny_ocr_models(dest: Option<&Path>) -> GlideResult<PathBuf> {
    static STAGING_SEQ: AtomicU64 = AtomicU64::new(0);

    let models_dir = match dest {
        Some(p) => p.to_path_buf(),
        None => install_ocr_dir()?,
    };
    let seq = STAGING_SEQ.fetch_add(1, Ordering::Relaxed);
    let staging = models_dir.join(format!(".staging-{}-{}", std::process::id(), seq));
    let staging_tiny = staging.join("tiny");
    std::fs::create_dir_all(&staging_tiny).map_err(|err| {
        GlideError::Provider(format!(
            "failed to create OCR staging directory {}: {err}",
            staging_tiny.display()
        ))
    })?;

    let result: GlideResult<()> = async {
        let client = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(60))
            .build()
            .map_err(|err| GlideError::Provider(format!("failed to build HTTP client: {err}")))?;

        let stg_det = staging_tiny.join("det.onnx");
        let stg_rec = staging_tiny.join("rec.onnx");
        let stg_yml = staging_tiny.join("inference.yml");
        let stg_dict = staging.join("dict.txt");

        download_to_file(&client, DET_URL, &stg_det).await?;
        download_to_file(&client, REC_URL, &stg_rec).await?;
        download_to_file(&client, YML_URL, &stg_yml).await?;

        let yml_text = std::fs::read_to_string(&stg_yml).map_err(|err| {
            GlideError::Provider(format!(
                "failed to read downloaded {}: {err}",
                stg_yml.display()
            ))
        })?;
        let dict_text = extract_dict_from_inference_yml(&yml_text)?;
        atomic_write_bytes(&stg_dict, dict_text.as_bytes())?;

        let verify_dir = staging.clone();
        let verify_res = tokio::task::spawn_blocking(move || {
            QppOcrEngine::new(QppOcrConfig {
                models_dir: verify_dir,
                tier: QppOcrTier::Tiny,
                verify_sha256: true,
                ..QppOcrConfig::default()
            })
        })
        .await
        .map_err(|err| GlideError::Provider(format!("OCR verification task failed: {err}")))?;

        if let Err(err) = verify_res {
            return Err(GlideError::Provider(format!(
                "installed OCR models failed SHA-256 verification: {err}"
            )));
        }

        let tiny_dir = models_dir.join("tiny");
        std::fs::create_dir_all(&tiny_dir).map_err(|err| {
            GlideError::Provider(format!(
                "failed to create OCR directory {}: {err}",
                tiny_dir.display()
            ))
        })?;

        for (src, dst) in [
            (stg_det, tiny_dir.join("det.onnx")),
            (stg_rec, tiny_dir.join("rec.onnx")),
            (stg_yml, tiny_dir.join("inference.yml")),
            (stg_dict, models_dir.join("dict.txt")),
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
    fn extracts_character_dict_from_inference_yml() {
        let yml = "\
PostProcess:
  name: CTCLabelDecode
  character_dict:
    - ' '
    - '!'
    - ''''
    - \"a\"
    - x
OtherKey: value
";
        let dict = extract_dict_from_inference_yml(yml).expect("should parse character_dict");
        assert_eq!(dict, " \n!\n'\na\nx");

        let empty_yml = "PostProcess:\n  name: CTCLabelDecode\n";
        assert!(extract_dict_from_inference_yml(empty_yml).is_err());
    }
}
