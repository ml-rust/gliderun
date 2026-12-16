//! Self-update support for `gliderun` via GitHub Releases with SHA-256 verification.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::time::Duration;

use sha2::{Digest, Sha256};

const GITHUB_REPO: &str = "ml-rust/gliderun";
const USER_AGENT: &str = "gliderun-cli";
const CURRENT_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Maps `(os, arch)` (from `std::env::consts::{OS, ARCH}`) to the expected GitHub Release asset name.
pub fn platform_asset_name(os: &str, arch: &str) -> Result<&'static str, String> {
    match (os, arch) {
        ("linux", "x86_64") => Ok("gliderun-cli-linux-x86_64"),
        ("macos", "aarch64") => Ok("gliderun-cli-macos-aarch64"),
        ("windows", "x86_64") => Ok("gliderun-cli-windows-x86_64.exe"),
        _ => Err(format!(
            "unsupported platform for self-update: {os}/{arch} (supported: linux/x86_64, macos/aarch64, windows/x86_64)"
        )),
    }
}

/// Parses a `SHA256SUMS.txt` file and returns the lowercase 64-char hex digest matching `asset_name`
/// (comparing by basename for `<64-hex>  <filename>` or `<64-hex> *<filename>` lines).
pub fn parse_sha256sums(contents: &str, asset_name: &str) -> Option<String> {
    for raw_line in contents.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let Some((hash_part, rest)) = line.split_once(char::is_whitespace) else {
            continue;
        };
        if hash_part.len() != 64 || !hash_part.bytes().all(|b| b.is_ascii_hexdigit()) {
            continue;
        }
        let rest_trimmed = rest.trim_start();
        let file_part = rest_trimmed
            .strip_prefix('*')
            .unwrap_or(rest_trimmed)
            .trim();
        if file_part.is_empty() {
            continue;
        }
        let basename = file_part.rsplit(['/', '\\']).next().unwrap_or(file_part);
        if basename == asset_name {
            return Some(hash_part.to_ascii_lowercase());
        }
    }
    None
}

/// Computes the lowercase hexadecimal SHA-256 digest of `bytes`.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut hex = String::with_capacity(64);
    for byte in digest {
        let _ = write!(hex, "{byte:02x}");
    }
    hex
}

fn parse_semver_tuple(raw: &str) -> Option<(u64, u64, u64)> {
    let trimmed = raw.trim();
    let no_v = trimmed
        .strip_prefix('v')
        .or_else(|| trimmed.strip_prefix('V'))
        .unwrap_or(trimmed);
    let core = no_v.split(['-', '+']).next().unwrap_or(no_v);
    let mut parts = core.split('.');
    let major = parts.next()?.parse::<u64>().ok()?;
    let minor = parts.next()?.parse::<u64>().ok()?;
    let patch = parts.next()?.parse::<u64>().ok()?;
    if parts.next().is_some() {
        return None;
    }
    Some((major, minor, patch))
}

/// Returns `true` if `candidate` has a strictly greater `(major, minor, patch)` version than `current`.
pub fn is_newer_version(current: &str, candidate: &str) -> bool {
    match (parse_semver_tuple(current), parse_semver_tuple(candidate)) {
        (Some(curr), Some(cand)) => cand > curr,
        _ => false,
    }
}

fn old_exe_path(exe: &Path) -> PathBuf {
    let mut old = exe.as_os_str().to_os_string();
    old.push(".old");
    PathBuf::from(old)
}

/// Best-effort cleanup of `<current_exe>.old` left behind by a Windows self-update.
pub fn cleanup_old_exe() {
    if let Ok(exe) = std::env::current_exe() {
        let old = old_exe_path(&exe);
        if old.exists() {
            let _ = std::fs::remove_file(&old);
        }
    }
}

/// Checks for or installs a self-update of `gliderun-cli` from GitHub Releases.
pub async fn run_update(check_only: bool, version: Option<&str>) -> Result<(), String> {
    let release_url = match version {
        Some(ver) => {
            let trimmed = ver.trim();
            let normalized = trimmed
                .strip_prefix('v')
                .or_else(|| trimmed.strip_prefix('V'))
                .unwrap_or(trimmed);
            if normalized.is_empty() {
                return Err("target --version cannot be empty".to_string());
            }
            format!("https://api.github.com/repos/{GITHUB_REPO}/releases/tags/v{normalized}")
        }
        None => format!("https://api.github.com/repos/{GITHUB_REPO}/releases/latest"),
    };

    let client = reqwest::Client::builder()
        .user_agent(USER_AGENT)
        .timeout(Duration::from_secs(120))
        .build()
        .map_err(|err| format!("failed to build HTTP client: {err}"))?;

    let release_resp = client
        .get(&release_url)
        .header(reqwest::header::ACCEPT, "application/vnd.github+json")
        .send()
        .await
        .map_err(|err| format!("failed to query GitHub Releases ({release_url}): {err}"))?;

    if !release_resp.status().is_success() {
        return Err(format!(
            "GitHub Releases API returned HTTP {} for {release_url}",
            release_resp.status()
        ));
    }

    let release: serde_json::Value = release_resp
        .json()
        .await
        .map_err(|err| format!("failed to parse GitHub release metadata: {err}"))?;

    let tag_name = release
        .get("tag_name")
        .and_then(|v| v.as_str())
        .ok_or_else(|| "GitHub release metadata missing `tag_name`".to_string())?;

    let newer = is_newer_version(CURRENT_VERSION, tag_name);

    if check_only {
        println!("Current version: v{CURRENT_VERSION}");
        println!("Latest release:  {tag_name}");
        if newer {
            println!("Update available: v{CURRENT_VERSION} -> {tag_name}");
        } else {
            println!("Up to date.");
        }
        return Ok(());
    }

    if version.is_none() && !newer {
        println!("Already on the latest version (v{CURRENT_VERSION})");
        return Ok(());
    }

    let asset_name = platform_asset_name(std::env::consts::OS, std::env::consts::ARCH)?;

    let assets = release
        .get("assets")
        .and_then(|v| v.as_array())
        .ok_or_else(|| format!("release {tag_name} does not contain an assets list"))?;

    let find_asset_url = |name: &str| -> Result<&str, String> {
        assets
            .iter()
            .find(|asset| asset.get("name").and_then(|v| v.as_str()) == Some(name))
            .and_then(|asset| asset.get("browser_download_url").and_then(|v| v.as_str()))
            .ok_or_else(|| format!("release {tag_name} is missing asset `{name}`"))
    };

    let sums_url = find_asset_url("SHA256SUMS.txt")?;
    let binary_url = find_asset_url(asset_name)?;

    let sums_resp = client
        .get(sums_url)
        .send()
        .await
        .map_err(|err| format!("failed to download SHA256SUMS.txt: {err}"))?;
    if !sums_resp.status().is_success() {
        return Err(format!(
            "failed to download SHA256SUMS.txt: HTTP {}",
            sums_resp.status()
        ));
    }
    let sums_text = sums_resp
        .text()
        .await
        .map_err(|err| format!("failed to read SHA256SUMS.txt: {err}"))?;

    let expected_sha256 = parse_sha256sums(&sums_text, asset_name).ok_or_else(|| {
        format!("SHA256SUMS.txt in release {tag_name} has no checksum for `{asset_name}`")
    })?;

    let bin_resp = client
        .get(binary_url)
        .send()
        .await
        .map_err(|err| format!("failed to download `{asset_name}`: {err}"))?;
    if !bin_resp.status().is_success() {
        return Err(format!(
            "failed to download `{asset_name}`: HTTP {}",
            bin_resp.status()
        ));
    }
    let bytes = bin_resp
        .bytes()
        .await
        .map_err(|err| format!("failed to read `{asset_name}` download body: {err}"))?;

    let actual_sha256 = sha256_hex(&bytes);
    if actual_sha256 != expected_sha256 {
        return Err(format!(
            "SHA-256 checksum mismatch for `{asset_name}`: expected {expected_sha256}, got {actual_sha256}"
        ));
    }

    let current_exe = std::env::current_exe()
        .map_err(|err| format!("failed to locate current executable: {err}"))?;
    let parent = current_exe.parent().ok_or_else(|| {
        format!(
            "current executable `{}` has no parent directory",
            current_exe.display()
        )
    })?;

    let exe_name = current_exe
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("gliderun");
    let staged_path = parent.join(format!(".{exe_name}.update-{}.tmp", std::process::id()));

    if let Err(err) = std::fs::write(&staged_path, &bytes) {
        let _ = std::fs::remove_file(&staged_path);
        return Err(format!(
            "failed to write staged binary `{}`: {err}",
            staged_path.display()
        ));
    }

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if let Err(err) =
            std::fs::set_permissions(&staged_path, std::fs::Permissions::from_mode(0o755))
        {
            let _ = std::fs::remove_file(&staged_path);
            return Err(format!(
                "failed to set executable permissions on `{}`: {err}",
                staged_path.display()
            ));
        }
    }

    #[cfg(windows)]
    {
        let old_exe = old_exe_path(&current_exe);
        if old_exe.exists() {
            let _ = std::fs::remove_file(&old_exe);
        }
        if let Err(err) = std::fs::rename(&current_exe, &old_exe) {
            let _ = std::fs::remove_file(&staged_path);
            return Err(format!(
                "failed to move running executable `{}` aside: {err}",
                current_exe.display()
            ));
        }
        if let Err(err) = std::fs::rename(&staged_path, &current_exe) {
            let _ = std::fs::rename(&old_exe, &current_exe);
            let _ = std::fs::remove_file(&staged_path);
            return Err(format!(
                "failed to replace `{}` with staged binary: {err}",
                current_exe.display()
            ));
        }
    }

    #[cfg(not(windows))]
    {
        if let Err(err) = std::fs::rename(&staged_path, &current_exe) {
            let _ = std::fs::remove_file(&staged_path);
            return Err(format!(
                "failed to replace `{}` with staged binary: {err}",
                current_exe.display()
            ));
        }
    }

    println!("Updated gliderun-cli v{CURRENT_VERSION} -> {tag_name} (SHA-256 verified)");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn platform_asset_name_maps_supported_targets() {
        assert_eq!(
            platform_asset_name("linux", "x86_64"),
            Ok("gliderun-cli-linux-x86_64")
        );
        assert_eq!(
            platform_asset_name("macos", "aarch64"),
            Ok("gliderun-cli-macos-aarch64")
        );
        assert_eq!(
            platform_asset_name("windows", "x86_64"),
            Ok("gliderun-cli-windows-x86_64.exe")
        );
    }

    #[test]
    fn platform_asset_name_rejects_unsupported_targets() {
        assert!(platform_asset_name("linux", "aarch64").is_err());
        assert!(platform_asset_name("macos", "x86_64").is_err());
        assert!(platform_asset_name("freebsd", "x86_64").is_err());
    }

    #[test]
    fn parse_sha256sums_handles_standard_and_binary_formats() {
        let linux_hash = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
        let mac_hash = "ABCDEF0123456789ABCDEF0123456789ABCDEF0123456789ABCDEF0123456789";
        let win_hash = "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210";

        let sums = format!(
            "# release checksums\n\
             \n\
             {linux_hash}  gliderun-cli-linux-x86_64\n\
             {mac_hash} *./dist/gliderun-cli-macos-aarch64\r\n\
             {win_hash} *target\\release\\gliderun-cli-windows-x86_64.exe\n\
             not-a-valid-hash  gliderun-cli-other\n"
        );

        assert_eq!(
            parse_sha256sums(&sums, "gliderun-cli-linux-x86_64"),
            Some(linux_hash.to_string())
        );
        assert_eq!(
            parse_sha256sums(&sums, "gliderun-cli-macos-aarch64"),
            Some(mac_hash.to_ascii_lowercase())
        );
        assert_eq!(
            parse_sha256sums(&sums, "gliderun-cli-windows-x86_64.exe"),
            Some(win_hash.to_string())
        );
        assert_eq!(parse_sha256sums(&sums, "gliderun-cli-other"), None);
        assert_eq!(parse_sha256sums(&sums, "missing-asset"), None);
    }

    #[test]
    fn sha256_hex_matches_known_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn is_newer_version_compares_semver_tuples() {
        assert!(is_newer_version("0.1.2", "v0.1.3"));
        assert!(is_newer_version("0.1.2", "0.2.0"));
        assert!(is_newer_version("0.1.2", "1.0.0"));
        assert!(is_newer_version("v0.1.2", "v0.1.3-rc.1"));

        assert!(!is_newer_version("0.1.2", "v0.1.2"));
        assert!(!is_newer_version("0.1.2", "0.1.1"));
        assert!(!is_newer_version("0.1.2-beta.1", "v0.1.2"));
        assert!(!is_newer_version("0.1.2", "invalid"));
        assert!(!is_newer_version("invalid", "0.1.3"));
    }
}
