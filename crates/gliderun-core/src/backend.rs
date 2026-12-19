//! Platform desktop backend wrapper built on `axp-cu` 0.12.

use axp_cu::linux::LinuxBackend;
use axp_cu::macos::MacOsBackend;
use axp_cu::windows::WindowsBackend;
use axp_cu::{
    A11yEvent, A11yEventSubscription, A11yReader, A11ySnapshot, BoxFuture, ClickButton, Clipboard,
    CuError, CuResult, DisplayGeometry, ExecResult, InputCoordSpace, InputInjector, MonitorInfo,
    PermissionCheck, PermissionReport, RawFrame, ScreenCapture, Screenshot, ShellExecutor,
    WindowInfo, WindowManager,
};
use serde::{Deserialize, Serialize};
#[cfg(test)]
use std::sync::Arc;

/// Selected computer-use backend kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BackendKind {
    /// Detect native backend from host OS (`linux`, `macos`, `windows`).
    Auto,
    /// Linux X11/Wayland backend (`axp_cu::linux::LinuxBackend`).
    Linux,
    /// macOS CoreGraphics/Accessibility backend (`axp_cu::macos::MacOsBackend`).
    Macos,
    /// Windows Win32/UI Automation backend (`axp_cu::windows::WindowsBackend`).
    Windows,
    /// Offline scripted demo backend (requires zero OS permissions).
    Demo,
}

#[cfg(test)]
pub trait MockBackend:
    ScreenCapture + InputInjector + A11yReader + ShellExecutor + Clipboard + WindowManager + Send + Sync
{
}

#[cfg(test)]
impl<T> MockBackend for T where
    T: ScreenCapture
        + InputInjector
        + A11yReader
        + ShellExecutor
        + Clipboard
        + WindowManager
        + Send
        + Sync
{
}

/// Unified desktop backend delegating to `axp-cu` 0.12 or an offline demo stub.
pub enum DesktopBackend {
    Linux(LinuxBackend),
    Macos(MacOsBackend),
    Windows(WindowsBackend),
    Demo,
    #[cfg(test)]
    Mock(Arc<dyn MockBackend>),
}

impl DesktopBackend {
    /// Resolves a [`BackendKind`] for the current host OS.
    pub fn resolve(kind: BackendKind) -> CuResult<Self> {
        Self::resolve_for_os(kind, std::env::consts::OS)
    }

    /// Resolves a [`BackendKind`] for an explicit OS identifier (`"linux"`, `"macos"`, `"windows"`).
    pub fn resolve_for_os(kind: BackendKind, host_os: &str) -> CuResult<Self> {
        match kind {
            BackendKind::Demo => Ok(Self::Demo),
            BackendKind::Linux => Ok(Self::Linux(LinuxBackend::new())),
            BackendKind::Macos => Ok(Self::Macos(MacOsBackend::new())),
            BackendKind::Windows => Ok(Self::Windows(WindowsBackend::new())),
            BackendKind::Auto => match host_os {
                "linux" => Ok(Self::Linux(LinuxBackend::new())),
                "macos" => Ok(Self::Macos(MacOsBackend::new())),
                "windows" => Ok(Self::Windows(WindowsBackend::new())),
                other => Err(CuError::Backend(format!(
                    "unsupported host OS for native backend: {other}"
                ))),
            },
        }
    }

    /// Short human-readable label for this backend.
    pub fn label(&self) -> &'static str {
        match self {
            Self::Linux(_) => "linux",
            Self::Macos(_) => "macos",
            Self::Windows(_) => "windows",
            Self::Demo => "demo (offline)",
            #[cfg(test)]
            Self::Mock(_) => "mock (test)",
        }
    }

    /// Returns `true` when backed by a real native OS desktop (Linux, macOS, or Windows).
    pub fn is_native_os(&self) -> bool {
        matches!(self, Self::Linux(_) | Self::Macos(_) | Self::Windows(_))
    }

    /// Launches a local application, folder, or URL using the native OS opener.
    pub async fn open_target(&self, target: &str) -> CuResult<ExecResult> {
        let trimmed = target.trim();
        if trimmed.is_empty() {
            return Err(CuError::InvalidInput("open target cannot be empty".into()));
        }
        if matches!(self, Self::Demo) {
            return Ok(ExecResult {
                status: "ok".to_string(),
                output: format!("demo: opened {trimmed}"),
                error: String::new(),
                returncode: 0,
            });
        }

        let is_url_or_path = trimmed.starts_with("http://")
            || trimmed.starts_with("https://")
            || trimmed.starts_with("file://")
            || trimmed.starts_with("mailto:")
            || trimmed.starts_with('/')
            || trimmed.starts_with("~/")
            || trimmed.starts_with("./")
            || (trimmed.len() >= 3 && trimmed.as_bytes()[1] == b':');

        if !is_url_or_path {
            // If an existing window already matches this app name, focus it immediately via axp-cu 0.17 WindowManager.
            if let Ok(win) = self.focus_window(trimmed).await {
                return Ok(ExecResult {
                    status: "ok".to_string(),
                    output: format!("focused existing window `{}`", win.title),
                    error: String::new(),
                    returncode: 0,
                });
            }
            if let Some((launched, focus_hints)) = try_launch_app_by_name(trimmed)? {
                // Poll axp-cu 0.17 WindowManager up to ~2.4s to bring the newly launched window to the foreground.
                'poll: for _ in 0..20 {
                    tokio::time::sleep(std::time::Duration::from_millis(120)).await;
                    if self.focus_window(trimmed).await.is_ok() {
                        break 'poll;
                    }
                    for hint in &focus_hints {
                        if self.focus_window(hint).await.is_ok() {
                            break 'poll;
                        }
                    }
                }
                return Ok(ExecResult {
                    status: "ok".to_string(),
                    output: launched,
                    error: String::new(),
                    returncode: 0,
                });
            }
        }

        axp_cu::open_target(trimmed)?;

        Ok(ExecResult {
            status: "ok".to_string(),
            output: format!("launched {trimmed} via axp-cu"),
            error: String::new(),
            returncode: 0,
        })
    }
}

/// Resolves common Windows built-in/UWP application display names to their launch target
/// and friendly window-focus hints.
#[must_use]
pub fn resolve_windows_app_alias(target: &str) -> Option<(&'static str, &'static [&'static str])> {
    match target.trim().to_ascii_lowercase().as_str() {
        "calculator" => Some(("calc.exe", &["Calculator", "calc"])),
        "notepad" => Some(("notepad.exe", &["Notepad"])),
        "paint" => Some(("mspaint.exe", &["Paint"])),
        "task manager" => Some(("taskmgr.exe", &["Task Manager"])),
        "file explorer" | "explorer" => Some(("explorer.exe", &["File Explorer"])),
        "command prompt" | "cmd" => Some(("cmd.exe", &["Command Prompt"])),
        "terminal" | "windows terminal" => Some(("wt.exe", &["Terminal"])),
        "snipping tool" => Some(("snippingtool.exe", &["Snipping Tool"])),
        "settings" => Some(("ms-settings:", &["Settings"])),
        _ => None,
    }
}

/// Attempts to launch an installed desktop application by display name (e.g. `"Notes"`,
/// `"Google Chrome"`, `"Calculator"`) using native OS app metadata rather than hardcoded lists.
fn try_launch_app_by_name(name: &str) -> CuResult<Option<(String, Vec<String>)>> {
    if name.starts_with('-') || name.chars().any(|c| c.is_control() || c == '\0') {
        return Err(CuError::InvalidInput(format!(
            "invalid application name: `{name}`"
        )));
    }

    #[cfg(target_os = "macos")]
    {
        let status = std::process::Command::new("open")
            .args(["-a", name])
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status();
        if matches!(status, Ok(s) if s.success()) {
            return Ok(Some((
                format!("launched app `{name}` via open -a"),
                vec![name.to_string()],
            )));
        }
        Ok(None)
    }

    #[cfg(target_os = "linux")]
    {
        if let Some((cmd, args)) = find_linux_desktop_exec(name) {
            std::process::Command::new(&cmd)
                .args(&args)
                .stdin(std::process::Stdio::null())
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .spawn()
                .map_err(|err| CuError::Backend(format!("failed to launch `{cmd}`: {err}")))?;
            let hint = std::path::Path::new(&cmd)
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or(&cmd)
                .to_string();
            return Ok(Some((format!("launched app `{name}` ({cmd})"), vec![hint])));
        }

        // Single-token executable directly on PATH (e.g. "mousepad", "firefox").
        if !name.contains(char::is_whitespace)
            && !name.contains('/')
            && which_in_path(name).is_some()
        {
            std::process::Command::new(name)
                .stdin(std::process::Stdio::null())
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .spawn()
                .map_err(|err| CuError::Backend(format!("failed to launch `{name}`: {err}")))?;
            return Ok(Some((
                format!("launched executable `{name}`"),
                vec![name.to_string()],
            )));
        }
        Ok(None)
    }

    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;

        validate_windows_app_name(name)?;

        if let Some((exe_or_uri, focus_hints)) = resolve_windows_app_alias(name) {
            let hints: Vec<String> = focus_hints.iter().map(|s| (*s).to_string()).collect();
            if exe_or_uri == "ms-settings:" {
                std::process::Command::new("cmd")
                    .args(["/C", "start", "", "ms-settings:"])
                    .creation_flags(CREATE_NO_WINDOW)
                    .stdin(std::process::Stdio::null())
                    .stdout(std::process::Stdio::null())
                    .stderr(std::process::Stdio::null())
                    .spawn()
                    .map_err(|err| CuError::Backend(format!("failed to launch `{name}`: {err}")))?;
                return Ok(Some((format!("launched `{name}` via ms-settings:"), hints)));
            }
            std::process::Command::new(exe_or_uri)
                .stdin(std::process::Stdio::null())
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .spawn()
                .map_err(|err| {
                    CuError::Backend(format!("failed to launch `{exe_or_uri}`: {err}"))
                })?;
            return Ok(Some((format!("launched `{name}` ({exe_or_uri})"), hints)));
        }

        let mut dirs = Vec::new();
        if let Some(appdata) = std::env::var_os("APPDATA") {
            dirs.push(
                std::path::PathBuf::from(appdata)
                    .join("Microsoft")
                    .join("Windows")
                    .join("Start Menu")
                    .join("Programs"),
            );
        }
        if let Some(programdata) = std::env::var_os("PROGRAMDATA") {
            dirs.push(
                std::path::PathBuf::from(programdata)
                    .join("Microsoft")
                    .join("Windows")
                    .join("Start Menu")
                    .join("Programs"),
            );
        }

        if let Some(lnk_path) = find_windows_shortcut_in_dirs(name, &dirs) {
            let mut cmd = std::process::Command::new("cmd");
            cmd.args(["/C", "start", ""])
                .arg(&lnk_path)
                .stdin(std::process::Stdio::null())
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null());
            #[cfg(windows)]
            {
                use std::os::windows::process::CommandExt;
                cmd.creation_flags(0x0800_0000);
            }
            cmd.spawn().map_err(|err| {
                CuError::Backend(format!("failed to launch `{}`: {err}", lnk_path.display()))
            })?;
            let hint = lnk_path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or(name)
                .to_string();
            return Ok(Some((
                format!("launched app `{name}` ({})", lnk_path.display()),
                vec![hint],
            )));
        }

        if !name.contains(char::is_whitespace)
            && !name.contains('/')
            && !name.contains('\\')
            && let Some(exe_path) = which_in_path(name)
        {
            let is_batch = exe_path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("cmd") || e.eq_ignore_ascii_case("bat"));
            let mut cmd = if is_batch {
                let mut c = std::process::Command::new("cmd");
                c.arg("/C").arg(&exe_path);
                #[cfg(windows)]
                {
                    use std::os::windows::process::CommandExt;
                    c.creation_flags(0x0800_0000);
                }
                c
            } else {
                std::process::Command::new(&exe_path)
            };
            cmd.stdin(std::process::Stdio::null())
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .spawn()
                .map_err(|err| CuError::Backend(format!("failed to launch `{name}`: {err}")))?;
            return Ok(Some((
                format!("launched executable `{name}`"),
                vec![name.to_string()],
            )));
        }

        if !name.contains('/') && !name.contains('\\') {
            use std::os::windows::process::CommandExt;

            let exe_name = if name.to_ascii_lowercase().ends_with(".exe") {
                name.to_string()
            } else {
                format!("{name}.exe")
            };
            for hive in ["HKCU", "HKLM"] {
                let key = format!(
                    "{hive}\\SOFTWARE\\Microsoft\\Windows\\CurrentVersion\\App Paths\\{exe_name}"
                );
                let mut reg_cmd = std::process::Command::new("reg");
                reg_cmd
                    .args(["query", &key, "/ve"])
                    .stdin(std::process::Stdio::null())
                    .creation_flags(0x0800_0000);
                if let Ok(out) = reg_cmd.output()
                    && out.status.success()
                    && let Some(exe_path) = parse_reg_sz_path(&String::from_utf8_lossy(&out.stdout))
                    && exe_path.is_file()
                {
                    let mut app_cmd = std::process::Command::new(&exe_path);
                    app_cmd
                        .stdin(std::process::Stdio::null())
                        .stdout(std::process::Stdio::null())
                        .stderr(std::process::Stdio::null())
                        .creation_flags(0x0800_0000);
                    app_cmd.spawn().map_err(|err| {
                        CuError::Backend(format!(
                            "failed to launch `{}`: {err}",
                            exe_path.display()
                        ))
                    })?;
                    return Ok(Some((
                        format!("launched app `{name}` ({})", exe_path.display()),
                        vec![name.to_string()],
                    )));
                }
            }
        }
        Ok(None)
    }

    #[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
    {
        let _ = name;
        Ok(None)
    }
}

#[cfg(windows)]
fn parse_reg_sz_path(stdout: &str) -> Option<std::path::PathBuf> {
    for line in stdout.lines() {
        if let Some((_, rhs)) = line.split_once("REG_SZ") {
            let cleaned = rhs.trim().trim_matches('"').trim();
            if !cleaned.is_empty() {
                return Some(std::path::PathBuf::from(cleaned));
            }
        }
    }
    None
}

#[cfg(any(target_os = "windows", test))]
fn validate_windows_app_name(name: &str) -> CuResult<()> {
    if name.trim().is_empty()
        || name.starts_with('-')
        || name.chars().any(|c| {
            c.is_control()
                || c == '\0'
                || matches!(
                    c,
                    '&' | '|' | ';' | '<' | '>' | '^' | '%' | '`' | '$' | '"' | '\'' | '\n' | '\r'
                )
        })
    {
        return Err(CuError::InvalidInput(format!(
            "invalid Windows application name: `{name}`"
        )));
    }
    Ok(())
}

#[cfg(any(target_os = "windows", test))]
fn find_windows_shortcut_in_dirs(
    name: &str,
    dirs: &[std::path::PathBuf],
) -> Option<std::path::PathBuf> {
    let needle = name.trim().to_ascii_lowercase();
    if needle.is_empty() {
        return None;
    }

    let mut substring_match: Option<std::path::PathBuf> = None;
    for dir in dirs {
        if let Some(exact) = scan_windows_shortcuts_recursive(dir, &needle, 0, &mut substring_match)
        {
            return Some(exact);
        }
    }
    substring_match
}

#[cfg(any(target_os = "windows", test))]
fn scan_windows_shortcuts_recursive(
    dir: &std::path::Path,
    needle: &str,
    depth: usize,
    substring_match: &mut Option<std::path::PathBuf>,
) -> Option<std::path::PathBuf> {
    if depth > 4 {
        return None;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return None;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if entry.file_type().is_ok_and(|ft| ft.is_dir()) {
            if depth < 4
                && let Some(exact) =
                    scan_windows_shortcuts_recursive(&path, needle, depth + 1, substring_match)
            {
                return Some(exact);
            }
            continue;
        }
        if !path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("lnk"))
        {
            continue;
        }
        let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
            continue;
        };
        let stem_lower = stem.to_ascii_lowercase();
        if stem_lower == needle {
            return Some(path);
        }
        if substring_match.is_none() && stem_lower.contains(needle) {
            *substring_match = Some(path);
        }
    }
    None
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
fn which_in_path(bin: &str) -> Option<std::path::PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let candidate = dir.join(bin);
        if candidate.is_file() {
            return Some(candidate);
        }
        #[cfg(target_os = "windows")]
        if std::path::Path::new(bin).extension().is_none() {
            for ext in ["exe", "cmd", "bat"] {
                let with_ext = dir.join(format!("{bin}.{ext}"));
                if with_ext.is_file() {
                    return Some(with_ext);
                }
            }
        }
    }
    None
}

#[cfg(target_os = "linux")]
fn find_linux_desktop_exec(query: &str) -> Option<(String, Vec<String>)> {
    let home = std::env::var_os("HOME").map(std::path::PathBuf::from);
    let mut dirs = Vec::new();
    if let Some(h) = &home {
        dirs.push(h.join("Desktop"));
        dirs.push(h.join(".local/share/applications"));
    }
    dirs.push(std::path::PathBuf::from("/usr/local/share/applications"));
    dirs.push(std::path::PathBuf::from("/usr/share/applications"));

    let needle = query.trim().to_ascii_lowercase();
    let mut prefix_match: Option<(String, Vec<String>)> = None;

    for dir in dirs {
        let Ok(entries) = std::fs::read_dir(dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("desktop") {
                continue;
            }
            let Ok(content) = std::fs::read_to_string(&path) else {
                continue;
            };
            let Some((entry_name, exec_line)) = parse_desktop_entry(&content) else {
                continue;
            };
            let lower_name = entry_name.to_ascii_lowercase();
            let stem = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if lower_name == needle || stem == needle {
                return split_desktop_exec(&exec_line);
            }
            if prefix_match.is_none()
                && (lower_name.starts_with(&needle) || stem.starts_with(&needle))
            {
                prefix_match = split_desktop_exec(&exec_line);
            }
        }
    }
    prefix_match
}

#[cfg(any(target_os = "linux", test))]
fn parse_desktop_entry(content: &str) -> Option<(String, String)> {
    let mut in_main = false;
    let mut name = None;
    let mut exec = None;
    for raw in content.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if line.starts_with('[') {
            in_main = line == "[Desktop Entry]";
            continue;
        }
        if !in_main {
            continue;
        }
        if name.is_none()
            && let Some(val) = line.strip_prefix("Name=")
        {
            name = Some(val.trim().to_string());
        } else if exec.is_none()
            && let Some(val) = line.strip_prefix("Exec=")
        {
            exec = Some(val.trim().to_string());
        }
    }
    Some((name?, exec?))
}

#[cfg(any(target_os = "linux", test))]
fn split_desktop_exec(exec_line: &str) -> Option<(String, Vec<String>)> {
    let mut parts = Vec::new();
    for token in exec_line.split_whitespace() {
        let clean = token.trim_matches('"');
        // Strip freedesktop field codes (%u, %U, %f, %F, %i, %c, %k).
        if clean.starts_with('%') && clean.len() == 2 {
            continue;
        }
        if !clean.is_empty() {
            parts.push(clean.to_string());
        }
    }
    let cmd = parts.first()?.clone();
    Some((cmd, parts.into_iter().skip(1).collect()))
}

impl ScreenCapture for DesktopBackend {
    fn capture_screen(&self) -> BoxFuture<'_, CuResult<Screenshot>> {
        match self {
            Self::Linux(b) => b.capture_screen(),
            Self::Macos(b) => b.capture_screen(),
            Self::Windows(b) => b.capture_screen(),
            #[cfg(test)]
            Self::Mock(b) => b.capture_screen(),
            Self::Demo => Box::pin(async {
                Ok(Screenshot {
                    bytes: Vec::new(),
                    mime_type: "image/jpeg".to_string(),
                    width: Some(1280),
                    height: Some(720),
                })
            }),
        }
    }

    fn capture_raw(&self) -> BoxFuture<'_, CuResult<Option<RawFrame>>> {
        match self {
            Self::Linux(b) => b.capture_raw(),
            Self::Macos(b) => b.capture_raw(),
            Self::Windows(b) => b.capture_raw(),
            #[cfg(test)]
            Self::Mock(b) => b.capture_raw(),
            Self::Demo => Box::pin(async { Ok(None) }),
        }
    }

    fn capture_window<'a>(&'a self, window_id: &'a str) -> BoxFuture<'a, CuResult<Screenshot>> {
        match self {
            Self::Linux(b) => b.capture_window(window_id),
            Self::Macos(b) => b.capture_window(window_id),
            Self::Windows(b) => b.capture_window(window_id),
            #[cfg(test)]
            Self::Mock(b) => b.capture_window(window_id),
            Self::Demo => {
                let matched = axp_cu::window_id_matches("demo-win-1", window_id);
                Box::pin(async move {
                    if matched {
                        Ok(Screenshot {
                            bytes: Vec::new(),
                            mime_type: "image/jpeg".to_string(),
                            width: Some(800),
                            height: Some(600),
                        })
                    } else {
                        Err(CuError::Backend(format!(
                            "demo window `{window_id}` not found"
                        )))
                    }
                })
            }
        }
    }

    fn capture_window_raw<'a>(
        &'a self,
        window_id: &'a str,
    ) -> BoxFuture<'a, CuResult<Option<RawFrame>>> {
        match self {
            Self::Linux(b) => b.capture_window_raw(window_id),
            Self::Macos(b) => b.capture_window_raw(window_id),
            Self::Windows(b) => b.capture_window_raw(window_id),
            #[cfg(test)]
            Self::Mock(b) => b.capture_window_raw(window_id),
            Self::Demo => {
                let matched = axp_cu::window_id_matches("demo-win-1", window_id);
                Box::pin(async move {
                    if matched {
                        Ok(Some(RawFrame {
                            width: 800,
                            height: 600,
                            format: axp_cu::PixelFormat::Rgba8,
                            bytes: vec![240u8; 800 * 600 * 4],
                            display: Some(axp_cu::DisplayGeometry {
                                origin_x: 100,
                                origin_y: 80,
                                width_pt: 800,
                                height_pt: 600,
                                scale_factor: 1.0,
                                physical_origin_x: 100,
                                physical_origin_y: 80,
                                physical_width: 800,
                                physical_height: 600,
                                input_space: axp_cu::InputCoordSpace::LogicalPoints,
                            }),
                        }))
                    } else {
                        Err(CuError::Backend(format!(
                            "demo window `{window_id}` not found"
                        )))
                    }
                })
            }
        }
    }

    fn cursor_state(&self) -> BoxFuture<'_, CuResult<Option<axp_cu::CursorState>>> {
        match self {
            Self::Linux(b) => b.cursor_state(),
            Self::Macos(b) => b.cursor_state(),
            Self::Windows(b) => b.cursor_state(),
            #[cfg(test)]
            Self::Mock(b) => b.cursor_state(),
            Self::Demo => Box::pin(async { Ok(None) }),
        }
    }

    fn active_window(&self) -> BoxFuture<'_, CuResult<Option<WindowInfo>>> {
        match self {
            Self::Linux(b) => b.active_window(),
            Self::Macos(b) => b.active_window(),
            Self::Windows(b) => b.active_window(),
            #[cfg(test)]
            Self::Mock(b) => b.active_window(),
            Self::Demo => Box::pin(async { Ok(None) }),
        }
    }

    fn is_escape_pressed(&self) -> BoxFuture<'_, CuResult<Option<bool>>> {
        match self {
            Self::Linux(b) => b.is_escape_pressed(),
            Self::Macos(b) => b.is_escape_pressed(),
            Self::Windows(b) => b.is_escape_pressed(),
            #[cfg(test)]
            Self::Mock(b) => b.is_escape_pressed(),
            Self::Demo => Box::pin(async { Ok(None) }),
        }
    }

    fn subscribe_physical_input(
        &self,
        tx: tokio::sync::mpsc::Sender<axp_cu::PhysicalInputEvent>,
    ) -> CuResult<Option<axp_cu::PhysicalInputSubscription>> {
        match self {
            Self::Linux(b) => b.subscribe_physical_input(tx),
            Self::Macos(b) => b.subscribe_physical_input(tx),
            Self::Windows(b) => b.subscribe_physical_input(tx),
            #[cfg(test)]
            Self::Mock(b) => b.subscribe_physical_input(tx),
            Self::Demo => Ok(None),
        }
    }

    fn check_permissions(&self) -> BoxFuture<'_, CuResult<PermissionReport>> {
        match self {
            Self::Linux(b) => b.check_permissions(),
            Self::Macos(b) => b.check_permissions(),
            Self::Windows(b) => b.check_permissions(),
            #[cfg(test)]
            Self::Mock(b) => b.check_permissions(),
            Self::Demo => Box::pin(async {
                let ok = PermissionCheck::granted("demo backend requires no OS permissions");
                Ok(PermissionReport {
                    host_os: std::env::consts::OS.to_string(),
                    backend: "demo".to_string(),
                    screen_capture: ok.clone(),
                    accessibility: ok.clone(),
                    input_injection: ok,
                    ready: true,
                })
            }),
        }
    }

    fn list_monitors(&self) -> BoxFuture<'_, CuResult<Vec<MonitorInfo>>> {
        match self {
            Self::Linux(b) => b.list_monitors(),
            Self::Macos(b) => b.list_monitors(),
            Self::Windows(b) => b.list_monitors(),
            #[cfg(test)]
            Self::Mock(b) => b.list_monitors(),
            Self::Demo => Box::pin(async {
                Ok(vec![MonitorInfo {
                    id: "primary".to_string(),
                    name: "Demo Display".to_string(),
                    is_primary: true,
                    geometry: DisplayGeometry {
                        origin_x: 0,
                        origin_y: 0,
                        width_pt: 1280,
                        height_pt: 720,
                        scale_factor: 1.0,
                        physical_origin_x: 0,
                        physical_origin_y: 0,
                        physical_width: 1280,
                        physical_height: 720,
                        input_space: InputCoordSpace::LogicalPoints,
                    },
                }])
            }),
        }
    }

    fn capture_monitor<'a>(&'a self, monitor_id: &'a str) -> BoxFuture<'a, CuResult<Screenshot>> {
        match self {
            Self::Linux(b) => b.capture_monitor(monitor_id),
            Self::Macos(b) => b.capture_monitor(monitor_id),
            Self::Windows(b) => b.capture_monitor(monitor_id),
            #[cfg(test)]
            Self::Mock(b) => b.capture_monitor(monitor_id),
            Self::Demo => self.capture_screen(),
        }
    }

    fn capture_monitor_raw<'a>(
        &'a self,
        monitor_id: &'a str,
    ) -> BoxFuture<'a, CuResult<Option<RawFrame>>> {
        match self {
            Self::Linux(b) => b.capture_monitor_raw(monitor_id),
            Self::Macos(b) => b.capture_monitor_raw(monitor_id),
            Self::Windows(b) => b.capture_monitor_raw(monitor_id),
            #[cfg(test)]
            Self::Mock(b) => b.capture_monitor_raw(monitor_id),
            Self::Demo => self.capture_raw(),
        }
    }
}

impl InputInjector for DesktopBackend {
    fn click(
        &self,
        x: i32,
        y: i32,
        button: ClickButton,
        double: bool,
    ) -> BoxFuture<'_, CuResult<ExecResult>> {
        match self {
            Self::Linux(b) => b.click(x, y, button, double),
            Self::Macos(b) => b.click(x, y, button, double),
            Self::Windows(b) => b.click(x, y, button, double),
            #[cfg(test)]
            Self::Mock(b) => b.click(x, y, button, double),
            Self::Demo => Box::pin(async move {
                Ok(ExecResult {
                    status: "ok".to_string(),
                    output: format!("demo: click ({x}, {y}) double={double}"),
                    error: String::new(),
                    returncode: 0,
                })
            }),
        }
    }

    fn type_text(&self, text: &str, press_enter: bool) -> BoxFuture<'_, CuResult<ExecResult>> {
        match self {
            Self::Linux(b) => b.type_text(text, press_enter),
            Self::Macos(b) => b.type_text(text, press_enter),
            Self::Windows(b) => b.type_text(text, press_enter),
            #[cfg(test)]
            Self::Mock(b) => b.type_text(text, press_enter),
            Self::Demo => {
                let owned = text.to_string();
                Box::pin(async move {
                    Ok(ExecResult {
                        status: "ok".to_string(),
                        output: format!("demo: type \"{owned}\" enter={press_enter}"),
                        error: String::new(),
                        returncode: 0,
                    })
                })
            }
        }
    }

    fn hotkey(&self, keys: &[String]) -> BoxFuture<'_, CuResult<ExecResult>> {
        match self {
            Self::Linux(b) => b.hotkey(keys),
            Self::Macos(b) => b.hotkey(keys),
            Self::Windows(b) => b.hotkey(keys),
            #[cfg(test)]
            Self::Mock(b) => b.hotkey(keys),
            Self::Demo => {
                let joined = keys.join("+");
                Box::pin(async move {
                    Ok(ExecResult {
                        status: "ok".to_string(),
                        output: format!("demo: hotkey {joined}"),
                        error: String::new(),
                        returncode: 0,
                    })
                })
            }
        }
    }

    fn scroll(&self, x: i32, y: i32, clicks: i32) -> BoxFuture<'_, CuResult<ExecResult>> {
        match self {
            Self::Linux(b) => b.scroll(x, y, clicks),
            Self::Macos(b) => b.scroll(x, y, clicks),
            Self::Windows(b) => b.scroll(x, y, clicks),
            #[cfg(test)]
            Self::Mock(b) => b.scroll(x, y, clicks),
            Self::Demo => Box::pin(async move {
                Ok(ExecResult {
                    status: "ok".to_string(),
                    output: format!("demo: scroll {clicks} at ({x}, {y})"),
                    error: String::new(),
                    returncode: 0,
                })
            }),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn mouse_drag(
        &self,
        from_x: i32,
        from_y: i32,
        to_x: i32,
        to_y: i32,
        button: ClickButton,
        duration_ms: u32,
        steps: u16,
    ) -> BoxFuture<'_, CuResult<ExecResult>> {
        match self {
            Self::Linux(b) => b.mouse_drag(from_x, from_y, to_x, to_y, button, duration_ms, steps),
            Self::Macos(b) => b.mouse_drag(from_x, from_y, to_x, to_y, button, duration_ms, steps),
            Self::Windows(b) => {
                b.mouse_drag(from_x, from_y, to_x, to_y, button, duration_ms, steps)
            }
            #[cfg(test)]
            Self::Mock(b) => b.mouse_drag(from_x, from_y, to_x, to_y, button, duration_ms, steps),
            Self::Demo => Box::pin(async move {
                Ok(ExecResult {
                    status: "ok".to_string(),
                    output: format!(
                        "demo: drag ({from_x}, {from_y}) -> ({to_x}, {to_y}) duration_ms={duration_ms} steps={steps}"
                    ),
                    error: String::new(),
                    returncode: 0,
                })
            }),
        }
    }

    fn mouse_move(&self, x: i32, y: i32) -> BoxFuture<'_, CuResult<ExecResult>> {
        match self {
            Self::Linux(b) => b.mouse_move(x, y),
            Self::Macos(b) => b.mouse_move(x, y),
            Self::Windows(b) => b.mouse_move(x, y),
            #[cfg(test)]
            Self::Mock(b) => b.mouse_move(x, y),
            Self::Demo => Box::pin(async move {
                Ok(ExecResult {
                    status: "ok".to_string(),
                    output: format!("demo: mouse_move ({x}, {y})"),
                    error: String::new(),
                    returncode: 0,
                })
            }),
        }
    }

    fn mouse_move_rel(&self, dx: i32, dy: i32) -> BoxFuture<'_, CuResult<ExecResult>> {
        match self {
            Self::Linux(b) => b.mouse_move_rel(dx, dy),
            Self::Macos(b) => b.mouse_move_rel(dx, dy),
            Self::Windows(b) => b.mouse_move_rel(dx, dy),
            #[cfg(test)]
            Self::Mock(b) => b.mouse_move_rel(dx, dy),
            Self::Demo => Box::pin(async move {
                Ok(ExecResult {
                    status: "ok".to_string(),
                    output: format!("demo: mouse_move_rel ({dx}, {dy})"),
                    error: String::new(),
                    returncode: 0,
                })
            }),
        }
    }

    fn mouse_down(
        &self,
        x: i32,
        y: i32,
        button: ClickButton,
    ) -> BoxFuture<'_, CuResult<ExecResult>> {
        match self {
            Self::Linux(b) => b.mouse_down(x, y, button),
            Self::Macos(b) => b.mouse_down(x, y, button),
            Self::Windows(b) => b.mouse_down(x, y, button),
            #[cfg(test)]
            Self::Mock(b) => b.mouse_down(x, y, button),
            Self::Demo => Box::pin(async move {
                Ok(ExecResult {
                    status: "ok".to_string(),
                    output: format!("demo: mouse_down ({x}, {y})"),
                    error: String::new(),
                    returncode: 0,
                })
            }),
        }
    }

    fn mouse_up(&self, x: i32, y: i32, button: ClickButton) -> BoxFuture<'_, CuResult<ExecResult>> {
        match self {
            Self::Linux(b) => b.mouse_up(x, y, button),
            Self::Macos(b) => b.mouse_up(x, y, button),
            Self::Windows(b) => b.mouse_up(x, y, button),
            #[cfg(test)]
            Self::Mock(b) => b.mouse_up(x, y, button),
            Self::Demo => Box::pin(async move {
                Ok(ExecResult {
                    status: "ok".to_string(),
                    output: format!("demo: mouse_up ({x}, {y})"),
                    error: String::new(),
                    returncode: 0,
                })
            }),
        }
    }

    fn mouse_up_current(&self, button: ClickButton) -> BoxFuture<'_, CuResult<ExecResult>> {
        match self {
            Self::Linux(b) => b.mouse_up_current(button),
            Self::Macos(b) => b.mouse_up_current(button),
            Self::Windows(b) => b.mouse_up_current(button),
            #[cfg(test)]
            Self::Mock(b) => b.mouse_up_current(button),
            Self::Demo => Box::pin(async {
                Ok(ExecResult {
                    status: "ok".to_string(),
                    output: "demo: mouse_up_current".to_string(),
                    error: String::new(),
                    returncode: 0,
                })
            }),
        }
    }

    fn mouse_drag_path(
        &self,
        points: &[(i32, i32)],
        button: ClickButton,
        duration_ms: u32,
    ) -> BoxFuture<'_, CuResult<ExecResult>> {
        let points = points.to_vec();
        Box::pin(async move {
            match self {
                Self::Linux(b) => b.mouse_drag_path(&points, button, duration_ms).await,
                Self::Macos(b) => b.mouse_drag_path(&points, button, duration_ms).await,
                Self::Windows(b) => b.mouse_drag_path(&points, button, duration_ms).await,
                #[cfg(test)]
                Self::Mock(b) => b.mouse_drag_path(&points, button, duration_ms).await,
                Self::Demo => Ok(ExecResult {
                    status: "ok".to_string(),
                    output: format!("demo: mouse_drag_path ({} points)", points.len()),
                    error: String::new(),
                    returncode: 0,
                }),
            }
        })
    }

    fn key_press(&self, key: &str, hold_ms: u32) -> BoxFuture<'_, CuResult<ExecResult>> {
        match self {
            Self::Linux(b) => b.key_press(key, hold_ms),
            Self::Macos(b) => b.key_press(key, hold_ms),
            Self::Windows(b) => b.key_press(key, hold_ms),
            #[cfg(test)]
            Self::Mock(b) => b.key_press(key, hold_ms),
            Self::Demo => {
                let owned = key.to_string();
                Box::pin(async move {
                    Ok(ExecResult {
                        status: "ok".to_string(),
                        output: format!("demo: key_press {owned} hold_ms={hold_ms}"),
                        error: String::new(),
                        returncode: 0,
                    })
                })
            }
        }
    }

    fn key_down(&self, key: &str) -> BoxFuture<'_, CuResult<ExecResult>> {
        match self {
            Self::Linux(b) => b.key_down(key),
            Self::Macos(b) => b.key_down(key),
            Self::Windows(b) => b.key_down(key),
            #[cfg(test)]
            Self::Mock(b) => b.key_down(key),
            Self::Demo => {
                let owned = key.to_string();
                Box::pin(async move {
                    Ok(ExecResult {
                        status: "ok".to_string(),
                        output: format!("demo: key_down {owned}"),
                        error: String::new(),
                        returncode: 0,
                    })
                })
            }
        }
    }

    fn key_up(&self, key: &str) -> BoxFuture<'_, CuResult<ExecResult>> {
        match self {
            Self::Linux(b) => b.key_up(key),
            Self::Macos(b) => b.key_up(key),
            Self::Windows(b) => b.key_up(key),
            #[cfg(test)]
            Self::Mock(b) => b.key_up(key),
            Self::Demo => {
                let owned = key.to_string();
                Box::pin(async move {
                    Ok(ExecResult {
                        status: "ok".to_string(),
                        output: format!("demo: key_up {owned}"),
                        error: String::new(),
                        returncode: 0,
                    })
                })
            }
        }
    }

    fn type_text_with_mode(
        &self,
        text: &str,
        press_enter: bool,
        mode: axp_cu::TypeMode,
        restore_clipboard: bool,
    ) -> BoxFuture<'_, CuResult<ExecResult>> {
        match self {
            Self::Linux(b) => b.type_text_with_mode(text, press_enter, mode, restore_clipboard),
            Self::Macos(b) => b.type_text_with_mode(text, press_enter, mode, restore_clipboard),
            Self::Windows(b) => b.type_text_with_mode(text, press_enter, mode, restore_clipboard),
            #[cfg(test)]
            Self::Mock(b) => b.type_text_with_mode(text, press_enter, mode, restore_clipboard),
            Self::Demo => {
                let owned = text.to_string();
                Box::pin(async move {
                    Ok(ExecResult {
                        status: "ok".to_string(),
                        output: format!("demo: type \"{owned}\" enter={press_enter}"),
                        error: String::new(),
                        returncode: 0,
                    })
                })
            }
        }
    }

    fn release_all_inputs(&self) -> BoxFuture<'_, CuResult<ExecResult>> {
        match self {
            Self::Linux(b) => b.release_all_inputs(),
            Self::Macos(b) => b.release_all_inputs(),
            Self::Windows(b) => b.release_all_inputs(),
            #[cfg(test)]
            Self::Mock(b) => b.release_all_inputs(),
            Self::Demo => Box::pin(async {
                Ok(ExecResult {
                    status: "ok".to_string(),
                    output: "demo: release_all_inputs".to_string(),
                    error: String::new(),
                    returncode: 0,
                })
            }),
        }
    }
}

impl A11yReader for DesktopBackend {
    fn read_a11y(&self) -> BoxFuture<'_, CuResult<A11ySnapshot>> {
        match self {
            Self::Linux(b) => b.read_a11y(),
            Self::Macos(b) => b.read_a11y(),
            Self::Windows(b) => b.read_a11y(),
            #[cfg(test)]
            Self::Mock(b) => b.read_a11y(),
            Self::Demo => Box::pin(async {
                Ok(A11ySnapshot {
                    nodes: Vec::new(),
                    truncated: false,
                })
            }),
        }
    }

    fn read_a11y_for_window<'a>(
        &'a self,
        window_id: &'a str,
    ) -> BoxFuture<'a, CuResult<A11ySnapshot>> {
        match self {
            Self::Linux(b) => b.read_a11y_for_window(window_id),
            Self::Macos(b) => b.read_a11y_for_window(window_id),
            Self::Windows(b) => b.read_a11y_for_window(window_id),
            #[cfg(test)]
            Self::Mock(b) => b.read_a11y_for_window(window_id),
            Self::Demo => {
                let matched = axp_cu::window_id_matches("demo-win-1", window_id);
                Box::pin(async move {
                    if matched {
                        Ok(A11ySnapshot {
                            nodes: vec![axp_cu::A11yNode {
                                role: "Button".to_string(),
                                name: "Demo Submit".to_string(),
                                text: String::new(),
                                x: 140,
                                y: 120,
                                w: 120,
                                h: 36,
                                editable: false,
                                focused: false,
                            }],
                            truncated: false,
                        })
                    } else {
                        Err(CuError::Backend(format!(
                            "demo window `{window_id}` not found"
                        )))
                    }
                })
            }
        }
    }

    fn a11y_invoke(&self, node_id: &str) -> BoxFuture<'_, CuResult<()>> {
        match self {
            Self::Linux(b) => b.a11y_invoke(node_id),
            Self::Macos(b) => b.a11y_invoke(node_id),
            Self::Windows(b) => b.a11y_invoke(node_id),
            #[cfg(test)]
            Self::Mock(b) => b.a11y_invoke(node_id),
            Self::Demo => {
                let _ = node_id;
                Box::pin(async { Ok(()) })
            }
        }
    }

    fn a11y_set_value(&self, node_id: &str, text: &str) -> BoxFuture<'_, CuResult<()>> {
        match self {
            Self::Linux(b) => b.a11y_set_value(node_id, text),
            Self::Macos(b) => b.a11y_set_value(node_id, text),
            Self::Windows(b) => b.a11y_set_value(node_id, text),
            #[cfg(test)]
            Self::Mock(b) => b.a11y_set_value(node_id, text),
            Self::Demo => {
                let _ = (node_id, text);
                Box::pin(async { Ok(()) })
            }
        }
    }

    fn subscribe_a11y_events(
        &self,
        tx: tokio::sync::mpsc::Sender<A11yEvent>,
    ) -> CuResult<Option<A11yEventSubscription>> {
        match self {
            Self::Linux(b) => b.subscribe_a11y_events(tx),
            Self::Macos(b) => b.subscribe_a11y_events(tx),
            Self::Windows(b) => b.subscribe_a11y_events(tx),
            #[cfg(test)]
            Self::Mock(b) => b.subscribe_a11y_events(tx),
            Self::Demo => {
                let _ = tx;
                Ok(None)
            }
        }
    }

    fn focused_node(&self) -> BoxFuture<'_, CuResult<Option<axp_cu::A11yNode>>> {
        match self {
            Self::Linux(b) => b.focused_node(),
            Self::Macos(b) => b.focused_node(),
            Self::Windows(b) => b.focused_node(),
            #[cfg(test)]
            Self::Mock(b) => b.focused_node(),
            Self::Demo => Box::pin(async { Ok(None) }),
        }
    }
}

impl ShellExecutor for DesktopBackend {
    fn exec_shell(&self, command: &str) -> BoxFuture<'_, CuResult<ExecResult>> {
        match self {
            Self::Linux(b) => b.exec_shell(command),
            Self::Macos(b) => b.exec_shell(command),
            Self::Windows(b) => b.exec_shell(command),
            #[cfg(test)]
            Self::Mock(b) => b.exec_shell(command),
            Self::Demo => {
                let cmd = command.to_string();
                Box::pin(async move {
                    Ok(ExecResult {
                        status: "ok".to_string(),
                        output: format!("demo: shell `{cmd}`"),
                        error: String::new(),
                        returncode: 0,
                    })
                })
            }
        }
    }
}

impl Clipboard for DesktopBackend {
    fn read_clipboard(&self) -> BoxFuture<'_, CuResult<Option<String>>> {
        match self {
            Self::Linux(b) => b.read_clipboard(),
            Self::Macos(b) => b.read_clipboard(),
            Self::Windows(b) => b.read_clipboard(),
            #[cfg(test)]
            Self::Mock(b) => b.read_clipboard(),
            Self::Demo => Box::pin(async { Ok(None) }),
        }
    }

    fn write_clipboard<'a>(&'a self, text: &'a str) -> BoxFuture<'a, CuResult<()>> {
        match self {
            Self::Linux(b) => b.write_clipboard(text),
            Self::Macos(b) => b.write_clipboard(text),
            Self::Windows(b) => b.write_clipboard(text),
            #[cfg(test)]
            Self::Mock(b) => b.write_clipboard(text),
            Self::Demo => Box::pin(async { Ok(()) }),
        }
    }
}

impl WindowManager for DesktopBackend {
    fn list_windows(&self) -> BoxFuture<'_, CuResult<Vec<WindowInfo>>> {
        match self {
            Self::Linux(b) => b.list_windows(),
            Self::Macos(b) => b.list_windows(),
            Self::Windows(b) => b.list_windows(),
            #[cfg(test)]
            Self::Mock(b) => b.list_windows(),
            Self::Demo => Box::pin(async {
                Ok(vec![WindowInfo {
                    title: "Demo Window".to_string(),
                    bounds: Some(axp_cu::Rect {
                        x: 100,
                        y: 80,
                        width: 800,
                        height: 600,
                    }),
                    focused: false,
                    coord_space: axp_cu::InputCoordSpace::LogicalPoints,
                    window_id: Some("demo-win-1".to_string()),
                    app_name: Some("DemoApp".to_string()),
                    pid: Some(4242),
                    process_start_time_ms: Some(1_700_000_000_000),
                }])
            }),
        }
    }

    fn focus_window<'a>(&'a self, id_or_title: &'a str) -> BoxFuture<'a, CuResult<WindowInfo>> {
        match self {
            Self::Linux(b) => b.focus_window(id_or_title),
            Self::Macos(b) => b.focus_window(id_or_title),
            Self::Windows(b) => b.focus_window(id_or_title),
            #[cfg(test)]
            Self::Mock(b) => b.focus_window(id_or_title),
            Self::Demo => Box::pin(async {
                Err(CuError::Unsupported(
                    "demo backend has no window manager".into(),
                ))
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_desktop_entry_name_and_exec() {
        let content = "[Desktop Entry]\nType=Application\nName=Notes\nExec=mousepad --new-window %F\n[Desktop Action New]\nName=Other\nExec=other\n";
        let (name, exec) = parse_desktop_entry(content).expect("desktop entry");
        assert_eq!(name, "Notes");
        assert_eq!(exec, "mousepad --new-window %F");
        let (cmd, args) = split_desktop_exec(&exec).expect("split exec");
        assert_eq!(cmd, "mousepad");
        assert_eq!(args, vec!["--new-window"]);
    }

    #[test]
    fn rejects_flag_injection_in_app_name() {
        assert!(try_launch_app_by_name("--evil").is_err());
        assert!(try_launch_app_by_name("Notes\nrm -rf /").is_err());
    }

    #[test]
    fn rejects_windows_shell_metacharacters_in_app_name() {
        for bad in [
            "calc & whoami",
            "calc | more",
            "calc;dir",
            "calc<in",
            "calc>out",
            "calc^2",
            "%COMSPEC%",
            "calc`id",
            "$env:PATH",
            "\"calc\"",
            "'calc'",
            "calc\nwhoami",
            "calc\rwhoami",
        ] {
            assert!(
                validate_windows_app_name(bad).is_err(),
                "expected `{bad}` to be rejected"
            );
        }
        assert!(validate_windows_app_name("Google Chrome").is_ok());
    }

    #[test]
    fn finds_windows_start_menu_shortcut_by_display_name() {
        let root =
            std::env::temp_dir().join(format!("gliderun-win-lnk-test-{}", std::process::id()));
        let nested = root.join("Google");
        std::fs::create_dir_all(&nested).expect("create temp start menu dir");
        let chrome_lnk = nested.join("Google Chrome.lnk");
        let notepad_lnk = root.join("Notepad.lnk");
        std::fs::write(&chrome_lnk, b"").expect("write chrome lnk");
        std::fs::write(&notepad_lnk, b"").expect("write notepad lnk");

        let dirs = vec![root.clone()];
        assert_eq!(
            find_windows_shortcut_in_dirs("notepad", &dirs),
            Some(notepad_lnk)
        );
        assert_eq!(
            find_windows_shortcut_in_dirs("Google Chrome", &dirs),
            Some(chrome_lnk.clone())
        );
        assert_eq!(
            find_windows_shortcut_in_dirs("chrome", &dirs),
            Some(chrome_lnk)
        );
        assert_eq!(find_windows_shortcut_in_dirs("nonexistent", &dirs), None);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn demo_list_monitors_and_a11y_actions_succeed() {
        let backend = DesktopBackend::Demo;
        let monitors = backend.list_monitors().await.expect("list_monitors");
        assert_eq!(monitors.len(), 1);
        assert_eq!(monitors[0].id, "primary");
        assert_eq!(monitors[0].name, "Demo Display");
        assert!(monitors[0].is_primary);
        assert_eq!(monitors[0].geometry.width_pt, 1280);
        assert_eq!(monitors[0].geometry.height_pt, 720);

        backend.a11y_invoke("n1").await.expect("a11y_invoke");
        backend
            .a11y_set_value("n2", "hello")
            .await
            .expect("a11y_set_value");
    }

    #[test]
    fn resolve_windows_app_alias_maps_builtin_apps() {
        assert_eq!(
            resolve_windows_app_alias("Calculator"),
            Some(("calc.exe", &["Calculator", "calc"][..]))
        );
        assert_eq!(
            resolve_windows_app_alias("  settings "),
            Some(("ms-settings:", &["Settings"][..]))
        );
        assert_eq!(
            resolve_windows_app_alias("Windows Terminal"),
            Some(("wt.exe", &["Terminal"][..]))
        );
        assert_eq!(resolve_windows_app_alias("Firefox"), None);
    }
}
