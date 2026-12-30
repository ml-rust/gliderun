use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use gliderun_core::{Action, DesktopBackend};
use tauri::Emitter;

use crate::state::{clear_annotations_inner, emit_annotation_for_action};

pub(crate) fn generate_random_hex_token() -> String {
    #[cfg(unix)]
    {
        use std::io::Read;
        if let Ok(mut f) = std::fs::File::open("/dev/urandom") {
            let mut buf = [0u8; 32];
            if f.read_exact(&mut buf).is_ok() {
                return buf.iter().map(|b| format!("{b:02x}")).collect();
            }
        }
    }
    format!(
        "{:x}{:x}",
        uuid::Uuid::new_v4().as_simple(),
        uuid::Uuid::new_v4().as_simple()
    )
}

pub(crate) fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (x, y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

pub(crate) fn ui_bridge_token_path() -> std::path::PathBuf {
    #[cfg(unix)]
    if let Some(runtime_dir) = std::env::var_os("XDG_RUNTIME_DIR")
        && !runtime_dir.is_empty()
    {
        let dir = std::path::PathBuf::from(runtime_dir).join("gliderun");
        if dir.is_absolute() {
            return dir.join("ui-bridge.token");
        }
    }
    let home = std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from("."));
    home.join(".config")
        .join("gliderun")
        .join("ui-bridge.token")
}

pub(crate) fn write_ui_bridge_token(token: &str) -> std::io::Result<()> {
    use std::io::Write;
    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
    let token_path = ui_bridge_token_path();
    let parent = token_path
        .parent()
        .ok_or_else(|| std::io::Error::other("ui bridge token path has no parent directory"))?;
    std::fs::create_dir_all(parent)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(parent, std::fs::Permissions::from_mode(0o700));
    }
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = parent.join(format!(".ui-bridge.token.{}.{seq}.tmp", std::process::id()));
    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut file = opts.open(&tmp_path)?;
    if let Err(err) = file
        .write_all(token.as_bytes())
        .and_then(|()| file.sync_all())
    {
        drop(file);
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err);
    }
    drop(file);
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&tmp_path, std::fs::Permissions::from_mode(0o600));
    }
    if let Err(err) = std::fs::rename(&tmp_path, &token_path) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err);
    }
    Ok(())
}

pub(crate) fn is_http_prefixed_line(trimmed: &str) -> bool {
    let prefix: String = trimmed
        .chars()
        .take(16)
        .collect::<String>()
        .to_ascii_lowercase();
    trimmed.starts_with("GET ")
        || trimmed.starts_with("POST ")
        || trimmed.starts_with("HEAD ")
        || trimmed.starts_with("PUT ")
        || trimmed.starts_with("OPTIONS ")
        || trimmed.starts_with("Host:")
        || trimmed.starts_with("Origin:")
        || prefix.starts_with("get ")
        || prefix.starts_with("post ")
        || prefix.starts_with("head ")
        || prefix.starts_with("put ")
        || prefix.starts_with("options ")
        || prefix.starts_with("host:")
        || prefix.starts_with("origin:")
}

/// Loopback-only (`127.0.0.1`) newline-delimited JSON bridge so CLI/external runners
/// can mirror live `listening` / `running` / `idle` states onto the floating pill.
pub(crate) fn spawn_loopback_ui_bridge(
    app: tauri::AppHandle,
    backend: Option<Arc<DesktopBackend>>,
) {
    let port: u16 = std::env::var("GLIDERUN_UI_PORT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(47891);
    tauri::async_runtime::spawn(async move {
        const MAX_LINE_BYTES: usize = 64 * 1024;
        const MAX_CONCURRENT_CONNS: usize = 16;
        let Ok(listener) = tokio::net::TcpListener::bind(("127.0.0.1", port)).await else {
            return;
        };
        let bridge_token = Arc::new(generate_random_hex_token());
        if write_ui_bridge_token(&bridge_token).is_err() {
            return;
        }
        let conn_sem = Arc::new(tokio::sync::Semaphore::new(MAX_CONCURRENT_CONNS));
        loop {
            let Ok((stream, _addr)) = listener.accept().await else {
                continue;
            };
            let Ok(permit) = Arc::clone(&conn_sem).try_acquire_owned() else {
                drop(stream);
                continue;
            };
            let app = app.clone();
            let backend = backend.clone();
            let bridge_token = Arc::clone(&bridge_token);
            tauri::async_runtime::spawn(async move {
                let _permit = permit;
                let mut pending = Vec::<u8>::new();
                let mut chunk = [0u8; 4096];
                loop {
                    let line_bytes = loop {
                        if let Some(nl_pos) = pending.iter().position(|&b| b == b'\n') {
                            let line: Vec<u8> = pending.drain(..=nl_pos).collect();
                            break Some(line);
                        }
                        if pending.len() > MAX_LINE_BYTES {
                            break None;
                        }
                        let ready = tokio::time::timeout(
                            std::time::Duration::from_secs(2),
                            stream.readable(),
                        )
                        .await;
                        if !matches!(ready, Ok(Ok(()))) {
                            break None;
                        }
                        match stream.try_read(&mut chunk) {
                            Ok(0) => {
                                if pending.is_empty() {
                                    break None;
                                }
                                break Some(std::mem::take(&mut pending));
                            }
                            Ok(n) => {
                                if pending.len() + n > MAX_LINE_BYTES + 1 {
                                    if let Some(nl_pos) =
                                        chunk[..n].iter().position(|&b| b == b'\n')
                                        && pending.len() + nl_pos <= MAX_LINE_BYTES
                                    {
                                        pending.extend_from_slice(&chunk[..=nl_pos]);
                                        continue;
                                    }
                                    break None;
                                }
                                pending.extend_from_slice(&chunk[..n]);
                            }
                            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => continue,
                            Err(_) => break None,
                        }
                    };
                    let Some(buf) = line_bytes else {
                        break;
                    };
                    let Ok(line) = std::str::from_utf8(&buf) else {
                        break;
                    };
                    let trimmed = line.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    if is_http_prefixed_line(trimmed) {
                        break;
                    }
                    let Ok(mut payload) = serde_json::from_str::<serde_json::Value>(trimmed) else {
                        break;
                    };
                    let valid_token =
                        payload
                            .get("token")
                            .and_then(|v| v.as_str())
                            .is_some_and(|tok| {
                                constant_time_eq(tok.as_bytes(), bridge_token.as_bytes())
                            });
                    if !valid_token {
                        break;
                    }
                    if let Some(obj) = payload.as_object_mut() {
                        obj.remove("token");
                    }
                    if payload.get("kind").and_then(|v| v.as_str()) == Some("annotation") {
                        if payload.get("clear").and_then(|v| v.as_bool()) == Some(true) {
                            clear_annotations_inner(&app);
                            continue;
                        }
                        if let Some(actions_val) = payload.get("actions") {
                            if let Ok(actions) =
                                serde_json::from_value::<Vec<Action>>(actions_val.clone())
                                && (1..=16).contains(&actions.len())
                                && actions.iter().all(|a| {
                                    matches!(a, Action::Annotate { .. } | Action::ClearAnnotations)
                                })
                            {
                                for action in &actions {
                                    match action {
                                        Action::ClearAnnotations => {
                                            clear_annotations_inner(&app);
                                        }
                                        Action::Annotate { .. } => {
                                            emit_annotation_for_action(
                                                &app,
                                                backend.as_deref(),
                                                action,
                                            )
                                            .await;
                                        }
                                        _ => {}
                                    }
                                }
                            }
                            continue;
                        }
                        let action_val = payload
                            .get("action")
                            .cloned()
                            .unwrap_or_else(|| payload.clone());
                        if let Ok(action) = serde_json::from_value::<Action>(action_val) {
                            match &action {
                                Action::ClearAnnotations => {
                                    clear_annotations_inner(&app);
                                }
                                Action::Annotate { .. } => {
                                    emit_annotation_for_action(&app, backend.as_deref(), &action)
                                        .await;
                                }
                                _ => {}
                            }
                        }
                        continue;
                    }
                    let _ = app.emit_to("main", "gliderun://ui-state", payload);
                }
            });
        }
    });
}
