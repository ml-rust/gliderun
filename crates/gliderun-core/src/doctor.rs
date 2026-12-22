//! Host readiness and permission diagnostics.

use crate::backend::{BackendKind, DesktopBackend};
use crate::provider::{PlannerRegistry, ProviderStatus, detect_providers};
use crate::voice::{VoiceRegistry, VoiceStatus, detect_voice_engines};
use axp_cu::ScreenCapture;
use serde::{Deserialize, Serialize};

/// Status of an individual doctor check.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CheckStatus {
    Ok,
    Warn,
    Error,
}

/// One diagnostic check result.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DoctorCheck {
    pub name: String,
    pub status: CheckStatus,
    pub detail: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub settings_uri: Option<String>,
}

/// Complete host readiness report.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DoctorReport {
    pub host_os: String,
    pub backend: String,
    pub checks: Vec<DoctorCheck>,
    pub providers: Vec<ProviderStatus>,
    pub voice_engines: Vec<VoiceStatus>,
}

/// Runs non-mutating host checks for display session, backend resolution, providers, and voice.
pub fn run_doctor() -> DoctorReport {
    build_doctor_report(detect_providers(), detect_voice_engines()).0
}

/// Runs non-mutating host checks asynchronously, probing local OpenAI-compatible
/// endpoints via [`PlannerRegistry::probe_statuses`] instead of raw TCP checks.
pub async fn run_doctor_async_with_registry(
    registry: &PlannerRegistry,
    voice: &VoiceRegistry,
) -> DoctorReport {
    let providers = registry.probe_statuses().await;
    let voice_engines = voice.statuses();
    let (mut report, resolved_backend) = build_doctor_report(providers, voice_engines);
    if let Some(backend) = resolved_backend {
        let timeout_secs: u64 = if cfg!(target_os = "windows") { 10 } else { 5 };
        let perm_check = match tokio::time::timeout(
            std::time::Duration::from_secs(timeout_secs),
            backend.check_permissions(),
        )
        .await
        {
            Ok(Ok(perm_report)) => os_permissions_check(&perm_report),
            Ok(Err(err)) => DoctorCheck {
                name: "OS permissions".into(),
                status: CheckStatus::Warn,
                detail: format!("permission probe failed: {err}"),
                settings_uri: None,
            },
            Err(_) => DoctorCheck {
                name: "OS permissions".into(),
                status: CheckStatus::Warn,
                detail: format!("permission probe timed out after {timeout_secs}s"),
                settings_uri: None,
            },
        };
        report.checks.push(perm_check);
    }
    report
}

fn os_permissions_check(report: &axp_cu::PermissionReport) -> DoctorCheck {
    let entries = [
        ("screen_capture", &report.screen_capture),
        ("accessibility", &report.accessibility),
        ("input_injection", &report.input_injection),
    ];
    let missing: Vec<String> = entries
        .iter()
        .filter(|(_, c)| c.state != axp_cu::PermissionState::Granted)
        .map(|(name, c)| {
            let mut part = format!("{name}: {:?} ({})", c.state, c.detail);
            if let Some(rem) = &c.remediation {
                part.push_str(&format!(" — {rem}"));
            }
            part
        })
        .collect();

    if report.ready && missing.is_empty() {
        DoctorCheck {
            name: "OS permissions".into(),
            status: CheckStatus::Ok,
            detail: format!(
                "{}: screen_capture, accessibility, and input_injection granted",
                report.backend
            ),
            settings_uri: None,
        }
    } else {
        let detail = if missing.is_empty() {
            format!("{}: backend reported not ready", report.backend)
        } else {
            missing.join("; ")
        };
        DoctorCheck {
            name: "OS permissions".into(),
            status: CheckStatus::Warn,
            detail,
            settings_uri: None,
        }
    }
}

fn build_doctor_report(
    providers: Vec<ProviderStatus>,
    voice_engines: Vec<VoiceStatus>,
) -> (DoctorReport, Option<DesktopBackend>) {
    let host_os = std::env::consts::OS.to_string();
    let mut checks = Vec::new();

    let (backend_label, resolved_backend) = match DesktopBackend::resolve(BackendKind::Auto) {
        Ok(b) => {
            let label = b.label().to_string();
            checks.push(DoctorCheck {
                name: "desktop backend".into(),
                status: CheckStatus::Ok,
                detail: format!("resolved {label}"),
                settings_uri: None,
            });
            (label, Some(b))
        }
        Err(err) => {
            checks.push(DoctorCheck {
                name: "desktop backend".into(),
                status: CheckStatus::Error,
                detail: err.to_string(),
                settings_uri: None,
            });
            ("unavailable".to_string(), None)
        }
    };
    match crate::runner::default_ocr_models_dir() {
        Some(dir) => checks.push(DoctorCheck {
            name: "local OCR (qppocr)".into(),
            status: CheckStatus::Ok,
            detail: dir.display().to_string(),
            settings_uri: None,
        }),
        None => {
            #[cfg(windows)]
            let detail = "Local OCR model weights not found; place models in %LOCALAPPDATA%\\gliderun\\ocr or install them from Setup";
            #[cfg(not(windows))]
            let detail = "Local OCR model weights not found; place models in ~/.local/share/gliderun/ocr or install them from Setup";
            checks.push(DoctorCheck {
                name: "local OCR (qppocr)".into(),
                status: CheckStatus::Warn,
                detail: detail.into(),
                settings_uri: None,
            });
        }
    }

    if host_os == "linux" {
        let has_wayland = std::env::var_os("WAYLAND_DISPLAY").is_some();
        let has_x11 = std::env::var_os("DISPLAY").is_some();
        if has_wayland || has_x11 {
            let kind = if has_wayland { "Wayland" } else { "X11" };
            checks.push(DoctorCheck {
                name: "display session".into(),
                status: CheckStatus::Ok,
                detail: format!("{kind} display detected"),
                settings_uri: None,
            });
        } else {
            checks.push(DoctorCheck {
                name: "display session".into(),
                status: CheckStatus::Warn,
                detail: "no DISPLAY or WAYLAND_DISPLAY set (headless session; use Demo backend)"
                    .into(),
                settings_uri: None,
            });
        }

        let portal_input_enabled = std::env::var("AXP_CU_WAYLAND_PORTAL_INPUT")
            .ok()
            .is_some_and(|v| matches!(v.trim(), "1" | "true" | "yes"));
        if has_wayland {
            checks.push(DoctorCheck {
                name: "Linux Wayland Portal".into(),
                status: CheckStatus::Ok,
                detail: if portal_input_enabled {
                    "built-in ashpd portal screenshot support active; RemoteDesktop input enabled (AXP_CU_WAYLAND_PORTAL_INPUT=1)".into()
                } else {
                    "built-in ashpd portal screenshot support active; set AXP_CU_WAYLAND_PORTAL_INPUT=1 for opt-in RemoteDesktop input".into()
                },
                settings_uri: None,
            });
        }

        let input_tool = if command_succeeds("xdotool", &["--version"]) {
            Some("xdotool")
        } else if command_succeeds("ydotool", &["--help"]) {
            Some("ydotool")
        } else {
            None
        };
        checks.push(match input_tool {
            Some(tool) => DoctorCheck {
                name: "linux input automation".into(),
                status: CheckStatus::Ok,
                detail: format!("{tool} available"),
                settings_uri: None,
            },
            None if has_wayland && portal_input_enabled => DoctorCheck {
                name: "linux input automation".into(),
                status: CheckStatus::Ok,
                detail: "Wayland RemoteDesktop portal input enabled via AXP_CU_WAYLAND_PORTAL_INPUT=1".into(),
                settings_uri: None,
            },
            None => DoctorCheck {
                name: "linux input automation".into(),
                status: CheckStatus::Warn,
                detail: if has_wayland {
                    "neither xdotool nor ydotool found in PATH; set AXP_CU_WAYLAND_PORTAL_INPUT=1 for opt-in Wayland RemoteDesktop portal input".into()
                } else {
                    "neither xdotool nor ydotool found in PATH".into()
                },
                settings_uri: None,
            },
        });

        let has_dbus = std::env::var_os("DBUS_SESSION_BUS_ADDRESS").is_some();
        checks.push(DoctorCheck {
            name: "linux accessibility (AT-SPI)".into(),
            status: if has_dbus {
                CheckStatus::Ok
            } else {
                CheckStatus::Warn
            },
            detail: if has_dbus {
                "Desktop accessibility bus available".into()
            } else {
                "Desktop accessibility bus not detected; UI tree inspection may be unavailable"
                    .into()
            },
            settings_uri: None,
        });

        let audio_ok =
            command_succeeds("pactl", &["info"]) || command_succeeds("wpctl", &["status"]);
        checks.push(DoctorCheck {
            name: "linux audio input".into(),
            status: if audio_ok {
                CheckStatus::Ok
            } else {
                CheckStatus::Warn
            },
            detail: if audio_ok {
                "PulseAudio / PipeWire session active".into()
            } else {
                "pactl/wpctl probe failed; voice input may be unavailable".into()
            },
            settings_uri: None,
        });
    } else if host_os == "macos" {
        let ax_ok = command_succeeds(
            "osascript",
            &[
                "-e",
                "tell application \"System Events\" to get name of first process",
            ],
        );
        checks.push(DoctorCheck {
            name: "macos accessibility".into(),
            status: if ax_ok {
                CheckStatus::Ok
            } else {
                CheckStatus::Warn
            },
            detail: if ax_ok {
                "Accessibility permission granted".into()
            } else {
                "grant Accessibility in System Settings > Privacy & Security".into()
            },
            settings_uri: Some(
                "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility"
                    .into(),
            ),
        });

        let tmp_png =
            std::env::temp_dir().join(format!("gliderun-sc-probe-{}.png", std::process::id()));
        let sc_ok = tmp_png
            .to_str()
            .is_some_and(|p| command_succeeds("screencapture", &["-x", p]));
        let _ = std::fs::remove_file(&tmp_png);
        checks.push(DoctorCheck {
            name: "macos screen recording".into(),
            status: if sc_ok {
                CheckStatus::Ok
            } else {
                CheckStatus::Warn
            },
            detail: if sc_ok {
                "Screen Recording permission granted".into()
            } else {
                "grant Screen Recording in System Settings > Privacy & Security".into()
            },
            settings_uri: Some(
                "x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture"
                    .into(),
            ),
        });
    } else if host_os == "windows" {
        let interactive = std::env::var_os("SESSIONNAME")
            .and_then(|s| s.into_string().ok())
            .is_none_or(|s| !s.eq_ignore_ascii_case("Services"));
        checks.push(DoctorCheck {
            name: "windows desktop".into(),
            status: if interactive {
                CheckStatus::Ok
            } else {
                CheckStatus::Warn
            },
            detail: if interactive {
                "native Win32/UIA backend ready in interactive desktop session".into()
            } else {
                "non-interactive Services session detected; UIA requires an interactive desktop"
                    .into()
            },
            settings_uri: None,
        });
        let uia_ok = command_succeeds(
            "powershell",
            &[
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                "Add-Type -AssemblyName UIAutomationClient; $null = [System.Windows.Automation.AutomationElement]::RootElement",
            ],
        );
        checks.push(DoctorCheck {
            name: "windows ui automation".into(),
            status: if uia_ok {
                CheckStatus::Ok
            } else {
                CheckStatus::Warn
            },
            detail: if uia_ok {
                "UIAutomationClient RootElement reachable".into()
            } else {
                "UIAutomationClient probe failed; ensure an interactive desktop session and PowerShell are available".into()
            },
            settings_uri: None,
        });
    }

    let ready_count = providers.iter().filter(|p| p.available).count();
    checks.push(DoctorCheck {
        name: "providers".into(),
        status: CheckStatus::Ok,
        detail: format!(
            "{ready_count}/{} providers available (demo works offline)",
            providers.len()
        ),
        settings_uri: None,
    });

    let voice_ready = voice_engines.iter().filter(|v| v.available).count();
    checks.push(DoctorCheck {
        name: "voice engines".into(),
        status: CheckStatus::Ok,
        detail: format!("{voice_ready}/{} voice engines ready", voice_engines.len()),
        settings_uri: None,
    });

    if cfg!(feature = "plugin-voice-whisper") {
        if let Some(dir) = crate::whisper_install::default_whisper_models_dir() {
            checks.push(DoctorCheck {
                name: "Local Whisper (voxr)".into(),
                status: CheckStatus::Ok,
                detail: format!("ready ({})", dir.display()),
                settings_uri: None,
            });
        } else {
            checks.push(DoctorCheck {
                name: "Local Whisper (voxr)".into(),
                status: CheckStatus::Warn,
                detail: "not installed — click Install Local Whisper in Setup/Voice or run `gliderun whisper install`".into(),
                settings_uri: None,
            });
        }
    }
    if cfg!(feature = "plugin-voice-whisper") {
        let (status, detail) = if cfg!(feature = "plugin-voice-wgpu") {
            let gpu_api = if cfg!(target_os = "macos") {
                "Metal"
            } else if cfg!(target_os = "windows") {
                "DX12 / Vulkan"
            } else {
                "Vulkan"
            };
            (
                CheckStatus::Ok,
                format!("wgpu GPU acceleration enabled ({gpu_api}, with CPU fallback)"),
            )
        } else {
            (
                CheckStatus::Ok,
                "CPU backend (build with `plugin-voice-wgpu` for GPU acceleration)".into(),
            )
        };
        checks.push(DoctorCheck {
            name: "Whisper compute".into(),
            status,
            detail,
            settings_uri: None,
        });
    }

    if cfg!(feature = "plugin-voice-vad") {
        if let Some(path) = crate::vad_gate::default_vad_model_path() {
            checks.push(DoctorCheck {
                name: "Local Silero VAD".into(),
                status: CheckStatus::Ok,
                detail: format!("ready ({})", path.display()),
                settings_uri: None,
            });
        } else {
            let hint = crate::vad_gate::default_vad_model_dir()
                .map(|d| d.join("silero_vad_16k.safetensors").display().to_string())
                .unwrap_or_else(|_| "silero_vad_16k.safetensors".to_string());
            checks.push(DoctorCheck {
                name: "Local Silero VAD".into(),
                status: CheckStatus::Ok,
                detail: format!("optional — drop silero_vad_16k.safetensors at {hint}"),
                settings_uri: None,
            });
        }
    }

    let smart_turn = crate::smart_turn_install::smart_turn_status();
    checks.push(DoctorCheck {
        name: "Local Smart Turn v3".into(),
        status: if smart_turn.installed {
            CheckStatus::Ok
        } else {
            CheckStatus::Warn
        },
        detail: if !smart_turn.installed {
            "Smart Turn v3 not installed (missing)".into()
        } else if smart_turn.feature_enabled {
            smart_turn.detail
        } else {
            format!("optional — {}", smart_turn.detail)
        },
        settings_uri: None,
    });

    {
        let tts = crate::tts_install::tts_status();
        let status = if tts.compiled && tts.installed {
            CheckStatus::Ok
        } else {
            CheckStatus::Warn
        };
        checks.push(DoctorCheck {
            name: "Local Neural TTS".into(),
            status,
            detail: tts.detail,
            settings_uri: None,
        });
    }

    match crate::config::load_runtime_config(None) {
        Ok(loaded) => {
            let sys1 = loaded.unwrap_or_default().system1;
            let detail = if sys1.enabled {
                format!(
                    "enabled (composite calibrated policy, act_threshold={:.2}, margin_threshold={:.2})",
                    sys1.act_threshold, sys1.margin_threshold
                )
            } else {
                "disabled via config.toml".to_string()
            };
            checks.push(DoctorCheck {
                name: "System-1 policy".into(),
                status: CheckStatus::Ok,
                detail,
                settings_uri: None,
            });
        }
        Err(err) => {
            checks.push(DoctorCheck {
                name: "System-1 policy".into(),
                status: CheckStatus::Warn,
                detail: format!("config.toml error: {err}"),
                settings_uri: None,
            });
        }
    }

    (
        DoctorReport {
            host_os,
            backend: backend_label,
            checks,
            providers,
            voice_engines,
        },
        resolved_backend,
    )
}

fn command_succeeds(program: &str, args: &[&str]) -> bool {
    let mut cmd = std::process::Command::new(program);
    cmd.args(args)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000);
    }
    cmd.status().is_ok_and(|s| s.success())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn run_doctor_returns_structured_checks() {
        let report = run_doctor();
        assert!(!report.host_os.is_empty());
        assert!(!report.checks.is_empty());
        assert!(report.checks.iter().any(|c| c.name == "desktop backend"));
        assert!(report.checks.iter().any(|c| c.name == "providers"));
        assert!(report.checks.iter().any(|c| c.name == "voice engines"));
        assert!(report.checks.iter().any(|c| c.name == "Local Smart Turn v3"
            && matches!(c.status, CheckStatus::Ok | CheckStatus::Warn)));
        assert!(report.checks.iter().any(|c| c.name == "System-1 policy"
            && matches!(c.status, CheckStatus::Ok | CheckStatus::Warn)));
    }

    #[test]
    fn os_permissions_check_reports_granted_and_missing() {
        let ok = axp_cu::PermissionCheck::granted("ok");
        let granted = axp_cu::PermissionReport {
            host_os: "linux".into(),
            backend: "demo".into(),
            screen_capture: ok.clone(),
            accessibility: ok.clone(),
            input_injection: ok.clone(),
            ready: true,
        };
        let check = os_permissions_check(&granted);
        assert_eq!(check.name, "OS permissions");
        assert_eq!(check.status, CheckStatus::Ok);
        assert!(check.detail.contains("granted"));

        let missing = axp_cu::PermissionReport {
            host_os: "macos".into(),
            backend: "macos".into(),
            screen_capture: axp_cu::PermissionCheck::denied(
                "not granted",
                "enable Screen Recording",
            ),
            accessibility: ok.clone(),
            input_injection: ok,
            ready: false,
        };
        let check = os_permissions_check(&missing);
        assert_eq!(check.name, "OS permissions");
        assert_eq!(check.status, CheckStatus::Warn);
        assert!(check.detail.contains("screen_capture"));
        assert!(check.detail.contains("enable Screen Recording"));
    }
}
