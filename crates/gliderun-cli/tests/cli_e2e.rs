use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

const BIN: &str = env!("CARGO_BIN_EXE_gliderun");

const STRIPPED_ENV_VARS: &[&str] = &[
    "GLIDERUN_CONFIG",
    "GLIDERUN_CREDENTIALS",
    "GLIDERUN_RUNTIME_CONFIG",
    "GLIDERUN_SAFETY_CONFIG",
    "GLIDERUN_TRAJECTORY_LOG",
    "GLIDERUN_OCR_MODELS_DIR",
    "AXP_CU_OCR_MODELS_DIR",
    "AXP_CU_VOICE_WHISPER_DIR",
    "AXP_CU_VOICE_VAD_MODEL",
    "GLIDERUN_SMART_TURN_MODEL",
];

static NEXT_ID: AtomicU64 = AtomicU64::new(0);

struct TempEnv {
    root: PathBuf,
}

impl TempEnv {
    fn new(prefix: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let root =
            std::env::temp_dir().join(format!("gliderun-cli-e2e-{prefix}-{pid}-{nanos}-{id}"));
        fs::create_dir_all(root.join("config")).expect("create config dir");
        fs::create_dir_all(root.join("data")).expect("create data dir");
        fs::create_dir_all(root.join("local")).expect("create local dir");
        Self { root }
    }

    fn path(&self) -> &Path {
        &self.root
    }

    fn cmd(&self) -> Command {
        let mut cmd = Command::new(BIN);
        cmd.env("HOME", &self.root)
            .env("USERPROFILE", &self.root)
            .env("XDG_CONFIG_HOME", self.root.join("config"))
            .env("XDG_DATA_HOME", self.root.join("data"))
            .env("APPDATA", self.root.join("config"))
            .env("LOCALAPPDATA", self.root.join("local"));
        for var in STRIPPED_ENV_VARS {
            cmd.env_remove(var);
        }
        cmd
    }
}

impl Drop for TempEnv {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn stdout_str(out: &Output) -> String {
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn stderr_str(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).into_owned()
}

fn assert_ok(out: &Output, label: &str) {
    assert!(
        out.status.success(),
        "{label} failed with {:?}\nstdout:\n{}\nstderr:\n{}",
        out.status,
        stdout_str(out),
        stderr_str(out)
    );
}

#[test]
fn doctor_json_outputs_valid_report() {
    let env = TempEnv::new("doctor");
    let out = env
        .cmd()
        .args(["doctor", "--json"])
        .output()
        .expect("run doctor");
    assert_ok(&out, "doctor --json");

    let value: serde_json::Value =
        serde_json::from_str(&stdout_str(&out)).expect("doctor JSON output");
    assert!(value.get("host_os").and_then(|v| v.as_str()).is_some());
    assert!(value.get("backend").and_then(|v| v.as_str()).is_some());

    let checks = value
        .get("checks")
        .and_then(|v| v.as_array())
        .expect("checks array");
    assert!(!checks.is_empty(), "doctor checks should not be empty");
    assert!(
        checks
            .iter()
            .any(|c| { c.get("name").and_then(|v| v.as_str()) == Some("System-1 policy") }),
        "expected 'System-1 policy' check in {checks:?}"
    );
}

#[test]
fn providers_json_includes_demo() {
    let env = TempEnv::new("providers");
    let out = env
        .cmd()
        .args(["providers", "--json"])
        .output()
        .expect("run providers");
    assert_ok(&out, "providers --json");

    let value: serde_json::Value =
        serde_json::from_str(&stdout_str(&out)).expect("providers JSON output");
    let providers = value.as_array().expect("providers array");
    assert!(
        providers.iter().any(|p| {
            p.get("name").and_then(|v| v.as_str()) == Some("demo")
                || p.get("id").and_then(|v| v.as_str()) == Some("demo")
        }),
        "expected demo provider in {providers:?}"
    );
}

#[test]
fn demo_command_succeeds() {
    let env = TempEnv::new("demo");
    let out = env.cmd().arg("demo").output().expect("run demo");
    assert_ok(&out, "demo");
    let text = stdout_str(&out);
    assert!(!text.trim().is_empty(), "demo output should not be empty");
}

#[test]
fn run_dry_run_demo_json_and_text() {
    let env = TempEnv::new("run-demo");

    let json_out = env
        .cmd()
        .args([
            "run",
            "--provider",
            "demo",
            "--backend",
            "demo",
            "--mode",
            "dry-run",
            "--json",
            "hello",
        ])
        .output()
        .expect("run dry-run json");
    assert_ok(&json_out, "run dry-run --json");
    let value: serde_json::Value =
        serde_json::from_str(&stdout_str(&json_out)).expect("run JSON output");
    assert!(value.is_object(), "run --json should output a JSON object");

    let text_out = env
        .cmd()
        .args([
            "run",
            "--provider",
            "demo",
            "--backend",
            "demo",
            "--mode",
            "dry-run",
            "hello",
        ])
        .output()
        .expect("run dry-run text");
    assert_ok(&text_out, "run dry-run text");
    assert!(
        !stdout_str(&text_out).trim().is_empty(),
        "run text output should not be empty"
    );
}

#[test]
fn run_no_system1_and_speed_fast() {
    let env = TempEnv::new("run-flags");
    let out = env
        .cmd()
        .args([
            "run",
            "--provider",
            "demo",
            "--backend",
            "demo",
            "--mode",
            "dry-run",
            "--no-system1",
            "--speed",
            "fast",
            "--json",
            "hello",
        ])
        .output()
        .expect("run with --no-system1 --speed fast");
    assert_ok(&out, "run --no-system1 --speed fast");
    let value: serde_json::Value =
        serde_json::from_str(&stdout_str(&out)).expect("run JSON output");
    assert!(value.is_object());
}

#[test]
fn ocr_status_isolated() {
    let env = TempEnv::new("ocr-status");
    let out = env
        .cmd()
        .args(["ocr", "status"])
        .output()
        .expect("run ocr status");
    assert_ok(&out, "ocr status");
    let text = stdout_str(&out);
    assert!(
        text.contains("Local OCR models not installed"),
        "unexpected ocr status output: {text}"
    );
}

#[test]
fn whisper_status_isolated() {
    let env = TempEnv::new("whisper-status");
    let out = env
        .cmd()
        .args(["whisper", "status"])
        .output()
        .expect("run whisper status");
    assert_ok(&out, "whisper status");
    let text = stdout_str(&out);
    assert!(
        text.contains("Local Whisper models not installed"),
        "unexpected whisper status output: {text}"
    );
}

#[test]
fn tts_status_isolated() {
    let env = TempEnv::new("tts-status");
    let out = env
        .cmd()
        .args(["tts", "status"])
        .output()
        .expect("run tts status");
    assert_ok(&out, "tts status");
    let text = stdout_str(&out);
    assert!(
        text.contains("local neural TTS"),
        "unexpected tts status output: {text}"
    );
}

#[test]
fn vad_status_isolated() {
    let env = TempEnv::new("vad-status");
    let out = env
        .cmd()
        .args(["vad", "status"])
        .output()
        .expect("run vad status");
    assert_ok(&out, "vad status");
    let text = stdout_str(&out);
    assert!(
        text.contains("Local Silero VAD model not installed"),
        "unexpected vad status output: {text}"
    );
}

#[test]
fn smart_turn_status_isolated() {
    let env = TempEnv::new("smart-turn-status");
    let out = env
        .cmd()
        .args(["smart-turn", "status"])
        .output()
        .expect("run smart-turn status");
    assert_ok(&out, "smart-turn status");
    let text = stdout_str(&out);
    assert!(
        text.contains("Local Smart Turn v3 model not installed"),
        "unexpected smart-turn status output: {text}"
    );
}

#[test]
fn run_guide_mode_demo_succeeds() {
    let env = TempEnv::new("run-guide");
    let out = env
        .cmd()
        .args([
            "run",
            "--provider",
            "demo",
            "--backend",
            "demo",
            "--mode",
            "guide",
            "--json",
            "hello",
        ])
        .output()
        .expect("run guide mode");
    assert_ok(&out, "run --mode guide --json");
    let value: serde_json::Value =
        serde_json::from_str(&stdout_str(&out)).expect("run JSON output");
    assert_eq!(value.get("mode").and_then(|v| v.as_str()), Some("guide"));
}

#[test]
fn system1_status_json_defaults_and_custom_config() {
    let env = TempEnv::new("system1-status");

    let default_out = env
        .cmd()
        .args(["system1", "status", "--json"])
        .output()
        .expect("run system1 status --json");
    assert_ok(&default_out, "system1 status --json (defaults)");
    let defaults: serde_json::Value =
        serde_json::from_str(&stdout_str(&default_out)).expect("system1 default JSON");
    assert_eq!(defaults["enabled"], serde_json::json!(true));
    assert_eq!(
        defaults["policy"],
        serde_json::json!("composite_calibrated")
    );
    assert!(defaults["act_threshold"].as_f64().is_some());
    assert!(defaults["margin_threshold"].as_f64().is_some());
    assert!(defaults.get("action_speed").is_some());
    assert!(defaults.get("config_path").is_some());

    let custom_cfg = env.path().join("custom-config.toml");
    let custom_model_dir = env.path().join("custom-models");
    fs::write(
        &custom_cfg,
        format!(
            r#"[system1]
enabled = false
act_threshold = 0.77
margin_threshold = 0.25
model_dir = "{}"

[execution]
speed = "fast"
"#,
            custom_model_dir.display().to_string().replace('\\', "\\\\")
        ),
    )
    .expect("write custom runtime config");

    let custom_out = env
        .cmd()
        .env("GLIDERUN_RUNTIME_CONFIG", &custom_cfg)
        .args(["system1", "status", "--json"])
        .output()
        .expect("run system1 status --json with custom config");
    assert_ok(&custom_out, "system1 status --json (custom config)");
    let custom: serde_json::Value =
        serde_json::from_str(&stdout_str(&custom_out)).expect("system1 custom JSON");
    assert_eq!(custom["enabled"], serde_json::json!(false));
    let act_threshold = custom["act_threshold"]
        .as_f64()
        .expect("act_threshold should be a number");
    assert!(
        (act_threshold - 0.77).abs() < 1e-5,
        "unexpected act_threshold: {act_threshold}"
    );
    let margin_threshold = custom["margin_threshold"]
        .as_f64()
        .expect("margin_threshold should be a number");
    assert!(
        (margin_threshold - 0.25).abs() < 1e-5,
        "unexpected margin_threshold: {margin_threshold}"
    );
    assert_eq!(
        custom["model_dir"],
        serde_json::json!(custom_model_dir.display().to_string())
    );
    assert_eq!(custom["action_speed"], serde_json::json!("fast"));
}

#[cfg(feature = "dev-server")]
#[test]
fn axp_and_mcp_stdio_roundtrip_and_clean_eof() {
    use std::io::{BufRead, BufReader, Write};
    use std::process::{Child, Command, Stdio};
    use std::sync::mpsc;
    use std::time::{Duration, Instant};

    struct KillOnDrop(Child);
    impl Drop for KillOnDrop {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }

    for subcmd in ["axp", "mcp"] {
        let mut child = Command::new(env!("CARGO_BIN_EXE_gliderun"))
            .args([
                subcmd,
                "--stdio",
                "--mode",
                "confirm",
                "--allow-config-write",
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn gliderun stdio");
        let mut stdin = child.stdin.take().expect("stdin");
        let stdout = child.stdout.take().expect("stdout");
        let mut guard = KillOnDrop(child);

        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            let reader = BufReader::new(stdout);
            for line in reader.lines().map_while(Result::ok) {
                if !line.trim().is_empty() && tx.send(line).is_err() {
                    break;
                }
            }
        });

        let send = |stdin: &mut std::process::ChildStdin, v: serde_json::Value| {
            let s = serde_json::to_string(&v).expect("serialize");
            writeln!(stdin, "{s}").expect("write stdin");
            stdin.flush().expect("flush stdin");
        };
        let recv = |rx: &mpsc::Receiver<String>| -> serde_json::Value {
            let line = rx
                .recv_timeout(Duration::from_secs(10))
                .expect("timed out waiting for stdio response");
            serde_json::from_str(&line).expect("valid JSON-RPC stdout line")
        };

        send(
            &mut stdin,
            serde_json::json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize" }),
        );
        let init = recv(&rx);
        assert_eq!(init["id"], 1);
        assert_eq!(init["result"]["serverInfo"]["name"], "gliderun");

        send(
            &mut stdin,
            serde_json::json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/list" }),
        );
        let list = recv(&rx);
        let tools = list["result"]["tools"].as_array().expect("tools array");
        assert_eq!(tools.len(), 40, "expected 40 tools for {subcmd}");

        send(
            &mut stdin,
            serde_json::json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "gliderun.observe",
                    "arguments": { "backend": "demo" }
                }
            }),
        );
        let obs = recv(&rx);
        assert_eq!(obs["result"]["isError"], false);
        assert!(obs["result"]["structuredContent"]["frame_seq"].is_null());

        send(
            &mut stdin,
            serde_json::json!({
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "gliderun.act",
                    "arguments": {
                        "backend": "demo",
                        "mode": "live",
                        "actions": [{ "kind": "label", "text": "denied" }]
                    }
                }
            }),
        );
        let denied = recv(&rx);
        assert_eq!(denied["result"]["isError"], true);

        drop(stdin);
        let deadline = Instant::now() + Duration::from_secs(5);
        let status = loop {
            if let Some(st) = guard.0.try_wait().expect("try_wait") {
                break st;
            }
            assert!(
                Instant::now() < deadline,
                "{subcmd} --stdio did not exit cleanly on EOF"
            );
            std::thread::sleep(Duration::from_millis(25));
        };
        assert_eq!(status.code(), Some(0), "{subcmd} --stdio exited non-zero");
    }
}
