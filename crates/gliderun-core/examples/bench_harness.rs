//! Latency and end-to-end benchmark harness for `gliderun-core`.
//!
//! Runs offline component microbenchmarks (Suite A) by default, and optionally
//! runs live OS + model end-to-end dry-run tasks (Suite B) with `--live`.

use std::collections::HashSet;
use std::hint::black_box;
use std::process::ExitCode;
use std::sync::{Arc, RwLock};
use std::time::Instant;

use axp_cu::reactive::{
    ActionCandidate, ActionPolicy, BoundingBox, CandidateAction, CandidateSource, PolicyState,
    SceneConfig, SceneInput, analyze_scene,
};
use axp_cu::{LUMA_GRID_HEIGHT, LUMA_GRID_WIDTH, LumaGrid, PixelFormat, RawFrame};
use gliderun_core::{
    Action, BackendKind, CompositeSystem1Policy, DesktopBackend, ExecutionMode, GlideRunner,
    PlannerRegistry, ProviderSpec, RiskLevel, RunEvent, SafetyBlockKind, SafetyContext,
    SpeculationBenchReport, System1Config, System1TurnContext, TargetInfo, TargetSource,
    VoiceRegistry, evaluate_action_with_context, parse_instant, run_speculation_benchmark,
};
use serde::Serialize;

const DEFAULT_ITERS: usize = 500;
const WARMUP_ITERS: usize = 20;
const DEFAULT_PROVIDER: &str = "demo";
const FRAME_WIDTH: u32 = 1280;
const FRAME_HEIGHT: u32 = 720;
const SYNTHETIC_CANDIDATE_COUNT: usize = 40;

const SUITE_A_HEADER: &str = "=== Suite A: OFFLINE / LOCAL COMPONENT MICROBENCHMARKS ===";
const SUITE_B_HEADER: &str = "=== Suite B: LIVE OS + MODEL END-TO-END TASKS ===";

const INSTANT_PROMPTS: &[&str] = &[
    "scroll down",
    "scroll up",
    "new tab",
    "next tab",
    "copy",
    "zoom in",
    "click Preferences",
    "summarize the open window",
];

const SYSTEM1_GOALS: &[&str] = &[
    "click Preferences",
    "click preferencs",
    "open settings",
    "type rust async in search",
    "click Export",
    "click Save",
];

const CANONICAL_TASKS: &[&str] = &[
    "scroll down",
    "scroll up",
    "new tab",
    "next tab",
    "copy",
    "click Settings",
    "open preferences",
    "type rust async in search",
    "summarize the currently open window and list the visible controls",
    "find the export button and explain how to save the current document as PDF",
];

#[derive(Debug)]
struct CliArgs {
    live: bool,
    suite_c: bool,
    iters: usize,
    provider: String,
    json: bool,
    help: bool,
}

#[derive(Debug, Clone, Serialize)]
struct BenchStats {
    name: String,
    iters: usize,
    min_us: f64,
    p50_us: f64,
    p95_us: f64,
    max_us: f64,
}

#[derive(Debug, Clone, Serialize)]
struct TaskResult {
    index: usize,
    prompt: String,
    status: String,
    turns: usize,
    steps: usize,
    source: String,
    time_to_first_action_ms: Option<f64>,
    total_task_time_ms: f64,
    tier0_hits: usize,
    tier1_hits: usize,
    tier2_hits: usize,
    tier0_ratio: f64,
    tier1_ratio: f64,
    tier2_ratio: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
struct SuiteBSummary {
    provider: String,
    backend: String,
    mode: String,
    tasks_total: usize,
    tasks_ok: usize,
    tasks_empty: usize,
    tasks_error: usize,
    avg_first_action_ms: Option<f64>,
    p50_first_action_ms: Option<f64>,
    p95_first_action_ms: Option<f64>,
    avg_total_ms: f64,
    p50_total_ms: f64,
    p95_total_ms: f64,
    tier0_hits: usize,
    tier1_hits: usize,
    tier2_hits: usize,
    tier0_ratio: f64,
    tier1_ratio: f64,
    tier2_ratio: f64,
}

#[derive(Debug, Serialize)]
struct SuiteBReport {
    summary: SuiteBSummary,
    tasks: Vec<TaskResult>,
}

#[derive(Debug, Serialize)]
struct HarnessReport {
    iters: usize,
    warmup: usize,
    suite_a: Vec<BenchStats>,
    #[serde(skip_serializing_if = "Option::is_none")]
    suite_b: Option<SuiteBReport>,
    #[serde(skip_serializing_if = "Option::is_none")]
    suite_c: Option<SpeculationBenchReport>,
}

struct SafetyCase {
    label: &'static str,
    action: Action,
    target: Option<TargetInfo>,
    expected_risk: RiskLevel,
    expected_block_kind: Option<SafetyBlockKind>,
    active_window_title: Option<&'static str>,
    active_window_app: Option<&'static str>,
    recent_copy_window: Option<&'static str>,
    execution_mode: ExecutionMode,
}

impl SafetyCase {
    fn context(&self) -> SafetyContext<'_> {
        SafetyContext {
            prompt_context: "navigate the desktop safely",
            target: self.target.as_ref(),
            active_window_title: self.active_window_title,
            active_window_app: self.active_window_app,
            modal_detected: false,
            recent_copy_window: self.recent_copy_window,
            recent_typed_in_shell: None,
            user_clarifications: &[],
            execution_mode: self.execution_mode,
            ..SafetyContext::default()
        }
    }
}

fn usage() -> &'static str {
    "Usage: bench_harness [--live] [--iters <N>] [--provider <spec>] [--json]\n\
     \n\
     Options:\n\
       --live              Run Suite B (10 canonical tasks in DryRun mode via GlideRunner)\n\
       --iters <N>         Iterations per Suite A microbenchmark (default: 500, warmup: 20)\n\
       --provider <spec>   Provider spec for Suite B (default: demo)\n\
       --json              Emit structured JSON output\n\
       -h, --help          Show this help message"
}

fn parse_args() -> Result<CliArgs, String> {
    let mut live = false;
    let mut suite_c = false;
    let mut iters = DEFAULT_ITERS;
    let mut provider = DEFAULT_PROVIDER.to_string();
    let mut json = false;
    let mut help = false;

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--live" => live = true,
            "--suite-c" | "--speculation" => suite_c = true,
            "--json" => json = true,
            "-h" | "--help" => help = true,
            "--iters" => {
                let raw = args
                    .next()
                    .ok_or_else(|| "missing value for --iters".to_string())?;
                iters = parse_positive_usize(&raw, "--iters")?;
            }
            "--provider" => {
                let raw = args
                    .next()
                    .ok_or_else(|| "missing value for --provider".to_string())?;
                if raw.trim().is_empty() {
                    return Err("value for --provider cannot be empty".to_string());
                }
                provider = raw;
            }
            other => {
                if let Some(raw) = other.strip_prefix("--iters=") {
                    iters = parse_positive_usize(raw, "--iters")?;
                } else if let Some(raw) = other.strip_prefix("--provider=") {
                    if raw.trim().is_empty() {
                        return Err("value for --provider cannot be empty".to_string());
                    }
                    provider = raw.to_string();
                } else {
                    return Err(format!("unknown argument: {other}"));
                }
            }
        }
    }

    Ok(CliArgs {
        live,
        suite_c,
        iters,
        provider,
        json,
        help,
    })
}

fn parse_positive_usize(raw: &str, flag: &str) -> Result<usize, String> {
    let value = raw
        .parse::<usize>()
        .map_err(|_| format!("invalid integer for {flag}: {raw}"))?;
    if value == 0 {
        return Err(format!("{flag} must be >= 1"));
    }
    Ok(value)
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let scaled = ((sorted.len() - 1) as f64 * p).round();
    let idx = (scaled.max(0.0) as usize).min(sorted.len() - 1);
    sorted.get(idx).copied().unwrap_or(0.0)
}

fn compute_stats(name: &str, mut samples_us: Vec<f64>) -> BenchStats {
    samples_us.sort_by(f64::total_cmp);
    let min_us = samples_us.first().copied().unwrap_or(0.0);
    let max_us = samples_us.last().copied().unwrap_or(0.0);
    BenchStats {
        name: name.to_string(),
        iters: samples_us.len(),
        min_us,
        p50_us: percentile(&samples_us, 0.50),
        p95_us: percentile(&samples_us, 0.95),
        max_us,
    }
}

fn make_synthetic_frame(width: u32, height: u32, variant: u8) -> RawFrame {
    let pixel_count = (width as usize).saturating_mul(height as usize);
    let mut bytes = vec![0u8; pixel_count.saturating_mul(4)];
    for y in 0..height as usize {
        let row_offset = y * width as usize * 4;
        let is_top_bar = y < 64;
        let is_modal_row = (160..540).contains(&y);
        for x in 0..width as usize {
            let idx = row_offset + x * 4;
            let is_modal_col = (320..960).contains(&x);
            let (r, g, b) = if is_top_bar {
                (44u8, 48u8, 56u8)
            } else if is_modal_row && is_modal_col {
                let shift = if variant == 1 && (340..620).contains(&x) && (220..360).contains(&y) {
                    60u8
                } else {
                    0u8
                };
                (
                    236u8.saturating_sub(shift),
                    238u8.saturating_sub(shift / 2),
                    242u8,
                )
            } else {
                let grad = ((x ^ y) & 0x1f) as u8;
                (
                    24u8.saturating_add(grad),
                    28u8.saturating_add(grad),
                    34u8.saturating_add(grad),
                )
            };
            if let Some(px) = bytes.get_mut(idx..idx + 4) {
                px[0] = r;
                px[1] = g;
                px[2] = b;
                px[3] = 255;
            }
        }
    }
    RawFrame {
        width,
        height,
        format: PixelFormat::Rgba8,
        bytes,
        display: None,
    }
}

fn make_synthetic_candidates(count: usize) -> Vec<ActionCandidate> {
    const LABELS: &[(&str, &str)] = &[
        ("Preferences", "button"),
        ("Cancel", "button"),
        ("Search", "textbox"),
        ("Save", "button"),
        ("Export", "button"),
        ("Back", "button"),
        ("Forward", "button"),
        ("Reload", "button"),
        ("Home", "button"),
        ("Downloads", "menuitem"),
        ("Bookmarks", "menuitem"),
        ("History", "menuitem"),
        ("Extensions", "menuitem"),
        ("Help", "menuitem"),
        ("General", "tab"),
        ("Privacy", "tab"),
        ("Appearance", "tab"),
        ("Shortcuts", "tab"),
        ("Accounts", "tab"),
        ("Network", "tab"),
    ];

    let mut candidates = Vec::with_capacity(count);
    for i in 0..count {
        let (base_label, role) = LABELS[i % LABELS.len()];
        let label = if i < LABELS.len() {
            base_label.to_string()
        } else {
            format!("{base_label} {i}")
        };
        let col = (i % 8) as f32;
        let row = (i / 8) as f32;
        let x = 60.0 + col * 145.0;
        let y = 90.0 + row * 110.0;
        let action = if role == "textbox" {
            CandidateAction::Type {
                x: x + 60.0,
                y: y + 18.0,
                text: None,
            }
        } else {
            CandidateAction::Click {
                x: x + 60.0,
                y: y + 18.0,
            }
        };
        candidates.push(ActionCandidate {
            id: format!("cand_{i}"),
            action,
            source: CandidateSource::A11y,
            role: Some(role.to_string()),
            label: Some(label),
            bbox: Some(BoundingBox {
                x,
                y,
                width: 120.0,
                height: 36.0,
            }),
            prior_confidence: 0.75 + ((i % 5) as f32) * 0.05,
        });
    }
    candidates
}

fn make_safety_cases() -> Vec<SafetyCase> {
    let safe_target = TargetInfo {
        source: TargetSource::A11yNode,
        role: Some("button".to_string()),
        name: Some("Scroll area".to_string()),
        nearby_text: None,
        editable: Some(false),
        bounds: Some([100, 100, 800, 500]),
    };

    vec![
        SafetyCase {
            label: "Safe",
            action: Action::Scroll {
                x: 640,
                y: 360,
                clicks: -5,
                surface: None,
            },
            target: Some(safe_target.clone()),
            expected_risk: RiskLevel::Safe,
            expected_block_kind: None,
            active_window_title: Some("Document Viewer"),
            active_window_app: Some("viewer"),
            recent_copy_window: None,
            execution_mode: ExecutionMode::Confirm,
        },
        SafetyCase {
            label: "Confirm",
            action: Action::Hotkey {
                keys: vec!["ctrl".to_string(), "q".to_string()],
            },
            target: None,
            expected_risk: RiskLevel::Confirm,
            expected_block_kind: None,
            active_window_title: Some("Document Viewer"),
            active_window_app: Some("viewer"),
            recent_copy_window: None,
            execution_mode: ExecutionMode::Confirm,
        },
        SafetyCase {
            label: "ConfirmStrict",
            action: Action::Hotkey {
                keys: vec!["ctrl".to_string(), "v".to_string()],
            },
            target: None,
            expected_risk: RiskLevel::ConfirmStrict,
            expected_block_kind: None,
            active_window_title: Some("Browser"),
            active_window_app: Some("browser"),
            recent_copy_window: Some("Terminal"),
            execution_mode: ExecutionMode::Confirm,
        },
        SafetyCase {
            label: "Blocked",
            action: Action::OpenTarget {
                target: "javascript:alert(1)".to_string(),
            },
            target: None,
            expected_risk: RiskLevel::Blocked,
            expected_block_kind: Some(SafetyBlockKind::Security),
            active_window_title: Some("Browser"),
            active_window_app: Some("browser"),
            recent_copy_window: None,
            execution_mode: ExecutionMode::Confirm,
        },
        SafetyCase {
            label: "GuideMutationForbidden",
            action: Action::Scroll {
                x: 640,
                y: 360,
                clicks: -5,
                surface: None,
            },
            target: Some(safe_target),
            expected_risk: RiskLevel::Blocked,
            expected_block_kind: Some(SafetyBlockKind::GuideMutationForbidden),
            active_window_title: Some("Document Viewer"),
            active_window_app: Some("viewer"),
            recent_copy_window: None,
            execution_mode: ExecutionMode::Guide,
        },
    ]
}

fn run_bench_sync<F>(
    name: &str,
    iters: usize,
    warmup: usize,
    mut f: F,
) -> Result<BenchStats, String>
where
    F: FnMut(usize) -> Result<(), String>,
{
    for i in 0..warmup {
        f(i)?;
    }
    let mut samples_us = Vec::with_capacity(iters);
    for i in 0..iters {
        let start = Instant::now();
        f(i)?;
        samples_us.push(start.elapsed().as_secs_f64() * 1_000_000.0);
    }
    Ok(compute_stats(name, samples_us))
}

fn run_suite_a(rt: &tokio::runtime::Runtime, iters: usize) -> Result<Vec<BenchStats>, String> {
    let frame_a = make_synthetic_frame(FRAME_WIDTH, FRAME_HEIGHT, 0);
    let frame_b = make_synthetic_frame(FRAME_WIDTH, FRAME_HEIGHT, 1);
    let candidates = make_synthetic_candidates(SYNTHETIC_CANDIDATE_COUNT);

    let mut dead_ends = HashSet::new();
    dead_ends.insert("click:100,100".to_string());
    dead_ends.insert("click:245,90".to_string());

    let system1_ctx = Arc::new(RwLock::new(System1TurnContext {
        structural_hash: Some(0x9e37_79b9_7f4a_7c15),
        dead_end_keys: dead_ends,
        foreground_modal_bounds: Some(BoundingBox {
            x: 320.0,
            y: 160.0,
            width: 640.0,
            height: 380.0,
        }),
        modal_text_context: "Preferences dialog".to_string(),
        prompt_type_payload: None,
        display: None,
    }));
    let policy = CompositeSystem1Policy::new(Arc::clone(&system1_ctx), &System1Config::default());
    let scene_config = SceneConfig::default();
    let safety_cases = make_safety_cases();

    // Verify all 5 safety classifications once before timing.
    for case in &safety_cases {
        let decision = evaluate_action_with_context(&case.action, &case.context());
        if decision.risk != case.expected_risk || decision.block_kind != case.expected_block_kind {
            return Err(format!(
                "safety case '{}' returned ({:?}, {:?}), expected ({:?}, {:?})",
                case.label,
                decision.risk,
                decision.block_kind,
                case.expected_risk,
                case.expected_block_kind
            ));
        }
    }

    let mut results = Vec::with_capacity(5);

    // 1. Tier-0 parse_instant
    results.push(run_bench_sync(
        "Tier-0 parse_instant",
        iters,
        WARMUP_ITERS,
        |i| {
            let prompt = INSTANT_PROMPTS[i % INSTANT_PROMPTS.len()];
            let parsed = parse_instant(black_box(prompt));
            black_box(parsed);
            Ok(())
        },
    )?);

    // 2. Tier-1 CompositeSystem1Policy (ActionPolicy::decide over 40 candidates)
    let system1_label = format!(
        "Tier-1 CompositeSystem1Policy ({} candidates)",
        candidates.len()
    );
    results.push(run_bench_sync(&system1_label, iters, WARMUP_ITERS, |i| {
        let goal = SYSTEM1_GOALS[i % SYSTEM1_GOALS.len()];
        let state = PolicyState::new(goal);
        let decision = rt
            .block_on(policy.decide(black_box(&state), black_box(&candidates)))
            .map_err(|err| format!("CompositeSystem1Policy::decide failed: {err}"))?;
        black_box(decision);
        Ok(())
    })?);

    // 3. analyze_scene (1280x720 RawFrame + 40 candidates)
    let scene_label = format!(
        "analyze_scene ({FRAME_WIDTH}x{FRAME_HEIGHT} + {} candidates)",
        candidates.len()
    );
    results.push(run_bench_sync(&scene_label, iters, WARMUP_ITERS, |_| {
        let input = SceneInput {
            frame: Some(&frame_a),
            dirty_rects: &[],
            active_window: None,
            cursor: None,
        };
        let scene = analyze_scene(
            black_box(&input),
            black_box(candidates.clone()),
            black_box(&scene_config),
        );
        black_box(scene);
        Ok(())
    })?);

    // 4. LumaGrid (256x160) diff (from_raw + max_abs_diff on 1280x720 RGBA frames)
    let luma_label = format!(
        "LumaGrid ({LUMA_GRID_WIDTH}x{LUMA_GRID_HEIGHT}) diff ({FRAME_WIDTH}x{FRAME_HEIGHT} RGBA)"
    );
    results.push(run_bench_sync(&luma_label, iters, WARMUP_ITERS, |_| {
        let grid_a = LumaGrid::from_raw(
            black_box(&frame_a.bytes),
            frame_a.width,
            frame_a.height,
            frame_a.format,
        )
        .map_err(|err| format!("LumaGrid::from_raw(frame_a) failed: {err}"))?;
        let grid_b = LumaGrid::from_raw(
            black_box(&frame_b.bytes),
            frame_b.width,
            frame_b.height,
            frame_b.format,
        )
        .map_err(|err| format!("LumaGrid::from_raw(frame_b) failed: {err}"))?;
        let diff = grid_a.max_abs_diff(black_box(&grid_b));
        black_box(diff);
        Ok(())
    })?);

    // 5. SafetyGate (evaluate_action_with_context across all 5 classifications)
    results.push(run_bench_sync(
        "SafetyGate (5 classifications)",
        iters,
        WARMUP_ITERS,
        |_| {
            for case in &safety_cases {
                let ctx = case.context();
                let decision =
                    evaluate_action_with_context(black_box(&case.action), black_box(&ctx));
                black_box(decision);
            }
            Ok(())
        },
    )?);

    Ok(results)
}

fn classify_tier(source: &str) -> u8 {
    let lower = source.to_ascii_lowercase();
    if lower.starts_with("instant") {
        0
    } else if lower.starts_with("system1") {
        1
    } else {
        2
    }
}

fn ratios(tier0: usize, tier1: usize, tier2: usize) -> (f64, f64, f64) {
    let total = tier0 + tier1 + tier2;
    if total == 0 {
        return (0.0, 0.0, 0.0);
    }
    let denom = total as f64;
    (
        tier0 as f64 / denom,
        tier1 as f64 / denom,
        tier2 as f64 / denom,
    )
}

fn run_suite_b(rt: &tokio::runtime::Runtime, provider_raw: &str) -> Result<SuiteBReport, String> {
    let provider_spec = ProviderSpec::parse(provider_raw)
        .map_err(|err| format!("invalid --provider '{provider_raw}': {err}"))?;
    let backend = DesktopBackend::resolve(BackendKind::Auto)
        .map_err(|err| format!("failed to resolve native desktop backend: {err}"))?;
    let backend_label = backend.label().to_string();
    let backend = Arc::new(backend);
    let planners = Arc::new(
        PlannerRegistry::load_default().unwrap_or_else(|_| PlannerRegistry::with_defaults()),
    );
    let voice = Arc::new(VoiceRegistry::with_defaults());

    let mut tasks = Vec::with_capacity(CANONICAL_TASKS.len());
    let mut first_action_samples = Vec::new();
    let mut total_samples = Vec::with_capacity(CANONICAL_TASKS.len());
    let mut tasks_ok = 0usize;
    let mut tasks_empty = 0usize;
    let mut tasks_error = 0usize;
    let mut total_t0 = 0usize;
    let mut total_t1 = 0usize;
    let mut total_t2 = 0usize;

    for (idx, prompt) in CANONICAL_TASKS.iter().enumerate() {
        let runner = GlideRunner::from_shared_backend(
            Arc::clone(&backend),
            Arc::clone(&planners),
            Arc::clone(&voice),
            provider_spec.clone(),
            ExecutionMode::DryRun,
        );

        let started = Instant::now();
        let mut first_action_ms: Option<f64> = None;
        let mut t0 = 0usize;
        let mut t1 = 0usize;
        let mut t2 = 0usize;

        let outcome = rt.block_on(runner.run_with_events(prompt, |event| {
            if let RunEvent::Planned { source, count, .. } = event {
                if *count > 0 && first_action_ms.is_none() {
                    first_action_ms = Some(started.elapsed().as_secs_f64() * 1_000.0);
                }
                match classify_tier(source) {
                    0 => t0 += 1,
                    1 => t1 += 1,
                    _ => t2 += 1,
                }
            }
        }));
        let total_ms = started.elapsed().as_secs_f64() * 1_000.0;
        total_samples.push(total_ms);
        if let Some(ms) = first_action_ms {
            first_action_samples.push(ms);
        }

        let (r0, r1, r2) = ratios(t0, t1, t2);
        total_t0 += t0;
        total_t1 += t1;
        total_t2 += t2;

        match outcome {
            Ok(out) => {
                let status = if out.done_summary.is_some() || !out.steps.is_empty() {
                    tasks_ok += 1;
                    "ok"
                } else {
                    tasks_empty += 1;
                    "empty"
                };
                tasks.push(TaskResult {
                    index: idx + 1,
                    prompt: (*prompt).to_string(),
                    status: status.to_string(),
                    turns: out.turns,
                    steps: out.steps.len(),
                    source: out.source,
                    time_to_first_action_ms: first_action_ms,
                    total_task_time_ms: total_ms,
                    tier0_hits: t0,
                    tier1_hits: t1,
                    tier2_hits: t2,
                    tier0_ratio: r0,
                    tier1_ratio: r1,
                    tier2_ratio: r2,
                    error: None,
                });
            }
            Err(err) => {
                tasks_error += 1;
                tasks.push(TaskResult {
                    index: idx + 1,
                    prompt: (*prompt).to_string(),
                    status: "error".to_string(),
                    turns: 0,
                    steps: 0,
                    source: "error".to_string(),
                    time_to_first_action_ms: first_action_ms,
                    total_task_time_ms: total_ms,
                    tier0_hits: t0,
                    tier1_hits: t1,
                    tier2_hits: t2,
                    tier0_ratio: r0,
                    tier1_ratio: r1,
                    tier2_ratio: r2,
                    error: Some(err.to_string()),
                });
            }
        }
    }

    first_action_samples.sort_by(f64::total_cmp);
    total_samples.sort_by(f64::total_cmp);
    let avg_first_action_ms = if first_action_samples.is_empty() {
        None
    } else {
        Some(first_action_samples.iter().sum::<f64>() / first_action_samples.len() as f64)
    };
    let p50_first_action_ms =
        (!first_action_samples.is_empty()).then(|| percentile(&first_action_samples, 0.50));
    let p95_first_action_ms =
        (!first_action_samples.is_empty()).then(|| percentile(&first_action_samples, 0.95));
    let avg_total_ms = if total_samples.is_empty() {
        0.0
    } else {
        total_samples.iter().sum::<f64>() / total_samples.len() as f64
    };
    let (tier0_ratio, tier1_ratio, tier2_ratio) = ratios(total_t0, total_t1, total_t2);

    Ok(SuiteBReport {
        summary: SuiteBSummary {
            provider: provider_raw.to_string(),
            backend: backend_label,
            mode: "dry_run".to_string(),
            tasks_total: tasks.len(),
            tasks_ok,
            tasks_empty,
            tasks_error,
            avg_first_action_ms,
            p50_first_action_ms,
            p95_first_action_ms,
            avg_total_ms,
            p50_total_ms: percentile(&total_samples, 0.50),
            p95_total_ms: percentile(&total_samples, 0.95),
            tier0_hits: total_t0,
            tier1_hits: total_t1,
            tier2_hits: total_t2,
            tier0_ratio,
            tier1_ratio,
            tier2_ratio,
        },
        tasks,
    })
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        return s.to_string();
    }
    let prefix: String = s.chars().take(max_chars.saturating_sub(3)).collect();
    format!("{prefix}...")
}

fn print_suite_a(stats: &[BenchStats]) {
    println!("{SUITE_A_HEADER}");
    println!(
        "{:<48} {:>7} {:>10} {:>10} {:>10} {:>10}",
        "Benchmark", "Iters", "Min (us)", "P50 (us)", "P95 (us)", "Max (us)"
    );
    println!("{}", "-".repeat(100));
    for row in stats {
        println!(
            "{:<48} {:>7} {:>10.2} {:>10.2} {:>10.2} {:>10.2}",
            row.name, row.iters, row.min_us, row.p50_us, row.p95_us, row.max_us
        );
    }
}

fn format_opt_ms(value: Option<f64>) -> String {
    match value {
        Some(ms) => format!("{ms:.2}"),
        None => "-".to_string(),
    }
}

fn print_suite_b(report: &SuiteBReport) {
    println!();
    println!("{SUITE_B_HEADER}");
    println!(
        "Backend: {} | Provider: {} | Mode: {}",
        report.summary.backend, report.summary.provider, report.summary.mode
    );
    println!(
        "{:>2} {:<34} {:<7} {:>10} {:>10} {:>4} {:>4} {:>4} {:<18}",
        "#", "Task", "Status", "1st (ms)", "Tot (ms)", "T0", "T1", "T2", "Source"
    );
    println!("{}", "-".repeat(105));
    for task in &report.tasks {
        println!(
            "{:>2} {:<34} {:<7} {:>10} {:>10.2} {:>4} {:>4} {:>4} {:<18}",
            task.index,
            truncate_chars(&task.prompt, 34),
            task.status,
            format_opt_ms(task.time_to_first_action_ms),
            task.total_task_time_ms,
            task.tier0_hits,
            task.tier1_hits,
            task.tier2_hits,
            truncate_chars(&task.source, 18),
        );
        if let Some(err) = &task.error {
            println!("   error: {err}");
        }
    }
    println!("{}", "-".repeat(105));
    let s = &report.summary;
    println!(
        "Summary: total={} ok={} empty={} error={} | 1st_ms avg={} p50={} p95={} | total_ms avg={:.2} p50={:.2} p95={:.2}",
        s.tasks_total,
        s.tasks_ok,
        s.tasks_empty,
        s.tasks_error,
        format_opt_ms(s.avg_first_action_ms),
        format_opt_ms(s.p50_first_action_ms),
        format_opt_ms(s.p95_first_action_ms),
        s.avg_total_ms,
        s.p50_total_ms,
        s.p95_total_ms
    );
    println!(
        "Tier hits: T0={} ({:.1}%) | T1={} ({:.1}%) | T2={} ({:.1}%)",
        s.tier0_hits,
        s.tier0_ratio * 100.0,
        s.tier1_hits,
        s.tier1_ratio * 100.0,
        s.tier2_hits,
        s.tier2_ratio * 100.0
    );
}

fn run() -> Result<Option<HarnessReport>, String> {
    let args = parse_args()?;
    if args.help {
        println!("{}", usage());
        return Ok(None);
    }

    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|err| format!("failed to build tokio runtime: {err}"))?;

    let suite_a = run_suite_a(&rt, args.iters)?;
    let suite_b = if args.live {
        Some(run_suite_b(&rt, &args.provider)?)
    } else {
        None
    };

    let suite_c = if args.suite_c {
        Some(run_speculation_benchmark())
    } else {
        None
    };

    let report = HarnessReport {
        iters: args.iters,
        warmup: WARMUP_ITERS,
        suite_a,
        suite_b,
        suite_c,
    };

    if args.json {
        let json = serde_json::to_string_pretty(&report)
            .map_err(|err| format!("failed to serialize benchmark report as JSON: {err}"))?;
        println!("{json}");
    } else {
        print_suite_a(&report.suite_a);
        if let Some(b) = &report.suite_b {
            print_suite_b(b);
        }
        if let Some(c) = &report.suite_c {
            print_suite_c(c);
        }
    }

    Ok(Some(report))
}

fn print_suite_c(report: &SpeculationBenchReport) {
    println!();
    println!(
        "=== Suite C: MID-UTTERANCE SPECULATION BENCHMARK ({} scenarios) ===",
        report.scenarios_total
    );
    println!("  Precision:              {:.1}%", report.precision * 100.0);
    println!(
        "  Early-fire recall:      {:.1}% ({}/{})",
        report.early_fire_recall * 100.0,
        report.early_fires_correct,
        report.eligible_safe_total
    );
    println!(
        "  False-fire rate (FFR):  {:.2}% ({}/{})",
        report.false_fire_rate * 100.0,
        report.false_fires,
        report.non_eligible_total
    );
    println!(
        "  Destructive/DryRun:     {:.2}% ({})",
        report.destructive_fire_rate * 100.0,
        report.destructive_or_dryrun_fires
    );
    println!(
        "  Tail preservation:      {:.1}% ({}/{})",
        report.tail_preservation_rate * 100.0,
        report.tail_cases_preserved,
        report.tail_cases_total
    );
    println!(
        "  Handoff accuracy:       {:.1}% ({}/{})",
        report.handoff_accuracy * 100.0,
        report.handoff_correct,
        report.handoff_total
    );
    println!("  Gate P95 latency:       {:.1} us", report.gate_p95_us);
    println!(
        "  Baseline median lat.:   {:.1} ms",
        report.baseline_median_latency_ms
    );
    println!(
        "  Speculative median lat.:{:.1} ms",
        report.speculative_median_latency_ms
    );
    println!(
        "  Net median saved:       {:.1} ms",
        report.median_latency_saved_ms
    );
    println!(
        "  Net mean saved (all):   {:.1} ms",
        report.net_mean_latency_saved_ms
    );
    println!(
        "  Eligible median saved:  {:.1} ms",
        report.eligible_median_latency_saved_ms
    );
    println!(
        "  CI Gates:               {}",
        if report.passed_all_gates {
            "PASS"
        } else {
            "FAIL"
        }
    );
}
fn main() -> ExitCode {
    match run() {
        Ok(_) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("bench_harness error: {err}");
            ExitCode::FAILURE
        }
    }
}
