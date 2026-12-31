//! FluxBench performance budget suite for GlideRun's latency-critical paths.

use std::hint::black_box;
use std::sync::Arc;
use std::time::Duration;

use axp_cu::reactive::{ActionCandidate, BoundingBox, CandidateAction, CandidateSource};
use axp_cu::{BoxFuture, InputCoordSpace, PixelFormat, RawFrame, Rect, WindowInfo};
use fluxbench::prelude::*;
use fluxbench::{TrackingAllocator, bench};

#[global_allocator]
static GLOBAL: TrackingAllocator = TrackingAllocator;
use gliderun_core::axp_native::{AxpNativeClient, AxpNativeRegistry};
use gliderun_core::safety::{SafetyContext, TrustPolicy, evaluate_action_with_context};
use gliderun_core::secure_mask::MaskedFrameOverlay;
use gliderun_core::{
    Action, AxpCapabilityDescriptor, AxpInvokeResult, ExecutionMode, GlideError, GlideResult,
    ObservationRevisionTracker, OcrResultCache, classify_intent, parse_instant,
};
use serde_json::json;

struct StaticAxpClient {
    app_id: String,
    fail: bool,
}

impl AxpNativeClient for StaticAxpClient {
    fn app_id(&self) -> &str {
        &self.app_id
    }

    fn discover_capabilities(&self) -> BoxFuture<'_, GlideResult<Vec<AxpCapabilityDescriptor>>> {
        let app_id = self.app_id.clone();
        let fail = self.fail;
        Box::pin(async move {
            if fail {
                return Err(GlideError::Provider("unavailable".into()));
            }
            Ok(vec![AxpCapabilityDescriptor {
                app_id,
                capability: "docs".into(),
                operation: "get_doc".into(),
                description: "Read doc".into(),
                read_only: true,
                destructive: false,
                idempotent: true,
                input_schema: None,
            }])
        })
    }

    fn invoke(
        &self,
        _capability: &str,
        _operation: &str,
        _params: serde_json::Value,
    ) -> BoxFuture<'_, GlideResult<AxpInvokeResult>> {
        Box::pin(async move {
            Ok(AxpInvokeResult {
                ok: true,
                output: json!({}),
                state_changed: false,
                error: None,
            })
        })
    }
}

#[bench(group = "routing", samples = 30, budget = "1ms")]
fn intent_routing_budget(b: &mut Bencher) {
    let inputs = [
        "label Hello world",
        "scroll down",
        "open Settings and enable dark mode",
        "click the submit button",
    ];
    b.iter(|| {
        for text in inputs {
            black_box(classify_intent(text));
            black_box(parse_instant(text));
        }
    });
}

#[bench(group = "policy", samples = 30, budget = "1ms")]
fn policy_evaluation_budget(b: &mut Bencher) {
    let trust = TrustPolicy::default();
    let ctx = SafetyContext {
        execution_mode: ExecutionMode::Confirm,
        trust_policy: trust,
        ..SafetyContext::default()
    };
    let action = Action::AxpInvoke {
        app_id: "notes".into(),
        capability: "docs".into(),
        operation: "update_doc".into(),
        params: json!({"id": "42"}),
    };
    b.iter(|| black_box(evaluate_action_with_context(&action, &ctx)));
}

#[bench(group = "perception", samples = 30, budget = "1ms")]
fn observation_revision_update_budget(b: &mut Bencher) {
    let mut tracker = ObservationRevisionTracker::default();
    let win = WindowInfo {
        window_id: Some("w1".into()),
        title: "Editor".into(),
        app_name: Some("Code".into()),
        bounds: Some(Rect {
            x: 0,
            y: 0,
            width: 1920,
            height: 1080,
        }),
        coord_space: InputCoordSpace::PhysicalPixels,
        focused: true,
        pid: Some(1234),
        process_start_time_ms: None,
    };
    let rects = [
        Rect {
            x: 10,
            y: 10,
            width: 100,
            height: 40,
        },
        Rect {
            x: 120,
            y: 10,
            width: 100,
            height: 40,
        },
    ];
    b.iter(|| {
        black_box(tracker.update(
            7,
            Some(&win),
            Some("monitor:0"),
            &rects,
            Some("node-42"),
            Some("textbox:Editor"),
            &[],
            false,
        ))
    });
}

#[bench(group = "perception", samples = 30, budget = "1ms")]
fn ocr_cache_exact_hit_budget(b: &mut Bencher) {
    let mut cache = OcrResultCache::with_default_capacity();
    cache.store(
        0xdead_beef,
        Some("w1".into()),
        (1920, 1080),
        vec![ActionCandidate {
            id: "c1".into(),
            label: Some("Submit".into()),
            role: Some("button".into()),
            bbox: Some(BoundingBox {
                x: 10.0,
                y: 20.0,
                width: 80.0,
                height: 32.0,
            }),
            action: CandidateAction::Click { x: 50.0, y: 36.0 },
            source: CandidateSource::Visual,
            prior_confidence: 0.9,
        }],
    );
    b.iter(|| black_box(cache.lookup(0xdead_beef, Some("w1"), (1920, 1080), &[])));
}

#[bench(group = "masking", samples = 30, budget = "2ms")]
fn zero_copy_mask_arc_1080p_budget(b: &mut Bencher) {
    let frame = Arc::new(RawFrame {
        width: 1920,
        height: 1080,
        format: PixelFormat::Rgba8,
        bytes: vec![0u8; 1920 * 1080 * 4],
        display: None,
    });
    let overlay = MaskedFrameOverlay::from_rects(1920, 1080, &[], 0);
    b.iter(|| black_box(overlay.mask_arc(&frame)));
}

#[bench(group = "axp", samples = 30, budget = "1ms")]
fn axp_planning_snapshot_20_dead_budget(b: &mut Bencher) {
    let reg = Arc::new(AxpNativeRegistry::new().with_discovery_config(
        4,
        Duration::from_millis(500),
        Duration::from_secs(60),
    ));
    reg.register(Arc::new(StaticAxpClient {
        app_id: "warm".into(),
        fail: false,
    }));
    for i in 0..20 {
        reg.register(Arc::new(StaticAxpClient {
            app_id: format!("dead-{i}"),
            fail: true,
        }));
    }
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("tokio runtime");
    rt.block_on(async {
        let _ = reg.refresh_app("warm").await;
    });
    b.iter(|| black_box(reg.snapshot_capabilities_for_planning()));
}

fn main() {
    if let Err(e) = fluxbench::run() {
        eprintln!("Error: {e}");
        std::process::exit(1);
    }
}
