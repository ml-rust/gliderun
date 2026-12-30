//! Deterministic end-to-end fault-injection and lifecycle integration tests
//! covering leases, safety gating, batch preconditions, task-tree cancellation,
//! routing isolation, outbound `Action::AxpInvoke`, and fast-path invariants.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use axp_cu::reactive::{ActionCandidate, BoundingBox, CandidateAction, CandidateSource};
use axp_cu::{BoxFuture, DirtyRect, PixelFormat, RawFrame, Rect};
use gliderun_core::axp_native::{AxpNativeClient, AxpNativeRegistry};
use gliderun_core::backend::{BackendKind, DesktopBackend};
use gliderun_core::execution::{ActionExecutor, ExecutionPolicyInput};
use gliderun_core::runner::{CancelSignal, GlideRunner, RunConfig};
use gliderun_core::safety::{
    RiskLevel, SafetyBlockKind, SafetyContext, evaluate_action_with_context,
};
use gliderun_core::screen_hub::{HubCadence, WarmScreenHub};
use gliderun_core::secure_mask::MaskedFrameOverlay;
use gliderun_core::session::{ConversationSession, InputSource};
use gliderun_core::task_runtime::{
    ActionBatchSpec, DesktopControlLease, LiveActionSpec, TaskKind, TaskSupervisor,
};
use gliderun_core::{
    Action, ActionOutcome, ActionProposal, AxpCapabilityDescriptor, AxpInvokeResult,
    ExecutionMechanism, ExecutionMode, ExecutionScope, GlideError, GlideResult, OcrCacheLookup,
    OcrResultCache, Preconditions, ProposalOrigin, ProviderSpec, RoutingProfile, TrustPolicy,
    select_best_mechanism,
};
use serde_json::json;

struct MockAxpClient {
    app_id: String,
    caps: Vec<AxpCapabilityDescriptor>,
    next_result: AxpInvokeResult,
    invoke_calls: Arc<AtomicUsize>,
}

impl AxpNativeClient for MockAxpClient {
    fn app_id(&self) -> &str {
        &self.app_id
    }

    fn discover_capabilities(&self) -> BoxFuture<'_, GlideResult<Vec<AxpCapabilityDescriptor>>> {
        let caps = self.caps.clone();
        Box::pin(async move { Ok(caps) })
    }

    fn invoke(
        &self,
        _capability: &str,
        _operation: &str,
        _params: serde_json::Value,
    ) -> BoxFuture<'_, GlideResult<AxpInvokeResult>> {
        self.invoke_calls.fetch_add(1, Ordering::SeqCst);
        let res = self.next_result.clone();
        Box::pin(async move { Ok(res) })
    }
}

fn demo_supervisor() -> TaskSupervisor {
    let session = Arc::new(std::sync::Mutex::new(ConversationSession::new_in_memory()));
    TaskSupervisor::new(session, Some(Arc::new(DesktopBackend::Demo)))
}

#[allow(clippy::too_many_arguments)]
fn basic_policy_input<'a>(
    mode: ExecutionMode,
    trust_policy: &'a TrustPolicy,
    recent_copy_window: &'a mut Option<String>,
    expected_cursor: &'a mut Option<(i32, i32)>,
    last_editable: &'a mut Option<String>,
    approve_all: &'a AtomicBool,
    takeover: &'a AtomicBool,
    cancel_signal: &'a CancelSignal,
) -> ExecutionPolicyInput<'a> {
    ExecutionPolicyInput {
        turn: 1,
        step: 1,
        mode,
        trust_policy,
        action_speed: gliderun_core::ActionSpeed::Fast,
        prompt_context: "",
        raw_a11y: None,
        compact_a11y: None,
        active_window: None,
        modal_detected: false,
        recent_copy_window,
        recent_typed_in_shell: None,
        user_clarifications: &[],
        ocr_candidates: &[],
        display: None,
        monitor_id: None,
        preferred_target_window: None,
        skip_settle: true,
        approve_all,
        expected_cursor,
        takeover,
        last_targeted_editable_node_id: last_editable,
        monitor: None,
        reused_pre_frame: None,
        screen_hub: None,
        confirm_handler: None,
        semantic_judge: None,
        trace_bus: None,
        cancel_signal,
        dispatch_timeout: Some(Duration::from_secs(2)),
    }
}

#[tokio::test]
async fn lease_timeout_fails_closed_without_running_concurrently() {
    let lease = DesktopControlLease::new();
    let _held = lease
        .try_acquire_owned()
        .expect("initial lease should succeed");
    let cancel = CancelSignal::new();
    let err = lease
        .acquire_owned_for_task(42, Duration::from_millis(60), &cancel)
        .await
        .expect_err("second caller must fail closed on lease timeout");
    assert!(
        err.to_string().to_lowercase().contains("lease")
            || err.to_string().to_lowercase().contains("timed out"),
        "unexpected error: {err}"
    );
}

#[tokio::test]
async fn priority_lease_reservation_blocks_competing_caller() {
    let lease = DesktopControlLease::new();
    let _priority = lease.reserve_priority(100);
    let lease_bg = lease.clone();
    let cancel = CancelSignal::new();
    let cancel_bg = cancel.clone();

    let waiter = tokio::spawn(async move {
        lease_bg
            .acquire_owned_for_task(200, Duration::from_millis(80), &cancel_bg)
            .await
    });

    let err = waiter
        .await
        .expect("task join")
        .expect_err("competing caller must be blocked while priority reservation is held");
    assert!(
        err.to_string().to_lowercase().contains("lease")
            || err.to_string().to_lowercase().contains("timed out"),
        "unexpected error: {err}"
    );
}

#[tokio::test]
async fn speculative_execution_rejects_javascript_open_target() {
    let sup = demo_supervisor();
    let proposal = ActionProposal {
        id: "spec-js".into(),
        task_id: 1,
        action: Action::OpenTarget {
            target: "javascript:alert(1)".into(),
        },
        target: None,
        preconditions: Preconditions {
            expected_frame_seq: None,
            expected_window_id: None,
            pinned_window_id: None,
            execution_scope: ExecutionScope::FullDesktop,
            require_no_modal: true,
        },
        expected_effect: None,
        origin: ProposalOrigin::Speculative,
    };
    let outcome = sup
        .try_execute_speculative_proposal(proposal)
        .await
        .expect("speculative call returns outcome");
    assert!(
        matches!(outcome, ActionOutcome::Rejected { .. }),
        "expected Rejected for javascript: URI, got {outcome:?}"
    );
}

#[tokio::test]
async fn live_action_rejects_confirm_risk_without_handler() {
    let sup = demo_supervisor();
    let spec = LiveActionSpec {
        action: Action::AxpInvoke {
            app_id: "notes".into(),
            capability: "docs".into(),
            operation: "update_note".into(),
            params: json!({"id": "1"}),
        },
        mode: ExecutionMode::Live,
        trust_policy: TrustPolicy::default(),
        prompt_context: "update note".into(),
        scope: ExecutionScope::FullDesktop,
        expected_frame_seq: None,
        expected_window_id: None,
        require_no_modal: false,
        modal_detected: false,
        active_window: None,
        raw_a11y: None,
        compact_a11y: None,
        ocr_candidates: Vec::new(),
        display: None,
        target: None,
        semantic_judge: None,
        screen_hub: None,
        trace_bus: None,
        action_speed: gliderun_core::ActionSpeed::Fast,
        recent_typed_in_shell: None,
        user_clarifications: Vec::new(),
        monitor_id: None,
        preferred_target_window: None,
        wait_for_confirm: false,
        skip_settle: true,
        cancel_signal: None,
        dispatch_timeout: None,
        lease_timeout: Some(Duration::from_millis(200)),
        backend_kind: BackendKind::Demo,
    };
    let res = sup
        .execute_live_action(spec)
        .await
        .expect("execute_live_action returns ExecutionResult");
    assert!(
        matches!(
            res.outcome,
            ActionOutcome::Rejected {
                risk: RiskLevel::Confirm,
                ..
            }
        ),
        "live origin must never auto-allow Confirm without approval, got {:?}",
        res.outcome
    );
}

#[tokio::test]
async fn batch_execution_aborts_on_window_precondition_mismatch() {
    let sup = demo_supervisor();
    let handle = sup
        .submit_computer_use_actions(ActionBatchSpec {
            actions: vec![Action::Label {
                text: "should-not-run".into(),
            }],
            mode: ExecutionMode::Confirm,
            backend: BackendKind::Demo,
            config: RunConfig {
                scope: ExecutionScope::BackgroundWindow {
                    window_id: "missing-window-id-999".into(),
                    pid: 0,
                    process_start_time_ms: None,
                    allow_focus_fallback: false,
                },
                ..RunConfig::default()
            },
            expected_frame_seq: None,
            screen_hub: None,
            trace_bus: None,
            capture_guard: None,
            semantic_judge: None,
            use_session: false,
            initial_run_state: None,
            target_window: None,
            wait_for_confirm: false,
        })
        .expect("submit batch");
    let out = handle.wait().await;
    assert!(
        out.is_err()
            || out
                .as_ref()
                .is_ok_and(|o| o.steps.iter().all(|s| !s.executed)),
        "expected batch abort or zero executed steps for missing window, got {out:?}"
    );
}

#[tokio::test]
async fn unknown_effect_sets_requires_reconcile_on_partial_axp_failure() {
    let invoke_calls = Arc::new(AtomicUsize::new(0));
    let client = Arc::new(MockAxpClient {
        app_id: "mail".into(),
        caps: vec![AxpCapabilityDescriptor {
            app_id: "mail".into(),
            capability: "messages".into(),
            operation: "get_inbox".into(),
            description: "List inbox".into(),
            read_only: true,
            destructive: false,
            idempotent: true,
            input_schema: None,
        }],
        next_result: AxpInvokeResult {
            ok: false,
            output: json!({}),
            state_changed: true,
            error: Some("socket reset after write".into()),
        },
        invoke_calls: Arc::clone(&invoke_calls),
    });
    let registry = AxpNativeRegistry::new();
    registry.register(client);
    let executor = ActionExecutor::new(Arc::new(DesktopBackend::Demo), DesktopControlLease::new())
        .with_axp_native(Arc::new(registry));

    let proposal = ActionProposal {
        id: "axp-unk".into(),
        task_id: 1,
        action: Action::AxpInvoke {
            app_id: "mail".into(),
            capability: "messages".into(),
            operation: "get_inbox".into(),
            params: json!({}),
        },
        target: None,
        preconditions: Preconditions::default(),
        expected_effect: None,
        origin: ProposalOrigin::Planner,
    };
    let trust = TrustPolicy::default();
    let mut copy_win = None;
    let mut cursor = None;
    let mut editable = None;
    let approve_all = AtomicBool::new(false);
    let takeover = AtomicBool::new(false);
    let cancel = CancelSignal::new();
    let res = executor
        .execute(
            proposal,
            Duration::from_millis(200),
            basic_policy_input(
                ExecutionMode::Confirm,
                &trust,
                &mut copy_win,
                &mut cursor,
                &mut editable,
                &approve_all,
                &takeover,
                &cancel,
            ),
        )
        .await
        .expect("executor returns ExecutionResult");
    assert_eq!(invoke_calls.load(Ordering::SeqCst), 1);
    assert!(
        matches!(
            res.outcome,
            ActionOutcome::UnknownEffect {
                requires_reconcile: true,
                ..
            }
        ),
        "expected UnknownEffect(requires_reconcile: true), got {:?}",
        res.outcome
    );
}

#[tokio::test]
async fn task_tree_cancel_all_cancels_children_and_clears_state() {
    let sup = demo_supervisor();
    let parent = sup
        .submit_computer_use(gliderun_core::task_runtime::RunSpec {
            prompt: "label parent".into(),
            source: InputSource::Typed,
            kind: TaskKind::ComputerUse,
            mode: ExecutionMode::DryRun,
            provider: ProviderSpec::demo(),
            backend_kind: BackendKind::Demo,
            scope: ExecutionScope::FullDesktop,
            config: RunConfig::default(),
            trust_policy: Some(TrustPolicy::default()),
            target_window: None,
            use_session: false,
            initial_run_state: None,
            semantic_judge: None,
            custom_planners: None,
            voice: None,
            cached_ocr: None,
            trace_bus: None,
            screen_hub: None,
            scope_override: None,
            capture_guard: None,
        })
        .expect("submit parent");
    sup.register_child(parent.run_id, 999_999);
    sup.cancel_all();
    let _ = parent.wait().await;
    assert_eq!(sup.snapshot().active_run_id, None);
}

#[tokio::test]
async fn routing_profile_local_blocks_remote_provider() {
    let cfg = RunConfig {
        routing_profile: RoutingProfile::Local,
        ..RunConfig::default()
    };
    let runner = GlideRunner::new(
        DesktopBackend::Demo,
        ProviderSpec::parse("openai:gpt-4o").expect("valid spec"),
        ExecutionMode::DryRun,
    )
    .with_config(cfg);
    let err = runner
        .run("describe the active window")
        .await
        .expect_err("RoutingProfile::Local must reject remote providers");
    assert!(
        matches!(err, GlideError::Blocked(_))
            || err.to_string().to_lowercase().contains("local")
            || err.to_string().to_lowercase().contains("remote"),
        "unexpected error: {err}"
    );
}

#[tokio::test]
async fn axp_native_discovery_hierarchy_policy_and_unregistered_fallback() {
    let invoke_calls = Arc::new(AtomicUsize::new(0));
    let client = Arc::new(MockAxpClient {
        app_id: "calendar".into(),
        caps: vec![AxpCapabilityDescriptor {
            app_id: "calendar".into(),
            capability: "events".into(),
            operation: "list_events".into(),
            description: "List upcoming events".into(),
            read_only: true,
            destructive: false,
            idempotent: true,
            input_schema: None,
        }],
        next_result: AxpInvokeResult {
            ok: true,
            output: json!({"events": []}),
            state_changed: false,
            error: None,
        },
        invoke_calls: Arc::clone(&invoke_calls),
    });
    let registry = AxpNativeRegistry::new();
    registry.register(client);
    let discovered = registry.discover_all().await;
    assert_eq!(discovered.len(), 1);
    assert_eq!(
        registry.select_mechanism(Some("calendar"), false, false, true, true, true),
        ExecutionMechanism::AxpNative
    );
    assert_eq!(
        select_best_mechanism(&[
            ExecutionMechanism::VisualCoordinate,
            ExecutionMechanism::Ocr,
            ExecutionMechanism::Accessibility,
            ExecutionMechanism::AxpNative,
        ]),
        Some(ExecutionMechanism::AxpNative)
    );

    // Policy: Guide allows read-only AxpInvoke, blocks mutating AxpInvoke.
    let trust = TrustPolicy::default();
    let guide_ctx = SafetyContext {
        execution_mode: ExecutionMode::Guide,
        trust_policy: trust.clone(),
        ..SafetyContext::default()
    };
    let read_only = evaluate_action_with_context(
        &Action::AxpInvoke {
            app_id: "calendar".into(),
            capability: "events".into(),
            operation: "list_events".into(),
            params: json!({}),
        },
        &guide_ctx,
    );
    assert_eq!(read_only.risk, RiskLevel::Safe);
    let mutating = evaluate_action_with_context(
        &Action::AxpInvoke {
            app_id: "calendar".into(),
            capability: "events".into(),
            operation: "create_event".into(),
            params: json!({}),
        },
        &guide_ctx,
    );
    assert_eq!(mutating.risk, RiskLevel::Blocked);
    assert_eq!(
        mutating.block_kind,
        Some(SafetyBlockKind::GuideMutationForbidden)
    );

    // Unregistered app fails clearly for fallback to computer use.
    let executor = ActionExecutor::new(Arc::new(DesktopBackend::Demo), DesktopControlLease::new())
        .with_axp_native(Arc::new(registry));
    let mut copy_win = None;
    let mut cursor = None;
    let mut editable = None;
    let approve_all = AtomicBool::new(false);
    let takeover = AtomicBool::new(false);
    let cancel = CancelSignal::new();
    let res = executor
        .execute(
            ActionProposal {
                id: "axp-missing".into(),
                task_id: 2,
                action: Action::AxpInvoke {
                    app_id: "unknown-app".into(),
                    capability: "events".into(),
                    operation: "list_events".into(),
                    params: json!({}),
                },
                target: None,
                preconditions: Preconditions::default(),
                expected_effect: None,
                origin: ProposalOrigin::Planner,
            },
            Duration::from_millis(200),
            basic_policy_input(
                ExecutionMode::Confirm,
                &trust,
                &mut copy_win,
                &mut cursor,
                &mut editable,
                &approve_all,
                &takeover,
                &cancel,
            ),
        )
        .await
        .expect("executor returns ExecutionResult");
    assert!(
        matches!(res.outcome, ActionOutcome::Failed { .. }),
        "expected Failed for unregistered app, got {:?}",
        res.outcome
    );
    assert_eq!(invoke_calls.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn fast_path_invariants_hub_idle_ocr_cache_and_zero_copy_mask() {
    // 1. WarmScreenHub starts in Idle and performs no runaway polling.
    let hub = WarmScreenHub::start(Arc::new(DesktopBackend::Demo));
    hub.set_cadence(HubCadence::Idle);
    tokio::time::sleep(Duration::from_millis(20)).await;
    assert_eq!(hub.latest().frame_seq, 0);

    // 2. OcrResultCache exact hit + partial dirty-rect reuse.
    let mut cache = OcrResultCache::with_default_capacity();
    let cand = ActionCandidate {
        id: "c1".into(),
        label: Some("Submit".into()),
        role: Some("button".into()),
        bbox: Some(BoundingBox {
            x: 10.0,
            y: 10.0,
            width: 40.0,
            height: 20.0,
        }),
        action: CandidateAction::Click { x: 30.0, y: 20.0 },
        source: CandidateSource::Visual,
        prior_confidence: 0.9,
    };
    cache.store(123, Some("w1".into()), (100, 100), vec![cand]);
    assert!(matches!(
        cache.lookup(123, Some("w1"), (100, 100), &[]),
        OcrCacheLookup::ExactHit(items) if items.len() == 1
    ));
    let dirty = [DirtyRect {
        x: 70,
        y: 70,
        width: 20,
        height: 20,
    }];
    assert!(matches!(
        cache.lookup(456, Some("w1"), (100, 100), &dirty),
        OcrCacheLookup::PartialReuse { retained_candidates, .. } if retained_candidates.len() == 1
    ));

    // 3. MaskedFrameOverlay preserves Arc pointer when no secure rects exist.
    let raw = Arc::new(RawFrame {
        width: 4,
        height: 4,
        format: PixelFormat::Rgba8,
        bytes: vec![0u8; 64],
        display: None,
    });
    let empty_overlay = MaskedFrameOverlay::from_rects(4, 4, &[], 0);
    let unchanged = empty_overlay.mask_arc(&raw);
    assert!(Arc::ptr_eq(&raw, &unchanged));

    // Non-empty overlay allocates a distinct masked Arc without mutating the original.
    let rect_overlay = MaskedFrameOverlay::from_rects(
        4,
        4,
        &[Rect {
            x: 0,
            y: 0,
            width: 2,
            height: 2,
        }],
        0,
    );
    let masked = rect_overlay.mask_arc(&raw);
    assert!(!Arc::ptr_eq(&raw, &masked));

    // 4. Instant command dry-run path finishes promptly.
    let t0 = Instant::now();
    let runner = GlideRunner::new(
        DesktopBackend::Demo,
        ProviderSpec::demo(),
        ExecutionMode::DryRun,
    );
    let out = runner.run("label fast").await.expect("instant command");
    assert_eq!(out.turns, 1);
    assert!(t0.elapsed() < Duration::from_secs(2));
}
