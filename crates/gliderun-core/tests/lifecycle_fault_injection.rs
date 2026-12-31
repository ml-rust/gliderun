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
use gliderun_core::runner::{
    CancelSignal, ConfirmDecision, ConfirmHandler, ConfirmRequest, GlideRunner, RunConfig,
};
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
    ExecutionMechanism, ExecutionMode, ExecutionScope, GlideError, GlideResult,
    ObservationIdentity, OcrCacheLookup, OcrResultCache, PlanContext, Planner, PlannerRegistry,
    Preconditions, ProposalOrigin, ProviderSpec, ProviderStatus, ResourceRequirement,
    RoutingProfile, SubmissionPolicy, TrustPolicy, VoiceRegistry, select_best_mechanism,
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
            observation: None,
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
            submission_policy: SubmissionPolicy::ReplaceForeground,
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
                ExecutionMode::Live,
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
            submission_policy: SubmissionPolicy::ReplaceForeground,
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
        &SafetyContext {
            axp_effect_class: Some(gliderun_types::EffectClass::ReadOnly),
            ..guide_ctx.clone()
        },
    );
    assert_eq!(read_only.risk, RiskLevel::Safe);
    let mutating = evaluate_action_with_context(
        &Action::AxpInvoke {
            app_id: "calendar".into(),
            capability: "events".into(),
            operation: "create_event".into(),
            params: json!({}),
        },
        &SafetyContext {
            axp_effect_class: Some(gliderun_types::EffectClass::Mutating),
            ..guide_ctx
        },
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
    let unverified_res = executor
        .execute(
            ActionProposal {
                id: "axp-missing-confirm".into(),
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
        matches!(
            unverified_res.outcome,
            ActionOutcome::Rejected {
                risk: RiskLevel::Confirm,
                ..
            }
        ),
        "unverified AXP op must require Confirm under P0-2, got {:?}",
        unverified_res.outcome
    );

    let res = executor
        .execute(
            ActionProposal {
                id: "axp-missing".into(),
                task_id: 3,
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
                ExecutionMode::Live,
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

// --- Stage 3A runtime-level acceptance tests (T1..T12) ---

struct ScriptedPlanner {
    turns: Arc<std::sync::Mutex<std::collections::VecDeque<Vec<Action>>>>,
    calls: Arc<AtomicUsize>,
    saw_axp_caps: Arc<AtomicBool>,
}

impl ScriptedPlanner {
    fn new(plans: Vec<Vec<Action>>) -> Self {
        Self {
            turns: Arc::new(std::sync::Mutex::new(plans.into())),
            calls: Arc::new(AtomicUsize::new(0)),
            saw_axp_caps: Arc::new(AtomicBool::new(false)),
        }
    }
}

impl Planner for ScriptedPlanner {
    fn id(&self) -> &str {
        "demo"
    }

    fn default_model(&self) -> &str {
        "scripted"
    }

    fn status(&self) -> ProviderStatus {
        ProviderStatus {
            id: "demo".into(),
            aliases: Vec::new(),
            default_model: "scripted".into(),
            kind: "demo".into(),
            available: true,
            source: "test".into(),
            detail_hint: Some("scripted planner".into()),
        }
    }

    fn plan<'a>(
        &'a self,
        _model: &'a str,
        ctx: &'a PlanContext,
    ) -> BoxFuture<'a, GlideResult<Vec<Action>>> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        if !ctx.axp_capabilities.is_empty() {
            self.saw_axp_caps.store(true, Ordering::SeqCst);
        }
        let next = self
            .turns
            .lock()
            .expect("turns lock")
            .pop_front()
            .unwrap_or_else(|| {
                vec![Action::Done {
                    summary: "scripted done".into(),
                }]
            });
        Box::pin(async move { Ok(next) })
    }

    fn plan_stream<'a>(
        &'a self,
        _model: &'a str,
        ctx: &'a PlanContext,
        action_tx: tokio::sync::mpsc::Sender<Action>,
    ) -> BoxFuture<'a, GlideResult<Vec<Action>>> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        if !ctx.axp_capabilities.is_empty() {
            self.saw_axp_caps.store(true, Ordering::SeqCst);
        }
        let next = self
            .turns
            .lock()
            .expect("turns lock")
            .pop_front()
            .unwrap_or_else(|| {
                vec![Action::Done {
                    summary: "scripted done".into(),
                }]
            });
        Box::pin(async move {
            for act in &next {
                if action_tx.send(act.clone()).await.is_err() {
                    break;
                }
            }
            Ok(next)
        })
    }
}

fn registry_with_planner(planner: Arc<dyn Planner>) -> Arc<PlannerRegistry> {
    let mut reg = PlannerRegistry::new();
    reg.register(planner);
    Arc::new(reg)
}

struct BarrierAxpClient {
    app_id: String,
    barrier: Arc<tokio::sync::Barrier>,
    calls: Arc<AtomicUsize>,
}

impl AxpNativeClient for BarrierAxpClient {
    fn app_id(&self) -> &str {
        &self.app_id
    }

    fn discover_capabilities(&self) -> BoxFuture<'_, GlideResult<Vec<AxpCapabilityDescriptor>>> {
        let app_id = self.app_id.clone();
        Box::pin(async move {
            Ok(vec![
                AxpCapabilityDescriptor {
                    app_id: app_id.clone(),
                    capability: "items".into(),
                    operation: "list_items".into(),
                    description: "List items".into(),
                    read_only: true,
                    destructive: false,
                    idempotent: true,
                    input_schema: None,
                },
                AxpCapabilityDescriptor {
                    app_id: app_id.clone(),
                    capability: "items".into(),
                    operation: "get_sync_a".into(),
                    description: "Read sync A".into(),
                    read_only: true,
                    destructive: false,
                    idempotent: true,
                    input_schema: None,
                },
                AxpCapabilityDescriptor {
                    app_id,
                    capability: "items".into(),
                    operation: "get_sync_b".into(),
                    description: "Read sync B".into(),
                    read_only: true,
                    destructive: false,
                    idempotent: true,
                    input_schema: None,
                },
            ])
        })
    }

    fn invoke(
        &self,
        _capability: &str,
        _operation: &str,
        _params: serde_json::Value,
    ) -> BoxFuture<'_, GlideResult<AxpInvokeResult>> {
        let barrier = Arc::clone(&self.barrier);
        let calls = Arc::clone(&self.calls);
        Box::pin(async move {
            calls.fetch_add(1, Ordering::SeqCst);
            barrier.wait().await;
            Ok(AxpInvokeResult {
                ok: true,
                output: json!({"ok": true}),
                state_changed: false,
                error: None,
            })
        })
    }
}

struct DenyConfirmHandler {
    calls: Arc<AtomicUsize>,
}

impl ConfirmHandler for DenyConfirmHandler {
    fn confirm<'a>(
        &'a self,
        _req: &'a ConfirmRequest,
    ) -> BoxFuture<'a, GlideResult<ConfirmDecision>> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Box::pin(async move { Ok(ConfirmDecision::Deny) })
    }
}

struct ApproveConfirmHandler {
    calls: Arc<AtomicUsize>,
}

impl ConfirmHandler for ApproveConfirmHandler {
    fn confirm<'a>(
        &'a self,
        _req: &'a ConfirmRequest,
    ) -> BoxFuture<'a, GlideResult<ConfirmDecision>> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Box::pin(async move { Ok(ConfirmDecision::Approve) })
    }
}

struct AutoApproveConfirm;

impl ConfirmHandler for AutoApproveConfirm {
    fn confirm<'a>(
        &'a self,
        _req: &'a ConfirmRequest,
    ) -> BoxFuture<'a, GlideResult<ConfirmDecision>> {
        Box::pin(async move { Ok(ConfirmDecision::Approve) })
    }
}

#[tokio::test]
async fn t1_axp_mutation_unknown_effect_executes_exactly_once_in_runner() {
    let invoke_calls = Arc::new(AtomicUsize::new(0));
    let client = Arc::new(MockAxpClient {
        app_id: "notes".into(),
        caps: vec![AxpCapabilityDescriptor {
            app_id: "notes".into(),
            capability: "docs".into(),
            operation: "update_doc".into(),
            description: "Update document".into(),
            read_only: false,
            destructive: false,
            idempotent: false,
            input_schema: None,
        }],
        next_result: AxpInvokeResult {
            ok: false,
            output: json!({}),
            state_changed: true,
            error: Some("connection reset after commit".into()),
        },
        invoke_calls: Arc::clone(&invoke_calls),
    });
    let axp_reg = AxpNativeRegistry::new();
    axp_reg.register(client);
    // Warm capability cache since planning snapshots are non-blocking.
    let _ = axp_reg.refresh_app("notes").await.expect("warm notes");

    let planner = Arc::new(ScriptedPlanner::new(vec![
        vec![Action::AxpInvoke {
            app_id: "notes".into(),
            capability: "docs".into(),
            operation: "update_doc".into(),
            params: json!({"id": "42"}),
        }],
        vec![Action::AxpInvoke {
            app_id: "notes".into(),
            capability: "docs".into(),
            operation: "update_doc".into(),
            params: json!({"id": "42"}),
        }],
    ]));

    let runner = GlideRunner::from_shared_backend(
        Arc::new(DesktopBackend::Demo),
        registry_with_planner(planner.clone()),
        Arc::new(VoiceRegistry::new()),
        ProviderSpec::demo(),
        ExecutionMode::Confirm,
    )
    .with_axp_native(Arc::new(axp_reg))
    .with_confirm_handler(Arc::new(AutoApproveConfirm));

    let out = runner
        .run("update doc 42 via notes")
        .await
        .expect("runner stops cleanly for reconciliation");
    assert_eq!(invoke_calls.load(Ordering::SeqCst), 1);
    assert_eq!(planner.calls.load(Ordering::SeqCst), 1);
    assert!(planner.saw_axp_caps.load(Ordering::SeqCst));
    assert!(
        out.done_summary
            .as_deref()
            .is_some_and(|s| s.to_lowercase().contains("reconcil")),
        "expected reconciliation summary, got {:?}",
        out.done_summary
    );
}

#[tokio::test]
async fn t2_batch_unknown_effect_stops_remaining_actions() {
    let invoke_calls = Arc::new(AtomicUsize::new(0));
    let client = Arc::new(MockAxpClient {
        app_id: "notes".into(),
        caps: vec![AxpCapabilityDescriptor {
            app_id: "notes".into(),
            capability: "docs".into(),
            operation: "get_doc".into(),
            description: "Read doc".into(),
            read_only: true,
            destructive: false,
            idempotent: true,
            input_schema: None,
        }],
        next_result: AxpInvokeResult {
            ok: false,
            output: json!({}),
            state_changed: true,
            error: Some("ambiguous failure".into()),
        },
        invoke_calls: Arc::clone(&invoke_calls),
    });
    let axp_reg = AxpNativeRegistry::new();
    axp_reg.register(client);
    // Warm capability cache since planning snapshots are non-blocking.
    let _ = axp_reg.refresh_app("notes").await.expect("warm notes");

    let runner = GlideRunner::new(
        DesktopBackend::Demo,
        ProviderSpec::demo(),
        ExecutionMode::Confirm,
    )
    .with_axp_native(Arc::new(axp_reg));

    let out = runner
        .run_actions(
            vec![
                Action::AxpInvoke {
                    app_id: "notes".into(),
                    capability: "docs".into(),
                    operation: "get_doc".into(),
                    params: json!({}),
                },
                Action::Label {
                    text: "should-not-run-2".into(),
                },
                Action::Label {
                    text: "should-not-run-3".into(),
                },
            ],
            None,
            |_| {},
        )
        .await
        .expect("run_actions stops cleanly");
    assert_eq!(invoke_calls.load(Ordering::SeqCst), 1);
    assert_eq!(out.steps.len(), 1);
    assert!(!out.steps[0].executed);
    assert!(
        out.done_summary
            .as_deref()
            .is_some_and(|s| s.contains('0') || s.to_lowercase().contains("stopped")),
        "unexpected done_summary: {:?}",
        out.done_summary
    );
}

// Note: T3 (window drift during inference), T4 (post-confirm modal re-eval), and
// T7 (speculation commit-time focus/modal/missing-evidence suppression) require
// `DesktopBackend::Mock` (`#[cfg(test)]`) because `DesktopBackend::Demo` skips OS
// `active_window`/`read_a11y` commit-time checks. They are covered in unit tests:
// - `runner::tests::window_change_during_inference_invalidates_action_on_mock_backend`
// - `execution::tests::modal_appearing_during_confirm_reevaluates_and_blocks_on_mock_backend`
// - `execution::tests::speculation_commit_checks_focus_drift_fresh_modal_and_missing_evidence_on_mock_backend`

#[tokio::test]
async fn t4_modal_detected_rejects_require_no_modal_action_even_after_confirm() {
    let executor = ActionExecutor::new(Arc::new(DesktopBackend::Demo), DesktopControlLease::new());
    let trust = TrustPolicy::default();
    let confirm_calls = Arc::new(AtomicUsize::new(0));
    let confirm = ApproveConfirmHandler {
        calls: Arc::clone(&confirm_calls),
    };
    let mut copy_win = None;
    let mut cursor = None;
    let mut editable = None;
    let approve_all = AtomicBool::new(false);
    let takeover = AtomicBool::new(false);
    let cancel = CancelSignal::new();

    let mut input = basic_policy_input(
        ExecutionMode::Confirm,
        &trust,
        &mut copy_win,
        &mut cursor,
        &mut editable,
        &approve_all,
        &takeover,
        &cancel,
    );
    input.modal_detected = true;
    input.confirm_handler = Some(&confirm);

    let res = executor
        .execute(
            ActionProposal {
                id: "modal-guard".into(),
                task_id: 1,
                action: Action::Click {
                    x: 50,
                    y: 50,
                    button: "left".into(),
                    double: false,
                    surface: None,
                },
                target: None,
                preconditions: Preconditions {
                    expected_frame_seq: None,
                    expected_window_id: None,
                    pinned_window_id: None,
                    execution_scope: ExecutionScope::FullDesktop,
                    require_no_modal: true,
                    observation: None,
                },
                expected_effect: None,
                origin: ProposalOrigin::Planner,
            },
            Duration::from_millis(200),
            input,
        )
        .await
        .expect("execute returns outcome");
    assert!(
        matches!(res.outcome, ActionOutcome::PreconditionChanged { .. }),
        "expected PreconditionChanged when modal present, got {:?}",
        res.outcome
    );
    assert_eq!(confirm_calls.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn t5_streaming_queue_100_rapid_actions_no_silent_loss() {
    let mut actions: Vec<Action> = (0..100)
        .map(|i| Action::Label {
            text: format!("step-{i:03}"),
        })
        .collect();
    actions.push(Action::Done {
        summary: "all 100 complete".into(),
    });
    let planner = Arc::new(ScriptedPlanner::new(vec![actions]));
    let runner = GlideRunner::from_shared_backend(
        Arc::new(DesktopBackend::Demo),
        registry_with_planner(planner),
        Arc::new(VoiceRegistry::new()),
        ProviderSpec::demo(),
        ExecutionMode::Confirm,
    );

    let out = runner
        .run("emit 100 ordered labels")
        .await
        .expect("streaming run succeeds");
    let labels: Vec<&str> = out
        .steps
        .iter()
        .filter_map(|s| match &s.action {
            Action::Label { text } => Some(text.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(labels.len(), 100, "expected all 100 streamed labels");
    for (i, label) in labels.iter().enumerate() {
        assert_eq!(*label, format!("step-{i:03}"));
    }
}

#[tokio::test]
async fn t6_cancellation_during_lease_acquisition_zero_dispatches() {
    let lease = DesktopControlLease::new();
    let _held = lease.try_acquire_owned().expect("hold desktop lease");
    let executor = ActionExecutor::new(Arc::new(DesktopBackend::Demo), lease);
    let cancel = CancelSignal::new();
    let cancel_trigger = cancel.clone();

    let handle = tokio::spawn(async move {
        let trust = TrustPolicy::default();
        let mut copy_win = None;
        let mut cursor = None;
        let mut editable = None;
        let approve_all = AtomicBool::new(false);
        let takeover = AtomicBool::new(false);
        executor
            .execute(
                ActionProposal {
                    id: "cancel-wait".into(),
                    task_id: 1,
                    action: Action::Click {
                        x: 10,
                        y: 10,
                        button: "left".into(),
                        double: false,
                        surface: None,
                    },
                    target: None,
                    preconditions: Preconditions::default(),
                    expected_effect: None,
                    origin: ProposalOrigin::Planner,
                },
                Duration::from_secs(5),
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
            .expect("executor result")
    });

    tokio::time::sleep(Duration::from_millis(40)).await;
    cancel_trigger.cancel();
    let res = tokio::time::timeout(Duration::from_secs(1), handle)
        .await
        .expect("cancel must unblock promptly")
        .expect("join");
    assert!(
        matches!(res.outcome, ActionOutcome::Cancelled { .. }),
        "expected Cancelled while waiting for lease, got {:?}",
        res.outcome
    );
    assert!(!res.step_report.executed);
}

#[tokio::test]
async fn t8_two_independent_axp_apps_execute_concurrently_while_desktop_leased() {
    let lease = DesktopControlLease::new();
    let _desktop_held = lease.try_acquire_owned().expect("hold desktop lease");
    let barrier = Arc::new(tokio::sync::Barrier::new(2));
    let calls_a = Arc::new(AtomicUsize::new(0));
    let calls_b = Arc::new(AtomicUsize::new(0));
    let axp_reg = AxpNativeRegistry::new();
    axp_reg.register(Arc::new(BarrierAxpClient {
        app_id: "app-a".into(),
        barrier: Arc::clone(&barrier),
        calls: Arc::clone(&calls_a),
    }));
    axp_reg.register(Arc::new(BarrierAxpClient {
        app_id: "app-b".into(),
        barrier: Arc::clone(&barrier),
        calls: Arc::clone(&calls_b),
    }));
    let _ = axp_reg.refresh_app("app-a").await.expect("warm app-a");
    let _ = axp_reg.refresh_app("app-b").await.expect("warm app-b");
    let executor = ActionExecutor::new(Arc::new(DesktopBackend::Demo), lease)
        .with_axp_native(Arc::new(axp_reg));

    let run_app = |app_id: &'static str, ex: ActionExecutor| async move {
        let trust = TrustPolicy::default();
        let mut copy_win = None;
        let mut cursor = None;
        let mut editable = None;
        let approve_all = AtomicBool::new(false);
        let takeover = AtomicBool::new(false);
        let cancel = CancelSignal::new();
        ex.execute(
            ActionProposal {
                id: format!("axp-{app_id}"),
                task_id: 1,
                action: Action::AxpInvoke {
                    app_id: app_id.into(),
                    capability: "items".into(),
                    operation: "list_items".into(),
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
        .expect("axp invoke completes")
    };

    let (res_a, res_b) = tokio::time::timeout(Duration::from_secs(2), async {
        tokio::join!(
            run_app("app-a", executor.clone()),
            run_app("app-b", executor)
        )
    })
    .await
    .expect("both independent AXP apps must cross barrier while desktop lease is held");
    assert!(res_a.outcome.is_succeeded());
    assert!(res_b.outcome.is_succeeded());
    assert_eq!(calls_a.load(Ordering::SeqCst), 1);
    assert_eq!(calls_b.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn t9_unavailable_axp_operation_falls_back_safely_in_runner() {
    let planner = Arc::new(ScriptedPlanner::new(vec![
        vec![Action::AxpInvoke {
            app_id: "unregistered-app".into(),
            capability: "docs".into(),
            operation: "get_doc".into(),
            params: json!({}),
        }],
        vec![
            Action::Label {
                text: "fallback-ok".into(),
            },
            Action::Done {
                summary: "fallback done".into(),
            },
        ],
    ]));
    let runner = GlideRunner::from_shared_backend(
        Arc::new(DesktopBackend::Demo),
        registry_with_planner(planner.clone()),
        Arc::new(VoiceRegistry::new()),
        ProviderSpec::demo(),
        ExecutionMode::Confirm,
    )
    .with_axp_native(Arc::new(AxpNativeRegistry::new()))
    .with_confirm_handler(Arc::new(AutoApproveConfirm));

    let out = runner
        .run("fetch doc with fallback")
        .await
        .expect("runner falls back cleanly");
    assert_eq!(planner.calls.load(Ordering::SeqCst), 2);
    assert!(
        out.steps
            .iter()
            .any(|s| s.executed
                && matches!(&s.action, Action::Label { text } if text == "fallback-ok")),
        "expected fallback Label to execute, got {:?}",
        out.steps
    );
}

#[tokio::test]
async fn t10_uncertain_axp_mutation_never_triggers_visual_fallback() {
    let invoke_calls = Arc::new(AtomicUsize::new(0));
    let client = Arc::new(MockAxpClient {
        app_id: "billing".into(),
        caps: vec![AxpCapabilityDescriptor {
            app_id: "billing".into(),
            capability: "invoices".into(),
            operation: "send_invoice".into(),
            description: "Send invoice".into(),
            read_only: false,
            destructive: false,
            idempotent: false,
            input_schema: None,
        }],
        next_result: AxpInvokeResult {
            ok: false,
            output: json!({}),
            state_changed: true,
            error: Some("timeout after POST".into()),
        },
        invoke_calls: Arc::clone(&invoke_calls),
    });
    let axp_reg = AxpNativeRegistry::new();
    axp_reg.register(client);
    // Warm capability cache since planning snapshots are non-blocking.
    let _ = axp_reg.refresh_app("billing").await.expect("warm billing");

    let planner = Arc::new(ScriptedPlanner::new(vec![
        vec![Action::AxpInvoke {
            app_id: "billing".into(),
            capability: "invoices".into(),
            operation: "send_invoice".into(),
            params: json!({"id": "inv-1"}),
        }],
        vec![Action::Click {
            x: 320,
            y: 240,
            button: "left".into(),
            double: false,
            surface: None,
        }],
    ]));

    let runner = GlideRunner::from_shared_backend(
        Arc::new(DesktopBackend::Demo),
        registry_with_planner(planner.clone()),
        Arc::new(VoiceRegistry::new()),
        ProviderSpec::demo(),
        ExecutionMode::Confirm,
    )
    .with_axp_native(Arc::new(axp_reg))
    .with_confirm_handler(Arc::new(AutoApproveConfirm));

    let out = runner
        .run("send invoice inv-1")
        .await
        .expect("runner stops cleanly");
    assert_eq!(invoke_calls.load(Ordering::SeqCst), 1);
    assert_eq!(planner.calls.load(Ordering::SeqCst), 1);
    assert!(
        out.steps
            .iter()
            .all(|s| !matches!(&s.action, Action::Click { .. })),
        "visual fallback Click must never execute after uncertain AXP mutation"
    );
}

#[tokio::test]
async fn t11_rejected_batch_action_stops_batch_and_reports_accurate_summary() {
    let deny_calls = Arc::new(AtomicUsize::new(0));
    let runner = GlideRunner::new(
        DesktopBackend::Demo,
        ProviderSpec::demo(),
        ExecutionMode::Confirm,
    )
    .with_confirm_handler(Arc::new(DenyConfirmHandler {
        calls: Arc::clone(&deny_calls),
    }));

    let out = runner
        .run_actions(
            vec![
                Action::Label {
                    text: "safe-1".into(),
                },
                Action::AxpInvoke {
                    app_id: "notes".into(),
                    capability: "docs".into(),
                    operation: "update_doc".into(),
                    params: json!({"id": "1"}),
                },
                Action::Label {
                    text: "should-not-run-3".into(),
                },
            ],
            None,
            |_| {},
        )
        .await
        .expect("batch stops after denied action");
    assert_eq!(deny_calls.load(Ordering::SeqCst), 1);
    assert_eq!(out.steps.len(), 2);
    assert_eq!(out.steps.iter().filter(|s| s.executed).count(), 1);
    assert!(
        out.done_summary
            .as_deref()
            .is_some_and(|s| s.contains("1 executed") || s.contains("1 action")),
        "expected accurate summary counting 1 executed action, got {:?}",
        out.done_summary
    );
}

#[tokio::test]
async fn t12_cli_desktop_headless_share_equivalent_policy_and_config() {
    let runtime_cfg = gliderun_types::RuntimeConfig::default();
    let trust = TrustPolicy::default();
    let cfg_cli = RunConfig::from_runtime(
        &runtime_cfg,
        ExecutionScope::FullDesktop,
        None,
        trust.clone(),
        InputSource::Typed,
    );
    let cfg_desktop = RunConfig::from_runtime(
        &runtime_cfg,
        ExecutionScope::FullDesktop,
        None,
        trust.clone(),
        InputSource::Typed,
    );
    assert_eq!(cfg_cli.routing_profile, cfg_desktop.routing_profile);
    assert_eq!(cfg_cli.max_turns, cfg_desktop.max_turns);
    assert_eq!(cfg_cli.action_speed, cfg_desktop.action_speed);

    let confirm_action = Action::AxpInvoke {
        app_id: "notes".into(),
        capability: "docs".into(),
        operation: "update_doc".into(),
        params: json!({"id": "99"}),
    };
    let sup = demo_supervisor();

    let batch_out = sup
        .submit_computer_use_actions(ActionBatchSpec {
            actions: vec![confirm_action.clone()],
            mode: ExecutionMode::Live,
            backend: BackendKind::Demo,
            submission_policy: SubmissionPolicy::ReplaceForeground,
            config: cfg_cli.clone(),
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
        .expect("submit batch")
        .wait()
        .await;

    let live_res = sup
        .execute_live_action(LiveActionSpec {
            action: confirm_action,
            mode: ExecutionMode::Live,
            trust_policy: trust,
            prompt_context: "update doc 99".into(),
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
            action_speed: cfg_desktop.action_speed,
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
        })
        .await
        .expect("execute live action");

    assert!(
        matches!(
            live_res.outcome,
            ActionOutcome::Rejected {
                risk: RiskLevel::Confirm,
                ..
            }
        ),
        "live path must reject Confirm without handler"
    );
    assert!(
        batch_out.is_err()
            || batch_out
                .as_ref()
                .is_ok_and(|o| o.steps.iter().all(|s| !s.executed)),
        "batch path must not execute Confirm without approval"
    );
}

// --- Stage 3 counterfactual tests (T13..T16) ---

#[tokio::test]
async fn t13_unknown_read_prefixed_axp_op_acquires_exclusive_resource() {
    let reg = AxpNativeRegistry::new().with_discovery_config(
        4,
        Duration::from_millis(500),
        Duration::from_millis(20),
    );
    let client = Arc::new(MockAxpClient {
        app_id: "billing".into(),
        caps: vec![AxpCapabilityDescriptor {
            app_id: "billing".into(),
            capability: "invoices".into(),
            operation: "get_invoice".into(),
            description: "Read-only invoice lookup".into(),
            read_only: true,
            destructive: false,
            idempotent: true,
            input_schema: None,
        }],
        next_result: AxpInvokeResult {
            ok: true,
            output: json!({"id": "1"}),
            state_changed: false,
            error: None,
        },
        invoke_calls: Arc::new(AtomicUsize::new(0)),
    });
    reg.register(client);

    // Unknown read-prefixed operations without verified descriptor MUST be AppExclusive.
    assert_eq!(
        reg.resource_requirement_for_axp("billing", "invoices", "get_next_invoice_number"),
        ResourceRequirement::AppExclusive("billing".into())
    );
    assert_eq!(
        reg.resource_requirement_for_axp("billing", "auth", "get_or_create_session"),
        ResourceRequirement::AppExclusive("billing".into())
    );

    // Fresh verified read_only && !destructive descriptor gets AppShared.
    let _ = reg.refresh_app("billing").await.expect("refresh billing");
    assert_eq!(
        reg.resource_requirement_for_axp("billing", "invoices", "get_invoice"),
        ResourceRequirement::AppShared("billing".into())
    );

    // After TTL expires, even a previously read-only descriptor reverts to AppExclusive.
    tokio::time::sleep(Duration::from_millis(35)).await;
    assert_eq!(
        reg.resource_requirement_for_axp("billing", "invoices", "get_invoice"),
        ResourceRequirement::AppExclusive("billing".into())
    );
}

struct SlowDiscoveryAxpClient {
    app_id: String,
    delay: Duration,
    op_name: String,
    fail: bool,
}

impl AxpNativeClient for SlowDiscoveryAxpClient {
    fn app_id(&self) -> &str {
        &self.app_id
    }

    fn discover_capabilities(&self) -> BoxFuture<'_, GlideResult<Vec<AxpCapabilityDescriptor>>> {
        let delay = self.delay;
        let app_id = self.app_id.clone();
        let op_name = self.op_name.clone();
        let fail = self.fail;
        Box::pin(async move {
            tokio::time::sleep(delay).await;
            if fail {
                return Err(GlideError::Provider("endpoint unavailable".into()));
            }
            Ok(vec![AxpCapabilityDescriptor {
                app_id,
                capability: "items".into(),
                operation: op_name,
                description: "test op".into(),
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

#[tokio::test]
async fn t14_app_restart_during_discovery_discards_old_capabilities_and_invalidates_stale_generation()
 {
    let reg = Arc::new(AxpNativeRegistry::new());
    let gen_a = reg.register(Arc::new(SlowDiscoveryAxpClient {
        app_id: "notes".into(),
        delay: Duration::from_millis(80),
        op_name: "old_op_v1".into(),
        fail: false,
    }));

    // Start discovery for instance A.
    let reg_a = Arc::clone(&reg);
    let discover_a = tokio::spawn(async move { reg_a.refresh_app("notes").await });
    tokio::time::sleep(Duration::from_millis(15)).await;

    // App restarts under same app_id with instance B.
    let gen_b = reg.register(Arc::new(SlowDiscoveryAxpClient {
        app_id: "notes".into(),
        delay: Duration::from_millis(5),
        op_name: "new_op_v2".into(),
        fail: false,
    }));
    assert_ne!(gen_a, gen_b);
    let caps_b = reg.refresh_app("notes").await.expect("refresh B");
    assert_eq!(caps_b[0].operation, "new_op_v2");

    // Let stale discovery A finish; cache must retain B's capabilities.
    let _ = discover_a.await.expect("join A");
    let cached = reg
        .cached_capabilities_for_app("notes")
        .expect("cached B caps");
    assert_eq!(cached.len(), 1);
    assert_eq!(cached[0].operation, "new_op_v2");

    // An Action::AxpInvoke carrying instance A's app_generation must fail with PreconditionChanged.
    let executor = ActionExecutor::new(Arc::new(DesktopBackend::Demo), DesktopControlLease::new())
        .with_axp_native(reg);
    let trust = TrustPolicy::default();
    let mut copy_win = None;
    let mut cursor = None;
    let mut editable = None;
    let approve_all = AtomicBool::new(false);
    let takeover = AtomicBool::new(false);
    let cancel = CancelSignal::new();
    let res = executor
        .execute(
            ActionProposal {
                id: "stale-gen".into(),
                task_id: 1,
                action: Action::AxpInvoke {
                    app_id: "notes".into(),
                    capability: "items".into(),
                    operation: "new_op_v2".into(),
                    params: json!({}),
                },
                target: None,
                preconditions: Preconditions {
                    expected_frame_seq: None,
                    expected_window_id: None,
                    pinned_window_id: None,
                    execution_scope: ExecutionScope::FullDesktop,
                    require_no_modal: false,
                    observation: Some(ObservationIdentity {
                        app_generation: Some(gen_a),
                        ..ObservationIdentity::default()
                    }),
                },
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
        .expect("executor result");
    assert!(
        matches!(res.outcome, ActionOutcome::PreconditionChanged { .. }),
        "expected PreconditionChanged for stale app_generation, got {:?}",
        res.outcome
    );
}

#[tokio::test]
async fn t15_twenty_unavailable_axp_endpoints_keep_warm_planning_responsive() {
    let reg = Arc::new(AxpNativeRegistry::new().with_discovery_config(
        4,
        Duration::from_millis(500),
        Duration::from_secs(30),
    ));
    reg.register(Arc::new(SlowDiscoveryAxpClient {
        app_id: "warm".into(),
        delay: Duration::from_millis(2),
        op_name: "warm_op".into(),
        fail: false,
    }));
    let _ = reg.refresh_app("warm").await.expect("warm cache");

    for i in 0..20 {
        reg.register(Arc::new(SlowDiscoveryAxpClient {
            app_id: format!("dead-{i}"),
            delay: Duration::from_millis(400),
            op_name: "never".into(),
            fail: true,
        }));
    }

    let t0 = Instant::now();
    let snap = reg.snapshot_capabilities_for_planning();
    let elapsed = t0.elapsed();
    assert!(
        elapsed < Duration::from_millis(50),
        "planning snapshot blocked for {elapsed:?} with 20 dead endpoints"
    );
    assert!(
        snap.iter()
            .any(|c| c.app_id == "warm" && c.operation == "warm_op"),
        "expected warm capability in planning snapshot, got {snap:?}"
    );
}

#[tokio::test]
async fn t16_two_independent_supervisor_tasks_complete_concurrently_without_cancellation() {
    let barrier = Arc::new(tokio::sync::Barrier::new(2));
    let calls_a = Arc::new(AtomicUsize::new(0));
    let calls_b = Arc::new(AtomicUsize::new(0));
    let axp_reg = AxpNativeRegistry::new();
    axp_reg.register(Arc::new(BarrierAxpClient {
        app_id: "app-a".into(),
        barrier: Arc::clone(&barrier),
        calls: Arc::clone(&calls_a),
    }));
    axp_reg.register(Arc::new(BarrierAxpClient {
        app_id: "app-b".into(),
        barrier: Arc::clone(&barrier),
        calls: Arc::clone(&calls_b),
    }));
    let _ = axp_reg.refresh_app("app-a").await.expect("warm app-a");
    let _ = axp_reg.refresh_app("app-b").await.expect("warm app-b");
    let axp_reg = Arc::new(axp_reg);
    let session = Arc::new(std::sync::Mutex::new(ConversationSession::new_in_memory()));
    let sup = TaskSupervisor::new(session, Some(Arc::new(DesktopBackend::Demo)))
        .with_axp_native(Arc::clone(&axp_reg));

    let make_spec = |app_id: &'static str, op: &'static str| {
        let planner = Arc::new(ScriptedPlanner::new(vec![
            vec![Action::AxpInvoke {
                app_id: app_id.into(),
                capability: "items".into(),
                operation: op.into(),
                params: json!({}),
            }],
            vec![Action::Done {
                summary: format!("{app_id} done"),
            }],
        ]));
        gliderun_core::task_runtime::RunSpec {
            prompt: format!("run {app_id}"),
            source: InputSource::Typed,
            kind: TaskKind::ComputerUse,
            mode: ExecutionMode::Confirm,
            submission_policy: SubmissionPolicy::Concurrent,
            provider: ProviderSpec::demo(),
            backend_kind: BackendKind::Demo,
            scope: ExecutionScope::FullDesktop,
            config: RunConfig::default(),
            trust_policy: Some(TrustPolicy::default()),
            target_window: None,
            use_session: false,
            initial_run_state: None,
            semantic_judge: None,
            custom_planners: Some(registry_with_planner(planner)),
            voice: None,
            cached_ocr: None,
            trace_bus: None,
            screen_hub: None,
            scope_override: None,
            capture_guard: None,
        }
    };

    let h_a = sup
        .submit_computer_use(make_spec("app-a", "get_sync_a"))
        .expect("submit app-a");
    let h_b = sup
        .submit_computer_use(make_spec("app-b", "get_sync_b"))
        .expect("submit app-b");

    let (res_a, res_b) = tokio::time::timeout(Duration::from_secs(3), async {
        tokio::join!(h_a.wait(), h_b.wait())
    })
    .await
    .expect("two concurrent AXP supervisor tasks must both cross barrier");
    assert!(res_a.is_ok(), "app-a failed: {res_a:?}");
    assert!(res_b.is_ok(), "app-b failed: {res_b:?}");
    assert_eq!(calls_a.load(Ordering::SeqCst), 1);
    assert_eq!(calls_b.load(Ordering::SeqCst), 1);
}
