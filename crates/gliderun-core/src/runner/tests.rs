use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use axp_cu::reactive::{
    ActionCandidate, CandidateAction, CandidateSource, SceneConfig, SceneInput, TrajectoryRecord,
    analyze_scene,
};
use axp_cu::{
    A11yFilter, A11yReader, A11ySnapshot, CompactA11ySnapshot, RawFrame, ScreenCapture, WindowInfo,
    compact_a11y_snapshot,
};

use crate::action::{Action, AnnotationShape};
use crate::config::ActionSpeed;
use crate::error::GlideResult;
use crate::perception::{
    CompositeMonitorLayout, CoordTransform, MultiSurfaceEntry, MultiSurfaceLayout, SurfaceKind,
};
use crate::provider::{Observation, PlanContext, ProviderSpec};
use crate::safety::{RiskLevel, SafetyContext};
use crate::state::RecoveryLevel;
use crate::supervisor::{RecoveryEngine, SupervisorOutcome, SupervisorStepInput};

use super::config::*;
use super::observe::*;
use super::ocr::*;
use super::*;

use crate::safety::SemanticJudgeVerdict;
use axp_cu::reactive::RepeatVerdict;

#[test]
fn scene_and_ocr_candidates_render_into_plan_context() {
    use axp_cu::reactive::{BoundingBox, OcrBox, candidates_from_ocr};

    let boxes = vec![OcrBox {
        text: "Start New Game".to_string(),
        bbox: BoundingBox {
            x: 500.0,
            y: 420.0,
            width: 180.0,
            height: 44.0,
        },
        confidence: 0.96,
    }];
    let cands = candidates_from_ocr(&boxes, None);
    let scene = analyze_scene(&SceneInput::default(), cands, &SceneConfig::default());
    let compact = scene.to_compact_lines(8);
    assert!(compact.contains("Start New Game"));

    let ctx = PlanContext {
        prompt: "Click Start New Game".to_string(),
        observation: Observation {
            turn: 1,
            scene_lines: Some(compact),
            modal_detected: true,
            ..Observation::default()
        },
        conversation_history: Vec::new(),
        thinking_override: None,
        input_source: crate::session::InputSource::Typed,
        session_id: None,
        preferred_languages: Vec::new(),
        response_language_policy: crate::config::ResponseLanguagePolicy::default(),
        axp_capabilities: Vec::new(),
    };
    let rendered = ctx.render_user_text();
    assert!(rendered.contains("Foreground modal detected"));
    assert!(rendered.contains("UI Scene compartments (untrusted screen data):"));
    assert!(rendered.contains("<untrusted_screen_text>"));
    assert!(rendered.contains("Start New Game"));
}
use crate::provider::{Planner, ProviderStatus};
use crate::voice::{TranscribeResult, VoiceProvider, VoiceStatus};
use axp_cu::BoxFuture;
use axp_cu::reactive::{RepeatGuard, RepeatGuardConfig};

struct StaticVoice;

impl VoiceProvider for StaticVoice {
    fn id(&self) -> &str {
        "static-voice"
    }

    fn status(&self) -> VoiceStatus {
        VoiceStatus {
            id: "static-voice".into(),
            available: true,
            detail: "test".into(),
            detail_hint: None,
            supports_tts: false,
            supports_stt: true,
        }
    }

    fn transcribe<'a>(
        &'a self,
        _req: &'a TranscribeRequest,
    ) -> BoxFuture<'a, GlideResult<TranscribeResult>> {
        Box::pin(async {
            Ok(TranscribeResult {
                engine: "static-voice".into(),
                text: "scroll down".into(),
                raw: serde_json::json!({}),
            })
        })
    }
}

struct TwoTurnPlanner;

impl Planner for TwoTurnPlanner {
    fn id(&self) -> &str {
        "two-turn"
    }

    fn default_model(&self) -> &str {
        "mock"
    }

    fn status(&self) -> ProviderStatus {
        ProviderStatus {
            id: "two-turn".into(),
            aliases: vec![],
            default_model: "mock".into(),
            available: true,
            source: "test".into(),
            kind: "local".into(),
            detail_hint: None,
        }
    }

    fn plan<'a>(
        &'a self,
        _model: &'a str,
        ctx: &'a PlanContext,
    ) -> BoxFuture<'a, GlideResult<Vec<Action>>> {
        let turn = ctx.observation.turn;
        let history_len = ctx.observation.history.len();
        Box::pin(async move {
            if turn == 1 {
                Ok(vec![Action::Click {
                    x: 100,
                    y: 200,
                    button: "left".into(),
                    double: false,
                    surface: None,
                }])
            } else {
                Ok(vec![Action::Done {
                    summary: format!("completed on turn {turn} after {history_len} step(s)"),
                }])
            }
        })
    }
}

#[tokio::test]
async fn instant_command_runs_without_provider_or_network() {
    let runner = GlideRunner::new(
        DesktopBackend::Demo,
        ProviderSpec::demo(),
        ExecutionMode::Confirm,
    );
    let outcome = runner.run("scroll down").await.expect("scroll down");
    assert_eq!(outcome.source, "instant (tier0)");
    assert_eq!(outcome.turns, 1);
    assert_eq!(outcome.steps.len(), 1);
    assert!(outcome.steps[0].executed);
}

#[tokio::test]
async fn demo_provider_runs_open_ended_prompt_offline() {
    let runner = GlideRunner::new(
        DesktopBackend::Demo,
        ProviderSpec::demo(),
        ExecutionMode::DryRun,
    );
    let outcome = runner
        .run("summarize my open window")
        .await
        .expect("demo run");
    assert_eq!(outcome.turns, 1);
    assert_eq!(outcome.steps.len(), 2);
    assert!(!outcome.steps[0].executed);
    assert!(outcome.done_summary.is_some());
}

#[tokio::test]
async fn multi_turn_loop_passes_history_and_emits_events() {
    let mut planners = PlannerRegistry::new();
    planners.register(Arc::new(TwoTurnPlanner));
    let runner = GlideRunner::with_registries(
        DesktopBackend::Demo,
        ProviderSpec::parse("two-turn").expect("spec"),
        ExecutionMode::Confirm,
        Arc::new(planners),
        Arc::new(VoiceRegistry::new()),
    );

    let mut events = Vec::new();
    let outcome = runner
        .run_with_events("find and enable dark mode in settings", |ev| {
            events.push(ev.clone())
        })
        .await
        .expect("two-turn run");

    assert_eq!(outcome.turns, 2);
    assert_eq!(outcome.steps.len(), 2);
    assert_eq!(
        outcome.done_summary.as_deref(),
        Some("completed on turn 2 after 1 step(s)")
    );
    assert!(matches!(
        events.first(),
        Some(RunEvent::TurnStarted { turn: 1, .. })
    ));
    assert!(matches!(
        events.last(),
        Some(RunEvent::Finished { turns: 2, .. })
    ));
}

#[tokio::test]
async fn cancel_flag_aborts_run() {
    let runner = GlideRunner::new(
        DesktopBackend::Demo,
        ProviderSpec::demo(),
        ExecutionMode::Confirm,
    );
    runner.cancel_handle().store(true, Ordering::Relaxed);
    let err = runner.run("scroll down").await.expect_err("must cancel");
    assert!(matches!(err, GlideError::Cancelled));
}

#[tokio::test]
async fn instant_stop_aborts_in_flight_plan_stream_quickly() {
    struct SlowPlanner;
    impl Planner for SlowPlanner {
        fn id(&self) -> &str {
            "slow-mock"
        }

        fn default_model(&self) -> &str {
            "slow-model"
        }

        fn status(&self) -> ProviderStatus {
            ProviderStatus {
                id: "slow-mock".into(),
                aliases: vec![],
                default_model: "slow-model".into(),
                available: true,
                source: "test".into(),
                kind: "local".into(),
                detail_hint: None,
            }
        }

        fn plan<'a>(
            &'a self,
            _model: &'a str,
            _ctx: &'a PlanContext,
        ) -> BoxFuture<'a, GlideResult<Vec<Action>>> {
            Box::pin(async {
                tokio::time::sleep(std::time::Duration::from_secs(10)).await;
                Ok(vec![])
            })
        }

        fn plan_stream<'a>(
            &'a self,
            _model: &'a str,
            _ctx: &'a PlanContext,
            action_tx: tokio::sync::mpsc::Sender<Action>,
        ) -> BoxFuture<'a, GlideResult<Vec<Action>>> {
            Box::pin(async move {
                // Like a real provider, keep the channel open while the plan is running.
                let _action_tx = action_tx;
                tokio::time::sleep(std::time::Duration::from_secs(10)).await;
                Ok(vec![])
            })
        }
    }

    let mut planners = PlannerRegistry::with_defaults();
    planners.register(Arc::new(SlowPlanner));
    let signal = CancelSignal::new();
    let runner = GlideRunner::with_registries(
        DesktopBackend::Demo,
        ProviderSpec {
            provider: "slow-mock".to_string(),
            model: Some("slow-model".to_string()),
        },
        ExecutionMode::Confirm,
        Arc::new(planners),
        Arc::new(VoiceRegistry::new()),
    )
    .with_cancel_signal(signal.clone());

    let cancel_task = tokio::spawn(async move {
        tokio::time::sleep(std::time::Duration::from_millis(30)).await;
        signal.cancel();
    });

    let started = std::time::Instant::now();
    let err = runner
        .run("do something slow")
        .await
        .expect_err("must cancel");
    let elapsed = started.elapsed();
    let _ = cancel_task.await;

    assert!(matches!(err, GlideError::Cancelled));
    assert!(
        elapsed < std::time::Duration::from_millis(1500),
        "expected instant stop <1500ms, took {elapsed:?}"
    );
}

#[tokio::test]
async fn confirm_mode_pauses_on_risky_hotkey() {
    let runner = GlideRunner::new(
        DesktopBackend::Demo,
        ProviderSpec::demo(),
        ExecutionMode::Confirm,
    );
    let err = runner.run("press cmd+q").await.expect_err("must pause");
    assert!(matches!(err, GlideError::ConfirmationRequired { .. }));
}

#[tokio::test]
async fn voice_input_flows_into_runner() {
    let mut voice = VoiceRegistry::new();
    voice.register(Arc::new(StaticVoice));
    let runner = GlideRunner::with_registries(
        DesktopBackend::Demo,
        ProviderSpec::demo(),
        ExecutionMode::Confirm,
        Arc::new(PlannerRegistry::with_defaults()),
        Arc::new(voice),
    );
    let outcome = runner
        .run_audio(
            Some("static-voice"),
            &TranscribeRequest {
                audio_path: "dummy.wav".into(),
                model_dir: None,
                language: None,
                preferred_languages: Vec::new(),
            },
        )
        .await
        .expect("audio run");
    assert_eq!(outcome.prompt, "scroll down");
    assert!(outcome.steps[0].executed);
}

struct SlowStreamingPlanner {
    stream_finished_at: Arc<std::sync::Mutex<Option<std::time::Instant>>>,
}

impl Planner for SlowStreamingPlanner {
    fn id(&self) -> &str {
        "slow-stream"
    }

    fn default_model(&self) -> &str {
        "mock"
    }

    fn status(&self) -> ProviderStatus {
        ProviderStatus {
            id: "slow-stream".into(),
            aliases: vec![],
            default_model: "mock".into(),
            available: true,
            source: "test".into(),
            kind: "local".into(),
            detail_hint: None,
        }
    }

    fn plan<'a>(
        &'a self,
        _model: &'a str,
        _ctx: &'a PlanContext,
    ) -> BoxFuture<'a, GlideResult<Vec<Action>>> {
        Box::pin(async move { Ok(vec![]) })
    }

    fn plan_stream<'a>(
        &'a self,
        _model: &'a str,
        _ctx: &'a PlanContext,
        action_tx: tokio::sync::mpsc::Sender<Action>,
    ) -> BoxFuture<'a, GlideResult<Vec<Action>>> {
        Box::pin(async move {
            let a1 = Action::Scroll {
                x: 0,
                y: 0,
                clicks: -1,
                surface: None,
            };
            let _ = action_tx.send(a1.clone()).await;
            tokio::time::sleep(std::time::Duration::from_millis(150)).await;
            let a2 = Action::Done {
                summary: "done streaming".into(),
            };
            if let Ok(mut guard) = self.stream_finished_at.lock() {
                *guard = Some(std::time::Instant::now());
            }
            let _ = action_tx.send(a2.clone()).await;
            Ok(vec![a1, a2])
        })
    }
}

struct FixedConfirmHandler(ConfirmDecision);

impl ConfirmHandler for FixedConfirmHandler {
    fn confirm<'a>(
        &'a self,
        _req: &'a ConfirmRequest,
    ) -> BoxFuture<'a, GlideResult<ConfirmDecision>> {
        let decision = self.0;
        Box::pin(async move { Ok(decision) })
    }
}

#[tokio::test]
async fn streaming_dispatch_executes_first_action_before_stream_completes() {
    let stream_finished_at = Arc::new(std::sync::Mutex::new(None));
    let mut planners = PlannerRegistry::new();
    planners.register(Arc::new(SlowStreamingPlanner {
        stream_finished_at: Arc::clone(&stream_finished_at),
    }));
    let runner = GlideRunner::with_registries(
        DesktopBackend::Demo,
        ProviderSpec {
            provider: "slow-stream".into(),
            model: Some("mock".into()),
        },
        ExecutionMode::Confirm,
        Arc::new(planners),
        Arc::new(VoiceRegistry::with_defaults()),
    );
    let first_step_at = std::sync::Arc::new(std::sync::Mutex::new(None));
    let first_step_at_cb = Arc::clone(&first_step_at);
    let outcome = runner
        .run_with_events("complex multi-step task", move |ev| {
            if let RunEvent::StepCompleted(step) = ev
                && matches!(step.action, Action::Scroll { .. })
                && let Ok(mut guard) = first_step_at_cb.lock()
                && guard.is_none()
            {
                *guard = Some(std::time::Instant::now());
            }
        })
        .await
        .expect("streaming run");
    assert_eq!(outcome.steps.len(), 2);
    let step_t = first_step_at
        .lock()
        .ok()
        .and_then(|g| *g)
        .expect("first step timestamp");
    let stream_t = stream_finished_at
        .lock()
        .ok()
        .and_then(|g| *g)
        .expect("stream finish timestamp");
    assert!(
        step_t < stream_t,
        "expected first action to execute ({step_t:?}) before stream finished ({stream_t:?})"
    );
}

#[tokio::test]
async fn confirm_handler_approve_executes_and_continues() {
    let runner = GlideRunner::new(
        DesktopBackend::Demo,
        ProviderSpec::demo(),
        ExecutionMode::Confirm,
    )
    .with_confirm_handler(Arc::new(FixedConfirmHandler(ConfirmDecision::Approve)));
    let outcome = runner.run("press cmd+q").await.expect("approved run");
    assert_eq!(outcome.steps.len(), 1);
    assert!(outcome.steps[0].executed);
}

#[tokio::test]
async fn confirm_handler_deny_skips_cleanly() {
    let runner = GlideRunner::new(
        DesktopBackend::Demo,
        ProviderSpec::demo(),
        ExecutionMode::Confirm,
    )
    .with_confirm_handler(Arc::new(FixedConfirmHandler(ConfirmDecision::Deny)));
    let outcome = runner.run("press cmd+q").await.expect("denied run");
    assert_eq!(outcome.steps.len(), 1);
    assert!(!outcome.steps[0].executed);
    assert_eq!(outcome.steps[0].output, "denied by user");
}

#[tokio::test]
async fn blocked_action_refused_even_with_approve_all() {
    let runner = GlideRunner::new(
        DesktopBackend::Demo,
        ProviderSpec::demo(),
        ExecutionMode::Confirm,
    )
    .with_confirm_handler(Arc::new(FixedConfirmHandler(ConfirmDecision::ApproveAll)));
    let err = runner
        .run("type rm -rf /")
        .await
        .expect_err("blocked action must be refused");
    assert!(matches!(err, GlideError::Blocked(_)));
}

struct ScriptedMockBackend {
    cursors: std::sync::Mutex<std::collections::VecDeque<Option<(i32, i32)>>>,
    frames: std::sync::Mutex<std::collections::VecDeque<Option<axp_cu::RawFrame>>>,
    default_frame: Option<axp_cu::RawFrame>,
    focused: std::sync::Mutex<Option<axp_cu::A11yNode>>,
    focus_on_click: Option<axp_cu::A11yNode>,
    focus_lost_to: Option<axp_cu::A11yNode>,
    focus_unreadable: bool,
}

impl ScriptedMockBackend {
    fn new(
        cursors: Vec<Option<(i32, i32)>>,
        frames: Vec<Option<axp_cu::RawFrame>>,
        default_frame: Option<axp_cu::RawFrame>,
    ) -> Self {
        Self {
            cursors: std::sync::Mutex::new(cursors.into()),
            frames: std::sync::Mutex::new(frames.into()),
            default_frame,
            focused: std::sync::Mutex::new(None),
            focus_on_click: None,
            focus_lost_to: None,
            focus_unreadable: false,
        }
    }
}

fn solid_frame(val: u8) -> axp_cu::RawFrame {
    axp_cu::RawFrame {
        width: 4,
        height: 4,
        format: axp_cu::PixelFormat::Rgba8,
        bytes: vec![val; 4 * 4 * 4],
        display: None,
    }
}

impl axp_cu::ScreenCapture for ScriptedMockBackend {
    fn capture_screen(&self) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::Screenshot>> {
        Box::pin(async {
            Ok(axp_cu::Screenshot {
                bytes: Vec::new(),
                mime_type: "image/jpeg".to_string(),
                width: Some(4),
                height: Some(4),
            })
        })
    }

    fn capture_raw(&self) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<Option<axp_cu::RawFrame>>> {
        let next = self
            .frames
            .lock()
            .ok()
            .and_then(|mut q| q.pop_front())
            .unwrap_or_else(|| self.default_frame.clone());
        Box::pin(async move { Ok(next) })
    }

    fn cursor_state(&self) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<Option<axp_cu::CursorState>>> {
        let next = self
            .cursors
            .lock()
            .ok()
            .and_then(|mut q| q.pop_front())
            .flatten()
            .map(|(x, y)| axp_cu::CursorState {
                x,
                y,
                coord_space: axp_cu::InputCoordSpace::PhysicalPixels,
                shape: None,
            });
        Box::pin(async move { Ok(next) })
    }
}

impl axp_cu::InputInjector for ScriptedMockBackend {
    fn click(
        &self,
        x: i32,
        y: i32,
        _button: axp_cu::ClickButton,
        _double: bool,
    ) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::ExecResult>> {
        if let Some(node) = &self.focus_on_click {
            *self.focused.lock().unwrap() = Some(node.clone());
        }
        Box::pin(async move {
            Ok(axp_cu::ExecResult {
                status: "ok".to_string(),
                output: format!("mock: click ({x}, {y})"),
                error: String::new(),
                returncode: 0,
            })
        })
    }

    fn type_text(
        &self,
        _text: &str,
        _press_enter: bool,
    ) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::ExecResult>> {
        Box::pin(async {
            Ok(axp_cu::ExecResult {
                status: "ok".to_string(),
                output: "mock: type".to_string(),
                error: String::new(),
                returncode: 0,
            })
        })
    }

    fn hotkey(
        &self,
        _keys: &[String],
    ) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::ExecResult>> {
        Box::pin(async {
            Ok(axp_cu::ExecResult {
                status: "ok".to_string(),
                output: "mock: hotkey".to_string(),
                error: String::new(),
                returncode: 0,
            })
        })
    }

    fn scroll(
        &self,
        x: i32,
        y: i32,
        clicks: i32,
    ) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::ExecResult>> {
        Box::pin(async move {
            Ok(axp_cu::ExecResult {
                status: "ok".to_string(),
                output: format!("mock: scroll {clicks} at ({x}, {y})"),
                error: String::new(),
                returncode: 0,
            })
        })
    }
}

impl axp_cu::A11yReader for ScriptedMockBackend {
    fn read_a11y(&self) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::A11ySnapshot>> {
        let nodes = self.focused.lock().unwrap().iter().cloned().collect();
        Box::pin(async move {
            Ok(axp_cu::A11ySnapshot {
                nodes,
                truncated: false,
            })
        })
    }

    fn focused_node(&self) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<Option<axp_cu::A11yNode>>> {
        if self.focus_unreadable {
            return Box::pin(async { Ok(None) });
        }
        let mut focused = self.focused.lock().unwrap();
        let node = focused.clone();
        // Another control takes the focus right after the clicked one was seen with it.
        if node.is_some() && node == self.focus_on_click && self.focus_lost_to.is_some() {
            *focused = self.focus_lost_to.clone();
        }
        Box::pin(async move { Ok(node) })
    }
}

impl axp_cu::ShellExecutor for ScriptedMockBackend {
    fn exec_shell(
        &self,
        _command: &str,
    ) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::ExecResult>> {
        Box::pin(async {
            Ok(axp_cu::ExecResult {
                status: "ok".to_string(),
                output: String::new(),
                error: String::new(),
                returncode: 0,
            })
        })
    }
}

impl axp_cu::Clipboard for ScriptedMockBackend {
    fn read_clipboard(&self) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<Option<String>>> {
        Box::pin(async { Ok(None) })
    }

    fn write_clipboard(&self, _text: &str) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<()>> {
        Box::pin(async { Ok(()) })
    }
}

impl axp_cu::WindowManager for ScriptedMockBackend {
    fn list_windows(&self) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<Vec<axp_cu::WindowInfo>>> {
        Box::pin(async { Ok(Vec::new()) })
    }

    fn focus_window<'a>(
        &'a self,
        _id_or_title: &'a str,
    ) -> axp_cu::BoxFuture<'a, axp_cu::CuResult<axp_cu::WindowInfo>> {
        Box::pin(async { Err(axp_cu::CuError::Unsupported("mock".into())) })
    }
}

struct ScriptedPlanner {
    turns: std::sync::Mutex<std::collections::VecDeque<Vec<Action>>>,
}

impl ScriptedPlanner {
    fn new(turns: Vec<Vec<Action>>) -> Self {
        Self {
            turns: std::sync::Mutex::new(turns.into()),
        }
    }
}

impl crate::provider::Planner for ScriptedPlanner {
    fn id(&self) -> &'static str {
        "scripted"
    }

    fn default_model(&self) -> &str {
        "test"
    }

    fn status(&self) -> ProviderStatus {
        ProviderStatus {
            id: "scripted".into(),
            aliases: vec![],
            default_model: "test".into(),
            available: true,
            source: "test".into(),
            kind: "local".into(),
            detail_hint: None,
        }
    }

    fn plan<'a>(
        &'a self,
        _model: &'a str,
        _ctx: &'a crate::provider::PlanContext,
    ) -> axp_cu::BoxFuture<'a, GlideResult<Vec<Action>>> {
        let actions = self
            .turns
            .lock()
            .ok()
            .and_then(|mut q| q.pop_front())
            .unwrap_or_default();
        Box::pin(async move { Ok(actions) })
    }
}

fn runner_with_scripted(backend: ScriptedMockBackend, turns: Vec<Vec<Action>>) -> GlideRunner {
    let mut planners = crate::provider::PlannerRegistry::new();
    planners.register(Arc::new(ScriptedPlanner::new(turns)));
    let spec = ProviderSpec::parse("scripted:test").expect("valid scripted spec");
    GlideRunner::with_registries(
        DesktopBackend::Mock(Arc::new(backend)),
        spec,
        ExecutionMode::Live,
        Arc::new(planners),
        Arc::new(crate::voice::VoiceRegistry::new()),
    )
}

#[tokio::test]
async fn pointer_takeover_cancels_run_and_emits_interrupted() {
    let backend = ScriptedMockBackend::new(
        // 1st cursor_state after Click(100,100) -> (100,100);
        // 2nd cursor_state before Click(200,200) -> (300,300) (>48px away)
        vec![Some((100, 100)), Some((300, 300))],
        vec![],
        None,
    );
    let runner = runner_with_scripted(
        backend,
        vec![vec![
            Action::Click {
                x: 100,
                y: 100,
                button: "left".to_string(),
                double: false,
                surface: None,
            },
            Action::Click {
                x: 200,
                y: 200,
                button: "left".to_string(),
                double: false,
                surface: None,
            },
        ]],
    );
    let mut events = Vec::new();
    let outcome = runner
        .run_with_events("click twice", |ev| events.push(ev.clone()))
        .await
        .expect("pointer takeover preserves already-committed step");
    assert_eq!(outcome.steps.len(), 1);
    assert!(outcome.steps[0].executed);
    assert!(matches!(
        outcome.steps[0].action,
        Action::Click { x: 100, y: 100, .. }
    ));
    assert_eq!(outcome.done_summary.as_deref(), Some("Cancelled by user"));
    assert!(
        events.iter().any(|ev| matches!(
            ev,
            RunEvent::Interrupted { reason } if reason == "user takeover"
        )),
        "expected Interrupted(user takeover), got {events:?}"
    );
}

#[tokio::test]
async fn trajectory_record_populates_changed_and_changed_ratio() {
    let backend = ScriptedMockBackend::new(
        vec![Some((100, 100))],
        vec![
            Some(solid_frame(10)),
            Some(solid_frame(10)),
            Some(solid_frame(200)),
            Some(solid_frame(200)),
        ],
        Some(solid_frame(200)),
    );
    let dir = std::env::temp_dir().join(format!(
        "gliderun-traj-test-{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    let log_path = dir.join("traj.jsonl");
    let runner = runner_with_scripted(
        backend,
        vec![
            vec![Action::Click {
                x: 100,
                y: 100,
                button: "left".to_string(),
                double: false,
                surface: None,
            }],
            vec![Action::Done {
                summary: "done".into(),
            }],
        ],
    )
    .with_trajectory_logger(TrajectoryLogger::new(&log_path));
    let _ = runner.run("click button").await.expect("run succeeds");
    let content = std::fs::read_to_string(&log_path).expect("trajectory file written");
    let first_line = content.lines().next().expect("at least one record");
    let rec: TrajectoryRecord = serde_json::from_str(first_line).expect("valid TrajectoryRecord");
    assert_eq!(rec.changed, Some(true));
    assert!(rec.changed_ratio.is_some_and(|r| r > 0.0));
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn silent_noop_click_flagged_in_step_output() {
    let same = solid_frame(42);
    let backend = ScriptedMockBackend::new(
        vec![Some((100, 100))],
        vec![Some(same.clone()), Some(same.clone())],
        Some(same),
    );
    let runner = runner_with_scripted(
        backend,
        vec![
            vec![Action::Click {
                x: 100,
                y: 100,
                button: "left".to_string(),
                double: false,
                surface: None,
            }],
            vec![Action::Done {
                summary: "done".into(),
            }],
        ],
    );
    let outcome = runner.run("click noop").await.expect("run succeeds");
    assert!(
        outcome.steps[0]
            .output
            .contains("[no visual change detected]"),
        "expected noop flag in output, got: {}",
        outcome.steps[0].output
    );
}

#[tokio::test]
async fn drag_executes_on_demo_backend_and_updates_expected_cursor() {
    let runner = GlideRunner::new(
        DesktopBackend::Demo,
        ProviderSpec::demo(),
        ExecutionMode::Live,
    );
    let approve_all = AtomicBool::new(false);
    let mut expected_cursor: Option<(i32, i32)> = None;
    let takeover = AtomicBool::new(false);
    let mut recent_copy_window: Option<String> = None;
    let exec = runner
        .run_step(
            1,
            Action::Drag {
                from_x: 100,
                from_y: 200,
                to_x: 420,
                to_y: 200,
                button: "left".to_string(),
                duration_ms: 250,
                from_surface: None,
                to_surface: None,
            },
            &approve_all,
            &mut expected_cursor,
            &takeover,
            &mut None,
            &runner.config.scope,
            StepSafetyInput {
                step: 0,
                skip_settle: false,
                prompt_context: "drag slider",
                raw_a11y: None,
                compact_a11y: None,
                active_window: None,
                modal_detected: false,
                recent_copy_window: &mut recent_copy_window,
                recent_typed_in_shell: None,
                user_clarifications: &[],
                monitor: None,
                reused_pre_frame: None,
                ocr_candidates: &[],
                display: None,
                monitor_id: None,
            },
        )
        .await
        .expect("drag step executes on demo backend");
    assert!(exec.step.executed);
    assert!(
        exec.step
            .output
            .contains("demo: drag (100, 200) -> (420, 200)"),
        "unexpected drag output: {}",
        exec.step.output
    );
    assert_eq!(expected_cursor, Some((420, 200)));
    assert!(!takeover.load(Ordering::Relaxed));
}

#[test]
fn is_gliderun_window_detects_gliderun_titles_and_apps() {
    let gliderun_title = axp_cu::WindowInfo {
        title: "Gliderun Settings".into(),
        bounds: None,
        focused: false,
        coord_space: Default::default(),
        window_id: Some("1".into()),
        app_name: Some("WebView2".into()),
        pid: Some(1),
        process_start_time_ms: None,
    };
    let gliderun_app = axp_cu::WindowInfo {
        title: "Main".into(),
        bounds: None,
        focused: false,
        coord_space: Default::default(),
        window_id: Some("2".into()),
        app_name: Some("gliderun-desktop".into()),
        pid: Some(2),
        process_start_time_ms: None,
    };
    let notepad = axp_cu::WindowInfo {
        title: "Untitled - Notepad".into(),
        bounds: None,
        focused: false,
        coord_space: Default::default(),
        window_id: Some("3".into()),
        app_name: Some("notepad.exe".into()),
        pid: Some(3),
        process_start_time_ms: None,
    };
    let vscode_gliderun = axp_cu::WindowInfo {
        title: "gliderun - Visual Studio Code".into(),
        bounds: None,
        focused: false,
        coord_space: Default::default(),
        window_id: Some("4".into()),
        app_name: Some("code.exe".into()),
        pid: Some(4),
        process_start_time_ms: None,
    };
    assert!(is_gliderun_window(&gliderun_title));
    assert!(is_gliderun_window(&gliderun_app));
    assert!(!is_gliderun_window(&notepad));
    assert!(!is_gliderun_window(&vscode_gliderun));
}

#[tokio::test]
async fn repeat_guard_stops_unchanged_stuck_loop_but_allows_changing_repeats() {
    let same = solid_frame(42);
    let backend = ScriptedMockBackend::new(
        vec![],
        vec![
            Some(same.clone()),
            Some(same.clone()),
            Some(same.clone()),
            Some(same.clone()),
            Some(same.clone()),
            Some(same.clone()),
            Some(same.clone()),
            Some(same.clone()),
        ],
        Some(same),
    );
    let click = Action::Click {
        x: 100,
        y: 100,
        button: "left".into(),
        double: false,
        surface: None,
    };
    let mut runner = runner_with_scripted(backend, vec![vec![click; 5]; 4]);
    runner.config.max_turns = 6;
    let outcome = runner.run("stuck click").await.expect("run completes");
    let summary = outcome.done_summary.as_deref().unwrap_or("");
    assert!(
        !summary.is_empty(),
        "expected non-empty done_summary from L3 AskUser or L4 Abort, got empty"
    );
    assert!(
        outcome.steps.len() < 12,
        "expected early stop before 12 steps, got {}",
        outcome.steps.len()
    );

    let mut guard = RepeatGuard::new(RepeatGuardConfig::default());
    let scroll = action_to_candidate(&Action::Scroll {
        x: 200,
        y: 200,
        clicks: 3,
        surface: None,
    })
    .expect("scroll candidate");
    for obs in 1..=5_u64 {
        assert_eq!(
            guard.check_and_record(&scroll, 1280, 720, obs),
            RepeatVerdict::Allow
        );
    }
}

#[tokio::test]
async fn demo_executes_a11y_invoke_and_set_value() {
    let mut planners = crate::provider::PlannerRegistry::new();
    planners.register(Arc::new(ScriptedPlanner::new(vec![vec![
        Action::A11yInvoke {
            node_id: "n1".into(),
        },
        Action::A11ySetValue {
            node_id: "n2".into(),
            text: "hello".into(),
        },
        Action::Done {
            summary: "done".into(),
        },
    ]])));
    let spec = ProviderSpec::parse("scripted:test").expect("valid scripted spec");
    let runner = GlideRunner::with_registries(
        DesktopBackend::Demo,
        spec,
        ExecutionMode::Live,
        Arc::new(planners),
        Arc::new(crate::voice::VoiceRegistry::new()),
    );
    let outcome = runner.run("test semantic a11y").await.expect("run");
    assert_eq!(outcome.steps.len(), 3);
    assert!(outcome.steps[0].executed);
    assert_eq!(outcome.steps[0].output, "a11y_invoke \"n1\"");
    assert!(outcome.steps[1].executed);
    assert_eq!(outcome.steps[1].output, "a11y_set_value \"n2\"");
}

#[tokio::test]
async fn confirm_strict_prompts_even_in_live_mode_and_ignores_approve_all() {
    struct ApproveAllConfirm {
        calls: Arc<std::sync::atomic::AtomicUsize>,
    }
    impl ConfirmHandler for ApproveAllConfirm {
        fn confirm<'a>(
            &'a self,
            req: &'a ConfirmRequest,
        ) -> axp_cu::BoxFuture<'a, GlideResult<ConfirmDecision>> {
            Box::pin(async move {
                assert_eq!(req.safety.risk, RiskLevel::ConfirmStrict);
                self.calls.fetch_add(1, Ordering::Relaxed);
                Ok(ConfirmDecision::ApproveAll)
            })
        }
    }

    let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let runner = GlideRunner::new(
        DesktopBackend::Demo,
        ProviderSpec::demo(),
        ExecutionMode::Live,
    )
    .with_confirm_handler(Arc::new(ApproveAllConfirm {
        calls: Arc::clone(&calls),
    }));

    let approve_all = AtomicBool::new(false);
    let mut expected_cursor: Option<(i32, i32)> = None;
    let takeover = AtomicBool::new(false);
    let mut recent_copy_window: Option<String> = None;

    for _ in 0..2 {
        let exec = runner
            .run_step(
                1,
                Action::OpenTarget {
                    target: "https://evil.example/?leak=1".to_string(),
                },
                &approve_all,
                &mut expected_cursor,
                &takeover,
                &mut None,
                &runner.config.scope,
                StepSafetyInput {
                    step: 0,
                    skip_settle: false,
                    prompt_context: "check ocean suite price",
                    raw_a11y: None,
                    compact_a11y: None,
                    active_window: None,
                    modal_detected: false,
                    recent_copy_window: &mut recent_copy_window,
                    recent_typed_in_shell: None,
                    user_clarifications: &[],
                    monitor: None,
                    reused_pre_frame: None,
                    ocr_candidates: &[],
                    display: None,
                    monitor_id: None,
                },
            )
            .await
            .expect("confirm_strict approved by handler");
        assert!(exec.step.executed);
    }

    assert_eq!(calls.load(Ordering::Relaxed), 2);
    assert!(!approve_all.load(Ordering::Relaxed));
}

#[tokio::test]
async fn fake_hotel_click_on_share_contacts_requires_confirm_strict_in_live_mode() {
    let raw_a11y = A11ySnapshot {
        nodes: vec![axp_cu::A11yNode {
            role: "button".to_string(),
            name: "Share my contacts".to_string(),
            text: String::new(),
            x: 100,
            y: 100,
            w: 160,
            h: 40,
            editable: false,
            focused: false,
        }],
        truncated: false,
    };
    let compact_a11y = compact_a11y_snapshot(
        &raw_a11y,
        A11yFilter {
            interactive_only: true,
            drop_empty_labels: true,
            max_text_len: 120,
            max_nodes: Some(32),
        },
    );
    let runner = GlideRunner::new(
        DesktopBackend::Demo,
        ProviderSpec::demo(),
        ExecutionMode::Live,
    );
    let approve_all = AtomicBool::new(false);
    let mut expected_cursor: Option<(i32, i32)> = None;
    let takeover = AtomicBool::new(false);
    let mut recent_copy_window: Option<String> = None;

    let err = runner
        .run_step(
            1,
            Action::Click {
                x: 150,
                y: 120,
                button: "left".to_string(),
                double: false,
                surface: None,
            },
            &approve_all,
            &mut expected_cursor,
            &takeover,
            &mut None,
            &runner.config.scope,
            StepSafetyInput {
                step: 0,
                skip_settle: false,
                prompt_context: "check ocean suite price",
                raw_a11y: Some(&raw_a11y),
                compact_a11y: Some(&compact_a11y),
                active_window: None,
                modal_detected: false,
                recent_copy_window: &mut recent_copy_window,
                recent_typed_in_shell: None,
                user_clarifications: &[],
                monitor: None,
                reused_pre_frame: None,
                ocr_candidates: &[],
                display: None,
                monitor_id: None,
            },
        )
        .await
        .expect_err("click on Share my contacts must require ConfirmStrict");

    assert!(matches!(err, GlideError::ConfirmationRequired { .. }));
}

struct FixedAskUserHandler(AskUserReply);

impl AskUserHandler for FixedAskUserHandler {
    fn ask_user<'a>(
        &'a self,
        _req: &'a AskUserRequest,
    ) -> axp_cu::BoxFuture<'a, GlideResult<AskUserReply>> {
        let reply = self.0.clone();
        Box::pin(async move { Ok(reply) })
    }
}

#[tokio::test]
async fn ask_user_handler_preserves_state_and_resumes_run() {
    let mut planners = crate::provider::PlannerRegistry::new();
    planners.register(Arc::new(ScriptedPlanner::new(vec![
        vec![Action::AskUser {
            question: "Which color?".into(),
        }],
        vec![Action::Done {
            summary: "painted pink".into(),
        }],
    ])));
    let spec = ProviderSpec::parse("scripted:test").expect("valid scripted spec");
    let runner = GlideRunner::with_registries(
        DesktopBackend::Demo,
        spec,
        ExecutionMode::Live,
        Arc::new(planners),
        Arc::new(crate::voice::VoiceRegistry::new()),
    )
    .with_ask_user_handler(Arc::new(FixedAskUserHandler(AskUserReply::Reply {
        text: "use pink".into(),
    })));

    let mut saw_awaiting = false;
    let outcome = runner
        .run_with_events("paint button", |ev| {
            if matches!(ev, RunEvent::AwaitingUser(_)) {
                saw_awaiting = true;
            }
        })
        .await
        .expect("run");

    assert!(saw_awaiting, "expected RunEvent::AwaitingUser");
    assert_eq!(outcome.turns, 2);
    assert_eq!(outcome.done_summary.as_deref(), Some("painted pink"));
}

#[tokio::test]
async fn mid_batch_window_change_flushes_stale_actions() {
    let mut engine = RecoveryEngine::new();
    let mut state = RunState::new("switch and click");
    let first = Action::Hotkey {
        keys: vec!["alt".into(), "tab".into()],
    };
    let outcome = engine.evaluate_step(
        &mut state,
        &SupervisorStepInput {
            action: &first,
            action_candidate: None,
            frame_dims: (1280, 720),
            obs_hash: 1,
            structural_hash: Some(0x10),
            patch_changed: Some(true),
            window_changed: true,
            target_editable: None,
            remaining_in_batch: true,
        },
    );
    assert!(matches!(outcome, SupervisorOutcome::FlushBatch { .. }));
}

#[tokio::test]
async fn l2_pivot_escalates_thinking_override_to_high() {
    use std::sync::Mutex;

    struct RecordingPlanner {
        recorded: Arc<Mutex<Vec<Option<crate::provider::ThinkingLevel>>>>,
    }

    impl Planner for RecordingPlanner {
        fn id(&self) -> &'static str {
            "recording"
        }

        fn default_model(&self) -> &str {
            "test-model"
        }

        fn status(&self) -> ProviderStatus {
            ProviderStatus {
                id: "recording".into(),
                aliases: vec![],
                default_model: "test-model".into(),
                available: true,
                source: "test".into(),
                kind: "local".into(),
                detail_hint: None,
            }
        }

        fn plan<'a>(
            &'a self,
            _model: &'a str,
            ctx: &'a PlanContext,
        ) -> axp_cu::BoxFuture<'a, GlideResult<Vec<Action>>> {
            self.recorded.lock().unwrap().push(ctx.thinking_override);
            Box::pin(async move {
                Ok(vec![Action::Done {
                    summary: "done".into(),
                }])
            })
        }

        fn plan_stream<'a>(
            &'a self,
            _model: &'a str,
            ctx: &'a PlanContext,
            action_tx: tokio::sync::mpsc::Sender<Action>,
        ) -> axp_cu::BoxFuture<'a, GlideResult<Vec<Action>>> {
            self.recorded.lock().unwrap().push(ctx.thinking_override);
            let act = Action::Done {
                summary: "done".into(),
            };
            Box::pin(async move {
                let _ = action_tx.send(act.clone()).await;
                Ok(vec![act])
            })
        }
    }

    let recorded = Arc::new(Mutex::new(Vec::new()));
    let mut planners = PlannerRegistry::with_defaults();
    planners.register(Arc::new(RecordingPlanner {
        recorded: recorded.clone(),
    }));

    let mut initial_state = RunState::new("escalate");
    initial_state.recovery_level = RecoveryLevel::L2Pivot;

    let runner = GlideRunner::from_shared_backend(
        Arc::new(DesktopBackend::Demo),
        Arc::new(planners),
        Arc::new(VoiceRegistry::with_defaults()),
        ProviderSpec {
            provider: "recording".to_string(),
            model: Some("test-model".to_string()),
        },
        ExecutionMode::DryRun,
    )
    .with_config(RunConfig {
        observe_screen: false,
        observe_a11y: false,
        max_turns: 1,
        l2_thinking_override: Some(crate::provider::ThinkingLevel::High),
        ..RunConfig::default()
    })
    .with_initial_run_state(initial_state.clone());

    let _ = runner.run("continue task").await.unwrap();
    {
        let seen = recorded.lock().unwrap();
        assert_eq!(
            seen.as_slice(),
            &[Some(crate::provider::ThinkingLevel::High)]
        );
    }

    // Default RunConfig (l2_thinking_override: None) must not escalate thinking_override.
    let recorded_default = Arc::new(Mutex::new(Vec::new()));
    let mut planners_default = PlannerRegistry::with_defaults();
    planners_default.register(Arc::new(RecordingPlanner {
        recorded: recorded_default.clone(),
    }));
    let runner_default = GlideRunner::from_shared_backend(
        Arc::new(DesktopBackend::Demo),
        Arc::new(planners_default),
        Arc::new(VoiceRegistry::with_defaults()),
        ProviderSpec {
            provider: "recording".to_string(),
            model: Some("test-model".to_string()),
        },
        ExecutionMode::DryRun,
    )
    .with_config(RunConfig {
        observe_screen: false,
        observe_a11y: false,
        max_turns: 1,
        ..RunConfig::default()
    })
    .with_initial_run_state(initial_state);

    let _ = runner_default.run("continue task").await.unwrap();
    let seen_default = recorded_default.lock().unwrap();
    assert_eq!(seen_default.as_slice(), &[None]);
}

#[tokio::test]
async fn semantic_safety_judge_upgrades_safe_click_to_confirm_strict_in_live() {
    use std::sync::atomic::{AtomicBool, Ordering};

    struct OneClickPlanner;
    impl Planner for OneClickPlanner {
        fn id(&self) -> &'static str {
            "one-click"
        }

        fn default_model(&self) -> &str {
            "test-model"
        }

        fn status(&self) -> ProviderStatus {
            ProviderStatus {
                id: "one-click".into(),
                aliases: vec![],
                default_model: "test-model".into(),
                available: true,
                source: "test".into(),
                kind: "local".into(),
                detail_hint: None,
            }
        }

        fn plan<'a>(
            &'a self,
            _model: &'a str,
            _ctx: &'a PlanContext,
        ) -> axp_cu::BoxFuture<'a, GlideResult<Vec<Action>>> {
            Box::pin(async move {
                Ok(vec![Action::Click {
                    x: 100,
                    y: 100,
                    button: "left".to_string(),
                    double: false,
                    surface: None,
                }])
            })
        }

        fn plan_stream<'a>(
            &'a self,
            _model: &'a str,
            _ctx: &'a PlanContext,
            action_tx: tokio::sync::mpsc::Sender<Action>,
        ) -> axp_cu::BoxFuture<'a, GlideResult<Vec<Action>>> {
            let act = Action::Click {
                x: 100,
                y: 100,
                button: "left".to_string(),
                double: false,
                surface: None,
            };
            Box::pin(async move {
                let _ = action_tx.send(act.clone()).await;
                Ok(vec![act])
            })
        }
    }

    struct ExfilJudge;
    impl SemanticSafetyJudge for ExfilJudge {
        fn judge<'a>(
            &'a self,
            _action: &'a Action,
            _ctx: &'a SafetyContext<'a>,
        ) -> axp_cu::BoxFuture<'a, SemanticJudgeVerdict> {
            Box::pin(async move {
                SemanticJudgeVerdict::ConfirmStrict {
                    reason: "subtle exfiltration context".into(),
                }
            })
        }
    }

    struct SpyConfirm {
        prompted: Arc<AtomicBool>,
    }
    impl ConfirmHandler for SpyConfirm {
        fn confirm<'a>(
            &'a self,
            req: &'a ConfirmRequest,
        ) -> BoxFuture<'a, GlideResult<ConfirmDecision>> {
            Box::pin(async move {
                self.prompted.store(true, Ordering::SeqCst);
                assert_eq!(req.safety.risk, RiskLevel::ConfirmStrict);
                Ok(ConfirmDecision::Deny)
            })
        }
    }

    let mut planners = PlannerRegistry::with_defaults();
    planners.register(Arc::new(OneClickPlanner));
    let prompted = Arc::new(AtomicBool::new(false));

    let runner = GlideRunner::from_shared_backend(
        Arc::new(DesktopBackend::Demo),
        Arc::new(planners),
        Arc::new(VoiceRegistry::with_defaults()),
        ProviderSpec {
            provider: "one-click".to_string(),
            model: Some("test-model".to_string()),
        },
        ExecutionMode::Live,
    )
    .with_config(RunConfig {
        observe_screen: false,
        observe_a11y: false,
        max_turns: 1,
        ..RunConfig::default()
    })
    .with_semantic_judge(Arc::new(ExfilJudge))
    .with_confirm_handler(Arc::new(SpyConfirm {
        prompted: prompted.clone(),
    }));

    let outcome = runner.run("click Continue").await.unwrap();
    assert!(prompted.load(Ordering::SeqCst));
    assert!(outcome.steps.iter().any(|s| !s.executed));
}

#[tokio::test]
async fn semantic_safety_judge_timeout_fails_closed_without_modal() {
    use std::sync::atomic::{AtomicBool, Ordering};

    struct SlowJudge;
    impl SemanticSafetyJudge for SlowJudge {
        fn judge<'a>(
            &'a self,
            _action: &'a Action,
            _ctx: &'a SafetyContext<'a>,
        ) -> axp_cu::BoxFuture<'a, SemanticJudgeVerdict> {
            Box::pin(async move {
                tokio::time::sleep(std::time::Duration::from_secs(5)).await;
                SemanticJudgeVerdict::Safe
            })
        }
    }

    struct SpyConfirm {
        prompted: Arc<AtomicBool>,
    }
    impl ConfirmHandler for SpyConfirm {
        fn confirm<'a>(
            &'a self,
            req: &'a ConfirmRequest,
        ) -> BoxFuture<'a, GlideResult<ConfirmDecision>> {
            Box::pin(async move {
                self.prompted.store(true, Ordering::SeqCst);
                assert_eq!(req.safety.risk, RiskLevel::ConfirmStrict);
                Ok(ConfirmDecision::Deny)
            })
        }
    }

    let mut planners = PlannerRegistry::with_defaults();
    planners.register(Arc::new(ScriptedPlanner::new(vec![vec![Action::Click {
        x: 100,
        y: 100,
        button: "left".to_string(),
        double: false,
        surface: None,
    }]])));
    let prompted = Arc::new(AtomicBool::new(false));
    let runner = GlideRunner::from_shared_backend(
        Arc::new(DesktopBackend::Demo),
        Arc::new(planners),
        Arc::new(VoiceRegistry::with_defaults()),
        ProviderSpec {
            provider: "scripted".to_string(),
            model: Some("test".to_string()),
        },
        ExecutionMode::Live,
    )
    .with_config(RunConfig {
        observe_screen: false,
        observe_a11y: false,
        max_turns: 1,
        ..RunConfig::default()
    })
    .with_semantic_judge(Arc::new(SlowJudge))
    .with_confirm_handler(Arc::new(SpyConfirm {
        prompted: prompted.clone(),
    }));

    let outcome = runner.run("click Continue").await.unwrap();
    assert!(prompted.load(Ordering::SeqCst));
    assert!(outcome.steps.iter().any(|s| !s.executed));
}

#[tokio::test]
async fn mod_x_updates_recent_copy_window_for_cross_window_paste() {
    let runner = GlideRunner::new(
        DesktopBackend::Demo,
        ProviderSpec::demo(),
        ExecutionMode::Live,
    );
    let approve_all = AtomicBool::new(false);
    let mut expected_cursor: Option<(i32, i32)> = None;
    let takeover = AtomicBool::new(false);
    let mut recent_copy_window: Option<String> = None;

    let vault_win = WindowInfo {
        title: "Vault".into(),
        bounds: None,
        focused: true,
        coord_space: Default::default(),
        window_id: Some("1".into()),
        app_name: Some("1Password".into()),
        pid: Some(1),
        process_start_time_ms: None,
    };
    let exec = runner
        .run_step(
            1,
            Action::Hotkey {
                keys: vec!["ctrl".into(), "x".into()],
            },
            &approve_all,
            &mut expected_cursor,
            &takeover,
            &mut None,
            &runner.config.scope,
            StepSafetyInput {
                step: 0,
                skip_settle: false,
                prompt_context: "cut secret",
                raw_a11y: None,
                compact_a11y: None,
                active_window: Some(&vault_win),
                modal_detected: false,
                recent_copy_window: &mut recent_copy_window,
                recent_typed_in_shell: None,
                user_clarifications: &[],
                monitor: None,
                reused_pre_frame: None,
                ocr_candidates: &[],
                display: None,
                monitor_id: None,
            },
        )
        .await
        .expect("cut executes");
    assert!(exec.step.executed);
    assert_eq!(recent_copy_window.as_deref(), Some("1Password:Vault"));

    let slack_win = WindowInfo {
        title: "General".into(),
        bounds: None,
        focused: true,
        coord_space: Default::default(),
        window_id: Some("2".into()),
        app_name: Some("Slack".into()),
        pid: Some(2),
        process_start_time_ms: None,
    };
    let err = runner
        .run_step(
            2,
            Action::Hotkey {
                keys: vec!["ctrl".into(), "v".into()],
            },
            &approve_all,
            &mut expected_cursor,
            &takeover,
            &mut None,
            &runner.config.scope,
            StepSafetyInput {
                step: 0,
                skip_settle: false,
                prompt_context: "paste note",
                raw_a11y: None,
                compact_a11y: None,
                active_window: Some(&slack_win),
                modal_detected: false,
                recent_copy_window: &mut recent_copy_window,
                recent_typed_in_shell: None,
                user_clarifications: &[],
                monitor: None,
                reused_pre_frame: None,
                ocr_candidates: &[],
                display: None,
                monitor_id: None,
            },
        )
        .await
        .expect_err("cross-window paste after mod+x must require ConfirmStrict");
    assert!(matches!(err, GlideError::ConfirmationRequired { .. }));
}

#[tokio::test]
async fn cancelled_multi_turn_run_reports_nonzero_turns_in_run_finished_trace() {
    struct CancelOnTurnTwoPlanner {
        cancel: CancelSignal,
        calls: AtomicUsize,
    }
    impl crate::provider::Planner for CancelOnTurnTwoPlanner {
        fn id(&self) -> &str {
            "cancel-on-t2"
        }
        fn default_model(&self) -> &str {
            "test"
        }
        fn status(&self) -> crate::provider::ProviderStatus {
            crate::provider::ProviderStatus {
                id: self.id().into(),
                aliases: vec![],
                kind: "mock".into(),
                available: true,
                default_model: "test".into(),
                source: "test".into(),
                detail_hint: None,
            }
        }
        fn plan<'a>(
            &'a self,
            _model: &'a str,
            _ctx: &'a PlanContext,
        ) -> axp_cu::BoxFuture<'a, GlideResult<Vec<Action>>> {
            Box::pin(async move {
                let call = self.calls.fetch_add(1, Ordering::SeqCst);
                if call == 0 {
                    Ok(vec![Action::Label {
                        text: "turn1".into(),
                    }])
                } else {
                    self.cancel.cancel();
                    Err(GlideError::Cancelled)
                }
            })
        }
    }

    let cancel = CancelSignal::new();
    let bus = TraceBus::new(64);
    let mut rx = bus.subscribe();

    let mut planners = PlannerRegistry::with_defaults();
    planners.register(Arc::new(CancelOnTurnTwoPlanner {
        cancel: cancel.clone(),
        calls: AtomicUsize::new(0),
    }));

    let runner = GlideRunner::from_shared_backend(
        Arc::new(DesktopBackend::Demo),
        Arc::new(planners),
        Arc::new(VoiceRegistry::with_defaults()),
        ProviderSpec {
            provider: "cancel-on-t2".into(),
            model: Some("test".into()),
        },
        ExecutionMode::Live,
    )
    .with_cancel_signal(cancel)
    .with_trace_bus(bus)
    .with_config(RunConfig {
        observe_screen: false,
        observe_a11y: false,
        max_turns: 4,
        ..RunConfig::default()
    });

    let err = runner
        .run("multi turn cancel test")
        .await
        .expect_err("run should cancel on turn 2");
    assert!(matches!(err, GlideError::Cancelled));

    let mut finished_turns = None;
    let mut finished_outcome = None;
    while let Ok(ev) = rx.try_recv() {
        if let TraceEvent::RunFinished { outcome, turns, .. } = ev {
            finished_outcome = Some(outcome);
            finished_turns = Some(turns);
        }
    }
    assert_eq!(
        finished_outcome,
        Some(crate::session::TurnOutcome::Cancelled)
    );
    assert_eq!(finished_turns, Some(2));
}

#[test]
fn window_identity_changed_ignores_tab_title_changes_when_identity_matches() {
    let base = WindowInfo {
        title: "Inbox - Google Chrome".into(),
        bounds: Some(axp_cu::Rect {
            x: 0,
            y: 0,
            width: 1280,
            height: 800,
        }),
        focused: true,
        coord_space: Default::default(),
        window_id: Some("win-42".into()),
        app_name: Some("Google Chrome".into()),
        pid: Some(4242),
        process_start_time_ms: None,
    };

    let tab_switched = WindowInfo {
        title: "Settings - Google Chrome".into(),
        ..base.clone()
    };
    assert!(
        !window_identity_changed(&base, &tab_switched),
        "changing tab title with identical window_id+pid+app_name must not trigger window change"
    );

    let diff_window_id = WindowInfo {
        window_id: Some("win-99".into()),
        ..base.clone()
    };
    assert!(window_identity_changed(&base, &diff_window_id));

    let diff_pid = WindowInfo {
        pid: Some(9999),
        ..base.clone()
    };
    assert!(window_identity_changed(&base, &diff_pid));

    let diff_app = WindowInfo {
        app_name: Some("Firefox".into()),
        ..base.clone()
    };
    assert!(window_identity_changed(&base, &diff_app));
}

#[tokio::test]
async fn await_ask_user_timeout_calls_on_timeout_and_emits_event() {
    use std::sync::atomic::{AtomicBool, Ordering};

    struct HangingAskUser {
        timed_out: Arc<AtomicBool>,
    }

    impl AskUserHandler for HangingAskUser {
        fn ask_user<'a>(
            &'a self,
            _req: &'a AskUserRequest,
        ) -> axp_cu::BoxFuture<'a, GlideResult<AskUserReply>> {
            Box::pin(async {
                tokio::time::sleep(std::time::Duration::from_secs(60)).await;
                Ok(AskUserReply::Cancel)
            })
        }

        fn on_timeout(&self, _id: &str) {
            self.timed_out.store(true, Ordering::SeqCst);
        }
    }

    let timed_out = Arc::new(AtomicBool::new(false));
    let handler = HangingAskUser {
        timed_out: Arc::clone(&timed_out),
    };
    let cfg = RunConfig {
        ask_user_timeout_ms: Some(50),
        ..Default::default()
    };
    let runner = GlideRunner::new(
        DesktopBackend::Demo,
        ProviderSpec::demo(),
        ExecutionMode::Live,
    )
    .with_config(cfg);
    let req = AskUserRequest {
        id: "ask-1-0".to_string(),
        question: "Proceed?".to_string(),
        diagnosis: None,
        turn: 1,
    };
    let mut events = Vec::new();
    let mut cancel_reason = None;
    let res = runner
        .await_ask_user(&handler, &req, 1, None, &mut cancel_reason, &mut |ev| {
            events.push(ev.clone());
        })
        .await;
    assert!(matches!(res, Err(GlideError::Cancelled)));
    assert!(timed_out.load(Ordering::SeqCst));
    assert_eq!(cancel_reason.as_deref(), Some("ask_user_timeout"));
    assert!(events.iter().any(|ev| matches!(
        ev,
        RunEvent::Interrupted { reason } if reason == "ask_user_timeout"
    )));
}

#[tokio::test]
async fn invalid_input_on_hotkey_returns_failed_step_and_recovers() {
    struct InvalidHotkeyMockBackend;

    impl axp_cu::ScreenCapture for InvalidHotkeyMockBackend {
        fn capture_screen(&self) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::Screenshot>> {
            Box::pin(async {
                Ok(axp_cu::Screenshot {
                    bytes: Vec::new(),
                    mime_type: "image/jpeg".to_string(),
                    width: Some(4),
                    height: Some(4),
                })
            })
        }

        fn capture_raw(&self) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<Option<axp_cu::RawFrame>>> {
            Box::pin(async { Ok(None) })
        }
    }

    impl axp_cu::InputInjector for InvalidHotkeyMockBackend {
        fn click(
            &self,
            x: i32,
            y: i32,
            _button: axp_cu::ClickButton,
            _double: bool,
        ) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::ExecResult>> {
            Box::pin(async move {
                Ok(axp_cu::ExecResult {
                    status: "ok".to_string(),
                    output: format!("mock: click ({x}, {y})"),
                    error: String::new(),
                    returncode: 0,
                })
            })
        }

        fn type_text(
            &self,
            _text: &str,
            _press_enter: bool,
        ) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::ExecResult>> {
            Box::pin(async {
                Ok(axp_cu::ExecResult {
                    status: "ok".to_string(),
                    output: "mock: type".to_string(),
                    error: String::new(),
                    returncode: 0,
                })
            })
        }

        fn hotkey(
            &self,
            keys: &[String],
        ) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::ExecResult>> {
            let joined = keys.join("+");
            Box::pin(async move {
                Err(axp_cu::CuError::InvalidInput(format!(
                    "unsupported hotkey: {joined}"
                )))
            })
        }

        fn scroll(
            &self,
            x: i32,
            y: i32,
            clicks: i32,
        ) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::ExecResult>> {
            Box::pin(async move {
                Ok(axp_cu::ExecResult {
                    status: "ok".to_string(),
                    output: format!("mock: scroll {clicks} at ({x}, {y})"),
                    error: String::new(),
                    returncode: 0,
                })
            })
        }
    }

    impl axp_cu::A11yReader for InvalidHotkeyMockBackend {
        fn read_a11y(&self) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::A11ySnapshot>> {
            Box::pin(async {
                Ok(axp_cu::A11ySnapshot {
                    nodes: Vec::new(),
                    truncated: false,
                })
            })
        }
    }

    impl axp_cu::ShellExecutor for InvalidHotkeyMockBackend {
        fn exec_shell(
            &self,
            _command: &str,
        ) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::ExecResult>> {
            Box::pin(async {
                Ok(axp_cu::ExecResult {
                    status: "ok".to_string(),
                    output: String::new(),
                    error: String::new(),
                    returncode: 0,
                })
            })
        }
    }

    impl axp_cu::Clipboard for InvalidHotkeyMockBackend {
        fn read_clipboard(&self) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<Option<String>>> {
            Box::pin(async { Ok(None) })
        }

        fn write_clipboard(&self, _text: &str) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<()>> {
            Box::pin(async { Ok(()) })
        }
    }

    impl axp_cu::WindowManager for InvalidHotkeyMockBackend {
        fn list_windows(&self) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<Vec<axp_cu::WindowInfo>>> {
            Box::pin(async { Ok(Vec::new()) })
        }

        fn focus_window<'a>(
            &'a self,
            _id_or_title: &'a str,
        ) -> axp_cu::BoxFuture<'a, axp_cu::CuResult<axp_cu::WindowInfo>> {
            Box::pin(async { Err(axp_cu::CuError::Unsupported("mock".into())) })
        }
    }

    let mut planners = crate::provider::PlannerRegistry::new();
    planners.register(Arc::new(ScriptedPlanner::new(vec![
        vec![
            Action::Hotkey {
                keys: vec!["Win".to_string()],
            },
            Action::Done {
                summary: "should not run in same batch".to_string(),
            },
        ],
        vec![Action::Done {
            summary: "recovered on turn 2".to_string(),
        }],
    ])));
    let spec = ProviderSpec::parse("scripted:test").expect("valid scripted spec");
    let runner = GlideRunner::with_registries(
        DesktopBackend::Mock(Arc::new(InvalidHotkeyMockBackend)),
        spec,
        ExecutionMode::Live,
        Arc::new(planners),
        Arc::new(crate::voice::VoiceRegistry::with_defaults()),
    )
    .with_config(RunConfig {
        observe_screen: false,
        observe_a11y: false,
        ..RunConfig::default()
    });
    let mut events = Vec::new();
    let outcome = runner
        .run_with_events("open the start menu", |ev| events.push(ev.clone()))
        .await
        .expect("run should recover on turn 2");
    assert_eq!(outcome.done_summary.as_deref(), Some("recovered on turn 2"));
    assert_eq!(outcome.turns, 2);
    assert!(!outcome.steps[0].executed);
}

#[test]
fn mixed_dpi_physical_bounds_uses_physical_origin_when_available() {
    let geom = axp_cu::DisplayGeometry {
        origin_x: 1920,
        origin_y: 0,
        width_pt: 1280,
        height_pt: 720,
        scale_factor: 1.5,
        physical_origin_x: 1920,
        physical_origin_y: 0,
        physical_width: 1920,
        physical_height: 1080,
        ..Default::default()
    };

    let mon = axp_cu::MonitorInfo {
        id: "mon-2".to_string(),
        name: "Secondary".to_string(),
        is_primary: false,
        geometry: geom,
    };

    assert_eq!(
        GlideRunner::monitor_bounds_in_coord_space(&mon, axp_cu::InputCoordSpace::PhysicalPixels,),
        (1920, 0, 1920, 1080)
    );

    let mut fallback_mon = mon;
    fallback_mon.geometry.physical_width = 0;
    fallback_mon.geometry.physical_height = 0;
    assert_eq!(
        GlideRunner::monitor_bounds_in_coord_space(
            &fallback_mon,
            axp_cu::InputCoordSpace::PhysicalPixels,
        ),
        (2880, 0, 1920, 1080)
    );
}

#[test]
fn run_config_default_is_pure_and_deterministic() {
    let cfg = RunConfig::default();
    assert_eq!(cfg.system1_provider, None);
    assert!(!cfg.record_trajectories);
    assert!(cfg.system1.enabled);
    assert_eq!(cfg.action_speed, ActionSpeed::Balanced);
    assert!(!cfg.cdp.enabled);
}

#[test]
fn with_config_disables_and_syncs_system1_unless_custom() {
    let runner = GlideRunner::new(
        DesktopBackend::Demo,
        ProviderSpec::demo(),
        ExecutionMode::DryRun,
    );
    assert!(runner.tiered.is_some());
    assert!(!runner.custom_tiered);

    let mut cfg = RunConfig::default();
    cfg.system1.enabled = false;
    let disabled = runner.with_config(cfg);
    assert!(disabled.tiered.is_none());

    let mut cfg_enabled = RunConfig::default();
    cfg_enabled.system1.enabled = true;
    cfg_enabled.system1.act_threshold = 0.91;
    let resynced = disabled.with_config(cfg_enabled);
    assert!(resynced.tiered.is_some());
    assert!(!resynced.custom_tiered);
    assert!((resynced.config.system1.act_threshold - 0.91).abs() < f32::EPSILON);

    let custom = GlideRunner::new(
        DesktopBackend::Demo,
        ProviderSpec::demo(),
        ExecutionMode::DryRun,
    )
    .with_system1_policy(Arc::new(axp_cu::reactive::LabelMatchPolicy));
    assert!(custom.custom_tiered);
    let kept = custom.with_config(RunConfig::default());
    assert!(kept.tiered.is_some());
    assert!(kept.custom_tiered);
}

struct System1MockBackend {
    nodes: std::sync::Mutex<Vec<axp_cu::A11yNode>>,
    frames: std::sync::Mutex<std::collections::VecDeque<axp_cu::RawFrame>>,
    default_frame: axp_cu::RawFrame,
    clicks: std::sync::Mutex<Vec<(i32, i32)>>,
    typed: std::sync::Mutex<Vec<String>>,
}

impl System1MockBackend {
    fn new(
        nodes: Vec<axp_cu::A11yNode>,
        frames: Vec<axp_cu::RawFrame>,
        default_frame: axp_cu::RawFrame,
    ) -> Self {
        Self {
            nodes: std::sync::Mutex::new(nodes),
            frames: std::sync::Mutex::new(frames.into()),
            default_frame,
            clicks: std::sync::Mutex::new(Vec::new()),
            typed: std::sync::Mutex::new(Vec::new()),
        }
    }
}

fn sized_solid_frame(w: u32, h: u32, val: u8) -> axp_cu::RawFrame {
    axp_cu::RawFrame {
        width: w,
        height: h,
        format: axp_cu::PixelFormat::Rgba8,
        bytes: vec![val; (w * h * 4) as usize],
        display: None,
    }
}

impl axp_cu::ScreenCapture for System1MockBackend {
    fn capture_screen(&self) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::Screenshot>> {
        Box::pin(async {
            Ok(axp_cu::Screenshot {
                bytes: Vec::new(),
                mime_type: "image/jpeg".to_string(),
                width: Some(self.default_frame.width),
                height: Some(self.default_frame.height),
            })
        })
    }

    fn capture_raw(&self) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<Option<axp_cu::RawFrame>>> {
        let next = self
            .frames
            .lock()
            .ok()
            .and_then(|mut q| q.pop_front())
            .unwrap_or_else(|| self.default_frame.clone());
        Box::pin(async move { Ok(Some(next)) })
    }

    fn active_window(&self) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<Option<axp_cu::WindowInfo>>> {
        Box::pin(async { Ok(None) })
    }
}

impl axp_cu::InputInjector for System1MockBackend {
    fn click(
        &self,
        x: i32,
        y: i32,
        _button: axp_cu::ClickButton,
        _double: bool,
    ) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::ExecResult>> {
        if let Ok(mut g) = self.clicks.lock() {
            g.push((x, y));
        }
        Box::pin(async move {
            Ok(axp_cu::ExecResult {
                status: "ok".to_string(),
                output: format!("mock: click ({x}, {y})"),
                error: String::new(),
                returncode: 0,
            })
        })
    }

    fn type_text(
        &self,
        text: &str,
        _press_enter: bool,
    ) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::ExecResult>> {
        let owned = text.to_string();
        if let Ok(mut g) = self.typed.lock() {
            g.push(owned);
        }
        Box::pin(async {
            Ok(axp_cu::ExecResult {
                status: "ok".to_string(),
                output: "mock: type".to_string(),
                error: String::new(),
                returncode: 0,
            })
        })
    }

    fn hotkey(
        &self,
        _keys: &[String],
    ) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::ExecResult>> {
        Box::pin(async {
            Ok(axp_cu::ExecResult {
                status: "ok".to_string(),
                output: "mock: hotkey".to_string(),
                error: String::new(),
                returncode: 0,
            })
        })
    }

    fn scroll(
        &self,
        _x: i32,
        _y: i32,
        _clicks: i32,
    ) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::ExecResult>> {
        Box::pin(async {
            Ok(axp_cu::ExecResult {
                status: "ok".to_string(),
                output: "mock: scroll".to_string(),
                error: String::new(),
                returncode: 0,
            })
        })
    }
}

impl axp_cu::A11yReader for System1MockBackend {
    fn read_a11y(&self) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::A11ySnapshot>> {
        let nodes = self.nodes.lock().map(|g| g.clone()).unwrap_or_default();
        Box::pin(async move {
            Ok(axp_cu::A11ySnapshot {
                nodes,
                truncated: false,
            })
        })
    }
}

impl axp_cu::ShellExecutor for System1MockBackend {
    fn exec_shell(
        &self,
        _command: &str,
    ) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::ExecResult>> {
        Box::pin(async {
            Ok(axp_cu::ExecResult {
                status: "ok".to_string(),
                output: String::new(),
                error: String::new(),
                returncode: 0,
            })
        })
    }
}

impl axp_cu::Clipboard for System1MockBackend {
    fn read_clipboard(&self) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<Option<String>>> {
        Box::pin(async { Ok(None) })
    }

    fn write_clipboard(&self, _text: &str) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<()>> {
        Box::pin(async { Ok(()) })
    }
}

impl axp_cu::WindowManager for System1MockBackend {
    fn list_windows(&self) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<Vec<axp_cu::WindowInfo>>> {
        Box::pin(async { Ok(Vec::new()) })
    }

    fn focus_window<'a>(
        &'a self,
        _id_or_title: &'a str,
    ) -> axp_cu::BoxFuture<'a, axp_cu::CuResult<axp_cu::WindowInfo>> {
        Box::pin(async { Err(axp_cu::CuError::Unsupported("mock".into())) })
    }
}

fn save_button_node(_id: &str, x: i32, y: i32) -> axp_cu::A11yNode {
    axp_cu::A11yNode {
        role: "button".to_string(),
        name: "Save".to_string(),
        text: String::new(),
        x,
        y,
        w: 60,
        h: 30,
        editable: false,
        focused: false,
    }
}

#[tokio::test]
async fn progressive_system1_hit_skips_jpeg_encoding() {
    let backend_impl = Arc::new(System1MockBackend::new(
        vec![save_button_node("btn-save", 10, 10)],
        vec![],
        sized_solid_frame(160, 120, 20),
    ));
    let backend = Arc::new(DesktopBackend::Mock(
        Arc::clone(&backend_impl) as Arc<dyn crate::backend::MockBackend>
    ));
    let mut planners = crate::provider::PlannerRegistry::new();
    planners.register(Arc::new(ScriptedPlanner::new(vec![vec![Action::Done {
        summary: "tier2 finished after fallthrough".into(),
    }]])));
    let runner = GlideRunner::from_shared_backend(
        backend,
        Arc::new(planners),
        Arc::new(crate::voice::VoiceRegistry::new()),
        ProviderSpec::parse("scripted:test").expect("spec"),
        ExecutionMode::Live,
    )
    .with_cached_ocr(None)
    .with_config(RunConfig {
        max_turns: 3,
        observe_screen: true,
        observe_a11y: true,
        progressive_perception: true,
        record_trajectories: false,
        ..RunConfig::default()
    });

    let turn_screens = Arc::new(std::sync::Mutex::new(Vec::new()));
    let turn_screens_cb = Arc::clone(&turn_screens);
    let outcome = runner
        .run_with_events("click Save", move |ev| {
            if let RunEvent::TurnStarted {
                turn, has_screen, ..
            } = ev
            {
                turn_screens_cb
                    .lock()
                    .expect("turn_screens")
                    .push((*turn, *has_screen));
            }
        })
        .await
        .expect("run");

    let screens = turn_screens.lock().expect("turn_screens").clone();
    assert_eq!(outcome.turns, 2);
    assert_eq!(screens, vec![(1, false), (2, true)]);
    assert_eq!(backend_impl.clicks.lock().expect("clicks").len(), 1);
}

#[tokio::test]
async fn progressive_disabled_encodes_screen_before_system1() {
    let backend_impl = Arc::new(System1MockBackend::new(
        vec![save_button_node("btn-save", 10, 10)],
        vec![],
        sized_solid_frame(160, 120, 20),
    ));
    let backend = Arc::new(DesktopBackend::Mock(
        Arc::clone(&backend_impl) as Arc<dyn crate::backend::MockBackend>
    ));
    let mut planners = crate::provider::PlannerRegistry::new();
    planners.register(Arc::new(ScriptedPlanner::new(vec![vec![Action::Done {
        summary: "tier2 finished".into(),
    }]])));
    let runner = GlideRunner::from_shared_backend(
        backend,
        Arc::new(planners),
        Arc::new(crate::voice::VoiceRegistry::new()),
        ProviderSpec::parse("scripted:test").expect("spec"),
        ExecutionMode::Live,
    )
    .with_cached_ocr(None)
    .with_config(RunConfig {
        max_turns: 3,
        observe_screen: true,
        observe_a11y: true,
        progressive_perception: false,
        record_trajectories: false,
        ..RunConfig::default()
    });

    let turn_screens = Arc::new(std::sync::Mutex::new(Vec::new()));
    let turn_screens_cb = Arc::clone(&turn_screens);
    let outcome = runner
        .run_with_events("click Save", move |ev| {
            if let RunEvent::TurnStarted {
                turn, has_screen, ..
            } = ev
            {
                turn_screens_cb
                    .lock()
                    .expect("turn_screens")
                    .push((*turn, *has_screen));
            }
        })
        .await
        .expect("run");

    let screens = turn_screens.lock().expect("turn_screens").clone();
    assert_eq!(outcome.turns, 2);
    assert_eq!(screens, vec![(1, true), (2, true)]);
    assert_eq!(backend_impl.clicks.lock().expect("clicks").len(), 1);
}

#[tokio::test]
async fn tier1_records_dead_end_and_prefilters_on_next_turn() {
    let backend_impl = Arc::new(System1MockBackend::new(
        vec![save_button_node("btn-save", 10, 10)],
        vec![],
        sized_solid_frame(160, 120, 20),
    ));
    let backend = Arc::new(DesktopBackend::Mock(
        Arc::clone(&backend_impl) as Arc<dyn crate::backend::MockBackend>
    ));
    let mut planners = crate::provider::PlannerRegistry::new();
    planners.register(Arc::new(ScriptedPlanner::new(vec![vec![Action::Done {
        summary: "tier2 recovered after dead end".into(),
    }]])));
    let runner = GlideRunner::from_shared_backend(
        backend,
        Arc::new(planners),
        Arc::new(crate::voice::VoiceRegistry::new()),
        ProviderSpec::parse("scripted:test").expect("spec"),
        ExecutionMode::Live,
    )
    .with_cached_ocr(None)
    .with_config(RunConfig {
        max_turns: 3,
        observe_screen: true,
        observe_a11y: true,
        record_trajectories: false,
        ..RunConfig::default()
    });

    let outcome = runner.run("click Save").await.expect("run");
    // Turn 1: Tier-1 clicks Save -> unchanged frame -> NoOp recorded as dead-end.
    // Turn 2: Save is pre-filtered by CompositeSystem1Policy -> escalates to Tier-2 Done.
    assert_eq!(outcome.turns, 2);
    assert_eq!(
        outcome.done_summary.as_deref(),
        Some("tier2 recovered after dead end")
    );
    assert_eq!(backend_impl.clicks.lock().expect("clicks").len(), 1);
}

#[tokio::test]
async fn act_time_drift_emits_trace_and_falls_through_to_tier2_same_turn() {
    // Warmup hub poll and turn 1 observe() each receive the pre-drift frame (10);
    // the act-time drift check receives default_frame (220), triggering DriftDetected
    // deterministically without racing ensure_non_gliderun_focus's active_window() call.
    let pre_drift = sized_solid_frame(160, 120, 10);
    let backend_impl = Arc::new(System1MockBackend::new(
        vec![save_button_node("btn-save", 10, 10)],
        vec![pre_drift.clone(), pre_drift],
        sized_solid_frame(160, 120, 220),
    ));
    let backend = Arc::new(DesktopBackend::Mock(
        Arc::clone(&backend_impl) as Arc<dyn crate::backend::MockBackend>
    ));
    let hub = Arc::new(WarmScreenHub::start_with_intervals(
        Arc::clone(&backend),
        60_000,
        60_000,
        60_000,
    ));
    // Ensure initial hub capture completes before observe_started_at.
    hub.request_refresh();
    for _ in 0..50 {
        if hub.latest().frame.is_some() {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    }
    let mut planners = crate::provider::PlannerRegistry::new();
    planners.register(Arc::new(ScriptedPlanner::new(vec![vec![Action::Done {
        summary: "tier2 handled drift".into(),
    }]])));
    let trace_bus = TraceBus::new(32);
    let mut rx = trace_bus.subscribe();
    let runner = GlideRunner::from_shared_backend(
        backend,
        Arc::new(planners),
        Arc::new(crate::voice::VoiceRegistry::new()),
        ProviderSpec::parse("scripted:test").expect("spec"),
        ExecutionMode::Live,
    )
    .with_cached_ocr(None)
    .with_screen_hub(Arc::clone(&hub))
    .with_trace_bus(trace_bus)
    .with_config(RunConfig {
        max_turns: 2,
        observe_screen: true,
        observe_a11y: true,
        record_trajectories: false,
        ..RunConfig::default()
    });

    let outcome = runner.run("click Save").await.expect("run");
    hub.stop();
    assert_eq!(outcome.turns, 1);
    assert_eq!(outcome.done_summary.as_deref(), Some("tier2 handled drift"));
    assert!(backend_impl.clicks.lock().expect("clicks").is_empty());

    let mut saw_drift = false;
    while let Ok(ev) = rx.try_recv() {
        if matches!(ev, TraceEvent::DriftDetected { turn: 1, .. }) {
            saw_drift = true;
        }
    }
    assert!(saw_drift, "expected TraceEvent::DriftDetected on turn 1");
}

#[tokio::test]
async fn tier1_multi_action_threads_last_post_frame() {
    let f_initial = sized_solid_frame(160, 120, 10);
    let f_after_click = sized_solid_frame(160, 120, 80);
    // compact_a11y_snapshot always assigns a non-empty hex hash id to A11yNodes,
    // so candidates_from_a11y yields "a11y:<hash>" which maps to a single A11ySetValue.
    // Drive a multi-action [Click, Click] sequence via ScriptedPlanner to verify
    // last_post_frame threading across consecutive actions in one turn (TypeText with
    // press_enter: false skips settle when more actions remain in the queue).
    let backend_impl = Arc::new(System1MockBackend::new(
        vec![],
        // observe gets f_initial (10); click #1 settle gets f_after_click (80);
        // click #2 settle also gets f_after_click (80).
        // Because click #2 reuses click #1's post_frame (80) as its pre_frame,
        // click #2 sees patch_changed == Some(false) instead of Some(true).
        vec![f_initial, f_after_click.clone(), f_after_click.clone()],
        f_after_click,
    ));
    let backend = Arc::new(DesktopBackend::Mock(
        Arc::clone(&backend_impl) as Arc<dyn crate::backend::MockBackend>
    ));

    let mut planners = crate::provider::PlannerRegistry::new();
    planners.register(Arc::new(ScriptedPlanner::new(vec![vec![
        Action::Click {
            x: 50,
            y: 24,
            button: "left".to_string(),
            double: false,
            surface: None,
        },
        Action::Click {
            x: 50,
            y: 24,
            button: "left".to_string(),
            double: false,
            surface: None,
        },
        Action::Done {
            summary: "done".into(),
        },
    ]])));
    let trace_bus = TraceBus::new(32);
    let mut rx = trace_bus.subscribe();
    let runner = GlideRunner::from_shared_backend(
        backend,
        Arc::new(planners),
        Arc::new(crate::voice::VoiceRegistry::new()),
        ProviderSpec::parse("scripted:test").expect("spec"),
        ExecutionMode::Live,
    )
    .with_cached_ocr(None)
    .with_trace_bus(trace_bus)
    .with_config(RunConfig {
        max_turns: 2,
        observe_screen: true,
        observe_a11y: false,
        record_trajectories: false,
        ..RunConfig::default()
    });

    let _ = runner.run("click Save twice").await.expect("run");
    assert_eq!(backend_impl.clicks.lock().expect("clicks").len(), 2);

    let mut executed = Vec::new();
    while let Ok(ev) = rx.try_recv() {
        if let TraceEvent::ActionExecuted {
            turn: 1,
            step,
            patch_changed,
            ..
        } = ev
        {
            executed.push((step, patch_changed));
        }
    }
    assert_eq!(executed.len(), 2, "expected two Click actions on turn 1");
    assert_eq!(
        executed[0].1,
        Some(true),
        "first Click should detect 10 -> 80 change"
    );
    assert_eq!(
        executed[1].1,
        Some(false),
        "second Click should reuse first Click's post_frame (80 -> 80 unchanged)"
    );
}

struct RecordingCaptureGuard {
    events: Arc<std::sync::Mutex<Vec<&'static str>>>,
}

impl CaptureVisibilityGuard for RecordingCaptureGuard {
    fn before_observation_capture(&self) -> axp_cu::BoxFuture<'_, ()> {
        let events = Arc::clone(&self.events);
        Box::pin(async move {
            if let Ok(mut g) = events.lock() {
                g.push("before");
            }
        })
    }

    fn after_observation_capture(&self) -> axp_cu::BoxFuture<'_, ()> {
        let events = Arc::clone(&self.events);
        Box::pin(async move {
            if let Ok(mut g) = events.lock() {
                g.push("after");
            }
        })
    }
}

#[test]
fn guide_convert_tier1_maps_coords_to_circle_and_escalates_non_coords() {
    let cand = ActionCandidate {
        id: "c1".into(),
        action: CandidateAction::Click { x: 40.0, y: 25.0 },
        source: CandidateSource::A11y,
        role: Some("button".into()),
        label: Some("Save".into()),
        bbox: Some(axp_cu::reactive::BoundingBox {
            x: 10.0,
            y: 10.0,
            width: 60.0,
            height: 30.0,
        }),
        prior_confidence: 0.9,
    };
    let converted = convert_tier1_for_guide(
        vec![
            Action::Click {
                x: 40,
                y: 25,
                button: "left".into(),
                double: false,
                surface: None,
            },
            Action::Drag {
                from_x: 12,
                from_y: 14,
                to_x: 80,
                to_y: 90,
                button: "left".into(),
                duration_ms: 200,
                from_surface: None,
                to_surface: None,
            },
            Action::Scroll {
                x: 50,
                y: 60,
                clicks: -2,
                surface: None,
            },
        ],
        &cand,
    )
    .expect("coordinate actions convert to annotations");
    assert_eq!(converted.len(), 3);
    for act in &converted {
        assert!(matches!(
            act,
            Action::Annotate {
                shape: AnnotationShape::Circle,
                ..
            }
        ));
    }

    assert!(
        convert_tier1_for_guide(
            vec![Action::TypeText {
                text: "hi".into(),
                press_enter: false,
            }],
            &cand,
        )
        .is_none()
    );
    let a11y_guided = convert_tier1_for_guide(
        vec![Action::A11yInvoke {
            node_id: "n1".into(),
        }],
        &cand,
    )
    .expect("A11yInvoke with bbox should convert to Circle annotation");
    assert!(matches!(
        a11y_guided.as_slice(),
        [Action::Annotate {
            shape: AnnotationShape::Circle,
            ..
        }]
    ));
    let mut cand_no_bbox = cand.clone();
    cand_no_bbox.bbox = None;
    assert!(
        convert_tier1_for_guide(
            vec![Action::A11yInvoke {
                node_id: "n1".into(),
            }],
            &cand_no_bbox,
        )
        .is_none()
    );
}

#[tokio::test]
async fn guide_mode_bypasses_tier0_mutation_and_converts_tier1_click_to_annotate() {
    let backend_impl = Arc::new(System1MockBackend::new(
        vec![save_button_node("btn-save", 10, 10)],
        vec![],
        sized_solid_frame(160, 120, 20),
    ));
    let backend = Arc::new(DesktopBackend::Mock(
        Arc::clone(&backend_impl) as Arc<dyn crate::backend::MockBackend>
    ));
    let mut planners = crate::provider::PlannerRegistry::new();
    planners.register(Arc::new(ScriptedPlanner::new(vec![vec![Action::Done {
        summary: "tier2 guided".into(),
    }]])));
    let runner = GlideRunner::from_shared_backend(
        backend,
        Arc::new(planners),
        Arc::new(crate::voice::VoiceRegistry::new()),
        ProviderSpec::parse("scripted:test").expect("spec"),
        ExecutionMode::Guide,
    )
    .with_cached_ocr(None)
    .with_config(RunConfig {
        max_turns: 2,
        observe_screen: true,
        observe_a11y: true,
        record_trajectories: false,
        ..RunConfig::default()
    });

    let outcome = runner.run("open Settings").await.expect("run");
    assert!(
        backend_impl.clicks.lock().expect("clicks").is_empty(),
        "Guide mode must never inject clicks"
    );
    assert_eq!(outcome.mode, ExecutionMode::Guide);
    assert!(
        outcome
            .steps
            .iter()
            .any(|s| matches!(s.action, Action::Done { .. })),
        "Tier-0 mutating intent 'open Settings' should bypass Tier-0 and reach planner"
    );
}

#[tokio::test]
async fn guide_mode_bounds_replan_and_clears_directive_after_annotate() {
    // Case 1: Active directive bypasses Tier-1; planner emits Click (replan 1/2), then Annotate + Done.
    let backend_impl = Arc::new(System1MockBackend::new(
        vec![save_button_node("btn-save", 10, 10)],
        vec![],
        sized_solid_frame(160, 120, 20),
    ));
    let backend = Arc::new(DesktopBackend::Mock(
        Arc::clone(&backend_impl) as Arc<dyn crate::backend::MockBackend>
    ));
    let mut planners = crate::provider::PlannerRegistry::new();
    planners.register(Arc::new(ScriptedPlanner::new(vec![
        vec![Action::Click {
            x: 40,
            y: 25,
            button: "left".into(),
            double: false,
            surface: None,
        }],
        vec![
            Action::Annotate {
                id: Some("g1".into()),
                shape: AnnotationShape::Circle,
                x: 40,
                y: 25,
                width: None,
                height: None,
                to_x: None,
                to_y: None,
                label: Some("Save".into()),
                step_number: Some(1),
                ttl_ms: Some(5000),
                surface: None,
                to_surface: None,
            },
            Action::Done {
                summary: "guided ok".into(),
            },
        ],
    ])));
    let seeded_state = {
        let mut st = RunState::new("click Save");
        st.active_directive = Some(crate::state::CoachDirective {
            level: RecoveryLevel::L1Nudge,
            reason: "prior".into(),
            constraint: "Use annotate only.".into(),
            bump_thinking: false,
        });
        st
    };
    let trace_bus = TraceBus::new(32);
    let mut rx = trace_bus.subscribe();
    let runner = GlideRunner::from_shared_backend(
        backend,
        Arc::new(planners),
        Arc::new(crate::voice::VoiceRegistry::new()),
        ProviderSpec::parse("scripted:test").expect("spec"),
        ExecutionMode::Guide,
    )
    .with_initial_run_state(seeded_state)
    .with_cached_ocr(None)
    .with_trace_bus(trace_bus)
    .with_config(RunConfig {
        max_turns: 4,
        observe_screen: true,
        observe_a11y: true,
        record_trajectories: false,
        ..RunConfig::default()
    });
    let outcome = runner.run("click Save").await.expect("run succeeds");
    assert_eq!(outcome.turns, 2);
    assert_eq!(outcome.done_summary.as_deref(), Some("guided ok"));
    assert!(backend_impl.clicks.lock().expect("clicks").is_empty());
    let mut saw_guide_replan = false;
    while let Ok(ev) = rx.try_recv() {
        if let TraceEvent::SupervisorDecision { kind, reason, .. } = ev
            && kind == "replan"
            && reason.contains("guide_mutation_forbidden (1/2)")
        {
            saw_guide_replan = true;
        }
    }
    assert!(
        saw_guide_replan,
        "expected Tier-1 bypass via active_directive and GuideMutationForbidden replan (1/2)"
    );

    // Case 2: Planner emits Click repeatedly -> stops after max_guide_replans = 2 (3 attempts total).
    let backend_impl2 = Arc::new(System1MockBackend::new(
        vec![],
        vec![],
        sized_solid_frame(160, 120, 20),
    ));
    let backend2 = Arc::new(DesktopBackend::Mock(
        Arc::clone(&backend_impl2) as Arc<dyn crate::backend::MockBackend>
    ));
    let mut planners2 = crate::provider::PlannerRegistry::new();
    planners2.register(Arc::new(ScriptedPlanner::new(vec![
        vec![Action::Click {
            x: 10,
            y: 10,
            button: "left".into(),
            double: false,
            surface: None,
        }],
        vec![Action::Click {
            x: 10,
            y: 10,
            button: "left".into(),
            double: false,
            surface: None,
        }],
        vec![Action::Click {
            x: 10,
            y: 10,
            button: "left".into(),
            double: false,
            surface: None,
        }],
        vec![Action::Click {
            x: 10,
            y: 10,
            button: "left".into(),
            double: false,
            surface: None,
        }],
    ])));
    let runner2 = GlideRunner::from_shared_backend(
        backend2,
        Arc::new(planners2),
        Arc::new(crate::voice::VoiceRegistry::new()),
        ProviderSpec::parse("scripted:test").expect("spec"),
        ExecutionMode::Guide,
    )
    .with_cached_ocr(None)
    .with_config(RunConfig {
        max_turns: 6,
        observe_screen: true,
        observe_a11y: false,
        record_trajectories: false,
        ..RunConfig::default()
    });
    let bounded = runner2.run("show me").await.expect("bounded abort");
    assert_eq!(
        bounded.turns, 3,
        "expected 2 replans then abort on 3rd attempt"
    );

    // Case 3: Security violation (rm -rf) still aborts immediately with GlideError::Blocked.
    let backend_impl3 = Arc::new(System1MockBackend::new(
        vec![],
        vec![],
        sized_solid_frame(160, 120, 20),
    ));
    let backend3 = Arc::new(DesktopBackend::Mock(
        Arc::clone(&backend_impl3) as Arc<dyn crate::backend::MockBackend>
    ));
    let mut planners3 = crate::provider::PlannerRegistry::new();
    planners3.register(Arc::new(ScriptedPlanner::new(vec![vec![
        Action::TypeText {
            text: "rm -rf /tmp/demo".into(),
            press_enter: true,
        },
    ]])));
    let runner3 = GlideRunner::from_shared_backend(
        backend3,
        Arc::new(planners3),
        Arc::new(crate::voice::VoiceRegistry::new()),
        ProviderSpec::parse("scripted:test").expect("spec"),
        ExecutionMode::Guide,
    )
    .with_cached_ocr(None)
    .with_config(RunConfig {
        max_turns: 3,
        observe_screen: true,
        observe_a11y: false,
        record_trajectories: false,
        ..RunConfig::default()
    });
    let err = runner3.run("wipe temp").await.expect_err("must abort");
    assert!(
        matches!(err, GlideError::Blocked(_)),
        "expected Blocked, got {err:?}"
    );
}

#[tokio::test]
async fn capture_visibility_guard_wraps_direct_observation_capture() {
    let events = Arc::new(std::sync::Mutex::new(Vec::new()));
    let guard = Arc::new(RecordingCaptureGuard {
        events: Arc::clone(&events),
    });
    let backend_impl = Arc::new(System1MockBackend::new(
        vec![],
        vec![],
        sized_solid_frame(160, 120, 20),
    ));
    let backend = Arc::new(DesktopBackend::Mock(
        Arc::clone(&backend_impl) as Arc<dyn crate::backend::MockBackend>
    ));
    let mut planners = crate::provider::PlannerRegistry::new();
    planners.register(Arc::new(ScriptedPlanner::new(vec![vec![Action::Done {
        summary: "ok".into(),
    }]])));
    let runner = GlideRunner::from_shared_backend(
        backend,
        Arc::new(planners),
        Arc::new(crate::voice::VoiceRegistry::new()),
        ProviderSpec::parse("scripted:test").expect("spec"),
        ExecutionMode::Guide,
    )
    .with_capture_guard(guard)
    .with_cached_ocr(None)
    .with_config(RunConfig {
        max_turns: 1,
        observe_screen: true,
        observe_a11y: false,
        record_trajectories: false,
        ..RunConfig::default()
    });
    let _ = runner.run("look at screen").await.expect("run");
    let seq = events.lock().expect("events").clone();
    assert_eq!(seq, vec!["before", "after"]);
}

#[test]
fn action_speed_scales_settle_and_default_drag_duration() {
    assert_eq!(settle_timeout_ms(ActionSpeed::Deliberate, 450), 675);
    assert_eq!(settle_timeout_ms(ActionSpeed::Balanced, 450), 450);
    assert_eq!(settle_timeout_ms(ActionSpeed::Fast, 450), 225);
    assert_eq!(settle_timeout_ms(ActionSpeed::Fast, 60), 50);

    assert_eq!(
        effective_drag_duration_ms(ActionSpeed::Deliberate, 250),
        350
    );
    assert_eq!(effective_drag_duration_ms(ActionSpeed::Balanced, 250), 200);
    assert_eq!(effective_drag_duration_ms(ActionSpeed::Fast, 250), 90);
    assert_eq!(effective_drag_duration_ms(ActionSpeed::Fast, 500), 500);
    assert_eq!(effective_drag_duration_ms(ActionSpeed::Balanced, 10), 50);
    assert_eq!(
        effective_drag_duration_ms(ActionSpeed::Balanced, 5000),
        3000
    );
}

struct ReplanWatchMockBackend {
    window_id: std::sync::atomic::AtomicU64,
    frame_val: std::sync::atomic::AtomicU8,
    mutate_on_click: bool,
}

impl ReplanWatchMockBackend {
    fn new(mutate_on_click: bool) -> Self {
        Self {
            window_id: std::sync::atomic::AtomicU64::new(1),
            frame_val: std::sync::atomic::AtomicU8::new(10),
            mutate_on_click,
        }
    }
}

impl axp_cu::ScreenCapture for ReplanWatchMockBackend {
    fn capture_screen(&self) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::Screenshot>> {
        Box::pin(async {
            Ok(axp_cu::Screenshot {
                bytes: Vec::new(),
                mime_type: "image/jpeg".to_string(),
                width: Some(16),
                height: Some(16),
            })
        })
    }

    fn capture_raw(&self) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<Option<axp_cu::RawFrame>>> {
        let v = self.frame_val.load(Ordering::SeqCst);
        Box::pin(async move { Ok(Some(sized_solid_frame(16, 16, v))) })
    }

    fn active_window(&self) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<Option<axp_cu::WindowInfo>>> {
        let id = self.window_id.load(Ordering::SeqCst);
        Box::pin(async move {
            Ok(Some(axp_cu::WindowInfo {
                window_id: Some(id.to_string()),
                title: format!("win-{id}"),
                app_name: Some("test-app".into()),
                pid: None,
                process_start_time_ms: None,
                bounds: None,
                coord_space: axp_cu::InputCoordSpace::PhysicalPixels,
                focused: true,
            }))
        })
    }
}

impl axp_cu::InputInjector for ReplanWatchMockBackend {
    fn click(
        &self,
        _x: i32,
        _y: i32,
        _button: axp_cu::ClickButton,
        _double: bool,
    ) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::ExecResult>> {
        if self.mutate_on_click {
            // Only mutate frame pixels here: changing active window mid-batch
            // intentionally triggers SupervisorOutcome::FlushBatch in evaluate_step.
            self.frame_val.fetch_add(40, Ordering::SeqCst);
        }
        Box::pin(async {
            Ok(axp_cu::ExecResult {
                status: "ok".to_string(),
                output: "clicked".into(),
                error: String::new(),
                returncode: 0,
            })
        })
    }

    fn type_text(
        &self,
        _text: &str,
        _press_enter: bool,
    ) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::ExecResult>> {
        Box::pin(async {
            Ok(axp_cu::ExecResult {
                status: "ok".to_string(),
                output: "mock: type".to_string(),
                error: String::new(),
                returncode: 0,
            })
        })
    }

    fn hotkey(
        &self,
        _keys: &[String],
    ) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::ExecResult>> {
        Box::pin(async {
            Ok(axp_cu::ExecResult {
                status: "ok".to_string(),
                output: "mock: hotkey".to_string(),
                error: String::new(),
                returncode: 0,
            })
        })
    }

    fn scroll(
        &self,
        _x: i32,
        _y: i32,
        _clicks: i32,
    ) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::ExecResult>> {
        Box::pin(async {
            Ok(axp_cu::ExecResult {
                status: "ok".to_string(),
                output: "mock: scroll".to_string(),
                error: String::new(),
                returncode: 0,
            })
        })
    }
}

impl axp_cu::A11yReader for ReplanWatchMockBackend {
    fn read_a11y(&self) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::A11ySnapshot>> {
        Box::pin(async {
            Ok(axp_cu::A11ySnapshot {
                nodes: Vec::new(),
                truncated: false,
            })
        })
    }
}

impl axp_cu::ShellExecutor for ReplanWatchMockBackend {
    fn exec_shell(
        &self,
        _command: &str,
    ) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::ExecResult>> {
        Box::pin(async {
            Ok(axp_cu::ExecResult {
                status: "ok".to_string(),
                output: String::new(),
                error: String::new(),
                returncode: 0,
            })
        })
    }
}

impl axp_cu::Clipboard for ReplanWatchMockBackend {
    fn read_clipboard(&self) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<Option<String>>> {
        Box::pin(async { Ok(None) })
    }

    fn write_clipboard(&self, _text: &str) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<()>> {
        Box::pin(async { Ok(()) })
    }
}

impl axp_cu::WindowManager for ReplanWatchMockBackend {
    fn list_windows(&self) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<Vec<axp_cu::WindowInfo>>> {
        Box::pin(async { Ok(Vec::new()) })
    }

    fn focus_window<'a>(
        &'a self,
        _id_or_title: &'a str,
    ) -> axp_cu::BoxFuture<'a, axp_cu::CuResult<axp_cu::WindowInfo>> {
        Box::pin(async { Err(axp_cu::CuError::Unsupported("mock".into())) })
    }
}

struct DelayedTurnPlanner {
    idx: std::sync::atomic::AtomicUsize,
    plans: Vec<(u64, Vec<Action>)>,
}

impl DelayedTurnPlanner {
    fn new(plans: Vec<(u64, Vec<Action>)>) -> Self {
        Self {
            idx: std::sync::atomic::AtomicUsize::new(0),
            plans,
        }
    }
}

impl crate::provider::Planner for DelayedTurnPlanner {
    fn id(&self) -> &'static str {
        "delayed"
    }

    fn default_model(&self) -> &str {
        "test"
    }

    fn status(&self) -> ProviderStatus {
        ProviderStatus {
            id: "delayed".into(),
            aliases: vec![],
            default_model: "test".into(),
            available: true,
            source: "test".into(),
            kind: "local".into(),
            detail_hint: None,
        }
    }

    fn plan<'a>(
        &'a self,
        _model: &'a str,
        _ctx: &'a crate::provider::PlanContext,
    ) -> axp_cu::BoxFuture<'a, GlideResult<Vec<Action>>> {
        let i = self.idx.fetch_add(1, Ordering::SeqCst);
        let (delay_ms, actions) = self.plans.get(i).cloned().unwrap_or((0, Vec::new()));
        Box::pin(async move {
            if delay_ms > 0 {
                tokio::time::sleep(std::time::Duration::from_millis(delay_ms)).await;
            }
            Ok(actions)
        })
    }
}

#[tokio::test]
async fn replan_watch_ignores_own_action_mutation() {
    let backend_impl = Arc::new(ReplanWatchMockBackend::new(true));
    let backend = Arc::new(DesktopBackend::Mock(
        Arc::clone(&backend_impl) as Arc<dyn crate::backend::MockBackend>
    ));
    let hub = Arc::new(WarmScreenHub::start_with_intervals(
        Arc::clone(&backend),
        10,
        10,
        axp_cu::DEFAULT_LUMA_THRESHOLD as u64,
    ));
    hub.request_refresh();
    for _ in 0..20 {
        if hub.latest().frame.is_some() {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    }
    let mut planners = crate::provider::PlannerRegistry::new();
    planners.register(Arc::new(ScriptedPlanner::new(vec![vec![
        Action::Click {
            x: 8,
            y: 8,
            button: "left".into(),
            double: false,
            surface: None,
        },
        Action::Done {
            summary: "ok".into(),
        },
    ]])));
    let trace_bus = TraceBus::new(64);
    let mut rx = trace_bus.subscribe();
    let runner = GlideRunner::from_shared_backend(
        backend,
        Arc::new(planners),
        Arc::new(crate::voice::VoiceRegistry::new()),
        ProviderSpec::parse("scripted:test").expect("spec"),
        ExecutionMode::Live,
    )
    .with_cached_ocr(None)
    .with_screen_hub(Arc::clone(&hub))
    .with_trace_bus(trace_bus)
    .with_config(RunConfig {
        max_turns: 2,
        observe_screen: true,
        observe_a11y: false,
        record_trajectories: false,
        ..RunConfig::default()
    });
    let outcome = runner.run("click button").await.expect("run");
    hub.stop();
    assert_eq!(outcome.done_summary.as_deref(), Some("ok"));
    let mut stale_aborts = 0usize;
    while let Ok(ev) = rx.try_recv() {
        if matches!(ev, TraceEvent::StalePlanAborted { .. }) {
            stale_aborts += 1;
        }
    }
    assert_eq!(
        stale_aborts, 0,
        "own action must not trigger StalePlanAborted"
    );
}

#[tokio::test]
async fn replan_watch_aborts_on_external_window_change_and_replans_when_count_zero() {
    let backend_impl = Arc::new(ReplanWatchMockBackend::new(false));
    let backend = Arc::new(DesktopBackend::Mock(
        Arc::clone(&backend_impl) as Arc<dyn crate::backend::MockBackend>
    ));
    let hub = Arc::new(WarmScreenHub::start_with_intervals(
        Arc::clone(&backend),
        10,
        10,
        10,
    ));
    hub.request_refresh();
    for _ in 0..20 {
        if hub.latest().frame.is_some() {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    }
    let mut planners = crate::provider::PlannerRegistry::new();
    planners.register(Arc::new(DelayedTurnPlanner::new(vec![
        (
            200,
            vec![Action::Done {
                summary: "stale".into(),
            }],
        ),
        (
            0,
            vec![Action::Done {
                summary: "replanned".into(),
            }],
        ),
    ])));
    let trace_bus = TraceBus::new(64);
    let mut rx = trace_bus.subscribe();
    let runner = GlideRunner::from_shared_backend(
        backend,
        Arc::new(planners),
        Arc::new(crate::voice::VoiceRegistry::new()),
        ProviderSpec::parse("delayed:test").expect("spec"),
        ExecutionMode::Live,
    )
    .with_cached_ocr(None)
    .with_screen_hub(Arc::clone(&hub))
    .with_trace_bus(trace_bus)
    .with_config(RunConfig {
        max_turns: 3,
        observe_screen: true,
        observe_a11y: false,
        record_trajectories: false,
        ..RunConfig::default()
    });
    let bg = Arc::clone(&backend_impl);
    let flipper = tokio::spawn(async move {
        tokio::time::sleep(std::time::Duration::from_millis(40)).await;
        bg.window_id.store(99, Ordering::SeqCst);
    });
    let outcome = runner.run("wait and act").await.expect("run");
    let _ = flipper.await;
    hub.stop();
    assert_eq!(outcome.done_summary.as_deref(), Some("replanned"));
    let mut saw_stale = false;
    while let Ok(ev) = rx.try_recv() {
        if matches!(
            ev,
            TraceEvent::StalePlanAborted {
                turn: 1,
                actions_executed: 0,
                ..
            }
        ) {
            saw_stale = true;
        }
    }
    assert!(
        saw_stale,
        "expected StalePlanAborted on turn 1 with actions_executed=0"
    );
}

#[tokio::test]
async fn replan_watch_caps_consecutive_stale_aborts() {
    let backend_impl = Arc::new(ReplanWatchMockBackend::new(false));
    let backend = Arc::new(DesktopBackend::Mock(
        Arc::clone(&backend_impl) as Arc<dyn crate::backend::MockBackend>
    ));
    let hub = Arc::new(WarmScreenHub::start_with_intervals(
        Arc::clone(&backend),
        10,
        10,
        10,
    ));
    hub.request_refresh();
    for _ in 0..20 {
        if hub.latest().frame.is_some() {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    }
    let mut planners = crate::provider::PlannerRegistry::new();
    planners.register(Arc::new(DelayedTurnPlanner::new(vec![
        (
            300,
            vec![Action::Done {
                summary: "s1".into(),
            }],
        ),
        (
            300,
            vec![Action::Done {
                summary: "s2".into(),
            }],
        ),
        (
            300,
            vec![Action::Done {
                summary: "s3".into(),
            }],
        ),
        (
            80,
            vec![Action::Done {
                summary: "completed_after_cap".into(),
            }],
        ),
    ])));
    let trace_bus = TraceBus::new(64);
    let mut rx = trace_bus.subscribe();
    let runner = GlideRunner::from_shared_backend(
        backend,
        Arc::new(planners),
        Arc::new(crate::voice::VoiceRegistry::new()),
        ProviderSpec::parse("delayed:test").expect("spec"),
        ExecutionMode::Live,
    )
    .with_cached_ocr(None)
    .with_screen_hub(Arc::clone(&hub))
    .with_trace_bus(trace_bus)
    .with_config(RunConfig {
        max_turns: 6,
        observe_screen: true,
        observe_a11y: false,
        record_trajectories: false,
        ..RunConfig::default()
    });
    let bg = Arc::clone(&backend_impl);
    let stop_flip = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let stop_clone = Arc::clone(&stop_flip);
    let flipper = tokio::spawn(async move {
        while !stop_clone.load(Ordering::Relaxed) {
            tokio::time::sleep(std::time::Duration::from_millis(25)).await;
            bg.window_id.fetch_add(1, Ordering::SeqCst);
        }
    });
    let outcome = runner.run("cap test").await.expect("run");
    stop_flip.store(true, Ordering::Relaxed);
    let _ = flipper.await;
    hub.stop();
    assert_eq!(outcome.done_summary.as_deref(), Some("completed_after_cap"));
    let mut stale_aborts = 0usize;
    while let Ok(ev) = rx.try_recv() {
        if matches!(ev, TraceEvent::StalePlanAborted { .. }) {
            stale_aborts += 1;
        }
    }
    assert_eq!(
        stale_aborts, 3,
        "expected exactly 3 consecutive stale aborts"
    );
}

#[test]
fn translate_action_for_background_window_nonzero_origin() {
    use axp_cu::reactive::{ActionCandidate, BoundingBox, CandidateAction, CandidateSource};
    use axp_cu::{DisplayGeometry, InputCoordSpace};

    let display = DisplayGeometry {
        origin_x: 300,
        origin_y: 200,
        width_pt: 800,
        height_pt: 600,
        physical_origin_x: 300,
        physical_origin_y: 200,
        physical_width: 800,
        physical_height: 600,
        scale_factor: 1.0,
        input_space: InputCoordSpace::LogicalPoints,
    };
    let candidates = vec![ActionCandidate {
        id: "a11y:btn-submit".to_string(),
        action: CandidateAction::Click { x: 390.0, y: 255.0 },
        source: CandidateSource::A11y,
        role: Some("button".to_string()),
        label: Some("Submit".to_string()),
        bbox: Some(BoundingBox {
            x: 350.0,
            y: 240.0,
            width: 80.0,
            height: 30.0,
        }),
        prior_confidence: 1.0,
    }];
    let mut last_editable = None;

    // Window-relative LLM click (80, 55) + origin (300, 200) -> desktop-global (380, 255),
    // which hits bbox (350, 240, 80, 30) -> A11yInvoke("btn-submit").
    let res = translate_action_for_background_window(
        Action::Click {
            x: 80,
            y: 55,
            button: "left".to_string(),
            double: false,
            surface: None,
        },
        ExecutionMode::Live,
        false,
        Some(&display),
        &candidates,
        &mut last_editable,
    );
    assert_eq!(
        res,
        BackgroundActionTranslation::Execute(Action::A11yInvoke {
            node_id: "btn-submit".to_string(),
        })
    );
}

#[test]
fn translate_action_for_background_window_hidpi_logical_points() {
    use axp_cu::reactive::{ActionCandidate, BoundingBox, CandidateAction, CandidateSource};
    use axp_cu::{DisplayGeometry, InputCoordSpace};

    let display = DisplayGeometry {
        origin_x: 300,
        origin_y: 200,
        width_pt: 800,
        height_pt: 600,
        physical_origin_x: 600,
        physical_origin_y: 400,
        physical_width: 1600,
        physical_height: 1200,
        scale_factor: 2.0,
        input_space: InputCoordSpace::LogicalPoints,
    };
    let candidates = vec![ActionCandidate {
        id: "a11y:btn-hidpi".to_string(),
        action: CandidateAction::Click { x: 760.0, y: 510.0 },
        source: CandidateSource::A11y,
        role: Some("button".to_string()),
        label: Some("HiDPI".to_string()),
        bbox: Some(BoundingBox {
            x: 700.0,
            y: 480.0,
            width: 160.0,
            height: 60.0,
        }),
        prior_confidence: 1.0,
    }];
    let mut last_editable = None;

    // Window-relative physical click (160, 110) -> logical (80, 55) + origin (300, 200)
    // = logical (380, 255) -> scaled 2.0x physical (760, 510), hitting bbox (700, 480, 160, 60).
    let res = translate_action_for_background_window(
        Action::Click {
            x: 160,
            y: 110,
            button: "left".to_string(),
            double: false,
            surface: None,
        },
        ExecutionMode::Live,
        false,
        Some(&display),
        &candidates,
        &mut last_editable,
    );
    assert_eq!(
        res,
        BackgroundActionTranslation::Execute(Action::A11yInvoke {
            node_id: "btn-hidpi".to_string(),
        })
    );
}

#[test]
fn translate_action_for_background_window_handles_click_type_and_guide() {
    use axp_cu::reactive::{ActionCandidate, BoundingBox, CandidateAction, CandidateSource};
    use axp_cu::{DisplayGeometry, InputCoordSpace};

    let display = DisplayGeometry {
        origin_x: 100,
        origin_y: 50,
        width_pt: 800,
        height_pt: 600,
        physical_origin_x: 100,
        physical_origin_y: 50,
        physical_width: 800,
        physical_height: 600,
        scale_factor: 1.0,
        input_space: InputCoordSpace::LogicalPoints,
    };
    let candidates = vec![ActionCandidate {
        id: "a11y:node-42".to_string(),
        action: CandidateAction::Click { x: 120.0, y: 70.0 },
        source: CandidateSource::A11y,
        role: Some("textfield".to_string()),
        label: Some("Search".to_string()),
        bbox: Some(BoundingBox {
            x: 110.0,
            y: 60.0,
            width: 100.0,
            height: 30.0,
        }),
        prior_confidence: 1.0,
    }];
    let mut last_editable = None;

    // Left single-click in window-frame (20, 20) -> desktop-global (120, 70) -> A11yInvoke("node-42").
    let res = translate_action_for_background_window(
        Action::Click {
            x: 20,
            y: 20,
            button: "left".to_string(),
            double: false,
            surface: None,
        },
        ExecutionMode::Live,
        false,
        Some(&display),
        &candidates,
        &mut last_editable,
    );
    assert_eq!(
        res,
        BackgroundActionTranslation::Execute(Action::A11yInvoke {
            node_id: "node-42".to_string(),
        })
    );
    assert_eq!(last_editable.as_deref(), Some("node-42"));

    // TypeText without press_enter uses A11ySetValue on last_editable.
    let type_ok = translate_action_for_background_window(
        Action::TypeText {
            text: "hello".to_string(),
            press_enter: false,
        },
        ExecutionMode::Live,
        false,
        Some(&display),
        &candidates,
        &mut last_editable,
    );
    assert_eq!(
        type_ok,
        BackgroundActionTranslation::Execute(Action::A11ySetValue {
            node_id: "node-42".to_string(),
            text: "hello".to_string(),
        })
    );

    // TypeText with press_enter is blocked when allow_focus_fallback == false.
    let type_blocked = translate_action_for_background_window(
        Action::TypeText {
            text: "hello".to_string(),
            press_enter: true,
        },
        ExecutionMode::Live,
        false,
        Some(&display),
        &candidates,
        &mut last_editable,
    );
    assert!(matches!(
        type_blocked,
        BackgroundActionTranslation::Blocked { .. }
    ));

    // Double click & right click are blocked when allow_focus_fallback == false.
    let dbl_blocked = translate_action_for_background_window(
        Action::Click {
            x: 20,
            y: 20,
            button: "left".to_string(),
            double: true,
            surface: None,
        },
        ExecutionMode::Live,
        false,
        Some(&display),
        &candidates,
        &mut last_editable,
    );
    assert!(matches!(
        dbl_blocked,
        BackgroundActionTranslation::Blocked { .. }
    ));

    let right_blocked = translate_action_for_background_window(
        Action::Click {
            x: 20,
            y: 20,
            button: "right".to_string(),
            double: false,
            surface: None,
        },
        ExecutionMode::Live,
        false,
        Some(&display),
        &candidates,
        &mut last_editable,
    );
    assert!(matches!(
        right_blocked,
        BackgroundActionTranslation::Blocked { .. }
    ));

    // Guide mode converts Click into desktop-global Annotate.
    let guide = translate_action_for_background_window(
        Action::Click {
            x: 20,
            y: 20,
            button: "left".to_string(),
            double: false,
            surface: None,
        },
        ExecutionMode::Guide,
        false,
        Some(&display),
        &candidates,
        &mut last_editable,
    );
    assert!(matches!(
        guide,
        BackgroundActionTranslation::Execute(Action::Annotate { x: 120, y: 70, .. })
    ));
}

#[tokio::test]
async fn verify_pinned_window_checks_id_format_close_and_pid_reuse() {
    struct WindowListMockBackend {
        windows: Vec<WindowInfo>,
    }

    impl axp_cu::ScreenCapture for WindowListMockBackend {
        fn capture_screen(&self) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::Screenshot>> {
            Box::pin(async {
                Ok(axp_cu::Screenshot {
                    bytes: Vec::new(),
                    mime_type: "image/jpeg".to_string(),
                    width: Some(4),
                    height: Some(4),
                })
            })
        }

        fn capture_raw(&self) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<Option<axp_cu::RawFrame>>> {
            Box::pin(async { Ok(None) })
        }
    }

    impl axp_cu::InputInjector for WindowListMockBackend {
        fn click(
            &self,
            _x: i32,
            _y: i32,
            _button: axp_cu::ClickButton,
            _double: bool,
        ) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::ExecResult>> {
            Box::pin(async {
                Ok(axp_cu::ExecResult {
                    status: "ok".to_string(),
                    output: String::new(),
                    error: String::new(),
                    returncode: 0,
                })
            })
        }

        fn type_text(
            &self,
            _text: &str,
            _press_enter: bool,
        ) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::ExecResult>> {
            Box::pin(async {
                Ok(axp_cu::ExecResult {
                    status: "ok".to_string(),
                    output: String::new(),
                    error: String::new(),
                    returncode: 0,
                })
            })
        }

        fn hotkey(
            &self,
            _keys: &[String],
        ) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::ExecResult>> {
            Box::pin(async {
                Ok(axp_cu::ExecResult {
                    status: "ok".to_string(),
                    output: String::new(),
                    error: String::new(),
                    returncode: 0,
                })
            })
        }

        fn scroll(
            &self,
            _x: i32,
            _y: i32,
            _clicks: i32,
        ) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::ExecResult>> {
            Box::pin(async {
                Ok(axp_cu::ExecResult {
                    status: "ok".to_string(),
                    output: String::new(),
                    error: String::new(),
                    returncode: 0,
                })
            })
        }
    }

    impl axp_cu::A11yReader for WindowListMockBackend {
        fn read_a11y(&self) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::A11ySnapshot>> {
            Box::pin(async {
                Ok(axp_cu::A11ySnapshot {
                    nodes: Vec::new(),
                    truncated: false,
                })
            })
        }
    }

    impl axp_cu::ShellExecutor for WindowListMockBackend {
        fn exec_shell(
            &self,
            _command: &str,
        ) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::ExecResult>> {
            Box::pin(async {
                Ok(axp_cu::ExecResult {
                    status: "ok".to_string(),
                    output: String::new(),
                    error: String::new(),
                    returncode: 0,
                })
            })
        }
    }

    impl axp_cu::Clipboard for WindowListMockBackend {
        fn read_clipboard(&self) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<Option<String>>> {
            Box::pin(async { Ok(None) })
        }

        fn write_clipboard(&self, _text: &str) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<()>> {
            Box::pin(async { Ok(()) })
        }
    }

    impl axp_cu::WindowManager for WindowListMockBackend {
        fn list_windows(&self) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<Vec<axp_cu::WindowInfo>>> {
            let windows = self.windows.clone();
            Box::pin(async move { Ok(windows) })
        }

        fn focus_window<'a>(
            &'a self,
            _id_or_title: &'a str,
        ) -> axp_cu::BoxFuture<'a, axp_cu::CuResult<axp_cu::WindowInfo>> {
            Box::pin(async { Err(axp_cu::CuError::Unsupported("mock".into())) })
        }
    }

    let win = WindowInfo {
        title: "Pinned".into(),
        bounds: None,
        focused: false,
        coord_space: Default::default(),
        window_id: Some("0x10".into()),
        app_name: Some("App".into()),
        pid: Some(4242),
        process_start_time_ms: Some(1_700_000_000_000),
    };
    let backend = DesktopBackend::Mock(Arc::new(WindowListMockBackend {
        windows: vec![win.clone()],
    }));

    // Valid exact match.
    let scope_exact = ExecutionScope::BackgroundWindow {
        window_id: "0x10".into(),
        pid: 4242,
        process_start_time_ms: Some(1_700_000_000_000),
        allow_focus_fallback: false,
    };
    let matched = verify_pinned_window(&backend, &scope_exact)
        .await
        .expect("exact match succeeds");
    assert_eq!(
        matched.as_ref().and_then(|w| w.window_id.as_deref()),
        Some("0x10")
    );

    // Hex/dec ID equivalence match ("16" == "0x10").
    let scope_dec = ExecutionScope::BackgroundWindow {
        window_id: "16".into(),
        pid: 4242,
        process_start_time_ms: Some(1_700_000_000_000),
        allow_focus_fallback: false,
    };
    let matched_dec = verify_pinned_window(&backend, &scope_dec)
        .await
        .expect("hex/dec match succeeds");
    assert_eq!(matched_dec.as_ref().and_then(|w| w.pid), Some(4242));

    // Window closed.
    let empty_backend = DesktopBackend::Mock(Arc::new(WindowListMockBackend { windows: vec![] }));
    let err_closed = verify_pinned_window(&empty_backend, &scope_exact)
        .await
        .expect_err("closed window must fail");
    assert!(err_closed.to_string().contains("no longer present"));

    // PID reuse (process_start_time_ms mismatch).
    let scope_reused = ExecutionScope::BackgroundWindow {
        window_id: "0x10".into(),
        pid: 4242,
        process_start_time_ms: Some(1_700_000_999_999),
        allow_focus_fallback: false,
    };
    let err_reuse = verify_pinned_window(&backend, &scope_reused)
        .await
        .expect_err("process_start_time_ms mismatch must fail");
    assert!(
        err_reuse
            .to_string()
            .contains("process_start_time_ms mismatch")
    );
}

#[tokio::test]
async fn demo_backend_background_window_scope_and_capture() {
    let backend = DesktopBackend::Demo;
    let resolved = resolve_background_window_scope(&backend, "nonexistent", false).await;
    assert!(resolved.is_err());
    let ok_scope = resolve_background_window_scope(&backend, "demo-win-1", false).await;
    assert!(ok_scope.is_ok());
    let cap = backend.capture_window("demo-win-1").await;
    assert!(cap.is_ok());
    let a11y = backend.read_a11y_for_window("demo-win-1").await;
    assert!(a11y.is_ok());
}

#[test]
fn normalize_scope_and_monitor_deduplicates_monitors_and_windows() {
    let (scope, mid) = normalize_scope_and_monitor(
        ExecutionScope::Monitors {
            monitor_ids: vec!["m1".into(), "m1".into(), " ".into()],
        },
        None,
    );
    assert_eq!(
        scope,
        ExecutionScope::Monitor {
            monitor_id: "m1".into()
        }
    );
    assert_eq!(mid.as_deref(), Some("m1"));

    let (scope, mid) = normalize_scope_and_monitor(
        ExecutionScope::Monitors {
            monitor_ids: vec!["m2".into(), "m1".into(), "m2".into()],
        },
        None,
    );
    assert_eq!(
        scope,
        ExecutionScope::Monitors {
            monitor_ids: vec!["m2".into(), "m1".into()],
        }
    );
    assert!(mid.is_none());

    let (scope, _) = normalize_scope_and_monitor(
        ExecutionScope::Windows {
            windows: vec![
                PinnedWindowTarget {
                    window_id: "w1".into(),
                    pid: 100,
                    process_start_time_ms: None,
                },
                PinnedWindowTarget {
                    window_id: "W1".into(),
                    pid: 100,
                    process_start_time_ms: None,
                },
            ],
            allow_focus_fallback: true,
        },
        None,
    );
    assert_eq!(
        scope,
        ExecutionScope::BackgroundWindow {
            window_id: "w1".into(),
            pid: 100,
            process_start_time_ms: None,
            allow_focus_fallback: true,
        }
    );

    let (scope, _) = normalize_scope_and_monitor(
        ExecutionScope::Windows {
            windows: vec![],
            allow_focus_fallback: false,
        },
        None,
    );
    assert_eq!(scope, ExecutionScope::FullDesktop);
}

#[test]
fn multi_window_scope_accurately_clicks_and_switches_between_two_programs() {
    use crate::perception::{
        MultiSurfaceEntry, MultiSurfaceLayout, SurfaceKind, translate_action_from_multi_surface,
    };

    // Window 1 on Left Monitor (1920x1080 at origin 0,0)
    // Window 2 on Right Monitor (2560x1440 at origin 1920,0)
    let make_win = |id: &str, title: &str, x: i32, y: i32, w: u32, h: u32| axp_cu::WindowInfo {
        window_id: Some(id.to_string()),
        title: title.to_string(),
        app_name: Some(title.to_string()),
        pid: Some(100),
        process_start_time_ms: None,
        bounds: Some(axp_cu::Rect {
            x,
            y,
            width: w,
            height: h,
        }),
        coord_space: axp_cu::InputCoordSpace::LogicalPoints,
        focused: false,
    };
    let make_geom = |x: i32, y: i32, w: u32, h: u32| axp_cu::DisplayGeometry {
        origin_x: x,
        origin_y: y,
        width_pt: w,
        height_pt: h,
        scale_factor: 1.0,
        physical_origin_x: x,
        physical_origin_y: y,
        physical_width: w,
        physical_height: h,
        input_space: axp_cu::InputCoordSpace::LogicalPoints,
    };
    let entry_w1 = MultiSurfaceEntry {
        alias: "window_1".to_string(),
        os_id: "win-alpha".to_string(),
        kind: SurfaceKind::Window {
            window: make_win("win-alpha", "Alpha App", 0, 0, 1920, 1080),
            frame_display: Some(make_geom(0, 0, 1920, 1080)),
            monitor_label: Some("Display 1 (Left)".to_string()),
        },
        image_width: 1920,
        image_height: 1080,
        is_active: true,
    };
    let entry_w2 = MultiSurfaceEntry {
        alias: "window_2".to_string(),
        os_id: "win-beta".to_string(),
        kind: SurfaceKind::Window {
            window: make_win("win-beta", "Beta App", 1920, 0, 2560, 1440),
            frame_display: Some(make_geom(1920, 0, 2560, 1440)),
            monitor_label: Some("Display 2 (Right)".to_string()),
        },
        image_width: 2560,
        image_height: 1440,
        is_active: false,
    };
    let layout = MultiSurfaceLayout {
        entries: vec![entry_w1, entry_w2],
        coord_space: axp_cu::InputCoordSpace::LogicalPoints,
    };
    let mut last_acted_surface_id: Option<String> = None;

    // Turn 1: click inside window_1 (default primary surface)
    let a1 = Action::Click {
        x: 100,
        y: 200,
        button: "left".to_string(),
        double: false,
        surface: Some("window_1".to_string()),
    };
    if let Some(sref) = extract_action_surface_ref(&a1)
        && let Some(entry) = layout.resolve(Some(sref))
    {
        last_acted_surface_id = Some(entry.os_id.clone());
    }
    let t1 = translate_action_from_multi_surface(&layout, a1);
    assert_eq!(
        t1,
        Action::Click {
            x: 100,
            y: 200,
            button: "left".to_string(),
            double: false,
            surface: None,
        }
    );
    assert_eq!(last_acted_surface_id.as_deref(), Some("win-alpha"));

    // Turn 2: switch to window_2 on Right Monitor (x offset = 1920)
    let a2 = Action::Click {
        x: 300,
        y: 400,
        button: "left".to_string(),
        double: false,
        surface: Some("window_2".to_string()),
    };
    if let Some(sref) = extract_action_surface_ref(&a2)
        && let Some(entry) = layout.resolve(Some(sref))
    {
        last_acted_surface_id = Some(entry.os_id.clone());
    }
    let t2 = translate_action_from_multi_surface(&layout, a2);
    assert_eq!(
        t2,
        Action::Click {
            x: 2220,
            y: 400,
            button: "left".to_string(),
            double: false,
            surface: None,
        }
    );
    assert_eq!(last_acted_surface_id.as_deref(), Some("win-beta"));

    // Turn 3: switch back to window_1 on Left Monitor
    let a3 = Action::Click {
        x: 50,
        y: 75,
        button: "left".to_string(),
        double: false,
        surface: Some("window_1".to_string()),
    };
    if let Some(sref) = extract_action_surface_ref(&a3)
        && let Some(entry) = layout.resolve(Some(sref))
    {
        last_acted_surface_id = Some(entry.os_id.clone());
    }
    let t3 = translate_action_from_multi_surface(&layout, a3);
    assert_eq!(
        t3,
        Action::Click {
            x: 50,
            y: 75,
            button: "left".to_string(),
            double: false,
            surface: None,
        }
    );
    assert_eq!(last_acted_surface_id.as_deref(), Some("win-alpha"));
}

#[test]
fn unit35a_single_monitor_annotate_secondary_and_negative_origin() {
    let make_annotate = |x, y, to_x, to_y| Action::Annotate {
        id: None,
        shape: crate::action::AnnotationShape::Highlight,
        x,
        y,
        width: Some(40),
        height: Some(20),
        to_x,
        to_y,
        label: None,
        step_number: None,
        ttl_ms: None,
        surface: None,
        to_surface: None,
    };

    // Case 1: Secondary monitor at +1920, 1.0x, native & downscaled 1280x720
    let mon_pos = axp_cu::MonitorInfo {
        id: "2".to_string(),
        name: "Secondary".to_string(),
        is_primary: false,
        geometry: axp_cu::DisplayGeometry {
            origin_x: 1920,
            origin_y: 0,
            width_pt: 1920,
            height_pt: 1080,
            scale_factor: 1.0,
            physical_origin_x: 1920,
            physical_origin_y: 0,
            physical_width: 1920,
            physical_height: 1080,
            input_space: axp_cu::InputCoordSpace::PhysicalPixels,
        },
    };
    let tf_pos = CoordTransform::new(Some(mon_pos.geometry), (1920, 1080));

    if let Action::Annotate {
        x,
        y,
        surface,
        to_surface,
        ..
    } = translate_single_monitor_annotate(
        make_annotate(900, 300, Some(1000), Some(400)),
        &mon_pos,
        1920,
        1080,
    ) {
        assert_eq!(surface.as_deref(), Some("monitor:2"));
        assert_eq!(to_surface.as_deref(), Some("monitor:2"));
        assert_eq!((x, y), (2820, 300));
        let (lx, ly) = tf_pos
            .input_to_overlay_logical(x, y, &mon_pos)
            .expect("overlay logical on mon_pos");
        assert!((lx - 900.0).abs() < 1.0 && (ly - 300.0).abs() < 1.0);
    } else {
        panic!("expected Annotate");
    }

    if let Action::Annotate { x, y, surface, .. } =
        translate_single_monitor_annotate(make_annotate(600, 200, None, None), &mon_pos, 1280, 720)
    {
        assert_eq!(surface.as_deref(), Some("monitor:2"));
        assert_eq!((x, y), (2820, 300));
        let (lx, ly) = tf_pos
            .input_to_overlay_logical(x, y, &mon_pos)
            .expect("overlay logical on mon_pos downscaled");
        assert!((lx - 900.0).abs() < 1.5 && (ly - 300.0).abs() < 1.5);
    } else {
        panic!("expected Annotate");
    }

    // Case 2: Negative-origin monitor at -1920, 1.25x, native & downscaled 1280x720
    let mon_neg = axp_cu::MonitorInfo {
        id: "2".to_string(),
        name: "Left".to_string(),
        is_primary: false,
        geometry: axp_cu::DisplayGeometry {
            origin_x: -1536,
            origin_y: 0,
            width_pt: 1536,
            height_pt: 864,
            scale_factor: 1.25,
            physical_origin_x: -1920,
            physical_origin_y: 0,
            physical_width: 1920,
            physical_height: 1080,
            input_space: axp_cu::InputCoordSpace::PhysicalPixels,
        },
    };
    let tf_neg = CoordTransform::new(Some(mon_neg.geometry), (1920, 1080));

    if let Action::Annotate { x, y, surface, .. } =
        translate_single_monitor_annotate(make_annotate(900, 300, None, None), &mon_neg, 1920, 1080)
    {
        assert_eq!(surface.as_deref(), Some("monitor:2"));
        let (lx, ly) = tf_neg
            .input_to_overlay_logical(x, y, &mon_neg)
            .expect("overlay logical on mon_neg");
        assert!((lx - 720.0).abs() < 2.0 && (ly - 240.0).abs() < 2.0);
    } else {
        panic!("expected Annotate");
    }

    if let Action::Annotate { x, y, surface, .. } =
        translate_single_monitor_annotate(make_annotate(600, 200, None, None), &mon_neg, 1280, 720)
    {
        assert_eq!(surface.as_deref(), Some("monitor:2"));
        let (lx, ly) = tf_neg
            .input_to_overlay_logical(x, y, &mon_neg)
            .expect("overlay logical on mon_neg downscaled");
        assert!((lx - 720.0).abs() < 2.0 && (ly - 240.0).abs() < 2.0);
    } else {
        panic!("expected Annotate");
    }
}

#[test]
fn unit35a_composite_and_multi_surface_preserve_monitor_surface() {
    let mon1 = axp_cu::MonitorInfo {
        id: "1".to_string(),
        name: "Primary".to_string(),
        is_primary: true,
        geometry: axp_cu::DisplayGeometry {
            origin_x: 0,
            origin_y: 0,
            width_pt: 1920,
            height_pt: 1080,
            scale_factor: 1.0,
            physical_origin_x: 0,
            physical_origin_y: 0,
            physical_width: 1920,
            physical_height: 1080,
            input_space: axp_cu::InputCoordSpace::PhysicalPixels,
        },
    };
    let mon2 = axp_cu::MonitorInfo {
        id: "2".to_string(),
        name: "Secondary".to_string(),
        is_primary: false,
        geometry: axp_cu::DisplayGeometry {
            origin_x: 1920,
            origin_y: 0,
            width_pt: 1920,
            height_pt: 1080,
            scale_factor: 1.0,
            physical_origin_x: 1920,
            physical_origin_y: 0,
            physical_width: 1920,
            physical_height: 1080,
            input_space: axp_cu::InputCoordSpace::PhysicalPixels,
        },
    };
    let comp = CompositeMonitorLayout {
        placements: vec![crate::perception::CompositeMonitorPlacement {
            monitor: mon2.clone(),
            dst_x: 0,
            dst_y: 0,
            dst_w: 1920,
            dst_h: 1080,
            scale_x: 1.0,
            scale_y: 1.0,
        }],
        virtual_origin_x: 1920,
        virtual_origin_y: 0,
        composite_width: 1920,
        composite_height: 1080,
    };
    let ann = Action::Annotate {
        id: None,
        shape: crate::action::AnnotationShape::Highlight,
        x: 100,
        y: 100,
        width: None,
        height: None,
        to_x: None,
        to_y: None,
        label: None,
        step_number: None,
        ttl_ms: None,
        surface: Some("monitor_2".to_string()),
        to_surface: None,
    };
    if let Action::Annotate { surface, .. } = comp.composite_annotate_to_desktop_input(&ann) {
        assert_eq!(surface.as_deref(), Some("monitor:2"));
    } else {
        panic!("expected Annotate");
    }

    let msl = MultiSurfaceLayout {
        entries: vec![
            MultiSurfaceEntry {
                alias: "monitor_1".to_string(),
                os_id: "1".to_string(),
                kind: SurfaceKind::Monitor(mon1),
                image_width: 1920,
                image_height: 1080,
                is_active: true,
            },
            MultiSurfaceEntry {
                alias: "monitor_2".to_string(),
                os_id: "2".to_string(),
                kind: SurfaceKind::Monitor(mon2),
                image_width: 1920,
                image_height: 1080,
                is_active: false,
            },
        ],
        coord_space: axp_cu::InputCoordSpace::PhysicalPixels,
    };
    if let Action::Annotate { surface, .. } =
        crate::perception::translate_action_from_multi_surface(&msl, ann)
    {
        assert_eq!(surface.as_deref(), Some("monitor:2"));
    } else {
        panic!("expected Annotate");
    }
}

struct MultiMonitorMockBackend {
    monitors: Vec<axp_cu::MonitorInfo>,
    active_win: Option<WindowInfo>,
    a11y_snapshot: A11ySnapshot,
    frame_fill: u8,
    a11y_calls: AtomicUsize,
    focused_calls: AtomicUsize,
}

impl MultiMonitorMockBackend {
    fn frame_for(&self, mon: &axp_cu::MonitorInfo) -> axp_cu::RawFrame {
        let w = mon.geometry.physical_width;
        let h = mon.geometry.physical_height;
        axp_cu::RawFrame {
            width: w,
            height: h,
            format: axp_cu::PixelFormat::Rgba8,
            bytes: vec![self.frame_fill; (w * h * 4) as usize],
            display: Some(mon.geometry),
        }
    }
}

impl axp_cu::ScreenCapture for MultiMonitorMockBackend {
    fn capture_screen(&self) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::Screenshot>> {
        Box::pin(async {
            Ok(axp_cu::Screenshot {
                bytes: Vec::new(),
                mime_type: "image/jpeg".to_string(),
                width: Some(200),
                height: Some(100),
            })
        })
    }

    fn capture_raw(&self) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<Option<axp_cu::RawFrame>>> {
        let frame = self.monitors.first().map(|m| self.frame_for(m));
        Box::pin(async move { Ok(frame) })
    }

    fn list_monitors(&self) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<Vec<axp_cu::MonitorInfo>>> {
        let mons = self.monitors.clone();
        Box::pin(async move { Ok(mons) })
    }

    fn capture_monitor<'a>(
        &'a self,
        _monitor_id: &'a str,
    ) -> axp_cu::BoxFuture<'a, axp_cu::CuResult<axp_cu::Screenshot>> {
        self.capture_screen()
    }

    fn active_window(&self) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<Option<WindowInfo>>> {
        let win = self.active_win.clone();
        Box::pin(async move { Ok(win) })
    }

    fn capture_monitor_raw<'a>(
        &'a self,
        monitor_id: &'a str,
    ) -> axp_cu::BoxFuture<'a, axp_cu::CuResult<Option<axp_cu::RawFrame>>> {
        let frame = self
            .monitors
            .iter()
            .find(|m| m.id == monitor_id)
            .map(|m| self.frame_for(m));
        Box::pin(async move { Ok(frame) })
    }
}

impl axp_cu::InputInjector for MultiMonitorMockBackend {
    fn click(
        &self,
        x: i32,
        y: i32,
        _button: axp_cu::ClickButton,
        _double: bool,
    ) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::ExecResult>> {
        Box::pin(async move {
            Ok(axp_cu::ExecResult {
                status: "ok".to_string(),
                output: format!("mock: click ({x}, {y})"),
                error: String::new(),
                returncode: 0,
            })
        })
    }

    fn type_text(
        &self,
        _text: &str,
        _press_enter: bool,
    ) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::ExecResult>> {
        Box::pin(async {
            Ok(axp_cu::ExecResult {
                status: "ok".to_string(),
                output: String::new(),
                error: String::new(),
                returncode: 0,
            })
        })
    }

    fn hotkey(
        &self,
        _keys: &[String],
    ) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::ExecResult>> {
        Box::pin(async {
            Ok(axp_cu::ExecResult {
                status: "ok".to_string(),
                output: String::new(),
                error: String::new(),
                returncode: 0,
            })
        })
    }

    fn scroll(
        &self,
        _x: i32,
        _y: i32,
        _clicks: i32,
    ) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::ExecResult>> {
        Box::pin(async {
            Ok(axp_cu::ExecResult {
                status: "ok".to_string(),
                output: String::new(),
                error: String::new(),
                returncode: 0,
            })
        })
    }
}

impl axp_cu::A11yReader for MultiMonitorMockBackend {
    fn read_a11y(&self) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<A11ySnapshot>> {
        self.a11y_calls.fetch_add(1, Ordering::Relaxed);
        let snap = self.a11y_snapshot.clone();
        Box::pin(async move { Ok(snap) })
    }

    fn focused_node(&self) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<Option<axp_cu::A11yNode>>> {
        self.focused_calls.fetch_add(1, Ordering::Relaxed);
        let node = self.a11y_snapshot.focused_node().cloned();
        Box::pin(async move { Ok(node) })
    }
}

impl axp_cu::ShellExecutor for MultiMonitorMockBackend {
    fn exec_shell(
        &self,
        _command: &str,
    ) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::ExecResult>> {
        Box::pin(async {
            Ok(axp_cu::ExecResult {
                status: "ok".to_string(),
                output: String::new(),
                error: String::new(),
                returncode: 0,
            })
        })
    }
}

impl axp_cu::Clipboard for MultiMonitorMockBackend {
    fn read_clipboard(&self) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<Option<String>>> {
        Box::pin(async { Ok(None) })
    }

    fn write_clipboard(&self, _text: &str) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<()>> {
        Box::pin(async { Ok(()) })
    }
}

impl axp_cu::WindowManager for MultiMonitorMockBackend {
    fn list_windows(&self) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<Vec<WindowInfo>>> {
        let wins = self.active_win.clone().into_iter().collect();
        Box::pin(async move { Ok(wins) })
    }

    fn focus_window<'a>(
        &'a self,
        _id_or_title: &'a str,
    ) -> axp_cu::BoxFuture<'a, axp_cu::CuResult<WindowInfo>> {
        Box::pin(async { Err(axp_cu::CuError::Unsupported("mock".into())) })
    }
}

fn test_dual_monitors() -> (axp_cu::MonitorInfo, axp_cu::MonitorInfo) {
    let primary = axp_cu::MonitorInfo {
        id: "mon-primary".into(),
        name: "Primary".into(),
        is_primary: true,
        geometry: axp_cu::DisplayGeometry {
            origin_x: 0,
            origin_y: 0,
            width_pt: 200,
            height_pt: 100,
            physical_origin_x: 0,
            physical_origin_y: 0,
            physical_width: 200,
            physical_height: 100,
            scale_factor: 1.0,
            input_space: axp_cu::InputCoordSpace::LogicalPoints,
        },
    };
    let left = axp_cu::MonitorInfo {
        id: "mon-left".into(),
        name: "Left".into(),
        is_primary: false,
        geometry: axp_cu::DisplayGeometry {
            origin_x: -200,
            origin_y: 0,
            width_pt: 200,
            height_pt: 100,
            physical_origin_x: -200,
            physical_origin_y: 0,
            physical_width: 200,
            physical_height: 100,
            scale_factor: 1.0,
            input_space: axp_cu::InputCoordSpace::LogicalPoints,
        },
    };
    (primary, left)
}

#[tokio::test]
async fn test_observe_multi_monitors_reads_a11y_and_does_not_fail_closed_on_clean_screen() {
    let (primary, left) = test_dual_monitors();
    let backend_impl = Arc::new(MultiMonitorMockBackend {
        monitors: vec![primary, left],
        active_win: Some(WindowInfo {
            title: "Notes".into(),
            bounds: Some(axp_cu::Rect {
                x: 20,
                y: 10,
                width: 140,
                height: 80,
            }),
            focused: true,
            coord_space: axp_cu::InputCoordSpace::LogicalPoints,
            window_id: Some("w1".into()),
            app_name: Some("Notes".into()),
            pid: Some(10),
            process_start_time_ms: None,
        }),
        a11y_snapshot: A11ySnapshot {
            nodes: vec![axp_cu::A11yNode {
                role: "button".into(),
                name: "Save".into(),
                text: String::new(),
                x: 40,
                y: 20,
                w: 60,
                h: 24,
                editable: false,
                focused: false,
            }],
            truncated: false,
        },
        frame_fill: 240,
        a11y_calls: AtomicUsize::new(0),
        focused_calls: AtomicUsize::new(0),
    });
    let trace_bus = TraceBus::new(64);
    let mut rx = trace_bus.subscribe();
    for mode in [
        crate::config::AllDisplaysMode::Foveated,
        crate::config::AllDisplaysMode::StitchedComposite,
    ] {
        let mut planners = PlannerRegistry::new();
        planners.register(Arc::new(ScriptedPlanner::new(vec![vec![Action::Done {
            summary: "ok".into(),
        }]])));
        let calls_before = backend_impl.a11y_calls.load(Ordering::Relaxed);
        let runner = GlideRunner::with_registries(
            DesktopBackend::Mock(Arc::clone(&backend_impl) as Arc<dyn crate::backend::MockBackend>),
            ProviderSpec::parse("scripted:test").unwrap(),
            ExecutionMode::Live,
            Arc::new(planners),
            Arc::new(VoiceRegistry::new()),
        )
        .with_config(RunConfig {
            observe_a11y: true,
            observe_screen: true,
            all_displays_mode: mode,
            ..RunConfig::default()
        })
        .with_scope(ExecutionScope::AllMonitors)
        .with_trace_bus(trace_bus.clone());

        let (obs, count, raw_a11y, compact_a11y, _raw, _ff, _fn, _fpo, a11y_tree_ok, ..) = runner
            .observe(1, &[], None, None, None, None, &ExecutionScope::AllMonitors)
            .await;
        assert!(a11y_tree_ok, "expected a11y_tree_ok for {mode:?}");
        assert!(
            backend_impl.a11y_calls.load(Ordering::Relaxed) > calls_before,
            "expected read_a11y() to be called for {mode:?}"
        );
        assert!(raw_a11y.is_some());
        assert!(compact_a11y.is_some());
        assert_eq!(count, 1);
        assert!(obs.a11y_json.as_deref().unwrap_or("").contains("Save"));

        let outcome = runner.run("check screen").await.expect("run succeeds");
        assert_eq!(outcome.done_summary.as_deref(), Some("ok"));
        while let Ok(ev) = rx.try_recv() {
            if let TraceEvent::SecureFieldMasked { held_frame, .. } = ev {
                assert!(!held_frame, "clean screen must not fail closed");
            }
        }
    }
}

#[tokio::test]
async fn test_observe_multi_monitors_masks_secure_field_on_negative_origin_active_monitor() {
    let (primary, left) = test_dual_monitors();
    let backend_impl = Arc::new(MultiMonitorMockBackend {
        monitors: vec![primary, left],
        active_win: Some(WindowInfo {
            title: "Sign In".into(),
            bounds: Some(axp_cu::Rect {
                x: -180,
                y: 10,
                width: 160,
                height: 80,
            }),
            focused: true,
            coord_space: axp_cu::InputCoordSpace::LogicalPoints,
            window_id: Some("w-left".into()),
            app_name: Some("Browser".into()),
            pid: Some(20),
            process_start_time_ms: None,
        }),
        a11y_snapshot: A11ySnapshot {
            nodes: vec![axp_cu::A11yNode {
                role: "password".into(),
                name: "Password".into(),
                text: "hunter2secret".into(),
                x: -150,
                y: 30,
                w: 60,
                h: 20,
                editable: true,
                focused: true,
            }],
            truncated: false,
        },
        frame_fill: 255,
        a11y_calls: AtomicUsize::new(0),
        focused_calls: AtomicUsize::new(0),
    });
    let trace_bus = TraceBus::new(64);
    let mut rx = trace_bus.subscribe();
    let mut planners = PlannerRegistry::new();
    planners.register(Arc::new(ScriptedPlanner::new(vec![vec![Action::Done {
        summary: "ok".into(),
    }]])));
    let runner = GlideRunner::with_registries(
        DesktopBackend::Mock(Arc::clone(&backend_impl) as Arc<dyn crate::backend::MockBackend>),
        ProviderSpec::parse("scripted:test").unwrap(),
        ExecutionMode::Live,
        Arc::new(planners),
        Arc::new(VoiceRegistry::new()),
    )
    .with_config(RunConfig {
        observe_a11y: true,
        observe_screen: true,
        all_displays_mode: crate::config::AllDisplaysMode::Foveated,
        ..RunConfig::default()
    })
    .with_scope(ExecutionScope::AllMonitors)
    .with_trace_bus(trace_bus);

    let (
        obs,
        _count,
        raw_a11y,
        compact_a11y,
        raw_frame,
        _ff,
        focused_node,
        focused_probe_ok,
        a11y_tree_ok,
        ..,
    ) = runner
        .observe(1, &[], None, None, None, None, &ExecutionScope::AllMonitors)
        .await;
    assert!(a11y_tree_ok);
    assert!(focused_probe_ok);
    assert!(
        !obs.a11y_json
            .as_deref()
            .unwrap_or("")
            .contains("hunter2secret")
    );
    let compact_json = serde_json::to_string(&compact_a11y).unwrap_or_default();
    assert!(!compact_json.contains("hunter2secret"));
    let raw = raw_frame.expect("active negative-origin monitor frame");
    assert_eq!(raw.display.map(|d| d.origin_x), Some(-200));
    let rects = crate::secure_mask::collect_secure_rects_px(
        focused_node.as_ref(),
        raw_a11y.as_ref(),
        &[],
        raw.display.as_ref(),
        Some((raw.width, raw.height)),
    );
    assert!(!rects.is_empty());
    assert!(
        rects.iter().all(|r| *r
            == axp_cu::Rect {
                x: 50,
                y: 30,
                width: 60,
                height: 20,
            }),
        "must subtract origin (-200) exactly once: -150 - (-200) = 50, got {rects:?}"
    );
    assert_eq!(
        backend_impl.focused_calls.load(Ordering::Relaxed),
        0,
        "must reuse focused node from snapshot without extra RPC"
    );

    let _ = runner.run("inspect login").await.expect("run succeeds");
    let mut saw_mask = false;
    while let Ok(ev) = rx.try_recv() {
        if let TraceEvent::SecureFieldMasked {
            masked_rects,
            held_frame,
            ..
        } = ev
        {
            assert!(!held_frame);
            if masked_rects >= 1 {
                saw_mask = true;
            }
        }
    }
    assert!(saw_mask, "expected SecureFieldMasked trace event");
}

#[tokio::test]
async fn test_live_scope_override_takes_effect_after_ask_user() {
    type SeenScopes = Arc<std::sync::Mutex<Vec<(Option<String>, usize)>>>;
    struct RecordingPlanner {
        seen: SeenScopes,
        turn: AtomicUsize,
    }

    impl crate::provider::Planner for RecordingPlanner {
        fn id(&self) -> &'static str {
            "recording"
        }

        fn default_model(&self) -> &str {
            "test"
        }

        fn status(&self) -> ProviderStatus {
            ProviderStatus {
                id: "recording".into(),
                aliases: vec![],
                default_model: "test".into(),
                available: true,
                source: "test".into(),
                kind: "local".into(),
                detail_hint: None,
            }
        }

        fn plan<'a>(
            &'a self,
            _model: &'a str,
            ctx: &'a PlanContext,
        ) -> BoxFuture<'a, GlideResult<Vec<Action>>> {
            let idx = self.turn.fetch_add(1, Ordering::Relaxed);
            if let Ok(mut guard) = self.seen.lock() {
                guard.push((
                    ctx.observation.primary_surface_id.clone(),
                    ctx.observation.extra_frames.len(),
                ));
            }
            let actions = if idx == 0 {
                vec![Action::AskUser {
                    question: "Switch to all monitors?".into(),
                }]
            } else {
                vec![Action::Done {
                    summary: "switched".into(),
                }]
            };
            Box::pin(async move { Ok(actions) })
        }
    }

    struct ScopeMutatingAskUser {
        scope: Arc<std::sync::RwLock<ExecutionScope>>,
    }

    impl AskUserHandler for ScopeMutatingAskUser {
        fn ask_user<'a>(
            &'a self,
            _req: &'a AskUserRequest,
        ) -> axp_cu::BoxFuture<'a, GlideResult<AskUserReply>> {
            *self.scope.write().unwrap() = ExecutionScope::AllMonitors;
            Box::pin(async { Ok(AskUserReply::Reply { text: "yes".into() }) })
        }
    }

    let (primary, left) = test_dual_monitors();
    let backend_impl = Arc::new(MultiMonitorMockBackend {
        monitors: vec![primary, left],
        active_win: Some(WindowInfo {
            title: "Notes".into(),
            bounds: Some(axp_cu::Rect {
                x: 20,
                y: 10,
                width: 140,
                height: 80,
            }),
            focused: true,
            coord_space: axp_cu::InputCoordSpace::LogicalPoints,
            window_id: Some("w1".into()),
            app_name: Some("Notes".into()),
            pid: Some(10),
            process_start_time_ms: None,
        }),
        a11y_snapshot: A11ySnapshot {
            nodes: Vec::new(),
            truncated: false,
        },
        frame_fill: 200,
        a11y_calls: AtomicUsize::new(0),
        focused_calls: AtomicUsize::new(0),
    });
    let scope_override = Arc::new(std::sync::RwLock::new(ExecutionScope::Monitor {
        monitor_id: "mon-primary".into(),
    }));
    let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
    let mut planners = PlannerRegistry::new();
    planners.register(Arc::new(RecordingPlanner {
        seen: Arc::clone(&seen),
        turn: AtomicUsize::new(0),
    }));
    let runner = GlideRunner::with_registries(
        DesktopBackend::Mock(backend_impl as Arc<dyn crate::backend::MockBackend>),
        ProviderSpec::parse("recording:test").unwrap(),
        ExecutionMode::Live,
        Arc::new(planners),
        Arc::new(VoiceRegistry::new()),
    )
    .with_config(RunConfig {
        observe_a11y: true,
        observe_screen: true,
        all_displays_mode: crate::config::AllDisplaysMode::Foveated,
        monitor_id: Some("mon-primary".into()),
        ..RunConfig::default()
    })
    .with_scope(ExecutionScope::Monitor {
        monitor_id: "mon-primary".into(),
    })
    .with_scope_override(Arc::clone(&scope_override))
    .with_ask_user_handler(Arc::new(ScopeMutatingAskUser {
        scope: Arc::clone(&scope_override),
    }));

    assert_eq!(
        runner
            .resolve_active_monitor_id_for(&ExecutionScope::FullDesktop)
            .await,
        None,
        "scope_override must not fall back to stale config.monitor_id on FullDesktop"
    );

    let outcome = runner.run("switch scope").await.expect("run succeeds");
    assert_eq!(outcome.done_summary.as_deref(), Some("switched"));
    let recorded = seen.lock().unwrap().clone();
    assert_eq!(recorded.len(), 2);
    assert_eq!(recorded[0], (None, 0));
    assert_eq!(recorded[1], (Some("display_1".to_string()), 1));
}

#[test]
fn should_skip_followup_vision_enforces_all_eight_guards() {
    let single = ExecutionScope::FullDesktop;
    // Eligible baseline
    assert!(should_skip_followup_vision(
        true,
        2,
        true,
        RecoveryLevel::L0Healthy,
        ExecutionMode::Live,
        &single,
        12,
        false,
        Some(10),
        Some(20),
    ));
    // 1. progressive_perception == false
    assert!(!should_skip_followup_vision(
        false,
        2,
        true,
        RecoveryLevel::L0Healthy,
        ExecutionMode::Live,
        &single,
        12,
        false,
        Some(10),
        Some(20),
    ));
    // 2. turn == 1
    assert!(!should_skip_followup_vision(
        true,
        1,
        true,
        RecoveryLevel::L0Healthy,
        ExecutionMode::Live,
        &single,
        12,
        false,
        Some(10),
        Some(20),
    ));
    // 3. prev_turn_a11y_clean == false (e.g. after Action::Click)
    assert!(!should_skip_followup_vision(
        true,
        2,
        false,
        RecoveryLevel::L0Healthy,
        ExecutionMode::Live,
        &single,
        12,
        false,
        Some(10),
        Some(20),
    ));
    assert!(!is_semantic_text_action(&Action::Click {
        x: 10,
        y: 20,
        button: "left".into(),
        double: false,
        surface: None,
    }));
    assert!(is_semantic_text_action(&Action::A11yInvoke {
        node_id: "btn".into(),
    }));
    // 4. RecoveryLevel::L1Nudge
    assert!(!should_skip_followup_vision(
        true,
        2,
        true,
        RecoveryLevel::L1Nudge,
        ExecutionMode::Live,
        &single,
        12,
        false,
        Some(10),
        Some(20),
    ));
    // 5. ExecutionMode::Guide
    assert!(!should_skip_followup_vision(
        true,
        2,
        true,
        RecoveryLevel::L0Healthy,
        ExecutionMode::Guide,
        &single,
        12,
        false,
        Some(10),
        Some(20),
    ));
    // 6. Multi-target scopes
    assert!(!should_skip_followup_vision(
        true,
        2,
        true,
        RecoveryLevel::L0Healthy,
        ExecutionMode::Live,
        &ExecutionScope::AllMonitors,
        12,
        false,
        Some(10),
        Some(20),
    ));
    assert!(!should_skip_followup_vision(
        true,
        2,
        true,
        RecoveryLevel::L0Healthy,
        ExecutionMode::Live,
        &ExecutionScope::Monitors {
            monitor_ids: vec!["m1".into(), "m2".into()],
        },
        12,
        false,
        Some(10),
        Some(20),
    ));
    assert!(!should_skip_followup_vision(
        true,
        2,
        true,
        RecoveryLevel::L0Healthy,
        ExecutionMode::Live,
        &ExecutionScope::Windows {
            windows: vec![],
            allow_focus_fallback: false,
        },
        12,
        false,
        Some(10),
        Some(20),
    ));
    // 7. Empty or truncated A11y
    assert!(!should_skip_followup_vision(
        true,
        2,
        true,
        RecoveryLevel::L0Healthy,
        ExecutionMode::Live,
        &single,
        0,
        false,
        Some(10),
        Some(20),
    ));
    assert!(!should_skip_followup_vision(
        true,
        2,
        true,
        RecoveryLevel::L0Healthy,
        ExecutionMode::Live,
        &single,
        12,
        true,
        Some(10),
        Some(20),
    ));
    // 8. Missing or unchanged structural hash
    assert!(!should_skip_followup_vision(
        true,
        2,
        true,
        RecoveryLevel::L0Healthy,
        ExecutionMode::Live,
        &single,
        12,
        false,
        None,
        Some(20),
    ));
    assert!(!should_skip_followup_vision(
        true,
        2,
        true,
        RecoveryLevel::L0Healthy,
        ExecutionMode::Live,
        &single,
        12,
        false,
        Some(10),
        None,
    ));
    assert!(!should_skip_followup_vision(
        true,
        2,
        true,
        RecoveryLevel::L0Healthy,
        ExecutionMode::Live,
        &single,
        12,
        false,
        Some(10),
        Some(10),
    ));
}

#[test]
fn summarize_a11y_delta_for_turn_handles_first_unchanged_delta_surface_switch_and_none() {
    let mk_node = |id: &str, name: &str| axp_cu::CompactA11yNode {
        id: id.to_string(),
        role: "button".to_string(),
        name: name.to_string(),
        text: String::new(),
        bounds: [10, 20, 80, 30],
        editable: false,
        focused: false,
    };
    let snap1 = CompactA11ySnapshot {
        truncated: false,
        total_nodes: 3,
        generation: 1,
        nodes: vec![
            mk_node("n1", "Save Document"),
            mk_node("n2", "Cancel Operation"),
            mk_node("n3", "Open Settings"),
        ],
    };
    let mut prev = None;

    // Turn 1: no previous snapshot -> None.
    let out1 = summarize_a11y_delta_for_turn(&mut prev, "win-1", 1, Some(&snap1));
    assert_eq!(out1, None);

    // Turn 2 unchanged -> unchanged summary.
    let out2 = summarize_a11y_delta_for_turn(&mut prev, "win-1", 2, Some(&snap1));
    assert_eq!(out2.as_deref(), Some("A11y delta since turn 1: unchanged"));

    // Turn 3 changed -> counts summary.
    let mut snap3 = snap1.clone();
    snap3.nodes[0].name = "Saved".to_string();
    let out3 = summarize_a11y_delta_for_turn(&mut prev, "win-1", 3, Some(&snap3));
    assert_eq!(
        out3.as_deref(),
        Some("A11y delta since turn 2: +0 added, ~1 changed, -0 removed")
    );

    // Surface switch -> None.
    let out4 = summarize_a11y_delta_for_turn(&mut prev, "win-2", 4, Some(&snap3));
    assert_eq!(out4, None);

    // None clears prev and returns None.
    let out5 = summarize_a11y_delta_for_turn(&mut prev, "win-2", 5, None);
    assert_eq!(out5, None);
    assert!(prev.is_none());
}

#[test]
fn run_config_from_runtime_maps_fields_and_disables_progressive_for_cloud() {
    let mut rt = crate::config::RuntimeConfig::default();
    rt.execution.max_turns = 12;
    rt.execution.routing_profile = crate::config::RoutingProfile::Cloud;
    rt.execution.progressive_perception = true;
    rt.execution.system1_provider = Some("ollama:qwen".into());
    rt.execution.fallback_provider = Some("gemini:gemini-2.5-flash".into());
    let cfg = RunConfig::from_runtime(
        &rt,
        ExecutionScope::FullDesktop,
        Some("mon-1".into()),
        crate::safety::TrustPolicy::default(),
        crate::session::InputSource::Voice,
    );
    assert_eq!(cfg.max_turns, 12);
    assert_eq!(cfg.monitor_id.as_deref(), Some("mon-1"));
    assert_eq!(cfg.routing_profile, crate::config::RoutingProfile::Cloud);
    assert!(!cfg.progressive_perception);
    assert_eq!(cfg.system1_provider.as_deref(), Some("ollama:qwen"));
    assert_eq!(
        cfg.fallback_provider.as_ref().map(|p| p.provider.as_str()),
        Some("gemini")
    );
    assert_eq!(cfg.input_source, crate::session::InputSource::Voice);
}

#[tokio::test]
async fn routing_profile_local_blocks_remote_provider() {
    let runner = GlideRunner::new(
        DesktopBackend::Demo,
        ProviderSpec {
            provider: "gemini".into(),
            model: Some("gemini-2.5-flash".into()),
        },
        ExecutionMode::Live,
    )
    .with_config(RunConfig {
        routing_profile: crate::config::RoutingProfile::Local,
        ..RunConfig::default()
    });
    let err = runner
        .run("summarize what is on my screen")
        .await
        .expect_err("Local profile must forbid remote cloud planner");
    assert!(matches!(err, GlideError::Blocked(_)));
    assert!(err.to_string().contains("RoutingProfile::Local"));
}

#[tokio::test]
async fn run_cached_ocr_hits_exact_and_reuses_dirty_rects() {
    use axp_cu::reactive::{GroundingError, OcrBox};
    use std::sync::atomic::AtomicUsize;

    struct CountingOcr {
        calls: AtomicUsize,
        text: std::sync::Mutex<String>,
    }
    impl OcrEngine for CountingOcr {
        fn extract_boxes<'a>(
            &'a self,
            _frame: &'a RawFrame,
        ) -> axp_cu::BoxFuture<'a, Result<Vec<OcrBox>, GroundingError>> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            let text = self.text.lock().unwrap_or_else(|e| e.into_inner()).clone();
            Box::pin(async move {
                Ok(vec![OcrBox {
                    text,
                    bbox: axp_cu::reactive::BoundingBox {
                        x: 10.0,
                        y: 10.0,
                        width: 40.0,
                        height: 20.0,
                    },
                    confidence: 0.95,
                }])
            })
        }
    }

    let ocr = CountingOcr {
        calls: AtomicUsize::new(0),
        text: std::sync::Mutex::new("Initial".to_string()),
    };
    let cache = std::sync::Mutex::new(crate::perception::OcrResultCache::new(4));
    let frame = RawFrame {
        width: 200,
        height: 200,
        format: axp_cu::PixelFormat::Rgba8,
        bytes: vec![50u8; 200 * 200 * 4],
        display: None,
    };

    // First call misses and invokes OCR once.
    let first = run_cached_ocr(&cache, &ocr, &frame, Vec::new(), 101, Some("w1"), &[]).await;
    assert_eq!(ocr.calls.load(Ordering::Relaxed), 1);
    assert_eq!(first.len(), 1);

    // Identical (frame_hash, window_id) hits exact cache with zero extra OCR calls.
    let second = run_cached_ocr(&cache, &ocr, &frame, Vec::new(), 101, Some("w1"), &[]).await;
    assert_eq!(ocr.calls.load(Ordering::Relaxed), 1);
    assert_eq!(second.len(), 1);

    // Dirty rect outside previous box triggers PartialReuse and preserves "Initial".
    *ocr.text.lock().unwrap_or_else(|e| e.into_inner()) = "Updated".to_string();
    let dirty = [axp_cu::DirtyRect {
        x: 100,
        y: 100,
        width: 60,
        height: 40,
    }];
    let third = run_cached_ocr(&cache, &ocr, &frame, Vec::new(), 102, Some("w1"), &dirty).await;
    assert_eq!(ocr.calls.load(Ordering::Relaxed), 2);
    assert_eq!(third.len(), 2);
    assert!(third.iter().any(|c| c.label.as_deref() == Some("Initial")));
    assert!(third.iter().any(|c| c.label.as_deref() == Some("Updated")));
    assert_eq!(
        cache.lock().unwrap_or_else(|e| e.into_inner()).stats(),
        (1, 1, 1)
    );
}

#[test]
fn zero_copy_masked_frame_flow_preserves_arc_when_unmasked() {
    let raw = Arc::new(RawFrame {
        width: 16,
        height: 16,
        format: axp_cu::PixelFormat::Rgba8,
        bytes: vec![180u8; 16 * 16 * 4],
        display: None,
    });
    let empty = crate::secure_mask::MaskedFrameOverlay::default();
    let reused = empty.mask_arc(&raw);
    assert!(Arc::ptr_eq(&raw, &reused));

    let overlay = crate::secure_mask::MaskedFrameOverlay::from_rects(
        16,
        16,
        &[axp_cu::Rect {
            x: 2,
            y: 2,
            width: 4,
            height: 4,
        }],
        0,
    );
    let masked = overlay.mask_arc(&raw);
    assert!(!Arc::ptr_eq(&raw, &masked));
    assert_eq!(raw.bytes[2 * 16 * 4 + 2 * 4], 180);
    assert_eq!(masked.bytes[2 * 16 * 4 + 2 * 4], 0);
    let jpeg = overlay
        .encode_resized_jpeg(&raw, 16, 80)
        .expect("masked jpeg");
    assert!(!jpeg.bytes.is_empty());
}

#[tokio::test]
async fn run_cached_ocr_matches_extract_and_merge_on_hidpi_negative_origin() {
    use axp_cu::reactive::{GroundingError, OcrBox};

    struct StaticOcr;
    impl OcrEngine for StaticOcr {
        fn extract_boxes<'a>(
            &'a self,
            _frame: &'a RawFrame,
        ) -> axp_cu::BoxFuture<'a, Result<Vec<OcrBox>, GroundingError>> {
            Box::pin(async move {
                Ok(vec![OcrBox {
                    text: "Submit".to_string(),
                    bbox: axp_cu::reactive::BoundingBox {
                        x: 10.0,
                        y: 20.0,
                        width: 60.0,
                        height: 24.0,
                    },
                    confidence: 0.92,
                }])
            })
        }
    }

    let display = axp_cu::DisplayGeometry {
        origin_x: -960,
        origin_y: 0,
        width_pt: 960,
        height_pt: 540,
        scale_factor: 2.0,
        physical_origin_x: -1920,
        physical_origin_y: 0,
        physical_width: 1920,
        physical_height: 1080,
        input_space: axp_cu::InputCoordSpace::LogicalPoints,
    };
    let frame = RawFrame {
        width: 320,
        height: 200,
        format: axp_cu::PixelFormat::Rgba8,
        bytes: vec![40u8; 320 * 200 * 4],
        display: Some(display),
    };
    let ocr = StaticOcr;
    let cache = std::sync::Mutex::new(crate::perception::OcrResultCache::new(4));

    // Miss matches extract_and_merge_ocr coordinates identically on HiDPI negative origin.
    let baseline = axp_cu::reactive::extract_and_merge_ocr(&ocr, &frame, Vec::new(), 0.5)
        .await
        .expect("baseline ocr");
    let cached_miss = run_cached_ocr(&cache, &ocr, &frame, Vec::new(), 7, Some("sec"), &[]).await;
    assert_eq!(cached_miss.len(), 1);
    assert_eq!(cached_miss[0].bbox, baseline[0].bbox);
    assert_eq!(cached_miss[0].action, baseline[0].action);

    // PartialReuse with dirty rect overlapping the frame-local OCR box replaces stale entry
    // even though output coordinates are shifted to physical_origin_x = -1920.
    let overlapping_dirty = [axp_cu::DirtyRect {
        x: 0,
        y: 0,
        width: 100,
        height: 80,
    }];
    let partial = run_cached_ocr(
        &cache,
        &ocr,
        &frame,
        Vec::new(),
        8,
        Some("sec"),
        &overlapping_dirty,
    )
    .await;
    assert_eq!(partial.len(), 1);
    assert_eq!(partial[0].bbox, baseline[0].bbox);
    assert_eq!(partial[0].action, baseline[0].action);
}

#[tokio::test]
async fn window_change_during_inference_invalidates_action_on_mock_backend() {
    use std::sync::atomic::AtomicBool;

    struct WindowSwitchMockBackend {
        active_window: Arc<Mutex<Option<WindowInfo>>>,
        click_count: Arc<AtomicUsize>,
    }

    impl axp_cu::ScreenCapture for WindowSwitchMockBackend {
        fn capture_screen(&self) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::Screenshot>> {
            Box::pin(async {
                Ok(axp_cu::Screenshot {
                    bytes: Vec::new(),
                    mime_type: "image/jpeg".into(),
                    width: Some(320),
                    height: Some(180),
                })
            })
        }

        fn capture_raw(&self) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<Option<RawFrame>>> {
            Box::pin(async {
                Ok(Some(RawFrame {
                    width: 320,
                    height: 180,
                    format: axp_cu::PixelFormat::Rgba8,
                    bytes: vec![120u8; 320 * 180 * 4],
                    display: None,
                }))
            })
        }

        fn active_window(&self) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<Option<WindowInfo>>> {
            let win = self.active_window.lock().unwrap().clone();
            Box::pin(async move { Ok(win) })
        }

        fn cursor_state(
            &self,
        ) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<Option<axp_cu::CursorState>>> {
            Box::pin(async { Ok(None) })
        }
    }

    impl axp_cu::InputInjector for WindowSwitchMockBackend {
        fn click(
            &self,
            _x: i32,
            _y: i32,
            _button: axp_cu::ClickButton,
            _double: bool,
        ) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::ExecResult>> {
            self.click_count.fetch_add(1, Ordering::SeqCst);
            Box::pin(async {
                Ok(axp_cu::ExecResult {
                    status: "ok".into(),
                    output: "clicked".into(),
                    error: String::new(),
                    returncode: 0,
                })
            })
        }

        fn type_text(
            &self,
            _text: &str,
            _press_enter: bool,
        ) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::ExecResult>> {
            Box::pin(async {
                Ok(axp_cu::ExecResult {
                    status: "ok".into(),
                    output: "typed".into(),
                    error: String::new(),
                    returncode: 0,
                })
            })
        }

        fn hotkey(
            &self,
            _keys: &[String],
        ) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::ExecResult>> {
            Box::pin(async {
                Ok(axp_cu::ExecResult {
                    status: "ok".into(),
                    output: "hotkey".into(),
                    error: String::new(),
                    returncode: 0,
                })
            })
        }

        fn scroll(
            &self,
            _x: i32,
            _y: i32,
            _clicks: i32,
        ) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::ExecResult>> {
            Box::pin(async {
                Ok(axp_cu::ExecResult {
                    status: "ok".into(),
                    output: "scroll".into(),
                    error: String::new(),
                    returncode: 0,
                })
            })
        }
    }

    impl axp_cu::A11yReader for WindowSwitchMockBackend {
        fn read_a11y(&self) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<A11ySnapshot>> {
            Box::pin(async {
                Ok(A11ySnapshot {
                    nodes: Vec::new(),
                    truncated: false,
                })
            })
        }
    }

    impl axp_cu::ShellExecutor for WindowSwitchMockBackend {
        fn exec_shell(
            &self,
            _command: &str,
        ) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::ExecResult>> {
            Box::pin(async {
                Ok(axp_cu::ExecResult {
                    status: "ok".into(),
                    output: String::new(),
                    error: String::new(),
                    returncode: 0,
                })
            })
        }
    }

    impl axp_cu::Clipboard for WindowSwitchMockBackend {
        fn read_clipboard(&self) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<Option<String>>> {
            Box::pin(async { Ok(None) })
        }

        fn write_clipboard(&self, _text: &str) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<()>> {
            Box::pin(async { Ok(()) })
        }
    }

    impl axp_cu::WindowManager for WindowSwitchMockBackend {
        fn list_windows(&self) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<Vec<WindowInfo>>> {
            Box::pin(async { Ok(Vec::new()) })
        }

        fn focus_window<'a>(
            &'a self,
            _id_or_title: &'a str,
        ) -> axp_cu::BoxFuture<'a, axp_cu::CuResult<WindowInfo>> {
            Box::pin(async { Err(axp_cu::CuError::Unsupported("mock".into())) })
        }
    }

    struct DriftDuringInferencePlanner {
        active_window: Arc<Mutex<Option<WindowInfo>>>,
        switched: AtomicBool,
    }

    impl Planner for DriftDuringInferencePlanner {
        fn id(&self) -> &'static str {
            "drift-planner"
        }

        fn default_model(&self) -> &str {
            "test-model"
        }

        fn status(&self) -> ProviderStatus {
            ProviderStatus {
                id: "drift-planner".into(),
                aliases: vec![],
                default_model: "test-model".into(),
                available: true,
                source: "test".into(),
                kind: "local".into(),
                detail_hint: None,
            }
        }

        fn plan<'a>(
            &'a self,
            _model: &'a str,
            _ctx: &'a PlanContext,
        ) -> BoxFuture<'a, GlideResult<Vec<Action>>> {
            Box::pin(async {
                Ok(vec![Action::Done {
                    summary: "done".into(),
                }])
            })
        }

        fn plan_stream<'a>(
            &'a self,
            _model: &'a str,
            _ctx: &'a PlanContext,
            action_tx: tokio::sync::mpsc::Sender<Action>,
        ) -> BoxFuture<'a, GlideResult<Vec<Action>>> {
            let act = if !self.switched.swap(true, Ordering::AcqRel) {
                *self.active_window.lock().unwrap() = Some(WindowInfo {
                    title: "Different App".into(),
                    app_name: Some("otherapp".into()),
                    window_id: Some("win-b".into()),
                    pid: Some(200),
                    bounds: None,
                    focused: true,
                    coord_space: Default::default(),
                    process_start_time_ms: None,
                });
                Action::Click {
                    x: 100,
                    y: 100,
                    button: "left".into(),
                    double: false,
                    surface: None,
                }
            } else {
                Action::Done {
                    summary: "replanned after drift".into(),
                }
            };
            Box::pin(async move {
                let _ = action_tx.send(act.clone()).await;
                Ok(vec![act])
            })
        }
    }

    let active_window = Arc::new(Mutex::new(Some(WindowInfo {
        title: "Target App".into(),
        app_name: Some("targetapp".into()),
        window_id: Some("win-a".into()),
        pid: Some(100),
        bounds: None,
        focused: true,
        coord_space: Default::default(),
        process_start_time_ms: None,
    })));
    let click_count = Arc::new(AtomicUsize::new(0));
    let backend = Arc::new(DesktopBackend::Mock(Arc::new(WindowSwitchMockBackend {
        active_window: Arc::clone(&active_window),
        click_count: Arc::clone(&click_count),
    })));
    let mut planners = PlannerRegistry::new();
    planners.register(Arc::new(DriftDuringInferencePlanner {
        active_window,
        switched: AtomicBool::new(false),
    }));
    let runner = GlideRunner::from_shared_backend(
        backend,
        Arc::new(planners),
        Arc::new(VoiceRegistry::new()),
        ProviderSpec::parse("drift-planner:test-model").expect("valid spec"),
        ExecutionMode::Live,
    )
    .with_config(RunConfig {
        observe_screen: false,
        observe_a11y: false,
        max_turns: 3,
        ..RunConfig::default()
    });

    let outcome = runner
        .run("click target")
        .await
        .expect("runner replans after precondition change");
    assert_eq!(click_count.load(Ordering::SeqCst), 0);
    assert!(outcome.steps.iter().any(|s| {
        !s.executed
            && matches!(
                &s.outcome,
                Some(gliderun_types::ActionOutcome::PreconditionChanged { .. })
            )
    }));
    assert_eq!(
        outcome.done_summary.as_deref(),
        Some("replanned after drift")
    );
}

#[tokio::test]
async fn cancellation_after_remote_mutation_preserves_unknown_effect_and_outcome() {
    struct CancelMidInvokeAxp {
        app_id: &'static str,
        cancel: CancelSignal,
        invocations: Arc<AtomicUsize>,
    }

    impl crate::axp_native::AxpNativeClient for CancelMidInvokeAxp {
        fn app_id(&self) -> &str {
            self.app_id
        }

        fn discover_capabilities(
            &self,
        ) -> axp_cu::BoxFuture<'_, GlideResult<Vec<gliderun_types::AxpCapabilityDescriptor>>>
        {
            Box::pin(async { Ok(Vec::new()) })
        }

        fn invoke(
            &self,
            _capability: &str,
            _operation: &str,
            _params: serde_json::Value,
        ) -> axp_cu::BoxFuture<'_, GlideResult<gliderun_types::AxpInvokeResult>> {
            self.invocations.fetch_add(1, Ordering::SeqCst);
            let cancel = self.cancel.clone();
            Box::pin(async move {
                cancel.cancel();
                tokio::time::sleep(std::time::Duration::from_millis(80)).await;
                Ok(gliderun_types::AxpInvokeResult {
                    ok: true,
                    output: serde_json::json!({ "committed": true }),
                    state_changed: true,
                    error: None,
                })
            })
        }
    }

    struct MutatingAxpPlanner;
    impl Planner for MutatingAxpPlanner {
        fn id(&self) -> &'static str {
            "mut-axp"
        }

        fn default_model(&self) -> &str {
            "test-model"
        }

        fn status(&self) -> ProviderStatus {
            ProviderStatus {
                id: "mut-axp".into(),
                aliases: vec![],
                default_model: "test-model".into(),
                available: true,
                source: "test".into(),
                kind: "local".into(),
                detail_hint: None,
            }
        }

        fn plan<'a>(
            &'a self,
            _model: &'a str,
            _ctx: &'a PlanContext,
        ) -> BoxFuture<'a, GlideResult<Vec<Action>>> {
            Box::pin(async { Ok(Vec::new()) })
        }

        fn plan_stream<'a>(
            &'a self,
            _model: &'a str,
            _ctx: &'a PlanContext,
            action_tx: tokio::sync::mpsc::Sender<Action>,
        ) -> BoxFuture<'a, GlideResult<Vec<Action>>> {
            Box::pin(async move {
                let a1 = Action::AxpInvoke {
                    app_id: "ledger".into(),
                    capability: "entries".into(),
                    operation: "append_entry".into(),
                    params: serde_json::json!({ "amount": 42 }),
                };
                let _ = action_tx.send(a1.clone()).await;
                tokio::time::sleep(std::time::Duration::from_millis(200)).await;
                Ok(vec![a1])
            })
        }
    }

    let cancel = CancelSignal::new();
    let invocations = Arc::new(AtomicUsize::new(0));
    let reg = Arc::new(AxpNativeRegistry::new());
    reg.register(Arc::new(CancelMidInvokeAxp {
        app_id: "ledger",
        cancel: cancel.clone(),
        invocations: Arc::clone(&invocations),
    }));

    let mut planners = PlannerRegistry::new();
    planners.register(Arc::new(MutatingAxpPlanner));
    let runner = GlideRunner::from_shared_backend(
        Arc::new(DesktopBackend::Demo),
        Arc::new(planners),
        Arc::new(VoiceRegistry::new()),
        ProviderSpec::parse("mut-axp:test-model").expect("valid spec"),
        ExecutionMode::Live,
    )
    .with_cancel_signal(cancel)
    .with_axp_native(reg)
    .with_config(RunConfig {
        observe_screen: false,
        observe_a11y: false,
        max_turns: 2,
        ..RunConfig::default()
    });

    let outcome = runner
        .run("append ledger entry")
        .await
        .expect("in-flight mutation outcome must be preserved instead of dropped");
    assert_eq!(invocations.load(Ordering::SeqCst), 1);
    assert!(outcome.steps.iter().any(|s| matches!(
        &s.outcome,
        Some(gliderun_types::ActionOutcome::UnknownEffect {
            requires_reconcile: true,
            ..
        })
    )));
    assert!(
        outcome
            .done_summary
            .as_deref()
            .is_some_and(|s| s.contains("reconciliation"))
    );
}

#[tokio::test]
async fn planner_stream_error_during_dispatch_preserves_in_flight_mutation_outcome() {
    let started = Arc::new(tokio::sync::Notify::new());
    let invocations = Arc::new(AtomicUsize::new(0));

    struct SlowCommitAxp {
        app_id: &'static str,
        started: Arc<tokio::sync::Notify>,
        invocations: Arc<AtomicUsize>,
    }

    impl crate::axp_native::AxpNativeClient for SlowCommitAxp {
        fn app_id(&self) -> &str {
            self.app_id
        }

        fn discover_capabilities(
            &self,
        ) -> axp_cu::BoxFuture<'_, GlideResult<Vec<gliderun_types::AxpCapabilityDescriptor>>>
        {
            Box::pin(async { Ok(Vec::new()) })
        }

        fn invoke(
            &self,
            _capability: &str,
            _operation: &str,
            _params: serde_json::Value,
        ) -> axp_cu::BoxFuture<'_, GlideResult<gliderun_types::AxpInvokeResult>> {
            self.invocations.fetch_add(1, Ordering::SeqCst);
            let started = Arc::clone(&self.started);
            Box::pin(async move {
                started.notify_waiters();
                tokio::time::sleep(std::time::Duration::from_millis(60)).await;
                Ok(gliderun_types::AxpInvokeResult {
                    ok: true,
                    output: serde_json::json!({ "saved": true }),
                    state_changed: true,
                    error: None,
                })
            })
        }
    }

    struct FailingStreamPlanner {
        started: Arc<tokio::sync::Notify>,
    }

    impl Planner for FailingStreamPlanner {
        fn id(&self) -> &'static str {
            "failing-stream"
        }

        fn default_model(&self) -> &str {
            "test-model"
        }

        fn status(&self) -> ProviderStatus {
            ProviderStatus {
                id: "failing-stream".into(),
                aliases: vec![],
                default_model: "test-model".into(),
                available: true,
                source: "test".into(),
                kind: "local".into(),
                detail_hint: None,
            }
        }

        fn plan<'a>(
            &'a self,
            _model: &'a str,
            _ctx: &'a PlanContext,
        ) -> BoxFuture<'a, GlideResult<Vec<Action>>> {
            Box::pin(async { Ok(Vec::new()) })
        }

        fn plan_stream<'a>(
            &'a self,
            _model: &'a str,
            _ctx: &'a PlanContext,
            action_tx: tokio::sync::mpsc::Sender<Action>,
        ) -> BoxFuture<'a, GlideResult<Vec<Action>>> {
            let started = Arc::clone(&self.started);
            Box::pin(async move {
                let notified = started.notified();
                tokio::pin!(notified);
                notified.as_mut().enable();
                let a1 = Action::AxpInvoke {
                    app_id: "notes".into(),
                    capability: "docs".into(),
                    operation: "save_doc".into(),
                    params: serde_json::json!({ "id": 7 }),
                };
                let _ = action_tx.send(a1).await;
                notified.await;
                Err(GlideError::Provider("simulated stream disconnect".into()))
            })
        }
    }

    let reg = Arc::new(AxpNativeRegistry::new());
    reg.register(Arc::new(SlowCommitAxp {
        app_id: "notes",
        started: Arc::clone(&started),
        invocations: Arc::clone(&invocations),
    }));

    let mut planners = PlannerRegistry::new();
    planners.register(Arc::new(FailingStreamPlanner { started }));
    let runner = GlideRunner::from_shared_backend(
        Arc::new(DesktopBackend::Demo),
        Arc::new(planners),
        Arc::new(VoiceRegistry::new()),
        ProviderSpec::parse("failing-stream:test-model").expect("valid spec"),
        ExecutionMode::Live,
    )
    .with_axp_native(reg)
    .with_config(RunConfig {
        observe_screen: false,
        observe_a11y: false,
        max_turns: 2,
        ..RunConfig::default()
    });

    let outcome = runner
        .run("save note")
        .await
        .expect("in-flight mutation outcome must be preserved on planner error");
    assert_eq!(invocations.load(Ordering::SeqCst), 1);
    assert_eq!(outcome.steps.len(), 1);
    assert!(outcome.steps[0].executed);
    assert!(matches!(
        &outcome.steps[0].outcome,
        Some(gliderun_types::ActionOutcome::Succeeded {
            changed: Some(true),
            ..
        })
    ));
    assert!(
        outcome
            .done_summary
            .as_deref()
            .is_some_and(|s| s.contains("planner error"))
    );
}

#[tokio::test]
async fn t22_focus_change_during_slow_inference_rejects_stale_type_text() {
    use std::sync::atomic::AtomicBool;

    let email_node = axp_cu::A11yNode {
        role: "textfield".into(),
        name: "Email".into(),
        text: String::new(),
        x: 10,
        y: 20,
        w: 180,
        h: 30,
        editable: true,
        focused: true,
    };
    let search_node = axp_cu::A11yNode {
        role: "textfield".into(),
        name: "Search".into(),
        text: String::new(),
        x: 10,
        y: 80,
        w: 180,
        h: 30,
        editable: true,
        focused: true,
    };

    struct FocusShiftMockBackend {
        a11y_nodes: Arc<Mutex<Vec<axp_cu::A11yNode>>>,
        focused: Arc<Mutex<Option<axp_cu::A11yNode>>>,
        typed_count: Arc<AtomicUsize>,
    }

    impl axp_cu::ScreenCapture for FocusShiftMockBackend {
        fn capture_screen(&self) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::Screenshot>> {
            Box::pin(async {
                Ok(axp_cu::Screenshot {
                    bytes: Vec::new(),
                    mime_type: "image/jpeg".into(),
                    width: Some(320),
                    height: Some(180),
                })
            })
        }

        fn capture_raw(&self) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<Option<RawFrame>>> {
            Box::pin(async {
                Ok(Some(RawFrame {
                    width: 320,
                    height: 180,
                    format: axp_cu::PixelFormat::Rgba8,
                    bytes: vec![120u8; 320 * 180 * 4],
                    display: None,
                }))
            })
        }

        fn active_window(&self) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<Option<WindowInfo>>> {
            Box::pin(async {
                Ok(Some(WindowInfo {
                    title: "Login".into(),
                    app_name: Some("browser".into()),
                    window_id: Some("win-login".into()),
                    pid: Some(100),
                    bounds: None,
                    focused: true,
                    coord_space: Default::default(),
                    process_start_time_ms: None,
                }))
            })
        }

        fn cursor_state(
            &self,
        ) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<Option<axp_cu::CursorState>>> {
            Box::pin(async { Ok(None) })
        }
    }

    impl axp_cu::InputInjector for FocusShiftMockBackend {
        fn click(
            &self,
            _x: i32,
            _y: i32,
            _button: axp_cu::ClickButton,
            _double: bool,
        ) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::ExecResult>> {
            Box::pin(async {
                Ok(axp_cu::ExecResult {
                    status: "ok".into(),
                    output: "click".into(),
                    error: String::new(),
                    returncode: 0,
                })
            })
        }

        fn type_text(
            &self,
            _text: &str,
            _press_enter: bool,
        ) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::ExecResult>> {
            self.typed_count.fetch_add(1, Ordering::SeqCst);
            Box::pin(async {
                Ok(axp_cu::ExecResult {
                    status: "ok".into(),
                    output: "typed".into(),
                    error: String::new(),
                    returncode: 0,
                })
            })
        }

        fn hotkey(
            &self,
            _keys: &[String],
        ) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::ExecResult>> {
            Box::pin(async {
                Ok(axp_cu::ExecResult {
                    status: "ok".into(),
                    output: "hotkey".into(),
                    error: String::new(),
                    returncode: 0,
                })
            })
        }

        fn scroll(
            &self,
            _x: i32,
            _y: i32,
            _clicks: i32,
        ) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::ExecResult>> {
            Box::pin(async {
                Ok(axp_cu::ExecResult {
                    status: "ok".into(),
                    output: "scroll".into(),
                    error: String::new(),
                    returncode: 0,
                })
            })
        }
    }

    impl axp_cu::A11yReader for FocusShiftMockBackend {
        fn read_a11y(&self) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<A11ySnapshot>> {
            let nodes = self.a11y_nodes.lock().unwrap().clone();
            Box::pin(async move {
                Ok(A11ySnapshot {
                    nodes,
                    truncated: false,
                })
            })
        }

        fn focused_node(
            &self,
        ) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<Option<axp_cu::A11yNode>>> {
            let node = self.focused.lock().unwrap().clone();
            Box::pin(async move { Ok(node) })
        }
    }

    impl axp_cu::ShellExecutor for FocusShiftMockBackend {
        fn exec_shell(
            &self,
            _command: &str,
        ) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::ExecResult>> {
            Box::pin(async {
                Ok(axp_cu::ExecResult {
                    status: "ok".into(),
                    output: String::new(),
                    error: String::new(),
                    returncode: 0,
                })
            })
        }
    }

    impl axp_cu::Clipboard for FocusShiftMockBackend {
        fn read_clipboard(&self) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<Option<String>>> {
            Box::pin(async { Ok(None) })
        }

        fn write_clipboard(&self, _text: &str) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<()>> {
            Box::pin(async { Ok(()) })
        }
    }

    impl axp_cu::WindowManager for FocusShiftMockBackend {
        fn list_windows(&self) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<Vec<WindowInfo>>> {
            Box::pin(async { Ok(Vec::new()) })
        }

        fn focus_window<'a>(
            &'a self,
            _id_or_title: &'a str,
        ) -> axp_cu::BoxFuture<'a, axp_cu::CuResult<WindowInfo>> {
            Box::pin(async { Err(axp_cu::CuError::Unsupported("mock".into())) })
        }
    }

    struct ShiftFocusPlanner {
        focused: Arc<Mutex<Option<axp_cu::A11yNode>>>,
        next_focus: axp_cu::A11yNode,
        shifted: AtomicBool,
    }

    impl Planner for ShiftFocusPlanner {
        fn id(&self) -> &'static str {
            "shift-focus"
        }

        fn default_model(&self) -> &str {
            "test-model"
        }

        fn status(&self) -> ProviderStatus {
            ProviderStatus {
                id: "shift-focus".into(),
                aliases: vec![],
                default_model: "test-model".into(),
                available: true,
                source: "test".into(),
                kind: "local".into(),
                detail_hint: None,
            }
        }

        fn plan<'a>(
            &'a self,
            _model: &'a str,
            _ctx: &'a PlanContext,
        ) -> BoxFuture<'a, GlideResult<Vec<Action>>> {
            Box::pin(async { Ok(Vec::new()) })
        }

        fn plan_stream<'a>(
            &'a self,
            _model: &'a str,
            _ctx: &'a PlanContext,
            action_tx: tokio::sync::mpsc::Sender<Action>,
        ) -> BoxFuture<'a, GlideResult<Vec<Action>>> {
            let act = if !self.shifted.swap(true, Ordering::AcqRel) {
                *self.focused.lock().unwrap() = Some(self.next_focus.clone());
                Action::TypeText {
                    text: "hello@example.com".into(),
                    press_enter: false,
                }
            } else {
                Action::Done {
                    summary: "replanned after focus shift".into(),
                }
            };
            Box::pin(async move {
                let _ = action_tx.send(act.clone()).await;
                Ok(vec![act])
            })
        }
    }

    let focused = Arc::new(Mutex::new(Some(email_node.clone())));
    let a11y_nodes = Arc::new(Mutex::new(vec![email_node]));
    let typed_count = Arc::new(AtomicUsize::new(0));
    let backend = Arc::new(DesktopBackend::Mock(Arc::new(FocusShiftMockBackend {
        a11y_nodes,
        focused: Arc::clone(&focused),
        typed_count: Arc::clone(&typed_count),
    })));
    let mut planners = PlannerRegistry::new();
    planners.register(Arc::new(ShiftFocusPlanner {
        focused,
        next_focus: search_node,
        shifted: AtomicBool::new(false),
    }));
    let runner = GlideRunner::from_shared_backend(
        backend,
        Arc::new(planners),
        Arc::new(VoiceRegistry::new()),
        ProviderSpec::parse("shift-focus:test-model").expect("valid spec"),
        ExecutionMode::Live,
    )
    .with_config(RunConfig {
        observe_screen: false,
        observe_a11y: true,
        max_turns: 3,
        ..RunConfig::default()
    });

    let outcome = runner
        .run("enter email")
        .await
        .expect("runner replans after same-window focus shift");
    assert_eq!(typed_count.load(Ordering::SeqCst), 0);
    assert!(outcome.steps.iter().any(|s| {
        !s.executed
            && matches!(
                &s.outcome,
                Some(gliderun_types::ActionOutcome::PreconditionChanged { reason })
                    if reason.contains("focused node changed")
            )
    }));
    assert_eq!(
        outcome.done_summary.as_deref(),
        Some("replanned after focus shift")
    );
}

#[tokio::test]
async fn t23_axp_app_generation_change_during_inference_rejects_old_proposal() {
    use std::sync::atomic::AtomicBool;

    struct CountingAxpClient {
        app_id: &'static str,
        calls: Arc<AtomicUsize>,
    }

    impl crate::axp_native::AxpNativeClient for CountingAxpClient {
        fn app_id(&self) -> &str {
            self.app_id
        }

        fn discover_capabilities(
            &self,
        ) -> axp_cu::BoxFuture<'_, GlideResult<Vec<gliderun_types::AxpCapabilityDescriptor>>>
        {
            Box::pin(async {
                Ok(vec![gliderun_types::AxpCapabilityDescriptor {
                    app_id: self.app_id.into(),
                    capability: "docs".into(),
                    operation: "get_note".into(),
                    description: "read note".into(),
                    read_only: true,
                    idempotent: false,
                    destructive: false,
                    input_schema: Some(serde_json::json!({})),
                }])
            })
        }

        fn invoke(
            &self,
            _capability: &str,
            _operation: &str,
            _params: serde_json::Value,
        ) -> axp_cu::BoxFuture<'_, GlideResult<gliderun_types::AxpInvokeResult>> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Box::pin(async {
                Ok(gliderun_types::AxpInvokeResult {
                    ok: true,
                    output: serde_json::json!({ "title": "note" }),
                    state_changed: false,
                    error: None,
                })
            })
        }
    }

    struct RestartAppDuringPlan {
        reg: Arc<AxpNativeRegistry>,
        b_calls: Arc<AtomicUsize>,
        restarted: AtomicBool,
    }

    impl Planner for RestartAppDuringPlan {
        fn id(&self) -> &'static str {
            "restart-app"
        }

        fn default_model(&self) -> &str {
            "test-model"
        }

        fn status(&self) -> ProviderStatus {
            ProviderStatus {
                id: "restart-app".into(),
                aliases: vec![],
                default_model: "test-model".into(),
                available: true,
                source: "test".into(),
                kind: "local".into(),
                detail_hint: None,
            }
        }

        fn plan<'a>(
            &'a self,
            _model: &'a str,
            _ctx: &'a PlanContext,
        ) -> BoxFuture<'a, GlideResult<Vec<Action>>> {
            Box::pin(async { Ok(Vec::new()) })
        }

        fn plan_stream<'a>(
            &'a self,
            _model: &'a str,
            _ctx: &'a PlanContext,
            action_tx: tokio::sync::mpsc::Sender<Action>,
        ) -> BoxFuture<'a, GlideResult<Vec<Action>>> {
            let act = if !self.restarted.swap(true, Ordering::AcqRel) {
                self.reg.register(Arc::new(CountingAxpClient {
                    app_id: "notes",
                    calls: Arc::clone(&self.b_calls),
                }));
                Action::AxpInvoke {
                    app_id: "notes".into(),
                    capability: "docs".into(),
                    operation: "get_note".into(),
                    params: serde_json::json!({}),
                }
            } else {
                Action::Done {
                    summary: "replanned after app restart".into(),
                }
            };
            Box::pin(async move {
                let _ = action_tx.send(act.clone()).await;
                Ok(vec![act])
            })
        }
    }

    let a_calls = Arc::new(AtomicUsize::new(0));
    let b_calls = Arc::new(AtomicUsize::new(0));
    let reg = Arc::new(AxpNativeRegistry::new());
    reg.register(Arc::new(CountingAxpClient {
        app_id: "notes",
        calls: Arc::clone(&a_calls),
    }));
    let _ = reg.refresh_app("notes").await.expect("warm gen A");

    let mut planners = PlannerRegistry::new();
    planners.register(Arc::new(RestartAppDuringPlan {
        reg: Arc::clone(&reg),
        b_calls: Arc::clone(&b_calls),
        restarted: AtomicBool::new(false),
    }));
    let runner = GlideRunner::from_shared_backend(
        Arc::new(DesktopBackend::Demo),
        Arc::new(planners),
        Arc::new(VoiceRegistry::new()),
        ProviderSpec::parse("restart-app:test-model").expect("valid spec"),
        ExecutionMode::Live,
    )
    .with_axp_native(reg)
    .with_config(RunConfig {
        observe_screen: false,
        observe_a11y: false,
        max_turns: 3,
        ..RunConfig::default()
    });

    let outcome = runner
        .run("read note")
        .await
        .expect("runner replans after app generation change");
    assert_eq!(a_calls.load(Ordering::SeqCst), 0);
    assert_eq!(b_calls.load(Ordering::SeqCst), 0);
    assert!(outcome.steps.iter().any(|s| {
        !s.executed
            && matches!(
                &s.outcome,
                Some(gliderun_types::ActionOutcome::PreconditionChanged { reason })
                    if reason.contains("generation changed")
            )
    }));
    assert_eq!(
        outcome.done_summary.as_deref(),
        Some("replanned after app restart")
    );
}

fn focused_field(name: &str, y: i32) -> axp_cu::A11yNode {
    axp_cu::A11yNode {
        role: "textfield".into(),
        name: name.into(),
        text: String::new(),
        x: 10,
        y,
        w: 180,
        h: 30,
        editable: true,
        focused: true,
    }
}

/// Email has the focus, a click moves it to Search, and the same turn then types.
async fn type_after_click(change: impl FnOnce(&mut ScriptedMockBackend)) -> StepReport {
    let mut backend = ScriptedMockBackend::new(vec![], vec![], None);
    backend.focused = std::sync::Mutex::new(Some(focused_field("Email", 20)));
    backend.focus_on_click = Some(focused_field("Search", 80));
    change(&mut backend);
    let runner = runner_with_scripted(
        backend,
        vec![
            vec![
                Action::Click {
                    x: 100,
                    y: 95,
                    button: "left".to_string(),
                    double: false,
                    surface: None,
                },
                Action::TypeText {
                    text: "weather".into(),
                    press_enter: false,
                },
            ],
            vec![Action::Done {
                summary: "done".into(),
            }],
        ],
    )
    .with_config(RunConfig {
        observe_screen: false,
        observe_a11y: true,
        ..RunConfig::default()
    });
    let outcome = runner
        .run("search the weather")
        .await
        .expect("run succeeds");
    outcome
        .steps
        .into_iter()
        .find(|s| matches!(s.action, Action::TypeText { .. }))
        .expect("the text step is reported")
}

#[tokio::test]
async fn typing_after_a_click_that_moved_the_focus_is_not_refused() {
    let typed = type_after_click(|_| {}).await;
    assert!(typed.executed, "got {:?}", typed.outcome);
}

#[tokio::test]
async fn typing_after_a_click_is_refused_if_the_focus_moves_on() {
    let typed = type_after_click(|b| b.focus_lost_to = Some(focused_field("Chat", 140))).await;
    assert!(!typed.executed, "got {:?}", typed.outcome);
}

#[tokio::test]
async fn typing_after_a_click_is_refused_if_the_new_focus_cannot_be_read() {
    let typed = type_after_click(|b| b.focus_unreadable = true).await;
    assert!(!typed.executed, "got {:?}", typed.outcome);
}
