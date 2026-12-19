//! Passive trace event broadcast bus and JSONL replay writer.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use tokio::io::AsyncWriteExt;
use tokio::sync::broadcast;
use tokio::sync::broadcast::error::RecvError;

use crate::error::{GlideError, GlideResult};
use crate::runner::ExecutionMode;
use crate::safety::RiskLevel;
use crate::session::{InputSource, TurnOutcome};
use crate::state::{RecoveryLevel, RunPhase, StepOutcomeKind};

/// Passive telemetry event emitted during a [`crate::GlideRunner`] run.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum TraceEvent {
    RunStarted {
        run_id: u64,
        prompt: String,
        input_source: InputSource,
        mode: ExecutionMode,
        provider: String,
        timestamp_ms: u64,
    },
    RunFinished {
        run_id: u64,
        outcome: TurnOutcome,
        turns: usize,
        reason: Option<String>,
        timestamp_ms: u64,
    },
    TurnStarted {
        turn: usize,
        structural_hash: Option<u64>,
        timestamp_ms: u64,
    },
    ActionPlanned {
        turn: usize,
        step: usize,
        dsl: String,
        timestamp_ms: u64,
    },
    GuardianChecked {
        turn: usize,
        step: usize,
        dsl: String,
        risk: RiskLevel,
        reason: String,
        target_summary: Option<String>,
        timestamp_ms: u64,
    },
    ActionExecuted {
        turn: usize,
        step: usize,
        dsl: String,
        outcome: StepOutcomeKind,
        patch_changed: Option<bool>,
        patch_delta: Option<f32>,
        latency_ms: u64,
        timestamp_ms: u64,
    },
    SupervisorDecision {
        turn: usize,
        kind: String,
        level: RecoveryLevel,
        reason: String,
        timestamp_ms: u64,
    },
    PhaseChanged {
        turn: usize,
        phase: RunPhase,
        recovery_level: RecoveryLevel,
        timestamp_ms: u64,
    },
    UserDecision {
        #[serde(alias = "ts_ms")]
        timestamp_ms: u64,
        turn: usize,
        kind: String,
        decision: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        detail: Option<String>,
    },
    /// Explicit session-level boundary marker (e.g. `user_new_chat`, `idle_timeout`, `app_exit`)
    /// so logs clearly distinguish intentional conversation resets from bugs or crashes.
    SessionEvent {
        kind: String,
        reason: String,
        timestamp_ms: u64,
    },
    /// Voice capture, VAD, Smart Turn, running-guard, STT, and voice-command telemetry.
    VoiceEvent {
        stage: String,
        outcome: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        detail: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        latency_ms: Option<u64>,
        timestamp_ms: u64,
    },
    /// Act-time screen drift detected before executing a Tier-1 action.
    DriftDetected {
        turn: usize,
        target_label: String,
        reason: String,
        timestamp_ms: u64,
    },
    /// In-flight plan aborted because external screen or window state changed before execution.
    StalePlanAborted {
        turn: usize,
        reason: String,
        actions_executed: usize,
        timestamp_ms: u64,
    },
    /// Secure input fields were masked or a frame was held before remote transmission.
    SecureFieldMasked {
        turn: usize,
        masked_rects: usize,
        held_frame: bool,
        reason: String,
        timestamp_ms: u64,
    },
    /// Speculative speech-onset A11y snapshot was reused in `observe()`.
    SpeculativePrefetchHit { timestamp_ms: u64, age_ms: u64 },
    /// A speculative mid-utterance action diverged from the final utterance.
    SpeculationFalseFire {
        timestamp_ms: u64,
        consumed_prefix: String,
        final_text: String,
    },
    /// Emitted when a background-window action is blocked because focus fallback is disabled.
    BackgroundFallbackBlocked {
        timestamp_ms: u64,
        action: String,
        reason: String,
    },
}

/// Non-blocking broadcast bus for [`TraceEvent`] observers.
#[derive(Clone)]
pub struct TraceBus {
    tx: broadcast::Sender<TraceEvent>,
}

impl TraceBus {
    /// Creates a new [`TraceBus`] with the given channel capacity.
    pub fn new(capacity: usize) -> Self {
        let (tx, _) = broadcast::channel(capacity.max(1));
        Self { tx }
    }

    /// Emits a [`TraceEvent`] to all active subscribers without blocking.
    pub fn emit(&self, event: TraceEvent) {
        let _ = self.tx.send(event);
    }

    /// Subscribes to future [`TraceEvent`]s on this bus.
    pub fn subscribe(&self) -> broadcast::Receiver<TraceEvent> {
        self.tx.subscribe()
    }
}

impl Default for TraceBus {
    fn default() -> Self {
        Self::new(256)
    }
}

/// Returns the current Unix timestamp in milliseconds.
pub fn now_timestamp_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

/// Spawns a background task that appends [`TraceEvent`]s as JSONL to `path`.
///
/// Creates parent directories if needed, skips lagged messages without crashing,
/// and stops cleanly when all [`TraceBus`] senders are dropped.
pub fn spawn_jsonl_trace_writer(
    mut rx: broadcast::Receiver<TraceEvent>,
    path: PathBuf,
) -> tokio::task::JoinHandle<std::io::Result<usize>> {
    tokio::spawn(async move {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            tokio::fs::create_dir_all(parent).await?;
        }

        let mut file = tokio::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .await?;

        let mut count = 0usize;
        loop {
            match rx.recv().await {
                Ok(event) => {
                    let mut line = serde_json::to_string(&event).map_err(std::io::Error::other)?;
                    line.push('\n');
                    file.write_all(line.as_bytes()).await?;
                    count += 1;
                }
                Err(RecvError::Lagged(_)) => continue,
                Err(RecvError::Closed) => break,
            }
        }

        file.flush().await?;
        Ok(count)
    })
}

/// Returns the default directory for persisted session files (`<local_data_dir>/gliderun/sessions`).
pub fn default_sessions_dir() -> PathBuf {
    crate::session::default_sessions_dir()
        .unwrap_or_else(|| std::env::temp_dir().join("gliderun").join("sessions"))
}

/// Returns the default directory for persisted trace logs (`<local_data_dir>/gliderun/sessions/traces`).
pub fn default_traces_dir() -> PathBuf {
    default_sessions_dir().join("traces")
}

fn event_timestamp_ms(ev: &TraceEvent) -> u64 {
    match ev {
        TraceEvent::RunStarted { timestamp_ms, .. }
        | TraceEvent::RunFinished { timestamp_ms, .. }
        | TraceEvent::TurnStarted { timestamp_ms, .. }
        | TraceEvent::ActionPlanned { timestamp_ms, .. }
        | TraceEvent::GuardianChecked { timestamp_ms, .. }
        | TraceEvent::ActionExecuted { timestamp_ms, .. }
        | TraceEvent::SupervisorDecision { timestamp_ms, .. }
        | TraceEvent::PhaseChanged { timestamp_ms, .. }
        | TraceEvent::UserDecision { timestamp_ms, .. }
        | TraceEvent::SessionEvent { timestamp_ms, .. }
        | TraceEvent::VoiceEvent { timestamp_ms, .. }
        | TraceEvent::DriftDetected { timestamp_ms, .. }
        | TraceEvent::StalePlanAborted { timestamp_ms, .. }
        | TraceEvent::SecureFieldMasked { timestamp_ms, .. }
        | TraceEvent::SpeculativePrefetchHit { timestamp_ms, .. }
        | TraceEvent::SpeculationFalseFire { timestamp_ms, .. }
        | TraceEvent::BackgroundFallbackBlocked { timestamp_ms, .. } => *timestamp_ms,
    }
}

/// Formats a slice of [`TraceEvent`]s as a human-readable timestamped plain-text log.
pub fn format_trace_events_txt(events: &[TraceEvent]) -> String {
    let mut out = String::new();
    let base_ts = events.first().map(event_timestamp_ms).unwrap_or(0);
    let fmt_rel = |ts: u64| -> String {
        let elapsed_s = ts.saturating_sub(base_ts) as f64 / 1000.0;
        format!("+{elapsed_s:.1}s")
    };
    for ev in events {
        match ev {
            TraceEvent::RunStarted {
                run_id,
                prompt,
                input_source,
                mode,
                provider,
                timestamp_ms,
            } => {
                let rel = fmt_rel(*timestamp_ms);
                let _ = writeln!(
                    out,
                    "[{rel}] run={run_id} started source={input_source:?} mode={mode:?} provider={provider} prompt={prompt:?}"
                );
            }
            TraceEvent::RunFinished {
                run_id,
                outcome,
                turns,
                reason,
                timestamp_ms,
            } => {
                let rel = fmt_rel(*timestamp_ms);
                let reason_str = reason.as_deref().unwrap_or("none");
                let _ = writeln!(
                    out,
                    "[{rel}] run={run_id} finished outcome={outcome:?} turns={turns} reason={reason_str}"
                );
            }
            TraceEvent::TurnStarted {
                turn,
                structural_hash,
                timestamp_ms,
            } => {
                let rel = fmt_rel(*timestamp_ms);
                let _ = writeln!(
                    out,
                    "[{rel}] turn={turn} turn_started hash={structural_hash:?}"
                );
            }
            TraceEvent::ActionPlanned {
                turn,
                step,
                dsl,
                timestamp_ms,
            } => {
                let rel = fmt_rel(*timestamp_ms);
                let _ = writeln!(out, "[{rel}] turn={turn} step={step} action_planned: {dsl}");
            }
            TraceEvent::GuardianChecked {
                turn,
                step,
                dsl,
                risk,
                reason,
                timestamp_ms,
                ..
            } => {
                let _ = writeln!(
                    out,
                    "[{}] turn={turn} step={step} guardian={risk:?}: {dsl} ({reason})",
                    fmt_rel(*timestamp_ms)
                );
            }
            TraceEvent::ActionExecuted {
                turn,
                step,
                dsl,
                outcome,
                latency_ms,
                timestamp_ms,
                ..
            } => {
                let _ = writeln!(
                    out,
                    "[{}] turn={turn} step={step} action_executed={outcome:?} ({latency_ms}ms): {dsl}",
                    fmt_rel(*timestamp_ms)
                );
            }
            TraceEvent::SupervisorDecision {
                turn,
                kind,
                level,
                reason,
                timestamp_ms,
            } => {
                let _ = writeln!(
                    out,
                    "[{}] turn={turn} supervisor={kind} ({level:?}): {reason}",
                    fmt_rel(*timestamp_ms)
                );
            }
            TraceEvent::PhaseChanged {
                turn,
                phase,
                recovery_level,
                timestamp_ms,
            } => {
                let _ = writeln!(
                    out,
                    "[{}] turn={turn} phase={phase:?} recovery={recovery_level:?}",
                    fmt_rel(*timestamp_ms)
                );
            }
            TraceEvent::UserDecision {
                timestamp_ms,
                turn,
                kind,
                decision,
                detail,
            } => {
                let detail_str = detail
                    .as_deref()
                    .map(|d| format!(" detail={d:?}"))
                    .unwrap_or_default();
                let _ = writeln!(
                    out,
                    "[{}] turn={turn} user_decision kind={kind}: {decision}{detail_str}",
                    fmt_rel(*timestamp_ms)
                );
            }
            TraceEvent::SessionEvent {
                kind,
                reason,
                timestamp_ms,
            } => {
                let _ = writeln!(
                    out,
                    "[{}] session_event kind={kind} reason={reason}",
                    fmt_rel(*timestamp_ms)
                );
            }
            TraceEvent::VoiceEvent {
                stage,
                outcome,
                detail,
                latency_ms,
                timestamp_ms,
            } => {
                let latency_str = latency_ms
                    .map(|ms| format!(" ({ms}ms)"))
                    .unwrap_or_default();
                let detail_str = detail
                    .as_deref()
                    .map(|d| format!(" detail={d:?}"))
                    .unwrap_or_default();
                let _ = writeln!(
                    out,
                    "[{}] voice stage={stage} outcome={outcome}{latency_str}{detail_str}",
                    fmt_rel(*timestamp_ms)
                );
            }
            TraceEvent::DriftDetected {
                turn,
                target_label,
                reason,
                timestamp_ms,
            } => {
                let _ = writeln!(
                    out,
                    "[{}] turn={turn} drift_detected target={target_label:?}: {reason}",
                    fmt_rel(*timestamp_ms)
                );
            }
            TraceEvent::StalePlanAborted {
                turn,
                reason,
                actions_executed,
                timestamp_ms,
            } => {
                let _ = writeln!(
                    out,
                    "[{}] turn={turn} stale_plan_aborted actions={actions_executed}: {reason}",
                    fmt_rel(*timestamp_ms)
                );
            }
            TraceEvent::SecureFieldMasked {
                turn,
                masked_rects,
                held_frame,
                reason,
                timestamp_ms,
            } => {
                let _ = writeln!(
                    out,
                    "[{}] turn={turn} secure_field_masked rects={masked_rects} held={held_frame}: {reason}",
                    fmt_rel(*timestamp_ms)
                );
            }
            TraceEvent::SpeculativePrefetchHit {
                timestamp_ms,
                age_ms,
            } => {
                let _ = writeln!(
                    out,
                    "[{}] speculative_prefetch_hit age_ms={age_ms}",
                    fmt_rel(*timestamp_ms)
                );
            }
            TraceEvent::SpeculationFalseFire {
                timestamp_ms,
                consumed_prefix,
                final_text,
            } => {
                let _ = writeln!(
                    out,
                    "[{}] speculation_false_fire consumed={consumed_prefix:?} final={final_text:?}",
                    fmt_rel(*timestamp_ms)
                );
            }
            TraceEvent::BackgroundFallbackBlocked {
                timestamp_ms,
                action,
                reason,
            } => {
                let _ = writeln!(
                    out,
                    "[{}] background_fallback_blocked action={action:?} reason={reason:?}",
                    fmt_rel(*timestamp_ms)
                );
            }
        }
    }
    out
}

/// Exports `events` to a `.jsonl` or `.txt` file, creating parent directories if needed.
/// When `dest_path` is `None`, writes to `default_traces_dir()/exports/export-<unix_ts>.<ext>`.
pub fn export_session_log_to_file(
    events: &[TraceEvent],
    format: &str,
    dest_path: Option<&Path>,
) -> GlideResult<PathBuf> {
    let ext = match format.trim().to_ascii_lowercase().as_str() {
        "jsonl" => "jsonl",
        "txt" | "text" => "txt",
        other => {
            return Err(GlideError::InvalidInput(format!(
                "unsupported session log format '{other}' (expected 'jsonl' or 'txt')"
            )));
        }
    };

    let path = match dest_path {
        Some(p) => p.to_path_buf(),
        None => {
            let ts = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs();
            default_traces_dir()
                .join("exports")
                .join(format!("export-{ts}.{ext}"))
        }
    };

    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .map_err(|e| crate::GlideError::Trajectory(e.to_string()))?;
    }

    let content = if ext == "jsonl" {
        let mut buf = String::new();
        for ev in events {
            let line = serde_json::to_string(ev)
                .map_err(|e| crate::GlideError::Trajectory(e.to_string()))?;
            buf.push_str(&line);
            buf.push('\n');
        }
        buf
    } else {
        format_trace_events_txt(events)
    };

    std::fs::write(&path, content).map_err(|e| crate::GlideError::Trajectory(e.to_string()))?;
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn drift_detected_formats_and_round_trips() {
        let ev = TraceEvent::DriftDetected {
            turn: 2,
            target_label: "Save".to_string(),
            reason: "patch changed (0.42)".to_string(),
            timestamp_ms: 1500,
        };
        let json = serde_json::to_string(&ev).expect("serialize");
        let parsed: TraceEvent = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(event_timestamp_ms(&parsed), 1500);
        let txt = format_trace_events_txt(&[parsed]);
        assert!(txt.contains("turn=2 drift_detected target=\"Save\": patch changed (0.42)"));
    }

    #[test]
    fn stale_plan_aborted_formats_and_round_trips() {
        let ev = TraceEvent::StalePlanAborted {
            turn: 3,
            reason: "active_window_changed".to_string(),
            actions_executed: 1,
            timestamp_ms: 2500,
        };
        let json = serde_json::to_string(&ev).expect("serialize");
        let parsed: TraceEvent = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(event_timestamp_ms(&parsed), 2500);
        let txt = format_trace_events_txt(&[parsed]);
        assert!(txt.contains("turn=3 stale_plan_aborted actions=1: active_window_changed"));
    }

    #[tokio::test]
    async fn trace_bus_emits_and_writes_valid_jsonl_replay_file() {
        let mut path = std::env::temp_dir();
        let pid = std::process::id();
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        path.push(format!("gliderun_trace_test_{pid}_{nanos}.jsonl"));

        let bus = TraceBus::default();
        let handle = spawn_jsonl_trace_writer(bus.subscribe(), path.clone());

        bus.emit(TraceEvent::TurnStarted {
            turn: 0,
            structural_hash: Some(42),
            timestamp_ms: now_timestamp_ms(),
        });
        bus.emit(TraceEvent::ActionPlanned {
            turn: 0,
            step: 0,
            dsl: "click(10, 20)".to_string(),
            timestamp_ms: now_timestamp_ms(),
        });
        bus.emit(TraceEvent::GuardianChecked {
            turn: 0,
            step: 0,
            dsl: "click(10, 20)".to_string(),
            risk: RiskLevel::Safe,
            reason: "ok".to_string(),
            target_summary: Some("button".to_string()),
            timestamp_ms: now_timestamp_ms(),
        });
        bus.emit(TraceEvent::ActionExecuted {
            turn: 0,
            step: 0,
            dsl: "click(10, 20)".to_string(),
            outcome: StepOutcomeKind::Succeeded,
            patch_changed: Some(true),
            patch_delta: Some(0.5),
            latency_ms: 12,
            timestamp_ms: now_timestamp_ms(),
        });
        bus.emit(TraceEvent::SupervisorDecision {
            turn: 0,
            kind: "replan".to_string(),
            level: RecoveryLevel::L2Pivot,
            reason: "no change".to_string(),
            timestamp_ms: now_timestamp_ms(),
        });
        bus.emit(TraceEvent::PhaseChanged {
            turn: 0,
            phase: RunPhase::Done,
            recovery_level: RecoveryLevel::L0Healthy,
            timestamp_ms: now_timestamp_ms(),
        });

        drop(bus);
        let written = handle.await.unwrap().unwrap();
        assert_eq!(written, 6);

        let content = std::fs::read_to_string(&path).unwrap();
        let lines: Vec<&str> = content.lines().collect();
        assert_eq!(lines.len(), 6);
        for line in lines {
            let parsed: TraceEvent = serde_json::from_str(line).unwrap();
            match parsed {
                TraceEvent::RunStarted { .. }
                | TraceEvent::RunFinished { .. }
                | TraceEvent::SessionEvent { .. }
                | TraceEvent::VoiceEvent { .. }
                | TraceEvent::TurnStarted { .. }
                | TraceEvent::ActionPlanned { .. }
                | TraceEvent::GuardianChecked { .. }
                | TraceEvent::ActionExecuted { .. }
                | TraceEvent::SupervisorDecision { .. }
                | TraceEvent::PhaseChanged { .. }
                | TraceEvent::UserDecision { .. }
                | TraceEvent::DriftDetected { .. }
                | TraceEvent::StalePlanAborted { .. }
                | TraceEvent::SecureFieldMasked { .. }
                | TraceEvent::SpeculativePrefetchHit { .. }
                | TraceEvent::SpeculationFalseFire { .. }
                | TraceEvent::BackgroundFallbackBlocked { .. } => {}
            }
        }

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn export_session_log_roundtrip_jsonl_and_txt() {
        let events = vec![
            TraceEvent::TurnStarted {
                turn: 1,
                structural_hash: Some(99),
                timestamp_ms: 1_700_000_000_000,
            },
            TraceEvent::ActionExecuted {
                turn: 1,
                step: 0,
                dsl: "click \"Dark\"".to_string(),
                outcome: StepOutcomeKind::Succeeded,
                patch_changed: Some(true),
                patch_delta: Some(0.4),
                latency_ms: 15,
                timestamp_ms: 1_700_000_000_050,
            },
        ];

        let pid = std::process::id();
        let jsonl_path = std::env::temp_dir().join(format!("gliderun_export_test_{pid}.jsonl"));
        let txt_path = std::env::temp_dir().join(format!("gliderun_export_test_{pid}.txt"));

        let written_jsonl =
            export_session_log_to_file(&events, "jsonl", Some(&jsonl_path)).unwrap();
        assert_eq!(written_jsonl, jsonl_path);
        let jsonl_raw = std::fs::read_to_string(&jsonl_path).unwrap();
        let lines: Vec<&str> = jsonl_raw.lines().collect();
        assert_eq!(lines.len(), 2);
        let parsed: TraceEvent = serde_json::from_str(lines[1]).unwrap();
        assert!(matches!(parsed, TraceEvent::ActionExecuted { .. }));

        let written_txt = export_session_log_to_file(&events, "txt", Some(&txt_path)).unwrap();
        assert_eq!(written_txt, txt_path);
        let txt_raw = std::fs::read_to_string(&txt_path).unwrap();
        assert!(txt_raw.contains("click \"Dark\""));
        assert!(txt_raw.contains("turn=1"));

        let _ = std::fs::remove_file(&jsonl_path);
        let _ = std::fs::remove_file(&txt_path);
    }

    #[test]
    fn secure_field_masked_round_trips_json() {
        let ev = TraceEvent::SecureFieldMasked {
            turn: 2,
            masked_rects: 3,
            held_frame: true,
            reason: "a11y_unavailable".into(),
            timestamp_ms: 12345,
        };
        let json = serde_json::to_string(&ev).expect("serialize");
        let back: TraceEvent = serde_json::from_str(&json).expect("deserialize");
        assert!(matches!(
            back,
            TraceEvent::SecureFieldMasked {
                turn: 2,
                masked_rects: 3,
                held_frame: true,
                timestamp_ms: 12345,
                ..
            }
        ));
    }

    #[test]
    fn format_trace_events_txt_uses_relative_timestamps() {
        let events = vec![
            TraceEvent::RunStarted {
                run_id: 1,
                prompt: "test".into(),
                input_source: InputSource::Typed,
                mode: ExecutionMode::Confirm,
                provider: "demo".into(),
                timestamp_ms: 1_797_547_900_000,
            },
            TraceEvent::TurnStarted {
                turn: 1,
                structural_hash: None,
                timestamp_ms: 1_797_547_904_600,
            },
        ];
        let txt = format_trace_events_txt(&events);
        assert!(txt.contains("[+0.0s]"), "got: {txt}");
        assert!(txt.contains("[+4.6s]"), "got: {txt}");
        assert!(!txt.contains("1797547900000ms"), "got: {txt}");
    }

    #[test]
    fn voice_event_serializes_and_formats_readably() {
        let events = vec![
            TraceEvent::RunStarted {
                run_id: 1,
                prompt: "voice".into(),
                input_source: InputSource::Voice,
                mode: ExecutionMode::Confirm,
                provider: "demo".into(),
                timestamp_ms: 1_797_547_900_000,
            },
            TraceEvent::VoiceEvent {
                stage: "smart_turn".into(),
                outcome: "waiting_more".into(),
                detail: Some("prob=0.312 waited_ms=0".into()),
                latency_ms: Some(38),
                timestamp_ms: 1_797_547_900_500,
            },
        ];
        let json = serde_json::to_string(&events[1]).expect("serialize VoiceEvent");
        assert!(json.contains("\"event\":\"voice_event\""), "got: {json}");
        assert!(json.contains("\"stage\":\"smart_turn\""), "got: {json}");

        let txt = format_trace_events_txt(&events);
        assert!(
            txt.contains("[+0.5s] voice stage=smart_turn outcome=waiting_more (38ms)"),
            "got: {txt}"
        );
        assert!(txt.contains("prob=0.312 waited_ms=0"), "got: {txt}");
    }
}
