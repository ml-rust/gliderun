//! Passive trace event broadcast bus and JSONL replay writer.

use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use tokio::io::AsyncWriteExt;
use tokio::sync::broadcast;
use tokio::sync::broadcast::error::RecvError;

use crate::safety::RiskLevel;
use crate::state::{RecoveryLevel, RunPhase, StepOutcomeKind};

/// Passive telemetry event emitted during a [`crate::GlideRunner`] run.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum TraceEvent {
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

#[cfg(test)]
mod tests {
    use super::*;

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
                TraceEvent::TurnStarted { .. }
                | TraceEvent::ActionPlanned { .. }
                | TraceEvent::GuardianChecked { .. }
                | TraceEvent::ActionExecuted { .. }
                | TraceEvent::SupervisorDecision { .. }
                | TraceEvent::PhaseChanged { .. } => {}
            }
        }

        let _ = std::fs::remove_file(&path);
    }
}
