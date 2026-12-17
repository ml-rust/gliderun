//! Local trajectory memory and System-1 policy helpers built on `axp-cu-reactive 0.7`.
//!
//! Records compact [`TrajectoryRecord`] entries as newline-delimited JSON
//! (`~/.local/share/gliderun/trajectories.jsonl`) without storing raw screen bytes,
//! providing an offline dataset for training or evaluating future non-autoregressive
//! System-1 policies (e.g. JEPA / typed decision models).

use std::fs::{self, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};

use axp_cu::reactive::{ActionCandidate, CandidateAction, TrajectoryRecord};

use crate::action::Action;
use crate::error::{GlideError, GlideResult};

/// Returns the default local trajectory log path (`GLIDERUN_TRAJECTORY_LOG` or
/// `~/.local/share/gliderun/trajectories.jsonl`).
#[must_use]
pub fn default_trajectory_path() -> Option<PathBuf> {
    if let Ok(explicit) = std::env::var("GLIDERUN_TRAJECTORY_LOG") {
        let trimmed = explicit.trim();
        if !trimmed.is_empty() {
            return Some(PathBuf::from(trimmed));
        }
    }
    if let Ok(xdg) = std::env::var("XDG_DATA_HOME") {
        let trimmed = xdg.trim();
        if !trimmed.is_empty() {
            return Some(
                PathBuf::from(trimmed)
                    .join("gliderun")
                    .join("trajectories.jsonl"),
            );
        }
    }
    if let Ok(local_app) = std::env::var("LOCALAPPDATA") {
        let trimmed = local_app.trim();
        if !trimmed.is_empty() {
            return Some(
                PathBuf::from(trimmed)
                    .join("gliderun")
                    .join("trajectories.jsonl"),
            );
        }
    }
    #[cfg(windows)]
    let home_var = std::env::var("HOME").or_else(|_| std::env::var("USERPROFILE"));
    #[cfg(not(windows))]
    let home_var = std::env::var("HOME");
    home_var.ok().map(|home| {
        PathBuf::from(home)
            .join(".local")
            .join("share")
            .join("gliderun")
            .join("trajectories.jsonl")
    })
}

/// Append-only local JSONL logger for [`TrajectoryRecord`] entries.
#[derive(Debug, Clone)]
pub struct TrajectoryLogger {
    path: PathBuf,
}

impl TrajectoryLogger {
    /// Creates a logger writing to `path`.
    #[must_use]
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into() }
    }

    /// Creates a logger at [`default_trajectory_path`], if a home/data dir is available.
    #[must_use]
    pub fn default_location() -> Option<Self> {
        default_trajectory_path().map(Self::new)
    }

    /// Returns the underlying JSONL file path.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Appends a single [`TrajectoryRecord`] as one JSON line.
    pub fn append(&self, record: &TrajectoryRecord) -> GlideResult<()> {
        if let Some(parent) = self.path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|err| {
                GlideError::Trajectory(format!("failed to create trajectory dir: {err}"))
            })?;
        }
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)
            .map_err(|err| {
                GlideError::Trajectory(format!("failed to open trajectory log: {err}"))
            })?;
        let line =
            serde_json::to_string(record).map_err(|err| GlideError::Trajectory(err.to_string()))?;
        writeln!(file, "{line}").map_err(|err| {
            GlideError::Trajectory(format!("failed to write trajectory record: {err}"))
        })?;
        Ok(())
    }

    /// Reads all valid [`TrajectoryRecord`] lines from the JSONL file.
    pub fn read_all(&self) -> GlideResult<Vec<TrajectoryRecord>> {
        if !self.path.exists() {
            return Ok(Vec::new());
        }
        let file = fs::File::open(&self.path).map_err(|err| {
            GlideError::Trajectory(format!("failed to read trajectory log: {err}"))
        })?;
        let mut out = Vec::new();
        for line in BufReader::new(file).lines() {
            let line = line.map_err(|err| {
                GlideError::Trajectory(format!("failed to read trajectory line: {err}"))
            })?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            out.push(
                serde_json::from_str::<TrajectoryRecord>(trimmed)
                    .map_err(|err| GlideError::Trajectory(err.to_string()))?,
            );
        }
        Ok(out)
    }
}

/// Converts an `axp-cu-reactive` [`ActionCandidate`] into a Gliderun [`Action`],
/// converting physical candidate coordinates into input coordinates when `display`
/// uses [`axp_cu::InputCoordSpace::LogicalPoints`] (e.g. macOS Retina).
#[must_use]
pub fn candidate_to_action_for_display(
    candidate: &ActionCandidate,
    display: Option<&axp_cu::DisplayGeometry>,
) -> Option<Action> {
    let to_input = |x: f32, y: f32| -> (i32, i32) {
        match display {
            Some(d) if d.input_space == axp_cu::InputCoordSpace::LogicalPoints => d
                .to_input_coords(
                    f64::from(x),
                    f64::from(y),
                    axp_cu::CoordSpace::Physical,
                    None,
                ),
            _ => (x.round() as i32, y.round() as i32),
        }
    };
    match &candidate.action {
        CandidateAction::Click { x, y } => {
            let (ix, iy) = to_input(*x, *y);
            Some(Action::Click {
                x: ix,
                y: iy,
                button: "left".to_string(),
                double: false,
            })
        }
        CandidateAction::Type { text, .. } => Some(Action::TypeText {
            text: text.clone().unwrap_or_default(),
            press_enter: false,
        }),
        CandidateAction::Hotkey { keys } => Some(Action::Hotkey { keys: keys.clone() }),
        CandidateAction::Scroll { x, y, dy, .. } => {
            let (ix, iy) = to_input(*x, *y);
            Some(Action::Scroll {
                x: ix,
                y: iy,
                clicks: *dy,
            })
        }
        CandidateAction::Drag {
            from_x,
            from_y,
            to_x,
            to_y,
        } => {
            let (fx, fy) = to_input(*from_x, *from_y);
            let (tx, ty) = to_input(*to_x, *to_y);
            Some(Action::Drag {
                from_x: fx,
                from_y: fy,
                to_x: tx,
                to_y: ty,
                button: "left".to_string(),
                duration_ms: 250,
            })
        }
        CandidateAction::Semantic { .. } => None,
    }
}

/// Converts an `axp-cu-reactive` [`ActionCandidate`] into a Gliderun [`Action`].
#[must_use]
pub fn candidate_to_action(candidate: &ActionCandidate) -> Option<Action> {
    match &candidate.action {
        CandidateAction::Click { x, y } => Some(Action::Click {
            x: x.round() as i32,
            y: y.round() as i32,
            button: "left".to_string(),
            double: false,
        }),
        CandidateAction::Type { text, .. } => Some(Action::TypeText {
            text: text.clone().unwrap_or_default(),
            press_enter: false,
        }),
        CandidateAction::Hotkey { keys } => Some(Action::Hotkey { keys: keys.clone() }),
        CandidateAction::Scroll { x, y, dy, .. } => Some(Action::Scroll {
            x: x.round() as i32,
            y: y.round() as i32,
            clicks: *dy,
        }),
        CandidateAction::Drag {
            from_x,
            from_y,
            to_x,
            to_y,
        } => Some(Action::Drag {
            from_x: from_x.round() as i32,
            from_y: from_y.round() as i32,
            to_x: to_x.round() as i32,
            to_y: to_y.round() as i32,
            button: "left".to_string(),
            duration_ms: 250,
        }),
        CandidateAction::Semantic { .. } => None,
    }
}

#[cfg(test)]
mod tests {
    use axp_cu::reactive::{BoundingBox, CandidateSource, ExecutionTier};

    use super::*;

    #[test]
    fn candidate_to_action_for_display_scales_only_logical_points() {
        let cand = ActionCandidate {
            id: "1".to_string(),
            action: CandidateAction::Click { x: 200.0, y: 400.0 },
            source: CandidateSource::Visual,
            role: Some("button".to_string()),
            label: Some("Save".to_string()),
            bbox: Some(BoundingBox {
                x: 190.0,
                y: 390.0,
                width: 20.0,
                height: 20.0,
            }),
            prior_confidence: 0.9,
        };

        let retina = axp_cu::DisplayGeometry {
            origin_x: 0,
            origin_y: 0,
            width_pt: 1440,
            height_pt: 900,
            physical_origin_x: 0,
            physical_origin_y: 0,
            physical_width: 2880,
            physical_height: 1800,
            scale_factor: 2.0,
            input_space: axp_cu::InputCoordSpace::LogicalPoints,
        };
        assert_eq!(
            candidate_to_action_for_display(&cand, Some(&retina)),
            Some(Action::Click {
                x: 100,
                y: 200,
                button: "left".to_string(),
                double: false,
            })
        );

        let win_hidpi = axp_cu::DisplayGeometry {
            origin_x: 0,
            origin_y: 0,
            width_pt: 1280,
            height_pt: 720,
            physical_origin_x: 0,
            physical_origin_y: 0,
            physical_width: 1920,
            physical_height: 1080,
            scale_factor: 1.5,
            input_space: axp_cu::InputCoordSpace::PhysicalPixels,
        };
        assert_eq!(
            candidate_to_action_for_display(&cand, Some(&win_hidpi)),
            Some(Action::Click {
                x: 200,
                y: 400,
                button: "left".to_string(),
                double: false,
            })
        );
    }

    #[test]
    fn trajectory_logger_round_trips_records() {
        let dir = std::env::temp_dir().join(format!("gliderun-traj-{}", std::process::id()));
        let path = dir.join("trajectories.jsonl");
        let _ = fs::remove_file(&path);

        let logger = TrajectoryLogger::new(&path);
        let record = TrajectoryRecord {
            step: 1,
            goal: "Click Save".into(),
            frame_hash: Some(0x1234_5678),
            frame_dims: Some((1280, 720)),
            candidates: vec![ActionCandidate {
                id: "a11y:n1".into(),
                action: CandidateAction::Click { x: 120.0, y: 80.0 },
                source: CandidateSource::A11y,
                role: Some("button".into()),
                label: Some("Save".into()),
                bbox: None,
                prior_confidence: 1.0,
            }],
            chosen_id: Some("a11y:n1".into()),
            tier: ExecutionTier::Tier1Policy,
            escalated: false,
            changed: Some(true),
            changed_ratio: Some(0.15),
            latency_ms: 12,
        };

        logger.append(&record).expect("append trajectory");
        let loaded = logger.read_all().expect("read trajectories");
        assert_eq!(loaded, vec![record]);

        let _ = fs::remove_file(&path);
        let _ = fs::remove_dir(&dir);
    }

    #[test]
    fn converts_click_candidate_to_gliderun_action() {
        let cand = ActionCandidate {
            id: "a11y:btn1".into(),
            action: CandidateAction::Click { x: 412.6, y: 98.2 },
            source: CandidateSource::A11y,
            role: Some("button".into()),
            label: Some("Submit".into()),
            bbox: None,
            prior_confidence: 1.0,
        };
        assert_eq!(
            candidate_to_action(&cand),
            Some(Action::Click {
                x: 413,
                y: 98,
                button: "left".into(),
                double: false,
            })
        );
    }
}
