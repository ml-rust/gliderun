//! Shared zero-IO domain value types hoisted out of `runner`, `safety`,
//! `session`, `state`, `perception`, `execution`, and `provider` to break
//! cross-module circular dependencies.

use axp_cu::{InputCoordSpace, MonitorInfo, Rect};
use serde::{Deserialize, Serialize};

use crate::action::Action;

/// Controls how actions execute after passing the safety gate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionMode {
    /// Plan and evaluate actions without injecting OS events (stops after turn 1).
    DryRun,
    /// Execute `Safe` actions immediately; pause on `Confirm` actions.
    Confirm,
    /// Read-only visual coaching mode: emits annotations and blocks all desktop mutations.
    Guide,
    /// Execute both `Safe` and `Confirm` actions (`Blocked` actions are still refused).
    Live,
}

/// Sentinel monitor ID indicating all monitors stitched into a composite frame.
pub const ALL_MONITORS_SENTINEL: &str = "__all__";

/// Execution scope controlling whether the runner operates on the full desktop,
/// all stitched monitors, a specific monitor, or a pinned background window.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum ExecutionScope {
    /// Default full-desktop foreground execution.
    #[default]
    FullDesktop,
    /// All monitors stitched into a single composite frame.
    AllMonitors,
    /// Execution scoped to a single named monitor.
    Monitor { monitor_id: String },
    /// Execution scoped to an explicit subset of `2..N` monitors.
    Monitors { monitor_ids: Vec<String> },
    /// Pinned background window execution with strict identity verification.
    BackgroundWindow {
        window_id: String,
        pid: u32,
        process_start_time_ms: Option<u64>,
        allow_focus_fallback: bool,
    },
    /// Pinned multi-window execution across `2..K` selected windows.
    Windows {
        windows: Vec<PinnedWindowTarget>,
        allow_focus_fallback: bool,
    },
}

/// Identity-pinned window target inside [`ExecutionScope::Windows`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PinnedWindowTarget {
    pub window_id: String,
    pub pid: u32,
    #[serde(default)]
    pub process_start_time_ms: Option<u64>,
}

/// Risk classification assigned by the safety gate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RiskLevel {
    /// Non-destructive action that can execute immediately.
    Safe,
    /// Sensitive or irreversible action requiring explicit user confirmation in `Confirm` mode.
    Confirm,
    /// High-risk action triggered by untrusted screen content or ungrounded exfiltration;
    /// requires explicit user confirmation even in `Live` mode and ignores `ApproveAll`.
    ConfirmStrict,
    /// Disallowed action that will never execute automatically.
    Blocked,
}

/// Distinguishes inherent security blocks from read-only Guide mode mutation blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SafetyBlockKind {
    /// Inherent security violation (e.g. destructive command, executable URI scheme).
    Security,
    /// Attempted desktop mutation while running in read-only `ExecutionMode::Guide`.
    GuideMutationForbidden,
}

/// Outcome returned by the safety gate for a single action.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SafetyDecision {
    pub risk: RiskLevel,
    pub reason: String,
    #[serde(default)]
    pub block_kind: Option<SafetyBlockKind>,
}

/// Verdict returned by an optional semantic safety judge for ambiguous actions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SemanticJudgeVerdict {
    Safe,
    ConfirmStrict { reason: String },
}

/// User-configurable safety preset for web URL trust decisions.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SafetyPreset {
    Smooth,
    #[default]
    Balanced,
    Strict,
}

/// How [`TargetInfo`] was resolved from the current desktop observation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TargetSource {
    A11yNode,
    A11yHitTest,
    FocusedNode,
    OcrHit,
    Unknown,
}

/// Sanitized metadata describing the on-screen control targeted by an action.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TargetInfo {
    pub source: TargetSource,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nearby_text: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub editable: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bounds: Option<[i32; 4]>,
}

impl TargetInfo {
    /// Returns a compact, sanitized summary suitable for logs and safety diagnostics.
    #[must_use]
    pub fn summary(&self) -> String {
        let role = self.role.as_deref().unwrap_or("unknown");
        match self.name.as_deref().filter(|s| !s.is_empty()) {
            Some(name) => format!("{role}({name})"),
            None => role.to_string(),
        }
    }
}

/// Origin of a user prompt.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InputSource {
    #[default]
    Typed,
    Voice,
    Api,
}

/// Terminal outcome of a conversation turn.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TurnOutcome {
    #[default]
    Completed,
    Cancelled,
    Failed,
}

/// Single user/assistant interaction turn within a conversation session.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConversationTurn {
    pub timestamp_secs: u64,
    pub user_prompt: String,
    pub assistant_reply: Option<String>,
    pub actions: Vec<String>,
    pub active_app: Option<String>,
    #[serde(default)]
    pub source: InputSource,
    #[serde(default)]
    pub outcome: TurnOutcome,
}

/// High-level lifecycle phase of a single run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RunPhase {
    Idle,
    Observing,
    Planning,
    Executing,
    Verifying,
    Recovering,
    AwaitingConfirm,
    AwaitingUser,
    Paused,
    Done,
    Aborted,
}

/// Graduated recovery escalation level.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RecoveryLevel {
    L0Healthy,
    L1Nudge,
    L2Pivot,
    L3AskUser,
    L4Abort,
}

/// Outcome classification for a single executed or skipped step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StepOutcomeKind {
    Succeeded,
    NoOp,
    Blocked,
    StaleFlushed,
    Denied,
    Failed,
}

/// Origin of an [`ActionProposal`], used for policy strictness and auditing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProposalOrigin {
    Planner,
    Instant,
    Batch,
    Speculative,
    Live,
    System1,
}

/// Fine-grained phase reached while processing an [`ActionProposal`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionPhase {
    Preparing,
    Authorizing,
    WaitingResource,
    Dispatching,
    Verifying,
    Completed,
}

/// Concurrency policy controlling how `TaskSupervisor` handles a newly submitted task.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SubmissionPolicy {
    #[default]
    ReplaceForeground,
    Enqueue,
    Concurrent,
    RejectIfBusy,
}

/// Canonical identity of the observation against which an action was planned.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ObservationIdentity {
    pub revision: u64,
    pub window_id: Option<String>,
    pub window_title: Option<String>,
    pub surface_id: Option<String>,
    pub layout_revision: u64,
    pub focus_revision: u64,
    pub modal_revision: u64,
    #[serde(default)]
    pub focused_node_id: Option<String>,
    #[serde(default)]
    pub app_generation: Option<u64>,
    #[serde(default)]
    pub modal_fingerprint: Option<u64>,
}

/// Resource lock requirement classified before dispatching an action or observation.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", content = "app_id", rename_all = "snake_case")]
pub enum ResourceRequirement {
    ObservationShared,
    DesktopInput,
    AppShared(String),
    AppExclusive(String),
}

/// Environment invariants checked before policy evaluation and revalidated after
/// acquiring the desktop control lease.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Preconditions {
    pub expected_frame_seq: Option<u64>,
    pub expected_window_id: Option<String>,
    pub pinned_window_id: Option<String>,
    pub execution_scope: ExecutionScope,
    pub require_no_modal: bool,
    #[serde(default)]
    pub observation: Option<ObservationIdentity>,
}

/// Single proposed action entering the unified action executor.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActionProposal {
    pub id: String,
    pub task_id: u64,
    pub action: Action,
    pub target: Option<TargetInfo>,
    pub preconditions: Preconditions,
    pub expected_effect: Option<String>,
    pub origin: ProposalOrigin,
}

/// Terminal outcome produced by the unified action executor.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum ActionOutcome {
    Succeeded {
        output: String,
        changed: Option<bool>,
        changed_ratio: Option<f32>,
    },
    Failed {
        reason: String,
    },
    Rejected {
        risk: RiskLevel,
        reason: String,
        block_kind: Option<SafetyBlockKind>,
    },
    Cancelled {
        reason: String,
    },
    UnknownEffect {
        reason: String,
        requires_reconcile: bool,
    },
    PreconditionChanged {
        reason: String,
    },
}

impl ActionOutcome {
    #[must_use]
    pub fn is_succeeded(&self) -> bool {
        matches!(self, Self::Succeeded { .. })
    }

    #[must_use]
    pub fn requires_reconcile(&self) -> bool {
        matches!(
            self,
            Self::UnknownEffect {
                requires_reconcile: true,
                ..
            }
        )
    }
}

/// Classified side-effect level for an outbound AXP Native operation.
///
/// Missing, expired, or unverified operations MUST default to [`Self::Unknown`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EffectClass {
    ReadOnly,
    Mutating,
    Destructive,
    #[default]
    Unknown,
}

impl EffectClass {
    /// Derives [`EffectClass`] from a verified [`AxpCapabilityDescriptor`].
    #[must_use]
    pub fn from_descriptor(desc: &AxpCapabilityDescriptor) -> Self {
        if desc.destructive {
            Self::Destructive
        } else if desc.read_only {
            Self::ReadOnly
        } else {
            Self::Mutating
        }
    }
}

/// Metadata describing an operation exposed by an AXP Native application provider.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AxpCapabilityDescriptor {
    pub app_id: String,
    pub capability: String,
    pub operation: String,
    pub description: String,
    pub read_only: bool,
    pub destructive: bool,
    pub idempotent: bool,
    pub input_schema: Option<serde_json::Value>,
}

/// Result returned from invoking an AXP Native application operation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AxpInvokeResult {
    pub ok: bool,
    pub output: serde_json::Value,
    pub state_changed: bool,
    pub error: Option<String>,
}

/// Execution mechanisms ordered from most structured and reliable to least structured.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionMechanism {
    Deterministic,
    AxpNative,
    StructuredApi,
    BrowserCdp,
    Accessibility,
    Ocr,
    VisualCoordinate,
}

impl ExecutionMechanism {
    /// Returns the capability hierarchy rank (lower is preferred).
    #[must_use]
    pub fn priority_rank(&self) -> u8 {
        match self {
            Self::Deterministic => 0,
            Self::AxpNative => 1,
            Self::StructuredApi => 2,
            Self::BrowserCdp => 3,
            Self::Accessibility => 4,
            Self::Ocr => 5,
            Self::VisualCoordinate => 6,
        }
    }
}

/// Selects the highest-priority [`ExecutionMechanism`] from `available`.
#[must_use]
pub fn select_best_mechanism(available: &[ExecutionMechanism]) -> Option<ExecutionMechanism> {
    available
        .iter()
        .copied()
        .min_by_key(ExecutionMechanism::priority_rank)
}

/// Placement of a single monitor inside a stitched composite RGBA frame.
#[derive(Debug, Clone)]
pub struct CompositeMonitorPlacement {
    pub monitor: MonitorInfo,
    pub dst_x: u32,
    pub dst_y: u32,
    pub dst_w: u32,
    pub dst_h: u32,
    pub scale_x: f64,
    pub scale_y: f64,
}

/// Layout mapping between a stitched composite frame and desktop input coordinates.
#[derive(Debug, Clone)]
pub struct CompositeMonitorLayout {
    pub placements: Vec<CompositeMonitorPlacement>,
    pub virtual_origin_x: i64,
    pub virtual_origin_y: i64,
    pub composite_width: u32,
    pub composite_height: u32,
}

impl CompositeMonitorLayout {
    fn safe_scale(scale_factor: f32) -> f64 {
        let s = f64::from(scale_factor);
        if s.is_finite() && s > 0.0 { s } else { 1.0 }
    }

    fn placement_for_composite_px(&self, cx: f64, cy: f64) -> Option<&CompositeMonitorPlacement> {
        self.placements
            .iter()
            .find(|p| {
                let x0 = f64::from(p.dst_x);
                let y0 = f64::from(p.dst_y);
                let x1 = x0 + f64::from(p.dst_w);
                let y1 = y0 + f64::from(p.dst_h);
                cx >= x0 && cx < x1 && cy >= y0 && cy < y1
            })
            .or_else(|| {
                self.placements.iter().min_by(|a, b| {
                    let da = Self::dist_sq_to_placement(a, cx, cy);
                    let db = Self::dist_sq_to_placement(b, cx, cy);
                    da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
                })
            })
    }

    /// Maps composite frame pixel coordinates `(cx, cy)` to desktop input coordinates.
    #[must_use]
    pub fn composite_px_to_desktop_input(&self, cx: f64, cy: f64) -> (i32, i32) {
        let Some(p) = self.placement_for_composite_px(cx, cy) else {
            return (cx.round() as i32, cy.round() as i32);
        };

        let local_x = (cx - f64::from(p.dst_x)).clamp(0.0, f64::from(p.dst_w));
        let local_y = (cy - f64::from(p.dst_y)).clamp(0.0, f64::from(p.dst_h));
        let phys_local_x = if p.scale_x > 0.0 {
            local_x / p.scale_x
        } else {
            local_x
        };
        let phys_local_y = if p.scale_y > 0.0 {
            local_y / p.scale_y
        } else {
            local_y
        };
        let g = &p.monitor.geometry;
        match g.input_space {
            InputCoordSpace::LogicalPoints => {
                let sf = Self::safe_scale(g.scale_factor);
                let x = f64::from(g.origin_x) + phys_local_x / sf;
                let y = f64::from(g.origin_y) + phys_local_y / sf;
                (x.round() as i32, y.round() as i32)
            }
            InputCoordSpace::PhysicalPixels => {
                let x = f64::from(g.physical_origin_x) + phys_local_x;
                let y = f64::from(g.physical_origin_y) + phys_local_y;
                (x.round() as i32, y.round() as i32)
            }
        }
    }

    fn dist_sq_to_placement(p: &CompositeMonitorPlacement, cx: f64, cy: f64) -> f64 {
        let x0 = f64::from(p.dst_x);
        let y0 = f64::from(p.dst_y);
        let x1 = x0 + f64::from(p.dst_w);
        let y1 = y0 + f64::from(p.dst_h);
        let nx = cx.clamp(x0, x1);
        let ny = cy.clamp(y0, y1);
        let dx = cx - nx;
        let dy = cy - ny;
        dx * dx + dy * dy
    }

    /// Maps a desktop A11y rectangle into one or more composite pixel rectangles by intersecting
    /// against every overlapping monitor placement.
    #[must_use]
    pub fn desktop_a11y_rect_to_composite_rects(
        &self,
        rx: i32,
        ry: i32,
        rw: i32,
        rh: i32,
    ) -> Vec<Rect> {
        if rw <= 0 || rh <= 0 {
            return Vec::new();
        }
        let max_w = self.composite_width as f64;
        let max_h = self.composite_height as f64;
        let r_x0 = f64::from(rx);
        let r_y0 = f64::from(ry);
        let r_x1 = r_x0 + f64::from(rw);
        let r_y1 = r_y0 + f64::from(rh);
        let mut out = Vec::new();

        for p in &self.placements {
            let g = &p.monitor.geometry;
            let (m_x0, m_y0, m_x1, m_y1, to_phys_scale) = match g.input_space {
                InputCoordSpace::LogicalPoints => {
                    let sf = Self::safe_scale(g.scale_factor);
                    (
                        f64::from(g.origin_x),
                        f64::from(g.origin_y),
                        f64::from(g.origin_x) + f64::from(g.width_pt.max(1)),
                        f64::from(g.origin_y) + f64::from(g.height_pt.max(1)),
                        sf,
                    )
                }
                InputCoordSpace::PhysicalPixels => (
                    f64::from(g.physical_origin_x),
                    f64::from(g.physical_origin_y),
                    f64::from(g.physical_origin_x) + f64::from(g.physical_width.max(1)),
                    f64::from(g.physical_origin_y) + f64::from(g.physical_height.max(1)),
                    1.0,
                ),
            };
            let ix0 = r_x0.max(m_x0);
            let iy0 = r_y0.max(m_y0);
            let ix1 = r_x1.min(m_x1);
            let iy1 = r_y1.min(m_y1);
            if ix1 <= ix0 || iy1 <= iy0 {
                continue;
            }
            let cx0 =
                (f64::from(p.dst_x) + (ix0 - m_x0) * to_phys_scale * p.scale_x).clamp(0.0, max_w);
            let cy0 =
                (f64::from(p.dst_y) + (iy0 - m_y0) * to_phys_scale * p.scale_y).clamp(0.0, max_h);
            let cx1 =
                (f64::from(p.dst_x) + (ix1 - m_x0) * to_phys_scale * p.scale_x).clamp(0.0, max_w);
            let cy1 =
                (f64::from(p.dst_y) + (iy1 - m_y0) * to_phys_scale * p.scale_y).clamp(0.0, max_h);
            let x0 = cx0.floor().max(0.0) as i32;
            let y0 = cy0.floor().max(0.0) as i32;
            let x1 = cx1.ceil().min(max_w) as i32;
            let y1 = cy1.ceil().min(max_h) as i32;
            if x1 > x0 && y1 > y0 {
                out.push(Rect {
                    x: x0,
                    y: y0,
                    width: (x1 - x0) as u32,
                    height: (y1 - y0) as u32,
                });
            }
        }
        out
    }

    /// Maps a desktop input-space point `(x, y)` into composite pixel coordinates, if contained
    /// on any placed monitor.
    #[must_use]
    pub fn desktop_point_to_composite_px(&self, x: i32, y: i32) -> Option<(f64, f64)> {
        let px = f64::from(x);
        let py = f64::from(y);
        for p in &self.placements {
            let g = &p.monitor.geometry;
            let (m_x0, m_y0, m_x1, m_y1, to_phys_scale) = match g.input_space {
                InputCoordSpace::LogicalPoints => {
                    let sf = Self::safe_scale(g.scale_factor);
                    (
                        f64::from(g.origin_x),
                        f64::from(g.origin_y),
                        f64::from(g.origin_x) + f64::from(g.width_pt.max(1)),
                        f64::from(g.origin_y) + f64::from(g.height_pt.max(1)),
                        sf,
                    )
                }
                InputCoordSpace::PhysicalPixels => (
                    f64::from(g.physical_origin_x),
                    f64::from(g.physical_origin_y),
                    f64::from(g.physical_origin_x) + f64::from(g.physical_width.max(1)),
                    f64::from(g.physical_origin_y) + f64::from(g.physical_height.max(1)),
                    1.0,
                ),
            };
            if px >= m_x0 && px < m_x1 && py >= m_y0 && py < m_y1 {
                let cx = f64::from(p.dst_x) + (px - m_x0) * to_phys_scale * p.scale_x;
                let cy = f64::from(p.dst_y) + (py - m_y0) * to_phys_scale * p.scale_y;
                return Some((cx, cy));
            }
        }
        None
    }

    /// Translates an [`Action::Annotate`] from composite pixel coordinates to desktop input space.
    #[must_use]
    pub fn composite_annotate_to_desktop_input(&self, action: &Action) -> Action {
        let Action::Annotate {
            id,
            shape,
            x,
            y,
            width,
            height,
            to_x,
            to_y,
            label,
            step_number,
            ttl_ms,
            ..
        } = action
        else {
            return action.clone();
        };
        let (dx, dy) = self.composite_px_to_desktop_input(f64::from(*x), f64::from(*y));
        let src_surface = self
            .placement_for_composite_px(f64::from(*x), f64::from(*y))
            .map(|p| format!("monitor:{}", p.monitor.id));
        let (mapped_w, mapped_h) = match (*width, *height) {
            (Some(w), Some(h)) => {
                let (dx2, dy2) =
                    self.composite_px_to_desktop_input(f64::from(*x + w), f64::from(*y + h));
                (Some((dx2 - dx).abs().max(1)), Some((dy2 - dy).abs().max(1)))
            }
            (Some(w), None) => {
                let (dx2, _) = self.composite_px_to_desktop_input(f64::from(*x + w), f64::from(*y));
                (Some((dx2 - dx).abs().max(1)), None)
            }
            (None, Some(h)) => {
                let (_, dy2) = self.composite_px_to_desktop_input(f64::from(*x), f64::from(*y + h));
                (None, Some((dy2 - dy).abs().max(1)))
            }
            (None, None) => (None, None),
        };
        let (mapped_to_x, mapped_to_y, dst_surface) = match (*to_x, *to_y) {
            (Some(tx), Some(ty)) => {
                let (m_tx, m_ty) = self.composite_px_to_desktop_input(f64::from(tx), f64::from(ty));
                let s = self
                    .placement_for_composite_px(f64::from(tx), f64::from(ty))
                    .map(|p| format!("monitor:{}", p.monitor.id));
                (Some(m_tx), Some(m_ty), s)
            }
            (Some(tx), None) => {
                let (m_tx, _) = self.composite_px_to_desktop_input(f64::from(tx), f64::from(*y));
                let s = self
                    .placement_for_composite_px(f64::from(tx), f64::from(*y))
                    .map(|p| format!("monitor:{}", p.monitor.id));
                (Some(m_tx), None, s)
            }
            (None, Some(ty)) => {
                let (_, m_ty) = self.composite_px_to_desktop_input(f64::from(*x), f64::from(ty));
                let s = self
                    .placement_for_composite_px(f64::from(*x), f64::from(ty))
                    .map(|p| format!("monitor:{}", p.monitor.id));
                (None, Some(m_ty), s)
            }
            (None, None) => (None, None, None),
        };
        Action::Annotate {
            id: id.clone(),
            shape: *shape,
            x: dx,
            y: dy,
            width: mapped_w,
            height: mapped_h,
            to_x: mapped_to_x,
            to_y: mapped_to_y,
            label: label.clone(),
            step_number: *step_number,
            ttl_ms: *ttl_ms,
            surface: src_surface,
            to_surface: dst_surface,
        }
    }

    /// Concise human-readable summary of the composite monitor layout for planner context.
    #[must_use]
    pub fn composite_prompt_summary(&self) -> String {
        let mut lines = Vec::with_capacity(self.placements.len() + 1);
        lines.push(format!(
            "Composite monitor view: {}x{} px ({} monitors; coordinates in this image are automatically mapped to desktop input)",
            self.composite_width,
            self.composite_height,
            self.placements.len()
        ));
        for p in &self.placements {
            let g = &p.monitor.geometry;
            let primary = if p.monitor.is_primary {
                " [primary]"
            } else {
                ""
            };
            lines.push(format!(
                "- {}{}: canvas=({}, {}) {}x{}, phys=({}, {}) {}x{}, scale={:.2}",
                p.monitor.name,
                primary,
                p.dst_x,
                p.dst_y,
                p.dst_w,
                p.dst_h,
                g.physical_origin_x,
                g.physical_origin_y,
                g.physical_width,
                g.physical_height,
                g.scale_factor
            ));
        }
        lines.join("\n")
    }
}

/// Availability status for a registered planner (env var names only — never secret values).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProviderStatus {
    pub id: String,
    pub aliases: Vec<String>,
    pub default_model: String,
    #[serde(default)]
    pub kind: String,
    pub available: bool,
    pub source: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail_hint: Option<String>,
}

/// An additional labeled screenshot frame attached to a multi-surface [`Observation`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ObservationFrame {
    /// Stable prompt handle referenced in `Action.surface` (e.g. `"display_2"` or `"window_2"`).
    pub surface_id: String,
    /// Human-readable label sent right before the image block.
    pub label: String,
    /// Encoded image pixel width (matching the exact image sent to the model).
    pub width: u32,
    /// Encoded image pixel height (matching the exact image sent to the model).
    pub height: u32,
    pub mime: String,
    pub base64: String,
}

/// Live desktop observation passed into a planner on each turn.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Observation {
    pub turn: usize,
    pub screen_width: Option<u32>,
    pub screen_height: Option<u32>,
    pub screen_mime: Option<String>,
    pub screen_base64: Option<String>,
    pub a11y_json: Option<String>,
    pub scene_lines: Option<String>,
    pub modal_detected: bool,
    pub history: Vec<String>,
    pub screen_unchanged: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub working_memory: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub primary_surface_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub primary_surface_label: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub surface_topology: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub surface_topology_normalized: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub extra_frames: Vec<ObservationFrame>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn action_outcome_helpers_match_variants() {
        let ok = ActionOutcome::Succeeded {
            output: "ok".into(),
            changed: Some(true),
            changed_ratio: Some(0.5),
        };
        assert!(ok.is_succeeded());
        assert!(!ok.requires_reconcile());

        let unk = ActionOutcome::UnknownEffect {
            reason: "timeout".into(),
            requires_reconcile: true,
        };
        assert!(!unk.is_succeeded());
        assert!(unk.requires_reconcile());
    }

    #[test]
    fn target_info_summary_formats_role_and_name() {
        let named = TargetInfo {
            source: TargetSource::A11yNode,
            role: Some("button".into()),
            name: Some("Save".into()),
            nearby_text: None,
            editable: None,
            bounds: None,
        };
        assert_eq!(named.summary(), "button(Save)");

        let anon = TargetInfo {
            source: TargetSource::Unknown,
            role: None,
            name: None,
            nearby_text: None,
            editable: None,
            bounds: None,
        };
        assert_eq!(anon.summary(), "unknown");
    }

    #[test]
    fn composite_monitor_layout_maps_round_trip() {
        let mon = MonitorInfo {
            id: "m1".into(),
            name: "Primary".into(),
            is_primary: true,
            geometry: axp_cu::DisplayGeometry {
                origin_x: 0,
                origin_y: 0,
                width_pt: 1280,
                height_pt: 720,
                scale_factor: 2.0,
                physical_origin_x: 0,
                physical_origin_y: 0,
                physical_width: 2560,
                physical_height: 1440,
                input_space: InputCoordSpace::LogicalPoints,
            },
        };
        let layout = CompositeMonitorLayout {
            placements: vec![CompositeMonitorPlacement {
                monitor: mon,
                dst_x: 0,
                dst_y: 0,
                dst_w: 1280,
                dst_h: 720,
                scale_x: 0.5,
                scale_y: 0.5,
            }],
            virtual_origin_x: 0,
            virtual_origin_y: 0,
            composite_width: 1280,
            composite_height: 720,
        };
        let (dx, dy) = layout.composite_px_to_desktop_input(640.0, 360.0);
        assert_eq!((dx, dy), (640, 360));
        assert_eq!(
            layout.desktop_point_to_composite_px(640, 360),
            Some((640.0, 360.0))
        );
    }

    #[test]
    fn axp_descriptor_and_result_serde_round_trip() {
        let desc = AxpCapabilityDescriptor {
            app_id: "notes".into(),
            capability: "docs".into(),
            operation: "get_note".into(),
            description: "Fetch a note by id".into(),
            read_only: true,
            destructive: false,
            idempotent: true,
            input_schema: Some(serde_json::json!({"type": "object"})),
        };
        let desc_rt: AxpCapabilityDescriptor =
            serde_json::from_value(serde_json::to_value(&desc).expect("serialize descriptor"))
                .expect("deserialize descriptor");
        assert_eq!(desc_rt, desc);
        assert_eq!(EffectClass::from_descriptor(&desc), EffectClass::ReadOnly);

        let mut mut_desc = desc.clone();
        mut_desc.read_only = false;
        assert_eq!(
            EffectClass::from_descriptor(&mut_desc),
            EffectClass::Mutating
        );

        let mut dest_desc = desc;
        dest_desc.destructive = true;
        assert_eq!(
            EffectClass::from_descriptor(&dest_desc),
            EffectClass::Destructive
        );
        assert_eq!(EffectClass::default(), EffectClass::Unknown);

        let res = AxpInvokeResult {
            ok: true,
            output: serde_json::json!({"id": "42"}),
            state_changed: false,
            error: None,
        };
        let res_rt: AxpInvokeResult =
            serde_json::from_value(serde_json::to_value(&res).expect("serialize result"))
                .expect("deserialize result");
        assert_eq!(res_rt, res);
    }

    #[test]
    fn execution_mechanism_hierarchy_selects_highest_priority() {
        let ordered = [
            ExecutionMechanism::Deterministic,
            ExecutionMechanism::AxpNative,
            ExecutionMechanism::StructuredApi,
            ExecutionMechanism::BrowserCdp,
            ExecutionMechanism::Accessibility,
            ExecutionMechanism::Ocr,
            ExecutionMechanism::VisualCoordinate,
        ];
        for (idx, mech) in ordered.iter().enumerate() {
            assert_eq!(mech.priority_rank(), idx as u8);
        }
        assert_eq!(select_best_mechanism(&[]), None);
        assert_eq!(
            select_best_mechanism(&[
                ExecutionMechanism::VisualCoordinate,
                ExecutionMechanism::BrowserCdp,
                ExecutionMechanism::Ocr,
            ]),
            Some(ExecutionMechanism::BrowserCdp)
        );
        assert_eq!(
            select_best_mechanism(&[
                ExecutionMechanism::Accessibility,
                ExecutionMechanism::AxpNative,
            ]),
            Some(ExecutionMechanism::AxpNative)
        );
        assert_eq!(
            select_best_mechanism(&[
                ExecutionMechanism::AxpNative,
                ExecutionMechanism::Deterministic,
            ]),
            Some(ExecutionMechanism::Deterministic)
        );
    }

    #[test]
    fn observation_identity_and_resource_requirement_serde_round_trip() {
        let obs = ObservationIdentity {
            revision: 7,
            window_id: Some("w1".into()),
            window_title: Some("Notes".into()),
            surface_id: Some("display_1".into()),
            layout_revision: 2,
            focus_revision: 3,
            modal_revision: 1,
            focused_node_id: Some("btn_save".into()),
            app_generation: Some(4),
            modal_fingerprint: Some(0xdead_beef),
        };
        let pre = Preconditions {
            observation: Some(obs.clone()),
            ..Preconditions::default()
        };
        let pre_rt: Preconditions =
            serde_json::from_value(serde_json::to_value(&pre).expect("serialize pre"))
                .expect("deserialize pre");
        assert_eq!(pre_rt.observation, Some(obs));

        for phase in [
            ExecutionPhase::Preparing,
            ExecutionPhase::Authorizing,
            ExecutionPhase::WaitingResource,
            ExecutionPhase::Dispatching,
            ExecutionPhase::Verifying,
            ExecutionPhase::Completed,
        ] {
            let rt: ExecutionPhase =
                serde_json::from_value(serde_json::to_value(phase).expect("serialize phase"))
                    .expect("deserialize phase");
            assert_eq!(rt, phase);
        }

        assert_eq!(
            SubmissionPolicy::default(),
            SubmissionPolicy::ReplaceForeground
        );
        for pol in [
            SubmissionPolicy::ReplaceForeground,
            SubmissionPolicy::Enqueue,
            SubmissionPolicy::Concurrent,
            SubmissionPolicy::RejectIfBusy,
        ] {
            let rt: SubmissionPolicy =
                serde_json::from_value(serde_json::to_value(pol).expect("serialize policy"))
                    .expect("deserialize policy");
            assert_eq!(rt, pol);
        }

        for req in [
            ResourceRequirement::ObservationShared,
            ResourceRequirement::DesktopInput,
            ResourceRequirement::AppShared("notes".into()),
            ResourceRequirement::AppExclusive("mail".into()),
        ] {
            let rt: ResourceRequirement =
                serde_json::from_value(serde_json::to_value(&req).expect("serialize req"))
                    .expect("deserialize req");
            assert_eq!(rt, req);
        }
    }
}
