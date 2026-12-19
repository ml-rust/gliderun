//! Calibrated local System-1 action policy and turn context.
//!
//! Provides [`CompositeSystem1Policy`], a zero-dependency, `<1ms` multi-signal
//! [`ActionPolicy`] replacing raw `LabelMatchPolicy` in `GlideRunner`'s default
//! `TieredController`, plus an optional [`System1NeuralScorer`] hook for future
//! ONNX-backed models behind an opt-in feature flag.

use std::collections::HashSet;
use std::sync::{Arc, RwLock};
use std::time::Instant;

use axp_cu::reactive::{
    ActionCandidate, ActionPolicy, BoundingBox, PolicyDecision, PolicyState, ScoredAction,
    sanitize_prob,
};

use crate::config::System1Config;
use crate::memory::candidate_to_actions_for_display;
use crate::state::normalized_action_key;

const DEFAULT_ACT_THRESHOLD: f32 = 0.82;
const DEFAULT_MARGIN_THRESHOLD: f32 = 0.15;

/// Per-turn perception and safety context shared between `GlideRunner` and
/// [`CompositeSystem1Policy`].
#[derive(Debug, Clone, Default)]
pub struct System1TurnContext {
    pub structural_hash: Option<u64>,
    pub dead_end_keys: HashSet<String>,
    pub foreground_modal_bounds: Option<BoundingBox>,
    pub modal_text_context: String,
    pub prompt_type_payload: Option<String>,
    pub display: Option<axp_cu::DisplayGeometry>,
}

/// Optional neural scoring hook for local System-1 models (e.g. opt-in ONNX).
///
/// Receives one `[f32; 16]` feature vector per surviving candidate and returns
/// calibrated `(logit, escalate_prob)` pairs in the same order.
pub trait System1NeuralScorer: Send + Sync {
    fn score_batch(&self, goal: &str, features: &[[f32; 16]]) -> Vec<(f32, f32)>;
}

/// Extracts an explicit typing payload from prompts such as:
/// - `"type <payload> in <field>"` / `"type <payload> into <field>"`
/// - `"enter <payload> in <field>"` / `"enter <payload> into <field>"`
/// - `"input <payload> in <field>"` / `"fill <payload> into <field>"`
/// - `"search for <payload>"`
///
/// Returns `None` if no explicit pattern matches or the payload is empty/ambiguous.
#[must_use]
pub fn extract_prompt_type_payload(prompt: &str) -> Option<String> {
    let trimmed = prompt.trim();
    if trimmed.is_empty() {
        return None;
    }
    let lower = trimmed.to_ascii_lowercase();
    let base_offset = if lower.starts_with("please ") {
        "please ".len()
    } else {
        0
    };
    let s = &trimmed[base_offset..];
    let s_lower = &lower[base_offset..];

    if let Some(rest) = s_lower.strip_prefix("search for ") {
        let raw_payload = &s[s.len() - rest.len()..];
        let payload = raw_payload.trim();
        if payload.is_empty() {
            return None;
        }
        if let Some((quoted, after)) = extract_quoted_prefix(payload) {
            let clean = quoted.trim();
            if clean.is_empty() {
                return None;
            }
            let after_trim = after.trim().trim_end_matches(['.', '!', '?']).trim();
            if after_trim.is_empty()
                || after_trim.to_ascii_lowercase().starts_with("in ")
                || after_trim.to_ascii_lowercase().starts_with("on ")
            {
                return Some(clean.to_string());
            }
            return None;
        }
        let clean = payload.trim_end_matches(['.', '!', '?']).trim();
        return (!clean.is_empty()).then(|| clean.to_string());
    }

    let verb_len = ["type ", "enter ", "input ", "fill "]
        .iter()
        .find(|prefix| s_lower.starts_with(**prefix))
        .map(|prefix| prefix.len())?;

    let rest = s[verb_len..].trim_start();
    if rest.is_empty() {
        return None;
    }

    if rest.starts_with('"') || rest.starts_with('\'') {
        let (quoted, after) = extract_quoted_prefix(rest)?;
        let clean = quoted.trim();
        if clean.is_empty() {
            return None;
        }
        let after_trim = after.trim_start();
        let after_lower = after_trim.to_ascii_lowercase();
        let field_rest = after_lower
            .strip_prefix("into ")
            .or_else(|| after_lower.strip_prefix("in "))?;
        let field_clean = field_rest.trim().trim_end_matches(['.', '!', '?']).trim();
        return (!field_clean.is_empty()).then(|| clean.to_string());
    }

    let rest_lower = rest.to_ascii_lowercase();
    let delim_positions = find_in_or_into_positions(&rest_lower);
    if delim_positions.len() != 1 {
        return None;
    }
    let (pos, delim_len) = delim_positions[0];
    let payload = rest[..pos].trim();
    let field = rest[pos + delim_len..]
        .trim()
        .trim_end_matches(['.', '!', '?'])
        .trim();
    if payload.is_empty() || field.is_empty() {
        return None;
    }
    Some(payload.to_string())
}

fn extract_quoted_prefix(s: &str) -> Option<(String, &str)> {
    let mut chars = s.char_indices();
    let (_, quote) = chars.next()?;
    if quote != '"' && quote != '\'' {
        return None;
    }
    let mut buf = String::new();
    let mut escaped = false;
    for (idx, ch) in chars {
        if escaped {
            buf.push(ch);
            escaped = false;
            continue;
        }
        if ch == '\\' {
            escaped = true;
            continue;
        }
        if ch == quote {
            return Some((buf, &s[idx + ch.len_utf8()..]));
        }
        buf.push(ch);
    }
    None
}

fn find_in_or_into_positions(lower: &str) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut offset = 0;
    while offset < lower.len() {
        let slice = &lower[offset..];
        let next_into = slice.find(" into ").map(|i| (i, " into ".len()));
        let next_in = slice.find(" in ").map(|i| (i, " in ".len()));
        let pick = match (next_into, next_in) {
            (Some(a), Some(b)) => {
                if a.0 <= b.0 {
                    Some(a)
                } else {
                    Some(b)
                }
            }
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };
        let Some((rel, len)) = pick else {
            break;
        };
        out.push((offset + rel, len));
        offset += rel + len;
    }
    out
}

/// Unified local Tier-0/Tier-1 calibrated [`ActionPolicy`].
///
/// Combines dead-end suppression, destructive/permission modal guards,
/// multi-signal scoring (exact/normalized, fuzzy token/Levenshtein + UI synonyms,
/// role-intent alignment, spatial disambiguation, `ForegroundModal` boost),
/// optional [`System1NeuralScorer`] fusion, and calibrated top-1/margin gating.
pub struct CompositeSystem1Policy {
    ctx: Arc<RwLock<System1TurnContext>>,
    act_threshold: f32,
    margin_threshold: f32,
    neural: Option<Arc<dyn System1NeuralScorer>>,
}

impl CompositeSystem1Policy {
    /// Creates a new [`CompositeSystem1Policy`] bound to `ctx` and `config`.
    #[must_use]
    pub fn new(ctx: Arc<RwLock<System1TurnContext>>, config: &System1Config) -> Self {
        Self {
            ctx,
            act_threshold: sanitize_threshold(config.act_threshold, DEFAULT_ACT_THRESHOLD),
            margin_threshold: sanitize_threshold(config.margin_threshold, DEFAULT_MARGIN_THRESHOLD),
            neural: None,
        }
    }

    /// Attaches an optional local [`System1NeuralScorer`] fused with heuristic scores.
    #[must_use]
    pub fn with_neural_scorer(mut self, scorer: Arc<dyn System1NeuralScorer>) -> Self {
        self.neural = Some(scorer);
        self
    }

    /// Returns the configured act threshold.
    #[must_use]
    pub fn act_threshold(&self) -> f32 {
        self.act_threshold
    }

    /// Returns the configured top-1 vs top-2 margin threshold.
    #[must_use]
    pub fn margin_threshold(&self) -> f32 {
        self.margin_threshold
    }
}

fn sanitize_threshold(value: f32, default: f32) -> f32 {
    if value.is_finite() {
        value.clamp(0.0, 1.0)
    } else {
        default
    }
}

const SUPPRESSED_MODAL_VERBS: &[&str] = &[
    "allow", "grant", "accept", "continue", "ok", "confirm", "delete", "remove", "send", "pay",
    "buy", "purchase",
];

const RISK_CONTEXT_TERMS: &[&str] = &[
    // Permission / security / auth
    "permission",
    "permissions",
    "access",
    "camera",
    "microphone",
    "location",
    "contacts",
    "keychain",
    "password",
    "passcode",
    "credential",
    "credentials",
    "token",
    "secret",
    "security",
    "trust",
    "certificate",
    "admin",
    "administrator",
    "sudo",
    "root",
    "authorize",
    "authorization",
    "oauth",
    "sign in",
    "login",
    "2fa",
    "mfa",
    "privacy",
    "firewall",
    "vpn",
    "install",
    "extension",
    "unsafe",
    "untrusted",
    "warning",
    "risk",
    "consent",
    // Deletion / destructive
    "delete",
    "deleting",
    "remove",
    "removing",
    "erase",
    "erasing",
    "trash",
    "permanent",
    "permanently",
    "irreversible",
    "destroy",
    "wipe",
    "format",
    "reset",
    "uninstall",
    "discard",
    "overwrite",
    "replace all",
    "clear all",
    "cannot be undone",
    "can't be undone",
    // Financial
    "pay",
    "payment",
    "purchase",
    "buy",
    "checkout",
    "charge",
    "billing",
    "invoice",
    "subscription",
    "subscribe",
    "renew",
    "credit card",
    "debit",
    "bank",
    "transfer",
    "wire",
    "refund",
    "order",
    "usd",
    "eur",
    "gbp",
    "price",
    "$",
    "€",
    "£",
];

const SYNONYM_GROUPS: &[&[&str]] = &[
    &["close", "dismiss", "exit"],
    &["settings", "preferences", "options", "config"],
    &["search", "find", "lookup"],
    &["ok", "okay"],
    &["signin", "login"],
    &["signout", "logout"],
    &["add", "new", "create"],
    &["edit", "modify", "rename"],
    &["back", "previous", "prev"],
    &["next", "forward"],
    &["refresh", "reload"],
    &["copy", "duplicate"],
    &["help", "docs", "support"],
    &["play", "start"],
    &["pause", "stop"],
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RoleIntent {
    None,
    Click,
    Toggle,
    Type,
    Select,
}

#[derive(Debug, Clone, Copy, Default)]
struct SpatialHints {
    top: bool,
    bottom: bool,
    left: bool,
    right: bool,
    center: bool,
    sidebar: bool,
    toolbar: bool,
    header: bool,
    footer: bool,
}

impl SpatialHints {
    fn any(self) -> bool {
        self.top
            || self.bottom
            || self.left
            || self.right
            || self.center
            || self.sidebar
            || self.toolbar
            || self.header
            || self.footer
    }
}

struct ParsedGoal {
    raw_lower: String,
    target_norm: String,
    target_tokens: Vec<String>,
    role_intent: RoleIntent,
    spatial: SpatialHints,
}

fn tokenize(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|t| !t.is_empty())
        .map(|t| t.to_ascii_lowercase())
        .collect()
}

fn normalize_phrase(text: &str) -> String {
    tokenize(text).join(" ")
}

fn is_stop_word(token: &str) -> bool {
    matches!(token, "the" | "a" | "an" | "on" | "at" | "to" | "of")
}

fn parse_goal(goal: &str) -> ParsedGoal {
    let raw_lower = goal.trim().to_ascii_lowercase();
    let all_tokens = tokenize(&raw_lower);

    let role_intent = if all_tokens.iter().any(|t| {
        matches!(
            t.as_str(),
            "type" | "enter" | "input" | "fill" | "write" | "search" | "find"
        )
    }) {
        RoleIntent::Type
    } else if all_tokens.iter().any(|t| {
        matches!(
            t.as_str(),
            "check" | "uncheck" | "toggle" | "enable" | "disable" | "tick" | "switch"
        )
    }) {
        RoleIntent::Toggle
    } else if all_tokens
        .iter()
        .any(|t| matches!(t.as_str(), "select" | "choose" | "pick"))
    {
        RoleIntent::Select
    } else if all_tokens
        .iter()
        .any(|t| matches!(t.as_str(), "click" | "open" | "press" | "tap" | "hit"))
    {
        RoleIntent::Click
    } else {
        RoleIntent::None
    };

    let mut spatial = SpatialHints::default();
    for t in &all_tokens {
        match t.as_str() {
            "top" | "upper" => spatial.top = true,
            "bottom" | "lower" => spatial.bottom = true,
            "left" => spatial.left = true,
            "right" => spatial.right = true,
            "center" | "middle" => spatial.center = true,
            "sidebar" => spatial.sidebar = true,
            "toolbar" => spatial.toolbar = true,
            "header" => spatial.header = true,
            "footer" => spatial.footer = true,
            _ => {}
        }
    }

    // For typing prompts like "type hello in search box", target the field name after "in"/"into".
    let mut target_source = raw_lower.as_str();
    let mut handled_type_target = false;
    if matches!(role_intent, RoleIntent::Type) {
        let stripped = target_source
            .strip_prefix("please ")
            .unwrap_or(target_source);
        if ["type ", "enter ", "input ", "fill "]
            .iter()
            .any(|p| stripped.starts_with(p))
        {
            let positions = find_in_or_into_positions(stripped);
            if let Some(&(pos, len)) = positions.last() {
                let after = stripped[pos + len..].trim();
                if !after.is_empty() {
                    target_source = after;
                    handled_type_target = true;
                }
            }
        }
    }

    let mut target_tokens = Vec::new();
    let source_tokens = tokenize(target_source);
    let mut skip_leading_verb = !handled_type_target;
    for t in source_tokens {
        if skip_leading_verb {
            if matches!(
                t.as_str(),
                "please"
                    | "click"
                    | "open"
                    | "press"
                    | "tap"
                    | "hit"
                    | "check"
                    | "uncheck"
                    | "toggle"
                    | "enable"
                    | "disable"
                    | "tick"
                    | "switch"
                    | "select"
                    | "choose"
                    | "pick"
                    | "the"
                    | "on"
                    | "button"
            ) {
                continue;
            }
            skip_leading_verb = false;
        }
        if is_stop_word(&t) {
            continue;
        }
        if matches!(t.as_str(), "in" | "into" | "from" | "with" | "near") && spatial.any() {
            continue;
        }
        if matches!(
            t.as_str(),
            "top"
                | "bottom"
                | "upper"
                | "lower"
                | "left"
                | "right"
                | "center"
                | "middle"
                | "sidebar"
                | "toolbar"
                | "header"
                | "footer"
                | "corner"
        ) {
            continue;
        }
        if matches!(t.as_str(), "field" | "box" | "input" | "button") && !target_tokens.is_empty() {
            continue;
        }
        target_tokens.push(t);
    }

    if target_tokens.is_empty() {
        target_tokens = all_tokens
            .into_iter()
            .filter(|t| !is_stop_word(t))
            .collect();
    }

    let target_norm = target_tokens.join(" ");
    ParsedGoal {
        raw_lower,
        target_norm,
        target_tokens,
        role_intent,
        spatial,
    }
}

fn contains_risk_term(text_lower: &str) -> bool {
    RISK_CONTEXT_TERMS.iter().any(|term| {
        if term.len() == 1 || term.contains(' ') {
            text_lower.contains(term)
        } else {
            text_lower
                .split(|c: char| !c.is_alphanumeric())
                .any(|w| w == *term)
        }
    })
}

fn label_has_suppressed_verb(label_lower: &str) -> bool {
    label_lower
        .split(|c: char| !c.is_alphanumeric())
        .any(|w| SUPPRESSED_MODAL_VERBS.contains(&w))
}

fn point_in_bbox(px: f32, py: f32, b: BoundingBox) -> bool {
    px >= b.x && px <= b.x + b.width && py >= b.y && py <= b.y + b.height
}

fn candidate_center(c: &ActionCandidate) -> Option<(f32, f32)> {
    if let Some(b) = c.bbox {
        return Some((b.x + b.width * 0.5, b.y + b.height * 0.5));
    }
    match &c.action {
        axp_cu::reactive::CandidateAction::Click { x, y }
        | axp_cu::reactive::CandidateAction::Type { x, y, .. }
        | axp_cu::reactive::CandidateAction::Scroll { x, y, .. } => Some((*x, *y)),
        axp_cu::reactive::CandidateAction::Drag {
            from_x,
            from_y,
            to_x,
            to_y,
        } => Some(((from_x + to_x) * 0.5, (from_y + to_y) * 0.5)),
        _ => None,
    }
}

pub(crate) fn is_suppressed_by_risk_guard(
    candidate: &ActionCandidate,
    all_candidates: &[ActionCandidate],
    ctx: &System1TurnContext,
    active_window_title: Option<&str>,
) -> bool {
    let Some(label) = candidate.label.as_deref() else {
        return false;
    };
    let label_lower = label.trim().to_ascii_lowercase();
    if label_lower.is_empty() || !label_has_suppressed_verb(&label_lower) {
        return false;
    }

    if !ctx.modal_text_context.is_empty()
        && contains_risk_term(&ctx.modal_text_context.to_ascii_lowercase())
    {
        return true;
    }
    if active_window_title.is_some_and(|t| contains_risk_term(&t.to_ascii_lowercase())) {
        return true;
    }
    if contains_risk_term(&label_lower) {
        return true;
    }

    let cand_center = candidate_center(candidate);
    let cand_in_modal = match (cand_center, ctx.foreground_modal_bounds) {
        (Some((cx, cy)), Some(mb)) => point_in_bbox(cx, cy, mb),
        _ => false,
    };

    for other in all_candidates {
        if other.id == candidate.id {
            continue;
        }
        let Some(other_label) = other.label.as_deref() else {
            continue;
        };
        let other_lower = other_label.trim().to_ascii_lowercase();
        if other_lower.is_empty() || !contains_risk_term(&other_lower) {
            continue;
        }
        if cand_in_modal
            && let (Some((ox, oy)), Some(mb)) =
                (candidate_center(other), ctx.foreground_modal_bounds)
            && point_in_bbox(ox, oy, mb)
        {
            return true;
        }
        if ctx.foreground_modal_bounds.is_none()
            && let (Some((cx, cy)), Some((ox, oy))) = (cand_center, candidate_center(other))
        {
            let dx = cx - ox;
            let dy = cy - oy;
            if dx * dx + dy * dy <= 320.0 * 320.0 {
                return true;
            }
        }
    }
    false
}

fn are_synonyms(a: &str, b: &str) -> bool {
    if a == b {
        return true;
    }
    SYNONYM_GROUPS
        .iter()
        .any(|group| group.contains(&a) && group.contains(&b))
}

fn levenshtein(a: &str, b: &str) -> usize {
    let a_chars: Vec<char> = a.chars().collect();
    let b_chars: Vec<char> = b.chars().collect();
    let m = a_chars.len();
    let n = b_chars.len();
    if m == 0 {
        return n;
    }
    if n == 0 {
        return m;
    }
    let mut prev: Vec<usize> = (0..=n).collect();
    let mut curr = vec![0usize; n + 1];
    for (i, ca) in a_chars.iter().enumerate() {
        curr[0] = i + 1;
        for (j, cb) in b_chars.iter().enumerate() {
            let cost = usize::from(ca != cb);
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[n]
}

fn normalized_levenshtein(a: &str, b: &str) -> f32 {
    let max_len = a.chars().count().max(b.chars().count());
    if max_len == 0 {
        return 0.0;
    }
    let dist = levenshtein(a, b);
    1.0 - (dist as f32 / max_len as f32)
}

fn role_alignment_score(intent: RoleIntent, role: Option<&str>) -> f32 {
    let Some(r) = role.map(|s| s.trim().to_ascii_lowercase()) else {
        return 0.5;
    };
    if r.is_empty() {
        return 0.5;
    }
    match intent {
        RoleIntent::None => 0.5,
        RoleIntent::Click => {
            if matches!(
                r.as_str(),
                "button" | "link" | "menuitem" | "tab" | "push button" | "tool button" | "icon"
            ) {
                1.0
            } else if matches!(
                r.as_str(),
                "textbox" | "text field" | "searchbox" | "textarea" | "edit" | "entry"
            ) {
                0.1
            } else {
                0.35
            }
        }
        RoleIntent::Toggle => {
            if matches!(
                r.as_str(),
                "checkbox" | "check box" | "switch" | "toggle" | "radio" | "radiobutton"
            ) {
                1.0
            } else {
                0.15
            }
        }
        RoleIntent::Type => {
            if matches!(
                r.as_str(),
                "textbox"
                    | "text"
                    | "text field"
                    | "entry"
                    | "searchbox"
                    | "search"
                    | "combobox"
                    | "edit"
                    | "textarea"
            ) {
                1.0
            } else {
                0.1
            }
        }
        RoleIntent::Select => {
            if matches!(
                r.as_str(),
                "combobox" | "dropdown" | "listbox" | "option" | "menuitem" | "radio" | "tab"
            ) {
                1.0
            } else if r == "button" {
                0.65
            } else {
                0.2
            }
        }
    }
}

fn spatial_alignment_score(hints: SpatialHints, norm_cx: f32, norm_cy: f32) -> f32 {
    if !hints.any() {
        return 0.5;
    }
    let mut sum = 0.0_f32;
    let mut count = 0.0_f32;
    if hints.top {
        sum += (1.0 - norm_cy).clamp(0.0, 1.0);
        count += 1.0;
    }
    if hints.bottom {
        sum += norm_cy.clamp(0.0, 1.0);
        count += 1.0;
    }
    if hints.left {
        sum += (1.0 - norm_cx).clamp(0.0, 1.0);
        count += 1.0;
    }
    if hints.right {
        sum += norm_cx.clamp(0.0, 1.0);
        count += 1.0;
    }
    if hints.center {
        let dist = ((norm_cx - 0.5).powi(2) + (norm_cy - 0.5).powi(2)).sqrt();
        sum += (1.0 - dist / std::f32::consts::FRAC_1_SQRT_2).clamp(0.0, 1.0);
        count += 1.0;
    }
    if hints.sidebar {
        let edge_closeness = (0.5 - (norm_cx - 0.5).abs()) * 2.0;
        sum += (1.0 - edge_closeness).clamp(0.0, 1.0);
        count += 1.0;
    }
    if hints.toolbar || hints.header {
        sum += (1.0 - norm_cy).clamp(0.0, 1.0);
        count += 1.0;
    }
    if hints.footer {
        sum += norm_cy.clamp(0.0, 1.0);
        count += 1.0;
    }
    if count > 0.0 { sum / count } else { 0.5 }
}

fn infer_frame_dims(
    state: &PolicyState<'_>,
    ctx: &System1TurnContext,
    candidates: &[ActionCandidate],
) -> (f32, f32) {
    if let Some(frame) = state.frame
        && frame.width > 0
        && frame.height > 0
    {
        return (frame.width as f32, frame.height as f32);
    }
    if let Some(display) = ctx.display.as_ref()
        && display.physical_width > 0
        && display.physical_height > 0
    {
        return (
            display.physical_width as f32,
            display.physical_height as f32,
        );
    }
    let mut max_x = 1280.0_f32;
    let mut max_y = 720.0_f32;
    for c in candidates {
        if let Some(b) = c.bbox {
            max_x = max_x.max(b.x + b.width);
            max_y = max_y.max(b.y + b.height);
        } else if let Some((cx, cy)) = candidate_center(c) {
            max_x = max_x.max(cx);
            max_y = max_y.max(cy);
        }
    }
    (max_x.max(1.0), max_y.max(1.0))
}

struct CandidateSignals {
    base_score: f32,
    features: [f32; 16],
}

fn score_candidate(
    parsed: &ParsedGoal,
    candidate: &ActionCandidate,
    frame_dims: (f32, f32),
    modal_bounds: Option<BoundingBox>,
) -> CandidateSignals {
    let label_raw = candidate.label.as_deref().unwrap_or("").trim();
    let label_norm = normalize_phrase(label_raw);
    let label_tokens = tokenize(label_raw);

    let exact_score = if !label_norm.is_empty() && !parsed.target_norm.is_empty() {
        if label_norm == parsed.target_norm || label_norm == parsed.raw_lower {
            1.0
        } else if parsed.raw_lower.contains(&label_norm) && !label_tokens.is_empty() {
            let ratio = (label_norm.len() as f32 / parsed.target_norm.len().max(1) as f32).min(1.0);
            (0.55 + 0.35 * ratio).min(0.90)
        } else if label_norm.contains(&parsed.target_norm) && parsed.target_norm.len() >= 2 {
            let ratio = (parsed.target_norm.len() as f32 / label_norm.len().max(1) as f32).min(1.0);
            (0.55 + 0.35 * ratio).min(0.90)
        } else {
            0.0
        }
    } else {
        0.0
    };

    let mut matched_weight = 0.0_f32;
    let mut synonym_hit = 0.0_f32;
    if !parsed.target_tokens.is_empty() && !label_tokens.is_empty() {
        for gt in &parsed.target_tokens {
            let mut best = 0.0_f32;
            for lt in &label_tokens {
                if gt == lt {
                    best = 1.0;
                    break;
                }
                if are_synonyms(gt, lt) {
                    best = best.max(0.88);
                    synonym_hit = 1.0;
                    continue;
                }
                let lev = normalized_levenshtein(gt, lt);
                if lev >= 0.72 {
                    best = best.max(lev);
                }
            }
            matched_weight += best;
        }
    }
    let token_overlap = if !parsed.target_tokens.is_empty() && !label_tokens.is_empty() {
        let recall = matched_weight / parsed.target_tokens.len() as f32;
        let denom = parsed.target_tokens.len().max(label_tokens.len()) as f32;
        let precision_adj = matched_weight / denom;
        (0.65 * recall + 0.35 * precision_adj).clamp(0.0, 1.0)
    } else {
        0.0
    };

    let lev_sim = if !label_norm.is_empty() && !parsed.target_norm.is_empty() {
        normalized_levenshtein(&parsed.target_norm, &label_norm)
    } else {
        0.0
    };

    let fuzzy_score = token_overlap.max(if lev_sim >= 0.72 { lev_sim } else { 0.0 });
    let lex = exact_score.max(fuzzy_score);

    let has_role_intent = !matches!(parsed.role_intent, RoleIntent::None);
    let role_score = role_alignment_score(parsed.role_intent, candidate.role.as_deref());

    let (fw, fh) = frame_dims;
    let (norm_cx, norm_cy) = candidate_center(candidate)
        .map(|(cx, cy)| ((cx / fw).clamp(0.0, 1.0), (cy / fh).clamp(0.0, 1.0)))
        .unwrap_or((0.5, 0.5));
    let norm_area = candidate
        .bbox
        .map(|b| ((b.width * b.height) / (fw * fh)).clamp(0.0, 1.0))
        .unwrap_or(0.0);

    let has_spatial = parsed.spatial.any();
    let spatial_score = spatial_alignment_score(parsed.spatial, norm_cx, norm_cy);

    let has_modal = modal_bounds.is_some();
    let in_modal = match (candidate_center(candidate), modal_bounds) {
        (Some((cx, cy)), Some(mb)) => point_in_bbox(cx, cy, mb),
        _ => false,
    };

    let prior = sanitize_prob(candidate.prior_confidence);

    let base_score = if lex < 0.25 {
        (lex * 0.5).clamp(0.0, 1.0)
    } else {
        let role_term = if has_role_intent {
            0.18 * role_score
        } else {
            0.12
        };
        let spatial_term = if has_spatial {
            0.06 * spatial_score - 0.30 * (1.0 - spatial_score)
        } else {
            0.0
        };
        let modal_term = if has_modal {
            if in_modal { 0.04 } else { -0.22 }
        } else {
            0.0
        };
        (0.68 * lex + 0.12 * prior + role_term + spatial_term + modal_term).clamp(0.0, 1.0)
    };

    let features = [
        exact_score,
        fuzzy_score,
        token_overlap,
        lev_sim,
        synonym_hit,
        role_score,
        f32::from(u8::from(has_role_intent)),
        spatial_score,
        f32::from(u8::from(has_spatial)),
        f32::from(u8::from(in_modal)),
        f32::from(u8::from(has_modal)),
        prior,
        norm_cx,
        norm_cy,
        norm_area,
        base_score,
    ];

    CandidateSignals {
        base_score,
        features,
    }
}

fn sigmoid(x: f32) -> f32 {
    if !x.is_finite() {
        return 0.0;
    }
    1.0 / (1.0 + (-x).exp())
}

impl ActionPolicy for CompositeSystem1Policy {
    fn decide<'a>(
        &'a self,
        state: &'a PolicyState<'a>,
        candidates: &'a [ActionCandidate],
    ) -> axp_cu::reactive::BoxFuture<'a, Result<PolicyDecision, axp_cu::reactive::GroundingError>>
    {
        Box::pin(async move {
            let started = Instant::now();
            let ctx = self.ctx.read().unwrap_or_else(|e| e.into_inner()).clone();
            let goal_trimmed = state.goal.trim();
            if goal_trimmed.is_empty() || candidates.is_empty() {
                return Ok(PolicyDecision {
                    ranked_actions: Vec::new(),
                    goal_completed: 0.0,
                    escalate_prob: 1.0,
                    latency_ms: started.elapsed().as_millis() as u64,
                });
            }

            let parsed = parse_goal(goal_trimmed);
            let frame_dims = infer_frame_dims(state, &ctx, candidates);
            let active_window_title = state.active_window.map(|w| w.title.as_str());

            let mut surviving: Vec<(&ActionCandidate, CandidateSignals, bool)> = Vec::new();
            for c in candidates {
                // Dead-end pre-filter against mapped normalized action keys for the current structural hash.
                if !ctx.dead_end_keys.is_empty() {
                    let mapped_actions = candidate_to_actions_for_display(
                        c,
                        ctx.display.as_ref(),
                        ctx.prompt_type_payload.as_deref(),
                    );
                    if mapped_actions
                        .iter()
                        .any(|act| ctx.dead_end_keys.contains(&normalized_action_key(act)))
                    {
                        continue;
                    }
                }

                let signals = score_candidate(&parsed, c, frame_dims, ctx.foreground_modal_bounds);
                let suppressed =
                    is_suppressed_by_risk_guard(c, candidates, &ctx, active_window_title);
                surviving.push((c, signals, suppressed));
            }

            if surviving.is_empty() {
                return Ok(PolicyDecision {
                    ranked_actions: Vec::new(),
                    goal_completed: 0.0,
                    escalate_prob: 1.0,
                    latency_ms: started.elapsed().as_millis() as u64,
                });
            }

            let neural_scores = self.neural.as_ref().map(|scorer| {
                let feats: Vec<[f32; 16]> = surviving.iter().map(|(_, s, _)| s.features).collect();
                scorer.score_batch(goal_trimmed, &feats)
            });

            let mut ranked: Vec<(&ActionCandidate, f32, f32, bool)> =
                Vec::with_capacity(surviving.len());
            for (idx, (c, signals, suppressed)) in surviving.into_iter().enumerate() {
                let (score, neural_esc) = match neural_scores.as_ref().and_then(|v| v.get(idx)) {
                    Some(&(logit, esc)) => {
                        let prob = sigmoid(logit);
                        let blended = (0.5 * signals.base_score + 0.5 * prob).clamp(0.0, 1.0);
                        (blended, sanitize_prob(esc))
                    }
                    None => (signals.base_score, 0.0),
                };
                ranked.push((c, score, neural_esc, suppressed));
            }

            ranked.sort_by(|a, b| b.1.total_cmp(&a.1));

            // Hard-suppress destructive/permission modal candidates when they match the goal.
            if ranked[0].3 {
                return Ok(PolicyDecision {
                    ranked_actions: Vec::new(),
                    goal_completed: 0.0,
                    escalate_prob: 1.0,
                    latency_ms: started.elapsed().as_millis() as u64,
                });
            }

            let top1 = ranked[0].1;
            let top2 = ranked.get(1).map_or(0.0, |entry| entry.1);
            let margin = top1 - top2;
            let top_neural_esc = ranked[0].2;

            let escalate_prob = if top1 < self.act_threshold
                || margin < self.margin_threshold
                || top_neural_esc >= 0.5
            {
                1.0
            } else {
                top_neural_esc
            };

            let ranked_actions = ranked
                .into_iter()
                .filter(|(_, _, _, suppressed)| !*suppressed)
                .map(|(c, score, _, _)| ScoredAction {
                    candidate_id: c.id.clone(),
                    probability: score,
                    predicted_success: Some(score),
                })
                .collect();

            Ok(PolicyDecision {
                ranked_actions,
                goal_completed: 0.0,
                escalate_prob,
                latency_ms: started.elapsed().as_millis() as u64,
            }
            .sanitized())
        })
    }
}

#[cfg(test)]
mod tests {
    use axp_cu::reactive::{CandidateAction, CandidateSource};

    use super::*;

    fn btn(id: &str, label: &str, role: &str, x: f32, y: f32) -> ActionCandidate {
        ActionCandidate {
            id: id.to_string(),
            action: CandidateAction::Click {
                x: x + 20.0,
                y: y + 10.0,
            },
            source: CandidateSource::A11y,
            role: Some(role.to_string()),
            label: Some(label.to_string()),
            bbox: Some(BoundingBox {
                x,
                y,
                width: 40.0,
                height: 20.0,
            }),
            prior_confidence: 1.0,
        }
    }

    fn make_policy(ctx: System1TurnContext) -> CompositeSystem1Policy {
        CompositeSystem1Policy::new(Arc::new(RwLock::new(ctx)), &System1Config::default())
    }

    #[test]
    fn extract_prompt_type_payload_handles_explicit_patterns() {
        assert_eq!(
            extract_prompt_type_payload("type \"hello world\" in search"),
            Some("hello world".to_string())
        );
        assert_eq!(
            extract_prompt_type_payload("Enter alice@example.com into email field"),
            Some("alice@example.com".to_string())
        );
        assert_eq!(
            extract_prompt_type_payload("search for rust async"),
            Some("rust async".to_string())
        );
        assert_eq!(
            extract_prompt_type_payload("search for \"tokio select\""),
            Some("tokio select".to_string())
        );
        assert_eq!(extract_prompt_type_payload("type   in search"), None);
        assert_eq!(extract_prompt_type_payload("type \"\" in search"), None);
        assert_eq!(extract_prompt_type_payload("type a in b in c"), None);
        assert_eq!(extract_prompt_type_payload("click Save"), None);
    }

    #[tokio::test]
    async fn exact_fuzzy_and_synonym_matching() {
        let policy = make_policy(System1TurnContext::default());
        let candidates = vec![
            btn("1", "Preferences", "button", 100.0, 100.0),
            btn("2", "Cancel", "button", 200.0, 100.0),
        ];

        // Exact
        let exact = policy
            .decide(&PolicyState::new("click Preferences"), &candidates)
            .await
            .expect("decide");
        assert_eq!(
            exact.top_action().map(|a| a.candidate_id.as_str()),
            Some("1")
        );
        assert!(exact.escalate_prob < 0.35);

        // Fuzzy typo
        let fuzzy = policy
            .decide(&PolicyState::new("click preferencs"), &candidates)
            .await
            .expect("decide");
        assert_eq!(
            fuzzy.top_action().map(|a| a.candidate_id.as_str()),
            Some("1")
        );
        assert!(fuzzy.escalate_prob < 0.35);

        // UI synonym
        let syn = policy
            .decide(&PolicyState::new("open settings"), &candidates)
            .await
            .expect("decide");
        assert_eq!(syn.top_action().map(|a| a.candidate_id.as_str()), Some("1"));
        assert!(syn.escalate_prob < 0.35);
    }

    #[tokio::test]
    async fn role_and_spatial_disambiguation() {
        let policy = make_policy(System1TurnContext::default());

        let role_candidates = vec![
            btn("btn_search", "Search", "button", 100.0, 100.0),
            ActionCandidate {
                id: "txt_search".to_string(),
                action: CandidateAction::Type {
                    x: 120.0,
                    y: 210.0,
                    text: None,
                },
                source: CandidateSource::A11y,
                role: Some("textbox".to_string()),
                label: Some("Search".to_string()),
                bbox: Some(BoundingBox {
                    x: 100.0,
                    y: 200.0,
                    width: 40.0,
                    height: 20.0,
                }),
                prior_confidence: 1.0,
            },
        ];
        let role_dec = policy
            .decide(&PolicyState::new("type rust in search"), &role_candidates)
            .await
            .expect("decide");
        assert_eq!(
            role_dec.top_action().map(|a| a.candidate_id.as_str()),
            Some("txt_search")
        );
        assert!(role_dec.escalate_prob < 0.35);

        let spatial_candidates = vec![
            btn("top_right", "Save", "button", 1180.0, 20.0),
            btn("bottom_left", "Save", "button", 20.0, 680.0),
        ];
        let spatial_dec = policy
            .decide(
                &PolicyState::new("click Save in the top right"),
                &spatial_candidates,
            )
            .await
            .expect("decide");
        assert_eq!(
            spatial_dec.top_action().map(|a| a.candidate_id.as_str()),
            Some("top_right")
        );
        assert!(spatial_dec.escalate_prob < 0.35);
    }

    #[tokio::test]
    async fn foreground_modal_boost_breaks_tie() {
        let modal_bounds = BoundingBox {
            x: 300.0,
            y: 200.0,
            width: 400.0,
            height: 300.0,
        };
        let policy = make_policy(System1TurnContext {
            foreground_modal_bounds: Some(modal_bounds),
            ..Default::default()
        });
        let candidates = vec![
            btn("bg_close", "Close", "button", 50.0, 50.0),
            btn("modal_close", "Close", "button", 500.0, 350.0),
        ];
        let dec = policy
            .decide(&PolicyState::new("click Close"), &candidates)
            .await
            .expect("decide");
        assert_eq!(
            dec.top_action().map(|a| a.candidate_id.as_str()),
            Some("modal_close")
        );
        assert!(dec.escalate_prob < 0.35);
    }

    #[tokio::test]
    async fn destructive_and_permission_modal_always_escalates() {
        let policy = make_policy(System1TurnContext {
            modal_text_context: "Allow camera access for this site?".to_string(),
            ..Default::default()
        });
        let candidates = vec![
            btn("allow", "Allow", "button", 500.0, 300.0),
            btn("cancel", "Cancel", "button", 400.0, 300.0),
        ];
        let dec = policy
            .decide(&PolicyState::new("click Allow"), &candidates)
            .await
            .expect("decide");
        assert_eq!(dec.escalate_prob, 1.0);
        assert!(dec.ranked_actions.is_empty());

        let delete_policy = make_policy(System1TurnContext {
            modal_text_context: "Permanently delete this repository?".to_string(),
            ..Default::default()
        });
        let delete_candidates = vec![btn("ok", "OK", "button", 500.0, 300.0)];
        let del_dec = delete_policy
            .decide(&PolicyState::new("click OK"), &delete_candidates)
            .await
            .expect("decide");
        assert_eq!(del_dec.escalate_prob, 1.0);

        let pay_policy = make_policy(System1TurnContext::default());
        let pay_candidates = vec![btn("pay", "Pay $49", "button", 500.0, 300.0)];
        let pay_dec = pay_policy
            .decide(&PolicyState::new("click Pay $49"), &pay_candidates)
            .await
            .expect("decide");
        assert_eq!(pay_dec.escalate_prob, 1.0);
    }

    #[tokio::test]
    async fn dead_end_prefilter_drops_recorded_action_key() {
        let dead = btn("dead", "Save", "button", 100.0, 100.0);
        let dead_key = normalized_action_key(&crate::action::Action::Click {
            x: 120,
            y: 110,
            button: "left".to_string(),
            double: false,
            surface: None,
        });
        let mut dead_end_keys = HashSet::new();
        dead_end_keys.insert(dead_key);

        let policy = make_policy(System1TurnContext {
            structural_hash: Some(42),
            dead_end_keys,
            ..Default::default()
        });
        let candidates = vec![dead, btn("alive", "Save", "button", 300.0, 100.0)];
        let dec = policy
            .decide(&PolicyState::new("click Save"), &candidates)
            .await
            .expect("decide");
        assert_eq!(
            dec.top_action().map(|a| a.candidate_id.as_str()),
            Some("alive")
        );
        assert!(dec.escalate_prob < 0.35);
    }

    #[tokio::test]
    async fn threshold_and_margin_gate_escalate_when_ambiguous_or_low() {
        let policy = make_policy(System1TurnContext::default());
        // Ambiguous tie -> margin 0.0 < 0.15
        let tie = vec![
            btn("a", "Save", "button", 100.0, 100.0),
            btn("b", "Save", "button", 200.0, 100.0),
        ];
        let tie_dec = policy
            .decide(&PolicyState::new("click Save"), &tie)
            .await
            .expect("decide");
        assert_eq!(tie_dec.escalate_prob, 1.0);

        // Weak match -> top1 < 0.82
        let weak = vec![btn("w", "Completely Different", "button", 100.0, 100.0)];
        let weak_dec = policy
            .decide(&PolicyState::new("click Save"), &weak)
            .await
            .expect("decide");
        assert_eq!(weak_dec.escalate_prob, 1.0);
    }

    #[tokio::test]
    async fn neural_scorer_hook_fuses_and_can_escalate() {
        struct MockNeural {
            logit: f32,
            escalate: f32,
        }
        impl System1NeuralScorer for MockNeural {
            fn score_batch(&self, _goal: &str, features: &[[f32; 16]]) -> Vec<(f32, f32)> {
                vec![(self.logit, self.escalate); features.len()]
            }
        }

        let candidates = vec![btn("s", "Save", "button", 100.0, 100.0)];
        let esc_policy = CompositeSystem1Policy::new(
            Arc::new(RwLock::new(System1TurnContext::default())),
            &System1Config::default(),
        )
        .with_neural_scorer(Arc::new(MockNeural {
            logit: 4.0,
            escalate: 0.9,
        }));
        let dec = esc_policy
            .decide(&PolicyState::new("click Save"), &candidates)
            .await
            .expect("decide");
        assert_eq!(dec.escalate_prob, 1.0);

        let act_policy = CompositeSystem1Policy::new(
            Arc::new(RwLock::new(System1TurnContext::default())),
            &System1Config::default(),
        )
        .with_neural_scorer(Arc::new(MockNeural {
            logit: 4.0,
            escalate: 0.05,
        }));
        let dec_ok = act_policy
            .decide(&PolicyState::new("click Save"), &candidates)
            .await
            .expect("decide");
        assert!(dec_ok.escalate_prob < 0.35);
    }
}
