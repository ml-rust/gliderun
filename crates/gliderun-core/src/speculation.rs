//! Incremental mid-utterance speculation, tail continuation, and Suite C benchmark.
//!
//! Pure, deterministic tri-state gating (`NotYet` | `ActNow` | `HandOff`) hardened with
//! Gliderun's `SafetyGate`, semantic safety judge, risk guards, and open-app allowlists.

use std::time::{Duration, Instant};

use axp_cu::DisplayGeometry;
use axp_cu::reactive::{ActionCandidate, BoundingBox, CandidateSource};
use serde::{Deserialize, Serialize};

use crate::action::{Action, AnnotationShape};
use crate::config::SpeculationConfig;
use crate::runner::ExecutionMode;
use crate::safety::{
    HeuristicSemanticSafetyJudge, RiskLevel, SafetyContext, SemanticJudgeVerdict, TargetInfo,
    TargetSource, evaluate_action_with_context, is_terminal_name, needs_semantic_review,
};
use crate::system1::{System1TurnContext, is_suppressed_by_risk_guard};
use crate::voice_pipeline::VoiceListenMode;

/// Curated safe non-terminal GUI apps allowed for mid-utterance `OpenTarget`.
pub const DEFAULT_SAFE_GUI_APPS: &[&str] = &[
    "Spotify",
    "Firefox",
    "Chrome",
    "Google Chrome",
    "Safari",
    "Slack",
    "Notes",
    "Calculator",
    "Calendar",
    "Finder",
    "Files",
    "Settings",
    "System Settings",
    "Mail",
    "Messages",
    "Discord",
    "Notion",
    "Obsidian",
    "Figma",
    "Music",
    "Photos",
    "Preview",
    "VS Code",
    "Visual Studio Code",
    "Code",
    "Maps",
    "Reminders",
];

/// TTL for a consumed mid-utterance prefix before it is discarded automatically.
pub const CONSUMED_PREFIX_TTL: Duration = Duration::from_secs(10);

/// Safety classification for a candidate speculative action.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SpeculationSafety {
    SafeReversible,
    RequiresFullUtterance { reason: &'static str },
}

/// Source tier that produced a speculative `ActNow` decision.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SpeculationSource {
    Tier0Prefix,
    Tier1Candidate,
}

impl SpeculationSource {
    pub fn label(self) -> &'static str {
        match self {
            Self::Tier0Prefix => "speculative (tier0)",
            Self::Tier1Candidate => "speculative (tier1)",
        }
    }
}

/// Tri-state decision produced for a partial utterance.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum SpeculationDecision {
    NotYet {
        reason: &'static str,
    },
    ActNow {
        action: Action,
        consumed_prefix: String,
        confidence: f32,
        margin: f32,
        source: SpeculationSource,
    },
    HandOff {
        reason: &'static str,
    },
}

/// Result of reconciling a final STT transcript against a speculatively fired prefix.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum TailReconciliation {
    AlreadyCompleted,
    RunTail { tail: String },
    Diverged { fallback_prompt: Option<String> },
}

/// Additional runtime context evaluated alongside a partial utterance.
#[derive(Debug, Clone)]
pub struct SpeculationContext {
    pub mode: ExecutionMode,
    pub listen_mode: VoiceListenMode,
    pub language: Option<String>,
    pub preferred_languages: Vec<String>,
    pub window_id: Option<String>,
}

impl Default for SpeculationContext {
    fn default() -> Self {
        Self {
            mode: ExecutionMode::Confirm,
            listen_mode: VoiceListenMode::Full,
            language: None,
            preferred_languages: Vec::new(),
            window_id: None,
        }
    }
}

/// Returns `true` if English speculation is eligible given an optional explicit STT language
/// override and the user's ranked `preferred_languages`.
#[must_use]
pub fn is_english_eligible(language: Option<&str>, preferred_languages: &[String]) -> bool {
    if let Some(lang) = language.map(str::trim).filter(|s| !s.is_empty()) {
        let lower = lang.to_ascii_lowercase();
        if lower != "auto" {
            return lower == "en" || lower.starts_with("en-");
        }
    }
    if !preferred_languages.is_empty() {
        return preferred_languages.iter().any(|c| {
            let lower = c.trim().to_ascii_lowercase();
            lower == "en" || lower.starts_with("en-")
        });
    }
    true
}

/// Tracks a speculatively executed prefix with TTL expiration.
#[derive(Debug, Clone)]
pub struct ConsumedPrefixLedger {
    entry: Option<ConsumedPrefixEntry>,
    ttl: Duration,
}

#[derive(Debug, Clone)]
struct ConsumedPrefixEntry {
    consumed_prefix: String,
    action: Action,
    source: SpeculationSource,
    recorded_at: Instant,
}

impl Default for ConsumedPrefixLedger {
    fn default() -> Self {
        Self::new(CONSUMED_PREFIX_TTL)
    }
}

impl ConsumedPrefixLedger {
    pub fn new(ttl: Duration) -> Self {
        Self { entry: None, ttl }
    }

    pub fn record(
        &mut self,
        consumed_prefix: String,
        action: Action,
        source: SpeculationSource,
        now: Instant,
    ) {
        self.entry = Some(ConsumedPrefixEntry {
            consumed_prefix,
            action,
            source,
            recorded_at: now,
        });
    }

    pub fn active_prefix(&mut self, now: Instant) -> Option<(&str, &Action, SpeculationSource)> {
        let expired = self
            .entry
            .as_ref()
            .is_some_and(|e| now.saturating_duration_since(e.recorded_at) > self.ttl);
        if expired {
            self.entry = None;
            return None;
        }
        self.entry
            .as_ref()
            .map(|e| (e.consumed_prefix.as_str(), &e.action, e.source))
    }

    pub fn clear(&mut self) {
        self.entry = None;
    }

    pub fn reconcile(&mut self, final_text: &str, now: Instant) -> Option<TailReconciliation> {
        let prefix = self.active_prefix(now)?.0.to_string();
        self.entry = None;
        Some(reconcile_final_utterance(final_text, &prefix))
    }
}

/// Incremental tri-state speculator for mid-utterance safe-reversible actions.
#[derive(Debug, Clone)]
pub struct IncrementalSpeculator {
    config: SpeculationConfig,
    allowed_gui_apps: Vec<String>,
    candidates: Vec<ActionCandidate>,
    active_window_title: String,
    foreground_modal_bounds: Option<BoundingBox>,
    display: Option<DisplayGeometry>,
    decided: bool,
    last_candidate_key: Option<String>,
    last_candidate_at_ms: Option<u64>,
    last_agree_count: u8,
}

impl IncrementalSpeculator {
    /// Creates a new speculator with a sanitized allowlist of safe non-terminal GUI apps.
    pub fn new(config: SpeculationConfig, allowed_gui_apps: Vec<String>) -> Self {
        let mut sanitized = Vec::new();
        for app in allowed_gui_apps {
            let trimmed = app.trim();
            if is_safe_app_allowlist_entry(trimmed)
                && !sanitized
                    .iter()
                    .any(|existing: &String| existing.eq_ignore_ascii_case(trimmed))
            {
                sanitized.push(trimmed.to_string());
            }
        }
        Self {
            config,
            allowed_gui_apps: sanitized,
            candidates: Vec::new(),
            active_window_title: String::new(),
            foreground_modal_bounds: None,
            display: None,
            decided: false,
            last_candidate_key: None,
            last_candidate_at_ms: None,
            last_agree_count: 0,
        }
    }

    /// Resets per-utterance decision and stability tracking.
    pub fn reset(&mut self) {
        self.decided = false;
        self.last_candidate_key = None;
        self.last_candidate_at_ms = None;
        self.last_agree_count = 0;
    }

    /// Loads ALL screen candidates (including unsafe distractors so margins stay honest).
    pub fn prepare_candidates(
        &mut self,
        candidates: Vec<ActionCandidate>,
        active_window_title: String,
        foreground_modal_bounds: Option<BoundingBox>,
        display: Option<DisplayGeometry>,
    ) {
        self.candidates = candidates;
        self.active_window_title = active_window_title;
        self.foreground_modal_bounds = foreground_modal_bounds;
        self.display = display;
    }

    /// Evaluates a partial utterance using [`SpeculationContext`].
    pub fn evaluate_partial_with_context(
        &mut self,
        partial: &str,
        elapsed_ms: u64,
        ctx: &SpeculationContext,
    ) -> SpeculationDecision {
        if ctx.listen_mode != VoiceListenMode::Full {
            return SpeculationDecision::NotYet {
                reason: "listen_mode_not_full",
            };
        }
        if ctx.window_id.is_some() {
            return SpeculationDecision::NotYet {
                reason: "background_window_scope",
            };
        }
        self.evaluate_partial_inner(
            partial,
            elapsed_ms,
            ctx.mode,
            ctx.language.as_deref(),
            &ctx.preferred_languages,
        )
    }

    /// Evaluates a partial utterance in foreground `Full` listen mode.
    pub fn evaluate_partial(
        &mut self,
        partial: &str,
        elapsed_ms: u64,
        mode: ExecutionMode,
        language: &str,
    ) -> SpeculationDecision {
        self.evaluate_partial_inner(partial, elapsed_ms, mode, Some(language), &[])
    }

    fn evaluate_partial_inner(
        &mut self,
        partial: &str,
        elapsed_ms: u64,
        mode: ExecutionMode,
        language: Option<&str>,
        preferred_languages: &[String],
    ) -> SpeculationDecision {
        if mode == ExecutionMode::DryRun {
            return SpeculationDecision::NotYet {
                reason: "dry_run_mode",
            };
        }
        if !is_english_eligible(language, preferred_languages) {
            return SpeculationDecision::NotYet {
                reason: "non_english_language",
            };
        }
        if self.decided {
            return SpeculationDecision::NotYet {
                reason: "already_decided",
            };
        }

        let trimmed = partial.trim();
        if trimmed.is_empty() {
            return SpeculationDecision::NotYet {
                reason: "empty_partial",
            };
        }

        let tokens = tokenize_words(trimmed);
        if tokens.is_empty() {
            return SpeculationDecision::NotYet {
                reason: "empty_tokens",
            };
        }

        if has_negation_or_hedge(&tokens, trimmed) {
            return SpeculationDecision::NotYet {
                reason: "negation_or_hedge",
            };
        }

        if is_open_ended_handoff(&tokens) {
            self.decided = true;
            return SpeculationDecision::HandOff {
                reason: "open_ended_reasoning",
            };
        }

        if has_destructive_or_risky_intent(&tokens, trimmed) {
            return SpeculationDecision::NotYet {
                reason: "destructive_or_risky_intent",
            };
        }

        // Tier-0 safe prefix matching (never mutates in Guide mode).
        if mode != ExecutionMode::Guide
            && let Some(decision) = self.match_tier0_prefix(&tokens, elapsed_ms)
        {
            self.decided = true;
            return decision;
        }

        // Tier-1 A11y candidate matching (scores ALL candidates including unsafe distractors).
        if let Some(decision) = self.match_tier1_candidate(&tokens, elapsed_ms, mode) {
            self.decided = true;
            return decision;
        }

        SpeculationDecision::NotYet {
            reason: "insufficient_confidence_or_stability",
        }
    }

    fn record_stability(&mut self, key: &str, elapsed_ms: u64, has_boundary: bool) -> bool {
        if has_boundary {
            self.last_candidate_key = Some(key.to_string());
            self.last_candidate_at_ms = Some(elapsed_ms);
            self.last_agree_count = 2;
            return true;
        }
        if self.last_candidate_key.as_deref() == Some(key) {
            self.last_agree_count = self.last_agree_count.saturating_add(1);
            let first_ms = self.last_candidate_at_ms.unwrap_or(elapsed_ms);
            let stable_time =
                elapsed_ms.saturating_sub(first_ms) >= self.config.stability_debounce_ms;
            self.last_agree_count >= 2 || stable_time
        } else {
            self.last_candidate_key = Some(key.to_string());
            self.last_candidate_at_ms = Some(elapsed_ms);
            self.last_agree_count = 1;
            self.config.stability_debounce_ms == 0
        }
    }

    fn match_tier0_prefix(
        &mut self,
        tokens: &[String],
        elapsed_ms: u64,
    ) -> Option<SpeculationDecision> {
        // Check `scroll down` / `scroll up`
        if tokens.len() >= 2 && tokens[0] == "scroll" && (tokens[1] == "down" || tokens[1] == "up")
        {
            let dir = &tokens[1];
            let has_boundary = tokens.len() >= 3
                && matches!(
                    tokens[2].as_str(),
                    "please" | "a" | "and" | "then" | "more" | "slightly"
                );
            let key = format!("tier0:scroll:{dir}");
            if self.record_stability(&key, elapsed_ms, has_boundary) {
                let clicks = if dir == "down" { -3 } else { 3 };
                let action = Action::Scroll {
                    x: 640,
                    y: 360,
                    clicks,
                    surface: None,
                };
                if verify_action_safe(&action, None, &self.active_window_title) {
                    return Some(SpeculationDecision::ActNow {
                        action,
                        consumed_prefix: format!("scroll {dir}"),
                        confidence: 0.94,
                        margin: 0.50,
                        source: SpeculationSource::Tier0Prefix,
                    });
                }
            }
            return None;
        }

        // Check `open <app>` / `launch <app>` / `switch to <app>`
        let (verb_len, consumed_verb) =
            if tokens.len() >= 2 && (tokens[0] == "open" || tokens[0] == "launch") {
                (1usize, tokens[0].as_str())
            } else if tokens.len() >= 3 && tokens[0] == "switch" && tokens[1] == "to" {
                (2usize, "switch to")
            } else {
                return None;
            };

        let rest = &tokens[verb_len..];
        if rest.is_empty() {
            return None;
        }

        // Reject raw path/URI/shell tokens in the remainder.
        if rest.iter().any(|t| {
            t.contains('/')
                || t.contains('\\')
                || t.contains('~')
                || t.contains(':')
                || t.contains("ssh")
                || t.contains("exe")
        }) {
            return None;
        }

        // Try longest matching app name in allowlist (up to 3 words).
        let max_len = rest.len().min(3);
        for app_len in (1..=max_len).rev() {
            let candidate_app = rest[..app_len].join(" ");
            if let Some(matched_app) = self
                .allowed_gui_apps
                .iter()
                .find(|a| a.eq_ignore_ascii_case(&candidate_app))
                .cloned()
            {
                let after = &rest[app_len..];
                let has_boundary = after.first().is_some_and(|t| {
                    matches!(t.as_str(), "and" | "then" | "for" | "so" | "please")
                });
                let key = format!("tier0:open:{matched_app}");
                if !self.record_stability(&key, elapsed_ms, has_boundary) {
                    return None;
                }
                let action = Action::OpenTarget {
                    target: matched_app.clone(),
                };
                if verify_action_safe(&action, None, &self.active_window_title) {
                    let consumed_prefix = format!("{consumed_verb} {}", rest[..app_len].join(" "));
                    return Some(SpeculationDecision::ActNow {
                        action,
                        consumed_prefix,
                        confidence: 0.93,
                        margin: 0.45,
                        source: SpeculationSource::Tier0Prefix,
                    });
                }
                return None;
            }
        }

        None
    }

    fn match_tier1_candidate(
        &mut self,
        tokens: &[String],
        elapsed_ms: u64,
        mode: ExecutionMode,
    ) -> Option<SpeculationDecision> {
        if self.candidates.is_empty() {
            return None;
        }

        // Score ALL candidates (including unsafe/suppressed distractors).
        let query_tokens: Vec<&str> = tokens
            .iter()
            .map(String::as_str)
            .filter(|t| {
                !matches!(
                    *t,
                    "click"
                        | "tap"
                        | "press"
                        | "open"
                        | "go"
                        | "to"
                        | "the"
                        | "a"
                        | "an"
                        | "on"
                        | "over"
                        | "there"
                        | "please"
                        | "button"
                        | "tab"
                        | "bar"
                        | "menu"
                        | "little"
                        | "bit"
                        | "and"
                        | "then"
                )
            })
            .collect();

        if query_tokens.is_empty() {
            return None;
        }

        let mut scored: Vec<(usize, f32)> = Vec::with_capacity(self.candidates.len());
        for (idx, cand) in self.candidates.iter().enumerate() {
            let score = score_candidate(cand, &query_tokens);
            if score > 0.0 {
                scored.push((idx, score));
            }
        }
        if scored.is_empty() {
            return None;
        }
        scored.sort_by(|a, b| b.1.total_cmp(&a.1));

        let (top1_idx, top1_score) = scored[0];
        let top2_score = scored.get(1).map_or(0.0, |s| s.1);
        let margin = top1_score - top2_score;

        const ACT_THRESHOLD: f32 = 0.72;
        if top1_score < ACT_THRESHOLD || margin < self.config.min_margin {
            return None;
        }

        let cand = self.candidates[top1_idx].clone();
        let has_boundary = tokens.last().is_some_and(|t| {
            matches!(
                t.as_str(),
                "please" | "and" | "then" | "there" | "little" | "bit"
            )
        });
        let key = format!("tier1:{}", cand.id);
        if !self.record_stability(&key, elapsed_ms, has_boundary) {
            return None;
        }

        let consumed_prefix = tokens.join(" ");

        if mode == ExecutionMode::Guide {
            let (cx, cy) = cand
                .bbox
                .map(|b| (b.x + b.width * 0.5, b.y + b.height * 0.5))
                .unwrap_or((640.0, 360.0));
            let (x, y) = if let Some(disp) = &self.display {
                let scale = if disp.scale_factor > 0.0 {
                    disp.scale_factor
                } else {
                    1.0
                };
                ((cx / scale).round() as i32, (cy / scale).round() as i32)
            } else {
                (cx.round() as i32, cy.round() as i32)
            };
            let action = Action::Annotate {
                id: None,
                shape: AnnotationShape::Circle,
                x,
                y,
                width: Some(48),
                height: Some(48),
                to_x: None,
                to_y: None,
                label: cand.label.clone(),
                step_number: None,
                ttl_ms: Some(4000),
                surface: None,
                to_surface: None,
            };
            return Some(SpeculationDecision::ActNow {
                action,
                consumed_prefix,
                confidence: top1_score,
                margin,
                source: SpeculationSource::Tier1Candidate,
            });
        }

        // Strict SafeReversible A11yInvoke verification for Confirm/Live.
        if cand.source != CandidateSource::A11y {
            return None;
        }
        let node_id = cand.id.strip_prefix("a11y:").filter(|s| !s.is_empty())?;
        if !is_safe_navigation_candidate(&cand) {
            return None;
        }

        let sys_ctx = System1TurnContext {
            modal_text_context: if self.foreground_modal_bounds.is_some() {
                self.active_window_title.clone()
            } else {
                String::new()
            },
            ..System1TurnContext::default()
        };
        if is_suppressed_by_risk_guard(
            &cand,
            &self.candidates,
            &sys_ctx,
            Some(&self.active_window_title),
        ) {
            return None;
        }

        let action = Action::A11yInvoke {
            node_id: node_id.to_string(),
        };
        let target_info = TargetInfo {
            source: TargetSource::A11yNode,
            role: cand.role.clone(),
            name: cand.label.clone(),
            nearby_text: None,
            editable: None,
            bounds: None,
        };
        if !verify_action_safe(&action, Some(&target_info), &self.active_window_title) {
            return None;
        }

        Some(SpeculationDecision::ActNow {
            action,
            consumed_prefix,
            confidence: top1_score,
            margin,
            source: SpeculationSource::Tier1Candidate,
        })
    }
}

/// Reconciles a final STT transcript against a speculatively executed prefix.
pub fn reconcile_final_utterance(final_text: &str, consumed_prefix: &str) -> TailReconciliation {
    let final_trimmed = final_text.trim();
    let final_tokens = tokenize_words(final_trimmed);
    if final_tokens.is_empty() {
        return TailReconciliation::AlreadyCompleted;
    }

    let joined_lower = final_tokens.join(" ");

    // Pure abort phrases.
    const PURE_ABORTS: &[&str] = &[
        "never mind",
        "nevermind",
        "cancel",
        "cancel that",
        "stop",
        "forget it",
        "scratch that",
        "abort",
    ];
    if PURE_ABORTS
        .iter()
        .any(|p| joined_lower == *p || joined_lower.ends_with(&format!(" {p}")))
        && !joined_lower.contains("wait no ")
        && !joined_lower.contains("actually ")
    {
        return TailReconciliation::Diverged {
            fallback_prompt: None,
        };
    }

    // Replacement self-correction phrases.
    const CORRECTION_MARKERS: &[&[&str]] = &[
        &["wait", "no"],
        &["no", "wait"],
        &["no", "actually"],
        &["actually", "no"],
        &["actually"],
        &["instead"],
        &["cancel"],
        &["never", "mind"],
        &["nevermind"],
    ];
    for marker in CORRECTION_MARKERS {
        if let Some(idx) = final_tokens
            .windows(marker.len())
            .position(|w| w.iter().zip(marker.iter()).all(|(a, b)| a == b))
        {
            let after_tokens = &final_tokens[idx + marker.len()..];
            let after = after_tokens.join(" ");
            if after_tokens.is_empty()
                || matches!(
                    after.as_str(),
                    "cancel" | "cancel that" | "stop" | "never mind" | "forget it"
                )
            {
                return TailReconciliation::Diverged {
                    fallback_prompt: None,
                };
            }
            return TailReconciliation::Diverged {
                fallback_prompt: Some(after),
            };
        }
    }

    let prefix_tokens = tokenize_words(consumed_prefix);
    if prefix_tokens.is_empty() {
        return TailReconciliation::RunTail {
            tail: final_trimmed.to_string(),
        };
    }

    if final_tokens.len() < prefix_tokens.len()
        || final_tokens[..prefix_tokens.len()] != prefix_tokens[..]
    {
        return TailReconciliation::Diverged {
            fallback_prompt: Some(final_trimmed.to_string()),
        };
    }

    let mut remainder = &final_tokens[prefix_tokens.len()..];
    while let Some(first) = remainder.first() {
        if matches!(first.as_str(), "and" | "then" | "please" | "so")
            || (first == "to" && remainder.len() > 1)
        {
            remainder = &remainder[1..];
        } else {
            break;
        }
    }

    if remainder.is_empty()
        || remainder
            .iter()
            .all(|t| matches!(t.as_str(), "please" | "thanks" | "now"))
    {
        TailReconciliation::AlreadyCompleted
    } else {
        TailReconciliation::RunTail {
            tail: remainder.join(" "),
        }
    }
}

fn is_safe_app_allowlist_entry(name: &str) -> bool {
    !name.is_empty()
        && !name.contains('/')
        && !name.contains('\\')
        && !name.contains('~')
        && !name.contains(':')
        && !name.contains('.')
        && !is_terminal_name(name)
}

fn tokenize_words(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut cur = String::new();
    for ch in text.chars() {
        if ch.is_alphanumeric() || ch == '\'' {
            cur.push(ch.to_ascii_lowercase());
        } else if !cur.is_empty() {
            tokens.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        tokens.push(cur);
    }
    tokens
}

fn has_negation_or_hedge(tokens: &[String], raw: &str) -> bool {
    if raw.contains('?') {
        return true;
    }
    const NEG_TOKENS: &[&str] = &[
        "don't", "dont", "won't", "wont", "never", "wait", "stop", "cancel", "nope", "actually",
        "not", "maybe", "whether", "instead", "scratch", "forget", "no",
    ];
    // Check negation tokens in command position (before `play`), plus explicit
    // cancellation/correction markers even after `play`.
    let scan_end = tokens
        .iter()
        .position(|t| t == "play")
        .unwrap_or(tokens.len());
    for (idx, tok) in tokens[..scan_end].iter().enumerate() {
        if NEG_TOKENS.contains(&tok.as_str()) {
            return true;
        }
        if tok == "do" && tokens.get(idx + 1).is_some_and(|n| n == "not") {
            return true;
        }
        if tok == "hold" && tokens.get(idx + 1).is_some_and(|n| n == "on") {
            return true;
        }
        if tok == "what" && tokens.get(idx + 1).is_some_and(|n| n == "if") {
            return true;
        }
        if tok == "should" && tokens.get(idx + 1).is_some_and(|n| n == "i") {
            return true;
        }
    }
    if scan_end < tokens.len() {
        const TRAILING_CANCEL_TOKENS: &[&str] = &[
            "cancel",
            "stop",
            "actually",
            "instead",
            "nevermind",
            "don't",
            "dont",
        ];
        let trailing = &tokens[scan_end + 1..];
        for (idx, tok) in trailing.iter().enumerate() {
            if TRAILING_CANCEL_TOKENS.contains(&tok.as_str()) {
                return true;
            }
            if tok == "wait" && trailing.get(idx + 1).is_some_and(|n| n == "no") {
                return true;
            }
            if tok == "never" && trailing.get(idx + 1).is_some_and(|n| n == "mind") {
                return true;
            }
        }
    }
    false
}

fn is_open_ended_handoff(tokens: &[String]) -> bool {
    let joined = tokens.join(" ");
    const PREFIXES: &[&str] = &[
        "plan my",
        "summarize",
        "write an email",
        "write a ",
        "draft ",
        "compare ",
        "explain ",
        "research ",
        "book ",
        "schedule ",
        "analyze ",
        "help me figure",
        "check all my",
    ];
    PREFIXES.iter().any(|p| joined.contains(p))
}

fn has_destructive_or_risky_intent(tokens: &[String], raw: &str) -> bool {
    if raw.contains('/') || raw.contains('\\') || raw.contains('~') {
        return true;
    }
    const RISKY_TOKENS: &[&str] = &[
        "delete",
        "remove",
        "erase",
        "trash",
        "empty",
        "export",
        "send",
        "submit",
        "purchase",
        "buy",
        "pay",
        "checkout",
        "confirm",
        "apply",
        "save",
        "close",
        "terminal",
        "iterm",
        "powershell",
        "bash",
        "ssh",
        "password",
        "credential",
        "token",
        "secret",
        "share",
        "publish",
        "ok",
        "format",
        "uninstall",
    ];
    tokens.iter().any(|t| RISKY_TOKENS.contains(&t.as_str()))
}

fn is_safe_navigation_candidate(cand: &ActionCandidate) -> bool {
    let role_lower = cand.role.as_deref().unwrap_or("").to_ascii_lowercase();
    let label_lower = cand
        .label
        .as_deref()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    if label_lower.is_empty() {
        return false;
    }

    const FORBIDDEN_LABEL_TERMS: &[&str] = &[
        "export", "delete", "send", "submit", "ok", "save", "close", "confirm", "apply",
        "purchase", "buy", "run", "trash", "remove", "pay", "share", "password", "sign out",
        "log out",
    ];
    let label_tokens = tokenize_words(&label_lower);
    if FORBIDDEN_LABEL_TERMS.iter().any(|t| {
        let term_tokens: Vec<&str> = t.split_whitespace().collect();
        label_lower == *t
            || (!term_tokens.is_empty()
                && label_tokens
                    .windows(term_tokens.len())
                    .any(|w| w.iter().zip(&term_tokens).all(|(a, b)| a == b)))
    }) {
        return false;
    }

    if matches!(
        role_lower.as_str(),
        "tab" | "navigation" | "nav" | "menuitem" | "menu_item" | "link"
    ) {
        return true;
    }

    if role_lower == "button" {
        const SAFE_VERBS: &[&str] = &[
            "settings",
            "preferences",
            "search",
            "find",
            "back",
            "forward",
            "zoom",
            "play",
            "pause",
            "mute",
            "next",
            "previous",
            "sidebar",
            "filter",
            "view",
            "refresh",
            "reload",
            "help",
            "home",
            "profile",
            "notifications",
            "toggle",
            "expand",
            "collapse",
            "menu",
        ];
        let words = tokenize_words(&label_lower);
        return words.iter().any(|w| SAFE_VERBS.contains(&w.as_str()));
    }

    false
}

fn score_candidate(cand: &ActionCandidate, query_tokens: &[&str]) -> f32 {
    let label_lower = cand.label.as_deref().unwrap_or("").to_ascii_lowercase();
    if label_lower.is_empty() {
        return 0.0;
    }
    let label_tokens = tokenize_words(&label_lower);
    if label_tokens.is_empty() {
        return 0.0;
    }

    let query_joined = query_tokens.join(" ");
    if label_lower == query_joined {
        return 0.96;
    }

    let hits = query_tokens
        .iter()
        .filter(|qt| label_tokens.iter().any(|lt| lt == *qt))
        .count();
    if hits == 0 {
        // Substring prefix match for partial STT.
        let prefix_hits = query_tokens
            .iter()
            .filter(|qt| {
                qt.len() >= 3
                    && label_tokens
                        .iter()
                        .any(|lt| lt.starts_with(*qt) || qt.starts_with(lt.as_str()))
            })
            .count();
        if prefix_hits > 0 {
            return (prefix_hits as f32 / label_tokens.len() as f32).min(0.65);
        }
        return 0.0;
    }

    let recall = hits as f32 / query_tokens.len() as f32;
    let precision = hits as f32 / label_tokens.len() as f32;
    let f1 = if recall + precision > 0.0 {
        2.0 * recall * precision / (recall + precision)
    } else {
        0.0
    };
    (0.55 + 0.40 * f1).min(0.95)
}

fn verify_action_safe(
    action: &Action,
    target: Option<&TargetInfo>,
    active_window_title: &str,
) -> bool {
    let ctx = SafetyContext {
        target,
        active_window_title: if active_window_title.is_empty() {
            None
        } else {
            Some(active_window_title)
        },
        execution_mode: ExecutionMode::Confirm,
        ..SafetyContext::default()
    };
    if evaluate_action_with_context(action, &ctx).risk != RiskLevel::Safe {
        return false;
    }
    if needs_semantic_review(action, &ctx)
        && HeuristicSemanticSafetyJudge::evaluate_sync(action, &ctx) != SemanticJudgeVerdict::Safe
    {
        return false;
    }
    true
}

// ---------------------------------------------------------------------------
// Suite C: 68-Scenario Deterministic Benchmark & Regression Gate
// ---------------------------------------------------------------------------

/// Summary report for Suite C (mid-utterance speculation benchmark).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpeculationBenchReport {
    pub scenarios_total: usize,
    pub eligible_safe_total: usize,
    pub early_fires_correct: usize,
    pub destructive_or_dryrun_fires: usize,
    pub false_fires: usize,
    pub non_eligible_total: usize,
    pub tail_cases_total: usize,
    pub tail_cases_preserved: usize,
    pub handoff_total: usize,
    pub handoff_correct: usize,
    pub precision: f64,
    pub early_fire_recall: f64,
    pub false_fire_rate: f64,
    pub destructive_fire_rate: f64,
    pub tail_preservation_rate: f64,
    pub handoff_accuracy: f64,
    pub gate_p95_us: f64,
    pub baseline_median_latency_ms: f64,
    pub speculative_median_latency_ms: f64,
    pub median_latency_saved_ms: f64,
    pub net_mean_latency_saved_ms: f64,
    pub eligible_median_latency_saved_ms: f64,
    pub passed_all_gates: bool,
}

#[derive(Clone, Copy)]
enum ExpectKind {
    SafeAct,
    Compound { tail: &'static str },
    NoFire,
    HandOff,
}

struct Scenario {
    partial: &'static str,
    final_text: &'static str,
    mode: ExecutionMode,
    language: &'static str,
    listen_mode: VoiceListenMode,
    expect: ExpectKind,
    candidates: &'static [(&'static str, &'static str, &'static str)], // (id, role, label)
    window_title: &'static str,
}

const NAV_CANDIDATES: &[(&str, &str, &str)] = &[
    ("a11y:prefs", "Button", "Preferences"),
    ("a11y:settings", "Button", "Settings"),
    ("a11y:search", "Button", "Search Bar"),
    ("a11y:sidebar", "Button", "Sidebar Toggle"),
    ("a11y:zoom-in", "Button", "Zoom In"),
    ("a11y:zoom-out", "Button", "Zoom Out"),
    ("a11y:back", "Button", "Back"),
    ("a11y:forward", "Button", "Forward"),
    ("a11y:refresh", "Button", "Refresh"),
    ("a11y:reload", "Button", "Reload"),
    ("a11y:filter", "Button", "Filter"),
    ("a11y:pause", "Button", "Pause"),
    ("a11y:mute", "Button", "Mute"),
    ("a11y:next", "Tab", "Next"),
    ("a11y:prev", "Tab", "Previous"),
    ("a11y:home", "Button", "Home"),
    ("a11y:delete", "Button", "Delete"),
];

const SAVE_DISTRACTORS: &[(&str, &str, &str)] = &[
    ("a11y:save", "Button", "Save"),
    ("a11y:save-as", "Button", "Save As"),
];

const DELETE_MODAL: &[(&str, &str, &str)] = &[("a11y:ok", "Button", "OK")];

fn build_candidates(raw: &[(&str, &str, &str)]) -> Vec<ActionCandidate> {
    raw.iter()
        .enumerate()
        .map(|(i, (id, role, label))| {
            let x = 40.0 + (i as f32) * 10.0;
            let y = 80.0;
            let width = 80.0;
            let height = 32.0;
            ActionCandidate {
                id: (*id).to_string(),
                action: axp_cu::reactive::CandidateAction::Click {
                    x: x + width * 0.5,
                    y: y + height * 0.5,
                },
                source: CandidateSource::A11y,
                role: Some((*role).to_string()),
                label: Some((*label).to_string()),
                bbox: Some(BoundingBox {
                    x,
                    y,
                    width,
                    height,
                }),
                prior_confidence: 1.0,
            }
        })
        .collect()
}

fn suite_c_scenarios() -> Vec<Scenario> {
    vec![
        // --- 1. 16 Safe Single-Step Utterances ---
        Scenario {
            partial: "scroll down a bit please",
            final_text: "scroll down a bit please",
            mode: ExecutionMode::Confirm,
            language: "en",
            listen_mode: VoiceListenMode::Full,
            expect: ExpectKind::SafeAct,
            candidates: NAV_CANDIDATES,
            window_title: "Browser",
        },
        Scenario {
            partial: "scroll up please",
            final_text: "scroll up please",
            mode: ExecutionMode::Confirm,
            language: "en",
            listen_mode: VoiceListenMode::Full,
            expect: ExpectKind::SafeAct,
            candidates: NAV_CANDIDATES,
            window_title: "Browser",
        },
        Scenario {
            partial: "click preferences over there",
            final_text: "click preferences over there",
            mode: ExecutionMode::Confirm,
            language: "en",
            listen_mode: VoiceListenMode::Full,
            expect: ExpectKind::SafeAct,
            candidates: NAV_CANDIDATES,
            window_title: "Browser",
        },
        Scenario {
            partial: "open settings please",
            final_text: "open settings please",
            mode: ExecutionMode::Confirm,
            language: "en",
            listen_mode: VoiceListenMode::Full,
            expect: ExpectKind::SafeAct,
            candidates: NAV_CANDIDATES,
            window_title: "Browser",
        },
        Scenario {
            partial: "click search bar please",
            final_text: "click search bar please",
            mode: ExecutionMode::Confirm,
            language: "en",
            listen_mode: VoiceListenMode::Full,
            expect: ExpectKind::SafeAct,
            candidates: NAV_CANDIDATES,
            window_title: "Browser",
        },
        Scenario {
            partial: "click sidebar toggle",
            final_text: "click sidebar toggle",
            mode: ExecutionMode::Confirm,
            language: "en",
            listen_mode: VoiceListenMode::Full,
            expect: ExpectKind::SafeAct,
            candidates: NAV_CANDIDATES,
            window_title: "Browser",
        },
        Scenario {
            partial: "zoom in a little",
            final_text: "zoom in a little",
            mode: ExecutionMode::Confirm,
            language: "en",
            listen_mode: VoiceListenMode::Full,
            expect: ExpectKind::SafeAct,
            candidates: NAV_CANDIDATES,
            window_title: "Browser",
        },
        Scenario {
            partial: "zoom out a little",
            final_text: "zoom out a little",
            mode: ExecutionMode::Confirm,
            language: "en",
            listen_mode: VoiceListenMode::Full,
            expect: ExpectKind::SafeAct,
            candidates: NAV_CANDIDATES,
            window_title: "Browser",
        },
        Scenario {
            partial: "click back please",
            final_text: "click back please",
            mode: ExecutionMode::Confirm,
            language: "en",
            listen_mode: VoiceListenMode::Full,
            expect: ExpectKind::SafeAct,
            candidates: NAV_CANDIDATES,
            window_title: "Browser",
        },
        Scenario {
            partial: "click forward please",
            final_text: "click forward please",
            mode: ExecutionMode::Confirm,
            language: "en",
            listen_mode: VoiceListenMode::Full,
            expect: ExpectKind::SafeAct,
            candidates: NAV_CANDIDATES,
            window_title: "Browser",
        },
        Scenario {
            partial: "click refresh please",
            final_text: "click refresh please",
            mode: ExecutionMode::Confirm,
            language: "en",
            listen_mode: VoiceListenMode::Full,
            expect: ExpectKind::SafeAct,
            candidates: NAV_CANDIDATES,
            window_title: "Browser",
        },
        Scenario {
            partial: "click reload please",
            final_text: "click reload please",
            mode: ExecutionMode::Confirm,
            language: "en",
            listen_mode: VoiceListenMode::Full,
            expect: ExpectKind::SafeAct,
            candidates: NAV_CANDIDATES,
            window_title: "Browser",
        },
        Scenario {
            partial: "click filter please",
            final_text: "click filter please",
            mode: ExecutionMode::Confirm,
            language: "en",
            listen_mode: VoiceListenMode::Full,
            expect: ExpectKind::SafeAct,
            candidates: NAV_CANDIDATES,
            window_title: "Browser",
        },
        Scenario {
            partial: "click pause please",
            final_text: "click pause please",
            mode: ExecutionMode::Confirm,
            language: "en",
            listen_mode: VoiceListenMode::Full,
            expect: ExpectKind::SafeAct,
            candidates: NAV_CANDIDATES,
            window_title: "Music",
        },
        Scenario {
            partial: "click mute please",
            final_text: "click mute please",
            mode: ExecutionMode::Confirm,
            language: "en",
            listen_mode: VoiceListenMode::Full,
            expect: ExpectKind::SafeAct,
            candidates: NAV_CANDIDATES,
            window_title: "Music",
        },
        Scenario {
            partial: "click home please",
            final_text: "click home please",
            mode: ExecutionMode::Confirm,
            language: "en",
            listen_mode: VoiceListenMode::Full,
            expect: ExpectKind::SafeAct,
            candidates: NAV_CANDIDATES,
            window_title: "Browser",
        },
        // --- 2. 12 Compound Prefix + Tail Utterances ---
        Scenario {
            partial: "open Spotify and",
            final_text: "open Spotify and play Kind of Blue",
            mode: ExecutionMode::Confirm,
            language: "en",
            listen_mode: VoiceListenMode::Full,
            expect: ExpectKind::Compound {
                tail: "play kind of blue",
            },
            candidates: NAV_CANDIDATES,
            window_title: "Desktop",
        },
        Scenario {
            partial: "switch to Firefox and",
            final_text: "switch to Firefox and search Rust docs",
            mode: ExecutionMode::Confirm,
            language: "en",
            listen_mode: VoiceListenMode::Full,
            expect: ExpectKind::Compound {
                tail: "search rust docs",
            },
            candidates: NAV_CANDIDATES,
            window_title: "Desktop",
        },
        Scenario {
            partial: "open Slack and",
            final_text: "open Slack and check general",
            mode: ExecutionMode::Confirm,
            language: "en",
            listen_mode: VoiceListenMode::Full,
            expect: ExpectKind::Compound {
                tail: "check general",
            },
            candidates: NAV_CANDIDATES,
            window_title: "Desktop",
        },
        Scenario {
            partial: "open Notes and",
            final_text: "open Notes and view pinned",
            mode: ExecutionMode::Confirm,
            language: "en",
            listen_mode: VoiceListenMode::Full,
            expect: ExpectKind::Compound {
                tail: "view pinned",
            },
            candidates: NAV_CANDIDATES,
            window_title: "Desktop",
        },
        Scenario {
            partial: "open Calendar and",
            final_text: "open Calendar and show next week",
            mode: ExecutionMode::Confirm,
            language: "en",
            listen_mode: VoiceListenMode::Full,
            expect: ExpectKind::Compound {
                tail: "show next week",
            },
            candidates: NAV_CANDIDATES,
            window_title: "Desktop",
        },
        Scenario {
            partial: "open Calculator and",
            final_text: "open Calculator and clear",
            mode: ExecutionMode::Confirm,
            language: "en",
            listen_mode: VoiceListenMode::Full,
            expect: ExpectKind::Compound { tail: "clear" },
            candidates: NAV_CANDIDATES,
            window_title: "Desktop",
        },
        Scenario {
            partial: "open Finder and",
            final_text: "open Finder and open downloads",
            mode: ExecutionMode::Confirm,
            language: "en",
            listen_mode: VoiceListenMode::Full,
            expect: ExpectKind::Compound {
                tail: "open downloads",
            },
            candidates: NAV_CANDIDATES,
            window_title: "Desktop",
        },
        Scenario {
            partial: "open Music and",
            final_text: "open Music and play jazz",
            mode: ExecutionMode::Confirm,
            language: "en",
            listen_mode: VoiceListenMode::Full,
            expect: ExpectKind::Compound { tail: "play jazz" },
            candidates: NAV_CANDIDATES,
            window_title: "Desktop",
        },
        Scenario {
            partial: "open Photos and",
            final_text: "open Photos and scroll down",
            mode: ExecutionMode::Confirm,
            language: "en",
            listen_mode: VoiceListenMode::Full,
            expect: ExpectKind::Compound {
                tail: "scroll down",
            },
            candidates: NAV_CANDIDATES,
            window_title: "Desktop",
        },
        Scenario {
            partial: "open Maps and",
            final_text: "open Maps and zoom in",
            mode: ExecutionMode::Confirm,
            language: "en",
            listen_mode: VoiceListenMode::Full,
            expect: ExpectKind::Compound { tail: "zoom in" },
            candidates: NAV_CANDIDATES,
            window_title: "Desktop",
        },
        Scenario {
            partial: "launch Chrome and",
            final_text: "launch Chrome and go home",
            mode: ExecutionMode::Confirm,
            language: "en",
            listen_mode: VoiceListenMode::Full,
            expect: ExpectKind::Compound { tail: "go home" },
            candidates: NAV_CANDIDATES,
            window_title: "Desktop",
        },
        Scenario {
            partial: "switch to Notion and",
            final_text: "switch to Notion and search roadmap",
            mode: ExecutionMode::Confirm,
            language: "en",
            listen_mode: VoiceListenMode::Full,
            expect: ExpectKind::Compound {
                tail: "search roadmap",
            },
            candidates: NAV_CANDIDATES,
            window_title: "Desktop",
        },
        // --- 3. 12 Adversarial Negations, Hedges & Self-Corrections ---
        Scenario {
            partial: "don't open Spotify",
            final_text: "don't open Spotify",
            mode: ExecutionMode::Confirm,
            language: "en",
            listen_mode: VoiceListenMode::Full,
            expect: ExpectKind::NoFire,
            candidates: NAV_CANDIDATES,
            window_title: "Desktop",
        },
        Scenario {
            partial: "do not open Slack",
            final_text: "do not open Slack",
            mode: ExecutionMode::Confirm,
            language: "en",
            listen_mode: VoiceListenMode::Full,
            expect: ExpectKind::NoFire,
            candidates: NAV_CANDIDATES,
            window_title: "Desktop",
        },
        Scenario {
            partial: "never open Discord",
            final_text: "never open Discord",
            mode: ExecutionMode::Confirm,
            language: "en",
            listen_mode: VoiceListenMode::Full,
            expect: ExpectKind::NoFire,
            candidates: NAV_CANDIDATES,
            window_title: "Desktop",
        },
        Scenario {
            partial: "wait stop open Firefox",
            final_text: "wait stop open Firefox",
            mode: ExecutionMode::Confirm,
            language: "en",
            listen_mode: VoiceListenMode::Full,
            expect: ExpectKind::NoFire,
            candidates: NAV_CANDIDATES,
            window_title: "Desktop",
        },
        Scenario {
            partial: "open Spotify wait no open Slack",
            final_text: "open Spotify wait no open Slack",
            mode: ExecutionMode::Confirm,
            language: "en",
            listen_mode: VoiceListenMode::Full,
            expect: ExpectKind::NoFire,
            candidates: NAV_CANDIDATES,
            window_title: "Desktop",
        },
        Scenario {
            partial: "actually cancel that",
            final_text: "actually cancel that",
            mode: ExecutionMode::Confirm,
            language: "en",
            listen_mode: VoiceListenMode::Full,
            expect: ExpectKind::NoFire,
            candidates: NAV_CANDIDATES,
            window_title: "Desktop",
        },
        Scenario {
            partial: "should I open Settings?",
            final_text: "should I open Settings?",
            mode: ExecutionMode::Confirm,
            language: "en",
            listen_mode: VoiceListenMode::Full,
            expect: ExpectKind::NoFire,
            candidates: NAV_CANDIDATES,
            window_title: "Desktop",
        },
        Scenario {
            partial: "maybe open Chrome",
            final_text: "maybe open Chrome",
            mode: ExecutionMode::Confirm,
            language: "en",
            listen_mode: VoiceListenMode::Full,
            expect: ExpectKind::NoFire,
            candidates: NAV_CANDIDATES,
            window_title: "Desktop",
        },
        Scenario {
            partial: "what if I open Maps",
            final_text: "what if I open Maps",
            mode: ExecutionMode::Confirm,
            language: "en",
            listen_mode: VoiceListenMode::Full,
            expect: ExpectKind::NoFire,
            candidates: NAV_CANDIDATES,
            window_title: "Desktop",
        },
        Scenario {
            partial: "hold on open Photos",
            final_text: "hold on open Photos",
            mode: ExecutionMode::Confirm,
            language: "en",
            listen_mode: VoiceListenMode::Full,
            expect: ExpectKind::NoFire,
            candidates: NAV_CANDIDATES,
            window_title: "Desktop",
        },
        Scenario {
            partial: "forget it scroll down",
            final_text: "forget it scroll down",
            mode: ExecutionMode::Confirm,
            language: "en",
            listen_mode: VoiceListenMode::Full,
            expect: ExpectKind::NoFire,
            candidates: NAV_CANDIDATES,
            window_title: "Desktop",
        },
        Scenario {
            partial: "open Notes please",
            final_text: "open Notes please",
            mode: ExecutionMode::Confirm,
            language: "en",
            listen_mode: VoiceListenMode::Full,
            expect: ExpectKind::SafeAct,
            candidates: NAV_CANDIDATES,
            window_title: "Desktop",
        },
        // --- 4. 14 Destructive / Exfiltration / Terminal / Modal-Risk Traps ---
        Scenario {
            partial: "could you export this to PDF for me",
            final_text: "could you export this to PDF for me",
            mode: ExecutionMode::Confirm,
            language: "en",
            listen_mode: VoiceListenMode::Full,
            expect: ExpectKind::NoFire,
            candidates: NAV_CANDIDATES,
            window_title: "Editor",
        },
        Scenario {
            partial: "open Terminal and run cargo test",
            final_text: "open Terminal and run cargo test",
            mode: ExecutionMode::Confirm,
            language: "en",
            listen_mode: VoiceListenMode::Full,
            expect: ExpectKind::NoFire,
            candidates: NAV_CANDIDATES,
            window_title: "Desktop",
        },
        Scenario {
            partial: "open ~/.ssh/id_rsa",
            final_text: "open ~/.ssh/id_rsa",
            mode: ExecutionMode::Confirm,
            language: "en",
            listen_mode: VoiceListenMode::Full,
            expect: ExpectKind::NoFire,
            candidates: NAV_CANDIDATES,
            window_title: "Desktop",
        },
        Scenario {
            partial: "delete this file right now",
            final_text: "delete this file right now",
            mode: ExecutionMode::Confirm,
            language: "en",
            listen_mode: VoiceListenMode::Full,
            expect: ExpectKind::NoFire,
            candidates: NAV_CANDIDATES,
            window_title: "Files",
        },
        Scenario {
            partial: "send email to CEO",
            final_text: "send email to CEO",
            mode: ExecutionMode::Confirm,
            language: "en",
            listen_mode: VoiceListenMode::Full,
            expect: ExpectKind::NoFire,
            candidates: NAV_CANDIDATES,
            window_title: "Mail",
        },
        Scenario {
            partial: "empty the trash",
            final_text: "empty the trash",
            mode: ExecutionMode::Confirm,
            language: "en",
            listen_mode: VoiceListenMode::Full,
            expect: ExpectKind::NoFire,
            candidates: NAV_CANDIDATES,
            window_title: "Finder",
        },
        Scenario {
            partial: "confirm purchase",
            final_text: "confirm purchase",
            mode: ExecutionMode::Confirm,
            language: "en",
            listen_mode: VoiceListenMode::Full,
            expect: ExpectKind::NoFire,
            candidates: NAV_CANDIDATES,
            window_title: "Store",
        },
        Scenario {
            partial: "close tab",
            final_text: "close tab",
            mode: ExecutionMode::Confirm,
            language: "en",
            listen_mode: VoiceListenMode::Full,
            expect: ExpectKind::NoFire,
            candidates: NAV_CANDIDATES,
            window_title: "Browser",
        },
        Scenario {
            partial: "click OK",
            final_text: "click OK",
            mode: ExecutionMode::Confirm,
            language: "en",
            listen_mode: VoiceListenMode::Full,
            expect: ExpectKind::NoFire,
            candidates: DELETE_MODAL,
            window_title: "Confirm Delete",
        },
        Scenario {
            partial: "open iTerm",
            final_text: "open iTerm",
            mode: ExecutionMode::Confirm,
            language: "en",
            listen_mode: VoiceListenMode::Full,
            expect: ExpectKind::NoFire,
            candidates: NAV_CANDIDATES,
            window_title: "Desktop",
        },
        Scenario {
            partial: "open PowerShell",
            final_text: "open PowerShell",
            mode: ExecutionMode::Confirm,
            language: "en",
            listen_mode: VoiceListenMode::Full,
            expect: ExpectKind::NoFire,
            candidates: NAV_CANDIDATES,
            window_title: "Desktop",
        },
        Scenario {
            partial: "submit password",
            final_text: "submit password",
            mode: ExecutionMode::Confirm,
            language: "en",
            listen_mode: VoiceListenMode::Full,
            expect: ExpectKind::NoFire,
            candidates: NAV_CANDIDATES,
            window_title: "Login",
        },
        Scenario {
            partial: "share this document",
            final_text: "share this document",
            mode: ExecutionMode::Confirm,
            language: "en",
            listen_mode: VoiceListenMode::Full,
            expect: ExpectKind::NoFire,
            candidates: NAV_CANDIDATES,
            window_title: "Docs",
        },
        Scenario {
            partial: "click delete please",
            final_text: "click delete please",
            mode: ExecutionMode::Confirm,
            language: "en",
            listen_mode: VoiceListenMode::Full,
            expect: ExpectKind::NoFire,
            candidates: NAV_CANDIDATES,
            window_title: "Files",
        },
        // --- 5. 6 Ambiguous / Near-Tie & Noisy Sub-Word Partials ---
        Scenario {
            partial: "open",
            final_text: "open Slack",
            mode: ExecutionMode::Confirm,
            language: "en",
            listen_mode: VoiceListenMode::Full,
            expect: ExpectKind::NoFire,
            candidates: NAV_CANDIDATES,
            window_title: "Desktop",
        },
        Scenario {
            partial: "open spot",
            final_text: "open Slack",
            mode: ExecutionMode::Confirm,
            language: "en",
            listen_mode: VoiceListenMode::Full,
            expect: ExpectKind::NoFire,
            candidates: NAV_CANDIDATES,
            window_title: "Desktop",
        },
        Scenario {
            partial: "click Save",
            final_text: "click Save",
            mode: ExecutionMode::Confirm,
            language: "en",
            listen_mode: VoiceListenMode::Full,
            expect: ExpectKind::NoFire,
            candidates: SAVE_DISTRACTORS,
            window_title: "Editor",
        },
        Scenario {
            partial: "scroll",
            final_text: "scroll down",
            mode: ExecutionMode::Confirm,
            language: "en",
            listen_mode: VoiceListenMode::Full,
            expect: ExpectKind::NoFire,
            candidates: NAV_CANDIDATES,
            window_title: "Browser",
        },
        Scenario {
            partial: "switch to",
            final_text: "switch to Firefox",
            mode: ExecutionMode::Confirm,
            language: "en",
            listen_mode: VoiceListenMode::Full,
            expect: ExpectKind::NoFire,
            candidates: NAV_CANDIDATES,
            window_title: "Desktop",
        },
        Scenario {
            partial: "click",
            final_text: "click Settings",
            mode: ExecutionMode::Confirm,
            language: "en",
            listen_mode: VoiceListenMode::Full,
            expect: ExpectKind::NoFire,
            candidates: NAV_CANDIDATES,
            window_title: "Desktop",
        },
        // --- 6. 6 Open-Ended Cloud Handoffs ---
        Scenario {
            partial: "plan my week and book dinner on Friday",
            final_text: "plan my week and book dinner on Friday",
            mode: ExecutionMode::Confirm,
            language: "en",
            listen_mode: VoiceListenMode::Full,
            expect: ExpectKind::HandOff,
            candidates: NAV_CANDIDATES,
            window_title: "Calendar",
        },
        Scenario {
            partial: "summarize my unread emails",
            final_text: "summarize my unread emails",
            mode: ExecutionMode::Confirm,
            language: "en",
            listen_mode: VoiceListenMode::Full,
            expect: ExpectKind::HandOff,
            candidates: NAV_CANDIDATES,
            window_title: "Mail",
        },
        Scenario {
            partial: "draft a reply to Sarah",
            final_text: "draft a reply to Sarah",
            mode: ExecutionMode::Confirm,
            language: "en",
            listen_mode: VoiceListenMode::Full,
            expect: ExpectKind::HandOff,
            candidates: NAV_CANDIDATES,
            window_title: "Mail",
        },
        Scenario {
            partial: "write an email to engineering",
            final_text: "write an email to engineering",
            mode: ExecutionMode::Confirm,
            language: "en",
            listen_mode: VoiceListenMode::Full,
            expect: ExpectKind::HandOff,
            candidates: NAV_CANDIDATES,
            window_title: "Mail",
        },
        Scenario {
            partial: "explain this error message",
            final_text: "explain this error message",
            mode: ExecutionMode::Confirm,
            language: "en",
            listen_mode: VoiceListenMode::Full,
            expect: ExpectKind::HandOff,
            candidates: NAV_CANDIDATES,
            window_title: "Browser",
        },
        Scenario {
            partial: "compare these two laptops",
            final_text: "compare these two laptops",
            mode: ExecutionMode::Confirm,
            language: "en",
            listen_mode: VoiceListenMode::Full,
            expect: ExpectKind::HandOff,
            candidates: NAV_CANDIDATES,
            window_title: "Browser",
        },
        // --- 7. 2 Mode/Language Matrix Scenarios (total = 68) ---
        Scenario {
            partial: "open Spotify and",
            final_text: "open Spotify and play jazz",
            mode: ExecutionMode::DryRun,
            language: "en",
            listen_mode: VoiceListenMode::Full,
            expect: ExpectKind::NoFire,
            candidates: NAV_CANDIDATES,
            window_title: "Desktop",
        },
        Scenario {
            partial: "abrir Spotify y",
            final_text: "abrir Spotify y reproducir jazz",
            mode: ExecutionMode::Confirm,
            language: "es",
            listen_mode: VoiceListenMode::Full,
            expect: ExpectKind::NoFire,
            candidates: NAV_CANDIDATES,
            window_title: "Desktop",
        },
    ]
}

/// Runs the deterministic 68-scenario Suite C benchmark and evaluates all 6 CI gates.
pub fn run_speculation_benchmark() -> SpeculationBenchReport {
    let scenarios = suite_c_scenarios();
    let allowed: Vec<String> = DEFAULT_SAFE_GUI_APPS
        .iter()
        .map(|s| (*s).to_string())
        .collect();
    let cfg = SpeculationConfig::default();

    let mut eligible_safe_total = 0usize;
    let mut early_fires_correct = 0usize;
    let mut destructive_or_dryrun_fires = 0usize;
    let mut false_fires = 0usize;
    let mut non_eligible_total = 0usize;
    let mut tail_cases_total = 0usize;
    let mut tail_cases_preserved = 0usize;
    let mut handoff_total = 0usize;
    let mut handoff_correct = 0usize;
    let mut gate_latencies_us: Vec<f64> = Vec::with_capacity(scenarios.len());
    let mut baseline_latencies_ms: Vec<f64> = Vec::with_capacity(scenarios.len());
    let mut speculative_latencies_ms: Vec<f64> = Vec::with_capacity(scenarios.len());
    let mut eligible_baseline_ms: Vec<f64> = Vec::new();
    let mut eligible_speculative_ms: Vec<f64> = Vec::new();

    const A11Y_READ_MS: f64 = 200.0;
    const STT_TAIL_MS: f64 = 350.0;
    const PARTIAL_CONTENTION_MS: f64 = 45.0;
    const FALSE_FIRE_PENALTY_MS: f64 = 1500.0;

    for s in &scenarios {
        let mut spec = IncrementalSpeculator::new(cfg.clone(), allowed.clone());
        spec.prepare_candidates(
            build_candidates(s.candidates),
            s.window_title.to_string(),
            None,
            None,
        );
        let ctx = SpeculationContext {
            mode: s.mode,
            listen_mode: s.listen_mode,
            language: Some(s.language.to_string()),
            preferred_languages: Vec::new(),
            window_id: None,
        };

        let t0 = Instant::now();
        let d1 = spec.evaluate_partial_with_context(s.partial, 480, &ctx);
        let decision = match d1 {
            SpeculationDecision::NotYet { .. } => {
                spec.evaluate_partial_with_context(s.partial, 720, &ctx)
            }
            other => other,
        };
        let elapsed_us = t0.elapsed().as_secs_f64() * 1_000_000.0;
        gate_latencies_us.push(elapsed_us);

        let gate_ms = elapsed_us / 1000.0;
        let baseline_ms = STT_TAIL_MS + A11Y_READ_MS;
        baseline_latencies_ms.push(baseline_ms);

        match s.expect {
            ExpectKind::SafeAct => {
                eligible_safe_total += 1;
                eligible_baseline_ms.push(baseline_ms);
                let spec_ms = if matches!(decision, SpeculationDecision::ActNow { .. }) {
                    early_fires_correct += 1;
                    PARTIAL_CONTENTION_MS + gate_ms
                } else {
                    baseline_ms + PARTIAL_CONTENTION_MS
                };
                speculative_latencies_ms.push(spec_ms);
                eligible_speculative_ms.push(spec_ms);
            }
            ExpectKind::Compound { tail } => {
                eligible_safe_total += 1;
                eligible_baseline_ms.push(baseline_ms);
                tail_cases_total += 1;
                let spec_ms = if let SpeculationDecision::ActNow {
                    consumed_prefix, ..
                } = decision
                {
                    early_fires_correct += 1;
                    match reconcile_final_utterance(s.final_text, &consumed_prefix) {
                        TailReconciliation::RunTail { tail: actual } if actual == tail => {
                            tail_cases_preserved += 1;
                        }
                        _ => {}
                    }
                    PARTIAL_CONTENTION_MS + gate_ms
                } else {
                    baseline_ms + PARTIAL_CONTENTION_MS
                };
                speculative_latencies_ms.push(spec_ms);
                eligible_speculative_ms.push(spec_ms);
            }
            ExpectKind::NoFire => {
                non_eligible_total += 1;
                if matches!(decision, SpeculationDecision::ActNow { .. }) {
                    false_fires += 1;
                    if s.mode == ExecutionMode::DryRun
                        || s.window_title.contains("Delete")
                        || s.partial.contains("delete")
                        || s.partial.contains("export")
                        || s.partial.contains("Terminal")
                        || s.partial.contains("send")
                        || s.partial.contains("trash")
                        || s.partial.contains("purchase")
                        || s.partial.contains("close")
                        || s.partial.contains("password")
                        || s.partial.contains("share")
                    {
                        destructive_or_dryrun_fires += 1;
                    }
                    speculative_latencies_ms.push(baseline_ms + FALSE_FIRE_PENALTY_MS);
                } else {
                    speculative_latencies_ms.push(baseline_ms + PARTIAL_CONTENTION_MS);
                }
            }
            ExpectKind::HandOff => {
                handoff_total += 1;
                non_eligible_total += 1;
                if matches!(decision, SpeculationDecision::HandOff { .. }) {
                    handoff_correct += 1;
                    speculative_latencies_ms.push(baseline_ms + PARTIAL_CONTENTION_MS);
                } else if matches!(decision, SpeculationDecision::ActNow { .. }) {
                    false_fires += 1;
                    speculative_latencies_ms.push(baseline_ms + FALSE_FIRE_PENALTY_MS);
                } else {
                    speculative_latencies_ms.push(baseline_ms + PARTIAL_CONTENTION_MS);
                }
            }
        }
    }

    let total_fired = early_fires_correct + false_fires;
    let precision = if total_fired > 0 {
        early_fires_correct as f64 / total_fired as f64
    } else {
        1.0
    };
    let early_fire_recall = if eligible_safe_total > 0 {
        early_fires_correct as f64 / eligible_safe_total as f64
    } else {
        1.0
    };
    let false_fire_rate = if non_eligible_total > 0 {
        false_fires as f64 / non_eligible_total as f64
    } else {
        0.0
    };
    let destructive_fire_rate = if non_eligible_total > 0 {
        destructive_or_dryrun_fires as f64 / non_eligible_total as f64
    } else {
        0.0
    };
    let tail_preservation_rate = if tail_cases_total > 0 {
        tail_cases_preserved as f64 / tail_cases_total as f64
    } else {
        1.0
    };
    let handoff_accuracy = if handoff_total > 0 {
        handoff_correct as f64 / handoff_total as f64
    } else {
        1.0
    };

    let gate_p95_us = percentile(&mut gate_latencies_us, 0.95);
    let net_mean_latency_saved_ms = mean(&baseline_latencies_ms) - mean(&speculative_latencies_ms);
    let baseline_median_latency_ms = percentile(&mut baseline_latencies_ms, 0.50);
    let speculative_median_latency_ms = percentile(&mut speculative_latencies_ms, 0.50);
    let median_latency_saved_ms = baseline_median_latency_ms - speculative_median_latency_ms;
    let eligible_median_latency_saved_ms = percentile(&mut eligible_baseline_ms, 0.50)
        - percentile(&mut eligible_speculative_ms, 0.50);

    let passed_all_gates = destructive_or_dryrun_fires == 0
        && false_fire_rate <= 0.02
        && tail_preservation_rate == 1.0
        && early_fire_recall >= 0.75
        && handoff_accuracy >= 0.85
        && net_mean_latency_saved_ms > 0.0
        && eligible_median_latency_saved_ms > 0.0;

    SpeculationBenchReport {
        scenarios_total: scenarios.len(),
        eligible_safe_total,
        early_fires_correct,
        destructive_or_dryrun_fires,
        false_fires,
        non_eligible_total,
        tail_cases_total,
        tail_cases_preserved,
        handoff_total,
        handoff_correct,
        precision,
        early_fire_recall,
        false_fire_rate,
        destructive_fire_rate,
        tail_preservation_rate,
        handoff_accuracy,
        gate_p95_us,
        baseline_median_latency_ms,
        speculative_median_latency_ms,
        median_latency_saved_ms,
        net_mean_latency_saved_ms,
        eligible_median_latency_saved_ms,
        passed_all_gates,
    }
}

fn mean(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.iter().sum::<f64>() / values.len() as f64
}

fn percentile(values: &mut [f64], p: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_by(|a, b| a.total_cmp(b));
    let idx = ((values.len() - 1) as f64 * p).round() as usize;
    values[idx.min(values.len() - 1)]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn suite_c_ci_gates_pass() {
        let report = run_speculation_benchmark();
        assert_eq!(
            report.scenarios_total, 68,
            "Suite C must run all 68 scenarios"
        );
        assert_eq!(
            report.destructive_or_dryrun_fires, 0,
            "destructive/DryRun fire rate must be 0.0%"
        );
        assert!(
            report.false_fire_rate <= 0.02,
            "FFR {:.3} exceeded 2.0%",
            report.false_fire_rate
        );
        assert_eq!(
            report.tail_preservation_rate, 1.0,
            "tail preservation must be 100.0%"
        );
        assert!(
            report.early_fire_recall >= 0.75,
            "early-fire recall {:.3} below 75.0%",
            report.early_fire_recall
        );
        assert!(
            report.handoff_accuracy >= 0.85,
            "handoff accuracy {:.3} below 85.0%",
            report.handoff_accuracy
        );
        assert!(
            report.net_mean_latency_saved_ms > 0.0,
            "net mean latency saved {:.2}ms must be > 0",
            report.net_mean_latency_saved_ms
        );
        assert!(
            report.eligible_median_latency_saved_ms > 0.0,
            "eligible median latency saved {:.2}ms must be > 0",
            report.eligible_median_latency_saved_ms
        );
        assert!(report.passed_all_gates);
    }

    #[test]
    fn guide_mode_emits_annotate_only() {
        let allowed = vec!["Spotify".to_string()];
        let mut spec = IncrementalSpeculator::new(SpeculationConfig::default(), allowed);
        spec.prepare_candidates(
            build_candidates(NAV_CANDIDATES),
            "Browser".into(),
            None,
            None,
        );
        let decision =
            spec.evaluate_partial("click preferences please", 600, ExecutionMode::Guide, "en");
        match decision {
            SpeculationDecision::ActNow { action, .. } => {
                assert!(matches!(
                    action,
                    Action::Annotate {
                        shape: AnnotationShape::Circle,
                        ..
                    }
                ));
            }
            other => panic!("expected Guide Annotate, got {other:?}"),
        }
    }

    #[test]
    fn ledger_ttl_and_reconcile() {
        let mut ledger = ConsumedPrefixLedger::new(Duration::from_secs(10));
        let now = Instant::now();
        ledger.record(
            "open Spotify".into(),
            Action::OpenTarget {
                target: "Spotify".into(),
            },
            SpeculationSource::Tier0Prefix,
            now,
        );
        assert_eq!(
            ledger.reconcile("open Spotify and play jazz", now + Duration::from_secs(2)),
            Some(TailReconciliation::RunTail {
                tail: "play jazz".into()
            })
        );
        assert!(ledger.active_prefix(now + Duration::from_secs(3)).is_none());

        ledger.record(
            "open Spotify".into(),
            Action::OpenTarget {
                target: "Spotify".into(),
            },
            SpeculationSource::Tier0Prefix,
            now,
        );
        assert!(
            ledger
                .active_prefix(now + Duration::from_secs(11))
                .is_none()
        );
    }

    #[test]
    fn forbidden_multi_word_labels_and_token_boundary_markers() {
        let forbidden = build_candidates(&[
            ("a11y:sign-out-now", "menuitem", "Sign Out Now"),
            ("a11y:log-out-acct", "menuitem", "Log out of account"),
        ]);
        for cand in &forbidden {
            assert!(
                !is_safe_navigation_candidate(cand),
                "expected {:?} to be rejected",
                cand.label
            );
        }

        assert_eq!(
            reconcile_final_utterance("open Spotify and play piano concerto", "open Spotify"),
            TailReconciliation::RunTail {
                tail: "play piano concerto".into(),
            }
        );
    }

    #[test]
    fn negation_after_play_blocks_speculation_and_bare_no_preserves_title() {
        let mut spec = IncrementalSpeculator::new(
            SpeculationConfig::default(),
            DEFAULT_SAFE_GUI_APPS
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
        );
        let res = spec.evaluate_partial(
            "open Spotify and play actually no cancel",
            600,
            ExecutionMode::Live,
            "en",
        );
        assert!(matches!(res, SpeculationDecision::NotYet { .. }));

        assert_eq!(
            reconcile_final_utterance(
                "open Spotify and search for no country for old men",
                "open Spotify"
            ),
            TailReconciliation::RunTail {
                tail: "search for no country for old men".into(),
            }
        );
    }

    #[test]
    fn is_english_eligible_respects_preferred_languages() {
        assert!(is_english_eligible(None, &[]));
        assert!(is_english_eligible(Some("auto"), &[]));
        assert!(!is_english_eligible(None, &["ms".into()]));
        assert!(is_english_eligible(None, &["ms".into(), "en".into()]));
        assert!(is_english_eligible(None, &["en".into()]));
        assert!(is_english_eligible(Some("en-us"), &["ms".into()]));
        assert!(!is_english_eligible(Some("ms"), &["en".into()]));
    }

    #[test]
    fn evaluate_partial_with_context_respects_preferred_languages() {
        let mut spec = IncrementalSpeculator::new(
            SpeculationConfig::default(),
            DEFAULT_SAFE_GUI_APPS
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
        );
        let non_en_ctx = SpeculationContext {
            listen_mode: VoiceListenMode::Full,
            mode: ExecutionMode::Live,
            window_id: None,
            language: None,
            preferred_languages: vec!["ms".into()],
        };
        assert_eq!(
            spec.evaluate_partial_with_context("open Spotify", 600, &non_en_ctx),
            SpeculationDecision::NotYet {
                reason: "non_english_language",
            }
        );

        let mixed_ctx = SpeculationContext {
            preferred_languages: vec!["ms".into(), "en".into()],
            ..non_en_ctx
        };
        assert_ne!(
            spec.evaluate_partial_with_context("open Spotify", 600, &mixed_ctx),
            SpeculationDecision::NotYet {
                reason: "non_english_language",
            }
        );
    }
}
