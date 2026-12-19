//! Deterministic Tier-0 intent router (`Rule -> optional System 1 -> System 2`).
//!
//! Classifies user prompts in `<1ms` before invoking any LLM:
//! - [`IntentKind::DirectAction`]: unambiguous local command handled directly by [`parse_instant`].
//! - [`IntentKind::Question`]: conversational or informational question (prefers optional fast System 1).
//! - [`IntentKind::Ambiguous`]: underspecified request that may need clarification via `AskUser`.
//! - [`IntentKind::Goal`]: multi-step desktop objective routed to the full System 2 vision/a11y planner.

use serde::{Deserialize, Serialize};

use crate::action::Action;
use crate::instant::parse_instant;

/// Controls when voice transcripts are treated as addressed to the agent.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AddressingMode {
    /// Respond to every non-empty utterance.
    #[default]
    Always,
    /// Strip wake words if present, ignore side-talk, and allow imperative/direct requests.
    Smart,
    /// Respond only when the utterance starts with a wake word.
    WakeWord,
}

const DEFAULT_WAKE_WORDS: &[&str] = &[
    "hey gliderun",
    "hi gliderun",
    "gliderun",
    "hey glide",
    "glide",
    "hey computer",
    "computer",
];

const SMART_OPENERS: &[&str] = &[
    "okay", "ok", "alright", "well", "hey", "hi", "hello", "good", "now", "um", "uh",
];

const SIDE_TALK_PREFIXES: &[&str] = &[
    "so ",
    "and ",
    "yeah ",
    "look at ",
    "you know",
    "i told you",
    "this is ",
    "that's ",
    "it's ",
    "okay so ",
];

const DIRECT_REQUEST_PREFIXES: &[&str] = &[
    "open",
    "click",
    "scroll",
    "type",
    "press",
    "close",
    "go",
    "find",
    "search",
    "play",
    "write",
    "create",
    "make",
    "download",
    "show",
    "switch",
    "move",
    "copy",
    "paste",
    "save",
    "delete",
    "clear",
    "stop",
    "pause",
    "zoom",
    "refresh",
    "back",
    "forward",
    "calculate",
    "compute",
    "multiply",
    "divide",
    "add",
    "subtract",
    "draw",
    "circle",
    "highlight",
    "annotate",
    "point to",
    "point at",
    "explain",
    "tell me",
    "help",
    "check",
    "read",
    "summarize",
    "list",
    "run",
    "start",
    "launch",
    "quit",
    "minimize",
    "maximize",
    "focus",
    "select",
    "drag",
    "send",
    "reply",
    "try",
    "undo",
    "redo",
    "edit",
    "fix",
    "install",
    "update",
    "turn",
    "set",
    "change",
    "toggle",
    "enable",
    "disable",
    "mute",
    "unmute",
    "new chat",
    "new conversation",
    "reset",
    "continue",
    "resume",
    "can you",
    "could you",
    "would you",
    "will you",
    "can i",
    "are you seeing",
    "please",
    "what",
    "where",
    "how",
    "why",
];

pub(crate) fn strip_wake_word<'a>(trimmed: &'a str, wake_words: &[&str]) -> Option<&'a str> {
    let lower = trimmed.to_ascii_lowercase();
    let words = if wake_words.is_empty() {
        DEFAULT_WAKE_WORDS
    } else {
        wake_words
    };
    for &wake in words {
        let wake_lower = wake.trim().to_ascii_lowercase();
        if wake_lower.is_empty() || !lower.starts_with(&wake_lower) {
            continue;
        }
        let rest = &trimmed[wake_lower.len()..];
        if let Some(first) = rest.chars().next()
            && !first.is_whitespace()
            && !matches!(first, ',' | ':' | '.' | '!' | '?' | ';')
        {
            continue;
        }
        let cleaned = rest.trim_start_matches(|c: char| {
            c.is_whitespace() || matches!(c, ',' | ':' | '.' | '!' | '?' | ';')
        });
        return Some(cleaned);
    }
    None
}

fn strip_smart_openers(mut lower: &str) -> &str {
    for _ in 0..2 {
        let mut stripped = None;
        for &opener in SMART_OPENERS {
            if let Some(rest) = lower.strip_prefix(opener)
                && let Some(first) = rest.chars().next()
                && matches!(first, ',' | '.' | '!' | ' ')
            {
                stripped = Some(rest.trim_start_matches([',', '.', '!', ' ']));
                break;
            }
        }
        match stripped {
            Some(next) if !next.is_empty() => lower = next,
            _ => break,
        }
    }
    lower
}

/// Detects and strips a leading wake word from `text` regardless of addressing mode,
/// returning `(stripped_text, matched)`.
#[must_use]
pub fn detect_and_strip_wake_word(text: &str, wake_words: &[&str]) -> (String, bool) {
    let trimmed = text.trim();
    match strip_wake_word(trimmed, wake_words) {
        Some(rest) => (rest.to_string(), true),
        None => (trimmed.to_string(), false),
    }
}

fn starts_with_word_or_phrase(lower: &str, prefix: &str) -> bool {
    if !lower.starts_with(prefix) {
        return false;
    }
    let rest = &lower[prefix.len()..];
    rest.is_empty()
        || rest
            .chars()
            .next()
            .is_some_and(|c| !c.is_alphanumeric() && c != '_')
}

/// Filter a voice transcript according to [`AddressingMode`], returning `None` for ignored chatter.
pub fn filter_addressed_utterance(
    transcript: &str,
    mode: AddressingMode,
    wake_words: &[&str],
) -> Option<String> {
    let trimmed = transcript.trim();
    if trimmed.is_empty() {
        return None;
    }

    match mode {
        AddressingMode::Always => Some(trimmed.to_string()),
        AddressingMode::WakeWord => {
            let rest = strip_wake_word(trimmed, wake_words)?;
            if rest.is_empty() {
                None
            } else {
                Some(rest.to_string())
            }
        }
        AddressingMode::Smart => {
            if let Some(rest) = strip_wake_word(trimmed, wake_words) {
                return if rest.is_empty() {
                    None
                } else {
                    Some(rest.to_string())
                };
            }

            let lower = trimmed.to_ascii_lowercase();
            if SIDE_TALK_PREFIXES.iter().any(|p| lower.starts_with(p)) {
                return None;
            }

            let stripped = strip_smart_openers(&lower);
            if SIDE_TALK_PREFIXES.iter().any(|p| stripped.starts_with(p)) {
                return None;
            }

            if parse_instant(trimmed).is_some()
                || DIRECT_REQUEST_PREFIXES
                    .iter()
                    .any(|p| starts_with_word_or_phrase(stripped, p))
            {
                Some(trimmed.to_string())
            } else {
                None
            }
        }
    }
}

/// High-level intent category determined by Tier-0 rules.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IntentKind {
    DirectAction,
    Goal,
    Question,
    Ambiguous,
}

/// Execution tier selected for a prompt.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RouteTier {
    /// Deterministic local rule (`<1ms`, zero LLM call).
    Rule,
    /// Optional fast local model (e.g. `blazr` / `ollama`) for quick replies or triage.
    System1,
    /// Full multi-turn vision + accessibility planner.
    System2,
}

/// Output of the deterministic Tier-0 router.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RouteDecision {
    pub kind: IntentKind,
    pub tier: RouteTier,
    pub instant_action: Option<Action>,
    pub reason: String,
}

const QUESTION_PREFIXES: &[&str] = &[
    "what ",
    "what's ",
    "why ",
    "how ",
    "when ",
    "where ",
    "who ",
    "is ",
    "are ",
    "can you explain",
    "tell me ",
    "explain ",
    "summarize ",
];

const DESKTOP_ACTION_VERBS: &[&str] = &[
    "open ",
    "click ",
    "type ",
    "press ",
    "scroll ",
    "play ",
    "close ",
    "switch ",
    "go to ",
    "navigate ",
    "search ",
    "fill ",
    "submit ",
    "drag ",
    "select ",
    "refresh ",
    "reload ",
    "start ",
    "launch ",
];

const AMBIGUOUS_EXACT: &[&str] = &[
    "do it",
    "fix it",
    "fix that",
    "that one",
    "this one",
    "do that",
    "help",
    "hey",
    "hello",
    "hi",
    "test",
    "something",
];

/// Classifies a prompt deterministically before any model call.
#[must_use]
pub fn classify_intent(prompt: &str) -> RouteDecision {
    let trimmed = prompt.trim();
    let lower = trimmed.to_ascii_lowercase();
    let clean = lower.trim_end_matches(['.', '!', '?']).trim();

    // 1. Deterministic instant action (<1ms, zero LLM).
    if let Some(action) = parse_instant(trimmed) {
        return RouteDecision {
            kind: IntentKind::DirectAction,
            tier: RouteTier::Rule,
            instant_action: Some(action),
            reason: "matched deterministic instant rule".to_string(),
        };
    }

    // 2. Underspecified / ambiguous utterances.
    if clean.is_empty()
        || AMBIGUOUS_EXACT.contains(&clean)
        || (clean.split_whitespace().count() == 1 && !clean.contains('.'))
    {
        return RouteDecision {
            kind: IntentKind::Ambiguous,
            tier: RouteTier::System1,
            instant_action: None,
            reason: "underspecified prompt; clarify or triage via System 1".to_string(),
        };
    }

    // 3. Pure informational question (no explicit desktop action verb).
    let has_desktop_verb = DESKTOP_ACTION_VERBS.iter().any(|verb| lower.contains(verb));
    let looks_like_question = trimmed.ends_with('?')
        || QUESTION_PREFIXES
            .iter()
            .any(|prefix| lower.starts_with(prefix));

    if looks_like_question && !has_desktop_verb {
        return RouteDecision {
            kind: IntentKind::Question,
            tier: RouteTier::System1,
            instant_action: None,
            reason: "question without desktop action verbs; route to System 1".to_string(),
        };
    }

    // 4. Multi-step desktop goal -> full System 2 vision + a11y planner.
    RouteDecision {
        kind: IntentKind::Goal,
        tier: RouteTier::System2,
        instant_action: None,
        reason: "multi-step desktop objective; route to System 2".to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn routes_instant_commands_to_tier0_rule() {
        let d = classify_intent("scroll down");
        assert_eq!(d.kind, IntentKind::DirectAction);
        assert_eq!(d.tier, RouteTier::Rule);
        assert!(d.instant_action.is_some());
    }

    #[test]
    fn routes_pure_questions_to_system1() {
        let d = classify_intent("What is the capital of Japan?");
        assert_eq!(d.kind, IntentKind::Question);
        assert_eq!(d.tier, RouteTier::System1);
        assert!(d.instant_action.is_none());
    }

    #[test]
    fn routes_ambiguous_prompts_to_system1() {
        let d = classify_intent("do it.");
        assert_eq!(d.kind, IntentKind::Ambiguous);
        assert_eq!(d.tier, RouteTier::System1);
    }

    #[test]
    fn routes_actionable_questions_and_goals_to_system2() {
        let d1 = classify_intent("Can you open 2048game.com and play until score 40?");
        assert_eq!(d1.kind, IntentKind::Goal);
        assert_eq!(d1.tier, RouteTier::System2);

        let d2 = classify_intent("Open 10fastfingers.com and complete the typing test");
        assert_eq!(d2.kind, IntentKind::Goal);
        assert_eq!(d2.tier, RouteTier::System2);
    }

    #[test]
    fn filter_always_returns_trimmed_non_empty() {
        assert_eq!(
            filter_addressed_utterance("  hello world  ", AddressingMode::Always, &[]),
            Some("hello world".to_string())
        );
        assert_eq!(
            filter_addressed_utterance("   ", AddressingMode::Always, &[]),
            None
        );
    }

    #[test]
    fn filter_wake_word_strips_and_ignores_side_talk() {
        assert_eq!(
            filter_addressed_utterance("Hey Gliderun, open Notes", AddressingMode::WakeWord, &[]),
            Some("open Notes".to_string())
        );
        assert_eq!(
            filter_addressed_utterance("Open Chrome", AddressingMode::WakeWord, &[]),
            None
        );
    }

    #[test]
    fn filter_smart_allows_imperatives_and_ignores_chatter() {
        assert_eq!(
            filter_addressed_utterance("Hey Gliderun, open Notes", AddressingMode::Smart, &[]),
            Some("open Notes".to_string())
        );
        assert_eq!(
            filter_addressed_utterance("Open Chrome", AddressingMode::Smart, &[]),
            Some("Open Chrome".to_string())
        );
        assert_eq!(
            filter_addressed_utterance(
                "So yeah, look at what it's doing",
                AddressingMode::Smart,
                &[]
            ),
            None
        );
        assert_eq!(
            filter_addressed_utterance(
                "Okay, calculate 1622 times 180",
                AddressingMode::Smart,
                &[]
            ),
            Some("Okay, calculate 1622 times 180".to_string())
        );
        assert_eq!(
            filter_addressed_utterance("Okay, so do you want lunch?", AddressingMode::Smart, &[]),
            None
        );
        assert_eq!(
            filter_addressed_utterance("Highlight the button", AddressingMode::Smart, &[]),
            Some("Highlight the button".to_string())
        );
        assert_eq!(
            filter_addressed_utterance("Hey GlideRun. Open Chrome", AddressingMode::WakeWord, &[]),
            Some("Open Chrome".to_string())
        );
    }
}
