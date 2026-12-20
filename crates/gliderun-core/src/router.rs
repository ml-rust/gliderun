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
    "hey computer",
    "computer",
];

/// Contextual signals provided to an [`AddressingClassifier`].
#[derive(Debug, Clone, Default)]
pub struct AddressingContext<'a> {
    /// Titles/app names currently visible on the user's desktop (from WarmScreenHub / active window).
    pub screen_terms: &'a [String],
    /// Whether the user is in an active follow-up engagement window.
    pub engaged: bool,
}

/// Result produced by an [`AddressingClassifier`].
#[derive(Debug, Clone, PartialEq)]
pub struct AddressingDecision {
    pub addressed: bool,
    pub cleaned_text: String,
    pub score: f32,
    pub reason: &'static str,
}

/// Trait for determining whether a voice utterance is addressed to the agent.
pub trait AddressingClassifier: Send + Sync {
    fn classify(
        &self,
        text: &str,
        mode: AddressingMode,
        ctx: &AddressingContext<'_>,
    ) -> AddressingDecision;
}

/// Universal, language-agnostic structural addressing scorer.
#[derive(Debug, Clone, Copy, Default)]
pub struct StructuralAddressingScorer;

const SMART_OPENERS: &[&str] = &[
    "okay", "ok", "alright", "well", "hey", "hi", "hello", "good", "now", "um", "uh",
];

const SIDE_TALK_PREFIXES: &[&str] = &[
    "he said",
    "she said",
    "they said",
    "i told you",
    "i was just",
    "you know",
    "never mind",
    "nevermind",
    "oh right",
    "okay so",
];

const GENERIC_SCREEN_TOKENS: &[&str] = &[
    "the",
    "and",
    "for",
    "new",
    "tab",
    "app",
    "all",
    "not",
    "you",
    "are",
    "was",
    "has",
    "had",
    "but",
    "can",
    "get",
    "set",
    "one",
    "two",
    "its",
    "out",
    "off",
    "run",
    "use",
    "via",
    "this",
    "that",
    "with",
    "from",
    "your",
    "have",
    "will",
    "what",
    "when",
    "where",
    "just",
    "very",
    "into",
    "more",
    "some",
    "than",
    "then",
    "them",
    "they",
    "here",
    "there",
    "about",
    "after",
    "other",
    "which",
    "their",
    "could",
    "would",
    "should",
    "window",
    "untitled",
    "document",
    "page",
    "home",
    "file",
    "edit",
    "view",
    "general",
    "code",
    "studio",
    "preview",
    "pdf",
    "google",
    "microsoft",
    "visual",
    "apple",
    "windows",
    "system",
    "desktop",
    "screen",
    "help",
    "back",
    "next",
    "close",
    "open",
    "save",
    "search",
    "settings",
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
            && !matches!(
                first,
                ',' | ':'
                    | '.'
                    | '!'
                    | '?'
                    | ';'
                    | '，'
                    | '。'
                    | '！'
                    | '？'
                    | '、'
                    | '：'
                    | '؛'
                    | '؟'
            )
        {
            continue;
        }
        let cleaned = rest.trim_start_matches(|c: char| {
            c.is_whitespace()
                || matches!(
                    c,
                    ',' | ':'
                        | '.'
                        | '!'
                        | '?'
                        | ';'
                        | '，'
                        | '。'
                        | '！'
                        | '？'
                        | '、'
                        | '：'
                        | '؛'
                        | '؟'
                )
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

fn has_question_mark(text: &str) -> bool {
    text.chars().any(|c| matches!(c, '?' | '？' | '؟'))
}

fn is_non_spaced_script_char(c: char) -> bool {
    matches!(
        c,
        '\u{3040}'..='\u{309F}' // Hiragana
            | '\u{30A0}'..='\u{30FF}' // Katakana
            | '\u{31F0}'..='\u{31FF}' // Katakana Phonetic Extensions
            | '\u{3400}'..='\u{4DBF}' // CJK Extension A
            | '\u{4E00}'..='\u{9FFF}' // CJK Unified Ideographs
            | '\u{F900}'..='\u{FAFF}' // CJK Compatibility Ideographs
            | '\u{FF65}'..='\u{FF9F}' // Halfwidth Katakana
            | '\u{0E00}'..='\u{0EFF}' // Thai & Lao
            | '\u{1000}'..='\u{109F}' // Myanmar
            | '\u{1780}'..='\u{17FF}' // Khmer
    ) && c.is_alphanumeric()
}

fn is_side_talk_narration(lower: &str) -> bool {
    if SIDE_TALK_PREFIXES
        .iter()
        .any(|p| starts_with_word_or_phrase(lower, p))
    {
        return true;
    }
    let stripped = strip_smart_openers(lower);
    SIDE_TALK_PREFIXES
        .iter()
        .any(|p| starts_with_word_or_phrase(stripped, p))
}

fn contains_term_with_boundary(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() {
        return false;
    }
    let needle_first_non_spaced = needle.chars().next().is_some_and(is_non_spaced_script_char);
    let needle_last_non_spaced = needle
        .chars()
        .next_back()
        .is_some_and(is_non_spaced_script_char);
    let mut start = 0;
    while let Some(rel) = haystack[start..].find(needle) {
        let idx = start + rel;
        let end = idx + needle.len();
        let left_ok = needle_first_non_spaced
            || haystack[..idx]
                .chars()
                .next_back()
                .is_none_or(|c| (!c.is_alphanumeric() && c != '_') || is_non_spaced_script_char(c));
        let right_ok = needle_last_non_spaced
            || haystack[end..]
                .chars()
                .next()
                .is_none_or(|c| (!c.is_alphanumeric() && c != '_') || is_non_spaced_script_char(c));
        if left_ok && right_ok {
            return true;
        }
        let next_step = haystack[idx..].chars().next().map_or(1, char::len_utf8);
        start = idx + next_step;
    }
    false
}

fn meets_screen_term_min_len(term: &str) -> bool {
    let min_len = if term.chars().all(is_non_spaced_script_char) {
        2
    } else {
        3
    };
    term.chars().count() >= min_len
}

fn is_screen_grounded(text: &str, screen_terms: &[String]) -> bool {
    if screen_terms.is_empty() {
        return false;
    }
    let haystack = text.to_lowercase();
    for raw_term in screen_terms {
        let term = raw_term.trim().to_lowercase();
        if !meets_screen_term_min_len(&term) {
            continue;
        }
        if contains_term_with_boundary(&haystack, &term) {
            return true;
        }
        for token in term.split(|c: char| !c.is_alphanumeric()) {
            if !meets_screen_term_min_len(token) {
                continue;
            }
            if GENERIC_SCREEN_TOKENS.contains(&token) {
                continue;
            }
            if contains_term_with_boundary(&haystack, token) {
                return true;
            }
        }
    }
    false
}

fn is_complete_utterance(text: &str) -> bool {
    let word_count = text
        .split_whitespace()
        .filter(|w| w.chars().any(char::is_alphanumeric))
        .count();
    if word_count >= 2 {
        return true;
    }
    let non_spaced_chars = text
        .chars()
        .filter(|&c| is_non_spaced_script_char(c))
        .count();
    non_spaced_chars >= 2
}

impl StructuralAddressingScorer {
    pub(crate) fn classify_with_wake_words(
        &self,
        text: &str,
        mode: AddressingMode,
        wake_words: &[&str],
        ctx: &AddressingContext<'_>,
    ) -> AddressingDecision {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return AddressingDecision {
                addressed: false,
                cleaned_text: String::new(),
                score: 0.0,
                reason: "empty",
            };
        }

        match mode {
            AddressingMode::Always => AddressingDecision {
                addressed: true,
                cleaned_text: trimmed.to_string(),
                score: 1.0,
                reason: "always",
            },
            AddressingMode::WakeWord => {
                if let Some(rest) = strip_wake_word(trimmed, wake_words) {
                    if rest.is_empty() {
                        return AddressingDecision {
                            addressed: false,
                            cleaned_text: String::new(),
                            score: 0.0,
                            reason: "wake_word_only",
                        };
                    }
                    return AddressingDecision {
                        addressed: true,
                        cleaned_text: rest.to_string(),
                        score: 1.0,
                        reason: "wake_word",
                    };
                }
                if ctx.engaged {
                    return AddressingDecision {
                        addressed: true,
                        cleaned_text: trimmed.to_string(),
                        score: 1.0,
                        reason: "engaged_followup",
                    };
                }
                AddressingDecision {
                    addressed: false,
                    cleaned_text: trimmed.to_string(),
                    score: 0.0,
                    reason: "missing_wake_word",
                }
            }
            AddressingMode::Smart => {
                if let Some(rest) = strip_wake_word(trimmed, wake_words) {
                    if rest.is_empty() {
                        return AddressingDecision {
                            addressed: false,
                            cleaned_text: String::new(),
                            score: 0.0,
                            reason: "wake_word_only",
                        };
                    }
                    return AddressingDecision {
                        addressed: true,
                        cleaned_text: rest.to_string(),
                        score: 1.0,
                        reason: "wake_word",
                    };
                }

                if ctx.engaged {
                    return AddressingDecision {
                        addressed: true,
                        cleaned_text: trimmed.to_string(),
                        score: 1.0,
                        reason: "engaged_followup",
                    };
                }

                let lower = trimmed.to_ascii_lowercase();
                if is_side_talk_narration(&lower) {
                    return AddressingDecision {
                        addressed: false,
                        cleaned_text: trimmed.to_string(),
                        score: 0.0,
                        reason: "side_talk_narration",
                    };
                }

                if has_question_mark(trimmed) {
                    return AddressingDecision {
                        addressed: true,
                        cleaned_text: trimmed.to_string(),
                        score: 0.9,
                        reason: "question",
                    };
                }

                if trimmed.chars().any(char::is_numeric) {
                    return AddressingDecision {
                        addressed: true,
                        cleaned_text: trimmed.to_string(),
                        score: 0.9,
                        reason: "numeric_or_math",
                    };
                }

                if is_screen_grounded(trimmed, ctx.screen_terms) {
                    return AddressingDecision {
                        addressed: true,
                        cleaned_text: trimmed.to_string(),
                        score: 0.85,
                        reason: "screen_grounded",
                    };
                }

                if parse_instant(trimmed).is_some() {
                    return AddressingDecision {
                        addressed: true,
                        cleaned_text: trimmed.to_string(),
                        score: 0.9,
                        reason: "instant_command",
                    };
                }

                if is_complete_utterance(trimmed) {
                    return AddressingDecision {
                        addressed: true,
                        cleaned_text: trimmed.to_string(),
                        score: 0.75,
                        reason: "complete_utterance",
                    };
                }

                AddressingDecision {
                    addressed: false,
                    cleaned_text: trimmed.to_string(),
                    score: 0.0,
                    reason: "short_ungrounded_fragment",
                }
            }
        }
    }
}

impl AddressingClassifier for StructuralAddressingScorer {
    fn classify(
        &self,
        text: &str,
        mode: AddressingMode,
        ctx: &AddressingContext<'_>,
    ) -> AddressingDecision {
        self.classify_with_wake_words(text, mode, &[], ctx)
    }
}

/// Filter a voice transcript according to [`AddressingMode`], returning `None` for ignored chatter.
pub fn filter_addressed_utterance(
    transcript: &str,
    mode: AddressingMode,
    wake_words: &[&str],
) -> Option<String> {
    let ctx = AddressingContext::default();
    let decision = if wake_words.is_empty() {
        StructuralAddressingScorer.classify(transcript, mode, &ctx)
    } else {
        StructuralAddressingScorer.classify_with_wake_words(transcript, mode, wake_words, &ctx)
    };
    if decision.addressed {
        Some(decision.cleaned_text)
    } else {
        None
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
                "Okay, calculate 1622 times 180",
                AddressingMode::Smart,
                &[]
            ),
            Some("Okay, calculate 1622 times 180".to_string())
        );
        assert_eq!(
            filter_addressed_utterance("Hey GlideRun. Open Chrome", AddressingMode::WakeWord, &[]),
            Some("Open Chrome".to_string())
        );
        for cmd in [
            "Can you open calculator for me",
            "Highlight the button",
            "scroll down",
            "zoom in",
            "who is on screen",
            "calculate 1622 times 180",
            "what's on my screen?",
            "so what's on my screen?",
            "look at Chrome and tell me",
            "and scroll down",
            "hold on, stop!",
            "click Submit",
            "draw a circle",
        ] {
            assert_eq!(
                filter_addressed_utterance(cmd, AddressingMode::Smart, &[]),
                Some(cmd.to_string()),
                "expected Smart mode to accept: {cmd}"
            );
        }
        for rejected in [
            "He said we should meet tomorrow",
            "Never mind",
            "You know what I mean",
            "small",
        ] {
            assert_eq!(
                filter_addressed_utterance(rejected, AddressingMode::Smart, &[]),
                None,
                "expected Smart mode to reject: {rejected}"
            );
        }
        assert_eq!(strip_wake_word("glide across the screen", &[]), None);
    }

    #[test]
    fn structural_scorer_multilingual_standby_accepts_all_scripts() {
        let scorer = StructuralAddressingScorer;
        let empty = AddressingContext::default();
        let chrome_terms = vec!["Google Chrome".to_string()];
        let chrome_ctx = AddressingContext {
            screen_terms: &chrome_terms,
            engaged: false,
        };

        // English
        assert_eq!(
            scorer
                .classify(
                    "Can you open calculator for me",
                    AddressingMode::Smart,
                    &empty
                )
                .reason,
            "complete_utterance"
        );
        assert_eq!(
            scorer
                .classify("What's on my screen?", AddressingMode::Smart, &empty)
                .reason,
            "question"
        );
        assert_eq!(
            scorer
                .classify("calculate 1622 times 180", AddressingMode::Smart, &empty)
                .reason,
            "numeric_or_math"
        );
        assert_eq!(
            scorer
                .classify("scroll down", AddressingMode::Smart, &empty)
                .reason,
            "instant_command"
        );
        assert_eq!(
            scorer
                .classify("zoom in", AddressingMode::Smart, &empty)
                .reason,
            "instant_command"
        );

        // Malay / European / Hindi short commands
        assert_eq!(
            scorer
                .classify("buka Chrome", AddressingMode::Smart, &chrome_ctx)
                .reason,
            "screen_grounded"
        );
        for short_cmd in [
            "buka kalkulator",
            "abre la calculadora",
            "ouvre la calculatrice",
            "öffne den taschenrechner",
            "कैलकुलेटर खोलो",
            "tolong buka kalkulator untuk saya",
        ] {
            assert_eq!(
                scorer
                    .classify(short_cmd, AddressingMode::Smart, &empty)
                    .reason,
                "complete_utterance",
                "expected complete_utterance for: {short_cmd}"
            );
        }

        // Japanese
        assert!(
            scorer
                .classify("電卓を開いて計算して", AddressingMode::Smart, &empty)
                .addressed
        );
        assert_eq!(
            scorer
                .classify("Chromeを開いて", AddressingMode::Smart, &chrome_ctx)
                .reason,
            "screen_grounded"
        );

        // Chinese
        assert!(
            scorer
                .classify("打开计算器算一下", AddressingMode::Smart, &empty)
                .addressed
        );
        assert_eq!(
            scorer
                .classify("屏幕上是啥？", AddressingMode::Smart, &empty)
                .reason,
            "question"
        );

        // Spanish
        assert!(
            scorer
                .classify(
                    "abre la calculadora por favor",
                    AddressingMode::Smart,
                    &empty
                )
                .addressed
        );
        assert_eq!(
            scorer
                .classify("¿qué hay en mi pantalla?", AddressingMode::Smart, &empty)
                .reason,
            "question"
        );

        // Arabic
        assert!(
            scorer
                .classify("افتح الآلة الحاسبة من فضلك", AddressingMode::Smart, &empty)
                .addressed
        );
        assert_eq!(
            scorer
                .classify("ما هذا؟", AddressingMode::Smart, &empty)
                .reason,
            "question"
        );
    }

    #[test]
    fn structural_scorer_rejects_fragments_and_side_talk_and_accepts_engaged() {
        let scorer = StructuralAddressingScorer;
        let standby = AddressingContext::default();
        let engaged = AddressingContext {
            screen_terms: &[],
            engaged: true,
        };

        let frag = scorer.classify("small", AddressingMode::Smart, &standby);
        assert!(!frag.addressed);
        assert_eq!(frag.reason, "short_ungrounded_fragment");

        for side_talk in [
            "He said we should meet tomorrow",
            "Never mind",
            "You know what I mean",
        ] {
            let narr = scorer.classify(side_talk, AddressingMode::Smart, &standby);
            assert!(!narr.addressed, "expected side_talk reject: {side_talk}");
            assert_eq!(narr.reason, "side_talk_narration");
        }

        for short in ["188", "do it", "faster"] {
            let dec = scorer.classify(short, AddressingMode::Smart, &engaged);
            assert!(dec.addressed, "expected engaged follow-up accept: {short}");
            assert_eq!(dec.reason, "engaged_followup");
        }
        assert!(
            !scorer
                .classify("faster", AddressingMode::Smart, &standby)
                .addressed
        );

        // Non-ASCII word boundaries & 2-char CJK screen terms.
        let buro_terms = vec!["Büro".to_string()];
        assert!(!is_screen_grounded("bürokrati", &buro_terms));
        let wechat_terms = vec!["微信".to_string()];
        assert!(is_screen_grounded("打开微信", &wechat_terms));
    }

    #[test]
    fn side_talk_precedes_numeric_question_and_generic_tokens_and_cjk_wake() {
        let scorer = StructuralAddressingScorer;
        let chrome_terms = vec!["Google Chrome".to_string()];
        let ctx = AddressingContext {
            screen_terms: &chrome_terms,
            engaged: false,
        };

        for side_talk in ["He said meet at 5", "She said are you coming?"] {
            let dec = scorer.classify(side_talk, AddressingMode::Smart, &ctx);
            assert!(!dec.addressed, "expected side_talk reject: {side_talk}");
            assert_eq!(dec.reason, "side_talk_narration");
        }

        assert!(!is_screen_grounded(
            "I saw on google yesterday",
            &chrome_terms
        ));

        let wake = scorer.classify("Hey GlideRun，打开计算器", AddressingMode::Smart, &ctx);
        assert!(wake.addressed);
        assert_eq!(wake.reason, "wake_word");
        assert_eq!(wake.cleaned_text, "打开计算器");
    }
}
