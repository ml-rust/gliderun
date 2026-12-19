//! Deterministic conversational engagement state machine for voice input.
//!
//! Governs all three [`AddressingMode`] variants (`WakeWord`, `Smart`, `Always`)
//! with an orthogonal `speaking: bool` flag so TTS playback never clobbers
//! `Running` or `AwaitingReply` or deadlocks the follow-up timer.

use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::router::{
    AddressingContext, AddressingMode, StructuralAddressingScorer, strip_wake_word,
};
use crate::voice::{
    is_ambient_filler, is_bare_domain_hallucination, is_new_chat_command,
    normalize_for_phrase_match,
};
use crate::voice_pipeline::VoiceListenMode;

/// Internal lifecycle phase of a voice conversation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EngagementPhase {
    Standby,
    Engaged { expires_at: Instant },
    Running,
    AwaitingReply,
}

/// UI-facing engagement state emitted to the floating bar.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EngagementUiState {
    Standby,
    Engaged,
    Running,
    Speaking,
    AwaitingReply,
}

/// Decision produced by [`ConversationEngagement::evaluate_transcript_at`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EngagementDecision {
    Accept {
        text: String,
        wake_word_addressed: bool,
        woke_from_standby: bool,
    },
    WakeOnly,
    Dismiss {
        detail: String,
    },
    Drop {
        stage: &'static str,
        outcome: &'static str,
        detail: String,
    },
}

/// Returns `true` if `raw` is a polite dismiss / sleep phrase.
#[must_use]
pub fn is_dismiss_phrase(raw: &str) -> bool {
    let norm = normalize_for_phrase_match(raw);
    matches!(
        norm.as_str(),
        "thanks"
            | "thanks a lot"
            | "thank you"
            | "thank you very much"
            | "that's all"
            | "thats all"
            | "that is all"
            | "standby"
            | "go to sleep"
            | "sleep"
            | "never mind"
            | "nevermind"
            | "dismiss"
            | "bye"
            | "goodbye"
    )
}

/// Deterministic voice engagement state machine.
#[derive(Debug, Clone)]
pub struct ConversationEngagement {
    phase: EngagementPhase,
    awaiting_return_to_engaged: bool,
    speaking: bool,
    timeout: Duration,
}

impl ConversationEngagement {
    /// Creates a new state machine in [`EngagementPhase::Standby`].
    #[must_use]
    pub fn new(timeout: Duration) -> Self {
        Self {
            phase: EngagementPhase::Standby,
            awaiting_return_to_engaged: false,
            speaking: false,
            timeout,
        }
    }

    /// Returns the current phase.
    #[must_use]
    pub fn phase(&self) -> EngagementPhase {
        self.phase
    }

    /// Returns whether TTS is currently speaking.
    #[must_use]
    pub fn is_speaking(&self) -> bool {
        self.speaking
    }

    /// Returns the configured follow-up window duration.
    #[must_use]
    pub fn timeout(&self) -> Duration {
        self.timeout
    }

    /// Updates the follow-up window duration.
    pub fn set_timeout(&mut self, timeout: Duration) {
        self.timeout = timeout;
    }

    /// Transitions `Engaged` to `Standby` if `now >= expires_at` and TTS is not speaking.
    /// Returns `true` if a transition occurred.
    pub fn poll_expiry_at(&mut self, now: Instant) -> bool {
        if self.speaking {
            return false;
        }
        if let EngagementPhase::Engaged { expires_at } = self.phase
            && now >= expires_at
        {
            self.phase = EngagementPhase::Standby;
            return true;
        }
        false
    }

    /// Returns the UI-facing engagement state at `now`.
    #[must_use]
    pub fn ui_state_at(&self, now: Instant) -> EngagementUiState {
        match self.phase {
            EngagementPhase::Standby => EngagementUiState::Standby,
            EngagementPhase::Running => EngagementUiState::Running,
            EngagementPhase::AwaitingReply => EngagementUiState::AwaitingReply,
            EngagementPhase::Engaged { expires_at } => {
                if self.speaking {
                    EngagementUiState::Speaking
                } else if now < expires_at {
                    EngagementUiState::Engaged
                } else {
                    EngagementUiState::Standby
                }
            }
        }
    }

    /// Returns remaining milliseconds in the `Engaged` window, or `None` when not engaged.
    #[must_use]
    pub fn remaining_ms_at(&self, now: Instant) -> Option<u64> {
        match self.phase {
            EngagementPhase::Engaged { expires_at } => {
                if self.speaking {
                    Some(u64::try_from(self.timeout.as_millis()).unwrap_or(u64::MAX))
                } else if now < expires_at {
                    let rem = expires_at.saturating_duration_since(now).as_millis();
                    Some(u64::try_from(rem).unwrap_or(u64::MAX))
                } else {
                    Some(0)
                }
            }
            _ => None,
        }
    }

    /// Marks that an agent run has started.
    pub fn on_run_started(&mut self) {
        self.phase = EngagementPhase::Running;
        self.awaiting_return_to_engaged = false;
    }

    /// Marks that the agent is awaiting an `ask_user` or `confirm` reply.
    pub fn on_awaiting_reply(&mut self) {
        if self.phase != EngagementPhase::AwaitingReply {
            self.awaiting_return_to_engaged = matches!(
                self.phase,
                EngagementPhase::Running | EngagementPhase::Engaged { .. }
            );
        }
        self.phase = EngagementPhase::AwaitingReply;
    }

    /// Restores the prior phase after the user submits an `ask_user` or `confirm` reply.
    pub fn on_reply_submitted(&mut self) {
        if self.phase == EngagementPhase::AwaitingReply {
            let return_to_engaged = std::mem::take(&mut self.awaiting_return_to_engaged);
            self.phase = if return_to_engaged {
                EngagementPhase::Running
            } else {
                EngagementPhase::Standby
            };
        }
    }

    /// Marks that an agent run has finished, optionally opening the follow-up window.
    pub fn on_run_finished_at(&mut self, now: Instant, engage_followup: bool) {
        let should_engage = match self.phase {
            EngagementPhase::Running => true,
            EngagementPhase::AwaitingReply => self.awaiting_return_to_engaged,
            EngagementPhase::Standby | EngagementPhase::Engaged { .. } => false,
        };
        self.awaiting_return_to_engaged = false;
        self.phase = if engage_followup && should_engage {
            EngagementPhase::Engaged {
                expires_at: now + self.timeout,
            }
        } else {
            EngagementPhase::Standby
        };
    }

    /// Marks TTS playback as active without overwriting `self.phase`.
    pub fn on_tts_started(&mut self) {
        self.speaking = true;
    }

    /// Marks TTS playback as finished; if currently `Engaged`, refreshes the full TTL.
    pub fn on_tts_finished_at(&mut self, now: Instant) {
        self.speaking = false;
        if matches!(self.phase, EngagementPhase::Engaged { .. }) {
            self.phase = EngagementPhase::Engaged {
                expires_at: now + self.timeout,
            };
        }
    }

    /// Resets the state machine to `Standby` and clears `speaking`.
    pub fn reset_to_standby(&mut self) {
        self.phase = EngagementPhase::Standby;
        self.awaiting_return_to_engaged = false;
        self.speaking = false;
    }

    /// Evaluates a voice transcript against the current engagement state and addressing mode.
    pub fn evaluate_transcript_at(
        &mut self,
        now: Instant,
        raw: &str,
        mode: AddressingMode,
        wake_words: &[&str],
        listen_mode: VoiceListenMode,
    ) -> EngagementDecision {
        self.evaluate_transcript_with_context_at(now, raw, mode, wake_words, listen_mode, None, &[])
    }

    /// Evaluates a voice transcript with optional STT language hint.
    pub fn evaluate_transcript_with_lang_at(
        &mut self,
        now: Instant,
        raw: &str,
        mode: AddressingMode,
        wake_words: &[&str],
        listen_mode: VoiceListenMode,
        language: Option<&str>,
    ) -> EngagementDecision {
        self.evaluate_transcript_with_context_at(
            now,
            raw,
            mode,
            wake_words,
            listen_mode,
            language,
            &[],
        )
    }

    /// Evaluates a voice transcript with optional STT language hint and cached screen terms.
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_transcript_with_context_at(
        &mut self,
        now: Instant,
        raw: &str,
        mode: AddressingMode,
        wake_words: &[&str],
        listen_mode: VoiceListenMode,
        _language: Option<&str>,
        screen_terms: &[String],
    ) -> EngagementDecision {
        // 1. Expire stale engagement window (no-op while speaking).
        self.poll_expiry_at(now);

        let trimmed = raw.trim();

        // 2. Non-Full / AwaitingReply / Running bypass (no phase mutation).
        if listen_mode != VoiceListenMode::Full
            || matches!(
                self.phase,
                EngagementPhase::AwaitingReply | EngagementPhase::Running
            )
        {
            return EngagementDecision::Accept {
                text: trimmed.to_string(),
                wake_word_addressed: false,
                woke_from_standby: false,
            };
        }

        // 3. Bare-domain hallucination guard (Full mode only).
        if is_bare_domain_hallucination(trimmed) {
            return EngagementDecision::Drop {
                stage: "stt",
                outcome: "dropped_hallucination",
                detail: trimmed.to_string(),
            };
        }

        let was_standby = matches!(self.phase, EngagementPhase::Standby);

        // 4. Wake-word check.
        if let Some(rest) = strip_wake_word(trimmed, wake_words) {
            if rest.is_empty() {
                self.phase = EngagementPhase::Engaged {
                    expires_at: now + self.timeout,
                };
                return EngagementDecision::WakeOnly;
            }
            if is_dismiss_phrase(rest) && mode != AddressingMode::Always {
                self.phase = EngagementPhase::Standby;
                return EngagementDecision::Dismiss {
                    detail: trimmed.to_string(),
                };
            }
            if is_ambient_filler(rest) {
                return EngagementDecision::Drop {
                    stage: "intent",
                    outcome: "dropped_ambient_filler",
                    detail: trimmed.to_string(),
                };
            }
            self.phase = EngagementPhase::Engaged {
                expires_at: now + self.timeout,
            };
            return EngagementDecision::Accept {
                text: rest.to_string(),
                wake_word_addressed: true,
                woke_from_standby: was_standby,
            };
        }

        // 5. Mode dispatch (no wake word prefix).
        match mode {
            AddressingMode::Always => {
                if is_ambient_filler(trimmed) {
                    EngagementDecision::Drop {
                        stage: "intent",
                        outcome: "dropped_ambient_filler",
                        detail: trimmed.to_string(),
                    }
                } else {
                    EngagementDecision::Accept {
                        text: trimmed.to_string(),
                        wake_word_addressed: false,
                        woke_from_standby: false,
                    }
                }
            }
            AddressingMode::WakeWord | AddressingMode::Smart
                if matches!(self.phase, EngagementPhase::Engaged { .. }) =>
            {
                if is_dismiss_phrase(trimmed) {
                    self.phase = EngagementPhase::Standby;
                    return EngagementDecision::Dismiss {
                        detail: trimmed.to_string(),
                    };
                }
                if is_ambient_filler(trimmed) {
                    return EngagementDecision::Drop {
                        stage: "intent",
                        outcome: "dropped_ambient_filler",
                        detail: trimmed.to_string(),
                    };
                }
                if !self.speaking {
                    self.phase = EngagementPhase::Engaged {
                        expires_at: now + self.timeout,
                    };
                }
                EngagementDecision::Accept {
                    text: trimmed.to_string(),
                    wake_word_addressed: false,
                    woke_from_standby: false,
                }
            }
            AddressingMode::WakeWord => {
                if is_ambient_filler(trimmed) {
                    EngagementDecision::Drop {
                        stage: "intent",
                        outcome: "dropped_ambient_filler",
                        detail: trimmed.to_string(),
                    }
                } else {
                    EngagementDecision::Drop {
                        stage: "intent",
                        outcome: "dropped_wake_word",
                        detail: trimmed.to_string(),
                    }
                }
            }
            AddressingMode::Smart => {
                if is_ambient_filler(trimmed) {
                    return EngagementDecision::Drop {
                        stage: "intent",
                        outcome: "dropped_ambient_filler",
                        detail: trimmed.to_string(),
                    };
                }
                if is_new_chat_command(trimmed) {
                    self.phase = EngagementPhase::Engaged {
                        expires_at: now + self.timeout,
                    };
                    return EngagementDecision::Accept {
                        text: trimmed.to_string(),
                        wake_word_addressed: false,
                        woke_from_standby: true,
                    };
                }
                let ctx = AddressingContext {
                    screen_terms,
                    engaged: matches!(self.phase, EngagementPhase::Engaged { .. }),
                };
                let decision = StructuralAddressingScorer.classify_with_wake_words(
                    trimmed,
                    AddressingMode::Smart,
                    wake_words,
                    &ctx,
                );
                if decision.addressed {
                    self.phase = EngagementPhase::Engaged {
                        expires_at: now + self.timeout,
                    };
                    EngagementDecision::Accept {
                        text: decision.cleaned_text,
                        wake_word_addressed: false,
                        woke_from_standby: true,
                    }
                } else {
                    EngagementDecision::Drop {
                        stage: "intent",
                        outcome: "dropped_side_talk",
                        detail: trimmed.to_string(),
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const WAKE_WORDS: &[&str] = &[
        "hey gliderun",
        "hi gliderun",
        "gliderun",
        "hey glide",
        "hey computer",
        "computer",
    ];

    #[test]
    fn wake_word_lifecycle_and_dismiss() {
        let t0 = Instant::now();
        let mut eng = ConversationEngagement::new(Duration::from_secs(15));
        assert_eq!(eng.ui_state_at(t0), EngagementUiState::Standby);

        // Non-wake dropped in Standby.
        assert_eq!(
            eng.evaluate_transcript_at(
                t0,
                "open calculator",
                AddressingMode::WakeWord,
                WAKE_WORDS,
                VoiceListenMode::Full
            ),
            EngagementDecision::Drop {
                stage: "intent",
                outcome: "dropped_wake_word",
                detail: "open calculator".into(),
            }
        );

        // Standalone wake word with trailing punctuation enters Engaged.
        assert_eq!(
            eng.evaluate_transcript_at(
                t0 + Duration::from_secs(1),
                "Hey GlideRun.",
                AddressingMode::WakeWord,
                WAKE_WORDS,
                VoiceListenMode::Full
            ),
            EngagementDecision::WakeOnly
        );
        assert_eq!(
            eng.ui_state_at(t0 + Duration::from_secs(2)),
            EngagementUiState::Engaged
        );

        // Follow-up without wake word is accepted and refreshes TTL.
        assert_eq!(
            eng.evaluate_transcript_at(
                t0 + Duration::from_secs(5),
                "open calculator",
                AddressingMode::WakeWord,
                WAKE_WORDS,
                VoiceListenMode::Full
            ),
            EngagementDecision::Accept {
                text: "open calculator".into(),
                wake_word_addressed: false,
                woke_from_standby: false,
            }
        );
        assert_eq!(
            eng.evaluate_transcript_at(
                t0 + Duration::from_secs(10),
                "188",
                AddressingMode::WakeWord,
                WAKE_WORDS,
                VoiceListenMode::Full
            ),
            EngagementDecision::Accept {
                text: "188".into(),
                wake_word_addressed: false,
                woke_from_standby: false,
            }
        );

        // Wake word + dismiss phrase returns to Standby without sending to LLM.
        assert_eq!(
            eng.evaluate_transcript_at(
                t0 + Duration::from_secs(12),
                "Hey GlideRun, thank you",
                AddressingMode::WakeWord,
                WAKE_WORDS,
                VoiceListenMode::Full
            ),
            EngagementDecision::Dismiss {
                detail: "Hey GlideRun, thank you".into(),
            }
        );
        assert_eq!(eng.phase(), EngagementPhase::Standby);

        // Now "188" is dropped again.
        assert_eq!(
            eng.evaluate_transcript_at(
                t0 + Duration::from_secs(13),
                "188",
                AddressingMode::WakeWord,
                WAKE_WORDS,
                VoiceListenMode::Full
            ),
            EngagementDecision::Drop {
                stage: "intent",
                outcome: "dropped_wake_word",
                detail: "188".into(),
            }
        );
    }

    #[test]
    fn smart_mode_side_talk_new_conversation_and_expiry() {
        let t0 = Instant::now();
        let mut eng = ConversationEngagement::new(Duration::from_secs(15));

        assert_eq!(
            eng.evaluate_transcript_at(
                t0,
                "small",
                AddressingMode::Smart,
                WAKE_WORDS,
                VoiceListenMode::Full
            ),
            EngagementDecision::Drop {
                stage: "intent",
                outcome: "dropped_side_talk",
                detail: "small".into(),
            }
        );

        assert_eq!(
            eng.evaluate_transcript_at(
                t0 + Duration::from_secs(1),
                "Okay, calculate 1622 times 180",
                AddressingMode::Smart,
                WAKE_WORDS,
                VoiceListenMode::Full
            ),
            EngagementDecision::Accept {
                text: "Okay, calculate 1622 times 180".into(),
                wake_word_addressed: false,
                woke_from_standby: true,
            }
        );

        // Short follow-up accepted while Engaged.
        assert_eq!(
            eng.evaluate_transcript_at(
                t0 + Duration::from_secs(4),
                "188",
                AddressingMode::Smart,
                WAKE_WORDS,
                VoiceListenMode::Full
            ),
            EngagementDecision::Accept {
                text: "188".into(),
                wake_word_addressed: false,
                woke_from_standby: false,
            }
        );

        // After 16 s TTL, expires back to Standby.
        let expired_at = t0 + Duration::from_secs(20);
        assert!(eng.poll_expiry_at(expired_at));
        assert_eq!(eng.phase(), EngagementPhase::Standby);

        // "new conversation" accepted in Smart Standby and engages.
        assert_eq!(
            eng.evaluate_transcript_at(
                expired_at + Duration::from_secs(1),
                "new conversation",
                AddressingMode::Smart,
                WAKE_WORDS,
                VoiceListenMode::Full
            ),
            EngagementDecision::Accept {
                text: "new conversation".into(),
                wake_word_addressed: false,
                woke_from_standby: true,
            }
        );
        assert!(matches!(eng.phase(), EngagementPhase::Engaged { .. }));

        // Expire again, then side-talk is dropped.
        let later = expired_at + Duration::from_secs(17);
        assert!(eng.poll_expiry_at(later));
        assert_eq!(
            eng.evaluate_transcript_at(
                later,
                "small",
                AddressingMode::Smart,
                WAKE_WORDS,
                VoiceListenMode::Full
            ),
            EngagementDecision::Drop {
                stage: "intent",
                outcome: "dropped_side_talk",
                detail: "small".into(),
            }
        );
    }

    #[test]
    fn always_mode_accepts_dismiss_and_drops_noise() {
        let t0 = Instant::now();
        let mut eng = ConversationEngagement::new(Duration::from_secs(15));

        assert_eq!(
            eng.evaluate_transcript_at(
                t0,
                "goodbye",
                AddressingMode::Always,
                WAKE_WORDS,
                VoiceListenMode::Full
            ),
            EngagementDecision::Accept {
                text: "goodbye".into(),
                wake_word_addressed: false,
                woke_from_standby: false,
            }
        );
        assert_eq!(
            eng.evaluate_transcript_at(
                t0,
                "open calculator",
                AddressingMode::Always,
                WAKE_WORDS,
                VoiceListenMode::Full
            ),
            EngagementDecision::Accept {
                text: "open calculator".into(),
                wake_word_addressed: false,
                woke_from_standby: false,
            }
        );
        assert_eq!(
            eng.evaluate_transcript_at(
                t0,
                "Mmm.",
                AddressingMode::Always,
                WAKE_WORDS,
                VoiceListenMode::Full
            ),
            EngagementDecision::Drop {
                stage: "intent",
                outcome: "dropped_ambient_filler",
                detail: "Mmm.".into(),
            }
        );
        assert_eq!(
            eng.evaluate_transcript_at(
                t0,
                "www.fj.gov",
                AddressingMode::Always,
                WAKE_WORDS,
                VoiceListenMode::Full
            ),
            EngagementDecision::Drop {
                stage: "stt",
                outcome: "dropped_hallucination",
                detail: "www.fj.gov".into(),
            }
        );
    }

    #[test]
    fn speaking_is_orthogonal_to_phase_and_pauses_expiry() {
        let t0 = Instant::now();
        let mut eng = ConversationEngagement::new(Duration::from_secs(15));

        // AwaitingReply survives TTS start/finish and accepts "no" and bare domains.
        eng.on_awaiting_reply();
        eng.on_tts_started();
        assert_eq!(eng.ui_state_at(t0), EngagementUiState::AwaitingReply);
        eng.on_tts_finished_at(t0 + Duration::from_secs(5));
        assert_eq!(eng.phase(), EngagementPhase::AwaitingReply);
        assert_eq!(
            eng.evaluate_transcript_at(
                t0 + Duration::from_secs(6),
                "no",
                AddressingMode::WakeWord,
                WAKE_WORDS,
                VoiceListenMode::Full
            ),
            EngagementDecision::Accept {
                text: "no".into(),
                wake_word_addressed: false,
                woke_from_standby: false,
            }
        );
        assert_eq!(
            eng.evaluate_transcript_at(
                t0 + Duration::from_secs(6),
                "www.google.com",
                AddressingMode::WakeWord,
                WAKE_WORDS,
                VoiceListenMode::Full
            ),
            EngagementDecision::Accept {
                text: "www.google.com".into(),
                wake_word_addressed: false,
                woke_from_standby: false,
            }
        );

        // Engaged + TTS pauses expiry across 30 s, then refreshes full 15 s TTL.
        eng.on_run_started();
        eng.on_run_finished_at(t0 + Duration::from_secs(7), true);
        eng.on_tts_started();
        let during_tts = t0 + Duration::from_secs(37);
        assert!(!eng.poll_expiry_at(during_tts));
        assert_eq!(eng.ui_state_at(during_tts), EngagementUiState::Speaking);

        eng.on_tts_finished_at(during_tts);
        assert_eq!(eng.ui_state_at(during_tts), EngagementUiState::Engaged);
        assert!(!eng.poll_expiry_at(during_tts + Duration::from_secs(14)));
        assert!(eng.poll_expiry_at(during_tts + Duration::from_secs(15)));
        assert_eq!(eng.phase(), EngagementPhase::Standby);
    }

    #[test]
    fn smart_multilingual_screen_grounding_and_noise_rejection() {
        let t0 = Instant::now();
        let chrome_terms = vec!["Google Chrome".to_string()];

        // Screen-grounded short Malay command accepted even without language hint.
        let mut eng = ConversationEngagement::new(Duration::from_secs(15));
        assert_eq!(
            eng.evaluate_transcript_with_context_at(
                t0,
                "buka Chrome",
                AddressingMode::Smart,
                WAKE_WORDS,
                VoiceListenMode::Full,
                None,
                &chrome_terms,
            ),
            EngagementDecision::Accept {
                text: "buka Chrome".to_string(),
                wake_word_addressed: false,
                woke_from_standby: true,
            }
        );

        // Multilingual complete/question/numeric commands accepted in Standby with no screen terms.
        for cmd in [
            "tolong kira 10 tambah 5",
            "tolong buka kalkulator untuk saya",
            "電卓を開いて計算して",
            "打开计算器算一下",
            "屏幕上是啥？",
            "abre la calculadora por favor",
            "¿qué hay en mi pantalla?",
            "افتح الآلة الحاسبة من فضلك",
            "ما هذا؟",
        ] {
            let mut eng = ConversationEngagement::new(Duration::from_secs(15));
            assert_eq!(
                eng.evaluate_transcript_with_context_at(
                    t0,
                    cmd,
                    AddressingMode::Smart,
                    WAKE_WORDS,
                    VoiceListenMode::Full,
                    None,
                    &[],
                ),
                EngagementDecision::Accept {
                    text: cmd.to_string(),
                    wake_word_addressed: false,
                    woke_from_standby: true,
                },
                "expected Smart Standby to accept: {cmd}"
            );
        }

        // Noise / side-talk / hallucination / filler rejections in Standby.
        let mut eng = ConversationEngagement::new(Duration::from_secs(15));
        assert_eq!(
            eng.evaluate_transcript_with_context_at(
                t0,
                "He said we should meet tomorrow",
                AddressingMode::Smart,
                WAKE_WORDS,
                VoiceListenMode::Full,
                None,
                &[],
            ),
            EngagementDecision::Drop {
                stage: "intent",
                outcome: "dropped_side_talk",
                detail: "He said we should meet tomorrow".into(),
            }
        );
        assert_eq!(
            eng.evaluate_transcript_with_context_at(
                t0,
                "www.fj.gov",
                AddressingMode::Smart,
                WAKE_WORDS,
                VoiceListenMode::Full,
                None,
                &[],
            ),
            EngagementDecision::Drop {
                stage: "stt",
                outcome: "dropped_hallucination",
                detail: "www.fj.gov".into(),
            }
        );
        assert_eq!(
            eng.evaluate_transcript_with_context_at(
                t0,
                "Mmm.",
                AddressingMode::Smart,
                WAKE_WORDS,
                VoiceListenMode::Full,
                None,
                &[],
            ),
            EngagementDecision::Drop {
                stage: "intent",
                outcome: "dropped_ambient_filler",
                detail: "Mmm.".into(),
            }
        );
        assert_eq!(
            eng.evaluate_transcript_with_context_at(
                t0,
                "Thank you.",
                AddressingMode::Smart,
                WAKE_WORDS,
                VoiceListenMode::Full,
                None,
                &[],
            ),
            EngagementDecision::Drop {
                stage: "intent",
                outcome: "dropped_ambient_filler",
                detail: "Thank you.".into(),
            }
        );

        // Short follow-ups accepted while Engaged.
        let mut eng = ConversationEngagement::new(Duration::from_secs(15));
        assert_eq!(
            eng.evaluate_transcript_at(
                t0,
                "Hey GlideRun.",
                AddressingMode::Smart,
                WAKE_WORDS,
                VoiceListenMode::Full,
            ),
            EngagementDecision::WakeOnly
        );
        for short in ["188", "do it", "faster"] {
            assert_eq!(
                eng.evaluate_transcript_with_context_at(
                    t0 + Duration::from_secs(2),
                    short,
                    AddressingMode::Smart,
                    WAKE_WORDS,
                    VoiceListenMode::Full,
                    None,
                    &[],
                ),
                EngagementDecision::Accept {
                    text: short.to_string(),
                    wake_word_addressed: false,
                    woke_from_standby: false,
                }
            );
        }
    }

    #[test]
    fn awaiting_reply_returns_to_origin_and_never_sticks() {
        let t0 = Instant::now();

        // Typed run from Standby -> AwaitingReply -> reply submitted -> Standby -> RunFinished stays Standby.
        let mut eng = ConversationEngagement::new(Duration::from_secs(15));
        eng.on_awaiting_reply();
        assert_eq!(eng.phase(), EngagementPhase::AwaitingReply);
        eng.on_reply_submitted();
        assert_eq!(eng.phase(), EngagementPhase::Standby);
        eng.on_run_finished_at(t0, true);
        assert_eq!(eng.phase(), EngagementPhase::Standby);

        // Typed run from Standby -> AwaitingReply -> RunFinished (without reply) -> Standby (not stuck).
        let mut eng = ConversationEngagement::new(Duration::from_secs(15));
        eng.on_awaiting_reply();
        assert_eq!(eng.phase(), EngagementPhase::AwaitingReply);
        eng.on_run_finished_at(t0, true);
        assert_eq!(eng.phase(), EngagementPhase::Standby);

        // Voice run (Running) -> AwaitingReply -> reply submitted -> Running -> RunFinished -> Engaged.
        let mut eng = ConversationEngagement::new(Duration::from_secs(15));
        eng.on_run_started();
        eng.on_awaiting_reply();
        assert_eq!(eng.phase(), EngagementPhase::AwaitingReply);
        // Repeated on_awaiting_reply preserves return_to_engaged = true.
        eng.on_awaiting_reply();
        eng.on_reply_submitted();
        assert_eq!(eng.phase(), EngagementPhase::Running);
        eng.on_run_finished_at(t0, true);
        assert_eq!(
            eng.phase(),
            EngagementPhase::Engaged {
                expires_at: t0 + Duration::from_secs(15)
            }
        );
    }
}
