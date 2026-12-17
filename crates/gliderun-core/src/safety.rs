//! Default-safe action gate.
//!
//! Classifies every action before execution into `Safe`, `Confirm`, or `Blocked`.

use crate::action::Action;
use serde::{Deserialize, Serialize};

/// Risk classification assigned by the safety gate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RiskLevel {
    /// Non-destructive action that can execute immediately.
    Safe,
    /// Sensitive or irreversible action requiring explicit user confirmation.
    Confirm,
    /// Disallowed action that will never execute automatically.
    Blocked,
}

/// Output of evaluating an [`Action`] against the safety gate.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SafetyDecision {
    pub risk: RiskLevel,
    pub reason: String,
}

impl SafetyDecision {
    fn safe(reason: impl Into<String>) -> Self {
        Self {
            risk: RiskLevel::Safe,
            reason: reason.into(),
        }
    }

    fn confirm(reason: impl Into<String>) -> Self {
        Self {
            risk: RiskLevel::Confirm,
            reason: reason.into(),
        }
    }

    fn blocked(reason: impl Into<String>) -> Self {
        Self {
            risk: RiskLevel::Blocked,
            reason: reason.into(),
        }
    }
}

/// Evaluates an [`Action`] and optional user prompt context for safety risk.
pub fn evaluate_action(action: &Action, prompt_context: &str) -> SafetyDecision {
    let context_lower = prompt_context.to_ascii_lowercase();

    match action {
        Action::Label { .. } | Action::Capture | Action::AskUser { .. } | Action::Done { .. } => {
            SafetyDecision::safe("read-only observation, callout, or task completion")
        }
        Action::Scroll { .. } => SafetyDecision::safe("non-destructive scroll"),
        Action::OpenTarget { target } => {
            let lower = target.to_ascii_lowercase();
            if lower.contains("rm -rf")
                || lower.contains("mkfs")
                || lower.contains("shutdown")
                || lower.contains("format ")
            {
                return SafetyDecision::blocked("target contains destructive system command");
            }
            if lower.starts_with("http://") || lower.starts_with("https://") {
                return SafetyDecision::safe("opening web URL");
            }
            SafetyDecision::safe("opening local target")
        }
        Action::Hotkey { keys } => {
            let normalized: Vec<String> = keys.iter().map(|k| k.to_ascii_lowercase()).collect();
            let has_mod = normalized
                .iter()
                .any(|k| matches!(k.as_str(), "ctrl" | "super" | "alt"));
            let has_quit = normalized.iter().any(|k| k == "q" || k == "f4");
            let has_delete = normalized.iter().any(|k| k == "delete" || k == "backspace");

            if has_mod && has_quit {
                return SafetyDecision::confirm("hotkey closes an application window");
            }
            if has_mod && has_delete {
                return SafetyDecision::confirm("hotkey deletes content or files");
            }
            SafetyDecision::safe("standard keyboard shortcut")
        }
        Action::TypeText { text, press_enter } => {
            let lower = text.to_ascii_lowercase();
            if lower.contains("rm -rf")
                || lower.contains("sudo ")
                || lower.contains("curl ") && lower.contains("| sh")
                || lower.contains("drop table")
            {
                return SafetyDecision::blocked("text contains dangerous shell or SQL command");
            }
            if *press_enter && contains_sensitive_intent(&context_lower) {
                return SafetyDecision::confirm(
                    "submitting text in a potentially sensitive flow (send/pay/delete/password)",
                );
            }
            SafetyDecision::safe("text input")
        }
        Action::Click { .. } => {
            if contains_sensitive_intent(&context_lower) {
                return SafetyDecision::confirm(
                    "click in a sensitive flow (send/pay/delete/checkout/password)",
                );
            }
            SafetyDecision::safe("standard click")
        }
        Action::Drag { .. } => {
            if contains_sensitive_intent(&context_lower) {
                return SafetyDecision::confirm(
                    "drag in a sensitive flow (send/pay/delete/checkout/password)",
                );
            }
            SafetyDecision::safe("standard drag")
        }
        Action::A11yInvoke { .. } => {
            if contains_sensitive_intent(&context_lower) {
                return SafetyDecision::confirm(
                    "a11y_invoke in a sensitive flow (send/pay/delete/checkout/password)",
                );
            }
            SafetyDecision::safe("semantic accessibility invoke")
        }
        Action::A11ySetValue { text, .. } => {
            let lower = text.to_ascii_lowercase();
            if lower.contains("rm -rf")
                || lower.contains("sudo ")
                || lower.contains("curl ") && lower.contains("| sh")
                || lower.contains("drop table")
            {
                return SafetyDecision::blocked("text contains dangerous shell or SQL command");
            }
            if contains_sensitive_intent(&context_lower) {
                return SafetyDecision::confirm(
                    "setting value in a potentially sensitive flow (send/pay/delete/password)",
                );
            }
            SafetyDecision::safe("semantic accessibility set_value")
        }
    }
}

fn contains_sensitive_intent(lower: &str) -> bool {
    const SENSITIVE_TERMS: &[&str] = &[
        "delete",
        "remove",
        "erase",
        "pay",
        "purchase",
        "checkout",
        "buy",
        "transfer",
        "wire",
        "password",
        "secret",
        "token",
        "send email",
        "send message",
        "publish",
    ];
    SENSITIVE_TERMS.iter().any(|term| lower.contains(term))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_dangerous_shell_typing() {
        let decision = evaluate_action(
            &Action::TypeText {
                text: "rm -rf /tmp/demo".into(),
                press_enter: true,
            },
            "clean up",
        );
        assert_eq!(decision.risk, RiskLevel::Blocked);
    }

    #[test]
    fn requires_confirmation_for_quit_and_payment_clicks() {
        let quit = evaluate_action(
            &Action::Hotkey {
                keys: vec!["super".into(), "q".into()],
            },
            "quit app",
        );
        assert_eq!(quit.risk, RiskLevel::Confirm);

        let pay = evaluate_action(
            &Action::Click {
                x: 500,
                y: 400,
                button: "left".into(),
                double: false,
            },
            "click checkout and pay now",
        );
        assert_eq!(pay.risk, RiskLevel::Confirm);
    }

    #[test]
    fn allows_safe_scroll_and_label() {
        let scroll = evaluate_action(
            &Action::Scroll {
                x: 640,
                y: 360,
                clicks: -5,
            },
            "scroll down",
        );
        assert_eq!(scroll.risk, RiskLevel::Safe);

        let label = evaluate_action(&Action::Label { text: "Hi".into() }, "label Hi");
        assert_eq!(label.risk, RiskLevel::Safe);
    }

    #[test]
    fn evaluates_a11y_invoke_and_set_value_safety() {
        let invoke_safe = evaluate_action(
            &Action::A11yInvoke {
                node_id: "n1".into(),
            },
            "click submit",
        );
        assert_eq!(invoke_safe.risk, RiskLevel::Safe);

        let invoke_pay = evaluate_action(
            &Action::A11yInvoke {
                node_id: "n1".into(),
            },
            "checkout and pay now",
        );
        assert_eq!(invoke_pay.risk, RiskLevel::Confirm);

        let set_blocked = evaluate_action(
            &Action::A11ySetValue {
                node_id: "n2".into(),
                text: "rm -rf /tmp/demo".into(),
            },
            "fill terminal",
        );
        assert_eq!(set_blocked.risk, RiskLevel::Blocked);

        let set_confirm = evaluate_action(
            &Action::A11ySetValue {
                node_id: "n2".into(),
                text: "hunter2".into(),
            },
            "enter password",
        );
        assert_eq!(set_confirm.risk, RiskLevel::Confirm);

        let set_safe = evaluate_action(
            &Action::A11ySetValue {
                node_id: "n2".into(),
                text: "search query".into(),
            },
            "type in search box",
        );
        assert_eq!(set_safe.risk, RiskLevel::Safe);
    }
}
