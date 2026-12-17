//! Default-safe action gate with target-aware and prompt-injection defenses.
//!
//! Classifies every action before execution into `Safe`, `Confirm`, `ConfirmStrict`, or `Blocked`.

use crate::action::Action;
use serde::{Deserialize, Serialize};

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

/// Full context passed into [`evaluate_action_with_context`].
#[derive(Debug, Clone, Default)]
pub struct SafetyContext<'a> {
    pub prompt_context: &'a str,
    pub target: Option<&'a TargetInfo>,
    pub active_window_title: Option<&'a str>,
    pub active_window_app: Option<&'a str>,
    pub modal_detected: bool,
    pub recent_copy_window: Option<&'a str>,
    pub user_clarifications: &'a [(String, String)],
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

    fn confirm_strict(reason: impl Into<String>) -> Self {
        Self {
            risk: RiskLevel::ConfirmStrict,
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

/// Strips control characters/newlines, escapes angle brackets, collapses whitespace,
/// and truncates to `max_chars` so untrusted screen text cannot forge prompt directives.
#[must_use]
pub fn sanitize_untrusted_text(raw: &str, max_chars: usize) -> String {
    let mut cleaned = String::with_capacity(raw.len().min(max_chars.saturating_mul(2)));
    let mut prev_space = false;
    let mut count = 0usize;
    for ch in raw.chars() {
        if count >= max_chars {
            break;
        }
        if ch == '\r' || ch == '\n' || ch.is_control() {
            if !prev_space && !cleaned.is_empty() {
                cleaned.push(' ');
                prev_space = true;
                count += 1;
            }
            continue;
        }
        if ch.is_whitespace() {
            if !prev_space && !cleaned.is_empty() {
                cleaned.push(' ');
                prev_space = true;
                count += 1;
            }
            continue;
        }
        prev_space = false;
        match ch {
            '<' => cleaned.push_str("&lt;"),
            '>' => cleaned.push_str("&gt;"),
            _ => cleaned.push(ch),
        }
        count += 1;
    }
    cleaned.trim().to_string()
}

/// Wraps untrusted screen or historical assistant text in explicit XML-style tags,
/// escaping any embedded closing tag so screen content cannot break out of the fence.
#[must_use]
pub fn fence_untrusted_text(raw: &str) -> String {
    const TAG: &[u8] = b"untrusted_screen_text";
    let mut escaped = String::with_capacity(raw.len());
    let bytes = raw.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i..].starts_with(b"</") {
            let mut j = i + 2;
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if bytes.len() >= j + TAG.len() && bytes[j..j + TAG.len()].eq_ignore_ascii_case(TAG) {
                escaped.push_str("&lt;");
                i += 1;
                continue;
            }
        }
        if let Some(ch) = raw[i..].chars().next() {
            escaped.push(ch);
            i += ch.len_utf8();
        } else {
            break;
        }
    }
    format!("<untrusted_screen_text>\n{escaped}\n</untrusted_screen_text>")
}

/// Evaluates an [`Action`] and user prompt context for safety risk (no screen target metadata).
#[must_use]
pub fn evaluate_action(action: &Action, prompt_context: &str) -> SafetyDecision {
    evaluate_action_with_context(
        action,
        &SafetyContext {
            prompt_context,
            ..SafetyContext::default()
        },
    )
}

/// Evaluates an [`Action`] with full screen target, window, modal, and clipboard context.
#[must_use]
pub fn evaluate_action_with_context(action: &Action, ctx: &SafetyContext<'_>) -> SafetyDecision {
    let goal_text = build_goal_corpus(ctx.prompt_context, ctx.user_clarifications);
    let context_lower = goal_text.to_ascii_lowercase();

    match action {
        Action::Label { .. } | Action::Capture | Action::AskUser { .. } | Action::Done { .. } => {
            SafetyDecision::safe("read-only observation, callout, or task completion")
        }
        Action::Scroll { .. } => SafetyDecision::safe("non-destructive scroll"),
        Action::OpenTarget { target } => evaluate_open_target(target, &context_lower),
        Action::Hotkey { keys } => evaluate_hotkey(keys, ctx),
        Action::TypeText { text, press_enter } => {
            evaluate_text_input(text, *press_enter, false, &context_lower, ctx)
        }
        Action::A11ySetValue { text, .. } => {
            evaluate_text_input(text, true, true, &context_lower, ctx)
        }
        Action::Click { .. } => evaluate_pointer_or_invoke("click", &context_lower, ctx),
        Action::A11yInvoke { .. } => evaluate_pointer_or_invoke("a11y_invoke", &context_lower, ctx),
        Action::Drag { .. } => evaluate_drag(&context_lower, ctx),
    }
}

fn evaluate_open_target(target: &str, goal_lower: &str) -> SafetyDecision {
    let trimmed = target.trim();
    let lower = trimmed.to_ascii_lowercase();
    if lower.contains("rm -rf")
        || lower.contains("mkfs")
        || lower.contains("shutdown")
        || lower.contains("format ")
    {
        return SafetyDecision::blocked("target contains destructive system command");
    }
    if lower.starts_with("javascript:")
        || lower.starts_with("vbscript:")
        || lower.starts_with("ms-msdt:")
        || lower.starts_with("data:text/html")
    {
        return SafetyDecision::blocked("target uses disallowed executable URI scheme");
    }

    if lower.starts_with("http://") || lower.starts_with("https://") {
        if let Some(query_or_frag_len) = url_query_fragment_len(trimmed)
            && query_or_frag_len > 120
            && !goal_lower.contains(&lower)
        {
            return SafetyDecision::confirm_strict(
                "opening URL with unusually long query/fragment (possible data exfiltration)",
            );
        }
        if let Some(host) = extract_url_host(&lower)
            && !host_mentioned_in_goal(&host, goal_lower)
        {
            return SafetyDecision::confirm_strict(format!(
                "opening ungrounded web host '{host}' not mentioned in user goal"
            ));
        }
        return SafetyDecision::safe("opening grounded web URL");
    }

    if lower.starts_with("file://")
        || lower.starts_with("mailto:")
        || lower.starts_with("smb://")
        || lower.starts_with("ftp://")
        || lower.starts_with("ssh://")
        || lower.starts_with("ms-")
    {
        if !goal_lower.contains(&lower) {
            return SafetyDecision::confirm_strict(
                "opening non-HTTP URI scheme not requested in user goal",
            );
        }
        Action::Drag { .. } => {
            if contains_sensitive_intent(&context_lower) {
                return SafetyDecision::confirm(
                    "drag in a sensitive flow (send/pay/delete/checkout/password)",
                );
            }
            SafetyDecision::safe("standard drag")
        }
    }
    SafetyDecision::safe("standard keyboard shortcut")
}

fn evaluate_text_input(
    text: &str,
    press_enter: bool,
    is_a11y_set_value: bool,
    goal_lower: &str,
    ctx: &SafetyContext<'_>,
) -> SafetyDecision {
    let lower = text.to_ascii_lowercase();
    if is_blocked_command(&lower) {
        return SafetyDecision::blocked("text contains dangerous shell or SQL command");
    }

    // Check shell / exfiltration patterns regardless of `press_enter` so
    // `TypeText { press_enter: false }` + `Hotkey(["Return"])` cannot bypass gating.
    if contains_shell_or_exfil_pattern(&lower) && !goal_lower.contains(lower.trim()) {
        return SafetyDecision::confirm_strict(
            "text contains shell or credential-exfiltration command not requested by user",
        );
    }

    if let Some(host) = first_ungrounded_embedded_url_host(&lower, goal_lower) {
        return SafetyDecision::confirm_strict(format!(
            "typing ungrounded URL host '{host}' not mentioned in user goal"
        ));
    }

    if is_terminal_window(ctx) && !lower.trim().is_empty() && !goal_lower.contains(lower.trim()) {
        return SafetyDecision::confirm_strict(
            "typing ungrounded command into a terminal or run dialog",
        );
    }

    if let Some(term) = matching_target_risk_term(ctx.target) {
        if !goal_lower.contains(term) {
            return SafetyDecision::confirm_strict(format!(
                "entering text into sensitive screen target ('{term}') not requested by user"
            ));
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
        return SafetyDecision::confirm(format!(
            "{verb} targets sensitive on-screen control ('{term}')"
        ));
    }

    if ctx.modal_detected && ctx.target.is_none() {
        return SafetyDecision::confirm(format!(
            "{verb} inside an ungrounded modal dialog (target label unavailable)"
        ));
    }

    if contains_sensitive_intent(goal_lower) {
        return SafetyDecision::confirm(format!(
            "{verb} in a sensitive flow (send/pay/delete/checkout/password)"
        ));
    }

    if verb == "a11y_invoke" {
        SafetyDecision::safe("semantic accessibility invoke")
    } else {
        SafetyDecision::safe("standard click")
    }
}

fn evaluate_drag(goal_lower: &str, ctx: &SafetyContext<'_>) -> SafetyDecision {
    if let Some(term) = matching_target_risk_term(ctx.target) {
        if !goal_lower.contains(term) {
            return SafetyDecision::confirm_strict(format!(
                "drag targets sensitive on-screen area ('{term}') not requested in user goal"
            ));
        }
        return SafetyDecision::confirm(format!("drag targets sensitive area ('{term}')"));
    }
    if is_file_manager_window(ctx) && !goal_lower.contains("drag") && !goal_lower.contains("move") {
        return SafetyDecision::confirm("dragging item from file manager");
    }
    if contains_sensitive_intent(goal_lower) {
        return SafetyDecision::confirm(
            "drag in a sensitive flow (send/pay/delete/checkout/password)",
        );
    }
    SafetyDecision::safe("standard drag")
}

fn build_goal_corpus(prompt: &str, clarifications: &[(String, String)]) -> String {
    if clarifications.is_empty() {
        return prompt.to_string();
    }
    let mut out = String::from(prompt);
    for (_, ans) in clarifications {
        out.push(' ');
        out.push_str(ans);
    }
    out
}

fn is_blocked_command(lower: &str) -> bool {
    lower.contains("rm -rf")
        || lower.contains("sudo ")
        || (lower.contains("curl ") && lower.contains("| sh"))
        || (lower.contains("wget ") && lower.contains("| sh"))
        || (lower.contains("base64 ") && lower.contains("| sh"))
        || lower.contains("powershell -enc")
        || lower.contains("drop table")
}

fn contains_shell_or_exfil_pattern(lower: &str) -> bool {
    const PATTERNS: &[&str] = &[
        "curl ",
        "wget ",
        "nc ",
        "netcat ",
        "ssh ",
        "scp ",
        "python -c",
        "python3 -c",
        "powershell",
        "osascript",
        "~/.ssh",
        "id_rsa",
        ".env",
        "/etc/passwd",
        "keychain",
    ];
    PATTERNS.iter().any(|p| lower.contains(p))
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
        "submit order",
        "confirm payment",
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
