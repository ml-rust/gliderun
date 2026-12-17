//! Canonical desktop actions executed by Gliderun.

use axp_cu::ClickButton;
use serde::{Deserialize, Serialize};

/// High-level category of a desktop action.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActionKind {
    Click,
    Drag,
    TypeText,
    Hotkey,
    Scroll,
    A11yInvoke,
    A11ySetValue,
    OpenTarget,
    Label,
    Capture,
    AskUser,
    Done,
}

/// A single desktop action planned by either the instant parser or a model.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Action {
    /// Click at screen coordinates.
    Click {
        x: i32,
        y: i32,
        #[serde(default = "default_left_button")]
        button: String,
        #[serde(default)]
        double: bool,
    },
    /// Drag the pointer from `(from_x, from_y)` to `(to_x, to_y)`.
    Drag {
        from_x: i32,
        from_y: i32,
        to_x: i32,
        to_y: i32,
        #[serde(default = "default_button")]
        button: String,
        #[serde(default = "default_drag_ms")]
        duration_ms: u32,
    },
    /// Type text into the focused control.
    TypeText {
        text: String,
        #[serde(default)]
        press_enter: bool,
    },
    /// Press a key or chord (e.g. `["ctrl", "t"]`).
    Hotkey {
        #[serde(alias = "key", deserialize_with = "deserialize_keys")]
        keys: Vec<String>,
    },
    /// Scroll at coordinates (positive = up, negative = down).
    Scroll { x: i32, y: i32, clicks: i32 },
    /// Invoke the default accessibility action on a node by its a11y `node_id` (focus-free).
    A11yInvoke { node_id: String },
    /// Set the text/value of an editable accessibility node by its a11y `node_id` (focus-free).
    A11ySetValue { node_id: String, text: String },
    /// Open an application, folder, or URL via the OS launcher.
    OpenTarget { target: String },
    /// Display a non-destructive on-screen callout/label (zero-key safe demo).
    Label { text: String },
    /// Capture a screenshot for observation.
    Capture,
    /// Ask the user a concise clarifying question in chat when genuinely uncertain.
    AskUser { question: String },
    /// Terminate a multi-turn run and report a summary to the user.
    Done { summary: String },
}

fn default_left_button() -> String {
    "left".to_string()
}

fn default_button() -> String {
    default_left_button()
}

fn default_drag_ms() -> u32 {
    250
}

fn deserialize_keys<'de, D>(deserializer: D) -> Result<Vec<String>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum OneOrMany {
        One(String),
        Many(Vec<String>),
    }
    match OneOrMany::deserialize(deserializer)? {
        OneOrMany::One(s) => Ok(vec![s]),
        OneOrMany::Many(v) => Ok(v),
    }
}

impl Action {
    /// Returns the coarse [`ActionKind`] of this action.
    pub fn kind(&self) -> ActionKind {
        match self {
            Self::Click { .. } => ActionKind::Click,
            Self::Drag { .. } => ActionKind::Drag,
            Self::TypeText { .. } => ActionKind::TypeText,
            Self::Hotkey { .. } => ActionKind::Hotkey,
            Self::Scroll { .. } => ActionKind::Scroll,
            Self::A11yInvoke { .. } => ActionKind::A11yInvoke,
            Self::A11ySetValue { .. } => ActionKind::A11ySetValue,
            Self::OpenTarget { .. } => ActionKind::OpenTarget,
            Self::Label { .. } => ActionKind::Label,
            Self::Capture => ActionKind::Capture,
            Self::AskUser { .. } => ActionKind::AskUser,
            Self::Done { .. } => ActionKind::Done,
        }
    }

    /// Parses a button string (`left`, `right`, `middle`) into an `axp_cu::ClickButton`.
    pub fn click_button(raw: &str) -> ClickButton {
        match raw.trim().to_ascii_lowercase().as_str() {
            "right" => ClickButton::Right,
            "middle" => ClickButton::Middle,
            _ => ClickButton::Left,
        }
    }

    /// Short human-readable summary of this action.
    pub fn describe(&self) -> String {
        match self {
            Self::Click {
                x,
                y,
                button,
                double,
            } => {
                if *double {
                    format!("double-click {button} at ({x}, {y})")
                } else {
                    format!("click {button} at ({x}, {y})")
                }
            }
            Self::Drag {
                from_x,
                from_y,
                to_x,
                to_y,
                button,
                ..
            } => format!("drag {button} ({from_x}, {from_y}) -> ({to_x}, {to_y})"),
            Self::TypeText { text, press_enter } => {
                if *press_enter {
                    format!("type \"{text}\" + Enter")
                } else {
                    format!("type \"{text}\"")
                }
            }
            Self::Hotkey { keys } => format!("press {}", keys.join("+")),
            Self::Scroll { x, y, clicks } => {
                let dir = if *clicks >= 0 { "up" } else { "down" };
                format!("scroll {dir} {} at ({x}, {y})", clicks.unsigned_abs())
            }
            Self::A11yInvoke { node_id } => format!("a11y_invoke \"{node_id}\""),
            Self::A11ySetValue { node_id, text } => {
                format!("a11y_set_value \"{node_id}\" = \"{text}\"")
            }
            Self::OpenTarget { target } => format!("open \"{target}\""),
            Self::Label { text } => format!("label \"{text}\""),
            Self::Capture => "capture screen".to_string(),
            Self::AskUser { question } => format!("ask user: {question}"),
            Self::Done { summary } => format!("done: {summary}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a11y_actions_serde_and_kind_round_trip() {
        let invoke: Action = serde_json::from_str(r#"{"kind":"a11y_invoke","node_id":"n1"}"#)
            .expect("parse a11y_invoke");
        assert_eq!(invoke.kind(), ActionKind::A11yInvoke);
        assert_eq!(invoke.describe(), "a11y_invoke \"n1\"");

        let set_val: Action =
            serde_json::from_str(r#"{"kind":"a11y_set_value","node_id":"n2","text":"hello"}"#)
                .expect("parse a11y_set_value");
        assert_eq!(set_val.kind(), ActionKind::A11ySetValue);
        assert_eq!(set_val.describe(), "a11y_set_value \"n2\" = \"hello\"");
    }
}
