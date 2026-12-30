//! Canonical desktop actions executed by Gliderun.

use axp_cu::ClickButton;
use serde::{Deserialize, Serialize};

/// Shape rendered by an on-screen guide annotation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AnnotationShape {
    Point,
    Circle,
    Box,
    Highlight,
    Arrow,
    Step,
}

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
    AxpInvoke,
    OpenTarget,
    Label,
    Annotate,
    ClearAnnotations,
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
        #[serde(default, skip_serializing_if = "Option::is_none", alias = "monitor")]
        surface: Option<String>,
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
        #[serde(
            default,
            skip_serializing_if = "Option::is_none",
            alias = "from_monitor"
        )]
        from_surface: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none", alias = "to_monitor")]
        to_surface: Option<String>,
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
    Scroll {
        x: i32,
        y: i32,
        clicks: i32,
        #[serde(default, skip_serializing_if = "Option::is_none", alias = "monitor")]
        surface: Option<String>,
    },
    /// Invoke the default accessibility action on a node by its a11y `node_id` (focus-free).
    A11yInvoke { node_id: String },
    /// Set the text/value of an editable accessibility node by its a11y `node_id` (focus-free).
    A11ySetValue { node_id: String, text: String },
    /// Invoke a capability operation directly on an AXP Native application provider.
    AxpInvoke {
        app_id: String,
        capability: String,
        operation: String,
        #[serde(default)]
        params: serde_json::Value,
    },
    /// Open an application, folder, or URL via the OS launcher.
    OpenTarget { target: String },
    /// Display a non-destructive on-screen callout/label (zero-key safe demo).
    Label { text: String },
    /// Draw a non-destructive visual annotation on the click-through overlay.
    Annotate {
        #[serde(default)]
        id: Option<String>,
        shape: AnnotationShape,
        x: i32,
        y: i32,
        #[serde(default)]
        width: Option<i32>,
        #[serde(default)]
        height: Option<i32>,
        #[serde(default)]
        to_x: Option<i32>,
        #[serde(default)]
        to_y: Option<i32>,
        #[serde(default)]
        label: Option<String>,
        #[serde(default)]
        step_number: Option<u32>,
        #[serde(default)]
        ttl_ms: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none", alias = "monitor")]
        surface: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none", alias = "to_monitor")]
        to_surface: Option<String>,
    },
    /// Clear all visible guide annotations from the overlay.
    ClearAnnotations,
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
    #[must_use]
    pub fn kind(&self) -> ActionKind {
        match self {
            Self::Click { .. } => ActionKind::Click,
            Self::Drag { .. } => ActionKind::Drag,
            Self::TypeText { .. } => ActionKind::TypeText,
            Self::Hotkey { .. } => ActionKind::Hotkey,
            Self::Scroll { .. } => ActionKind::Scroll,
            Self::A11yInvoke { .. } => ActionKind::A11yInvoke,
            Self::A11ySetValue { .. } => ActionKind::A11ySetValue,
            Self::AxpInvoke { .. } => ActionKind::AxpInvoke,
            Self::OpenTarget { .. } => ActionKind::OpenTarget,
            Self::Label { .. } => ActionKind::Label,
            Self::Annotate { .. } => ActionKind::Annotate,
            Self::ClearAnnotations => ActionKind::ClearAnnotations,
            Self::Capture => ActionKind::Capture,
            Self::AskUser { .. } => ActionKind::AskUser,
            Self::Done { .. } => ActionKind::Done,
        }
    }

    /// Parses a button string (`left`, `right`, `middle`) into an `axp_cu::ClickButton`.
    #[must_use]
    pub fn click_button(raw: &str) -> ClickButton {
        match raw.trim().to_ascii_lowercase().as_str() {
            "right" => ClickButton::Right,
            "middle" => ClickButton::Middle,
            _ => ClickButton::Left,
        }
    }

    /// Short human-readable summary of this action.
    #[must_use]
    pub fn describe(&self) -> String {
        match self {
            Self::Click {
                x,
                y,
                button,
                double,
                surface,
            } => {
                let base = if *double {
                    format!("double-click {button} at ({x}, {y})")
                } else {
                    format!("click {button} at ({x}, {y})")
                };
                match surface.as_deref().filter(|s| !s.is_empty()) {
                    Some(s) => format!("{base} @{s}"),
                    None => base,
                }
            }
            Self::Drag {
                from_x,
                from_y,
                to_x,
                to_y,
                button,
                from_surface,
                to_surface,
                ..
            } => {
                let base = format!("drag {button} ({from_x}, {from_y}) -> ({to_x}, {to_y})");
                match (
                    from_surface.as_deref().filter(|s| !s.is_empty()),
                    to_surface.as_deref().filter(|s| !s.is_empty()),
                ) {
                    (Some(f), Some(t)) => format!("{base} @{f}->{t}"),
                    (Some(f), None) => format!("{base} @{f}"),
                    (None, Some(t)) => format!("{base} ->@{t}"),
                    (None, None) => base,
                }
            }
            Self::TypeText { text, press_enter } => {
                if *press_enter {
                    format!("type \"{text}\" + Enter")
                } else {
                    format!("type \"{text}\"")
                }
            }
            Self::Hotkey { keys } => format!("press {}", keys.join("+")),
            Self::Scroll {
                x,
                y,
                clicks,
                surface,
            } => {
                let dir = if *clicks >= 0 { "up" } else { "down" };
                let base = format!("scroll {dir} {} at ({x}, {y})", clicks.unsigned_abs());
                match surface.as_deref().filter(|s| !s.is_empty()) {
                    Some(s) => format!("{base} @{s}"),
                    None => base,
                }
            }
            Self::A11yInvoke { node_id } => format!("a11y_invoke \"{node_id}\""),
            Self::A11ySetValue { node_id, text } => {
                format!("a11y_set_value \"{node_id}\" = \"{text}\"")
            }
            Self::AxpInvoke {
                app_id,
                capability,
                operation,
                ..
            } => format!("axp_invoke {app_id}.{capability}.{operation}"),
            Self::OpenTarget { target } => format!("open \"{target}\""),
            Self::Label { text } => format!("label \"{text}\""),
            Self::Annotate {
                shape,
                x,
                y,
                label,
                step_number,
                surface,
                ..
            } => {
                let mut desc = format!("annotate {shape:?} at ({x}, {y})").to_ascii_lowercase();
                if let Some(step) = step_number {
                    desc.push_str(&format!(" step {step}"));
                }
                if let Some(lbl) = label.as_deref().filter(|s| !s.is_empty()) {
                    desc.push_str(&format!(" \"{lbl}\""));
                }
                if let Some(s) = surface.as_deref().filter(|s| !s.is_empty()) {
                    desc.push_str(&format!(" @{s}"));
                }
                desc
            }
            Self::ClearAnnotations => "clear annotations".to_string(),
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

    #[test]
    fn annotation_actions_serde_and_kind_round_trip() {
        let ann: Action = serde_json::from_str(
            r#"{"kind":"annotate","shape":"arrow","x":10,"y":20,"to_x":100,"to_y":200,"label":"Click here","step_number":1}"#,
        )
        .expect("parse annotate");
        assert_eq!(ann.kind(), ActionKind::Annotate);
        assert!(ann.describe().contains("annotate arrow at (10, 20)"));
        assert!(ann.describe().contains("step 1"));
        assert!(ann.describe().contains("\"Click here\""));

        let round_trip: Action =
            serde_json::from_value(serde_json::to_value(&ann).expect("serialize annotate"))
                .expect("deserialize annotate");
        assert_eq!(round_trip, ann);

        let clear: Action =
            serde_json::from_str(r#"{"kind":"clear_annotations"}"#).expect("parse clear");
        assert_eq!(clear.kind(), ActionKind::ClearAnnotations);
        assert_eq!(clear.describe(), "clear annotations");
    }

    #[test]
    fn axp_invoke_serde_and_kind_round_trip() {
        let with_params: Action = serde_json::from_str(
            r#"{"kind":"axp_invoke","app_id":"notes","capability":"docs","operation":"get_note","params":{"id":"42"}}"#,
        )
        .expect("parse axp_invoke with params");
        assert_eq!(with_params.kind(), ActionKind::AxpInvoke);
        assert_eq!(with_params.describe(), "axp_invoke notes.docs.get_note");

        let serialized = serde_json::to_value(&with_params).expect("serialize axp_invoke");
        let round_trip: Action =
            serde_json::from_value(serialized).expect("deserialize axp_invoke");
        assert_eq!(round_trip, with_params);

        let default_params: Action = serde_json::from_str(
            r#"{"kind":"axp_invoke","app_id":"mail","capability":"inbox","operation":"list_threads"}"#,
        )
        .expect("parse axp_invoke without params");
        assert_eq!(
            default_params,
            Action::AxpInvoke {
                app_id: "mail".into(),
                capability: "inbox".into(),
                operation: "list_threads".into(),
                params: serde_json::Value::Null,
            }
        );
    }
}
