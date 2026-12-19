//! Zero-API-key instant local command parser.
//!
//! Recognizes common desktop commands directly on-device so they execute in
//! sub-millisecond latency without calling an LLM or requiring an API key.

use crate::action::Action;

/// Default center coordinate used when a local scroll command omits coordinates.
const DEFAULT_SCROLL_X: i32 = 640;
const DEFAULT_SCROLL_Y: i32 = 360;
const DEFAULT_SCROLL_CLICKS: i32 = 5;

/// Attempts to parse a natural-language or short command into a local [`Action`].
///
/// Returns `None` if the prompt needs a model planner.
pub fn parse_instant(input: &str) -> Option<Action> {
    parse_instant_for_os(input, std::env::consts::OS)
}

/// Platform-parameterized variant of [`parse_instant`] for deterministic tests.
pub fn parse_instant_for_os(input: &str, host_os: &str) -> Option<Action> {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return None;
    }

    let lower = trimmed.to_ascii_lowercase();
    let primary_mod = if host_os == "macos" { "super" } else { "ctrl" };

    // Exact shortcut phrases.
    match lower.as_str() {
        "scroll down" | "page down" => {
            return Some(Action::Scroll {
                x: DEFAULT_SCROLL_X,
                y: DEFAULT_SCROLL_Y,
                clicks: -DEFAULT_SCROLL_CLICKS,
                surface: None,
            });
        }
        "scroll up" | "page up" => {
            return Some(Action::Scroll {
                x: DEFAULT_SCROLL_X,
                y: DEFAULT_SCROLL_Y,
                clicks: DEFAULT_SCROLL_CLICKS,
                surface: None,
            });
        }
        "next tab" => {
            return Some(Action::Hotkey {
                keys: vec!["ctrl".into(), "tab".into()],
            });
        }
        "previous tab" | "prev tab" => {
            return Some(Action::Hotkey {
                keys: vec!["ctrl".into(), "shift".into(), "tab".into()],
            });
        }
        "new tab" => {
            return Some(Action::Hotkey {
                keys: vec![primary_mod.into(), "t".into()],
            });
        }
        "close tab" => {
            return Some(Action::Hotkey {
                keys: vec![primary_mod.into(), "w".into()],
            });
        }
        "zoom in" => {
            return Some(Action::Hotkey {
                keys: vec![primary_mod.into(), "equal".into()],
            });
        }
        "zoom out" => {
            return Some(Action::Hotkey {
                keys: vec![primary_mod.into(), "minus".into()],
            });
        }
        "copy" => {
            return Some(Action::Hotkey {
                keys: vec![primary_mod.into(), "c".into()],
            });
        }
        "paste" => {
            return Some(Action::Hotkey {
                keys: vec![primary_mod.into(), "v".into()],
            });
        }
        "undo" => {
            return Some(Action::Hotkey {
                keys: vec![primary_mod.into(), "z".into()],
            });
        }
        "select all" => {
            return Some(Action::Hotkey {
                keys: vec![primary_mod.into(), "a".into()],
            });
        }
        "refresh" | "reload" | "reload page" => {
            return Some(Action::Hotkey {
                keys: vec![primary_mod.into(), "r".into()],
            });
        }
        "go back" | "back" => {
            let keys = if host_os == "macos" {
                vec!["super".into(), "bracketleft".into()]
            } else {
                vec!["alt".into(), "Left".into()]
            };
            return Some(Action::Hotkey { keys });
        }
        "go forward" | "forward" => {
            let keys = if host_os == "macos" {
                vec!["super".into(), "bracketright".into()]
            } else {
                vec!["alt".into(), "Right".into()]
            };
            return Some(Action::Hotkey { keys });
        }
        "right" | "move right" | "go right" => {
            return Some(Action::Hotkey {
                keys: vec!["Right".into()],
            });
        }
        "left" | "move left" | "go left" => {
            return Some(Action::Hotkey {
                keys: vec!["Left".into()],
            });
        }
        "up" | "move up" | "go up" => {
            return Some(Action::Hotkey {
                keys: vec!["Up".into()],
            });
        }
        "down" | "move down" | "go down" => {
            return Some(Action::Hotkey {
                keys: vec!["Down".into()],
            });
        }
        "enter" | "press enter" => {
            return Some(Action::Hotkey {
                keys: vec!["Return".into()],
            });
        }
        "escape" | "esc" => {
            return Some(Action::Hotkey {
                keys: vec!["Escape".into()],
            });
        }
        "screenshot" | "capture" | "capture screen" => {
            return Some(Action::Capture);
        }
        _ => {}
    }

    // Prefix commands.
    if let Some(rest) = strip_prefix_ci(trimmed, "label ") {
        let text = rest.trim();
        if !text.is_empty() {
            return Some(Action::Label {
                text: text.to_string(),
            });
        }
    }

    if let Some(rest) = strip_prefix_ci(trimmed, "open ") {
        let target = rest.trim().trim_end_matches(['.', '!', '?']);
        let is_direct_target = !target.is_empty() && !target.contains(char::is_whitespace);
        if is_direct_target {
            return Some(Action::OpenTarget {
                target: target.to_string(),
            });
        }
    }

    if let Some(rest) = strip_prefix_ci(trimmed, "type ")
        && !rest.is_empty()
    {
        let is_quoted = rest.len() >= 2
            && ['"', '\''].iter().any(|&q| {
                rest.starts_with(q) && rest.ends_with(q) && !rest[1..rest.len() - 1].contains(q)
            });
        if is_quoted {
            return Some(Action::TypeText {
                text: rest[1..rest.len() - 1].to_string(),
                press_enter: false,
            });
        }
        let rest_lower = &lower[5..];
        let is_nl_prefix = [
            "the ", "a ", "an ", "some ", "all ", "first ", "next ", "two ", "three ", "four ",
            "five ", "my ", "your ", "into ", "in ", "on ",
        ]
        .iter()
        .any(|p| rest_lower.starts_with(p));
        let has_nl_noun = [" words", " lines", " paragraph", " sentence"]
            .iter()
            .any(|s| rest_lower.contains(s));
        let has_nl_clause = [
            " into ",
            " in the ",
            " in ",
            " on the ",
            " inside ",
            " to the ",
            " then ",
            " do not ",
            " don't ",
            " without ",
        ]
        .iter()
        .any(|s| rest_lower.contains(s));
        if is_nl_prefix || has_nl_noun || has_nl_clause {
            return None;
        }
        return Some(Action::TypeText {
            text: rest.to_string(),
            press_enter: false,
        });
    }

    if let Some(rest) = strip_prefix_ci(trimmed, "press ") {
        let chord = rest.trim().trim_end_matches(['.', '!', '?']);
        if !chord.is_empty() && !chord.contains(char::is_whitespace) {
            let keys: Vec<String> = chord
                .split('+')
                .map(|part| normalize_key(part, primary_mod))
                .filter(|part| !part.is_empty())
                .collect();
            if !keys.is_empty() {
                return Some(Action::Hotkey { keys });
            }
        }
    }

    if let Some(rest) = strip_prefix_ci(trimmed, "click ") {
        let coords: Vec<&str> = rest
            .split(|c: char| c.is_whitespace() || c == ',')
            .filter(|s| !s.is_empty())
            .collect();
        if coords.len() == 2
            && let (Ok(x), Ok(y)) = (coords[0].parse::<i32>(), coords[1].parse::<i32>())
        {
            return Some(Action::Click {
                x,
                y,
                button: "left".to_string(),
                double: false,
                surface: None,
            });
        }
    }

    None
}

fn strip_prefix_ci<'a>(text: &'a str, prefix: &str) -> Option<&'a str> {
    if text.len() < prefix.len() || !text.is_char_boundary(prefix.len()) {
        return None;
    }
    let (head, tail) = text.split_at(prefix.len());
    if head.eq_ignore_ascii_case(prefix) {
        Some(tail)
    } else {
        None
    }
}

fn normalize_key(raw: &str, primary_mod: &str) -> String {
    match raw.trim().to_ascii_lowercase().as_str() {
        "cmd" | "command" | "meta" | "win" => "super".to_string(),
        "mod" | "primary" => primary_mod.to_string(),
        "control" => "ctrl".to_string(),
        "option" => "alt".to_string(),
        "esc" => "escape".to_string(),
        "enter" => "return".to_string(),
        other => other.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_scroll_and_tabs() {
        assert_eq!(
            parse_instant_for_os("scroll down", "linux"),
            Some(Action::Scroll {
                x: 640,
                y: 360,
                clicks: -5,
                surface: None,
            })
        );
        assert_eq!(
            parse_instant_for_os("new tab", "macos"),
            Some(Action::Hotkey {
                keys: vec!["super".into(), "t".into()]
            })
        );
        assert_eq!(
            parse_instant_for_os("new tab", "linux"),
            Some(Action::Hotkey {
                keys: vec!["ctrl".into(), "t".into()]
            })
        );
    }

    #[test]
    fn parses_prefix_commands() {
        assert_eq!(
            parse_instant("label Hello world"),
            Some(Action::Label {
                text: "Hello world".into()
            })
        );
        assert_eq!(
            parse_instant("open https://example.com"),
            Some(Action::OpenTarget {
                target: "https://example.com".into()
            })
        );
        assert_eq!(
            parse_instant("type hello world"),
            Some(Action::TypeText {
                text: "hello world".into(),
                press_enter: false
            })
        );
        assert_eq!(
            parse_instant_for_os("press cmd+shift+p", "macos"),
            Some(Action::Hotkey {
                keys: vec!["super".into(), "shift".into(), "p".into()]
            })
        );
        assert_eq!(
            parse_instant("click 120, 340"),
            Some(Action::Click {
                x: 120,
                y: 340,
                button: "left".into(),
                double: false,
                surface: None,
            })
        );
    }

    #[test]
    fn returns_none_for_open_ended_requests() {
        assert_eq!(
            parse_instant("find the cheapest flight to Tokyo in Chrome"),
            None
        );
        assert_eq!(parse_instant("Open the browser and go to 2048."), None);
        assert_eq!(
            parse_instant("Open https://play2048.co in the browser and dismiss any popups."),
            None
        );
    }

    #[test]
    fn parses_fast_local_navigation_and_arrows() {
        assert_eq!(
            parse_instant("move right"),
            Some(Action::Hotkey {
                keys: vec!["Right".into()]
            })
        );
        assert_eq!(
            parse_instant_for_os("refresh", "linux"),
            Some(Action::Hotkey {
                keys: vec!["ctrl".into(), "r".into()]
            })
        );
        assert_eq!(
            parse_instant_for_os("go back", "linux"),
            Some(Action::Hotkey {
                keys: vec!["alt".into(), "Left".into()]
            })
        );
    }

    #[test]
    fn type_prefix_rejects_natural_language_but_allows_quoted_and_literal() {
        assert_eq!(
            parse_instant_for_os(
                "Type the first five words starting with week right now.",
                "linux"
            ),
            None
        );
        assert_eq!(
            parse_instant_for_os("type \"the first five words\"", "linux"),
            Some(Action::TypeText {
                text: "the first five words".into(),
                press_enter: false,
            })
        );
        assert_eq!(
            parse_instant_for_os("type hello world", "linux"),
            Some(Action::TypeText {
                text: "hello world".into(),
                press_enter: false,
            })
        );
    }

    #[test]
    fn press_prefix_rejects_natural_language_but_allows_single_chord() {
        assert_eq!(
            parse_instant_for_os(
                "Press Home in Notes or scroll left so the crate names show.",
                "linux"
            ),
            None
        );
        assert_eq!(
            parse_instant_for_os("press ctrl+shift+p", "linux"),
            Some(Action::Hotkey {
                keys: vec!["ctrl".into(), "shift".into(), "p".into()]
            })
        );
    }

    #[test]
    fn type_instruction_with_target_clause_routes_to_llm_but_quoted_stays_instant() {
        assert_eq!(
            parse_instant("Type GLIDERUN731 into the active blank Notepad document."),
            None
        );
        assert_eq!(
            parse_instant("Type \"GLIDERUN731\""),
            Some(Action::TypeText {
                text: "GLIDERUN731".into(),
                press_enter: false,
            })
        );
    }
}
