use axp_cu::reactive::{
    ActionCandidate, BoundingBox, RegionKind, SceneConfig, SceneInput, analyze_scene,
};
use axp_cu::{
    A11ySnapshot, CompactA11ySnapshot, CoordSpace, DisplayGeometry, InputCoordSpace, LumaGrid,
    MonitorInfo, PixelFormat, RawFrame, Rect, Screenshot, WindowInfo,
};

use gliderun_types::ObservationIdentity;

use crate::error::{GlideError, GlideResult};

/// Detects the bounding box of any foreground modal dialog from a raw frame and candidates.
pub fn detect_foreground_modal_bounds(
    frame: Option<&RawFrame>,
    candidates: &[ActionCandidate],
) -> Option<BoundingBox> {
    if frame.is_none() && candidates.is_empty() {
        return None;
    }
    let scene_input = SceneInput {
        frame,
        active_window: None,
        cursor: None,
        dirty_rects: &[],
    };
    let scene = analyze_scene(&scene_input, candidates.to_vec(), &SceneConfig::default());
    scene
        .regions
        .iter()
        .find(|r| r.kind == RegionKind::ForegroundModal)
        .map(|r| r.bounds)
}

/// Computes [`axp_cu::DirtyRect`] regions between two consecutive frames when they share
/// dimensions, pixel format, and logical surface key (e.g. monitor/window ID).
/// Returns an empty vector on the first frame or after any surface/resolution change.
#[must_use]
pub fn compute_surface_frame_delta(
    prev: Option<(&str, &RawFrame)>,
    curr_surface_key: &str,
    curr: &RawFrame,
) -> Vec<axp_cu::DirtyRect> {
    let Some((prev_key, prev_frame)) = prev else {
        return Vec::new();
    };
    if prev_key != curr_surface_key
        || prev_frame.width != curr.width
        || prev_frame.height != curr.height
        || prev_frame.format != curr.format
    {
        return Vec::new();
    }
    axp_cu::compute_frame_delta(
        &prev_frame.bytes,
        &curr.bytes,
        curr.width,
        curr.height,
        curr.format,
        axp_cu::FrameDeltaConfig::default(),
    )
    .map(|d| d.dirty_rects)
    .unwrap_or_default()
}

use crate::action::Action;
use crate::safety::{TargetInfo, TargetSource, sanitize_untrusted_text};

/// Coordinate transformer between model/input space and captured frame pixels.
#[derive(Debug, Clone, Copy)]
pub struct CoordTransform {
    pub display: Option<DisplayGeometry>,
    pub frame_dims: (u32, u32),
}

impl CoordTransform {
    #[must_use]
    pub const fn new(display: Option<DisplayGeometry>, frame_dims: (u32, u32)) -> Self {
        Self {
            display,
            frame_dims,
        }
    }

    #[must_use]
    pub fn model_screen_dims(&self) -> (u32, u32) {
        if let Some(d) = self.display
            && d.input_space == InputCoordSpace::LogicalPoints
            && d.width_pt > 0
            && d.height_pt > 0
        {
            return (d.width_pt, d.height_pt);
        }
        self.frame_dims
    }

    #[must_use]
    pub fn input_to_frame_px(&self, x: i32, y: i32) -> Option<(u32, u32)> {
        let (fw, fh) = self.frame_dims;
        if fw == 0 || fh == 0 {
            return None;
        }
        if let Some(d) = self.display {
            let space = match d.input_space {
                InputCoordSpace::LogicalPoints => CoordSpace::Logical,
                InputCoordSpace::PhysicalPixels => CoordSpace::Physical,
            };
            if let Some((px, py)) =
                d.to_frame_pixel(f64::from(x), f64::from(y), space, fw, fh, None)
            {
                return Some((px, py));
            }
            return None;
        }
        if x >= 0 && y >= 0 {
            let px = u32::try_from(x).ok()?;
            let py = u32::try_from(y).ok()?;
            if px < fw && py < fh {
                return Some((px, py));
            }
        }
        None
    }

    /// Converts an input-space point `(x, y)` into logical pixels relative to `monitor`'s top-left corner.
    #[must_use]
    pub fn input_to_overlay_logical(
        &self,
        x: i32,
        y: i32,
        monitor: &axp_cu::MonitorInfo,
    ) -> Option<(f64, f64)> {
        let g = monitor.geometry;
        let scale = f64::from(g.scale_factor);
        if !scale.is_finite() || scale <= 0.0 {
            return None;
        }
        let input_space = self.display.map(|d| d.input_space).unwrap_or(g.input_space);
        let (lx, ly) = match input_space {
            InputCoordSpace::LogicalPoints => (
                f64::from(x) - f64::from(g.origin_x),
                f64::from(y) - f64::from(g.origin_y),
            ),
            InputCoordSpace::PhysicalPixels => (
                (f64::from(x) - f64::from(g.physical_origin_x)) / scale,
                (f64::from(y) - f64::from(g.physical_origin_y)) / scale,
            ),
        };
        let (w_pt, h_pt) = if g.width_pt > 0 && g.height_pt > 0 {
            (f64::from(g.width_pt), f64::from(g.height_pt))
        } else if g.physical_width > 0 && g.physical_height > 0 {
            (
                f64::from(g.physical_width) / scale,
                f64::from(g.physical_height) / scale,
            )
        } else {
            return None;
        };
        if lx >= 0.0 && ly >= 0.0 && lx < w_pt && ly < h_pt {
            Some((lx, ly))
        } else {
            None
        }
    }

    /// Converts window-frame pixel coordinates `(px_x, px_y)` into desktop-global input coordinates.
    #[must_use]
    pub fn window_frame_to_desktop_input(&self, px_x: i32, px_y: i32) -> (i32, i32) {
        let Some(d) = self.display else {
            return (px_x, px_y);
        };
        match d.input_space {
            InputCoordSpace::LogicalPoints => {
                let s = f64::from(d.scale_factor);
                let scale = if s.is_finite() && s > 0.0 { s } else { 1.0 };
                let x = d.origin_x + (f64::from(px_x) / scale).round() as i32;
                let y = d.origin_y + (f64::from(px_y) / scale).round() as i32;
                (x, y)
            }
            InputCoordSpace::PhysicalPixels => {
                (d.physical_origin_x + px_x, d.physical_origin_y + px_y)
            }
        }
    }

    /// Converts observation-space coordinates `(x, y)` from an image of size `(obs_w, obs_h)`
    /// into desktop-global input coordinates for `self.display`.
    ///
    /// Guards `obs_w == 0 || obs_h == 0` with `scale = 1.0` to prevent divide-by-zero/`NaN`.
    #[must_use]
    pub fn obs_to_desktop_input(&self, x: i32, y: i32, obs_w: u32, obs_h: u32) -> (i32, i32) {
        let Some(d) = self.display else {
            return (x, y);
        };
        let (target_w, target_h, ox, oy) = match d.input_space {
            InputCoordSpace::PhysicalPixels => (
                d.physical_width,
                d.physical_height,
                d.physical_origin_x,
                d.physical_origin_y,
            ),
            InputCoordSpace::LogicalPoints => (d.width_pt, d.height_pt, d.origin_x, d.origin_y),
        };
        let sx = if obs_w > 0 && target_w > 0 {
            f64::from(target_w) / f64::from(obs_w)
        } else {
            1.0
        };
        let sy = if obs_h > 0 && target_h > 0 {
            f64::from(target_h) / f64::from(obs_h)
        } else {
            1.0
        };
        let dx = ox + (f64::from(x) * sx).round() as i32;
        let dy = oy + (f64::from(y) * sy).round() as i32;
        (dx, dy)
    }

    /// Scales observation-space dimensions `(w, h)` from an image of size `(obs_w, obs_h)`
    /// into desktop-global input dimensions for `self.display`.
    ///
    /// Guards `obs_w == 0 || obs_h == 0` with `scale = 1.0` to prevent divide-by-zero/`NaN`.
    #[must_use]
    pub fn obs_size_to_desktop_input(&self, w: i32, h: i32, obs_w: u32, obs_h: u32) -> (i32, i32) {
        let Some(d) = self.display else {
            return (w, h);
        };
        let (target_w, target_h) = match d.input_space {
            InputCoordSpace::PhysicalPixels => (d.physical_width, d.physical_height),
            InputCoordSpace::LogicalPoints => (d.width_pt, d.height_pt),
        };
        let sx = if obs_w > 0 && target_w > 0 {
            f64::from(target_w) / f64::from(obs_w)
        } else {
            1.0
        };
        let sy = if obs_h > 0 && target_h > 0 {
            f64::from(target_h) / f64::from(obs_h)
        } else {
            1.0
        };
        let dw = (f64::from(w) * sx).round() as i32;
        let dh = (f64::from(h) * sy).round() as i32;
        (dw, dh)
    }
}

/// Builds a [`DisplayGeometry`] describing a cropped window frame captured from `w`.
#[must_use]
pub fn display_geometry_from_window(w: &WindowInfo, frame_w: u32, frame_h: u32) -> DisplayGeometry {
    let (ox, oy, bw, bh) = w
        .bounds
        .map(|b| (b.x, b.y, b.width, b.height))
        .unwrap_or((0, 0, frame_w, frame_h));
    let scale = match w.coord_space {
        InputCoordSpace::LogicalPoints if bw > 0 && frame_w > 0 => {
            (f64::from(frame_w) / f64::from(bw)) as f32
        }
        _ => 1.0,
    };
    let scale_factor = if scale.is_finite() && scale > 0.0 {
        scale
    } else {
        1.0
    };
    let (physical_origin_x, physical_origin_y) = match w.coord_space {
        InputCoordSpace::LogicalPoints => (
            (ox as f32 * scale_factor).round() as i32,
            (oy as f32 * scale_factor).round() as i32,
        ),
        InputCoordSpace::PhysicalPixels => (ox, oy),
    };
    DisplayGeometry {
        origin_x: ox,
        origin_y: oy,
        width_pt: bw,
        height_pt: bh,
        scale_factor,
        physical_origin_x,
        physical_origin_y,
        physical_width: frame_w,
        physical_height: frame_h,
        input_space: w.coord_space,
    }
}

/// Returns `true` when `w` is Gliderun itself, a tiny helper/tooltip window, or
/// known OS shell/overlay chrome that should not be presented as a user target.
#[must_use]
pub fn is_shell_noise_window(w: &WindowInfo) -> bool {
    if crate::is_gliderun_window(w) {
        return true;
    }
    if w.bounds.is_some_and(|b| b.width < 80 || b.height < 60) {
        return true;
    }
    let title_lower = w.title.trim().to_ascii_lowercase();
    let app_lower = w
        .app_name
        .as_deref()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();

    const SHELL_NOISE_NAMES: &[&str] = &[
        // Windows
        "program manager",
        "default ime",
        "msctfime ui",
        "logi overlay",
        "textinputhost",
        "windows input experience",
        "shell experience host",
        "nvidia geforce overlay",
        // macOS
        "windowserver",
        "dock",
        "control center",
        "spotlight",
        "notification center",
        // Linux
        "gnome-shell",
        "plasmashell",
        "xfce4-panel",
        "polybar",
        "waybar",
    ];

    if SHELL_NOISE_NAMES
        .iter()
        .any(|&noise| title_lower == noise || app_lower == noise)
    {
        return true;
    }

    title_lower.is_empty() && (app_lower == "windows explorer" || app_lower.is_empty())
}

fn extract_app_stem(trimmed: &str) -> &str {
    let base = trimmed.rsplit(['\\', '/']).next().unwrap_or(trimmed);
    let base_lower = base.to_ascii_lowercase();
    if base_lower.ends_with(".exe") || base_lower.ends_with(".app") {
        &base[..base.len() - 4]
    } else {
        base
    }
    .trim()
}

fn app_title_aliases(stem_lower: &str) -> &'static [&'static str] {
    match stem_lower {
        "code" => &["Visual Studio Code"],
        "explorer" => &["Explorer"],
        "winword" => &["Microsoft Word"],
        "excel" => &["Microsoft Excel"],
        _ => &[],
    }
}

/// Normalizes a raw OS application name or executable path into a friendly display label.
#[must_use]
pub fn normalize_app_name(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let lower_trimmed = trimmed.to_ascii_lowercase();
    let had_path_or_ext = trimmed.contains('\\')
        || trimmed.contains('/')
        || lower_trimmed.ends_with(".exe")
        || lower_trimmed.ends_with(".app");
    let stem = extract_app_stem(trimmed);
    if stem.is_empty() {
        return String::new();
    }
    if had_path_or_ext {
        let stem_lower = stem.to_ascii_lowercase();
        let mapped = match stem_lower.as_str() {
            "notepad" => Some("Notepad"),
            "chrome" => Some("Google Chrome"),
            "msedge" => Some("Microsoft Edge"),
            "firefox" => Some("Firefox"),
            "code" => Some("VS Code"),
            "windowsterminal" | "wt" => Some("Windows Terminal"),
            "explorer" => Some("File Explorer"),
            "calc" | "calculatorapp" => Some("Calculator"),
            "mspaint" => Some("Paint"),
            "cmd" => Some("Command Prompt"),
            "powershell" | "pwsh" => Some("PowerShell"),
            "winword" => Some("Word"),
            "excel" => Some("Excel"),
            "slack" => Some("Slack"),
            "discord" => Some("Discord"),
            "spotify" => Some("Spotify"),
            "wezterm-gui" => Some("WezTerm"),
            "alacritty" => Some("Alacritty"),
            _ => None,
        };
        if let Some(friendly) = mapped {
            return friendly.to_string();
        }
        if stem.bytes().all(|b| b.is_ascii_lowercase()) {
            let mut chars = stem.chars();
            if let Some(first) = chars.next() {
                let mut out = String::with_capacity(stem.len());
                out.push(first.to_ascii_uppercase());
                out.push_str(chars.as_str());
                return out;
            }
        }
        return stem.to_string();
    }
    if let Some((prefix, rest)) = stem.split_once('_')
        && let Some((_, app_part)) = prefix.rsplit_once('.')
        && !app_part.is_empty()
        && (rest.contains("__")
            || rest.starts_with(|c: char| c.is_ascii_digit())
            || rest.len() >= 10)
    {
        return app_part.to_string();
    }
    stem.to_string()
}

/// Splits a window's raw `app_name` and `title` into `(display_app, subtitle)`,
/// normalizing executable paths and stripping a redundant trailing ` - <app>`,
/// ` — <app>`, or ` | <app>` suffix.
#[must_use]
pub fn format_window_display_title(app_name: &str, title: &str) -> (String, String) {
    let raw_trimmed = app_name.trim();
    let raw_stem = extract_app_stem(raw_trimmed);
    let clean_app = normalize_app_name(raw_trimmed);
    let mut clean_subtitle = title.trim();
    if !clean_app.is_empty() {
        let mut candidates: Vec<String> = Vec::with_capacity(4);
        candidates.push(clean_app.to_ascii_lowercase());
        if !raw_stem.is_empty() {
            let stem_lower = raw_stem.to_ascii_lowercase();
            if !candidates.contains(&stem_lower) {
                candidates.push(stem_lower.clone());
            }
            for &alias in app_title_aliases(&stem_lower) {
                let alias_lower = alias.to_ascii_lowercase();
                if !candidates.contains(&alias_lower) {
                    candidates.push(alias_lower);
                }
            }
        }
        let title_lower = clean_subtitle.to_ascii_lowercase();
        'strip: for cand in &candidates {
            for sep in [" - ", " — ", " | "] {
                if let Some(prefix_lower) = title_lower.strip_suffix(cand.as_str())
                    && let Some(stripped_lower) = prefix_lower.strip_suffix(sep)
                {
                    clean_subtitle = clean_subtitle[..stripped_lower.len()].trim();
                    break 'strip;
                }
            }
        }
        if candidates
            .iter()
            .any(|cand| clean_subtitle.eq_ignore_ascii_case(cand))
        {
            return (clean_app, String::new());
        }
    }
    (clean_app, clean_subtitle.to_string())
}

/// Resolves target metadata for an [`Action`] from raw and compact accessibility snapshots.
#[must_use]
pub fn resolve_target_info(
    action: &Action,
    raw_a11y: Option<&A11ySnapshot>,
    compact_a11y: Option<&CompactA11ySnapshot>,
) -> Option<TargetInfo> {
    resolve_target_info_with_focused(action, raw_a11y, compact_a11y, None)
}

/// Resolves target metadata for an [`Action`], preferring an explicit `focused_node`
/// (e.g. from `backend.focused_node()`) over the raw accessibility snapshot.
#[must_use]
pub fn resolve_target_info_with_focused(
    action: &Action,
    raw_a11y: Option<&A11ySnapshot>,
    compact_a11y: Option<&CompactA11ySnapshot>,
    focused_node: Option<&axp_cu::A11yNode>,
) -> Option<TargetInfo> {
    match action {
        Action::A11yInvoke { node_id } | Action::A11ySetValue { node_id, .. } => {
            let node = compact_a11y?.node_by_id(node_id)?;
            let cx = node.bounds[0] + node.bounds[2] / 2;
            let cy = node.bounds[1] + node.bounds[3] / 2;
            let nearby = raw_a11y
                .and_then(|raw| raw.nearby_text(cx, cy, 240, 180))
                .filter(|s| !s.is_empty())
                .map(|s| sanitize_untrusted_text(&s, 240));
            Some(TargetInfo {
                source: TargetSource::A11yNode,
                role: Some(sanitize_untrusted_text(&node.role, 64)),
                name: Some(sanitize_untrusted_text(&node.name, 160)),
                nearby_text: nearby,
                editable: None,
                bounds: Some(node.bounds),
            })
        }
        Action::Click { x, y, .. } | Action::Scroll { x, y, .. } => {
            let hit = compact_a11y.and_then(|c| c.hit_test(*x, *y));
            let nearby = raw_a11y
                .and_then(|raw| raw.nearby_text(*x, *y, 240, 180))
                .filter(|s| !s.is_empty())
                .map(|s| sanitize_untrusted_text(&s, 240));
            if hit.is_none() && nearby.is_none() {
                return None;
            }
            Some(TargetInfo {
                source: TargetSource::A11yHitTest,
                role: hit.map(|n| sanitize_untrusted_text(&n.role, 64)),
                name: hit.map(|n| sanitize_untrusted_text(&n.name, 160)),
                nearby_text: nearby,
                editable: None,
                bounds: hit.map(|n| n.bounds),
            })
        }
        Action::Drag {
            from_x,
            from_y,
            to_x,
            to_y,
            ..
        } => {
            let hit = compact_a11y.and_then(|c| {
                c.hit_test(*to_x, *to_y)
                    .or_else(|| c.hit_test(*from_x, *from_y))
            });
            let from_nearby = raw_a11y
                .and_then(|raw| raw.nearby_text(*from_x, *from_y, 240, 180))
                .filter(|s| !s.is_empty());
            let to_nearby = raw_a11y
                .and_then(|raw| raw.nearby_text(*to_x, *to_y, 240, 180))
                .filter(|s| !s.is_empty());
            let nearby = match (from_nearby, to_nearby) {
                (Some(f), Some(t)) => Some(sanitize_untrusted_text(&format!("{f} | {t}"), 240)),
                (Some(s), None) | (None, Some(s)) => Some(sanitize_untrusted_text(&s, 240)),
                (None, None) => None,
            };
            if hit.is_none() && nearby.is_none() {
                return None;
            }
            Some(TargetInfo {
                source: TargetSource::A11yHitTest,
                role: hit.map(|n| sanitize_untrusted_text(&n.role, 64)),
                name: hit.map(|n| sanitize_untrusted_text(&n.name, 160)),
                nearby_text: nearby,
                editable: None,
                bounds: hit.map(|n| n.bounds),
            })
        }
        Action::TypeText { .. } => {
            let node = focused_node.or_else(|| raw_a11y.and_then(|raw| raw.focused_node()))?;
            let cx = node.x + node.w / 2;
            let cy = node.y + node.h / 2;
            let nearby = raw_a11y
                .and_then(|raw| raw.nearby_text(cx, cy, 240, 180))
                .filter(|s| !s.is_empty())
                .map(|s| sanitize_untrusted_text(&s, 240));
            Some(TargetInfo {
                source: TargetSource::FocusedNode,
                role: Some(sanitize_untrusted_text(&node.role, 64)),
                name: Some(sanitize_untrusted_text(&node.name, 160)),
                nearby_text: nearby,
                editable: Some(node.editable),
                bounds: Some([node.x, node.y, node.w, node.h]),
            })
        }
        _ => None,
    }
}

/// Resolves target metadata for an [`Action`] from accessibility snapshots, falling back
/// to `ocr_candidates` (in desktop-physical coordinates) when A11y hit-testing returns `None`.
#[cfg(test)]
#[must_use]
pub fn resolve_target_info_with_ocr(
    action: &Action,
    compact: Option<&CompactA11ySnapshot>,
    raw_a11y: Option<&A11ySnapshot>,
    display: Option<&DisplayGeometry>,
    ocr_candidates: &[axp_cu::reactive::ActionCandidate],
) -> Option<TargetInfo> {
    resolve_target_info_with_ocr_and_focused(
        action,
        compact,
        raw_a11y,
        display,
        ocr_candidates,
        None,
    )
}

/// Resolves target metadata for an [`Action`] with an optional explicit `focused_node`
/// and OCR candidate fallback.
#[must_use]
pub fn resolve_target_info_with_ocr_and_focused(
    action: &Action,
    compact: Option<&CompactA11ySnapshot>,
    raw_a11y: Option<&A11ySnapshot>,
    display: Option<&DisplayGeometry>,
    ocr_candidates: &[axp_cu::reactive::ActionCandidate],
    focused_node: Option<&axp_cu::A11yNode>,
) -> Option<TargetInfo> {
    if let Some(info) = resolve_target_info_with_focused(action, raw_a11y, compact, focused_node)
        && (info.name.is_some() || info.role.is_some())
    {
        return Some(info);
    }

    let (ix, iy) = match action {
        Action::Click { x, y, .. } | Action::Scroll { x, y, .. } => (*x, *y),
        Action::Drag { from_x, from_y, .. } => (*from_x, *from_y),
        _ => return resolve_target_info(action, raw_a11y, compact),
    };

    let (dpx, dpy) = match display {
        Some(d) if d.physical_width > 0 && d.physical_height > 0 => {
            let ct = CoordTransform::new(Some(*d), (d.physical_width, d.physical_height));
            match ct.input_to_frame_px(ix, iy) {
                Some((px, py)) => (
                    px as f32 + d.physical_origin_x as f32,
                    py as f32 + d.physical_origin_y as f32,
                ),
                None => (ix as f32, iy as f32),
            }
        }
        _ => (ix as f32, iy as f32),
    };

    let best = ocr_candidates
        .iter()
        .filter(|c| c.source == axp_cu::reactive::CandidateSource::Visual)
        .filter_map(|c| {
            let bb = c.bbox?;
            if dpx >= bb.x && dpx <= bb.x + bb.width && dpy >= bb.y && dpy <= bb.y + bb.height {
                let area = bb.width.max(0.0) * bb.height.max(0.0);
                Some((c, bb, area))
            } else {
                None
            }
        })
        .min_by(|a, b| a.2.partial_cmp(&b.2).unwrap_or(std::cmp::Ordering::Equal));

    if let Some((cand, bb, _)) = best {
        let nearby = raw_a11y
            .and_then(|raw| raw.nearby_text(ix, iy, 240, 180))
            .filter(|s| !s.is_empty())
            .map(|s| sanitize_untrusted_text(&s, 240));
        return Some(TargetInfo {
            source: TargetSource::OcrHit,
            name: cand
                .label
                .as_deref()
                .map(|s| sanitize_untrusted_text(s, 160)),
            role: Some("ocr".to_string()),
            editable: None,
            nearby_text: nearby,
            bounds: Some([
                bb.x.round() as i32,
                bb.y.round() as i32,
                bb.width.round() as i32,
                bb.height.round() as i32,
            ]),
        });
    }

    resolve_target_info(action, raw_a11y, compact)
}

/// Decodes PNG screenshot bytes into an RGBA8 [`RawFrame`] (`display: None`).
pub fn decode_screenshot_to_raw_frame(shot: &Screenshot) -> GlideResult<RawFrame> {
    let img = image::load_from_memory_with_format(&shot.bytes, image::ImageFormat::Png)
        .map_err(|e| GlideError::Provider(format!("failed to decode PNG screenshot: {e}")))?;
    let rgba = img.to_rgba8();
    let (width, height) = rgba.dimensions();
    Ok(RawFrame {
        bytes: rgba.into_raw(),
        width,
        height,
        format: PixelFormat::Rgba8,
        display: None,
    })
}

pub use gliderun_types::{CompositeMonitorLayout, CompositeMonitorPlacement};

/// Stitches per-monitor [`RawFrame`]s onto a single dark `#0b0f17` RGBA canvas bounded by `max_dim`.
pub fn stitch_monitors(
    frames: &[(MonitorInfo, RawFrame)],
    max_dim: u32,
) -> GlideResult<(RawFrame, CompositeMonitorLayout)> {
    if frames.is_empty() {
        return Err(GlideError::Provider("no monitors to stitch".into()));
    }
    let mut min_x = i64::MAX;
    let mut min_y = i64::MAX;
    let mut max_x = i64::MIN;
    let mut max_y = i64::MIN;
    for (mon, _) in frames {
        let g = &mon.geometry;
        let ox = i64::from(g.physical_origin_x);
        let oy = i64::from(g.physical_origin_y);
        let ex = ox + i64::from(g.physical_width.max(1));
        let ey = oy + i64::from(g.physical_height.max(1));
        min_x = min_x.min(ox);
        min_y = min_y.min(oy);
        max_x = max_x.max(ex);
        max_y = max_y.max(ey);
    }
    let total_w = (max_x - min_x).max(1) as u64;
    let total_h = (max_y - min_y).max(1) as u64;
    let total_max = total_w.max(total_h);
    let s = if max_dim == 0 {
        1.0
    } else {
        (f64::from(max_dim) / total_max as f64).min(1.0)
    };
    let composite_w = ((total_w as f64 * s).round() as u32).max(1);
    let composite_h = ((total_h as f64 * s).round() as u32).max(1);

    let pixel_count = (composite_w as usize).saturating_mul(composite_h as usize);
    let mut canvas = vec![0u8; pixel_count.saturating_mul(4)];
    for px in canvas.as_chunks_mut::<4>().0 {
        px[0] = 0x0b;
        px[1] = 0x0f;
        px[2] = 0x17;
        px[3] = 0xff;
    }

    let mut placements = Vec::with_capacity(frames.len());
    for (mon, frame) in frames {
        let g = &mon.geometry;
        let phys_w = g.physical_width.max(1);
        let phys_h = g.physical_height.max(1);
        let rel_x = (i64::from(g.physical_origin_x) - min_x) as f64;
        let rel_y = (i64::from(g.physical_origin_y) - min_y) as f64;
        let dst_x = ((rel_x * s).round() as u32).min(composite_w.saturating_sub(1));
        let dst_y = ((rel_y * s).round() as u32).min(composite_h.saturating_sub(1));
        let dst_w = ((f64::from(phys_w) * s).round() as u32)
            .max(1)
            .min(composite_w.saturating_sub(dst_x));
        let dst_h = ((f64::from(phys_h) * s).round() as u32)
            .max(1)
            .min(composite_h.saturating_sub(dst_y));
        let scale_x = f64::from(dst_w) / f64::from(phys_w);
        let scale_y = f64::from(dst_h) / f64::from(phys_h);

        let src_w = frame.width;
        let src_h = frame.height;
        let bpp = match frame.format {
            PixelFormat::Rgba8 | PixelFormat::Bgra8 => 4usize,
            PixelFormat::Rgb8 => 3usize,
        };
        if bpp > 0 && src_w > 0 && src_h > 0 {
            for dy in 0..dst_h {
                let sy = ((u64::from(dy) * u64::from(src_h)) / u64::from(dst_h))
                    .min(u64::from(src_h - 1)) as usize;
                let cy = (dst_y + dy) as usize;
                let dst_row = cy * (composite_w as usize) * 4;
                let src_row = sy * (src_w as usize) * bpp;
                for dx in 0..dst_w {
                    let sx = ((u64::from(dx) * u64::from(src_w)) / u64::from(dst_w))
                        .min(u64::from(src_w - 1)) as usize;
                    let si = src_row + sx * bpp;
                    if si + bpp > frame.bytes.len() {
                        continue;
                    }
                    let di = dst_row + (dst_x + dx) as usize * 4;
                    if di + 4 > canvas.len() {
                        continue;
                    }
                    match frame.format {
                        PixelFormat::Rgba8 => {
                            canvas[di] = frame.bytes[si];
                            canvas[di + 1] = frame.bytes[si + 1];
                            canvas[di + 2] = frame.bytes[si + 2];
                            canvas[di + 3] = frame.bytes[si + 3];
                        }
                        PixelFormat::Bgra8 => {
                            canvas[di] = frame.bytes[si + 2];
                            canvas[di + 1] = frame.bytes[si + 1];
                            canvas[di + 2] = frame.bytes[si];
                            canvas[di + 3] = frame.bytes[si + 3];
                        }
                        PixelFormat::Rgb8 => {
                            canvas[di] = frame.bytes[si];
                            canvas[di + 1] = frame.bytes[si + 1];
                            canvas[di + 2] = frame.bytes[si + 2];
                            canvas[di + 3] = 0xff;
                        }
                    }
                }
            }
        }

        placements.push(CompositeMonitorPlacement {
            monitor: mon.clone(),
            dst_x,
            dst_y,
            dst_w,
            dst_h,
            scale_x,
            scale_y,
        });
    }

    let layout = CompositeMonitorLayout {
        placements,
        virtual_origin_x: min_x,
        virtual_origin_y: min_y,
        composite_width: composite_w,
        composite_height: composite_h,
    };
    let composite_frame = RawFrame {
        bytes: canvas,
        width: composite_w,
        height: composite_h,
        format: PixelFormat::Rgba8,
        display: None,
    };
    Ok((composite_frame, layout))
}

/// Computes a structural state hash ignoring top/bottom chrome bars, mixed with window & a11y metadata.
#[must_use]
pub fn compute_structural_hash(
    raw_frame: Option<&RawFrame>,
    active_window: Option<&WindowInfo>,
    a11y_node_count: usize,
) -> Option<u64> {
    let frame = raw_frame?;
    let grid = LumaGrid::from_raw(&frame.bytes, frame.width, frame.height, frame.format).ok()?;
    let frame_hash = grid.structural_hash(0.06, 0.06, 16);

    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    let mut mix = |bytes: &[u8]| {
        for &b in bytes {
            hash ^= u64::from(b);
            hash = hash.wrapping_mul(0x0100_0000_01b3);
        }
    };

    mix(&frame_hash.to_le_bytes());
    if let Some(win) = active_window {
        mix(win.title.as_bytes());
        mix(&[0xff]);
        if let Some(app) = &win.app_name {
            mix(app.as_bytes());
        }
    }
    mix(&[0xfe]);
    mix(&a11y_node_count.to_le_bytes());

    Some(hash)
}

/// Default number of `(frame_hash, window_id)` snapshots retained by [`OcrResultCache`].
pub const DEFAULT_OCR_CACHE_CAPACITY: usize = 8;

/// Cache key identifying a frame surface and active window for [`OcrResultCache`].
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct OcrCacheKey {
    pub frame_hash: u64,
    pub window_id: Option<String>,
}

/// Outcome returned by [`OcrResultCache::lookup`].
#[derive(Debug, Clone)]
pub enum OcrCacheLookup {
    /// Exact `(frame_hash, window_id)` hit; reuse all cached candidates with zero OCR work.
    ExactHit(Vec<ActionCandidate>),
    /// Previous snapshot matches window and dimensions; callers only need to OCR `dirty_rects`,
    /// then merge results via [`OcrResultCache::merge_and_store`].
    PartialReuse {
        retained_candidates: Vec<ActionCandidate>,
        dirty_rects: Vec<axp_cu::DirtyRect>,
    },
    /// No reusable entry (first frame, window change, dimension change, or full-frame change).
    Miss,
}

#[derive(Debug, Clone)]
struct OcrCacheEntry {
    key: OcrCacheKey,
    frame_dims: (u32, u32),
    candidates: Vec<ActionCandidate>,
}

fn candidate_intersects_dirty_rect(cand: &ActionCandidate, rect: &axp_cu::DirtyRect) -> bool {
    let Some(bb) = cand.bbox else {
        return true;
    };
    if rect.width == 0 || rect.height == 0 || bb.width <= 0.0 || bb.height <= 0.0 {
        return false;
    }
    let rx0 = rect.x as f32;
    let ry0 = rect.y as f32;
    let rx1 = rect.x.saturating_add(rect.width) as f32;
    let ry1 = rect.y.saturating_add(rect.height) as f32;
    bb.x < rx1 && bb.x + bb.width > rx0 && bb.y < ry1 && bb.y + bb.height > ry0
}

fn dirty_area_exceeds_partial_threshold(
    frame_dims: (u32, u32),
    dirty_rects: &[axp_cu::DirtyRect],
) -> bool {
    let frame_area = u64::from(frame_dims.0).saturating_mul(u64::from(frame_dims.1));
    if frame_area == 0 || dirty_rects.is_empty() {
        return true;
    }
    let mut dirty_area = 0u64;
    for r in dirty_rects {
        dirty_area =
            dirty_area.saturating_add(u64::from(r.width).saturating_mul(u64::from(r.height)));
    }
    dirty_area.saturating_mul(4) >= frame_area.saturating_mul(3)
}

/// Bounded LRU-style OCR output cache keyed by `(frame_hash, window_id)` with
/// [`axp_cu::DirtyRect`]-aware partial reuse.
#[derive(Debug, Clone)]
pub struct OcrResultCache {
    capacity: usize,
    entries: std::collections::VecDeque<OcrCacheEntry>,
    hits: u64,
    partial_hits: u64,
    misses: u64,
}

impl Default for OcrResultCache {
    fn default() -> Self {
        Self::with_default_capacity()
    }
}

impl OcrResultCache {
    /// Creates an [`OcrResultCache`] with at least capacity `1`.
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        let cap = capacity.max(1);
        Self {
            capacity: cap,
            entries: std::collections::VecDeque::with_capacity(cap),
            hits: 0,
            partial_hits: 0,
            misses: 0,
        }
    }

    /// Creates an [`OcrResultCache`] with [`DEFAULT_OCR_CACHE_CAPACITY`].
    #[must_use]
    pub fn with_default_capacity() -> Self {
        Self::new(DEFAULT_OCR_CACHE_CAPACITY)
    }

    /// Returns `(exact_hits, partial_hits, misses)`.
    #[must_use]
    pub fn stats(&self) -> (u64, u64, u64) {
        (self.hits, self.partial_hits, self.misses)
    }

    /// Returns the number of cached entries.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when the cache has no entries.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Clears all cached entries.
    pub fn clear(&mut self) {
        self.entries.clear();
    }

    /// Removes all cached entries associated with `window_id`.
    pub fn invalidate_window(&mut self, window_id: Option<&str>) {
        self.entries
            .retain(|entry| entry.key.window_id.as_deref() != window_id);
    }

    /// Looks up cached OCR candidates by `(frame_hash, window_id)`.
    ///
    /// Returns [`OcrCacheLookup::ExactHit`] on exact match, [`OcrCacheLookup::PartialReuse`]
    /// when a same-window, same-dimensions entry exists and `dirty_rects` covers `<75%` of the
    /// frame, or [`OcrCacheLookup::Miss`] otherwise.
    pub fn lookup(
        &mut self,
        frame_hash: u64,
        window_id: Option<&str>,
        frame_dims: (u32, u32),
        dirty_rects: &[axp_cu::DirtyRect],
    ) -> OcrCacheLookup {
        if let Some(pos) = self.entries.iter().position(|e| {
            e.key.frame_hash == frame_hash
                && e.key.window_id.as_deref() == window_id
                && e.frame_dims == frame_dims
        }) && let Some(entry) = self.entries.remove(pos)
        {
            let candidates = entry.candidates.clone();
            self.entries.push_back(entry);
            self.hits = self.hits.saturating_add(1);
            return OcrCacheLookup::ExactHit(candidates);
        }

        if !dirty_rects.is_empty()
            && !dirty_area_exceeds_partial_threshold(frame_dims, dirty_rects)
            && let Some(prev) = self
                .entries
                .iter()
                .rev()
                .find(|e| e.key.window_id.as_deref() == window_id && e.frame_dims == frame_dims)
        {
            let retained_candidates = prev
                .candidates
                .iter()
                .filter(|cand| {
                    !dirty_rects
                        .iter()
                        .any(|r| candidate_intersects_dirty_rect(cand, r))
                })
                .cloned()
                .collect();
            self.partial_hits = self.partial_hits.saturating_add(1);
            return OcrCacheLookup::PartialReuse {
                retained_candidates,
                dirty_rects: dirty_rects.to_vec(),
            };
        }

        self.misses = self.misses.saturating_add(1);
        OcrCacheLookup::Miss
    }

    /// Stores OCR `candidates` for `(frame_hash, window_id)`, evicting the oldest entry if full.
    pub fn store(
        &mut self,
        frame_hash: u64,
        window_id: Option<String>,
        frame_dims: (u32, u32),
        candidates: Vec<ActionCandidate>,
    ) {
        let key = OcrCacheKey {
            frame_hash,
            window_id,
        };
        if let Some(pos) = self.entries.iter().position(|e| e.key == key) {
            self.entries.remove(pos);
        }
        if self.entries.len() >= self.capacity {
            self.entries.pop_front();
        }
        self.entries.push_back(OcrCacheEntry {
            key,
            frame_dims,
            candidates,
        });
    }

    /// Merges `retained_candidates` (outside `dirty_rects`) with `fresh_candidates` (from OCR on
    /// `dirty_rects`), stores the merged set under `(frame_hash, window_id)`, and returns it.
    pub fn merge_and_store(
        &mut self,
        frame_hash: u64,
        window_id: Option<String>,
        frame_dims: (u32, u32),
        retained_candidates: Vec<ActionCandidate>,
        fresh_candidates: Vec<ActionCandidate>,
        dirty_rects: &[axp_cu::DirtyRect],
    ) -> Vec<ActionCandidate> {
        let mut merged: Vec<ActionCandidate> = retained_candidates
            .into_iter()
            .filter(|cand| {
                !dirty_rects
                    .iter()
                    .any(|r| candidate_intersects_dirty_rect(cand, r))
            })
            .filter(|cand| !fresh_candidates.iter().any(|f| f.id == cand.id))
            .collect();
        merged.extend(fresh_candidates);
        self.store(frame_hash, window_id, frame_dims, merged.clone());
        merged
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axp_cu::Rect;

    #[test]
    fn ocr_result_cache_exact_partial_invalidation_and_capacity() {
        use axp_cu::reactive::{BoundingBox, CandidateAction, CandidateSource};

        let make_cand = |id: &str, x: f32, y: f32, w: f32, h: f32| ActionCandidate {
            id: id.to_string(),
            action: CandidateAction::Click {
                x: x + w * 0.5,
                y: y + h * 0.5,
            },
            source: CandidateSource::Visual,
            role: Some("ocr".to_string()),
            label: Some(id.to_string()),
            bbox: Some(BoundingBox {
                x,
                y,
                width: w,
                height: h,
            }),
            prior_confidence: 0.9,
        };

        let mut cache = OcrResultCache::new(2);
        let dims = (1000, 1000);
        let stay = make_cand("ocr:stay", 50.0, 50.0, 100.0, 40.0);
        let stale = make_cand("ocr:stale", 500.0, 500.0, 120.0, 40.0);

        assert!(matches!(
            cache.lookup(1, Some("win-1"), dims, &[]),
            OcrCacheLookup::Miss
        ));
        cache.store(
            1,
            Some("win-1".to_string()),
            dims,
            vec![stay.clone(), stale],
        );

        // Exact hit on identical (frame_hash, window_id).
        match cache.lookup(1, Some("win-1"), dims, &[]) {
            OcrCacheLookup::ExactHit(cands) => assert_eq!(cands.len(), 2),
            other => panic!("expected ExactHit, got {other:?}"),
        }

        // Window change must miss.
        assert!(matches!(
            cache.lookup(1, Some("win-2"), dims, &[]),
            OcrCacheLookup::Miss
        ));

        // Partial reuse drops candidates intersecting dirty rect and keeps untouched ones.
        let dirty = [axp_cu::DirtyRect {
            x: 480,
            y: 480,
            width: 200,
            height: 100,
        }];
        let retained = match cache.lookup(2, Some("win-1"), dims, &dirty) {
            OcrCacheLookup::PartialReuse {
                retained_candidates,
                dirty_rects,
            } => {
                assert_eq!(dirty_rects.len(), 1);
                assert_eq!(retained_candidates.len(), 1);
                assert_eq!(retained_candidates[0].id, "ocr:stay");
                retained_candidates
            }
            other => panic!("expected PartialReuse, got {other:?}"),
        };

        let fresh = vec![make_cand("ocr:fresh", 510.0, 510.0, 80.0, 30.0)];
        let merged =
            cache.merge_and_store(2, Some("win-1".to_string()), dims, retained, fresh, &dirty);
        assert_eq!(merged.len(), 2);
        assert!(merged.iter().any(|c| c.id == "ocr:stay"));
        assert!(merged.iter().any(|c| c.id == "ocr:fresh"));

        // Full-frame dirty rect (>=75%) must miss instead of partial reuse.
        let full_dirty = [axp_cu::DirtyRect {
            x: 0,
            y: 0,
            width: 900,
            height: 900,
        }];
        assert!(matches!(
            cache.lookup(3, Some("win-1"), dims, &full_dirty),
            OcrCacheLookup::Miss
        ));

        // Bounded capacity evicts LRU entry.
        cache.store(3, Some("win-1".to_string()), dims, vec![stay]);
        assert_eq!(cache.len(), 2);
        assert!(matches!(
            cache.lookup(1, Some("win-1"), dims, &[]),
            OcrCacheLookup::Miss
        ));

        // Window invalidation removes matching entries.
        cache.invalidate_window(Some("win-1"));
        assert!(cache.is_empty());
        assert_eq!(cache.stats(), (1, 1, 4));
    }

    #[test]
    fn compute_surface_frame_delta_detects_changes_and_guards_mismatch() {
        let base = RawFrame {
            width: 64,
            height: 64,
            format: PixelFormat::Rgba8,
            bytes: vec![0u8; 64 * 64 * 4],
            display: None,
        };
        assert!(compute_surface_frame_delta(None, "mon-1", &base).is_empty());

        let mut changed = base.clone();
        // Modify a pixel in the top-left 32x32 tile.
        changed.bytes[0] = 255;
        changed.bytes[1] = 255;
        changed.bytes[2] = 255;
        changed.bytes[3] = 255;
        let rects = compute_surface_frame_delta(Some(("mon-1", &base)), "mon-1", &changed);
        assert!(!rects.is_empty());

        // Different surface key yields empty.
        assert!(compute_surface_frame_delta(Some(("mon-2", &base)), "mon-1", &changed).is_empty());

        // Different dimensions yield empty.
        let resized = RawFrame {
            width: 32,
            height: 32,
            format: PixelFormat::Rgba8,
            bytes: vec![0u8; 32 * 32 * 4],
            display: None,
        };
        assert!(compute_surface_frame_delta(Some(("mon-1", &base)), "mon-1", &resized).is_empty());

        // Different pixel format yields empty.
        let bgra = RawFrame {
            width: 64,
            height: 64,
            format: PixelFormat::Bgra8,
            bytes: vec![0u8; 64 * 64 * 4],
            display: None,
        };
        assert!(compute_surface_frame_delta(Some(("mon-1", &base)), "mon-1", &bgra).is_empty());
    }
    #[test]
    fn resolve_target_info_with_ocr_handles_negative_origin_secondary_monitor() {
        use axp_cu::reactive::{ActionCandidate, BoundingBox, CandidateAction, CandidateSource};

        let display = DisplayGeometry {
            origin_x: -1920,
            origin_y: 0,
            width_pt: 1920,
            height_pt: 1080,
            scale_factor: 1.0,
            physical_origin_x: -1920,
            physical_origin_y: 0,
            physical_width: 1920,
            physical_height: 1080,
            input_space: InputCoordSpace::PhysicalPixels,
        };
        let ocr_candidates = vec![ActionCandidate {
            id: "ocr:7".to_string(),
            action: CandidateAction::Click {
                x: -1760.0,
                y: 105.0,
            },
            source: CandidateSource::Visual,
            role: None,
            label: Some("Delete Account".to_string()),
            bbox: Some(BoundingBox {
                x: -1820.0,
                y: 90.0,
                width: 120.0,
                height: 30.0,
            }),
            prior_confidence: 0.95,
        }];
        let action = Action::Click {
            x: -1760,
            y: 105,
            button: "left".to_string(),
            double: false,
            surface: None,
        };
        let info =
            resolve_target_info_with_ocr(&action, None, None, Some(&display), &ocr_candidates)
                .expect("should hit OCR candidate on negative-origin monitor");
        assert_eq!(info.source, TargetSource::OcrHit);
        assert_eq!(info.name.as_deref(), Some("Delete Account"));
        assert_eq!(info.role.as_deref(), Some("ocr"));
    }
    use axp_cu::{A11yNode, PixelFormat};

    #[test]
    fn coord_transform_handles_retina_and_negative_origin_monitors() {
        let display = DisplayGeometry {
            origin_x: -1440,
            origin_y: 0,
            width_pt: 1440,
            height_pt: 900,
            physical_origin_x: -2880,
            physical_origin_y: 0,
            physical_width: 2880,
            physical_height: 1800,
            scale_factor: 2.0,
            input_space: InputCoordSpace::LogicalPoints,
        };
        let tf = CoordTransform::new(Some(display), (2880, 1800));
        assert_eq!(tf.model_screen_dims(), (1440, 900));
        assert_eq!(tf.input_to_frame_px(-1440, 0), Some((0, 0)));
        assert_eq!(tf.input_to_frame_px(-720, 450), Some((1440, 900)));
        assert_eq!(tf.input_to_frame_px(100, 100), None);
    }

    #[test]
    fn input_to_overlay_logical_handles_scale_spaces_and_negative_origins() {
        let make_mon = |geometry: DisplayGeometry| axp_cu::MonitorInfo {
            id: "m".into(),
            name: "M".into(),
            is_primary: true,
            geometry,
        };

        // 1x primary logical
        let m1x = make_mon(DisplayGeometry {
            origin_x: 0,
            origin_y: 0,
            width_pt: 1280,
            height_pt: 720,
            scale_factor: 1.0,
            physical_origin_x: 0,
            physical_origin_y: 0,
            physical_width: 1280,
            physical_height: 720,
            input_space: InputCoordSpace::LogicalPoints,
        });
        let tf1x = CoordTransform::new(Some(m1x.geometry), (1280, 720));
        assert_eq!(
            tf1x.input_to_overlay_logical(640, 360, &m1x),
            Some((640.0, 360.0))
        );
        assert_eq!(tf1x.input_to_overlay_logical(1280, 0, &m1x), None);

        // 2x Retina logical
        let m2x = make_mon(DisplayGeometry {
            origin_x: 0,
            origin_y: 0,
            width_pt: 1440,
            height_pt: 900,
            scale_factor: 2.0,
            physical_origin_x: 0,
            physical_origin_y: 0,
            physical_width: 2880,
            physical_height: 1800,
            input_space: InputCoordSpace::LogicalPoints,
        });
        let tf2x = CoordTransform::new(Some(m2x.geometry), (2880, 1800));
        assert_eq!(
            tf2x.input_to_overlay_logical(720, 450, &m2x),
            Some((720.0, 450.0))
        );

        // Windows/Linux PhysicalPixels at 1.5x scale
        let mphys = make_mon(DisplayGeometry {
            origin_x: 0,
            origin_y: 0,
            width_pt: 1280,
            height_pt: 720,
            scale_factor: 1.5,
            physical_origin_x: 0,
            physical_origin_y: 0,
            physical_width: 1920,
            physical_height: 1080,
            input_space: InputCoordSpace::PhysicalPixels,
        });
        let tfphys = CoordTransform::new(Some(mphys.geometry), (1920, 1080));
        assert_eq!(
            tfphys.input_to_overlay_logical(960, 540, &mphys),
            Some((640.0, 360.0))
        );
        assert_eq!(tfphys.input_to_overlay_logical(1920, 540, &mphys), None);

        // Negative-origin multi-monitor (PhysicalPixels)
        let mneg_phys = make_mon(DisplayGeometry {
            origin_x: -1280,
            origin_y: 0,
            width_pt: 1280,
            height_pt: 720,
            scale_factor: 1.5,
            physical_origin_x: -1920,
            physical_origin_y: -150,
            physical_width: 1920,
            physical_height: 1080,
            input_space: InputCoordSpace::PhysicalPixels,
        });
        let tfneg_phys = CoordTransform::new(Some(mneg_phys.geometry), (1920, 1080));
        assert_eq!(
            tfneg_phys.input_to_overlay_logical(-1920, -150, &mneg_phys),
            Some((0.0, 0.0))
        );
        assert_eq!(
            tfneg_phys.input_to_overlay_logical(-960, 390, &mneg_phys),
            Some((640.0, 360.0))
        );
        assert_eq!(
            tfneg_phys.input_to_overlay_logical(10, 10, &mneg_phys),
            None
        );

        // Negative-origin multi-monitor (LogicalPoints 2x Retina)
        let mneg_log = make_mon(DisplayGeometry {
            origin_x: -1440,
            origin_y: -200,
            width_pt: 1440,
            height_pt: 900,
            scale_factor: 2.0,
            physical_origin_x: -2880,
            physical_origin_y: -400,
            physical_width: 2880,
            physical_height: 1800,
            input_space: InputCoordSpace::LogicalPoints,
        });
        let tfneg_log = CoordTransform::new(Some(mneg_log.geometry), (2880, 1800));
        assert_eq!(
            tfneg_log.input_to_overlay_logical(-1440, -200, &mneg_log),
            Some((0.0, 0.0))
        );
        assert_eq!(
            tfneg_log.input_to_overlay_logical(-720, 250, &mneg_log),
            Some((720.0, 450.0))
        );
        assert_eq!(tfneg_log.input_to_overlay_logical(0, 0, &mneg_log), None);
    }

    #[test]
    fn resolve_target_info_captures_static_nearby_text_and_focused_editable() {
        let raw_a11y = A11ySnapshot {
            truncated: false,
            nodes: vec![
                A11yNode {
                    role: "StaticText".to_string(),
                    name: "API Key".to_string(),
                    text: String::new(),
                    x: 100,
                    y: 200,
                    w: 80,
                    h: 24,
                    editable: false,
                    focused: false,
                },
                A11yNode {
                    role: "TextField".to_string(),
                    name: "Key Input".to_string(),
                    text: String::new(),
                    x: 190,
                    y: 200,
                    w: 200,
                    h: 28,
                    editable: true,
                    focused: true,
                },
            ],
        };
        let info = resolve_target_info(
            &Action::TypeText {
                text: "secret".to_string(),
                press_enter: false,
            },
            Some(&raw_a11y),
            None,
        )
        .expect("focused node should resolve");
        assert_eq!(info.source, TargetSource::FocusedNode);
        assert_eq!(info.editable, Some(true));
        assert!(
            info.nearby_text
                .as_deref()
                .is_some_and(|t| t.contains("API Key"))
        );
    }

    #[test]
    fn structural_hash_ignores_top_bar_changes_but_detects_content_changes() {
        let w = 100u32;
        let h = 100u32;
        let mut buf_a = vec![128u8; (w * h * 4) as usize];
        // Modify top 4 rows (within top 6% = 6 rows)
        let mut buf_top_changed = buf_a.clone();
        for pixel in buf_top_changed[..(w * 4 * 4) as usize]
            .as_chunks_mut::<4>()
            .0
        {
            pixel[0] = 250;
            pixel[1] = 10;
            pixel[2] = 10;
        }
        // Modify center content (row 50)
        let mut buf_center_changed = buf_a.clone();
        let center_start = (w * 50 * 4) as usize;
        for pixel in buf_center_changed[center_start..center_start + (w * 4) as usize]
            .as_chunks_mut::<4>()
            .0
        {
            pixel[0] = 10;
            pixel[1] = 250;
            pixel[2] = 10;
        }

        let make_frame = |bytes: Vec<u8>| RawFrame {
            width: w,
            height: h,
            format: PixelFormat::Rgba8,
            bytes,
            display: None,
        };

        let f_a = make_frame(std::mem::take(&mut buf_a));
        let f_top = make_frame(buf_top_changed);
        let f_center = make_frame(buf_center_changed);

        let h_a = compute_structural_hash(Some(&f_a), None, 5);
        let h_top = compute_structural_hash(Some(&f_top), None, 5);
        let h_center = compute_structural_hash(Some(&f_center), None, 5);

        assert!(h_a.is_some());
        assert_eq!(h_a, h_top, "top bar change should be ignored");
        assert_ne!(h_a, h_center, "center content change should be detected");
    }

    #[test]
    fn window_frame_to_desktop_input_handles_scale_and_origin() {
        // 1x logical window at (300, 200)
        let d_1x = DisplayGeometry {
            origin_x: 300,
            origin_y: 200,
            width_pt: 800,
            height_pt: 600,
            scale_factor: 1.0,
            physical_origin_x: 300,
            physical_origin_y: 200,
            physical_width: 800,
            physical_height: 600,
            input_space: InputCoordSpace::LogicalPoints,
        };
        let t_1x = CoordTransform::new(Some(d_1x), (800, 600));
        assert_eq!(t_1x.window_frame_to_desktop_input(50, 60), (350, 260));

        // 2x Retina logical window at (100, 50)
        let d_2x = DisplayGeometry {
            origin_x: 100,
            origin_y: 50,
            width_pt: 800,
            height_pt: 600,
            scale_factor: 2.0,
            physical_origin_x: 100,
            physical_origin_y: 50,
            physical_width: 1600,
            physical_height: 1200,
            input_space: InputCoordSpace::LogicalPoints,
        };
        let t_2x = CoordTransform::new(Some(d_2x), (1600, 1200));
        assert_eq!(t_2x.window_frame_to_desktop_input(100, 80), (150, 90));

        // 1.5x physical window at (450, 300)
        let d_phys = DisplayGeometry {
            origin_x: 450,
            origin_y: 300,
            width_pt: 800,
            height_pt: 600,
            scale_factor: 1.5,
            physical_origin_x: 450,
            physical_origin_y: 300,
            physical_width: 1200,
            physical_height: 900,
            input_space: InputCoordSpace::PhysicalPixels,
        };
        let t_phys = CoordTransform::new(Some(d_phys), (1200, 900));
        assert_eq!(t_phys.window_frame_to_desktop_input(120, 90), (570, 390));
    }

    fn make_solid_frame(w: u32, h: u32, r: u8, g: u8, b: u8) -> RawFrame {
        let mut bytes = vec![0u8; (w * h * 4) as usize];
        for px in bytes.as_chunks_mut::<4>().0 {
            px[0] = r;
            px[1] = g;
            px[2] = b;
            px[3] = 255;
        }
        RawFrame {
            bytes,
            width: w,
            height: h,
            format: PixelFormat::Rgba8,
            display: None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn make_monitor(
        id: &str,
        origin_x: i32,
        origin_y: i32,
        width_pt: u32,
        height_pt: u32,
        scale_factor: f32,
        physical_origin_x: i32,
        physical_origin_y: i32,
        physical_width: u32,
        physical_height: u32,
        input_space: InputCoordSpace,
        is_primary: bool,
    ) -> MonitorInfo {
        MonitorInfo {
            id: id.to_string(),
            name: id.to_string(),
            is_primary,
            geometry: DisplayGeometry {
                origin_x,
                origin_y,
                width_pt,
                height_pt,
                scale_factor,
                physical_origin_x,
                physical_origin_y,
                physical_width,
                physical_height,
                input_space,
            },
        }
    }

    #[test]
    fn stitch_monitors_two_horizontal_1080p_downscaled_to_2560x720() {
        let m1 = make_monitor(
            "m1",
            0,
            0,
            1920,
            1080,
            1.0,
            0,
            0,
            1920,
            1080,
            InputCoordSpace::PhysicalPixels,
            true,
        );
        let m2 = make_monitor(
            "m2",
            1920,
            0,
            1920,
            1080,
            1.0,
            1920,
            0,
            1920,
            1080,
            InputCoordSpace::PhysicalPixels,
            false,
        );
        let f1 = make_solid_frame(1920, 1080, 255, 0, 0);
        let f2 = make_solid_frame(1920, 1080, 0, 255, 0);

        let (comp, layout) = stitch_monitors(&[(m1, f1), (m2, f2)], 2560).unwrap();
        assert_eq!(comp.width, 2560);
        assert_eq!(comp.height, 720);
        assert!(comp.display.is_none());
        assert_eq!(layout.placements.len(), 2);
        assert_eq!(
            layout.composite_px_to_desktop_input(640.0, 360.0),
            (960, 540)
        );
        assert_eq!(
            layout.composite_px_to_desktop_input(1920.0, 360.0),
            (2880, 540)
        );
        assert_eq!(
            layout.desktop_point_to_composite_px(2880, 540),
            Some((1920.0, 360.0))
        );
    }

    #[test]
    fn stitch_monitors_negative_origin_and_mixed_dpi_logical_points() {
        let left = make_monitor(
            "left",
            -1440,
            0,
            1440,
            900,
            2.0,
            -2880,
            0,
            2880,
            1800,
            InputCoordSpace::LogicalPoints,
            false,
        );
        let right = make_monitor(
            "right",
            0,
            0,
            1920,
            1080,
            1.0,
            0,
            0,
            1920,
            1080,
            InputCoordSpace::LogicalPoints,
            true,
        );
        let f_left = make_solid_frame(2880, 1800, 10, 20, 30);
        let f_right = make_solid_frame(1920, 1080, 40, 50, 60);

        let (_comp, layout) = stitch_monitors(&[(left, f_left), (right, f_right)], 4800).unwrap();
        assert_eq!(layout.virtual_origin_x, -2880);
        assert_eq!(layout.composite_width, 4800);
        assert_eq!(layout.composite_height, 1800);
        assert_eq!(
            layout.composite_px_to_desktop_input(1440.0, 900.0),
            (-720, 450)
        );
        assert_eq!(
            layout.composite_px_to_desktop_input(3840.0, 540.0),
            (960, 540)
        );
    }

    #[test]
    fn desktop_a11y_rect_to_composite_rects_straddles_monitors() {
        let m1 = make_monitor(
            "m1",
            0,
            0,
            1920,
            1080,
            1.0,
            0,
            0,
            1920,
            1080,
            InputCoordSpace::PhysicalPixels,
            true,
        );
        let m2 = make_monitor(
            "m2",
            1920,
            0,
            1920,
            1080,
            1.0,
            1920,
            0,
            1920,
            1080,
            InputCoordSpace::PhysicalPixels,
            false,
        );
        let f1 = make_solid_frame(16, 9, 0, 0, 0);
        let f2 = make_solid_frame(16, 9, 0, 0, 0);
        let (_comp, layout) = stitch_monitors(&[(m1, f1), (m2, f2)], 2560).unwrap();

        let rects = layout.desktop_a11y_rect_to_composite_rects(1800, 100, 300, 200);
        assert_eq!(rects.len(), 2);
        assert_eq!(rects[0].x + rects[0].width as i32, 1280);
        assert_eq!(rects[1].x, 1280);
    }

    #[test]
    fn is_shell_noise_window_filters_chrome_and_keeps_user_apps() {
        let make_win = |app: Option<&str>, title: &str, bounds: Option<Rect>| WindowInfo {
            title: title.to_string(),
            bounds,
            focused: false,
            coord_space: InputCoordSpace::PhysicalPixels,
            window_id: Some("w".to_string()),
            app_name: app.map(str::to_string),
            pid: Some(100),
            process_start_time_ms: None,
        };
        let normal = Some(Rect {
            x: 0,
            y: 0,
            width: 800,
            height: 600,
        });

        assert!(!super::is_shell_noise_window(&make_win(
            Some("Code"),
            "gliderun - Visual Studio Code",
            normal,
        )));
        assert!(!super::is_shell_noise_window(&make_win(
            Some("Windows Explorer"),
            "Downloads",
            normal,
        )));
        assert!(super::is_shell_noise_window(&make_win(
            Some("Windows Explorer"),
            "   ",
            normal,
        )));
        assert!(super::is_shell_noise_window(&make_win(
            Some("Logi Overlay"),
            "Overlay",
            normal,
        )));
        assert!(super::is_shell_noise_window(&make_win(
            Some("Dock"),
            "Dock",
            normal,
        )));
        assert!(super::is_shell_noise_window(&make_win(
            Some("gnome-shell"),
            "Shell",
            normal,
        )));
        assert!(super::is_shell_noise_window(&make_win(
            Some("Chrome"),
            "Tooltip",
            Some(Rect {
                x: 0,
                y: 0,
                width: 79,
                height: 100,
            }),
        )));
        assert!(super::is_shell_noise_window(&make_win(
            Some("Chrome"),
            "Tooltip",
            Some(Rect {
                x: 0,
                y: 0,
                width: 100,
                height: 59,
            }),
        )));
        assert!(!super::is_shell_noise_window(&make_win(
            Some("Chrome"),
            "Mini",
            Some(Rect {
                x: 0,
                y: 0,
                width: 80,
                height: 60,
            }),
        )));
        assert!(super::is_shell_noise_window(&make_win(
            Some("gliderun-desktop"),
            "Main",
            normal,
        )));
    }

    #[test]
    fn format_window_display_title_strips_redundant_app_suffix() {
        assert_eq!(
            super::format_window_display_title("Google Chrome", "New Tab - Google Chrome"),
            ("Google Chrome".to_string(), "New Tab".to_string())
        );
        assert_eq!(
            super::format_window_display_title("Notion", "Notes — notion"),
            ("Notion".to_string(), "Notes".to_string())
        );
        assert_eq!(
            super::format_window_display_title("Code", "main.rs | Code"),
            ("Code".to_string(), "main.rs".to_string())
        );
        assert_eq!(
            super::format_window_display_title("Google Chrome", "google chrome"),
            ("Google Chrome".to_string(), String::new())
        );
        assert_eq!(
            super::format_window_display_title("Google Chrome", "Google Chrome - Google Chrome"),
            ("Google Chrome".to_string(), String::new())
        );
    }

    #[test]
    fn normalize_app_name_handles_paths_msix_and_bare_names() {
        assert_eq!(
            super::normalize_app_name(
                r"C:\Program Files\WindowsApps\Microsoft.WindowsNotepad_11.2609.11.0_x64__8wekyb3d8bbwe\Notepad\Notepad.exe"
            ),
            "Notepad"
        );
        assert_eq!(
            super::normalize_app_name(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
            "Google Chrome"
        );
        assert_eq!(
            super::normalize_app_name(r"C:\Program Files\Microsoft VS Code\Code.exe"),
            "VS Code"
        );
        assert_eq!(super::normalize_app_name("Code"), "Code");
        assert_eq!(super::normalize_app_name("/usr/bin/firefox"), "Firefox");
        assert_eq!(super::normalize_app_name("/usr/bin/mytool"), "Mytool");
        assert_eq!(super::normalize_app_name("Logi Overlay"), "Logi Overlay");
        assert_eq!(super::normalize_app_name("iTerm2"), "iTerm2");
        assert_eq!(
            super::normalize_app_name("Microsoft.WindowsNotepad_11.2609.11.0_x64__8wekyb3d8bbwe"),
            "WindowsNotepad"
        );
        assert_eq!(super::normalize_app_name("   "), "");
        assert_eq!(
            super::format_window_display_title(
                r"C:\Program Files\Microsoft VS Code\Code.exe",
                "main.rs - Visual Studio Code"
            ),
            ("VS Code".to_string(), "main.rs".to_string())
        );
        assert_eq!(
            super::format_window_display_title(
                r"C:\Program Files\WindowsApps\Microsoft.WindowsNotepad_11.2609.11.0_x64__8wekyb3d8bbwe\Notepad\Notepad.exe",
                "notes.txt - Notepad"
            ),
            ("Notepad".to_string(), "notes.txt".to_string())
        );
        assert_eq!(
            super::format_window_display_title(
                r"C:\Program Files\Microsoft VS Code\Code.exe",
                "main.rs | Code"
            ),
            ("VS Code".to_string(), "main.rs".to_string())
        );
    }

    #[test]
    fn multi_surface_layout_mixed_dpi_negative_origin_and_cross_surface_drag() {
        let primary = axp_cu::MonitorInfo {
            id: "mon-primary".into(),
            name: "Main 4K".into(),
            is_primary: true,
            geometry: axp_cu::DisplayGeometry {
                origin_x: 0,
                origin_y: 0,
                width_pt: 1920,
                height_pt: 1080,
                physical_origin_x: 0,
                physical_origin_y: 0,
                physical_width: 3840,
                physical_height: 2160,
                scale_factor: 2.0,
                input_space: axp_cu::InputCoordSpace::PhysicalPixels,
            },
        };
        let left = axp_cu::MonitorInfo {
            id: "mon-left".into(),
            name: "Left 1080p".into(),
            is_primary: false,
            geometry: axp_cu::DisplayGeometry {
                origin_x: -1920,
                origin_y: 0,
                width_pt: 1920,
                height_pt: 1080,
                physical_origin_x: -1920,
                physical_origin_y: 0,
                physical_width: 1920,
                physical_height: 1080,
                scale_factor: 1.0,
                input_space: axp_cu::InputCoordSpace::PhysicalPixels,
            },
        };
        let layout = MultiSurfaceLayout {
            entries: vec![
                MultiSurfaceEntry {
                    alias: "display_1".into(),
                    os_id: primary.id.clone(),
                    kind: SurfaceKind::Monitor(primary.clone()),
                    image_width: 1280,
                    image_height: 720,
                    is_active: true,
                },
                MultiSurfaceEntry {
                    alias: "display_2".into(),
                    os_id: left.id.clone(),
                    kind: SurfaceKind::Monitor(left.clone()),
                    image_width: 1024,
                    image_height: 576,
                    is_active: false,
                },
            ],
            coord_space: axp_cu::InputCoordSpace::PhysicalPixels,
        };

        assert_eq!(classify_relative_position(&primary, &left), "Left");
        assert_eq!(
            layout.surface_px_to_desktop(Some("display_1"), 640, 360),
            (1920, 1080)
        );
        assert_eq!(
            layout.surface_px_to_desktop(Some("display_2"), 512, 288),
            (-960, 540)
        );
        assert_eq!(layout.surface_px_to_desktop(Some("2"), 0, 0), (-1920, 0));

        let drag = Action::Drag {
            from_x: 640,
            from_y: 360,
            to_x: 512,
            to_y: 288,
            button: "left".into(),
            duration_ms: 250,
            from_surface: Some("display_1".into()),
            to_surface: Some("display_2".into()),
        };
        let translated_drag = translate_action_from_multi_surface(&layout, drag);
        assert_eq!(
            translated_drag,
            Action::Drag {
                from_x: 1920,
                from_y: 1080,
                to_x: -960,
                to_y: 540,
                button: "left".into(),
                duration_ms: 250,
                from_surface: None,
                to_surface: None,
            }
        );

        let ann = Action::Annotate {
            id: Some("a1".into()),
            shape: crate::action::AnnotationShape::Box,
            x: 100,
            y: 100,
            width: Some(128),
            height: Some(72),
            to_x: Some(512),
            to_y: Some(288),
            label: None,
            step_number: None,
            ttl_ms: None,
            surface: Some("display_1".into()),
            to_surface: Some("display_2".into()),
        };
        let translated_ann = translate_action_from_multi_surface(&layout, ann);
        assert_eq!(
            translated_ann,
            Action::Annotate {
                id: Some("a1".into()),
                shape: crate::action::AnnotationShape::Box,
                x: 300,
                y: 300,
                width: Some(384),
                height: Some(216),
                to_x: Some(-960),
                to_y: Some(540),
                label: None,
                step_number: None,
                ttl_ms: None,
                surface: Some("monitor:mon-primary".into()),
                to_surface: Some("monitor:mon-left".into()),
            }
        );
    }

    #[test]
    fn multi_surface_layout_prefers_frame_display_over_window_bounds() {
        let win = axp_cu::WindowInfo {
            window_id: Some("w1".into()),
            title: "Editor".into(),
            app_name: Some("Code".into()),
            pid: Some(42),
            process_start_time_ms: None,
            bounds: Some(axp_cu::Rect {
                x: 100,
                y: 100,
                width: 800,
                height: 600,
            }),
            coord_space: axp_cu::InputCoordSpace::LogicalPoints,
            focused: true,
        };
        let frame_display = axp_cu::DisplayGeometry {
            origin_x: 80,
            origin_y: 80,
            width_pt: 840,
            height_pt: 640,
            physical_origin_x: 160,
            physical_origin_y: 160,
            physical_width: 1680,
            physical_height: 1280,
            scale_factor: 2.0,
            input_space: axp_cu::InputCoordSpace::LogicalPoints,
        };
        let layout = MultiSurfaceLayout {
            entries: vec![MultiSurfaceEntry {
                alias: "window_1".into(),
                os_id: "w1".into(),
                kind: SurfaceKind::Window {
                    window: win,
                    frame_display: Some(frame_display),
                    monitor_label: Some("Main, Primary".into()),
                },
                image_width: 840,
                image_height: 640,
                is_active: true,
            }],
            coord_space: axp_cu::InputCoordSpace::LogicalPoints,
        };
        assert_eq!(
            layout.surface_px_to_desktop(Some("window_1"), 420, 320),
            (500, 400)
        );
    }
}

/// Kind of surface captured in a [`MultiSurfaceLayout`].
#[derive(Debug, Clone)]
pub enum SurfaceKind {
    Monitor(MonitorInfo),
    Window {
        window: WindowInfo,
        /// Captured `RawFrame.display` geometry when available (prevents macOS `xcap` shadow-padding drift vs `WindowInfo.bounds`).
        frame_display: Option<axp_cu::DisplayGeometry>,
        /// Monitor name/side tag for prompt clarity (e.g. `"HP E222, Left"`).
        monitor_label: Option<String>,
    },
}

/// One captured image surface inside a [`MultiSurfaceLayout`].
#[derive(Debug, Clone)]
pub struct MultiSurfaceEntry {
    pub alias: String,
    pub os_id: String,
    pub kind: SurfaceKind,
    pub image_width: u32,
    pub image_height: u32,
    pub is_active: bool,
}

/// Unified coordinate-mapping layout for multi-monitor (`Foveated`/`FullPerMonitor`) and
/// multi-window (`Windows`) observations. `entries[0]` is always Image 1.
#[derive(Debug, Clone)]
pub struct MultiSurfaceLayout {
    pub entries: Vec<MultiSurfaceEntry>,
    pub coord_space: InputCoordSpace,
}

/// Classifies `other`'s spatial position relative to `anchor` using monitor center deltas.
#[must_use]
pub fn classify_relative_position(anchor: &MonitorInfo, other: &MonitorInfo) -> &'static str {
    let ag = &anchor.geometry;
    let og = &other.geometry;
    let ax = f64::from(ag.origin_x) + f64::from(ag.width_pt.max(1)) * 0.5;
    let ay = f64::from(ag.origin_y) + f64::from(ag.height_pt.max(1)) * 0.5;
    let ox = f64::from(og.origin_x) + f64::from(og.width_pt.max(1)) * 0.5;
    let oy = f64::from(og.origin_y) + f64::from(og.height_pt.max(1)) * 0.5;
    let dx = ox - ax;
    let dy = oy - ay;
    if dx.abs() >= dy.abs() {
        if dx < 0.0 { "Left" } else { "Right" }
    } else if dy < 0.0 {
        "Above"
    } else {
        "Below"
    }
}

impl MultiSurfaceLayout {
    /// Resolves a surface reference (`None` -> `entries[0]`; case-insensitive match on `alias`,
    /// numeric suffix like `"2"`, or `os_id`; fallback `entries[0]`).
    #[must_use]
    pub fn resolve(&self, surface_ref: Option<&str>) -> Option<&MultiSurfaceEntry> {
        let first = self.entries.first()?;
        let Some(raw) = surface_ref.map(str::trim).filter(|s| !s.is_empty()) else {
            return Some(first);
        };
        let lower = raw.to_ascii_lowercase();
        if let Some(found) = self
            .entries
            .iter()
            .find(|e| e.alias.eq_ignore_ascii_case(raw) || e.os_id.eq_ignore_ascii_case(raw))
        {
            return Some(found);
        }
        if let Ok(idx_1based) = lower.parse::<usize>()
            && idx_1based >= 1
            && let Some(found) = self.entries.get(idx_1based - 1)
        {
            return Some(found);
        }
        Some(first)
    }

    /// Resolves `surface_ref` and reports whether an unmatched non-empty ref fell back to `entries[0]`.
    #[must_use]
    pub fn resolve_checked(&self, surface_ref: Option<&str>) -> Option<(&MultiSurfaceEntry, bool)> {
        let first = self.entries.first()?;
        let Some(raw) = surface_ref.map(str::trim).filter(|s| !s.is_empty()) else {
            return Some((first, false));
        };
        let lower = raw.to_ascii_lowercase();
        if let Some(found) = self
            .entries
            .iter()
            .find(|e| e.alias.eq_ignore_ascii_case(raw) || e.os_id.eq_ignore_ascii_case(raw))
        {
            return Some((found, false));
        }
        if let Ok(idx_1based) = lower.parse::<usize>()
            && idx_1based >= 1
            && let Some(found) = self.entries.get(idx_1based - 1)
        {
            return Some((found, false));
        }
        Some((first, true))
    }

    /// Maps image-local pixel coordinates `(x, y)` on `surface_ref` into real desktop input
    /// coordinates matching `self.coord_space`.
    #[must_use]
    pub fn surface_px_to_desktop(&self, surface_ref: Option<&str>, x: i32, y: i32) -> (i32, i32) {
        let Some(entry) = self.resolve(surface_ref) else {
            return (x, y);
        };
        let iw = f64::from(entry.image_width.max(1));
        let ih = f64::from(entry.image_height.max(1));
        let nx = (f64::from(x) / iw).clamp(0.0, 1.0);
        let ny = (f64::from(y) / ih).clamp(0.0, 1.0);
        let map_display = |g: &axp_cu::DisplayGeometry| -> (i32, i32) {
            match self.coord_space {
                InputCoordSpace::PhysicalPixels => {
                    let dx =
                        f64::from(g.physical_origin_x) + nx * f64::from(g.physical_width.max(1));
                    let dy =
                        f64::from(g.physical_origin_y) + ny * f64::from(g.physical_height.max(1));
                    (dx.round() as i32, dy.round() as i32)
                }
                InputCoordSpace::LogicalPoints => {
                    let dx = f64::from(g.origin_x) + nx * f64::from(g.width_pt.max(1));
                    let dy = f64::from(g.origin_y) + ny * f64::from(g.height_pt.max(1));
                    (dx.round() as i32, dy.round() as i32)
                }
            }
        };
        match &entry.kind {
            SurfaceKind::Monitor(mon) => map_display(&mon.geometry),
            SurfaceKind::Window {
                window,
                frame_display,
                ..
            } => {
                if let Some(fd) = frame_display {
                    map_display(fd)
                } else if let Some(b) = window.bounds {
                    let dx = f64::from(b.x) + nx * f64::from(b.width.max(1));
                    let dy = f64::from(b.y) + ny * f64::from(b.height.max(1));
                    (dx.round() as i32, dy.round() as i32)
                } else {
                    (x, y)
                }
            }
        }
    }
}

/// Translates an [`Action`] emitted in per-surface image coordinates into real desktop
/// coordinates and clears `surface` / `from_surface` / `to_surface`.
#[must_use]
pub fn translate_action_from_multi_surface(layout: &MultiSurfaceLayout, action: Action) -> Action {
    match action {
        Action::Click {
            x,
            y,
            button,
            double,
            surface,
        } => {
            let (dx, dy) = layout.surface_px_to_desktop(surface.as_deref(), x, y);
            Action::Click {
                x: dx,
                y: dy,
                button,
                double,
                surface: None,
            }
        }
        Action::Scroll {
            x,
            y,
            clicks,
            surface,
        } => {
            let (dx, dy) = layout.surface_px_to_desktop(surface.as_deref(), x, y);
            Action::Scroll {
                x: dx,
                y: dy,
                clicks,
                surface: None,
            }
        }
        Action::Drag {
            from_x,
            from_y,
            to_x,
            to_y,
            button,
            duration_ms,
            from_surface,
            to_surface,
        } => {
            let (fx, fy) = layout.surface_px_to_desktop(from_surface.as_deref(), from_x, from_y);
            let (tx, ty) = layout.surface_px_to_desktop(to_surface.as_deref(), to_x, to_y);
            Action::Drag {
                from_x: fx,
                from_y: fy,
                to_x: tx,
                to_y: ty,
                button,
                duration_ms,
                from_surface: None,
                to_surface: None,
            }
        }
        Action::Annotate {
            id,
            shape,
            x,
            y,
            width,
            height,
            to_x,
            to_y,
            label,
            step_number,
            ttl_ms,
            surface,
            to_surface,
        } => {
            let src_ref = surface.as_deref();
            let dst_ref = to_surface.as_deref().or(src_ref);
            let mapped_src_surface = layout.resolve(src_ref).and_then(|e| match &e.kind {
                SurfaceKind::Monitor(mon) => Some(format!("monitor:{}", mon.id)),
                _ => None,
            });
            let mapped_dst_surface = if to_x.is_some() || to_y.is_some() {
                layout.resolve(dst_ref).and_then(|e| match &e.kind {
                    SurfaceKind::Monitor(mon) => Some(format!("monitor:{}", mon.id)),
                    _ => None,
                })
            } else {
                None
            };
            let (dx, dy) = layout.surface_px_to_desktop(src_ref, x, y);
            let (mapped_w, mapped_h) = match (width, height) {
                (Some(w), Some(h)) => {
                    let (dx2, dy2) = layout.surface_px_to_desktop(src_ref, x + w, y + h);
                    (Some((dx2 - dx).abs().max(1)), Some((dy2 - dy).abs().max(1)))
                }
                (Some(w), None) => {
                    let (dx2, _) = layout.surface_px_to_desktop(src_ref, x + w, y);
                    (Some((dx2 - dx).abs().max(1)), None)
                }
                (None, Some(h)) => {
                    let (_, dy2) = layout.surface_px_to_desktop(src_ref, x, y + h);
                    (None, Some((dy2 - dy).abs().max(1)))
                }
                (None, None) => (None, None),
            };
            let (mapped_to_x, mapped_to_y) = match (to_x, to_y) {
                (Some(tx), Some(ty)) => {
                    let (mtx, mty) = layout.surface_px_to_desktop(dst_ref, tx, ty);
                    (Some(mtx), Some(mty))
                }
                (Some(tx), None) => {
                    let (mtx, _) = layout.surface_px_to_desktop(dst_ref, tx, y);
                    (Some(mtx), None)
                }
                (None, Some(ty)) => {
                    let (_, mty) = layout.surface_px_to_desktop(dst_ref, x, ty);
                    (None, Some(mty))
                }
                (None, None) => (None, None),
            };
            Action::Annotate {
                id,
                shape,
                x: dx,
                y: dy,
                width: mapped_w,
                height: mapped_h,
                to_x: mapped_to_x,
                to_y: mapped_to_y,
                label,
                step_number,
                ttl_ms,
                surface: mapped_src_surface,
                to_surface: mapped_dst_surface,
            }
        }
        other => other,
    }
}

fn fnv1a_update(hash: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        *hash ^= u64::from(b);
        *hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
}

fn hash_sorted_rects(rects: &[Rect], extra: Option<Rect>, seed: u64) -> u64 {
    let mut all: Vec<(i32, i32, u32, u32)> =
        Vec::with_capacity(rects.len() + usize::from(extra.is_some()));
    if let Some(r) = extra {
        all.push((r.x, r.y, r.width, r.height));
    }
    for r in rects {
        all.push((r.x, r.y, r.width, r.height));
    }
    all.sort_unstable();
    let mut h = seed;
    for (x, y, w, ht) in all {
        fnv1a_update(&mut h, &x.to_le_bytes());
        fnv1a_update(&mut h, &y.to_le_bytes());
        fnv1a_update(&mut h, &w.to_le_bytes());
        fnv1a_update(&mut h, &ht.to_le_bytes());
    }
    h
}

fn hash_focus(
    window_id: Option<&str>,
    focused_node_id: Option<&str>,
    focused_role_or_name: Option<&str>,
) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for part in [window_id, focused_node_id, focused_role_or_name] {
        fnv1a_update(&mut h, &[u8::from(part.is_some())]);
        if let Some(s) = part {
            fnv1a_update(&mut h, s.as_bytes());
            fnv1a_update(&mut h, &[0xff]);
        }
    }
    h
}

/// Perception-owned tracker maintaining monotonic [`ObservationIdentity`] revisions
/// computed from real frame sequence, window, layout, focus, and modal fingerprints.
#[derive(Debug, Clone, Default)]
pub struct ObservationRevisionTracker {
    identity: ObservationIdentity,
    initialized: bool,
    last_frame_seq: u64,
    last_window_id: Option<String>,
    last_window_title: Option<String>,
    last_surface_id: Option<String>,
    last_layout_fp: u64,
    last_focus_fp: u64,
    last_modal_detected: bool,
    last_modal_fp: u64,
}

impl ObservationRevisionTracker {
    /// Returns the most recently computed [`ObservationIdentity`].
    #[must_use]
    pub fn current(&self) -> ObservationIdentity {
        self.identity.clone()
    }

    /// Updates frame and active-window metadata while preserving cached A11y focus/layout/modal
    /// state if the active window ID did not change (clearing them on window change).
    pub fn update_frame_and_window(
        &mut self,
        frame_seq: u64,
        active_window: Option<&WindowInfo>,
        surface_id: Option<&str>,
    ) -> ObservationIdentity {
        let win_id = active_window
            .and_then(|w| w.window_id.as_deref())
            .map(str::to_string);
        if self.initialized && win_id == self.last_window_id {
            let win_title = active_window.map(|w| w.title.clone());
            let surf = surface_id.map(str::to_string);
            let changed = frame_seq != self.last_frame_seq
                || win_title != self.last_window_title
                || surf != self.last_surface_id;
            if changed {
                self.last_frame_seq = frame_seq;
                self.last_window_title = win_title.clone();
                self.last_surface_id = surf.clone();
                self.identity.revision = self.identity.revision.saturating_add(1);
                self.identity.window_title = win_title;
                self.identity.surface_id = surf;
            }
            return self.identity.clone();
        }
        self.update(
            frame_seq,
            active_window,
            surface_id,
            &[],
            None,
            None,
            &[],
            false,
        )
    }

    /// Records the control that has the focus now, without a full accessibility read.
    ///
    /// A later full read that finds the same control leaves the focus revision as it is.
    pub fn observe_focus(
        &mut self,
        active_window: Option<&WindowInfo>,
        focused_node_id: &str,
        focused_role_or_name: &str,
    ) -> ObservationIdentity {
        let win_id = active_window.and_then(|w| w.window_id.as_deref());
        if !self.initialized || win_id != self.last_window_id.as_deref() {
            let surface_id = self.last_surface_id.clone();
            self.update_frame_and_window(self.last_frame_seq, active_window, surface_id.as_deref());
        }
        let focus_fp = hash_focus(win_id, Some(focused_node_id), Some(focused_role_or_name));
        if focus_fp != self.last_focus_fp {
            self.last_focus_fp = focus_fp;
            self.identity.focus_revision = self.identity.focus_revision.saturating_add(1);
            self.identity.revision = self.identity.revision.saturating_add(1);
            self.identity.focused_node_id = Some(focused_node_id.to_string());
        }
        self.identity.clone()
    }

    /// Updates all observation fingerprints and increments only the revisions that changed.
    #[allow(clippy::too_many_arguments)]
    pub fn update(
        &mut self,
        frame_seq: u64,
        active_window: Option<&WindowInfo>,
        surface_id: Option<&str>,
        layout_rects: &[Rect],
        focused_node_id: Option<&str>,
        focused_role_or_name: Option<&str>,
        modal_bounds: &[Rect],
        modal_detected: bool,
    ) -> ObservationIdentity {
        let win_id = active_window
            .and_then(|w| w.window_id.as_deref())
            .map(str::to_string);
        let win_title = active_window.map(|w| w.title.clone());
        let surf = surface_id.map(str::to_string);
        let focused_id = focused_node_id.map(str::to_string);

        let layout_fp = hash_sorted_rects(
            layout_rects,
            active_window.and_then(|w| w.bounds),
            0xcbf2_9ce4_8422_2325u64,
        );
        let focus_fp = hash_focus(win_id.as_deref(), focused_node_id, focused_role_or_name);
        let modal_fp = hash_sorted_rects(
            modal_bounds,
            None,
            if modal_detected {
                0x9e37_79b9_7f4a_7c15u64
            } else {
                0xcbf2_9ce4_8422_2325u64
            },
        );
        let modal_fingerprint = if modal_detected || !modal_bounds.is_empty() {
            Some(modal_fp)
        } else {
            None
        };

        if !self.initialized {
            self.initialized = true;
            self.identity = ObservationIdentity {
                revision: 1,
                window_id: win_id.clone(),
                window_title: win_title.clone(),
                surface_id: surf.clone(),
                layout_revision: 1,
                focus_revision: 1,
                modal_revision: u64::from(modal_detected),
                focused_node_id: focused_id,
                app_generation: None,
                modal_fingerprint,
            };
        } else {
            let frame_changed = frame_seq != self.last_frame_seq;
            let layout_changed = layout_fp != self.last_layout_fp;
            let focus_changed = win_id != self.last_window_id || focus_fp != self.last_focus_fp;
            let modal_changed =
                modal_detected != self.last_modal_detected || modal_fp != self.last_modal_fp;
            let surface_changed = surf != self.last_surface_id;
            let title_changed = win_title != self.last_window_title;

            if layout_changed {
                self.identity.layout_revision = self.identity.layout_revision.saturating_add(1);
            }
            if focus_changed {
                self.identity.focus_revision = self.identity.focus_revision.saturating_add(1);
            }
            if modal_changed {
                self.identity.modal_revision = self.identity.modal_revision.saturating_add(1);
            }
            if frame_changed
                || layout_changed
                || focus_changed
                || modal_changed
                || surface_changed
                || title_changed
            {
                self.identity.revision = self.identity.revision.saturating_add(1);
            }
            self.identity.window_id = win_id.clone();
            self.identity.window_title = win_title.clone();
            self.identity.surface_id = surf.clone();
            self.identity.focused_node_id = focused_id;
            self.identity.modal_fingerprint = modal_fingerprint;
        }

        self.last_frame_seq = frame_seq;
        self.last_window_id = win_id;
        self.last_window_title = win_title;
        self.last_surface_id = surf;
        self.last_layout_fp = layout_fp;
        self.last_focus_fp = focus_fp;
        self.last_modal_detected = modal_detected;
        self.last_modal_fp = modal_fp;
        self.identity.clone()
    }
}

#[cfg(test)]
mod observation_revision_tests {
    use super::*;

    fn win(id: &str, title: &str, bounds: Rect) -> WindowInfo {
        WindowInfo {
            title: title.into(),
            bounds: Some(bounds),
            focused: true,
            coord_space: InputCoordSpace::PhysicalPixels,
            window_id: Some(id.into()),
            app_name: Some("App".into()),
            pid: Some(1),
            process_start_time_ms: None,
        }
    }

    #[test]
    fn a_focus_seen_between_full_reads_is_counted_once() {
        let bounds = Rect {
            x: 0,
            y: 0,
            width: 800,
            height: 600,
        };
        let w = win("w1", "Form", bounds);
        let mut tracker = ObservationRevisionTracker::default();
        let full_read = |t: &mut ObservationRevisionTracker, id: &str, name: &str| {
            t.update(1, Some(&w), None, &[], Some(id), Some(name), &[], false)
                .focus_revision
        };
        let before = full_read(&mut tracker, "email", "field:Email");

        let seen = tracker.observe_focus(Some(&w), "search", "field:Search");
        assert_eq!(seen.focus_revision, before + 1);
        assert_eq!(seen.focused_node_id.as_deref(), Some("search"));

        // A full read that finds the same control must not look like another focus move.
        let same = full_read(&mut tracker, "search", "field:Search");
        assert_eq!(same, seen.focus_revision);
        let moved = full_read(&mut tracker, "chat", "field:Chat");
        assert_eq!(moved, seen.focus_revision + 1);
    }

    #[test]
    fn tracker_keeps_revisions_stable_and_tracks_focus_modal_and_layout() {
        let mut tracker = ObservationRevisionTracker::default();
        let w = win(
            "w1",
            "Editor",
            Rect {
                x: 0,
                y: 0,
                width: 800,
                height: 600,
            },
        );
        let btn = Rect {
            x: 10,
            y: 10,
            width: 100,
            height: 30,
        };

        let id1 = tracker.update(
            1,
            Some(&w),
            Some("d1"),
            &[btn],
            Some("n1"),
            Some("btn"),
            &[],
            false,
        );
        assert_eq!(id1.revision, 1);
        assert_eq!(id1.layout_revision, 1);
        assert_eq!(id1.focus_revision, 1);
        assert_eq!(id1.modal_revision, 0);
        assert_eq!(id1.modal_fingerprint, None);

        // Unchanged screen keeps identical revisions.
        let id2 = tracker.update(
            1,
            Some(&w),
            Some("d1"),
            &[btn],
            Some("n1"),
            Some("btn"),
            &[],
            false,
        );
        assert_eq!(id2, id1);

        // Two focus moves inside the same window increment focus_revision twice.
        let id3 = tracker.update(
            1,
            Some(&w),
            Some("d1"),
            &[btn],
            Some("n2"),
            Some("input"),
            &[],
            false,
        );
        assert_eq!(id3.focus_revision, id1.focus_revision + 1);
        assert_eq!(id3.layout_revision, id1.layout_revision);
        assert_eq!(id3.revision, id1.revision + 1);

        let id4 = tracker.update(
            1,
            Some(&w),
            Some("d1"),
            &[btn],
            Some("n3"),
            Some("save"),
            &[],
            false,
        );
        assert_eq!(id4.focus_revision, id1.focus_revision + 2);
        assert_eq!(id4.revision, id1.revision + 2);

        // Modal appears, then replaced by another modal -> modal_revision increments both times.
        let m1 = Rect {
            x: 100,
            y: 100,
            width: 200,
            height: 150,
        };
        let m2 = Rect {
            x: 120,
            y: 120,
            width: 260,
            height: 180,
        };
        let id5 = tracker.update(
            1,
            Some(&w),
            Some("d1"),
            &[btn],
            Some("n3"),
            Some("save"),
            &[m1],
            true,
        );
        assert_eq!(id5.modal_revision, id4.modal_revision + 1);
        assert!(id5.modal_fingerprint.is_some());

        let id6 = tracker.update(
            1,
            Some(&w),
            Some("d1"),
            &[btn],
            Some("n3"),
            Some("save"),
            &[m2],
            true,
        );
        assert_eq!(id6.modal_revision, id5.modal_revision + 1);
        assert_ne!(id6.modal_fingerprint, id5.modal_fingerprint);

        // Layout change increments layout_revision without bumping focus_revision or modal_revision.
        let btn_moved = Rect {
            x: 40,
            y: 20,
            width: 100,
            height: 30,
        };
        let id7 = tracker.update(
            1,
            Some(&w),
            Some("d1"),
            &[btn_moved],
            Some("n3"),
            Some("save"),
            &[m2],
            true,
        );
        assert_eq!(id7.layout_revision, id6.layout_revision + 1);
        assert_eq!(id7.focus_revision, id6.focus_revision);
        assert_eq!(id7.modal_revision, id6.modal_revision);
    }
}
