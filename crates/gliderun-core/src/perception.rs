use axp_cu::reactive::{
    ActionCandidate, BoundingBox, RegionKind, SceneConfig, SceneInput, analyze_scene,
};
use axp_cu::{
    A11ySnapshot, CompactA11ySnapshot, CoordSpace, DisplayGeometry, InputCoordSpace, LumaGrid,
    RawFrame, WindowInfo,
};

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

#[cfg(test)]
mod tests {
    use super::*;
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
}
