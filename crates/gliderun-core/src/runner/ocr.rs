//! OCR engine loading and dirty-rect partial-reuse OCR caching helpers.

use std::sync::Arc;

use axp_cu::RawFrame;
use axp_cu::reactive::{
    ActionCandidate, CandidateAction, OcrEngine, QppOcrConfig, QppOcrEngine, QppOcrTier,
};

pub(super) fn has_ocr_det_model(dir: &std::path::Path) -> bool {
    dir.is_dir()
        && (dir.join("tiny/det.onnx").is_file()
            || dir.join("small/det.onnx").is_file()
            || dir.join("det.onnx").is_file())
}

pub fn default_ocr_models_dir() -> Option<std::path::PathBuf> {
    let mut candidates: Vec<std::path::PathBuf> = Vec::new();
    for var in ["AXP_CU_OCR_MODELS_DIR", "GLIDERUN_OCR_MODELS_DIR"] {
        if let Ok(val) = std::env::var(var) {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                candidates.push(std::path::PathBuf::from(trimmed));
            }
        }
    }
    #[cfg(windows)]
    if let Ok(local_app_data) = std::env::var("LOCALAPPDATA") {
        let trimmed = local_app_data.trim();
        if !trimmed.is_empty() {
            candidates.push(
                std::path::PathBuf::from(trimmed)
                    .join("gliderun")
                    .join("ocr"),
            );
        }
    }
    #[cfg(windows)]
    let home_var = std::env::var("HOME").or_else(|_| std::env::var("USERPROFILE"));
    #[cfg(not(windows))]
    let home_var = std::env::var("HOME");
    if let Ok(home) = home_var {
        let trimmed = home.trim();
        if !trimmed.is_empty() {
            let home_path = std::path::PathBuf::from(trimmed);
            #[cfg(not(windows))]
            candidates.push(home_path.join(".local/share/gliderun/ocr"));
            candidates.push(home_path.join(".cache/qppocr"));
            candidates.push(home_path.join(".local/share/axp-cu/ocr"));
        }
    }
    candidates.into_iter().find(|p| has_ocr_det_model(p))
}

/// Loads the default local [`OcrEngine`] from environment/standard model directories.
pub fn load_default_ocr_engine() -> Option<Arc<dyn OcrEngine>> {
    default_ocr_engine_from_env()
}

pub(super) fn default_ocr_engine_from_env() -> Option<Arc<dyn OcrEngine>> {
    let path = default_ocr_models_dir()?;
    let tier = if !path.join("tiny/det.onnx").is_file() && path.join("small/det.onnx").is_file() {
        QppOcrTier::Small
    } else {
        QppOcrTier::Tiny
    };
    let cfg = QppOcrConfig {
        models_dir: path,
        tier,
        ..QppOcrConfig::default()
    };
    QppOcrEngine::new(cfg)
        .ok()
        .map(|e| Arc::new(e) as Arc<dyn OcrEngine>)
}

pub(super) fn crop_raw_frame_dirty_rect(
    frame: &RawFrame,
    rect: &axp_cu::DirtyRect,
) -> Option<RawFrame> {
    if rect.width == 0 || rect.height == 0 || frame.width == 0 || frame.height == 0 {
        return None;
    }
    let x0 = rect.x.min(frame.width);
    let y0 = rect.y.min(frame.height);
    let x1 = rect.x.saturating_add(rect.width).min(frame.width);
    let y1 = rect.y.saturating_add(rect.height).min(frame.height);
    let cw = x1.saturating_sub(x0);
    let ch = y1.saturating_sub(y0);
    if cw == 0 || ch == 0 {
        return None;
    }
    let bpp: usize = match frame.format {
        axp_cu::PixelFormat::Rgba8 | axp_cu::PixelFormat::Bgra8 => 4,
        axp_cu::PixelFormat::Rgb8 => 3,
    };
    let src_stride = (frame.width as usize).saturating_mul(bpp);
    let dst_stride = (cw as usize).saturating_mul(bpp);
    let mut bytes = Vec::with_capacity(dst_stride.saturating_mul(ch as usize));
    for row in y0..y1 {
        let start = (row as usize)
            .saturating_mul(src_stride)
            .saturating_add((x0 as usize).saturating_mul(bpp));
        let end = start.saturating_add(dst_stride);
        if end > frame.bytes.len() {
            return None;
        }
        bytes.extend_from_slice(&frame.bytes[start..end]);
    }
    Some(RawFrame {
        bytes,
        width: cw,
        height: ch,
        format: frame.format,
        display: frame.display,
    })
}

pub(super) fn shift_ocr_candidate(cand: &mut ActionCandidate, dx: f32, dy: f32) {
    if let Some(bb) = cand.bbox.as_mut() {
        bb.x += dx;
        bb.y += dy;
    }
    if let CandidateAction::Click { x, y } = &mut cand.action {
        *x += dx;
        *y += dy;
    }
}

pub(super) fn apply_display_origin(
    mut visual: Vec<ActionCandidate>,
    display: Option<&axp_cu::DisplayGeometry>,
) -> Vec<ActionCandidate> {
    let Some(d) = display else {
        return visual;
    };
    let ox = d.physical_origin_x as f32;
    let oy = d.physical_origin_y as f32;
    if ox == 0.0 && oy == 0.0 {
        return visual;
    }
    for cand in &mut visual {
        shift_ocr_candidate(cand, ox, oy);
    }
    visual
}

/// Runs OCR using `cache` keyed by `(frame_hash, window_id)`.
///
/// Entries inside `cache` are stored in frame-local physical pixels so [`axp_cu::DirtyRect`]
/// intersection stays exact on multi-monitor and negative-origin HiDPI displays. Output
/// candidates are offset by `frame.display`'s physical origin, matching
/// [`axp_cu::reactive::candidates_from_ocr`] and [`axp_cu::reactive::extract_and_merge_ocr`].
pub(super) async fn run_cached_ocr(
    cache: &std::sync::Mutex<crate::perception::OcrResultCache>,
    ocr: &dyn OcrEngine,
    frame: &RawFrame,
    primary_candidates: Vec<ActionCandidate>,
    frame_hash: u64,
    window_id: Option<&str>,
    dirty_rects: &[axp_cu::DirtyRect],
) -> Vec<ActionCandidate> {
    let frame_dims = (frame.width, frame.height);
    let lookup = cache.lock().unwrap_or_else(|e| e.into_inner()).lookup(
        frame_hash,
        window_id,
        frame_dims,
        dirty_rects,
    );
    let local_visual = match lookup {
        crate::perception::OcrCacheLookup::ExactHit(cached_visual) => cached_visual,
        crate::perception::OcrCacheLookup::PartialReuse {
            retained_candidates,
            dirty_rects,
        } => {
            let mut fresh_visual = Vec::new();
            for (ri, rect) in dirty_rects.iter().enumerate() {
                let Some(crop) = crop_raw_frame_dirty_rect(frame, rect) else {
                    continue;
                };
                if let Ok(boxes) = ocr.extract_boxes(&crop).await {
                    for (ci, mut cand) in axp_cu::reactive::candidates_from_ocr(&boxes, None)
                        .into_iter()
                        .enumerate()
                    {
                        cand.id = format!("ocr:d{ri}:{ci}");
                        shift_ocr_candidate(&mut cand, rect.x as f32, rect.y as f32);
                        fresh_visual.push(cand);
                    }
                }
            }
            cache
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .merge_and_store(
                    frame_hash,
                    window_id.map(str::to_string),
                    frame_dims,
                    retained_candidates,
                    fresh_visual,
                    &dirty_rects,
                )
        }
        crate::perception::OcrCacheLookup::Miss => {
            let Ok(boxes) = ocr.extract_boxes(frame).await else {
                return primary_candidates;
            };
            let visual = axp_cu::reactive::candidates_from_ocr(&boxes, None);
            cache.lock().unwrap_or_else(|e| e.into_inner()).store(
                frame_hash,
                window_id.map(str::to_string),
                frame_dims,
                visual.clone(),
            );
            visual
        }
    };
    let display_visual = apply_display_origin(local_visual, frame.display.as_ref());
    axp_cu::reactive::merge_candidates(primary_candidates, display_visual, 0.5)
}
