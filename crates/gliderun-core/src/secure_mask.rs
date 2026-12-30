//! Secure-field detection, frame pixel masking, a11y redaction, and remote-provider classification.

use axp_cu::{A11yNode, A11ySnapshot, DisplayGeometry, PixelFormat, RawFrame, Rect, WindowInfo};

use crate::config::{ProviderApi, ProvidersConfig};
use crate::perception::CompositeMonitorLayout;
use crate::provider::ProviderSpec;

const SECURE_ROLES: &[&str] = &[
    "password",
    "passwordtext",
    "password-text",
    "securetextfield",
    "axsecuretextfield",
    "secret",
];

const EDITABLE_ROLES: &[&str] = &["textfield", "textbox", "edit", "combobox"];

const SENSITIVE_NAME_TOKENS: &[&str] = &[
    "password",
    "passcode",
    "passphrase",
    "pin",
    "secret",
    "api key",
    "apikey",
    "access token",
    "cvv",
    "cvc",
    "ssn",
    "otp",
    "2fa",
    "seed phrase",
    "recovery key",
];

fn is_word_char(b: u8) -> bool {
    b.is_ascii_alphanumeric()
}

fn contains_word_boundary_token(haystack_lower: &str, token: &str) -> bool {
    let hb = haystack_lower.as_bytes();
    let tb = token.as_bytes();
    if tb.is_empty() || tb.len() > hb.len() {
        return false;
    }
    let mut start = 0;
    while start + tb.len() <= hb.len() {
        if let Some(rel) = haystack_lower[start..].find(token) {
            let idx = start + rel;
            let end = idx + tb.len();
            let left_ok = idx == 0 || !is_word_char(hb[idx - 1]);
            let right_ok = end == hb.len() || !is_word_char(hb[end]);
            if left_ok && right_ok {
                return true;
            }
            start = idx + 1;
        } else {
            break;
        }
    }
    false
}

/// Decision returned by [`evaluate_truncation_fail_closed`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TruncationDecision {
    AllowWithMasking,
    FailClosed(&'static str),
}

/// Inputs used to decide whether a frame may be sent when A11y is unavailable or truncated.
#[derive(Debug, Clone, Copy)]
pub struct TruncationContext<'a> {
    pub raw_a11y_present: bool,
    pub raw_a11y_truncated: bool,
    pub cdp_inspected: bool,
    pub focused_probe_ok: bool,
    pub focused_node: Option<&'a A11yNode>,
    pub active_window_title: Option<&'a str>,
    pub active_window_app: Option<&'a str>,
    pub active_window_safe_for_degraded_a11y: bool,
}

const SENSITIVE_SUBSTRINGS: &[&str] = &[".env", "id_rsa", "id_ed25519", "2fa", "mfa", "api_key"];

const SENSITIVE_WORD_TOKENS: &[&str] = &[
    // Vaults / OS auth apps
    "1password",
    "bitwarden",
    "keepass",
    "lastpass",
    "dashlane",
    "enpass",
    "proton pass",
    "protonpass",
    "nordpass",
    "authy",
    "keychain",
    "credential manager",
    "windows security",
    "creduibroker",
    "ssh-askpass",
    "uac",
    "consent",
    "authenticator",
    "vault",
    // Auth / payment titles
    "sign in",
    "signin",
    "log in",
    "login",
    "authenticate",
    "two-factor",
    "passkey",
    "password",
    "reset password",
    "checkout",
    "payment",
    "credit card",
    "seed phrase",
    "recovery phrase",
    // Secret editor/terminal titles
    "credentials",
    "private key",
    "api key",
    "access token",
    "api token",
];

const UNSAFE_DEGRADED_A11Y_APP_TOKENS: &[&str] = &[
    // Browsers
    "chrome",
    "msedge",
    "edge",
    "firefox",
    "brave",
    "safari",
    "arc",
    "opera",
    "vivaldi",
    "chromium",
    "webview",
    // Terminals
    "terminal",
    "windowsterminal",
    "wt",
    "powershell",
    "pwsh",
    "cmd",
    "iterm",
    "kitty",
    "alacritty",
    "wezterm",
    "konsole",
    "gnome-terminal",
    "bash",
    "zsh",
    "ssh",
];

pub(crate) fn contains_sensitive_surface_token(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    if SENSITIVE_SUBSTRINGS.iter().any(|t| lower.contains(t)) {
        return true;
    }
    SENSITIVE_WORD_TOKENS
        .iter()
        .any(|t| contains_word_boundary_token(&lower, t))
}

/// Returns `true` only when `active_win` is known, does not match any sensitive surface token,
/// and is neither a browser nor a terminal.
#[must_use]
pub fn is_active_window_safe_for_degraded_a11y(active_win: Option<&WindowInfo>) -> bool {
    let Some(win) = active_win else {
        return false;
    };
    let Some(app) = win
        .app_name
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    else {
        return false;
    };
    if contains_sensitive_surface_token(&win.title) || contains_sensitive_surface_token(app) {
        return false;
    }
    let app_lower = app.to_ascii_lowercase();
    let title_lower = win.title.to_ascii_lowercase();
    !UNSAFE_DEGRADED_A11Y_APP_TOKENS.iter().any(|t| {
        contains_word_boundary_token(&app_lower, t) || contains_word_boundary_token(&title_lower, t)
    })
}

/// Evaluates whether a frame should be withheld (fail-closed) when the A11y tree is missing
/// or truncated. Rules run in strict priority order.
#[must_use]
pub fn evaluate_truncation_fail_closed(ctx: &TruncationContext<'_>) -> TruncationDecision {
    if ctx.focused_node.is_some_and(is_secure_a11y_node) && !ctx.raw_a11y_present {
        return TruncationDecision::FailClosed("focused_sensitive_field");
    }
    if !ctx.raw_a11y_present {
        if ctx.focused_probe_ok
            && ctx.focused_node.is_some()
            && ctx.active_window_safe_for_degraded_a11y
        {
            return TruncationDecision::AllowWithMasking;
        }
        return TruncationDecision::FailClosed("a11y_unavailable_fail_closed");
    }
    if !ctx.raw_a11y_truncated {
        return TruncationDecision::AllowWithMasking;
    }
    // Check unbounded focused secret BEFORE trusting cdp_inspected.
    if ctx
        .focused_node
        .is_some_and(|n| is_secure_a11y_node(n) && node_rect(n).is_none())
    {
        return TruncationDecision::FailClosed("a11y_truncated_focused_secret_unbounded");
    }
    if ctx.cdp_inspected {
        return TruncationDecision::AllowWithMasking;
    }
    if !ctx.focused_probe_ok {
        return TruncationDecision::FailClosed("a11y_truncated_focus_probe_failed");
    }
    let sensitive_window = ctx
        .active_window_title
        .is_some_and(contains_sensitive_surface_token)
        || ctx
            .active_window_app
            .is_some_and(contains_sensitive_surface_token);
    let sensitive_focus = ctx.focused_node.is_some_and(|n| {
        contains_sensitive_surface_token(&n.name)
            || contains_sensitive_surface_token(&n.role)
            || contains_sensitive_surface_token(&n.text)
    });
    if sensitive_window || sensitive_focus {
        return TruncationDecision::FailClosed("a11y_truncated_sensitive_surface_fail_closed");
    }
    TruncationDecision::AllowWithMasking
}

/// Returns `true` when `role` or `name` (never `text`) indicates a secure input field.
#[must_use]
pub fn is_secure_role_or_name(role: &str, name: &str, editable: bool) -> bool {
    let role_lower = role.trim().to_ascii_lowercase();
    if SECURE_ROLES.contains(&role_lower.as_str()) {
        return true;
    }
    let is_editable = editable || EDITABLE_ROLES.contains(&role_lower.as_str());
    if !is_editable {
        return false;
    }
    let name_lower = name.trim().to_ascii_lowercase();
    if name_lower.is_empty() {
        return false;
    }
    SENSITIVE_NAME_TOKENS
        .iter()
        .any(|tok| contains_word_boundary_token(&name_lower, tok))
}

/// Returns `true` when `node` represents a secure input field.
#[must_use]
pub fn is_secure_a11y_node(node: &A11yNode) -> bool {
    is_secure_role_or_name(&node.role, &node.name, node.editable)
}

/// Returns `true` when any secure field is present in `focused`, `raw_a11y`, or `cdp_secure_rects`.
#[must_use]
pub fn has_any_secure_field(
    focused: Option<&A11yNode>,
    raw_a11y: Option<&A11ySnapshot>,
    cdp_secure_rects: &[Rect],
) -> bool {
    if !cdp_secure_rects.is_empty() {
        return true;
    }
    if focused.is_some_and(is_secure_a11y_node) {
        return true;
    }
    if let Some(snap) = raw_a11y
        && snap.nodes.iter().any(is_secure_a11y_node)
    {
        return true;
    }
    false
}

fn valid_rect(r: Rect) -> Option<Rect> {
    if r.width > 0 && r.height > 0 {
        Some(r)
    } else {
        None
    }
}

fn node_rect(node: &A11yNode) -> Option<Rect> {
    if node.w > 0 && node.h > 0 {
        Some(Rect {
            x: node.x,
            y: node.y,
            width: node.w as u32,
            height: node.h as u32,
        })
    } else {
        None
    }
}

fn clamp_rect_to_frame(
    x0: i64,
    y0: i64,
    x1: i64,
    y1: i64,
    frame_dims: Option<(u32, u32)>,
) -> Option<Rect> {
    let (cx0, cy0, cx1, cy1) = if let Some((fw, fh)) = frame_dims {
        let fw = i64::from(fw);
        let fh = i64::from(fh);
        (
            x0.clamp(0, fw),
            y0.clamp(0, fh),
            x1.clamp(0, fw),
            y1.clamp(0, fh),
        )
    } else {
        (x0, y0, x1, y1)
    };
    if cx1 <= cx0 || cy1 <= cy0 {
        return None;
    }
    Some(Rect {
        x: cx0 as i32,
        y: cy0 as i32,
        width: (cx1 - cx0) as u32,
        height: (cy1 - cy0) as u32,
    })
}

fn scale_logical_rect_to_px(
    r: Rect,
    display: Option<&DisplayGeometry>,
    frame_dims: Option<(u32, u32)>,
) -> Option<Rect> {
    if r.width == 0 || r.height == 0 {
        return None;
    }
    let (x0, y0, x1, y1) = match display {
        Some(d) if d.input_space == axp_cu::InputCoordSpace::LogicalPoints => {
            let s = f64::from(d.scale_factor);
            let scale = if s.is_finite() && s > 0.0 { s } else { 1.0 };
            let rx = (f64::from(r.x) - f64::from(d.origin_x)) * scale;
            let ry = (f64::from(r.y) - f64::from(d.origin_y)) * scale;
            let rw = (f64::from(r.width) * scale).max(1.0);
            let rh = (f64::from(r.height) * scale).max(1.0);
            let x0 = rx.round() as i64;
            let y0 = ry.round() as i64;
            (x0, y0, x0 + rw.round() as i64, y0 + rh.round() as i64)
        }
        Some(d) => {
            let x0 = i64::from(r.x) - i64::from(d.physical_origin_x);
            let y0 = i64::from(r.y) - i64::from(d.physical_origin_y);
            (x0, y0, x0 + i64::from(r.width), y0 + i64::from(r.height))
        }
        None => (
            i64::from(r.x),
            i64::from(r.y),
            i64::from(r.x) + i64::from(r.width),
            i64::from(r.y) + i64::from(r.height),
        ),
    };
    clamp_rect_to_frame(x0, y0, x1, y1, frame_dims)
}

/// Collects pixel-space bounding rects of all secure fields across a11y and CDP sources.
#[must_use]
pub fn collect_secure_rects_px(
    focused: Option<&A11yNode>,
    raw_a11y: Option<&A11ySnapshot>,
    cdp_secure_rects: &[Rect],
    display: Option<&DisplayGeometry>,
    frame_dims: Option<(u32, u32)>,
) -> Vec<Rect> {
    let mut out = Vec::new();
    if let Some(node) = focused
        && is_secure_a11y_node(node)
        && let Some(r) = node_rect(node)
        && let Some(px) = scale_logical_rect_to_px(r, display, frame_dims)
    {
        out.push(px);
    }
    if let Some(snap) = raw_a11y {
        for node in &snap.nodes {
            if is_secure_a11y_node(node)
                && let Some(r) = node_rect(node)
                && let Some(px) = scale_logical_rect_to_px(r, display, frame_dims)
            {
                out.push(px);
            }
        }
    }
    for &r in cdp_secure_rects {
        if let Some(v) = valid_rect(r) {
            let (ox, oy) = display
                .map(|d| {
                    (
                        i64::from(d.physical_origin_x),
                        i64::from(d.physical_origin_y),
                    )
                })
                .unwrap_or((0, 0));
            let x0 = i64::from(v.x) - ox;
            let y0 = i64::from(v.y) - oy;
            if let Some(px) = clamp_rect_to_frame(
                x0,
                y0,
                x0 + i64::from(v.width),
                y0 + i64::from(v.height),
                frame_dims,
            ) {
                out.push(px);
            }
        }
    }
    out
}

/// Collects composite-pixel-space bounding rects of all secure fields across `focused` and `a11y`.
#[must_use]
pub fn collect_secure_rects_composite(
    layout: &CompositeMonitorLayout,
    focused: Option<&A11yNode>,
    a11y: Option<&A11ySnapshot>,
) -> Vec<Rect> {
    let mut out = Vec::new();
    if let Some(node) = focused
        && is_secure_a11y_node(node)
        && let Some(r) = node_rect(node)
    {
        out.extend(layout.desktop_a11y_rect_to_composite_rects(
            r.x,
            r.y,
            r.width as i32,
            r.height as i32,
        ));
    }
    if let Some(snap) = a11y {
        for node in &snap.nodes {
            if is_secure_a11y_node(node)
                && let Some(r) = node_rect(node)
            {
                out.extend(layout.desktop_a11y_rect_to_composite_rects(
                    r.x,
                    r.y,
                    r.width as i32,
                    r.height as i32,
                ));
            }
        }
    }
    out
}

/// Normalized pixel rectangle clamped to frame bounds for non-mutating masking.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClampedMaskRect {
    pub x0: usize,
    pub y0: usize,
    pub x1: usize,
    pub y1: usize,
}

/// Pre-clamped set of sensitive pixel rectangles applied without mutating a shared [`RawFrame`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MaskedFrameOverlay {
    rects: Vec<ClampedMaskRect>,
}

impl MaskedFrameOverlay {
    /// Expands `rects_px` by `padding_px` and clamps each rectangle to `(frame_width, frame_height)`.
    #[must_use]
    pub fn from_rects(
        frame_width: u32,
        frame_height: u32,
        rects_px: &[Rect],
        padding_px: u32,
    ) -> Self {
        if rects_px.is_empty() || frame_width == 0 || frame_height == 0 {
            return Self { rects: Vec::new() };
        }
        let pad = padding_px as i64;
        let fw = frame_width as i64;
        let fh = frame_height as i64;
        let mut rects = Vec::with_capacity(rects_px.len());
        for r in rects_px {
            if r.width == 0 || r.height == 0 {
                continue;
            }
            let x0 = ((r.x as i64).saturating_sub(pad)).clamp(0, fw) as usize;
            let y0 = ((r.y as i64).saturating_sub(pad)).clamp(0, fh) as usize;
            let x1 = ((r.x as i64)
                .saturating_add(r.width as i64)
                .saturating_add(pad))
            .clamp(0, fw) as usize;
            let y1 = ((r.y as i64)
                .saturating_add(r.height as i64)
                .saturating_add(pad))
            .clamp(0, fh) as usize;
            if x1 > x0 && y1 > y0 {
                rects.push(ClampedMaskRect { x0, y0, x1, y1 });
            }
        }
        Self { rects }
    }

    /// Returns `true` when no effective mask rectangles overlap the frame.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.rects.is_empty()
    }

    /// Returns the number of effective clamped mask rectangles.
    #[must_use]
    pub fn rect_count(&self) -> usize {
        self.rects.len()
    }

    /// Returns `true` when pixel `(x, y)` lies inside any clamped mask rectangle.
    #[must_use]
    pub fn is_pixel_masked(&self, x: u32, y: u32) -> bool {
        let px = x as usize;
        let py = y as usize;
        self.rects
            .iter()
            .any(|r| px >= r.x0 && px < r.x1 && py >= r.y0 && py < r.y1)
    }

    /// Applies this overlay in-place on `frame`, returning the number of rects applied.
    pub fn apply_in_place(&self, frame: &mut RawFrame) -> usize {
        if self.rects.is_empty() || frame.width == 0 || frame.height == 0 {
            return 0;
        }
        let bpp: usize = match frame.format {
            PixelFormat::Rgba8 | PixelFormat::Bgra8 => 4,
            PixelFormat::Rgb8 => 3,
        };
        let row_stride = (frame.width as usize).saturating_mul(bpp);
        let buf_len = frame.bytes.len();
        let fw = frame.width as usize;
        let fh = frame.height as usize;
        let mut masked = 0usize;

        for r in &self.rects {
            let x0 = r.x0.min(fw);
            let x1 = r.x1.min(fw);
            let y0 = r.y0.min(fh);
            let y1 = r.y1.min(fh);
            if x1 <= x0 || y1 <= y0 {
                continue;
            }
            for y in y0..y1 {
                let row_start = y.saturating_mul(row_stride);
                let px_start = row_start.saturating_add(x0.saturating_mul(bpp));
                let px_end = row_start.saturating_add(x1.saturating_mul(bpp));
                if px_start >= buf_len {
                    break;
                }
                let clamped_end = px_end.min(buf_len);
                if bpp == 4 {
                    let mut i = px_start;
                    while i + 4 <= clamped_end {
                        frame.bytes[i] = 0;
                        frame.bytes[i + 1] = 0;
                        frame.bytes[i + 2] = 0;
                        frame.bytes[i + 3] = 255;
                        i += 4;
                    }
                } else {
                    frame.bytes[px_start..clamped_end].fill(0);
                }
            }
            masked += 1;
        }
        masked
    }

    /// Returns a borrowed view of `frame` when empty, or clones once and masks when non-empty.
    #[must_use]
    pub fn mask_cow<'a>(&self, frame: &'a RawFrame) -> std::borrow::Cow<'a, RawFrame> {
        if self.rects.is_empty() {
            return std::borrow::Cow::Borrowed(frame);
        }
        let mut owned = frame.clone();
        let _ = self.apply_in_place(&mut owned);
        std::borrow::Cow::Owned(owned)
    }

    /// Returns `Arc::clone(frame)` when empty, or clones once and masks into a new `Arc`.
    #[must_use]
    pub fn mask_arc(&self, frame: &std::sync::Arc<RawFrame>) -> std::sync::Arc<RawFrame> {
        if self.rects.is_empty() {
            return std::sync::Arc::clone(frame);
        }
        let mut owned = frame.as_ref().clone();
        let _ = self.apply_in_place(&mut owned);
        std::sync::Arc::new(owned)
    }

    /// Encodes `frame` to a resized JPEG with this overlay applied.
    ///
    /// Performs zero clones of `frame` when the overlay is empty. When non-empty and the buffer
    /// matches `width * height * bpp`, converts straight to RGB8 (25% smaller than RGBA8), masks
    /// the RGB8 buffer in place, and encodes via [`axp_cu::encode_resized_jpeg`].
    pub fn encode_resized_jpeg(
        &self,
        frame: &RawFrame,
        max_width: u32,
        quality: u8,
    ) -> axp_cu::CuResult<axp_cu::EncodedImage> {
        if self.rects.is_empty() {
            return axp_cu::encode_resized_jpeg(frame, max_width, quality);
        }
        let bpp: usize = match frame.format {
            PixelFormat::Rgba8 | PixelFormat::Bgra8 => 4,
            PixelFormat::Rgb8 => 3,
        };
        let expected_len = (frame.width as usize)
            .saturating_mul(frame.height as usize)
            .saturating_mul(bpp);
        if frame.bytes.len() == expected_len {
            let mut rgb =
                axp_cu::convert_to_rgb8(&frame.bytes, frame.width, frame.height, frame.format)?;
            let row_stride = (frame.width as usize).saturating_mul(3);
            let fw = frame.width as usize;
            let fh = frame.height as usize;
            for r in &self.rects {
                let x0 = r.x0.min(fw);
                let x1 = r.x1.min(fw);
                let y0 = r.y0.min(fh);
                let y1 = r.y1.min(fh);
                if x1 <= x0 || y1 <= y0 {
                    continue;
                }
                for y in y0..y1 {
                    let row_start = y.saturating_mul(row_stride);
                    let px_start = row_start.saturating_add(x0.saturating_mul(3));
                    let px_end = row_start
                        .saturating_add(x1.saturating_mul(3))
                        .min(rgb.len());
                    if px_start < px_end {
                        rgb[px_start..px_end].fill(0);
                    }
                }
            }
            let masked_rgb = RawFrame {
                bytes: rgb,
                width: frame.width,
                height: frame.height,
                format: PixelFormat::Rgb8,
                display: frame.display,
            };
            return axp_cu::encode_resized_jpeg(&masked_rgb, max_width, quality);
        }
        let cow = self.mask_cow(frame);
        axp_cu::encode_resized_jpeg(cow.as_ref(), max_width, quality)
    }
}

/// Non-mutating copy-on-write masking helper: borrows `frame` with zero allocation when no
/// mask rectangle overlaps the frame.
#[must_use]
pub fn mask_raw_frame_cow<'a>(
    frame: &'a RawFrame,
    rects_px: &[Rect],
    padding_px: u32,
) -> std::borrow::Cow<'a, RawFrame> {
    MaskedFrameOverlay::from_rects(frame.width, frame.height, rects_px, padding_px).mask_cow(frame)
}

/// Zero-copy `Arc` masking helper: returns `Arc::clone(frame)` when no mask rectangle overlaps
/// the frame.
#[must_use]
pub fn mask_raw_frame_arc(
    frame: &std::sync::Arc<RawFrame>,
    rects_px: &[Rect],
    padding_px: u32,
) -> std::sync::Arc<RawFrame> {
    MaskedFrameOverlay::from_rects(frame.width, frame.height, rects_px, padding_px).mask_arc(frame)
}

/// Encodes `frame` to a resized JPEG with `rects_px` masked without mutating `frame`.
pub fn encode_masked_resized_jpeg(
    frame: &RawFrame,
    rects_px: &[Rect],
    padding_px: u32,
    max_width: u32,
    quality: u8,
) -> axp_cu::CuResult<axp_cu::EncodedImage> {
    MaskedFrameOverlay::from_rects(frame.width, frame.height, rects_px, padding_px)
        .encode_resized_jpeg(frame, max_width, quality)
}

/// Fail-closed variant of [`encode_masked_resized_jpeg`] that checks
/// [`evaluate_truncation_fail_closed`] before encoding.
pub fn encode_masked_resized_jpeg_fail_closed(
    frame: &RawFrame,
    rects_px: &[Rect],
    padding_px: u32,
    max_width: u32,
    quality: u8,
    truncation: &TruncationContext<'_>,
) -> Result<axp_cu::EncodedImage, &'static str> {
    if let TruncationDecision::FailClosed(reason) = evaluate_truncation_fail_closed(truncation) {
        return Err(reason);
    }
    encode_masked_resized_jpeg(frame, rects_px, padding_px, max_width, quality)
        .map_err(|_| "jpeg_encode_failed")
}

/// Masks `rects_px` (expanded by `padding_px`) in-place on `frame` with solid dark pixels.
///
/// Supports `Rgba8`, `Bgra8`, and `Rgb8` with saturating bounds checks and zero panics on
/// truncated buffers. Returns the number of rects applied.
pub fn mask_raw_frame_rects(frame: &mut RawFrame, rects_px: &[Rect], padding_px: u32) -> usize {
    MaskedFrameOverlay::from_rects(frame.width, frame.height, rects_px, padding_px)
        .apply_in_place(frame)
}

/// Replaces `node.text` with `"[REDACTED]"` on all secure nodes in `snap`.
/// Returns the number of redacted nodes.
pub fn redact_secure_a11y_snapshot(snap: &mut A11ySnapshot) -> usize {
    let mut count = 0usize;
    for node in &mut snap.nodes {
        if is_secure_a11y_node(node) && node.text != "[REDACTED]" {
            node.text = "[REDACTED]".to_string();
            count += 1;
        }
    }
    count
}

fn is_loopback_url(url: &str) -> bool {
    let trimmed = url.trim();
    let Some(rest) = trimmed
        .strip_prefix("http://")
        .or_else(|| trimmed.strip_prefix("https://"))
    else {
        return false;
    };
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    if authority.is_empty() || authority.contains('@') {
        return false;
    }
    let host = if let Some(after_bracket) = authority.strip_prefix('[') {
        let Some(end) = after_bracket.find(']') else {
            return false;
        };
        let inner = &after_bracket[..end];
        let trailing = &after_bracket[end + 1..];
        if !trailing.is_empty() && !trailing.starts_with(':') {
            return false;
        }
        inner
    } else {
        authority.split(':').next().unwrap_or("")
    };
    matches!(
        host.to_ascii_lowercase().as_str(),
        "127.0.0.1" | "localhost" | "::1"
    )
}

fn canonical_provider_id(raw: &str) -> &str {
    match raw {
        "local" => "ollama",
        "fake" => "demo",
        other => other,
    }
}

/// Returns `true` when frames sent to `spec` may leave the local machine.
#[must_use]
pub fn is_remote_provider(spec: &ProviderSpec, providers_cfg: Option<&ProvidersConfig>) -> bool {
    let raw_lower = spec.provider.trim().to_ascii_lowercase();
    let canonical = canonical_provider_id(&raw_lower);

    if let Some(cfg) = providers_cfg {
        let matched = cfg
            .providers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(&raw_lower))
            .or_else(|| {
                cfg.providers
                    .iter()
                    .find(|(k, _)| k.eq_ignore_ascii_case(canonical))
            });
        if let Some((_, entry)) = matched {
            if matches!(entry.api, ProviderApi::Codex) {
                return true;
            }
            return !is_loopback_url(&entry.endpoint_url);
        }
    }

    match canonical {
        "demo" | "dev-scripted" => false,
        "ollama" => match std::env::var("OLLAMA_HOST") {
            Ok(val) if !val.trim().is_empty() => !is_loopback_host_or_url(&val),
            _ => false,
        },
        "blazr" => match std::env::var("BLAZR_HOST") {
            Ok(val) if !val.trim().is_empty() => !is_loopback_host_or_url(&val),
            _ => false,
        },
        _ => true,
    }
}

fn is_loopback_host_or_url(raw: &str) -> bool {
    let trimmed = raw.trim();
    if trimmed.contains("://") {
        is_loopback_url(trimmed)
    } else {
        is_loopback_url(&format!("http://{trimmed}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::CustomProviderEntry;

    fn node(role: &str, name: &str, text: &str, editable: bool, bounds: Rect) -> A11yNode {
        A11yNode {
            role: role.into(),
            name: name.into(),
            text: text.into(),
            x: bounds.x,
            y: bounds.y,
            w: bounds.width as i32,
            h: bounds.height as i32,
            editable,
            focused: false,
        }
    }

    #[test]
    fn secure_role_and_word_boundary_matching() {
        assert!(is_secure_role_or_name("password", "", false));
        assert!(is_secure_role_or_name("AXSecureTextField", "", false));
        assert!(is_secure_role_or_name("textbox", "Enter API key", true));
        assert!(is_secure_role_or_name("edit", "2FA code", false));
        assert!(is_secure_role_or_name("textfield", "PIN", false));
        assert!(is_secure_role_or_name("textfield", "Recovery key", false));
        // Non-false-positives.
        assert!(!is_secure_role_or_name("textbox", "Pinned notes", true));
        assert!(!is_secure_role_or_name("textbox", "Spinner", true));
        assert!(!is_secure_role_or_name("textbox", "Hotspot", true));
        assert!(!is_secure_role_or_name("label", "password", false));
    }

    #[test]
    fn mask_raw_frame_cow_and_arc_are_zero_copy_when_empty() {
        let raw = RawFrame {
            width: 8,
            height: 8,
            format: PixelFormat::Rgba8,
            bytes: vec![120u8; 8 * 8 * 4],
            display: None,
        };
        let cow = mask_raw_frame_cow(&raw, &[], 4);
        assert!(matches!(cow, std::borrow::Cow::Borrowed(_)));

        let offscreen = [Rect {
            x: 100,
            y: 100,
            width: 20,
            height: 20,
        }];
        let cow_off = mask_raw_frame_cow(&raw, &offscreen, 2);
        assert!(matches!(cow_off, std::borrow::Cow::Borrowed(_)));

        let arc = std::sync::Arc::new(raw);
        let arc_empty = mask_raw_frame_arc(&arc, &[], 4);
        assert!(std::sync::Arc::ptr_eq(&arc, &arc_empty));

        let rect = [Rect {
            x: 2,
            y: 2,
            width: 2,
            height: 2,
        }];
        let arc_masked = mask_raw_frame_arc(&arc, &rect, 0);
        assert!(!std::sync::Arc::ptr_eq(&arc, &arc_masked));
        assert_eq!(arc.bytes[2 * 8 * 4 + 2 * 4], 120);
        assert_eq!(arc_masked.bytes[2 * 8 * 4 + 2 * 4], 0);
        assert_eq!(arc_masked.bytes[2 * 8 * 4 + 2 * 4 + 3], 255);
    }

    #[test]
    fn encode_masked_resized_jpeg_matches_in_place_and_fails_closed_on_truncated_a11y() {
        let raw = RawFrame {
            width: 16,
            height: 16,
            format: PixelFormat::Rgba8,
            bytes: vec![200u8; 16 * 16 * 4],
            display: None,
        };
        let rects = [Rect {
            x: 4,
            y: 4,
            width: 6,
            height: 6,
        }];
        let mut inplace = raw.clone();
        assert_eq!(mask_raw_frame_rects(&mut inplace, &rects, 1), 1);

        let expected = axp_cu::encode_resized_jpeg(&inplace, 16, 80).expect("encode inplace");
        let actual = encode_masked_resized_jpeg(&raw, &rects, 1, 16, 80).expect("encode masked");
        assert_eq!(actual.bytes, expected.bytes);
        // Original frame remains untouched.
        assert_eq!(raw.bytes[4 * 16 * 4 + 4 * 4], 200);

        let empty_masked = encode_masked_resized_jpeg(&raw, &[], 1, 16, 80).expect("encode empty");
        let direct = axp_cu::encode_resized_jpeg(&raw, 16, 80).expect("encode direct");
        assert_eq!(empty_masked.bytes, direct.bytes);

        let err = encode_masked_resized_jpeg_fail_closed(
            &raw,
            &rects,
            1,
            16,
            80,
            &TruncationContext {
                raw_a11y_present: true,
                raw_a11y_truncated: true,
                cdp_inspected: false,
                focused_probe_ok: false,
                focused_node: None,
                active_window_title: None,
                active_window_app: None,
                active_window_safe_for_degraded_a11y: false,
            },
        );
        assert!(err.is_err(), "truncated a11y must fail closed");
    }

    #[test]
    fn mask_raw_frame_rects_rgba_bgra_rgb_and_truncated() {
        let rect = Rect {
            x: 1,
            y: 1,
            width: 2,
            height: 2,
        };
        for fmt in [PixelFormat::Rgba8, PixelFormat::Bgra8, PixelFormat::Rgb8] {
            let bpp = if matches!(fmt, PixelFormat::Rgb8) {
                3
            } else {
                4
            };
            let mut frame = RawFrame {
                width: 4,
                height: 4,
                format: fmt,
                bytes: vec![200; 4 * 4 * bpp],
                display: None,
            };
            assert_eq!(mask_raw_frame_rects(&mut frame, &[rect], 0), 1);
            let idx = (4 + 1) * bpp;
            assert_eq!(frame.bytes[idx], 0);
            assert_eq!(frame.bytes[idx + 1], 0);
            assert_eq!(frame.bytes[idx + 2], 0);
            if bpp == 4 {
                assert_eq!(frame.bytes[idx + 3], 255);
            }
            // Outside pixel unchanged.
            assert_eq!(frame.bytes[0], 200);
        }

        // Truncated buffer must not panic.
        let mut truncated = RawFrame {
            width: 100,
            height: 100,
            format: PixelFormat::Rgba8,
            bytes: vec![123; 10],
            display: None,
        };
        assert_eq!(mask_raw_frame_rects(&mut truncated, &[rect], 8), 1);
    }

    #[test]
    fn redact_secure_a11y_snapshot_redacts_only_secure_nodes() {
        let b = Rect {
            x: 0,
            y: 0,
            width: 100,
            height: 30,
        };
        let mut snap = A11ySnapshot {
            nodes: vec![
                node("password", "Password", "hunter2", true, b),
                node("textbox", "Pinned notes", "password in note text", true, b),
            ],
            truncated: false,
        };
        let count = redact_secure_a11y_snapshot(&mut snap);
        assert_eq!(count, 1);
        assert_eq!(snap.nodes[0].text, "[REDACTED]");
        assert_eq!(snap.nodes[1].text, "password in note text");
    }

    #[test]
    fn is_remote_provider_checks_overrides_and_defaults() {
        let demo = ProviderSpec {
            provider: "demo".into(),
            model: None,
        };
        let fake = ProviderSpec {
            provider: "fake".into(),
            model: None,
        };
        let cloud = ProviderSpec {
            provider: "openai".into(),
            model: None,
        };
        assert!(!is_remote_provider(&demo, None));
        assert!(!is_remote_provider(&fake, None));
        assert!(is_remote_provider(&cloud, None));

        let mut cfg = ProvidersConfig::default();
        cfg.providers.insert(
            "local".into(),
            CustomProviderEntry {
                api: ProviderApi::OpenaiCompatible,
                endpoint_url: "https://remote.example.com/v1".into(),
                default_model: "m".into(),
                api_key_env: None,
                thinking: None,
                binary_path: None,
                codex_home: None,
            },
        );
        let local = ProviderSpec {
            provider: "local".into(),
            model: None,
        };
        assert!(is_remote_provider(&local, Some(&cfg)));
        assert!(is_loopback_url("http://127.0.0.1:11434/v1"));
        assert!(is_loopback_url("http://[::1]:11434/v1"));
        assert!(!is_loopback_url("http://localhost.evil.com/v1"));
        assert!(!is_loopback_url("http://user@127.0.0.1:11434/v1"));
    }

    #[test]
    fn collect_secure_rects_px_subtracts_nonzero_window_origin() {
        let display = DisplayGeometry {
            origin_x: 300,
            origin_y: 200,
            width_pt: 800,
            height_pt: 600,
            scale_factor: 1.0,
            physical_origin_x: 300,
            physical_origin_y: 200,
            physical_width: 800,
            physical_height: 600,
            input_space: axp_cu::InputCoordSpace::LogicalPoints,
        };
        let pw_node = A11yNode {
            role: "Password".into(),
            name: "Password".into(),
            text: String::new(),
            x: 350,
            y: 260,
            w: 120,
            h: 24,
            editable: true,
            focused: false,
        };
        let rects = collect_secure_rects_px(
            Some(&pw_node),
            None,
            &[Rect {
                x: 400,
                y: 300,
                width: 80,
                height: 20,
            }],
            Some(&display),
            Some((800, 600)),
        );
        assert_eq!(rects.len(), 2);
        assert_eq!(
            rects[0],
            Rect {
                x: 50,
                y: 60,
                width: 120,
                height: 24,
            }
        );
        assert_eq!(
            rects[1],
            Rect {
                x: 100,
                y: 100,
                width: 80,
                height: 20,
            }
        );
    }

    #[test]
    fn evaluate_truncation_fail_closed_rules() {
        let bounded_pw = node(
            "password",
            "Password",
            "",
            true,
            Rect {
                x: 10,
                y: 10,
                width: 100,
                height: 24,
            },
        );
        let unbounded_pw = node(
            "password",
            "Password",
            "",
            true,
            Rect {
                x: 0,
                y: 0,
                width: 0,
                height: 0,
            },
        );

        // Chrome New Tab truncated -> AllowWithMasking.
        assert_eq!(
            evaluate_truncation_fail_closed(&TruncationContext {
                raw_a11y_present: true,
                raw_a11y_truncated: true,
                cdp_inspected: false,
                focused_probe_ok: true,
                focused_node: None,
                active_window_title: Some("New Tab - Google Chrome"),
                active_window_app: Some("Google Chrome"),
                active_window_safe_for_degraded_a11y: false,
            }),
            TruncationDecision::AllowWithMasking
        );

        // Chrome "Sign in - Google Accounts" truncated without CDP -> FailClosed.
        assert_eq!(
            evaluate_truncation_fail_closed(&TruncationContext {
                raw_a11y_present: true,
                raw_a11y_truncated: true,
                cdp_inspected: false,
                focused_probe_ok: true,
                focused_node: None,
                active_window_title: Some("Sign in - Google Accounts"),
                active_window_app: Some("Google Chrome"),
                active_window_safe_for_degraded_a11y: false,
            }),
            TruncationDecision::FailClosed("a11y_truncated_sensitive_surface_fail_closed")
        );

        // Chrome "Sign in" truncated WITH cdp_inspected=true -> AllowWithMasking.
        assert_eq!(
            evaluate_truncation_fail_closed(&TruncationContext {
                raw_a11y_present: true,
                raw_a11y_truncated: true,
                cdp_inspected: true,
                focused_probe_ok: true,
                focused_node: Some(&bounded_pw),
                active_window_title: Some("Sign in - Google Accounts"),
                active_window_app: Some("Google Chrome"),
                active_window_safe_for_degraded_a11y: false,
            }),
            TruncationDecision::AllowWithMasking
        );

        // Unbounded focused password WITH cdp_inspected=true -> FailClosed (Rule 3 before Rule 4).
        assert_eq!(
            evaluate_truncation_fail_closed(&TruncationContext {
                raw_a11y_present: true,
                raw_a11y_truncated: true,
                cdp_inspected: true,
                focused_probe_ok: true,
                focused_node: Some(&unbounded_pw),
                active_window_title: Some("New Tab - Google Chrome"),
                active_window_app: Some("Google Chrome"),
                active_window_safe_for_degraded_a11y: false,
            }),
            TruncationDecision::FailClosed("a11y_truncated_focused_secret_unbounded")
        );

        // VS Code .env truncated -> FailClosed.
        assert_eq!(
            evaluate_truncation_fail_closed(&TruncationContext {
                raw_a11y_present: true,
                raw_a11y_truncated: true,
                cdp_inspected: false,
                focused_probe_ok: true,
                focused_node: None,
                active_window_title: Some(".env - gliderun - Visual Studio Code"),
                active_window_app: Some("Code"),
                active_window_safe_for_degraded_a11y: false,
            }),
            TruncationDecision::FailClosed("a11y_truncated_sensitive_surface_fail_closed")
        );

        // 1Password / Windows Security truncated -> FailClosed.
        assert_eq!(
            evaluate_truncation_fail_closed(&TruncationContext {
                raw_a11y_present: true,
                raw_a11y_truncated: true,
                cdp_inspected: false,
                focused_probe_ok: true,
                focused_node: None,
                active_window_title: Some("Vault"),
                active_window_app: Some("1Password"),
                active_window_safe_for_degraded_a11y: false,
            }),
            TruncationDecision::FailClosed("a11y_truncated_sensitive_surface_fail_closed")
        );
        assert_eq!(
            evaluate_truncation_fail_closed(&TruncationContext {
                raw_a11y_present: true,
                raw_a11y_truncated: true,
                cdp_inspected: false,
                focused_probe_ok: true,
                focused_node: None,
                active_window_title: Some("Windows Security"),
                active_window_app: Some("CredentialUIBroker"),
                active_window_safe_for_degraded_a11y: false,
            }),
            TruncationDecision::FailClosed("a11y_truncated_sensitive_surface_fail_closed")
        );

        // focused_probe_ok=false truncated -> FailClosed.
        assert_eq!(
            evaluate_truncation_fail_closed(&TruncationContext {
                raw_a11y_present: true,
                raw_a11y_truncated: true,
                cdp_inspected: false,
                focused_probe_ok: false,
                focused_node: None,
                active_window_title: Some("New Tab - Google Chrome"),
                active_window_app: Some("Google Chrome"),
                active_window_safe_for_degraded_a11y: false,
            }),
            TruncationDecision::FailClosed("a11y_truncated_focus_probe_failed")
        );
    }

    #[test]
    fn degraded_a11y_unavailable_fail_closed_matrix() {
        let safe_node = A11yNode {
            role: "button".into(),
            name: "Equals".into(),
            text: String::new(),
            x: 10,
            y: 10,
            w: 40,
            h: 40,
            editable: false,
            focused: true,
        };
        let pw_node = A11yNode {
            role: "password".into(),
            name: "Password".into(),
            text: String::new(),
            x: 10,
            y: 10,
            w: 120,
            h: 24,
            editable: true,
            focused: true,
        };
        let make_win = |app: &str, title: &str| WindowInfo {
            window_id: Some("w1".into()),
            app_name: Some(app.into()),
            title: title.into(),
            bounds: None,
            pid: None,
            focused: true,
            coord_space: axp_cu::InputCoordSpace::PhysicalPixels,
            process_start_time_ms: None,
        };

        // focused_node: None (Ok(None)) -> FailClosed.
        assert_eq!(
            evaluate_truncation_fail_closed(&TruncationContext {
                raw_a11y_present: false,
                raw_a11y_truncated: false,
                cdp_inspected: false,
                focused_probe_ok: true,
                focused_node: None,
                active_window_title: Some("Calculator"),
                active_window_app: Some("Calculator"),
                active_window_safe_for_degraded_a11y: is_active_window_safe_for_degraded_a11y(
                    Some(&make_win("Calculator", "Calculator"))
                ),
            }),
            TruncationDecision::FailClosed("a11y_unavailable_fail_closed")
        );

        // Browser -> FailClosed.
        let chrome = make_win("Google Chrome", "GitHub");
        assert_eq!(
            evaluate_truncation_fail_closed(&TruncationContext {
                raw_a11y_present: false,
                raw_a11y_truncated: false,
                cdp_inspected: false,
                focused_probe_ok: true,
                focused_node: Some(&safe_node),
                active_window_title: Some(&chrome.title),
                active_window_app: chrome.app_name.as_deref(),
                active_window_safe_for_degraded_a11y: is_active_window_safe_for_degraded_a11y(
                    Some(&chrome)
                ),
            }),
            TruncationDecision::FailClosed("a11y_unavailable_fail_closed")
        );

        // Missing app_name -> FailClosed.
        let no_app = WindowInfo {
            window_id: Some("w1".into()),
            app_name: None,
            title: "Calculator".into(),
            bounds: None,
            pid: None,
            focused: true,
            coord_space: axp_cu::InputCoordSpace::PhysicalPixels,
            process_start_time_ms: None,
        };
        assert!(!is_active_window_safe_for_degraded_a11y(Some(&no_app)));

        // Empty/whitespace app_name -> FailClosed.
        let empty_app = make_win("", "Calculator");
        assert!(!is_active_window_safe_for_degraded_a11y(Some(&empty_app)));

        // Browser/terminal token in title -> FailClosed.
        let title_browser = make_win("App", "Google Chrome - Docs");
        assert!(!is_active_window_safe_for_degraded_a11y(Some(
            &title_browser
        )));
        let title_term = make_win("App", "PowerShell");
        assert!(!is_active_window_safe_for_degraded_a11y(Some(&title_term)));
        // Terminal -> FailClosed.
        let wt = make_win("WindowsTerminal", "PowerShell");
        assert_eq!(
            evaluate_truncation_fail_closed(&TruncationContext {
                raw_a11y_present: false,
                raw_a11y_truncated: false,
                cdp_inspected: false,
                focused_probe_ok: true,
                focused_node: Some(&safe_node),
                active_window_title: Some(&wt.title),
                active_window_app: wt.app_name.as_deref(),
                active_window_safe_for_degraded_a11y: is_active_window_safe_for_degraded_a11y(
                    Some(&wt)
                ),
            }),
            TruncationDecision::FailClosed("a11y_unavailable_fail_closed")
        );

        // 1Password / UAC / None active window -> FailClosed.
        let one_pw = make_win("1Password", "1Password");
        assert!(!is_active_window_safe_for_degraded_a11y(Some(&one_pw)));
        let uac = make_win("consent.exe", "User Account Control - UAC");
        assert!(!is_active_window_safe_for_degraded_a11y(Some(&uac)));
        assert!(!is_active_window_safe_for_degraded_a11y(None));

        // Password node on Calculator -> FailClosed("focused_sensitive_field").
        let calc = make_win("Calculator", "Calculator");
        assert_eq!(
            evaluate_truncation_fail_closed(&TruncationContext {
                raw_a11y_present: false,
                raw_a11y_truncated: false,
                cdp_inspected: false,
                focused_probe_ok: true,
                focused_node: Some(&pw_node),
                active_window_title: Some(&calc.title),
                active_window_app: calc.app_name.as_deref(),
                active_window_safe_for_degraded_a11y: is_active_window_safe_for_degraded_a11y(
                    Some(&calc)
                ),
            }),
            TruncationDecision::FailClosed("focused_sensitive_field")
        );

        // Safe non-sensitive node on Calculator / Program Manager -> AllowWithMasking.
        let desktop = make_win("explorer.exe", "Program Manager");
        assert_eq!(
            evaluate_truncation_fail_closed(&TruncationContext {
                raw_a11y_present: false,
                raw_a11y_truncated: false,
                cdp_inspected: false,
                focused_probe_ok: true,
                focused_node: Some(&safe_node),
                active_window_title: Some(&calc.title),
                active_window_app: calc.app_name.as_deref(),
                active_window_safe_for_degraded_a11y: is_active_window_safe_for_degraded_a11y(
                    Some(&calc)
                ),
            }),
            TruncationDecision::AllowWithMasking
        );
        assert_eq!(
            evaluate_truncation_fail_closed(&TruncationContext {
                raw_a11y_present: false,
                raw_a11y_truncated: false,
                cdp_inspected: false,
                focused_probe_ok: true,
                focused_node: Some(&safe_node),
                active_window_title: Some(&desktop.title),
                active_window_app: desktop.app_name.as_deref(),
                active_window_safe_for_degraded_a11y: is_active_window_safe_for_degraded_a11y(
                    Some(&desktop)
                ),
            }),
            TruncationDecision::AllowWithMasking
        );
    }

    #[test]
    fn collect_secure_rects_composite_masks_monitor_two_password_field() {
        let make_mon = |id: &str, ox: i32, primary: bool| axp_cu::MonitorInfo {
            id: id.to_string(),
            name: id.to_string(),
            is_primary: primary,
            geometry: DisplayGeometry {
                origin_x: ox,
                origin_y: 0,
                width_pt: 1920,
                height_pt: 1080,
                scale_factor: 1.0,
                physical_origin_x: ox,
                physical_origin_y: 0,
                physical_width: 1920,
                physical_height: 1080,
                input_space: axp_cu::InputCoordSpace::PhysicalPixels,
            },
        };
        let blank = RawFrame {
            bytes: vec![0u8; 16 * 9 * 4],
            width: 16,
            height: 9,
            format: PixelFormat::Rgba8,
            display: None,
        };
        let (_comp, layout) = crate::perception::stitch_monitors(
            &[
                (make_mon("m1", 0, true), blank.clone()),
                (make_mon("m2", 1920, false), blank),
            ],
            2560,
        )
        .unwrap();
        let pw = node(
            "password",
            "Password",
            "secret",
            true,
            Rect {
                x: 2400,
                y: 540,
                width: 300,
                height: 60,
            },
        );
        let rects = collect_secure_rects_composite(&layout, Some(&pw), None);
        assert_eq!(rects.len(), 1);
        assert!(
            rects[0].x >= 1280,
            "expected right half of 2560w canvas, got {}",
            rects[0].x
        );
        assert_eq!(rects[0].x, 1600);
        assert_eq!(rects[0].y, 360);
        assert_eq!(rects[0].width, 200);
        assert_eq!(rects[0].height, 40);
    }
}
