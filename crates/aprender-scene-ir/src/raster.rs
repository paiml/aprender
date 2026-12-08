//! `SimdSwRaster`, an allocation-free scalar reference rasterizer (it has no SIMD code yet), the
//! ACES Narkowicz tone mapper, premultiplied `over_linear`, and QA helpers (`roi_ssim`,
//! `worst_tile_ssim_64`, NaN/Inf check).

use crate::color::quantize_srgb_dithered_u8;
use crate::packet::{Rect2d, RgbaLinear};
use crate::safety::SceneBudget;

/// Premultiplied linear alpha composite (`src over dst`).
#[inline]
pub fn over_linear(dst: RgbaLinear, src: RgbaLinear) -> RgbaLinear {
    let inv_a = 1.0 - src.a.clamp(0.0, 1.0);
    RgbaLinear {
        r: src.r + dst.r * inv_a,
        g: src.g + dst.g * inv_a,
        b: src.b + dst.b * inv_a,
        a: src.a + dst.a * inv_a,
    }
}

/// ACES Filmic tone mapping curve (Narkowicz 2016) for a single linear HDR channel.
///
/// `+inf` saturates to `1.0`; `NaN` and values `<= 0.0` map to `0.0`. Inputs `>= 1e5`
/// return `1.0` directly: the clamped curve already equals `1.0` for every `x >= 7.25`
/// (`0.08x^2 - 0.56x - 0.14 >= 0`), and the shortcut keeps `x * x` from overflowing. Run
/// [`SimdSwRaster::check_finite_hdr`] before tone mapping to detect non-finite input.
#[inline]
pub fn aces_narkowicz(x: f32) -> f32 {
    if x.is_nan() || x <= 0.0 {
        return 0.0;
    }
    if x >= 1e5 {
        return 1.0;
    }
    let num = x * (2.51 * x + 0.03);
    let den = x * (2.43 * x + 0.59) + 0.14;
    (num / den).clamp(0.0, 1.0)
}

/// Apply ACES Filmic tone mapping (Narkowicz 2016) to linear HDR `[r, g, b]`.
#[inline]
pub fn aces_narkowicz_rgb(rgb: [f32; 3]) -> [f32; 3] {
    [
        aces_narkowicz(rgb[0]),
        aces_narkowicz(rgb[1]),
        aces_narkowicz(rgb[2]),
    ]
}

/// Pre-allocated linear RGBA framebuffer view with zero heap allocations.
#[derive(Debug)]
pub struct FrameTarget<'a> {
    width: u32,
    height: u32,
    pixels: &'a mut [RgbaLinear],
}

impl<'a> FrameTarget<'a> {
    /// Wrap a caller-owned pixel buffer of at least `width * height` elements.
    ///
    /// Returns `None` if the buffer is short or [`SceneBudget::validate_resolution`] refuses
    /// the frame.
    pub fn new(width: u32, height: u32, pixels: &'a mut [RgbaLinear]) -> Option<Self> {
        let bytes_per_pixel = u32::try_from(core::mem::size_of::<RgbaLinear>()).ok()?;
        SceneBudget::validate_resolution(width, height, bytes_per_pixel).ok()?;
        let len = usize::try_from(width)
            .ok()?
            .checked_mul(usize::try_from(height).ok()?)?;
        if pixels.len() < len {
            return None;
        }
        Some(Self {
            width,
            height,
            pixels: &mut pixels[..len],
        })
    }

    /// Framebuffer width in pixels.
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// Framebuffer height in pixels.
    pub const fn height(&self) -> u32 {
        self.height
    }

    /// Borrow immutable linear pixels.
    pub fn pixels(&self) -> &[RgbaLinear] {
        self.pixels
    }

    /// Borrow mutable linear pixels.
    pub fn pixels_mut(&mut self) -> &mut [RgbaLinear] {
        self.pixels
    }
}

/// Stateless, allocation-free scalar reference rasterizer and QA verifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SimdSwRaster;

impl SimdSwRaster {
    /// Fill the entire `FrameTarget` with a uniform linear color.
    pub fn clear(target: &mut FrameTarget<'_>, color: RgbaLinear) {
        for px in target.pixels.iter_mut() {
            *px = color;
        }
    }

    /// Stage B: apply ACES Filmic Narkowicz tone mapping in-place to Stage A HDR pixels.
    pub fn apply_aces_stage_b(target: &mut FrameTarget<'_>) {
        for px in target.pixels.iter_mut() {
            let mapped = aces_narkowicz_rgb([px.r, px.g, px.b]);
            px.r = mapped[0];
            px.g = mapped[1];
            px.b = mapped[2];
        }
    }

    /// Stage C: composite a premultiplied linear 2D rectangle post-tone-map.
    ///
    /// Covers pixel columns `floor(x) .. floor(x + w)` and rows `floor(y) .. floor(y + h)`,
    /// clipped to the frame. Non-finite or empty rectangles draw nothing.
    pub fn fill_rect_linear(target: &mut FrameTarget<'_>, rect: Rect2d, color: RgbaLinear) {
        if !rect.x.is_finite()
            || !rect.y.is_finite()
            || !rect.w.is_finite()
            || !rect.h.is_finite()
            || rect.w <= 0.0
            || rect.h <= 0.0
        {
            return;
        }
        let x0 = (rect.x.max(0.0) as u32).min(target.width);
        let y0 = (rect.y.max(0.0) as u32).min(target.height);
        let x1 = (rect.right().max(0.0) as u32).min(target.width);
        let y1 = (rect.bottom().max(0.0) as u32).min(target.height);

        let w = target.width as usize;
        for y in y0..y1 {
            let row = (y as usize) * w;
            for x in x0..x1 {
                let idx = row + (x as usize);
                target.pixels[idx] = over_linear(target.pixels[idx], color);
            }
        }
    }

    /// Resolve linear framebuffer to 8-bit sRGB RGBA with deterministic spatial IGN dithering.
    ///
    /// The framebuffer holds premultiplied color (see [`over_linear`]); the output is
    /// straight (non-premultiplied) alpha, as canvas `ImageData` and PNG expect. Each color
    /// channel is divided by alpha before the sRGB transfer, and a pixel whose alpha is
    /// `0.0` or non-finite resolves to `(0, 0, 0, 0)`.
    ///
    /// Returns `false` if `out.len() < width * height * 4`.
    pub fn resolve_to_rgba_u8(target: &FrameTarget<'_>, out: &mut [u8]) -> bool {
        let expected = target.pixels.len().saturating_mul(4);
        if out.len() < expected {
            return false;
        }
        let w = target.width as usize;
        for y in 0..target.height {
            let row = (y as usize) * w;
            for x in 0..target.width {
                let idx = row + (x as usize);
                let px = target.pixels[idx];
                let o = idx * 4;
                let a = if px.a.is_finite() {
                    px.a.clamp(0.0, 1.0)
                } else {
                    0.0
                };
                if a <= 0.0 {
                    out[o..o + 4].fill(0);
                    continue;
                }
                let inv_a = 1.0 / a;
                out[o] = quantize_srgb_dithered_u8(px.r * inv_a, x, y);
                out[o + 1] = quantize_srgb_dithered_u8(px.g * inv_a, x, y);
                out[o + 2] = quantize_srgb_dithered_u8(px.b * inv_a, x, y);
                out[o + 3] = (a * 255.0 + 0.5) as u8;
            }
        }
        true
    }

    /// Scan HDR framebuffer for `NaN` or `Inf` fireflies; returns `Err(pixel_index)` on first hit.
    pub fn check_finite_hdr(target: &FrameTarget<'_>) -> Result<(), usize> {
        for (idx, px) in target.pixels.iter().enumerate() {
            if !px.r.is_finite() || !px.g.is_finite() || !px.b.is_finite() || !px.a.is_finite() {
                return Err(idx);
            }
        }
        Ok(())
    }
}

/// Compute BT.709 luma in `[0.0, 255.0]` from an 8-bit RGBA pixel.
#[inline]
fn rgba_luma(rgba: &[u8], offset: usize) -> f64 {
    0.2126 * f64::from(rgba[offset])
        + 0.7152 * f64::from(rgba[offset + 1])
        + 0.0722 * f64::from(rgba[offset + 2])
}

/// SSIM window edge in pixels.
const SSIM_WIN: u32 = 8;
/// SSIM window stride in pixels.
const SSIM_STRIDE: u32 = 4;

/// Mean luminance SSIM (Wang et al. 2004) between two RGBA8 frames over an axis-aligned ROI.
///
/// Luma is BT.709 on the 8-bit values. SSIM is computed in uniform (not Gaussian) `8x8`
/// windows placed at stride 4 inside the ROI; the last window in each row and column is
/// aligned to the ROI edge so every ROI pixel is covered, and an ROI narrower or shorter than
/// 8 px uses one window of its own size along that axis. The result is the mean over windows.
///
/// The ROI covers columns `floor(x) .. floor(x + w)` and rows `floor(y) .. floor(y + h)`,
/// clipped to the frame. Returns `0.0` if a buffer is undersized, the ROI is non-finite, or
/// the clipped ROI is empty.
pub fn roi_ssim(a: &[u8], b: &[u8], width: u32, height: u32, roi: Rect2d) -> f64 {
    let Some((x0, y0, x1, y1)) = ssim_roi_bounds(a, b, width, height, roi) else {
        return 0.0;
    };
    let ww = (x1 - x0).min(SSIM_WIN);
    let wh = (y1 - y0).min(SSIM_WIN);

    let mut total = 0.0_f64;
    let mut windows = 0_u64;
    let mut sy = Some(y0);
    while let Some(y) = sy {
        let mut sx = Some(x0);
        while let Some(x) = sx {
            total += window_ssim(a, b, width, x, y, ww, wh);
            windows += 1;
            sx = next_window(x, ww, x1);
        }
        sy = next_window(y, wh, y1);
    }
    (total / windows as f64).clamp(-1.0, 1.0)
}

/// The clipped ROI `(x0, y0, x1, y1)`, or `None` if a buffer is undersized, the ROI is
/// non-finite, or the clipped ROI is empty.
fn ssim_roi_bounds(
    a: &[u8],
    b: &[u8],
    width: u32,
    height: u32,
    roi: Rect2d,
) -> Option<(u32, u32, u32, u32)> {
    let expected = usize::try_from(width)
        .ok()?
        .checked_mul(usize::try_from(height).ok()?)?
        .checked_mul(4)?;
    if expected == 0 || a.len() < expected || b.len() < expected {
        return None;
    }
    if !roi.x.is_finite() || !roi.y.is_finite() || !roi.w.is_finite() || !roi.h.is_finite() {
        return None;
    }
    let x0 = (roi.x.max(0.0) as u32).min(width);
    let y0 = (roi.y.max(0.0) as u32).min(height);
    let x1 = (roi.right().max(0.0) as u32).min(width);
    let y1 = (roi.bottom().max(0.0) as u32).min(height);
    (x1 > x0 && y1 > y0).then_some((x0, y0, x1, y1))
}

/// Start of the next window after one at `pos` of size `win`, stepping by the stride and
/// aligning the last window to `end`; `None` once a window reaches `end`.
#[inline]
fn next_window(pos: u32, win: u32, end: u32) -> Option<u32> {
    (pos + win < end).then(|| (pos + SSIM_STRIDE).min(end - win))
}

/// Single-window luminance SSIM over `[x0, x0 + ww) x [y0, y0 + wh)` (bounds pre-checked).
fn window_ssim(a: &[u8], b: &[u8], width: u32, x0: u32, y0: u32, ww: u32, wh: u32) -> f64 {
    // Standard Wang et al. (2004) stability constants for L = 255.
    const C1: f64 = (0.01 * 255.0) * (0.01 * 255.0);
    const C2: f64 = (0.03 * 255.0) * (0.03 * 255.0);

    let w = width as usize;
    let n = f64::from(ww * wh);
    let mut sum_a = 0.0_f64;
    let mut sum_b = 0.0_f64;
    for y in y0..y0 + wh {
        let row = (y as usize) * w;
        for x in x0..x0 + ww {
            let o = (row + (x as usize)) * 4;
            sum_a += rgba_luma(a, o);
            sum_b += rgba_luma(b, o);
        }
    }
    let mu_a = sum_a / n;
    let mu_b = sum_b / n;

    let mut var_a = 0.0_f64;
    let mut var_b = 0.0_f64;
    let mut cov_ab = 0.0_f64;
    for y in y0..y0 + wh {
        let row = (y as usize) * w;
        for x in x0..x0 + ww {
            let o = (row + (x as usize)) * 4;
            let da = rgba_luma(a, o) - mu_a;
            let db = rgba_luma(b, o) - mu_b;
            var_a += da * da;
            var_b += db * db;
            cov_ab += da * db;
        }
    }
    var_a /= n;
    var_b /= n;
    cov_ab /= n;

    let numer = (2.0 * mu_a * mu_b + C1) * (2.0 * cov_ab + C2);
    let denom = (mu_a * mu_a + mu_b * mu_b + C1) * (var_a + var_b + C2);
    numer / denom
}

/// Worst (minimum) [`roi_ssim`] across the `64x64` tiles covering the frame; tiles on the
/// right and bottom edges are the partial remainders. Returns `0.0` for an empty frame or an
/// undersized buffer.
pub fn worst_tile_ssim_64(a: &[u8], b: &[u8], width: u32, height: u32) -> f64 {
    let Some(expected) = usize::try_from(width)
        .ok()
        .and_then(|w| w.checked_mul(usize::try_from(height).ok()?))
        .and_then(|n| n.checked_mul(4))
    else {
        return 0.0;
    };
    if expected == 0 || a.len() < expected || b.len() < expected {
        return 0.0;
    }
    let mut worst = 1.0_f64;
    let mut y = 0_u32;
    while y < height {
        let th = (height - y).min(64);
        let mut x = 0_u32;
        while x < width {
            let tw = (width - x).min(64);
            let ssim = roi_ssim(
                a,
                b,
                width,
                height,
                Rect2d::new(x as f32, y as f32, tw as f32, th as f32),
            );
            if ssim < worst {
                worst = ssim;
            }
            x = x.saturating_add(64);
        }
        y = y.saturating_add(64);
    }
    worst
}
