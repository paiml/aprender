//! Sovereign Visual Design System color science (`contracts/visual-theme-v1.yaml`).
//!
//! Includes:
//! - Canonical Sovereign palette (`#0d0d0d`, `#161616`, `#f59e0b`, `#10b981`, `#ef4444`, `#38bdf8`)
//! - Pre-baked `const` 256-entry OKLab LUTs (`Viridis`, `Cividis`, `RdBu`, `Okabe-Ito`)
//! - 12-step OKLCh chroma-bisection gamut mapper (`libm`)
//! - Deterministic spatial Interleaved Gradient Noise (IGN) dithering `f(x, y)`
//! - 16:9 broadcast safe zone (`93%` action, `90%` title, `12%` bottom player reserve) and
//!   4:2:0 stroke floor validators (`>= 2.0px` @1080p, `>= 3.0px` @4K)

use crate::packet::{Rect2d, RgbaLinear};

/// Canonical Sovereign Visual Design System palette (sRGB hex and linear Rec.709).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SovereignPalette;

impl SovereignPalette {
    /// `#0d0d0d` — primary canvas background (sRGB 8-bit).
    pub const CANVAS_BG_SRGB: [u8; 3] = [0x0d, 0x0d, 0x0d];
    /// `#161616` — elevated surface background (sRGB 8-bit).
    pub const SURFACE_BG_SRGB: [u8; 3] = [0x16, 0x16, 0x16];
    /// `#f59e0b` — primary accent amber (sRGB 8-bit).
    pub const ACCENT_AMBER_SRGB: [u8; 3] = [0xf5, 0x9e, 0x0b];
    /// `#10b981` — status OK emerald (sRGB 8-bit).
    pub const STATUS_OK_SRGB: [u8; 3] = [0x10, 0xb9, 0x81];
    /// `#ef4444` — status error crimson (sRGB 8-bit).
    pub const STATUS_ERR_SRGB: [u8; 3] = [0xef, 0x44, 0x44];
    /// `#38bdf8` — secondary accent sky blue (sRGB 8-bit).
    pub const ACCENT_SKY_SRGB: [u8; 3] = [0x38, 0xbd, 0xf8];

    /// `#0d0d0d` in linear Rec.709.
    pub const CANVAS_BG_LINEAR: [f32; 3] = [0.004_025, 0.004_025, 0.004_025];
    /// `#161616` in linear Rec.709.
    pub const SURFACE_BG_LINEAR: [f32; 3] = [0.008_023, 0.008_023, 0.008_023];
    /// `#f59e0b` in linear Rec.709.
    pub const ACCENT_AMBER_LINEAR: [f32; 3] = [0.913_099, 0.341_914, 0.003_347];
    /// `#10b981` in linear Rec.709.
    pub const STATUS_OK_LINEAR: [f32; 3] = [0.005_182, 0.485_150, 0.219_526];
    /// `#ef4444` in linear Rec.709.
    pub const STATUS_ERR_LINEAR: [f32; 3] = [0.863_157, 0.057_805, 0.057_805];
    /// `#38bdf8` in linear Rec.709.
    pub const ACCENT_SKY_LINEAR: [f32; 3] = [0.039_546, 0.508_881, 0.938_686];
}

/// Perceptual colormap identifier backed by a pre-baked `const` 256-entry OKLab LUT.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LutId {
    /// Perceptually uniform Viridis colormap.
    Viridis,
    /// Color-vision-deficiency-safe Cividis colormap.
    Cividis,
    /// Diverging Red-White-Blue colormap.
    RdBu,
    /// Categorical/ordinal Okabe-Ito colorblind-safe ramp.
    OkabeIto,
}

/// Convert OKLab `(L, a, b)` to linear Rec.709 / sRGB `[r, g, b]`.
///
/// Pure polynomial evaluation (`const fn` safe, zero `libm` dependency).
#[inline]
pub const fn oklab_to_linear_srgb(lab: [f32; 3]) -> [f32; 3] {
    let l = lab[0];
    let a = lab[1];
    let b = lab[2];

    let l_ = l + 0.396_337_78 * a + 0.215_803_76 * b;
    let m_ = l - 0.105_561_35 * a - 0.063_854_17 * b;
    let s_ = l - 0.089_484_18 * a - 1.291_485_5 * b;

    let l3 = l_ * l_ * l_;
    let m3 = m_ * m_ * m_;
    let s3 = s_ * s_ * s_;

    let r = 4.076_741_7 * l3 - 3.307_711_6 * m3 + 0.230_969_93 * s3;
    let g = -1.268_438 * l3 + 2.609_757_4 * m3 - 0.341_319_4 * s3;
    let bl = -0.004_196_086_3 * l3 - 0.703_418_6 * m3 + 1.707_614_7 * s3;

    [r, g, bl]
}

/// Convert linear Rec.709 / sRGB `[r, g, b]` to OKLab `(L, a, b)` using `libm::cbrtf`.
#[inline]
pub fn linear_srgb_to_oklab(rgb: [f32; 3]) -> [f32; 3] {
    let r = rgb[0].clamp(0.0, 1.0);
    let g = rgb[1].clamp(0.0, 1.0);
    let b = rgb[2].clamp(0.0, 1.0);

    let l = 0.412_221_47 * r + 0.536_332_55 * g + 0.051_445_995 * b;
    let m = 0.211_903_5 * r + 0.680_699_5 * g + 0.107_396_96 * b;
    let s = 0.088_302_46 * r + 0.281_718_84 * g + 0.629_978_7 * b;

    let l_ = libm::cbrtf(l);
    let m_ = libm::cbrtf(m);
    let s_ = libm::cbrtf(s);

    let out_l = 0.210_454_26 * l_ + 0.793_617_8 * m_ - 0.004_072_047 * s_;
    let out_a = 1.977_998_5 * l_ - 2.428_592_2 * m_ + 0.450_593_7 * s_;
    let out_b = 0.025_904_037 * l_ + 0.782_771_77 * m_ - 0.808_675_77 * s_;

    [out_l, out_a, out_b]
}

#[inline]
const fn in_unit_gamut(rgb: [f32; 3]) -> bool {
    rgb[0] >= 0.0
        && rgb[0] <= 1.0
        && rgb[1] >= 0.0
        && rgb[1] <= 1.0
        && rgb[2] >= 0.0
        && rgb[2] <= 1.0
}

#[inline]
const fn clamp01(v: f32) -> f32 {
    if v < 0.0 {
        0.0
    } else if v > 1.0 {
        1.0
    } else {
        v
    }
}

/// 12-step OKLab chroma bisection along constant `(L, cos_h, sin_h)` ray into linear sRGB `[0, 1]^3`.
#[inline]
const fn bisect_oklab_chroma_12(l: f32, c: f32, cos_h: f32, sin_h: f32) -> [f32; 3] {
    let l_clamped = clamp01(l);
    let c_pos = if c < 0.0 { 0.0 } else { c };
    let direct = oklab_to_linear_srgb([l_clamped, c_pos * cos_h, c_pos * sin_h]);
    if in_unit_gamut(direct) {
        return direct;
    }

    let mut lo = 0.0_f32;
    let mut hi = c_pos;
    let mut step = 0_u8;
    while step < 12 {
        let mid = lo + (hi - lo) * 0.5;
        let cand = oklab_to_linear_srgb([l_clamped, mid * cos_h, mid * sin_h]);
        if in_unit_gamut(cand) {
            lo = mid;
        } else {
            hi = mid;
        }
        step += 1;
    }
    let final_rgb = oklab_to_linear_srgb([l_clamped, lo * cos_h, lo * sin_h]);
    [
        clamp01(final_rgb[0]),
        clamp01(final_rgb[1]),
        clamp01(final_rgb[2]),
    ]
}

/// Gamut-map an OKLCh color `(L, C, h_rad)` into linear Rec.709 / sRGB `[0, 1]^3`
/// using exact 12-step chroma bisection (preserving lightness `L` and hue `h_rad`).
#[inline]
pub fn oklch_to_linear_srgb_gamut_mapped(l: f32, c: f32, h_rad: f32) -> [f32; 3] {
    if !l.is_finite() || !c.is_finite() || !h_rad.is_finite() {
        return [0.0, 0.0, 0.0];
    }
    let cos_h = libm::cosf(h_rad);
    let sin_h = libm::sinf(h_rad);
    bisect_oklab_chroma_12(l, c, cos_h, sin_h)
}

/// Bake a 256-entry linear sRGB LUT at compile time by piecewise-linear OKLab interpolation
/// with 12-step gamut bisection safety on every entry.
pub const fn bake_oklab_lut<const N: usize>(stops: [[f32; 3]; N]) -> [[f32; 3]; 256] {
    const {
        assert!(N >= 2, "bake_oklab_lut requires at least 2 color stops");
    }
    let mut lut = [[0.0_f32; 3]; 256];
    let segs = (N - 1) as f32;
    let mut i = 0_usize;
    while i < 256 {
        let t = (i as f32) / 255.0;
        let scaled = t * segs;
        let mut idx = scaled as usize;
        if idx >= N - 1 {
            idx = N - 2;
        }
        let local_t = scaled - (idx as f32);
        let s0 = stops[idx];
        let s1 = stops[idx + 1];
        let l = s0[0] + (s1[0] - s0[0]) * local_t;
        let a = s0[1] + (s1[1] - s0[1]) * local_t;
        let b = s0[2] + (s1[2] - s0[2]) * local_t;

        let raw = oklab_to_linear_srgb([l, a, b]);
        if in_unit_gamut(raw) {
            lut[i] = raw;
        } else {
            // Pull chroma toward neutral axis `(L, 0, 0)` in 12 binary steps.
            let mut lo = 0.0_f32;
            let mut hi = 1.0_f32;
            let mut step = 0_u8;
            while step < 12 {
                let mid = lo + (hi - lo) * 0.5;
                let cand = oklab_to_linear_srgb([l, a * mid, b * mid]);
                if in_unit_gamut(cand) {
                    lo = mid;
                } else {
                    hi = mid;
                }
                step += 1;
            }
            let mapped = oklab_to_linear_srgb([l, a * lo, b * lo]);
            lut[i] = [clamp01(mapped[0]), clamp01(mapped[1]), clamp01(mapped[2])];
        }
        i += 1;
    }
    lut
}

/// Pre-baked 256-entry Viridis OKLab LUT in linear Rec.709 `[0.0, 1.0]^3`.
pub const VIRIDIS_LUT: [[f32; 3]; 256] = bake_oklab_lut([
    [0.245, 0.082, -0.095],  // #440154 deep violet
    [0.395, -0.005, -0.105], // #3b528b indigo
    [0.575, -0.090, -0.025], // #21918c teal
    [0.755, -0.125, 0.105],  // #5ec962 green
    [0.925, -0.030, 0.180],  // #fde725 yellow
]);

/// Pre-baked 256-entry Cividis OKLab LUT in linear Rec.709 `[0.0, 1.0]^3`.
pub const CIVIDIS_LUT: [[f32; 3]; 256] = bake_oklab_lut([
    [0.255, -0.012, -0.095], // #00224e deep navy
    [0.445, -0.015, -0.060], // #3b5272 slate blue
    [0.600, -0.005, 0.010],  // #7c7b78 warm gray
    [0.765, 0.005, 0.095],   // #bdaf6f muted gold
    [0.905, -0.010, 0.160],  // #fee838 bright yellow
]);

/// Pre-baked 256-entry diverging RdBu OKLab LUT in linear Rec.709 `[0.0, 1.0]^3`.
pub const RDBU_LUT: [[f32; 3]; 256] = bake_oklab_lut([
    [0.420, 0.165, 0.075],   // deep crimson
    [0.680, 0.115, 0.055],   // salmon red
    [0.960, 0.000, 0.000],   // neutral white midpoint
    [0.680, -0.045, -0.110], // sky blue
    [0.420, -0.040, -0.145], // deep cobalt blue
]);

/// Pre-baked 256-entry Okabe-Ito colorblind-safe OKLab LUT in linear Rec.709 `[0.0, 1.0]^3`.
pub const OKABE_ITO_LUT: [[f32; 3]; 256] = bake_oklab_lut([
    [0.480, -0.035, -0.115], // blue #0072b2
    [0.640, -0.105, 0.015],  // bluish green #009e73
    [0.740, -0.055, -0.095], // sky blue #56b4e9
    [0.760, 0.065, 0.145],   // orange #e69f00
    [0.610, 0.145, 0.095],   // vermilion #d55e00
    [0.910, -0.025, 0.145],  // yellow #f0e442
]);

/// Sample a pre-baked 256-entry OKLab LUT at normalized `t` in `[0.0, 1.0]`.
#[inline]
pub fn sample_lut(id: LutId, t: f32) -> [f32; 3] {
    let clamped = if t.is_finite() {
        t.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let idx = (clamped * 255.0 + 0.5) as usize;
    let idx = idx.min(255);
    match id {
        LutId::Viridis => VIRIDIS_LUT[idx],
        LutId::Cividis => CIVIDIS_LUT[idx],
        LutId::RdBu => RDBU_LUT[idx],
        LutId::OkabeIto => OKABE_ITO_LUT[idx],
    }
}

/// Convert an 8-bit sRGB channel value to linear Rec.709 in `[0.0, 1.0]`.
#[inline]
pub fn srgb_u8_to_linear(v: u8) -> f32 {
    let s = f32::from(v) / 255.0;
    if s <= 0.04045 {
        s / 12.92
    } else {
        libm::powf((s + 0.055) / 1.055, 2.4)
    }
}

/// Convert a linear Rec.709 channel value in `[0.0, 1.0]` to an 8-bit sRGB value.
#[inline]
pub fn linear_to_srgb_u8(linear: f32) -> u8 {
    let c = if linear.is_finite() {
        linear.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let s = if c <= 0.003_130_8 {
        12.92 * c
    } else {
        1.055 * libm::powf(c, 1.0 / 2.4) - 0.055
    };
    (s * 255.0 + 0.5).clamp(0.0, 255.0) as u8
}

/// Deterministic spatial Interleaved Gradient Noise (Jimenez 2014) in `[0.0, 1.0)`.
///
/// Purely spatial function of pixel coordinates `(x, y)` with zero temporal seed so
/// video encoders do not waste bitrate on frame-to-frame dither jitter.
#[inline]
pub fn ign_dither_f32(x: u32, y: u32) -> f32 {
    let fx = x as f32;
    let fy = y as f32;
    let inner = 0.067_110_56 * fx + 0.005_837_15 * fy;
    let inner_fract = inner - libm::floorf(inner);
    let outer = 52.982_918 * inner_fract;
    outer - libm::floorf(outer)
}

/// Quantize a linear Rec.709 channel value to 8-bit sRGB with `+/- 0.5 LSB` spatial IGN dithering.
#[inline]
pub fn quantize_srgb_dithered_u8(linear: f32, x: u32, y: u32) -> u8 {
    let c = if linear.is_finite() {
        linear.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let s = if c <= 0.003_130_8 {
        12.92 * c
    } else {
        1.055 * libm::powf(c, 1.0 / 2.4) - 0.055
    };
    let dither = ign_dither_f32(x, y) - 0.5;
    (s * 255.0 + 0.5 + dither).clamp(0.0, 255.0) as u8
}

/// 16:9 broadcast safe zone boundaries (`93%` action, `90%` title, `12%` bottom player reserve)
/// and 4:2:0 chroma-safe stroke floors.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BroadcastSafeZones {
    /// Target frame width in pixels.
    pub width: u32,
    /// Target frame height in pixels.
    pub height: u32,
    /// 93% action-safe rectangle.
    pub action_safe: Rect2d,
    /// 90% title-safe rectangle.
    pub title_safe: Rect2d,
    /// Maximum Y coordinate above the 12% bottom player chrome reserve.
    pub bottom_reserve_max_y: f32,
}

impl BroadcastSafeZones {
    /// Compute broadcast safe zones for a frame of dimensions `(width, height)`.
    pub fn for_resolution(width: u32, height: u32) -> Self {
        let w = width as f32;
        let h = height as f32;

        // 93% action safe -> 3.5% margin on each edge.
        let ax = 0.035 * w;
        let ay = 0.035 * h;
        let action_safe = Rect2d::new(ax, ay, 0.93 * w, 0.93 * h);

        // 90% title safe -> 5.0% margin on each edge.
        let tx = 0.05 * w;
        let ty = 0.05 * h;
        let title_safe = Rect2d::new(tx, ty, 0.90 * w, 0.90 * h);

        // 12% bottom player chrome reserve -> content must end at <= 88% height.
        let bottom_reserve_max_y = 0.88 * h;

        Self {
            width,
            height,
            action_safe,
            title_safe,
            bottom_reserve_max_y,
        }
    }

    /// Returns `true` if `rect` fits completely inside the 93% action-safe region.
    pub fn contains_action(&self, rect: Rect2d) -> bool {
        rect_contains(self.action_safe, rect)
    }

    /// Returns `true` if `rect` fits completely inside the 90% title-safe region.
    pub fn contains_title(&self, rect: Rect2d) -> bool {
        rect_contains(self.title_safe, rect)
    }

    /// Returns `true` if `rect` does not intrude into the 12% bottom player chrome reserve.
    pub fn respects_bottom_reserve(&self, rect: Rect2d) -> bool {
        rect.y >= 0.0 && rect.h >= 0.0 && rect.bottom() <= self.bottom_reserve_max_y + 0.5
    }

    /// Minimum 4:2:0 chroma-safe colored stroke width in pixels (`2.0px` @<=1080p, `3.0px` @4K).
    pub const fn min_stroke_px(&self) -> f32 {
        if self.height > 1080 || self.width > 1920 {
            3.0
        } else {
            2.0
        }
    }

    /// Validate that a colored vector stroke meets the 4:2:0 chroma-safe floor.
    pub fn validate_stroke_px(&self, stroke_px: f32) -> bool {
        stroke_px.is_finite() && stroke_px >= self.min_stroke_px()
    }
}

#[inline]
fn rect_contains(outer: Rect2d, inner: Rect2d) -> bool {
    inner.w >= 0.0
        && inner.h >= 0.0
        && inner.x >= outer.x - 0.5
        && inner.y >= outer.y - 0.5
        && inner.right() <= outer.right() + 0.5
        && inner.bottom() <= outer.bottom() + 0.5
}

/// Resolved runtime visual theme passed to `AprScene::extract_scene`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ResolvedTheme {
    /// Canvas background color (linear Rec.709).
    pub canvas_bg: RgbaLinear,
    /// Surface background color (linear Rec.709).
    pub surface_bg: RgbaLinear,
    /// Primary amber accent (linear Rec.709).
    pub accent_amber: RgbaLinear,
    /// Status OK emerald (linear Rec.709).
    pub status_ok: RgbaLinear,
    /// Status error crimson (linear Rec.709).
    pub status_err: RgbaLinear,
    /// Secondary sky accent (linear Rec.709).
    pub accent_sky: RgbaLinear,
    /// Active perceptual colormap LUT.
    pub active_lut: LutId,
    /// Broadcast safe zone geometry for the target frame resolution.
    pub safe_zones: BroadcastSafeZones,
}

impl ResolvedTheme {
    /// Construct the canonical Sovereign Visual Design System theme for `(width, height)`.
    pub fn sovereign_default(width: u32, height: u32) -> Self {
        Self {
            canvas_bg: RgbaLinear::opaque(SovereignPalette::CANVAS_BG_LINEAR),
            surface_bg: RgbaLinear::opaque(SovereignPalette::SURFACE_BG_LINEAR),
            accent_amber: RgbaLinear::opaque(SovereignPalette::ACCENT_AMBER_LINEAR),
            status_ok: RgbaLinear::opaque(SovereignPalette::STATUS_OK_LINEAR),
            status_err: RgbaLinear::opaque(SovereignPalette::STATUS_ERR_LINEAR),
            accent_sky: RgbaLinear::opaque(SovereignPalette::ACCENT_SKY_LINEAR),
            active_lut: LutId::Viridis,
            safe_zones: BroadcastSafeZones::for_resolution(width, height),
        }
    }
}
