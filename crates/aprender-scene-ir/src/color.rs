//! Sovereign Visual Design System color science (`contracts/visual-theme-v1.yaml`).
//!
//! Includes:
//! - Canonical Sovereign palette (`#0d0d0d`, `#161616`, `#f59e0b`, `#10b981`, `#ef4444`, `#38bdf8`)
//! - Pre-baked `const` 256-entry LUTs, each interpolated in OKLab between anchor colors
//!   sampled from the named colormap (`Viridis`, `Cividis`, `RdBu`, `Okabe-Ito`); they are
//!   OKLab approximations of those colormaps, not copies of their published tables
//! - 12-step OKLCh chroma-bisection gamut mapper (`libm`)
//! - Deterministic spatial Interleaved Gradient Noise (IGN) dithering `f(x, y)`
//! - 16:9 broadcast safe zones (`93%` action, `90%` title, `12%` bottom player reserve),
//!   rounded inward to whole pixels, and the 4:2:0 stroke and text-size floors
//!   (`>= 2.0px` strokes @1080p, `>= 3.0px` above 1080p)

use crate::packet::{Rect2d, RgbaLinear};
use crate::safety::{BudgetError, SceneBudget};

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

/// Colormap identifier backed by a pre-baked `const` 256-entry LUT interpolated in OKLab.
///
/// Each LUT is piecewise-linear in OKLab between a handful of anchor colors taken from the
/// named colormap, so it approximates that colormap; it is not a copy of the published table,
/// and properties of the original (such as perceptual uniformity) are not claimed for it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LutId {
    /// Viridis approximation: 5 anchors, matplotlib `viridis` at `t = 0, 0.25, 0.5, 0.75, 1`.
    Viridis,
    /// Cividis approximation: 5 anchors, matplotlib `cividis` at `t = 0, 0.25, 0.5, 0.75, 1`.
    Cividis,
    /// Diverging red-white-blue: 5 anchors, matplotlib `RdBu` at `t = 0, 0.25, 0.5, 0.75, 1`.
    RdBu,
    /// Ramp through the six Okabe-Ito colors; only LUT entries `0, 51, 102, 153, 204, 255`
    /// are Okabe-Ito colors, the entries between them are OKLab blends.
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
///
/// Each input channel is clamped to `[0.0, 1.0]` first, so out-of-gamut or HDR input is
/// converted as its clamped color, and `NaN` channels convert as `0.0`.
#[inline]
pub fn linear_srgb_to_oklab(rgb: [f32; 3]) -> [f32; 3] {
    let r = clamp01(rgb[0]);
    let g = clamp01(rgb[1]);
    let b = clamp01(rgb[2]);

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

/// Clamp to `[0.0, 1.0]`, mapping `NaN` to `0.0`.
#[inline]
const fn clamp01(v: f32) -> f32 {
    if v.is_nan() || v < 0.0 {
        0.0
    } else if v > 1.0 {
        1.0
    } else {
        v
    }
}

/// Khronos PBR Neutral tone map: linear HDR RGB -> linear SDR RGB in `[0, 1]`.
///
/// Khronos parameters: toe `0.04` (for `min channel >= 0.08`), `startCompression = 0.8 - 0.04`,
/// `desaturation = 0.15`. Channels are clamped to `>= 0` first, so `NaN` maps to `0` and
/// negative input maps to black. A `+inf` channel gives the curve limit `[1, 1, 1]`, which
/// avoids the `inf * 0` NaN that the scale step would otherwise produce.
#[must_use]
pub fn pbr_neutral_tonemap(rgb: [f32; 3]) -> [f32; 3] {
    const START_COMPRESSION: f32 = 0.8 - 0.04;
    const DESATURATION: f32 = 0.15;

    let r = rgb[0].max(0.0);
    let g = rgb[1].max(0.0);
    let b = rgb[2].max(0.0);

    let x = r.min(g).min(b);
    let offset = if x < 0.08 { x - 6.25 * x * x } else { 0.04 };
    let c = [r - offset, g - offset, b - offset];

    let peak = c[0].max(c[1]).max(c[2]);
    if !peak.is_finite() {
        return [1.0; 3];
    }
    if peak < START_COMPRESSION {
        return [
            c[0].clamp(0.0, 1.0),
            c[1].clamp(0.0, 1.0),
            c[2].clamp(0.0, 1.0),
        ];
    }

    let d = 1.0 - START_COMPRESSION;
    let new_peak = 1.0 - (d * d) / (peak + d - START_COMPRESSION);
    let scale = new_peak / peak;
    let k = 1.0 / (DESATURATION * (peak - new_peak) + 1.0);
    [
        (c[0] * scale * k + new_peak * (1.0 - k)).clamp(0.0, 1.0),
        (c[1] * scale * k + new_peak * (1.0 - k)).clamp(0.0, 1.0),
        (c[2] * scale * k + new_peak * (1.0 - k)).clamp(0.0, 1.0),
    ]
}

/// Strictly outside the sRGB gamut in OKLab/OKLCh everywhere (sRGB max chroma is < 0.35),
/// while remaining small enough that cubing `l_`, `m_`, `s_` in `oklab_to_linear_srgb` never overflows `f32`.
const MAX_SRGB_OKLCH_CHROMA: f32 = 0.5;

/// 12-step OKLab chroma bisection along constant `(L, cos_h, sin_h)` ray into linear sRGB `[0, 1]^3`.
#[inline]
const fn bisect_oklab_chroma_12(l: f32, c: f32, cos_h: f32, sin_h: f32) -> [f32; 3] {
    let l_clamped = clamp01(l);
    let c_pos = if c < 0.0 { 0.0 } else { c };
    let mut hi = if c_pos > MAX_SRGB_OKLCH_CHROMA {
        MAX_SRGB_OKLCH_CHROMA
    } else {
        let direct = oklab_to_linear_srgb([l_clamped, c_pos * cos_h, c_pos * sin_h]);
        if in_unit_gamut(direct) {
            return direct;
        }
        c_pos
    };

    let mut lo = 0.0_f32;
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

/// Viridis anchor colors (sRGB 8-bit), matplotlib `viridis` at `t = 0, 0.25, 0.5, 0.75, 1`.
pub const VIRIDIS_ANCHORS_SRGB: [[u8; 3]; 5] = [
    [0x44, 0x01, 0x54],
    [0x3b, 0x52, 0x8b],
    [0x21, 0x91, 0x8c],
    [0x5e, 0xc9, 0x62],
    [0xfd, 0xe7, 0x25],
];
/// `VIRIDIS_ANCHORS_SRGB` in OKLab, to six decimals (each converts back to its sRGB anchor
/// after rounding to 8 bits; not bit-exact before rounding).
pub const VIRIDIS_ANCHORS_OKLAB: [[f32; 3]; 5] = [
    [0.285_018, 0.101_712, -0.091_229],
    [0.448_418, -0.006_839, -0.097_674],
    [0.596_471, -0.093_528, -0.017_048],
    [0.748_981, -0.140_470, 0.100_999],
    [0.917_692, -0.038_997, 0.181_727],
];

/// Cividis anchor colors (sRGB 8-bit), matplotlib `cividis` at `t = 0, 0.25, 0.5, 0.75, 1`.
pub const CIVIDIS_ANCHORS_SRGB: [[u8; 3]; 5] = [
    [0x00, 0x22, 0x4e],
    [0x43, 0x4e, 0x6c],
    [0x7d, 0x7c, 0x78],
    [0xbc, 0xae, 0x6c],
    [0xfe, 0xe8, 0x38],
];
/// `CIVIDIS_ANCHORS_SRGB` in OKLab, to six decimals (each converts back to its sRGB anchor
/// after rounding to 8 bits; not bit-exact before rounding).
pub const CIVIDIS_ANCHORS_OKLAB: [[f32; 3]; 5] = [
    [0.259_347, -0.021_088, -0.087_661],
    [0.427_180, -0.001_245, -0.052_008],
    [0.585_940, -0.000_550, 0.006_099],
    [0.747_675, -0.011_693, 0.086_732],
    [0.921_365, -0.036_498, 0.175_642],
];

/// RdBu anchor colors (sRGB 8-bit), matplotlib `RdBu` at `t = 0, 0.25, 0.5, 0.75, 1`.
pub const RDBU_ANCHORS_SRGB: [[u8; 3]; 5] = [
    [0x67, 0x00, 0x1f],
    [0xe5, 0x83, 0x68],
    [0xf6, 0xf7, 0xf7],
    [0x68, 0xab, 0xd0],
    [0x05, 0x30, 0x61],
];
/// `RDBU_ANCHORS_SRGB` in OKLab, to six decimals (each converts back to its sRGB anchor
/// after rounding to 8 bits; not bit-exact before rounding).
pub const RDBU_ANCHORS_OKLAB: [[f32; 3]; 5] = [
    [0.326_872, 0.126_658, 0.032_032],
    [0.710_430, 0.102_619, 0.075_307],
    [0.975_379, -0.001_018, -0.000_314],
    [0.710_765, -0.051_156, -0.070_477],
    [0.313_015, -0.024_548, -0.094_725],
];

/// Okabe-Ito anchor colors (sRGB 8-bit): blue, bluish green, sky blue, orange, vermilion, yellow.
pub const OKABE_ITO_ANCHORS_SRGB: [[u8; 3]; 6] = [
    [0x00, 0x72, 0xb2],
    [0x00, 0x9e, 0x73],
    [0x56, 0xb4, 0xe9],
    [0xe6, 0x9f, 0x00],
    [0xd5, 0x5e, 0x00],
    [0xf0, 0xe4, 0x42],
];
/// `OKABE_ITO_ANCHORS_SRGB` in OKLab, to six decimals (each converts back to its sRGB anchor
/// after rounding to 8 bits; not bit-exact before rounding).
pub const OKABE_ITO_ANCHORS_OKLAB: [[f32; 3]; 6] = [
    [0.531_929, -0.057_459, -0.118_068],
    [0.619_770, -0.125_367, 0.032_518],
    [0.734_520, -0.065_333, -0.097_509],
    [0.752_664, 0.036_076, 0.153_426],
    [0.621_282, 0.115_137, 0.125_715],
    [0.901_598, -0.044_664, 0.166_221],
];

/// Pre-baked 256-entry Viridis-approximation LUT in linear Rec.709 `[0.0, 1.0]^3`.
pub const VIRIDIS_LUT: [[f32; 3]; 256] = bake_oklab_lut(VIRIDIS_ANCHORS_OKLAB);

/// Pre-baked 256-entry Cividis-approximation LUT in linear Rec.709 `[0.0, 1.0]^3`.
pub const CIVIDIS_LUT: [[f32; 3]; 256] = bake_oklab_lut(CIVIDIS_ANCHORS_OKLAB);

/// Pre-baked 256-entry diverging RdBu LUT in linear Rec.709 `[0.0, 1.0]^3`.
pub const RDBU_LUT: [[f32; 3]; 256] = bake_oklab_lut(RDBU_ANCHORS_OKLAB);

/// Pre-baked 256-entry Okabe-Ito ramp LUT in linear Rec.709 `[0.0, 1.0]^3`.
pub const OKABE_ITO_LUT: [[f32; 3]; 256] = bake_oklab_lut(OKABE_ITO_ANCHORS_OKLAB);

/// Sample a pre-baked 256-entry LUT at normalized `t`, clamped to `[0.0, 1.0]`: `-inf`
/// samples entry 0 and `+inf` entry 255, like every other out-of-range `t`. `NaN` samples
/// entry 0.
#[inline]
pub fn sample_lut(id: LutId, t: f32) -> [f32; 3] {
    let clamped = if t.is_nan() { 0.0 } else { t.clamp(0.0, 1.0) };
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

/// IGN outer multiplier from `contracts/visual-theme-v1.yaml` (`52.9829189`).
const IGN_OUTER: f64 = 52.982_918_9;
/// IGN `x` coefficient from `contracts/visual-theme-v1.yaml` (`0.06711056`).
const IGN_KX: f64 = 0.067_110_56;
/// IGN `y` coefficient from `contracts/visual-theme-v1.yaml` (`0.00583715`).
const IGN_KY: f64 = 0.005_837_15;
/// Largest `f32` below `1.0`.
const ONE_BELOW: f32 = 1.0 - f32::EPSILON / 2.0;

/// Deterministic spatial Interleaved Gradient Noise (Jimenez 2014) in `[0.0, 1.0)`.
///
/// `IGN(x, y) = fract(52.9829189 * fract(0.06711056 * x + 0.00583715 * y))`, evaluated in
/// `f64` with the contract's constants and rounded once to `f32`. It is a pure function of
/// the pixel coordinates `(x, y)`, with no temporal seed.
#[inline]
pub fn ign_dither_f32(x: u32, y: u32) -> f32 {
    let inner = IGN_KX * f64::from(x) + IGN_KY * f64::from(y);
    let inner_fract = inner - libm::floor(inner);
    let outer = IGN_OUTER * inner_fract;
    let v = (outer - libm::floor(outer)) as f32;
    // Rounding to `f32` can carry a value just below 1.0 up to 1.0; keep the range half-open.
    if v >= 1.0 {
        ONE_BELOW
    } else {
        v
    }
}

/// Quantize a linear Rec.709 channel value to 8-bit sRGB with spatial IGN dithering.
///
/// The dither offset is `IGN(x, y) - 0.5`, in `[-0.5, +0.5)` LSB: an amplitude of
/// 1 LSB peak-to-peak (`amplitude_lsb: 1.0` in the contract). Non-finite input quantizes as
/// `0.0`; input is clamped to `[0.0, 1.0]`.
#[inline]
pub fn quantize_srgb_dithered_u8(linear: f32, x: u32, y: u32) -> u8 {
    let c = if linear.is_finite() {
        linear.clamp(0.0, 1.0)
    } else {
        0.0
    };
    // `1.055 * 1.0 - 0.055` is 0.99999994 in f32, so full white is pinned to exactly 1.0;
    // otherwise a pixel with the minimum dither offset quantizes white to 254.
    let s = if c <= 0.003_130_8 {
        12.92 * c
    } else if c >= 1.0 {
        1.0
    } else {
        1.055 * libm::powf(c, 1.0 / 2.4) - 0.055
    };
    let dither = ign_dither_f32(x, y) - 0.5;
    (s * 255.0 + 0.5 + dither).clamp(0.0, 255.0) as u8
}

/// 16:9 broadcast safe zones (`93%` action, `90%` title, `12%` bottom player reserve) and the
/// 4:2:0 chroma-safe stroke and text-size floors.
///
/// Every bound is a whole pixel, rounded inward (left and top edges round up, right and bottom
/// edges round down), so the rectangles reproduce the `bounds_1080p` and `bounds_4k` tables of
/// `contracts/visual-theme-v1.yaml` exactly. Containment checks have no tolerance.
///
/// The fields are private: the only way to obtain a value is [`Self::for_resolution`], so a
/// zone set handed to [`crate::ScenePacketRef::validate`] has always passed the 16:9,
/// resolution-domain and non-degeneracy checks.
///
/// The imports and `Rect2d` values the next example uses compile on their own, so the only
/// thing that can make it fail is the struct literal:
///
/// ```
/// use aprender_scene_ir::{BroadcastSafeZones, Rect2d};
/// let _full = Rect2d::new(0.0, 0.0, 1920.0, 1080.0);
/// let _bottom_reserve_max_y: f32 = 1080.0;
/// let zones = BroadcastSafeZones::for_resolution(1920, 1080);
/// assert!(zones.is_ok());
/// ```
///
/// A struct literal does not compile (`E0451`, private field; rustdoc checks the code on
/// nightly toolchains only):
///
/// ```compile_fail,E0451
/// use aprender_scene_ir::{BroadcastSafeZones, Rect2d};
/// let forged = BroadcastSafeZones {
///     width: 1920,
///     height: 1080,
///     action_safe: Rect2d::new(0.0, 0.0, 1920.0, 1080.0),
///     title_safe: Rect2d::new(0.0, 0.0, 1920.0, 1080.0),
///     bottom_reserve_max_y: 1080.0,
/// };
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BroadcastSafeZones {
    width: u32,
    height: u32,
    action_safe: Rect2d,
    title_safe: Rect2d,
    bottom_reserve_max_y: f32,
}

/// `ceil(n * num / den)` in `u64`; `n <= MAX_RESOLUTION_*` so nothing overflows.
#[inline]
const fn ceil_frac(n: u32, num: u64, den: u64) -> u64 {
    (n as u64 * num).div_ceil(den)
}

/// `floor(n * num / den)` in `u64`.
#[inline]
const fn floor_frac(n: u32, num: u64, den: u64) -> u64 {
    n as u64 * num / den
}

/// Inward-rounded rectangle keeping `margin_per_mille` on each edge, as `Rect2d`.
///
/// Every value is at most 3840, so the `u64 -> f32` conversions are exact.
const fn inset_rect(width: u32, height: u32, margin_per_mille: u64) -> Rect2d {
    let x0 = ceil_frac(width, margin_per_mille, 1000);
    let x1 = floor_frac(width, 1000 - margin_per_mille, 1000);
    let y0 = ceil_frac(height, margin_per_mille, 1000);
    let y1 = floor_frac(height, 1000 - margin_per_mille, 1000);
    Rect2d::new(x0 as f32, y0 as f32, (x1 - x0) as f32, (y1 - y0) as f32)
}

impl BroadcastSafeZones {
    /// Compute broadcast safe zones for a 16:9 frame of dimensions `(width, height)`.
    ///
    /// # Errors
    ///
    /// - [`BudgetError::ZeroDimension`] / [`BudgetError::ResolutionExceeded`] outside
    ///   `1..=3840 x 1..=2160` (the contract domain `W <= 3840, H <= 2160`);
    /// - [`BudgetError::NotSixteenByNine`] unless `width * 9 == height * 16`;
    /// - [`BudgetError::SafeZoneDegenerate`] when the whole-pixel title-safe rectangle is not
    ///   strictly inside the action-safe rectangle (16x9, 32x18 and 64x36).
    pub fn for_resolution(width: u32, height: u32) -> Result<Self, BudgetError> {
        SceneBudget::validate_resolution(width, height, 1)?;
        if u64::from(width) * 9 != u64::from(height) * 16 {
            return Err(BudgetError::NotSixteenByNine);
        }
        // 93% action safe -> 3.5% margin on each edge; 90% title safe -> 5.0%.
        let action_safe = inset_rect(width, height, 35);
        let title_safe = inset_rect(width, height, 50);
        if !(title_safe.x > action_safe.x
            && title_safe.y > action_safe.y
            && title_safe.right() < action_safe.right()
            && title_safe.bottom() < action_safe.bottom())
        {
            return Err(BudgetError::SafeZoneDegenerate);
        }
        // 12% bottom player chrome reserve -> content must end at <= floor(0.88 * H).
        let bottom_reserve_max_y = floor_frac(height, 88, 100) as f32;
        Ok(Self {
            width,
            height,
            action_safe,
            title_safe,
            bottom_reserve_max_y,
        })
    }

    /// Target frame width in pixels.
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// Target frame height in pixels.
    pub const fn height(&self) -> u32 {
        self.height
    }

    /// The 93% action-safe rectangle.
    pub const fn action_safe(&self) -> Rect2d {
        self.action_safe
    }

    /// The 90% title-safe rectangle.
    pub const fn title_safe(&self) -> Rect2d {
        self.title_safe
    }

    /// Maximum Y coordinate above the 12% bottom player chrome reserve.
    pub const fn bottom_reserve_max_y(&self) -> f32 {
        self.bottom_reserve_max_y
    }

    /// Returns `true` if `rect` (finite, non-negative size) lies inside the action-safe region.
    pub fn contains_action(&self, rect: Rect2d) -> bool {
        rect_contains(self.action_safe, rect)
    }

    /// Returns `true` if `rect` (finite, non-negative size) lies inside the title-safe region.
    pub fn contains_title(&self, rect: Rect2d) -> bool {
        rect_contains(self.title_safe, rect)
    }

    /// Returns `true` if `rect` is finite, starts at `y >= 0`, has non-negative height and
    /// ends at or above `bottom_reserve_max_y` (no tolerance).
    pub fn respects_bottom_reserve(&self, rect: Rect2d) -> bool {
        rect_is_valid(rect) && rect.y >= 0.0 && rect.bottom() <= self.bottom_reserve_max_y
    }

    /// `true` above 1080p in either dimension, where the 4K floors apply.
    const fn above_1080p(&self) -> bool {
        self.height > 1080 || self.width > 1920
    }

    /// Minimum 4:2:0 chroma-safe colored stroke width in pixels: `2.0` up to 1920x1080 and
    /// the 4K floor `3.0` above it.
    pub const fn min_stroke_px(&self) -> f32 {
        if self.above_1080p() {
            3.0
        } else {
            2.0
        }
    }

    /// Minimum text size in pixels: body `22` / mono `18` up to 1920x1080 and the 4K floors
    /// body `44` / mono `36` above it.
    pub const fn min_text_px(&self, monospace: bool) -> f32 {
        match (self.above_1080p(), monospace) {
            (false, false) => 22.0,
            (false, true) => 18.0,
            (true, false) => 44.0,
            (true, true) => 36.0,
        }
    }

    /// Validate that a colored vector stroke meets the 4:2:0 chroma-safe floor.
    pub fn validate_stroke_px(&self, stroke_px: f32) -> bool {
        stroke_px.is_finite() && stroke_px >= self.min_stroke_px()
    }

    /// Validate that a text size meets the body or mono floor.
    pub fn validate_text_px(&self, size_px: f32, monospace: bool) -> bool {
        size_px.is_finite() && size_px >= self.min_text_px(monospace)
    }
}

/// Finite position and finite, non-negative size.
#[inline]
pub(crate) fn rect_is_valid(r: Rect2d) -> bool {
    r.x.is_finite()
        && r.y.is_finite()
        && r.w.is_finite()
        && r.h.is_finite()
        && r.w >= 0.0
        && r.h >= 0.0
        && r.right().is_finite()
        && r.bottom().is_finite()
}

#[inline]
fn rect_contains(outer: Rect2d, inner: Rect2d) -> bool {
    rect_is_valid(inner)
        && inner.x >= outer.x
        && inner.y >= outer.y
        && inner.right() <= outer.right()
        && inner.bottom() <= outer.bottom()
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
    ///
    /// # Errors
    ///
    /// Returns the [`BroadcastSafeZones::for_resolution`] error for a frame outside its domain.
    pub fn sovereign_default(width: u32, height: u32) -> Result<Self, BudgetError> {
        Ok(Self {
            canvas_bg: RgbaLinear::opaque(SovereignPalette::CANVAS_BG_LINEAR),
            surface_bg: RgbaLinear::opaque(SovereignPalette::SURFACE_BG_LINEAR),
            accent_amber: RgbaLinear::opaque(SovereignPalette::ACCENT_AMBER_LINEAR),
            status_ok: RgbaLinear::opaque(SovereignPalette::STATUS_OK_LINEAR),
            status_err: RgbaLinear::opaque(SovereignPalette::STATUS_ERR_LINEAR),
            accent_sky: RgbaLinear::opaque(SovereignPalette::ACCENT_SKY_LINEAR),
            active_lut: LutId::Viridis,
            safe_zones: BroadcastSafeZones::for_resolution(width, height)?,
        })
    }
}
