//! PMAT-7507: the colour key (legend) of a palette theme. A point plot coloured by a text column gets
//! one swatch and name per category; a hex map with values gets a ramp bar with its minimum and
//! maximum. The key sits in a band on the right of the figure, `WIDTH` px wide, and the panels or
//! the hexagons are laid out in what is left, so no data is drawn under it.
//!
//! The framebuffer carries the swatches and the ramp; the names and the value labels are text, so
//! they are written by the SVG only (the framebuffer has no font).

use crate::color::Rgba;
use crate::framebuffer::Framebuffer;
use crate::grammar::DataValue;
use crate::output::{SvgEncoder, TextAnchor};
use crate::render::draw_rect;

/// Pixels reserved on the right of the figure for the key.
pub(super) const WIDTH: u32 = 96;
/// The gap between the band's left edge and the key's contents.
const PAD: u32 = 8;
/// The height of one category row, swatch and gap.
const ROW: u32 = 16;
/// The side of a category swatch.
const SWATCH: u32 = 10;
/// The font size of the key's text, in px.
const TEXT_PX: f32 = 10.0;
/// More categories than this are summarised: the first `SHOWN_OF_MANY` are listed, then a count.
const MAX_LISTED: usize = 12;
const SHOWN_OF_MANY: usize = 11;
/// The ramp bar: `RAMP_STEPS` slices, `RAMP_HEIGHT` px tall and `RAMP_WIDTH` px wide.
#[cfg(feature = "geo")]
const RAMP_STEPS: u32 = 32;
#[cfg(feature = "geo")]
const RAMP_HEIGHT: u32 = 128;
#[cfg(feature = "geo")]
const RAMP_WIDTH: u32 = 12;

/// The categories of a text colour column, in order of first appearance, each with the palette
/// colour its marks take (`palette[k % len]` for the `k`-th category). `palette` must not be empty.
pub(super) fn category_key<'a>(cells: &'a [DataValue], palette: &[Rgba]) -> Vec<(&'a str, Rgba)> {
    let mut key: Vec<(&str, Rgba)> = Vec::new();
    for name in cells.iter().filter_map(DataValue::as_str) {
        if !key.iter().any(|(seen, _)| *seen == name) {
            let colour = palette[key.len() % palette.len()];
            key.push((name, colour));
        }
    }
    key
}

/// A categorical key: the listed categories with their colours, and how many more were left out.
pub(super) struct Categories {
    shown: Vec<(String, Rgba)>,
    more: usize,
}

impl Categories {
    /// The key of `key`: everything when there are at most `MAX_LISTED` categories, otherwise the
    /// first `SHOWN_OF_MANY` and a count of the rest.
    pub(super) fn new(key: &[(&str, Rgba)]) -> Self {
        let listed = if key.len() > MAX_LISTED { SHOWN_OF_MANY } else { key.len() };
        Self {
            shown: key.iter().take(listed).map(|(name, c)| ((*name).to_string(), *c)).collect(),
            more: key.len() - listed,
        }
    }

    /// Swatches into the framebuffer, `top` px down the band that starts at `band_x`.
    pub(super) fn draw(&self, fb: &mut Framebuffer, band_x: u32, top: u32) {
        let x = band_x.saturating_add(PAD);
        for (i, (_, colour)) in self.shown.iter().enumerate() {
            let y = top.saturating_add(ROW.saturating_mul(i as u32));
            draw_rect(fb, x as i32, y as i32, SWATCH, SWATCH, *colour);
        }
    }

    /// Swatches and names as SVG, in `ink` for the "+N more" line.
    pub(super) fn svg(&self, mut svg: SvgEncoder, band_x: u32, top: u32, ink: Rgba) -> SvgEncoder {
        let x = (band_x + PAD) as f32;
        for (i, (name, colour)) in self.shown.iter().enumerate() {
            let y = (top + ROW * i as u32) as f32;
            svg = svg.rect(x, y, SWATCH as f32, SWATCH as f32, *colour).text_anchored(
                x + SWATCH as f32 + 6.0,
                y + SWATCH as f32 - 1.0,
                name,
                TEXT_PX,
                ink,
                TextAnchor::Start,
            );
        }
        if self.more > 0 {
            let y = (top + ROW * self.shown.len() as u32) as f32;
            svg = svg.text_anchored(
                x,
                y + SWATCH as f32 - 1.0,
                &format!("+{} more", self.more),
                TEXT_PX,
                ink,
                TextAnchor::Start,
            );
        }
        svg
    }
}

/// A hex map's ramp bar: its slices from the top (the maximum) down to the bottom (the minimum),
/// with the two value labels.
#[cfg(feature = "geo")]
pub(super) struct Ramp {
    slices: Vec<Rgba>,
    low: String,
    high: String,
}

#[cfg(feature = "geo")]
impl Ramp {
    /// The ramp of `values` on the midnight sequential scale, or `None` when there is no range to
    /// show (no values, or all equal). The values must already be finite.
    pub(super) fn of_values(values: &[f64]) -> Option<Self> {
        use crate::scale::{ColorScale, Scale};

        let lo = values.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        if !(hi > lo) {
            return None;
        }
        let scale = ColorScale::midnight_sequential((lo as f32, hi as f32))?;
        let slices = (0..RAMP_STEPS)
            .rev()
            .map(|i| {
                let t = (f64::from(i) + 0.5) / f64::from(RAMP_STEPS);
                scale.scale((lo + (hi - lo) * t) as f32)
            })
            .collect();
        let labels = super::r_format::format_labels(&[lo, hi]);
        Some(Self { slices, low: labels[0].clone(), high: labels[1].clone() })
    }

    /// The bar into the framebuffer, at `band_x` and `top`.
    pub(super) fn draw(&self, fb: &mut Framebuffer, band_x: u32, top: u32) {
        let x = band_x.saturating_add(PAD) as i32;
        let slice = RAMP_HEIGHT / RAMP_STEPS;
        for (i, colour) in self.slices.iter().enumerate() {
            let y = top.saturating_add(slice.saturating_mul(i as u32)) as i32;
            draw_rect(fb, x, y, RAMP_WIDTH, slice, *colour);
        }
    }

    /// The bar as SVG rectangles, with the maximum and minimum written beside it in `ink`.
    pub(super) fn svg(&self, mut svg: SvgEncoder, band_x: u32, top: u32, ink: Rgba) -> SvgEncoder {
        let x = (band_x + PAD) as f32;
        let slice = (RAMP_HEIGHT / RAMP_STEPS) as f32;
        for (i, colour) in self.slices.iter().enumerate() {
            let y = top as f32 + slice * i as f32;
            svg = svg.rect(x, y, RAMP_WIDTH as f32, slice, *colour);
        }
        let label_x = x + RAMP_WIDTH as f32 + 6.0;
        let top = top as f32;
        svg =
            svg.text_anchored(label_x, top + TEXT_PX, &self.high, TEXT_PX, ink, TextAnchor::Start);
        svg.text_anchored(
            label_x,
            top + RAMP_HEIGHT as f32,
            &self.low,
            TEXT_PX,
            ink,
            TextAnchor::Start,
        )
    }
}
