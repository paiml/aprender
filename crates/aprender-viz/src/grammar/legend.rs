//! PMAT-7507: the colour key (legend) of a palette theme. A point plot coloured by a text column gets
//! one swatch and name per category; a hex map with values gets a ramp bar with its minimum and
//! maximum. The key sits in a band on the right of the figure, `WIDTH` px wide, and the panels or
//! the hexagons are laid out in what is left, so no data is drawn under it.
//!
//! The framebuffer carries the swatches and the ramp; the names and the value labels are text, so
//! they are written by the SVG only (the framebuffer has no font).

use std::collections::HashMap;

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
/// The most characters a name shows: the band's text width (about 68 px, less the swatch and its
/// gap) at roughly 6 px a glyph. A longer name ends in an ellipsis.
const NAME_CHARS: usize = 11;
/// The key row of the cells that name no category.
pub(super) const MISSING: &str = "(missing)";
/// More categories than this are summarised: the first `SHOWN_OF_MANY` are listed, then a count.
const MAX_LISTED: usize = 12;
const SHOWN_OF_MANY: usize = 11;
/// The ramp bar: `RAMP_STEPS` slices, at most `RAMP_HEIGHT` px tall and `RAMP_WIDTH` px wide.
#[cfg(feature = "geo")]
const RAMP_STEPS: u32 = 32;
#[cfg(feature = "geo")]
const RAMP_HEIGHT: u32 = 128;
#[cfg(feature = "geo")]
const RAMP_WIDTH: u32 = 12;

/// The category a cell names: its text, unless the text is blank. A missing cell, and text that is
/// only spaces, names no category and takes the grey of a missing value.
fn category_name(cell: &DataValue) -> Option<&str> {
    cell.as_str().filter(|s| !s.trim().is_empty())
}

/// The one category numbering of every text colour column of a plot: the names in order of first
/// appearance across all the columns, so a name has the same colour wherever it appears. `missing`
/// is whether any cell names no category (PMAT-7507).
pub(super) struct Numbering {
    names: Vec<String>,
    index: HashMap<String, usize>,
    missing: bool,
}

impl Numbering {
    /// The numbering of `columns`, each a text colour column with the row count of its layer. A
    /// column shorter than its layer's rows leaves the rest naming no category, so `missing` is set
    /// for them too: the key must list `(missing)` for every row the marks draw grey (PMAT-7507).
    pub(super) fn of<'a>(columns: impl IntoIterator<Item = (&'a [DataValue], usize)>) -> Self {
        let mut numbering = Self { names: Vec::new(), index: HashMap::new(), missing: false };
        for (cells, rows) in columns {
            for cell in cells {
                match category_name(cell) {
                    Some(name) if !numbering.index.contains_key(name) => {
                        numbering.index.insert(name.to_string(), numbering.names.len());
                        numbering.names.push(name.to_string());
                    }
                    Some(_) => {}
                    None => numbering.missing = true,
                }
            }
            if cells.len() < rows {
                numbering.missing = true;
            }
        }
        numbering
    }

    /// The number of categories, not counting the missing cells.
    pub(super) fn len(&self) -> usize {
        self.names.len()
    }

    /// The category number of `cell`: its place in the numbering, or `None` for a cell that names no
    /// category (PMAT-7507).
    pub(super) fn slot(&self, cell: &DataValue) -> Option<usize> {
        category_name(cell).and_then(|name| self.index.get(name)).copied()
    }

    /// The colour of `cell`: its category's `palette[k % len]` for the `k`-th category, or `grey`
    /// for a cell that names no category. `palette` must not be empty.
    pub(super) fn colour(&self, cell: &DataValue, palette: &[Rgba], grey: Rgba) -> Rgba {
        self.slot(cell).map_or(grey, |k| palette[k % palette.len()])
    }

    /// The key entries: each category with its colour, then `MISSING` in `grey` when any cell names
    /// no category. `palette` must not be empty.
    pub(super) fn entries(&self, palette: &[Rgba], grey: Rgba) -> Vec<(String, Rgba)> {
        let mut entries: Vec<(String, Rgba)> = self
            .names
            .iter()
            .enumerate()
            .map(|(k, name)| (name.clone(), palette[k % palette.len()]))
            .collect();
        if self.missing {
            entries.push((MISSING.to_string(), grey));
        }
        entries
    }
}

/// Whether the key band of a `width` px canvas leaves a plot area beside it: the same test
/// `refuse_without_plot_area` applies to the full canvas. The key is optional and the map is not,
/// so a band that leaves none is dropped and the plot takes the full width (PMAT-7629).
pub(super) fn band_leaves_plot_area(width: u32, margin: u32) -> bool {
    width.saturating_sub(WIDTH) > margin.saturating_mul(2)
}

/// How many key rows fit between `top` and `bottom` px. A row's swatch must end by `bottom`.
pub(super) fn rows_between(top: u32, bottom: u32) -> usize {
    let span = bottom.saturating_sub(top);
    if span < SWATCH {
        0
    } else {
        ((span - SWATCH) / ROW + 1) as usize
    }
}

/// `name` as the key shows it: at most `NAME_CHARS` characters, the last one "…" when it is cut.
/// The cut is on character boundaries, so non-ASCII names stay valid.
fn fit_name(name: &str) -> String {
    if name.chars().count() <= NAME_CHARS {
        return name.to_string();
    }
    let kept: String = name.chars().take(NAME_CHARS - 1).collect();
    format!("{kept}…")
}

/// A categorical key: the listed entries with their colours, and how many more were left out.
pub(super) struct Categories {
    shown: Vec<(String, Rgba)>,
    more: usize,
}

impl Categories {
    /// The key of `entries` in `rows` rows. Everything is listed when it fits in `rows` and there
    /// are at most `MAX_LISTED` entries; otherwise as many as fit, one row being kept for the
    /// "+N more" count. `None` when there is no row or no entry to show.
    pub(super) fn new(entries: Vec<(String, Rgba)>, rows: usize) -> Option<Self> {
        let total = entries.len();
        if total == 0 || rows == 0 {
            return None;
        }
        let cap = if total > MAX_LISTED { SHOWN_OF_MANY } else { total };
        let shown = if cap == total && total <= rows { total } else { cap.min(rows - 1) };
        let mut shown_entries = entries;
        shown_entries.truncate(shown);
        Some(Self { shown: shown_entries, more: total - shown })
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
        let x = band_x.saturating_add(PAD) as f32;
        for (i, (name, colour)) in self.shown.iter().enumerate() {
            let y = (top + ROW * i as u32) as f32;
            svg = svg.rect(x, y, SWATCH as f32, SWATCH as f32, *colour).text_anchored(
                x + SWATCH as f32 + 6.0,
                y + SWATCH as f32 - 1.0,
                &fit_name(name),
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

/// The height of a ramp bar that fits between `top` and `bottom` px: `RAMP_HEIGHT` px at most, in
/// whole steps. `None` when not even one step fits.
#[cfg(feature = "geo")]
pub(super) fn ramp_height(top: u32, bottom: u32) -> Option<u32> {
    let span = bottom.saturating_sub(top).min(RAMP_HEIGHT);
    let height = span / RAMP_STEPS * RAMP_STEPS;
    (height > 0).then_some(height)
}

/// A hex map's ramp bar: its slices from the top (the maximum) down to the bottom (the minimum),
/// with the two value labels.
#[cfg(feature = "geo")]
pub(super) struct Ramp {
    slices: Vec<Rgba>,
    height: u32,
    low: String,
    high: String,
}

#[cfg(feature = "geo")]
impl Ramp {
    /// The ramp of `values` on the midnight sequential scale, `height` px tall (from
    /// [`ramp_height`]), or `None` when there is no range to show (no values, or all equal). The
    /// values must already be finite.
    pub(super) fn of_values(values: &[f64], height: u32) -> Option<Self> {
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
        Some(Self { slices, height, low: labels[0].clone(), high: labels[1].clone() })
    }

    /// The bar into the framebuffer, at `band_x` and `top`.
    pub(super) fn draw(&self, fb: &mut Framebuffer, band_x: u32, top: u32) {
        let x = band_x.saturating_add(PAD) as i32;
        let slice = self.height / RAMP_STEPS;
        for (i, colour) in self.slices.iter().enumerate() {
            let y = top.saturating_add(slice.saturating_mul(i as u32)) as i32;
            draw_rect(fb, x, y, RAMP_WIDTH, slice, *colour);
        }
    }

    /// The bar as SVG rectangles, with the maximum and minimum written beside it in `ink`.
    pub(super) fn svg(&self, mut svg: SvgEncoder, band_x: u32, top: u32, ink: Rgba) -> SvgEncoder {
        let x = band_x.saturating_add(PAD) as f32;
        let slice = (self.height / RAMP_STEPS) as f32;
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
            top + self.height as f32,
            &self.low,
            TEXT_PX,
            ink,
            TextAnchor::Start,
        )
    }
}
