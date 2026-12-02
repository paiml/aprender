//! MAP-8 active-lens delta pixel check (APR-MAP-001 row MAP-8, PMAT-7782, refile of #7763).
//!
//! Target-neutral: `paint_lens_column` paints one lens column into an RGBA framebuffer, and
//! `check_active_delta` compares two paints of the same column after a delta batch. The check is
//! red when a changed cell's pixels did not change, when an unchanged cell's pixels did change, or
//! when the scheduler did not report exactly 1 lens, 0 base and 0 overlay renders.
//!
//! Cells are squares of [`LENS_CELL_PX`] pixels in row-major order. The browser lab reuses this
//! module through `wasm_map2`; the native tests here run in CI.

use crate::color::Rgba;
use crate::error::{Error, Result};
use crate::framebuffer::Framebuffer;
use presentar_core::map::Renders;

/// Side of one lens cell in pixels.
pub const LENS_CELL_PX: u32 = 4;

/// Colour of a value of 1.0 (and above). The same blue as the MAP-2 smoke polygon.
pub const LENS_HIGH: Rgba = Rgba::rgb(31, 119, 180);

/// Background behind the cells.
pub const LENS_BACKGROUND: Rgba = Rgba::WHITE;

/// Colour of one lens value: a linear ramp from white (0.0) to [`LENS_HIGH`] (1.0), clamped.
pub fn lens_colour(value: f32) -> Rgba {
    LENS_BACKGROUND.lerp(LENS_HIGH, value)
}

/// Paints `values` as a `cols`-wide grid of [`LENS_CELL_PX`] squares.
///
/// # Errors
///
/// Returns an error if `cols` is zero, if `values` is empty, or if its length is not a multiple
/// of `cols`.
pub fn paint_lens_column(values: &[f32], cols: u32) -> Result<Framebuffer> {
    if cols == 0 || values.is_empty() || values.len() % cols as usize != 0 {
        return Err(Error::Rendering(format!(
            "lens column of {} cells does not fill {cols} columns",
            values.len()
        )));
    }
    let rows =
        u32::try_from(values.len() / cols as usize).map_err(|e| Error::Rendering(e.to_string()))?;
    let mut fb = Framebuffer::new(cols * LENS_CELL_PX, rows * LENS_CELL_PX)?;
    fb.clear(LENS_BACKGROUND);
    for (id, &value) in values.iter().enumerate() {
        let (col, row) = (id as u32 % cols, id as u32 / cols);
        fb.fill_rect(
            col * LENS_CELL_PX,
            row * LENS_CELL_PX,
            LENS_CELL_PX,
            LENS_CELL_PX,
            lens_colour(value),
        );
    }
    Ok(fb)
}

/// Verdict of [`check_active_delta`]. Green when `failures` is empty.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeltaCheck {
    /// One line per violated rule, in cell order, then the render-count rule.
    pub failures: Vec<String>,
}

impl DeltaCheck {
    /// True when every rule holds.
    pub fn is_green(&self) -> bool {
        self.failures.is_empty()
    }
}

/// Pixels of cell `id` in a frame painted by [`paint_lens_column`] with `cols` columns.
fn cell_pixels(fb: &Framebuffer, id: u32, cols: u32) -> Vec<Option<Rgba>> {
    let (col, row) = (id % cols, id / cols);
    let (x0, y0) = (col * LENS_CELL_PX, row * LENS_CELL_PX);
    (0..LENS_CELL_PX)
        .flat_map(|dy| (0..LENS_CELL_PX).map(move |dx| (dx, dy)))
        .map(|(dx, dy)| fb.get_pixel(x0 + dx, y0 + dy))
        .collect()
}

/// Checks one delta to the active lens.
///
/// `before` and `after` are paints of the same lens column before and after the delta, with
/// `cols` cells per row. `changed` lists the cells whose value the delta changed. `renders` is
/// the outcome the scheduler reported for that delta.
pub fn check_active_delta(
    before: &Framebuffer,
    after: &Framebuffer,
    cols: u32,
    changed: &[u32],
    renders: Renders,
) -> DeltaCheck {
    let mut failures = Vec::new();
    let cells = (before.width() / LENS_CELL_PX) * (before.height() / LENS_CELL_PX);
    for id in 0..cells {
        let same = cell_pixels(before, id, cols) == cell_pixels(after, id, cols);
        let is_changed = changed.contains(&id);
        match (is_changed, same) {
            (true, true) => failures.push(format!("changed cell {id}: pixels unchanged")),
            (false, false) => failures.push(format!("unchanged cell {id}: pixels changed")),
            _ => {}
        }
    }
    let want = Renders { base: 0, lens: 1, overlay: 0 };
    if renders != want {
        failures.push(format!("renders {renders:?}, want {want:?}"));
    }
    DeltaCheck { failures }
}

#[cfg(test)]
#[path = "map2_lens_tests.rs"]
mod map2_lens_tests;
