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
use presentar_core::map::live::LiveColumns;
use presentar_core::map::{Camera2D, Layers, LensId, Renders};

/// Side of one lens cell in pixels.
pub const LENS_CELL_PX: u32 = 4;

/// Lens the canned scenario drives.
const ACTIVE: LensId = 1;
/// Columns of the canned lens column.
const COLS: u32 = 4;
/// Cells of the canned lens column (4 by 3).
const CELLS: u32 = 12;
/// Cell whose start value is 1.0, so a delta to 1.5 clamps to the same colour.
const SATURATED: u32 = 11;
/// Cell the canned delta changes from 5/12 to 1.0.
const DELTA_CELL: u32 = 5;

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

fn lens_err<E: std::fmt::Debug>(e: E) -> Error {
    Error::Rendering(format!("{e:?}"))
}

/// Values of the canned lens, or an error if it is not registered.
fn active_values(live: &LiveColumns) -> Result<&[f32]> {
    live.values(ACTIVE).ok_or_else(|| Error::Rendering(format!("lens {ACTIVE} is not registered")))
}

fn camera() -> Result<Camera2D> {
    Camera2D::new((0.0, 0.0), 10.0, (800.0, 600.0)).map_err(lens_err)
}

/// Registers the lens, applies the start values as seq 1 and paints them.
///
/// Cell `SATURATED` starts at 1.0, the others at `i / CELLS`.
fn start_column() -> Result<(LiveColumns, Layers, Framebuffer)> {
    let mut live = LiveColumns::default();
    live.register(ACTIVE, CELLS as usize).map_err(lens_err)?;
    let (mut cache, _) = Layers::new(camera()?, Some(ACTIVE));
    let init: Vec<(u32, f32)> = (0..CELLS)
        .map(|i| (i, if i == SATURATED { 1.0 } else { i as f32 / CELLS as f32 }))
        .collect();
    live.apply_batch(&mut cache, ACTIVE, 1, &init).map_err(lens_err)?;
    let values = active_values(&live)?;
    let fb = paint_lens_column(values, COLS)?;
    Ok((live, cache, fb))
}

/// Outcome of [`run_active_delta_scenario`]: the verdict and fingerprints of both frames.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LensScenario {
    /// The checker's verdict on the delta.
    pub check: DeltaCheck,
    /// Scheduler outcome of the delta.
    pub renders: Renders,
    /// Byte length of the frame before the delta.
    pub before_len: usize,
    /// Byte length of the frame after the delta.
    pub after_len: usize,
    /// FNV-1a hash of the frame before the delta.
    pub before_hash: u64,
    /// FNV-1a hash of the frame after the delta.
    pub after_hash: u64,
}

/// FNV-1a 64-bit hash of `bytes`. A fingerprint for the browser lab, not a security hash.
pub fn fnv1a(bytes: &[u8]) -> u64 {
    bytes
        .iter()
        .fold(0xcbf2_9ce4_8422_2325_u64, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3))
}

/// Runs the canned scenario: seq 1 sets the start values, seq 2 changes [`DELTA_CELL`] to 1.0,
/// and the frame after the delta is repainted from the mirror.
///
/// With `plant_no_op` the repaint is a paint of the start values, so the changed cell's pixels
/// do not move and the checker must report red. The browser lab runs both forms.
///
/// # Errors
///
/// Returns an error if the lens, the camera or the paint refuses its input.
pub fn run_active_delta_scenario(plant_no_op: bool) -> Result<LensScenario> {
    let (mut live, mut cache, before) = start_column()?;
    let before_vals = active_values(&live)?.to_vec();
    let outcome =
        live.apply_batch(&mut cache, ACTIVE, 2, &[(DELTA_CELL, 1.0)]).map_err(lens_err)?;
    let after_vals = active_values(&live)?.to_vec();
    let changed: Vec<u32> = (0..CELLS)
        .filter(|&i| before_vals[i as usize].to_bits() != after_vals[i as usize].to_bits())
        .collect();
    let after = if plant_no_op {
        paint_lens_column(&before_vals, COLS)?
    } else {
        paint_lens_column(&after_vals, COLS)?
    };
    let check = check_active_delta(&before, &after, COLS, &changed, outcome.renders);
    Ok(LensScenario {
        check,
        renders: outcome.renders,
        before_len: before.pixels().len(),
        after_len: after.pixels().len(),
        before_hash: fnv1a(before.pixels()),
        after_hash: fnv1a(after.pixels()),
    })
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
    if cols == 0 {
        // No grid to compare: refuse as a failed check rather than dividing by zero below.
        return DeltaCheck { failures: vec!["cols is 0: no lens grid to compare".to_string()] };
    }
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
