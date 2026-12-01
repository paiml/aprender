//! Scatter and legend brushing for the map lab (APR-MAP-001 MAP-7, PMAT-7770).
//!
//! Target-neutral: pure functions from lens columns and pixel boxes to cell ids and draw
//! commands. The scatter plots one point per cell, x = the active lens value, y = a second lens
//! value, both in `[0, 1]`, with y growing upwards. The legend is the histogram of the active
//! lens over `LEGEND_DOMAIN`. The browser glue only reads pointers and paints the commands.

use std::collections::BTreeSet;

use super::{EntityId, MapError};
use crate::draw::DrawCommand;

/// Value domain of the legend, and of both scatter axes.
pub const LEGEND_DOMAIN: (f64, f64) = (0.0, 1.0);

/// Pixel position of one cell on a `size` scatter: x grows right, y grows up from the bottom.
///
/// Refuses a non-finite value and a size that is not finite and strictly positive.
#[allow(unused_variables)]
pub fn scatter_point(x: f32, y: f32, size: (f64, f64)) -> Result<(f64, f64), MapError> {
    Ok((0.0, 0.0))
}

/// Ids of the cells whose scatter point lies inside the box with corners `a` and `b`, both
/// edges included. The corners may come in either order.
///
/// `xs` and `ys` are parallel. Refuses unequal lengths and a non-finite corner.
#[allow(unused_variables)]
pub fn rect_cells(
    xs: &[f32],
    ys: &[f32],
    size: (f64, f64),
    a: (f64, f64),
    b: (f64, f64),
) -> Result<BTreeSet<EntityId>, MapError> {
    Ok(BTreeSet::new())
}

/// The value range under two legend x positions, in pixels from the left edge of a legend
/// `width` pixels wide. The positions may come in either order; positions outside the legend
/// clamp to its ends.
#[allow(unused_variables)]
pub fn legend_range(width: f64, x0: f64, x1: f64) -> Result<(f64, f64), MapError> {
    Ok((0.0, 0.0))
}

/// Ids of the cells whose value lies in `[lo, hi]`, both bounds included. A NaN value is never
/// selected. Refuses a non-finite bound and `lo > hi`.
#[allow(unused_variables)]
pub fn range_cells(values: &[f32], lo: f64, hi: f64) -> Result<BTreeSet<EntityId>, MapError> {
    Ok(BTreeSet::new())
}

/// One square mark per cell at its scatter point: lit when the cell id is in `lit`.
#[allow(unused_variables)]
pub fn scatter_commands(
    xs: &[f32],
    ys: &[f32],
    size: (f64, f64),
    lit: &BTreeSet<EntityId>,
) -> Result<Vec<DrawCommand>, MapError> {
    Ok(Vec::new())
}

/// One bar per histogram bin of `values` over `LEGEND_DOMAIN`, on a `size` legend. The tallest
/// bar fills the height.
#[allow(unused_variables)]
pub fn legend_commands(values: &[f32], size: (f64, f64)) -> Result<Vec<DrawCommand>, MapError> {
    Ok(Vec::new())
}

#[cfg(test)]
#[path = "brush_scatter_tests.rs"]
mod tests;
