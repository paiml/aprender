//! Cell painting for the map lab (MAP-8, #7763).
//!
//! Pure functions from cell rectangles and one lens column to draw commands. Nothing here draws:
//! the browser lab hands the commands to the Canvas 2D renderer. A cell whose value did not change
//! gets an identical command, so a repaint of an unchanged cell is byte-for-byte the same.

use super::{check_finite, check_scale, MapError};
use crate::draw::{BoxStyle, DrawCommand};
use crate::{Color, CornerRadius, Rect};

/// Ramp colour at the minimum of the domain (blue end).
const LOW: [f64; 3] = [0.10, 0.20, 0.60];
/// Ramp colour at the maximum of the domain (yellow end).
const HIGH: [f64; 3] = [0.95, 0.85, 0.20];
/// Colour of a cell whose value is NaN or infinite. Grey, so it is neither ramp end.
const NO_DATA: [f32; 3] = [0.55, 0.55, 0.55];

/// Rectangles of `n` square cells of side `side` pixels, laid out row-major in `cols` columns.
///
/// Refuses zero columns, and a side that is not finite and strictly positive.
pub fn grid_cells(n: usize, cols: usize, side: f32) -> Result<Vec<Rect>, MapError> {
    if cols == 0 {
        return Err(MapError::NonPositive("columns"));
    }
    check_scale(f64::from(side), "cell side")?;
    Ok((0..n)
        .map(|i| {
            let (col, row) = (i % cols, i / cols);
            Rect::new(col as f32 * side, row as f32 * side, side, side)
        })
        .collect())
}

/// Fill colour of `value` on the linear ramp from `min` to `max`, clamped to the domain.
///
/// Arithmetic is in `f64`, so a domain wider than `f32::MAX` still yields a finite fraction.
/// Only called with finite `min < max`, which [`paint_cells`] checks first.
fn ramp(value: f32, min: f32, max: f32) -> Color {
    let span = f64::from(max) - f64::from(min);
    let t = ((f64::from(value) - f64::from(min)) / span).clamp(0.0, 1.0);
    let mix = |i: usize| (LOW[i] + (HIGH[i] - LOW[i]) * t) as f32;
    Color::rgb(mix(0), mix(1), mix(2))
}

/// Fill colour of one cell: the no-data grey when `value` is NaN or infinite, the ramp otherwise.
fn colour(value: f32, min: f32, max: f32) -> Color {
    if value.is_finite() {
        ramp(value, min, max)
    } else {
        Color::rgb(NO_DATA[0], NO_DATA[1], NO_DATA[2])
    }
}

/// One filled square-cornered rect per cell, coloured by its value on the ramp from `min` to `max`.
///
/// `cells` and `values` are parallel. Refuses unequal lengths, a `min` or `max` that is not finite,
/// and a `min` that is not below `max`. Every check runs before any command is built.
pub fn paint_cells(
    cells: &[Rect],
    values: &[f32],
    min: f32,
    max: f32,
) -> Result<Vec<DrawCommand>, MapError> {
    if cells.len() != values.len() {
        return Err(MapError::LengthMismatch);
    }
    check_finite(f64::from(min), "ramp minimum")?;
    check_finite(f64::from(max), "ramp maximum")?;
    if min >= max {
        return Err(MapError::OutOfRange("ramp"));
    }
    Ok(cells
        .iter()
        .zip(values)
        .map(|(cell, &value)| DrawCommand::Rect {
            bounds: *cell,
            radius: CornerRadius::ZERO,
            style: BoxStyle::fill(colour(value, min, max)),
        })
        .collect())
}

#[cfg(test)]
#[path = "paint_tests.rs"]
mod tests;
