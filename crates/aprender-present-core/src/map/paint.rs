//! Cell painting for the map lab (MAP-8, #7763).
//!
//! Pure functions from cell rectangles and one lens column to draw commands. Nothing here draws:
//! the browser lab hands the commands to the Canvas 2D renderer. A cell whose value did not change
//! gets an identical command, so a repaint of an unchanged cell is byte-for-byte the same.

use super::MapError;
use crate::draw::DrawCommand;
use crate::Rect;

/// Stub: replaced by the implementation after the RED commit.
pub fn grid_cells(_n: usize, _cols: usize, _side: f32) -> Result<Vec<Rect>, MapError> {
    Ok(Vec::new())
}

/// Stub: replaced by the implementation after the RED commit.
pub fn paint_cells(
    _cells: &[Rect],
    _values: &[f32],
    _min: f32,
    _max: f32,
) -> Result<Vec<DrawCommand>, MapError> {
    Ok(Vec::new())
}

#[cfg(test)]
#[path = "paint_tests.rs"]
mod tests;
