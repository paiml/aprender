//! Dock placement for the map page (APR-MAP-001 MAP-7): where the map and the dock sit.
//!
//! Pure geometry over `f64`. Wide viewports get the dock as a column on the right; narrow ones
//! get it as a full-width bottom sheet.

use super::{check_scale, Bounds, MapError};

/// Widths at or below this are narrow: the dock is a bottom sheet. Wider viewports get a column.
pub const NARROW_MAX_WIDTH: f64 = 600.0;
/// Width of the dock column on wide viewports, in pixels.
pub const DOCK_WIDTH: f64 = 320.0;
/// Share of the viewport height that the bottom sheet takes on narrow viewports.
pub const SHEET_FRACTION: f64 = 0.4;

/// Splits a `width` x `height` viewport into `(map, dock)` boxes.
///
/// Above `NARROW_MAX_WIDTH` the dock is a `DOCK_WIDTH` column on the right. At or below it, the
/// dock is the full-width bottom `SHEET_FRACTION` of the height. Refuses a non-finite or
/// non-positive size.
pub fn dock_layout(width: f64, height: f64) -> Result<(Bounds, Bounds), MapError> {
    let width = check_scale(width, "width")?;
    let height = check_scale(height, "height")?;
    if width > NARROW_MAX_WIDTH {
        let split = width - DOCK_WIDTH;
        Ok((
            Bounds::new((0.0, 0.0), (split, height))?,
            Bounds::new((split, 0.0), (width, height))?,
        ))
    } else {
        let dock_top = height - height * SHEET_FRACTION;
        Ok((
            Bounds::new((0.0, 0.0), (width, dock_top))?,
            Bounds::new((0.0, dock_top), (width, height))?,
        ))
    }
}

#[cfg(test)]
#[path = "dock_layout_tests.rs"]
mod tests;
