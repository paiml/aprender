//! Two-finger pinch on the map camera (APR-MAP-001 MAP-6, #7652).
//!
//! A pinch pans the camera by the movement of the two-finger midpoint, then zooms about the
//! new midpoint by the ratio of the new finger gap to the previous one. Every check runs before
//! the camera is written: the step works on a copy and assigns it only on success, so a refused
//! gesture leaves the camera bit-identical.

use super::camera::Camera2D;
use super::{check_point, check_scale, MapError};

/// Distance between the two fingers. Both points are checked finite first, and a zero gap is
/// refused by `check_scale`.
fn finger_gap(fingers: [(f64, f64); 2]) -> Result<f64, MapError> {
    check_point(fingers[0], "pinch point")?;
    check_point(fingers[1], "pinch point")?;
    let gap = (fingers[1].0 - fingers[0].0).hypot(fingers[1].1 - fingers[0].1);
    check_scale(gap, "pinch distance")
}

/// Midpoint of the two fingers. Both points are finite and within `MAX_COORD`, so the sum is too.
fn midpoint(fingers: [(f64, f64); 2]) -> (f64, f64) {
    (
        (fingers[0].0 + fingers[1].0) / 2.0,
        (fingers[0].1 + fingers[1].1) / 2.0,
    )
}

/// Applies one pinch step from the previous to the current finger positions.
///
/// The camera is panned by the midpoint movement, then zoomed about the new midpoint by
/// `next gap / prev gap`. Leaves `camera` unchanged on error.
pub fn apply_pinch(
    camera: &mut Camera2D,
    prev: [(f64, f64); 2],
    next: [(f64, f64); 2],
) -> Result<(), MapError> {
    let prev_gap = finger_gap(prev)?;
    let next_gap = finger_gap(next)?;
    let (prev_mid, next_mid) = (midpoint(prev), midpoint(next));
    let mut trial = *camera;
    trial.pan(next_mid.0 - prev_mid.0, next_mid.1 - prev_mid.1)?;
    trial.zoom_about(next_mid, trial.scale() * (next_gap / prev_gap))?;
    *camera = trial;
    Ok(())
}

#[cfg(test)]
#[path = "pinch_tests.rs"]
mod tests;
