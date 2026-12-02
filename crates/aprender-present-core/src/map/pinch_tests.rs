//! Tests for the two-finger pinch gesture (MAP-6, #7652). Literal cases only: the camera
//! values are exact in binary, so the assertions compare with `==`.

use super::apply_pinch;
use crate::map::camera::Camera2D;
use crate::map::{MapError, MAX_COORD, MAX_SCALE};

const VIEW: (f64, f64) = (200.0, 100.0);

fn cam(centre: (f64, f64), scale: f64) -> Camera2D {
    Camera2D::new(centre, scale, VIEW).expect("valid camera")
}

/// Every stored field of the camera as bits, so "unchanged" means bit-identical.
fn bits(c: &Camera2D) -> [u64; 5] {
    let (cx, cy) = c.centre();
    let (vx, vy) = c.viewport();
    [
        cx.to_bits(),
        cy.to_bits(),
        c.scale().to_bits(),
        vx.to_bits(),
        vy.to_bits(),
    ]
}

#[test]
fn pinch_doubles_scale_about_midpoint() {
    let mut c = cam((0.0, 0.0), 1.0);
    let prev = [(90.0, 50.0), (110.0, 50.0)];
    let next = [(80.0, 50.0), (120.0, 50.0)];
    apply_pinch(&mut c, prev, next).expect("valid pinch");
    assert_eq!(c.scale(), 2.0);
    assert_eq!(c.centre(), (0.0, 0.0));
}

#[test]
fn pinch_pans_by_midpoint_movement() {
    let mut c = cam((0.0, 0.0), 1.0);
    let prev = [(90.0, 50.0), (110.0, 50.0)];
    let next = [(100.0, 50.0), (120.0, 50.0)];
    apply_pinch(&mut c, prev, next).expect("valid pinch");
    assert_eq!(c.centre(), (-10.0, 0.0));
    assert_eq!(c.scale(), 1.0);
}

#[test]
fn pinch_zero_distance_in_prev_leaves_camera_unchanged() {
    let mut c = cam((3.0, -4.0), 2.0);
    let before = bits(&c);
    let prev = [(90.0, 50.0), (90.0, 50.0)];
    let next = [(80.0, 50.0), (120.0, 50.0)];
    let err = apply_pinch(&mut c, prev, next).unwrap_err();
    assert_eq!(err, MapError::NonPositive("pinch distance"));
    assert_eq!(bits(&c), before);
}

#[test]
fn pinch_zero_distance_in_next_leaves_camera_unchanged() {
    let mut c = cam((3.0, -4.0), 2.0);
    let before = bits(&c);
    let prev = [(90.0, 50.0), (110.0, 50.0)];
    let next = [(100.0, 50.0), (100.0, 50.0)];
    let err = apply_pinch(&mut c, prev, next).unwrap_err();
    assert_eq!(err, MapError::NonPositive("pinch distance"));
    assert_eq!(bits(&c), before);
}

#[test]
fn pinch_nan_point_leaves_camera_unchanged() {
    let mut c = cam((3.0, -4.0), 2.0);
    let before = bits(&c);
    let prev = [(f64::NAN, 50.0), (110.0, 50.0)];
    let next = [(80.0, 50.0), (120.0, 50.0)];
    let err = apply_pinch(&mut c, prev, next).unwrap_err();
    assert_eq!(err, MapError::NonFinite("pinch point"));
    assert_eq!(bits(&c), before);
}

#[test]
fn pinch_scale_outside_zoom_range_leaves_camera_unchanged() {
    // Doubling the gap at the largest allowed scale would reach 2e9, past MAX_SCALE.
    let mut c = cam((0.0, 0.0), MAX_SCALE);
    let before = bits(&c);
    let prev = [(90.0, 50.0), (110.0, 50.0)];
    let next = [(80.0, 50.0), (120.0, 50.0)];
    let err = apply_pinch(&mut c, prev, next).unwrap_err();
    assert_eq!(err, MapError::OutOfRange("scale"));
    assert_eq!(bits(&c), before);
}

#[test]
fn pinch_pan_outside_coordinate_range_leaves_camera_unchanged() {
    // The midpoint moves by about 2e12, past MAX_COORD, so the pan step refuses.
    let mut c = cam((0.0, 0.0), 1.0);
    let before = bits(&c);
    let prev = [(-MAX_COORD, 0.0), (-MAX_COORD + 1.0, 0.0)];
    let next = [(MAX_COORD - 1.0, 0.0), (MAX_COORD, 0.0)];
    let err = apply_pinch(&mut c, prev, next).unwrap_err();
    assert_eq!(err, MapError::OutOfRange("pan"));
    assert_eq!(bits(&c), before);
}

/// An off-centre pinch whose midpoint also moves. The expected centre holds only when the pan
/// comes first and the zoom is anchored at the NEW midpoint: zooming first gives (-30, -15), and
/// anchoring at the screen centre gives (-20, -10).
#[test]
fn pinch_off_centre_pans_then_zooms_about_the_new_midpoint() {
    let mut c = cam((0.0, 0.0), 1.0);
    let prev = [(30.0, 20.0), (50.0, 20.0)];
    let next = [(40.0, 30.0), (80.0, 30.0)];
    apply_pinch(&mut c, prev, next).expect("valid pinch");
    assert_eq!(c.scale(), 2.0);
    assert_eq!(c.centre(), (-40.0, -20.0));
}
