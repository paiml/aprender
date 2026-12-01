//! Tests for the MAP-2 smoke frame (APR-MAP-001 row MAP-2, PMAT-7510).
//!
//! The expected pixels are the literal values of the browser table in
//! `scripts/check_map2_smoke.sh`, not values read from `MAP2_FILL`. A one-channel change to the
//! fill colour in `map2_frame.rs` therefore turns these tests red, as it turns the browser smoke
//! red.

use super::*;

/// x, y, r, g, b, label. The same table as PIXELS in `scripts/check_map2_smoke.sh`.
const EXPECTED: [(u32, u32, u8, u8, u8, &str); 6] = [
    (128, 128, 31, 119, 180, "interior-centre"),
    (60, 128, 31, 119, 180, "interior-left"),
    (128, 200, 31, 119, 180, "interior-lower"),
    (10, 10, 255, 255, 255, "exterior-corner"),
    (250, 128, 255, 255, 255, "exterior-right"),
    (10, 128, 255, 255, 255, "exterior-left"),
];

#[test]
fn frame_is_the_map2_side_square() {
    let fb = render_smoke_frame().expect("the smoke frame renders");
    assert_eq!((fb.width(), fb.height()), (MAP2_SIDE, MAP2_SIDE));
}

#[test]
fn every_browser_pixel_has_the_expected_colour() {
    let fb = render_smoke_frame().expect("the smoke frame renders");
    for (x, y, r, g, b, label) in EXPECTED {
        assert_eq!(
            fb.get_pixel(x, y),
            Some(crate::color::Rgba::rgb(r, g, b)),
            "pixel {label} at ({x}, {y})"
        );
    }
}

#[test]
fn colours_are_the_literal_browser_values() {
    assert_eq!(MAP2_FILL, crate::color::Rgba::rgb(31, 119, 180));
    assert_eq!(MAP2_BACKGROUND, crate::color::Rgba::WHITE);
}

#[test]
fn one_projected_ring_of_four_vertices() {
    let rings = smoke_rings().expect("the smoke rings project");
    assert_eq!(rings.len(), 1);
    assert_eq!(rings[0].len(), 4);
    // Mercator maps the centre of the square to the centre of the canvas.
    let cx = rings[0].iter().map(|p| p.0).sum::<f64>() / 4.0;
    let cy = rings[0].iter().map(|p| p.1).sum::<f64>() / 4.0;
    assert!((cx - f64::from(MAP2_SIDE) / 2.0).abs() < 1e-9);
    assert!((cy - f64::from(MAP2_SIDE) / 2.0).abs() < 1e-9);
}
