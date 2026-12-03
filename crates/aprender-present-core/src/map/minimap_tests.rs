//! Tests for the minimap (MAP-6, PMAT-7651). `minimap_viewport_rect_literal` was written first and
//! run RED against a stub before the implementation existed.

use super::*;

const EPS: f64 = 1e-9;

fn close(a: (f64, f64), b: (f64, f64)) -> bool {
    (a.0 - b.0).abs() <= EPS && (a.1 - b.1).abs() <= EPS
}

fn bounds(min: (f64, f64), max: (f64, f64)) -> Bounds {
    Bounds::new(min, max).expect("valid box")
}

fn camera(centre: (f64, f64), scale: f64, viewport: (f64, f64)) -> Camera2D {
    Camera2D::new(centre, scale, viewport).expect("valid camera")
}

fn world() -> Bounds {
    bounds((0.0, 0.0), (1000.0, 500.0))
}

fn minimap() -> Minimap {
    Minimap::new(world(), (200.0, 100.0)).expect("valid minimap")
}

fn assert_rect(rect: Bounds, min: (f64, f64), max: (f64, f64)) {
    assert!(
        close(rect.min(), min) && close(rect.max(), max),
        "got {:?}..{:?}, want {min:?}..{max:?}",
        rect.min(),
        rect.max()
    );
}

#[test]
fn minimap_viewport_rect_literal() {
    let m = minimap();
    let cam = camera((500.0, 250.0), 2.0, (400.0, 200.0));
    let rect = m.viewport_rect(&cam).expect("valid camera");
    assert_rect(rect, (80.0, 40.0), (120.0, 60.0));
    let w = m.world_at((100.0, 50.0)).expect("finite point");
    assert!(close(w, (500.0, 250.0)), "got {w:?}");
}

#[test]
fn minimap_fit_is_uniform_and_anchored_at_world_minimum() {
    // Scale is min(100/1000, 100/500) = 0.1 on both axes, so the fit is uniform and the world
    // minimum sits at pixel (0, 0). The world's bottom edge lands at pixel 50, not 100.
    let m = Minimap::new(world(), (100.0, 100.0)).expect("valid minimap");
    assert!(close(m.world_at((0.0, 0.0)).expect("finite"), (0.0, 0.0)));
    assert!(close(
        m.world_at((10.0, 10.0)).expect("finite"),
        (100.0, 100.0)
    ));
    assert!(close(
        m.world_at((100.0, 50.0)).expect("finite"),
        (1000.0, 500.0)
    ));
}

#[test]
fn minimap_viewport_rect_clamps_a_camera_partly_outside_the_world() {
    // Visible world x runs -50..150 and clamps to 0..150; y runs 200..300 and is unclamped.
    let m = minimap();
    let cam = camera((50.0, 250.0), 2.0, (400.0, 200.0));
    let rect = m.viewport_rect(&cam).expect("valid camera");
    assert_rect(rect, (0.0, 40.0), (30.0, 60.0));
}

#[test]
fn minimap_viewport_rect_of_a_camera_wholly_outside_collapses_to_the_edge() {
    // Visible world x runs -2100..-1900, which clamps to the single line x = 0.
    let m = minimap();
    let cam = camera((-2000.0, 250.0), 2.0, (400.0, 200.0));
    let rect = m.viewport_rect(&cam).expect("valid camera");
    assert_rect(rect, (0.0, 40.0), (0.0, 60.0));
}

#[test]
fn minimap_refuses_a_zero_area_world() {
    let zero_width = Minimap::new(bounds((5.0, 0.0), (5.0, 10.0)), (200.0, 100.0));
    assert_eq!(zero_width, Err(MapError::NonPositive("world width")));
    let zero_height = Minimap::new(bounds((0.0, 5.0), (10.0, 5.0)), (200.0, 100.0));
    assert_eq!(zero_height, Err(MapError::NonPositive("world height")));
}

#[test]
fn minimap_refuses_a_bad_size() {
    assert_eq!(
        Minimap::new(world(), (0.0, 100.0)),
        Err(MapError::NonPositive("minimap width"))
    );
    assert_eq!(
        Minimap::new(world(), (200.0, -1.0)),
        Err(MapError::NonPositive("minimap height"))
    );
    assert_eq!(
        Minimap::new(world(), (f64::NAN, 100.0)),
        Err(MapError::NonFinite("minimap width"))
    );
    assert_eq!(
        Minimap::new(world(), (1e13, 100.0)),
        Err(MapError::OutOfRange("minimap width"))
    );
}

#[test]
fn minimap_refuses_a_fit_scale_that_overflows() {
    // Both ratios are 1e12 / 1e-300 = 1e312, which overflows to infinity.
    let tiny = bounds((0.0, 0.0), (1e-300, 1e-300));
    assert_eq!(
        Minimap::new(tiny, (1e12, 1e12)),
        Err(MapError::NonFinite("minimap scale"))
    );
}

#[test]
fn world_at_refuses_a_result_that_a_tiny_fit_scale_blows_up() {
    // scale = 1e-300 / 1e12 = 1e-312 (subnormal): finite and positive, so `new` accepts it.
    let big = bounds((0.0, 0.0), (1e12, 1e12));
    let m = Minimap::new(big, (1e-300, 1e-300)).expect("subnormal fit scale is accepted");
    assert_eq!(
        m.world_at((1.0, 0.0)),
        Err(MapError::NonFinite("minimap world point"))
    );
    // Not subnormal: scale 1e-18, world_at(1e12) = 1e30, past MAX_COORD.
    let m = Minimap::new(big, (1e-6, 1e-6)).expect("small fit scale is accepted");
    assert_eq!(
        m.world_at((1e12, 0.0)),
        Err(MapError::OutOfRange("minimap world point"))
    );
}

#[test]
fn world_at_refuses_a_non_finite_or_out_of_range_point() {
    let m = minimap();
    assert_eq!(
        m.world_at((f64::NAN, 0.0)),
        Err(MapError::NonFinite("minimap point"))
    );
    assert_eq!(
        m.world_at((0.0, f64::INFINITY)),
        Err(MapError::NonFinite("minimap point"))
    );
    assert_eq!(
        m.world_at((1e13, 0.0)),
        Err(MapError::OutOfRange("minimap point"))
    );
}

#[test]
fn minimap_round_trips_over_literal_points() {
    let m = minimap();
    // Minimap pixel -> world -> pixel.
    for p in [
        (0.0, 0.0),
        (200.0, 100.0),
        (100.0, 50.0),
        (37.5, 12.25),
        (199.5, 0.5),
    ] {
        let w = m.world_at(p).expect("finite point");
        assert!(
            close(m.to_px(w), p),
            "pixel {p:?} came back as {:?}",
            m.to_px(w)
        );
    }
    // World -> pixel -> world.
    for w in [(0.0, 0.0), (1000.0, 500.0), (250.0, 125.0), (999.5, 0.25)] {
        let p = m.to_px(w);
        let back = m.world_at(p).expect("finite point");
        assert!(close(back, w), "world {w:?} came back as {back:?}");
    }
}
