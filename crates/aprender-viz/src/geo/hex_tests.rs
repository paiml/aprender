//! Tests for the hex grid (MAP-3, contract F-MAP-HEX-001).
//!
//! Layout used throughout: pointy-top hexes, circumradius `R`, cell `(q, r)` centred at
//! `(ox + R sqrt3 (q + r/2), oy + 1.5 R r)`. A cell is the hexagon of points within `R` of its
//! centre, with flat vertical sides at `x = cx +- sqrt3/2 R` and corners at `(cx, cy +- R)` and
//! `(cx +- sqrt3/2 R, cy +- R/2)`. Every expected area below is derived by hand from that
//! geometry and stated in a comment; none is read off the implementation under test.

use std::collections::{BTreeMap, BTreeSet};

use proptest::prelude::*;

use super::hex::{
    neighbours, polygon_area, rasterise, spread, AxialWindow, Cell, CellColumn, HexError, HexLayout,
};

/// The committed partly-cut fixture (see the `description` field inside the file).
const FIXTURE: &str = include_str!("testdata/hex_cut_fixture.json");

/// A counter-clockwise axis-aligned rectangle as one ring.
fn rect(x0: f64, y0: f64, x1: f64, y1: f64) -> Vec<(f64, f64)> {
    vec![(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
}

/// Midpoint of two pixel points.
fn midpoint(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    ((a.0 + b.0) / 2.0, (a.1 + b.1) / 2.0)
}

/// Euclidean distance between two pixel points.
fn dist(a: (f64, f64), b: (f64, f64)) -> f64 {
    ((a.0 - b.0).powi(2) + (a.1 - b.1).powi(2)).sqrt()
}

/// Sum of the areas in a rasterisation result.
fn total(cells: &[(Cell, f64)]) -> f64 {
    cells.iter().map(|(_, a)| a).sum()
}

/// The committed fixture, decoded.
struct Fixture {
    origin: (f64, f64),
    radius: f64,
    window: AxialWindow,
    rings: Vec<Vec<(f64, f64)>>,
    /// Reference cells with `k`, meaning area `k * sqrt3 / 8`.
    reference: Vec<(Cell, f64)>,
}

fn load_fixture() -> Fixture {
    let v: serde_json::Value = serde_json::from_str(FIXTURE).expect("fixture is valid JSON");
    let w = &v["window"];
    let window = AxialWindow::new(
        w[0].as_i64().expect("q_min"),
        w[1].as_i64().expect("q_max"),
        w[2].as_i64().expect("r_min"),
        w[3].as_i64().expect("r_max"),
    )
    .expect("fixture window is valid");
    let rings = v["rings"]
        .as_array()
        .expect("rings")
        .iter()
        .map(|ring| {
            ring.as_array()
                .expect("ring")
                .iter()
                .map(|p| (p[0].as_f64().expect("x"), p[1].as_f64().expect("y")))
                .collect()
        })
        .collect();
    let reference = v["cells"]
        .as_array()
        .expect("cells")
        .iter()
        .map(|e| {
            let cell = Cell { q: e["q"].as_i64().expect("q"), r: e["r"].as_i64().expect("r") };
            (cell, e["k"].as_f64().expect("k"))
        })
        .collect();
    Fixture {
        origin: (v["origin"][0].as_f64().expect("ox"), v["origin"][1].as_f64().expect("oy")),
        radius: v["radius"].as_f64().expect("radius"),
        window,
        rings,
        reference,
    }
}

/// FALSIFY-MAP-HEX-001: picking the centre of a cell returns that cell.
///
/// The window spans negative and positive q and r. Layouts cover unit radius at the origin,
/// an offset origin with a small radius, and a large radius far from the origin.
#[test]
fn falsify_map_hex_001_pick_centre_round_trip() {
    let layouts = [
        HexLayout::new((0.0, 0.0), 1.0).expect("valid layout"),
        HexLayout::new((1.5, -2.0), 0.7).expect("valid layout"),
        HexLayout::new((-30.0, 12.5), 250.0).expect("valid layout"),
    ];
    let window = AxialWindow::new(-6, 6, -6, 6).expect("valid window");
    for layout in layouts {
        for c in window.cells() {
            assert_eq!(layout.pick(layout.center(c)), Ok(c), "centre of {c:?} must pick {c:?}");
        }
    }
}

/// FALSIFY-MAP-HEX-002: overlap areas sum to the polygon area.
///
/// Hand-derived areas: the triangle with vertices (-2,-1), (3,-1), (0.5,2.5) has base 5 and
/// height 3.5, so area 8.75. The L shape is the 4 x 1 bottom bar plus the 1 x 2 upright,
/// area 4 + 2 = 6. The square [-3,3] x [-2,2] minus the hole [-1,1] x [-1,1] is 24 - 4 = 20.
#[test]
fn falsify_map_hex_002_area_is_conserved() {
    let layout = HexLayout::new((0.0, 0.0), 1.0).expect("valid layout");
    let window = AxialWindow::new(-6, 6, -6, 6).expect("valid window");
    let cases: [(&str, Vec<Vec<(f64, f64)>>, f64); 3] = [
        ("convex triangle", vec![vec![(-2.0, -1.0), (3.0, -1.0), (0.5, 2.5)]], 8.75),
        (
            "concave L",
            vec![vec![(0.0, 0.0), (4.0, 0.0), (4.0, 1.0), (1.0, 1.0), (1.0, 3.0), (0.0, 3.0)]],
            6.0,
        ),
        ("square with hole", vec![rect(-3.0, -2.0, 3.0, 2.0), rect(-1.0, -1.0, 1.0, 1.0)], 20.0),
    ];
    for (name, rings, area) in cases {
        let got = total(&rasterise(&layout, &window, &rings).expect("rasterises"));
        assert!(
            (got - area).abs() <= 1e-9 * area,
            "{name}: cell areas sum to {got}, expected {area}"
        );
        let a = polygon_area(&rings).expect("polygon has area");
        assert!((a - area).abs() <= 1e-9 * area, "{name}: polygon_area {a}");
    }
}

/// FALSIFY-MAP-HEX-003: spread values sum back to the value, and each cell gets its area share.
///
/// `v_c = value * a_c / A`. The areas must be unequal, or the share check proves nothing.
#[test]
fn falsify_map_hex_003_spread_sums_to_value() {
    let layout = HexLayout::new((0.0, 0.0), 1.0).expect("valid layout");
    let fx = load_fixture();
    let polygons = [fx.rings.clone(), vec![vec![(-2.0, -1.0), (3.0, -1.0), (0.5, 2.5)]]];
    for rings in polygons {
        let areas = rasterise(&layout, &fx.window, &rings).expect("rasterises");
        let a_max = areas.iter().map(|(_, a)| *a).fold(f64::NEG_INFINITY, f64::max);
        let a_min = areas.iter().map(|(_, a)| *a).fold(f64::INFINITY, f64::min);
        assert!(a_max > 2.0 * a_min, "areas must be unequal: min {a_min}, max {a_max}");
        let a_sum: f64 = areas.iter().map(|(_, a)| a).sum();
        for value in [7.5, -3.25, 0.0, 1e12, -1e12, 4.2e11] {
            let spread_values = spread(value, &areas).expect("spread");
            let sum: f64 = spread_values.iter().map(|(_, v)| v).sum();
            assert!((sum - value).abs() <= 1e-9 * value.abs(), "spread of {value} sums to {sum}");
            for (&(c, a), &(c2, v)) in areas.iter().zip(spread_values.iter()) {
                assert_eq!(c, c2, "spread keeps cell order");
                let want = value * (a / a_sum);
                assert!(
                    (v - want).abs() <= 1e-12 * value.abs(),
                    "cell {c:?} of spread {value}: got {v}, want value * a / A = {want}"
                );
            }
        }
    }
}

/// Shoelace area is translation invariant, so a square far from the origin must have its exact
/// area. Both squares have dyadic corners, so the true areas are exact: 1 and 100.
#[test]
fn polygon_area_is_exact_far_from_the_origin() {
    let cases = [
        ("unit square at 1e8", rect(1e8, 1e8, 1e8 + 1.0, 1e8 + 1.0), 1.0),
        ("10 x 10 square at 1e6", rect(1e6, 1e6, 1e6 + 10.0, 1e6 + 10.0), 100.0),
    ];
    for (name, ring, area) in cases {
        let got = polygon_area(&[ring]).expect("polygon has area");
        assert!((got - area).abs() <= 1e-12 * area, "{name}: polygon_area {got}, expected {area}");
    }
}

/// Clipping is exact far from the origin. The layout origin and a 1.5 x 1.0 square both sit near
/// (1e8, 1e8). Every coordinate is dyadic, so the inputs are exact and the covered area is 1.5.
#[test]
fn rasterise_conserves_area_far_from_the_origin() {
    let layout = HexLayout::new((1e8 + 0.5, 1e8 - 0.25), 1.0).expect("valid layout");
    let window = AxialWindow::new(-4, 4, -4, 4).expect("valid window");
    let square = vec![rect(1e8 + 0.25, 1e8 + 0.25, 1e8 + 1.75, 1e8 + 1.25)];
    let got = total(&rasterise(&layout, &window, &square).expect("rasterises"));
    assert!((got - 1.5).abs() <= 1e-9 * 1.5, "cell areas sum to {got}, expected 1.5");
}

/// A non-finite cell value is a typed error, and a refused add leaves the column unchanged.
#[test]
fn cell_column_rejects_non_finite_values() {
    let window = AxialWindow::new(0, 1, 0, 1).expect("valid window");
    let mut col = CellColumn::zeros(window);
    let c = Cell { q: 1, r: 1 };
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(col.add(c, bad), Err(HexError::NonFinite { what: "cell value" }), "{bad}");
    }
    assert!(col.values().iter().all(|&v| v == 0.0), "refused adds must not change the column");
}

/// FALSIFY-MAP-HEX-004: each cut-cell area matches the committed reference.
///
/// The reference lives in `testdata/hex_cut_fixture.json`, derived by hand there. Every
/// reached cell appears in the reference, and every reference cell is reached with area
/// `k * sqrt3 / 8`.
#[test]
fn falsify_map_hex_004_cut_cells_match_reference() {
    let fx = load_fixture();
    let layout = HexLayout::new(fx.origin, fx.radius).expect("fixture layout is valid");
    let got = rasterise(&layout, &fx.window, &fx.rings).expect("fixture rasterises");
    let unit = 3f64.sqrt() / 8.0;
    let tol = 1e-9 * 19.0 * unit;
    let got: BTreeMap<Cell, f64> = got.into_iter().collect();
    assert_eq!(got.len(), fx.reference.len(), "reached cell set differs");
    for (c, k) in &fx.reference {
        let a = got.get(c).copied().expect("reference cell is reached");
        assert!((a - k * unit).abs() <= tol, "cell {c:?}: got {a}, reference {}", k * unit);
    }
    let sum: f64 = got.values().sum();
    assert!((sum - 19.0 * unit).abs() <= tol, "polygon area {sum}");
}

/// FALSIFY-MAP-HEX-005: a point on a shared edge picks one of the two cells, the same each time.
///
/// The midpoint of two neighbouring centres lies on the edge they share, at the middle of it.
#[test]
fn falsify_map_hex_005_shared_edge_is_deterministic() {
    let layouts = [
        HexLayout::new((0.0, 0.0), 1.0).expect("valid layout"),
        HexLayout::new((1.5, -2.0), 0.7).expect("valid layout"),
    ];
    let pairs = [
        (Cell { q: 0, r: 0 }, Cell { q: 1, r: 0 }),
        (Cell { q: 0, r: 0 }, Cell { q: 0, r: 1 }),
        (Cell { q: 0, r: 0 }, Cell { q: -1, r: 1 }),
        (Cell { q: 2, r: -1 }, Cell { q: 2, r: 0 }),
        (Cell { q: -3, r: 2 }, Cell { q: -2, r: 1 }),
    ];
    for layout in layouts {
        for (a, b) in pairs {
            let p = midpoint(layout.center(a), layout.center(b));
            let first = layout.pick(p).expect("edge point is finite");
            assert!(first == a || first == b, "{p:?} picked {first:?}");
            for _ in 0..8 {
                assert_eq!(layout.pick(p), Ok(first), "repeated pick at {p:?}");
            }
        }
    }
}

/// Neighbour offsets, corner geometry and cell area.
#[test]
fn hex_neighbours_corners_and_area() {
    let layout = HexLayout::new((0.0, 0.0), 1.0).expect("valid layout");
    let s3 = 3f64.sqrt();
    let c = Cell { q: -2, r: 3 };
    let ns = neighbours(c);
    assert_eq!(BTreeSet::from(ns).len(), 6, "six distinct neighbours");
    for n in ns {
        let (dq, dr) = (n.q - c.q, n.r - c.r);
        let ds = -dq - dr;
        assert_eq!(dq.abs().max(dr.abs()).max(ds.abs()), 1, "{n:?} is adjacent");
        let d = dist(layout.center(c), layout.center(n));
        assert!((d - s3).abs() < 1e-12, "centre distance {d}");
    }
    // Hand: the corner at -30 degrees of the centre (0, 0) is (sqrt3/2, -1/2).
    let corners = layout.corners(Cell { q: 0, r: 0 });
    assert!((corners[0].0 - s3 / 2.0).abs() < 1e-12);
    assert!((corners[0].1 + 0.5).abs() < 1e-12);
    // Hand: the hexagon of circumradius 1 has area 3 sqrt3 / 2.
    assert!((layout.cell_area() - 1.5 * s3).abs() < 1e-12);
}

/// Layout validation: a radius that is not finite and positive, or a non-finite origin.
#[test]
fn hex_layout_rejects_bad_radius_and_origin() {
    for r in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(
            matches!(HexLayout::new((0.0, 0.0), r), Err(HexError::InvalidRadius(_))),
            "radius {r}"
        );
    }
    assert!(matches!(HexLayout::new((f64::NAN, 0.0), 1.0), Err(HexError::NonFinite { .. })));
    let layout = HexLayout::new((0.0, 0.0), 1.0).expect("valid layout");
    assert!(matches!(layout.pick((f64::NAN, 0.0)), Err(HexError::NonFinite { .. })));
    assert!(matches!(layout.pick((1e300, 0.0)), Err(HexError::OutOfRange { .. })));
}

/// Polygon validation: too few vertices, non-finite vertices, zero area, no rings.
#[test]
fn hex_rasterise_rejects_bad_polygons() {
    let layout = HexLayout::new((0.0, 0.0), 1.0).expect("valid layout");
    let window = AxialWindow::new(-6, 6, -6, 6).expect("valid window");
    assert_eq!(
        rasterise(&layout, &window, &[vec![(0.0, 0.0), (1.0, 0.0)]]),
        Err(HexError::RingTooShort { ring: 0, vertices: 2 })
    );
    let nan_ring = vec![vec![(0.0, 0.0), (f64::NAN, 0.0), (1.0, 1.0)]];
    assert_eq!(
        rasterise(&layout, &window, &nan_ring),
        Err(HexError::NonFiniteVertex { ring: 0, vertex: 1 })
    );
    let collinear = vec![vec![(0.0, 0.0), (1.0, 1.0), (2.0, 2.0)]];
    assert_eq!(rasterise(&layout, &window, &collinear), Err(HexError::ZeroArea));
    assert_eq!(rasterise(&layout, &window, &[]), Err(HexError::ZeroArea));
}

/// A polygon reaching outside the window, and a polygon that needs too many candidate cells.
#[test]
fn hex_rasterise_rejects_window_and_size() {
    let layout = HexLayout::new((0.0, 0.0), 1.0).expect("valid layout");
    let small = AxialWindow::new(0, 1, 0, 1).expect("valid window");
    let big = vec![rect(-3.0, -3.0, 3.0, 3.0)];
    assert!(matches!(rasterise(&layout, &small, &big), Err(HexError::OutsideWindow { .. })));
    // Hand: a 10 x 10 square at R = 1e-3 spans about 5774 x 6667 axial cells, about 3.8e7,
    // which is above the 4_000_000 candidate limit.
    let tiny = HexLayout::new((0.0, 0.0), 1e-3).expect("valid layout");
    let window = AxialWindow::new(-1, 1, -1, 1).expect("valid window");
    let square = vec![rect(0.0, 0.0, 10.0, 10.0)];
    assert!(matches!(rasterise(&tiny, &window, &square), Err(HexError::TooManyCells { .. })));
}

/// Spread and window/column validation.
#[test]
fn hex_spread_and_columns_reject_bad_inputs() {
    let c = Cell { q: 0, r: 0 };
    assert_eq!(spread(1.0, &[(c, 0.0)]), Err(HexError::ZeroArea));
    assert!(matches!(spread(f64::NAN, &[(c, 1.0)]), Err(HexError::NonFinite { .. })));
    assert_eq!(spread(1e13, &[(c, 1.0)]), Err(HexError::ValueOutOfRange { value: 1e13 }));
    assert_eq!(spread(1.0, &[(c, f64::NAN)]), Err(HexError::InvalidArea { index: 0 }));
    assert!(matches!(AxialWindow::new(1, 0, 0, 0), Err(HexError::InvalidWindow { .. })));

    let w = AxialWindow::new(-2, 2, -3, 1).expect("valid window");
    assert_eq!(w.len(), 25);
    let mut seen = vec![false; w.len()];
    for cell in w.cells() {
        let i = w.index_of(cell).expect("window cell has an index");
        assert!(!seen[i], "index {i} used twice");
        seen[i] = true;
    }
    assert!(seen.iter().all(|&s| s));
    assert_eq!(w.index_of(Cell { q: 3, r: 0 }), None);

    let mut col = CellColumn::zeros(w);
    col.add(Cell { q: -2, r: -3 }, 1.5).expect("in window");
    col.add(Cell { q: -2, r: -3 }, 0.5).expect("in window");
    assert_eq!(col.get(Cell { q: -2, r: -3 }), Some(2.0));
    assert_eq!(col.get(Cell { q: 0, r: 0 }), Some(0.0));
    assert_eq!(col.get(Cell { q: 3, r: 0 }), None);
    assert_eq!(col.values().len(), 25);
    assert_eq!(col.add(Cell { q: 0, r: 2 }, 1.0), Err(HexError::OutsideWindow { q: 0, r: 2 }));
}

proptest! {
    /// `pick` returns a cell whose centre is no farther from `p` than any neighbour's centre.
    #[test]
    fn pick_returns_nearest_centre(
        px in -25.0f64..25.0,
        py in -25.0f64..25.0,
        ox in -5.0f64..5.0,
        oy in -5.0f64..5.0,
        radius in 0.25f64..8.0,
    ) {
        let layout = HexLayout::new((ox, oy), radius).expect("valid layout");
        let p = (px, py);
        let c = layout.pick(p).expect("finite point");
        let d = dist(p, layout.center(c));
        for n in neighbours(c) {
            let dn = dist(p, layout.center(n));
            prop_assert!(d <= dn + 1e-9 * radius, "picked {c:?} at {d}, {n:?} at {dn}");
        }
    }

    /// Random triangles: cell areas sum to the triangle area and spread values sum to the value.
    #[test]
    fn random_triangles_conserve_area_and_value(
        ax in -3.0f64..3.0, ay in -3.0f64..3.0,
        bx in -3.0f64..3.0, by in -3.0f64..3.0,
        cx in -3.0f64..3.0, cy in -3.0f64..3.0,
        value in -1e6f64..1e6,
    ) {
        let area = 0.5 * ((bx - ax) * (cy - ay) - (cx - ax) * (by - ay)).abs();
        prop_assume!(area > 1e-3);
        let layout = HexLayout::new((0.0, 0.0), 1.0).expect("valid layout");
        let window = AxialWindow::new(-8, 8, -8, 8).expect("valid window");
        let rings = vec![vec![(ax, ay), (bx, by), (cx, cy)]];
        let cells = rasterise(&layout, &window, &rings).expect("triangle rasterises");
        prop_assert!((total(&cells) - area).abs() <= 1e-9 * area);
        let spread_values = spread(value, &cells).expect("spread");
        let sum: f64 = spread_values.iter().map(|(_, v)| v).sum();
        prop_assert!((sum - value).abs() <= 1e-9 * value.abs());
    }
}

#[test]
fn window_cell_count_is_bounded() {
    // 2^62 cells per axis overflows the bound; a 1x1 window is well inside it.
    assert!(matches!(
        AxialWindow::new(-(1 << 62), 1 << 62, 0, 0),
        Err(HexError::InvalidWindow { .. })
    ));
    assert!(AxialWindow::new(0, 0, 0, 0).is_ok());
}

/// The exact-pick bound is 2^48. A centre at or beyond it is refused with `OutOfRange`; it is
/// never a neighbouring cell. The brief's cell (3152519739159350, 1576259869579673) used to
/// pick `q - 1` at the old 2^52 bound (PMAT-7511 review round 2).
#[test]
fn pick_refuses_centres_beyond_the_coordinate_bound() {
    let layout = HexLayout::new((0.0, 0.0), 1.0).expect("valid layout");
    let beyond = 1i64 << 48;
    for c in [
        Cell { q: beyond + 1024, r: 0 },
        Cell { q: 0, r: -(beyond + 1024) },
        Cell { q: -(beyond + 1024), r: beyond + 1024 },
        Cell { q: 3_152_519_739_159_350, r: 1_576_259_869_579_673 },
    ] {
        assert!(
            matches!(layout.pick(layout.center(c)), Err(HexError::OutOfRange { .. })),
            "centre of {c:?} is beyond the exact-pick bound"
        );
    }
}

/// Centres just inside the 2^48 bound round-trip, in several directions.
#[test]
fn pick_round_trips_centres_just_inside_the_coordinate_bound() {
    let layout = HexLayout::new((0.0, 0.0), 1.0).expect("valid layout");
    let m = (1i64 << 48) - 1;
    for c in [
        Cell { q: m, r: 0 },
        Cell { q: 0, r: m },
        Cell { q: -m, r: m },
        Cell { q: m, r: -m },
        Cell { q: -m, r: 0 },
        Cell { q: m - 2, r: 1 },
        Cell { q: m - 3, r: m / 2 - 1 },
    ] {
        assert_eq!(layout.pick(layout.center(c)), Ok(c), "centre of {c:?} must pick {c:?}");
    }
}

/// An axial window cannot hold a coordinate at or beyond the exact-pick bound.
#[test]
fn window_refuses_coordinates_beyond_the_coordinate_bound() {
    let far = 1i64 << 50;
    let beyond = 1i64 << 48;
    assert!(matches!(AxialWindow::new(-far, -far + 1, 0, 0), Err(HexError::InvalidWindow { .. })));
    assert!(matches!(
        AxialWindow::new(0, 0, beyond, beyond + 1),
        Err(HexError::InvalidWindow { .. })
    ));
    assert!(matches!(AxialWindow::new(0, beyond, 0, 0), Err(HexError::InvalidWindow { .. })));
    assert!(AxialWindow::new(beyond - 2, beyond - 1, 0, 0).is_ok());
}

/// The layout's accessors return exactly what the validated constructor was given.
#[test]
fn hex_layout_accessors_return_the_given_origin_and_radius() {
    let layout = HexLayout::new((3.5, -2.0), 7.0).expect("valid layout");
    assert_eq!(layout.origin(), (3.5, -2.0));
    assert_eq!(layout.radius(), 7.0);
}

/// A validated window counts its cells as width times height, and is never empty.
#[test]
fn axial_window_len_and_emptiness() {
    let window = AxialWindow::new(-1, 1, 0, 2).expect("valid window");
    assert_eq!(window.len(), 9);
    assert!(!window.is_empty());
}

/// The cell bound is 2^24 cells exactly: a window at the bound is accepted, one cell more is
/// refused as `InvalidWindow`.
#[test]
fn axial_window_bound_is_exact_at_one_cell_over() {
    assert!(AxialWindow::new(0, 4095, 0, 4095).is_ok(), "2^24 cells is the bound");
    assert_eq!(
        AxialWindow::new(0, 4096, 0, 4095),
        Err(HexError::InvalidWindow { q_min: 0, q_max: 4096, r_min: 0, r_max: 4095 })
    );
}

/// A cell column is indexed by the window it was made over, and starts all-zero.
#[test]
fn cell_column_reports_its_window_and_starts_at_zero() {
    let window = AxialWindow::new(0, 1, 0, 1).expect("valid window");
    let column = CellColumn::zeros(window);
    assert_eq!(column.window(), &window);
    assert_eq!(column.values(), &[0.0; 4]);
}

/// Finite vertices whose shoelace sum overflows give a non-finite area: a typed error, not a NaN
/// or infinite area returned as a success.
#[test]
fn polygon_area_that_overflows_is_refused() {
    let big = 1e200;
    let square = vec![vec![(-big, -big), (big, -big), (big, big), (-big, big)]];
    assert_eq!(polygon_area(&square), Err(HexError::NonFinite { what: "polygon area" }));
}

/// Areas that are each finite but sum to infinity are refused as a non-finite sum, not spread.
#[test]
fn spread_with_an_overflowing_area_sum_is_refused() {
    let areas = [(Cell { q: 0, r: 0 }, f64::MAX), (Cell { q: 1, r: 0 }, f64::MAX)];
    assert_eq!(spread(1.0, &areas), Err(HexError::NonFinite { what: "area sum" }));
}
