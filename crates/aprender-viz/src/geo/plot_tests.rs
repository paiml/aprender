//! Tests for map plots through the grammar API: a polygon with a hole, a projection refusal.
//!
//! Geometry is chosen so every pixel is derivable by hand. The test projection is the identity
//! (`x = lon`, `y = lat`), so the outer ring `[0, 10] x [0, 10]` and the hole `[4, 6] x [4, 6]`
//! stay in degrees. The plot is 180 x 180 with the grey theme's margin of 40, so the plot area is
//! 100 x 100 pixels at the origin `(40, 40)`. The fit scales the 10 x 10 box by 10 px per unit,
//! north up: pixel `(px, py)` maps to `u = (px - 40) / 10`, `v = 10 - (py - 40) / 10`.

use super::plot::{fit_to_area, GeoProjection, POLYGON_FILL};
use super::projection::{GeoError, Mercator, Projection};
use crate::color::Rgba;
use crate::error::Error;
use crate::grammar::{scale_log10, Aes, Coord, Facet, GGPlot, Geom, Theme};

/// The identity projection, used only as a test double: `(lon, lat)` in, `(lon, lat)` out.
struct Identity;

impl Projection for Identity {
    fn forward(&self, lon_deg: f64, lat_deg: f64) -> Result<(f64, f64), GeoError> {
        Ok((lon_deg, lat_deg))
    }

    fn inverse(&self, x: f64, y: f64) -> Result<(f64, f64), GeoError> {
        Ok((x, y))
    }
}

fn square(lo: f64, hi: f64) -> Vec<(f64, f64)> {
    vec![(lo, lo), (hi, lo), (hi, hi), (lo, hi)]
}

/// One feature: the outer square `[0, 10]^2` with the hole `[4, 6]^2`.
fn square_with_hole() -> Vec<Vec<Vec<(f64, f64)>>> {
    vec![vec![square(0.0, 10.0), square(4.0, 6.0)]]
}

/// The plot with the square-with-hole under `coord`, sized so the plot area is 100 x 100.
fn map_plot(coord: Coord, features: Vec<Vec<Vec<(f64, f64)>>>) -> GGPlot {
    GGPlot::new().geom(Geom::polygon(features)).coord(coord).dimensions(180, 180)
}

#[test]
fn polygon_hole_is_unfilled_and_ring_is_filled_in_the_framebuffer() {
    let built = map_plot(Coord::geo(Identity), square_with_hole()).build().expect("builds");
    let fb = built.to_framebuffer().expect("draws");
    // Pixel (90, 90): centre (90.5, 90.5) maps to u = 5.05, v = 4.95, inside the hole.
    // The hole is not painted, so the panel background shows through.
    let panel = Rgba::rgb(235, 235, 235);
    assert_eq!(fb.get_pixel(90, 90), Some(panel), "hole pixel must stay unfilled");
    // Pixel (50, 90): centre (50.5, 90.5) maps to u = 1.05, v = 4.95, in the outer ring only.
    assert_eq!(fb.get_pixel(50, 90), Some(POLYGON_FILL), "ring pixel must be filled");
}

#[test]
fn polygon_emits_evenodd_svg_with_one_subpath_per_ring() {
    let built = map_plot(Coord::geo(Identity), square_with_hole()).build().expect("builds");
    let svg = built.to_svg().expect("renders");
    assert!(svg.contains(r#"fill-rule="evenodd""#), "SVG must carry the even-odd fill rule");
    // Two rings are two closed subpaths; the separator between them is "Z M" exactly once.
    assert_eq!(svg.matches("Z M").count(), 1, "outer ring and hole are separate subpaths");
}

#[test]
fn projection_domain_error_is_returned_not_skipped() {
    // Mercator refuses |lat| > 85. The vertex at lat 89 must fail the whole plot.
    let mercator = Mercator::new(0.0, 1.0).expect("valid Mercator parameters");
    let features = vec![vec![square(0.0, 10.0)], vec![vec![(0.0, 89.0), (1.0, 0.0), (2.0, 0.0)]]];
    let built = map_plot(Coord::geo(mercator), features).build().expect("builds");
    let err = built.to_framebuffer().expect_err("a refused vertex must fail the plot");
    assert!(matches!(err, Error::ScaleDomain(_)), "got {err:?}");
}

#[test]
fn non_polygon_layer_under_coord_geo_is_refused() {
    let built = GGPlot::new()
        .geom(Geom::point())
        .coord(Coord::geo(Identity))
        .dimensions(180, 180)
        .build()
        .expect("builds");
    let err = built.to_framebuffer().expect_err("only geom_polygon is drawn under coord_geo");
    assert!(matches!(err, Error::UnsupportedLayer(_)), "got {err:?}");
}

#[test]
fn maps_are_drawn_north_up_and_east_right() {
    // A north-west square [0,2]x[8,10] and a south-east square [8,10]x[0,2]: no mirror or flip
    // of this pair looks like itself. Pixel (50, 50) is u = 1.05, v = 8.95.
    let features = vec![
        vec![vec![(0.0, 8.0), (2.0, 8.0), (2.0, 10.0), (0.0, 10.0)]],
        vec![vec![(8.0, 0.0), (10.0, 0.0), (10.0, 2.0), (8.0, 2.0)]],
    ];
    let built = map_plot(Coord::geo(Identity), features).build().expect("builds");
    let fb = built.to_framebuffer().expect("draws");
    assert_eq!(fb.get_pixel(50, 50), Some(POLYGON_FILL), "north-west is top left");
    assert_eq!(fb.get_pixel(130, 130), Some(POLYGON_FILL), "south-east is bottom right");
    assert_ne!(fb.get_pixel(50, 130), Some(POLYGON_FILL), "south-west is empty");
    assert_ne!(fb.get_pixel(130, 50), Some(POLYGON_FILL), "north-east is empty");
}

#[test]
fn coord_geo_with_facets_is_refused() {
    let built =
        map_plot(Coord::geo(Identity), square_with_hole()).facet(Facet::wrap("region", 2)).build();
    let err = match built {
        Ok(plot) => plot.to_framebuffer().expect_err("facets are not drawn under coord_geo"),
        Err(err) => err,
    };
    assert!(matches!(err, Error::UnsupportedLayer("coord_geo with facets")), "got {err:?}");
}

#[test]
fn a_degenerate_ring_is_a_rendering_error() {
    let features = vec![vec![vec![(0.0, 0.0), (1.0, 1.0)]]];
    let built = map_plot(Coord::geo(Identity), features).build().expect("builds");
    let err = built.to_framebuffer().expect_err("two vertices do not bound an area");
    assert!(matches!(err, Error::Rendering(_)), "got {err:?}");
}

#[test]
fn fit_of_no_vertices_gives_no_rings() {
    assert!(fit_to_area(&Vec::new(), (0.0, 0.0, 100.0, 100.0)).is_empty());
}

/// Claim: `fit_to_area` silently drops a 0-vertex ring instead of reporting DegenerateRing.
#[test]
fn fit_keeps_a_zero_vertex_ring_as_an_empty_ring() {
    let plane = vec![vec![Vec::new(), square(0.0, 10.0)]];
    let fitted = fit_to_area(&plane, (0.0, 0.0, 100.0, 100.0));
    println!(
        "FIT_RINGS input={} output={:?}",
        plane[0].len(),
        fitted[0].iter().map(Vec::len).collect::<Vec<_>>()
    );
    assert_eq!(fitted.len(), 1, "feature dropped");
    assert_eq!(fitted[0].len(), 2, "ring dropped");
    assert!(fitted[0][0].is_empty());
}

#[test]
fn fit_of_a_flat_box_uses_the_other_axis_and_centres() {
    let plane = vec![vec![vec![(0.0, 3.0), (10.0, 3.0)]]];
    let fitted = fit_to_area(&plane, (0.0, 0.0, 100.0, 100.0));
    assert_eq!(fitted, vec![vec![vec![(0.0, 50.0), (100.0, 50.0)]]]);
}

#[test]
fn fit_of_a_single_point_collapses_to_the_centre() {
    let plane = vec![vec![vec![(7.0, 3.0), (7.0, 3.0)]]];
    let fitted = fit_to_area(&plane, (10.0, 20.0, 100.0, 60.0));
    assert_eq!(fitted, vec![vec![vec![(60.0, 50.0), (60.0, 50.0)]]]);
}

#[test]
fn geo_projection_debug_names_only_the_type() {
    assert_eq!(format!("{:?}", GeoProjection::new(Identity)), "GeoProjection");
    assert_eq!(GeoProjection::new(Identity).projection().inverse(1.0, 2.0), Ok((1.0, 2.0)));
}

// ---------------------------------------------------------------------------
// Review round 1 (MAP-1): spans that overflow f64 still fit finitely
// ---------------------------------------------------------------------------

#[test]
fn fit_of_an_extreme_span_stays_finite_and_inside_the_area() {
    // x1 - x0 and y1 - y0 are 2e308, which overflow to infinity. The fit works on halved values,
    // so every output point is finite and inside the 400 x 300 area at (10, 20). The scale is
    // 300 / 1e308 per halved unit, so the box is 300 px wide and centred at x = 60 .. 360.
    let plane = vec![vec![vec![(-1e308, -1e308), (1e308, 1e308), (-1e308, 1e308)]]];
    let out = fit_to_area(&plane, (10.0, 20.0, 400.0, 300.0));
    let points: Vec<(f64, f64)> = out.iter().flatten().flatten().copied().collect();
    assert_eq!(points.len(), 3);
    for (x, y) in points {
        assert!(x.is_finite() && y.is_finite(), "({x}, {y})");
        assert!((10.0..=410.0).contains(&x) && (20.0..=320.0).contains(&y), "({x}, {y})");
    }
}

// ---------------------------------------------------------------------------
// Review round 2 (MAP-1): a polygon under a non-map coord is refused; a ring with no vertices
// is a degenerate ring, even when it is the only ring
// ---------------------------------------------------------------------------

#[test]
fn polygon_under_a_non_map_coord_is_refused_at_build() {
    let plot = GGPlot::new().geom(Geom::polygon(square_with_hole())).dimensions(180, 180);
    let err = plot.build().expect_err("geom_polygon is drawn only under coord_geo");
    assert!(matches!(err, Error::UnsupportedCoord(_)), "got {err:?}");
}

#[test]
fn a_lone_zero_vertex_ring_is_a_rendering_error() {
    let features = vec![vec![Vec::new()]];
    let built = map_plot(Coord::geo(Identity), features).build().expect("builds");
    let err = built.to_framebuffer().expect_err("a ring with no vertices bounds no area");
    assert!(matches!(err, Error::Rendering(_)), "got {err:?}");
    let err = built.to_svg().expect_err("a ring with no vertices bounds no area");
    assert!(matches!(err, Error::Rendering(_)), "got {err:?}");
}

// ---------------------------------------------------------------------------
// Review round (MAP-1b): layout() does not draw maps, so it refuses them instead of returning
// an Ok layout that silently lacks the polygons or ignores the projection.
// ---------------------------------------------------------------------------

#[test]
fn polygon_layer_under_layout_is_refused() {
    let built = map_plot(Coord::geo(Identity), square_with_hole()).build().expect("builds");
    let err = built.layout().expect_err("layout() does not resolve geom_polygon");
    assert!(matches!(err, Error::UnsupportedLayer(_)), "got {err:?}");
}

#[test]
fn coord_geo_under_layout_is_refused() {
    let built = GGPlot::new()
        .geom(Geom::point())
        .coord(Coord::geo(Identity))
        .dimensions(180, 180)
        .build()
        .expect("builds");
    let err = built.layout().expect_err("layout() does not apply coord_geo");
    assert!(matches!(err, Error::UnsupportedCoord(_)), "got {err:?}");
}

// ---------------------------------------------------------------------------
// Review (MAP-1b, PMAT-7509): a position scale on a map is refused by both renderers. The map
// used to be drawn before the scale refusal ran, so `scale_x`/`scale_y` vanished with an Ok.
// ---------------------------------------------------------------------------

#[test]
fn position_scale_on_a_map_is_refused_by_to_framebuffer() {
    let plot = map_plot(Coord::geo(Identity), square_with_hole());
    let x = plot.clone().scale_x(scale_log10()).build().expect("builds");
    let err = x.to_framebuffer().expect_err("a map draws no scale_x");
    assert!(matches!(err, Error::Rendering(_)), "scale_x: got {err:?}");
    let y = plot.scale_y(scale_log10()).build().expect("builds");
    let err = y.to_framebuffer().expect_err("a map draws no scale_y");
    assert!(matches!(err, Error::Rendering(_)), "scale_y: got {err:?}");
}

#[test]
fn position_scale_on_a_map_is_refused_by_to_svg() {
    let plot = map_plot(Coord::geo(Identity), square_with_hole());
    let x = plot.clone().scale_x(scale_log10()).build().expect("builds");
    let err = x.to_svg().expect_err("a map draws no scale_x");
    assert!(matches!(err, Error::Rendering(_)), "scale_x: got {err:?}");
    let y = plot.scale_y(scale_log10()).build().expect("builds");
    let err = y.to_svg().expect_err("a map draws no scale_y");
    assert!(matches!(err, Error::Rendering(_)), "scale_y: got {err:?}");
}

// ---------------------------------------------------------------------------
// Review (MAP-1b, PMAT-7509): a polygon layer is filled with its own colour, in the framebuffer
// and in the SVG. POLYGON_FILL is the default for a layer with no colour, and only that.
// ---------------------------------------------------------------------------

/// The CSS form `rgb(r,g,b)` that the SVG encoder writes for an opaque colour.
fn css(c: Rgba) -> String {
    format!("rgb({},{},{})", c.r, c.g, c.b)
}

/// The north-west square `[0,2]x[8,10]`: pixels `40..60` by `40..60` of the 180 x 180 plot.
fn north_west() -> Vec<Vec<Vec<(f64, f64)>>> {
    vec![vec![vec![(0.0, 8.0), (2.0, 8.0), (2.0, 10.0), (0.0, 10.0)]]]
}

/// The south-east square `[8,10]x[0,2]`: pixels `120..140` by `120..140` of the 180 x 180 plot.
fn south_east() -> Vec<Vec<Vec<(f64, f64)>>> {
    vec![vec![vec![(8.0, 0.0), (10.0, 0.0), (10.0, 2.0), (8.0, 2.0)]]]
}

#[test]
fn explicit_layer_colour_fills_the_framebuffer_and_the_svg() {
    let layer = Geom::polygon(square_with_hole()).aes(Aes::new().color_value(Rgba::RED));
    let built = GGPlot::new()
        .geom(layer)
        .coord(Coord::geo(Identity))
        .dimensions(180, 180)
        .build()
        .expect("builds");
    let fb = built.to_framebuffer().expect("draws");
    // Pixel (50, 90) is in the outer ring only: it takes the layer colour, not the default.
    assert_eq!(fb.get_pixel(50, 90), Some(Rgba::RED), "the layer colour must fill the ring");
    // The hole still shows the panel: the colour changes the fill, not the even-odd rule.
    assert_eq!(fb.get_pixel(90, 90), Some(Rgba::rgb(235, 235, 235)), "hole stays unfilled");
    let svg = built.to_svg().expect("renders");
    assert!(
        svg.contains(r#"fill="rgb(255,0,0)" fill-rule="evenodd""#),
        "the SVG path must carry the layer colour"
    );
    assert!(!svg.contains(&css(POLYGON_FILL)), "the default fill must not appear");
}

#[test]
fn midnight_polygon_layers_take_two_different_palette_colours() {
    let palette = Theme::midnight().palette.expect("midnight has a palette");
    let built = GGPlot::new()
        .geom(Geom::polygon(north_west()))
        .geom(Geom::polygon(south_east()))
        .coord(Coord::geo(Identity))
        .theme(Theme::midnight())
        .dimensions(180, 180)
        .build()
        .expect("builds");
    let fb = built.to_framebuffer().expect("draws");
    // Layer 0 takes palette[0] and layer 1 takes palette[1]: the palette is not dropped.
    assert_eq!(fb.get_pixel(50, 50), Some(palette[0]), "layer 0 must take palette[0]");
    assert_eq!(fb.get_pixel(130, 130), Some(palette[1]), "layer 1 must take palette[1]");
    assert_ne!(palette[0], palette[1]);
    let svg = built.to_svg().expect("renders");
    assert!(svg.contains(&css(palette[0])), "SVG must carry palette[0]");
    assert!(svg.contains(&css(palette[1])), "SVG must carry palette[1]");
}

#[test]
fn a_layer_without_a_colour_keeps_the_default_fill() {
    // The golden three-shape SVG depends on this: no colour means POLYGON_FILL, unchanged.
    let built = map_plot(Coord::geo(Identity), square_with_hole()).build().expect("builds");
    let fb = built.to_framebuffer().expect("draws");
    assert_eq!(fb.get_pixel(50, 90), Some(POLYGON_FILL));
}

#[test]
fn a_margin_that_leaves_no_plot_area_is_a_rendering_error() {
    // 80 x 80 with the grey theme's margin of 40 on every side leaves no area to draw in.
    // Without this check the map rendered Ok with every vertex collapsed to one point.
    let built = GGPlot::new()
        .geom(Geom::polygon(square_with_hole()))
        .coord(Coord::geo(Identity))
        .dimensions(80, 80)
        .build()
        .expect("builds");
    let err = built.to_framebuffer().expect_err("no plot area must be refused");
    assert!(matches!(err, Error::Rendering(_)), "framebuffer: got {err:?}");
    let err = built.to_svg().expect_err("no plot area must be refused");
    assert!(matches!(err, Error::Rendering(_)), "svg: got {err:?}");
}

// ---------------------------------------------------------------------------
// PMAT-7509 map1b: a polygon layer draws only its fill. An aesthetic the map path does not draw
// (a colour, fill, size, shape or alpha mapping, or a fixed size or alpha) is refused by both
// renderers, and the error names it. A fixed fill is drawn, and takes precedence over a colour.
// ---------------------------------------------------------------------------

/// A north-west polygon layer carrying `aes` under the identity map. Both renderers must refuse
/// it with an [`Error::UnsupportedLayer`] that names `name`.
fn refused_by_both_renderers(aes: Aes, name: &str) {
    let layer = Geom::polygon(north_west()).aes(aes);
    let built = GGPlot::new()
        .geom(layer)
        .coord(Coord::geo(Identity))
        .dimensions(180, 180)
        .build()
        .expect("builds");
    let err = built.to_framebuffer().expect_err("an undrawn aesthetic must be refused");
    assert!(
        matches!(&err, Error::UnsupportedLayer(m) if m.contains(name)),
        "framebuffer: got {err:?}"
    );
    let err = built.to_svg().expect_err("an undrawn aesthetic must be refused");
    assert!(matches!(&err, Error::UnsupportedLayer(m) if m.contains(name)), "svg: got {err:?}");
}

#[test]
fn colour_column_on_a_polygon_is_refused_by_both_renderers() {
    refused_by_both_renderers(Aes::new().color("region"), "Aes::color");
}

#[test]
fn fill_column_on_a_polygon_is_refused_by_both_renderers() {
    refused_by_both_renderers(Aes::new().fill("region"), "Aes::fill");
}

#[test]
fn size_column_on_a_polygon_is_refused_by_both_renderers() {
    refused_by_both_renderers(Aes::new().size("population"), "Aes::size");
}

#[test]
fn fixed_size_on_a_polygon_is_refused_by_both_renderers() {
    refused_by_both_renderers(Aes::new().size_value(3.0), "Aes::size_value");
}

#[test]
fn shape_column_on_a_polygon_is_refused_by_both_renderers() {
    refused_by_both_renderers(Aes::new().shape("kind"), "Aes::shape");
}

#[test]
fn alpha_column_on_a_polygon_is_refused_by_both_renderers() {
    refused_by_both_renderers(Aes::new().alpha("share"), "Aes::alpha");
}

#[test]
fn fixed_alpha_on_a_polygon_is_refused_by_both_renderers() {
    refused_by_both_renderers(Aes::new().alpha_value(0.5), "Aes::alpha_value");
}

#[test]
fn colour_column_inherited_from_the_plot_is_refused_by_both_renderers() {
    // ggplot2 passes a plot-level mapping to every layer, so the polygon inherits the colour.
    let built = GGPlot::new()
        .aes(Aes::new().color("region"))
        .geom(Geom::polygon(north_west()))
        .coord(Coord::geo(Identity))
        .dimensions(180, 180)
        .build()
        .expect("builds");
    let err = built.to_framebuffer().expect_err("an inherited colour must be refused");
    assert!(matches!(&err, Error::UnsupportedLayer(m) if m.contains("Aes::color")), "fb: {err:?}");
    let err = built.to_svg().expect_err("an inherited colour must be refused");
    assert!(matches!(&err, Error::UnsupportedLayer(m) if m.contains("Aes::color")), "svg: {err:?}");
}

#[test]
fn fixed_fill_fills_the_framebuffer_and_the_svg_over_the_colour() {
    let blue = Rgba::rgb(0, 0, 255);
    let layer = Geom::polygon(north_west()).aes(Aes::new().color_value(Rgba::RED).fill_value(blue));
    let built = GGPlot::new()
        .geom(layer)
        .coord(Coord::geo(Identity))
        .dimensions(180, 180)
        .build()
        .expect("builds");
    let fb = built.to_framebuffer().expect("draws");
    assert_eq!(fb.get_pixel(50, 50), Some(blue), "the fixed fill must fill the layer");
    let svg = built.to_svg().expect("renders");
    assert!(svg.contains(&css(blue)), "the SVG must carry the fixed fill");
    assert!(!svg.contains(&css(Rgba::RED)), "the colour must not win over the fixed fill");
}
