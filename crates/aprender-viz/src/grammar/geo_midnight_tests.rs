//! PMAT-7507: map plots under the midnight theme (`geo` feature). Under a palette theme a
//! value-mapped fill (`geom_hex`) takes the midnight sequential ramp, and an unvalued polygon takes
//! the palette colour of its feature index. An explicit colour always wins. The default theme keeps
//! its own colours.

use crate::color::Rgba;
use crate::framebuffer::Framebuffer;
use crate::geo::hex::{Cell, HexLayout};
use crate::geo::plot::POLYGON_FILL;
use crate::geo::projection::{GeoError, Projection};
use crate::grammar::{Aes, Coord, GGPlot, Geom, Theme};
use crate::palette::CategoricalPalette;
use crate::scale::{ColorScale, Scale};

/// The identity projection, a test double: `(lon, lat)` in, `(lon, lat)` out.
struct Identity;

impl Projection for Identity {
    fn forward(&self, lon_deg: f64, lat_deg: f64) -> Result<(f64, f64), GeoError> {
        Ok((lon_deg, lat_deg))
    }

    fn inverse(&self, x: f64, y: f64) -> Result<(f64, f64), GeoError> {
        Ok((x, y))
    }
}

fn square(x0: f64) -> Vec<(f64, f64)> {
    vec![(x0, 0.0), (x0 + 1.0, 0.0), (x0 + 1.0, 1.0), (x0, 1.0)]
}

/// Two disjoint squares, each its own feature.
fn two_features() -> Vec<Vec<Vec<(f64, f64)>>> {
    vec![vec![square(0.0)], vec![square(2.0)]]
}

fn polygon_plot(theme: Theme) -> GGPlot {
    GGPlot::new()
        .geom(Geom::polygon(two_features()))
        .coord(Coord::geo(Identity))
        .theme(theme)
        .dimensions(180, 180)
}

fn hex_plot(theme: Theme) -> GGPlot {
    let layout = HexLayout::new((0.0, 0.0), 10.0).expect("valid layout");
    let cells =
        vec![(Cell { q: 0, r: 0 }, 0.0), (Cell { q: 1, r: 0 }, 5.0), (Cell { q: 0, r: 1 }, 10.0)];
    GGPlot::new().geom(Geom::hex(layout, cells)).theme(theme).dimensions(300, 300)
}

/// Exact-colour pixel count of a rendered framebuffer.
fn count(fb: &Framebuffer, c: Rgba) -> usize {
    (0..fb.height())
        .flat_map(|y| (0..fb.width()).map(move |x| (x, y)))
        .filter(|&(x, y)| fb.get_pixel(x, y) == Some(c))
        .count()
}

/// The SVG attribute an fill of `c` is written as.
fn fill_of(c: Rgba) -> String {
    format!("fill=\"rgb({},{},{})\"", c.r, c.g, c.b)
}

fn gold() -> Rgba {
    CategoricalPalette::colour(0)
}

fn blue() -> Rgba {
    CategoricalPalette::colour(1)
}

#[test]
fn midnight_hex_fills_run_the_midnight_ramp_with_no_black() {
    let plot = hex_plot(Theme::midnight()).build().expect("builds");
    let fb = plot.to_framebuffer().expect("renders");
    let ramp = ColorScale::midnight_sequential((0.0, 10.0)).expect("valid domain");
    let (low, high) = (ramp.scale(0.0), ramp.scale(10.0));
    assert!(count(&fb, low) > 0, "the lowest value takes the ramp's start colour");
    assert!(count(&fb, high) > 0, "the highest value takes the ramp's end colour");
    assert_eq!(count(&fb, Rgba::BLACK), 0, "no black mark on midnight");
    let svg = plot.to_svg().expect("renders");
    assert!(svg.contains(&fill_of(low)), "svg: the lowest value takes the ramp's start colour");
    assert!(svg.contains(&fill_of(high)), "svg: the highest value takes the ramp's end colour");
}

#[test]
fn midnight_hex_with_a_fixed_colour_is_still_refused() {
    let layout = HexLayout::new((0.0, 0.0), 10.0).expect("valid layout");
    let cells =
        vec![(Cell { q: 0, r: 0 }, 0.0), (Cell { q: 1, r: 0 }, 5.0), (Cell { q: 0, r: 1 }, 10.0)];
    let plot = GGPlot::new()
        .geom(Geom::hex(layout, cells).aes(Aes::new().color_value(Rgba::RED)))
        .theme(Theme::midnight())
        .dimensions(180, 180)
        .build()
        .expect("builds");
    let err = plot.to_framebuffer().expect_err("a fixed hex colour is refused, not dropped");
    assert!(
        matches!(err, crate::error::Error::UnsupportedLayer(_)),
        "refused as UnsupportedLayer: {err:?}"
    );
}

#[test]
fn midnight_hex_without_a_fixed_colour_runs_the_midnight_ramp() {
    let layout = HexLayout::new((0.0, 0.0), 10.0).expect("valid layout");
    let cells =
        vec![(Cell { q: 0, r: 0 }, 0.0), (Cell { q: 1, r: 0 }, 5.0), (Cell { q: 0, r: 1 }, 10.0)];
    let plot = GGPlot::new()
        .geom(Geom::hex(layout, cells))
        .theme(Theme::midnight())
        .dimensions(180, 180)
        .build()
        .expect("builds");
    let fb = plot.to_framebuffer().expect("renders");
    let ramp = ColorScale::midnight_sequential((0.0, 10.0)).expect("valid domain");
    assert!(count(&fb, ramp.scale(0.0)) > 0, "the lowest value takes the ramp's start colour");
    assert!(count(&fb, ramp.scale(10.0)) > 0, "the highest value takes the ramp's end colour");
    assert_eq!(count(&fb, Rgba::BLACK), 0, "no black mark on midnight");
}

#[test]
fn default_theme_keeps_the_viridis_hex_scale() {
    let fb = hex_plot(Theme::grey()).build().expect("builds").to_framebuffer().expect("renders");
    let ramp = ColorScale::midnight_sequential((0.0, 10.0)).expect("valid domain");
    assert_eq!(count(&fb, ramp.scale(0.0)), 0, "the default theme never takes the midnight ramp");
}

#[test]
fn midnight_unvalued_polygons_take_gold_and_blue() {
    let plot = polygon_plot(Theme::midnight()).build().expect("builds");
    let fb = plot.to_framebuffer().expect("renders");
    assert!(count(&fb, gold()) > 0, "the first feature is gold");
    assert!(count(&fb, blue()) > 0, "the second feature is blue");
    assert_eq!(count(&fb, Rgba::BLACK), 0, "no black mark on midnight");
    let svg = plot.to_svg().expect("renders");
    assert!(svg.contains(&fill_of(gold())), "svg: the first feature is gold");
    assert!(svg.contains(&fill_of(blue())), "svg: the second feature is blue");
}

#[test]
fn explicit_layer_colour_wins_under_midnight() {
    let plot = GGPlot::new()
        .geom(Geom::polygon(two_features()).aes(Aes::new().color_value(Rgba::RED)))
        .coord(Coord::geo(Identity))
        .theme(Theme::midnight())
        .dimensions(180, 180)
        .build()
        .expect("builds");
    let fb = plot.to_framebuffer().expect("renders");
    assert!(count(&fb, Rgba::RED) > 0, "the layer's own colour is drawn");
    assert_eq!(count(&fb, gold()), 0, "the palette does not override an explicit colour");
    assert_eq!(count(&fb, blue()), 0, "the palette does not override an explicit colour");
}

#[test]
fn explicit_plot_colour_wins_under_midnight() {
    let plot = GGPlot::new()
        .geom(Geom::polygon(two_features()))
        .aes(Aes::new().color_value(Rgba::RED))
        .coord(Coord::geo(Identity))
        .theme(Theme::midnight())
        .dimensions(180, 180)
        .build()
        .expect("builds");
    let fb = plot.to_framebuffer().expect("renders");
    assert!(count(&fb, Rgba::RED) > 0, "the plot's own colour is drawn");
    assert_eq!(count(&fb, gold()), 0, "the palette does not override a plot colour");
}

#[test]
fn default_theme_keeps_the_polygon_fill() {
    let fb =
        polygon_plot(Theme::grey()).build().expect("builds").to_framebuffer().expect("renders");
    assert!(count(&fb, POLYGON_FILL) > 0, "the default theme keeps the polygon fill");
    assert_eq!(count(&fb, gold()), 0, "the default theme takes no palette colour");
    assert_eq!(count(&fb, blue()), 0, "the default theme takes no palette colour");
}

/// The midnight grid colour, which is the map outline colour (PMAT-7507).
fn outline() -> Rgba {
    Rgba::rgb(0x2A, 0x35, 0x52)
}

/// The SVG attribute an outline of `c` is written as.
fn stroke_of(c: Rgba) -> String {
    format!("stroke=\"rgb({},{},{})\"", c.r, c.g, c.b)
}

/// Two squares sharing the edge at x = 1.
fn adjacent_features() -> Vec<Vec<Vec<(f64, f64)>>> {
    vec![vec![square(0.0)], vec![square(1.0)]]
}

/// One feature: a 3 by 3 square with a 1 by 1 square hole in its middle.
fn holed_feature() -> Vec<Vec<Vec<(f64, f64)>>> {
    let outer = vec![(0.0, 0.0), (3.0, 0.0), (3.0, 3.0), (0.0, 3.0)];
    let hole = vec![(1.0, 1.0), (2.0, 1.0), (2.0, 2.0), (1.0, 2.0)];
    vec![vec![outer, hole]]
}

fn feature_plot(features: Vec<Vec<Vec<(f64, f64)>>>, theme: Theme) -> GGPlot {
    GGPlot::new()
        .geom(Geom::polygon(features))
        .coord(Coord::geo(Identity))
        .theme(theme)
        .dimensions(180, 180)
}

#[test]
fn midnight_theme_carries_the_grid_colour_as_map_border() {
    assert_eq!(Theme::midnight().map_border, Some(outline()));
    assert_eq!(Theme::grey().map_border, None);
}

#[test]
fn midnight_adjacent_polygons_have_a_border_between_them() {
    let plot = feature_plot(adjacent_features(), Theme::midnight()).build().expect("builds");
    let fb = plot.to_framebuffer().expect("renders");
    assert!(count(&fb, outline()) > 0, "no border drawn between the two regions");
    let svg = plot.to_svg().expect("renders");
    assert!(svg.contains(&stroke_of(outline())), "svg: no outline on the regions");
}

#[test]
fn midnight_hex_map_has_borders_round_every_hexagon() {
    let plot = hex_plot(Theme::midnight()).build().expect("builds");
    let fb = plot.to_framebuffer().expect("renders");
    assert!(count(&fb, outline()) > 0, "no border drawn round the hexagons");
    let svg = plot.to_svg().expect("renders");
    assert!(svg.contains(&stroke_of(outline())), "svg: no outline on the hexagons");
}

#[test]
fn midnight_polygon_holes_get_a_border_too() {
    let outer_only = vec![vec![vec![(0.0, 0.0), (3.0, 0.0), (3.0, 3.0), (0.0, 3.0)]]];
    let without_hole = feature_plot(outer_only, Theme::midnight())
        .build()
        .expect("builds")
        .to_framebuffer()
        .expect("renders");
    let with_hole = feature_plot(holed_feature(), Theme::midnight())
        .build()
        .expect("builds")
        .to_framebuffer()
        .expect("renders");
    assert!(
        count(&with_hole, outline()) > count(&without_hole, outline()),
        "the hole's edge has no border"
    );
}

#[test]
fn default_theme_draws_no_map_border() {
    let poly = feature_plot(adjacent_features(), Theme::grey());
    let fb = poly.build().expect("builds").to_framebuffer().expect("renders");
    assert_eq!(count(&fb, outline()), 0, "the default theme drew an outline");
    let svg = feature_plot(adjacent_features(), Theme::grey())
        .build()
        .expect("builds")
        .to_svg()
        .expect("renders");
    assert!(!svg.contains("stroke="), "svg: the default theme drew a stroke");
    let hex = hex_plot(Theme::grey()).build().expect("builds");
    let hex_svg = hex.to_svg().expect("renders");
    assert!(!hex_svg.contains("stroke="), "svg: the default theme drew a hex stroke");
}

/// A `side` x `side` block of hexagons, each valued by its axial position.
fn dense_hex_plot(theme: Theme, side: i64) -> GGPlot {
    let layout = HexLayout::new((0.0, 0.0), 10.0).expect("valid layout");
    let cells: Vec<(Cell, f64)> =
        (0..side).flat_map(|q| (0..side).map(move |r| (Cell { q, r }, (q + r) as f64))).collect();
    GGPlot::new().geom(Geom::hex(layout, cells)).theme(theme).dimensions(300, 300)
}

#[test]
fn midnight_dense_hex_map_draws_no_outlines() {
    // About 1000 hexagons in 180 x 180 px: each is a few pixels across, under the 6 px floor.
    let plot = dense_hex_plot(Theme::midnight(), 32).build().expect("builds");
    let fb = plot.to_framebuffer().expect("renders");
    assert_eq!(count(&fb, outline()), 0, "hexagons under 6 px across take no outline");
    let svg = plot.to_svg().expect("renders");
    assert!(!svg.contains(&stroke_of(outline())), "svg: a tiny hexagon drew an outline");
}

#[test]
fn midnight_coarse_hex_map_keeps_its_outlines() {
    let plot = hex_plot(Theme::midnight()).build().expect("builds");
    let fb = plot.to_framebuffer().expect("renders");
    assert!(count(&fb, outline()) > 0, "a coarse hex map still draws its outlines");
    let svg = plot.to_svg().expect("renders");
    assert!(svg.contains(&stroke_of(outline())), "svg: a coarse hex map lost its outlines");
}

#[test]
fn palette_none_keeps_outlines_on_tiny_hexagons() {
    // The 6 px floor is a palette-theme rule: with no palette every hexagon keeps its outline,
    // even the tiny ones the midnight map drops (PMAT-7507).
    let theme = Theme { palette: None, ..Theme::midnight() };
    let plot = dense_hex_plot(theme, 32).build().expect("builds");
    let svg = plot.to_svg().expect("renders");
    assert!(svg.contains(&stroke_of(outline())), "svg: a palette-free map dropped its outlines");
}

/// A ramp key needs a range: no values, or values that are all equal, give no key at all.
#[test]
fn a_hex_fill_with_no_range_has_no_ramp_key() {
    assert!(super::legend::Ramp::of_values(&[], 100).is_none(), "no values, no key");
    assert!(super::legend::Ramp::of_values(&[5.0, 5.0], 100).is_none(), "flat values, no key");
}

/// The key belongs to a single `geom_hex` plot. A map with two polygon layers has none, so the
/// midnight ramp's ends never appear, while its polygons still draw in the palette.
#[test]
fn two_polygon_layers_under_midnight_draw_no_ramp_key() {
    let plot = GGPlot::new()
        .geom(Geom::polygon(two_features()))
        .geom(Geom::polygon(vec![vec![square(4.0)]]))
        .coord(Coord::geo(Identity))
        .theme(Theme::midnight())
        .dimensions(180, 180)
        .build()
        .expect("builds");
    let fb = plot.to_framebuffer().expect("renders");
    let ramp = ColorScale::midnight_sequential((0.0, 10.0)).expect("valid domain");
    assert!(count(&fb, gold()) > 0, "the first layer's first feature is drawn");
    assert_eq!(count(&fb, ramp.scale(0.0)), 0, "no ramp key without a single geom_hex");
    // The ramp's top colour is the palette's gold, so colour counts cannot tell a key apart. The
    // right margin is outside the plot area and holds only the background when no key is drawn.
    let edge = fb.get_pixel(fb.width() - 1, fb.height() / 2);
    assert_eq!(edge, Some(Theme::midnight().background), "no ramp key in the right margin");
}

/// A valued hex map `width` px wide and 300 px tall, under the midnight theme (PMAT-7629).
fn valued_hex_at(width: u32) -> GGPlot {
    let layout = HexLayout::new((0.0, 0.0), 10.0).expect("valid layout");
    let cells =
        vec![(Cell { q: 0, r: 0 }, 0.0), (Cell { q: 1, r: 0 }, 5.0), (Cell { q: 0, r: 1 }, 10.0)];
    GGPlot::new().geom(Geom::hex(layout, cells)).theme(Theme::midnight()).dimensions(width, 300)
}

/// PMAT-7629: the key is optional and the map is not. At width 150 the 96 px key band would leave
/// the hexagons no width, so the key is dropped and the hexagons take the full plot area.
#[test]
fn midnight_hex_key_is_dropped_when_it_leaves_no_plot_area() {
    let plot = valued_hex_at(150).build().expect("builds");
    let fb = plot.to_framebuffer().expect("renders");
    let ramp = ColorScale::midnight_sequential((0.0, 10.0)).expect("valid domain");
    assert!(count(&fb, ramp.scale(10.0)) > 0, "the hexagons have no width: no hex pixels");
    let svg = plot.to_svg().expect("renders");
    assert!(!svg.contains(">10</text>"), "svg: a key was drawn beside no plot area");
}

/// The key stays when the plot area fits beside it.
#[test]
fn midnight_hex_key_is_kept_on_a_wide_plot() {
    let svg = valued_hex_at(300).build().expect("builds").to_svg().expect("renders");
    assert!(svg.contains(">10</text>"), "svg: the key is missing on a wide plot");
}

/// Width 80 less two 40 px margins leaves no plot area even without the key, so the map is still
/// refused by both renderers (PMAT-7629).
#[test]
fn midnight_hex_with_no_plot_area_without_key_is_still_refused() {
    let plot = valued_hex_at(80).build().expect("builds");
    assert!(plot.to_framebuffer().is_err(), "framebuffer: a map with no plot area was not refused");
    assert!(plot.to_svg().is_err(), "svg: a map with no plot area was not refused");
}
