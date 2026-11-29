//! PMAT-7507: on a palette theme an area series fills every pixel column between two consecutive
//! points, down to the baseline, under the top edge drawn between them. Each column of a series is
//! blended once, the SVG embeds the same raster, and a theme with no palette keeps the slices at
//! the points alone, byte for byte.

use crate::color::Rgba;
use crate::framebuffer::Framebuffer;
use crate::grammar::{Aes, Coord, DataFrame, Facet, GGPlot, Geom, Theme};
use crate::output::PngEncoder;
use base64::{engine::general_purpose::STANDARD, Engine};

/// The plot of an area of `xs` and `ys` in red at `alpha`, on `theme`, 300 by 200 px.
fn area_plot(theme: Theme, xs: &[f32], ys: &[f32], alpha: f32) -> GGPlot {
    let mut df = DataFrame::new();
    df.add_column_f32("x", xs);
    df.add_column_f32("y", ys);
    GGPlot::new()
        .data(df)
        .aes(Aes::new().x("x").y("y"))
        .geom(Geom::area().alpha(alpha).aes(Aes::new().color_value(Rgba::RED)))
        .theme(theme)
        .dimensions(300, 200)
}

fn area(theme: Theme, xs: &[f32], ys: &[f32], alpha: f32) -> Framebuffer {
    area_plot(theme, xs, ys, alpha).build().expect("builds").to_framebuffer().expect("renders")
}

/// The midnight area of `xs` and `ys` with no grid: a grid line under a translucent fill shows
/// through it, so a column on a grid line would not match its neighbours.
fn area_no_grid(xs: &[f32], ys: &[f32], alpha: f32) -> Framebuffer {
    let mut theme = Theme::midnight();
    theme.show_grid = false;
    area(theme, xs, ys, alpha)
}

/// As `area_no_grid`, with the y range fixed at 0 to 4. The data's lowest value then sits above the
/// panel's bottom row, so the fill of every column reaches the probe row.
fn area_fixed(xs: &[f32], ys: &[f32], alpha: f32) -> Framebuffer {
    let mut theme = Theme::midnight();
    theme.show_grid = false;
    area_plot(theme, xs, ys, alpha)
        .coord(Coord::cartesian().ylim(0.0, 4.0))
        .build()
        .expect("builds")
        .to_framebuffer()
        .expect("renders")
}

/// The colour of the fill's lowest visible row at column `c`: the row above the panel's bottom
/// row, which the x-axis line is drawn over.
fn bottom(fb: &Framebuffer, c: u32) -> Option<Rgba> {
    fb.get_pixel(c, fb.height() - Theme::midnight().margin - 2)
}

/// The columns of the panel's interior whose fill probe is neither the panel `bg` nor the x-axis
/// line. The panel spans columns `margin..width - margin`; the y-axis is drawn over its left edge
/// column, so the probe starts one column in. The margin beyond the right edge is the theme
/// background, not `bg`, so it must be excluded here or it reads as fill.
fn filled_columns(fb: &Framebuffer, bg: Rgba) -> Vec<u32> {
    let m = Theme::midnight().margin;
    let axis = Theme::midnight().axis_color;
    (m + 1..fb.width() - m)
        .filter(|&c| bottom(fb, c).is_some_and(|p| p != bg && p != axis))
        .collect()
}

/// The first and last of `cols`, which must not be empty.
fn span(cols: &[u32]) -> (u32, u32) {
    (*cols.first().expect("a filled column"), *cols.last().expect("a filled column"))
}

fn rows_in(fb: &Framebuffer, c: u32, colour: Rgba) -> Vec<u32> {
    (0..fb.height()).filter(|&r| fb.get_pixel(c, r) == Some(colour)).collect()
}

/// The topmost row of column `c` in `colour`.
fn top_of(fb: &Framebuffer, c: u32, colour: Rgba) -> u32 {
    *rows_in(fb, c, colour).first().expect("a row in the colour")
}

/// The bottommost row of column `c` in `colour`.
fn bottom_of(fb: &Framebuffer, c: u32, colour: Rgba) -> u32 {
    *rows_in(fb, c, colour).last().expect("a row in the colour")
}

fn fnv1a(bytes: &[u8]) -> u64 {
    bytes
        .iter()
        .fold(0xcbf2_9ce4_8422_2325, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3))
}

#[test]
fn every_column_between_two_points_is_filled() {
    let fb = area_fixed(&[0.0, 100.0], &[2.0, 1.0], 0.5);
    let bg = Theme::midnight().panel_background;
    let (first, last) = span(&filled_columns(&fb, bg));
    let fill = bottom(&fb, first).expect("a pixel");
    assert!(last - first >= 10, "the two points are not apart: {first}..{last}");
    for c in first..=last {
        assert_eq!(bottom(&fb, c), Some(fill), "column {c} between the points is not filled");
    }
    assert_ne!(fill, bg, "the fill is not drawn");
    assert_ne!(fill, Rgba::RED, "the layer alpha was dropped");
}

#[test]
fn the_top_edge_is_interpolated_between_the_points() {
    let fb = area_fixed(&[0.0, 100.0], &[1.0, 2.0], 1.0);
    let (first, last) = span(&filled_columns(&fb, Theme::midnight().panel_background));
    let mid = (first + last) / 2;
    let (t0, t1) = (top_of(&fb, first, Rgba::RED), top_of(&fb, last, Rgba::RED));
    let tm = top_of(&fb, mid, Rgba::RED);
    assert!(t1 < t0, "the second point is not higher: {t0} and {t1}");
    assert!(tm.abs_diff((t0 + t1) / 2) <= 2, "the midway top {tm} is not between {t1} and {t0}");
}

#[test]
fn unsorted_x_renders_exactly_like_sorted_x() {
    let sorted = area_no_grid(&[0.0, 50.0, 100.0], &[2.0, 1.0, 2.0], 0.5);
    let unsorted = area_no_grid(&[100.0, 0.0, 50.0], &[2.0, 2.0, 1.0], 0.5);
    assert!(sorted.pixels() == unsorted.pixels(), "unsorted x changed the pixels");
}

#[test]
fn a_seam_column_is_blended_once_and_matches_its_neighbours() {
    let fb = area_fixed(&[0.0, 100.0, 200.0, 300.0], &[2.0, 2.0, 2.0, 1.0], 0.5);
    let bg = Theme::midnight().panel_background;
    let cols = filled_columns(&fb, bg);
    let (first, last) = span(&cols);
    assert_eq!(cols.len() as u32, last - first + 1, "the fill has a gap");
    let fill = bottom(&fb, first).expect("a pixel");
    for c in first..=last {
        assert_eq!(bottom(&fb, c), Some(fill), "column {c} is not the fill of its neighbours");
    }
    assert_ne!(fill, bg, "the fill is not drawn");
}

#[test]
fn negative_and_crossing_values_fill_down_to_the_baseline() {
    let fb = area_no_grid(&[0.0, 100.0], &[-50.0, 50.0], 1.0);
    let tall: Vec<u32> =
        (0..fb.width()).filter(|&c| rows_in(&fb, c, Rgba::RED).len() >= 10).collect();
    let (first, last) = span(&tall);
    let mid = (first + last) / 2;
    assert!(rows_in(&fb, mid, Rgba::RED).len() <= 3, "the crossing column is filled");
    assert!(
        bottom_of(&fb, first, Rgba::RED) > bottom_of(&fb, mid, Rgba::RED) + 10,
        "the negative side does not reach below the baseline"
    );
    assert!(
        top_of(&fb, last, Rgba::RED) + 10 < top_of(&fb, mid, Rgba::RED),
        "the positive side does not reach above the baseline"
    );
}

#[test]
fn extreme_values_terminate_inside_the_canvas() {
    let fb = area_no_grid(&[-1.0e30, 1.0e30], &[1.0e30, -1.0e30], 0.5);
    assert_eq!((fb.width(), fb.height()), (300, 200));
}

#[test]
fn a_dropped_row_is_bridged_by_its_series() {
    // Row 1 has no y, so panel_points drops it; the series joins rows 0 and 2 across its column.
    let fb = area_no_grid(&[0.0, 50.0, 100.0], &[2.0, f32::NAN, 2.0], 0.5);
    let bg = Theme::midnight().panel_background;
    let (first, last) = span(&filled_columns(&fb, bg));
    let mid = (first + last) / 2;
    assert_eq!(bottom(&fb, mid), bottom(&fb, first), "the dropped row's column is not filled");
}

#[test]
fn a_theme_without_a_palette_keeps_its_pixels_and_svg_bytes() {
    let (xs, ys) = (&[0.0, 100.0], &[2.0, 1.0]);
    let fb = area(Theme::grey(), xs, ys, 0.5);
    let svg =
        area_plot(Theme::grey(), xs, ys, 0.5).build().expect("builds").to_svg().expect("renders");
    assert_eq!(fnv1a(fb.pixels()), PIXELS_GOLDEN, "palette-less pixels changed");
    assert_eq!(fnv1a(svg.as_bytes()), SVG_GOLDEN, "palette-less svg bytes changed");
}

/// FNV-1a of the palette-less framebuffer, captured before the palette fill existed.
const PIXELS_GOLDEN: u64 = 13_524_910_917_783_521_327;
/// FNV-1a of the palette-less SVG, captured before the palette fill existed.
const SVG_GOLDEN: u64 = 18_115_395_046_182_526_992;

#[test]
fn the_svg_embeds_the_same_raster_as_the_framebuffer() {
    let (xs, ys) = (&[0.0, 100.0, 200.0], &[2.0, 2.0, 1.0]);
    let fb = area(Theme::midnight(), xs, ys, 0.5);
    let png = PngEncoder::to_bytes(&fb).expect("encodes");
    let svg = area_plot(Theme::midnight(), xs, ys, 0.5)
        .build()
        .expect("builds")
        .to_svg()
        .expect("renders");
    assert!(svg.contains(&STANDARD.encode(png)), "the svg does not embed the raster");
}

#[test]
fn a_last_point_off_the_canvas_on_either_side_draws_nothing() {
    use super::area_fill::{fill, Clip, Point};
    let point = |xp: f32| Point { xv: 0.0, yv: 0.0, xp, yp: 10.0 };
    for xp in [-5.0_f32, 305.0] {
        let mut fb = Framebuffer::new(300, 200).expect("a canvas");
        fb.clear(Rgba::new(0, 0, 0, 255));
        let before = fb.pixels().to_vec();
        let clip = Clip::new(&fb, (0, 0, 300, 200));
        fill(&mut fb, &[point(xp)], 150.0, Rgba::RED, clip);
        assert!(fb.pixels() == before.as_slice(), "a point at x {xp} drew off the canvas");
    }
}

#[test]
fn a_slice_has_one_opaque_top_pixel_at_its_point() {
    // A translucent red slice from the baseline row 150 up to the point at column 60, row 40. The
    // point's own pixel is the colour at full opacity and is the only such pixel; the rest of the
    // slice is a blend, and the rows above the point stay black.
    use super::area_fill::{slice, Clip, Point};
    let black = Rgba::new(0, 0, 0, 255);
    let mut fb = Framebuffer::new(300, 200).expect("a canvas");
    fb.clear(black);
    let clip = Clip::new(&fb, (0, 0, 300, 200));
    let pt = Point { xv: 0.0, yv: 0.0, xp: 60.0, yp: 40.0 };
    slice(&mut fb, &pt, 150.0, Rgba::new(255, 0, 0, 128), clip);
    let opaque = Rgba::new(255, 0, 0, 255);
    let exact: Vec<u32> = (0..200).filter(|&y| fb.get_pixel(60, y) == Some(opaque)).collect();
    assert_eq!(exact, vec![40], "the opaque top is not the point's own pixel: {exact:?}");
    assert_eq!(fb.get_pixel(60, 39), Some(black), "a row above the point is drawn");
    assert!(
        fb.get_pixel(60, 150).is_some_and(|c| c.r > 0 && c.r < 255),
        "the slice is not blended"
    );
}

/// The pixels of `fb` in `rows` that are exactly `colour`.
fn pixels_in_rows(fb: &Framebuffer, rows: std::ops::Range<u32>, colour: Rgba) -> usize {
    rows.flat_map(|r| (0..fb.width()).map(move |c| (c, r)))
        .filter(|&(c, r)| fb.get_pixel(c, r) == Some(colour))
        .count()
}

#[test]
fn an_all_positive_area_leaves_the_x_axis_margin_unfilled() {
    let m = Theme::midnight().margin;
    let fb = area(Theme::midnight(), &[10.0, 20.0, 30.0], &[10.0, 20.0, 30.0], 1.0);
    let h = fb.height();
    assert_eq!(pixels_in_rows(&fb, h - m..h, Rgba::RED), 0, "the fill reaches the x-axis margin");
    assert!(
        pixels_in_rows(&fb, h - m - 1..h - m, Rgba::RED) > 0,
        "the fill stops short of the panel"
    );
}

#[test]
fn an_all_negative_area_leaves_the_top_margin_unfilled() {
    let m = Theme::midnight().margin;
    let fb = area(Theme::midnight(), &[10.0, 20.0, 30.0], &[-10.0, -20.0, -30.0], 1.0);
    assert_eq!(pixels_in_rows(&fb, 0..m, Rgba::RED), 0, "the fill reaches the top margin");
    assert!(pixels_in_rows(&fb, m..m + 1, Rgba::RED) > 0, "the fill stops short of the panel");
}

#[test]
fn a_facet_panel_below_is_untouched_by_the_fill_above() {
    let mut df = DataFrame::new();
    df.add_column_f32("x", &[10.0, 20.0, 30.0, 10.0, 20.0]);
    df.add_column_f32("y", &[1000.0, 1010.0, 1020.0, f32::NAN, f32::NAN]);
    df.add_column_str("g", &["a", "a", "a", "b", "b"]);
    let fb = GGPlot::new()
        .data(df)
        .aes(Aes::new().x("x").y("y"))
        .geom(Geom::area().alpha(1.0).aes(Aes::new().color_value(Rgba::RED)))
        .theme(Theme::midnight())
        .facet(Facet::wrap("g", 1))
        .dimensions(300, 200)
        .build()
        .expect("builds")
        .to_framebuffer()
        .expect("renders");
    // Panel "a" is the top row of panels (rows 40..60); panel "b" is the one below (140..160). The
    // rows between them are both panels' margins: an unclipped fill lands there, while panel b's
    // background is painted over its own rows after panel a, so the gap is the probe that counts.
    assert!(pixels_in_rows(&fb, 50..60, Rgba::RED) > 0, "panel a is not filled");
    assert_eq!(pixels_in_rows(&fb, 60..140, Rgba::RED), 0, "the fill reaches the gap below");
    assert_eq!(pixels_in_rows(&fb, 140..160, Rgba::RED), 0, "the fill reaches the panel below");
}
