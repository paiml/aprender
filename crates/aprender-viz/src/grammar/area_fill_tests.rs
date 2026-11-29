//! PMAT-7507: on a palette theme an area series fills every pixel column between two consecutive
//! points, down to the baseline, under the top edge drawn between them. Each column of a series is
//! blended once, the SVG embeds the same raster, and a theme with no palette keeps the slices at
//! the points alone, byte for byte.

use crate::color::Rgba;
use crate::framebuffer::Framebuffer;
use crate::grammar::{Aes, DataFrame, GGPlot, Geom, Theme};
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

fn bottom(fb: &Framebuffer, c: u32) -> Option<Rgba> {
    fb.get_pixel(c, fb.height() - 1)
}

/// The columns whose bottom canvas pixel is not `bg`: where the area reaches the bottom row.
fn filled_columns(fb: &Framebuffer, bg: Rgba) -> Vec<u32> {
    (0..fb.width()).filter(|&c| bottom(fb, c) != Some(bg)).collect()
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
    let fb = area(Theme::midnight(), &[0.0, 100.0], &[2.0, 1.0], 0.5);
    let bg = Theme::midnight().background;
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
    let fb = area(Theme::midnight(), &[0.0, 100.0], &[1.0, 2.0], 1.0);
    let (first, last) = span(&filled_columns(&fb, Theme::midnight().background));
    let mid = (first + last) / 2;
    let (t0, t1) = (top_of(&fb, first, Rgba::RED), top_of(&fb, last, Rgba::RED));
    let tm = top_of(&fb, mid, Rgba::RED);
    assert!(t1 < t0, "the second point is not higher: {t0} and {t1}");
    assert!(tm.abs_diff((t0 + t1) / 2) <= 2, "the midway top {tm} is not between {t1} and {t0}");
}

#[test]
fn unsorted_x_renders_exactly_like_sorted_x() {
    let sorted = area(Theme::midnight(), &[0.0, 50.0, 100.0], &[2.0, 1.0, 2.0], 0.5);
    let unsorted = area(Theme::midnight(), &[100.0, 0.0, 50.0], &[2.0, 2.0, 1.0], 0.5);
    assert!(sorted.pixels() == unsorted.pixels(), "unsorted x changed the pixels");
}

#[test]
fn a_seam_column_is_blended_once_and_matches_its_neighbours() {
    let fb = area(Theme::midnight(), &[0.0, 100.0, 200.0, 300.0], &[2.0, 2.0, 2.0, 1.0], 0.5);
    let bg = Theme::midnight().background;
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
    let fb = area(Theme::midnight(), &[0.0, 100.0], &[-50.0, 50.0], 1.0);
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
    let fb = area(Theme::midnight(), &[-1.0e30, 1.0e30], &[1.0e30, -1.0e30], 0.5);
    assert_eq!((fb.width(), fb.height()), (300, 200));
}

#[test]
fn a_dropped_row_is_bridged_by_its_series() {
    // Row 1 has no y, so panel_points drops it; the series joins rows 0 and 2 across its column.
    let fb = area(Theme::midnight(), &[0.0, 50.0, 100.0], &[2.0, f32::NAN, 2.0], 0.5);
    let bg = Theme::midnight().background;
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
    use super::area_fill::{fill, Point};
    let point = |xp: f32| Point { xv: 0.0, yv: 0.0, xp, yp: 10.0 };
    for xp in [-5.0_f32, 305.0] {
        let mut fb = Framebuffer::new(300, 200).expect("a canvas");
        fb.clear(Rgba::new(0, 0, 0, 255));
        let before = fb.pixels().to_vec();
        fill(&mut fb, &[point(xp)], 150.0, Rgba::RED);
        assert!(fb.pixels() == before.as_slice(), "a point at x {xp} drew off the canvas");
    }
}
