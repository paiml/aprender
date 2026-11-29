//! PMAT-7507: a bar or area layer on a palette theme is coloured by its text `fill` column (else its
//! `color` column), one colour per category from the plot's shared numbering, and the key lists the
//! categories. Points are unchanged. The pixels read are on the bottom canvas row, which the bars
//! and the areas reach (they run down to the canvas edge, below the panel).

use crate::color::Rgba;
use crate::framebuffer::Framebuffer;
use crate::grammar::{Aes, DataFrame, GGPlot, Geom, Theme};
use crate::palette::CategoricalPalette;

use super::legend;

fn colour(k: usize) -> Rgba {
    CategoricalPalette::colour(k)
}

/// The attribute an SVG fill of `c` is written as.
fn fill_of(c: Rgba) -> String {
    format!("fill=\"rgb({},{},{})\"", c.r, c.g, c.b)
}

/// Rows at `(i, ys[i])` with `names` as the text column `g`. A `NaN` y is a row the renderer drops.
fn frame(ys: &[f32], names: &[&str]) -> DataFrame {
    let xs: Vec<f32> = (0..ys.len()).map(|i| i as f32).collect();
    let mut df = DataFrame::new();
    df.add_column_f32("x", &xs);
    df.add_column_f32("y", ys);
    df.add_column_str("g", names);
    df
}

/// The plot of `geom` over `df` with `aes`, 300 by 200 px.
fn plot(geom: Geom, theme: Theme, df: DataFrame, aes: Aes) -> GGPlot {
    GGPlot::new().data(df).aes(aes).geom(geom).theme(theme).dimensions(300, 200)
}

fn xy() -> Aes {
    Aes::new().x("x").y("y")
}

/// The pixel column of x-value `i` of `n` rows at x = 0..n-1 in a 300 px plot whose right `band`
/// px are the key. The panel runs `margin` px in from each side. The x scale expands its domain by
/// 5% of the span on each side (measured on the bar columns of a plain bar plot: 50, 150, 250 px for
/// three rows in a 300 px plot), and maps that expanded domain onto the panel.
fn column_of(i: usize, n: usize, band: u32) -> u32 {
    let margin = Theme::midnight().margin;
    let w = (300 - band - 2 * margin) as f32;
    let span = (n - 1) as f32;
    let pad = 0.05 * span;
    let frac = (i as f32 + pad) / (span + 2.0 * pad);
    (margin as f32 + frac * w) as u32
}

/// The column of row `i` of `n` in a plot with a key on the right.
fn keyed(i: usize, n: usize) -> u32 {
    column_of(i, n, legend::WIDTH)
}

/// The column of row `i` of `n` in a plot with no key.
fn unkeyed(i: usize, n: usize) -> u32 {
    column_of(i, n, 0)
}

/// The colour of the bottom canvas row at column `x`.
fn bottom(fb: &Framebuffer, x: u32) -> Option<Rgba> {
    fb.get_pixel(x, fb.height() - 1)
}

#[test]
fn bars_take_their_category_colour_and_the_key_lists_them() {
    let names = ["alpha", "beta", "gamma"];
    let p = plot(Geom::bar(), Theme::midnight(), frame(&[1.0, 2.0, 3.0], &names), xy().fill("g"))
        .build()
        .expect("builds");
    let fb = p.to_framebuffer().expect("renders");
    for i in 0..3 {
        assert_eq!(bottom(&fb, keyed(i, 3)), Some(colour(i)), "bar {i} is not its colour");
    }
    let svg = p.to_svg().expect("renders");
    for k in 0..3 {
        assert!(svg.contains(&fill_of(colour(k))), "svg: no key swatch for category {k}");
    }
    assert!(svg.contains(">gamma<"), "svg: the key does not name gamma");
}

#[test]
fn a_bar_takes_its_colour_from_fill_before_color() {
    // fill names three categories; color names one. The bars follow fill.
    let mut df = frame(&[1.0, 2.0, 3.0], &["alpha", "beta", "gamma"]);
    df.add_column_str("h", &["one", "one", "one"]);
    let p = plot(Geom::bar(), Theme::midnight(), df, xy().fill("g").color("h"))
        .build()
        .expect("builds");
    let fb = p.to_framebuffer().expect("renders");
    for i in 0..3 {
        assert_eq!(bottom(&fb, keyed(i, 3)), Some(colour(i)), "bar {i} followed color");
    }
}

#[test]
fn a_bar_falls_back_to_its_colour_column_when_fill_names_no_text() {
    let mut df = frame(&[1.0, 2.0, 3.0], &["alpha", "beta", "gamma"]);
    df.add_column_f32("v", &[1.0, 2.0, 3.0]);
    let p = plot(Geom::bar(), Theme::midnight(), df, xy().fill("v").color("g"))
        .build()
        .expect("builds");
    let fb = p.to_framebuffer().expect("renders");
    for i in 0..3 {
        assert_eq!(bottom(&fb, keyed(i, 3)), Some(colour(i)), "bar {i} ignored color");
    }
}

#[test]
fn a_blank_cell_bar_is_grey_and_the_key_lists_missing() {
    let p = plot(
        Geom::bar(),
        Theme::midnight(),
        frame(&[1.0, 2.0, 3.0], &["alpha", "", "beta"]),
        xy().fill("g"),
    )
    .build()
    .expect("builds");
    let fb = p.to_framebuffer().expect("renders");
    let grey = Theme::midnight().axis_color;
    assert_eq!(bottom(&fb, keyed(0, 3)), Some(colour(0)), "alpha is not colour 0");
    assert_eq!(bottom(&fb, keyed(1, 3)), Some(grey), "the blank bar is not grey");
    assert_eq!(bottom(&fb, keyed(2, 3)), Some(colour(1)), "beta is not colour 1");
    let svg = p.to_svg().expect("renders");
    assert!(svg.contains(">(missing)<"), "svg: the key has no (missing) row");
    assert!(svg.contains(&fill_of(grey)), "svg: the missing swatch is not grey");
}

#[test]
fn a_row_past_the_end_of_a_short_text_column_is_missing() {
    // The text column has two cells for three rows: the third row names no category.
    let p = plot(
        Geom::bar(),
        Theme::midnight(),
        frame(&[1.0, 2.0, 3.0], &["alpha", "beta"]),
        xy().fill("g"),
    )
    .build()
    .expect("builds");
    let fb = p.to_framebuffer().expect("renders");
    assert_eq!(bottom(&fb, keyed(2, 3)), Some(Theme::midnight().axis_color));
}

#[test]
fn a_bar_dropped_for_a_missing_position_keeps_its_row_colours() {
    // Row 1 has no y, so it is not drawn. Row 2 must keep gamma, not the beta at its index 1.
    let p = plot(
        Geom::bar(),
        Theme::midnight(),
        frame(&[1.0, f32::NAN, 3.0], &["alpha", "beta", "gamma"]),
        xy().fill("g"),
    )
    .build()
    .expect("builds");
    let fb = p.to_framebuffer().expect("renders");
    assert_eq!(bottom(&fb, keyed(0, 3)), Some(colour(0)), "alpha moved");
    assert_eq!(bottom(&fb, keyed(2, 3)), Some(colour(2)), "gamma took another row's colour");
    assert_eq!(bottom(&fb, keyed(1, 3)), Some(Theme::midnight().background), "dropped row drawn");
}

#[test]
fn an_area_is_one_series_per_category_in_its_own_colour() {
    // alpha is rows 0..3 and beta rows 3..6: one block each, so no two series overlap.
    let names = ["alpha", "alpha", "alpha", "beta", "beta", "beta"];
    let p = plot(
        Geom::area().alpha(1.0),
        Theme::midnight(),
        frame(&[2.0, 2.0, 2.0, 1.0, 1.0, 1.0], &names),
        xy().fill("g"),
    )
    .build()
    .expect("builds");
    let fb = p.to_framebuffer().expect("renders");
    for (i, k) in [(0, 0), (1, 0), (4, 1), (5, 1)] {
        assert_eq!(bottom(&fb, keyed(i, 6)), Some(colour(k)), "area point {i} colour");
    }
    let svg = p.to_svg().expect("renders");
    assert!(svg.contains(&fill_of(colour(1))), "svg: no key swatch for beta");
}

#[test]
fn an_area_series_keeps_the_layer_alpha() {
    let names = ["alpha", "alpha", "alpha", "beta", "beta", "beta"];
    let p = plot(
        Geom::area().alpha(0.5),
        Theme::midnight(),
        frame(&[2.0, 2.0, 2.0, 1.0, 1.0, 1.0], &names),
        xy().fill("g"),
    )
    .build()
    .expect("builds");
    let fb = p.to_framebuffer().expect("renders");
    let px = bottom(&fb, keyed(1, 6)).expect("pixel");
    let (bg, c) = (Theme::midnight().background, colour(0));
    assert_ne!(px, c, "the area is opaque; the layer alpha was dropped");
    assert_ne!(px, bg, "the area is not drawn");
    let (lo, hi) = (bg.r.min(c.r), bg.r.max(c.r));
    assert!((lo..=hi).contains(&px.r), "the red {} is not a blend of {lo} and {hi}", px.r);
}

#[test]
fn an_area_blank_cell_series_is_grey_and_listed_as_missing() {
    let names = ["alpha", "alpha", "alpha", "", "", ""];
    let p = plot(
        Geom::area().alpha(1.0),
        Theme::midnight(),
        frame(&[2.0, 2.0, 2.0, 1.0, 1.0, 1.0], &names),
        xy().fill("g"),
    )
    .build()
    .expect("builds");
    let fb = p.to_framebuffer().expect("renders");
    let grey = Theme::midnight().axis_color;
    assert_eq!(bottom(&fb, keyed(1, 6)), Some(colour(0)), "alpha is not colour 0");
    assert_eq!(bottom(&fb, keyed(4, 6)), Some(grey), "the blank area is not grey");
    let svg = p.to_svg().expect("renders");
    assert!(svg.contains(">(missing)<"), "svg: the key has no (missing) row");
}

#[test]
fn an_area_dropped_row_does_not_shift_the_series_colours() {
    // Row 1 (beta) has no y and is not drawn. Alpha keeps rows 0, 2, 3 and beta keeps rows 4, 5.
    let names = ["alpha", "beta", "alpha", "alpha", "beta", "beta"];
    let p = plot(
        Geom::area().alpha(1.0),
        Theme::midnight(),
        frame(&[2.0, f32::NAN, 2.0, 2.0, 1.0, 1.0], &names),
        xy().fill("g"),
    )
    .build()
    .expect("builds");
    let fb = p.to_framebuffer().expect("renders");
    assert_eq!(bottom(&fb, keyed(0, 6)), Some(colour(0)), "alpha at 0 moved");
    assert_eq!(bottom(&fb, keyed(2, 6)), Some(colour(0)), "alpha at 2 moved");
    assert_eq!(bottom(&fb, keyed(4, 6)), Some(colour(1)), "beta at 4 is not beta");
    assert_eq!(bottom(&fb, keyed(5, 6)), Some(colour(1)), "beta at 5 is not beta");
    // Alpha's area runs across the dropped row, so the column there is alpha's, never beta's.
    assert_ne!(bottom(&fb, keyed(1, 6)), Some(colour(1)), "beta drawn at the dropped row");
}

#[test]
fn without_a_palette_a_text_fill_column_changes_no_pixel_and_no_svg_byte() {
    let (ys, names) = ([1.0, 2.0, 3.0], ["alpha", "beta", "gamma"]);
    for make in [Geom::bar as fn() -> Geom, Geom::area] {
        let mapped = plot(make(), Theme::grey(), frame(&ys, &names), xy().fill("g"))
            .build()
            .expect("builds");
        let plain = plot(make(), Theme::grey(), frame(&ys, &names), xy()).build().expect("builds");
        let (a, b) =
            (mapped.to_framebuffer().expect("renders"), plain.to_framebuffer().expect("renders"));
        assert_eq!(a.pixels(), b.pixels(), "a fill column changed the pixels with no palette");
        assert_eq!(mapped.to_svg().expect("renders"), plain.to_svg().expect("renders"));
    }
}

#[test]
fn a_point_layer_filled_by_a_text_column_keeps_its_colours() {
    let (ys, names) = ([1.0, 2.0, 3.0], ["alpha", "beta", "gamma"]);
    let mapped = plot(Geom::point(), Theme::midnight(), frame(&ys, &names), xy().fill("g"))
        .build()
        .expect("builds");
    let plain =
        plot(Geom::point(), Theme::midnight(), frame(&ys, &names), xy()).build().expect("builds");
    let (a, b) =
        (mapped.to_framebuffer().expect("renders"), plain.to_framebuffer().expect("renders"));
    assert_eq!(a.pixels(), b.pixels(), "a point's fill column recoloured the points");
    assert_eq!(mapped.to_svg().expect("renders"), plain.to_svg().expect("renders"));
}

#[test]
fn an_explicit_bar_colour_wins_over_the_category_fill() {
    let p = plot(
        Geom::bar().aes(Aes::new().color_value(Rgba::RED)),
        Theme::midnight(),
        frame(&[1.0, 2.0, 3.0], &["alpha", "beta", "gamma"]),
        xy().fill("g"),
    )
    .build()
    .expect("builds");
    let fb = p.to_framebuffer().expect("renders");
    // A fixed colour takes no key, so the panel is the full width and the bars sit unkeyed.
    for i in 0..3 {
        assert_eq!(bottom(&fb, unkeyed(i, 3)), Some(Rgba::RED), "bar {i} is not the fixed colour");
    }
    assert!(!p.to_svg().expect("renders").contains(">alpha<"), "svg: a key for a fixed colour");
}

#[test]
fn an_area_with_its_own_colour_ignores_the_category_fill() {
    let p = plot(
        Geom::area().alpha(1.0).aes(Aes::new().color_value(Rgba::RED)),
        Theme::midnight(),
        frame(
            &[2.0, 2.0, 2.0, 1.0, 1.0, 1.0],
            &["alpha", "alpha", "alpha", "beta", "beta", "beta"],
        ),
        xy().fill("g"),
    )
    .build()
    .expect("builds");
    let fb = p.to_framebuffer().expect("renders");
    // A fixed colour is one series in that colour, with no key.
    assert_eq!(bottom(&fb, unkeyed(1, 6)), Some(Rgba::RED), "area is not its fixed colour");
    assert!(!p.to_svg().expect("renders").contains(">alpha<"), "svg: a key for a fixed colour");
}

#[test]
fn an_area_row_past_the_end_of_a_short_text_column_is_missing() {
    // The text column names four rows of six: rows 4 and 5 name no category and form the grey series.
    let p = plot(
        Geom::area().alpha(1.0),
        Theme::midnight(),
        frame(&[2.0, 2.0, 2.0, 1.0, 1.0, 1.0], &["alpha", "alpha", "alpha", "beta"]),
        xy().fill("g"),
    )
    .build()
    .expect("builds");
    let fb = p.to_framebuffer().expect("renders");
    assert_eq!(bottom(&fb, keyed(4, 6)), Some(Theme::midnight().axis_color), "row 4 is not grey");
    assert_eq!(bottom(&fb, keyed(5, 6)), Some(Theme::midnight().axis_color), "row 5 is not grey");
}
