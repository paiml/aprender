//! PMAT-7507: a bar or area layer on a palette theme is coloured by its text `fill` column (else its
//! `color` column), one colour per category from the plot's shared numbering, and the key lists the
//! categories. Points are unchanged. Area pixels are read on the panel's bottom row: an area is
//! clipped to its panel, so it no longer reaches the canvas edge. Bars still run to the canvas edge.

use crate::color::Rgba;
use crate::framebuffer::Framebuffer;
use crate::grammar::{Aes, Coord, DataFrame, GGPlot, Geom, Layer, Theme};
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

/// Rows at `(i, ys[i])` with `names` as the text column `column`, for a layer that names its own.
fn named(column: &str, ys: &[f32], names: &[&str]) -> DataFrame {
    let xs: Vec<f32> = (0..ys.len()).map(|i| i as f32).collect();
    let mut df = DataFrame::new();
    df.add_column_f32("x", &xs);
    df.add_column_f32("y", ys);
    df.add_column_str(column, names);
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

/// The colour of the panel's bottom row at column `x`: the last row above the x-axis margin.
fn bottom(fb: &Framebuffer, x: u32) -> Option<Rgba> {
    fb.get_pixel(x, fb.height() - Theme::midnight().margin - 1)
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
    // A bar runs to the canvas edge, so a dropped row's column is the theme background there.
    let canvas_bottom = fb.get_pixel(keyed(1, 3), fb.height() - 1);
    assert_eq!(canvas_bottom, Some(Theme::midnight().background), "dropped row drawn");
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
    // PMAT-7507: a series fills the columns between its own consecutive rows. Alpha's rows 0 and 2
    // are consecutive once row 1 is dropped, so the dropped row's column is alpha's fill; beta
    // has rows 4 and 5 only, so it fills no column at row 1.
    let dropped = bottom(&fb, keyed(1, 6));
    assert_eq!(dropped, Some(colour(0)), "alpha does not bridge its consecutive rows");
    assert_ne!(dropped, Some(colour(1)), "beta is drawn at the dropped row");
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

#[test]
fn a_short_text_column_lists_missing_in_the_key_of_a_bar_layer() {
    // The text column has two cells for three rows: the third row names no category, so the key
    // must list (missing), not only colour the bar grey.
    let p = plot(
        Geom::bar(),
        Theme::midnight(),
        frame(&[1.0, 2.0, 3.0], &["alpha", "beta"]),
        xy().fill("g"),
    )
    .build()
    .expect("builds");
    let svg = p.to_svg().expect("renders");
    assert!(
        svg.contains(">(missing)<"),
        "svg: the key has no (missing) row for a bar past the column"
    );
}

#[test]
fn a_short_text_column_lists_missing_in_the_key_of_an_area_layer() {
    // The text column names four rows of six: rows 4 and 5 form the grey series, and the key lists it.
    let p = plot(
        Geom::area().alpha(1.0),
        Theme::midnight(),
        frame(&[2.0, 2.0, 2.0, 1.0, 1.0, 1.0], &["alpha", "alpha", "alpha", "beta"]),
        xy().fill("g"),
    )
    .build()
    .expect("builds");
    let svg = p.to_svg().expect("renders");
    assert!(
        svg.contains(">(missing)<"),
        "svg: the key has no (missing) row for an area past the column"
    );
}

#[test]
fn a_short_text_column_lists_missing_in_the_key_of_a_point_layer() {
    let p = plot(
        Geom::point(),
        Theme::midnight(),
        frame(&[1.0, 2.0, 3.0], &["alpha", "beta"]),
        xy().color("g"),
    )
    .build()
    .expect("builds");
    let svg = p.to_svg().expect("renders");
    assert!(
        svg.contains(">(missing)<"),
        "svg: the key has no (missing) row for a point past the column"
    );
}

#[test]
fn without_a_palette_a_short_text_column_changes_no_pixel_and_no_svg_byte() {
    // The text column stops at two of three rows; with no palette it must change nothing.
    let (ys, names) = ([1.0, 2.0, 3.0], ["alpha", "beta"]);
    let cases = [
        (Geom::bar as fn() -> Geom, xy().fill("g"), xy()),
        (Geom::area, xy().fill("g"), xy()),
        (Geom::point, xy().color("g"), xy()),
    ];
    for (make, mapped_aes, plain_aes) in cases {
        let mapped =
            plot(make(), Theme::grey(), frame(&ys, &names), mapped_aes).build().expect("builds");
        let plain =
            plot(make(), Theme::grey(), frame(&ys, &names), plain_aes).build().expect("builds");
        let (a, b) =
            (mapped.to_framebuffer().expect("renders"), plain.to_framebuffer().expect("renders"));
        assert_eq!(
            a.pixels(),
            b.pixels(),
            "a short text column changed the pixels with no palette"
        );
        assert_eq!(mapped.to_svg().expect("renders"), plain.to_svg().expect("renders"));
    }
}

#[test]
fn a_one_row_area_category_is_drawn_and_listed() {
    // beta has one row, at x = 2: its series is one vertical slice from the baseline to the point.
    let p = plot(
        Geom::area().alpha(1.0),
        Theme::midnight(),
        frame(&[2.0, 2.0, 1.0], &["alpha", "alpha", "beta"]),
        xy().fill("g"),
    )
    .build()
    .expect("builds");
    let fb = p.to_framebuffer().expect("renders");
    let x = keyed(2, 3);
    assert_eq!(bottom(&fb, x), Some(colour(1)), "the one-row beta series is not drawn");
    let slice = (0..fb.height()).filter(|&y| fb.get_pixel(x, y) == Some(colour(1))).count();
    assert!(slice >= 2, "beta is a dot, not a slice: {slice} pixels in its colour");
    let svg = p.to_svg().expect("renders");
    assert!(svg.contains(">beta<"), "svg: the key does not name beta");
}

#[test]
fn a_one_row_area_category_has_an_opaque_top_pixel_at_the_layer_alpha() {
    // At alpha 0.5 the slice is a blend, so the only pixel in beta's colour is the opaque top line.
    let p = plot(
        Geom::area().alpha(0.5),
        Theme::midnight(),
        frame(&[2.0, 2.0, 1.0], &["alpha", "alpha", "beta"]),
        xy().fill("g"),
    )
    .build()
    .expect("builds");
    let fb = p.to_framebuffer().expect("renders");
    let x = keyed(2, 3);
    let top = (0..fb.height()).filter(|&y| fb.get_pixel(x, y) == Some(colour(1))).count();
    assert_eq!(top, 1, "beta has {top} opaque pixels, expected only the top line");
}

#[test]
fn a_one_row_area_without_a_palette_is_not_drawn() {
    // Theme::grey() has no palette, so a one-row area with a fill column takes the palette-less
    // path, where render_area draws nothing below two rows. The expected drawing is the same data
    // and the same pinned axes with the area fully transparent (a plot with no layer does not
    // build), so the pixels and the SVG of the two plots must match exactly.
    let axes = || Coord::cartesian().xlim(0.0, 2.0).ylim(0.0, 3.0);
    let one =
        plot(Geom::area().alpha(1.0), Theme::grey(), frame(&[2.0], &["alpha"]), xy().fill("g"))
            .coord(axes())
            .build()
            .expect("builds");
    let empty =
        plot(Geom::area().alpha(0.0), Theme::grey(), frame(&[2.0], &["alpha"]), xy().fill("g"))
            .coord(axes())
            .build()
            .expect("builds");
    let fb_one = one.to_framebuffer().expect("renders");
    let fb_empty = empty.to_framebuffer().expect("renders");
    assert!(
        fb_one.pixels() == fb_empty.pixels(),
        "a one-row area without a palette changes a pixel"
    );
    assert_eq!(
        one.to_svg().expect("renders"),
        empty.to_svg().expect("renders"),
        "a one-row area without a palette changes the svg"
    );
}

#[test]
fn a_point_and_a_bar_layer_share_one_numbering() {
    // The point layer names its categories in column g (beta first), the bar layer in column h
    // (gamma first). Shared numbering is beta 0, alpha 1, gamma 2 in layer order, so the bar at
    // row 0 (gamma) is colour 2. Separate numbering per layer would number gamma 0 and fail here.
    let point_layer = Layer::new(Geom::point())
        .data(named("g", &[2.0, 1.0, 2.0], &["beta", "alpha", "alpha"]))
        .aes(xy().color("g"));
    let bar_layer = Layer::new(Geom::bar())
        .data(named("h", &[2.0, 1.0, 2.0], &["gamma", "alpha", "alpha"]))
        .aes(xy().fill("h"));
    let p = GGPlot::new()
        .data(named("g", &[2.0, 1.0, 2.0], &["beta", "alpha", "alpha"]))
        .aes(xy())
        .layer(point_layer)
        .layer(bar_layer)
        .theme(Theme::midnight())
        .dimensions(300, 200)
        .build()
        .expect("builds");
    let fb = p.to_framebuffer().expect("renders");
    assert_eq!(bottom(&fb, keyed(0, 3)), Some(colour(2)), "the bar of gamma is not category 2");
    assert_eq!(bottom(&fb, keyed(1, 3)), Some(colour(1)), "the bar of alpha is not category 1");
    let svg = p.to_svg().expect("renders");
    for name in ["alpha", "beta", "gamma"] {
        assert_eq!(svg.matches(&format!(">{name}<")).count(), 1, "svg: {name} is not listed once");
    }
}

#[test]
fn a_row_past_a_short_text_column_is_drawn_and_keyed_as_a_blank_one() {
    // The same plot twice: once with the text column stopping at two of three rows, once with the
    // third row explicitly blank. A row the column does not reach must match a blank row exactly.
    let ys = [1.0, 2.0, 3.0];
    let cases = [
        (Geom::bar as fn() -> Geom, xy().fill("g")),
        (Geom::area, xy().fill("g")),
        (Geom::point, xy().color("g")),
    ];
    for (make, aes) in cases {
        let short = plot(make(), Theme::midnight(), frame(&ys, &["alpha", "beta"]), aes.clone())
            .build()
            .expect("builds");
        let blank = plot(make(), Theme::midnight(), frame(&ys, &["alpha", "beta", ""]), aes)
            .build()
            .expect("builds");
        let (a, b) =
            (short.to_framebuffer().expect("renders"), blank.to_framebuffer().expect("renders"));
        assert_eq!(a.pixels(), b.pixels(), "a row past the column is not drawn as a blank one");
        assert_eq!(short.to_svg().expect("renders"), blank.to_svg().expect("renders"));
    }
}

/// One `area_slice` call on a blank 300 by 200 canvas, with x 0..1 mapped onto `x_px` and y 0..1
/// mapped onto 200..0 px. The canvas comes back for the caller to check.
fn slice_on_blank(x_px: (f32, f32), (xv, yv): (f32, f32), baseline: Option<f32>) -> Framebuffer {
    use crate::scale::LinearScale;

    use super::ggplot::BuiltGGPlot;

    let x_scale = LinearScale::new((0.0, 1.0), x_px).expect("x scale");
    let y_scale = LinearScale::new((0.0, 1.0), (200.0, 0.0)).expect("y scale");
    let mut fb = Framebuffer::new(300, 200).expect("canvas");
    BuiltGGPlot::area_slice(&mut fb, xv, yv, &x_scale, &y_scale, baseline, colour(1));
    fb
}

fn is_blank(fb: &Framebuffer) -> bool {
    fb.pixels() == Framebuffer::new(300, 200).expect("canvas").pixels()
}

#[test]
fn an_area_point_off_the_canvas_to_the_left_draws_nothing() {
    // x = 0 maps to -50 px: the point is off the canvas, so its slice is skipped.
    assert!(is_blank(&slice_on_blank((-50.0, 250.0), (0.0, 0.5), Some(200.0))));
}

#[test]
fn an_area_point_off_the_canvas_to_the_right_draws_nothing() {
    // x = 0.9 maps to 540 px, past the 300 px canvas.
    assert!(is_blank(&slice_on_blank((0.0, 600.0), (0.9, 0.5), Some(200.0))));
}

#[test]
fn an_area_point_with_no_finite_pixel_draws_nothing() {
    // An infinite y has no finite pixel, so the point is skipped and nothing is drawn.
    assert!(is_blank(&slice_on_blank((0.0, 300.0), (0.5, f32::INFINITY), Some(200.0))));
}

#[test]
fn an_area_with_no_baseline_draws_nothing() {
    assert!(is_blank(&slice_on_blank((0.0, 300.0), (0.5, 0.5), None)));
}

#[test]
fn an_area_slice_above_the_canvas_is_clamped_to_row_zero() {
    // y = 2 maps to -200 px: the slice runs from the canvas top to the last row, and the opaque
    // top pixel is off the canvas, so it is not drawn. The 200 rows of column 150 are all the colour.
    let fb = slice_on_blank((0.0, 300.0), (0.5, 2.0), Some(200.0));
    let filled = (0..fb.height()).filter(|&y| fb.get_pixel(150, y) == Some(colour(1))).count();
    assert_eq!(filled, 200, "the slice above the canvas is not clamped to its 200 rows");
}

#[test]
fn a_one_row_area_with_no_baseline_pixel_draws_nothing() {
    // An open lower y limit makes every y map to NaN, the baseline (y = 0) included. render_area_row
    // then has no baseline pixel and returns, so no pixel of the series colour lands in the panel.
    let margin = Theme::midnight().margin;
    let p =
        plot(Geom::area().alpha(1.0), Theme::midnight(), frame(&[0.5], &["beta"]), xy().fill("g"))
            .coord(Coord::cartesian().ylim(f64::NEG_INFINITY, 1.0))
            .build()
            .expect("builds");
    let fb = p.to_framebuffer().expect("renders");
    let panel = (margin..300 - legend::WIDTH - margin)
        .flat_map(|x| (margin..200 - margin).map(move |y| (x, y)));
    let drawn = panel.filter(|&(x, y)| fb.get_pixel(x, y) == Some(colour(0))).count();
    assert_eq!(drawn, 0, "a series with no baseline pixel drew {drawn} panel pixels");
}
