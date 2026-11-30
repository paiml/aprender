//! PMAT-7507: the colour key of a palette theme. A point plot coloured by a text column gets one
//! swatch per category; a hex map with values gets a ramp bar with its minimum and maximum. The key
//! is drawn on the right, in its own band the data never enters.

use crate::color::Rgba;
use crate::framebuffer::Framebuffer;
use crate::grammar::{Aes, DataFrame, GGPlot, Geom, Layer, Theme};
use crate::palette::CategoricalPalette;

/// The pixels of one swatch: the key draws each as a 10 by 10 px square.
const SWATCH_PX: usize = 10 * 10;

/// The text of the `<text>` element that ends with `>{text}</text>`, as its `y` coordinate.
fn y_of_text(svg: &str, text: &str) -> f32 {
    let at = svg.find(&format!(">{text}</text>")).unwrap_or_else(|| panic!("svg: no {text}"));
    let open = svg[..at].rfind("<text").expect("svg: label outside a text element");
    let element = &svg[open..at];
    let start = element.find(" y=\"").expect("svg: text without y") + 4;
    let len = element[start..].find('"').expect("svg: unclosed y");
    element[start..start + len].parse().expect("svg: y is not a number")
}

/// A point plot of `names` drawn `w` by `h` px, one point per name at `(i, i)`.
fn sized_category_plot(theme: Theme, names: &[&str], w: u32, h: u32) -> GGPlot {
    category_plot(theme, names).dimensions(w, h)
}

/// A second point layer with its own data: `xs` on both axes, and `names` as the colour column.
fn own_layer(xs: &[f32], names: &[&str]) -> Layer {
    let mut df = DataFrame::new();
    df.add_column_f32("x", xs);
    df.add_column_f32("y", xs);
    df.add_column_str("g", names);
    Layer::new(Geom::point()).data(df)
}

/// A second point layer with its own data and no colour column: it takes no category.
fn plain_layer(xs: &[f32]) -> Layer {
    let mut df = DataFrame::new();
    df.add_column_f32("x", xs);
    df.add_column_f32("y", xs);
    Layer::new(Geom::point()).data(df)
}

#[test]
fn blank_category_cell_is_grey_and_listed_as_missing() {
    // The same three points in both plots; only the middle name differs. A blank cell must not
    // take the colour of a category, so the marks of alpha and beta match a plot with a name there.
    let blank = category_plot(Theme::midnight(), &["alpha", "", "beta"]);
    let named = category_plot(Theme::midnight(), &["alpha", "gamma", "beta"]);
    let (blank, named) = (blank.build().expect("builds"), named.build().expect("builds"));
    let (fb_blank, fb_named) =
        (blank.to_framebuffer().expect("renders"), named.to_framebuffer().expect("renders"));
    assert_eq!(count(&fb_blank, colour(0)), count(&fb_named, colour(0)), "alpha gained marks");
    assert_eq!(count(&fb_blank, colour(1)), count(&fb_named, colour(1)), "beta's swatch moved");
    assert!(
        count(&fb_blank, Theme::midnight().axis_color)
            > count(&fb_named, Theme::midnight().axis_color),
        "the blank mark is not grey"
    );
    let svg = blank.to_svg().expect("renders");
    assert!(svg.contains(">(missing)<"), "svg: the key has no (missing) row");
    assert!(
        svg.contains(&fill_of(Theme::midnight().axis_color)),
        "svg: the missing swatch is not grey"
    );
}

#[test]
fn categories_of_every_category_layer_share_one_numbering() {
    // Layer one names beta, alpha; layer two (its own data) names alpha, gamma. One list: beta 0,
    // alpha 1, gamma 2. The key lists all three, and alpha is colour 1 in both layers.
    let plot = category_plot(Theme::midnight(), &["beta", "alpha"])
        .layer(own_layer(&[2.0, 3.0], &["alpha", "gamma"]))
        .build()
        .expect("builds");
    let fb = plot.to_framebuffer().expect("renders");
    let svg = plot.to_svg().expect("renders");
    let at = |name: &str| svg.find(&format!(">{name}<")).unwrap_or_else(|| panic!("no {name}"));
    assert!(at("beta") < at("alpha") && at("alpha") < at("gamma"), "key order is not shared");
    // Each swatch is SWATCH_PX; beta (colour 0) has one mark, so one mark is count(0) - SWATCH_PX.
    let mark = count(&fb, colour(0)) - SWATCH_PX;
    assert_eq!(count(&fb, colour(2)), SWATCH_PX + mark, "gamma should have one mark");
    assert_eq!(count(&fb, colour(1)), SWATCH_PX + 2 * mark, "alpha should have two marks");
}

#[test]
fn plain_layer_takes_the_colour_after_the_categories() {
    // Two categories, so the plain layer is palette[2], not the second category's palette[1].
    let plot = category_plot(Theme::midnight(), &["alpha", "beta"])
        .layer(plain_layer(&[2.0]))
        .build()
        .expect("builds");
    let fb = plot.to_framebuffer().expect("renders");
    let one_mark_px = count(&fb, colour(0)) - SWATCH_PX;
    assert_eq!(count(&fb, colour(2)), one_mark_px, "the plain layer is not palette[2]");
}

/// `n` category names, `k0` onwards, as one point each at `(i, i)`.
fn category_names(n: usize) -> Vec<String> {
    (0..n).map(|i| format!("k{i}")).collect()
}

#[test]
fn plain_layers_past_five_categories_share_the_one_free_slot() {
    // Five categories use palette[0..5]; the free slot is palette[5], which both plain layers take.
    let names = category_names(5);
    let refs: Vec<&str> = names.iter().map(String::as_str).collect();
    let plot = category_plot(Theme::midnight(), &refs)
        .layer(plain_layer(&[9.5]))
        .layer(plain_layer(&[10.5]))
        .build()
        .expect("builds");
    let fb = plot.to_framebuffer().expect("renders");
    let mark = count(&fb, colour(0)) - SWATCH_PX;
    assert_eq!(count(&fb, colour(5)), 2 * mark, "the plain layers should both take palette[5]");
}

/// With `n >= 6` categories every palette slot is a category's, so a plain layer takes the text
/// colour, and it adds exactly one mark's pixels to the text colour.
fn plain_layer_takes_the_text_colour_past(n: usize) {
    let names = category_names(n);
    let refs: Vec<&str> = names.iter().map(String::as_str).collect();
    let base = category_plot(Theme::midnight(), &refs).build().expect("builds");
    let with =
        category_plot(Theme::midnight(), &refs).layer(plain_layer(&[9.5])).build().expect("builds");
    let text = Theme::midnight().text_color;
    let fb_base = base.to_framebuffer().expect("renders");
    let fb_with = with.to_framebuffer().expect("renders");
    // Category 1 is drawn by exactly one mark here; with 7 categories category 6 wraps onto
    // palette[0], so colour(0) would count two marks.
    let mark = count(&fb_base, colour(1)) - SWATCH_PX;
    assert_eq!(
        count(&fb_with, text),
        count(&fb_base, text) + mark,
        "the plain layer past {n} categories is not text_color"
    );
}

#[test]
fn plain_layer_past_six_categories_takes_the_text_colour() {
    plain_layer_takes_the_text_colour_past(6);
}

#[test]
fn plain_layer_past_seven_categories_takes_the_text_colour() {
    plain_layer_takes_the_text_colour_past(7);
}

#[test]
fn long_non_ascii_name_is_truncated_char_safely() {
    let name = "é".repeat(40);
    let svg = sized_category_plot(Theme::midnight(), &[name.as_str()], 300, 200)
        .build()
        .expect("builds")
        .to_svg()
        .expect("renders");
    assert!(!svg.contains(&name), "svg: the full 40-char name fits the key");
    assert!(svg.contains(&format!(">{}", "é".repeat(4))), "svg: the name lost its start");
    assert!(svg.contains("…</text>"), "svg: the cut name has no ellipsis");
}

#[test]
fn short_names_are_not_truncated() {
    let svg = category_plot(Theme::midnight(), &["alpha"])
        .build()
        .expect("builds")
        .to_svg()
        .expect("renders");
    assert!(svg.contains(">alpha<"), "svg: a short name was cut");
}

#[test]
fn key_rows_stop_at_the_canvas_height_with_a_count() {
    // 12 categories on 160 px with a 40 px margin: 5 rows fit, so 4 names and "+8 more".
    let names: Vec<String> = (0..12).map(|i| format!("c{i:02}")).collect();
    let refs: Vec<&str> = names.iter().map(String::as_str).collect();
    let svg = sized_category_plot(Theme::midnight(), &refs, 300, 160)
        .build()
        .expect("builds")
        .to_svg()
        .expect("renders");
    assert!(svg.contains(">c03<"), "svg: the fourth row is missing");
    assert!(!svg.contains(">c04<"), "svg: a row ran past the canvas");
    assert!(svg.contains(">+8 more<"), "svg: the overflow count is missing");
    assert!(y_of_text(&svg, "c03") <= 160.0, "svg: the last shown row is below the canvas");
}

#[test]
fn key_is_absent_when_not_one_row_fits() {
    let svg = sized_category_plot(Theme::midnight(), &["alpha", "beta"], 300, 85)
        .build()
        .expect("builds")
        .to_svg()
        .expect("renders");
    assert!(!svg.contains(">alpha<"), "svg: a key was drawn with no room for a row");
}

#[test]
fn key_stays_within_a_short_canvas_for_one_row() {
    let svg = sized_category_plot(Theme::midnight(), &["alpha", "beta"], 300, 100)
        .build()
        .expect("builds")
        .to_svg()
        .expect("renders");
    assert!(svg.contains(">+2 more<"), "svg: a two-category key on one row should count the rest");
    assert!(y_of_text(&svg, "+2 more") <= 100.0, "svg: the count runs off the canvas");
}

/// The `x` coordinate of every `<text>` element in `svg`, in document order.
fn text_xs(svg: &str) -> Vec<f32> {
    svg.match_indices("<text ")
        .map(|(at, _)| {
            let element = &svg[at..];
            let tag = &element[..element.find('>').expect("svg: unclosed text tag")];
            let start = tag.find(" x=\"").expect("svg: text without x") + 4;
            let len = tag[start..].find('"').expect("svg: unclosed x");
            tag[start..start + len].parse().expect("svg: x is not a number")
        })
        .collect()
}

#[test]
fn key_labels_start_inside_the_canvas_width() {
    // Twelve long names on a 300 px canvas: every label, the key's and the axes', starts before
    // the right edge, so the band never writes text past the canvas.
    let names: Vec<String> = (0..12).map(|i| format!("category-{i:02}")).collect();
    let refs: Vec<&str> = names.iter().map(String::as_str).collect();
    let svg = sized_category_plot(Theme::midnight(), &refs, 300, 280)
        .build()
        .expect("builds")
        .to_svg()
        .expect("renders");
    let xs = text_xs(&svg);
    assert!(xs.len() > 12, "svg: the key labels are missing");
    assert!(xs.iter().all(|&x| x < 300.0), "svg: a label starts past the canvas width: {xs:?}");
}

/// Exact-colour pixel count of a rendered framebuffer.
fn count(fb: &Framebuffer, c: Rgba) -> usize {
    count_from(fb, c, 0)
}

/// Exact-colour pixel count in the columns at `x_from` and right of it.
fn count_from(fb: &Framebuffer, c: Rgba, x_from: u32) -> usize {
    (0..fb.height())
        .flat_map(|y| (x_from..fb.width()).map(move |x| (x, y)))
        .filter(|&(x, y)| fb.get_pixel(x, y) == Some(c))
        .count()
}

/// Exact-colour pixel count at columns `x_from` and right of it, rows `y_from` and down.
fn count_below(fb: &Framebuffer, c: Rgba, x_from: u32, y_from: u32) -> usize {
    (y_from..fb.height())
        .flat_map(|y| (x_from..fb.width()).map(move |x| (x, y)))
        .filter(|&(x, y)| fb.get_pixel(x, y) == Some(c))
        .count()
}

/// The SVG attribute a fill of `c` is written as.
fn fill_of(c: Rgba) -> String {
    format!("fill=\"rgb({},{},{})\"", c.r, c.g, c.b)
}

fn colour(k: usize) -> Rgba {
    CategoricalPalette::colour(k)
}

/// One point per name, the name as the text colour column `g`.
fn category_plot(theme: Theme, names: &[&str]) -> GGPlot {
    let xs: Vec<f32> = (0..names.len()).map(|i| i as f32).collect();
    let mut df = DataFrame::new();
    df.add_column_f32("x", &xs);
    df.add_column_f32("y", &xs);
    df.add_column_str("g", names);
    GGPlot::new()
        .data(df)
        .aes(Aes::new().x("x").y("y").color("g"))
        .geom(Geom::point())
        .theme(theme)
        .dimensions(300, 200)
}

#[test]
fn category_legend_lists_names_in_first_appearance_order() {
    let plot = category_plot(Theme::midnight(), &["beta", "alpha", "beta", "gamma"])
        .build()
        .expect("builds");
    let svg = plot.to_svg().expect("renders");
    let at = |name: &str| svg.find(&format!(">{name}<")).unwrap_or_else(|| panic!("no {name}"));
    assert!(at("beta") < at("alpha"), "beta appeared first");
    assert!(at("alpha") < at("gamma"), "alpha appeared before gamma");
}

#[test]
fn category_legend_swatches_carry_the_colours_the_marks_use() {
    let plot =
        category_plot(Theme::midnight(), &["beta", "alpha", "gamma"]).build().expect("builds");
    let fb = plot.to_framebuffer().expect("renders");
    let svg = plot.to_svg().expect("renders");
    for k in 0..3 {
        assert!(count(&fb, colour(k)) > 0, "the marks take palette colour {k}");
        assert!(svg.contains(&fill_of(colour(k))), "svg: the key swatch {k} is missing");
    }
}

#[test]
fn category_legend_escapes_names() {
    let plot = category_plot(Theme::midnight(), &["<a&b>", "plain"]).build().expect("builds");
    let svg = plot.to_svg().expect("renders");
    assert!(svg.contains("&lt;a&amp;b&gt;"), "svg: the category name is not escaped");
    assert!(!svg.contains("<a&b>"), "svg: the raw category name reached the markup");
}

// The key needs 12 rows of 16 px between the margins: a 280 px canvas (40 px margins) holds them.
#[test]
fn twelve_categories_are_all_listed() {
    let names: Vec<String> = (0..12).map(|i| format!("c{i:02}")).collect();
    let refs: Vec<&str> = names.iter().map(String::as_str).collect();
    let svg = sized_category_plot(Theme::midnight(), &refs, 300, 280)
        .build()
        .expect("builds")
        .to_svg()
        .expect("renders");
    assert!(svg.contains(">c11<"), "svg: the twelfth category is missing");
    assert!(!svg.contains("more<"), "svg: twelve categories should not be summarised");
}

#[test]
fn more_than_twelve_categories_show_eleven_and_a_count() {
    let names: Vec<String> = (0..14).map(|i| format!("c{i:02}")).collect();
    let refs: Vec<&str> = names.iter().map(String::as_str).collect();
    let svg = sized_category_plot(Theme::midnight(), &refs, 300, 280)
        .build()
        .expect("builds")
        .to_svg()
        .expect("renders");
    assert!(svg.contains(">c10<"), "svg: the eleventh category is missing");
    assert!(!svg.contains(">c11<"), "svg: a twelfth category was listed");
    assert!(svg.contains(">+3 more<"), "svg: the overflow count is missing");
}

#[test]
fn default_theme_draws_no_category_legend() {
    let svg = category_plot(Theme::grey(), &["beta", "alpha"])
        .build()
        .expect("builds")
        .to_svg()
        .expect("renders");
    assert!(!svg.contains(">alpha<"), "svg: the default theme drew a colour key");
}

#[test]
fn explicit_colour_draws_no_category_legend() {
    let plot = GGPlot::new()
        .data({
            let mut df = DataFrame::new();
            df.add_column_f32("x", &[0.0, 1.0]);
            df.add_column_f32("y", &[0.0, 1.0]);
            df.add_column_str("g", &["beta", "alpha"]);
            df
        })
        .aes(Aes::new().x("x").y("y").color("g"))
        .geom(Geom::point().aes(Aes::new().color_value(Rgba::RED)))
        .theme(Theme::midnight())
        .dimensions(300, 200);
    let built = plot.build().expect("builds");
    let svg = built.to_svg().expect("renders");
    assert!(!svg.contains(">alpha<"), "svg: an explicit colour drew a colour key");
    assert!(count(&built.to_framebuffer().expect("renders"), Rgba::RED) > 0, "the marks are red");
}

#[test]
fn category_marks_stay_clear_of_the_key() {
    let plot =
        category_plot(Theme::midnight(), &["beta", "alpha", "gamma"]).build().expect("builds");
    let fb = plot.to_framebuffer().expect("renders");
    // The swatches sit in the band from the top margin down; marks never reach below them.
    let below_swatches = 40 + 3 * 16 + 10;
    for k in 0..3 {
        assert_eq!(
            count_below(&fb, colour(k), 200, below_swatches),
            0,
            "a mark ran into the key band"
        );
    }
}

/// PMAT-7629: a key that leaves no plot area beside it is dropped, and the panel takes the full
/// width. At width 150 the 96 px key band would leave the panels no width at all.
#[test]
fn category_key_is_dropped_when_it_leaves_no_panel_width() {
    let plot = sized_category_plot(Theme::midnight(), &["beta", "alpha", "gamma"], 150, 200)
        .build()
        .expect("builds");
    let svg = plot.to_svg().expect("renders");
    assert!(!svg.contains(">alpha<"), "svg: a key was drawn beside no panel");
    let fb = plot.to_framebuffer().expect("renders");
    assert!(count(&fb, Theme::midnight().panel_background) > 0, "the panel has no width");
}

#[cfg(feature = "geo")]
mod hex {
    use super::*;
    use crate::geo::hex::{Cell, HexLayout};
    use crate::scale::{ColorScale, Scale};

    /// Three hexagons, valued 0, 5 and 10, on a 300 px plot so the key has room.
    fn valued_hex_plot(theme: Theme) -> GGPlot {
        let layout = HexLayout::new((0.0, 0.0), 10.0).expect("valid layout");
        let cells = vec![
            (Cell { q: 0, r: 0 }, 0.0),
            (Cell { q: 1, r: 0 }, 5.0),
            (Cell { q: 0, r: 1 }, 10.0),
        ];
        GGPlot::new().geom(Geom::hex(layout, cells)).theme(theme).dimensions(300, 300)
    }

    #[test]
    fn hex_ramp_key_labels_the_minimum_and_maximum() {
        let svg = valued_hex_plot(Theme::midnight()).build().expect("builds").to_svg().expect("ok");
        assert!(svg.contains(">0</text>"), "svg: the minimum value is not labelled");
        assert!(svg.contains(">10</text>"), "svg: the maximum value is not labelled");
    }

    #[test]
    fn hex_outlines_stay_clear_of_the_ramp_key() {
        // The outline colour is only ever a hexagon's; the ramp bar never uses it.
        let outline = Theme::midnight().map_border.expect("midnight draws outlines");
        let fb = valued_hex_plot(Theme::midnight())
            .build()
            .expect("builds")
            .to_framebuffer()
            .expect("renders");
        assert!(count(&fb, outline) > 0, "the hexagons lost their outlines");
        assert_eq!(count_from(&fb, outline, 200), 0, "a hexagon ran into the key band");
        let ramp = ColorScale::midnight_sequential((0.0, 10.0)).expect("valid domain");
        let top = ramp.scale((10.0 * 31.5 / 32.0) as f32);
        assert!(count_from(&fb, top, 200) > 0, "the ramp bar is missing");
    }

    /// The valued plot of `valued_hex_plot`, `h` px tall.
    fn short_hex_plot(h: u32) -> GGPlot {
        let layout = HexLayout::new((0.0, 0.0), 10.0).expect("valid layout");
        let cells = vec![(Cell { q: 0, r: 0 }, 0.0), (Cell { q: 1, r: 0 }, 10.0)];
        GGPlot::new().geom(Geom::hex(layout, cells)).theme(Theme::midnight()).dimensions(300, h)
    }

    #[test]
    fn hex_ramp_key_stays_on_a_short_canvas() {
        // 120 px less 2 margins leaves 40 px: the bar shrinks, and its low label stays on the canvas.
        let svg = short_hex_plot(120).build().expect("builds").to_svg().expect("ok");
        assert!(y_of_text(&svg, "0") <= 120.0, "svg: the ramp's minimum label runs off the canvas");
        assert!(
            y_of_text(&svg, "10") <= 120.0,
            "svg: the ramp's maximum label runs off the canvas"
        );
    }

    #[test]
    fn hex_ramp_key_is_absent_when_the_bar_cannot_fit() {
        let svg = short_hex_plot(100).build().expect("builds").to_svg().expect("ok");
        assert!(!svg.contains(">10</text>"), "svg: a ramp was drawn with no room for it");
    }

    #[test]
    fn hex_ramp_key_is_absent_on_the_default_theme() {
        let svg = valued_hex_plot(Theme::grey()).build().expect("builds").to_svg().expect("ok");
        assert!(!svg.contains("</text>"), "svg: the default theme drew a key label");
    }
}
