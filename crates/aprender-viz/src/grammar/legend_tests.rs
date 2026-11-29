//! PMAT-7507: the colour key of a palette theme. A point plot coloured by a text column gets one
//! swatch per category; a hex map with values gets a ramp bar with its minimum and maximum. The key
//! is drawn on the right, in its own band the data never enters.

use crate::color::Rgba;
use crate::framebuffer::Framebuffer;
use crate::grammar::{Aes, DataFrame, GGPlot, Geom, Theme};
use crate::palette::CategoricalPalette;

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

#[test]
fn twelve_categories_are_all_listed() {
    let names: Vec<String> = (0..12).map(|i| format!("c{i:02}")).collect();
    let refs: Vec<&str> = names.iter().map(String::as_str).collect();
    let svg =
        category_plot(Theme::midnight(), &refs).build().expect("builds").to_svg().expect("renders");
    assert!(svg.contains(">c11<"), "svg: the twelfth category is missing");
    assert!(!svg.contains("more<"), "svg: twelve categories should not be summarised");
}

#[test]
fn more_than_twelve_categories_show_eleven_and_a_count() {
    let names: Vec<String> = (0..14).map(|i| format!("c{i:02}")).collect();
    let refs: Vec<&str> = names.iter().map(String::as_str).collect();
    let svg =
        category_plot(Theme::midnight(), &refs).build().expect("builds").to_svg().expect("renders");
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

    #[test]
    fn hex_ramp_key_is_absent_on_the_default_theme() {
        let svg = valued_hex_plot(Theme::grey()).build().expect("builds").to_svg().expect("ok");
        assert!(!svg.contains("</text>"), "svg: the default theme drew a key label");
    }
}
