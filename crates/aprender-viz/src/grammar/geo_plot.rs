//! Map plots (`geo` feature): the framebuffer and the SVG of `geom_polygon` under `coord_geo`,
//! and of `geom_hex`.
//!
//! The plot area is the one panel a single-panel plot gets: the theme margin on every side.
//! Each polygon's rings are projected, fitted to that area with one uniform scale (north up),
//! and filled even-odd. A hex map has no projection: its cells are fitted with the same uniform
//! scale (so hexagons keep their aspect ratio), north up as for polygons, and each hexagon is
//! filled with the colour of its value. The SVG carries the same rings as `fill-rule="evenodd"`
//! paths on top of the framebuffer image. No axes or grid are drawn, since a map has no limits to
//! label.
//!
//! Refused rather than drawn: any layer other than `geom_polygon` under `coord_geo`, a `geom_hex`
//! beside another layer or under any coord but the plain Cartesian one, and any facet. Without the
//! `geo` feature neither exists, so every entry point here is a no-op.

use super::coord::Coord;
use super::facet::Facet;
#[cfg(feature = "geo")]
use super::geom::{Geom, GeomType};
use super::ggplot::Layer;
#[cfg(feature = "geo")]
use super::legend;
use super::theme::Theme;
#[cfg(feature = "geo")]
use crate::color::Rgba;
#[cfg(feature = "geo")]
use crate::error::Error;
use crate::error::Result;
use crate::framebuffer::Framebuffer;
use crate::output::SvgEncoder;

/// One filled shape: its rings in pixel coordinates, and its colour.
#[cfg(feature = "geo")]
type Shape = (Vec<Vec<(f64, f64)>>, Rgba);

/// The fitted pixel rings of every polygon feature, or `None` when the coord is not a map.
#[cfg(feature = "geo")]
fn map_pixels(
    layers: &[Layer],
    coord: &Coord,
    facet: &Facet,
    size: (u32, u32),
    margin: u32,
) -> Result<Option<crate::geo::plot::Features>> {
    use crate::geo::plot::{pixel_features, Features};

    let Coord::Geo { projection } = coord else {
        refuse_polygons_off_map(layers, coord)?;
        return Ok(None);
    };
    if !matches!(facet, Facet::None) {
        return Err(Error::UnsupportedLayer("coord_geo with facets"));
    }
    let mut features: Features = Vec::new();
    for layer in layers {
        match &layer.geom.geom_type {
            GeomType::Polygon { features: polygons } => features.extend(polygons.iter().cloned()),
            _ => return Err(Error::UnsupportedLayer("coord_geo draws geom_polygon layers only")),
        }
    }
    let area = plot_area(size, margin);
    pixel_features(projection.projection(), &features, area)
        .map(Some)
        .map_err(|e| Error::ScaleDomain(e.to_string()))
}

/// Refuses a `geom_polygon` layer under any coord but `coord_geo`. No other path draws it, so
/// without this check the layer would vanish with no error. A plot that also holds a `geom_hex`
/// layer is left to the render path, where `hex_shapes` refuses it with `UnsupportedLayer`.
#[cfg(feature = "geo")]
pub(super) fn refuse_polygons_off_map(layers: &[Layer], coord: &Coord) -> Result<()> {
    let is_map = matches!(coord, Coord::Geo { .. });
    let has_polygon = layers.iter().any(|l| matches!(l.geom.geom_type, GeomType::Polygon { .. }));
    let has_hex = layers.iter().any(|l| matches!(l.geom.geom_type, GeomType::Hex { .. }));
    if has_polygon && !is_map && !has_hex {
        return Err(Error::UnsupportedCoord("geom_polygon needs coord_geo()"));
    }
    Ok(())
}

/// Without the `geo` feature there is no `geom_polygon`, so nothing is refused.
#[cfg(not(feature = "geo"))]
pub(super) fn refuse_polygons_off_map(_layers: &[Layer], _coord: &Coord) -> Result<()> {
    Ok(())
}

/// Refuses map plots in `layout()`, which resolves no polygon, applies no projection and resolves
/// no hexagon. Without this check it returned `Ok` with an empty layer: the polygons and hexagons
/// vanished and the projection was ignored, with no error. Maps are drawn by `to_svg()` and
/// `to_framebuffer()` only.
#[cfg(feature = "geo")]
pub(super) fn refuse_layout(layers: &[Layer], coord: &Coord) -> Result<()> {
    if layers.iter().any(|l| matches!(l.geom.geom_type, GeomType::Polygon { .. })) {
        return Err(Error::UnsupportedLayer(
            "geom_polygon: layout() does not resolve polygons; use to_svg() or to_framebuffer()",
        ));
    }
    if matches!(coord, Coord::Geo { .. }) {
        return Err(Error::UnsupportedCoord(
            "coord_geo: layout() does not apply the projection; use to_svg() or to_framebuffer()",
        ));
    }
    if layers.iter().any(|l| matches!(l.geom.geom_type, GeomType::Hex { .. })) {
        return Err(Error::UnsupportedLayer(
            "geom_hex: layout() does not resolve hexagons; use to_svg() or to_framebuffer()",
        ));
    }
    Ok(())
}

/// Without the `geo` feature there is no `geom_polygon` and no `coord_geo`, so nothing is refused.
#[cfg(not(feature = "geo"))]
pub(super) fn refuse_layout(_layers: &[Layer], _coord: &Coord) -> Result<()> {
    Ok(())
}

/// The `(x, y, width, height)` of the plot area, in pixels, as `f64` for the fit.
#[cfg(feature = "geo")]
fn plot_area(size: (u32, u32), margin: u32) -> (f64, f64, f64, f64) {
    let (width, height) = size;
    let inner_w = width.saturating_sub(margin.saturating_mul(2));
    let inner_h = height.saturating_sub(margin.saturating_mul(2));
    (f64::from(margin), f64::from(margin), f64::from(inner_w), f64::from(inner_h))
}

/// The colour of each polygon feature, across the layers in order.
///
/// Without a palette every feature takes [`crate::geo::plot::POLYGON_FILL`], as before. With one,
/// a layer whose colour the user gave fills all its features with it; any other feature `k` takes
/// `palette[k % len]` (PMAT-7507).
#[cfg(feature = "geo")]
fn polygon_colours(layers: &[Layer], palette: Option<&[Rgba]>) -> Vec<Rgba> {
    let palette = palette.filter(|p| !p.is_empty());
    let mut colours = Vec::new();
    for layer in layers {
        if let GeomType::Polygon { features } = &layer.geom.geom_type {
            for _ in features {
                let k = colours.len();
                let colour = match (palette, layer.aes.color_value) {
                    (None, _) => crate::geo::plot::POLYGON_FILL,
                    (Some(_), Some(own)) if !layer.palette_default => own,
                    (Some(p), _) => p[k % p.len()],
                };
                colours.push(colour);
            }
        }
    }
    colours
}

/// Every filled shape of a map plot, or `None` when the plot is not a map.
///
/// # Errors
///
/// The errors of [`hex_shapes`] for a hex plot, and of `map_pixels` for a polygon plot.
#[cfg(feature = "geo")]
pub(super) fn map_shapes(
    layers: &[Layer],
    coord: &Coord,
    facet: &Facet,
    size: (u32, u32),
    theme: &Theme,
) -> Result<Option<Vec<Shape>>> {
    if layers.iter().any(|l| matches!(l.geom.geom_type, GeomType::Hex { .. })) {
        return hex_shapes(layers, coord, facet, size, theme).map(Some);
    }
    let Some(pixels) = map_pixels(layers, coord, facet, size, theme.margin)? else {
        return Ok(None);
    };
    let colours = polygon_colours(layers, theme.palette);
    Ok(Some(pixels.into_iter().zip(colours).collect()))
}

/// The shapes of a `geom_hex` plot: every cell's hexagon, fitted to the plot area with the same
/// uniform, north-up fit as a polygon map. Larger plane `y` is drawn higher, so a hexagon's row
/// is oriented exactly as the same plane point would be under `geom_polygon`.
///
/// # Errors
///
/// [`Error::UnsupportedLayer`] for anything but exactly one `geom_hex` layer, a facet, a flipped
/// or axis-limited Cartesian coord, or any other coord; the errors of [`hex_colours`] for the cells.
#[cfg(feature = "geo")]
fn hex_shapes(
    layers: &[Layer],
    coord: &Coord,
    facet: &Facet,
    size: (u32, u32),
    theme: &Theme,
) -> Result<Vec<Shape>> {
    use crate::geo::plot::{fit_to_area, Features};

    if !matches!(coord, Coord::Cartesian { xlim: None, ylim: None, flip: false }) {
        return Err(Error::UnsupportedLayer(
            "geom_hex draws on the plain Cartesian coord, with no flip or axis limits",
        ));
    }
    if !matches!(facet, Facet::None) {
        return Err(Error::UnsupportedLayer("geom_hex with facets"));
    }
    let alone = || Error::UnsupportedLayer("geom_hex draws alone: one geom_hex layer, no other");
    // Exactly one layer, and it is a hex layer: any other shape is refused by the same error.
    let [Layer { geom: Geom { geom_type: GeomType::Hex { layout, cells }, .. }, .. }] = layers
    else {
        return Err(alone());
    };
    // Under a palette theme the hexagons take the midnight ramp whatever colour the layer has,
    // since geom_hex fills from values and ignores a colour; viridis is for no palette (PMAT-7507).
    let midnight = theme.palette.is_some_and(|p| !p.is_empty());
    let colours = hex_colours(cells, midnight)?;
    let plane: Features =
        cells.iter().map(|&(cell, _)| vec![hex_plane_ring(layout, cell)]).collect();
    // The ramp key takes a band on the right, so the hexagons are fitted to what is left (PMAT-7507).
    let right = if hex_key(layers, theme, size.1).is_some() { legend::WIDTH } else { 0 };
    let fit = (size.0.saturating_sub(right), size.1);
    let fitted = fit_to_area(&plane, plot_area(fit, theme.margin));
    Ok(fitted.into_iter().zip(colours).collect())
}

/// One cell's six corners in plane coordinates, the same plane a polygon map projects into.
#[cfg(feature = "geo")]
fn hex_plane_ring(
    layout: &crate::geo::hex::HexLayout,
    cell: crate::geo::hex::Cell,
) -> Vec<(f64, f64)> {
    layout.corners(cell).to_vec()
}

/// The colour of each hexagon: its value on a sequential scale over the range of all values. The
/// scale is viridis, or the midnight ramp when `midnight` is set (PMAT-7507).
///
/// All values equal leaves no range, so every hexagon takes the scale's midpoint colour.
///
/// # Errors
///
/// [`Error::ScaleDomain`] for an empty cell list, a non-finite value, or values the scale cannot
/// hold (outside the `f32` range, or too close together to tell apart).
#[cfg(feature = "geo")]
fn hex_colours(cells: &[(crate::geo::hex::Cell, f64)], midnight: bool) -> Result<Vec<Rgba>> {
    use crate::scale::{ColorScale, Scale};

    let scale_for = |domain: (f32, f32)| {
        if midnight {
            ColorScale::midnight_sequential(domain)
        } else {
            ColorScale::viridis(domain)
        }
    };
    if cells.is_empty() {
        return Err(Error::ScaleDomain("geom_hex has no cells".into()));
    }
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for &(_, value) in cells {
        if !value.is_finite() {
            return Err(Error::ScaleDomain(format!("geom_hex value {value} is not finite")));
        }
        lo = lo.min(value);
        hi = hi.max(value);
    }
    // No range: the scale is built on (0, 1) and every hexagon takes its midpoint. That domain
    // always builds, so the one construction below is the only scale error path.
    let flat = hi <= lo;
    let (lo32, hi32) = if flat { (0.0, 1.0) } else { (lo as f32, hi as f32) };
    if !flat && !(lo32.is_finite() && hi32.is_finite()) {
        return Err(Error::ScaleDomain("geom_hex values exceed the f32 range".into()));
    }
    let scale = scale_for((lo32, hi32)).ok_or_else(|| {
        Error::ScaleDomain("geom_hex values are too close together to colour apart".into())
    })?;
    if flat {
        return Ok(vec![scale.scale(0.5); cells.len()]);
    }
    Ok(cells.iter().map(|&(_, value)| scale.scale(value as f32)).collect())
}

/// The error a refused ring becomes on every map path. `draw` and `svg_polygons` both use it, so
/// the framebuffer and the SVG refuse with the same message.
#[cfg(feature = "geo")]
fn fill_error(e: crate::geo::FillError) -> Error {
    Error::Rendering(e.to_string())
}

/// Draws a map plot into a framebuffer of `size`, or returns `None` when the plot is not a map.
///
/// # Errors
///
/// [`Error::UnsupportedLayer`] for a non-polygon layer under `coord_geo` or a facet, [`Error::ScaleDomain`]
/// when the projection refuses a vertex or a hex value is refused, and [`Error::Rendering`] when a
/// ring is degenerate.
#[cfg(feature = "geo")]
pub(super) fn draw(
    layers: &[Layer],
    coord: &Coord,
    facet: &Facet,
    size: (u32, u32),
    theme: &Theme,
) -> Result<Option<Framebuffer>> {
    use crate::geo::fill::fill_polygon_even_odd;

    let Some(shapes) = map_shapes(layers, coord, facet, size, theme)? else {
        return Ok(None);
    };
    let mut fb = Framebuffer::new(size.0, size.1)?;
    fb.clear(theme.background);
    let (x, y, w, h) = plot_area(size, theme.margin);
    let (x, y, w, h) = (x as u32, y as u32, w as u32, h as u32);
    for py in y..y.saturating_add(h) {
        for px in x..x.saturating_add(w) {
            fb.set_pixel(px, py, theme.panel_background);
        }
    }
    for (rings, colour) in &shapes {
        fill_polygon_even_odd(&mut fb, rings, *colour).map_err(fill_error)?;
    }
    if let Some(border) = theme.map_border {
        draw_outlines(&mut fb, &shapes, border, theme);
    }
    if let Some(ramp) = hex_key(layers, theme, size.1) {
        ramp.draw(&mut fb, size.0.saturating_sub(legend::WIDTH), theme.margin);
    }
    Ok(Some(fb))
}

/// The smallest extent, across its pixel bounding box, that a shape needs to keep its outline under
/// a palette theme (PMAT-7507). Under this a shape is all edge: its outline would cover its fill.
#[cfg(feature = "geo")]
const MIN_OUTLINE_ACROSS_PX: f64 = 6.0;

/// Whether a shape keeps its outline. Under a palette theme a shape under [`MIN_OUTLINE_ACROSS_PX`]
/// across its bounding box does not (PMAT-7507). Every other theme keeps every outline.
#[cfg(feature = "geo")]
fn outlined(shape: &Shape, theme: &Theme) -> bool {
    let palette = theme.palette.is_some_and(|p| !p.is_empty());
    !palette || across(&shape.0) >= MIN_OUTLINE_ACROSS_PX
}

/// The larger side of the bounding box of `rings`, in pixels. No vertex leaves it negative
/// infinity, which is under any floor.
#[cfg(feature = "geo")]
fn across(rings: &[Vec<(f64, f64)>]) -> f64 {
    let mut lo = (f64::INFINITY, f64::INFINITY);
    let mut hi = (f64::NEG_INFINITY, f64::NEG_INFINITY);
    for &(x, y) in rings.iter().flatten() {
        lo = (lo.0.min(x), lo.1.min(y));
        hi = (hi.0.max(x), hi.1.max(y));
    }
    (hi.0 - lo.0).max(hi.1 - lo.1)
}

/// Draws every ring of every outlined shape as a 1px line in `border`, over all the fills, so a
/// shared edge and a hole's edge both show (PMAT-7507).
#[cfg(feature = "geo")]
fn draw_outlines(fb: &mut Framebuffer, shapes: &[Shape], border: Rgba, theme: &Theme) {
    use crate::render::draw_line;

    for (rings, _) in shapes.iter().filter(|s| outlined(s, theme)) {
        for ring in rings {
            let n = ring.len();
            for i in 0..n {
                let (x0, y0) = ring[i];
                let (x1, y1) = ring[(i + 1) % n];
                let round = |v: f64| v.round() as i32;
                draw_line(fb, round(x0), round(y0), round(x1), round(y1), border);
            }
        }
    }
}

/// Draws a map plot into a framebuffer of `size`, or returns `None` when `coord` is not a map.
#[cfg(not(feature = "geo"))]
pub(super) fn draw(
    _layers: &[Layer],
    _coord: &Coord,
    _facet: &Facet,
    _size: (u32, u32),
    _theme: &Theme,
) -> Result<Option<Framebuffer>> {
    Ok(None)
}

/// Adds the map's shapes to `svg` as `fill-rule="evenodd"` paths. Other plots return `svg`.
///
/// # Errors
///
/// The same as [`draw`].
#[cfg(feature = "geo")]
pub(super) fn svg_polygons(
    layers: &[Layer],
    coord: &Coord,
    facet: &Facet,
    size: (u32, u32),
    theme: &Theme,
    mut svg: SvgEncoder,
) -> Result<SvgEncoder> {
    use crate::geo::fill::svg_path_d;

    let Some(shapes) = map_shapes(layers, coord, facet, size, theme)? else {
        return Ok(svg);
    };
    let mut paths = Vec::with_capacity(shapes.len());
    for (rings, colour) in &shapes {
        let d = svg_path_d(rings).map_err(fill_error)?;
        paths.push((d, *colour));
    }
    for (d, colour) in &paths {
        svg = svg.path_even_odd(d, *colour);
    }
    // The outlines follow every fill, so each one sits on top of the regions beside it (PMAT-7507).
    if let Some(border) = theme.map_border {
        for ((d, _), shape) in paths.iter().zip(&shapes) {
            if outlined(shape, theme) {
                svg = svg.path(d, None, Some(border), 1.0);
            }
        }
    }
    if let Some(ramp) = hex_key(layers, theme, size.1) {
        svg = ramp.svg(svg, size.0.saturating_sub(legend::WIDTH), theme.margin, theme.axis_color);
    }
    Ok(svg)
}

/// Adds the map's polygons to `svg`. Without the `geo` feature there are none.
#[cfg(not(feature = "geo"))]
pub(super) fn svg_polygons(
    _layers: &[Layer],
    _coord: &Coord,
    _facet: &Facet,
    _size: (u32, u32),
    _theme: &Theme,
    svg: SvgEncoder,
) -> Result<SvgEncoder> {
    Ok(svg)
}

/// Whether `coord` is a map projection, which draws no axes.
#[cfg(feature = "geo")]
pub(super) fn is_geo(coord: &Coord) -> bool {
    matches!(coord, Coord::Geo { .. })
}

/// Whether `coord` is a map projection. Without the `geo` feature it never is.
#[cfg(not(feature = "geo"))]
pub(super) fn is_geo(_coord: &Coord) -> bool {
    false
}

/// Whether the plot is drawn as a map, with no axes: a `coord_geo` plot or a `geom_hex` plot.
#[cfg(feature = "geo")]
pub(super) fn is_map(layers: &[Layer], coord: &Coord) -> bool {
    is_geo(coord) || layers.iter().any(|l| matches!(l.geom.geom_type, GeomType::Hex { .. }))
}

/// Whether the plot is drawn as a map. Without the `geo` feature only `is_geo` can say so.
#[cfg(not(feature = "geo"))]
pub(super) fn is_map(_layers: &[Layer], coord: &Coord) -> bool {
    is_geo(coord)
}

/// The ramp key of a palette-theme `geom_hex` plot on a canvas `canvas_height` px tall, or `None`
/// for any other plot, a plot with no palette, one whose values have no range, or a canvas with no
/// room for even one ramp step (PMAT-7507).
#[cfg(feature = "geo")]
fn hex_key(layers: &[Layer], theme: &Theme, canvas_height: u32) -> Option<legend::Ramp> {
    let [layer] = layers else {
        return None;
    };
    let GeomType::Hex { cells, .. } = &layer.geom.geom_type else {
        return None;
    };
    if !theme.palette.is_some_and(|p| !p.is_empty()) {
        return None;
    }
    let margin = theme.margin;
    let height = legend::ramp_height(margin, canvas_height.saturating_sub(margin))?;
    let values: Vec<f64> = cells.iter().map(|&(_, value)| value).collect();
    legend::Ramp::of_values(&values, height)
}

#[cfg(all(test, feature = "geo"))]
mod polygon_colour_tests {
    use super::*;

    fn square(x0: f64) -> Vec<Vec<(f64, f64)>> {
        vec![vec![(x0, 0.0), (x0 + 1.0, 0.0), (x0 + 1.0, 1.0), (x0, 1.0)]]
    }

    /// A point layer, which has no polygon features, before a polygon layer of two features.
    fn point_then_polygon() -> Vec<Layer> {
        let features = vec![square(0.0), square(2.0)];
        vec![Layer::new(Geom::point()), Layer::new(Geom::polygon(features))]
    }

    #[test]
    fn only_polygon_features_get_colours_in_order() {
        let layers = point_then_polygon();

        let no_palette = polygon_colours(&layers, None);
        assert_eq!(no_palette, vec![crate::geo::plot::POLYGON_FILL; 2]);

        let palette = [Rgba::RED, Rgba::GREEN, Rgba::BLUE];
        let with_palette = polygon_colours(&layers, Some(&palette));
        assert_eq!(with_palette, vec![Rgba::RED, Rgba::GREEN]);
    }
}
