//! Map plots under `coord_geo` (`geo` feature): the framebuffer and the SVG of `geom_polygon`.
//!
//! The plot area is the one panel a single-panel plot gets: the theme margin on every side.
//! Each polygon's rings are projected, fitted to that area with one uniform scale (north up),
//! and filled even-odd in its layer's fill: a fixed fill, else a fixed colour, else `POLYGON_FILL`.
//! The SVG carries the same rings as `fill-rule="evenodd"` paths on top of
//! the framebuffer image. No axes or grid are drawn, since a map has no limits to label.
//!
//! Refused rather than drawn: any layer other than `geom_polygon`, any facet, and any aesthetic a
//! polygon does not draw (a colour, fill, size, shape or alpha mapping, or a fixed size or alpha).
//! Without the `geo` feature `coord_geo` does not exist, so every entry point here is a no-op.

use super::aes::Aes;
use super::coord::Coord;
use super::facet::Facet;
#[cfg(feature = "geo")]
use super::geom::GeomType;
use super::ggplot::Layer;
use super::theme::Theme;
#[cfg(feature = "geo")]
use crate::color::Rgba;
#[cfg(feature = "geo")]
use crate::error::Error;
use crate::error::Result;
use crate::framebuffer::Framebuffer;
use crate::output::SvgEncoder;

/// The pixel rings of each polygon layer, with the fill that layer draws them in.
#[cfg(feature = "geo")]
type FilledLayers = Vec<(Rgba, crate::geo::plot::Features)>;

/// The fitted pixel rings of every polygon layer, or `None` when the coord is not a map.
///
/// The layers are projected and fitted together, so they share one scale and one offset. Each
/// layer's fill is its effective fill (`plot_aes` merged with the layer's own aes, the same merge
/// `build_layer` uses): a fixed fill, else a colour (explicit or from a theme palette). A layer
/// with neither is filled with [`POLYGON_FILL`](crate::geo::plot::POLYGON_FILL). An aesthetic
/// the polygon does not draw is refused, see [`refuse_undrawn_polygon_aesthetics`].
#[cfg(feature = "geo")]
fn map_pixels(
    layers: &[Layer],
    plot_aes: &Aes,
    coord: &Coord,
    facet: &Facet,
    size: (u32, u32),
    margin: u32,
) -> Result<Option<FilledLayers>> {
    use crate::geo::plot::{pixel_features, Features, POLYGON_FILL};

    let Coord::Geo { projection } = coord else {
        refuse_polygons_off_map(layers, coord)?;
        return Ok(None);
    };
    if !matches!(facet, Facet::None) {
        return Err(Error::UnsupportedLayer("coord_geo with facets"));
    }
    let mut by_layer: FilledLayers = Vec::new();
    for layer in layers {
        match &layer.geom.geom_type {
            GeomType::Polygon { features } => {
                let aes = plot_aes.merge(&layer.aes);
                refuse_undrawn_polygon_aesthetics(&aes)?;
                let fill = aes.fill_value.or(aes.color_value).unwrap_or(POLYGON_FILL);
                by_layer.push((fill, features.clone()));
            }
            _ => return Err(Error::UnsupportedLayer("coord_geo draws geom_polygon layers only")),
        }
    }
    let area = plot_area(size, margin);
    if area.2 == 0.0 || area.3 == 0.0 {
        return Err(Error::Rendering(format!(
            "coord_geo: a {}x{} plot with margin {margin} has no plot area; \
             use a larger plot or a smaller margin",
            size.0, size.1
        )));
    }
    // One fit over every layer, so the scale is the same for all of them.
    let all: Features = by_layer.iter().flat_map(|(_, rings)| rings.iter().cloned()).collect();
    let mut fitted = pixel_features(projection.projection(), &all, area)
        .map_err(|e| Error::ScaleDomain(e.to_string()))?
        .into_iter();
    let filled = by_layer
        .into_iter()
        .map(|(fill, rings)| (fill, fitted.by_ref().take(rings.len()).collect()))
        .collect();
    Ok(Some(filled))
}

/// Refuses an aesthetic a polygon does not draw. A polygon is drawn as its fill only: a colour,
/// fill, size, shape or alpha mapping, and a fixed size or alpha, would be dropped without this
/// check and the map would render Ok in the default fill. Each refusal names its `Aes` field.
#[cfg(feature = "geo")]
fn refuse_undrawn_polygon_aesthetics(aes: &Aes) -> Result<()> {
    let undrawn: [(bool, &'static str); 7] = [
        (
            aes.color.is_some(),
            "geom_polygon: a colour mapping (Aes::color) is not drawn; use a fixed colour \
             (Aes::color_value)",
        ),
        (
            aes.fill.is_some(),
            "geom_polygon: a fill mapping (Aes::fill) is not drawn; use a fixed fill \
             (Aes::fill_value)",
        ),
        (
            aes.size.is_some(),
            "geom_polygon: a size mapping (Aes::size) is not drawn; polygons have no size",
        ),
        (
            aes.size_value.is_some(),
            "geom_polygon: a fixed size (Aes::size_value) is not drawn; polygons have no size",
        ),
        (
            aes.shape.is_some(),
            "geom_polygon: a shape mapping (Aes::shape) is not drawn; polygons have no shape",
        ),
        (
            aes.alpha.is_some(),
            "geom_polygon: an alpha mapping (Aes::alpha) is not drawn; maps draw no transparency",
        ),
        (
            aes.alpha_value.is_some(),
            "geom_polygon: a fixed alpha (Aes::alpha_value) is not drawn; maps draw no transparency",
        ),
    ];
    match undrawn.iter().find(|(set, _)| *set) {
        Some((_, message)) => Err(Error::UnsupportedLayer(message)),
        None => Ok(()),
    }
}

/// Refuses a `geom_polygon` layer under any coord but `coord_geo`. No other path draws it, so
/// without this check the layer would vanish with no error.
#[cfg(feature = "geo")]
pub(super) fn refuse_polygons_off_map(layers: &[Layer], coord: &Coord) -> Result<()> {
    let is_map = matches!(coord, Coord::Geo { .. });
    let has_polygon = layers.iter().any(|l| matches!(l.geom.geom_type, GeomType::Polygon { .. }));
    if has_polygon && !is_map {
        return Err(Error::UnsupportedCoord("geom_polygon needs coord_geo()"));
    }
    Ok(())
}

/// Without the `geo` feature there is no `geom_polygon`, so nothing is refused.
#[cfg(not(feature = "geo"))]
pub(super) fn refuse_polygons_off_map(_layers: &[Layer], _coord: &Coord) -> Result<()> {
    Ok(())
}

/// Refuses map plots in `layout()`, which resolves no polygon and applies no projection. Without
/// this check it returned `Ok` with an empty layer: the polygons vanished and the projection was
/// ignored, with no error. Maps are drawn by `to_svg()` and `to_framebuffer()` only.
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

/// Draws a map plot into a framebuffer of `size`, or returns `None` when `coord` is not a map.
///
/// # Errors
///
/// [`Error::UnsupportedLayer`] for a non-polygon layer or a facet, [`Error::ScaleDomain`] when
/// the projection refuses a vertex, [`Error::Rendering`] when a ring is degenerate or the margin
/// leaves no plot area.
#[cfg(feature = "geo")]
pub(super) fn draw(
    layers: &[Layer],
    plot_aes: &Aes,
    coord: &Coord,
    facet: &Facet,
    size: (u32, u32),
    theme: &Theme,
) -> Result<Option<Framebuffer>> {
    use crate::geo::fill::fill_polygon_even_odd;

    let Some(filled) = map_pixels(layers, plot_aes, coord, facet, size, theme.margin)? else {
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
    for (fill, rings) in &filled {
        for feature in rings {
            fill_polygon_even_odd(&mut fb, feature, *fill)
                .map_err(|e| Error::Rendering(e.to_string()))?;
        }
    }
    Ok(Some(fb))
}

/// Draws a map plot into a framebuffer of `size`, or returns `None` when `coord` is not a map.
#[cfg(not(feature = "geo"))]
pub(super) fn draw(
    _layers: &[Layer],
    _plot_aes: &Aes,
    _coord: &Coord,
    _facet: &Facet,
    _size: (u32, u32),
    _theme: &Theme,
) -> Result<Option<Framebuffer>> {
    Ok(None)
}

/// Adds the map's polygons to `svg` as `fill-rule="evenodd"` paths, each in its layer's fill.
/// Other coords return `svg`.
///
/// # Errors
///
/// The same as [`draw`].
#[cfg(feature = "geo")]
pub(super) fn svg_polygons(
    layers: &[Layer],
    plot_aes: &Aes,
    coord: &Coord,
    facet: &Facet,
    size: (u32, u32),
    margin: u32,
    mut svg: SvgEncoder,
) -> Result<SvgEncoder> {
    use crate::geo::fill::svg_path_d;

    let Some(filled) = map_pixels(layers, plot_aes, coord, facet, size, margin)? else {
        return Ok(svg);
    };
    for (fill, rings) in &filled {
        for feature in rings {
            let d = svg_path_d(feature).map_err(|e| Error::Rendering(e.to_string()))?;
            svg = svg.path_even_odd(&d, *fill);
        }
    }
    Ok(svg)
}

/// Adds the map's polygons to `svg`. Without the `geo` feature there are none.
#[cfg(not(feature = "geo"))]
pub(super) fn svg_polygons(
    _layers: &[Layer],
    _plot_aes: &Aes,
    _coord: &Coord,
    _facet: &Facet,
    _size: (u32, u32),
    _margin: u32,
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
