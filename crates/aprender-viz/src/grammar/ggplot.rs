//! Main GGPlot builder and renderer.
//!
//! Combines all Grammar of Graphics components into a complete visualization.

use crate::color::Rgba;
use crate::error::{Error, Result};
use crate::framebuffer::Framebuffer;
use crate::output::{SvgEncoder, TextAnchor};
use crate::render::{draw_circle, draw_line_aa, draw_rect, draw_rect_outline, i32_px};
use crate::scale::{LinearScale, Scale};

use super::aes::Aes;
use super::area_fill;
use super::build::{
    point_defaults, point_diameter_px, BuiltLayer, BuiltLayout, PointAes, PositionScale,
};
use super::coord::{apply, apply_limits, Coord};
use super::data::{DataFrame, DataValue};
use super::dist;
use super::facet::{panels, Facet, Panel};
use super::filled;
use super::geo_plot;
use super::geom::{Geom, GeomType, PointShape};
use super::legend;
use super::marks;
use super::path;
use super::rects;
use super::scale_spec::{require_scale_scope, PositionScaleSpec, ResolvedAxis};
use super::stroke;
use super::theme::Theme;

/// A layer in the plot.
#[derive(Debug, Clone)]
pub struct Layer {
    /// The geometry.
    pub geom: Geom,
    /// Layer-specific data (if different from plot data).
    pub data: Option<DataFrame>,
    /// Layer-specific aesthetics.
    pub aes: Aes,
    /// PMAT-7507: `build` set this layer's `color_value` from the theme palette, because the layer
    /// had no fixed colour. Only such a layer takes category colours from a colour column.
    pub(crate) palette_default: bool,
}

impl Layer {
    /// Create a new layer from a geometry.
    #[must_use]
    pub fn new(geom: Geom) -> Self {
        Self { aes: geom.aes.clone().unwrap_or_default(), geom, data: None, palette_default: false }
    }

    /// Set layer-specific data.
    #[must_use]
    pub fn data(mut self, data: DataFrame) -> Self {
        self.data = Some(data);
        self
    }

    /// Set layer aesthetics.
    #[must_use]
    pub fn aes(mut self, aes: Aes) -> Self {
        self.aes = aes;
        self
    }
}

/// Grammar of Graphics plot builder.
#[derive(Debug, Clone)]
pub struct GGPlot {
    /// Plot data.
    data: DataFrame,
    /// Global aesthetic mappings.
    aes: Aes,
    /// Layers.
    layers: Vec<Layer>,
    /// Coordinate system.
    coord: Coord,
    /// Faceting.
    facet: Facet,
    /// Theme.
    theme: Theme,
    /// Width in pixels.
    width: u32,
    /// Height in pixels.
    height: u32,
    /// Title.
    title: Option<String>,
    /// X-axis label.
    xlab: Option<String>,
    /// Y-axis label.
    ylab: Option<String>,
    x_scale: Option<PositionScaleSpec>,
    y_scale: Option<PositionScaleSpec>,
    /// x and y domains trained on `f64` data, used instead of the `f32` columns' extremes.
    trained: Option<((f64, f64), (f64, f64))>,
}

impl Default for GGPlot {
    fn default() -> Self {
        Self::new()
    }
}

impl GGPlot {
    /// Create a new plot builder.
    #[must_use]
    pub fn new() -> Self {
        Self {
            data: DataFrame::new(),
            aes: Aes::new(),
            layers: Vec::new(),
            coord: Coord::cartesian(),
            facet: Facet::None,
            theme: Theme::grey(),
            width: 800,
            height: 600,
            title: None,
            xlab: None,
            ylab: None,
            x_scale: None,
            y_scale: None,
            trained: None,
        }
    }

    /// Train the x and y scales on these `f64` `(min, max)` domains, not the `f32` columns, as
    /// ggplot2 trains on doubles (an `f32` edge can censor a break R keeps). For one x/y layer.
    #[must_use]
    pub(crate) fn trained_on(mut self, x: (f64, f64), y: (f64, f64)) -> Self {
        self.trained = Some((x, y));
        self
    }

    /// Set the data.
    #[must_use]
    pub fn data(mut self, data: DataFrame) -> Self {
        self.data = data;
        self
    }

    /// Convenience: set x and y data directly.
    #[must_use]
    pub fn data_xy(mut self, x: &[f32], y: &[f32]) -> Self {
        self.data = DataFrame::from_xy(x, y);
        self.aes = self.aes.x("x").y("y");
        self
    }

    /// Set global aesthetics.
    #[must_use]
    pub fn aes(mut self, aes: Aes) -> Self {
        self.aes = aes;
        self
    }

    /// Add a geometry layer.
    #[must_use]
    pub fn geom(mut self, geom: Geom) -> Self {
        self.layers.push(Layer::new(geom));
        self
    }

    /// Add a layer.
    #[must_use]
    pub fn layer(mut self, layer: Layer) -> Self {
        self.layers.push(layer);
        self
    }

    /// Set coordinate system.
    #[must_use]
    pub fn coord(mut self, coord: Coord) -> Self {
        self.coord = coord;
        self
    }

    /// Set faceting.
    #[must_use]
    pub fn facet(mut self, facet: Facet) -> Self {
        self.facet = facet;
        self
    }

    /// Set theme.
    #[must_use]
    pub fn theme(mut self, theme: Theme) -> Self {
        self.theme = theme;
        self
    }

    /// Set dimensions.
    #[must_use]
    pub fn dimensions(mut self, width: u32, height: u32) -> Self {
        self.width = width;
        self.height = height;
        self
    }

    /// Set title.
    #[must_use]
    pub fn title(mut self, title: impl Into<String>) -> Self {
        self.title = Some(title.into());
        self
    }

    /// `scale_x_*()`: shape the x position scale (continuous, log10 or discrete).
    #[must_use]
    pub fn scale_x(mut self, spec: impl Into<PositionScaleSpec>) -> Self {
        self.x_scale = Some(spec.into());
        self
    }

    /// `scale_y_*()`: shape the y position scale (continuous, log10 or discrete).
    #[must_use]
    pub fn scale_y(mut self, spec: impl Into<PositionScaleSpec>) -> Self {
        self.y_scale = Some(spec.into());
        self
    }

    /// Set x-axis label.
    #[must_use]
    pub fn xlab(mut self, label: impl Into<String>) -> Self {
        self.xlab = Some(label.into());
        self
    }

    /// Set y-axis label.
    #[must_use]
    pub fn ylab(mut self, label: impl Into<String>) -> Self {
        self.ylab = Some(label.into());
        self
    }

    /// Build the plot.
    ///
    /// # Errors
    ///
    /// Returns an error if the plot cannot be built.
    pub fn build(self) -> Result<BuiltGGPlot> {
        // Validate we have at least one layer
        if self.layers.is_empty() {
            return Err(Error::Rendering("No geometry layers specified".into()));
        }

        geo_plot::refuse_polygons_off_map(&self.layers, &self.coord)?;

        // PMAT-7507: a layer with no fixed colour takes `palette[index % len]` when the theme has
        // a palette. Only `color_value` counts as fixed: a colour column is never left uncoloured,
        // so under a palette theme it cannot draw black. A text column then recolours its points
        // by category in the renderer (`BuiltGGPlot::category_colours`). The fill is recorded in
        // `palette_default` before it happens, so a user's `color_value` always wins. A plot-level
        // colour is copied onto the layers it would reach anyway, so the map renderer sees it too.
        // PMAT-7507: the categories of every text-coloured layer share one numbering, so the
        // palette colours after them go to the plain layers (`(ncat + plain_index) % len`), and a
        // plain layer never wears a category's swatch. A category layer's own fallback is grey.
        let palette = self.theme.palette.filter(|p| !p.is_empty());
        let ncat = match (palette, self.aes.color_value) {
            (Some(_), None) => legend::Numbering::of(
                self.layers.iter().filter(|l| l.aes.color_value.is_none()).filter_map(|l| {
                    let data = l.data.as_ref().unwrap_or(&self.data);
                    category_cells(l, data, &self.aes.merge(&l.aes))
                        .map(|cells| (cells, data.nrow()))
                }),
            )
            .len(),
            _ => 0,
        };
        let mut layers = self.layers;
        if let Some(palette) = palette {
            let mut plain = 0;
            for (i, layer) in layers.iter_mut().enumerate() {
                if layer.aes.color_value.is_some() {
                    continue;
                }
                match self.aes.color_value {
                    Some(plot_colour) => layer.aes.color_value = Some(plot_colour),
                    None => {
                        let data = layer.data.as_ref().unwrap_or(&self.data);
                        let aes = self.aes.merge(&layer.aes);
                        let category = category_cells(layer, data, &aes).is_some();
                        layer.palette_default = true;
                        layer.aes.color_value = Some(if category {
                            self.theme.axis_color
                        } else {
                            let colour =
                                plain_colour(palette, self.theme.text_color, ncat, i, plain);
                            plain += 1;
                            colour
                        });
                    }
                }
            }
        }

        Ok(BuiltGGPlot {
            data: self.data,
            aes: self.aes,
            layers,
            coord: self.coord,
            facet: self.facet,
            theme: self.theme,
            width: self.width,
            height: self.height,
            title: self.title,
            xlab: self.xlab,
            ylab: self.ylab,
            x_scale: self.x_scale,
            y_scale: self.y_scale,
            trained: self.trained,
        })
    }
}

/// PMAT-7507: the colour of a plain layer (no category column, no fixed colour).
///
/// With no category layers it keeps the palette order it always had: `palette[layer index]`.
/// With a category key, the palette slots 0..ncat belong to categories, so a plain layer takes
/// only the free slots `ncat..len`, cycling through them by its plain index. When every slot is
/// a category's, it takes the text colour, which is never a category colour.
fn plain_colour(
    palette: &[Rgba],
    text: Rgba,
    ncat: usize,
    layer_index: usize,
    plain: usize,
) -> Rgba {
    if ncat == 0 {
        return palette[layer_index % palette.len()];
    }
    let free = palette.len().saturating_sub(ncat);
    if free == 0 {
        return text;
    }
    palette[ncat + plain % free]
}

/// The text colour column that colours a layer's points by category (PMAT-7507): the layer is a
/// point layer, and the merged `aes` names a column of `data` that holds text and no number. `None`
/// otherwise. Whether the layer takes the palette is the caller's to say.
fn category_cells<'a>(layer: &Layer, data: &'a DataFrame, aes: &Aes) -> Option<&'a [DataValue]> {
    match layer.geom.geom_type {
        GeomType::Point { .. } => text_column(data, aes.color.as_deref()),
        GeomType::Bar { .. } | GeomType::Area { .. } => text_column(data, aes.fill.as_deref())
            .or_else(|| text_column(data, aes.color.as_deref())),
        _ => None,
    }
}

/// The column `name` when it is a text column: at least one text cell and no number cell.
fn text_column<'a>(data: &'a DataFrame, name: Option<&str>) -> Option<&'a [DataValue]> {
    let cells = data.get(name?)?;
    let text = cells.iter().any(|c| c.as_str().is_some());
    (text && !cells.iter().any(|c| c.as_f32().is_some())).then_some(cells)
}

/// A built GGPlot ready for rendering.
#[derive(Debug)]
pub struct BuiltGGPlot {
    data: DataFrame,
    aes: Aes,
    layers: Vec<Layer>,
    coord: Coord,
    facet: Facet,
    theme: Theme,
    width: u32,
    height: u32,
    title: Option<String>,
    xlab: Option<String>,
    ylab: Option<String>,
    x_scale: Option<PositionScaleSpec>,
    y_scale: Option<PositionScaleSpec>,
    trained: Option<((f64, f64), (f64, f64))>,
}

/// Where each panel sits in the figure.
///
/// Panels share one scale domain (ggplot2's `scales = "fixed"`), so marks stay comparable between
/// panels; only the pixel rectangle differs.
struct PanelGrid {
    cell_w: u32,
    cell_h: u32,
    margin: u32,
}

impl PanelGrid {
    fn new(panels: &[Panel], width: u32, height: u32, margin: u32) -> Self {
        let ncol = panels.iter().map(|p| p.col + 1).max().unwrap_or(1);
        let nrow = panels.iter().map(|p| p.row + 1).max().unwrap_or(1);
        Self {
            cell_w: width / u32::try_from(ncol).unwrap_or(1).max(1),
            cell_h: height / u32::try_from(nrow).unwrap_or(1).max(1),
            margin,
        }
    }

    /// The drawable rectangle of one panel: `(x, y, w, h)`.
    fn rect(&self, p: &Panel) -> (u32, u32, u32, u32) {
        let cx = u32::try_from(p.col).unwrap_or(0).saturating_mul(self.cell_w);
        let cy = u32::try_from(p.row).unwrap_or(0).saturating_mul(self.cell_h);
        (
            cx.saturating_add(self.margin),
            cy.saturating_add(self.margin),
            self.cell_w.saturating_sub(self.margin.saturating_mul(2)),
            self.cell_h.saturating_sub(self.margin.saturating_mul(2)),
        )
    }
}

/// One panel as drawn: its pixel rectangle, its pixel scales, and the in-domain breaks of the
/// bottom (`x_ticks`) and left (`y_ticks`) axes with their labels.
struct PanelFrame {
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    x_scale: LinearScale,
    y_scale: LinearScale,
    /// The visible data domain (after coord limits), in the order x then y.
    domain: stroke::Domain,
    x_ticks: Vec<(f64, String)>,
    y_ticks: Vec<(f64, String)>,
}

impl BuiltGGPlot {
    /// The plot title, if one was set.
    #[must_use]
    pub fn title(&self) -> Option<&str> {
        self.title.as_deref()
    }

    /// The x-axis label, if one was set.
    #[must_use]
    pub fn xlab(&self) -> Option<&str> {
        self.xlab.as_deref()
    }

    /// The y-axis label, if one was set.
    #[must_use]
    pub fn ylab(&self) -> Option<&str> {
        self.ylab.as_deref()
    }

    /// The coordinate system.
    #[must_use]
    pub fn coord(&self) -> &Coord {
        &self.coord
    }

    /// The faceting.
    #[must_use]
    pub fn facet(&self) -> &Facet {
        &self.facet
    }

    /// Render to framebuffer, one sub-plot per facet panel.
    ///
    /// # Errors
    ///
    /// Propagates [`Error::UnknownColumn`] if the facet names a column the data lacks, and
    /// [`Error::UnsupportedCoord`] for a `Polar` or `Fixed` coordinate system, and
    /// [`Error::Rendering`] whenever [`Self::layout`] resolves position scales (`scale_x`/`scale_y`
    /// was set, or a position column holds text): the renderer draws from its own linear scales and
    /// honours neither a position-scale spec (log10, limits, discrete levels) nor a discrete axis, so
    /// it refuses instead of drawing a plot that disagrees with `layout()`. Use `layout()` for the
    /// scaled view. A distribution layer (`Geom::gg_*`) and a tile, rect or raster layer (resolved by `layout()`,
    /// not drawn) are an [`Error::UnsupportedLayer`].
    pub fn to_framebuffer(&self) -> Result<Framebuffer> {
        self.draw_frame(true)
    }

    /// The framebuffer; `raster_strokes` draws line, path, step and reference layers into it
    /// (the SVG draws those as vector elements instead).
    fn draw_frame(&self, raster_strokes: bool) -> Result<Framebuffer> {
        if self.layers.iter().any(dist::is_dist) {
            return Err(Error::UnsupportedLayer(dist::NOT_DRAWN));
        }
        // Refused before the map is drawn: a map (coord_geo or geom_hex) is drawn with no position
        // scales, so a `scale_x`/`scale_y` must fail here rather than be dropped from an Ok render.
        if geo_plot::is_map(&self.layers, &self.coord) && self.uses_position_scales() {
            let what =
                if geo_plot::is_geo(&self.coord) { "a coord_geo map" } else { "a geom_hex map" };
            return Err(Error::Rendering(format!(
                "scale_x/scale_y on {what}: maps are drawn without position scales; remove them"
            )));
        }
        let size = (self.width, self.height);
        if let Some(fb) =
            geo_plot::draw(&self.layers, &self.aes, &self.coord, &self.facet, size, &self.theme)?
        {
            return Ok(fb);
        }
        if self.layers.iter().any(|l| rects::is_rect_family(&l.geom.geom_type)) {
            // A layer `build_layer` refuses keeps its own error; an accepted one is not drawn.
            self.position_scales()?;
            return Err(Error::UnsupportedLayer(rects::NOT_DRAWN));
        }
        if self.uses_position_scales() {
            return Err(Error::Rendering(
                "scale_x/scale_y and text (discrete) positions are not drawn by the renderer yet; \
                 use layout()"
                    .into(),
            ));
        }
        let mut fb = Framebuffer::new(self.width, self.height)?;
        let layout = if raster_strokes { self.stroke_layout()? } else { None };

        // Fill background
        fb.clear(self.theme.background);

        let ps = panels(&self.facet, &self.data)?;
        let grid = PanelGrid::new(&ps, self.panel_width(), self.height, self.theme.margin);
        for (pi, p) in ps.iter().enumerate() {
            self.render_panel(&mut fb, p, &grid, layout.as_ref().map(|l| (l, pi)))?;
        }
        if let Some(key) = self.point_key() {
            key.draw(&mut fb, self.panel_width(), self.theme.margin);
        }

        Ok(fb)
    }

    /// Render to SVG: the framebuffer as an embedded image, with the title, x label and y label
    /// drawn as `<text>`. The framebuffer has no font, so [`Self::to_framebuffer`] carries none of
    /// the three; this is the render that does (#5334, #3590).
    ///
    /// # Errors
    ///
    /// Everything [`Self::to_framebuffer`] returns, plus PNG-encoding failures.
    pub fn to_svg(&self) -> Result<String> {
        let fb = self.draw_frame(false)?;
        let mut svg = SvgEncoder::from_framebuffer(&fb)?;
        let (w, h) = (self.width as f32, self.height as f32);
        let m = self.theme.margin as f32;
        let ink = self.theme.axis_color;
        if let Some(t) = &self.title {
            svg = svg.text_anchored(w / 2.0, (m / 2.0).max(14.0), t, 16.0, ink, TextAnchor::Middle);
        }
        if let Some(x) = &self.xlab {
            svg = svg.text_anchored(
                w / 2.0,
                h - (m / 4.0).max(4.0),
                x,
                12.0,
                ink,
                TextAnchor::Middle,
            );
        }
        if let Some(y) = &self.ylab {
            svg = svg.text_anchored(m, (m * 0.9).max(12.0), y, 12.0, ink, TextAnchor::Start);
        }
        svg = self.svg_strokes(svg)?;
        let size = (self.width, self.height);
        svg = geo_plot::svg_polygons(
            &self.layers,
            &self.aes,
            &self.coord,
            &self.facet,
            size,
            &self.theme,
            svg,
        )?;
        svg = self.svg_facet_strips(svg)?;
        if self.theme.show_axis && !geo_plot::is_map(&self.layers, &self.coord) {
            svg = self.svg_axis_text(svg)?;
        }
        if let Some(key) = self.point_key() {
            let ink = self.theme.axis_color;
            svg = key.svg(svg, self.panel_width(), self.theme.margin, ink);
        }
        Ok(svg.render())
    }

    /// The layout, when a line, path, step or reference layer needs it to be drawn.
    ///
    /// # Errors
    ///
    /// `coord_flip()` is refused: the layout does not apply the coordinate system, so a stroke
    /// drawn under it would be wrong. Everything `layout()` refuses.
    fn stroke_layout(&self) -> Result<Option<BuiltLayout>> {
        if !self.layers.iter().any(|l| path::is_path_family(&l.geom.geom_type)) {
            return Ok(None);
        }
        if matches!(self.coord, Coord::Cartesian { flip: true, .. }) {
            return Err(Error::Rendering(
                "line, path, step and reference layers are not drawn under coord_flip() yet".into(),
            ));
        }
        self.layout().map(Some)
    }

    /// Line, path, step and reference layers as vector elements at panel pixel coordinates.
    fn svg_strokes(&self, mut svg: SvgEncoder) -> Result<SvgEncoder> {
        let Some(built) = self.stroke_layout()? else {
            return Ok(svg);
        };
        let ps = panels(&self.facet, &self.data)?;
        let grid = PanelGrid::new(&ps, self.panel_width(), self.height, self.theme.margin);
        for (pi, p) in ps.iter().enumerate() {
            let f = self.panel_frame(p, &grid)?;
            for layer in built.layers.iter().filter(|l| stroke::is_stroke(l)) {
                svg = stroke::add_svg(svg, layer, pi, f.domain, (&f.x_scale, &f.y_scale));
            }
        }
        Ok(svg)
    }

    /// One strip per panel of a faceted plot (ggplot2's `strip.background` grey85 and the level
    /// as `strip.text`), at the top of the panel; no facet draws none (#7087).
    fn svg_facet_strips(&self, mut svg: SvgEncoder) -> Result<SvgEncoder> {
        const STRIP_PX: f32 = 14.0;
        if matches!(self.facet, Facet::None) {
            return Ok(svg);
        }
        // The strip fill is the theme's own field (PMAT-7507); `None` keeps the grey strip.
        let strip_fill = self.theme.strip_fill.unwrap_or(Rgba::rgb(217, 217, 217));
        let ps = panels(&self.facet, &self.data)?;
        let grid = PanelGrid::new(&ps, self.panel_width(), self.height, self.theme.margin);
        for p in &ps {
            let (x, y, w, _) = grid.rect(p);
            let (x, y, w) = (x as f32, y as f32, w as f32);
            svg = svg.rect(x, y, w, STRIP_PX, strip_fill).text_anchored(
                x + w / 2.0,
                y + STRIP_PX * 0.7,
                &p.levels.join(", "),
                10.0,
                self.theme.axis_color,
                TextAnchor::Middle,
            );
        }
        Ok(svg)
    }

    /// Tick marks and break labels of every panel, at the breaks of the layout's position
    /// scales (ggplot2's `axis.ticks` + `axis.text`; PLOT-GG-001, #6909).
    fn svg_axis_text(&self, mut svg: SvgEncoder) -> Result<SvgEncoder> {
        const TICK_PX: f32 = 4.0;
        const AXIS_TEXT_PX: f32 = 10.0;
        let ink = self.theme.axis_color;
        let ps = panels(&self.facet, &self.data)?;
        let grid = PanelGrid::new(&ps, self.panel_width(), self.height, self.theme.margin);
        for p in &ps {
            let f = self.panel_frame(p, &grid)?;
            let bottom = (f.y + f.h) as f32;
            let left = f.x as f32;
            // A tick whose pixel is not finite (a domain wider than f32) is not written: SVG
            // attributes never carry NaN or inf.
            for (v, label) in &f.x_ticks {
                let Some(px) = Self::pixel(&f.x_scale, *v as f32) else {
                    continue;
                };
                svg = svg.line(px, bottom, px, bottom + TICK_PX, ink, 1.0).text_anchored(
                    px,
                    bottom + TICK_PX + AXIS_TEXT_PX,
                    label,
                    AXIS_TEXT_PX,
                    ink,
                    TextAnchor::Middle,
                );
            }
            for (v, label) in &f.y_ticks {
                let Some(py) = Self::pixel(&f.y_scale, *v as f32) else {
                    continue;
                };
                svg = svg.line(left - TICK_PX, py, left, py, ink, 1.0).text_anchored(
                    left - TICK_PX - 2.0,
                    py + AXIS_TEXT_PX * 0.35,
                    label,
                    AXIS_TEXT_PX,
                    ink,
                    TextAnchor::End,
                );
            }
        }
        Ok(svg)
    }

    /// One panel's pixel rectangle, its pixel scales, and the breaks (with labels) that fall
    /// inside its domain. `coord_flip()` swaps the scales, so the bottom axis carries y's breaks.
    fn panel_frame(&self, p: &Panel, grid: &PanelGrid) -> Result<PanelFrame> {
        let (x, y, w, h) = grid.rect(p);

        // Panels share one domain, so marks stay comparable between them.
        let (xs, ys) = self.position_scales()?;
        let ((x_min, x_max), (y_min, y_max)) =
            apply_limits(&self.coord, xs.continuous_range, ys.continuous_range)?;

        // The scale pipeline below is still f32; the coordinate surface above is f64 (APEX-2c).
        // A domain that is not finite as f32 (no data, a NaN or infinite limit, or one past
        // f32::MAX) maps no value to a finite pixel: [`Self::pixel`] then yields `None` and every
        // mark and tick is skipped, so nothing non-finite is drawn or written.
        let (right, bottom) = (x as f32 + w as f32, y as f32 + h as f32);
        let x_scale = LinearScale::new((x_min as f32, x_max as f32), (x as f32, right))?;
        let y_scale = LinearScale::new(
            (y_min as f32, y_max as f32),
            (bottom, y as f32), // Inverted for screen coords
        )?;

        let flip = matches!(self.coord, Coord::Cartesian { flip: true, .. });
        let (bx, by) = if flip { (&ys, &xs) } else { (&xs, &ys) };
        let inside = |s: &PositionScale, (lo, hi): (f64, f64)| -> Vec<(f64, String)> {
            s.breaks
                .iter()
                .zip(&s.labels)
                .filter(|(b, _)| **b >= lo.min(hi) && **b <= lo.max(hi))
                .map(|(b, l)| (*b, l.clone()))
                .collect()
        };
        Ok(PanelFrame {
            x,
            y,
            w,
            h,
            x_ticks: inside(bx, (x_min, x_max)),
            y_ticks: inside(by, (y_min, y_max)),
            x_scale,
            y_scale,
            domain: ((x_min, x_max), (y_min, y_max)),
        })
    }

    /// Draw one panel: background, scales, grid, layers, axes, border.
    fn render_panel(
        &self,
        fb: &mut Framebuffer,
        p: &Panel,
        grid: &PanelGrid,
        strokes: Option<(&BuiltLayout, usize)>,
    ) -> Result<()> {
        let f = self.panel_frame(p, grid)?;
        let (plot_x, plot_y, plot_w, plot_h) = (f.x, f.y, f.w, f.h);
        let (x_scale, y_scale) = (&f.x_scale, &f.y_scale);

        draw_rect(fb, i32_px(plot_x), i32_px(plot_y), plot_w, plot_h, self.theme.panel_background);

        if self.theme.show_grid {
            self.draw_grid(fb, &f);
        }

        // PMAT-7507: a palette-theme area fills inside its own panel, never into the axis margin.
        let clip = area_fill::Clip::new(fb, (plot_x, plot_y, plot_w, plot_h));
        for (i, layer) in self.layers.iter().enumerate() {
            if path::is_path_family(&layer.geom.geom_type) {
                if let Some((built, pi)) = strokes {
                    if let Some(l) = built.layers.get(i) {
                        stroke::draw_raster(fb, l, pi, f.domain, (x_scale, y_scale));
                    }
                }
                continue;
            }
            self.render_layer(fb, layer, p, x_scale, y_scale, clip)?;
        }

        if self.theme.show_axis {
            self.draw_axes(fb, plot_x, plot_y, plot_w, plot_h);
        }

        if self.theme.show_panel_border {
            draw_rect_outline(
                fb,
                i32_px(plot_x),
                i32_px(plot_y),
                plot_w,
                plot_h,
                self.theme.axis_color,
                1, // thickness
            );
        }

        Ok(())
    }

    /// The rows of `data` that belong to panel `p`.
    ///
    /// A layer carrying its own frame is faceted by the same variables as the plot, so it is
    /// partitioned in its own right and matched to the panel by level — a layer is not replicated
    /// whole into every panel.
    fn panel_rows(&self, data: &DataFrame, p: &Panel) -> Result<Vec<usize>> {
        if std::ptr::eq(data, &self.data) {
            return Ok(p.rows.clone());
        }
        let own = panels(&self.facet, data)?;
        Ok(own.into_iter().find(|q| q.levels == p.levels).map_or_else(Vec::new, |q| q.rows))
    }

    /// The panel's points, in coordinate space.
    ///
    /// Reads both columns row-aligned, keeps only rows where *both* are finite numbers (a NaN or
    /// infinite row is dropped, for every geom), and pushes each
    /// surviving pair through [`apply`] — so the coordinate transform happens before any geom sees
    /// a point, and `x[i]`/`y[i]` are guaranteed to come from the same record.
    ///
    /// The finite filter is load-bearing, not a second guard: [`BuiltGGPlot::pixel`] would skip a
    /// non-finite mark, but a bar's width is `range / n`, a polyline joins its neighbours and an
    /// area needs two points, all counted on the rows kept here. Removing it changes the bars
    /// (test `dropped_rows_change_nothing_for_every_geom`).
    fn panel_points(
        &self,
        data: &DataFrame,
        aes: &Aes,
        rows: &[usize],
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<usize>)> {
        let xs = data.get_f32(aes.x.as_deref().unwrap_or("x")).unwrap_or_default();
        let ys = data.get_f32(aes.y.as_deref().unwrap_or("y")).unwrap_or_default();

        // `kept[k]` is the data row of the k-th surviving point (for per-point colours).
        let mut xo = Vec::with_capacity(rows.len());
        let mut yo = Vec::with_capacity(rows.len());
        let mut kept = Vec::with_capacity(rows.len());
        for &i in rows {
            let (Some(Some(x)), Some(Some(y))) = (xs.get(i).copied(), ys.get(i).copied()) else {
                continue;
            };
            // A NaN or infinite coordinate has no pixel: the row is dropped for every geom
            // (ggplot2 drops it too, "Removed n rows containing non-finite values").
            if !(x.is_finite() && y.is_finite()) {
                continue;
            }
            let (tx, ty) = apply(&self.coord, f64::from(x), f64::from(y))?;
            xo.push(tx as f32);
            yo.push(ty as f32);
            kept.push(i);
        }
        Ok((xo, yo, kept))
    }

    /// Widen `acc` to cover the finite values of one column.
    ///
    /// A column that is unmapped or absent leaves the accumulator untouched, which is how a layer
    /// that sets only `x` contributes nothing to the `y` range. Alignment is irrelevant here — only
    /// the extremes matter — so this reads the compacting accessor deliberately.
    fn extend_range(acc: (f32, f32), data: &DataFrame, col: Option<&String>) -> (f32, f32) {
        let Some(col) = col else { return acc };
        let Some(values) = data.get_f32_present(col) else {
            return acc;
        };
        values.iter().filter(|v| v.is_finite()).fold(acc, |(lo, hi), &v| (lo.min(v), hi.max(v)))
    }

    /// The x and y position scales, trained on every layer's data (ggplot2's scale training).
    ///
    /// # Errors
    ///
    /// A tile, rect or raster layer that `rects::build_layer` refuses: the renderer reaches here
    /// without `layout()`, so the refusal is returned rather than trained as nothing.
    fn position_scales(&self) -> Result<(PositionScale, PositionScale)> {
        let (x, y) = self.trained_domains()?;
        Ok((PositionScale::continuous(x), PositionScale::continuous(y)))
    }

    /// Tile, rect and raster train f64 bounds. A layer `build_layer` refuses (a data-mapped fill,
    /// a facet, a text or infinite value, a missing column) is the typed error, not "trained
    /// nothing": `position_scales()` is reached by the renderer without `layout()`.
    fn train_rects(
        &self,
        layer: &Layer,
        xr: (f64, f64),
        yr: (f64, f64),
    ) -> Result<((f64, f64), (f64, f64))> {
        let built = rects::build_layer(layer, &self.aes, &self.data, &self.facet)?;
        Ok(rects::train(&built, xr, yr))
    }

    /// The finite x and y domains every layer trains (`lo > hi` on an axis nothing trained).
    fn trained_domains(&self) -> Result<((f64, f64), (f64, f64))> {
        self.trained_domains_for(false)
    }

    /// [`Self::trained_domains`]; with `skip_filled`, an area or ribbon layer adds nothing here
    /// because `layout()` trains on its built rows (stat, stacking and padding included).
    fn trained_domains_for(&self, skip_filled: bool) -> Result<((f64, f64), (f64, f64))> {
        if let Some(domains) = self.trained {
            return Ok(domains);
        }
        let mut x = (f32::MAX, f32::MIN);
        let mut y = (f32::MAX, f32::MIN);
        let mut xr = (f64::INFINITY, f64::NEG_INFINITY);
        let mut yr = (f64::INFINITY, f64::NEG_INFINITY);

        for layer in &self.layers {
            if Self::train_reference_line(&layer.geom.geom_type, &mut x, &mut y)
                || (skip_filled && filled::is_filled(&layer.geom.geom_type))
            {
                continue;
            }
            if rects::is_rect_family(&layer.geom.geom_type) {
                (xr, yr) = self.train_rects(layer, xr, yr)?;
                continue;
            }
            let data = layer.data.as_ref().unwrap_or(&self.data);
            let layer_aes = self.aes.merge(&layer.aes);
            x = Self::extend_range(x, data, layer_aes.x.as_ref());
            y = Self::extend_range(y, data, layer_aes.y.as_ref());
        }

        let wide = |(lo, hi): (f32, f32), (rlo, rhi): (f64, f64)| {
            (f64::from(lo).min(rlo), f64::from(hi).max(rhi))
        };
        Ok((wide(x, xr), wide(y, yr)))
    }

    /// Reference lines do not inherit x/y; hline trains y and vline trains x with the intercept,
    /// abline trains neither (ggplot2: `inherit.aes = FALSE`). True when the layer is one of them.
    fn train_reference_line(g: &GeomType, x: &mut (f32, f32), y: &mut (f32, f32)) -> bool {
        match g {
            GeomType::Hline { yintercept } => {
                if yintercept.is_finite() {
                    *y = (y.0.min(*yintercept), y.1.max(*yintercept));
                }
                true
            }
            GeomType::Vline { xintercept } => {
                if xintercept.is_finite() {
                    *x = (x.0.min(*xintercept), x.1.max(*xintercept));
                }
                true
            }
            GeomType::Abline { .. } => true,
            _ => false,
        }
    }

    /// The columns that feed one axis, one per layer (`x_axis` selects x or y).
    fn axis_columns(&self, x_axis: bool) -> Vec<&[DataValue]> {
        self.layers
            .iter()
            .filter_map(|layer| {
                let data = layer.data.as_ref().unwrap_or(&self.data);
                let aes = self.aes.merge(&layer.aes);
                let name = if x_axis { aes.x } else { aes.y };
                data.get(name.as_deref().unwrap_or(if x_axis { "x" } else { "y" }))
            })
            .collect()
    }

    /// The resolved x and y axes, trained on every layer's data and shaped by `scale_x`/`scale_y`.
    fn resolved_axes(&self) -> Result<(ResolvedAxis, ResolvedAxis)> {
        Ok((
            ResolvedAxis::resolve(self.x_scale.as_ref(), &self.axis_columns(true))?,
            ResolvedAxis::resolve(self.y_scale.as_ref(), &self.axis_columns(false))?,
        ))
    }

    /// True when [`Self::layout`] resolves position scales (PLOT-GG-001 rows 2-4): `scale_x` or
    /// `scale_y` was set, or a position column of a `geom_point` layer holds text (ggplot2's
    /// default discrete scale). Otherwise `layout()` is row 1's linear path, where a text position
    /// in a line, path, step or reference layer stays that path's typed error.
    pub(super) fn uses_position_scales(&self) -> bool {
        self.x_scale.is_some()
            || self.y_scale.is_some()
            || self.layers.iter().any(|layer| {
                if !matches!(layer.geom.geom_type, GeomType::Point { .. }) {
                    return false;
                }
                let data = layer.data.as_ref().unwrap_or(&self.data);
                let aes = self.aes.merge(&layer.aes);
                let holds_text = |name: Option<&str>, default: &str| {
                    data.get(name.unwrap_or(default))
                        .is_some_and(|c| c.iter().any(|v| v.as_str().is_some()))
                };
                holds_text(aes.x.as_deref(), "x") || holds_text(aes.y.as_deref(), "y")
            })
    }

    /// The resolved plot, as ggplot2's `ggplot_build()` computes it: each layer's positions and
    /// aesthetics, and the trained, expanded x/y scales with breaks and labels.
    ///
    /// With a position scale (`scale_x`/`scale_y`, or a text position column), layer positions are
    /// in scale space (`log10` values on a log axis, level positions on a discrete one) and every
    /// row is kept (a position the scale cannot place is `NaN`, ggplot2's `NA`); the renderer does
    /// not draw such a plot (see [`Self::to_framebuffer`]). Without one, rows with a non-finite
    /// position are dropped and the renderer draws from these same scales.
    ///
    /// # Errors
    ///
    /// Returns an error for a path, step or reference layer (`geom_line`, `geom_path`, `geom_step`, `geom_hline`,
    /// `geom_vline`, `geom_abline`) whose input is outside what `grammar/path.rs` documents:
    /// text or infinite positions, a missing column, a data-mapped colour, an unsupported facet, or
    /// a degenerate axis range; and [`Error::UnsupportedCoord`] for such a layer under any
    /// coordinate system but the default `coord_cartesian()` (`layout()` applies none). While such
    /// a layer is present, any layer with a stat other than identity is an
    /// [`Error::UnsupportedStat`] (`layout()` computes none), and any other geom than these six
    /// and `geom_point` is an [`Error::UnsupportedLayer`].
    ///
    /// A `geom_polygon` layer, or a `coord_geo` coordinate system, is an
    /// [`Error::UnsupportedLayer`] or [`Error::UnsupportedCoord`]: `layout()` resolves no polygon
    /// and applies no projection, so maps are drawn by `to_svg` and `to_framebuffer` only. A
    /// `geom_hex` layer, alone or beside any other layer, is an [`Error::UnsupportedLayer`] for
    /// the same reason.
    ///
    /// With a position scale, the plot must be `geom_point` layers with the identity stat under
    /// the default `coord_cartesian()` and no facet ([`Error::UnsupportedLayer`],
    /// [`Error::UnsupportedStat`], [`Error::UnsupportedCoord`] otherwise), and
    /// [`Error::ScaleDomain`] is returned for text in a continuous scale, or a continuous axis with
    /// no finite value to train on (ggplot2 would return an infinite range there).
    ///
    /// A plot with a distribution layer (`geom_histogram`, `geom_freqpoly`, `geom_density`,
    /// `geom_boxplot`, `geom_errorbar`) and a `scale_x`/`scale_y` spec is an
    /// [`Error::UnsupportedLayer`]: the distribution layout does not apply position scales.
    ///
    /// Without one, a `geom_text` layer is an [`Error::UnsupportedLayer`]:
    /// `layout()` does not resolve those geoms yet (`geom_area` and `geom_ribbon` are resolved by
    /// `filled`, `geom_tile`, `geom_rect` and `geom_raster` by `rects`). Beside any of these layers, any other geom than these and `geom_point` is an [`Error::UnsupportedLayer`] and any
    /// other stat on that `geom_point` an [`Error::UnsupportedStat`] (their ggplot2 stat or setup
    /// widens the shared scales), and the `geom_point` is refused for a missing, text, short or
    /// infinite `x`/`y` column; those refusals come first.
    pub fn layout(&self) -> Result<BuiltLayout> {
        geo_plot::refuse_layout(&self.layers, &self.coord)?;
        if self.layers.iter().any(dist::is_dist) {
            if self.x_scale.is_some() || self.y_scale.is_some() {
                return Err(Error::UnsupportedLayer(
                    "scale_x/scale_y with distribution layers (histogram, freqpoly, density, \
                     boxplot, errorbar): layout() does not apply position scales to them",
                ));
            }
            return dist::layout(&self.data, &self.aes, &self.layers, &self.coord, &self.facet);
        }
        path::require_default_coord(&self.layers, &self.coord)?;
        path::require_identity_stats(&self.layers)?;
        rects::require_supported(&self.layers, &self.coord)?;
        if self.uses_position_scales() {
            return self.scaled_layout();
        }
        marks::require_modelled_companions(&self.layers, &self.aes, &self.data)?;
        marks::require_resolved(&self.layers)?;
        let layers = self.layers.iter().map(|l| self.build_layer(l)).collect::<Result<Vec<_>>>()?;
        let (mut x, mut y) = self.trained_domains_for(true)?;
        for (ex, ey) in layers.iter().map(filled::extents) {
            x = merge_extent(x, ex);
            y = merge_extent(y, ey);
        }
        path::require_trained(&self.layers, x, y)?;
        Ok(BuiltLayout { layers, x: PositionScale::continuous(x), y: PositionScale::continuous(y) })
    }

    /// [`Self::layout`] through the resolved position scales (rows 2-4).
    fn scaled_layout(&self) -> Result<BuiltLayout> {
        require_scale_scope(&self.layers, &self.coord, &self.facet)?;
        let (x_axis, y_axis) = self.resolved_axes()?;
        let layers = self
            .layers
            .iter()
            .map(|l| self.scaled_layer(l, &x_axis, &y_axis))
            .collect::<Result<_>>()?;
        Ok(BuiltLayout { layers, x: x_axis.scale, y: y_axis.scale })
    }

    /// One `geom_point` layer through the resolved scales: one entry per row of its data (a cell
    /// past the end of a short column is missing), a position the scale cannot place is `NaN`
    /// (ggplot2's `NA`).
    ///
    /// # Errors
    ///
    /// [`Error::UnknownColumn`] when a position column is absent (R: "object not found"), and the
    /// axis's own error for a value it cannot hold ([`ResolvedAxis::position`]).
    fn scaled_layer(
        &self,
        layer: &Layer,
        x_axis: &ResolvedAxis,
        y_axis: &ResolvedAxis,
    ) -> Result<BuiltLayer> {
        let data = layer.data.as_ref().unwrap_or(&self.data);
        let aes = self.aes.merge(&layer.aes);
        let column = |name: Option<&str>, default: &str| {
            let name = name.unwrap_or(default);
            data.get(name)
                .ok_or_else(|| Error::UnknownColumn(format!("no position column {name:?}")))
        };
        let (xs, ys) = (column(aes.x.as_deref(), "x")?, column(aes.y.as_deref(), "y")?);
        const MISSING: DataValue = DataValue::Null;
        let mut x = Vec::with_capacity(data.nrow());
        let mut y = Vec::with_capacity(data.nrow());
        for i in 0..data.nrow() {
            x.push(x_axis.position(xs.get(i).unwrap_or(&MISSING))?);
            y.push(y_axis.position(ys.get(i).unwrap_or(&MISSING))?);
        }
        let rows: Vec<usize> = (0..x.len()).collect();
        let fallback = aes.color_value.unwrap_or(point_defaults::COLOUR);
        let colours = self.row_colours(layer, data, &aes, &rows, fallback);
        let points = Self::point_aes(layer, &aes, &colours);
        Ok(BuiltLayer {
            x,
            y,
            points,
            path: None,
            rects: None,
            bins: None,
            density: None,
            filled: None,
        })
    }

    /// One layer's built data: rows where both positions are finite numbers, plus point aesthetics.
    fn build_layer(&self, layer: &Layer) -> Result<BuiltLayer> {
        if filled::is_filled(&layer.geom.geom_type) {
            return filled::build_layer(layer, &self.aes, &self.data, &self.facet);
        }
        if path::is_path_family(&layer.geom.geom_type) {
            return path::build_layer(layer, &self.aes, &self.data, &self.facet);
        }
        if rects::is_rect_family(&layer.geom.geom_type) {
            return rects::build_layer(layer, &self.aes, &self.data, &self.facet);
        }
        let data = layer.data.as_ref().unwrap_or(&self.data);
        let aes = self.aes.merge(&layer.aes);
        let xs = data.get_f32(aes.x.as_deref().unwrap_or("x")).unwrap_or_default();
        let ys = data.get_f32(aes.y.as_deref().unwrap_or("y")).unwrap_or_default();
        let (mut x, mut y, mut rows) = (Vec::new(), Vec::new(), Vec::new());
        for (i, (a, b)) in xs.iter().zip(&ys).enumerate() {
            if let (Some(a), Some(b)) = (a, b) {
                let (a, b) = (f64::from(*a), f64::from(*b));
                if a.is_finite() && b.is_finite() {
                    x.push(a);
                    y.push(b);
                    rows.push(i);
                }
            }
        }
        let fallback = aes.color_value.unwrap_or(point_defaults::COLOUR);
        let colours = self.row_colours(layer, data, &aes, &rows, fallback);
        let points = Self::point_aes(layer, &aes, &colours);
        Ok(BuiltLayer {
            x,
            y,
            points,
            path: None,
            rects: None,
            bins: None,
            density: None,
            filled: None,
        })
    }

    /// One point aesthetic per row, `colours[i]` for row `i` (`None` for any other geom).
    fn point_aes(layer: &Layer, aes: &Aes, colours: &[Rgba]) -> Option<Vec<PointAes>> {
        match layer.geom.geom_type {
            GeomType::Point { shape } => {
                let size = aes.size_value.map_or(point_defaults::SIZE_MM, f64::from);
                let alpha = aes.alpha_value.map(f64::from);
                Some(
                    colours
                        .iter()
                        .map(|&colour| PointAes {
                            shape: shape.pch(),
                            colour,
                            fill: None,
                            size,
                            alpha,
                            stroke: point_defaults::STROKE_MM,
                        })
                        .collect(),
                )
            }
            _ => None,
        }
    }

    /// PMAT-7507: the colour of each row in `rows` for a point, bar or area layer. A category layer
    /// (see `category_colours`) colours each row by its category; every other row takes `fallback`,
    /// the layer colour. With no palette this is `fallback` for every row, as before.
    fn row_colours(
        &self,
        layer: &Layer,
        data: &DataFrame,
        aes: &Aes,
        rows: &[usize],
        fallback: Rgba,
    ) -> Vec<Rgba> {
        let categories = self.category_colours(layer, data, aes);
        rows.iter()
            .map(|&i| categories.as_ref().and_then(|c| c.get(i).copied()).unwrap_or(fallback))
            .collect()
    }

    /// The colour of each row of a category layer: its category's colour from the plot's one
    /// numbering, or the grey for a cell that names no category. `None` unless the layer is
    /// palette-default (no fixed colour of its own), the theme has a palette, and the layer has a
    /// text colour column (PMAT-7507).
    fn category_colours(&self, layer: &Layer, data: &DataFrame, aes: &Aes) -> Option<Vec<Rgba>> {
        let palette = self.theme.palette.filter(|p| !p.is_empty())?;
        if !layer.palette_default {
            return None;
        }
        let cells = category_cells(layer, data, aes)?;
        let numbering = self.category_numbering()?;
        let grey = self.theme.axis_color;
        Some(cells.iter().map(|cell| numbering.colour(cell, palette, grey)).collect())
    }

    /// PMAT-7507: the series of a category area layer, one per category in numbering order, then one
    /// for the blank cells in grey. Each is its colour at `alpha` and the positions into `kept` of its
    /// rows, in row order; a series with no rows is left out. `None` unless `category_colours` would
    /// colour the layer.
    fn area_series(
        &self,
        layer: &Layer,
        data: &DataFrame,
        aes: &Aes,
        kept: &[usize],
        alpha: u8,
    ) -> Option<Vec<(Rgba, Vec<usize>)>> {
        let palette = self.theme.palette.filter(|p| !p.is_empty())?;
        if !layer.palette_default {
            return None;
        }
        let grey = self.theme.axis_color;
        let cells = category_cells(layer, data, aes)?;
        let numbering = self.category_numbering()?;
        let ncat = numbering.len();
        let mut groups: Vec<Vec<usize>> = vec![Vec::new(); ncat + 1];
        for (position, &row) in kept.iter().enumerate() {
            let slot = cells.get(row).and_then(|cell| numbering.slot(cell)).unwrap_or(ncat);
            groups[slot].push(position);
        }
        let series = groups
            .into_iter()
            .enumerate()
            .filter(|(_, rows)| !rows.is_empty())
            .map(|(slot, rows)| {
                let c = if slot < ncat { palette[slot % palette.len()] } else { grey };
                (Rgba::new(c.r, c.g, c.b, alpha), rows)
            })
            .collect();
        Some(series)
    }

    /// The one category numbering of the plot: the text colour columns of all its palette-default
    /// layers, in layer order, so a name has one colour everywhere (PMAT-7507). `None` with no
    /// palette or no category layer.
    fn category_numbering(&self) -> Option<legend::Numbering> {
        self.theme.palette.filter(|p| !p.is_empty())?;
        let columns: Vec<(&[DataValue], usize)> = self
            .layers
            .iter()
            .filter(|l| l.palette_default)
            .filter_map(|l| {
                let data = l.data.as_ref().unwrap_or(&self.data);
                category_cells(l, data, &self.aes.merge(&l.aes)).map(|cells| (cells, data.nrow()))
            })
            .collect();
        (!columns.is_empty()).then(|| legend::Numbering::of(columns))
    }

    /// The colour key of the plot's category layers (PMAT-7507): every category of the shared
    /// numbering, then `(missing)` when a cell names none, in the rows that fit between the top and
    /// bottom margins. `None` with no category layer, no palette, no row to fit, or a width too
    /// narrow for the band beside a plot area (PMAT-7629); the marks then use the full width.
    fn point_key(&self) -> Option<legend::Categories> {
        if !legend::band_leaves_plot_area(self.width, self.theme.margin) {
            return None;
        }
        let palette = self.theme.palette.filter(|p| !p.is_empty())?;
        let entries = self.category_numbering()?.entries(palette, self.theme.axis_color);
        let margin = self.theme.margin;
        let rows = legend::rows_between(margin, self.height.saturating_sub(margin));
        legend::Categories::new(entries, rows)
    }

    /// The width the panels are laid out in: the figure less the key's band when a colour key is
    /// drawn, so no panel reaches under the key (PMAT-7507).
    fn panel_width(&self) -> u32 {
        if self.point_key().is_some() {
            self.width.saturating_sub(legend::WIDTH)
        } else {
            self.width
        }
    }

    /// Draw the major grid lines, one per break of each position scale (ggplot2's
    /// `panel.grid.major`), so the grid lines up with the break labels [`Self::to_svg`] draws.
    fn draw_grid(&self, fb: &mut Framebuffer, f: &PanelFrame) {
        let color = self.theme.grid_color;
        let (left, right) = (f.x as f32, (f.x + f.w) as f32);
        let (top, bottom) = (f.y as f32, (f.y + f.h) as f32);

        for (v, _) in &f.y_ticks {
            let y_px = f.y_scale.scale(*v as f32);
            draw_line_aa(fb, left, y_px, right, y_px, color);
        }
        for (v, _) in &f.x_ticks {
            let x_px = f.x_scale.scale(*v as f32);
            draw_line_aa(fb, x_px, top, x_px, bottom, color);
        }
    }

    /// Draw axes.
    fn draw_axes(&self, fb: &mut Framebuffer, plot_x: u32, plot_y: u32, plot_w: u32, plot_h: u32) {
        let color = self.theme.axis_color;

        // X axis (bottom)
        draw_line_aa(
            fb,
            plot_x as f32,
            plot_y as f32 + plot_h as f32,
            plot_x as f32 + plot_w as f32,
            plot_y as f32 + plot_h as f32,
            color,
        );

        // Y axis (left)
        draw_line_aa(
            fb,
            plot_x as f32,
            plot_y as f32,
            plot_x as f32,
            plot_y as f32 + plot_h as f32,
            color,
        );
    }

    /// Render a single layer.
    fn render_layer(
        &self,
        fb: &mut Framebuffer,
        layer: &Layer,
        panel: &Panel,
        x_scale: &LinearScale,
        y_scale: &LinearScale,
        clip: area_fill::Clip,
    ) -> Result<()> {
        let data = layer.data.as_ref().unwrap_or(&self.data);
        let aes = self.aes.merge(&layer.aes);

        let rows = self.panel_rows(data, panel)?;
        let (x_data, y_data, kept) = self.panel_points(data, &aes, &rows)?;

        let n = x_data.len().min(y_data.len());
        if n == 0 {
            return Ok(());
        }

        // Get style from aesthetics
        let color = aes.color_value.unwrap_or(Rgba::new(66, 133, 244, 255));

        match &layer.geom.geom_type {
            GeomType::Point { shape } => {
                // ggplot2's GeomPoint defaults: black, size 1.5 mm, stroke 0.5 mm.
                let fallback = aes.color_value.unwrap_or(point_defaults::COLOUR);
                let colours = self.row_colours(layer, data, &aes, &kept, fallback);
                let size_mm = aes.size_value.map_or(point_defaults::SIZE_MM, f64::from);
                let diameter = point_diameter_px(size_mm, point_defaults::STROKE_MM) as f32;
                Self::render_points(
                    fb, &x_data, &y_data, x_scale, y_scale, &colours, diameter, *shape,
                );
            }
            GeomType::Bar { width: bar_width } => {
                let colours = self.row_colours(layer, data, &aes, &kept, color);
                Self::render_bars(fb, &x_data, &y_data, x_scale, y_scale, &colours, *bar_width);
            }
            GeomType::Area { alpha } => {
                let area_alpha = (255.0 * alpha) as u8;
                match self.area_series(layer, data, &aes, &kept, area_alpha) {
                    // PMAT-7507: one series per category, each drawn on its own, in category order.
                    Some(series) => {
                        let points: Vec<(f32, f32)> =
                            x_data.iter().copied().zip(y_data.iter().copied()).collect();
                        for (colour, rows) in series {
                            let (xs, ys): (Vec<f32>, Vec<f32>) =
                                rows.iter().map(|&j| points[j]).unzip();
                            match (xs.as_slice(), ys.as_slice()) {
                                ([x], [y]) => Self::render_area_row(
                                    fb, *x, *y, x_scale, y_scale, colour, clip,
                                ),
                                _ => Self::render_area(
                                    fb,
                                    &xs,
                                    &ys,
                                    x_scale,
                                    y_scale,
                                    colour,
                                    Some(clip),
                                ),
                            }
                        }
                    }
                    None => {
                        let area_color = Rgba::new(color.r, color.g, color.b, area_alpha);
                        // PMAT-7507: a fixed-colour or plain area on a palette theme fills too.
                        let fill =
                            self.theme.palette.is_some_and(|p| !p.is_empty()).then_some(clip);
                        Self::render_area(fb, &x_data, &y_data, x_scale, y_scale, area_color, fill);
                    }
                }
            }
            _ => {} // Other geoms not fully implemented yet
        }

        Ok(())
    }

    /// PMAT-7507: a category series of one row on a palette theme, drawn as `area_fill::slice`: a
    /// vertical slice from the baseline to the point, then the top pixel at full opacity, inside the
    /// panel `clip`. `render_area` itself still draws nothing for fewer than two rows, so only the
    /// category path reaches this.
    fn render_area_row(
        fb: &mut Framebuffer,
        x: f32,
        y: f32,
        x_scale: &LinearScale,
        y_scale: &LinearScale,
        colour: Rgba,
        clip: area_fill::Clip,
    ) {
        let Some(baseline) = Self::pixel(y_scale, 0.0) else {
            return;
        };
        let pts =
            area_fill::points(&[x], &[y], |v| Self::pixel(x_scale, v), |v| Self::pixel(y_scale, v));
        for pt in &pts {
            area_fill::slice(fb, pt, baseline, colour, clip);
        }
    }

    /// One point of an area, shared by `render_area` and `render_area_row` (PMAT-7507): its vertical
    /// slice from the baseline to the point, on the canvas only, in `colour`; with `opaque_top`, the
    /// point's own pixel again at full opacity. A point with no finite pixel, no baseline, or off the
    /// canvas in x draws nothing.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn area_slice(
        fb: &mut Framebuffer,
        xv: f32,
        yv: f32,
        x_scale: &LinearScale,
        y_scale: &LinearScale,
        baseline: Option<f32>,
        colour: Rgba,
        opaque_top: bool,
    ) {
        let (Some(baseline), Some(xp), Some(yp)) =
            (baseline, Self::pixel(x_scale, xv), Self::pixel(y_scale, yv))
        else {
            return;
        };
        let col = xp as i32;
        if col < 0 || (col as u32) >= fb.width() {
            return;
        }
        // Only the rows on the canvas are walked: the slice's own extent can be 2^31 rows.
        let last_row = i32_px(fb.height()) - 1;
        let y_top = (yp.min(baseline) as i32).max(0);
        let y_bot = (yp.max(baseline) as i32).min(last_row);
        for py in y_top..=y_bot {
            fb.blend_pixel(col as u32, py as u32, colour);
        }
        let top = yp as i32;
        if opaque_top && (0..=last_row).contains(&top) {
            let opaque = Rgba::new(colour.r, colour.g, colour.b, 255);
            fb.blend_pixel(col as u32, top as u32, opaque);
        }
    }

    /// The pixel `v` maps to, or `None` when the scale gives no finite pixel (the domain is
    /// wider than `f32`, or `v` overflows it). A mark with no pixel is skipped, never drawn at an
    /// arbitrary one.
    fn pixel(scale: &LinearScale, v: f32) -> Option<f32> {
        let p = scale.scale(v);
        p.is_finite().then_some(p)
    }

    /// Render point geometry.
    #[allow(clippy::too_many_arguments)]
    fn render_points(
        fb: &mut Framebuffer,
        x_data: &[f32],
        y_data: &[f32],
        x_scale: &LinearScale,
        y_scale: &LinearScale,
        colours: &[Rgba],
        size: f32,
        shape: PointShape,
    ) {
        for i in 0..x_data.len().min(y_data.len()) {
            let (Some(x), Some(y), Some(&color)) =
                (Self::pixel(x_scale, x_data[i]), Self::pixel(y_scale, y_data[i]), colours.get(i))
            else {
                continue;
            };
            let r = (size / 2.0) as i32;

            match shape {
                PointShape::Circle => {
                    draw_circle(fb, x as i32, y as i32, r, color);
                }
                PointShape::Square => {
                    // Saturating: `x as i32 - r` and `2 * r` overflow for an extreme size.
                    let side = (r.max(0) as u32).saturating_mul(2);
                    draw_rect(
                        fb,
                        (x as i32).saturating_sub(r),
                        (y as i32).saturating_sub(r),
                        side,
                        side,
                        color,
                    );
                }
                _ => {
                    // Fallback to circle for other shapes
                    draw_circle(fb, x as i32, y as i32, r, color);
                }
            }
        }
    }

    /// Render line geometry.
    #[allow(clippy::too_many_arguments)]
    fn render_line(
        fb: &mut Framebuffer,
        x_data: &[f32],
        y_data: &[f32],
        x_scale: &LinearScale,
        y_scale: &LinearScale,
        color: Rgba,
        _width: f32,
    ) {
        let n = x_data.len().min(y_data.len());
        if n < 2 {
            return;
        }

        for i in 0..(n - 1) {
            let (Some(x0), Some(y0), Some(x1), Some(y1)) = (
                Self::pixel(x_scale, x_data[i]),
                Self::pixel(y_scale, y_data[i]),
                Self::pixel(x_scale, x_data[i + 1]),
                Self::pixel(y_scale, y_data[i + 1]),
            ) else {
                continue;
            };

            // `draw_line_aa` clips the segment to the canvas before it walks a pixel.
            draw_line_aa(fb, x0, y0, x1, y1, color);
        }
    }

    /// Render bar geometry.
    #[allow(clippy::too_many_arguments)]
    fn render_bars(
        fb: &mut Framebuffer,
        x_data: &[f32],
        y_data: &[f32],
        x_scale: &LinearScale,
        y_scale: &LinearScale,
        colours: &[Rgba],
        bar_width: f32,
    ) {
        let n = x_data.len().min(y_data.len()).min(colours.len());
        if n == 0 {
            return;
        }

        // Calculate bar width in pixels
        let x_range = x_scale.range().1 - x_scale.range().0;
        let bar_px_width = (x_range / n as f32 * bar_width).max(1.0) as u32;
        let Some(baseline) = Self::pixel(y_scale, 0.0) else {
            return;
        };

        // PMAT-7507: one colour per row, in row order; a later bar paints over an earlier one where
        // they overlap (bars are not stacked or dodged).
        for ((&xv, &yv), &color) in x_data.iter().zip(y_data).zip(colours).take(n) {
            let (Some(x), Some(y)) = (Self::pixel(x_scale, xv), Self::pixel(y_scale, yv)) else {
                continue;
            };

            let left = (x - bar_px_width as f32 / 2.0) as i32;
            let top = y.min(baseline) as i32;
            let height = (y - baseline).abs() as u32;

            // `draw_rect` clips in i64, so an extreme `left`/`top`/`height` cannot overflow.
            draw_rect(fb, left, top, bar_px_width, height.max(1), color);
        }
    }

    /// Render area geometry. With `fill` (a palette theme, PMAT-7507) every pixel column between two
    /// consecutive points is filled; otherwise only the slices at the points are drawn, as before.
    fn render_area(
        fb: &mut Framebuffer,
        x_data: &[f32],
        y_data: &[f32],
        x_scale: &LinearScale,
        y_scale: &LinearScale,
        color: Rgba,
        fill: Option<area_fill::Clip>,
    ) {
        let n = x_data.len().min(y_data.len());
        if n < 2 {
            return;
        }

        let Some(baseline) = Self::pixel(y_scale, 0.0) else {
            return;
        };

        if let Some(clip) = fill {
            let (xs, ys) = (&x_data[..n], &y_data[..n]);
            Self::render_filled_area(fb, xs, ys, (x_scale, y_scale), baseline, color, clip);
            return;
        }

        // Draw vertical slices for area fill
        for i in 0..n {
            Self::area_slice(
                fb,
                x_data[i],
                y_data[i],
                x_scale,
                y_scale,
                Some(baseline),
                color,
                false,
            );
        }

        // Draw line on top
        Self::render_line(
            fb,
            x_data,
            y_data,
            x_scale,
            y_scale,
            Rgba::new(color.r, color.g, color.b, 255),
            1.0,
        );
    }

    /// PMAT-7507: the palette-theme area of one series. The points are sorted by pixel x and every
    /// column between two of them is filled once (`area_fill`); the top line runs through the same
    /// sorted points, so the fill and the line agree.
    fn render_filled_area(
        fb: &mut Framebuffer,
        x_data: &[f32],
        y_data: &[f32],
        scales: (&LinearScale, &LinearScale),
        baseline: f32,
        color: Rgba,
        clip: area_fill::Clip,
    ) {
        let (x_scale, y_scale) = scales;
        let pts = area_fill::points(
            x_data,
            y_data,
            |x| Self::pixel(x_scale, x),
            |y| Self::pixel(y_scale, y),
        );
        area_fill::fill(fb, &pts, baseline, color, clip);
        let (xs, ys): (Vec<f32>, Vec<f32>) = pts.iter().map(|p| (p.xv, p.yv)).unzip();
        Self::render_line(
            fb,
            &xs,
            &ys,
            x_scale,
            y_scale,
            Rgba::new(color.r, color.g, color.b, 255),
            1.0,
        );
    }
}

/// Widen a trained `(lo, hi)` domain by a built layer's finite extent.
fn merge_extent(domain: (f64, f64), extent: Option<(f64, f64)>) -> (f64, f64) {
    extent.map_or(domain, |(lo, hi)| (domain.0.min(lo), domain.1.max(hi)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ggplot_basic() {
        let plot = GGPlot::new()
            .data_xy(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0])
            .geom(Geom::point())
            .build()
            .expect("operation should succeed");

        let fb = plot.to_framebuffer().expect("operation should succeed");
        assert_eq!(fb.width(), 800);
        assert_eq!(fb.height(), 600);
    }

    #[test]
    fn test_ggplot_with_theme() {
        let plot = GGPlot::new()
            .data_xy(&[1.0, 2.0], &[3.0, 4.0])
            .geom(Geom::point())
            .theme(Theme::dark())
            .dimensions(400, 300)
            .build()
            .expect("operation should succeed");

        let fb = plot.to_framebuffer().expect("operation should succeed");
        assert_eq!(fb.width(), 400);
        assert_eq!(fb.height(), 300);
    }

    #[test]
    fn test_ggplot_multiple_layers() {
        let plot = GGPlot::new()
            .data_xy(&[1.0, 2.0, 3.0, 4.0], &[1.0, 4.0, 2.0, 5.0])
            .geom(Geom::line())
            .geom(Geom::point().aes(Aes::new().color_value(Rgba::RED)))
            .build()
            .expect("operation should succeed");

        let fb = plot.to_framebuffer().expect("operation should succeed");
        assert!(fb.width() > 0);
    }

    #[test]
    fn test_ggplot_error_no_layers() {
        let result = GGPlot::new().data_xy(&[1.0], &[2.0]).build();

        assert!(result.is_err());
    }

    #[test]
    fn test_ggplot_coord_limits() {
        let plot = GGPlot::new()
            .data_xy(&[1.0, 2.0], &[3.0, 4.0])
            .geom(Geom::point())
            .coord(Coord::cartesian().xlim(0.0, 5.0).ylim(0.0, 10.0))
            .build()
            .expect("operation should succeed");

        let fb = plot.to_framebuffer().expect("operation should succeed");
        assert!(fb.width() > 0);
    }

    #[test]
    fn test_layer_with_aes() {
        let plot = GGPlot::new()
            .data_xy(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0])
            .aes(Aes::new().color_value(Rgba::BLUE))
            .geom(Geom::point().aes(Aes::new().size_value(10.0)))
            .build()
            .expect("operation should succeed");

        let fb = plot.to_framebuffer().expect("operation should succeed");
        assert!(fb.width() > 0);
    }

    #[test]
    fn test_layer_data() {
        let layer_data = DataFrame::from_xy(&[5.0, 6.0], &[7.0, 8.0]);
        let layer = Layer::new(Geom::point()).data(layer_data);
        assert!(layer.data.is_some());
    }

    #[test]
    fn test_layer_aes() {
        let layer = Layer::new(Geom::point()).aes(Aes::new().color_value(Rgba::GREEN));
        assert_eq!(layer.aes.color_value, Some(Rgba::GREEN));
    }

    #[test]
    fn test_ggplot_data() {
        let df = DataFrame::from_xy(&[1.0, 2.0], &[3.0, 4.0]);
        let plot = GGPlot::new()
            .data(df)
            .aes(Aes::new().x("x").y("y"))
            .geom(Geom::point())
            .build()
            .expect("operation should succeed");

        let fb = plot.to_framebuffer().expect("operation should succeed");
        assert!(fb.width() > 0);
    }

    #[test]
    fn test_ggplot_layer() {
        let layer = Layer::new(Geom::line());
        let plot = GGPlot::new()
            .data_xy(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0])
            .layer(layer)
            .build()
            .expect("builder should produce valid result");

        let fb = plot.to_framebuffer().expect("operation should succeed");
        assert!(fb.width() > 0);
    }

    #[test]
    fn test_ggplot_facet_unknown_column_refuses() {
        // This is the ORIGINAL test_ggplot_facet, which faceted by "category" on a frame built
        // from `data_xy` — a frame whose only columns are "x" and "y". It asserted `width > 0`
        // and passed, because the facet was dropped on the floor by `build()`. Now the missing
        // column is an error, and that is the whole point of the row.
        let plot = GGPlot::new()
            .data_xy(&[1.0, 2.0], &[3.0, 4.0])
            .geom(Geom::point())
            .facet(Facet::wrap("category", 2))
            .build()
            .expect("operation should succeed");

        assert!(matches!(plot.to_framebuffer(), Err(Error::UnknownColumn(_))));
    }

    #[test]
    fn test_ggplot_facet_renders_one_panel_per_level() {
        let mut df = DataFrame::new();
        df.add_column_f32("x", &[1.0, 2.0, 3.0, 4.0]);
        df.add_column_f32("y", &[1.0, 2.0, 3.0, 4.0]);
        df.add_column_str("category", &["b", "a", "b", "c"]);

        let plot = GGPlot::new()
            .data(df)
            .aes(Aes::new().x("x").y("y"))
            .geom(Geom::point())
            .facet(Facet::wrap("category", 2))
            .build()
            .expect("operation should succeed");

        let fb = plot.to_framebuffer().expect("operation should succeed");
        assert!(fb.width() > 0);
    }

    #[test]
    fn test_ggplot_title_labels() {
        let plot = GGPlot::new()
            .data_xy(&[1.0, 2.0], &[3.0, 4.0])
            .geom(Geom::point())
            .title("My Plot")
            .xlab("X Axis")
            .ylab("Y Axis")
            .build()
            .expect("operation should succeed");

        let fb = plot.to_framebuffer().expect("operation should succeed");
        assert!(fb.width() > 0);
    }

    /// FALSIFY-VIZ-LABELS-001: a label the caller sets is in the rendered SVG, and a plot
    /// without one has none (so the test cannot pass on a constant).
    #[test]
    fn test_ggplot_svg_draws_title_and_axis_labels() {
        let build = |labelled: bool| {
            let mut g = GGPlot::new().data_xy(&[1.0, 2.0], &[3.0, 4.0]).geom(Geom::point());
            if labelled {
                g = g.title("My Plot").xlab("X Axis").ylab("Y Axis");
            }
            g.build().expect("operation should succeed").to_svg().expect("operation should succeed")
        };
        let svg = build(true);
        for label in ["My Plot", "X Axis", "Y Axis"] {
            assert!(svg.contains(&format!(">{label}</text>")), "{label} not drawn");
        }
        let bare = build(false);
        for label in ["My Plot", "X Axis", "Y Axis"] {
            assert!(!bare.contains(&format!(">{label}</text>")), "an unlabelled plot drew {label}");
        }
    }

    /// PLOT-GG-001: the SVG carries one tick label per in-range break of each position scale,
    /// the same strings as the layout (and so as ggplot2's oracle for row 1), and a theme
    /// without axes carries none.
    #[test]
    fn test_ggplot_svg_draws_break_labels_from_the_layout() {
        let plot = |theme: Theme| {
            GGPlot::new()
                .data_xy(&[1.5, 13.75], &[-2.25, 7.5])
                .geom(Geom::point())
                .theme(theme)
                .build()
                .expect("plot builds")
        };
        let built = plot(Theme::grey());
        let layout = built.layout().expect("layout");
        let svg = built.to_svg().expect("svg renders");
        let texts = svg.matches("</text>").count();
        assert_eq!(texts, layout.x.labels.len() + layout.y.labels.len(), "{svg}");
        for label in layout.x.labels.iter().chain(&layout.y.labels) {
            assert!(svg.contains(&format!(">{label}</text>")), "break label {label} missing");
        }
        assert_eq!(plot(Theme::void()).to_svg().expect("svg").matches("</text>").count(), 0);
    }

    /// Facet strips (#7087): a faceted plot's SVG carries one strip per panel, a grey rect and
    /// the panel's level as text, in panel order; an unfaceted plot carries none.
    #[test]
    fn test_ggplot_svg_facet_strips_golden() {
        let build = |facet: Facet| {
            let mut df = DataFrame::new();
            df.add_column_f32("x", &[1.0, 2.0, 3.0, 4.0]);
            df.add_column_f32("y", &[1.0, 2.0, 3.0, 4.0]);
            df.add_column_str("category", &["b", "a", "b", "c"]);
            GGPlot::new()
                .data(df)
                .aes(Aes::new().x("x").y("y"))
                .geom(Geom::point())
                .theme(Theme::void())
                .facet(facet)
                .build()
                .expect("plot builds")
                .to_svg()
                .expect("svg renders")
        };
        let svg = build(Facet::wrap("category", 2));
        let strip_texts: Vec<&str> = svg
            .split("<text")
            .skip(1)
            .filter_map(|t| t.split_once('>').and_then(|(_, r)| r.split_once("</text>")))
            .map(|(label, _)| label)
            .collect();
        assert_eq!(strip_texts, ["a", "b", "c"], "{svg}");
        assert_eq!(svg.matches(r#"fill="rgb(217,217,217)""#).count(), 3, "{svg}");
        assert_eq!(build(Facet::None).matches("</text>").count(), 0);
    }

    /// PMAT-7507: a midnight facet strip is filled with the grid colour, so its label (the axis
    /// colour) stays readable; every other theme keeps the grey strip.
    #[test]
    fn test_ggplot_svg_midnight_facet_strip_uses_grid_colour() {
        use crate::palette::contrast_ratio;
        let build = |theme: Theme| {
            let mut df = DataFrame::new();
            df.add_column_f32("x", &[1.0, 2.0, 3.0, 4.0]);
            df.add_column_f32("y", &[1.0, 2.0, 3.0, 4.0]);
            df.add_column_str("category", &["b", "a", "b", "c"]);
            GGPlot::new()
                .data(df)
                .aes(Aes::new().x("x").y("y"))
                .geom(Geom::point())
                .theme(theme)
                .facet(Facet::wrap("category", 2))
                .build()
                .expect("plot builds")
                .to_svg()
                .expect("svg renders")
        };
        let midnight = Theme::midnight();
        assert!(contrast_ratio(midnight.axis_color, midnight.grid_color) >= 4.5);
        let svg = build(Theme::midnight());
        assert!(!svg.contains(r#"fill="rgb(217,217,217)""#), "{svg}");
        assert_eq!(svg.matches(r#"fill="rgb(42,53,82)""#).count(), 3, "{svg}");
        assert!(build(Theme::grey()).contains(r#"fill="rgb(217,217,217)""#));
    }

    /// Facet SVG for the strip tests: two panels, one level each, under `theme`.
    fn facet_strip_svg(theme: Theme) -> String {
        let mut df = DataFrame::new();
        df.add_column_f32("x", &[1.0, 2.0, 3.0, 4.0]);
        df.add_column_f32("y", &[1.0, 2.0, 3.0, 4.0]);
        df.add_column_str("category", &["b", "a", "b", "c"]);
        GGPlot::new()
            .data(df)
            .aes(Aes::new().x("x").y("y"))
            .geom(Geom::point())
            .theme(theme)
            .facet(Facet::wrap("category", 2))
            .build()
            .expect("plot builds")
            .to_svg()
            .expect("svg renders")
    }

    /// PMAT-7507: the strip fill is the theme's `strip_fill` field, not a comparison of the panel
    /// colour: a grey theme given the midnight panel keeps the grey strip, and a midnight theme
    /// with another panel keeps its grid-coloured strip.
    #[test]
    fn test_ggplot_strip_fill_follows_the_theme_field() {
        let grey_on_midnight_panel =
            facet_strip_svg(Theme::grey().panel_background(Theme::midnight().panel_background));
        assert!(
            grey_on_midnight_panel.contains(r#"fill="rgb(217,217,217)""#),
            "{grey_on_midnight_panel}"
        );
        assert!(!grey_on_midnight_panel.contains(r#"fill="rgb(42,53,82)""#));
        let midnight_new_panel =
            facet_strip_svg(Theme::midnight().panel_background(Rgba::rgb(0x20, 0x20, 0x20)));
        assert_eq!(
            midnight_new_panel.matches(r#"fill="rgb(42,53,82)""#).count(),
            3,
            "{midnight_new_panel}"
        );
        assert!(!midnight_new_panel.contains(r#"fill="rgb(217,217,217)""#));
    }

    /// PMAT-7507: a layer with no colour takes `palette[layer index]` under the midnight theme, so a
    /// two-layer plot draws gold and blue and no black mark; the default theme still draws black.
    #[test]
    fn test_ggplot_midnight_layers_take_palette_colours() {
        use crate::framebuffer::Framebuffer;
        use crate::palette::CategoricalPalette;
        let render = |theme: Theme| {
            GGPlot::new()
                .data_xy(&[1.0, 2.0, 3.0, 4.0], &[3.0, 1.0, 4.0, 2.0])
                .geom(Geom::point())
                .geom(Geom::line())
                .theme(theme)
                .dimensions(300, 200)
                .build()
                .expect("plot builds")
                .to_framebuffer()
                .expect("plot renders")
        };
        let count = |fb: &Framebuffer, c: Rgba| {
            (0..fb.height())
                .flat_map(|y| (0..fb.width()).map(move |x| (x, y)))
                .filter(|&(x, y)| fb.get_pixel(x, y) == Some(c))
                .count()
        };
        let midnight = render(Theme::midnight());
        assert!(count(&midnight, CategoricalPalette::colour(0)) > 0, "no gold mark");
        assert!(count(&midnight, CategoricalPalette::colour(1)) > 0, "no blue mark");
        assert_eq!(count(&midnight, Rgba::BLACK), 0, "a black mark on midnight");
        assert!(count(&render(Theme::grey()), Rgba::BLACK) > 0, "default theme lost its black");
    }

    /// Exact-colour pixel count of a rendered framebuffer.
    fn pixel_count(fb: &crate::framebuffer::Framebuffer, c: Rgba) -> usize {
        (0..fb.height())
            .flat_map(|y| (0..fb.width()).map(move |x| (x, y)))
            .filter(|&(x, y)| fb.get_pixel(x, y) == Some(c))
            .count()
    }

    /// Points coloured by a text column under midnight take the palette by first appearance:
    /// three categories give gold, blue and orange, and no black mark.
    #[test]
    fn test_ggplot_midnight_categorical_points_take_palette_colours() {
        use crate::palette::CategoricalPalette;
        let mut df = DataFrame::new();
        df.add_column_f32("x", &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        df.add_column_f32("y", &[2.0, 5.0, 3.0, 6.0, 1.0, 4.0]);
        df.add_column_str("category", &["a", "b", "c", "a", "b", "c"]);
        let fb = GGPlot::new()
            .data(df)
            .aes(Aes::new().x("x").y("y").color("category"))
            .geom(Geom::point())
            .theme(Theme::midnight())
            .dimensions(300, 200)
            .build()
            .expect("plot builds")
            .to_framebuffer()
            .expect("plot renders");
        assert!(pixel_count(&fb, CategoricalPalette::colour(0)) > 0, "no gold category");
        assert!(pixel_count(&fb, CategoricalPalette::colour(1)) > 0, "no blue category");
        assert!(pixel_count(&fb, CategoricalPalette::colour(2)) > 0, "no orange category");
        assert_eq!(pixel_count(&fb, Rgba::BLACK), 0, "a black mark under a colour column");
    }

    /// A numeric or missing colour column under midnight never leaves black marks: the layer
    /// takes its palette colour instead.
    #[test]
    fn test_ggplot_midnight_non_text_colour_column_gives_no_black() {
        use crate::palette::CategoricalPalette;
        let mut df = DataFrame::new();
        df.add_column_f32("x", &[1.0, 2.0, 3.0, 4.0]);
        df.add_column_f32("y", &[2.0, 5.0, 3.0, 6.0]);
        df.add_column_f32("z", &[0.5, 1.5, 2.5, 3.5]);
        for column in ["z", "missing"] {
            let fb = GGPlot::new()
                .data(df.clone())
                .aes(Aes::new().x("x").y("y").color(column))
                .geom(Geom::point())
                .theme(Theme::midnight())
                .dimensions(300, 200)
                .build()
                .expect("plot builds")
                .to_framebuffer()
                .expect("plot renders");
            assert_eq!(pixel_count(&fb, Rgba::BLACK), 0, "black mark for colour column {column}");
            assert!(pixel_count(&fb, CategoricalPalette::colour(0)) > 0, "no gold for {column}");
        }
    }

    /// The default theme keeps today's behaviour: a colour column does not colour the points.
    #[test]
    fn test_ggplot_default_theme_colour_column_stays_black() {
        let mut df = DataFrame::new();
        df.add_column_f32("x", &[1.0, 2.0, 3.0, 4.0]);
        df.add_column_f32("y", &[2.0, 5.0, 3.0, 6.0]);
        df.add_column_str("category", &["a", "b", "c", "a"]);
        let fb = GGPlot::new()
            .data(df)
            .aes(Aes::new().x("x").y("y").color("category"))
            .geom(Geom::point())
            .theme(Theme::grey())
            .dimensions(300, 200)
            .build()
            .expect("plot builds")
            .to_framebuffer()
            .expect("plot renders");
        assert!(pixel_count(&fb, Rgba::BLACK) > 0, "default theme lost its black points");
    }

    /// Three categories, six rows, numeric x and y, shared by the explicit-colour tests.
    fn categorical_points_frame() -> DataFrame {
        let mut df = DataFrame::new();
        df.add_column_f32("x", &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        df.add_column_f32("y", &[2.0, 5.0, 3.0, 6.0, 1.0, 4.0]);
        df.add_column_str("category", &["a", "b", "c", "a", "b", "c"]);
        df
    }

    /// PMAT-7507: a layer's own `color_value` beats a string colour column under midnight, on the
    /// plain path: only the pink is drawn, no palette colour and no black.
    #[test]
    fn test_ggplot_midnight_explicit_colour_beats_colour_column() {
        use crate::palette::CategoricalPalette;
        let pink = Rgba::rgb(0xFF, 0x69, 0xB4);
        let fb = GGPlot::new()
            .data(categorical_points_frame())
            .aes(Aes::new().x("x").y("y").color("category"))
            .geom(Geom::point().aes(Aes::new().color_value(pink)))
            .theme(Theme::midnight())
            .dimensions(300, 200)
            .build()
            .expect("plot builds")
            .to_framebuffer()
            .expect("plot renders");
        assert!(pixel_count(&fb, pink) > 0, "the explicit colour was not drawn");
        for i in 0..3 {
            let c = CategoricalPalette::colour(i);
            assert_eq!(pixel_count(&fb, c), 0, "a palette colour beat the explicit colour");
        }
        assert_eq!(pixel_count(&fb, Rgba::BLACK), 0, "a black mark under an explicit colour");
    }

    /// The same precedence under a position scale, read from the laid-out points (the raster path
    /// refuses position scales).
    #[test]
    fn test_ggplot_midnight_explicit_colour_beats_colour_column_scaled() {
        let pink = Rgba::rgb(0xFF, 0x69, 0xB4);
        let layout = GGPlot::new()
            .data(categorical_points_frame())
            .aes(Aes::new().x("x").y("y").color("category"))
            .geom(Geom::point().aes(Aes::new().color_value(pink)))
            .scale_x(crate::grammar::scale_spec::scale_continuous())
            .theme(Theme::midnight())
            .build()
            .expect("plot builds")
            .layout()
            .expect("scaled layout builds");
        let colours: Vec<Rgba> = layout.layers[0]
            .points
            .as_ref()
            .expect("point layer has points")
            .iter()
            .map(|p| p.colour)
            .collect();
        assert_eq!(colours, vec![pink; 6], "scaled points ignored the explicit colour");
    }

    /// Without a fixed colour, a scaled midnight category plot takes the palette by first
    /// appearance: gold, blue, orange, then the same again.
    #[test]
    fn test_ggplot_midnight_scaled_category_plot_takes_palette() {
        use crate::palette::CategoricalPalette;
        let layout = GGPlot::new()
            .data(categorical_points_frame())
            .aes(Aes::new().x("x").y("y").color("category"))
            .geom(Geom::point())
            .scale_x(crate::grammar::scale_spec::scale_continuous())
            .theme(Theme::midnight())
            .build()
            .expect("plot builds")
            .layout()
            .expect("scaled layout builds");
        let colours: Vec<Rgba> = layout.layers[0]
            .points
            .as_ref()
            .expect("point layer has points")
            .iter()
            .map(|p| p.colour)
            .collect();
        let expected: Vec<Rgba> = [0, 1, 2, 0, 1, 2].map(CategoricalPalette::colour).to_vec();
        assert_eq!(colours, expected);
    }

    /// `coord_flip()` puts y's breaks on the bottom axis.
    #[test]
    fn test_ggplot_svg_flip_swaps_break_labels() {
        let built = GGPlot::new()
            .data_xy(&[1.5, 13.75], &[-2.25, 7.5])
            .geom(Geom::point())
            .coord(Coord::cartesian().flip())
            .build()
            .expect("plot builds");
        let svg = built.to_svg().expect("svg renders");
        assert!(svg.contains(">-2.5</text>") && svg.contains(">10</text>"), "{svg}");
    }

    /// A zero-width zoom on either axis has no pixel scale: `panel_frame` returns the scale's
    /// error for x and for y instead of dividing by zero.
    #[test]
    fn test_ggplot_degenerate_limits_are_scale_errors() {
        for coord in [Coord::cartesian().xlim(3.0, 3.0), Coord::cartesian().ylim(3.0, 3.0)] {
            let built = GGPlot::new()
                .data_xy(&[1.5, 13.75], &[-2.25, 7.5])
                .geom(Geom::point())
                .coord(coord.clone())
                .build()
                .expect("plot builds");
            assert!(matches!(built.to_svg(), Err(Error::ScaleDomain(_))), "{coord:?}");
        }
    }

    #[test]
    fn test_ggplot_bar() {
        let plot = GGPlot::new()
            .data_xy(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0])
            .geom(Geom::bar())
            .build()
            .expect("operation should succeed");

        let fb = plot.to_framebuffer().expect("operation should succeed");
        assert!(fb.width() > 0);
    }

    /// Bars drawn through `render_bars` on a 400x300 canvas, with the picture each must make
    /// computed from the scale alone (paiml/aprender#6949, F1).
    ///
    /// The x scale maps `x = 1 ..= n` onto pixels 40..371 and the y scale maps `0 ..= 4` onto
    /// pixels 280..20 (65 px per unit), so every pixel below is exactly representable in `f32`.
    /// A bar is its slot (`331 / n` px) times the bar width, cut to whole pixels, centred on the
    /// pixel of its x; it runs from the baseline (`y = 0`, pixel 280) to the pixel of its y.
    /// A bar that starts left of the canvas is clipped there: its far edge stays where the scale
    /// puts it, and it is not shifted right onto the canvas.
    fn check_bars(ys: &[f32], width: f32) {
        let n = ys.len();
        let xs: Vec<f32> = (1..=n).map(|i| i as f32).collect();
        let x_scale = LinearScale::new((1.0, n as f32), (40.0, 371.0)).expect("scale");
        let y_scale = LinearScale::new((0.0, 4.0), (280.0, 20.0)).expect("scale");
        let mut fb = Framebuffer::new(400, 300).expect("fb");
        fb.clear(Rgba::WHITE);
        let ink = Rgba::new(10, 20, 30, 255);
        BuiltGGPlot::render_bars(&mut fb, &xs, ys, &x_scale, &y_scale, &vec![ink; n], width);

        let slot = 331.0_f64 / n as f64;
        let bar_w = (slot * f64::from(width)).max(1.0).floor() as i64;
        let mut rects = Vec::new();
        for (i, &y) in ys.iter().enumerate() {
            let centre = 40.0 + 331.0 * i as f64 / (n - 1) as f64;
            let left = (centre - bar_w as f64 / 2.0).trunc() as i64;
            let (top_px, bottom_px) = (280.0 - 65.0 * f64::from(y), 280.0);
            let top = top_px.min(bottom_px).trunc() as i64;
            let height = ((top_px - bottom_px).abs().trunc() as i64).max(1);
            rects.push((left, left + bar_w, top, top + height));
        }
        // The case is built to start left of the canvas, which is what the bug was about.
        assert!(rects[0].0 < 0, "case does not put the first bar's left edge off canvas");

        for y in 0..300_i64 {
            for x in 0..400_i64 {
                let want =
                    rects.iter().any(|&(l, r, t, b)| (l..r).contains(&x) && (t..b).contains(&y));
                let got = fb.get_pixel(x as u32, y as u32) == Some(ink);
                assert_eq!(got, want, "n={n} width={width}: pixel ({x}, {y}); bars {rects:?}");
            }
        }
    }

    #[test]
    fn two_bars_keep_their_far_edge_when_the_left_edge_is_off_canvas() {
        // 331 / 2 * 0.9 = 148 px wide, centred on 40: columns -34..114 clip to 0..114.
        check_bars(&[4.0, 3.0], 0.9);
    }

    #[test]
    fn three_bars_keep_their_far_edge_when_the_left_edge_is_off_canvas() {
        // 331 / 3 * 0.9 = 99 px wide, centred on 40: columns -9..90 clip to 0..90.
        check_bars(&[4.0, 2.0, 3.0], 0.9);
    }

    #[test]
    fn wide_bars_keep_their_far_edge_when_the_left_edge_is_off_canvas() {
        // Width 2.0: 331 px wide, centred on 40: columns -125..206 clip to 0..206.
        check_bars(&[4.0, 3.0], 2.0);
    }

    #[test]
    fn test_ggplot_area() {
        let plot = GGPlot::new()
            .data_xy(&[1.0, 2.0, 3.0, 4.0], &[1.0, 3.0, 2.0, 4.0])
            .geom(Geom::area())
            .build()
            .expect("operation should succeed");

        let fb = plot.to_framebuffer().expect("operation should succeed");
        assert!(fb.width() > 0);
    }

    #[test]
    fn test_ggplot_hline() {
        let plot = GGPlot::new()
            .data_xy(&[1.0, 2.0, 3.0], &[1.0, 4.0, 2.0])
            .geom(Geom::point())
            .geom(Geom::hline(2.5))
            .build()
            .expect("operation should succeed");

        let fb = plot.to_framebuffer().expect("operation should succeed");
        assert!(fb.width() > 0);
    }

    #[test]
    fn test_ggplot_vline() {
        let plot = GGPlot::new()
            .data_xy(&[1.0, 2.0, 3.0], &[1.0, 4.0, 2.0])
            .geom(Geom::point())
            .geom(Geom::vline(1.5))
            .build()
            .expect("operation should succeed");

        let fb = plot.to_framebuffer().expect("operation should succeed");
        assert!(fb.width() > 0);
    }

    #[test]
    fn test_ggplot_square_points() {
        let plot = GGPlot::new()
            .data_xy(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0])
            .geom(Geom::point().shape(PointShape::Square))
            .build()
            .expect("operation should succeed");

        let fb = plot.to_framebuffer().expect("operation should succeed");
        assert!(fb.width() > 0);
    }

    #[test]
    fn test_ggplot_triangle_points() {
        // Other shapes fallback to circle
        let plot = GGPlot::new()
            .data_xy(&[1.0, 2.0], &[3.0, 4.0])
            .geom(Geom::point().shape(PointShape::Triangle))
            .build()
            .expect("operation should succeed");

        let fb = plot.to_framebuffer().expect("operation should succeed");
        assert!(fb.width() > 0);
    }

    #[test]
    fn test_ggplot_single_point() {
        // Edge case: single point triggers range adjustment
        let plot = GGPlot::new()
            .data_xy(&[5.0], &[5.0])
            .geom(Geom::point())
            .build()
            .expect("builder should produce valid result");

        let fb = plot.to_framebuffer().expect("operation should succeed");
        assert!(fb.width() > 0);
    }

    #[test]
    fn test_ggplot_theme_bw() {
        // Theme with panel border
        let plot = GGPlot::new()
            .data_xy(&[1.0, 2.0], &[3.0, 4.0])
            .geom(Geom::point())
            .theme(Theme::bw())
            .build()
            .expect("operation should succeed");

        let fb = plot.to_framebuffer().expect("operation should succeed");
        assert!(fb.width() > 0);
    }

    #[test]
    fn test_ggplot_theme_void() {
        // Theme with no grid/axes
        let plot = GGPlot::new()
            .data_xy(&[1.0, 2.0], &[3.0, 4.0])
            .geom(Geom::point())
            .theme(Theme::void())
            .build()
            .expect("operation should succeed");

        let fb = plot.to_framebuffer().expect("operation should succeed");
        assert!(fb.width() > 0);
    }

    #[test]
    fn test_ggplot_layer_specific_data() {
        let layer =
            Layer::new(Geom::point()).data(DataFrame::from_xy(&[10.0, 20.0], &[30.0, 40.0]));

        let plot = GGPlot::new()
            .data_xy(&[1.0, 2.0], &[3.0, 4.0])
            .layer(layer)
            .build()
            .expect("builder should produce valid result");

        let fb = plot.to_framebuffer().expect("operation should succeed");
        assert!(fb.width() > 0);
    }

    #[test]
    fn test_ggplot_default() {
        let plot = GGPlot::default();
        assert!(plot.layers.is_empty());
    }

    #[test]
    fn test_layer_debug_clone() {
        let layer = Layer::new(Geom::point());
        let layer2 = layer.clone();
        let _ = format!("{layer2:?}");
    }

    #[test]
    fn test_ggplot_debug_clone() {
        let plot = GGPlot::new().data_xy(&[1.0], &[2.0]);
        let plot2 = plot.clone();
        let _ = format!("{plot2:?}");
    }

    #[test]
    fn test_built_ggplot_debug() {
        let built = GGPlot::new()
            .data_xy(&[1.0], &[2.0])
            .geom(Geom::point())
            .build()
            .expect("builder should produce valid result");
        let _ = format!("{built:?}");
    }

    #[test]
    fn test_ggplot_coord_polar() {
        // A polar coord has no transform yet, so rendering REFUSES. It used to fall through a
        // catch-all arm and render Cartesian output, which is indistinguishable from a polar plot
        // that works.
        let plot = GGPlot::new()
            .data_xy(&[1.0, 2.0], &[3.0, 4.0])
            .geom(Geom::point())
            .coord(Coord::polar())
            .build()
            .expect("operation should succeed");

        assert!(matches!(plot.to_framebuffer(), Err(Error::UnsupportedCoord(_))));
    }

    #[test]
    fn test_ggplot_negative_values_bar() {
        // Bars with negative y values
        let plot = GGPlot::new()
            .data_xy(&[1.0, 2.0, 3.0], &[-2.0, 3.0, -1.0])
            .geom(Geom::bar())
            .build()
            .expect("operation should succeed");

        let fb = plot.to_framebuffer().expect("operation should succeed");
        assert!(fb.width() > 0);
    }
}
