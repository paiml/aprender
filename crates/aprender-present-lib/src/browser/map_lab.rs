//! Browser map lab (APR-MAP-001 MAP-8, #7763): one live lens column painted on a canvas.
//!
//! Thin wasm glue only. `presentar_core::map::LiveColumns` mirrors the columns, `Layers` counts
//! the renders, and `paint_cells` builds the draw commands. This module binds them to a canvas
//! and repaints through the existing Canvas 2D renderer, and only when the lens render count
//! rose. Every error is a JS string.

use presentar_core::map::{
    grid_cells, hash_values, paint_cells, Camera2D, Layers, LensId, LiveColumns, MapError, Outcome,
};
use presentar_core::Rect;
use wasm_bindgen::prelude::*;
use wasm_bindgen::JsCast;
use web_sys::HtmlCanvasElement;

use super::canvas2d::Canvas2DRenderer;

/// Cells per row of the lab grid.
const COLS: usize = 32;
/// Side of one cell in canvas pixels.
const CELL_PX: u32 = 8;
/// Ramp domain. Values outside it clamp to the ends.
const RAMP_MIN: f32 = 0.0;
const RAMP_MAX: f32 = 1.0;

fn js_err(e: MapError) -> JsValue {
    JsValue::from_str(&e.to_string())
}

/// Lab state: the canvas, its renderer, the scheduler, the column mirror and the cell rectangles.
#[wasm_bindgen]
pub struct MapLab {
    canvas: HtmlCanvasElement,
    renderer: Canvas2DRenderer,
    layers: Layers,
    live: LiveColumns,
    cells: Vec<Rect>,
    active: LensId,
}

#[wasm_bindgen]
impl MapLab {
    /// Binds the lab to the canvas `canvas_id`, sized to hold `cells` cells, with `active_lens`
    /// as the lens that paints. Nothing is painted until a lens is registered.
    ///
    /// # Errors
    ///
    /// A JS error when the element is missing or is not a canvas, when the 2d context is not
    /// available, or when the grid refuses the cell count.
    #[wasm_bindgen(constructor)]
    pub fn new(canvas_id: &str, cells: u32, active_lens: u32) -> Result<MapLab, JsValue> {
        let document = web_sys::window()
            .and_then(|w| w.document())
            .ok_or_else(|| JsValue::from_str("no document"))?;
        let canvas = document
            .get_element_by_id(canvas_id)
            .ok_or_else(|| JsValue::from_str(&format!("no element `{canvas_id}`")))?
            .dyn_into::<HtmlCanvasElement>()
            .map_err(|_| JsValue::from_str(&format!("`{canvas_id}` is not a canvas")))?;
        let grid = grid_cells(cells as usize, COLS, CELL_PX as f32).map_err(js_err)?;
        let rows = grid.len().div_ceil(COLS).max(1);
        let width = COLS as u32 * CELL_PX;
        let height = rows as u32 * CELL_PX;
        canvas.set_width(width);
        canvas.set_height(height);
        let renderer = Canvas2DRenderer::new(canvas.clone()).map_err(|e| JsValue::from_str(&e))?;
        let camera = Camera2D::new((0.0, 0.0), 1.0, (f64::from(width), f64::from(height)))
            .map_err(js_err)?;
        let (layers, _) = Layers::new(camera, Some(active_lens));
        Ok(MapLab {
            canvas,
            renderer,
            layers,
            live: LiveColumns::default(),
            cells: grid,
            active: active_lens,
        })
    }

    /// Registers `lens` with its full column at seq 0. Repaints when `lens` is the active lens.
    ///
    /// Returns the renders as `"lens,base,overlay"`.
    ///
    /// # Errors
    ///
    /// A JS error when the lens is already registered, the column length is not the cell count,
    /// or a value is not finite.
    pub fn register(&mut self, lens: u32, values: Vec<f32>) -> Result<String, JsValue> {
        if values.len() != self.cells.len() {
            return Err(js_err(MapError::LengthMismatch));
        }
        if values.iter().any(|v| !v.is_finite()) {
            return Err(js_err(MapError::NonFinite("value")));
        }
        self.live.register(lens, self.cells.len()).map_err(js_err)?;
        let hash = hash_values(&values);
        let out = self
            .live
            .apply_snapshot(&mut self.layers, lens, 0, values, hash)
            .map_err(js_err)?;
        self.after(out)
    }

    /// Applies one delta batch to `lens` at `seq`: `cells[i]` takes `values[i]`.
    ///
    /// Returns the renders as `"lens,base,overlay"`. The canvas is repainted only when the lens
    /// render count rose. An inactive lens renders nothing.
    ///
    /// # Errors
    ///
    /// A JS error when the parallel arrays differ in length, the lens is unknown, the seq does
    /// not follow the lens's last seq, a cell is out of range, or a value is not finite.
    pub fn apply_batch(
        &mut self,
        lens: u32,
        seq: u32,
        cells: Vec<u32>,
        values: Vec<f32>,
    ) -> Result<String, JsValue> {
        if cells.len() != values.len() {
            return Err(js_err(MapError::LengthMismatch));
        }
        let changes: Vec<(u32, f32)> = cells.into_iter().zip(values).collect();
        let out = self
            .live
            .apply_batch(&mut self.layers, lens, u64::from(seq), &changes)
            .map_err(js_err)?;
        self.after(out)
    }

    /// The canvas as a PNG data URL.
    ///
    /// # Errors
    ///
    /// A JS error when the browser refuses to encode the canvas.
    pub fn export_png(&self) -> Result<String, JsValue> {
        self.canvas.to_data_url()
    }
}

impl MapLab {
    /// Repaints when the lens layer rendered, then reports the renders as `"lens,base,overlay"`.
    fn after(&self, out: Outcome) -> Result<String, JsValue> {
        if out.renders.lens > 0 {
            self.repaint()?;
        }
        Ok(format!(
            "{},{},{}",
            out.renders.lens, out.renders.base, out.renders.overlay
        ))
    }

    /// Clears the canvas and paints every cell of the active lens through the Canvas 2D renderer.
    fn repaint(&self) -> Result<(), JsValue> {
        let values = self
            .live
            .values(self.active)
            .ok_or_else(|| js_err(MapError::UnknownLens(self.active)))?;
        let commands = paint_cells(&self.cells, values, RAMP_MIN, RAMP_MAX).map_err(js_err)?;
        self.renderer.clear();
        self.renderer.render(&commands);
        Ok(())
    }
}
