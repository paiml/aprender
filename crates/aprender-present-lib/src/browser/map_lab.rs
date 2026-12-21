//! Browser map lab (APR-MAP-001 MAP-8, #7763): one live lens column painted on a canvas.
//!
//! Thin wasm glue only. `presentar_core::map::LiveColumns` mirrors the columns, `Layers` counts
//! the renders, and `paint_cells` builds the draw commands. This module binds them to a canvas
//! and repaints through the existing Canvas 2D renderer, and only when a layer rendered. Every error is a JS string.

use presentar_core::map::{
    grid_cells, hash_values, paint_cells, Camera2D, Event, Layers, LensId, LiveColumns, MapError,
    Outcome,
};
use presentar_core::scene3d::ProjectedNode3d;
use presentar_core::Rect;
use std::cell::Cell;
use wasm_bindgen::prelude::*;
use wasm_bindgen::JsCast;
use web_sys::HtmlCanvasElement;

use super::canvas2d::Canvas2DRenderer;
use super::scene3d::{Scene3dBackend, Scene3dRenderEdge, Scene3dRenderNode};
use super::webgpu_3d::try_init_webgpu;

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
    cache_canvas: HtmlCanvasElement,
    renderer: Canvas2DRenderer,
    layers: Layers,
    live: LiveColumns,
    cells: Vec<Rect>,
    active: LensId,
    /// Pan accumulated since the cache was last refilled; the cache is blitted at this offset.
    pan_offset: Cell<(f64, f64)>,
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
        Self::new_with_cols(canvas_id, cells, COLS as u32, CELL_PX, active_lens)
    }

    /// Binds the lab to `canvas_id` with an explicit column count and cell pixel size.
    ///
    /// # Errors
    ///
    /// A JS error when the element is missing or is not a canvas, when the 2d context is not
    /// available, or when the grid refuses the cell count.
    pub fn new_with_cols(
        canvas_id: &str,
        cells: u32,
        cols: u32,
        cell_px: u32,
        active_lens: u32,
    ) -> Result<MapLab, JsValue> {
        let document = web_sys::window()
            .and_then(|w| w.document())
            .ok_or_else(|| JsValue::from_str("no document"))?;
        let canvas = document
            .get_element_by_id(canvas_id)
            .ok_or_else(|| JsValue::from_str(&format!("no element `{canvas_id}`")))?
            .dyn_into::<HtmlCanvasElement>()
            .map_err(|_| JsValue::from_str(&format!("`{canvas_id}` is not a canvas")))?;
        let cache_canvas = document
            .create_element("canvas")
            .map_err(|e| JsValue::from_str(&format!("create cache canvas: {e:?}")))?
            .dyn_into::<HtmlCanvasElement>()
            .map_err(|_| JsValue::from_str("cache element is not a canvas"))?;
        let cols_usize = cols as usize;
        let grid = grid_cells(cells as usize, cols_usize, cell_px as f32).map_err(js_err)?;
        let rows = grid.len().div_ceil(cols_usize).max(1);
        let width = cols
            .checked_mul(cell_px)
            .ok_or_else(|| JsValue::from_str("canvas width overflows u32"))?;
        let height = u32::try_from(rows)
            .ok()
            .and_then(|r| r.checked_mul(cell_px))
            .ok_or_else(|| JsValue::from_str("canvas height overflows u32"))?;
        canvas.set_width(width);
        canvas.set_height(height);
        cache_canvas.set_width(width);
        cache_canvas.set_height(height);
        let renderer = Canvas2DRenderer::new(canvas.clone()).map_err(|e| JsValue::from_str(&e))?;
        let camera = Camera2D::new((0.0, 0.0), 1.0, (f64::from(width), f64::from(height)))
            .map_err(js_err)?;
        let (layers, _) = Layers::new(camera, Some(active_lens));
        Ok(MapLab {
            canvas,
            cache_canvas,
            renderer,
            layers,
            live: LiveColumns::default(),
            cells: grid,
            active: active_lens,
            pan_offset: Cell::new((0.0, 0.0)),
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
    /// Returns the renders as `"lens,base,overlay"`. The canvas is repainted only when a layer
    /// rendered. An inactive lens renders nothing.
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

    /// Pans the camera by `(dx_px, dy_px)` and blits from the cached canvas when no layer
    /// re-rendered. Returns `"lens,base,overlay"`.
    ///
    /// When any layer re-renders, the canvas is repainted from the fixed screen-space `cells`
    /// (the lab applies no camera transform to them), so it snaps to the unpanned frame and the
    /// blit offset resets to zero. That snap is intended: the lab times repaint cost, not scrolling.
    ///
    /// # Errors
    ///
    /// A JS error when the pan fails or the 2d context is unavailable.
    pub fn pan_blit(&mut self, dx_px: f64, dy_px: f64) -> Result<String, JsValue> {
        let out = self
            .layers
            .handle(Event::Pan { dx_px, dy_px })
            .map_err(js_err)?;
        if out.renders.total() == 0 {
            let (ox, oy) = self.pan_offset.get();
            let offset = (ox + dx_px, oy + dy_px);
            let ctx = self.context_of(&self.canvas)?;
            ctx.clear_rect(
                0.0,
                0.0,
                f64::from(self.canvas.width()),
                f64::from(self.canvas.height()),
            );
            ctx.draw_image_with_html_canvas_element(&self.cache_canvas, offset.0, offset.1)
                .map_err(|e| JsValue::from_str(&format!("blit: {e:?}")))?;
            // Advance only after the blit succeeded. A failed draw leaves the canvas cleared and the
            // offset unchanged; the JS call errors and the lab is repainted by the next render.
            self.pan_offset.set(offset);
        }
        self.after(out)
    }

    /// Performs one full repaint of every cell with the ACTIVE lens's values (the same path
    /// `lens_render` uses; the lab has no separate base-only paint), then refills the pan cache.
    ///
    /// # Errors
    ///
    /// A JS error when painting fails.
    pub fn base_render(&self) -> Result<(), JsValue> {
        self.repaint()
    }

    /// Switches the active lens to `lens` and repaints. Returns `"lens,base,overlay"`.
    ///
    /// # Errors
    ///
    /// A JS error when the lens switch or repaint fails.
    pub fn lens_render(&mut self, lens: u32) -> Result<String, JsValue> {
        // Refuse an unregistered lens before anything changes, so the lab stays usable.
        if self.live.values(lens).is_none() {
            return Err(js_err(MapError::UnknownLens(lens)));
        }
        let out = self
            .layers
            .handle(Event::LensSwitch(lens))
            .map_err(js_err)?;
        self.active = lens;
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
    /// Repaints when any layer rendered (a pan that uncovers only base or overlay still leaves
    /// the cache and canvas stale), then reports the renders as `"lens,base,overlay"`.
    fn after(&self, out: Outcome) -> Result<String, JsValue> {
        if out.renders.total() > 0 {
            self.repaint()?;
        }
        Ok(format!(
            "{},{},{}",
            out.renders.lens, out.renders.base, out.renders.overlay
        ))
    }

    /// Clears the canvas and paints every cell of the active lens through the Canvas 2D renderer,
    /// then copies the result into the cache that `pan_blit` draws from.
    fn repaint(&self) -> Result<(), JsValue> {
        let values = self
            .live
            .values(self.active)
            .ok_or_else(|| js_err(MapError::UnknownLens(self.active)))?;
        let commands = paint_cells(&self.cells, values, RAMP_MIN, RAMP_MAX).map_err(js_err)?;
        self.renderer.clear();
        self.renderer.render(&commands);
        self.copy_to_cache()
    }

    /// Replaces the cache contents with the current canvas pixels and resets the pan offset,
    /// since the cache now matches the canvas at zero offset.
    fn copy_to_cache(&self) -> Result<(), JsValue> {
        let ctx = self.context_of(&self.cache_canvas)?;
        let (w, h) = (
            f64::from(self.cache_canvas.width()),
            f64::from(self.cache_canvas.height()),
        );
        ctx.clear_rect(0.0, 0.0, w, h);
        ctx.draw_image_with_html_canvas_element(&self.canvas, 0.0, 0.0)
            .map_err(|e| JsValue::from_str(&format!("cache copy: {e:?}")))?;
        // Reset only once the cache holds the new frame; on failure the old offset still matches the old cache.
        self.pan_offset.set((0.0, 0.0));
        Ok(())
    }

    /// Initializes `Scene3dBackend` on `canvas_id`, renders a 2-node/1-edge frame, and returns
    /// the active backend tooltip.
    pub fn probe_scene3d(&self, canvas_id: &str) -> Result<String, JsValue> {
        let canvas = lookup_canvas(canvas_id)?;
        let backend = Scene3dBackend::init(&canvas)
            .ok_or_else(|| JsValue::from_str("Scene3dBackend::init returned None"))?;
        let (projected, nodes, edges) = sample_scene3d();
        backend.draw_frame(
            canvas.width() as f32,
            canvas.height() as f32,
            &projected,
            &nodes,
            &edges,
        );
        Ok(backend.capability_tooltip().to_string())
    }

    /// Exercises `webgpu_3d::try_init_webgpu` on `canvas_id` and draws a 2-node/1-edge frame when
    /// a WebGPU adapter is available.
    pub async fn probe_webgpu3d(&self, canvas_id: &str) -> Result<String, JsValue> {
        let canvas = lookup_canvas(canvas_id)?;
        match try_init_webgpu(&canvas).await {
            Some(state) => {
                let (projected, nodes, edges) = sample_scene3d();
                state.draw_frame(
                    canvas.width() as f32,
                    canvas.height() as f32,
                    &projected,
                    &nodes,
                    &edges,
                );
                Ok("webgpu:rendered".to_string())
            }
            None => Ok("webgpu:unavailable".to_string()),
        }
    }

    /// The 2d context of `canvas`.
    fn context_of(
        &self,
        canvas: &HtmlCanvasElement,
    ) -> Result<web_sys::CanvasRenderingContext2d, JsValue> {
        canvas
            .get_context("2d")
            .map_err(|e| JsValue::from_str(&format!("2d context: {e:?}")))?
            .ok_or_else(|| JsValue::from_str("no 2d context"))?
            .dyn_into::<web_sys::CanvasRenderingContext2d>()
            .map_err(|_| JsValue::from_str("not a CanvasRenderingContext2d"))
    }
}

fn lookup_canvas(canvas_id: &str) -> Result<HtmlCanvasElement, JsValue> {
    web_sys::window()
        .and_then(|w| w.document())
        .ok_or_else(|| JsValue::from_str("no document"))?
        .get_element_by_id(canvas_id)
        .ok_or_else(|| JsValue::from_str(&format!("canvas '{canvas_id}' not found")))?
        .dyn_into::<HtmlCanvasElement>()
        .map_err(|_| JsValue::from_str("element is not a canvas"))
}

fn sample_scene3d() -> (
    Vec<ProjectedNode3d>,
    Vec<Scene3dRenderNode>,
    Vec<Scene3dRenderEdge>,
) {
    let projected = vec![
        ProjectedNode3d {
            idx: 0,
            sx: 16.0,
            sy: 32.0,
            cam_z: 4.0,
            radius_px: 6.0,
        },
        ProjectedNode3d {
            idx: 1,
            sx: 48.0,
            sy: 32.0,
            cam_z: 5.0,
            radius_px: 6.0,
        },
    ];
    let nodes = vec![
        Scene3dRenderNode {
            rgb: (0.2, 0.8, 1.0),
            selected: true,
            highlighted: false,
            dimmed: false,
        },
        Scene3dRenderNode {
            rgb: (0.9, 0.5, 0.2),
            selected: false,
            highlighted: true,
            dimmed: false,
        },
    ];
    let edges = vec![Scene3dRenderEdge {
        from_idx: 0,
        to_idx: 1,
        rgba: (0.6, 0.8, 1.0, 0.9),
    }];
    (projected, nodes, edges)
}
