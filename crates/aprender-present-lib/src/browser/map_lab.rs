//! Browser map lab (APR-MAP-001 MAP-8, #7763; PMAT-7769): thin wasm glue. Listeners installed
//! here feed DOM events to `presentar_core::map::Interaction`, which owns camera, scheduler and
//! history policy. Every error is a JS string.

use std::cell::RefCell;
use std::collections::BTreeSet;
use std::rc::Rc;

use presentar_core::map::brush::{BrushMessage, BrushState};
use presentar_core::map::brush_scatter;
use presentar_core::map::dock_layout::dock_layout;
use presentar_core::map::interact::Report;
use presentar_core::map::urlstate::{self, Nav};
use presentar_core::map::{
    grid_cells, hash_values, paint_cells, Camera2D, EntityId, HexGrid, Interaction, LensId,
    LiveColumns, MapError, Outcome,
};
use presentar_core::{Rect, Store};
use wasm_bindgen::closure::Closure;
use wasm_bindgen::prelude::*;
use wasm_bindgen::JsCast;
use web_sys::{HtmlCanvasElement, KeyboardEvent, PointerEvent};

use super::canvas2d::Canvas2DRenderer;

/// Cells per row of the lab grid.
const COLS: usize = 32;
/// Side of one cell in canvas pixels.
const CELL_PX: u32 = 8;
/// Ramp domain. Values outside it clamp to the ends.
const RAMP_MIN: f32 = 0.0;
const RAMP_MAX: f32 = 1.0;
/// Controls this glue acts on. The page's `controls.txt` lists the same names.
const CONTROLS: [&str; 3] = ["help", "copy-link", "lens-switch"];
/// Canvas pixels of the scatter and of the legend.
const SCATTER_PX: (f64, f64) = (128.0, 128.0);
const LEGEND_PX: (f64, f64) = (256.0, 32.0);

fn js_err(e: MapError) -> JsValue {
    JsValue::from_str(&e.to_string())
}

/// The canvas `id`, sized to `px` canvas pixels.
fn canvas_named(id: &str, px: (f64, f64)) -> Result<HtmlCanvasElement, JsValue> {
    let document = web_sys::window()
        .and_then(|w| w.document())
        .ok_or_else(|| JsValue::from_str("no document"))?;
    let canvas = document
        .get_element_by_id(id)
        .ok_or_else(|| JsValue::from_str(&format!("no element `{id}`")))?
        .dyn_into::<HtmlCanvasElement>()
        .map_err(|_| JsValue::from_str(&format!("`{id}` is not a canvas")))?;
    canvas.set_width(px.0 as u32);
    canvas.set_height(px.1 as u32);
    Ok(canvas)
}

/// Ids as a comma-joined list.
fn join_ids<'a>(ids: impl IntoIterator<Item = &'a EntityId>) -> String {
    ids.into_iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(",")
}

/// Dock boxes for a `width` x `height` viewport, from `dock_layout`:
/// `[map_x0, map_y0, map_x1, map_y1, dock_x0, dock_y0, dock_x1, dock_y1]`.
///
/// # Errors
///
/// A JS error for a non-finite or non-positive size.
#[wasm_bindgen]
pub fn dock_boxes(width: f64, height: f64) -> Result<Vec<f64>, JsValue> {
    let (map, dock) = dock_layout(width, height).map_err(js_err)?;
    let (m0, m1, d0, d1) = (map.min(), map.max(), dock.min(), dock.max());
    Ok(vec![m0.0, m0.1, m1.0, m1.1, d0.0, d0.1, d1.0, d1.1])
}

/// The brushable panels: the scatter and the legend.
#[derive(Clone, Copy, PartialEq)]
enum Pane {
    Scatter,
    Legend,
}

/// One brushable panel's canvas and its renderer.
struct PaneCanvas {
    pane: Pane,
    canvas: HtmlCanvasElement,
    renderer: Canvas2DRenderer,
}

fn now_ms() -> u64 {
    web_sys::window()
        .and_then(|w| w.performance())
        .map_or(0, |p| p.now() as u64)
}

fn pointer_pos(pe: &PointerEvent) -> (f64, f64) {
    (f64::from(pe.client_x()), f64::from(pe.client_y()))
}

/// `base,lens,overlay,nav` for one report. `nav` is `none`, `push` or `replace`.
fn fmt_report(rep: &Report) -> String {
    let nav = match rep.nav {
        Nav::Nothing => "none",
        Nav::Push(_) => "push",
        Nav::Replace(_) => "replace",
    };
    format!(
        "{},{},{},{}",
        rep.renders.base, rep.renders.lens, rep.renders.overlay, nav
    )
}

/// Lab state, shared with the listeners: the canvas, the renderer, the interaction, the column
/// mirror, the cell rectangles, the gesture state and the observable counters.
struct Lab {
    canvas: HtmlCanvasElement,
    renderer: Canvas2DRenderer,
    interaction: Interaction,
    live: LiveColumns,
    cells: Vec<Rect>,
    lenses: Vec<LensId>,
    pointers: Vec<(i32, (f64, f64))>,
    drag: Option<(f64, f64)>,
    pinch: Option<[(f64, f64); 2]>,
    copied: String,
    last: String,
    repaints: u32,
    pushes: u32,
    panes: Vec<PaneCanvas>,
    brush: Store<BrushState>,
    pane_drag: Option<(Pane, (f64, f64))>,
}

/// Browser lab handle. `attach` and `attach_control` install the listeners.
#[wasm_bindgen]
pub struct MapLab {
    lab: Rc<RefCell<Lab>>,
    closures: Vec<Closure<dyn FnMut(web_sys::Event)>>,
}

#[wasm_bindgen]
impl MapLab {
    /// Binds the canvas `canvas_id` to a grid of `cells` cells; `active_lens` paints.
    ///
    /// # Errors
    ///
    /// A JS error for a missing or non-canvas element, no 2d context, or a refused cell count.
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
        let hex = HexGrid::map_default(1.0).map_err(js_err)?;
        let (interaction, _) = Interaction::new(hex, camera, Some(active_lens));
        let lab = Lab {
            canvas,
            renderer,
            interaction,
            live: LiveColumns::default(),
            cells: grid,
            lenses: Vec::new(),
            pointers: Vec::new(),
            drag: None,
            pinch: None,
            copied: String::new(),
            last: String::new(),
            repaints: 0,
            pushes: 0,
            panes: Vec::new(),
            brush: Store::new(BrushState::default()),
            pane_drag: None,
        };
        Ok(MapLab {
            lab: Rc::new(RefCell::new(lab)),
            closures: Vec::new(),
        })
    }

    /// Registers `lens` with its full column at seq 0; returns `"lens,base,overlay"` renders.
    ///
    /// # Errors
    ///
    /// A JS error for a duplicate lens, a wrong column length, or a non-finite value.
    pub fn register(&mut self, lens: u32, values: Vec<f32>) -> Result<String, JsValue> {
        self.lab.borrow_mut().register(lens, values)
    }

    /// Applies one delta batch at `seq`: `cells[i]` takes `values[i]`. Returns the renders.
    ///
    /// # Errors
    ///
    /// A JS error for mismatched arrays, an unknown lens, a non-consecutive seq, or a bad cell.
    pub fn apply_batch(
        &mut self,
        lens: u32,
        seq: u32,
        cells: Vec<u32>,
        values: Vec<f32>,
    ) -> Result<String, JsValue> {
        self.lab.borrow_mut().apply_batch(lens, seq, cells, values)
    }

    /// Installs the canvas pointer and key listeners.
    ///
    /// # Errors
    ///
    /// A JS error when the browser refuses a listener.
    pub fn attach(&mut self) -> Result<(), JsValue> {
        let canvas = self.lab.borrow().canvas.clone();
        let target: &web_sys::EventTarget = canvas.as_ref();
        self.bind(target, "pointerdown", Lab::pointer_down)?;
        self.bind(target, "pointermove", Lab::pointer_move)?;
        self.bind(target, "pointerup", Lab::pointer_up)?;
        self.bind(target, "pointercancel", Lab::pointer_up)?;
        self.bind(target, "keydown", Lab::key_down)
    }

    /// Installs a click listener on a control whose `data-control` this glue acts on.
    /// Returns `false` and installs nothing otherwise.
    ///
    /// # Errors
    ///
    /// A JS error when the browser refuses the listener.
    pub fn attach_control(&mut self, el: web_sys::Element) -> Result<bool, JsValue> {
        let Some(name) = el.get_attribute("data-control") else {
            return Ok(false);
        };
        if !CONTROLS.contains(&name.as_str()) {
            return Ok(false);
        }
        let target: &web_sys::EventTarget = el.as_ref();
        self.bind(target, "click", move |lab, _ev| lab.control(&name))?;
        Ok(true)
    }

    /// Whether the help overlay is shown.
    pub fn help_visible(&self) -> bool {
        self.lab.borrow().interaction.help_visible()
    }

    /// The lens that paints, or nothing when none is active.
    pub fn active_lens(&self) -> Option<u32> {
        self.lab.borrow().interaction.active_lens()
    }

    /// Current camera scale.
    pub fn camera_scale(&self) -> f64 {
        self.lab.borrow().interaction.camera().scale()
    }

    /// Canvas repaints so far.
    pub fn repaints(&self) -> u32 {
        self.lab.borrow().repaints
    }

    /// History entries pushed so far.
    pub fn push_count(&self) -> u32 {
        self.lab.borrow().pushes
    }

    /// The last report as `base,lens,overlay,nav`, or the error text.
    pub fn last_report(&self) -> String {
        self.lab.borrow().last.clone()
    }

    /// The link the copy-link control last built.
    pub fn copied_link(&self) -> String {
        self.lab.borrow().copied.clone()
    }

    /// True when `hash` decodes to the current camera and selection.
    ///
    /// # Errors
    ///
    /// A JS error when the hash does not decode.
    pub fn hash_matches(&self, hash: &str) -> Result<bool, JsValue> {
        self.lab
            .borrow()
            .interaction
            .hash_matches(hash)
            .map_err(js_err)
    }

    /// The canvas as a PNG data URL.
    ///
    /// # Errors
    ///
    /// A JS error when the browser refuses to encode the canvas.
    pub fn export_png(&self) -> Result<String, JsValue> {
        self.lab.borrow().canvas.to_data_url()
    }

    /// Installs the scatter and legend canvases. A pointer drag on the scatter brushes the map
    /// selection; a drag on the legend sets the scatter highlight.
    ///
    /// # Errors
    ///
    /// A JS error for a missing or non-canvas element, no 2d context, or a refused listener.
    pub fn attach_brush(&mut self, scatter_id: &str, legend_id: &str) -> Result<(), JsValue> {
        let scatter = canvas_named(scatter_id, SCATTER_PX)?;
        let legend = canvas_named(legend_id, LEGEND_PX)?;
        self.lab.borrow_mut().panes = vec![
            PaneCanvas {
                pane: Pane::Scatter,
                canvas: scatter.clone(),
                renderer: Canvas2DRenderer::new(scatter.clone())
                    .map_err(|e| JsValue::from_str(&e))?,
            },
            PaneCanvas {
                pane: Pane::Legend,
                canvas: legend.clone(),
                renderer: Canvas2DRenderer::new(legend.clone())
                    .map_err(|e| JsValue::from_str(&e))?,
            },
        ];
        let target: &web_sys::EventTarget = scatter.as_ref();
        self.bind(target, "pointerdown", |lab, ev| {
            lab.pane_down(Pane::Scatter, ev)
        })?;
        self.bind(target, "pointerup", |lab, ev| {
            lab.pane_up(Pane::Scatter, ev)
        })?;
        let target: &web_sys::EventTarget = legend.as_ref();
        self.bind(target, "pointerdown", |lab, ev| {
            lab.pane_down(Pane::Legend, ev)
        })?;
        self.bind(target, "pointerup", |lab, ev| lab.pane_up(Pane::Legend, ev))?;
        self.lab.borrow_mut().paint_panes()
    }

    /// Brushed map cells, as a comma-joined list of ids.
    pub fn brushed_ids(&self) -> String {
        join_ids(self.lab.borrow().interaction.brushed())
    }

    /// The scatter highlight as `lo,hi`, or `none` before the legend is brushed.
    pub fn highlight(&self) -> String {
        match self.lab.borrow().brush.state().highlight() {
            Some((lo, hi)) => format!("{lo},{hi}"),
            None => "none".to_owned(),
        }
    }

    /// Scatter points inside the highlight, as a comma-joined list of ids.
    ///
    /// # Errors
    ///
    /// A JS error when the highlight range does not validate.
    pub fn scatter_lit(&self) -> Result<String, JsValue> {
        let lit = self.lab.borrow().lit_ids().map_err(js_err)?;
        Ok(join_ids(&lit))
    }

    /// The registered values of `lens`, one per cell.
    ///
    /// # Errors
    ///
    /// A JS error when the lens is not registered.
    pub fn lens_values(&self, lens: u32) -> Result<Vec<f32>, JsValue> {
        self.lab
            .borrow()
            .live
            .values(lens)
            .map(<[f32]>::to_vec)
            .ok_or_else(|| js_err(MapError::UnknownLens(lens)))
    }

    /// The lens `hash` names, or nothing when it names none.
    ///
    /// # Errors
    ///
    /// A JS error when the hash does not decode.
    pub fn hash_lens(&self, hash: &str) -> Result<Option<u32>, JsValue> {
        Ok(urlstate::decode(hash).map_err(js_err)?.lens())
    }
}

impl MapLab {
    /// Adds a listener for `kind`, kept alive by this handle. A handler error becomes `last`.
    fn bind<F>(
        &mut self,
        target: &web_sys::EventTarget,
        kind: &str,
        mut f: F,
    ) -> Result<(), JsValue>
    where
        F: FnMut(&mut Lab, &web_sys::Event) -> Result<(), JsValue> + 'static,
    {
        let state = Rc::clone(&self.lab);
        let closure = Closure::wrap(Box::new(move |ev: web_sys::Event| {
            if let Ok(mut lab) = state.try_borrow_mut() {
                if let Err(e) = f(&mut *lab, &ev) {
                    lab.last = e.as_string().unwrap_or_default();
                }
            }
        }) as Box<dyn FnMut(web_sys::Event)>);
        target.add_event_listener_with_callback(kind, closure.as_ref().unchecked_ref())?;
        self.closures.push(closure);
        Ok(())
    }
}

impl Lab {
    fn register(&mut self, lens: u32, values: Vec<f32>) -> Result<String, JsValue> {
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
            .apply_snapshot(self.interaction.layers_mut(), lens, 0, values, hash)
            .map_err(js_err)?;
        self.lenses.push(lens);
        self.after(out)
    }

    fn apply_batch(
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
            .apply_batch(
                self.interaction.layers_mut(),
                lens,
                u64::from(seq),
                &changes,
            )
            .map_err(js_err)?;
        self.after(out)
    }

    /// Repaints when the lens layer rendered; reports the renders.
    fn after(&mut self, out: Outcome) -> Result<String, JsValue> {
        if out.renders.lens > 0 {
            self.repaint()?;
        }
        Ok(format!(
            "{},{},{}",
            out.renders.lens, out.renders.base, out.renders.overlay
        ))
    }

    /// Clears the canvas and paints the active lens; counts one repaint.
    fn repaint(&mut self) -> Result<(), JsValue> {
        let Some(active) = self.interaction.active_lens() else {
            return Ok(());
        };
        let values = self
            .live
            .values(active)
            .ok_or_else(|| js_err(MapError::UnknownLens(active)))?;
        let commands = paint_cells(&self.cells, values, RAMP_MIN, RAMP_MAX).map_err(js_err)?;
        self.renderer.clear();
        self.renderer.render(&commands);
        self.repaints += 1;
        Ok(())
    }

    /// Records a report, writes its history entry, and repaints on a lens render.
    fn settle(&mut self, rep: Result<Report, MapError>) -> Result<(), JsValue> {
        let rep = rep.map_err(js_err)?;
        self.last = fmt_report(&rep);
        self.write_nav(&rep.nav)?;
        if rep.renders.lens > 0 {
            self.repaint()?;
        }
        Ok(())
    }

    /// Writes the debounced camera history entry when due.
    fn poll(&mut self) -> Result<(), JsValue> {
        let nav = self.interaction.poll_history(now_ms()).map_err(js_err)?;
        self.write_nav(&nav)
    }

    /// `pushState` for a push, `replaceState` for a replace.
    fn write_nav(&mut self, nav: &Nav) -> Result<(), JsValue> {
        let (hash, push) = match nav {
            Nav::Nothing => return Ok(()),
            Nav::Push(hash) => (hash, true),
            Nav::Replace(hash) => (hash, false),
        };
        let history = web_sys::window()
            .ok_or_else(|| JsValue::from_str("no window"))?
            .history()?;
        let url = format!("#{hash}");
        if push {
            history.push_state_with_url(&JsValue::NULL, "", Some(url.as_str()))?;
            self.pushes += 1;
        } else {
            history.replace_state_with_url(&JsValue::NULL, "", Some(url.as_str()))?;
        }
        Ok(())
    }

    /// One pointer starts a drag; two start a pinch.
    fn start_gesture(&mut self) {
        self.drag = None;
        self.pinch = None;
        match self.pointers.as_slice() {
            [(_, p)] => self.drag = Some(*p),
            [(_, a), (_, b)] => self.pinch = Some([*a, *b]),
            _ => {}
        }
    }

    fn pointer_down(&mut self, ev: &web_sys::Event) -> Result<(), JsValue> {
        let pe: &PointerEvent = ev.unchecked_ref();
        let id = pe.pointer_id();
        self.pointers.retain(|(i, _)| *i != id);
        self.pointers.push((id, pointer_pos(pe)));
        self.start_gesture();
        self.poll()
    }

    fn pointer_move(&mut self, ev: &web_sys::Event) -> Result<(), JsValue> {
        let pe: &PointerEvent = ev.unchecked_ref();
        let id = pe.pointer_id();
        let pos = pointer_pos(pe);
        if let Some(slot) = self.pointers.iter_mut().find(|(i, _)| *i == id) {
            slot.1 = pos;
        }
        match (self.drag, self.pinch) {
            (Some(prev), _) => {
                let rep = self.interaction.drag(prev, pos, now_ms());
                self.drag = Some(pos);
                self.settle(rep)?;
            }
            (None, Some(prev)) if self.pointers.len() == 2 => {
                let next = [self.pointers[0].1, self.pointers[1].1];
                let rep = self.interaction.pinch(prev, next, now_ms());
                self.pinch = Some(next);
                self.settle(rep)?;
            }
            _ => {}
        }
        self.poll()
    }

    fn pointer_up(&mut self, ev: &web_sys::Event) -> Result<(), JsValue> {
        let pe: &PointerEvent = ev.unchecked_ref();
        let id = pe.pointer_id();
        self.pointers.retain(|(i, _)| *i != id);
        self.start_gesture();
        self.poll()
    }

    fn key_down(&mut self, ev: &web_sys::Event) -> Result<(), JsValue> {
        let key = ev.unchecked_ref::<KeyboardEvent>().key();
        self.poll()?;
        let rep = self.interaction.key(&key, now_ms());
        self.settle(rep)
    }

    fn control(&mut self, name: &str) -> Result<(), JsValue> {
        match name {
            "help" => {
                let rep = self.interaction.toggle_help();
                self.settle(rep)
            }
            "copy-link" => self.copy_link(),
            "lens-switch" => match self.next_lens() {
                Some(lens) => {
                    let rep = self.interaction.switch_lens(lens, now_ms());
                    self.settle(rep)
                }
                None => Ok(()),
            },
            _ => Ok(()),
        }
    }

    /// Builds the link on the page's address and keeps it.
    fn copy_link(&mut self) -> Result<(), JsValue> {
        let base = web_sys::window()
            .and_then(|w| w.location().href().ok())
            .unwrap_or_default();
        self.copied = self.interaction.copy_link(&base).map_err(js_err)?;
        Ok(())
    }

    /// The next registered lens after the active one, wrapping.
    fn next_lens(&self) -> Option<LensId> {
        let current = self.interaction.active_lens()?;
        let at = self.lenses.iter().position(|&l| l == current)?;
        self.lenses.get((at + 1) % self.lenses.len()).copied()
    }

    /// The active lens values (x) and the next registered lens values (y), one per cell.
    /// Empty when a lens is missing.
    fn scatter_values(&self) -> (Vec<f32>, Vec<f32>) {
        let active = self.interaction.active_lens();
        let column = |lens: Option<LensId>| {
            lens.and_then(|l| self.live.values(l))
                .map(<[f32]>::to_vec)
                .unwrap_or_default()
        };
        let other = self.lenses.iter().copied().find(|&l| Some(l) != active);
        (column(active), column(other))
    }

    /// Cells whose active value lies in the scatter highlight.
    fn lit_ids(&self) -> Result<BTreeSet<EntityId>, MapError> {
        match self.brush.state().highlight() {
            Some((lo, hi)) => brush_scatter::range_cells(&self.scatter_values().0, lo, hi),
            None => Ok(BTreeSet::new()),
        }
    }

    /// Paints the scatter (lit inside the highlight) and the legend histogram of the active lens.
    fn paint_panes(&mut self) -> Result<(), JsValue> {
        let (xs, ys) = self.scatter_values();
        if xs.is_empty() {
            return Ok(());
        }
        let lit = self.lit_ids().map_err(js_err)?;
        let scatter =
            brush_scatter::scatter_commands(&xs, &ys, SCATTER_PX, &lit).map_err(js_err)?;
        let legend = brush_scatter::legend_commands(&xs, LEGEND_PX).map_err(js_err)?;
        for pane in &mut self.panes {
            let commands = match pane.pane {
                Pane::Scatter => &scatter,
                Pane::Legend => &legend,
            };
            pane.renderer.clear();
            pane.renderer.render(commands);
        }
        Ok(())
    }

    /// Canvas pixel of a pointer event, relative to the pane's canvas.
    fn pane_point(&self, pane: Pane, pe: &PointerEvent) -> Result<(f64, f64), JsValue> {
        let canvas = self
            .panes
            .iter()
            .find(|p| p.pane == pane)
            .map(|p| &p.canvas)
            .ok_or_else(|| JsValue::from_str("pane is not attached"))?;
        let rect = canvas.get_bounding_client_rect();
        let (x, y) = pointer_pos(pe);
        Ok((x - rect.left(), y - rect.top()))
    }

    fn pane_down(&mut self, pane: Pane, ev: &web_sys::Event) -> Result<(), JsValue> {
        let pe: &PointerEvent = ev.unchecked_ref();
        let at = self.pane_point(pane, pe)?;
        self.pane_drag = Some((pane, at));
        Ok(())
    }

    fn pane_up(&mut self, pane: Pane, ev: &web_sys::Event) -> Result<(), JsValue> {
        let pe: &PointerEvent = ev.unchecked_ref();
        let Some((start, from)) = self.pane_drag.take() else {
            return Ok(());
        };
        if start != pane {
            return Ok(());
        }
        let to = self.pane_point(pane, pe)?;
        match pane {
            Pane::Scatter => self.scatter_brush(from, to),
            Pane::Legend => self.legend_brush(from, to),
        }
    }

    /// Scatter drag: the cells in the box become the map selection, one dispatch and one overlay.
    fn scatter_brush(&mut self, from: (f64, f64), to: (f64, f64)) -> Result<(), JsValue> {
        let (xs, ys) = self.scatter_values();
        let cells = brush_scatter::rect_cells(&xs, &ys, SCATTER_PX, from, to).map_err(js_err)?;
        let _ = self.brush.dispatch(BrushMessage::Scatter(cells.clone()));
        let rep = self.interaction.brush(cells);
        self.settle(rep)?;
        self.paint_panes()
    }

    /// Legend drag: the value range under the drag becomes the scatter highlight.
    fn legend_brush(&mut self, from: (f64, f64), to: (f64, f64)) -> Result<(), JsValue> {
        let (lo, hi) = brush_scatter::legend_range(LEGEND_PX.0, from.0, to.0).map_err(js_err)?;
        let msg = BrushMessage::legend(lo, hi).map_err(js_err)?;
        let _ = self.brush.dispatch(msg);
        self.paint_panes()
    }
}
