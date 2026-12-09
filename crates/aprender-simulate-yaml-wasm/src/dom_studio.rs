//! Zero-hand-written-JS DOM Studio binder for `aprender-simulate-yaml-wasm`.
//!
//! Uses non-generic `StudioAction` / `AttrKind` dispatch (avoiding closure
//! monomorphization bloat) and feature-gates 2D/3D camera & gizmo paths so
//! `sim-yaml-2d` (`<= 45 KB` gz) and `sim-yaml-3d` (`<= 65 KB` gz) stay ultra-lean.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use wasm_bindgen::closure::Closure;
use wasm_bindgen::prelude::*;
use wasm_bindgen::JsCast;
use web_sys::{
    Blob, BlobPropertyBag, Document, Element, Event, HtmlAnchorElement, HtmlCanvasElement,
    HtmlElement, HtmlInputElement, HtmlSelectElement, KeyboardEvent, PointerEvent, Url, WheelEvent,
    Window,
};

use crate::adapter::{ContractStatus, SimYamlStudioEngine, StudioEngine};
use crate::gizmo::{
    EditTarget, GizmoAxis, GizmoMode, InteractionMode, Transform3D, UndoEntry, UndoStack,
};
use crate::maya_camera::clamp_f64;
use crate::url_codec::{
    decode_hash, encode_hash, format_param_value, parse_decimal_f64, CameraState,
};

#[cfg(feature = "render-2d")]
use crate::canvas2d::Canvas2DRenderer;
#[cfg(feature = "render-2d")]
use crate::gizmo::{drag_2d, hit_test_2d};
#[cfg(feature = "render-2d")]
use crate::maya_camera::Camera2D;

#[cfg(feature = "render-3d")]
use crate::gizmo::{drag_3d, hit_test_3d};
#[cfg(feature = "render-3d")]
use crate::maya_camera::{Camera3D, OrthoView, Ray3D};
#[cfg(feature = "render-3d")]
use crate::webgl2::WebGl2Renderer;

enum ViewportRenderer {
    #[cfg(feature = "render-2d")]
    Canvas2D(Canvas2DRenderer),
    #[cfg(feature = "render-3d")]
    WebGl2(WebGl2Renderer),
    #[cfg(not(any(feature = "render-2d", feature = "render-3d")))]
    None,
}

#[derive(Clone, Copy)]
enum StudioAction {
    TogglePlay,
    Reset,
    Frame,
    SetInitial,
    Undo,
    Repair,
    CopyShare,
    DownloadYaml,
    Fullscreen,
}

#[derive(Clone, Copy)]
enum AttrKind {
    Mode,
    Gizmo,
    #[cfg(feature = "render-3d")]
    View,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum DragKind {
    #[cfg(feature = "render-3d")]
    Tumble,
    Pan,
    #[cfg(feature = "render-3d")]
    Dolly,
    /// 2D `Alt+RMB` zoom-around-cursor.
    #[cfg(feature = "render-2d")]
    Zoom,
    Gizmo,
}

struct DragState {
    kind: DragKind,
    last_x: f64,
    last_y: f64,
    #[cfg(feature = "render-2d")]
    start_world_2d: [f64; 2],
    #[cfg(feature = "render-3d")]
    start_ray_3d: Option<Ray3D>,
    start_tf: Transform3D,
    cur_tf: Transform3D,
    edit_target: EditTarget,
    entity_id: String,
    axis: GizmoAxis,
}

struct StudioState {
    window: Window,
    document: Document,
    root: Element,
    canvas: HtmlCanvasElement,
    engine: SimYamlStudioEngine,
    renderer: ViewportRenderer,
    playing: bool,
    speed_scale: f64,
    #[cfg(feature = "render-2d")]
    cam_2d: Camera2D,
    #[cfg(feature = "render-3d")]
    cam_3d: Camera3D,
    is_3d: bool,
    interaction_mode: InteractionMode,
    gizmo_mode: GizmoMode,
    active_axis: GizmoAxis,
    selected_id: Option<String>,
    undo_stack: UndoStack,
    drag: Option<DragState>,
    last_hash_sync_ms: f64,
    /// A throttled hash write was skipped; `render_frame` flushes it.
    hash_dirty: bool,
    /// Identity used to route window-level hotkeys to one studio.
    studio_id: u32,
    badge_error: Option<String>,
    /// Set once at mount when the embedded spec failed to decode. Unlike
    /// `badge_error`, Reset and Repair never clear it.
    spec_error: Option<String>,
}

impl StudioState {
    fn run_action(&mut self, action: StudioAction) {
        match action {
            StudioAction::TogglePlay => self.playing = !self.playing,
            StudioAction::Reset => {
                self.badge_error = None;
                self.engine.reset();
                // Entries recorded before Reset describe a scene that no longer exists.
                self.undo_stack.clear();
                self.sync_channel_box();
            }
            StudioAction::Frame => self.frame_scene(),
            StudioAction::SetInitial => self.perform_set_initial(),
            StudioAction::Undo => self.perform_undo(),
            StudioAction::Repair => match self.engine.repair() {
                Ok(()) => {
                    self.badge_error = None;
                    self.sync_channel_box();
                    self.sync_hash_throttled(false);
                }
                Err(msg) => self.show_badge_error(&msg),
            },
            StudioAction::CopyShare => self.copy_share_link(),
            StudioAction::DownloadYaml => self.download_yaml(),
            StudioAction::Fullscreen => self.request_fullscreen(),
        }
    }

    fn show_badge_error(&mut self, msg: &str) {
        let mut text = String::with_capacity(14 + msg.len());
        text.push_str("REPAIR ERROR: ");
        text.push_str(msg);
        self.badge_error = Some(text);
    }

    fn sync_channel_box(&self) {
        let Ok(inputs) = self.root.query_selector_all("[data-sim-param]") else {
            return;
        };
        let snap = self.engine.snapshot();
        for i in 0..inputs.length() {
            let Some(node) = inputs.item(i) else {
                continue;
            };
            let Ok(input) = node.dyn_into::<HtmlInputElement>() else {
                continue;
            };
            let Some(key) = input.get_attribute("data-sim-param") else {
                continue;
            };
            if let Some(meta) = snap.parameters.iter().find(|p| p.name == key) {
                input.set_value(&format_param_value(meta.value));
            }
        }
    }

    fn apply_attr(&mut self, kind: AttrKind, val: &str) {
        match kind {
            AttrKind::Mode => {
                if let Some(m) = InteractionMode::from_token(val) {
                    self.interaction_mode = m;
                }
            }
            AttrKind::Gizmo => {
                if let Some(g) = GizmoMode::from_hotkey(val) {
                    self.gizmo_mode = g;
                }
            }
            #[cfg(feature = "render-3d")]
            AttrKind::View => {
                if let Some(v) = OrthoView::from_token(val) {
                    self.cam_3d.snap_view(v);
                }
            }
        }
    }

    fn render_frame(&mut self) {
        if self.hash_dirty {
            self.sync_hash_throttled(false);
        }
        if self.playing {
            let substeps = libm::round(clamp_f64(self.speed_scale, 0.25, 4.0)).max(1.0) as u32;
            self.engine.step(substeps);
        }
        let snap = self.engine.snapshot();

        match &self.renderer {
            #[cfg(feature = "render-2d")]
            ViewportRenderer::Canvas2D(r) => {
                let vw = f64::from(self.canvas.width().max(1));
                let vh = f64::from(self.canvas.height().max(1));
                r.render(
                    &snap,
                    &self.cam_2d,
                    [vw, vh],
                    self.selected_id.as_deref(),
                    self.gizmo_mode,
                    self.active_axis,
                );
            }
            #[cfg(feature = "render-3d")]
            ViewportRenderer::WebGl2(r) => {
                let w = i32::try_from(self.canvas.width()).unwrap_or(1);
                let h = i32::try_from(self.canvas.height()).unwrap_or(1);
                r.render(
                    &snap,
                    &self.cam_3d,
                    [w, h],
                    self.selected_id.as_deref(),
                    self.gizmo_mode,
                    self.active_axis,
                );
            }
            #[cfg(not(any(feature = "render-2d", feature = "render-3d")))]
            ViewportRenderer::None => {}
        }
        self.sync_contract_badge(&snap.contract);
    }

    fn sync_contract_badge(&self, status: &ContractStatus) {
        if let Ok(Some(el)) = self.root.query_selector("[data-sim-contract-badge]") {
            if let Some(err) = self.spec_error.as_ref().or(self.badge_error.as_ref()) {
                el.set_text_content(Some(err));
                let _ = el.set_attribute("data-sim-status", "falsified");
                return;
            }
            match status {
                ContractStatus::Ok => {
                    el.set_text_content(Some("OK"));
                    let _ = el.set_attribute("data-sim-status", "ok");
                }
                ContractStatus::Falsified { id, .. } => {
                    let mut msg = String::with_capacity(11 + id.len());
                    msg.push_str("FALSIFIED: ");
                    msg.push_str(id);
                    el.set_text_content(Some(&msg));
                    let _ = el.set_attribute("data-sim-status", "falsified");
                }
            }
        }
    }

    fn current_camera_state(&self) -> Option<CameraState> {
        #[cfg(feature = "render-3d")]
        if self.is_3d {
            return Some(CameraState::Dim3(self.cam_3d));
        }
        #[cfg(feature = "render-2d")]
        if !self.is_3d {
            return Some(CameraState::Dim2(self.cam_2d));
        }
        None
    }

    fn sync_hash_throttled(&mut self, include_cam: bool) {
        let now = self.window.performance().map_or(0.0, |p| p.now());
        if !include_cam && (now - self.last_hash_sync_ms) < 150.0 {
            self.hash_dirty = true;
            return;
        }
        self.hash_dirty = false;
        self.last_hash_sync_ms = now;
        let snap = self.engine.snapshot();
        let pairs: Vec<(&str, f64)> = snap
            .parameters
            .iter()
            .map(|p| (p.name.as_str(), p.value))
            .collect();
        let cam_opt = if include_cam {
            self.current_camera_state()
        } else {
            None
        };
        let hash = encode_hash(&pairs, cam_opt.as_ref());
        if !hash.is_empty() {
            if let Ok(history) = self.window.history() {
                let _ = history.replace_state_with_url(&JsValue::NULL, "", Some(&hash));
            }
        }
    }

    fn apply_initial_hash(&mut self) {
        let Ok(hash) = self.window.location().hash() else {
            return;
        };
        let snap = self.engine.snapshot();
        let allowed: Vec<&str> = snap.parameters.iter().map(|p| p.name.as_str()).collect();
        let Ok(patch) = decode_hash(&hash, &allowed) else {
            return;
        };
        for (k, v) in patch.params {
            let _ = self.engine.set_param(&k, v);
        }
        match patch.camera {
            #[cfg(feature = "render-2d")]
            Some(CameraState::Dim2(c)) => self.cam_2d = c,
            #[cfg(feature = "render-3d")]
            Some(CameraState::Dim3(c)) => self.cam_3d = c,
            _ => {}
        }
    }

    fn frame_scene(&mut self) {
        let snap = self.engine.snapshot();
        let [min_x, max_x, min_y, max_y, min_z, max_z] = snap.bounds;
        #[cfg(feature = "render-3d")]
        if self.is_3d {
            self.cam_3d
                .frame_aabb([min_x, min_y, min_z], [max_x, max_y, max_z]);
            return;
        }
        #[cfg(feature = "render-2d")]
        if !self.is_3d {
            let vw = f64::from(self.canvas.width().max(1));
            let vh = f64::from(self.canvas.height().max(1));
            self.cam_2d
                .frame_bounds([min_x, max_x, min_y, max_y], [vw, vh], 0.1);
        }
        let _ = (min_x, max_x, min_y, max_y, min_z, max_z);
    }

    fn copy_share_link(&mut self) {
        self.sync_hash_throttled(true);
        let Ok(href) = self.window.location().href() else {
            return;
        };
        let clipboard = self.window.navigator().clipboard();
        let _ = clipboard.write_text(&href);
    }

    fn download_yaml(&self) {
        let yaml = self.engine.export_yaml();
        let arr = js_sys::Array::new();
        arr.push(&JsValue::from_str(&yaml));
        let bag = BlobPropertyBag::new();
        bag.set_type("text/yaml;charset=utf-8");
        let Ok(blob) = Blob::new_with_str_sequence_and_options(&arr, &bag) else {
            return;
        };
        let Ok(url) = Url::create_object_url_with_blob(&blob) else {
            return;
        };
        if let Ok(el) = self.document.create_element("a") {
            if let Ok(a) = el.dyn_into::<HtmlAnchorElement>() {
                a.set_href(&url);
                a.set_download("simulation.sim.yaml");
                a.click();
            }
        }
        // The download starts asynchronously after `click()`; revoking in the
        // same task can cancel it (Firefox, Safari). Revoke after a delay; if
        // the timer cannot be scheduled the URL is left for page unload.
        let cb = Closure::once_into_js(move || {
            let _ = Url::revoke_object_url(&url);
        });
        let _ = self
            .window
            .set_timeout_with_callback_and_timeout_and_arguments_0(cb.unchecked_ref(), 1000);
    }

    fn request_fullscreen(&self) {
        if let Ok(el) = self.root.clone().dyn_into::<HtmlElement>() {
            let _ = el.request_fullscreen();
        }
    }

    fn perform_undo(&mut self) {
        if let Some(entry) = self.undo_stack.undo() {
            let as_init = entry.target == EditTarget::InitialT0;
            let _ = self.engine.apply_entity_transform(
                &entry.entity_id,
                entry.before.pos,
                entry.before.rot,
                entry.before.scale,
                as_init,
            );
        }
    }

    fn perform_set_initial(&mut self) {
        if let Some((id, tf)) = self.undo_stack.set_as_initial() {
            let _ = self
                .engine
                .apply_entity_transform(&id, tf.pos, tf.rot, tf.scale, true);
        }
    }
}

/// Entrypoint called automatically by `wasm-bindgen --target web`.
#[wasm_bindgen(start)]
pub fn start() {
    let Some(window) = web_sys::window() else {
        return;
    };
    let Some(document) = window.document() else {
        return;
    };
    let Ok(canvases) = document.query_selector_all("[data-sim-canvas]") else {
        return;
    };
    for i in 0..canvases.length() {
        let Some(node) = canvases.item(i) else {
            continue;
        };
        let Ok(canvas) = node.dyn_into::<HtmlCanvasElement>() else {
            continue;
        };
        mount_canvas(&window, &document, canvas);
    }
}

thread_local! {
    static NEXT_STUDIO_ID: Cell<u32> = const { Cell::new(1) };
    /// The studio the pointer last touched; window-level hotkeys act on it only.
    static ACTIVE_STUDIO: Cell<u32> = const { Cell::new(1) };
}

fn next_studio_id() -> u32 {
    NEXT_STUDIO_ID.with(|c| {
        let id = c.get();
        c.set(id + 1);
        id
    })
}

fn end_drag(s: &mut StudioState) {
    if let Some(drag) = s.drag.take() {
        if drag.kind == DragKind::Gizmo && drag.cur_tf != drag.start_tf {
            s.undo_stack.push(UndoEntry {
                entity_id: drag.entity_id,
                before: drag.start_tf,
                after: drag.cur_tf,
                target: drag.edit_target,
            });
        }
    }
    s.active_axis = GizmoAxis::None;
}

fn mount_canvas(window: &Window, document: &Document, canvas: HtmlCanvasElement) {
    let root = canvas
        .closest("[data-sim-root]")
        .ok()
        .flatten()
        .unwrap_or_else(|| canvas.clone().into());
    let dims: u8 = if canvas.get_attribute("data-sim-dims").as_deref() == Some("3") {
        3
    } else {
        2
    };
    let Some((renderer, is_3d)) = build_renderer(&canvas, dims) else {
        return;
    };

    let (engine, spec_error) = load_studio_engine(&root, &canvas, is_3d);
    let first_id = engine.snapshot().entities.first().map(|e| e.id.clone());

    let mut state = StudioState {
        window: window.clone(),
        document: document.clone(),
        root,
        canvas,
        engine,
        renderer,
        playing: true,
        speed_scale: 1.0,
        #[cfg(feature = "render-2d")]
        cam_2d: Camera2D::default(),
        #[cfg(feature = "render-3d")]
        cam_3d: Camera3D::default(),
        is_3d,
        interaction_mode: InteractionMode::Gizmo,
        gizmo_mode: GizmoMode::Translate,
        active_axis: GizmoAxis::None,
        selected_id: first_id,
        undo_stack: UndoStack::new(),
        drag: None,
        last_hash_sync_ms: 0.0,
        hash_dirty: false,
        studio_id: next_studio_id(),
        badge_error: None,
        spec_error,
    };
    state.frame_scene();
    state.apply_initial_hash();
    state.sync_channel_box();

    let shared = Rc::new(RefCell::new(state));
    bind_controls(&shared);
    bind_viewport_events(&shared);
    start_raf_loop(&shared);
}

/// Returns the engine and, when the embedded spec failed to decode, the
/// badge text that says so.
fn load_studio_engine(
    root: &Element,
    canvas: &HtmlCanvasElement,
    is_3d: bool,
) -> (SimYamlStudioEngine, Option<String>) {
    let spec_b64 = root
        .query_selector("script[data-sim-bin]")
        .ok()
        .flatten()
        .and_then(|el| el.text_content())
        .or_else(|| canvas.get_attribute("data-sim-bin"));

    let (mut engine, spec_error) =
        SimYamlStudioEngine::load_embedded(spec_b64.as_deref(), if is_3d { 3 } else { 2 });
    let spec_error = spec_error.map(|msg| {
        let mut text = String::with_capacity(32 + msg.len());
        text.push_str("SPEC ERROR: ");
        text.push_str(msg);
        text.push_str(" (showing demo)");
        text
    });

    // The YAML source belongs to the embedded spec; it does not describe the
    // demo, so it is only attached when the spec decoded.
    if spec_error.is_none() {
        if let Some(yaml) = root
            .query_selector("script[data-sim-yaml]")
            .ok()
            .flatten()
            .and_then(|el| el.text_content())
        {
            engine.set_base_yaml(yaml);
        }
    }
    (engine, spec_error)
}

fn build_renderer(canvas: &HtmlCanvasElement, dims: u8) -> Option<(ViewportRenderer, bool)> {
    #[cfg(feature = "render-3d")]
    if dims == 3 || cfg!(not(feature = "render-2d")) {
        if let Ok(Some(ctx)) = canvas.get_context("webgl2") {
            if let Ok(gl) = ctx.dyn_into::<web_sys::WebGl2RenderingContext>() {
                if let Ok(r) = WebGl2Renderer::new(gl) {
                    return Some((ViewportRenderer::WebGl2(r), true));
                }
            }
        }
    }
    #[cfg(feature = "render-2d")]
    if let Ok(Some(ctx)) = canvas.get_context("2d") {
        if let Ok(c2d) = ctx.dyn_into::<web_sys::CanvasRenderingContext2d>() {
            return Some((
                ViewportRenderer::Canvas2D(Canvas2DRenderer::new(c2d)),
                false,
            ));
        }
    }
    let _ = (canvas, dims);
    None
}

fn bind_controls(state: &Rc<RefCell<StudioState>>) {
    let root = state.borrow().root.clone();
    let actions = [
        (
            "[data-sim-action=\"toggle-play\"]",
            StudioAction::TogglePlay,
        ),
        ("[data-sim-action=\"reset\"]", StudioAction::Reset),
        ("[data-sim-action=\"frame\"]", StudioAction::Frame),
        (
            "[data-sim-action=\"set-initial\"]",
            StudioAction::SetInitial,
        ),
        ("[data-sim-action=\"undo\"]", StudioAction::Undo),
        ("[data-sim-action=\"repair\"]", StudioAction::Repair),
        ("[data-sim-action=\"copy-share\"]", StudioAction::CopyShare),
        (
            "[data-sim-action=\"download-yaml\"]",
            StudioAction::DownloadYaml,
        ),
        ("[data-sim-action=\"fullscreen\"]", StudioAction::Fullscreen),
    ];
    for (sel, action) in actions {
        bind_action(&root, sel, state, action);
    }
    bind_selects_and_pills(&root, state);
    bind_channel_box(&root, state);
}

fn bind_action(
    root: &Element,
    selector: &str,
    state: &Rc<RefCell<StudioState>>,
    action: StudioAction,
) {
    let Ok(Some(el)) = root.query_selector(selector) else {
        return;
    };
    let st = Rc::clone(state);
    let cb = Closure::<dyn FnMut(Event)>::new(move |_ev: Event| {
        st.borrow_mut().run_action(action);
    });
    let _ = el.add_event_listener_with_callback("click", cb.as_ref().unchecked_ref());
    cb.forget();
}

fn bind_selects_and_pills(root: &Element, state: &Rc<RefCell<StudioState>>) {
    if let Ok(Some(el)) = root.query_selector("[data-sim-action=\"preset\"]") {
        let st = Rc::clone(state);
        let cb = Closure::<dyn FnMut(Event)>::new(move |ev: Event| {
            if let Some(sel) = ev
                .current_target()
                .and_then(|t| t.dyn_into::<HtmlSelectElement>().ok())
            {
                let mut s = st.borrow_mut();
                s.badge_error = None;
                let _ = s.engine.apply_preset(&sel.value());
                s.undo_stack.clear();
                s.sync_channel_box();
                s.sync_hash_throttled(false);
            }
        });
        let _ = el.add_event_listener_with_callback("change", cb.as_ref().unchecked_ref());
        cb.forget();
    }

    if let Ok(Some(el)) = root.query_selector("[data-sim-action=\"speed\"]") {
        let st = Rc::clone(state);
        let cb = Closure::<dyn FnMut(Event)>::new(move |ev: Event| {
            if let Some(sel) = ev
                .current_target()
                .and_then(|t| t.dyn_into::<HtmlSelectElement>().ok())
            {
                if let Some(v) = parse_decimal_f64(&sel.value()) {
                    st.borrow_mut().speed_scale = clamp_f64(v, 0.25, 4.0);
                }
            }
        });
        let _ = el.add_event_listener_with_callback("change", cb.as_ref().unchecked_ref());
        cb.forget();
    }

    bind_attr_buttons(
        root,
        "[data-sim-mode]",
        "data-sim-mode",
        state,
        AttrKind::Mode,
    );
    bind_attr_buttons(
        root,
        "[data-sim-gizmo]",
        "data-sim-gizmo",
        state,
        AttrKind::Gizmo,
    );
    #[cfg(feature = "render-3d")]
    bind_attr_buttons(
        root,
        "[data-sim-view]",
        "data-sim-view",
        state,
        AttrKind::View,
    );
}

fn bind_attr_buttons(
    root: &Element,
    selector: &str,
    attr: &'static str,
    state: &Rc<RefCell<StudioState>>,
    kind: AttrKind,
) {
    let Ok(nodes) = root.query_selector_all(selector) else {
        return;
    };
    for i in 0..nodes.length() {
        let Some(node) = nodes.item(i) else {
            continue;
        };
        let Ok(el) = node.dyn_into::<Element>() else {
            continue;
        };
        let Some(val) = el.get_attribute(attr) else {
            continue;
        };
        let st = Rc::clone(state);
        let cb = Closure::<dyn FnMut(Event)>::new(move |_ev: Event| {
            st.borrow_mut().apply_attr(kind, &val);
        });
        let _ = el.add_event_listener_with_callback("click", cb.as_ref().unchecked_ref());
        cb.forget();
    }
}

fn bind_channel_box(root: &Element, state: &Rc<RefCell<StudioState>>) {
    let Ok(inputs) = root.query_selector_all("[data-sim-param]") else {
        return;
    };
    for i in 0..inputs.length() {
        let Some(node) = inputs.item(i) else {
            continue;
        };
        let Ok(input) = node.dyn_into::<HtmlInputElement>() else {
            continue;
        };
        let Some(param) = input.get_attribute("data-sim-param") else {
            continue;
        };
        let st = Rc::clone(state);
        let cb = Closure::<dyn FnMut(Event)>::new(move |ev: Event| {
            if let Some(inp) = ev
                .current_target()
                .and_then(|t| t.dyn_into::<HtmlInputElement>().ok())
            {
                if let Some(v) = parse_decimal_f64(&inp.value()) {
                    let mut s = st.borrow_mut();
                    s.badge_error = None;
                    if s.engine.set_param(&param, v) {
                        s.sync_hash_throttled(false);
                    }
                }
            }
        });
        let _ = input.add_event_listener_with_callback("input", cb.as_ref().unchecked_ref());
        cb.forget();
    }
}

fn bind_viewport_events(state: &Rc<RefCell<StudioState>>) {
    let (canvas, window) = {
        let s = state.borrow();
        (s.canvas.clone(), s.window.clone())
    };

    let st_down = Rc::clone(state);
    let on_down = Closure::<dyn FnMut(PointerEvent)>::new(move |ev: PointerEvent| {
        handle_pointer_down(&mut st_down.borrow_mut(), &ev);
    });
    let _ =
        canvas.add_event_listener_with_callback("pointerdown", on_down.as_ref().unchecked_ref());
    on_down.forget();

    let st_move = Rc::clone(state);
    let on_move = Closure::<dyn FnMut(PointerEvent)>::new(move |ev: PointerEvent| {
        handle_pointer_move(&mut st_move.borrow_mut(), &ev);
    });
    let _ =
        canvas.add_event_listener_with_callback("pointermove", on_move.as_ref().unchecked_ref());
    on_move.forget();

    let st_up = Rc::clone(state);
    let on_up = Closure::<dyn FnMut(PointerEvent)>::new(move |_ev: PointerEvent| {
        end_drag(&mut st_up.borrow_mut());
    });
    // The pointer is captured on pointerdown, so pointerup reaches the canvas
    // even when released outside it; pointercancel ends the drag the same way.
    let _ = canvas.add_event_listener_with_callback("pointerup", on_up.as_ref().unchecked_ref());
    let _ =
        canvas.add_event_listener_with_callback("pointercancel", on_up.as_ref().unchecked_ref());
    on_up.forget();

    // `Alt+RMB` is the dolly / zoom gesture; keep the browser menu out of it.
    let on_menu = Closure::<dyn FnMut(Event)>::new(|ev: Event| ev.prevent_default());
    let _ =
        canvas.add_event_listener_with_callback("contextmenu", on_menu.as_ref().unchecked_ref());
    on_menu.forget();

    let st_wheel = Rc::clone(state);
    let on_wheel = Closure::<dyn FnMut(WheelEvent)>::new(move |ev: WheelEvent| {
        ev.prevent_default();
        handle_wheel(&mut st_wheel.borrow_mut(), &ev);
    });
    let _ = canvas.add_event_listener_with_callback("wheel", on_wheel.as_ref().unchecked_ref());
    on_wheel.forget();

    let st_key = Rc::clone(state);
    let on_key = Closure::<dyn FnMut(KeyboardEvent)>::new(move |ev: KeyboardEvent| {
        handle_keydown(&mut st_key.borrow_mut(), &ev);
    });
    let _ = window.add_event_listener_with_callback("keydown", on_key.as_ref().unchecked_ref());
    on_key.forget();
}

fn handle_wheel(s: &mut StudioState, ev: &WheelEvent) {
    #[cfg(feature = "render-3d")]
    if s.is_3d {
        s.cam_3d.dolly(ev.delta_y());
        return;
    }
    #[cfg(feature = "render-2d")]
    if !s.is_3d {
        let rect = s.canvas.get_bounding_client_rect();
        let sx = f64::from(ev.client_x()) - rect.left();
        let sy = f64::from(ev.client_y()) - rect.top();
        let factor = libm::exp(-ev.delta_y() * 0.0015);
        let vw = rect.width().max(1.0);
        let vh = rect.height().max(1.0);
        s.cam_2d.zoom_around_cursor(factor, sx, sy, vw, vh);
    }
    let _ = (s, ev);
}

fn handle_pointer_down(s: &mut StudioState, ev: &PointerEvent) {
    mark_active(s);
    begin_drag(s, ev);
    if s.drag.is_some() {
        let _ = s.canvas.set_pointer_capture(ev.pointer_id());
    }
}

fn mark_active(s: &StudioState) {
    ACTIVE_STUDIO.with(|c| c.set(s.studio_id));
}

fn begin_drag(s: &mut StudioState, ev: &PointerEvent) {
    let rect = s.canvas.get_bounding_client_rect();
    let sx = f64::from(ev.client_x()) - rect.left();
    let sy = f64::from(ev.client_y()) - rect.top();
    let vw = rect.width().max(1.0);
    let vh = rect.height().max(1.0);

    if ev.alt_key() || s.interaction_mode == InteractionMode::Orbit {
        let kind = pick_camera_drag_kind(ev.button(), s.is_3d);
        s.drag = Some(DragState {
            kind,
            last_x: sx,
            last_y: sy,
            #[cfg(feature = "render-2d")]
            start_world_2d: [0.0, 0.0],
            #[cfg(feature = "render-3d")]
            start_ray_3d: None,
            start_tf: Transform3D::default(),
            cur_tf: Transform3D::default(),
            edit_target: EditTarget::InitialT0,
            entity_id: String::new(),
            axis: GizmoAxis::None,
        });
        return;
    }

    if s.interaction_mode != InteractionMode::Gizmo {
        return;
    }
    if !try_begin_gizmo_drag(s, sx, sy, vw, vh) {
        try_select_entity(s, sx, sy, vw, vh);
    }
}

fn pick_camera_drag_kind(button: i16, is_3d: bool) -> DragKind {
    #[cfg(feature = "render-3d")]
    if is_3d {
        return match button {
            1 => DragKind::Pan,
            2 => DragKind::Dolly,
            _ => DragKind::Tumble,
        };
    }
    #[cfg(feature = "render-2d")]
    if !is_3d && button == 2 {
        return DragKind::Zoom;
    }
    let _ = (button, is_3d);
    DragKind::Pan
}

fn try_begin_gizmo_drag(s: &mut StudioState, sx: f64, sy: f64, vw: f64, vh: f64) -> bool {
    let Some(sel_id) = s.selected_id.clone() else {
        return false;
    };
    let snap = s.engine.snapshot();
    let Some(ent) = snap.entities.iter().find(|e| e.id == sel_id) else {
        return false;
    };
    let start_tf = Transform3D {
        pos: ent.pos,
        rot: ent.rot,
        scale: ent.scale,
    };
    let edit_target = EditTarget::for_time(snap.time_s);

    #[cfg(feature = "render-3d")]
    if s.is_3d {
        let ray = s.cam_3d.screen_to_ray(sx, sy, vw, vh);
        let axis = hit_test_3d(&ray, ent.pos, 0.6, s.gizmo_mode);
        if axis != GizmoAxis::None {
            s.active_axis = axis;
            s.drag = Some(DragState {
                kind: DragKind::Gizmo,
                last_x: sx,
                last_y: sy,
                #[cfg(feature = "render-2d")]
                start_world_2d: [0.0, 0.0],
                start_ray_3d: Some(ray),
                start_tf,
                cur_tf: start_tf,
                edit_target,
                entity_id: sel_id,
                axis,
            });
            return true;
        }
        return false;
    }

    #[cfg(feature = "render-2d")]
    if !s.is_3d {
        let w = s.cam_2d.screen_to_world(sx, sy, vw, vh);
        let handle_world = 48.0 / s.cam_2d.zoom.max(1.0);
        let axis = hit_test_2d(w, [ent.pos[0], ent.pos[1]], handle_world, s.gizmo_mode);
        if axis != GizmoAxis::None {
            s.active_axis = axis;
            s.drag = Some(DragState {
                kind: DragKind::Gizmo,
                last_x: sx,
                last_y: sy,
                start_world_2d: w,
                #[cfg(feature = "render-3d")]
                start_ray_3d: None,
                start_tf,
                cur_tf: start_tf,
                edit_target,
                entity_id: sel_id,
                axis,
            });
            return true;
        }
    }
    let _ = (sx, sy, vw, vh, start_tf, edit_target);
    false
}

fn try_select_entity(s: &mut StudioState, sx: f64, sy: f64, vw: f64, vh: f64) {
    let snap = s.engine.snapshot();
    #[cfg(feature = "render-2d")]
    if !s.is_3d {
        if let Some(id) = select_entity_2d(&snap.entities, &s.cam_2d, sx, sy, vw, vh) {
            s.selected_id = Some(id);
        }
        return;
    }
    #[cfg(feature = "render-3d")]
    if s.is_3d {
        if let Some(id) = select_entity_3d(&snap.entities, &s.cam_3d, sx, sy, vw, vh) {
            s.selected_id = Some(id);
        }
    }
    let _ = (snap, sx, sy, vw, vh);
}

#[cfg(feature = "render-2d")]
fn select_entity_2d(
    entities: &[crate::adapter::SceneEntity],
    cam: &Camera2D,
    sx: f64,
    sy: f64,
    vw: f64,
    vh: f64,
) -> Option<String> {
    let w = cam.screen_to_world(sx, sy, vw, vh);
    let pick_r = 24.0 / cam.zoom.max(1.0);
    let mut best: Option<(String, f64)> = None;
    for ent in entities {
        let d = libm::hypot(w[0] - ent.pos[0], w[1] - ent.pos[1]);
        if d <= pick_r && best.as_ref().is_none_or(|(_, bd)| d < *bd) {
            best = Some((ent.id.clone(), d));
        }
    }
    best.map(|(id, _)| id)
}

#[cfg(feature = "render-3d")]
fn select_entity_3d(
    entities: &[crate::adapter::SceneEntity],
    cam: &Camera3D,
    sx: f64,
    sy: f64,
    vw: f64,
    vh: f64,
) -> Option<String> {
    let ray = cam.screen_to_ray(sx, sy, vw, vh);
    let mut best: Option<(String, f64)> = None;
    for ent in entities {
        let ox = ent.pos[0] - ray.origin[0];
        let oy = ent.pos[1] - ray.origin[1];
        let oz = ent.pos[2] - ray.origin[2];
        let proj = ox * ray.dir[0] + oy * ray.dir[1] + oz * ray.dir[2];
        if proj > 0.0 {
            let d2 = (ox - ray.dir[0] * proj).powi(2)
                + (oy - ray.dir[1] * proj).powi(2)
                + (oz - ray.dir[2] * proj).powi(2);
            if d2 <= 0.16 && best.as_ref().is_none_or(|(_, bd)| d2 < *bd) {
                best = Some((ent.id.clone(), d2));
            }
        }
    }
    best.map(|(id, _)| id)
}

fn handle_pointer_move(s: &mut StudioState, ev: &PointerEvent) {
    mark_active(s);
    let Some(drag) = s.drag.as_mut() else {
        return;
    };
    let rect = s.canvas.get_bounding_client_rect();
    let sx = f64::from(ev.client_x()) - rect.left();
    let sy = f64::from(ev.client_y()) - rect.top();
    let dx = sx - drag.last_x;
    let dy = sy - drag.last_y;
    drag.last_x = sx;
    drag.last_y = sy;
    let kind = drag.kind;

    match kind {
        #[cfg(feature = "render-3d")]
        DragKind::Tumble => s.cam_3d.tumble(dx, dy),
        DragKind::Pan => apply_pan(s, dx, dy),
        #[cfg(feature = "render-3d")]
        DragKind::Dolly => s.cam_3d.dolly(dy),
        #[cfg(feature = "render-2d")]
        DragKind::Zoom => {
            let factor = libm::exp(-dy * 0.005);
            s.cam_2d.zoom_around_cursor(
                factor,
                sx,
                sy,
                rect.width().max(1.0),
                rect.height().max(1.0),
            );
        }
        DragKind::Gizmo => {
            apply_gizmo_move(s, sx, sy, rect.width().max(1.0), rect.height().max(1.0));
        }
    }
}

fn apply_pan(s: &mut StudioState, dx: f64, dy: f64) {
    #[cfg(feature = "render-3d")]
    if s.is_3d {
        s.cam_3d.track_pan(dx, dy);
        return;
    }
    #[cfg(feature = "render-2d")]
    if !s.is_3d {
        s.cam_2d.pan_by_screen(dx, dy);
    }
    let _ = (s, dx, dy);
}

fn apply_gizmo_move(s: &mut StudioState, sx: f64, sy: f64, vw: f64, vh: f64) {
    let Some(drag) = s.drag.as_ref() else {
        return;
    };
    let entity_id = drag.entity_id.clone();
    let as_init = drag.edit_target == EditTarget::InitialT0;
    let next_tf = compute_next_tf(s, drag, sx, sy, vw, vh);
    let _ = s.engine.apply_entity_transform(
        &entity_id,
        next_tf.pos,
        next_tf.rot,
        next_tf.scale,
        as_init,
    );
    if let Some(d) = s.drag.as_mut() {
        d.cur_tf = next_tf;
    }
}

fn compute_next_tf(
    s: &StudioState,
    drag: &DragState,
    sx: f64,
    sy: f64,
    vw: f64,
    vh: f64,
) -> Transform3D {
    #[cfg(feature = "render-3d")]
    if s.is_3d {
        let cur_ray = s.cam_3d.screen_to_ray(sx, sy, vw, vh);
        return drag.start_ray_3d.map_or(drag.start_tf, |r0| {
            drag_3d(s.gizmo_mode, drag.axis, drag.start_tf, &r0, &cur_ray)
        });
    }
    #[cfg(feature = "render-2d")]
    if !s.is_3d {
        let cur_w = s.cam_2d.screen_to_world(sx, sy, vw, vh);
        return drag_2d(
            s.gizmo_mode,
            drag.axis,
            drag.start_tf,
            drag.start_world_2d,
            cur_w,
        );
    }
    let _ = (sx, sy, vw, vh);
    drag.start_tf
}

fn is_text_input_focused(doc: &Document) -> bool {
    let Some(active) = doc.active_element() else {
        return false;
    };
    let tag = active.tag_name();
    tag.eq_ignore_ascii_case("INPUT")
        || tag.eq_ignore_ascii_case("SELECT")
        || tag.eq_ignore_ascii_case("TEXTAREA")
}

fn handle_keydown(s: &mut StudioState, ev: &KeyboardEvent) {
    // Every studio listens on `window`; only the one the pointer last touched acts.
    if ACTIVE_STUDIO.with(Cell::get) != s.studio_id || is_text_input_focused(&s.document) {
        return;
    }
    let key = ev.key();
    if (ev.ctrl_key() || ev.meta_key()) && (key == "z" || key == "Z") {
        ev.prevent_default();
        s.perform_undo();
        return;
    }
    if key == "f" || key == "F" {
        s.frame_scene();
        return;
    }
    if let Some(mode) = GizmoMode::from_hotkey(&key) {
        s.gizmo_mode = mode;
    } else {
        #[cfg(feature = "render-3d")]
        if let Some(view) = OrthoView::from_token(&key) {
            s.cam_3d.snap_view(view);
        }
    }
}

type RafSlot = Rc<RefCell<Option<Closure<dyn FnMut()>>>>;

fn start_raf_loop(state: &Rc<RefCell<StudioState>>) {
    let f: RafSlot = Rc::new(RefCell::new(None));
    let g = Rc::clone(&f);
    let st = Rc::clone(state);

    *g.borrow_mut() = Some(Closure::new(move || {
        st.borrow_mut().render_frame();
        let win = st.borrow().window.clone();
        if let Some(cb) = f.borrow().as_ref() {
            let _ = win.request_animation_frame(cb.as_ref().unchecked_ref());
        }
    }));

    let win = state.borrow().window.clone();
    if let Some(cb) = g.borrow().as_ref() {
        let _ = win.request_animation_frame(cb.as_ref().unchecked_ref());
    };
}
