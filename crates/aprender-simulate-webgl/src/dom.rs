//! Browser DOM + `IntersectionObserver` + event wiring (`wasm32` only).
//!
//! Entry point: `#[wasm_bindgen(start)] pub fn start()`.
//!
//! - Locates every `[data-sim-canvas]` element in the document.
//! - Ensures `role="img"` on the canvas (non-focusable; keyboard/button
//!   controls live in sibling DOM buttons).
//! - Defers WebGL2 + shader initialization behind an `IntersectionObserver`
//!   (`rootMargin: "200px"`), keeping the static `[data-sim-poster]` visible
//!   until the canvas approaches the viewport and GL is ready.
//! - Honors `prefers-reduced-motion: reduce` (draws 1 frame, starts paused).
//! - Handles `webglcontextlost` (`preventDefault`, pause) and
//!   `webglcontextrestored` (rebuild renderer, resume) with poster fallback
//!   after [`crate::controller::CONTEXT_RESTORE_TIMEOUT_MS`].
//! - Updates scalar telemetry readouts at 2 Hz (`500 ms`).

use std::cell::RefCell;
use std::rc::Rc;

use wasm_bindgen::closure::Closure;
use wasm_bindgen::prelude::*;
use wasm_bindgen::JsCast;
use web_sys::{
    Element, Event, HtmlCanvasElement, HtmlElement, HtmlSelectElement, IntersectionObserver,
    IntersectionObserverEntry, IntersectionObserverInit, PointerEvent, WebGlContextEvent,
    WheelEvent, Window,
};

use crate::controller::{
    preset_select_value, resolve_initial_preset, OrbitWebController, Preset,
    PRESET_BUTTON_SELECTOR, PRESET_SELECT_SELECTOR, SPEED_SELECT_SELECTOR,
};
use crate::webgl::WebGl2Renderer;

/// Runtime state for a single mounted `[data-sim-canvas]` instance.
struct CanvasMount {
    window: Window,
    root: Element,
    canvas: HtmlCanvasElement,
    controller: OrbitWebController,
    renderer: Option<WebGl2Renderer>,
    dragging: bool,
    last_pointer: (f64, f64),
    raf_running: bool,
}

impl CanvasMount {
    fn now_ms(&self) -> f64 {
        self.window.performance().map_or(0.0, |perf| perf.now())
    }

    fn set_poster_visible(&self, visible: bool) {
        if let Ok(Some(poster)) = self.root.query_selector("[data-sim-poster]") {
            if let Ok(el) = poster.dyn_into::<HtmlElement>() {
                let _ = el
                    .style()
                    .set_property("display", if visible { "" } else { "none" });
            }
        }
        let _ = self
            .canvas
            .style()
            .set_property("visibility", if visible { "hidden" } else { "visible" });
    }

    fn sync_play_button(&self) {
        if let Ok(Some(btn)) = self
            .root
            .query_selector("[data-sim-action=\"toggle-play\"]")
        {
            let playing = self.controller.is_playing();
            let _ = btn.set_attribute("aria-pressed", if playing { "true" } else { "false" });
            btn.set_text_content(Some(if playing { "Pause" } else { "Play" }));
        }
    }

    fn sync_preset_select(&self) {
        let Ok(nodes) = self.root.query_selector_all(PRESET_SELECT_SELECTOR) else {
            return;
        };
        let value = preset_select_value(self.controller.preset());
        for i in 0..nodes.length() {
            if let Some(select) = nodes
                .item(i)
                .and_then(|n| n.dyn_into::<HtmlSelectElement>().ok())
            {
                select.set_value(value);
            }
        }
    }

    fn sync_speed_select(&self) {
        let Ok(nodes) = self.root.query_selector_all(SPEED_SELECT_SELECTOR) else {
            return;
        };
        let value = self.controller.speed_substeps().to_string();
        for i in 0..nodes.length() {
            if let Some(select) = nodes
                .item(i)
                .and_then(|n| n.dyn_into::<HtmlSelectElement>().ok())
            {
                select.set_value(&value);
            }
        }
    }

    fn update_readouts(&self) {
        self.set_readout_text(
            "energy-drift",
            &format!("{:.2e}", self.controller.energy_drift()),
        );
        self.set_readout_text(
            "angular-momentum-drift",
            &format!("{:.2e}", self.controller.angular_momentum_drift()),
        );
        self.set_readout_text(
            "guard",
            if self.controller.guard_ok() {
                "OK"
            } else {
                "PAUSED"
            },
        );
        self.set_readout_text("emc-id", self.controller.emc_id());
        self.set_readout_text(
            "sim-days",
            &format!("{:.1}", self.controller.sim_time_days()),
        );
    }

    fn set_readout_text(&self, key: &str, value: &str) {
        let selector = format!("[data-sim-readout=\"{key}\"]");
        if let Ok(Some(el)) = self.root.query_selector(&selector) {
            el.set_text_content(Some(value));
        }
    }

    fn init_gl(&mut self) {
        if self.renderer.is_some() {
            return;
        }
        match WebGl2Renderer::new(&self.canvas) {
            Ok(renderer) => {
                self.renderer = Some(renderer);
                self.controller.on_gl_ready();
                self.set_poster_visible(false);
                self.sync_play_button();
                self.update_readouts();
            }
            Err(err) => {
                web_sys::console::warn_1(&JsValue::from_str(&format!(
                    "aprender-simulate-webgl: falling back to poster ({err})"
                )));
                self.controller.on_gl_unavailable();
                self.set_poster_visible(true);
                self.sync_play_button();
            }
        }
    }

    fn tick(&mut self) {
        let now = self.now_ms();

        // Check context-restore timeout -> poster fallback.
        if self.controller.check_restore_timeout(now) {
            self.renderer = None;
            self.set_poster_visible(true);
            self.sync_play_button();
            return;
        }

        let start = self.now_ms();
        let perf = self.window.performance();
        let _steps = self
            .controller
            .advance_frame(|| perf.as_ref().map_or(0.0, |p| p.now() - start));

        if self.controller.should_render_frame() {
            if let Some(renderer) = self.renderer.as_ref() {
                let dpr = self.window.device_pixel_ratio();
                renderer.render(&self.canvas, dpr, &self.controller);
                self.controller.mark_frame_rendered();
            }
        }

        if self.controller.should_update_readout(now) {
            self.update_readouts();
            self.sync_play_button();
        }
    }
}

/// Automatically executed when `sim_boot.js` calls `init()`.
#[wasm_bindgen(start)]
pub fn start() {
    console_error_panic_hook::set_once();

    let Some(window) = web_sys::window() else {
        return;
    };
    let Some(document) = window.document() else {
        return;
    };
    let Ok(nodes) = document.query_selector_all("[data-sim-canvas]") else {
        return;
    };

    let reduced_motion = detect_reduced_motion(&window);

    for i in 0..nodes.length() {
        let Some(node) = nodes.item(i) else {
            continue;
        };
        let Ok(canvas) = node.dyn_into::<HtmlCanvasElement>() else {
            continue;
        };
        mount_canvas(&window, canvas, reduced_motion);
    }
}

fn detect_reduced_motion(window: &Window) -> bool {
    window
        .match_media("(prefers-reduced-motion: reduce)")
        .ok()
        .flatten()
        .is_some_and(|mql| mql.matches())
}

fn mount_canvas(window: &Window, canvas: HtmlCanvasElement, reduced_motion: bool) {
    // Enforce accessible non-focusable canvas semantics (`role="img"`).
    let _ = canvas.set_attribute("role", "img");
    let _ = canvas.remove_attribute("tabindex");
    if canvas.get_attribute("aria-label").is_none()
        && canvas.get_attribute("aria-labelledby").is_none()
    {
        let _ = canvas.set_attribute("aria-label", "Interactive 3D orbital mechanics simulation");
    }

    let preset = resolve_initial_preset(canvas.get_attribute("data-sim-preset").as_deref());

    let root = canvas
        .closest("[data-sim-root]")
        .ok()
        .flatten()
        .or_else(|| canvas.parent_element())
        .unwrap_or_else(|| canvas.clone().into());

    let mount = Rc::new(RefCell::new(CanvasMount {
        window: window.clone(),
        root: root.clone(),
        canvas: canvas.clone(),
        controller: OrbitWebController::new(preset, reduced_motion),
        renderer: None,
        dragging: false,
        last_pointer: (0.0, 0.0),
        raf_running: false,
    }));

    {
        let m = mount.borrow();
        m.sync_preset_select();
        m.sync_speed_select();
    }

    wire_reduced_motion_listener(window, Rc::clone(&mount));
    wire_context_events(&canvas, Rc::clone(&mount));
    wire_pointer_and_wheel(&canvas, Rc::clone(&mount));
    wire_sibling_controls(&root, Rc::clone(&mount));
    observe_intersection(&canvas, mount);
}

fn wire_reduced_motion_listener(window: &Window, mount: Rc<RefCell<CanvasMount>>) {
    let Ok(Some(mql)) = window.match_media("(prefers-reduced-motion: reduce)") else {
        return;
    };
    let mql_cb = mql.clone();
    let cb = Closure::<dyn FnMut(Event)>::new(move |_ev: Event| {
        let mut inner = mount.borrow_mut();
        inner.controller.set_reduced_motion(mql_cb.matches());
        inner.sync_play_button();
    });
    let _ = mql.add_event_listener_with_callback("change", cb.as_ref().unchecked_ref());
    cb.forget();
}

fn observe_intersection(canvas: &HtmlCanvasElement, mount: Rc<RefCell<CanvasMount>>) {
    let options = IntersectionObserverInit::new();
    options.set_root_margin("200px");

    let mount_cb = Rc::clone(&mount);
    let callback = Closure::<dyn FnMut(js_sys::Array, IntersectionObserver)>::new(
        move |entries: js_sys::Array, observer: IntersectionObserver| {
            let mut intersected = false;
            for idx in 0..entries.length() {
                if let Ok(entry) = entries.get(idx).dyn_into::<IntersectionObserverEntry>() {
                    if entry.is_intersecting() {
                        intersected = true;
                        break;
                    }
                }
            }
            if intersected {
                observer.disconnect();
                {
                    let mut m = mount_cb.borrow_mut();
                    m.init_gl();
                }
                start_raf_loop(Rc::clone(&mount_cb));
            }
        },
    );

    if let Ok(observer) =
        IntersectionObserver::new_with_options(callback.as_ref().unchecked_ref(), &options)
    {
        observer.observe(canvas);
        callback.forget();
    } else {
        // Fallback if IntersectionObserver construction fails: initialize immediately.
        {
            let mut m = mount.borrow_mut();
            m.init_gl();
        }
        start_raf_loop(mount);
    }
}

fn start_raf_loop(mount: Rc<RefCell<CanvasMount>>) {
    {
        let mut m = mount.borrow_mut();
        if m.raf_running || !m.controller.context_state().is_active() {
            return;
        }
        m.raf_running = true;
    }

    let slot: Rc<RefCell<Option<Closure<dyn FnMut()>>>> = Rc::new(RefCell::new(None));
    let slot_inner = Rc::clone(&slot);
    let mount_inner = Rc::clone(&mount);

    *slot.borrow_mut() = Some(Closure::new(move || {
        let keep_going = {
            let mut m = mount_inner.borrow_mut();
            m.tick();
            let active_or_waiting = !m.controller.context_state().show_poster();
            if !active_or_waiting {
                m.raf_running = false;
            }
            active_or_waiting
        };

        if keep_going {
            let win = mount_inner.borrow().window.clone();
            if let Some(cb) = slot_inner.borrow().as_ref() {
                let _ = win.request_animation_frame(cb.as_ref().unchecked_ref());
            }
        }
    }));

    let win = mount.borrow().window.clone();
    if let Some(cb) = slot.borrow().as_ref() {
        let _ = win.request_animation_frame(cb.as_ref().unchecked_ref());
    };
}

fn wire_context_events(canvas: &HtmlCanvasElement, mount: Rc<RefCell<CanvasMount>>) {
    // webglcontextlost -> preventDefault, pause simulation, show poster, record loss timestamp.
    let mount_lost = Rc::clone(&mount);
    let on_lost = Closure::<dyn FnMut(WebGlContextEvent)>::new(move |ev: WebGlContextEvent| {
        ev.prevent_default();
        let mut m = mount_lost.borrow_mut();
        let now = m.now_ms();
        m.controller.on_context_lost(now);
        m.renderer = None;
        m.set_poster_visible(true);
        m.sync_play_button();
    });
    let _ = canvas
        .add_event_listener_with_callback("webglcontextlost", on_lost.as_ref().unchecked_ref());
    on_lost.forget();

    // webglcontextrestored -> rebuild WebGL2 renderer and resume if previously playing.
    let mount_restored = mount;
    let on_restored = Closure::<dyn FnMut(Event)>::new(move |_ev: Event| {
        let should_start_raf = {
            let mut m = mount_restored.borrow_mut();
            match WebGl2Renderer::new(&m.canvas) {
                Ok(renderer) => {
                    m.renderer = Some(renderer);
                    m.controller.on_context_restored();
                    m.set_poster_visible(false);
                    m.sync_play_button();
                    m.update_readouts();
                    !m.raf_running
                }
                Err(_) => {
                    m.controller.on_gl_unavailable();
                    m.set_poster_visible(true);
                    m.sync_play_button();
                    false
                }
            }
        };
        if should_start_raf {
            start_raf_loop(Rc::clone(&mount_restored));
        }
    });
    let _ = canvas.add_event_listener_with_callback(
        "webglcontextrestored",
        on_restored.as_ref().unchecked_ref(),
    );
    on_restored.forget();
}

fn wire_pointer_and_wheel(canvas: &HtmlCanvasElement, mount: Rc<RefCell<CanvasMount>>) {
    let mount_down = Rc::clone(&mount);
    let on_down = Closure::<dyn FnMut(PointerEvent)>::new(move |ev: PointerEvent| {
        let mut m = mount_down.borrow_mut();
        m.dragging = true;
        m.last_pointer = (f64::from(ev.client_x()), f64::from(ev.client_y()));
        let _ = m.canvas.set_pointer_capture(ev.pointer_id());
    });
    let _ =
        canvas.add_event_listener_with_callback("pointerdown", on_down.as_ref().unchecked_ref());
    on_down.forget();

    let mount_move = Rc::clone(&mount);
    let on_move = Closure::<dyn FnMut(PointerEvent)>::new(move |ev: PointerEvent| {
        let mut m = mount_move.borrow_mut();
        if !m.dragging {
            return;
        }
        let x = f64::from(ev.client_x());
        let y = f64::from(ev.client_y());
        let dx = x - m.last_pointer.0;
        let dy = y - m.last_pointer.1;
        m.last_pointer = (x, y);
        m.controller.orbit_camera(-dx * 0.008, dy * 0.008);
    });
    let _ =
        canvas.add_event_listener_with_callback("pointermove", on_move.as_ref().unchecked_ref());
    on_move.forget();

    let mount_up = Rc::clone(&mount);
    let on_up = Closure::<dyn FnMut(PointerEvent)>::new(move |ev: PointerEvent| {
        let mut m = mount_up.borrow_mut();
        m.dragging = false;
        let _ = m.canvas.release_pointer_capture(ev.pointer_id());
    });
    let _ = canvas.add_event_listener_with_callback("pointerup", on_up.as_ref().unchecked_ref());
    let _ =
        canvas.add_event_listener_with_callback("pointercancel", on_up.as_ref().unchecked_ref());
    on_up.forget();

    let mount_wheel = mount;
    let on_wheel = Closure::<dyn FnMut(WheelEvent)>::new(move |ev: WheelEvent| {
        ev.prevent_default();
        let factor = if ev.delta_y() > 0.0 { 1.12 } else { 1.0 / 1.12 };
        mount_wheel.borrow_mut().controller.zoom_camera(factor);
    });
    let _ = canvas.add_event_listener_with_callback("wheel", on_wheel.as_ref().unchecked_ref());
    on_wheel.forget();
}

fn wire_sibling_controls(root: &Element, mount: Rc<RefCell<CanvasMount>>) {
    wire_playback_and_zoom_buttons(root, Rc::clone(&mount));
    wire_speed_controls(root, Rc::clone(&mount));
    wire_preset_controls(root, mount);
}

fn wire_playback_and_zoom_buttons(root: &Element, mount: Rc<RefCell<CanvasMount>>) {
    if let Ok(Some(btn)) = root.query_selector("[data-sim-action=\"toggle-play\"]") {
        let m = Rc::clone(&mount);
        let cb = Closure::<dyn FnMut(Event)>::new(move |_ev: Event| {
            let mut inner = m.borrow_mut();
            inner.controller.toggle_play();
            inner.sync_play_button();
        });
        let _ = btn.add_event_listener_with_callback("click", cb.as_ref().unchecked_ref());
        cb.forget();
    }

    if let Ok(Some(btn)) = root.query_selector("[data-sim-action=\"reset\"]") {
        let m = Rc::clone(&mount);
        let cb = Closure::<dyn FnMut(Event)>::new(move |_ev: Event| {
            let mut inner = m.borrow_mut();
            inner.controller.reset();
            inner.sync_play_button();
            inner.update_readouts();
        });
        let _ = btn.add_event_listener_with_callback("click", cb.as_ref().unchecked_ref());
        cb.forget();
    }

    for (action, factor) in [("zoom-in", 0.85_f64), ("zoom-out", 1.18_f64)] {
        let selector = format!("[data-sim-action=\"{action}\"]");
        if let Ok(Some(btn)) = root.query_selector(&selector) {
            let m = Rc::clone(&mount);
            let cb = Closure::<dyn FnMut(Event)>::new(move |_ev: Event| {
                m.borrow_mut().controller.zoom_camera(factor);
            });
            let _ = btn.add_event_listener_with_callback("click", cb.as_ref().unchecked_ref());
            cb.forget();
        }
    }
}

fn wire_speed_controls(root: &Element, mount: Rc<RefCell<CanvasMount>>) {
    wire_speed_selects(root, Rc::clone(&mount));
    wire_speed_buttons(root, mount);
}

fn wire_speed_selects(root: &Element, mount: Rc<RefCell<CanvasMount>>) {
    let Ok(selects) = root.query_selector_all(SPEED_SELECT_SELECTOR) else {
        return;
    };
    for i in 0..selects.length() {
        let Some(el) = selects.item(i).and_then(|n| n.dyn_into::<Element>().ok()) else {
            continue;
        };
        let m = Rc::clone(&mount);
        let cb = Closure::<dyn FnMut(Event)>::new(move |ev: Event| {
            let substeps = ev
                .target()
                .and_then(|t| t.dyn_into::<HtmlSelectElement>().ok())
                .and_then(|s| s.value().parse::<u32>().ok());
            if let Some(steps) = substeps {
                let mut inner = m.borrow_mut();
                inner.controller.set_speed_substeps(steps);
                inner.sync_speed_select();
            }
        });
        let _ = el.add_event_listener_with_callback("change", cb.as_ref().unchecked_ref());
        cb.forget();
    }
}

fn wire_speed_buttons(root: &Element, mount: Rc<RefCell<CanvasMount>>) {
    let Ok(btns) = root.query_selector_all("[data-sim-speed]") else {
        return;
    };
    for i in 0..btns.length() {
        let Some(el) = btns.item(i).and_then(|n| n.dyn_into::<Element>().ok()) else {
            continue;
        };
        let Some(substeps) = el
            .get_attribute("data-sim-speed")
            .and_then(|v| v.parse::<u32>().ok())
        else {
            continue;
        };
        let m = Rc::clone(&mount);
        let cb = Closure::<dyn FnMut(Event)>::new(move |_ev: Event| {
            let mut inner = m.borrow_mut();
            inner.controller.set_speed_substeps(substeps);
            inner.sync_speed_select();
        });
        let _ = el.add_event_listener_with_callback("click", cb.as_ref().unchecked_ref());
        cb.forget();
    }
}

fn wire_preset_controls(root: &Element, mount: Rc<RefCell<CanvasMount>>) {
    wire_preset_selects(root, Rc::clone(&mount));
    wire_preset_buttons(root, mount);
}

fn wire_preset_selects(root: &Element, mount: Rc<RefCell<CanvasMount>>) {
    let Ok(selects) = root.query_selector_all(PRESET_SELECT_SELECTOR) else {
        return;
    };
    for i in 0..selects.length() {
        let Some(el) = selects.item(i).and_then(|n| n.dyn_into::<Element>().ok()) else {
            continue;
        };
        let m = Rc::clone(&mount);
        let cb = Closure::<dyn FnMut(Event)>::new(move |ev: Event| {
            let preset = ev
                .target()
                .and_then(|t| t.dyn_into::<HtmlSelectElement>().ok())
                .and_then(|s| Preset::from_name(&s.value()));
            if let Some(p) = preset {
                let mut inner = m.borrow_mut();
                inner.controller.set_preset(p);
                inner.sync_preset_select();
                inner.sync_speed_select();
                inner.sync_play_button();
                inner.update_readouts();
            }
        });
        let _ = el.add_event_listener_with_callback("change", cb.as_ref().unchecked_ref());
        cb.forget();
    }
}

fn wire_preset_buttons(root: &Element, mount: Rc<RefCell<CanvasMount>>) {
    let Ok(btns) = root.query_selector_all(PRESET_BUTTON_SELECTOR) else {
        return;
    };
    for i in 0..btns.length() {
        let Some(el) = btns.item(i).and_then(|n| n.dyn_into::<Element>().ok()) else {
            continue;
        };
        let Some(preset) = el
            .get_attribute("data-sim-preset")
            .and_then(|name| Preset::from_name(&name))
        else {
            continue;
        };
        let m = Rc::clone(&mount);
        let cb = Closure::<dyn FnMut(Event)>::new(move |_ev: Event| {
            let mut inner = m.borrow_mut();
            inner.controller.set_preset(preset);
            inner.sync_preset_select();
            inner.sync_speed_select();
            inner.sync_play_button();
            inner.update_readouts();
        });
        let _ = el.add_event_listener_with_callback("click", cb.as_ref().unchecked_ref());
        cb.forget();
    }
}
