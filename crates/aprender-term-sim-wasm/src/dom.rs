//! Minimal `wasm-bindgen` + `web-sys` Canvas2D renderer and DOM controller for `termsim_web`.
//!
//! Zero `core::fmt`, zero `serde`, capped `dpr <= 2.0`, `IntersectionObserver` offscreen pause,
//! dirty-frame gated redraws, and 2 Hz telemetry updates.

#![cfg(target_arch = "wasm32")]

use crate::player::TerminalPlayer;
use crate::tape::{decode_tape, FrameOp, Style, TapeFrame, TermTape};
use js_sys::{Array, Function, Promise, Uint8Array};
use std::cell::{Cell, RefCell};
use std::rc::Rc;
use wasm_bindgen::closure::Closure;
use wasm_bindgen::prelude::*;
use wasm_bindgen::JsCast;
use web_sys::{
    CanvasRenderingContext2d, Document, Element, HtmlCanvasElement, HtmlElement, HtmlSelectElement,
    IntersectionObserver, IntersectionObserverEntry, Response, Window,
};

/// Static Obsidian + Amber-Gold ANSI color LUT indexed by `Style::as_index()`.
#[cfg(not(feature = "mut-blank-canvas"))]
const STYLE_COLORS: [&str; 7] = [
    "#ebe7dd", // Default
    "#7cc4ff", // Info
    "#6bd968", // Ok
    "#ffb000", // Warn
    "#ff5d3b", // Err
    "#ffb000", // Accent
    "#9a958a", // Dim
];

const BG_COLOR: &str = "#0a0a0a";
#[cfg(not(feature = "mut-blank-canvas"))]
const FONT_SPEC: &str = "13px \"JetBrains Mono\", ui-monospace, Menlo, Consolas, monospace";

struct StageRuntime {
    root: Element,
    canvas: HtmlCanvasElement,
    ctx: CanvasRenderingContext2d,
    player: TerminalPlayer,
    last_ts_ms: Option<f64>,
    last_telemetry_ms: f64,
    boot_start_ms: f64,
}

fn finite_or(v: f64, fallback: f64) -> f64 {
    if v.is_finite() {
        v
    } else {
        fallback
    }
}

fn sync_toggle_button(root: &Element, paused: bool) {
    if let Ok(Some(btn)) = root.query_selector("[data-sim-toggle]") {
        let _ = btn.set_attribute("aria-pressed", if paused { "false" } else { "true" });
        btn.set_text_content(Some(if paused { "Play" } else { "Pause" }));
    }
}

impl StageRuntime {
    fn render_if_dirty(&mut self, win: &Window, now_ms: f64) {
        if !self.player.is_dirty() {
            return;
        }
        let t0 = perf_now(win);
        let dpr = finite_or(win.device_pixel_ratio(), 1.0).clamp(1.0, 2.0);
        let rect = self.canvas.get_bounding_client_rect();
        let css_w = finite_or(rect.width(), 320.0).max(320.0);
        let css_h = finite_or(rect.height(), 180.0).max(180.0);
        let target_w = (css_w * dpr).round() as u32;
        let target_h = (css_h * dpr).round() as u32;
        if self.canvas.width() != target_w || self.canvas.height() != target_h {
            self.canvas.set_width(target_w);
            self.canvas.set_height(target_h);
        }

        let _ = self.ctx.set_transform(dpr, 0.0, 0.0, dpr, 0.0, 0.0);
        self.ctx.set_fill_style_str(BG_COLOR);
        self.ctx.fill_rect(0.0, 0.0, css_w, css_h);

        #[cfg(not(feature = "mut-blank-canvas"))]
        self.draw_spans_and_cursor(css_w, css_h);

        self.player.mark_drawn();
        let draw_ms = (perf_now(win) - t0).max(0.0);
        let draw_tenths = (draw_ms * 10.0).round() as u32;
        let drift_ms = self
            .last_ts_ms
            .map_or(0, |prev| ((now_ms - prev - 16.67).abs().round()) as u32);
        self.player.telemetry.record_frame(draw_tenths, drift_ms);
    }

    #[cfg(not(feature = "mut-blank-canvas"))]
    fn draw_spans_and_cursor(&self, css_w: f64, css_h: f64) {
        let cols = f64::from(self.player.tape().cols).max(1.0);
        let rows = f64::from(self.player.tape().rows).max(1.0);
        let pad_x = 12.0;
        let pad_y = 10.0;
        let cell_w = ((css_w - pad_x * 2.0) / cols).max(6.0);
        let cell_h = ((css_h - pad_y * 2.0) / rows).max(12.0);

        self.ctx.set_font(FONT_SPEC);
        self.ctx.set_text_baseline("top");
        for span in self.player.row_spans() {
            let x = pad_x + f64::from(span.col_start) * cell_w;
            let y = pad_y + f64::from(span.row) * cell_h;
            self.ctx
                .set_fill_style_str(STYLE_COLORS[span.style.as_index()]);
            let _ = self.ctx.fill_text(&span.text, x, y);
        }
        if self.player.cursor_blink_phase() {
            let (row, col) = self.player.cursor();
            let x = pad_x + f64::from(col) * cell_w;
            let y = pad_y + f64::from(row) * cell_h;
            self.ctx
                .set_fill_style_str(STYLE_COLORS[Style::Accent.as_index()]);
            self.ctx
                .fill_rect(x, y, cell_w.min(9.0), (cell_h - 2.0).max(10.0));
        }
    }

    fn flush_telemetry(&mut self, now_ms: f64, force: bool) {
        if !force && (now_ms - self.last_telemetry_ms) < 500.0 {
            return;
        }
        self.last_telemetry_ms = now_ms;
        if let Ok(Some(el)) = self.root.query_selector("[data-sim-metric]") {
            el.set_text_content(Some(&self.player.telemetry.format_metric_ascii()));
        }
        if let Ok(Some(el)) = self.root.query_selector("[data-sim-readout]") {
            el.set_text_content(Some(&self.player.readout_ascii()));
        }
    }
}

fn perf_now(win: &Window) -> f64 {
    win.performance().map_or(0.0, |p| p.now())
}

fn fallback_tape() -> TermTape {
    TermTape {
        cols: 80,
        rows: 22,
        loop_pause_ms: 1500,
        transcript_sha256: [0; 32],
        frames: vec![TapeFrame {
            at_ms: 0,
            op: FrameOp::Line,
            style: Style::Dim,
            typing_ms_per_char: 0,
            text: "termsim: awaiting .termtape...".to_string(),
        }],
    }
}

fn wire_controls(state: &Rc<RefCell<StageRuntime>>, win: &Window) {
    let root = state.borrow().root.clone();

    if let Ok(Some(btn)) = root.query_selector("[data-sim-toggle]") {
        let st = Rc::clone(state);
        let cb = Closure::<dyn FnMut()>::new(move || {
            let mut rt = st.borrow_mut();
            let paused = rt.player.toggle_pause();
            sync_toggle_button(&rt.root, paused);
            rt.flush_telemetry(0.0, true);
        });
        let _ = btn.add_event_listener_with_callback("click", cb.as_ref().unchecked_ref());
        cb.forget();
    }

    if let Ok(Some(btn)) = root.query_selector("[data-sim-reset]") {
        let st = Rc::clone(state);
        let cb = Closure::<dyn FnMut()>::new(move || {
            let mut rt = st.borrow_mut();
            rt.player.reset();
            rt.flush_telemetry(0.0, true);
        });
        let _ = btn.add_event_listener_with_callback("click", cb.as_ref().unchecked_ref());
        cb.forget();
    }

    if let Ok(Some(btn)) = root.query_selector("[data-sim-step]") {
        let st = Rc::clone(state);
        let cb = Closure::<dyn FnMut()>::new(move || {
            let mut rt = st.borrow_mut();
            rt.player.set_paused(true);
            sync_toggle_button(&rt.root, true);
            rt.player.step_next();
            rt.flush_telemetry(0.0, true);
        });
        let _ = btn.add_event_listener_with_callback("click", cb.as_ref().unchecked_ref());
        cb.forget();
    }

    if let Ok(Some(sel)) = root.query_selector("[data-sim-speed]") {
        let st = Rc::clone(state);
        let sel_c = sel.clone();
        let cb = Closure::<dyn FnMut()>::new(move || {
            if let Ok(input) = sel_c.clone().dyn_into::<HtmlSelectElement>() {
                let raw = input.value();
                let x10 = parse_speed_x10(&raw);
                let mut rt = st.borrow_mut();
                rt.player.set_speed_x10(x10);
                rt.flush_telemetry(0.0, true);
            }
        });
        let _ = sel.add_event_listener_with_callback("change", cb.as_ref().unchecked_ref());
        cb.forget();
    }

    if let Ok(Some(btn)) = root.query_selector("[data-sim-fullscreen]") {
        let root_c = root.clone();
        let cb = Closure::<dyn FnMut()>::new(move || {
            let _ = root_c.request_fullscreen();
        });
        let _ = btn.add_event_listener_with_callback("click", cb.as_ref().unchecked_ref());
        cb.forget();
    }

    if let Ok(Some(btn)) = root.query_selector("[data-sim-copy]") {
        let st = Rc::clone(state);
        let win_c = win.clone();
        let cb = Closure::<dyn FnMut()>::new(move || {
            let cmd = st.borrow().player.active_prompt().to_string();
            if !cmd.is_empty() {
                let _ = win_c.navigator().clipboard().write_text(&cmd);
            }
        });
        let _ = btn.add_event_listener_with_callback("click", cb.as_ref().unchecked_ref());
        cb.forget();
    }
}

fn parse_speed_x10(raw: &str) -> u16 {
    match raw.trim() {
        "0.5" | "0.5x" => 5,
        "2" | "2.0" | "2x" => 20,
        "4" | "4.0" | "4x" => 40,
        _ => 10,
    }
}

fn attach_visibility_observer(root: &Element, visible: Rc<Cell<bool>>) {
    let cb = Closure::<dyn FnMut(Array)>::new(move |entries: Array| {
        for item in entries.iter() {
            if let Ok(entry) = item.dyn_into::<IntersectionObserverEntry>() {
                visible.set(entry.is_intersecting());
            }
        }
    });
    if let Ok(obs) = IntersectionObserver::new(cb.as_ref().unchecked_ref()) {
        obs.observe(root);
        std::mem::forget(obs);
    }
    cb.forget();
}

fn fetch_and_load_tape(state: Rc<RefCell<StageRuntime>>, win: &Window, url: &str) {
    let promise: Promise = win.fetch_with_str(url);
    let win_c = win.clone();
    let on_resp = Closure::<dyn FnMut(JsValue)>::new(move |val: JsValue| {
        let Ok(resp) = val.dyn_into::<Response>() else {
            return;
        };
        if !resp.ok() {
            return;
        }
        let Ok(buf_promise) = resp.array_buffer() else {
            return;
        };
        let st = Rc::clone(&state);
        let win_inner = win_c.clone();
        let on_buf = Closure::<dyn FnMut(JsValue)>::new(move |ab: JsValue| {
            let bytes = Uint8Array::new(&ab).to_vec();
            if let Ok(tape) = decode_tape(&bytes) {
                let mut rt = st.borrow_mut();
                let boot_ms = (perf_now(&win_inner) - rt.boot_start_ms).max(0.0).round() as u32;
                let mut player = TerminalPlayer::new(tape);
                player.telemetry.boot_ms = boot_ms;
                rt.player = player;
                if let Ok(Some(poster)) = rt.root.query_selector("[data-sim-poster]") {
                    if let Ok(el) = poster.dyn_into::<HtmlElement>() {
                        el.set_hidden(true);
                    }
                }
                let _ = rt.root.set_attribute("data-termsim-mounted", "1");
                let now = perf_now(&win_inner);
                rt.render_if_dirty(&win_inner, now);
                rt.flush_telemetry(now, true);
            }
        });
        let _ = buf_promise.then(&on_buf);
        on_buf.forget();
    });
    let _ = promise.then(&on_resp);
    on_resp.forget();
}

type RafSlot = Rc<RefCell<Option<Closure<dyn FnMut(f64)>>>>;

fn mount_stage(win: &Window, root: &Element) {
    let Ok(Some(canvas_el)) = root.query_selector("canvas[data-sim-canvas]") else {
        return;
    };
    let Ok(canvas) = canvas_el.dyn_into::<HtmlCanvasElement>() else {
        return;
    };
    let Ok(Some(ctx_obj)) = canvas.get_context("2d") else {
        return;
    };
    let Ok(ctx) = ctx_obj.dyn_into::<CanvasRenderingContext2d>() else {
        return;
    };

    let _ = root.set_attribute("data-termsim-mounted", "1");
    let boot_start_ms = perf_now(win);
    let runtime = Rc::new(RefCell::new(StageRuntime {
        root: root.clone(),
        canvas,
        ctx,
        player: TerminalPlayer::new(fallback_tape()),
        last_ts_ms: None,
        last_telemetry_ms: 0.0,
        boot_start_ms,
    }));

    wire_controls(&runtime, win);

    let visible = Rc::new(Cell::new(true));
    attach_visibility_observer(root, Rc::clone(&visible));

    if let Some(url) = root.get_attribute("data-term-tape-url") {
        if !url.is_empty() {
            fetch_and_load_tape(Rc::clone(&runtime), win, &url);
        }
    }

    let raf_cell: RafSlot = Rc::new(RefCell::new(None));
    let raf_clone = Rc::clone(&raf_cell);
    let win_c = win.clone();
    let st = Rc::clone(&runtime);
    *raf_clone.borrow_mut() = Some(Closure::new(move |ts_ms: f64| {
        if visible.get() {
            let mut rt = st.borrow_mut();
            let dt = rt
                .last_ts_ms
                .map_or(16u64, |prev| (ts_ms - prev).clamp(0.0, 50.0) as u64);
            rt.player.tick(dt);
            rt.render_if_dirty(&win_c, ts_ms);
            rt.flush_telemetry(ts_ms, false);
            rt.last_ts_ms = Some(ts_ms);
        }
        if let Some(cb) = raf_cell.borrow().as_ref() {
            let f: &Function = cb.as_ref().unchecked_ref();
            let _ = win_c.request_animation_frame(f);
        }
    }));

    if let Some(cb) = raf_clone.borrow().as_ref() {
        let f: &Function = cb.as_ref().unchecked_ref();
        let _ = win.request_animation_frame(f);
    };
}

/// Mount all `[data-sim-root][data-term-tape-url]` terminal simulation stages in the document.
#[wasm_bindgen]
pub fn boot_all() {
    let Some(win) = web_sys::window() else {
        return;
    };
    let Some(doc): Option<Document> = win.document() else {
        return;
    };
    let Ok(nodes) = doc.query_selector_all("[data-sim-root][data-term-tape-url]") else {
        return;
    };
    for i in 0..nodes.length() {
        if let Some(node) = nodes.item(i) {
            if let Ok(el) = node.dyn_into::<Element>() {
                if el.get_attribute("data-termsim-mounted").as_deref() == Some("1") {
                    continue;
                }
                mount_stage(&win, &el);
            }
        }
    }
}

/// Automatic WASM module entrypoint.
#[wasm_bindgen(start)]
pub fn start() {
    boot_all();
}
