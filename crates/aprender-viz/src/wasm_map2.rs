//! MAP-2 browser smoke export (APR-MAP-001 row MAP-2, PMAT-7510).
//!
//! `map2_smoke_draw` renders the target-neutral frame from `map2_frame` and puts it on a canvas
//! appended to the page body. `scripts/check_map2_smoke.sh` reads the canvas pixels back from a
//! headless Chrome screenshot and compares them with the colours in `map2_frame`.

use wasm_bindgen::prelude::*;
use wasm_bindgen::{Clamped, JsCast};
use web_sys::{CanvasRenderingContext2d, HtmlCanvasElement, ImageData};

use crate::map2_frame::{render_smoke_frame, MAP2_SIDE};

fn js_err(e: impl std::fmt::Display) -> JsValue {
    JsValue::from_str(&e.to_string())
}

/// Draw the smoke frame onto a new canvas appended to `document.body`.
///
/// # Errors
///
/// Returns a JS error if the frame refuses to render, or if the page has no window, document,
/// body, or 2d canvas context.
#[wasm_bindgen]
pub fn map2_smoke_draw() -> Result<(), JsValue> {
    let fb = render_smoke_frame().map_err(js_err)?;

    let window = web_sys::window().ok_or_else(|| JsValue::from_str("no window"))?;
    let document = window.document().ok_or_else(|| JsValue::from_str("no document"))?;
    let body = document.body().ok_or_else(|| JsValue::from_str("no body"))?;
    let canvas: HtmlCanvasElement = document.create_element("canvas")?.dyn_into()?;
    canvas.set_width(MAP2_SIDE);
    canvas.set_height(MAP2_SIDE);
    canvas.set_id("map2-smoke");
    let ctx: CanvasRenderingContext2d =
        canvas.get_context("2d")?.ok_or_else(|| JsValue::from_str("no 2d context"))?.dyn_into()?;
    let image =
        ImageData::new_with_u8_clamped_array_and_sh(Clamped(fb.pixels()), MAP2_SIDE, MAP2_SIDE)?;
    ctx.put_image_data(&image, 0.0, 0.0)?;
    body.append_child(&canvas)?;
    Ok(())
}
