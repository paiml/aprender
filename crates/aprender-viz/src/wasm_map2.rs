//! MAP-2 browser smoke export (APR-MAP-001 row MAP-2, PMAT-7510).
//!
//! `map2_smoke_draw` projects one fixed lon/lat square with Mercator, fills it with the
//! even-odd polygon fill, and puts the framebuffer on a canvas appended to the page body.
//! `scripts/check_map2_smoke.sh` reads the canvas pixels back from a headless Chrome
//! screenshot and compares them with the colours below.
//!
//! This is a test export for one projected polygon. It is not a plotting API.

use wasm_bindgen::prelude::*;
use wasm_bindgen::{Clamped, JsCast};
use web_sys::{CanvasRenderingContext2d, HtmlCanvasElement, ImageData};

use crate::color::Rgba;
use crate::framebuffer::Framebuffer;
use crate::geo::{fill_polygon_even_odd, Mercator, Projection};

/// Canvas side in pixels. The smoke page shows this square at 1:1.
pub const MAP2_SIDE: u32 = 256;

/// Pixels per projected unit. The Mercator radius is 1, so the square's half-width is
/// 20 degrees = 0.349 units = about 97.7 px. The square spans x in about [30.3, 225.7] and
/// y in about [28.2, 227.8].
pub const MAP2_SCALE: f64 = 280.0;

/// Fill colour of the smoke polygon. The smoke script expects exactly this value.
pub const MAP2_FILL: Rgba = Rgba::rgb(31, 119, 180);

/// Canvas background. Pixels outside the polygon must hold exactly this value.
pub const MAP2_BACKGROUND: Rgba = Rgba::WHITE;

fn js_err(e: impl std::fmt::Display) -> JsValue {
    JsValue::from_str(&e.to_string())
}

/// The one projected polygon: a lon/lat square of 20 degrees either side of (0, 0), mapped by
/// Mercator and then into canvas pixels with y pointing down.
fn smoke_rings() -> Result<Vec<Vec<(f64, f64)>>, JsValue> {
    let proj = Mercator::new(0.0, 1.0).map_err(js_err)?;
    let half = f64::from(MAP2_SIDE) / 2.0;
    let corners = [(-20.0, -20.0), (20.0, -20.0), (20.0, 20.0), (-20.0, 20.0)];
    let mut ring = Vec::with_capacity(corners.len());
    for (lon, lat) in corners {
        let (x, y) = proj.forward(lon, lat).map_err(js_err)?;
        ring.push((half + x * MAP2_SCALE, half - y * MAP2_SCALE));
    }
    Ok(vec![ring])
}

/// Draw the smoke polygon onto a new canvas appended to `document.body`.
///
/// # Errors
///
/// Returns a JS error if the projection or the fill refuses its input, or if the page has no
/// window, document, body, or 2d canvas context.
#[wasm_bindgen]
pub fn map2_smoke_draw() -> Result<(), JsValue> {
    let mut fb = Framebuffer::new(MAP2_SIDE, MAP2_SIDE).map_err(js_err)?;
    fb.clear(MAP2_BACKGROUND);
    fill_polygon_even_odd(&mut fb, &smoke_rings()?, MAP2_FILL).map_err(js_err)?;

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
