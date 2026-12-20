//! Target-neutral RGBA8 `ImageData` blit dispatcher (tested natively, called by `Canvas2DRenderer`).
use presentar_core::{draw::DrawCommand, Rect};

/// Sink receiving validated 1:1 RGBA8 blits and surfacing rendering errors (no silent drops).
pub trait ImageDataSink {
    /// Blit `width` x `height` RGBA8 pixels at `(x, y)`.
    fn blit_rgba(&mut self, x: f64, y: f64, w: u32, h: u32, rgba: &[u8]) -> Result<(), String>;
    /// Report a Jidoka error instead of silently swallowing it.
    fn report_error(&mut self, msg: &str);
}

/// Validate and dispatch a `DrawCommand::ImageData` payload to `sink`.
pub fn render_image_data<S: ImageDataSink>(
    sink: &mut S,
    bounds: Rect,
    w: u32,
    h: u32,
    rgba: &[u8],
) -> Result<(), String> {
    let (x, y) = DrawCommand::validate_image_data(bounds, w, h, rgba).map_err(|why| {
        let msg = format!("JIDOKA: invalid ImageData: {why}");
        sink.report_error(&msg);
        msg
    })?;
    sink.blit_rgba(x, y, w, h, rgba)
        .inspect_err(|e| sink.report_error(e))
}

#[cfg(test)]
#[path = "image_data_tests.rs"]
mod tests;
