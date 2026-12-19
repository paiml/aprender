//! Wave 22B (`SIM-GPU-001` Phase 1): Live WebGL2 Context Probing (`probe_webgl2_context`),
//! Real GLSL ES 3.00 Render Pass + `readPixels` Readback (`verify_webgl2_canvas_render`),
//! and Anti-Vacuity CDP Clipped-Canvas Multi-Color Visual Entropy Assertion
//! (`assert_canvas_visual_entropy`) per Fable52 P0 #4.

use crate::result::{ProbarError, ProbarResult};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

#[cfg(feature = "browser")]
use crate::browser::Page;

/// Live WebGL2 context metadata returned by [`Page::probe_webgl2_context`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WebGl2ContextInfo {
    /// True when `canvas.getContext("webgl2")` succeeded.
    pub available: bool,
    /// `gl.getParameter(gl.VENDOR)`.
    pub vendor: String,
    /// `gl.getParameter(gl.RENDERER)`.
    pub renderer: String,
    /// `gl.getParameter(gl.VERSION)`.
    pub version: String,
    /// `gl.getParameter(gl.SHADING_LANGUAGE_VERSION)`.
    pub shading_language_version: String,
    /// `gl.getParameter(gl.MAX_TEXTURE_SIZE)`.
    pub max_texture_size: u32,
    /// Diagnostic error if WebGL2 context creation failed.
    pub error: Option<String>,
}

/// Result of a real GLSL ES 3.00 (`#version 300 es`) render pass + `gl.readPixels` readback.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WebGl2RenderResult {
    /// True when GLSL ES 3.00 compile, link, draw, and `readPixels` succeeded.
    pub ok: bool,
    /// Canvas width in pixels.
    pub width: u32,
    /// Canvas height in pixels.
    pub height: u32,
    /// Center pixel `[R, G, B, A]` read back via `gl.readPixels`.
    pub center_rgba: [u8; 4],
    /// Diagnostic error message on failure.
    pub error: Option<String>,
}

/// Anti-vacuity visual entropy metrics computed from a real PNG screenshot of a canvas.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CanvasEntropyReport {
    /// Decoded PNG width in pixels.
    pub width: u32,
    /// Decoded PNG height in pixels.
    pub height: u32,
    /// Distinct quantized RGB buckets (`(r>>4, g>>4, b>>4)`) observed.
    pub distinct_rgb_buckets: usize,
    /// Fraction (`0.0..=1.0`) of pixels differing from the dominant background bucket.
    pub non_background_ratio: f64,
}

/// Compute quantized multi-color RGB entropy from a raw PNG image buffer.
#[cfg(feature = "media")]
pub fn analyze_png_visual_entropy(png_bytes: &[u8]) -> ProbarResult<CanvasEntropyReport> {
    let img = image::load_from_memory(png_bytes)
        .map_err(|e| ProbarError::PageError {
            message: format!("analyze_png_visual_entropy PNG decode failed: {e}"),
        })?
        .to_rgba8();
    let (width, height) = img.dimensions();
    let total = usize::try_from(u64::from(width) * u64::from(height)).unwrap_or(0);
    if total == 0 {
        return Err(ProbarError::PageError {
            message: "analyze_png_visual_entropy received 0x0 image".to_string(),
        });
    }
    let mut bucket_counts: std::collections::HashMap<(u8, u8, u8), usize> =
        std::collections::HashMap::new();
    let mut buckets: HashSet<(u8, u8, u8)> = HashSet::new();
    for px in img.pixels() {
        let key = (px[0] >> 4, px[1] >> 4, px[2] >> 4);
        buckets.insert(key);
        *bucket_counts.entry(key).or_insert(0) += 1;
    }
    let dominant = bucket_counts.values().copied().max().unwrap_or(0);
    let non_bg = total.saturating_sub(dominant);
    let non_background_ratio = non_bg as f64 / total as f64;
    Ok(CanvasEntropyReport {
        width,
        height,
        distinct_rgb_buckets: buckets.len(),
        non_background_ratio,
    })
}

#[cfg(not(feature = "media"))]
fn paeth_predictor(a: u8, b: u8, c: u8) -> u8 {
    let p = i32::from(a) + i32::from(b) - i32::from(c);
    let pa = (p - i32::from(a)).abs();
    let pb = (p - i32::from(b)).abs();
    let pc = (p - i32::from(c)).abs();
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}

/// Compute quantized multi-color RGB entropy from a raw PNG buffer using `flate2`
/// with full PNG scanline unfiltering (None/Sub/Up/Avg/Paeth) and 64 MiB zip-bomb cap.
#[cfg(not(feature = "media"))]
pub fn analyze_png_visual_entropy(png_bytes: &[u8]) -> ProbarResult<CanvasEntropyReport> {
    use std::io::Read;
    if png_bytes.len() < 33 || &png_bytes[..8] != b"\x89PNG\r\n\x1a\n" {
        return Err(ProbarError::PageError {
            message: "analyze_png_visual_entropy: invalid PNG signature".to_string(),
        });
    }
    let width = u32::from_be_bytes([png_bytes[16], png_bytes[17], png_bytes[18], png_bytes[19]]);
    let height = u32::from_be_bytes([png_bytes[20], png_bytes[21], png_bytes[22], png_bytes[23]]);
    let bit_depth = png_bytes[24];
    let color_type = png_bytes[25];
    if width == 0 || height == 0 || bit_depth != 8 {
        return Err(ProbarError::PageError {
            message: format!("Unsupported PNG dimensions/depth: {width}x{height}@{bit_depth}b"),
        });
    }
    let bpp: usize = match color_type {
        6 => 4, // RGBA
        2 => 3, // RGB
        other => {
            return Err(ProbarError::PageError {
                message: format!("Unsupported PNG color_type {other} (expected 2=RGB or 6=RGBA)"),
            });
        }
    };
    let row_bytes = (width as usize)
        .checked_mul(bpp)
        .ok_or_else(|| ProbarError::PageError {
            message: "PNG row_bytes overflow".to_string(),
        })?;
    let stride = row_bytes
        .checked_add(1)
        .ok_or_else(|| ProbarError::PageError {
            message: "PNG stride overflow".to_string(),
        })?;
    let expected_raw =
        stride
            .checked_mul(height as usize)
            .ok_or_else(|| ProbarError::PageError {
                message: "PNG size overflow".to_string(),
            })?;
    const MAX_RAW_BYTES: usize = 64 * 1024 * 1024;
    if expected_raw > MAX_RAW_BYTES {
        return Err(ProbarError::PageError {
            message: format!("PNG decompressed size {expected_raw} exceeds 64 MiB cap"),
        });
    }

    let mut idat = Vec::new();
    let mut pos = 8usize;
    while let Some(hdr_end) = pos.checked_add(8) {
        if hdr_end > png_bytes.len() {
            break;
        }
        let len = u32::from_be_bytes([
            png_bytes[pos],
            png_bytes[pos + 1],
            png_bytes[pos + 2],
            png_bytes[pos + 3],
        ]) as usize;
        let Some(data_end) = hdr_end.checked_add(len) else {
            break;
        };
        let Some(next_pos) = data_end.checked_add(4) else {
            break;
        };
        if next_pos > png_bytes.len() {
            break;
        }
        if &png_bytes[pos + 4..hdr_end] == b"IDAT" {
            idat.extend_from_slice(&png_bytes[hdr_end..data_end]);
        }
        pos = next_pos;
    }
    let mut raw = Vec::with_capacity(expected_raw.min(1024 * 1024));
    flate2::read::ZlibDecoder::new(idat.as_slice())
        .take((expected_raw + 1) as u64)
        .read_to_end(&mut raw)
        .map_err(|e| ProbarError::PageError {
            message: format!("analyze_png_visual_entropy zlib decode failed: {e}"),
        })?;
    if raw.len() < expected_raw {
        return Err(ProbarError::PageError {
            message: "Truncated PNG IDAT scanlines".to_string(),
        });
    }

    let mut prev_row = vec![0u8; row_bytes];
    let mut cur_row = vec![0u8; row_bytes];
    let mut bucket_counts: std::collections::HashMap<(u8, u8, u8), usize> =
        std::collections::HashMap::new();
    let mut buckets: HashSet<(u8, u8, u8)> = HashSet::new();
    let mut total = 0usize;

    for row in raw[..expected_raw].chunks_exact(stride) {
        let filter = row[0];
        let src = &row[1..];
        for i in 0..row_bytes {
            let left = if i >= bpp { cur_row[i - bpp] } else { 0 };
            let up = prev_row[i];
            let up_left = if i >= bpp { prev_row[i - bpp] } else { 0 };
            cur_row[i] = match filter {
                0 => src[i],
                1 => src[i].wrapping_add(left),
                2 => src[i].wrapping_add(up),
                3 => src[i].wrapping_add(((u16::from(left) + u16::from(up)) / 2) as u8),
                4 => src[i].wrapping_add(paeth_predictor(left, up, up_left)),
                _ => src[i],
            };
        }
        for px in cur_row.chunks_exact(bpp) {
            let key = (px[0] >> 4, px[1] >> 4, px[2] >> 4);
            buckets.insert(key);
            *bucket_counts.entry(key).or_insert(0) += 1;
            total += 1;
        }
        prev_row.copy_from_slice(&cur_row);
    }
    let dominant = bucket_counts.values().copied().max().unwrap_or(0);
    let non_bg = total.saturating_sub(dominant);
    Ok(CanvasEntropyReport {
        width,
        height,
        distinct_rgb_buckets: buckets.len(),
        non_background_ratio: non_bg as f64 / total as f64,
    })
}

#[cfg(feature = "browser")]
mod webgl2_impl {
    use super::*;
    use base64::Engine;
    use chromiumoxide::cdp::browser_protocol::page::{
        CaptureScreenshotFormat, CaptureScreenshotParams, Viewport,
    };

    fn page_err(message: impl Into<String>) -> ProbarError {
        ProbarError::PageError {
            message: message.into(),
        }
    }

    impl Page {
        /// Probe a real live WebGL2 rendering context inside the browser.
        pub async fn probe_webgl2_context(&self) -> ProbarResult<WebGl2ContextInfo> {
            let js = r#"(() => {
  let gl = null;
  try {
    const c = document.createElement("canvas");
    gl = c.getContext("webgl2");
    if (!gl) {
      return JSON.stringify({
        available: false, vendor: "", renderer: "", version: "",
        shading_language_version: "", max_texture_size: 0, error: "getContext('webgl2') returned null"
      });
    }
    return JSON.stringify({
      available: true,
      vendor: String(gl.getParameter(gl.VENDOR) || ""),
      renderer: String(gl.getParameter(gl.RENDERER) || ""),
      version: String(gl.getParameter(gl.VERSION) || ""),
      shading_language_version: String(gl.getParameter(gl.SHADING_LANGUAGE_VERSION) || ""),
      max_texture_size: Number(gl.getParameter(gl.MAX_TEXTURE_SIZE) || 0),
      error: null
    });
  } catch (e) {
    return JSON.stringify({
      available: false, vendor: "", renderer: "", version: "",
      shading_language_version: "", max_texture_size: 0, error: String(e)
    });
  } finally {
    try { gl?.getExtension("WEBGL_lose_context")?.loseContext(); } catch (_) {}
  }
})()"#;
            let raw: String = self.eval_wasm(js).await?;
            serde_json::from_str(&raw)
                .map_err(|e| page_err(format!("probe_webgl2_context parse failed: {e}")))
        }

        /// Execute a real GLSL ES 3.00 (`#version 300 es`) vertex+fragment render pass on
        /// a WebGL2 `<canvas>` and read back the center pixel `[R,G,B,A]` via `gl.readPixels`.
        pub async fn verify_webgl2_canvas_render(
            &self,
            width: u32,
            height: u32,
            color_rgba: [f64; 4],
        ) -> ProbarResult<WebGl2RenderResult> {
            let w = width.clamp(16, 1024);
            let h = height.clamp(16, 1024);
            if color_rgba
                .iter()
                .any(|c| !c.is_finite() || *c < 0.0 || *c > 1.0)
            {
                return Err(page_err(
                    "verify_webgl2_canvas_render color_rgba components must be finite in 0.0..=1.0",
                ));
            }
            let [r, g, b, a] = color_rgba;
            let js = format!(
                r#"(() => {{
  let gl = null, prog = null, vs = null, fs = null;
  try {{
    const canvas = document.createElement("canvas");
    canvas.width = {w};
    canvas.height = {h};
    gl = canvas.getContext("webgl2", {{ preserveDrawingBuffer: true }});
    if (!gl) return JSON.stringify({{ ok:false, width:{w}, height:{h}, center_rgba:[0,0,0,0], error:"webgl2 unavailable" }});
    const vsSrc = `#version 300 es
      const vec2 pos[3] = vec2[3](vec2(-1.0,-1.0), vec2(3.0,-1.0), vec2(-1.0,3.0));
      void main() {{ gl_Position = vec4(pos[gl_VertexID], 0.0, 1.0); }}
    `;
    const fsSrc = `#version 300 es
      precision mediump float;
      out vec4 fragColor;
      void main() {{ fragColor = vec4({r:.6}, {g:.6}, {b:.6}, {a:.6}); }}
    `;
    const compile = (type, src) => {{
      const s = gl.createShader(type);
      gl.shaderSource(s, src);
      gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
      return s;
    }};
    prog = gl.createProgram();
    vs = compile(gl.VERTEX_SHADER, vsSrc);
    fs = compile(gl.FRAGMENT_SHADER, fsSrc);
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));
    gl.viewport(0, 0, {w}, {h});
    gl.useProgram(prog);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    const px = new Uint8Array(4);
    gl.readPixels(Math.floor({w}/2), Math.floor({h}/2), 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px);
    return JSON.stringify({{ ok:true, width:{w}, height:{h}, center_rgba:[px[0],px[1],px[2],px[3]], error:null }});
  }} catch (e) {{
    return JSON.stringify({{ ok:false, width:{w}, height:{h}, center_rgba:[0,0,0,0], error:String(e) }});
  }} finally {{
    try {{ if (prog && gl) gl.deleteProgram(prog); }} catch (_) {{}}
    try {{ if (vs && gl) gl.deleteShader(vs); }} catch (_) {{}}
    try {{ if (fs && gl) gl.deleteShader(fs); }} catch (_) {{}}
    try {{ gl?.getExtension("WEBGL_lose_context")?.loseContext(); }} catch (_) {{}}
  }}
}})()"#
            );
            let raw: String = self.eval_wasm(&js).await?;
            serde_json::from_str(&raw)
                .map_err(|e| page_err(format!("verify_webgl2_canvas_render parse failed: {e}")))
        }

        /// Capture a CDP screenshot clipped to `selector`'s bounding box and assert non-vacuous
        /// multi-color visual entropy (`>= min_distinct_buckets` and `>= min_non_bg_ratio`).
        pub async fn assert_canvas_visual_entropy(
            &self,
            selector: &str,
            min_distinct_buckets: usize,
            min_non_bg_ratio: f64,
        ) -> ProbarResult<CanvasEntropyReport> {
            let bb = self.element_bounding_box(selector).await?;
            if bb.width <= 0.0 || bb.height <= 0.0 {
                return Err(page_err(format!(
                    "assert_canvas_visual_entropy: {selector:?} has 0x0 bounding box"
                )));
            }
            let inner = self
                .cdp_page()
                .await
                .ok_or_else(|| page_err("assert_canvas_visual_entropy requires live CDP page"))?;
            let clip = Viewport {
                x: bb.x,
                y: bb.y,
                width: bb.width,
                height: bb.height,
                scale: 1.0,
            };
            let params = CaptureScreenshotParams::builder()
                .format(CaptureScreenshotFormat::Png)
                .clip(clip)
                .build();
            let resp = inner
                .execute(params)
                .await
                .map_err(|e| page_err(format!("Page.captureScreenshot(clip) failed: {e}")))?;
            let b64: String = resp.data.clone().into();
            let bytes = base64::engine::general_purpose::STANDARD
                .decode(b64)
                .map_err(|e| page_err(format!("screenshot base64 decode failed: {e}")))?;
            let report = analyze_png_visual_entropy(&bytes)?;
            if report.distinct_rgb_buckets < min_distinct_buckets
                || report.non_background_ratio < min_non_bg_ratio
            {
                return Err(page_err(format!(
                    "Canvas {selector:?} failed visual entropy check: buckets={} (min {}), non_bg_ratio={:.4} (min {:.4})",
                    report.distinct_rgb_buckets,
                    min_distinct_buckets,
                    report.non_background_ratio,
                    min_non_bg_ratio
                )));
            }
            Ok(report)
        }
    }
}

#[cfg(all(test, feature = "media"))]
mod tests {
    use super::*;

    #[test]
    fn png_visual_entropy_distinguishes_solid_from_multicolor() {
        let mut solid = image::RgbaImage::from_pixel(16, 16, image::Rgba([15, 23, 42, 255]));
        let mut solid_buf = Vec::new();
        image::DynamicImage::ImageRgba8(solid.clone())
            .write_to(
                &mut std::io::Cursor::new(&mut solid_buf),
                image::ImageFormat::Png,
            )
            .unwrap();
        let solid_rep = analyze_png_visual_entropy(&solid_buf).unwrap();
        assert_eq!(solid_rep.distinct_rgb_buckets, 1);
        assert_eq!(solid_rep.non_background_ratio, 0.0);

        for x in 0..8 {
            solid.put_pixel(x, 0, image::Rgba([255, 0, 0, 255]));
            solid.put_pixel(x, 1, image::Rgba([0, 255, 0, 255]));
            solid.put_pixel(x, 2, image::Rgba([0, 0, 255, 255]));
        }
        let mut multi_buf = Vec::new();
        image::DynamicImage::ImageRgba8(solid)
            .write_to(
                &mut std::io::Cursor::new(&mut multi_buf),
                image::ImageFormat::Png,
            )
            .unwrap();
        let multi_rep = analyze_png_visual_entropy(&multi_buf).unwrap();
        assert!(multi_rep.distinct_rgb_buckets >= 4);
        assert!(multi_rep.non_background_ratio > 0.05);
    }
}
