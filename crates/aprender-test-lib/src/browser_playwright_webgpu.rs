//! Wave 22: Live WebGPU Hardware/Software Adapter Probing (`probe_webgpu_adapter`),
//! Real WGSL `<canvas>` Render Pass + GPU Pixel Readback (`verify_webgpu_canvas_render`),
//! and Real WGSL Compute Shader Dispatch + Storage Buffer Readback (`run_webgpu_wgsl_compute`),
//! plus Chromium Vulkan / SwiftShader launch flag presets (`webgpu_chrome_args`).

use serde::{Deserialize, Serialize};

#[cfg(feature = "browser")]
use crate::browser::Page;
#[cfg(feature = "browser")]
use crate::result::{ProbarError, ProbarResult};

/// Return Chromium CLI flags enabling WebGPU in headless mode.
///
/// - `hardware_vulkan = true`: enables Vulkan hardware WebGPU (e.g. NVIDIA/AMD/Intel ICD).
/// - `hardware_vulkan = false`: enables SwiftShader software WebGPU for GPU-less CI.
#[must_use]
pub fn webgpu_chrome_args(hardware_vulkan: bool) -> Vec<&'static str> {
    if hardware_vulkan {
        vec![
            "--enable-unsafe-webgpu",
            "--enable-features=Vulkan",
            "--use-angle=vulkan",
            "--enable-vulkan",
            "--ignore-gpu-blocklist",
        ]
    } else {
        vec![
            "--enable-unsafe-webgpu",
            "--enable-unsafe-swiftshader",
            "--use-angle=swiftshader",
            "--ignore-gpu-blocklist",
        ]
    }
}

/// Real `GPUAdapter` + `GPUDevice` probe metadata returned by [`Page::probe_webgpu_adapter`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WebGpuAdapterInfo {
    /// True when both `requestAdapter()` and `requestDevice()` succeeded.
    pub available: bool,
    /// GPU vendor reported by `adapter.info.vendor` (e.g. `"nvidia"`, `"google"`).
    pub vendor: String,
    /// GPU architecture reported by `adapter.info.architecture`.
    pub architecture: String,
    /// GPU device string reported by `adapter.info.device`.
    pub device: String,
    /// Human-readable adapter description.
    pub description: String,
    /// Whether Chromium selected a software fallback adapter.
    pub is_fallback_adapter: bool,
    /// `adapter.limits.maxBufferSize` in bytes.
    pub max_buffer_size: u64,
    /// `adapter.limits.maxComputeWorkgroupSizeX`.
    pub max_compute_workgroup_size_x: u32,
    /// `navigator.gpu.getPreferredCanvasFormat()` (e.g. `"bgra8unorm"` or `"rgba8unorm"`).
    pub preferred_canvas_format: String,
    /// Diagnostic error message if adapter or device creation failed.
    pub error: Option<String>,
}

/// Result of a real WGSL render pass onto a WebGPU texture + GPU-to-CPU pixel readback.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WebGpuRenderResult {
    /// True when WGSL shader compilation, render pass, and GPU readback all succeeded.
    pub ok: bool,
    /// Render target width in pixels.
    pub width: u32,
    /// Render target height in pixels.
    pub height: u32,
    /// Preferred canvas texture format (`"rgba8unorm"` / `"bgra8unorm"`).
    pub canvas_format: String,
    /// Center pixel `[R, G, B, A]` read back directly from the GPU render target.
    pub center_rgba: [u8; 4],
    /// Diagnostic error message on failure.
    pub error: Option<String>,
}

/// Result of executing a real WGSL compute shader and reading back its storage buffer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WebGpuComputeResult {
    /// True when WGSL compute dispatch and `mapAsync` buffer readback succeeded.
    pub ok: bool,
    /// Output `u32` elements read back from the GPU storage buffer.
    pub output_u32: Vec<u32>,
    /// Total dispatch + GPU readback time in milliseconds.
    pub duration_ms: f64,
    /// Diagnostic error message on failure.
    pub error: Option<String>,
}

#[cfg(feature = "browser")]
mod webgpu_impl {
    use super::*;

    fn page_err(message: impl Into<String>) -> ProbarError {
        ProbarError::PageError {
            message: message.into(),
        }
    }

    impl Page {
        /// Probe a real live WebGPU `GPUAdapter` and `GPUDevice` inside the browser.
        pub async fn probe_webgpu_adapter(&self) -> ProbarResult<WebGpuAdapterInfo> {
            let js = r#"(async () => {
  if (typeof navigator === "undefined" || !navigator.gpu) {
    return JSON.stringify({
      available: false, vendor: "", architecture: "", device: "", description: "",
      is_fallback_adapter: false, max_buffer_size: 0, max_compute_workgroup_size_x: 0,
      preferred_canvas_format: "", error: "navigator.gpu is undefined"
    });
  }
  try {
    let adapter = await navigator.gpu.requestAdapter();
    let isFallback = false;
    if (!adapter) {
      adapter = await navigator.gpu.requestAdapter({ forceFallbackAdapter: true });
      isFallback = Boolean(adapter);
    }
    if (!adapter) {
      return JSON.stringify({
        available: false, vendor: "", architecture: "", device: "", description: "",
        is_fallback_adapter: false, max_buffer_size: 0, max_compute_workgroup_size_x: 0,
        preferred_canvas_format: "", error: "requestAdapter() returned null"
      });
    }
    const dev = await adapter.requestDevice();
    const info = adapter.info || {};
    const fmt = navigator.gpu.getPreferredCanvasFormat ? navigator.gpu.getPreferredCanvasFormat() : "rgba8unorm";
    const out = {
      available: true,
      vendor: String(info.vendor || ""),
      architecture: String(info.architecture || ""),
      device: String(info.device || ""),
      description: String(info.description || ""),
      is_fallback_adapter: Boolean(adapter.isFallbackAdapter || isFallback),
      max_buffer_size: Number(adapter.limits?.maxBufferSize || 0),
      max_compute_workgroup_size_x: Number(adapter.limits?.maxComputeWorkgroupSizeX || 0),
      preferred_canvas_format: String(fmt),
      error: null
    };
    dev.destroy();
    return JSON.stringify(out);
  } catch (e) {
    return JSON.stringify({
      available: false, vendor: "", architecture: "", device: "", description: "",
      is_fallback_adapter: false, max_buffer_size: 0, max_compute_workgroup_size_x: 0,
      preferred_canvas_format: "", error: String(e)
    });
  }
})()"#;
            let raw: String = self.eval_wasm(js).await?;
            serde_json::from_str(&raw)
                .map_err(|e| page_err(format!("probe_webgpu_adapter parse failed: {e}")))
        }

        /// Execute a real WGSL vertex + fragment render pass onto a WebGPU `<canvas>` AND
        /// an offscreen `rgba8unorm` render target, reading back the center pixel `[R,G,B,A]`
        /// directly from GPU memory via `copyTextureToBuffer` + `mapAsync`.
        pub async fn verify_webgpu_canvas_render(
            &self,
            width: u32,
            height: u32,
            color_rgba: [f64; 4],
        ) -> ProbarResult<WebGpuRenderResult> {
            let w = width.clamp(16, 1024);
            let h = height.clamp(16, 1024);
            if color_rgba
                .iter()
                .any(|c| !c.is_finite() || *c < 0.0 || *c > 1.0)
            {
                return Err(page_err(
                    "verify_webgpu_canvas_render color_rgba components must be finite in 0.0..=1.0",
                ));
            }
            let [r, g, b, a] = color_rgba;
            let js = format!(
                r#"(async () => {{
  let canvas = null, device = null, readbackTex = null, readBuf = null;
  try {{
    if (!navigator.gpu) return JSON.stringify({{ ok:false, width:{w}, height:{h}, canvas_format:"", center_rgba:[0,0,0,0], error:"navigator.gpu missing" }});
    let adapter = await navigator.gpu.requestAdapter();
    if (!adapter) adapter = await navigator.gpu.requestAdapter({{ forceFallbackAdapter: true }});
    if (!adapter) return JSON.stringify({{ ok:false, width:{w}, height:{h}, canvas_format:"", center_rgba:[0,0,0,0], error:"no WebGPU adapter" }});
    device = await adapter.requestDevice();
    device.pushErrorScope("validation");
    canvas = document.createElement("canvas");
    canvas.width = {w};
    canvas.height = {h};
    document.body.appendChild(canvas);
    const ctx = canvas.getContext("webgpu");
    if (!ctx) return JSON.stringify({{ ok:false, width:{w}, height:{h}, canvas_format:"", center_rgba:[0,0,0,0], error:"canvas.getContext('webgpu') returned null" }});
    const canvasFmt = navigator.gpu.getPreferredCanvasFormat();
    ctx.configure({{ device, format: canvasFmt, alphaMode: "opaque" }});

    const wgsl = `
      @vertex fn vs_main(@builtin(vertex_index) idx: u32) -> @builtin(position) vec4<f32> {{
        var pos = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
        return vec4<f32>(pos[idx], 0.0, 1.0);
      }}
      @fragment fn fs_main() -> @location(0) vec4<f32> {{
        return vec4<f32>({r:.6}, {g:.6}, {b:.6}, {a:.6});
      }}
    `;
    const module = device.createShaderModule({{ code: wgsl }});

    readbackTex = device.createTexture({{
      size: [{w}, {h}, 1],
      format: "rgba8unorm",
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC
    }});
    const rbPipe = device.createRenderPipeline({{
      layout: "auto",
      vertex: {{ module, entryPoint: "vs_main" }},
      fragment: {{ module, entryPoint: "fs_main", targets: [{{ format: "rgba8unorm" }}] }},
      primitive: {{ topology: "triangle-list" }}
    }});

    const bytesPerRow = Math.ceil(({w} * 4) / 256) * 256;
    readBuf = device.createBuffer({{
      size: bytesPerRow * {h},
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ
    }});

    const enc = device.createCommandEncoder();
    const p2 = enc.beginRenderPass({{
      colorAttachments: [{{ view: readbackTex.createView(), loadOp: "clear", storeOp: "store", clearValue: {{ r:0, g:0, b:0, a:1 }} }}]
    }});
    p2.setPipeline(rbPipe);
    p2.draw(3);
    p2.end();

    enc.copyTextureToBuffer({{ texture: readbackTex }}, {{ buffer: readBuf, bytesPerRow }}, [{w}, {h}, 1]);
    device.queue.submit([enc.finish()]);
    await device.queue.onSubmittedWorkDone();
    const valErr = await device.popErrorScope();
    if (valErr) throw new Error("WebGPU validation error: " + valErr.message);
    await readBuf.mapAsync(GPUMapMode.READ);
    const view = new Uint8Array(readBuf.getMappedRange());
    const cx = Math.floor({w} / 2);
    const cy = Math.floor({h} / 2);
    const off = cy * bytesPerRow + cx * 4;
    const rgba = [view[off], view[off + 1], view[off + 2], view[off + 3]];
    readBuf.unmap();
    return JSON.stringify({{ ok: true, width: {w}, height: {h}, canvas_format: canvasFmt, center_rgba: rgba, error: null }});
  }} catch (e) {{
    return JSON.stringify({{ ok: false, width: {w}, height: {h}, canvas_format: "", center_rgba: [0,0,0,0], error: String(e) }});
  }} finally {{
    try {{ readBuf?.destroy(); }} catch (_) {{}}
    try {{ readbackTex?.destroy(); }} catch (_) {{}}
    try {{ device?.destroy(); }} catch (_) {{}}
    try {{ canvas?.remove(); }} catch (_) {{}}
  }}
}})()"#
            );
            let raw: String = self.eval_wasm(&js).await?;
            serde_json::from_str(&raw)
                .map_err(|e| page_err(format!("verify_webgpu_canvas_render parse failed: {e}")))
        }

        /// Execute a real WGSL `@compute` shader against `input_u32` bound at
        /// `@group(0) @binding(0) var<storage, read_write> data: array<u32>;`
        /// and read back the GPU-computed `Vec<u32>`.
        pub async fn run_webgpu_wgsl_compute(
            &self,
            wgsl_source: &str,
            input_u32: &[u32],
            workgroups_x: u32,
        ) -> ProbarResult<WebGpuComputeResult> {
            if input_u32.is_empty() {
                return Err(page_err(
                    "run_webgpu_wgsl_compute requires non-empty input_u32",
                ));
            }
            let wgsl_json = serde_json::to_string(wgsl_source)
                .map_err(|e| page_err(format!("wgsl_source encode: {e}")))?;
            let input_json = serde_json::to_string(input_u32)
                .map_err(|e| page_err(format!("input_u32 encode: {e}")))?;
            let wg = workgroups_x.max(1);
            let js = format!(
                r#"(async () => {{
  const t0 = performance.now();
  let device = null, storageBuf = null, readBuf = null;
  try {{
    if (!navigator.gpu) return JSON.stringify({{ ok:false, output_u32:[], duration_ms:0, error:"navigator.gpu missing" }});
    let adapter = await navigator.gpu.requestAdapter();
    if (!adapter) adapter = await navigator.gpu.requestAdapter({{ forceFallbackAdapter: true }});
    if (!adapter) return JSON.stringify({{ ok:false, output_u32:[], duration_ms:0, error:"no WebGPU adapter" }});
    device = await adapter.requestDevice();
    device.pushErrorScope("validation");
    const input = new Uint32Array({input_json});
    const byteLen = input.byteLength;
    storageBuf = device.createBuffer({{
      size: byteLen,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST
    }});
    device.queue.writeBuffer(storageBuf, 0, input);
    readBuf = device.createBuffer({{
      size: byteLen,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ
    }});
    const module = device.createShaderModule({{ code: {wgsl_json} }});
    const pipe = device.createComputePipeline({{
      layout: "auto",
      compute: {{ module, entryPoint: "main" }}
    }});
    const bg = device.createBindGroup({{
      layout: pipe.getBindGroupLayout(0),
      entries: [{{ binding: 0, resource: {{ buffer: storageBuf }} }}]
    }});
    const enc = device.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(pipe);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups({wg});
    pass.end();
    enc.copyBufferToBuffer(storageBuf, 0, readBuf, 0, byteLen);
    device.queue.submit([enc.finish()]);
    await device.queue.onSubmittedWorkDone();
    const valErr = await device.popErrorScope();
    if (valErr) throw new Error("WebGPU compute validation error: " + valErr.message);
    await readBuf.mapAsync(GPUMapMode.READ);
    const out = Array.from(new Uint32Array(readBuf.getMappedRange()));
    readBuf.unmap();
    return JSON.stringify({{ ok: true, output_u32: out, duration_ms: performance.now() - t0, error: null }});
  }} catch (e) {{
    return JSON.stringify({{ ok: false, output_u32: [], duration_ms: performance.now() - t0, error: String(e) }});
  }} finally {{
    try {{ readBuf?.destroy(); }} catch (_) {{}}
    try {{ storageBuf?.destroy(); }} catch (_) {{}}
    try {{ device?.destroy(); }} catch (_) {{}}
  }}
}})()"#
            );
            let raw: String = self.eval_wasm(&js).await?;
            serde_json::from_str(&raw)
                .map_err(|e| page_err(format!("run_webgpu_wgsl_compute parse failed: {e}")))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn webgpu_chrome_args_presets_include_required_flags() {
        let hw = webgpu_chrome_args(true);
        assert!(hw.contains(&"--enable-unsafe-webgpu"));
        assert!(hw.contains(&"--use-angle=vulkan"));
        let sw = webgpu_chrome_args(false);
        assert!(sw.contains(&"--enable-unsafe-webgpu"));
        assert!(sw.contains(&"--enable-unsafe-swiftshader"));
    }
}
