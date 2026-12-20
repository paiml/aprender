//! Tier-1 Browser WebGPU 3D Phosphor-Glow renderer (pure Rust WASM + WGSL, zero JS files).
//!
//! Invokes the browser's native `navigator.gpu` WebGPU API via `js_sys` + `JsFuture` so
//! WASM bundles stay compact (~350 KiB) while delivering hardware WebGPU acceleration when
//! available, and cleanly returning `None` (without touching the canvas context) so
//! `Scene3dBackend::init_best` can fall back to WebGL2 -> Canvas2D.

use super::scene3d::{Scene3dRenderEdge, Scene3dRenderNode};
use js_sys::{Array, Float32Array, Function, Object, Promise, Reflect};
use presentar_core::scene3d::ProjectedNode3d;
use std::collections::HashMap;
use wasm_bindgen::{JsCast, JsValue};
use wasm_bindgen_futures::JsFuture;
use web_sys::HtmlCanvasElement;

const GPU_BUFFER_USAGE_COPY_DST: f64 = 0x0008 as f64;
const GPU_BUFFER_USAGE_VERTEX: f64 = 0x0020 as f64;

const NODE_WGSL: &str = r#"
struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec3<f32>,
    @location(2) sel: f32,
};

@vertex
fn vs_main(
    @builtin(vertex_index) vid: u32,
    @location(0) center_rad: vec4<f32>,
    @location(1) col_sel: vec4<f32>,
) -> VsOut {
    var quad = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0, -1.0),
        vec2<f32>(-1.0,  1.0),
        vec2<f32>(-1.0,  1.0),
        vec2<f32>( 1.0, -1.0),
        vec2<f32>( 1.0,  1.0),
    );
    let corner = quad[vid];
    var out: VsOut;
    out.pos = vec4<f32>(center_rad.xy + corner * center_rad.zw, 0.0, 1.0);
    out.uv = corner * 0.5;
    out.color = col_sel.xyz;
    out.sel = col_sel.w;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let r2 = dot(in.uv, in.uv);
    if (r2 > 0.25) { discard; }
    var glow = exp(-r2 * 13.0);
    let core = smoothstep(0.085, 0.015, r2);
    var col = in.color * (0.65 + 0.75 * glow) + vec3<f32>(0.45 * core);
    if (in.sel > 0.5 && r2 > 0.14 && r2 < 0.23) {
        col = vec3<f32>(1.0, 0.69, 0.0);
        glow = 1.0;
    }
    return vec4<f32>(col, clamp(glow * 1.15, 0.0, 1.0));
}
"#;

const EDGE_WGSL: &str = r#"
struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) rgba: vec4<f32>,
};

@vertex
fn vs_main(@location(0) pos: vec2<f32>, @location(1) rgba: vec4<f32>) -> VsOut {
    var out: VsOut;
    out.pos = vec4<f32>(pos, 0.0, 1.0);
    out.rgba = rgba;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    return in.rgba;
}
"#;

/// Live WebGPU device, surface context, and precompiled WGSL pipelines.
pub struct WebGpu3dState {
    device: JsValue,
    queue: JsValue,
    ctx: JsValue,
    node_pipeline: JsValue,
    edge_pipeline: JsValue,
}

fn set_prop(obj: &Object, key: &str, val: JsValue) {
    let _ = Reflect::set(obj, &JsValue::from_str(key), &val);
}

fn call0(target: &JsValue, method: &str) -> Option<JsValue> {
    let f = Reflect::get(target, &JsValue::from_str(method))
        .ok()?
        .dyn_into::<Function>()
        .ok()?;
    f.call0(target).ok()
}

fn call1(target: &JsValue, method: &str, a: &JsValue) -> Option<JsValue> {
    let f = Reflect::get(target, &JsValue::from_str(method))
        .ok()?
        .dyn_into::<Function>()
        .ok()?;
    f.call1(target, a).ok()
}

fn call2(target: &JsValue, method: &str, a: &JsValue, b: &JsValue) -> Option<JsValue> {
    let f = Reflect::get(target, &JsValue::from_str(method))
        .ok()?
        .dyn_into::<Function>()
        .ok()?;
    f.call2(target, a, b).ok()
}

fn call3(target: &JsValue, method: &str, a: &JsValue, b: &JsValue, c: &JsValue) -> Option<JsValue> {
    let f = Reflect::get(target, &JsValue::from_str(method))
        .ok()?
        .dyn_into::<Function>()
        .ok()?;
    f.call3(target, a, b, c).ok()
}

fn additive_blend() -> JsValue {
    let color = Object::new();
    set_prop(&color, "srcFactor", JsValue::from_str("src-alpha"));
    set_prop(&color, "dstFactor", JsValue::from_str("one"));
    set_prop(&color, "operation", JsValue::from_str("add"));

    let alpha = Object::new();
    set_prop(&alpha, "srcFactor", JsValue::from_str("one"));
    set_prop(
        &alpha,
        "dstFactor",
        JsValue::from_str("one-minus-src-alpha"),
    );
    set_prop(&alpha, "operation", JsValue::from_str("add"));

    let blend = Object::new();
    set_prop(&blend, "color", color.into());
    set_prop(&blend, "alpha", alpha.into());
    blend.into()
}

fn vert_attr(loc: u32, offset: u32, fmt: &str) -> JsValue {
    let a = Object::new();
    set_prop(&a, "shaderLocation", JsValue::from_f64(f64::from(loc)));
    set_prop(&a, "offset", JsValue::from_f64(f64::from(offset)));
    set_prop(&a, "format", JsValue::from_str(fmt));
    a.into()
}

fn build_pipeline(
    device: &JsValue,
    wgsl: &str,
    format: &JsValue,
    topology: &str,
    stride: u32,
    step_mode: &str,
    attrs: &[JsValue],
) -> Option<JsValue> {
    let sm_desc = Object::new();
    set_prop(&sm_desc, "code", JsValue::from_str(wgsl));
    let module = call1(device, "createShaderModule", &sm_desc.into())?;

    let attr_arr = Array::new();
    for a in attrs {
        attr_arr.push(a);
    }
    let buf_layout = Object::new();
    set_prop(
        &buf_layout,
        "arrayStride",
        JsValue::from_f64(f64::from(stride)),
    );
    set_prop(&buf_layout, "stepMode", JsValue::from_str(step_mode));
    set_prop(&buf_layout, "attributes", attr_arr.into());
    let buffers = Array::of1(&buf_layout.into());

    let vertex = Object::new();
    set_prop(&vertex, "module", module.clone());
    set_prop(&vertex, "entryPoint", JsValue::from_str("vs_main"));
    set_prop(&vertex, "buffers", buffers.into());

    let target = Object::new();
    set_prop(&target, "format", format.clone());
    set_prop(&target, "blend", additive_blend());
    let targets = Array::of1(&target.into());

    let fragment = Object::new();
    set_prop(&fragment, "module", module);
    set_prop(&fragment, "entryPoint", JsValue::from_str("fs_main"));
    set_prop(&fragment, "targets", targets.into());

    let prim = Object::new();
    set_prop(&prim, "topology", JsValue::from_str(topology));

    let desc = Object::new();
    set_prop(&desc, "layout", JsValue::from_str("auto"));
    set_prop(&desc, "vertex", vertex.into());
    set_prop(&desc, "fragment", fragment.into());
    set_prop(&desc, "primitive", prim.into());

    call1(device, "createRenderPipeline", &desc.into())
}

/// Attempt to initialize native WebGPU on `canvas`.
///
/// Requests adapter + device BEFORE calling `canvas.getContext("webgpu")` so that
/// returning `None` leaves `canvas` untouched for WebGL2 / Canvas2D fallback.
pub async fn try_init_webgpu(canvas: &HtmlCanvasElement) -> Option<WebGpu3dState> {
    let win = web_sys::window()?;
    let gpu = Reflect::get(&win.navigator(), &JsValue::from_str("gpu")).ok()?;
    if gpu.is_undefined() || gpu.is_null() {
        return None;
    }
    let adapter_p: Promise = call0(&gpu, "requestAdapter")?.dyn_into().ok()?;
    let adapter = JsFuture::from(adapter_p).await.ok()?;
    if adapter.is_undefined() || adapter.is_null() {
        return None;
    }
    let device_p: Promise = call0(&adapter, "requestDevice")?.dyn_into().ok()?;
    let device = JsFuture::from(device_p).await.ok()?;
    if device.is_undefined() || device.is_null() {
        return None;
    }
    let queue = Reflect::get(&device, &JsValue::from_str("queue")).ok()?;
    let format =
        call0(&gpu, "getPreferredCanvasFormat").unwrap_or_else(|| JsValue::from_str("bgra8unorm"));

    let ctx_obj = canvas.get_context("webgpu").ok().flatten()?;
    let ctx: JsValue = ctx_obj.into();
    let cfg = Object::new();
    set_prop(&cfg, "device", device.clone());
    set_prop(&cfg, "format", format.clone());
    set_prop(&cfg, "alphaMode", JsValue::from_str("opaque"));
    call1(&ctx, "configure", &cfg.into())?;

    let node_pipeline = build_pipeline(
        &device,
        NODE_WGSL,
        &format,
        "triangle-list",
        8 * 4,
        "instance",
        &[vert_attr(0, 0, "float32x4"), vert_attr(1, 16, "float32x4")],
    )?;
    let edge_pipeline = build_pipeline(
        &device,
        EDGE_WGSL,
        &format,
        "line-list",
        6 * 4,
        "vertex",
        &[vert_attr(0, 0, "float32x2"), vert_attr(1, 8, "float32x4")],
    )?;

    Some(WebGpu3dState {
        device,
        queue,
        ctx,
        node_pipeline,
        edge_pipeline,
    })
}

fn upload_vertex_buffer(device: &JsValue, queue: &JsValue, data: &[f32]) -> Option<JsValue> {
    let byte_len = (data.len() * 4).max(16) as f64;
    let desc = Object::new();
    set_prop(&desc, "size", JsValue::from_f64(byte_len));
    set_prop(
        &desc,
        "usage",
        JsValue::from_f64(GPU_BUFFER_USAGE_VERTEX + GPU_BUFFER_USAGE_COPY_DST),
    );
    let buf = call1(device, "createBuffer", &desc.into())?;
    let view = Float32Array::from(data);
    call3(
        queue,
        "writeBuffer",
        &buf,
        &JsValue::from_f64(0.0),
        &view.into(),
    )?;
    Some(buf)
}

impl WebGpu3dState {
    fn encode_edges(
        &self,
        pass: &JsValue,
        proj_map: &HashMap<usize, &ProjectedNode3d>,
        edges: &[Scene3dRenderEdge],
        inv_w: f32,
        inv_h: f32,
    ) {
        let mut edge_verts: Vec<f32> = Vec::with_capacity(edges.len() * 12);
        for e in edges {
            let (Some(a), Some(b)) = (proj_map.get(&e.from_idx), proj_map.get(&e.to_idx)) else {
                continue;
            };
            let (r, g, bl, al) = e.rgba;
            let (ax, ay) = (a.sx * inv_w - 1.0, 1.0 - a.sy * inv_h);
            let (bx, by) = (b.sx * inv_w - 1.0, 1.0 - b.sy * inv_h);
            edge_verts.extend_from_slice(&[ax, ay, r, g, bl, al, bx, by, r, g, bl, al]);
        }
        if edge_verts.is_empty() {
            return;
        }
        if let Some(ebuf) = upload_vertex_buffer(&self.device, &self.queue, &edge_verts) {
            let _ = call1(pass, "setPipeline", &self.edge_pipeline);
            let _ = call2(pass, "setVertexBuffer", &JsValue::from_f64(0.0), &ebuf);
            let _ = call1(
                pass,
                "draw",
                &JsValue::from_f64((edge_verts.len() / 6) as f64),
            );
        }
    }

    fn encode_nodes(
        &self,
        pass: &JsValue,
        projected: &[ProjectedNode3d],
        nodes: &[Scene3dRenderNode],
        inv_w: f32,
        inv_h: f32,
    ) {
        let mut node_inst: Vec<f32> = Vec::with_capacity(projected.len() * 8);
        for p in projected {
            let Some(nd) = nodes.get(p.idx) else {
                continue;
            };
            let ndc_x = p.sx * inv_w - 1.0;
            let ndc_y = 1.0 - p.sy * inv_h;
            let sz = (p.radius_px * if nd.selected { 2.8 } else { 2.3 }).clamp(6.5, 52.0);
            let rx = (sz * 0.5) * inv_w;
            let ry = (sz * 0.5) * inv_h;
            let dim = if nd.dimmed { 0.42 } else { 1.0 };
            let (r, g, b) = (nd.rgb.0 * dim, nd.rgb.1 * dim, nd.rgb.2 * dim);
            let sel_f = if nd.selected || nd.highlighted {
                1.0
            } else {
                0.0
            };
            node_inst.extend_from_slice(&[ndc_x, ndc_y, rx, ry, r, g, b, sel_f]);
        }
        if node_inst.is_empty() {
            return;
        }
        if let Some(nbuf) = upload_vertex_buffer(&self.device, &self.queue, &node_inst) {
            let _ = call1(pass, "setPipeline", &self.node_pipeline);
            let _ = call2(pass, "setVertexBuffer", &JsValue::from_f64(0.0), &nbuf);
            let _ = call2(
                pass,
                "draw",
                &JsValue::from_f64(6.0),
                &JsValue::from_f64((node_inst.len() / 8) as f64),
            );
        }
    }

    /// Render a single 3D phosphor-glow frame via WebGPU.
    pub fn draw_frame(
        &self,
        width: f32,
        height: f32,
        projected: &[ProjectedNode3d],
        nodes: &[Scene3dRenderNode],
        edges: &[Scene3dRenderEdge],
    ) {
        let Some(tex) = call0(&self.ctx, "getCurrentTexture") else {
            return;
        };
        let Some(view) = call0(&tex, "createView") else {
            return;
        };
        let Some(encoder) = call0(&self.device, "createCommandEncoder") else {
            return;
        };
        let Some(pass) = begin_clear_pass(&encoder, view) else {
            return;
        };
        if !projected.is_empty() {
            let inv_w = 2.0 / width.max(1.0);
            let inv_h = 2.0 / height.max(1.0);
            let proj_map: HashMap<usize, &ProjectedNode3d> =
                projected.iter().map(|p| (p.idx, p)).collect();
            self.encode_edges(&pass, &proj_map, edges, inv_w, inv_h);
            self.encode_nodes(&pass, projected, nodes, inv_w, inv_h);
        }
        let _ = call0(&pass, "end");
        if let Some(cmd) = call0(&encoder, "finish") {
            let _ = call1(&self.queue, "submit", &Array::of1(&cmd).into());
        }
    }
}

fn begin_clear_pass(encoder: &JsValue, view: JsValue) -> Option<JsValue> {
    let clear = Object::new();
    set_prop(&clear, "r", JsValue::from_f64(0.039));
    set_prop(&clear, "g", JsValue::from_f64(0.039));
    set_prop(&clear, "b", JsValue::from_f64(0.039));
    set_prop(&clear, "a", JsValue::from_f64(1.0));

    let att = Object::new();
    set_prop(&att, "view", view);
    set_prop(&att, "clearValue", clear.into());
    set_prop(&att, "loadOp", JsValue::from_str("clear"));
    set_prop(&att, "storeOp", JsValue::from_str("store"));

    let rp_desc = Object::new();
    set_prop(&rp_desc, "colorAttachments", Array::of1(&att.into()).into());
    call1(encoder, "beginRenderPass", &rp_desc.into())
}
