//! Progressive 3D Phosphor-Glow WebGL2 + Canvas2D fallback renderer and 2D HUD label pass
//! for `presentar_core::scene3d` scenes.

use super::webgpu_3d::{try_init_webgpu, WebGpu3dState};
use presentar_core::scene3d::{sanitize_canvas_label, ProjectedNode3d, RendererTier};
use std::collections::HashMap;
use std::f64::consts::TAU;
use wasm_bindgen::JsCast;
use web_sys::{
    CanvasRenderingContext2d, HtmlCanvasElement, WebGl2RenderingContext, WebGlBuffer,
    WebGlContextAttributes, WebGlProgram, WebGlShader,
};

const HINT_BAR_H: f32 = 32.0;

const NODE_VERT: &str = r#"#version 300 es
in vec2 a_pos;
in vec3 a_color;
in float a_size;
in float a_sel;
out vec3 v_color;
out float v_sel;
void main() {
    gl_Position = vec4(a_pos, 0.0, 1.0);
    gl_PointSize = a_size;
    v_color = a_color;
    v_sel = a_sel;
}
"#;

const NODE_FRAG: &str = r#"#version 300 es
precision highp float;
in vec3 v_color;
in float v_sel;
out vec4 frag;
void main() {
    vec2 d = gl_PointCoord - vec2(0.5);
    float r2 = dot(d, d);
    if (r2 > 0.25) { discard; }
    float glow = exp(-r2 * 13.0);
    float core = smoothstep(0.085, 0.015, r2);
    vec3 col = v_color * (0.65 + 0.75 * glow) + vec3(0.45 * core);
    if (v_sel > 0.5 && r2 > 0.14 && r2 < 0.23) {
        col = vec3(1.0, 0.69, 0.0);
        glow = 1.0;
    }
    frag = vec4(col, clamp(glow * 1.15, 0.0, 1.0));
}
"#;

const EDGE_VERT: &str = r#"#version 300 es
in vec2 a_pos;
in vec4 a_rgba;
out vec4 v_rgba;
void main() {
    gl_Position = vec4(a_pos, 0.0, 1.0);
    v_rgba = a_rgba;
}
"#;

const EDGE_FRAG: &str = r#"#version 300 es
precision mediump float;
in vec4 v_rgba;
out vec4 frag;
void main() {
    frag = v_rgba;
}
"#;

/// Per-node visual style for a 3D frame.
#[derive(Debug, Clone, Copy)]
pub struct Scene3dRenderNode {
    pub rgb: (f32, f32, f32),
    pub selected: bool,
    pub highlighted: bool,
    pub dimmed: bool,
}

/// Per-edge visual style referencing node indices.
#[derive(Debug, Clone, Copy)]
pub struct Scene3dRenderEdge {
    pub from_idx: usize,
    pub to_idx: usize,
    pub rgba: (f32, f32, f32, f32),
}

/// Candidate floating HUD pill label for 2D overlay rendering.
#[derive(Debug, Clone)]
pub struct HudLabel3d {
    pub idx: usize,
    pub text: String,
    pub bg_css: &'static str,
    pub fg_css: &'static str,
    pub priority: bool,
}

/// Active browser 3D rendering backend (`WebGPU` -> `WebGL2` -> `Canvas2D`).
pub enum Scene3dBackend {
    WebGpu(WebGpu3dState),
    WebGl2 {
        gl: WebGl2RenderingContext,
        node_prog: WebGlProgram,
        edge_prog: WebGlProgram,
        node_vbo: WebGlBuffer,
        edge_vbo: WebGlBuffer,
        webgpu_available: bool,
    },
    Canvas2d {
        ctx: CanvasRenderingContext2d,
        webgpu_available: bool,
    },
}

impl Scene3dBackend {
    /// Initialize the best available 3D backend in strict priority order:
    /// **WebGPU -> WebGL2 -> Canvas2D**.
    pub async fn init_best(canvas: &HtmlCanvasElement) -> Option<Self> {
        if let Some(wgpu) = try_init_webgpu(canvas).await {
            return Some(Self::WebGpu(wgpu));
        }
        Self::init(canvas)
    }

    /// Synchronous fallback initializer: **WebGL2 -> Canvas2D**.
    #[must_use]
    pub fn init(canvas: &HtmlCanvasElement) -> Option<Self> {
        let webgpu_available = probe_webgpu_available();
        if let Some(gl) = try_init_webgl2(canvas) {
            if let (Some(node_prog), Some(edge_prog), Some(node_vbo), Some(edge_vbo)) = (
                link_program(&gl, NODE_VERT, NODE_FRAG),
                link_program(&gl, EDGE_VERT, EDGE_FRAG),
                gl.create_buffer(),
                gl.create_buffer(),
            ) {
                gl.enable(WebGl2RenderingContext::BLEND);
                gl.blend_func(
                    WebGl2RenderingContext::SRC_ALPHA,
                    WebGl2RenderingContext::ONE,
                );
                return Some(Self::WebGl2 {
                    gl,
                    node_prog,
                    edge_prog,
                    node_vbo,
                    edge_vbo,
                    webgpu_available,
                });
            }
        }
        let ctx = canvas
            .get_context("2d")
            .ok()
            .flatten()?
            .dyn_into::<CanvasRenderingContext2d>()
            .ok()?;
        Some(Self::Canvas2d {
            ctx,
            webgpu_available,
        })
    }

    /// Active renderer tier for telemetry pills.
    #[must_use]
    pub const fn tier(&self) -> RendererTier {
        match self {
            Self::WebGpu(_) => RendererTier::WebGpu,
            Self::WebGl2 { .. } => RendererTier::WebGl2,
            Self::Canvas2d { .. } => RendererTier::Canvas2d,
        }
    }

    /// Human-readable capability tooltip.
    #[must_use]
    pub const fn capability_tooltip(&self) -> &'static str {
        match self {
            Self::WebGpu(_) => "Active: Presentar WebGPU 3D phosphor spheres + edges (WGSL)",
            Self::WebGl2 {
                webgpu_available: true,
                ..
            } => "Active: Presentar WebGL2 3D phosphor spheres + edges (WebGPU adapter detected)",
            Self::WebGl2 {
                webgpu_available: false,
                ..
            } => "Active: Presentar WebGL2 3D phosphor spheres + edges (Canvas2D fallback ready)",
            Self::Canvas2d { .. } => "Active: Presentar Canvas2D 3D fallback",
        }
    }

    /// Render a single 3D frame from projected nodes, node styles, and edge styles.
    pub fn draw_frame(
        &self,
        width: f32,
        height: f32,
        projected: &[ProjectedNode3d],
        nodes: &[Scene3dRenderNode],
        edges: &[Scene3dRenderEdge],
    ) {
        match self {
            Self::WebGpu(wgpu) => wgpu.draw_frame(width, height, projected, nodes, edges),
            Self::WebGl2 {
                gl,
                node_prog,
                edge_prog,
                node_vbo,
                edge_vbo,
                ..
            } => draw_webgl2_scene(
                gl, node_prog, edge_prog, node_vbo, edge_vbo, width, height, projected, nodes,
                edges,
            ),
            Self::Canvas2d { ctx, .. } => {
                draw_canvas2d_scene(ctx, width, height, projected, nodes, edges);
            }
        }
    }
}

/// Draw AABB de-cluttered floating 3D pill labels and a reserved bottom hint bar.
pub fn draw_hud_labels_3d(
    ctx: &CanvasRenderingContext2d,
    width: f32,
    height: f32,
    projected: &[ProjectedNode3d],
    labels: &[HudLabel3d],
    hint_text: &str,
) {
    ctx.clear_rect(0.0, 0.0, f64::from(width), f64::from(height));
    ctx.set_font("600 12px 'JetBrains Mono', ui-monospace, monospace");

    let proj_map: HashMap<usize, &ProjectedNode3d> = projected.iter().map(|p| (p.idx, p)).collect();
    let mut placed: Vec<(f32, f32, f32, f32)> = Vec::with_capacity(16);
    for lbl in labels {
        if placed.len() >= 14 {
            break;
        }
        let Some(p) = proj_map.get(&lbl.idx) else {
            continue;
        };
        let text = sanitize_canvas_label(&lbl.text);
        let measured = ctx
            .measure_text(&text)
            .map(|m| m.width() as f32)
            .unwrap_or_else(|_| (text.len() as f32) * 8.0);
        let box_w = (measured + 18.0).clamp(76.0, 230.0);
        let box_h = 22.0f32;
        let lx = (p.sx + p.radius_px + 6.0).clamp(4.0, (width - box_w - 4.0).max(4.0));
        let ly = (p.sy - box_h * 0.5).clamp(4.0, (height - HINT_BAR_H - box_h - 4.0).max(4.0));
        let overlaps = placed.iter().any(|&(ox, oy, ow, oh)| {
            lx < ox + ow + 6.0
                && lx + box_w + 6.0 > ox
                && ly < oy + oh + 5.0
                && ly + box_h + 5.0 > oy
        });
        if overlaps && !lbl.priority {
            continue;
        }
        placed.push((lx, ly, box_w, box_h));
        // Solid obsidian backing first so additive WebGPU/WebGL2 sphere glow never washes out text
        ctx.set_fill_style_str("rgba(10, 10, 10, 0.96)");
        ctx.fill_rect(
            f64::from(lx),
            f64::from(ly),
            f64::from(box_w),
            f64::from(box_h),
        );
        ctx.set_fill_style_str(lbl.bg_css);
        ctx.fill_rect(
            f64::from(lx),
            f64::from(ly),
            f64::from(box_w),
            f64::from(box_h),
        );
        ctx.set_stroke_style_str(lbl.fg_css);
        ctx.set_line_width(1.0);
        ctx.stroke_rect(
            f64::from(lx) + 0.5,
            f64::from(ly) + 0.5,
            f64::from(box_w) - 1.0,
            f64::from(box_h) - 1.0,
        );
        ctx.set_fill_style_str(lbl.fg_css);
        let _ = ctx.fill_text_with_max_width(
            &text,
            f64::from(lx + 6.0),
            f64::from(ly + 14.0),
            f64::from(box_w - 12.0),
        );
    }

    ctx.set_fill_style_str("rgba(10, 10, 10, 0.82)");
    ctx.fill_rect(
        0.0,
        f64::from(height - HINT_BAR_H),
        f64::from(width),
        f64::from(HINT_BAR_H),
    );
    ctx.set_font("12px 'JetBrains Mono', ui-monospace, monospace");
    ctx.set_fill_style_str("rgba(154, 149, 138, 0.92)");
    let _ = ctx.fill_text(hint_text, 12.0, f64::from(height - 11.0));
}

fn probe_webgpu_available() -> bool {
    let Some(win) = web_sys::window() else {
        return false;
    };
    js_sys::Reflect::get(&win.navigator(), &"gpu".into())
        .map(|v| !v.is_undefined() && !v.is_null())
        .unwrap_or(false)
}

fn try_init_webgl2(canvas: &HtmlCanvasElement) -> Option<WebGl2RenderingContext> {
    let attrs = WebGlContextAttributes::new();
    attrs.set_preserve_drawing_buffer(true);
    canvas
        .get_context_with_context_options("webgl2", &attrs)
        .ok()
        .flatten()?
        .dyn_into::<WebGl2RenderingContext>()
        .ok()
}

fn compile_shader(gl: &WebGl2RenderingContext, kind: u32, src: &str) -> Option<WebGlShader> {
    let sh = gl.create_shader(kind)?;
    gl.shader_source(&sh, src);
    gl.compile_shader(&sh);
    gl.get_shader_parameter(&sh, WebGl2RenderingContext::COMPILE_STATUS)
        .as_bool()
        .unwrap_or(false)
        .then_some(sh)
}

fn link_program(gl: &WebGl2RenderingContext, vs_src: &str, fs_src: &str) -> Option<WebGlProgram> {
    let vs = compile_shader(gl, WebGl2RenderingContext::VERTEX_SHADER, vs_src)?;
    let fs = compile_shader(gl, WebGl2RenderingContext::FRAGMENT_SHADER, fs_src)?;
    let prog = gl.create_program()?;
    gl.attach_shader(&prog, &vs);
    gl.attach_shader(&prog, &fs);
    gl.link_program(&prog);
    gl.get_program_parameter(&prog, WebGl2RenderingContext::LINK_STATUS)
        .as_bool()
        .unwrap_or(false)
        .then_some(prog)
}

fn draw_webgl2_scene(
    gl: &WebGl2RenderingContext,
    node_prog: &WebGlProgram,
    edge_prog: &WebGlProgram,
    node_vbo: &WebGlBuffer,
    edge_vbo: &WebGlBuffer,
    width: f32,
    height: f32,
    projected: &[ProjectedNode3d],
    nodes: &[Scene3dRenderNode],
    edges: &[Scene3dRenderEdge],
) {
    gl.viewport(0, 0, width as i32, height as i32);
    gl.clear_color(0.039, 0.039, 0.039, 1.0);
    gl.clear(WebGl2RenderingContext::COLOR_BUFFER_BIT);
    if projected.is_empty() {
        return;
    }
    let inv_w = 2.0 / width.max(1.0);
    let inv_h = 2.0 / height.max(1.0);
    let proj_map: HashMap<usize, &ProjectedNode3d> = projected.iter().map(|p| (p.idx, p)).collect();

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
    if !edge_verts.is_empty() {
        gl.use_program(Some(edge_prog));
        gl.bind_buffer(WebGl2RenderingContext::ARRAY_BUFFER, Some(edge_vbo));
        let view = js_sys::Float32Array::from(edge_verts.as_slice());
        gl.buffer_data_with_array_buffer_view(
            WebGl2RenderingContext::ARRAY_BUFFER,
            &view,
            WebGl2RenderingContext::DYNAMIC_DRAW,
        );
        let stride = 6 * 4;
        bind_attr(gl, edge_prog, "a_pos", 2, stride, 0);
        bind_attr(gl, edge_prog, "a_rgba", 4, stride, 8);
        gl.draw_arrays(
            WebGl2RenderingContext::LINES,
            0,
            (edge_verts.len() / 6) as i32,
        );
    }

    let mut node_verts: Vec<f32> = Vec::with_capacity(projected.len() * 7);
    for p in projected {
        let Some(nd) = nodes.get(p.idx) else {
            continue;
        };
        let ndc_x = p.sx * inv_w - 1.0;
        let ndc_y = 1.0 - p.sy * inv_h;
        let (mut r, mut g, mut b) = nd.rgb;
        if nd.dimmed {
            r *= 0.42;
            g *= 0.42;
            b *= 0.42;
        }
        let sz = (p.radius_px * if nd.selected { 2.8 } else { 2.3 }).clamp(6.5, 52.0);
        let sel_f = if nd.selected || nd.highlighted {
            1.0
        } else {
            0.0
        };
        node_verts.extend_from_slice(&[ndc_x, ndc_y, r, g, b, sz, sel_f]);
    }
    gl.use_program(Some(node_prog));
    gl.bind_buffer(WebGl2RenderingContext::ARRAY_BUFFER, Some(node_vbo));
    let view = js_sys::Float32Array::from(node_verts.as_slice());
    gl.buffer_data_with_array_buffer_view(
        WebGl2RenderingContext::ARRAY_BUFFER,
        &view,
        WebGl2RenderingContext::DYNAMIC_DRAW,
    );
    let stride = 7 * 4;
    bind_attr(gl, node_prog, "a_pos", 2, stride, 0);
    bind_attr(gl, node_prog, "a_color", 3, stride, 8);
    bind_attr(gl, node_prog, "a_size", 1, stride, 20);
    bind_attr(gl, node_prog, "a_sel", 1, stride, 24);
    gl.draw_arrays(WebGl2RenderingContext::POINTS, 0, projected.len() as i32);
}

fn draw_canvas2d_scene(
    ctx: &CanvasRenderingContext2d,
    width: f32,
    height: f32,
    projected: &[ProjectedNode3d],
    nodes: &[Scene3dRenderNode],
    edges: &[Scene3dRenderEdge],
) {
    ctx.set_fill_style_str("#0a0a0a");
    ctx.fill_rect(0.0, 0.0, f64::from(width), f64::from(height));
    let proj_map: HashMap<usize, &ProjectedNode3d> = projected.iter().map(|p| (p.idx, p)).collect();

    ctx.set_line_width(1.2);
    for e in edges {
        let (Some(a), Some(b)) = (proj_map.get(&e.from_idx), proj_map.get(&e.to_idx)) else {
            continue;
        };
        let (r, g, bl, al) = e.rgba;
        let stroke = format!(
            "rgba({},{},{},{al:.2})",
            (r * 255.0) as u8,
            (g * 255.0) as u8,
            (bl * 255.0) as u8
        );
        ctx.set_stroke_style_str(&stroke);
        ctx.begin_path();
        ctx.move_to(f64::from(a.sx), f64::from(a.sy));
        ctx.line_to(f64::from(b.sx), f64::from(b.sy));
        ctx.stroke();
    }

    for p in projected {
        let Some(nd) = nodes.get(p.idx) else {
            continue;
        };
        let (r, g, b) = nd.rgb;
        let fill = format!(
            "rgb({},{},{})",
            (r * 255.0) as u8,
            (g * 255.0) as u8,
            (b * 255.0) as u8
        );
        if nd.selected {
            ctx.set_stroke_style_str("#ffb000");
            ctx.set_line_width(2.5);
            ctx.begin_path();
            let _ = ctx.arc(
                f64::from(p.sx),
                f64::from(p.sy),
                f64::from(p.radius_px + 4.5),
                0.0,
                TAU,
            );
            ctx.stroke();
        }
        ctx.set_fill_style_str(&fill);
        ctx.begin_path();
        let _ = ctx.arc(
            f64::from(p.sx),
            f64::from(p.sy),
            f64::from(p.radius_px),
            0.0,
            TAU,
        );
        ctx.fill();
    }
}

fn bind_attr(
    gl: &WebGl2RenderingContext,
    prog: &WebGlProgram,
    name: &str,
    size: i32,
    stride: i32,
    offset: i32,
) {
    let loc = gl.get_attrib_location(prog, name);
    if loc >= 0 {
        gl.enable_vertex_attrib_array(loc as u32);
        gl.vertex_attrib_pointer_with_i32(
            loc as u32,
            size,
            WebGl2RenderingContext::FLOAT,
            false,
            stride,
            offset,
        );
    }
}
