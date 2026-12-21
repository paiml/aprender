//! Shared WGSL (WebGPU) and GLSL ES 3.00 (WebGL2) shaders (`contracts/present-scene3d-v1.yaml`).

/// WGSL vertex/fragment shader for instanced 3D SDF spheres (32-byte stride, zero `f16`).
pub const WGSL_SPHERE_SHADER: &str = r#"
struct Uniforms {
    view_proj: mat4x4<f32>,
    camera_right: vec4<f32>,
    camera_up: vec4<f32>,
    filter_params: vec4<f32>, // x = min_pagerank, y = max_tdg_ascii, z = base_radius, w = selected_idx (<0 none)
};

struct NodeGpu {
    pos_x: f32,
    pos_y: f32,
    pos_z: f32,
    pagerank: f32,
    packed_meta: u32,
    churn_complexity: u32,
    label_off: u32,
    label_len: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> nodes: array<NodeGpu>;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) local_uv: vec2<f32>,
    @location(1) color: vec4<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> VsOut {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0),
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, 1.0)
    );
    let n = nodes[iid];
    let tdg_ascii = f32(n.packed_meta & 0xffu);
    let visible = (n.pagerank >= u.filter_params.x) && (tdg_ascii <= u.filter_params.y);
    let uv = corners[vid];
    let r = select(0.0, u.filter_params.z * (0.75 + clamp(n.pagerank * 2.0, 0.0, 1.5)), visible);
    let world = vec3<f32>(n.pos_x, n.pos_y, n.pos_z)
        + u.camera_right.xyz * (uv.x * r)
        + u.camera_up.xyz * (uv.y * r);
    var out: VsOut;
    out.clip_pos = select(vec4<f32>(2.0, 2.0, 2.0, 1.0), u.view_proj * vec4<f32>(world, 1.0), visible);
    out.local_uv = uv;
    let cid = (n.packed_meta >> 8u) & 0xffffu;
    let hue = f32(cid % 6u) / 6.0;
    let is_sel = (u.filter_params.w >= 0.0) && (u32(u.filter_params.w) == iid);
    out.color = select(
        vec4<f32>(0.25 + 0.65 * hue, 0.78 - 0.3 * hue, 0.92, 1.0),
        vec4<f32>(1.0, 0.92, 0.35, 1.0),
        is_sel
    );
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let d2 = dot(in.local_uv, in.local_uv);
    if (d2 > 1.0) {
        discard;
    }
    let nz = sqrt(max(0.0, 1.0 - d2));
    let lit = clamp(0.35 + 0.65 * nz, 0.0, 1.0);
    return vec4<f32>(in.color.rgb * lit, 1.0);
}
"#;

/// WGSL vertex/fragment shader for depth-tested 3D dependency edges.
pub const WGSL_EDGE_SHADER: &str = r#"
struct Uniforms {
    view_proj: mat4x4<f32>,
    camera_right: vec4<f32>,
    camera_up: vec4<f32>,
    filter_params: vec4<f32>,
};

struct NodeGpu {
    pos_x: f32,
    pos_y: f32,
    pos_z: f32,
    pagerank: f32,
    packed_meta: u32,
    churn_complexity: u32,
    label_off: u32,
    label_len: u32,
};

struct EdgeGpu {
    src: u32,
    dst: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> nodes: array<NodeGpu>;
@group(0) @binding(2) var<storage, read> edges: array<EdgeGpu>;

@vertex
fn vs_edge(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> @builtin(position) vec4<f32> {
    let e = edges[iid];
    let n = select(nodes[e.src], nodes[e.dst], vid == 1u);
    return u.view_proj * vec4<f32>(n.pos_x, n.pos_y, n.pos_z, 1.0);
}

@fragment
fn fs_edge() -> @location(0) vec4<f32> {
    return vec4<f32>(0.22, 0.74, 0.97, 0.35);
}
"#;

/// WebGL2 GLSL ES 3.00 vertex shader for instanced 3D SDF spheres.
pub const GLSL_NODE_VS: &str = r#"#version 300 es
precision highp float;
layout(location=0) in vec2 a_uv;
layout(location=1) in vec3 a_pos;
layout(location=2) in float a_rad;
layout(location=3) in vec4 a_col;
uniform mat4 u_vp;
uniform vec3 u_right;
uniform vec3 u_up;
out vec2 v_uv;
out vec4 v_col;
void main() {
  vec3 world = a_pos + u_right * (a_uv.x * a_rad) + u_up * (a_uv.y * a_rad);
  gl_Position = u_vp * vec4(world, 1.0);
  v_uv = a_uv;
  v_col = a_col;
}
"#;

/// WebGL2 GLSL ES 3.00 fragment shader for lit 3D SDF spheres.
pub const GLSL_NODE_FS: &str = r#"#version 300 es
precision highp float;
in vec2 v_uv;
in vec4 v_col;
out vec4 o_col;
void main() {
  float d2 = dot(v_uv, v_uv);
  if (d2 > 1.0) discard;
  float nz = sqrt(max(0.0, 1.0 - d2));
  float lit = clamp(0.35 + 0.65 * nz, 0.0, 1.0);
  o_col = vec4(v_col.rgb * lit, v_col.a);
}
"#;

/// WebGL2 GLSL ES 3.00 vertex shader for 3D dependency edges.
pub const GLSL_EDGE_VS: &str = r#"#version 300 es
precision highp float;
layout(location=0) in vec3 a_pos;
uniform mat4 u_vp;
void main() {
  gl_Position = u_vp * vec4(a_pos, 1.0);
}
"#;

/// WebGL2 GLSL ES 3.00 fragment shader for 3D dependency edges.
pub const GLSL_EDGE_FS: &str = r#"#version 300 es
precision highp float;
uniform vec4 u_col;
out vec4 o_col;
void main() {
  o_col = u_col;
}
"#;
