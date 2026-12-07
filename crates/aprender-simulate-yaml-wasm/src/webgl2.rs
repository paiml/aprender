//! Minimal zero-dependency WebGL2 Maya 3D renderer (`render-3d` feature, `<= 65 KB` gz).
//!
//! Draws:
//! - Ground XZ grid lines
//! - Lit 3D primitives (boxes/spheres via instanced/scaled unit cube)
//! - RGB `Q/W/E/R` 3D gizmo axes and rotation rings

use js_sys::Float32Array;
use web_sys::{
    WebGl2RenderingContext as GL, WebGlBuffer, WebGlProgram, WebGlShader, WebGlUniformLocation,
    WebGlVertexArrayObject,
};

use crate::adapter::{PrimitiveKind, SceneEntity, SceneSnapshot};
use crate::gizmo::{GizmoAxis, GizmoMode};
use crate::maya_camera::Camera3D;

const SOLID_VS: &str = r"#version 300 es
layout(location=0) in vec3 a_pos;
layout(location=1) in vec3 a_norm;
uniform mat4 u_vp;
uniform vec3 u_offset;
uniform vec3 u_scale;
uniform vec3 u_rot;
out vec3 v_norm;
mat3 rot_xyz(vec3 r) {
    float cx = cos(r.x), sx = sin(r.x);
    float cy = cos(r.y), sy = sin(r.y);
    float cz = cos(r.z), sz = sin(r.z);
    mat3 rx = mat3(1.0, 0.0, 0.0, 0.0, cx, sx, 0.0, -sx, cx);
    mat3 ry = mat3(cy, 0.0, -sy, 0.0, 1.0, 0.0, sy, 0.0, cy);
    mat3 rz = mat3(cz, sz, 0.0, -sz, cz, 0.0, 0.0, 0.0, 1.0);
    return rz * ry * rx;
}
void main() {
    mat3 rm = rot_xyz(u_rot);
    vec3 world = rm * (a_pos * u_scale) + u_offset;
    v_norm = rm * a_norm;
    gl_Position = u_vp * vec4(world, 1.0);
}
";

const SOLID_FS: &str = r"#version 300 es
precision mediump float;
in vec3 v_norm;
uniform vec4 u_color;
out vec4 frag_color;
void main() {
    vec3 light = normalize(vec3(0.5, 0.85, 0.4));
    float diff = max(dot(normalize(v_norm), light), 0.25);
    frag_color = vec4(u_color.rgb * diff, u_color.a);
}
";

const LINE_VS: &str = r"#version 300 es
layout(location=0) in vec3 a_pos;
uniform mat4 u_vp;
void main() {
    gl_Position = u_vp * vec4(a_pos, 1.0);
}
";

const LINE_FS: &str = r"#version 300 es
precision mediump float;
uniform vec4 u_color;
out vec4 frag_color;
void main() {
    frag_color = u_color;
}
";

/// Minimal WebGL2 viewport renderer.
pub struct WebGl2Renderer {
    gl: GL,
    solid_prog: WebGlProgram,
    solid_vao: WebGlVertexArrayObject,
    u_solid_vp: Option<WebGlUniformLocation>,
    u_solid_offset: Option<WebGlUniformLocation>,
    u_solid_scale: Option<WebGlUniformLocation>,
    u_solid_rot: Option<WebGlUniformLocation>,
    u_solid_color: Option<WebGlUniformLocation>,
    line_prog: WebGlProgram,
    line_vao: WebGlVertexArrayObject,
    line_vbo: WebGlBuffer,
    u_line_vp: Option<WebGlUniformLocation>,
    u_line_color: Option<WebGlUniformLocation>,
}

impl WebGl2Renderer {
    /// Compile minimal lit & line shaders and allocate unit cube + dynamic line buffers.
    pub fn new(gl: GL) -> Result<Self, String> {
        let solid_prog = link_program(&gl, SOLID_VS, SOLID_FS)?;
        let line_prog = link_program(&gl, LINE_VS, LINE_FS)?;

        let solid_vao = create_unit_cube_vao(&gl)?;
        let line_vao = gl
            .create_vertex_array()
            .ok_or_else(|| String::from("failed to create line VAO"))?;
        let line_buffer = gl
            .create_buffer()
            .ok_or_else(|| String::from("failed to create line VBO"))?;

        gl.bind_vertex_array(Some(&line_vao));
        gl.bind_buffer(GL::ARRAY_BUFFER, Some(&line_buffer));
        gl.enable_vertex_attrib_array(0);
        gl.vertex_attrib_pointer_with_i32(0, 3, GL::FLOAT, false, 12, 0);
        gl.bind_vertex_array(None);

        let u_solid_vp = gl.get_uniform_location(&solid_prog, "u_vp");
        let u_solid_offset = gl.get_uniform_location(&solid_prog, "u_offset");
        let u_solid_scale = gl.get_uniform_location(&solid_prog, "u_scale");
        let u_solid_rot = gl.get_uniform_location(&solid_prog, "u_rot");
        let u_solid_color = gl.get_uniform_location(&solid_prog, "u_color");
        let u_line_vp = gl.get_uniform_location(&line_prog, "u_vp");
        let u_line_color = gl.get_uniform_location(&line_prog, "u_color");

        gl.enable(GL::DEPTH_TEST);
        Ok(Self {
            gl,
            solid_prog,
            solid_vao,
            u_solid_vp,
            u_solid_offset,
            u_solid_scale,
            u_solid_rot,
            u_solid_color,
            line_prog,
            line_vao,
            line_vbo: line_buffer,
            u_line_vp,
            u_line_color,
        })
    }

    /// Render ground grid, lit 3D entities, and active RGB gizmo.
    pub fn render(
        &self,
        scene: &SceneSnapshot,
        cam: &Camera3D,
        viewport: [i32; 2],
        selected_id: Option<&str>,
        gizmo_mode: GizmoMode,
        active_axis: GizmoAxis,
    ) {
        let w = viewport[0].max(1);
        let h = viewport[1].max(1);
        self.gl.viewport(0, 0, w, h);
        self.gl.clear_color(0.059, 0.090, 0.165, 1.0);
        self.gl.clear(GL::COLOR_BUFFER_BIT | GL::DEPTH_BUFFER_BIT);

        let aspect = f64::from(w) / f64::from(h);
        let vp = cam.view_projection_matrix(aspect, 0.05, 500.0);

        self.draw_ground_grid(&vp);
        self.draw_entities(&scene.entities, &vp);
        if let Some(sel) = selected_id {
            if let Some(ent) = scene.entities.iter().find(|e| e.id == sel) {
                self.draw_gizmo_3d(ent.pos, &vp, gizmo_mode, active_axis);
            }
        }
    }

    fn draw_ground_grid(&self, vp: &[f32; 16]) {
        let mut verts: Vec<f32> = Vec::with_capacity(22 * 6);
        for i in -5..=5 {
            let f = i as f32 * 0.5;
            verts.extend_from_slice(&[f, 0.0, -2.5, f, 0.0, 2.5]);
            verts.extend_from_slice(&[-2.5, 0.0, f, 2.5, 0.0, f]);
        }
        self.draw_lines(vp, &verts, [0.22, 0.28, 0.38, 1.0]);
    }

    fn draw_entities(&self, entities: &[SceneEntity], vp: &[f32; 16]) {
        self.gl.use_program(Some(&self.solid_prog));
        self.gl.bind_vertex_array(Some(&self.solid_vao));
        self.gl
            .uniform_matrix4fv_with_f32_array(self.u_solid_vp.as_ref(), false, vp);

        for ent in entities {
            let base = primitive_scale(ent.kind);
            let sx = (base[0] * ent.scale[0]) as f32;
            let sy = (base[1] * ent.scale[1]) as f32;
            let sz = (base[2] * ent.scale[2]) as f32;
            self.gl.uniform3f(
                self.u_solid_offset.as_ref(),
                ent.pos[0] as f32,
                ent.pos[1] as f32,
                ent.pos[2] as f32,
            );
            self.gl.uniform3f(self.u_solid_scale.as_ref(), sx, sy, sz);
            self.gl.uniform3f(
                self.u_solid_rot.as_ref(),
                ent.rot[0] as f32,
                ent.rot[1] as f32,
                ent.rot[2] as f32,
            );
            self.gl.uniform4f(
                self.u_solid_color.as_ref(),
                ent.color[0],
                ent.color[1],
                ent.color[2],
                ent.color[3],
            );
            self.gl.draw_arrays(GL::TRIANGLES, 0, 36);
        }
        self.gl.bind_vertex_array(None);
    }

    fn draw_gizmo_3d(&self, pos: [f64; 3], vp: &[f32; 16], mode: GizmoMode, active: GizmoAxis) {
        if mode == GizmoMode::Select {
            return;
        }
        let o = [pos[0] as f32, pos[1] as f32, pos[2] as f32];
        let len = 0.6_f32;
        self.gl.disable(GL::DEPTH_TEST);

        let x_col = if active == GizmoAxis::X {
            [0.98, 0.80, 0.08, 1.0]
        } else {
            [0.94, 0.27, 0.27, 1.0]
        };
        let y_col = if active == GizmoAxis::Y {
            [0.98, 0.80, 0.08, 1.0]
        } else {
            [0.13, 0.77, 0.37, 1.0]
        };
        let z_col = if active == GizmoAxis::Z {
            [0.98, 0.80, 0.08, 1.0]
        } else {
            [0.23, 0.51, 0.96, 1.0]
        };

        if mode == GizmoMode::Rotate {
            self.draw_ring(vp, o, len, 0, x_col);
            self.draw_ring(vp, o, len, 1, y_col);
            self.draw_ring(vp, o, len, 2, z_col);
        } else {
            self.draw_lines(vp, &[o[0], o[1], o[2], o[0] + len, o[1], o[2]], x_col);
            self.draw_lines(vp, &[o[0], o[1], o[2], o[0], o[1] + len, o[2]], y_col);
            self.draw_lines(vp, &[o[0], o[1], o[2], o[0], o[1], o[2] + len], z_col);
        }
        self.gl.enable(GL::DEPTH_TEST);
    }

    fn draw_ring(&self, vp: &[f32; 16], o: [f32; 3], r: f32, axis: u8, color: [f32; 4]) {
        const SEGS: usize = 24;
        let mut verts = Vec::with_capacity(SEGS * 6);
        let step = core::f64::consts::TAU / (SEGS as f64);
        for i in 0..SEGS {
            let a0 = step * (i as f64);
            let a1 = step * ((i + 1) as f64);
            let p0 = ring_pt(o, r, axis, libm::cos(a0) as f32, libm::sin(a0) as f32);
            let p1 = ring_pt(o, r, axis, libm::cos(a1) as f32, libm::sin(a1) as f32);
            verts.extend_from_slice(&[p0[0], p0[1], p0[2], p1[0], p1[1], p1[2]]);
        }
        self.draw_lines(vp, &verts, color);
    }

    fn draw_lines(&self, vp: &[f32; 16], verts: &[f32], color: [f32; 4]) {
        self.gl.use_program(Some(&self.line_prog));
        self.gl.bind_vertex_array(Some(&self.line_vao));
        self.gl.bind_buffer(GL::ARRAY_BUFFER, Some(&self.line_vbo));
        let arr = Float32Array::from(verts);
        self.gl
            .buffer_data_with_array_buffer_view(GL::ARRAY_BUFFER, &arr, GL::DYNAMIC_DRAW);
        self.gl
            .uniform_matrix4fv_with_f32_array(self.u_line_vp.as_ref(), false, vp);
        self.gl.uniform4f(
            self.u_line_color.as_ref(),
            color[0],
            color[1],
            color[2],
            color[3],
        );
        let count = i32::try_from(verts.len() / 3).unwrap_or(0);
        self.gl.draw_arrays(GL::LINES, 0, count);
        self.gl.bind_vertex_array(None);
    }
}

fn ring_pt(o: [f32; 3], r: f32, axis: u8, c: f32, s: f32) -> [f32; 3] {
    match axis {
        0 => [o[0], o[1] + r * c, o[2] + r * s],
        1 => [o[0] + r * c, o[1], o[2] + r * s],
        _ => [o[0] + r * c, o[1] + r * s, o[2]],
    }
}

fn primitive_scale(kind: PrimitiveKind) -> [f64; 3] {
    match kind {
        PrimitiveKind::Box3D { half_extents } => half_extents,
        PrimitiveKind::Sphere { radius } | PrimitiveKind::Circle { radius } => {
            [radius, radius, radius]
        }
        PrimitiveKind::Rect { width, height } => [width * 0.5, height * 0.5, 0.05],
    }
}

fn compile_shader(gl: &GL, ty: u32, src: &str) -> Result<WebGlShader, String> {
    let shader = gl
        .create_shader(ty)
        .ok_or_else(|| String::from("create_shader failed"))?;
    gl.shader_source(&shader, src);
    gl.compile_shader(&shader);
    if gl
        .get_shader_parameter(&shader, GL::COMPILE_STATUS)
        .as_bool()
        .unwrap_or(false)
    {
        Ok(shader)
    } else {
        Err(gl
            .get_shader_info_log(&shader)
            .unwrap_or_else(|| String::from("shader compile error")))
    }
}

fn link_program(gl: &GL, vs_src: &str, fs_src: &str) -> Result<WebGlProgram, String> {
    let vs = compile_shader(gl, GL::VERTEX_SHADER, vs_src)?;
    let fs = compile_shader(gl, GL::FRAGMENT_SHADER, fs_src)?;
    let prog = gl
        .create_program()
        .ok_or_else(|| String::from("create_program failed"))?;
    gl.attach_shader(&prog, &vs);
    gl.attach_shader(&prog, &fs);
    gl.link_program(&prog);
    if gl
        .get_program_parameter(&prog, GL::LINK_STATUS)
        .as_bool()
        .unwrap_or(false)
    {
        Ok(prog)
    } else {
        Err(gl
            .get_program_info_log(&prog)
            .unwrap_or_else(|| String::from("program link error")))
    }
}

fn create_unit_cube_vao(gl: &GL) -> Result<WebGlVertexArrayObject, String> {
    #[rustfmt::skip]
    const CUBE: [f32; 216] = [
        // +Z
        -1.0,-1.0, 1.0, 0.0,0.0,1.0,  1.0,-1.0, 1.0, 0.0,0.0,1.0,  1.0, 1.0, 1.0, 0.0,0.0,1.0,
        -1.0,-1.0, 1.0, 0.0,0.0,1.0,  1.0, 1.0, 1.0, 0.0,0.0,1.0, -1.0, 1.0, 1.0, 0.0,0.0,1.0,
        // -Z
         1.0,-1.0,-1.0, 0.0,0.0,-1.0, -1.0,-1.0,-1.0, 0.0,0.0,-1.0, -1.0, 1.0,-1.0, 0.0,0.0,-1.0,
         1.0,-1.0,-1.0, 0.0,0.0,-1.0, -1.0, 1.0,-1.0, 0.0,0.0,-1.0,  1.0, 1.0,-1.0, 0.0,0.0,-1.0,
        // +X
         1.0,-1.0, 1.0, 1.0,0.0,0.0,  1.0,-1.0,-1.0, 1.0,0.0,0.0,  1.0, 1.0,-1.0, 1.0,0.0,0.0,
         1.0,-1.0, 1.0, 1.0,0.0,0.0,  1.0, 1.0,-1.0, 1.0,0.0,0.0,  1.0, 1.0, 1.0, 1.0,0.0,0.0,
        // -X
        -1.0,-1.0,-1.0,-1.0,0.0,0.0, -1.0,-1.0, 1.0,-1.0,0.0,0.0, -1.0, 1.0, 1.0,-1.0,0.0,0.0,
        -1.0,-1.0,-1.0,-1.0,0.0,0.0, -1.0, 1.0, 1.0,-1.0,0.0,0.0, -1.0, 1.0,-1.0,-1.0,0.0,0.0,
        // +Y
        -1.0, 1.0, 1.0, 0.0,1.0,0.0,  1.0, 1.0, 1.0, 0.0,1.0,0.0,  1.0, 1.0,-1.0, 0.0,1.0,0.0,
        -1.0, 1.0, 1.0, 0.0,1.0,0.0,  1.0, 1.0,-1.0, 0.0,1.0,0.0, -1.0, 1.0,-1.0, 0.0,1.0,0.0,
        // -Y
        -1.0,-1.0,-1.0, 0.0,-1.0,0.0,  1.0,-1.0,-1.0, 0.0,-1.0,0.0,  1.0,-1.0, 1.0, 0.0,-1.0,0.0,
        -1.0,-1.0,-1.0, 0.0,-1.0,0.0,  1.0,-1.0, 1.0, 0.0,-1.0,0.0, -1.0,-1.0, 1.0, 0.0,-1.0,0.0,
    ];
    let vao = gl
        .create_vertex_array()
        .ok_or_else(|| String::from("create cube VAO failed"))?;
    let vbo = gl
        .create_buffer()
        .ok_or_else(|| String::from("create cube VBO failed"))?;
    gl.bind_vertex_array(Some(&vao));
    gl.bind_buffer(GL::ARRAY_BUFFER, Some(&vbo));
    let data = Float32Array::from(CUBE.as_slice());
    gl.buffer_data_with_array_buffer_view(GL::ARRAY_BUFFER, &data, GL::STATIC_DRAW);
    gl.enable_vertex_attrib_array(0);
    gl.vertex_attrib_pointer_with_i32(0, 3, GL::FLOAT, false, 24, 0);
    gl.enable_vertex_attrib_array(1);
    gl.vertex_attrib_pointer_with_i32(1, 3, GL::FLOAT, false, 24, 12);
    gl.bind_vertex_array(None);
    Ok(vao)
}
