//! WebGL2 instanced-sphere and triangle-strip trail renderer (`wasm32` only).
//!
//! Uses only safe `js_sys::Float32Array::from` / `Uint16Array::from` uploads
//! so the crate stays 100% `#[forbid/deny(unsafe_code)]`.

use wasm_bindgen::JsCast;
use web_sys::{
    HtmlCanvasElement, WebGl2RenderingContext as Gl, WebGlBuffer, WebGlProgram, WebGlShader,
    WebGlUniformLocation, WebGlVertexArrayObject,
};

use crate::controller::{capped_dpr, OrbitWebController, INSTANCE_FLOATS};
use crate::mesh::{generate_uv_sphere, SPHERE_VERTEX_FLOATS, TRAIL_VERTEX_FLOATS};
use crate::shaders::{
    SPHERE_FRAGMENT_SHADER, SPHERE_VERTEX_SHADER, TRAIL_FRAGMENT_SHADER, TRAIL_VERTEX_SHADER,
};

/// WebGL2 renderer owning compiled shader programs, VAOs, and GPU buffers.
pub struct WebGl2Renderer {
    gl: Gl,
    sphere_program: WebGlProgram,
    sphere_vao: WebGlVertexArrayObject,
    sphere_instance_vbo: WebGlBuffer,
    sphere_index_count: i32,
    u_sphere_vp: Option<WebGlUniformLocation>,
    u_sphere_sun: Option<WebGlUniformLocation>,
    trail_program: WebGlProgram,
    trail_vao: WebGlVertexArrayObject,
    trail_vbo: WebGlBuffer,
    u_trail_vp: Option<WebGlUniformLocation>,
}

impl WebGl2Renderer {
    /// Acquire a WebGL2 context from `canvas` and compile all shaders/VAOs.
    pub fn new(canvas: &HtmlCanvasElement) -> Result<Self, String> {
        let opts = js_sys::Object::new();
        let _ = js_sys::Reflect::set(&opts, &"antialias".into(), &wasm_bindgen::JsValue::TRUE);
        let _ = js_sys::Reflect::set(&opts, &"alpha".into(), &wasm_bindgen::JsValue::FALSE);
        let _ = js_sys::Reflect::set(
            &opts,
            &"preserveDrawingBuffer".into(),
            &wasm_bindgen::JsValue::TRUE,
        );
        let context = canvas
            .get_context_with_context_options("webgl2", &opts)
            .map_err(|e| format!("getContext('webgl2') threw: {e:?}"))?
            .ok_or_else(|| "WebGL2 context unavailable".to_string())?;
        let gl = context
            .dyn_into::<Gl>()
            .map_err(|_| "context is not WebGl2RenderingContext".to_string())?;

        if gl.is_context_lost() {
            return Err("WebGL2 context is already lost".to_string());
        }

        let sphere_program = link_program(&gl, SPHERE_VERTEX_SHADER, SPHERE_FRAGMENT_SHADER)?;
        let trail_program = link_program(&gl, TRAIL_VERTEX_SHADER, TRAIL_FRAGMENT_SHADER)?;

        let u_sphere_vp = gl.get_uniform_location(&sphere_program, "u_view_proj");
        let u_sphere_sun = gl.get_uniform_location(&sphere_program, "u_sun_cam_rel");
        let u_trail_vp = gl.get_uniform_location(&trail_program, "u_view_proj");

        // --- Instanced sphere VAO ---
        let sphere_mesh = generate_uv_sphere(18, 28);
        let sphere_vao = gl
            .create_vertex_array()
            .ok_or_else(|| "failed to create sphere VAO".to_string())?;
        gl.bind_vertex_array(Some(&sphere_vao));

        let sphere_vbo = gl
            .create_buffer()
            .ok_or_else(|| "failed to create sphere VBO".to_string())?;
        gl.bind_buffer(Gl::ARRAY_BUFFER, Some(&sphere_vbo));
        let vert_arr = js_sys::Float32Array::from(sphere_mesh.vertices.as_slice());
        gl.buffer_data_with_array_buffer_view(Gl::ARRAY_BUFFER, &vert_arr, Gl::STATIC_DRAW);

        let sphere_ebo = gl
            .create_buffer()
            .ok_or_else(|| "failed to create sphere EBO".to_string())?;
        gl.bind_buffer(Gl::ELEMENT_ARRAY_BUFFER, Some(&sphere_ebo));
        let idx_arr = js_sys::Uint16Array::from(sphere_mesh.indices.as_slice());
        gl.buffer_data_with_array_buffer_view(Gl::ELEMENT_ARRAY_BUFFER, &idx_arr, Gl::STATIC_DRAW);

        let sphere_stride = (SPHERE_VERTEX_FLOATS * std::mem::size_of::<f32>()) as i32;
        // location 0: a_position (vec3)
        gl.enable_vertex_attrib_array(0);
        gl.vertex_attrib_pointer_with_i32(0, 3, Gl::FLOAT, false, sphere_stride, 0);
        // location 1: a_normal (vec3)
        gl.enable_vertex_attrib_array(1);
        gl.vertex_attrib_pointer_with_i32(
            1,
            3,
            Gl::FLOAT,
            false,
            sphere_stride,
            3 * std::mem::size_of::<f32>() as i32,
        );

        let sphere_instance_vbo = gl
            .create_buffer()
            .ok_or_else(|| "failed to create sphere instance VBO".to_string())?;
        gl.bind_buffer(Gl::ARRAY_BUFFER, Some(&sphere_instance_vbo));
        let inst_stride = (INSTANCE_FLOATS * std::mem::size_of::<f32>()) as i32;
        // location 2: a_inst_offset (vec3, divisor 1)
        gl.enable_vertex_attrib_array(2);
        gl.vertex_attrib_pointer_with_i32(2, 3, Gl::FLOAT, false, inst_stride, 0);
        gl.vertex_attrib_divisor(2, 1);
        // location 3: a_inst_radius (float, divisor 1)
        gl.enable_vertex_attrib_array(3);
        gl.vertex_attrib_pointer_with_i32(
            3,
            1,
            Gl::FLOAT,
            false,
            inst_stride,
            3 * std::mem::size_of::<f32>() as i32,
        );
        gl.vertex_attrib_divisor(3, 1);
        // location 4: a_inst_color (vec4, divisor 1)
        gl.enable_vertex_attrib_array(4);
        gl.vertex_attrib_pointer_with_i32(
            4,
            4,
            Gl::FLOAT,
            false,
            inst_stride,
            4 * std::mem::size_of::<f32>() as i32,
        );
        gl.vertex_attrib_divisor(4, 1);

        gl.bind_vertex_array(None);

        // --- Dynamic trail ribbon VAO ---
        let trail_vao = gl
            .create_vertex_array()
            .ok_or_else(|| "failed to create trail VAO".to_string())?;
        gl.bind_vertex_array(Some(&trail_vao));

        let trail_vbo = gl
            .create_buffer()
            .ok_or_else(|| "failed to create trail VBO".to_string())?;
        gl.bind_buffer(Gl::ARRAY_BUFFER, Some(&trail_vbo));

        let trail_stride = (TRAIL_VERTEX_FLOATS * std::mem::size_of::<f32>()) as i32;
        // location 0: a_position (vec3)
        gl.enable_vertex_attrib_array(0);
        gl.vertex_attrib_pointer_with_i32(0, 3, Gl::FLOAT, false, trail_stride, 0);
        // location 1: a_color_alpha (vec4)
        gl.enable_vertex_attrib_array(1);
        gl.vertex_attrib_pointer_with_i32(
            1,
            4,
            Gl::FLOAT,
            false,
            trail_stride,
            3 * std::mem::size_of::<f32>() as i32,
        );
        gl.bind_vertex_array(None);

        gl.enable(Gl::DEPTH_TEST);
        gl.depth_func(Gl::LEQUAL);
        gl.enable(Gl::BLEND);
        gl.blend_func(Gl::SRC_ALPHA, Gl::ONE_MINUS_SRC_ALPHA);

        Ok(Self {
            gl,
            sphere_program,
            sphere_vao,
            sphere_instance_vbo,
            sphere_index_count: sphere_mesh.indices.len() as i32,
            u_sphere_vp,
            u_sphere_sun,
            trail_program,
            trail_vao,
            trail_vbo,
            u_trail_vp,
        })
    }

    /// Resize the canvas drawing buffer to match CSS layout pixels multiplied
    /// by `capped_dpr(device_pixel_ratio)` (capped at 2.0), returning aspect ratio.
    pub fn sync_viewport(&self, canvas: &HtmlCanvasElement, device_pixel_ratio: f64) -> f32 {
        let dpr = capped_dpr(device_pixel_ratio);
        let rect = canvas.get_bounding_client_rect();
        let css_w = rect.width().max(1.0);
        let css_h = rect.height().max(1.0);

        let target_w = (css_w * dpr).round().max(1.0) as u32;
        let target_h = (css_h * dpr).round().max(1.0) as u32;

        if canvas.width() != target_w {
            canvas.set_width(target_w);
        }
        if canvas.height() != target_h {
            canvas.set_height(target_h);
        }

        self.gl.viewport(0, 0, target_w as i32, target_h as i32);
        (target_w as f32) / (target_h as f32)
    }

    /// Render orbital trails (triangle strips) and instanced spheres for the
    /// current controller state.
    pub fn render(&self, canvas: &HtmlCanvasElement, dpr: f64, controller: &OrbitWebController) {
        if self.gl.is_context_lost() {
            return;
        }

        let aspect = self.sync_viewport(canvas, dpr);
        let vp = controller.camera_relative_vp_matrix(aspect);
        let sun_rel = controller.sun_camera_relative_f32();

        // Deep space background matching the site dark palette.
        self.gl.clear_color(0.03, 0.04, 0.08, 1.0);
        self.gl.clear(Gl::COLOR_BUFFER_BIT | Gl::DEPTH_BUFFER_BIT);

        // 1. Draw opaque instanced spheres FIRST (depth write on, blending off).
        let instances = controller.build_instance_data();
        let instance_count = (instances.len() / INSTANCE_FLOATS) as i32;
        if instance_count > 0 {
            self.gl.depth_mask(true);
            self.gl.disable(Gl::BLEND);
            self.gl.use_program(Some(&self.sphere_program));
            self.gl
                .uniform_matrix4fv_with_f32_array(self.u_sphere_vp.as_ref(), false, &vp);
            self.gl.uniform3f(
                self.u_sphere_sun.as_ref(),
                sun_rel[0],
                sun_rel[1],
                sun_rel[2],
            );

            self.gl.bind_vertex_array(Some(&self.sphere_vao));
            self.gl
                .bind_buffer(Gl::ARRAY_BUFFER, Some(&self.sphere_instance_vbo));
            let inst_arr = js_sys::Float32Array::from(instances.as_slice());
            self.gl.buffer_data_with_array_buffer_view(
                Gl::ARRAY_BUFFER,
                &inst_arr,
                Gl::DYNAMIC_DRAW,
            );

            self.gl.draw_elements_instanced_with_i32(
                Gl::TRIANGLES,
                self.sphere_index_count,
                Gl::UNSIGNED_SHORT,
                0,
                instance_count,
            );
            self.gl.bind_vertex_array(None);
        }

        // 2. Draw translucent orbital trails SECOND (depth write off, alpha blend on).
        let trails = controller.build_trail_meshes();
        if !trails.is_empty() {
            self.gl.depth_mask(false);
            self.gl.enable(Gl::BLEND);
            self.gl.blend_func_separate(
                Gl::SRC_ALPHA,
                Gl::ONE_MINUS_SRC_ALPHA,
                Gl::ONE,
                Gl::ONE_MINUS_SRC_ALPHA,
            );
            self.gl.use_program(Some(&self.trail_program));
            self.gl
                .uniform_matrix4fv_with_f32_array(self.u_trail_vp.as_ref(), false, &vp);
            self.gl.bind_vertex_array(Some(&self.trail_vao));
            self.gl.bind_buffer(Gl::ARRAY_BUFFER, Some(&self.trail_vbo));

            for trail in &trails {
                if !trail.is_drawable() {
                    continue;
                }
                let arr = js_sys::Float32Array::from(trail.vertices.as_slice());
                self.gl.buffer_data_with_array_buffer_view(
                    Gl::ARRAY_BUFFER,
                    &arr,
                    Gl::DYNAMIC_DRAW,
                );
                self.gl
                    .draw_arrays(Gl::TRIANGLE_STRIP, 0, trail.vertex_count() as i32);
            }

            self.gl.depth_mask(true);
            self.gl.bind_vertex_array(None);
        }
    }
}

fn compile_shader(gl: &Gl, shader_type: u32, source: &str) -> Result<WebGlShader, String> {
    let shader = gl
        .create_shader(shader_type)
        .ok_or_else(|| "unable to allocate WebGL2 shader object".to_string())?;
    gl.shader_source(&shader, source);
    gl.compile_shader(&shader);

    let ok = gl
        .get_shader_parameter(&shader, Gl::COMPILE_STATUS)
        .as_bool()
        .unwrap_or(false);
    if ok {
        Ok(shader)
    } else {
        let log = gl
            .get_shader_info_log(&shader)
            .unwrap_or_else(|| "unknown shader compile error".to_string());
        gl.delete_shader(Some(&shader));
        Err(format!("shader compilation failed: {log}"))
    }
}

fn link_program(gl: &Gl, vert_src: &str, frag_src: &str) -> Result<WebGlProgram, String> {
    let vert = compile_shader(gl, Gl::VERTEX_SHADER, vert_src)?;
    let frag = compile_shader(gl, Gl::FRAGMENT_SHADER, frag_src)?;
    let program = gl
        .create_program()
        .ok_or_else(|| "unable to allocate WebGL2 program".to_string())?;
    gl.attach_shader(&program, &vert);
    gl.attach_shader(&program, &frag);
    gl.link_program(&program);

    gl.delete_shader(Some(&vert));
    gl.delete_shader(Some(&frag));

    let ok = gl
        .get_program_parameter(&program, Gl::LINK_STATUS)
        .as_bool()
        .unwrap_or(false);
    if ok {
        Ok(program)
    } else {
        let log = gl
            .get_program_info_log(&program)
            .unwrap_or_else(|| "unknown program link error".to_string());
        gl.delete_program(Some(&program));
        Err(format!("program link failed: {log}"))
    }
}
