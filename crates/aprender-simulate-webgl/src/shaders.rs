//! WebGL2 GLSL ES 3.00 shader sources stored as pure-Rust `pub const` strings.
//!
//! All shaders declare `precision highp float;` and operate in camera-relative
//! AU space (`f32` offsets pre-subtracted in `f64` on the CPU) to eliminate
//! single-precision jitter at planetary distances.
//!
//! Orbital trails are rendered as camera-facing triangle strips (`TRIANGLES` /
//! `TRIANGLE_STRIP`) rather than `GL_LINES` so trail thickness is consistent
//! across all WebGL2 implementations without relying on `gl.lineWidth > 1`.

/// Instanced sphere vertex shader (GLSL ES 3.00).
///
/// Attributes:
/// - `location = 0`: `a_position` (`vec3`, unit sphere vertex position)
/// - `location = 1`: `a_normal` (`vec3`, unit sphere outward normal)
/// - `location = 2`: `a_inst_offset` (`vec3`, per-instance camera-relative AU position)
/// - `location = 3`: `a_inst_radius` (`float`, per-instance visual radius in AU)
/// - `location = 4`: `a_inst_color` (`vec4`, per-instance RGB + emissive weight `[0..1]`)
///
/// Uniforms:
/// - `u_view_proj`: `mat4` (`projection * camera_relative_view`)
pub const SPHERE_VERTEX_SHADER: &str = r"#version 300 es
precision highp float;

layout(location = 0) in vec3 a_position;
layout(location = 1) in vec3 a_normal;
layout(location = 2) in vec3 a_inst_offset;
layout(location = 3) in float a_inst_radius;
layout(location = 4) in vec4 a_inst_color;

uniform mat4 u_view_proj;

out vec3 v_normal;
out vec3 v_cam_rel_pos;
out vec4 v_color;

void main() {
    vec3 world_rel = a_inst_offset + a_position * a_inst_radius;
    v_normal = normalize(a_normal);
    v_cam_rel_pos = world_rel;
    v_color = a_inst_color;
    gl_Position = u_view_proj * vec4(world_rel, 1.0);
}
";

/// Instanced sphere fragment shader (GLSL ES 3.00).
///
/// Uniforms:
/// - `u_sun_cam_rel`: `vec3` (Sun position in camera-relative AU coordinates)
///
/// `v_color.a` encodes the emissive factor (`1.0` for stars like the Sun,
/// `0.0..0.3` for illuminated planets and spacecraft).
pub const SPHERE_FRAGMENT_SHADER: &str = r"#version 300 es
precision highp float;

uniform vec3 u_sun_cam_rel;

in vec3 v_normal;
in vec3 v_cam_rel_pos;
in vec4 v_color;

out vec4 frag_color;

vec3 safe_normalize(vec3 v, vec3 fallback) {
    float len = length(v);
    return len > 1e-6 ? (v / len) : fallback;
}

void main() {
    if (v_color.a >= 1.0) {
        frag_color = vec4(v_color.rgb, 1.0);
        return;
    }

    vec3 n = safe_normalize(v_normal, vec3(0.0, 1.0, 0.0));
    vec3 to_sun = safe_normalize(u_sun_cam_rel - v_cam_rel_pos, vec3(0.0, 1.0, 0.0));
    vec3 view_dir = safe_normalize(-v_cam_rel_pos, vec3(0.0, 0.0, 1.0));

    float ndotl = max(dot(n, to_sun), 0.0);
    float ambient = 0.18;
    float diffuse = 0.82 * ndotl;

    vec3 half_vec = safe_normalize(to_sun + view_dir, n);
    float spec = pow(max(dot(n, half_vec), 0.0), 24.0) * 0.25 * (1.0 - clamp(v_color.a, 0.0, 1.0));

    float rim = pow(clamp(1.0 - max(dot(n, view_dir), 0.0), 0.0, 1.0), 3.0) * 0.15;

    vec3 lit = v_color.rgb * (ambient + diffuse) + vec3(spec + rim);
    vec3 final_rgb = mix(lit, v_color.rgb, clamp(v_color.a, 0.0, 1.0));
    frag_color = vec4(final_rgb, 1.0);
}
";

/// Orbital trail triangle-strip vertex shader (GLSL ES 3.00).
///
/// Attributes:
/// - `location = 0`: `a_position` (`vec3`, camera-relative AU vertex of ribbon)
/// - `location = 1`: `a_color_alpha` (`vec4`, RGB color + tail-to-head alpha fade)
///
/// Uniforms:
/// - `u_view_proj`: `mat4` (`projection * camera_relative_view`)
pub const TRAIL_VERTEX_SHADER: &str = r"#version 300 es
precision highp float;

layout(location = 0) in vec3 a_position;
layout(location = 1) in vec4 a_color_alpha;

uniform mat4 u_view_proj;

out vec4 v_color_alpha;

void main() {
    v_color_alpha = a_color_alpha;
    gl_Position = u_view_proj * vec4(a_position, 1.0);
}
";

/// Orbital trail triangle-strip fragment shader (GLSL ES 3.00).
pub const TRAIL_FRAGMENT_SHADER: &str = r"#version 300 es
precision highp float;

in vec4 v_color_alpha;

out vec4 frag_color;

void main() {
    frag_color = v_color_alpha;
}
";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_shaders_are_es300_highp() {
        for (name, src) in [
            ("SPHERE_VERTEX_SHADER", SPHERE_VERTEX_SHADER),
            ("SPHERE_FRAGMENT_SHADER", SPHERE_FRAGMENT_SHADER),
            ("TRAIL_VERTEX_SHADER", TRAIL_VERTEX_SHADER),
            ("TRAIL_FRAGMENT_SHADER", TRAIL_FRAGMENT_SHADER),
        ] {
            assert!(
                src.starts_with("#version 300 es\n"),
                "{name} must start with #version 300 es"
            );
            assert!(
                src.contains("precision highp float;"),
                "{name} must declare precision highp float;"
            );
            assert!(
                src.contains("void main()"),
                "{name} must define void main()"
            );
        }
    }

    #[test]
    fn sphere_shaders_declare_instanced_attributes_and_uniforms() {
        assert!(SPHERE_VERTEX_SHADER.contains("a_inst_offset"));
        assert!(SPHERE_VERTEX_SHADER.contains("a_inst_radius"));
        assert!(SPHERE_VERTEX_SHADER.contains("a_inst_color"));
        assert!(SPHERE_VERTEX_SHADER.contains("uniform mat4 u_view_proj;"));
        assert!(SPHERE_FRAGMENT_SHADER.contains("uniform vec3 u_sun_cam_rel;"));
        assert!(SPHERE_FRAGMENT_SHADER.contains("safe_normalize"));
        assert!(SPHERE_FRAGMENT_SHADER.contains("v_color.a >= 1.0"));
        assert!(
            SPHERE_FRAGMENT_SHADER.contains("clamp(1.0 - max(dot(n, view_dir), 0.0), 0.0, 1.0)")
        );
    }

    #[test]
    fn trail_shaders_declare_ribbon_attributes_and_uniforms() {
        assert!(TRAIL_VERTEX_SHADER.contains("a_position"));
        assert!(TRAIL_VERTEX_SHADER.contains("a_color_alpha"));
        assert!(TRAIL_VERTEX_SHADER.contains("uniform mat4 u_view_proj;"));
        assert!(TRAIL_FRAGMENT_SHADER.contains("out vec4 frag_color;"));
    }
}
