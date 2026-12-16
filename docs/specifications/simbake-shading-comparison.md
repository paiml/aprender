# SIMBAKE-001 §4.6 Shading Model vs. Site WebGL2 Shaders (`#8444`)

## 1. Sources Compared

- **SIMBAKE-001 §4.6 (`lambert-1`)**: `crates/aprender-simbake/src/bake.rs:57`
  - Metadata JSON emitted in every baked FCPXML header:
    `{"model":"lambert-1","light_dir":[0,1,0],"light_rgb":[1,1,1],"ambient_rgb":[0.2,0.2,0.2],"shadows":false}`
- **Site WebGL2 Sphere Shader**: `crates/aprender-simulate-webgl/src/shaders.rs:53-92` (`SPHERE_FRAGMENT_SHADER`, GLSL ES 3.00)

## 2. Term-by-Term Comparison

| Term | SIMBAKE §4.6 (`lambert-1`) | Site WebGL2 (`SPHERE_FRAGMENT_SHADER`) | Delta & Rationale |
|---|---|---|---|
| Light direction | Constant directional `[0, 1, 0]` | Point-to-Sun `safe_normalize(u_sun_cam_rel - v_cam_rel_pos)` (`shaders.rs:76`) | Site shader tracks camera-relative Sun position for orbital day/night terminators; `lambert-1` uses a fixed directional vector for NLE/offline preview parity. |
| Ambient | `ambient_rgb = [0.2, 0.2, 0.2]` | Scalar `ambient = 0.18` (`shaders.rs:80`) | Within `0.02` luminance; both keep dark-side geometry legible without shadows. |
| Diffuse | `max(dot(N, L), 0.0) * light_rgb` (`1.0`) | `0.82 * max(dot(n, to_sun), 0.0)` (`shaders.rs:79-81`) | Site shader energy-balances `0.18 + 0.82 = 1.0` so diffuse + ambient never clips albedo. |
| Specular | None (pure Lambertian) | Blinn-Phong `pow(max(dot(n, half_vec), 0.0), 24.0) * 0.25 * (1 - emissive)` (`shaders.rs:83-84`) | Site adds subtle specular highlight for visual depth on interactive globes. |
| Rim / Emissive | None (`v_color.a` unused for emission) | Fresnel rim `pow(1 - dot(n, view), 3) * 0.15` + `v_color.a >= 1.0` unlit star fast path (`shaders.rs:70-89`) | Emissive fast path keeps the Sun self-lit; rim separates bodies against dark space backgrounds. |
| Shadows | `shadows: false` | None (no shadow map) | Exact match — both omit shadow passes for deterministic single-pass rendering. |

## 3. Conclusion

`lambert-1` is the conservative diffuse-only subset of `SPHERE_FRAGMENT_SHADER`: every baked entity's base albedo (`channels[10..14]`) and outward normal geometry map directly to the site shader, while Blinn-Phong specular (`0.25`), Fresnel rim (`0.15`), and Sun-centered point lighting remain strictly additive presentation enhancements on the interactive WebGL2 surface.
