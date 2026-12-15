# SIMBAKE-001 §4.6 Shading Model vs. Site Shaders (S5)

**Status:** Draft (S5 deliverable, Refs #8444)
**Spec:** [SIMBAKE-001-fcpxml-sim-profile.md](SIMBAKE-001-fcpxml-sim-profile.md) (§4.6, §5.1 R1/R2/R7)
**Code:** `crates/aprender-simbake/src/sim.rs`, `crates/aprender-scene-ir/src/color.rs`, `crates/aprender-scene-ir/src/raster.rs`

## 1. Scope & Rules

SIMBAKE-001 enforces **R1** (no pixels, image, codec, or GPU dependencies in bake crates), **R2** (no consumer brand names in spec prose — this document refers generically to "site shaders" and `aprender-scene-ir`), and **R7** (closed vocabulary: `lambert-1` and `unlit` only).

`aprender-simbake` (`src/sim.rs`) emits `shading` in the `.fcpxml` header (`HDR`) and per-entity `<ep>.shading` (`"lambert-1"` or `"unlit"`). The site rendering pipeline (`aprender-scene-ir`) consumes linear scene colors through a three-stage rasterizer (`SimdSwRaster`):
- **Stage A:** HDR linear Rec.709 framebuffer (`FrameTarget`, `RgbaLinear`).
- **Stage B:** Khronos PBR Neutral tone mapping (`apply_pbr_neutral_stage_b` → `pbr_neutral_tonemap`).
- **Stage C:** Post-tone-map linear 2D compositing (`fill_rect_linear`) and sRGB8 quantization (`quantize_srgb_dithered_u8`).

## 2. Parameter Mapping

| SIMBAKE-001 §4.6 Key | `sim.rs` Representation | `aprender-scene-ir` / Site Shaders |
|---|---|---|
| `shading.model` | `"lambert-1"` \| `"unlit"` (R7) | Diffuse Lambertian vs. unlit/emissive pass |
| `shading.light_dir` | `[lx, ly, lz]` (unit dir) | Primary directional light vector `l` |
| `shading.light_rgb` | `[lr, lg, lb]` (linear) | Directional light radiance |
| `shading.ambient_rgb` | `[ar, ag, ab]` (linear) | Constant ambient / hemisphere floor |
| `shading.shadows` | `false` (fixed) | Shadow-map / ray-cast disabled |
| `<ep>.shading` | `"lambert-1"` \| `"unlit"` | Per-entity shader branch |

## 3. Mathematical Differences

### 3.1 Shading Equation
- **SIMBAKE-001 §4.6:**
  - `unlit`: ignores `light_dir` and `light_rgb`; outputs base color directly.
  - `lambert-1`: `L = ambient_rgb + base_rgb * max(0, dot(n, l)) * light_rgb`, with `shadows: false`.
- **Site Shaders / `aprender-scene-ir`:**
  - Evaluates linear HDR lighting in Stage A, optionally combining multiple lights, environment/IBL terms, or specular/roughness BRDFs before Stage B.

### 3.2 Tone Mapping
- **SIMBAKE-001 §4.6:** No tone-mapping operator specified; values are unbounded linear.
- **`aprender-scene-ir` (`color.rs:145`, `raster.rs:84`):** Stage B applies `pbr_neutral_tonemap`:
  - Toe offset for `x = min(r, g, b)`: `x - 6.25 * x^2` if `x < 0.08`, else `0.04`.
  - Below `START_COMPRESSION = 0.76` (`0.8 - 0.04`): linear pass-through clamped to `[0, 1]`.
  - Above `0.76`: hyperbolic peak compression (`new_peak = 1 - d^2 / (peak + d - 0.76)`, `d = 0.24`) and desaturation (`DESATURATION = 0.15`) toward grey `new_peak` (`new_peak * (1.0 - k)` on all three channels).

### 3.3 Gamma / sRGB Transfer & Dithering
- **SIMBAKE-001 §4.6:** Linear space only (no transfer function).
- **`aprender-scene-ir` (`color.rs:395,443`):** IEC 61966-2-1 transfer (`12.92 * c` for `c <= 0.0031308`, `1.055 * c^(1/2.4) - 0.055` above) followed by spatial Interleaved Gradient Noise (IGN) dithering (`IGN(x, y) - 0.5` in `[-0.5, +0.5)` LSB) in `quantize_srgb_dithered_u8`.

### 3.4 Emissive Term
- **SIMBAKE-001 §4.6:** No separate `emissive` field; self-illumination is represented only via `unlit` or `ambient_rgb`.
- **Site Shaders / `aprender-scene-ir`:** Supports additive HDR emissive in Stage A (tone-mapped in Stage B) and post-tone-map 2D overlays in Stage C (`fill_rect_linear`).

### 3.5 Directional vs. Multi-Light & Shadows
- **SIMBAKE-001 §4.6:** Single directional light (`light_dir`), uniform `ambient_rgb`, `shadows: false`.
- **Site Shaders:** May include multiple lights, environment maps, and shadow attenuation.

## 4. Invariant vs. Visually Divergent Properties

- **Invariant:**
  - Projected geometry silhouettes, right-handed `+y`-up coordinates, and §4.7 reference bounds.
  - Diffuse terminator location (`dot(n, l) = 0`) and monotonic luminance ordering below `0.76`.
  - `unlit` entity flat-color identity (modulo tone-map toe `0.04` and sRGB transfer).
- **Differs Visually:**
  - **Highlights (`peak >= 0.76`):** `aprender-scene-ir` compresses and desaturates via PBR Neutral; raw `lambert-1` clips.
  - **Shadow & Ambient Fill:** `lambert-1` uses flat `ambient_rgb` with `shadows: false`; site shaders may add IBL/multi-light/shadows.
  - **Emissive & Overlays:** Stage C post-tone-map compositing bypasses PBR Neutral compression.
  - **Quantization:** `aprender-scene-ir` applies sRGB gamma + spatial IGN dithering.
