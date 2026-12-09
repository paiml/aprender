//! WebGL2 + WASM 3D orbital mechanics renderer for `aprender-simulate`.
//!
//! Architecture:
//! - **Pure-Rust core** (`shaders`, `mesh`, `controller`, `boot`): compiles and
//!   tests natively on Linux with zero `web-sys` dependency.
//! - **Browser glue** (`#[cfg(target_arch = "wasm32")]` modules `webgl`, `dom`):
//!   `#[wasm_bindgen(start)]` finds `[data-sim-canvas]`, defers WebGL2 init via
//!   `IntersectionObserver`, wires sibling controls, handles context loss and
//!   restore, caps DPR at 2, and renders instanced spheres + triangle-strip
//!   trails in camera-relative AU coordinates.

pub mod boot;
pub mod controller;
pub mod e2e;
pub mod mesh;
pub mod presets;
pub mod shaders;

#[cfg(target_arch = "wasm32")]
mod dom;
#[cfg(target_arch = "wasm32")]
mod webgl;

pub use boot::{boot_js, DEFAULT_LOADER_FILENAME};
pub use controller::{
    capped_dpr, preset_select_value, resolve_initial_preset, BodyVisual, ContextState,
    OrbitWebController, Preset, ALL_PRESETS, CONTEXT_RESTORE_TIMEOUT_MS, DEFAULT_FRAME_BUDGET_MS,
    DEFAULT_READOUT_INTERVAL_MS, DEFAULT_TRAIL_CAPACITY, INSTANCE_FLOATS, MAX_DPR,
    MAX_SPEED_SUBSTEPS, MIN_SPEED_SUBSTEPS, PRESET_BUTTON_SELECTOR, PRESET_SELECT_SELECTOR,
    SPEED_SELECT_SELECTOR,
};
pub use e2e::{
    analyze_rgba_pixels, build_e2e_html, check_bundle_budget, has_non_blank_pixels,
    BundleBudgetReport, BundleFileMetric, PixelStats, MIN_NON_BACKGROUND_PIXELS,
    NO_WEBGL_CHROME_ARGS, REQUIRED_BUNDLE_FILES, SIM_ENVELOPE_GZ_BYTES, SWIFTSHADER_CHROME_ARGS,
};
pub use mesh::{
    build_trail_ribbon, generate_uv_sphere, SphereMesh, TrailMesh, TrailRing, SPHERE_VERTEX_FLOATS,
    TRAIL_VERTEX_FLOATS,
};
pub use shaders::{
    SPHERE_FRAGMENT_SHADER, SPHERE_VERTEX_SHADER, TRAIL_FRAGMENT_SHADER, TRAIL_VERTEX_SHADER,
};
