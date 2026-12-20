//! Sovereign Stack 6-capability WASM showcase and 3D cockpit (`WSC-2026`).
//!
//! Architectural guardrails (`F-WSC3D-01`):
//! - Zero `wgpu` dependency (`.wasm.gz <= 600 KB` budget).
//! - Zero `--cfg=web_sys_unstable_apis` (preserves `aprender-present-lib` Canvas2D builds).
//! - Hard linear memory cap: `256 MiB` (`268_435_456` bytes, enforced by `build.rs` on `wasm32`).

use serde::Serialize;

/// Hard linear memory ceiling for the WASM showcase (`256 MiB`).
pub const MAX_MEMORY_BYTES: usize = 256 * 1024 * 1024;

/// The 6 Sovereign Stack capabilities exposed by this showcase.
pub const CAPABILITIES: [&str; 6] = [
    "models",
    "presentations",
    "tracing",
    "testing",
    "logging",
    "instrumentation",
];

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
struct ShowcaseCapabilities {
    schema_version: &'static str,
    crate_version: &'static str,
    max_memory_bytes: usize,
    simd128: bool,
    capabilities: [&'static str; 6],
}

/// Build the JSON capability manifest for the given `simd128` flag.
#[must_use]
pub fn build_capabilities_json(simd128: bool) -> String {
    let caps = ShowcaseCapabilities {
        schema_version: "1.0",
        crate_version: env!("CARGO_PKG_VERSION"),
        max_memory_bytes: MAX_MEMORY_BYTES,
        simd128,
        capabilities: CAPABILITIES,
    };
    serde_json::to_string(&caps).expect("ShowcaseCapabilities serialization is infallible")
}

/// Return the JSON capability manifest for the 6-capability WASM showcase.
///
/// Exported as a `#[wasm_bindgen]` symbol on `wasm32-unknown-unknown` and
/// callable directly from native/WASI hosts.
#[cfg_attr(
    all(target_arch = "wasm32", target_os = "unknown"),
    wasm_bindgen::prelude::wasm_bindgen
)]
#[must_use]
pub fn showcase_capabilities_json() -> String {
    build_capabilities_json(cfg!(target_feature = "simd128"))
}
