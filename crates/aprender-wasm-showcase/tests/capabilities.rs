//! Integration tests for `aprender-wasm-showcase` capability manifest and `F-WSC3D-01`.

use aprender_wasm_showcase::{showcase_capabilities_json, CAPABILITIES, MAX_MEMORY_BYTES};

#[test]
fn showcase_capabilities_json_matches_contract() {
    let raw = showcase_capabilities_json();
    let parsed: serde_json::Value = serde_json::from_str(&raw).expect("valid JSON manifest");

    assert_eq!(parsed["schema_version"], "1.0");
    assert_eq!(parsed["crate_version"], env!("CARGO_PKG_VERSION"));
    assert_eq!(parsed["max_memory_bytes"], MAX_MEMORY_BYTES);
    assert_eq!(parsed["max_memory_bytes"], 268_435_456);
    assert_eq!(parsed["simd128"], cfg!(target_feature = "simd128"));

    let caps: Vec<&str> = parsed["capabilities"]
        .as_array()
        .expect("capabilities array")
        .iter()
        .map(|v| v.as_str().expect("capability string"))
        .collect();
    assert_eq!(caps, CAPABILITIES);
}

#[test]
fn f_wsc3d_01_zero_wgpu_dependency() {
    let manifest = include_str!("../Cargo.toml");
    assert!(
        !manifest.contains("wgpu ="),
        "F-WSC3D-01 violated: aprender-wasm-showcase must never depend on wgpu"
    );
}
