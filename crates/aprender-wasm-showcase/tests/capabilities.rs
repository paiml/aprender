//! Integration tests for `aprender-wasm-showcase` capability manifest and `F-WSC3D-01`.

use aprender_wasm_showcase::{showcase_capabilities_json, MAX_MEMORY_BYTES};

#[test]
fn showcase_capabilities_json_matches_contract() {
    let raw = showcase_capabilities_json();
    let parsed: serde_json::Value = serde_json::from_str(&raw).expect("valid JSON manifest");

    assert_eq!(parsed["schema_version"], "1.0");
    assert_eq!(parsed["crate_version"], env!("CARGO_PKG_VERSION"));
    assert_eq!(parsed["max_memory_bytes"], MAX_MEMORY_BYTES);
    assert_eq!(parsed["max_memory_bytes"], 268_435_456);

    #[cfg(not(target_feature = "simd128"))]
    assert_eq!(
        parsed["simd128"], false,
        "non-simd128 host must report simd128=false"
    );
    #[cfg(target_feature = "simd128")]
    assert_eq!(
        parsed["simd128"], true,
        "simd128 target must report simd128=true"
    );

    let caps: Vec<&str> = parsed["capabilities"]
        .as_array()
        .expect("capabilities array")
        .iter()
        .map(|v| v.as_str().expect("capability string"))
        .collect();
    assert_eq!(
        caps,
        [
            "models",
            "presentations",
            "tracing",
            "testing",
            "logging",
            "instrumentation"
        ]
    );
}

#[test]
fn f_wsc3d_01_zero_wgpu_dependency() {
    let manifest = include_str!("../Cargo.toml");
    assert!(
        !manifest.contains("wgpu"),
        "F-WSC3D-01 violated: aprender-wasm-showcase Cargo.toml must never reference wgpu"
    );
}
