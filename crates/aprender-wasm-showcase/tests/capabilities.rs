//! Integration tests for `aprender-wasm-showcase` capability manifest and `F-WSC3D-01`.

use aprender_wasm_showcase::{
    build_capabilities_json, showcase_capabilities_json, MAX_MEMORY_BYTES,
};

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
fn build_capabilities_json_reflects_both_simd128_states() {
    let with_simd: serde_json::Value =
        serde_json::from_str(&build_capabilities_json(true)).expect("valid JSON");
    let without_simd: serde_json::Value =
        serde_json::from_str(&build_capabilities_json(false)).expect("valid JSON");

    assert_eq!(with_simd["simd128"], true);
    assert_eq!(without_simd["simd128"], false);
    assert_eq!(with_simd["schema_version"], "1.0");
    assert_eq!(without_simd["schema_version"], "1.0");
    assert_eq!(with_simd["max_memory_bytes"], 268_435_456);
    assert_eq!(without_simd["max_memory_bytes"], 268_435_456);
}

#[test]
fn f_wsc3d_01_zero_wgpu_dependency() {
    let manifest = include_str!("../Cargo.toml");
    assert!(
        !manifest.contains("wgpu"),
        "F-WSC3D-01 violated: aprender-wasm-showcase Cargo.toml must never reference wgpu"
    );
}

#[test]
fn build_rs_enforces_wasm32_max_memory_link_arg() {
    let build_rs = include_str!("../build.rs");
    let expected = format!("cargo:rustc-cdylib-link-arg=--max-memory={MAX_MEMORY_BYTES}");
    assert!(
        build_rs.contains("CARGO_CFG_TARGET_ARCH") && build_rs.contains("\"wasm32\""),
        "build.rs must gate linker flag on wasm32 target"
    );
    assert!(
        build_rs.contains(&expected),
        "build.rs must emit {expected}"
    );
}
