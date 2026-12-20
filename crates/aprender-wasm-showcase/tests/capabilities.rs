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

/// Strip JS `/* ... */` block comments and `// ...` line comments from a script body.
fn strip_js_comments(src: &str) -> String {
    let mut no_blocks = String::with_capacity(src.len());
    let mut rest = src;
    while let Some((before, after)) = rest.split_once("/*") {
        no_blocks.push_str(before);
        rest = after.split_once("*/").map_or("", |(_, tail)| tail);
    }
    no_blocks.push_str(rest);

    no_blocks
        .lines()
        .map(|line| line.split_once("//").map_or(line, |(code, _)| code))
        .collect::<Vec<_>>()
        .join("\n")
}

/// Return `true` iff `html` contains a `<script type="module">` whose uncommented
/// statements import `./pkg/aprender_wasm_showcase.js`, invoke `showcase_capabilities_json()`,
/// assign to `textContent`, and never reference `innerHTML`.
fn has_active_wasm_capabilities_call(html: &str) -> bool {
    let Some((_, after_open)) = html.split_once("<script type=\"module\">") else {
        return false;
    };
    let Some((script_body, _)) = after_open.split_once("</script>") else {
        return false;
    };
    let code = strip_js_comments(script_body);
    let lines: Vec<&str> = code
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();

    let has_import = lines.iter().any(|l| {
        l.starts_with("import ")
            && l.contains("showcase_capabilities_json")
            && l.contains("\"./pkg/aprender_wasm_showcase.js\"")
    });
    let has_call = lines
        .iter()
        .any(|l| !l.starts_with("import ") && l.contains("showcase_capabilities_json()"));
    let has_text_content = lines.iter().any(|l| l.contains(".textContent ="));
    let uses_inner_html = code.contains("innerHTML");

    has_import && has_call && has_text_content && !uses_inner_html
}

#[test]
fn web_entrypoint_calls_wasm_capabilities_safely() {
    let html = include_str!("../web/index.html");
    assert!(
        has_active_wasm_capabilities_call(html),
        "web/index.html must actively import and call showcase_capabilities_json() in <script type=\"module\">"
    );

    // Mutation self-tests: commenting out or deleting the call MUST fail the check.
    let commented_out = html.replace(
        "out.textContent = JSON.stringify(JSON.parse(showcase_capabilities_json()), null, 2);",
        "// out.textContent = JSON.stringify(JSON.parse(showcase_capabilities_json()), null, 2);",
    );
    assert!(
        !has_active_wasm_capabilities_call(&commented_out),
        "commented-out call must fail check"
    );

    let block_commented = html.replace(
        "out.textContent = JSON.stringify(JSON.parse(showcase_capabilities_json()), null, 2);",
        "/* out.textContent = JSON.stringify(JSON.parse(showcase_capabilities_json()), null, 2); */",
    );
    assert!(
        !has_active_wasm_capabilities_call(&block_commented),
        "block-commented call must fail check"
    );

    let call_deleted = html.replace(
        "JSON.parse(showcase_capabilities_json())",
        "JSON.parse(\"{}\")",
    );
    assert!(
        !has_active_wasm_capabilities_call(&call_deleted),
        "deleted call must fail check"
    );
}

#[test]
fn build_wasm_script_generates_web_pkg_for_index_html() {
    let script = include_str!("../build-wasm.sh");
    let active: Vec<&str> = script
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .collect();
    let joined = active.join("\n");
    assert!(
        joined.contains("cargo build")
            && joined.contains("--target wasm32-unknown-unknown")
            && joined.contains("-p aprender-wasm-showcase"),
        "build-wasm.sh must build aprender-wasm-showcase for wasm32-unknown-unknown"
    );
    assert!(
        joined.contains("wasm-bindgen --target web --out-dir")
            && joined.contains("/web/pkg")
            && joined.contains("aprender_wasm_showcase.wasm"),
        "build-wasm.sh must emit web/pkg/aprender_wasm_showcase.js via wasm-bindgen"
    );
}
