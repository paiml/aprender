use super::*;

const VALID_SHADER: &str = r#"
// Vector add compute shader
/* nested /* block */ comment */
@compute
@workgroup_size(64u, 1u, 1u)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let loop_count = 4u;
    for (var i = 0u; i < loop_count; i = i + 1u) {
        let _x = gid.x + i;
    }
}
"#;

#[test]
fn valid_wgsl_shaders_and_exact_webgpu_boundaries_pass() {
    for (label, src) in [
        ("standard", VALID_SHADER),
        (
            "crlf",
            "@compute\r\n@workgroup_size(64)\r\nfn main() {}\r\n",
        ),
        (
            "spaced attrs and trailing comma",
            "@ compute @/*c*/workgroup_size ( 64i , ) fn main() {}",
        ),
        ("max x=256", "@compute @workgroup_size(256, 1, 1) fn m() {}"),
        ("max y=256", "@compute @workgroup_size(1, 256, 1) fn m() {}"),
        ("max z=64", "@compute @workgroup_size(1, 1, 64) fn m() {}"),
        (
            "max total 16*16=256",
            "@compute @workgroup_size(16, 16, 1) fn m() {}",
        ),
        (
            "max total 4*4*16=256",
            "@compute @workgroup_size(4, 4, 16) fn m() {}",
        ),
        (
            "reversed attr order and helper fn",
            "@workgroup_size(64) @compute fn m() {} fn helper() {}",
        ),
        (
            "loop inside comment allowed",
            "@compute @workgroup_size(1) fn m() { // loop {\n /* loop { */ }",
        ),
    ] {
        let r = verify_wgsl_shader(src);
        assert!(r.passed, "{label} must pass: {:?}", r.violations);
        assert!(r.violations.is_empty(), "{label}: {:?}", r.violations);
    }
}

#[test]
fn invalid_bytes_comments_bounds_and_unbounded_loops_fail_with_exact_reasons() {
    for (label, src, needle) in [
        (
            "nul byte",
            "@compute @workgroup_size(1)\0 fn m() {}",
            "invalid byte 0x00",
        ),
        (
            "lone cr",
            "@compute\r@workgroup_size(1) fn m() {}",
            "invalid byte 0x0d",
        ),
        (
            "non-ascii nbsp",
            "@compute\u{00A0}@workgroup_size(1) fn m() {}",
            "invalid byte",
        ),
        (
            "unterminated block comment",
            "/* /* nested */ @compute @workgroup_size(1)",
            "unterminated block comment",
        ),
        (
            "missing @compute",
            "@workgroup_size(64) fn m() {}",
            "at least one `@compute`",
        ),
        (
            "commented @compute ignored",
            "// @compute\n@workgroup_size(64) fn m() {}",
            "at least one `@compute`",
        ),
        (
            "missing @workgroup_size",
            "@compute fn m() {}",
            "@compute entry point missing `@workgroup_size(...)`",
        ),
        (
            "nested commented @workgroup_size ignored",
            "@compute /* /* inner */ @workgroup_size(64) */ fn m() {}",
            "@compute entry point missing `@workgroup_size(...)`",
        ),
        (
            "second @compute missing @workgroup_size (first has none)",
            "@compute fn a() {} @compute @workgroup_size(64) fn b() {}",
            "@compute entry point missing `@workgroup_size(...)`",
        ),
        (
            "second @compute missing @workgroup_size (second has none)",
            "@compute @workgroup_size(64) fn a() {} @compute fn b() {}",
            "@compute entry point missing `@workgroup_size(...)`",
        ),
        (
            "workgroup_size on non-fn var declaration does not leak to next @compute",
            "@workgroup_size(64) var<private> g: u32;\n@compute fn main() {}",
            "@compute entry point missing `@workgroup_size(...)`",
        ),
        (
            "workgroup_size on non-fn struct declaration does not leak to next @compute",
            "@workgroup_size(64) struct S { a: u32 }\n@compute fn main() {}",
            "@compute entry point missing `@workgroup_size(...)`",
        ),
        (
            "@compute on var<private> without any fn is not a compute entry point",
            "@compute @workgroup_size(64) var<private> g: u32;",
            "at least one `@compute`",
        ),
        (
            "@compute on struct without any fn is not a compute entry point",
            "@compute @workgroup_size(64) struct S { a: u32 }",
            "at least one `@compute`",
        ),
        (
            "@compute on var<private> followed by valid @compute fn still fails",
            "@compute @workgroup_size(64) var<private> g: u32;\n@compute @workgroup_size(64) fn main() {}",
            "`@compute` is only permitted on `fn` declarations",
        ),
        (
            "@compute on struct followed by valid @compute fn still fails",
            "@compute @workgroup_size(64) struct S { a: u32 }\n@compute @workgroup_size(64) fn main() {}",
            "`@compute` is only permitted on `fn` declarations",
        ),
        (
            "malformed missing lparen",
            "@compute @workgroup_size 64 fn m() {}",
            "malformed @workgroup_size missing `(`",
        ),
        (
            "unterminated lparen",
            "@compute @workgroup_size(64",
            "unterminated @workgroup_size(`",
        ),
        (
            "empty args",
            "@compute @workgroup_size() fn m() {}",
            "requires 1..=3 dimensions, got 0",
        ),
        (
            "double comma",
            "@compute @workgroup_size(64,,1) fn m() {}",
            "empty argument in @workgroup_size",
        ),
        (
            "4 dimensions",
            "@compute @workgroup_size(1, 1, 1, 1) fn m() {}",
            "requires 1..=3 dimensions, got 4",
        ),
        (
            "non-literal override",
            "@compute @workgroup_size(WG_X) fn m() {}",
            "non-literal workgroup_size dim `WG_X`",
        ),
        (
            "expr addition",
            "@compute @workgroup_size(4 + 4) fn m() {}",
            "expected `,` in @workgroup_size, got `+`",
        ),
        (
            "negative dim",
            "@compute @workgroup_size(-1) fn m() {}",
            "non-literal workgroup_size dim `-`",
        ),
        (
            "u32 overflow",
            "@compute @workgroup_size(4294967296) fn m() {}",
            "workgroup_size dim overflow",
        ),
        (
            "zero x",
            "@compute @workgroup_size(0, 1, 1) fn m() {}",
            "workgroup_size dimension must be > 0",
        ),
        (
            "zero y",
            "@compute @workgroup_size(1, 0, 1) fn m() {}",
            "workgroup_size dimension must be > 0",
        ),
        (
            "zero z",
            "@compute @workgroup_size(1, 1, 0) fn m() {}",
            "workgroup_size dimension must be > 0",
        ),
        (
            "x > 256",
            "@compute @workgroup_size(257, 1, 1) fn m() {}",
            "exceeds WebGPU default limits",
        ),
        (
            "y > 256",
            "@compute @workgroup_size(1, 257, 1) fn m() {}",
            "exceeds WebGPU default limits",
        ),
        (
            "z > 64",
            "@compute @workgroup_size(1, 1, 65) fn m() {}",
            "exceeds WebGPU default limits",
        ),
        (
            "product > 256",
            "@compute @workgroup_size(16, 16, 2) fn m() {}",
            "exceeds WebGPU default limits",
        ),
        (
            "second oversized entry point caught",
            "@compute @workgroup_size(64) fn a() {} @compute @workgroup_size(512) fn b() {}",
            "exceeds WebGPU default limits",
        ),
        (
            "unbounded loop {",
            "@compute @workgroup_size(64) fn m() { loop { } }",
            "unbounded WGSL `loop`/`while` statement is not permitted",
        ),
        (
            "unbounded loop with comment before brace",
            "@compute @workgroup_size(64) fn m() { loop /* c */ { } }",
            "unbounded WGSL `loop`/`while` statement is not permitted",
        ),
        (
            "unbounded loop with attribute before brace",
            "@compute @workgroup_size(64) fn m() { loop @diagnostic(off, derivative_uniformity) { } }",
            "unbounded WGSL `loop`/`while` statement is not permitted",
        ),
        (
            "unbounded while true",
            "@compute @workgroup_size(64) fn m() { while true { } }",
            "unbounded WGSL `loop`/`while` statement is not permitted",
        ),
    ] {
        let r = verify_wgsl_shader(src);
        assert!(!r.passed, "{label} must fail");
        assert!(
            r.violations.iter().any(|v| v.contains(needle)),
            "{label}: expected `{needle}` in {:?}",
            r.violations
        );
    }
}
