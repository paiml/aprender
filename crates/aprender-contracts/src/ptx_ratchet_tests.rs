use std::fs;
use std::path::PathBuf;

use super::{analyze_rust_source, scan_kernels_dir};

#[test]
fn detects_live_production_contract_attributes() {
    for src in [
        r#"#[contract("c", equation = "e")] pub fn k() {}"#,
        r#"#[aprender_contracts_macros::contract("c")] pub struct K;"#,
        r#"#[contract("c")] pub enum E { A }"#,
        r#"#[contract("c")] pub trait T {}"#,
        r#"#[contract("c")] pub mod m {}"#,
        r#"#[contract("c")] impl K {}"#,
        r#"impl K { #[contract("c")] pub fn emit_ptx(&self) {} }"#,
        r#"trait T { #[contract("c")] fn emit_ptx(&self) {} }"#,
        r#"#[cfg(not(test))] mod p { #[contract("c")] pub fn f() {} }"#,
        r#"#[cfg(any(test, unix))] mod p { #[contract("c")] pub fn f() {} }"#,
        "#[cfg(test)] mod t;\n#[contract(\"c\")]\npub fn real() {}",
        "#[cfg(test)]\n#[path = \"same_dir_tests.rs\"]\nmod tests;\n#[contract(\"c\")]\npub fn real() {}",
    ] {
        assert_eq!(analyze_rust_source(src), Ok(true), "expected true for src={src}");
    }
}

#[test]
fn ignores_comments_strings_raw_strings_inner_attr_and_macros() {
    for src in [
        r#"#![contract("c")] pub fn k() {}"#,
        r#"// #[contract("c")] pub fn k() {}"#,
        r#"/* #[contract("c")] */ pub fn k() {}"#,
        r##"const S: &str = "#[contract(\"c\")]"; pub fn k() {}"##,
        r####"const R: &str = r#"" #[contract("c")]"#; pub fn k() {}"####,
        r####"const C: &std::ffi::CStr = cr#"" #[contract("c")]"#; pub fn k() {}"####,
        r#"macro_rules! m { () => { #[contract("c")] fn x() {} }; }"#,
        r#"#[my_contract("c")] pub fn k() {}"#,
    ] {
        assert_eq!(analyze_rust_source(src), Ok(false), "src={src}");
    }
}

#[test]
fn ignores_all_test_and_dead_cfg_forms() {
    for src in [
        r#"#[cfg(test)] mod t { #[contract("c")] fn f() {} }"#,
        r#"#![cfg(test)] #[contract("c")] pub fn k() {}"#,
        r#"#[cfg(all(test, unix))] mod t { #[contract("c")] fn f() {} }"#,
        r#"#[cfg(not(not(test)))] mod t { #[contract("c")] fn f() {} }"#,
        r#"#[cfg(any())] mod dead { #[contract("c")] fn f() {} }"#,
        r#"#[cfg(not(all()))] mod dead { #[contract("c")] fn f() {} }"#,
        r#"#[cfg(not(all(true)))] mod dead { #[contract("c")] fn f() {} }"#,
        r#"#[cfg(not(any(true)))] mod dead { #[contract("c")] fn f() {} }"#,
        r#"#[cfg(false)] mod dead { #[contract("c")] fn f() {} }"#,
        r#"#[cfg(all(false, unix))] mod dead { #[contract("c")] fn f() {} }"#,
        r#"#[cfg(not(true))] mod dead { #[contract("c")] fn f() {} }"#,
        r#"#[cfg(any(false, test))] mod dead { #[contract("c")] fn f() {} }"#,
        r#"impl K { #[cfg(test)] fn t() { #[contract("c")] fn f() {} } }"#,
        r#"trait T { #[cfg(test)] fn t() { #[contract("c")] fn f() {} } }"#,
        r#"fn f() { #[cfg(test)] { #[contract("c")] fn g() {} } }"#,
        r#"#[cfg(doctest)] mod d { #[contract("c")] fn f() {} }"#,
        r#"#[test] fn t() { #[contract("c")] fn inner() {} }"#,
        r#"#[tokio :: test] async fn t() { #[contract("c")] fn inner() {} }"#,
        r#"#[rstest] fn t() { #[contract("c")] fn inner() {} }"#,
        r#"#[test_case(1)] fn t() { #[contract("c")] fn inner() {} }"#,
        r#"#[bench] fn b() { #[contract("c")] fn inner() {} }"#,
        r#"#[cfg(test)] impl Foo<{ 3 }> { #[contract("c")] fn f() {} }"#,
    ] {
        assert_eq!(analyze_rust_source(src), Ok(false), "src={src}");
    }
}

#[test]
fn refuses_include_macro_body_and_production_path_or_custom_test_prefix_bypass() {
    for src in [
        r#"#[contract("c")] include!("gemm.inc");"#,
        r#"#[contract("c")] include!{"../other.rs"};"#,
        r#"#[contract("c")] include!["../other.rs"];"#,
        r#"#[contract("c")] fn f() { include!("inner.rs"); }"#,
        r#"#[contract("c")] type T = include!("inner.rs");"#,
        r#"macro_rules! m { () => { include!("../other.rs"); }; }"#,
        r#"#[test_custom] fn f() { include!("../other.rs"); }"#,
        r#"#[custom_test] fn f() { include!("../other.rs"); }"#,
        r#"#[contract("c")] #[path = "../other.rs"] mod o;"#,
        r#"#[contract("c")] #[cfg_attr(all(), path = "../other.rs")] mod o;"#,
        r#"#[contract("c")] #[cfg_attr(false, path = "../other.rs")] mod o;"#,
        r#"#[contract("c")] #[cfg_attr(feature = "]", path = "ok.rs")] mod o;"#,
        r#"#[contract("c")] #[path = "sub/a.rs"] mod o;"#,
    ] {
        assert!(
            analyze_rust_source(src).is_err(),
            "expected err for src={src}"
        );
    }
}

#[test]
fn scan_kernels_dir_enforces_ceiling_antivacuity_nonrs_tests_skip_and_symlinks() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let base = tmp.path();

    // Anti-vacuity on empty dir
    let empty = base.join("empty");
    fs::create_dir_all(&empty).expect("mkdir");
    assert!(scan_kernels_dir(&empty, 0)
        .unwrap_err()
        .contains("anti-vacuity"));

    // Clean pass, ceiling exceeded, and *_tests.rs / tests.rs skipped so test contracts cannot inflate annotated
    let d = base.join("ok");
    fs::create_dir_all(&d).expect("mkdir");
    fs::write(d.join("a.rs"), r#"#[contract("c")] pub fn a() {}"#).expect("write");
    fs::write(d.join("b.rs"), "pub fn b() {}").expect("write");
    fs::write(d.join("b_tests.rs"), r#"#[contract("fake")] pub fn t() {}"#).expect("write");
    fs::write(d.join("tests.rs"), r#"#[contract("fake")] pub fn t() {}"#).expect("write");
    let (total, annotated) = scan_kernels_dir(&d, 1).expect("pass at ceiling");
    assert_eq!((total, annotated, total - annotated), (2, 1, 1));
    assert!(scan_kernels_dir(&d, 0)
        .unwrap_err()
        .contains("exceeds ceiling"));

    // Non-.rs file refused
    let nonrs = base.join("nonrs");
    fs::create_dir_all(&nonrs).expect("mkdir");
    fs::write(nonrs.join("a.rs"), r#"#[contract("c")] pub fn a() {}"#).expect("write");
    fs::write(nonrs.join("extra.inc"), "pub fn x() {}").expect("write");
    assert!(scan_kernels_dir(&nonrs, 0)
        .unwrap_err()
        .contains("non-.rs file forbidden"));

    // Symlink and non-regular file (FIFO) refused
    #[cfg(unix)]
    {
        let sym = base.join("sym");
        fs::create_dir_all(&sym).expect("mkdir");
        std::os::unix::fs::symlink(d.join("a.rs"), sym.join("link.rs")).expect("symlink");
        assert!(scan_kernels_dir(&sym, 1)
            .unwrap_err()
            .contains("symlinks forbidden"));

        let fifo_dir = base.join("fifo");
        fs::create_dir_all(&fifo_dir).expect("mkdir");
        let fifo_path = fifo_dir.join("pipe.rs");
        let status = std::process::Command::new("mkfifo")
            .arg(&fifo_path)
            .status()
            .expect("mkfifo");
        assert!(status.success(), "mkfifo failed");
        assert!(scan_kernels_dir(&fifo_dir, 1)
            .unwrap_err()
            .contains("non-regular file forbidden"));
    }
}

#[test]
fn real_aprender_gpu_kernels_dir_parses_cleanly() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let kernels = manifest_dir.join("../aprender-gpu/src/kernels");
    assert!(
        kernels.is_dir(),
        "expected workspace kernels dir at {}",
        kernels.display()
    );
    let (total, annotated) =
        scan_kernels_dir(&kernels, 300).expect("real kernels dir scans cleanly");
    assert!(total >= 200, "expected >=200 kernel files, got {total}");
    assert!(
        annotated <= total,
        "annotated {annotated} must not exceed total {total}"
    );
}
