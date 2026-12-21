use super::analyze_rust_source;

#[test]
fn detects_live_production_contract_attributes() {
    for src in [
        r#"#[contract("c", equation = "e")] pub fn k() {}"#,
        r#"#[r#contract("c")] pub fn k() {}"#,
        r#"#[contract("c")] pub fn a() {} pub fn b() {}"#,
        r#"#[aprender_contracts_macros::contract("c")] pub struct K;"#,
        r#"#[aprender_contracts_macros::r#contract("c")] pub fn k() {}"#,
        r#"#[r#aprender_contracts_macros::contract("c")] pub fn k() {}"#,
        r#"#[contract("c")] pub enum E { A }"#,
        r#"#[contract("c")] pub trait T {}"#,
        r#"#[contract("c")] pub mod m {}"#,
        r#"#[contract("c")] impl K {}"#,
        r#"impl K { #[contract("c")] pub fn emit_ptx(&self) {} }"#,
        r#"trait T { #[contract("c")] fn emit_ptx(&self) {} }"#,
        r#"#[cfg(not(test))] mod p { #[contract("c")] pub fn f() {} }"#,
        r#"#[cfg(not(all(true, unix)))] mod p { #[contract("c")] pub fn f() {} }"#,
        r#"#[cfg(all(true, unix))] mod p { #[contract("c")] pub fn f() {} }"#,
        r#"#[cfg(not(true, unix))] mod p { #[contract("c")] pub fn f() {} }"#,
        r#"#[cfg(any(test, unix))] mod p { #[contract("c")] pub fn f() {} }"#,
        r#"#[allow(test)] mod p { #[contract("c")] pub fn f() {} }"#,
        r#"#[cfg(a, b)] mod p { #[contract("c")] pub fn f() {} }"#,
        r#"#[cfg(test, unix)] mod p { #[contract("c")] pub fn f() {} }"#,
        r#"#[contract("c")] #[cfg_attr(all(), doc = "x")] mod o;"#,
        r#"#[contract("c")] #[cfg_attr(all(), doc(a, path = "x"))] mod o;"#,
        r#"#[contract("c")] #[cfg_attr(all(), cfg_attr(path = "a.rs", doc = "x"))] mod o;"#,
        r#"#[contract("c")] #[doc(hidden, path = "x")] mod o;"#,
        r#"#[contract("c")] #[cfg_attr(path = "a.rs", doc = "x")] mod o;"#,
        r#"fn f() { g({ #[contract("c")] fn h() {} }); }"#,
        r#"fn f() { let _ = { #[contract("c")] fn g() {} }; }"#,
        r#"fn f(x: u8) { match x { _ => { #[contract("c")] fn g() {} } } }"#,
        r#"fn f() { let _ = S { a: { #[contract("c")] fn g() {} } }; }"#,
        r#"enum E { A = { #[contract("c")] fn g() {} 1 } }"#,
        r#"impl K { const C: () = { #[contract("c")] fn g() {} }; }"#,
        r#"trait T { const C: () = { #[contract("c")] fn g() {} }; }"#,
        r#"struct S { a: [u8; { #[contract("c")] fn g() {} 1 }] }"#,
        r#"struct S<const N: usize = { #[contract("c")] fn g() {} 1 }>([u8; N]);"#,
        r#"struct S<T = [u8; { #[contract("c")] fn g() {} 1 }]>(T);"#,
        r#"impl K { fn f() { #[contract("c")] fn g() {} } }"#,
        r#"trait T { fn f() { #[contract("c")] fn g() {} } }"#,
        r#"impl K { type A = [u8; { #[contract("c")] fn g() {} 1 }]; }"#,
        r#"trait T { type A = [u8; { #[contract("c")] fn g() {} 1 }]; }"#,
        r#"fn f(x: [u8; { #[contract("c")] fn g() {} 1 }]) {}"#,
        r#"extern "C" { fn f(x: [u8; { #[contract("c")] fn g() {} 1 }]); }"#,
        r#"extern "C" { static S: [u8; { #[contract("c")] fn g() {} 1 }]; }"#,
        r#"fn f(s: S) { let S { a: const { #[contract("c")] fn g() {} } } = s; }"#,
        r#"type F = fn(x: [u8; { #[contract("c")] fn g() {} 1 }]);"#,
        r#"fn f() { _ = { #[contract("c")] fn g() {} }; }"#,
        r#"fn f() { let _ = ..{ #[contract("c")] fn g() {} 1 }; }"#,
        "#[cfg(test)] mod t;\n#[contract(\"c\")]\npub fn real() {}",
        "#[cfg(test)]\n#[path = \"same_dir_tests.rs\"]\nmod tests;\n#[contract(\"c\")]\npub fn real() {}",
    ] {
        assert_eq!(
            analyze_rust_source(src),
            Ok(true),
            "expected true for src={src}"
        );
    }
}

#[test]
fn ignores_comments_strings_inner_attr_bare_and_overqualified_contract_and_macros() {
    for src in [
        r#"#![contract("c")] pub fn k() {}"#,
        r#"#[contract] pub fn k() {}"#,
        r#"#[other::contract("c")] pub fn k() {}"#,
        r#"#[aprender_contracts_macros::other("c")] pub fn k() {}"#,
        r#"#[aprender_contracts_macros::contract::x("c")] pub fn k() {}"#,
        r#"#[contract("c")] const K: u8 = 1;"#,
        r#"#[contract("c")] static S: u8 = 1;"#,
        r#"#[contract("c")] type T = u8;"#,
        r#"#[contract("c")] use std::fmt;"#,
        r#"#[contract("c")] extern crate core;"#,
        r#"#[contract("c")] union U { a: u8 }"#,
        r#"#[contract("c")] extern "C" {}"#,
        r#"#[contract("c")] foo!{}"#,
        r#"#[contract("c")] macro_rules! m { () => {} }"#,
        r#"#[contract("c")] trait A = Send;"#,
        r#"fn f() { #[contract("c")] let x = 1; }"#,
        r#"fn f() { #[contract("c")] { 1 } }"#,
        r#"fn f(x: u8) { match x { #[contract("c")] _ => {} _ => {} } }"#,
        r#"fn f() { let _ = S { #[contract("c")] a: 1 }; }"#,
        r#"enum E { #[contract("c")] A }"#,
        r#"impl K { #[contract("c")] const C: () = (); }"#,
        r#"trait T { #[contract("c")] const C: () = (); }"#,
        r#"fn f() { #[contract("c")] foo!(); }"#,
        r#"struct S { #[contract("c")] a: u8 }"#,
        r#"struct S<#[contract("c")] const N: usize>([u8; N]);"#,
        r#"struct S<#[contract("c")] T>(T);"#,
        r#"struct S<#[contract("c")] 'a>(&'a u8);"#,
        r#"impl K { #[contract("c")] type A = u8; }"#,
        r#"trait T { #[contract("c")] type A = u8; }"#,
        r#"fn f(#[contract("c")] x: u8) {}"#,
        r#"extern "C" { #[contract("c")] fn f(); }"#,
        r#"extern "C" { #[contract("c")] static S: u8; }"#,
        r#"fn f(s: S) { let S { #[contract("c")] a } = s; }"#,
        r#"impl K { fn f(#[contract("c")] &self) {} }"#,
        r#"type F = fn(#[contract("c")] u8);"#,
        r#"extern "C" { fn f(#[contract("c")] ...); }"#,
        r#"impl K { #[contract("c")] foo!(); }"#,
        r#"trait T { #[contract("c")] foo!(); }"#,
        r#"extern "C" { #[contract("c")] foo!(); }"#,
        r#"extern "C" { #[contract("c")] type T; }"#,
        r#"type F = fn(#[contract("c")] ...);"#,
        r#"// #[contract("c")] pub fn k() {}"#,
        r#"/* #[contract("c")] */ pub fn k() {}"#,
        r##"const S: &str = "#[contract(\"c\")]"; pub fn k() {}"##,
        r####"const R: &str = r#"" #[contract("c")]"#; pub fn k() {}"####,
        r####"const C: &std::ffi::CStr = cr#"" #[contract("c")]"#; pub fn k() {}"####,
        r#"macro_rules! m { () => { #[contract("c")] fn x() {} }; }"#,
        r#"macro_rules! m { () => { fn include() {} }; }"#,
        r#"#[my_contract("c")] pub fn k() {}"#,
    ] {
        assert_eq!(analyze_rust_source(src), Ok(false), "src={src}");
    }
}

#[test]
fn ignores_all_test_and_dead_cfg_forms_across_items_and_exprs() {
    for src in [
        r#"#[cfg(test)] mod t { #[contract("c")] fn f() {} }"#,
        r#"#[cfg(r#test)] mod t { #[contract("c")] fn f() {} }"#,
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
        r#"#[cfg(test)] const _: () = { #[contract("c")] fn f() {} };"#,
        r#"#[cfg(test)] type T = [u8; { #[contract("c")] fn g() {} 1 }];"#,
        r#"impl K { #[cfg(test)] type A = [u8; { #[contract("c")] fn g() {} 1 }]; }"#,
        r#"trait T { #[cfg(test)] type A = [u8; { #[contract("c")] fn g() {} 1 }]; }"#,
        r#"fn f(#[cfg(test)] x: [u8; { #[contract("c")] fn g() {} 1 }]) {}"#,
        r#"extern "C" { #[cfg(test)] fn f(x: [u8; { #[contract("c")] fn g() {} 1 }]); }"#,
        r#"extern "C" { #[cfg(test)] static S: [u8; { #[contract("c")] fn g() {} 1 }]; }"#,
        r#"struct S<#[cfg(test)] T = [u8; { #[contract("c")] fn g() {} 1 }]>(T);"#,
        r#"fn f(s: S) { let S { #[cfg(test)] a: const { #[contract("c")] fn g() {} } } = s; }"#,
        r#"type F = fn(#[cfg(test)] x: [u8; { #[contract("c")] fn g() {} 1 }]);"#,
        r#"impl K { #[cfg(test)] include!("x.rs"); }"#,
        r#"trait T { #[cfg(test)] include!("x.rs"); }"#,
        r#"extern "C" { #[cfg(test)] include!("x.rs"); }"#,
        r#"#[cfg(test)] static S: () = { #[contract("c")] fn f() {} };"#,
        r#"#[cfg(test)] trait T { #[contract("c")] fn f(&self); }"#,
        r#"#[cfg(test)] struct S { a: [u8; { include!("x.rs"); 1 }] }"#,
        r#"#[cfg(test)] enum E { A = { include!("x.rs"); 1 } }"#,
        r#"#[cfg(test)] macro_rules! m { () => { include!("x.rs"); }; }"#,
        r#"impl K { #[cfg(test)] fn t() { #[contract("c")] fn f() {} } }"#,
        r#"trait T { #[cfg(test)] fn t() { #[contract("c")] fn f() {} } }"#,
        r#"fn f() { #[cfg(test)] { #[contract("c")] fn g() {} } }"#,
        r#"fn f() { #[cfg(test)] if true { #[contract("c")] fn g() {} } }"#,
        r#"fn f() { #[cfg(test)] loop { #[contract("c")] fn g() {} break; } }"#,
        r#"fn f() { #[cfg(test)] while false { #[contract("c")] fn g() {} } }"#,
        r#"fn f() { #[cfg(test)] for _ in 0..1 { #[contract("c")] fn g() {} } }"#,
        r#"fn f() { #[cfg(test)] match 0 { _ => { #[contract("c")] fn g() {} } } }"#,
        r#"fn f() { #[cfg(test)] unsafe { #[contract("c")] fn g() {} } }"#,
        r#"fn f() { let _ = #[cfg(test)] async { #[contract("c")] fn g() {} }; }"#,
        r#"fn f() { let _ = #[cfg(test)] const { #[contract("c")] fn g() {} }; }"#,
        r#"fn f() { let _ = #[cfg(test)] || { #[contract("c")] fn g() {} }; }"#,
        r#"fn main() { #[cfg(test)] let _ = { #[contract("c")] fn f() {} }; }"#,
        r#"fn main() { #[cfg(test)] g({ #[contract("c")] fn h() {} }); }"#,
        r#"fn f() { #[cfg(test)] x.m({ #[contract("c")] fn g() {} }); }"#,
        r#"fn f() { let _ = #[cfg(test)] ({ #[contract("c")] fn g() {} }); }"#,
        r#"fn f() { let _ = #[cfg(test)] ({ #[contract("c")] fn g() {} },); }"#,
        r#"fn f() { let _ = #[cfg(test)] [{ #[contract("c")] fn g() {} }]; }"#,
        r#"fn f(mut x: ()) { #[cfg(test)] x = { #[contract("c")] fn g() {} }; }"#,
        r#"fn f(mut x: ()) { let _ = #[cfg(test)] x = { #[contract("c")] fn g() {} }; }"#,
        r#"fn f() { #[cfg(test)] return { #[contract("c")] fn g() {} }; }"#,
        r#"fn f() { #[cfg(test)] 1 + { #[contract("c")] fn g() {} 1 }; }"#,
        r#"fn f() { let _ = #[cfg(test)] 1 + { #[contract("c")] fn g() {} 1 }; }"#,
        r#"fn f() { #[cfg(test)] !{ #[contract("c")] fn g() {} true }; }"#,
        r#"fn f() { #[cfg(test)] &{ #[contract("c")] fn g() {} }; }"#,
        r#"fn f() { let _ = #[cfg(test)] S { a: { #[contract("c")] fn g() {} } }; }"#,
        r#"fn f() { if #[cfg(test)] let Some(_) = Some({ #[contract("c")] fn g() {} }) {} }"#,
        r#"fn f() { let _ = #[cfg(test)] include!("x.rs"); }"#,
        r#"fn f() { let _ = #[cfg(test)] try { #[contract("c")] fn g() {} 1 }; }"#,
        r#"fn f() { loop { #[cfg(test)] break { #[contract("c")] fn g() {} }; } }"#,
        r#"fn f() { loop { #[cfg(test)] continue; } }"#,
        r#"fn f() { let _ = #[cfg(test)] 0..{ #[contract("c")] fn g() {} 1 }; }"#,
        r#"fn f() { let _ = #[cfg(test)] [{ #[contract("c")] fn g() {} }; 2]; }"#,
        r#"fn f() { let _ = #[cfg(test)] ({ #[contract("c")] fn g() {} 1 }) as u8; }"#,
        r#"fn f() { let _ = #[cfg(test)] 1 as [u8; { #[contract("c")] fn g() {} 1 }]; }"#,
        r#"fn f(a: &[u8]) { let _ = #[cfg(test)] a[{ #[contract("c")] fn g() {} 0 }]; }"#,
        r#"fn f() { let _ = #[cfg(test)] ({ #[contract("c")] fn g() {} s }).x; }"#,
        r#"fn f() -> Option<()> { let _ = #[cfg(test)] Some({ #[contract("c")] fn g() {} })?; Some(()) }"#,
        r#"async fn f() { let _ = #[cfg(test)] async { #[contract("c")] fn g() {} }.await; }"#,
        r#"fn f() { let _ = #[cfg(test)] &raw const *({ #[contract("c")] fn g() {} &0 }); }"#,
        r#"fn f(x: u8) { match x { #[cfg(test)] _ => { #[contract("c")] fn g() {} } _ => {} } }"#,
        r#"fn f() { let _ = S { #[cfg(test)] a: { #[contract("c")] fn g() {} } }; }"#,
        r#"enum E { #[cfg(test)] A = { #[contract("c")] fn g() {} 1 } }"#,
        r#"impl K { #[cfg(test)] const C: () = { #[contract("c")] fn g() {} }; }"#,
        r#"trait T { #[cfg(test)] const C: () = { #[contract("c")] fn g() {} }; }"#,
        r#"fn f() { #[cfg(test)] include!("x.rs"); }"#,
        r#"struct S { #[cfg(test)] a: [u8; { #[contract("c")] fn g() {} 1 }] }"#,
        r#"struct S<#[cfg(test)] const N: usize = { #[contract("c")] fn g() {} 1 }>; "#,
        r#"#[cfg(doctest)] mod d { #[contract("c")] fn f() {} }"#,
        r#"#[test] fn t() { #[contract("c")] fn inner() {} }"#,
        r#"#[r#test] fn t() { #[contract("c")] fn inner() {} }"#,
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
fn refuses_include_in_any_position_and_macro_body_with_exact_error() {
    for src in [
        r#"#[contract("c")] include!("gemm.inc");"#,
        r#"#[contract("c")] include!{"../other.rs"}"#,
        r#"#[contract("c")] include!["../other.rs"];"#,
        r#"#[contract("c")] fn f() { include!("inner.rs"); }"#,
        r#"#[contract("c")] fn f() { std::include!("inner.rs"); }"#,
        r#"#[contract("c")] fn f() { r#include!("inner.rs"); }"#,
        r#"#[contract("c")] fn f() { let _ = { include!("inner.rs"); }; }"#,
        r#"#[contract("c")] fn f() { let _ = a[{ include!("inner.rs"); 0 }]; }"#,
        r#"#[contract("c")] type T = include!("inner.rs");"#,
        r#"macro_rules! m { () => { include!("../other.rs"); }; }"#,
        r#"macro_rules! m { () => { r#include!("../other.rs"); }; }"#,
        r#"#[test_custom] fn f() { include!("../other.rs"); }"#,
        r#"#[custom_test] fn f() { include!("../other.rs"); }"#,
    ] {
        let err = analyze_rust_source(src).expect_err(&format!("expected err for src={src}"));
        assert_eq!(err, "include! forbidden in kernels", "src={src}");
    }
}

#[test]
fn refuses_production_path_and_cfg_attr_path_with_exact_error() {
    for src in [
        r#"#[contract("c")] #[path = "../other.rs"] mod o;"#,
        r#"#[contract("c")] #[r#path = "../other.rs"] mod o;"#,
        r#"#[contract("c")] #[cfg_attr(all(), r#path = "../other.rs")] mod o;"#,
        r#"#[contract("c")] #[r#cfg_attr(all(), r#path = "../other.rs")] mod o;"#,
        r#"#[contract("c")] #[cfg_attr(all(), path = "../other.rs")] mod o;"#,
        r#"#[contract("c")] #[cfg_attr(all(), cfg_attr(unix, path = "../other.rs"))] mod o;"#,
        r#"#[contract("c")] #[cfg_attr(all(), unsafe(no_mangle), path = "../other.rs")] mod o;"#,
        r#"#[contract("c")] #[cfg_attr(all(), ?)] mod o;"#,
        r#"#[path = "../x.rs"] type T = u8;"#,
        r#"#[path = "../x.rs"] use std::fmt;"#,
        r#"#[path = "../x.rs"] extern crate core;"#,
        r#"#[path = "../x.rs"] extern "C" {}"#,
        r#"#[path = "../x.rs"] union U { a: u8 }"#,
        r#"#[path = "../x.rs"] trait A = Send;"#,
        r#"#[contract("c")] #[cfg_attr(false, path = "../other.rs")] mod o;"#,
        r#"#[contract("c")] #[cfg_attr(feature = "]", path = "ok.rs")] mod o;"#,
        r#"#[contract("c")] #[path = "sub/a.rs"] mod o;"#,
        r#"#[path = "a.rs"] mod o; fn f() { include!("x.rs"); }"#,
    ] {
        let err = analyze_rust_source(src).expect_err(&format!("expected err for src={src}"));
        assert_eq!(
            err, "#[path] forbidden on production items in kernels",
            "src={src}"
        );
    }
    for src in [
        r#"#[cfg(!!)] mod p { #[contract("c")] pub fn f() {} }"#,
        r#"#[cfg(!!)] use std::fmt;"#,
        r#"#[cfg(!!)] foo!{}"#,
        r#"#[cfg(!!)] extern crate core;"#,
        r#"#[cfg(!!)] extern "C" {}"#,
        r#"#[cfg(!!)] union U { a: u8 }"#,
        r#"#[cfg(!!)] trait A = Send;"#,
        r#"extern "C" { #[cfg(!!)] fn f(); }"#,
        r#"extern "C" { #[cfg(!!)] static S: u8; }"#,
        r#"impl K { fn f(#[cfg(!!)] &self) {} }"#,
        r#"extern "C" { fn f(#[cfg(!!)] ...); }"#,
        r#"impl K { #[cfg(!!)] foo!(); }"#,
        r#"trait T { #[cfg(!!)] foo!(); }"#,
        r#"extern "C" { #[cfg(!!)] foo!(); }"#,
        r#"extern "C" { #[cfg(!!)] type T; }"#,
        r#"type F = fn(#[cfg(!!)] ...);"#,
        r#"fn f(s: S) { let S { #[cfg(!!)] a } = s; }"#,
        r#"fn f() { #[cfg(!!)] _; }"#,
        r#"fn f() { loop { #[cfg(!!)] continue; } }"#,
        r#"fn f() { #[cfg(!!)] yield 1; }"#,
        r#"fn f() { #[cfg(!!)] foo!(); }"#,
        r#"struct S<#[cfg(!!)] T>(T);"#,
        r#"struct S<#[cfg(!!)] 'a>(&'a u8);"#,
    ] {
        assert_eq!(
            analyze_rust_source(src),
            Err("unparseable #[cfg] in kernels".into()),
            "src={src}"
        );
    }
    assert!(analyze_rust_source(
        r#"fn f() { let _ = #[cfg(test)] ..{ #[contract("c")] fn g() {} 1 }; }"#
    )
    .unwrap_err()
    .starts_with("parse error:"));
    assert!(analyze_rust_source("fn broken(")
        .unwrap_err()
        .starts_with("parse error:"));
}
