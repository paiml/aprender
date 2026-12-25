use super::*;
use proc_macro2::TokenStream;

fn tokens(source: &str) -> Vec<TokenTree> {
    let stream: TokenStream = source.parse().expect("the fixture is Rust tokens");
    stream.into_iter().collect()
}

#[test]
fn a_declaration_is_called_by_the_word_after_its_keyword() {
    for (source, want) in [
        ("pub const fn f() {}", "f"),
        ("static mut X: u8 = 0;", "X"),
        ("pub(crate) struct S;", "S"),
        ("#[repr(u8)] enum E { A }", "E"),
        ("pub unsafe trait T {}", "T"),
        ("const _: () = ();", "_"),
        ("extern crate alloc;", "alloc"),
        ("macro_rules! m { () => {} }", "m!"),
        ("a::b!(x);", "a::b!"),
        ("fn f() -> ! {}", "f"),
    ] {
        assert_eq!(name(&tokens(source)), want, "{source}");
    }
}

#[test]
fn an_impl_is_called_by_its_type_and_its_trait() {
    for (source, want) in [
        ("impl Foo {}", "Foo"),
        ("impl<T: Copy> Foo<T> where T: X {}", "Foo<T>"),
        (
            "impl std::fmt::Display for W {}",
            "<std::fmt::Display for W>",
        ),
        ("impl<'a> From<&'a str> for X {}", "<From<&'a str> for X>"),
        ("unsafe impl Send for X {}", "<Send for X>"),
        ("#[cfg(unix)] impl<F: Fn() -> u8> G<F> {}", "G<F>"),
    ] {
        assert_eq!(impl_name(&tokens(source)), want, "{source}");
    }
}

#[test]
fn only_test_code_is_left_out() {
    for source in [
        "#[test] fn a() {}",
        "#[tokio::test(flavor = \"multi_thread\")] async fn a() {}",
        "#[cfg(test)] mod m {}",
        "#[allow(dead_code)] #[cfg(all(test, unix))] fn a() {}",
    ] {
        assert!(test_only(&tokens(source)), "{source}");
    }
    for source in [
        "fn a() {}",
        "#[cfg(not(test))] fn a() {}",
        "#[cfg(any(test, feature = \"x\"))] fn a() {}",
        "#[cfg_attr(test, derive(Debug))] struct S;",
        "#[path = \"a_tests.rs\"] mod a;",
        "fn a() { #[cfg(test)] let x = 1; }",
    ] {
        assert!(!test_only(&tokens(source)), "{source}");
    }
}

#[test]
fn an_include_of_a_file_by_name_is_seen() {
    assert_eq!(
        included(&tokens("include!(\"a.rs\");")).as_deref(),
        Some("a.rs")
    );
    assert_eq!(
        included(&tokens("#[cfg(unix)] include!(\"b.rs\");")).as_deref(),
        Some("b.rs")
    );
    assert_eq!(
        included(&tokens("include!(concat!(env!(\"OUT_DIR\"), \"/g.rs\"));")),
        None
    );
    assert_eq!(included(&tokens("include_str!(\"a.txt\");")), None);
}

#[test]
fn an_import_is_one_entry_for_each_thing_it_brings_in() {
    let source = "pub use ::a::{b, c::{self, D as E}, f::*};";
    let item: syn::ItemUse = syn::parse_str(source).expect("use");
    assert_eq!(
        use_leaves(&item, &tokens(source)),
        [
            "pub ::a::b",
            "pub ::a::c::self",
            "pub ::a::c::D as E",
            "pub ::a::f::*"
        ]
    );
}
