use super::*;

fn parsed(source: &str) -> Source {
    read(source, "c", Level::Module).expect("the fixture is Rust")
}

const FILE: &str = r#"
#![allow(dead_code)]
use std::{fs, path::{self, Path as P}};
pub const N: usize = 3;
pub struct Foo;
impl Foo { pub fn bar(&self) -> u8 { 1 } }
impl<T: Copy> std::fmt::Display for Wrap<T> { fn fmt(&self) -> R { ok() } }
trait Tr { const K: u8; fn x(&self) {} }
macro_rules! m { () => {} }
thread_local! { static S: u8 = 0; }
pub mod inner { pub fn deep() {} mod far; }
#[path = "other.rs"] mod moved;
include!("part.rs");
#[cfg(test)] #[path = "f_tests.rs"] mod tests;
#[cfg(test)] mod inline_tests { fn helper() {} }
#[test] fn t() {}
#[tokio::test] async fn u() {}
#[cfg(all(test, unix))] fn only_in_tests() {}
#[cfg(not(test))] fn shipped() {}
#[cfg(any(test, feature = "x"))] fn helper() {}
"#;

#[test]
fn every_shipped_item_has_its_key_and_no_test_item_has_one() {
    let got: Vec<String> = parsed(FILE).items.into_keys().collect();
    let mut want = [
        "#!",
        "use",
        "N",
        "Foo",
        "impl Foo",
        "Foo::bar",
        "impl <std::fmt::Display for Wrap<T>>",
        "<std::fmt::Display for Wrap<T>>::fmt",
        "Tr",
        "Tr::K",
        "Tr::x",
        "m!",
        "thread_local!",
        "mod inner",
        "inner::deep",
        "inner::mod far",
        "mod moved",
        "shipped",
        "helper",
    ]
    .map(|k| format!("c::{k}"));
    want.sort();
    assert_eq!(got, want);
}

#[test]
fn the_further_files_of_a_file_are_named_with_their_place() {
    let links = parsed(FILE).links;
    let at = |scope: &str, inline: &[&str], target: Target, test: bool| Link {
        scope: scope.to_string(),
        inline: inline.iter().map(ToString::to_string).collect(),
        level: Level::Module,
        target,
        test,
    };
    let file = |name: &str, path: Option<&str>| Target::Module {
        name: name.to_string(),
        path: path.map(str::to_string),
    };
    assert_eq!(
        links,
        [
            at("c::inner", &["inner"], file("far", None), false),
            at("c", &[], file("moved", Some("other.rs")), false),
            at(
                "c",
                &[],
                Target::Include {
                    path: "part.rs".to_string()
                },
                false
            ),
            at("c", &[], file("tests", Some("f_tests.rs")), true),
        ]
    );
}

#[test]
fn an_include_in_an_impl_adds_to_that_impl() {
    let got = parsed("impl Foo { include!(\"methods.rs\"); }");
    assert_eq!(got.links[0].scope, "c::Foo");
    assert_eq!(got.links[0].level, Level::Impl);
    let part = read("pub fn bar(&self) {}", "c::Foo", Level::Impl).expect("impl items");
    assert_eq!(part.items.into_keys().collect::<Vec<_>>(), ["c::Foo::bar"]);
    let of_trait = read("fn x(&self);", "c::Tr", Level::Trait).expect("trait items");
    assert!(of_trait.items.contains_key("c::Tr::x"));
}

#[test]
fn order_and_comments_change_no_item() {
    let a = "use a::{b, c}; fn f() {} fn g() { 1 }";
    let b = "/// doc\nfn g() {\n    // why\n    1\n}\nuse a::c;\nuse a::b;\nfn f() {}";
    assert_eq!(parsed(a).items, parsed(b).items);
}

#[test]
fn a_change_shows_under_the_key_of_its_item_alone() {
    let before = parsed("impl Foo { fn a() {} fn b() { one() } } #[cfg(unix)] fn f() {} #[cfg(not(unix))] fn f() {}");
    let after = parsed("impl Foo { fn a() {} fn b() { two() } } #[cfg(unix)] fn f() {} #[cfg(not(unix))] fn f() {}");
    let changed: Vec<&String> = before
        .items
        .iter()
        .filter(|(k, v)| after.items.get(*k) != Some(*v))
        .map(|(k, _)| k)
        .collect();
    assert_eq!(changed, ["c::Foo::b"]);
    assert_eq!(before.items["c::f"].len(), 2, "both cfg variants are kept");
    assert_ne!(parsed("use a::b;").items, parsed("pub use a::b;").items);
    assert!(read("fn f( {", "c", Level::Module).is_err());
}

/// clap takes its help text from the doc comment; the default is code.
#[test]
fn a_changed_doc_comment_of_a_field_is_no_change_and_a_changed_default_is() {
    let cli = |help: &str, default: &str| {
        let source = format!(
            "#[derive(clap::Parser)]\nstruct Cli {{\n    /// {help}\n    #[arg(long, default_value = \"{default}\")]\n    \
             threads: u32,\n}}\n"
        );
        parsed(&source).items
    };
    assert_eq!(
        cli("Threads.", "4"),
        cli("Number of worker threads.\n    /// Zero picks.", "4")
    );
    assert_ne!(cli("Threads.", "4"), cli("Threads.", "8"));
}

/// clap's help can be written in an attribute as well. The same words anywhere else are code.
#[test]
fn a_help_string_of_clap_is_no_change_and_what_stands_beside_it_is() {
    let cli = |about: &str, help: &str, default: &str| {
        let source = format!(
            "#[command(about = \"{about}\")]\nstruct Cli {{\n    #[arg(long, default_value = \"{default}\", help = \
             \"{help}\")]\n    n: u32,\n}}\n"
        );
        parsed(&source).items
    };
    assert_eq!(
        cli("A tool.", "Threads.", "4"),
        cli("The tool.", "Number of threads.", "4")
    );
    assert_ne!(
        cli("A tool.", "Threads.", "4"),
        cli("A tool.", "Threads.", "8")
    );
    for (from, to) in [
        (
            "fn f() { g!(help = \"a\"); }",
            "fn f() { g!(help = \"b\"); }",
        ),
        (
            "#[serde(help = \"a\")] struct S;",
            "#[serde(help = \"b\")] struct S;",
        ),
        ("#[arg(help = A)] struct S;", "#[arg(help = B)] struct S;"),
        (
            "#[arg(long_help = \"a\")] struct S;",
            "#[arg(long_help = \"b\")] struct S;",
        ),
    ] {
        assert_ne!(parsed(from).items, parsed(to).items, "{from}");
    }
}
