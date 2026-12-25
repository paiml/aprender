use super::*;

fn form(source: &str) -> String {
    canonical(source.parse().expect("the fixture is Rust tokens"))
}

/// What `rustfmt`, a comment or a doc comment may change.
const SAME: &[(&str, &str)] = &[
    (
        "fn f(a: u8, b: u8) -> u8 { a }",
        "fn f(\n    a: u8,\n    b: u8,\n) -> u8 {\n    a\n}",
    ),
    ("fn f() {}", "/// doc\n// comment\n/* block */\nfn f() {}"),
    ("mod m { }", "mod m { //! doc\n }"),
    ("let v: Vec<(A, B)> = w;", "let v: Vec<(A, B),> = w;"),
    (
        "let v = [1, 2]; let s = S { a, b };",
        "let v = [1, 2,]; let s = S { a, b, };",
    ),
    (
        "f::<T>(x); g!(x, y); h.i(x)(y);",
        "f::<T>(x,); g!(x, y,); h.i(x,)(y,);",
    ),
    ("let t = (a, b);", "let t = (a, b,);"),
    (
        "fn f<T>() where T: X, U: Y {}",
        "fn f<T>() where T: X, U: Y, {}",
    ),
    ("fn f<T>() where T: X;", "fn f<T>() where T: X,;"),
    (
        "match x { A => g(), B => h() }",
        "match x { A => { g() } B => { h() }, }",
    ),
];

/// What changes the program, or may.
const DIFFERENT: &[(&str, &str)] = &[
    ("let t = (a,);", "let t = (a);"),
    ("return (a,);", "return (a);"),
    ("fn f() -> (u8,) {}", "fn f() -> (u8) {}"),
    ("match x { A => (b,) }", "match x { A => (b) }"),
    ("a && b", "a & &b"),
    ("f(x, { y })", "f(x { y })"),
    ("match x { A => { g(); } }", "match x { A => g(), }"),
    ("match x { A => {} }", "match x { A => (), }"),
    ("fn f() {}", "#[inline] fn f() {}"),
    ("fn f() {}", "fn g() {}"),
    ("e(\"no file\")", "e(\"no such file\")"),
    ("vec![a, b]", "vec![a; b]"),
    ("#[serde(default)] a: u8", "a: u8"),
    ("x + 1", "x + 1_u8"),
];

#[test]
fn a_reformat_or_a_comment_is_the_same_form() {
    for (a, b) in SAME {
        assert_eq!(form(a), form(b), "{a:?} and {b:?}");
    }
}

#[test]
fn a_change_of_the_program_is_another_form() {
    for (a, b) in DIFFERENT {
        assert_ne!(form(a), form(b), "{a:?} and {b:?}");
    }
}
