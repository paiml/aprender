use super::*;

const PRE: &str =
    "@prefix : <http://example.org/> .\n@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .\n";

fn read(text: &str) -> Graph {
    parse(text, "t.ttl", None, &mut BlankAllocator::new())
        .unwrap_or_else(|e| panic!("{text:?}: {e}"))
}

/// The error for `text`, as `line:col message`.
fn error(text: &str) -> String {
    let e = parse(text, "t.ttl", None, &mut BlankAllocator::new()).expect_err(text);
    assert_eq!(e.file, "t.ttl");
    assert_eq!(
        e.to_string(),
        format!("t.ttl:{}:{}: {}", e.line, e.col, e.message)
    );
    format!("{}:{} {}", e.line, e.col, e.message)
}

/// Each `body` is the third line of a document; `want` is its column and a part of the message.
fn refused(cases: &[(&str, usize, &str)]) {
    for &(body, col, want) in cases {
        let got = error(&format!("{PRE}{body}"));
        assert!(got.starts_with(&format!("3:{col} ")), "{body:?}: {got}");
        assert!(got.contains(want), "{body:?}: wanted `{want}` in `{got}`");
    }
}

#[test]
fn directives_alone_are_an_empty_graph() {
    let text = "@prefix e: <u:x> . BASE <u:y> PREFIX : <z> @base <u:w> .";
    assert!(read(text).is_empty());
}

#[test]
fn bad_directives() {
    refused(&[
        ("@prefix e: <u:x>", 17, "expected `.`, found the end"),
        ("@prefix e <u:x> .", 9, "unexpected bare word"),
        ("@prefix e:a <u:x> .", 9, "a prefix name ending in `:`"),
        ("@prefix <u:x> .", 9, "a prefix name"),
        ("@prefix e: e:x .", 12, "the namespace `<IRI>`"),
        ("@base e: .", 7, "the base `<IRI>`"),
        ("@prefix e: <rel> .", 12, "no base"),
    ]);
}
