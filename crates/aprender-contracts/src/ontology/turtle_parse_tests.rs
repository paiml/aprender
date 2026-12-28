use super::*;
use crate::ontology::shapes::RDF_NS;

const PRE: &str =
    "@prefix : <http://example.org/> .\n@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .\n";

/// The graph's triples, shortened: `:x` for the example namespace, `xsd:x`, `rdf:x`.
fn short(graph: &Graph) -> Vec<String> {
    graph
        .to_ntriples()
        .lines()
        .map(|line| {
            let mut line = line.strip_suffix(" .").expect("a triple").to_string();
            for (long, prefix) in [
                ("http://example.org/", ":"),
                ("http://www.w3.org/2001/XMLSchema#", "xsd:"),
                (RDF_NS, "rdf:"),
            ] {
                line = line.replace(&format!("<{long}"), &format!("<{prefix}"));
            }
            line.replace(['<', '>'], "")
        })
        .collect()
}

fn read_file(
    text: &str,
    file: &str,
    source: Source<'_>,
    texts: Texts,
    blanks: &mut BlankAllocator,
) -> Result<Graph, ParseError> {
    super::read(text, file, source, texts, blanks)
}

fn read(text: &str) -> Graph {
    parse(text, "t.ttl", None, &mut BlankAllocator::new())
        .unwrap_or_else(|e| panic!("{text:?}: {e}"))
}

fn triples(body: &str) -> Vec<String> {
    short(&read(&format!("{PRE}{body}")))
}

fn check(body: &str, want: &[&str]) {
    assert_eq!(triples(body), want, "{body:?}");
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
fn directives_in_both_spellings() {
    for text in [
        "@prefix e: <http://example.org/> . e:s e:p e:o .",
        "PREFIX e: <http://example.org/> e:s e:p e:o .",
        "prefix e: <http://example.org/> e:s e:p e:o .",
        "@base <http://example.org/> . <s> <p> <o> .",
        "BASE <http://example.org/x> <s> <p> <o> .",
        "@base <http://example.org/a/> . @base <b/> . <../../s> <../../p> <../../o> .",
        "@base <http://example.org/> . @prefix e: <x/> . <../s> <../p> <../o> .",
    ] {
        assert_eq!(short(&read(text)), [":s :p :o"], "{text}");
    }
    check(
        "@prefix a.b: <u:ab#> . @prefix : <u:two#> . a.b:x :y a.b: .",
        &["u:ab#x u:two#y u:ab#"],
    );
}

#[test]
fn a_redeclared_prefix_takes_effect_from_there_on() {
    check(
        ":s :p :o . @prefix : <u:n#> . :s :p :o .",
        &[":s :p :o", "u:n#s u:n#p u:n#o"],
    );
}

#[test]
fn relative_iris_use_the_base_of_the_call() {
    let mut alloc = BlankAllocator::new();
    let graph = parse("<> <#p> <o> .", "t", Some("file:///d/f.ttl"), &mut alloc).expect("parsed");
    assert_eq!(
        short(&graph),
        ["file:///d/f.ttl file:///d/f.ttl#p file:///d/o"]
    );
}

#[test]
fn bad_directives() {
    refused(&[
        ("@prefix e: <u:x>", 17, "expected `.`, found the end"),
        ("@prefix e <u:x> .", 9, "unexpected bare word"),
        ("@prefix e:a <u:x> .", 9, "a prefix name ending in `:`"),
        ("@prefix <u:x> .", 9, "a prefix name"),
        ("@prefix e: e:x .", 12, "the namespace `<IRI>`"),
        ("PREFIX e: <u:x> .", 17, "a subject"),
        ("@base e: .", 7, "the base `<IRI>`"),
        ("BASE <u:x> .", 12, "a subject"),
        ("@prefix e: <rel> .", 12, "no base"),
        ("<rel> :p :o .", 1, "relative IRI <rel> and no base"),
        (":s :p <#x> .", 7, "no base"),
        (":s :p \"x\"^^<dt> .", 12, "no base"),
        ("zz:s :p :o .", 1, "undefined prefix `zz:`"),
        (":s zz:p :o .", 4, "undefined prefix"),
        (":s :p zz:o .", 7, "undefined prefix"),
        (":s :p \"v\"^^zz:t .", 12, "undefined prefix"),
    ]);
}
