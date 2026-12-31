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

#[test]
fn predicate_and_object_lists() {
    let two = [":s :p :o", ":s :q :r"];
    for body in [
        ":s :p :o ; :q :r .",
        ":s :p :o ; :q :r ; .",
        ":s :p :o ;;; :q :r ;; .",
        ":s :q :r . :s :p :o .",
    ] {
        check(body, &two);
    }
    check(":s :p :a , :b , :a .", &[":s :p :a", ":s :p :b"]);
    check(":s a :C .", &[":s rdf:type :C"]);
    check(":s :p :o . :s :p :o , :o .", &[":s :p :o"]);
}

#[test]
fn literals_keep_their_spelling_and_type() {
    check(
        ":s :p +5 , 007 , 1.0 , .5 , 1e0 , -1.5E+10 , true , false , 'x' , \"x\"^^xsd:string , \"5\"^^:dt .",
        &[
            ":s :p \"+5\"^^xsd:integer",
            ":s :p \"-1.5E+10\"^^xsd:double",
            ":s :p \".5\"^^xsd:decimal",
            ":s :p \"007\"^^xsd:integer",
            ":s :p \"1.0\"^^xsd:decimal",
            ":s :p \"1e0\"^^xsd:double",
            ":s :p \"5\"^^:dt",
            ":s :p \"false\"^^xsd:boolean",
            ":s :p \"true\"^^xsd:boolean",
            ":s :p \"x\"^^xsd:string",
        ],
    );
}

#[test]
fn the_four_string_forms_and_their_escapes() {
    let graph = read(
        "<u:s> <u:p> \"\"\"a\n\"b\" \"\"c\"\"\" , '''d'e''' , \"\\t\\u00e9\\U0001F600\\\\\" .",
    );
    let values: Vec<&str> = graph
        .iter()
        .filter_map(|t| t.object.as_literal().map(|(v, _)| v))
        .collect();
    assert_eq!(values, ["\té😀\\", "a\n\"b\" \"\"c", "d'e"]);
}

#[test]
fn blank_node_labels_are_local_to_one_document() {
    let mut alloc = BlankAllocator::new();
    let text = "_:x <u:p> _:y . _:y <u:p> _:x .";
    let one = parse(text, "one", None, &mut alloc).expect("one");
    let two = parse(text, "two", None, &mut alloc).expect("two");
    assert_eq!(short(&one), ["_:b0 u:p _:b1", "_:b1 u:p _:b0"]);
    assert_eq!(short(&two), ["_:b2 u:p _:b3", "_:b3 u:p _:b2"]);
}

#[test]
fn comments_line_ends_and_a_byte_order_mark() {
    check(":s # c <x> \"\n :p # .\r\n :o # c\r . # end", &[":s :p :o"]);
    assert_eq!(read("\u{feff}<u:s> <u:p> <u:o> .").len(), 1);
    assert!(read("").is_empty());
    assert!(read("# nothing\n").is_empty());
    assert_eq!(error("\u{feff}x"), "1:1 unexpected bare word `x`");
}

#[test]
fn what_is_not_a_triple_is_refused_at_its_place() {
    refused(&[
        (":s :p :o", 9, "expected `.`, found the end"),
        (":s :p", 6, "expected an object, found the end"),
        (":s", 3, "expected a predicate, found the end"),
        (":s .", 4, "a predicate"),
        (":s :p .", 7, "an object"),
        (":s :p :o :x .", 10, "expected `.`"),
        (":s :p :o . .", 12, "a subject"),
        (":s :p , :o .", 7, "an object"),
        (":s :p :o , .", 12, "an object"),
        (":s ; :p :o .", 4, "a predicate"),
        ("a :p :o .", 1, "a subject"),
        (":s :p a .", 7, "an object"),
        (":s true :o .", 4, "a predicate"),
        (":s \"p\" :o .", 4, "a predicate"),
        (":s _:p :o .", 4, "a predicate"),
        ("\"s\" :p :o .", 1, "a subject"),
        ("1 :p :o .", 1, "a subject"),
        ("true :p :o .", 1, "a subject"),
        (":s :p \"x\"^^ .", 13, "a datatype IRI"),
        (":s :p \"x\"^^\"y\" .", 12, "a datatype IRI"),
        (":s :p \"x\"^^_:d .", 12, "a datatype IRI"),
        (
            ":s :p \"x\"^^<http://www.w3.org/1999/02/22-rdf-syntax-ns#langString> .",
            12,
            "without a language tag",
        ),
        (":s :p \"x\"@123 .", 10, "invalid language tag"),
        (":s :p \"x\"@en- .", 10, "invalid language tag"),
        (":s :p \"x\"@en_US .", 10, "invalid language tag"),
        (":s :p 5^^xsd:int .", 8, "expected `.`"),
        (":s :p \"open .", 7, "unterminated"),
        ("{ :s :p :o . }", 1, "unexpected character"),
    ]);
}

#[test]
fn language_tagged_literals_round_trip() {
    let graph = read(&format!(
        "{PRE}:s :p \"hello\"@en , \"hello\"@en-US , \"chat\"@fr ."
    ));
    assert_eq!(
        short(&graph),
        [
            ":s :p \"chat\"@fr",
            ":s :p \"hello\"@en",
            ":s :p \"hello\"@en-US",
        ]
    );
    let reparsed = crate::ontology::ntriples::parse(&graph.to_ntriples()).expect("ntriples");
    assert_eq!(reparsed.to_ntriples(), graph.to_ntriples());

    let langs: Vec<Option<&str>> = graph.iter().map(|t| t.object.lang()).collect();
    assert_eq!(langs, [Some("fr"), Some("en"), Some("en-US")]);
}

#[test]
fn the_end_of_the_document_is_placed_as_the_lexer_counts() {
    assert_eq!(
        error("<u:s> <u:p> <u:o>\r\n# c\r"),
        "3:1 expected `.`, found the end of the document"
    );
}

#[test]
fn blank_node_property_lists_nest() {
    check("[] :p [] .", &["_:b0 :p _:b1"]);
    check("[ :p :o ] .", &["_:b0 :p :o"]);
    check("[ :p :o ; ] :q :r .", &["_:b0 :p :o", "_:b0 :q :r"]);
    check(
        ":s :p [ :q [ :r 1 ] , [] ; a :C ] .",
        &[
            "_:b0 :q _:b1",
            "_:b0 :q _:b2",
            "_:b0 rdf:type :C",
            "_:b1 :r \"1\"^^xsd:integer",
            ":s :p _:b0",
        ],
    );
}

#[test]
fn collections_are_first_and_rest_chains() {
    check("() :p () .", &["rdf:nil :p rdf:nil"]);
    check(
        ":s :p ( :a [ :q :r ] () ) .",
        &[
            "_:b0 rdf:first :a",
            "_:b0 rdf:rest _:b2",
            "_:b1 :q :r",
            "_:b2 rdf:first _:b1",
            "_:b2 rdf:rest _:b3",
            "_:b3 rdf:first rdf:nil",
            "_:b3 rdf:rest rdf:nil",
            ":s :p _:b0",
        ],
    );
    check(
        "( 1 ) :p :o .",
        &[
            "_:b0 :p :o",
            "_:b0 rdf:first \"1\"^^xsd:integer",
            "_:b0 rdf:rest rdf:nil",
        ],
    );
}

#[test]
fn bad_brackets_and_collections() {
    refused(&[
        ("[] .", 4, "a predicate"),
        ("() .", 4, "a predicate"),
        ("( 1 ) .", 7, "a predicate"),
        (":s :p [ :q ] .", 12, "an object"),
        (":s :p [ :q :r .", 15, "expected `]`"),
        (":s :p [ ; :q :r ] .", 9, "a predicate"),
        (":s :p [ [ :q :r ] ] .", 9, "a predicate"),
        (":s :p :o ] .", 10, "expected `.`"),
        (":s :p ( :a .", 12, "an object"),
        (":s :p ( :a", 11, "expected `)`, found the end"),
        (":s :p ( :a , :b ) .", 12, "an object"),
        (":s :p ( a ) .", 9, "an object"),
        (":s () :o .", 4, "a predicate"),
    ]);
}

#[test]
fn nesting_has_a_limit_and_a_long_list_does_not() {
    for (open, inner, close) in [("[ <u:p> ", "<u:o>", " ]"), ("( ", "", " )")] {
        let at = |depth: usize| {
            let text = format!(
                "<u:s> <u:p> {}{inner}{} .",
                open.repeat(depth),
                close.repeat(depth)
            );
            parse(&text, "t", None, &mut BlankAllocator::new())
        };
        assert!(at(MAX_DEPTH).is_ok(), "{open}");
        let e = at(MAX_DEPTH + 1).expect_err(open);
        assert!(e.message.contains("nested deeper than 128"), "{e}");
        assert!(at(100_000).is_err(), "no stack overflow");
    }
    let long = format!("<u:s> <u:p> ( {}) .", "1 ".repeat(20_000));
    assert_eq!(read(&long).len(), 40_001);
    let many = format!("<u:s> <u:p> {}<u:o> .", "[] , ".repeat(1_000));
    assert_eq!(read(&many).len(), 1_001, "depth is not a count");
}

#[test]
fn strict_refuses_bad_iris_and_bad_lexical_forms_where_they_stand() {
    let strict = |text: &str| {
        let text = format!("{PRE}{text}");
        assert!(
            parse(&text, "t", None, &mut BlankAllocator::new()).is_ok(),
            "{text}"
        );
        let mut blanks = BlankAllocator::new();
        read_file(&text, "t", Source::Turtle(None), Texts::Valid, &mut blanks)
    };
    for (body, col, want) in [
        ("<urn:x> :p :o .", 1, "bad IRI <urn:x>"),
        (":s :p <http:o> .", 7, "no host"),
        ("@prefix u: <urn:u:> .", 12, "bad IRI <urn:u:>"),
        ("@base <urn:y> .", 7, "bad IRI"),
        (
            "@prefix h: <http://h/> . :s :p h:a\\#b\\#c .",
            32,
            "two `#`",
        ),
        (":s :p \"x\"^^xsd:integer .", 12, "lexical form 'x'"),
        (":s :p \"x\"^^xsd:gYear .", 12, "not supported"),
    ] {
        let e = strict(body).expect_err(body);
        assert_eq!((e.line, e.col), (3, col), "{body}: {e}");
        assert!(e.message.contains(want), "{body}: {e}");
    }
    assert!(strict(":s :p 1 , \"2026-01-01T00:00:00Z\"^^xsd:dateTime .").is_ok());
}

/// Apache Jena resolves these too: `p:c\/..\/d` and `<http://a/b/d>` are one node.
#[test]
fn a_prefixed_name_loses_its_dot_segments() {
    for (namespace, name, want) in [
        ("http://a/b/", r"c\/..\/d", "http://a/b/d"),
        ("http://a/b/", r"\.\.", "http://a/"),
        ("http://a/b/", r"c\/.\/d", "http://a/b/c/d"),
        ("http://a/b/", "c..d", "http://a/b/c..d"),
        ("http://a/b/", r"\.c", "http://a/b/.c"),
    ] {
        let text = format!("@prefix p: <{namespace}> . <x:s> <x:p> p:{name} .");
        let graph = parse(
            &text,
            "t.ttl",
            Some("file:///t.ttl"),
            &mut BlankAllocator::new(),
        );
        let graph = graph.unwrap_or_else(|e| panic!("{text}: {e}"));
        assert!(
            graph.to_ntriples().contains(&format!("> <{want}> .")),
            "{text}"
        );
    }
    let text = r"@prefix p: <urn:ab:x/> . <x:s> <x:p> p:c\/..\/d .";
    assert!(error(text).contains("dot segment"));
}

#[test]
fn a_replacement_character_in_a_name_is_refused() {
    refused(&[
        ("_:a\u{fffd} :p :o .", 1, "U+FFFD"),
        (":s :p :o\u{fffd} .", 7, "U+FFFD"),
        ("@prefix a\u{fffd}: <x:> .", 9, "U+FFFD"),
        (":s :p \"\u{fffe}\" .", 7, "non-character"),
        (":s :p \"\\uFFFF\" .", 7, "non-character"),
        (":s a.5 .", 5, "joined"),
        (":s :p (true.5e1) .", 12, "joined"),
    ]);
}

/// What a dot segment removes is part of the document all the same.
#[test]
fn an_iri_is_checked_as_it_is_written() {
    let read = |text: &str| {
        let (base, blanks) = (Some("file:///d/t.ttl"), &mut BlankAllocator::new());
        super::read(text, "t.ttl", Source::Turtle(base), Texts::Valid, blanks)
            .map_err(|e| e.to_string())
    };
    for bad in ["\u{e000}", "%4g", "a[1]"] {
        for text in [
            format!("<x:s> <x:p> <x://h/{bad}/../a> ."),
            format!("<x:s> <x:p> <{bad}/../a> ."),
            format!("<x:s> <x:p> </{bad}/../a> ."),
            format!("@prefix p: <x://h/{bad}/..> ."),
            format!("@base <x://h/{bad}/../> ."),
        ] {
            assert!(read(&text).is_err_and(|e| e.contains("bad IRI")), "{text}");
        }
    }
    for good in [
        "<x://h/é/../a>",
        "<%41/../a>",
        "<../a:b?c:[#d>",
        "<#d:e>",
        "<>",
    ] {
        let text = format!("<x:s> <x:p> {good} .");
        assert_eq!(read(&text).is_ok(), !good.contains('['), "{text}");
    }
}
