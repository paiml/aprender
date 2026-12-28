//! Shapes graphs written as triples: one per line, `ex:`, `sh:`, `rdf:`, `rdfs:`, `owl:` and `xsd:` prefixes,
//! `_:name` blank nodes, `"text"` and `"text"^^xsd:t` literals, bare integers and `true`/`false`, and `( a b )`
//! lists and `[ p o , p o ]` blank nodes as objects.

use super::*;
use crate::ontology::rdf::BlankAllocator;
use crate::ontology::rdf::{Term, RDF_TYPE};
use crate::ontology::rdf::{XSD_BOOLEAN, XSD_INTEGER, XSD_STRING};
use crate::ontology::shacl_terms::SH_NS;
use crate::ontology::shapes::{validate, Report};
use crate::ontology::shapes::{Severity, RDF_NS, XSD_NS};

const PREFIXES: [(&str, &str); 6] = [
    ("ex:", "http://example.org/"),
    ("sh:", SH_NS),
    ("rdf:", RDF_NS),
    ("rdfs:", "http://www.w3.org/2000/01/rdf-schema#"),
    ("owl:", "http://www.w3.org/2002/07/owl#"),
    ("xsd:", XSD_NS),
];

fn iri(word: &str) -> String {
    if word == "a" {
        return RDF_TYPE.to_string();
    }
    for (prefix, ns) in PREFIXES {
        if let Some(local) = word.strip_prefix(prefix) {
            return format!("{ns}{local}");
        }
    }
    word.trim_start_matches('<')
        .trim_end_matches('>')
        .to_string()
}

struct Writer<'a> {
    graph: Graph,
    blanks: BlankAllocator,
    named: std::collections::BTreeMap<String, Term>,
    words: std::iter::Peekable<std::str::SplitWhitespace<'a>>,
}

impl Writer<'_> {
    /// `[ p o , p o ]`, the opening bracket already read.
    fn property_list(&mut self) -> Term {
        let node = self.blanks.fresh();
        while let Some(p) = self.words.next().filter(|w| *w != "]") {
            if p != "," {
                let word = self.words.next().expect("object");
                let object = self.term(word);
                self.graph.insert_term(node.clone(), iri(p), object);
            }
        }
        node
    }

    /// `( a b )`, the opening parenthesis already read.
    fn list(&mut self) -> Term {
        let mut members = Vec::new();
        while let Some(w) = self.words.next().filter(|w| *w != ")") {
            members.push(self.term(w));
        }
        let mut head = Term::iri(iri("rdf:nil"));
        for member in members.into_iter().rev() {
            let cell = self.blanks.fresh();
            self.graph
                .insert_term(cell.clone(), iri("rdf:first"), member);
            self.graph.insert_term(cell.clone(), iri("rdf:rest"), head);
            head = cell;
        }
        head
    }

    fn term(&mut self, word: &str) -> Term {
        let typed = |v: &str, t: &str| Term::Literal {
            value: v.to_string(),
            datatype: t.to_string(),
        };
        if word == "[" {
            self.property_list()
        } else if word == "(" {
            self.list()
        } else if let Some(label) = word.strip_prefix("_:") {
            let fresh = self.blanks.fresh();
            self.named.entry(label.to_string()).or_insert(fresh).clone()
        } else if let Some(text) = word.strip_prefix('"') {
            let (value, datatype) = text.split_once('"').expect("closed string");
            let datatype = datatype.strip_prefix("^^").map_or(XSD_STRING.into(), iri);
            typed(value, &datatype)
        } else if word == "true" || word == "false" {
            typed(word, XSD_BOOLEAN)
        } else if word.parse::<i64>().is_ok() {
            typed(word, XSD_INTEGER)
        } else {
            Term::iri(iri(word))
        }
    }
}

fn graph(text: &str) -> Graph {
    let mut w = Writer {
        graph: Graph::new(),
        blanks: BlankAllocator::new(),
        named: std::collections::BTreeMap::new(),
        words: text.split_whitespace().peekable(),
    };
    while let Some(s) = w.words.next() {
        let subject = w.term(s);
        let p = w.words.next().expect("predicate");
        let o = w.words.next().expect("object");
        let object = w.term(o);
        w.graph.insert_term(subject, iri(p), object);
        assert_eq!(w.words.next(), Some("."), "after {s} {p} {o}");
    }
    w.graph
}

/// `ex:S` targets `ex:Item` and has `body` (`predicate object .` lines on it); `more` is any other triples.
fn shapes(body: &str, more: &str) -> Result<Vec<NodeShape>, ShapeError> {
    let lines: String = body
        .split(" ;")
        .filter(|l| !l.trim().is_empty())
        .map(|l| format!("ex:S {l} .\n"))
        .collect();
    shapes_from_graph(&graph(&format!(
        "ex:S sh:targetClass ex:Item .\n{lines}{more}"
    )))
}

fn judge(shapes: &[NodeShape], data: &str) -> Report {
    validate(&graph(&format!("ex:i a ex:Item .\n{data}")), shapes)
}

fn components(body: &str, more: &str, data: &str) -> Vec<&'static str> {
    let report = judge(&shapes(body, more).expect(body), data);
    report.results.iter().map(|r| r.component).collect()
}

/// `(constraints of a property shape on ex:p, conforming data, violating data, the component)`.
const PROPERTY_CASES: &[(&str, &str, &str, &str)] = &[
    ("sh:minCount 1", "ex:i ex:p 1 .", "", "minCount"),
    (
        "sh:maxCount 1",
        "ex:i ex:p 1 .",
        "ex:i ex:p 1 . ex:i ex:p 2 .",
        "maxCount",
    ),
    (
        "sh:datatype xsd:integer",
        "ex:i ex:p 1 .",
        "ex:i ex:p \"1\" .",
        "datatype",
    ),
    (
        "sh:datatype xsd:dateTime",
        "ex:i ex:p \"2024-02-29T00:00:00Z\"^^xsd:dateTime .",
        "ex:i ex:p \"2026-02-29T00:00:00Z\"^^xsd:dateTime .",
        "datatype",
    ),
    (
        "sh:class ex:C",
        "ex:i ex:p ex:o . ex:o a ex:D . ex:D rdfs:subClassOf ex:C .",
        "ex:i ex:p ex:o .",
        "class",
    ),
    (
        "sh:nodeKind sh:IRI",
        "ex:i ex:p ex:o .",
        "ex:i ex:p \"o\" .",
        "nodeKind",
    ),
    (
        "sh:in ( 1 ex:o \"x\" )",
        "ex:i ex:p ex:o .",
        "ex:i ex:p \"ex:o\" .",
        "in",
    ),
    (
        "sh:hasValue \"x\"",
        "ex:i ex:p \"x\" .",
        "ex:i ex:p ex:x .",
        "hasValue",
    ),
    (
        "sh:minLength 2",
        "ex:i ex:p \"ab\" .",
        "ex:i ex:p \"a\" .",
        "minLength",
    ),
    (
        "sh:maxLength 1",
        "ex:i ex:p \"é\" .",
        "ex:i ex:p \"ab\" .",
        "maxLength",
    ),
    (
        "sh:pattern \"^a.$\"",
        "ex:i ex:p \"ab\" .",
        "ex:i ex:p \"ba\" .",
        "pattern",
    ),
    (
        "sh:pattern \"^a.b$\" , sh:flags \"s\"",
        "ex:i ex:p \"axb\" .",
        "ex:i ex:p \"axc\" .",
        "pattern",
    ),
    (
        "sh:minInclusive 2",
        "ex:i ex:p 2 .",
        "ex:i ex:p 1 .",
        "minInclusive",
    ),
    (
        "sh:maxInclusive 2",
        "ex:i ex:p 2 .",
        "ex:i ex:p 3 .",
        "maxInclusive",
    ),
    (
        "sh:minExclusive 2",
        "ex:i ex:p 3 .",
        "ex:i ex:p 2 .",
        "minExclusive",
    ),
    (
        "sh:maxExclusive 2",
        "ex:i ex:p 1 .",
        "ex:i ex:p \"1\" .",
        "maxExclusive",
    ),
    (
        "sh:equals ex:q",
        "ex:i ex:p 1 . ex:i ex:q 1 .",
        "ex:i ex:p 1 .",
        "equals",
    ),
    (
        "sh:disjoint ex:q",
        "ex:i ex:p 1 . ex:i ex:q 2 .",
        "ex:i ex:p 1 . ex:i ex:q 1 .",
        "disjoint",
    ),
    (
        "sh:lessThan ex:q",
        "ex:i ex:p 1 . ex:i ex:q 2 .",
        "ex:i ex:p 2 . ex:i ex:q 2 .",
        "lessThan",
    ),
    (
        "sh:lessThanOrEquals ex:q",
        "ex:i ex:p 2 . ex:i ex:q 2 .",
        "ex:i ex:p 3 . ex:i ex:q 2 .",
        "lessThanOrEquals",
    ),
    (
        "sh:qualifiedValueShape [ sh:path rdf:type , sh:hasValue ex:C ] , sh:qualifiedMinCount 1",
        "ex:i ex:p ex:o . ex:o a ex:C .",
        "ex:i ex:p ex:o .",
        "qualifiedMinCount",
    ),
    (
        "sh:qualifiedValueShape [ sh:path ex:n , sh:minCount 1 ] , sh:qualifiedMaxCount 0",
        "ex:i ex:p ex:o .",
        "ex:i ex:p ex:o . ex:o ex:n 1 .",
        "qualifiedMaxCount",
    ),
    (
        "sh:node ex:N",
        "ex:i ex:p ex:o . ex:o ex:n 1 .",
        "ex:i ex:p ex:o .",
        "node",
    ),
    (
        "sh:not ex:N",
        "ex:i ex:p ex:o .",
        "ex:i ex:p ex:o . ex:o ex:n 1 .",
        "not",
    ),
    (
        "sh:and ( ex:N ex:M )",
        "ex:i ex:p ex:o . ex:o ex:n 1 . ex:o ex:m 1 .",
        "ex:i ex:p ex:o . ex:o ex:n 1 .",
        "and",
    ),
    (
        "sh:or ( ex:N ex:M )",
        "ex:i ex:p ex:o . ex:o ex:m 1 .",
        "ex:i ex:p ex:o .",
        "or",
    ),
    (
        "sh:xone ( ex:N ex:M )",
        "ex:i ex:p ex:o . ex:o ex:m 1 .",
        "ex:i ex:p ex:o . ex:o ex:n 1 . ex:o ex:m 1 .",
        "xone",
    ),
];

const N_AND_M: &str =
    "ex:N sh:property [ sh:path ex:n , sh:minCount 1 ] . ex:M sh:path ex:m . ex:M sh:minCount 1 .";

#[test]
fn every_property_component_conforms_and_violates() {
    for (constraint, good, bad, component) in PROPERTY_CASES {
        let body = format!("sh:property [ sh:path ex:p , {constraint} ]");
        let more = if constraint.contains("ex:N") {
            N_AND_M
        } else {
            ""
        };
        assert_eq!(
            components(&body, more, good),
            [""; 0],
            "{constraint}: {good}"
        );
        assert_eq!(
            components(&body, more, bad),
            [*component],
            "{constraint}: {bad}"
        );
    }
}

#[test]
fn logical_components_on_a_node_shape() {
    let (n, m) = ("ex:i ex:n 1 .", "ex:i ex:m 1 .");
    // sh:node takes a node shape, which ex:M, with its path, is not
    let more = format!("{N_AND_M} ex:O sh:property ex:M .");
    let both = format!("{n} {m}");
    for (body, good, bad, component) in [
        ("sh:and ( ex:N ex:M )", both.as_str(), n, "and"),
        ("sh:or ( ex:N ex:M )", m, "", "or"),
        ("sh:xone ( ex:N ex:M )", n, both.as_str(), "xone"),
        ("sh:not ex:N", m, n, "not"),
        ("sh:node ex:O", m, n, "node"),
    ] {
        assert_eq!(components(body, &more, good), [""; 0], "{body}");
        assert_eq!(components(body, &more, bad), [component], "{body}");
    }
    // two declarations of one component are two constraints
    let twice = "sh:or ( ex:N ) ; sh:or ( ex:M )";
    assert!(components(twice, N_AND_M, &both).is_empty());
    assert_eq!(components(twice, N_AND_M, n), ["or"]);
}

#[test]
fn xone_of_closed_shapes_inside_a_property_counts_the_matching_branches() {
    let branch = |name: &str, p: &str| {
        format!("{name} sh:closed true . {name} sh:property [ sh:path {p} , sh:minCount 1 ] .\n")
    };
    let more = branch("ex:A", "ex:a") + &branch("ex:B", "ex:b") + &branch("ex:C", "ex:a");
    let body = "sh:property [ sh:path ex:block , sh:xone ( ex:A ex:B ex:C ) ]";
    let data = |inner: &str| format!("ex:i ex:block ex:x . {inner}");
    assert!(
        components(body, &more, &data("ex:x ex:b 1 .")).is_empty(),
        "one"
    );
    for none_or_two in [
        "ex:x ex:a 1 .",
        "ex:x ex:z 1 .",
        "ex:x ex:b 1 . ex:x ex:z 1 .",
    ] {
        assert_eq!(
            components(body, &more, &data(none_or_two)),
            ["xone"],
            "{none_or_two}"
        );
    }
}

#[test]
fn closed_counts_rdf_type_and_lists_only_single_predicates() {
    let body =
        "sh:closed true ; sh:property [ sh:path ex:p ] ; sh:property [ sh:path ( ex:q ex:r ) ]";
    assert_eq!(
        components(body, "", "ex:i ex:p 1 ."),
        ["closed"],
        "rdf:type"
    );
    let ignoring = format!("{body} ; sh:ignoredProperties ( rdf:type )");
    assert!(components(&ignoring, "", "ex:i ex:p 1 .").is_empty());
    assert_eq!(components(&ignoring, "", "ex:i ex:q ex:o ."), ["closed"]);
}

#[test]
fn a_sequence_path_and_property_shapes_as_branches() {
    let body = "sh:or ( [ sh:path ex:flag , sh:hasValue false ] [ sh:path ( ex:lane ex:verdict ) , sh:hasValue \"no\" ] )";
    assert!(components(body, "", "ex:i ex:flag false .").is_empty());
    assert!(components(body, "", "ex:i ex:lane ex:l . ex:l ex:verdict \"no\" .").is_empty());
    assert_eq!(components(body, "", "ex:i ex:flag true ."), ["or"]);
}

#[test]
fn targets_named_and_implicit_and_one_shape_with_several() {
    let run = |shape: &str, data: &str| {
        let shapes = shapes_from_graph(&graph(shape)).expect(shape);
        validate(&graph(data), &shapes)
    };
    let need = "ex:S sh:property [ sh:path ex:p , sh:minCount 1 ] .";
    let subclass = "ex:i a ex:Sub . ex:Sub rdfs:subClassOf ex:Item .";
    let r = run(&format!("ex:S sh:targetClass ex:Item . {need}"), subclass);
    assert_eq!(
        (r.focus_nodes_n, r.results.len()),
        (1, 1),
        "a subclass instance"
    );
    let two = format!("ex:S sh:targetClass ex:A . ex:S sh:targetClass ex:B . ex:S sh:targetSubjectsOf ex:s . {need}");
    let r = run(&two, "ex:a a ex:A . ex:b a ex:B . ex:c ex:s 1 .");
    assert_eq!((r.focus_nodes_n, r.results.len()), (3, 3));
    let implicit = format!("ex:S a sh:NodeShape . ex:S a rdfs:Class . {need}");
    assert_eq!(run(&implicit, "ex:i a ex:S .").results.len(), 1);
    let meta =
        format!("ex:S a sh:NodeShape . ex:S a ex:M . ex:M rdfs:subClassOf rdfs:Class . {need}");
    assert_eq!(
        run(&meta, "ex:i a ex:S .").results.len(),
        1,
        "a subclass of rdfs:Class"
    );
    let owl = format!("ex:S a sh:NodeShape . ex:S a owl:Class . {need}");
    let error = shapes_from_graph(&graph(&owl)).expect_err("no target");
    assert!(
        error.to_string().contains("no shape with a target"),
        "{error}"
    );
    // a property shape with a target of its own
    let own = "ex:P sh:targetClass ex:Item . ex:P sh:path ex:p . ex:P sh:minCount 1 .";
    assert_eq!(run(own, "ex:i a ex:Item .").results.len(), 1);
}

#[test]
fn severity_message_and_deactivated() {
    let body =
        "sh:property [ sh:path ex:p , sh:minCount 1 , sh:severity sh:Info , sh:message \"say\" ]";
    let r = judge(&shapes(body, "").expect("shape"), "");
    assert_eq!(r.results[0].severity, Severity::Info);
    assert_eq!(r.results[0].message, "say");
    let off = "sh:property [ sh:path ex:p , sh:minCount 1 , sh:deactivated true ] ; sh:closed true ; sh:ignoredProperties ( rdf:type )";
    assert!(
        components(off, "", "ex:i ex:p 1 .").is_empty(),
        "the path stays declared"
    );
    let node_off = "sh:node ex:N";
    let more = "ex:N sh:deactivated true . ex:N sh:property [ sh:path ex:n , sh:minCount 1 ] .";
    assert!(components(node_off, more, "").is_empty());
    let dead = shapes("sh:deactivated true", "").expect_err("nothing to judge");
    assert!(
        dead.to_string().contains("no shape with a target"),
        "{dead}"
    );
    let words =
        "sh:name \"n\" ; sh:description \"d\" ; sh:order 1 ; sh:group ex:g ; rdfs:label \"l\"";
    assert!(components(words, "", "").is_empty());
}

/// SHACL §2.1.5 deactivates for the value `true`: the term `"1"^^xsd:boolean` is another one.
#[test]
fn only_true_itself_deactivates() {
    let body = "sh:property [ sh:path ex:p , sh:minCount 1 , sh:deactivated \"1\"^^xsd:boolean ]";
    assert_eq!(components(body, "", ""), ["minCount"]);
    let root = "sh:deactivated \"1\"^^xsd:boolean ; sh:property [ sh:path ex:p , sh:minCount 1 ]";
    assert_eq!(components(root, "", ""), ["minCount"]);
}

#[test]
fn a_literal_that_is_not_judged_is_named() {
    for text in [
        "ex:i ex:p \"NaN\"^^xsd:float .",
        "ex:i ex:p \"-0.000000000000000000000000000000000000000000000000001\"^^xsd:decimal .",
        "ex:i ex:p \"-0\"^^xsd:double .",
        "ex:i ex:p \"1000000000-01-01\"^^xsd:date .",
        "ex:i ex:p \"-1000000000-01-01T00:00:00\"^^xsd:dateTime .",
        "ex:i ex:p \"2024-01-01T00:00:00.9999999999Z\"^^xsd:dateTime .",
        "ex:i ex:p \"00:00:00.1234567890123+01:00\"^^xsd:time .",
        "ex:i ex:p \"12:00:00\"^^xsd:time .",
        "ex:i ex:p \"2024\"^^xsd:gYear .",
        "ex:i ex:p \"x:y\"^^xsd:anyURI .",
        "ex:i ex:p \"x\"^^xsd:nonsense .",
        "ex:i ex:p \"PT0.99999999999S\"^^xsd:duration .",
    ] {
        assert!(unjudged_literal(&graph(text)).is_some(), "{text}");
    }
    for text in [
        "ex:i ex:p \"0\"^^xsd:double .",
        "ex:i ex:p \"-1\"^^xsd:float .",
        "ex:i ex:p \"-0\"^^xsd:integer .",
        "ex:i ex:p \"999999999-01-01\"^^xsd:date .",
        "ex:i ex:p \"2024-01-01T00:00:00.12345678900+14:00\"^^xsd:dateTime .",
        "ex:i ex:p \"0.12345678901\"^^xsd:decimal .",
        "ex:i ex:p \"notadate-of-any-year\"^^xsd:date .",
        "ex:i ex:p \"NaN\" .",
        "ex:i ex:p ex:NaN .",
    ] {
        assert_eq!(unjudged_literal(&graph(text)), None, "{text}");
    }
    // the words of this test language end at a space, so a space inside a literal is put in by hand
    for (value, datatype, judged) in [
        (" 1", XSD_INTEGER, false),
        ("true ", XSD_BOOLEAN, false),
        (" 1", XSD_STRING, true),
    ] {
        let object = Term::Literal {
            value: value.to_string(),
            datatype: datatype.to_string(),
        };
        let mut g = Graph::new();
        g.insert_term(Term::iri(iri("ex:i")), iri("ex:p"), object);
        assert_eq!(unjudged_literal(&g).is_none(), judged, "{value:?}");
    }
}

#[test]
fn every_refusal_names_what_it_refuses() {
    let p = |c: &str| format!("sh:property [ sh:path ex:p , {c} ]");
    let mut cases: Vec<(String, &str, &str)> =
        vec![
        ("sh:sparql ex:q".into(), "", "sh:sparql"),
        ("sh:targetNode ex:i".into(), "", "sh:targetNode"),
        ("sh:targetObjectsOf ex:p".into(), "", "sh:targetObjectsOf"),
        (p("sh:languageIn ( \"en\" )"), "", "sh:languageIn"),
        (p("sh:uniqueLang true"), "", "sh:uniqueLang"),
        (
            p("sh:qualifiedValueShapesDisjoint true"),
            "",
            "sh:qualifiedValueShapesDisjoint",
        ),
        (String::new(), "ex:S owl:imports ex:other .", "owl:imports"),
        (String::new(), "ex:other sh:minLenght 1 .", "sh:minLenght"),
        ("sh:minCount 1".into(), "", "sh:minCount on a node shape"),
        (
            "sh:datatype xsd:string".into(),
            "",
            "sh:datatype on a node shape",
        ),
        (p("sh:closed true"), "", "sh:closed on a property shape"),
        (p("sh:maxCount 2147483648"), "", "is not a count"),
        (
            p("sh:property [ sh:path ex:q ]"),
            "",
            "sh:property on a property shape",
        ),
        ("sh:property [ sh:minCount 1 ]".into(), "", "no sh:path"),
        (
            "sh:property [ sh:path [ sh:inversePath ex:p ] ]".into(),
            "",
            "sh:inversePath",
        ),
        (
            "sh:property [ sh:path ( ex:p ) ]".into(),
            "",
            "neither a predicate",
        ),
        (
            "sh:property [ sh:path \"p\" ]".into(),
            "",
            "not a predicate",
        ),
        (
            "sh:property [ sh:path ex:p , sh:path ex:q ]".into(),
            "",
            "a second sh:path",
        ),
        (p("sh:in _:l"), "_:l rdf:first 1 .", "broken RDF list"),
        (
            p("sh:in _:l"),
            "_:l rdf:first 1 . _:l rdf:rest _:l .",
            "broken RDF list",
        ),
        (p("sh:in ex:nowhere"), "", "broken RDF list"),
        (p("sh:minCount \"1\""), "", "is not a count"),
        (p("sh:maxCount -1"), "", "is not a count"),
        (p("sh:hasValue [ ex:a 1 ]"), "", "blank node as a value"),
        (
            p("sh:hasValue 1 , sh:hasValue 2"),
            "",
            "a second sh:hasValue",
        ),
        (p("sh:class \"C\""), "", "is not an IRI"),
        (p("sh:datatype xsd:time"), "", "sh:datatype xsd:time"),
        (p("sh:datatype xsd:anyURI"), "", "sh:datatype xsd:anyURI"),
        (p("sh:nodeKind sh:Thing"), "", "sh:nodeKind"),
        (
            p("sh:minInclusive \"2026-01-01\"^^xsd:date"),
            "",
            "non-numeric bound",
        ),
        (p("sh:maxInclusive \"x\""), "", "non-numeric bound"),
        (p("sh:pattern \"(\""), "", "does not compile"),
        (p("sh:pattern \"^\\s+$\""), "", "\\s in sh:pattern"),
        (p("sh:pattern \"a\\b\""), "", "\\b in sh:pattern"),
        (
            p("sh:datatype rdf:XMLLiteral"),
            "",
            "sh:datatype rdf:XMLLiteral",
        ),
        (p("sh:pattern \"a++\""), "", "a quantifier of a quantifier"),
        (
            p("sh:pattern \"[[:alpha:]]\""),
            "",
            "a class inside a class",
        ),
        (p("sh:pattern \"[a&&b]\""), "", "a doubled operator"),
        (p("sh:pattern 1"), "", "is not a string"),
        (p("sh:flags \"i\""), "", "sh:flags"),
        (p("sh:pattern \"a\" , sh:flags \"m\""), "", "sh:flags"),
        (p("sh:pattern \"a\" , sh:flags \"i\""), "", "sh:flags"),
        (p("sh:pattern \"a{2,x}\""), "", "`{` that opens no count"),
        (
            "sh:property [ sh:path rdf:nil ]".into(),
            "",
            "not a predicate",
        ),
        (p("sh:hasValue \"NaN\"^^xsd:double"), "", "the literal"),
        (p("sh:pattern \"a$b\""), "", "`$` before the end"),
        (p("sh:pattern \"a\" , sh:flags \"x\""), "", "sh:flags"),
        (p("sh:qualifiedMinCount 1"), "", "go together"),
        // a deactivated shape has to be well formed too
        (p("sh:deactivated true , sh:minCount \"1\""), "", "is not a count"),
        (
            "sh:not ex:N".into(),
            "ex:N sh:deactivated true . ex:N sh:property [ sh:path ex:p , sh:datatype \"x\" ] .",
            "is not an IRI",
        ),
        (p("sh:order \"m\""), "", "is not a number"),
        ("sh:order ex:x".into(), "", "is not a number"),
        (p("sh:order 1 , sh:order 2"), "", "a second sh:order"),
        (
            "sh:closed false".into(),
            "ex:C a rdfs:Class . ex:C a ex:Kind . ex:Kind rdfs:subClassOf sh:NodeShape .",
            "by a subclass of sh:NodeShape",
        ),
        (p("sh:severity ex:Fatal"), "", "sh:severity"),
        ("sh:closed \"yes\"".into(), "", "is not a boolean"),
        ("sh:or ( )".into(), "", "sh:or of no shape"),
        ("sh:node ex:Missing".into(), "", "declares nothing"),
        ("sh:node \"x\"".into(), "", "declares nothing"),
        ("sh:node ex:S".into(), "", "refers to itself"),
        (
            "sh:not [ sh:node ex:N ]".into(),
            "ex:N sh:path ex:p . ex:N sh:minCount 1 .",
            "sh:node of a property shape",
        ),
        (
            "sh:not ex:A".into(),
            "ex:A sh:property [ sh:path ex:p , sh:node ex:S ] .",
            "refers to itself",
        ),
        (
            "sh:xone ( ex:A )".into(),
            "ex:A sh:or ( ex:A ) .",
            "refers to itself",
        ),
    ];
    let chain: String = (0..70)
        .map(|i| format!("ex:n{i} sh:node ex:n{} .\n", i + 1))
        .collect::<String>()
        + "ex:n70 sh:closed false .";
    cases.push(("sh:node ex:n0".into(), &chain, "that many nested shapes"));
    for (body, more, want) in &cases {
        let error = shapes(body, more).expect_err(want).to_string();
        assert!(error.contains(want), "{body} {more}: {error}");
    }
}

#[test]
fn a_graph_without_a_target_is_not_judged() {
    for text in ["", "ex:S a sh:NodeShape . ex:S sh:closed true ."] {
        let error = shapes_from_graph(&graph(text)).expect_err(text);
        assert!(error.to_string().contains("no shape with a target"));
    }
}

/// Every predicate of the SHACL vocabulary (Core, SPARQL, Advanced Features, results). One that gets judged moves to
/// `JUDGED` here, with rows that compare it to Apache Jena; until then it is refused by its name.
#[test]
fn every_term_of_the_vocabulary_is_judged_or_refused_by_name() {
    const JUDGED: &str = "and class closed datatype deactivated description disjoint equals flags group hasValue \
        ignoredProperties in lessThan lessThanOrEquals maxCount maxExclusive maxInclusive maxLength message minCount \
        minExclusive minInclusive minLength name node nodeKind not or order path pattern property \
        qualifiedMaxCount qualifiedMinCount qualifiedValueShape severity targetClass targetSubjectsOf xone";
    const REFUSED: &str = "alternativePath annotationProperty annotationValue annotationVarName ask condition \
        conforms construct declare defaultValue detail editor entailment expression filterShape focusNode inversePath \
        intersection js jsFunctionName jsLibrary jsLibraryURL labelTemplate languageIn namespace nodeValidator nodes \
        object oneOrMorePath optional parameter predicate prefix prefixes propertyValidator \
        qualifiedValueShapesDisjoint result resultAnnotation resultMessage resultPath resultSeverity returnType rule \
        select shapesGraph shapesGraphWellFormed sourceConstraint sourceConstraintComponent sourceShape sparql \
        subject suggestedShapesGraph target targetNode targetObjectsOf this union uniqueLang update validator value \
        viewer zeroOrMorePath zeroOrOnePath notAShaclTerm";
    let mut judged: Vec<&str> = [ANY, NODE, PROPERTY, VALUE_COMPONENTS].concat();
    judged.sort_unstable();
    assert_eq!(
        judged.join(" "),
        JUDGED.split_whitespace().collect::<Vec<_>>().join(" ")
    );
    for local in REFUSED.split_whitespace() {
        // on the shape, and on a node no shape refers to
        for text in [
            format!("ex:S sh:targetClass ex:T . ex:S sh:{local} ex:x ."),
            format!("ex:S sh:targetClass ex:T . ex:other sh:{local} ex:x ."),
        ] {
            let error = shapes_from_graph(&graph(&text))
                .expect_err(local)
                .to_string();
            assert!(error.contains(&format!("sh:{local}")), "{local}: {error}");
        }
    }
}
