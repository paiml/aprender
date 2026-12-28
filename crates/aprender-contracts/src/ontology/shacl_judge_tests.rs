//! aprender#8039 — shapes and data as Turtle, read and judged: rules that a removal would let pass something.

use super::rdf::{BlankAllocator, Graph, Term};
use super::shacl_rdf::shapes_from_graph;
use super::shacl_terms::Terms;
use super::shapes::{validate, Severity};
use super::turtle_parse::{read, Source, Texts};

fn graph(text: &str, alloc: &mut BlankAllocator) -> Graph {
    let prefixes = "@prefix sh: <http://www.w3.org/ns/shacl#> . @prefix : <x:> .\n\
        @prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .\n\
        @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .\n\
        @prefix xsd: <http://www.w3.org/2001/XMLSchema#> .\n";
    let text = format!("{prefixes}{text}");
    read(&text, "t.ttl", Source::Turtle(None), Texts::Any, alloc).expect("Turtle")
}

/// The severity of each result of `shapes` over `data`, or the refusal.
fn judge(shapes: &str, data: &str) -> Result<Vec<Severity>, String> {
    let mut alloc = BlankAllocator::new();
    let shapes = shapes_from_graph(&graph(shapes, &mut alloc)).map_err(|e| e.to_string())?;
    let report = validate(&graph(data, &mut alloc), &shapes);
    assert_eq!(report.focus_nodes_n, 1, "one focus node: {data}");
    Ok(report.results.iter().map(|r| r.severity).collect())
}

/// The number of results of a node shape with `body` over `:x`, a `:T` with `values`.
fn node(body: &str, values: &str) -> usize {
    let shapes = format!(":S a sh:NodeShape ; sh:targetClass :T ; {body} .");
    let got = judge(&shapes, &format!(":x a :T ; {values} ."));
    got.unwrap_or_else(|e| panic!("{body}: {e}")).len()
}

/// As [`node`], with `body` on a property shape of `:p`.
fn property(body: &str, values: &str) -> usize {
    node(&format!("sh:property [ sh:path :p ; {body} ]"), values)
}

fn refused(shapes: &str, why: &str) {
    let got = judge(shapes, ":x a :T .").expect_err(shapes);
    assert!(got.contains(why), "{shapes}: {got}");
}

#[test]
fn a_dot_meets_a_line_end_only_with_the_flag_s() {
    assert_eq!(property("sh:pattern \"^a.b$\"", ":p \"a\\nb\""), 1);
    let flag = "sh:pattern \"^a.b$\" ; sh:flags \"s\"";
    assert_eq!(property(flag, ":p \"a\\nb\""), 0);
    assert_eq!(property(flag, ":p \"ab\""), 1);
}

#[test]
fn a_class_that_is_a_property_shape_targets_its_instances() {
    let shapes = ":T a rdfs:Class, sh:PropertyShape ; sh:path :p ; sh:minCount 1 .";
    assert_eq!(judge(shapes, ":x a :T .").map(|r| r.len()), Ok(1));
    assert_eq!(judge(shapes, ":x a :T ; :p 1 .").map(|r| r.len()), Ok(0));
}

#[test]
fn closed_is_read_in_all_four_spellings() {
    for (flag, results) in [
        ("true", 1),
        ("\"1\"^^xsd:boolean", 1),
        ("false", 0),
        ("\"0\"^^xsd:boolean", 0),
    ] {
        let body = format!("sh:closed {flag} ; sh:ignoredProperties ( rdf:type )");
        assert_eq!(node(&body, ":q 1"), results, "{flag}");
    }
}

/// Each of two values of one component is judged, whichever is read first.
#[test]
fn a_second_value_of_a_logical_component_is_judged() {
    let (p, q) = (
        "[ sh:property [ sh:path :p ; sh:minCount 1 ] ]",
        "[ sh:property [ sh:path :q ; sh:minCount 1 ] ]",
    );
    for body in [
        format!("sh:not {p}, {q}"),
        format!("sh:node {p}, {q}"),
        format!("sh:and ( {p} ), ( {q} )"),
        format!("sh:or ( {p} ), ( {q} )"),
        format!("sh:xone ( {p} ), ( {q} )"),
    ] {
        assert_eq!(node(&body, ":p 1"), 1, "{body}");
        assert_eq!(node(&body, ":q 1"), 1, "{body}");
    }
    for data in [":p 1 ; :q 1", ":p 1 ; :r 1"] {
        assert_eq!(property("sh:disjoint :q, :r", data), 1, "{data}");
    }
}

#[test]
fn a_bound_is_a_number() {
    for bound in [
        "\"x\"^^xsd:integer",
        "true",
        "\"2026-01-01T00:00:00Z\"^^xsd:dateTime",
        ":i",
    ] {
        for local in [
            "minInclusive",
            "maxInclusive",
            "minExclusive",
            "maxExclusive",
        ] {
            let shape =
                format!(":S sh:targetClass :T ; sh:property [ sh:path :p ; sh:{local} {bound} ] .");
            refused(&shape, "non-numeric bound");
        }
    }
}

#[test]
fn a_target_is_an_iri() {
    for target in [
        "targetClass \"T\"",
        "targetClass []",
        "targetSubjectsOf \"p\"",
        "targetSubjectsOf []",
    ] {
        refused(
            &format!(":S a sh:NodeShape ; sh:{target} ."),
            "is not an IRI",
        );
    }
}

/// Steps are joined by a space, so an IRI with one would read as two steps. No Turtle has such an IRI.
#[test]
fn a_path_with_a_space_is_refused() {
    for (path, good) in [("x:p", true), ("x:p x:q", false)] {
        let mut graph = Graph::new();
        let shape = Term::Iri("x:S".into());
        graph.insert_term(
            shape.clone(),
            "http://www.w3.org/ns/shacl#path",
            Term::Iri(path.into()),
        );
        let got = super::shacl_scope::path(Terms { graph: &graph }, &shape);
        assert_eq!(got.is_ok(), good, "{path}");
    }
}

#[test]
fn the_severity_of_both_kinds_of_shape() {
    for (name, severity) in [
        ("Violation", Severity::Violation),
        ("Warning", Severity::Warning),
        ("Info", Severity::Info),
    ] {
        let of_property = format!(
            ":S sh:targetClass :T ; sh:property [ sh:path :p ; sh:minCount 1 ; sh:severity sh:{name} ] ."
        );
        let of_node = format!(
            ":S sh:targetClass :T ; sh:severity sh:{name} ; sh:not [ sh:property [ sh:path :p ; sh:maxCount 1 ] ] ."
        );
        let of_closed = format!(
            ":S sh:targetClass :T ; sh:severity sh:{name} ; sh:closed true ; sh:property [ sh:path :p ] ."
        );
        for shapes in [of_property, of_node, of_closed] {
            assert_eq!(judge(&shapes, ":x a :T ."), Ok(vec![severity]), "{shapes}");
        }
    }
}

#[test]
fn every_node_kind_takes_its_own_terms() {
    for (kind, results) in [
        ("IRI", [0, 1, 1]),
        ("Literal", [1, 0, 1]),
        ("BlankNode", [1, 1, 0]),
        ("BlankNodeOrIRI", [0, 1, 0]),
        ("BlankNodeOrLiteral", [1, 0, 0]),
        ("IRIOrLiteral", [0, 0, 1]),
    ] {
        let body = format!("sh:nodeKind sh:{kind}");
        let got = [":p :i", ":p 1", ":p []"].map(|value| property(&body, value));
        assert_eq!(got, results, "{kind}");
    }
}

#[test]
fn what_is_not_well_formed_is_refused() {
    let shape = |body: &str| format!(":S sh:targetClass :T ; {body} .");
    let on_p = |body: &str| shape(&format!("sh:property [ sh:path :p ; {body} ]"));
    let list = |cells: &str| format!("{} _:l {cells} .", on_p("sh:in _:l"));
    for (shapes, why) in [
        (list("rdf:first 1, 2 ; rdf:rest ()"), "a broken RDF list"),
        (list("rdf:rest ()"), "a broken RDF list"),
        (
            list("rdf:first 1 ; rdf:rest (), ( 2 )"),
            "a broken RDF list",
        ),
        (shape("sh:order \"x\"^^xsd:decimal"), "is not a number"),
        (shape("sh:order \"1\""), "is not a number"),
        (
            shape("sh:closed true ; sh:ignoredProperties ( \"p\" )"),
            "is not an IRI",
        ),
        (
            on_p("sh:qualifiedValueShape [ sh:class :C ]"),
            "go together",
        ),
        (on_p("sh:qualifiedMinCount 1"), "go together"),
        (on_p("sh:flags \"s\""), "sh:flags"),
    ] {
        refused(&shapes, why);
    }
    assert_eq!(node("sh:order 1.5", ":p 1"), 0);
    assert_eq!(property("sh:datatype rdf:langString", ":p \"a\""), 1);
}
