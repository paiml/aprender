use super::*;
use crate::ontology::rdf::RDF_TYPE;
use crate::ontology::shapes::{parse_shapes_str, validate, InEntry, NodeKind};
use crate::ontology::shapes_strict::IRI_ENTRY;

const EX: &str = "http://example.org/";

/// A node shape over `ex:Item`, written in the YAML dialect.
fn shape(body: &str) -> NodeShape {
    let text = format!("shape:\n  targetClass: {EX}Item\n{body}");
    parse_shapes_str("t", &text).expect("shape").remove(0)
}

/// A shape that requires `ex:<name>`.
fn has(name: &str) -> NodeShape {
    shape(&format!(
        "  properties:\n    - {{path: {EX}{name}, minCount: 1}}\n"
    ))
}

/// The same, closed over that one property (and `rdf:type`, so it can be judged on a typed focus).
fn only(name: &str) -> NodeShape {
    let mut s = has(name);
    s.closed = true;
    s
}

fn graph(triples: &[(&str, &str, Term)]) -> Graph {
    let mut g = Graph::new();
    g.insert(format!("{EX}i"), RDF_TYPE, Term::iri(format!("{EX}Item")));
    for (s, p, o) in triples {
        g.insert(format!("{EX}{s}"), format!("{EX}{p}"), o.clone());
    }
    g
}

fn lit(v: &str) -> Term {
    Term::string(v)
}

fn components(g: &Graph, s: &NodeShape) -> Vec<&'static str> {
    let report = validate(g, std::slice::from_ref(s));
    report.results.iter().map(|r| r.component).collect()
}

type Declare = fn(&mut Logic, Vec<NodeShape>);

/// Each list or single component with its members, and whether a node holding `a`, holding both, and holding
/// neither conforms.
fn cases() -> [(&'static str, Declare, [bool; 3]); 5] {
    [
        ("and", |l, m| l.and.push(m), [false, true, false]),
        ("or", |l, m| l.or.push(m), [true, true, false]),
        ("xone", |l, m| l.xone.push(m), [true, false, false]),
        ("not", |l, m| l.not.push(m[0].clone()), [false, false, true]),
        (
            "node",
            |l, m| l.node.push(m[0].clone()),
            [true, true, false],
        ),
    ]
}

#[test]
fn each_logical_component_on_a_node_shape() {
    let a = ("i", "a", lit("1"));
    let b = ("i", "b", lit("1"));
    let data = [vec![a.clone()], vec![a, b], vec![]];
    for (name, declare, conforming) in cases() {
        let mut s = shape("");
        declare(&mut s.logic, vec![has("a"), has("b")]);
        for (triples, ok) in data.iter().zip(conforming) {
            let want: &[&str] = if ok { &[] } else { &[name] };
            assert_eq!(components(&graph(triples), &s), want, "{name} {triples:?}");
        }
    }
}

#[test]
fn each_logical_component_on_a_property_shape_judges_every_value() {
    let p = Term::iri(format!("{EX}p"));
    let a = ("p", "a", lit("1"));
    let b = ("p", "b", lit("1"));
    let data = [vec![a.clone()], vec![a, b], vec![]];
    for (name, declare, conforming) in cases() {
        let mut s = shape(&format!("  properties:\n    - {{path: {EX}v}}\n"));
        declare(&mut s.properties[0].logic, vec![has("a"), has("b")]);
        for (triples, ok) in data.iter().zip(conforming) {
            let mut t = triples.clone();
            t.push(("i", "v", p.clone()));
            let want: &[&str] = if ok { &[] } else { &[name] };
            assert_eq!(components(&graph(&t), &s), want, "{name} {triples:?}");
        }
        assert_eq!(components(&graph(&[]), &s), [""; 0], "no value, no result");
    }
}

#[test]
fn a_nested_xone_of_closed_shapes_with_no_one_and_two_matching_branches() {
    let mut outer = shape(&format!("  properties:\n    - {{path: {EX}block}}\n"));
    let mut either = shape("");
    either
        .logic
        .xone
        .push(vec![only("a"), only("b"), only("a")]);
    outer.properties[0].logic.node.push(either);
    let judge = |inner: &[(&str, &str, Term)]| {
        let mut t = inner.to_vec();
        t.push(("i", "block", Term::iri(format!("{EX}x"))));
        components(&graph(&t), &outer)
    };
    assert!(judge(&[("x", "b", lit("1"))]).is_empty(), "one branch");
    assert_eq!(judge(&[("x", "a", lit("1"))]), ["node"], "two branches");
    assert_eq!(judge(&[("x", "c", lit("1"))]), ["node"], "no branch");
    assert_eq!(
        judge(&[("x", "b", lit("1")), ("x", "c", lit("1"))]),
        ["node"],
        "closed"
    );
}

#[test]
fn a_warning_inside_a_nested_shape_still_fails_it() {
    let mut inner = has("a");
    inner.properties[0].severity = Severity::Warning;
    let mut s = shape("");
    s.logic.node.push(inner);
    assert_eq!(components(&graph(&[]), &s), ["node"]);
}

#[test]
fn disjoint_names_each_shared_value_on_a_path_of_two_steps() {
    let mut s = shape(&format!(
        "  properties:\n    - {{path: [{EX}lane, {EX}model]}}\n"
    ));
    s.properties[0].logic.disjoint.push(format!("{EX}author"));
    let data = |author: &str| {
        graph(&[
            ("i", "lane", Term::iri(format!("{EX}l"))),
            ("l", "model", lit("m1")),
            ("i", "author", lit(author)),
        ])
    };
    assert!(components(&data("m2"), &s).is_empty());
    assert_eq!(components(&data("m1"), &s), ["disjoint"]);
}

#[test]
fn severity_and_message_of_a_node_shape_reach_its_results() {
    let mut s = shape("");
    s.logic.node.push(has("a"));
    s.logic.severity = Some(Severity::Info);
    s.logic.message = Some("needs a".into());
    let r = validate(&graph(&[]), &[s]);
    assert_eq!(r.results[0].severity, Severity::Info);
    assert_eq!(r.results[0].message, "needs a");
    assert_eq!(r.violations(), 0);
}

#[test]
fn a_strict_closed_shape_does_not_excuse_rdf_type() {
    let mut s = only("a");
    let g = graph(&[("i", "a", lit("1"))]);
    assert!(components(&g, &s).is_empty(), "the YAML dialect excuses it");
    s.logic.strict = true;
    assert_eq!(components(&g, &s), ["closed"]);
    s.ignored_properties.push(RDF_TYPE.to_string());
    assert!(components(&g, &s).is_empty());
}

#[test]
fn strict_in_and_has_value_take_the_term_as_written() {
    let iri = format!("{EX}x");
    let mut s = shape(&format!(
        "  properties:\n    - {{path: {EX}v, in: ['{iri}'], hasValue: '{iri}'}}\n"
    ));
    let as_iri = graph(&[("i", "v", Term::iri(iri.clone()))]);
    let as_text = graph(&[("i", "v", lit(&iri))]);
    s.properties[0].logic.strict = true;
    assert!(components(&as_text, &s).is_empty());
    assert_eq!(components(&as_iri, &s), ["hasValue", "in"]);
    let entry = InEntry {
        lexical: iri,
        datatype: IRI_ENTRY.into(),
        lang: None,
    };
    s.properties[0].r#in = Some(vec![entry.clone()]);
    s.properties[0].has_value = Some(entry);
    assert!(components(&as_iri, &s).is_empty());
    assert_eq!(components(&as_text, &s), ["hasValue", "in"]);
}

#[test]
fn each_node_kind_admits_its_terms() {
    use NodeKind::{BlankNode, BlankNodeOrIri, BlankNodeOrLiteral, Iri, IriOrLiteral, Literal};
    let terms = [Term::Blank(1), Term::iri(format!("{EX}x")), lit("x")];
    for (kind, admitted) in [
        (BlankNode, [true, false, false]),
        (Iri, [false, true, false]),
        (Literal, [false, false, true]),
        (BlankNodeOrIri, [true, true, false]),
        (BlankNodeOrLiteral, [true, false, true]),
        (IriOrLiteral, [false, true, true]),
    ] {
        let mut s = shape(&format!("  properties:\n    - {{path: {EX}v}}\n"));
        s.properties[0].node_kind = Some(kind);
        for (term, ok) in terms.iter().zip(admitted) {
            let mut g = graph(&[]);
            g.insert_term(Term::iri(format!("{EX}i")), format!("{EX}v"), term.clone());
            assert_eq!(components(&g, &s).is_empty(), ok, "{kind:?} {term}");
        }
    }
}
