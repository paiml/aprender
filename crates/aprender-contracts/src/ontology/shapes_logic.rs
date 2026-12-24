//! aprender#8039 — `sh:and`, `sh:or`, `sh:xone`, `sh:not`, `sh:node` and `sh:disjoint`, on node shapes and on
//! property shapes (SHACL §4.5.2, §4.6). A [`Logic`] is empty for every shape the YAML front end builds, so what
//! `shape:` blocks accept and refuse does not change.

use crate::ontology::rdf::{Graph, Term};
use crate::ontology::shapes::{validate_focus, NodeShape, Severity, ValidationResult};

/// The components of one shape that [`crate::ontology::shapes`] has no field of its own for. Each list entry is
/// one declaration, so a shape may declare a component more than once.
#[derive(Debug, Clone, Default)]
pub struct Logic {
    /// `sh:and`: the node conforms to every member.
    pub and: Vec<Vec<NodeShape>>,
    /// `sh:or`: to at least one.
    pub or: Vec<Vec<NodeShape>>,
    /// `sh:xone`: to exactly one.
    pub xone: Vec<Vec<NodeShape>>,
    /// `sh:not`: not to this.
    pub not: Vec<NodeShape>,
    /// `sh:node`: to this.
    pub node: Vec<NodeShape>,
    /// `sh:disjoint` (property shapes): no value is also an object of this predicate.
    pub disjoint: Vec<String>,
    /// `sh:severity` of a NODE shape (a property shape has its own field).
    pub severity: Option<Severity>,
    /// `sh:message`: replaces the message of the shape's own results.
    pub message: Option<String>,
    /// SHACL's reading where the YAML dialect has its own: `sh:in` and `sh:hasValue` are term equality, a closed
    /// shape does not excuse `rdf:type`, and dates are checked as XSD defines them.
    pub strict: bool,
}

/// Does `node` conform to `shape`: no result at all, warnings included (SHACL §3.4).
fn conforms(graph: &Graph, shape: &NodeShape, node: &Term) -> bool {
    let mut results = Vec::new();
    validate_focus(graph, shape, node, &mut results);
    results.is_empty()
}

impl Logic {
    /// The declarations `node` fails: `(component, what to say)`, one per failed declaration.
    pub(crate) fn failed(&self, graph: &Graph, node: &Term) -> Vec<(&'static str, &'static str)> {
        let ok = |s: &NodeShape| conforms(graph, s, node);
        let mut out = Vec::new();
        for members in &self.and {
            if !members.iter().all(ok) {
                out.push(("and", "does not conform to every `and` shape"));
            }
        }
        for members in &self.or {
            if !members.iter().any(ok) {
                out.push(("or", "conforms to no `or` shape"));
            }
        }
        for members in &self.xone {
            if members.iter().filter(|s| ok(s)).take(2).count() != 1 {
                out.push(("xone", "does not conform to exactly one `xone` shape"));
            }
        }
        for shape in &self.not {
            if ok(shape) {
                out.push(("not", "conforms to the `not` shape"));
            }
        }
        for shape in &self.node {
            if !ok(shape) {
                out.push(("node", "does not conform to the `node` shape"));
            }
        }
        out
    }
}

/// `sh:message` replaces the message of every result a shape produced itself.
pub(crate) fn relabel(results: &mut [ValidationResult], message: Option<&str>) {
    if let Some(message) = message {
        for r in results {
            r.message = message.to_string();
        }
    }
}

#[cfg(test)]
mod tests {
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
}
