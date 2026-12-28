//! Shapes graphs written as triples: one per line, `ex:`, `sh:`, `rdf:`, `rdfs:`, `owl:` and `xsd:` prefixes,
//! `_:name` blank nodes, `"text"` and `"text"^^xsd:t` literals, bare integers and `true`/`false`, and `( a b )`
//! lists and `[ p o , p o ]` blank nodes as objects.

use super::*;
use crate::ontology::rdf::BlankAllocator;
use crate::ontology::rdf::{Term, RDF_TYPE};
use crate::ontology::rdf::{XSD_BOOLEAN, XSD_INTEGER, XSD_STRING};
use crate::ontology::shacl_known::SH_NS;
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
