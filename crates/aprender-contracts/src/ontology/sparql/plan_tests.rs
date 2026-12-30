use std::collections::BTreeSet;

use super::*;
use crate::ontology::sparql::parse::{
    parse_sparql, ParsedQuery, Pattern, Predicate, TermOrVar, TriplePattern, ValueTerm,
};

fn var(name: &str) -> TermOrVar {
    TermOrVar::Var(name.to_string())
}

fn iri(s: &str) -> TermOrVar {
    TermOrVar::Term(ValueTerm::Iri(s.to_string()))
}

fn pred_iri(s: &str) -> Predicate {
    Predicate::Iri(s.to_string())
}

fn pred_var(s: &str) -> Predicate {
    Predicate::Var(s.to_string())
}

fn triple(subject: TermOrVar, predicate: Predicate, object: TermOrVar) -> TriplePattern {
    TriplePattern {
        subject,
        predicate,
        object,
    }
}

#[test]
fn reorders_unbound_first_bgp_using_prebound_this() {
    let q = parse_sparql("SELECT $this ?x ?y WHERE { ?x ?p ?y . $this <urn:type> ?x }").unwrap();
    let ParsedQuery::Select(sel) = q else {
        panic!("expected SELECT");
    };
    let Pattern::Bgp(triples) = &sel.body[0] else {
        panic!("expected BGP");
    };
    let pre = BTreeSet::from(["this".to_string()]);
    let planned = plan_bgp(triples, &pre);

    assert_eq!(planned.len(), 2);
    assert_eq!(planned[0].original_index, 1);
    assert_eq!(planned[0].access, IndexAccess::Spo);
    assert_eq!(planned[0].estimated_cost, 5);
    assert_eq!(planned[0].bound_vars_before, vec!["this"]);
    assert_eq!(planned[0].newly_bound_vars, vec!["x"]);

    assert_eq!(planned[1].original_index, 0);
    assert_eq!(planned[1].access, IndexAccess::Spo);
    assert_eq!(planned[1].estimated_cost, 20);
    assert_eq!(planned[1].bound_vars_before, vec!["this", "x"]);
    assert_eq!(planned[1].newly_bound_vars, vec!["p", "y"]);
}

#[test]
fn deterministic_tie_break_by_original_index() {
    let triples = vec![
        triple(var("s"), pred_iri("urn:p"), iri("urn:o")),
        triple(var("this"), pred_iri("urn:p1"), var("a")),
        triple(var("this"), pred_iri("urn:p2"), var("b")),
    ];
    let pre = BTreeSet::from(["this".to_string()]);
    let planned = plan_bgp(&triples, &pre);
    let order: Vec<usize> = planned.iter().map(|p| p.original_index).collect();
    assert_eq!(order, vec![0, 1, 2]);
    assert_eq!(planned[0].access, IndexAccess::Pos);
    assert_eq!(planned[0].estimated_cost, 5);
    assert_eq!(planned[1].access, IndexAccess::Spo);
    assert_eq!(planned[1].estimated_cost, 5);
    assert_eq!(planned[2].access, IndexAccess::Spo);
    assert_eq!(planned[2].estimated_cost, 5);
}

#[test]
fn selects_all_index_access_modes_and_path_penalty() {
    let empty = BTreeSet::new();
    let cases = [
        (
            triple(iri("urn:s"), pred_iri("urn:p"), iri("urn:o")),
            IndexAccess::Spo,
            1,
        ),
        (
            triple(iri("urn:s"), pred_iri("urn:p"), var("o")),
            IndexAccess::Spo,
            5,
        ),
        (
            triple(var("s"), pred_iri("urn:p"), iri("urn:o")),
            IndexAccess::Pos,
            5,
        ),
        (
            triple(iri("urn:s"), pred_var("p"), iri("urn:o")),
            IndexAccess::Osp,
            8,
        ),
        (
            triple(iri("urn:s"), pred_var("p"), var("o")),
            IndexAccess::Spo,
            20,
        ),
        (
            triple(var("s"), pred_var("p"), iri("urn:o")),
            IndexAccess::Osp,
            25,
        ),
        (
            triple(var("s"), pred_iri("urn:p"), var("o")),
            IndexAccess::Pos,
            40,
        ),
        (
            triple(var("s"), pred_var("p"), var("o")),
            IndexAccess::FullScan,
            100,
        ),
        (
            triple(
                iri("urn:s"),
                Predicate::Sequence(vec!["urn:a".to_string(), "urn:b".to_string()]),
                var("o"),
            ),
            IndexAccess::Spo,
            15,
        ),
    ];
    for (tp, want_access, want_cost) in cases {
        let planned = plan_bgp(&[tp], &empty);
        assert_eq!(planned[0].access, want_access);
        assert_eq!(planned[0].estimated_cost, want_cost);
    }
}

#[test]
fn explain_select_and_ask_text_and_json_deterministic() {
    let pre = BTreeSet::from(["this".to_string()]);
    let sel = parse_sparql(
        "SELECT $this ?x WHERE { ?x ?p ?y . $this <urn:type> ?x . \
         { $this <urn:a> ?z } UNION { $this <urn:b> ?z } \
         OPTIONAL { ?z <urn:c> ?w } FILTER (?x != <urn:bad>) }",
    )
    .unwrap();

    let sel_text = explain_query(&sel, &pre);
    assert_eq!(sel_text, explain_query(&sel, &pre));
    assert!(sel_text.contains("QUERY SELECT"));
    assert!(sel_text.contains("PREBOUND this"));
    assert!(sel_text.contains("[SPO cost=5] #1"));
    assert!(sel_text.contains("[SPO cost=20] #0"));
    assert!(sel_text.contains("UNION"));
    assert!(sel_text.contains("OPTIONAL"));
    assert!(sel_text.contains("[SPO cost=5] #0 bind=[w]"));
    assert!(sel_text.contains("FILTER"));

    let sel_json = explain_query_json(&sel, &pre);
    assert_eq!(sel_json, explain_query_json(&sel, &pre));
    let val: serde_json::Value = serde_json::from_str(&sel_json).unwrap();
    assert_eq!(val["kind"], "SELECT");
    assert_eq!(val["prebound"][0], "this");
    assert_eq!(val["steps"][0]["op"], "BGP");
    assert_eq!(val["steps"][0]["triples"][0]["original_index"], 1);
    assert_eq!(val["steps"][0]["triples"][0]["access"], "SPO");

    // Partial UNION binding (?only_left) must NOT propagate; BIND(EXISTS ...) must plan EXISTS.
    let partial = parse_sparql(
        "SELECT $this WHERE { { $this <urn:a> ?only_left } UNION { $this <urn:b> ?other } \
         OPTIONAL { ?only_left <urn:c> ?w } BIND(EXISTS { $this <urn:d> ?e } AS ?flag) }",
    )
    .unwrap();
    let partial_text = explain_query(&partial, &pre);
    assert!(partial_text.contains("[POS cost=40] #0 bind=[only_left, w]"));
    assert!(partial_text.contains("BIND"));
    assert!(partial_text.contains("EXISTS"));

    let ask = parse_sparql("ASK WHERE { $this <urn:a> ?x . FILTER EXISTS { ?x <urn:b> <urn:c> } }")
        .unwrap();
    let ask_text = explain_query(&ask, &pre);
    assert_eq!(ask_text, explain_query(&ask, &pre));
    assert!(ask_text.contains("QUERY ASK"));
    assert!(ask_text.contains("FILTER"));
    assert!(ask_text.contains("EXISTS"));
    assert!(ask_text.contains("[SPO cost=1] #0"));

    let ask_json = explain_query_json(&ask, &pre);
    assert_eq!(ask_json, explain_query_json(&ask, &pre));
    let aval: serde_json::Value = serde_json::from_str(&ask_json).unwrap();
    assert_eq!(aval["kind"], "ASK");
    assert_eq!(aval["steps"][1]["op"], "FILTER");
    assert_eq!(aval["steps"][1]["children"][0]["op"], "EXISTS");
}
