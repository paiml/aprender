//! PVSHACL-001 C4b/C5/C6 (#10091, #10092, #10093, #8039) — SPARQL 1.1 evaluator unit tests.

use super::*;
use crate::ontology::rdf::{Graph, Term};
use crate::ontology::sparql::parse::{parse_ask, parse_query, Expr, XSD_DECIMAL};

const EX: &str = "http://ex.org/";
const BUDGET: usize = 10_000;

fn iri(local: &str) -> Term {
    Term::iri(format!("{EX}{local}"))
}
fn pre(local: &str) -> BindingRow {
    BindingRow::from([("this".into(), iri(local))])
}
fn run(idx: &TripleIndex, body: &str, p: &BindingRow) -> Vec<BindingRow> {
    let q = parse_query(&format!("PREFIX ex: <{EX}> {body}")).expect("parse");
    eval_select(idx, &q, p, BUDGET).expect("eval")
}
fn sample_index() -> TripleIndex {
    let mut g = Graph::new();
    g.insert(format!("{EX}a"), format!("{EX}parent"), iri("b"));
    g.insert(format!("{EX}b"), format!("{EX}name"), Term::string("Bob"));
    g.insert(format!("{EX}a"), format!("{EX}score"), Term::integer(10));
    g.insert(format!("{EX}a"), format!("{EX}score"), Term::integer(20));
    g.insert(format!("{EX}a"), format!("{EX}tag"), Term::string("alpha"));
    g.insert(format!("{EX}a"), format!("{EX}tag"), Term::string("beta"));
    g.insert(format!("{EX}c"), format!("{EX}score"), Term::integer(5));
    g.insert(format!("{EX}c"), format!("{EX}opt"), iri("d"));
    g.insert(format!("{EX}d"), format!("{EX}deep"), Term::integer(99));
    TripleIndex::from_graph(&g)
}

#[test]
fn bgp_multihop_path_ask_and_budget() {
    let idx = sample_index();
    let rows = run(
        &idx,
        "SELECT $this ?n WHERE { $this ex:parent/ex:name ?n }",
        &pre("a"),
    );
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].get("n"), Some(&Term::string("Bob")));
    let ask = parse_ask(
        "PREFIX ex: <http://ex.org/> ASK WHERE { $this ex:parent ?p . ?p ex:name \"Bob\" }",
    )
    .expect("ask");
    assert!(eval_ask(&idx, &ask, &pre("a"), BUDGET).expect("ask a"));
    assert!(!eval_ask(&idx, &ask, &pre("c"), BUDGET).expect("ask c"));
    let q = parse_query(
        "PREFIX ex: <http://ex.org/> SELECT $this ?n WHERE { $this ex:parent/ex:name ?n }",
    )
    .expect("q");
    assert_eq!(
        eval_select(&idx, &q, &pre("a"), 1),
        Err(EvalError::BudgetExhausted)
    );
}

#[test]
fn filter_arithmetic_in_builtins_and_exists() {
    let idx = sample_index();
    let rows = run(
        &idx,
        "SELECT $this ?s WHERE { $this ex:score ?s . \
         FILTER((?s * 2 > 25) && (?s IN (10, 20)) && EXISTS { $this ex:parent ?p } && NOT EXISTS { $this ex:missing ?m }) }",
        &pre("a"),
    );
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].get("s"), Some(&Term::integer(20)));
    let r2 = run(
        &idx,
        "SELECT $this (STRLEN(?t) AS ?len) (IF(STRLEN(?t) > 4, UCASE(?t), LCASE(?t)) AS ?lbl) \
         WHERE { $this ex:tag ?t . FILTER(REGEX(?t, \"^a|b\")) }",
        &pre("a"),
    );
    assert_eq!(r2.len(), 2);
    assert_eq!(r2[0].get("len"), Some(&Term::integer(5)));
    assert_eq!(r2[0].get("lbl"), Some(&Term::string("ALPHA")));
    assert_eq!(r2[1].get("len"), Some(&Term::integer(4)));
    assert_eq!(r2[1].get("lbl"), Some(&Term::string("beta")));
}

#[test]
fn nested_optional_union_bind_and_values() {
    let idx = sample_index();
    let q = "SELECT $this ?o ?d WHERE { $this ex:score ?s . \
             OPTIONAL { $this ex:opt ?o . FILTER(?s < 10) OPTIONAL { ?o ex:deep ?d } } }";
    assert!(run(&idx, q, &pre("a"))
        .iter()
        .all(|r| !r.contains_key("o") && !r.contains_key("d")));
    let rc = run(&idx, q, &pre("c"));
    assert_eq!(rc.len(), 1);
    assert_eq!(rc[0].get("d"), Some(&Term::integer(99)));
    let ru = run(
        &idx,
        "SELECT $this ?v ?d WHERE { { $this ex:score ?v } UNION { VALUES ?v { 7 } } BIND(?v + ?v AS ?d) }",
        &pre("c"),
    );
    assert_eq!(ru.len(), 2);
    assert_eq!(ru[0].get("d"), Some(&Term::integer(10)));
    assert_eq!(ru[1].get("d"), Some(&Term::integer(14)));
}

#[test]
fn order_by_distinct_limit_offset_term_precedence() {
    let idx = TripleIndex::from_graph(&Graph::new());
    let mk = |t: Term| BindingRow::from([("v".into(), t)]);
    let rows = vec![
        mk(Term::integer(10)),
        mk(iri("z")),
        BindingRow::new(),
        mk(Term::blank(1)),
        mk(Term::integer(2)),
        mk(Term::integer(2)),
    ];
    let mods = SolutionModifiers {
        distinct: true,
        order_by: vec![OrderCondition {
            expr: Expr::Var("v".into()),
            direction: OrderDirection::Asc,
        }],
        offset: 1,
        limit: Some(3),
    };
    let out = apply_modifiers(&idx, rows, &mods, BUDGET).expect("mods");
    let got: Vec<_> = out.iter().map(|r| r.get("v").cloned()).collect();
    assert_eq!(
        got,
        vec![Some(Term::blank(1)), Some(iri("z")), Some(Term::integer(2))]
    );
}

#[test]
fn group_by_having_and_all_seven_aggregates() {
    let idx = sample_index();
    let rows = run(
        &idx,
        "SELECT $this (COUNT(*) AS ?cnt) (COUNT(DISTINCT *) AS ?dcnt) (SUM(?s) AS ?sum) \
         (AVG(?s) AS ?avg) (MIN(?s) AS ?mn) (MAX(?s) AS ?mx) (SAMPLE(?s) AS ?smp) \
         WHERE { $this ex:score ?s } GROUP BY $this HAVING (COUNT(?s) >= 2)",
        &BindingRow::new(),
    );
    assert_eq!(rows.len(), 1);
    let r = &rows[0];
    let avg = Term::Literal {
        value: "15".into(),
        datatype: XSD_DECIMAL.into(),
    };
    assert_eq!(r.get("this"), Some(&iri("a")));
    assert_eq!(r.get("cnt"), Some(&Term::integer(2)));
    assert_eq!(r.get("dcnt"), Some(&Term::integer(2)));
    assert_eq!(r.get("sum"), Some(&Term::integer(30)));
    assert_eq!(r.get("avg"), Some(&avg));
    assert_eq!(r.get("mn"), Some(&Term::integer(10)));
    assert_eq!(r.get("mx"), Some(&Term::integer(20)));
    assert_eq!(r.get("smp"), Some(&Term::integer(10)));
    let rc = run(
        &idx,
        "SELECT $this (GROUP_CONCAT(DISTINCT ?t; SEPARATOR=\",\") AS ?g) WHERE { $this ex:tag ?t } GROUP BY $this",
        &pre("a"),
    );
    assert_eq!(rc[0].get("g"), Some(&Term::string("alpha,beta")));
}

#[test]
fn empty_group_and_count_distinct_star_semantics() {
    let idx = sample_index();
    let re = run(
        &idx,
        "SELECT $this (COUNT(*) AS ?c) (SUM(?v) AS ?s) (AVG(?v) AS ?a) \
         (GROUP_CONCAT(?v) AS ?g) (MIN(?v) AS ?mn) (MAX(?v) AS ?mx) (SAMPLE(?v) AS ?sp) \
         WHERE { $this ex:missing ?v }",
        &pre("a"),
    );
    assert_eq!(re.len(), 1);
    let z = Term::integer(0);
    assert_eq!(
        (re[0].get("c"), re[0].get("s"), re[0].get("a")),
        (Some(&z), Some(&z), Some(&z))
    );
    assert_eq!(re[0].get("g"), Some(&Term::string("")));
    assert!(!re[0].contains_key("mn") && !re[0].contains_key("mx") && !re[0].contains_key("sp"));
    let rg = run(
        &idx,
        "SELECT $this (COUNT(*) AS ?c) WHERE { $this ex:missing ?v } GROUP BY $this",
        &pre("a"),
    );
    assert!(rg.is_empty());
    let rd = run(
        &idx,
        "SELECT $this (COUNT(*) AS ?c) (COUNT(DISTINCT *) AS ?cd) \
         WHERE { { $this ex:score ?s } UNION { $this ex:score ?s } } GROUP BY $this",
        &pre("c"),
    );
    assert_eq!(rd[0].get("c"), Some(&Term::integer(2)));
    assert_eq!(rd[0].get("cd"), Some(&Term::integer(1)));
}
