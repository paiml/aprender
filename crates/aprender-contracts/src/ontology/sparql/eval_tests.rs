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
        lang: None,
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

#[test]
fn conformance_sort_order_casts_nan_and_empty_in() {
    let idx = TripleIndex::from_graph(&Graph::new());
    let mk = |t: Term| BindingRow::from([("v".into(), t)]);
    // 3-cycle falsifier: 2 < 10 < "15"^^xsd:string (no panic, strict total order).
    let rows = vec![
        mk(Term::string("15")),
        mk(Term::integer(10)),
        mk(Term::integer(2)),
    ];
    let mods = SolutionModifiers {
        order_by: vec![OrderCondition {
            expr: Expr::Var("v".into()),
            direction: OrderDirection::Asc,
        }],
        ..SolutionModifiers::default()
    };
    let sorted = apply_modifiers(&idx, rows, &mods, BUDGET).expect("sort");
    let got: Vec<_> = sorted.iter().map(|r| r.get("v").cloned()).collect();
    assert_eq!(
        got,
        vec![
            Some(Term::integer(2)),
            Some(Term::integer(10)),
            Some(Term::string("15")),
        ]
    );

    let q = parse_query(
        "PREFIX xsd: <http://www.w3.org/2001/XMLSchema#> \
         SELECT $this \
         (xsd:boolean(\"hello\") AS ?b_bad) (xsd:boolean(\"1\") AS ?b_one) \
         (xsd:integer(\"1.5\") AS ?i_str) (xsd:integer(\"-.5\"^^xsd:decimal) AS ?i_neg) \
         (xsd:integer(\"1.5e2\"^^xsd:double) AS ?i_sci) (xsd:integer(true) AS ?i_bool) \
         (xsd:decimal(\"1.5e2\"^^xsd:double) AS ?d_sci) \
         (!(\"NaN\"^^xsd:double < 1.0) AS ?nan_not_lt) \
         (?u IN () AS ?in_empty) (?u NOT IN () AS ?not_in_empty) \
         WHERE { }",
    )
    .expect("parse casts");
    let r = &eval_select(&idx, &q, &pre("a"), BUDGET).expect("eval casts")[0];
    assert_eq!(r.get("b_bad"), None);
    assert_eq!(r.get("b_one"), Some(&Term::boolean(true)));
    assert_eq!(r.get("i_str"), None);
    assert_eq!(r.get("i_neg"), Some(&Term::integer(0)));
    assert_eq!(r.get("i_sci"), Some(&Term::integer(150)));
    assert_eq!(r.get("i_bool"), Some(&Term::integer(1)));
    assert_eq!(
        r.get("d_sci"),
        Some(&Term::Literal {
            value: "150".into(),
            datatype: XSD_DECIMAL.into(),
            lang: None,
        })
    );
    assert_eq!(r.get("nan_not_lt"), Some(&Term::boolean(true)));
    assert_eq!(r.get("in_empty"), Some(&Term::boolean(false)));
    assert_eq!(r.get("not_in_empty"), Some(&Term::boolean(true)));
}

#[test]
fn conformance_scoping_unprojected_order_diamond_path_and_builtins() {
    let mut g = Graph::new();
    g.insert(format!("{EX}a"), format!("{EX}p1"), iri("b1"));
    g.insert(format!("{EX}a"), format!("{EX}p1"), iri("b2"));
    g.insert(format!("{EX}b1"), format!("{EX}p2"), iri("d"));
    g.insert(format!("{EX}b2"), format!("{EX}p2"), iri("d"));
    g.insert(format!("{EX}a"), format!("{EX}item"), iri("i1"));
    g.insert(format!("{EX}a"), format!("{EX}item"), iri("i2"));
    g.insert(format!("{EX}i1"), format!("{EX}rank"), Term::integer(2));
    g.insert(format!("{EX}i2"), format!("{EX}rank"), Term::integer(1));
    g.insert(format!("{EX}a"), format!("{EX}mix"), Term::integer(1));
    g.insert(format!("{EX}a"), format!("{EX}mix"), Term::string("1"));
    g.insert_term(Term::blank(0), format!("{EX}k"), Term::blank(5));
    let idx = TripleIndex::from_graph(&g);

    // Diamond sequence path preserves multiplicity (2 paths a->b1->d and a->b2->d).
    let dp = run(
        &idx,
        "SELECT $this ?d WHERE { $this ex:p1/ex:p2 ?d }",
        &pre("a"),
    );
    assert_eq!(dp.len(), 2);

    // Bottom-up scoping: outer ?r does NOT leak into nested GROUP or OPTIONAL BIND.
    let sc = run(
        &idx,
        "SELECT $this ?leaked_g ?leaked_o WHERE { \
         $this ex:item ?it . ?it ex:rank ?r . \
         { BIND(?r AS ?leaked_g) } \
         OPTIONAL { BIND(?r AS ?leaked_o) } }",
        &pre("a"),
    );
    assert_eq!(sc.len(), 2);
    assert!(sc
        .iter()
        .all(|r| !r.contains_key("leaked_g") && !r.contains_key("leaked_o")));

    // Pre-projection ORDER BY unprojected ?r.
    let qo = parse_query(
        "PREFIX ex: <http://ex.org/> SELECT $this ?it WHERE { $this ex:item ?it . ?it ex:rank ?r }",
    )
    .expect("parse order");
    let mods = SolutionModifiers {
        order_by: vec![OrderCondition {
            expr: Expr::Var("r".into()),
            direction: OrderDirection::Asc,
        }],
        ..SolutionModifiers::default()
    };
    let ro = eval_select_with_modifiers(&idx, &qo, &pre("a"), &mods, BUDGET).expect("order");
    assert_eq!(ro[0].get("it"), Some(&iri("i2")));
    assert_eq!(ro[1].get("it"), Some(&iri("i1")));

    // TIMEZONE duration, LANGMATCHES string check, fresh BNODE > Blank(5), GROUP_CONCAT(DISTINCT).
    let qb = parse_query(
        "PREFIX xsd: <http://www.w3.org/2001/XMLSchema#> \
         SELECT $this \
         (TIMEZONE(\"2025-01-01T00:00:00Z\"^^xsd:dateTime) AS ?tz0) \
         (TIMEZONE(\"2025-01-01T00:00:00-05:30\"^^xsd:dateTime) AS ?tz1) \
         (LANGMATCHES(42, \"*\") AS ?lm_bad) \
         (BNODE() AS ?bn) WHERE { }",
    )
    .expect("parse builtins");
    let rb = &eval_select(&idx, &qb, &pre("a"), BUDGET).expect("builtins")[0];
    let dur_dt = "http://www.w3.org/2001/XMLSchema#dayTimeDuration";
    assert_eq!(
        rb.get("tz0"),
        Some(&Term::Literal {
            value: "PT0S".into(),
            datatype: dur_dt.into(),
            lang: None,
        })
    );
    assert_eq!(
        rb.get("tz1"),
        Some(&Term::Literal {
            value: "-PT5H30M".into(),
            datatype: dur_dt.into(),
            lang: None,
        })
    );
    assert_eq!(rb.get("lm_bad"), None);
    assert!(rb
        .get("bn")
        .and_then(Term::as_blank)
        .is_some_and(|id| id > 5));

    let rgc = run(
        &idx,
        "SELECT $this (GROUP_CONCAT(DISTINCT ?m; SEPARATOR=\",\") AS ?gc) WHERE { $this ex:mix ?m } GROUP BY $this",
        &pre("a"),
    );
    assert_eq!(rgc[0].get("gc"), Some(&Term::string("1,1")));
}

#[test]
fn cmp_sparql_term_is_a_strict_total_order_on_mixed_temporal_and_numeric_corpus() {
    use super::eval_algebra::cmp_sparql_term;
    use std::cmp::Ordering;
    let xsd = |v: &str, t: &str| Term::Literal {
        value: v.into(),
        datatype: format!("http://www.w3.org/2001/XMLSchema#{t}"),
        lang: None,
    };
    let corpus = [
        Term::Blank(0),
        iri("a"),
        xsd("NaN", "double"),
        xsd("-0.0", "double"),
        xsd("0.0", "double"),
        xsd("2", "integer"),
        xsd("9", "integer"),
        xsd("10.0", "double"),
        xsd("9007199254740992", "integer"),
        xsd("9007199254740993", "integer"),
        xsd("9007199254740992.0", "double"),
        xsd("10000000000000000000000000000000000000000", "integer"),
        Term::boolean(false),
        Term::boolean(true),
        xsd("2025-01-01T00:00:00+12:00", "dateTime"),
        xsd("2024-12-31T00:00:00-14:00", "dateTime"),
        xsd("2025-01-01T00:00:00+01:00 ", "dateTime"),
        xsd("2025-01-01T00:00:00", "dateTime"),
        xsd("2025-01-01", "date"),
        xsd("2025-01-01+12:00", "date"),
        xsd("2024-12-31-14:00", "date"),
        Term::string("15"),
    ];
    for a in &corpus {
        assert_eq!(cmp_sparql_term(a, a), Ordering::Equal, "reflexive {a:?}");
        for b in &corpus {
            let ab = cmp_sparql_term(a, b);
            assert_eq!(ab, cmp_sparql_term(b, a).reverse(), "antisym {a:?} {b:?}");
            for c in &corpus {
                let bc = cmp_sparql_term(b, c);
                let ac = cmp_sparql_term(a, c);
                if ab == Ordering::Less && bc == Ordering::Less {
                    assert_eq!(ac, Ordering::Less, "3-cycle {a:?} < {b:?} < {c:?}");
                }
            }
        }
    }
}
