use super::*;
use crate::ontology::rdf::{BlankAllocator, Graph, Term, RDF_TYPE, XSD_BOOLEAN, XSD_INTEGER};

fn ex_prefixes() -> BTreeMap<String, String> {
    BTreeMap::from([
        ("ex".into(), "http://example.org/ns#".into()),
        ("xsd".into(), "http://www.w3.org/2001/XMLSchema#".into()),
    ])
}

fn any_uri(s: &str) -> Term {
    Term::typed(s, XSD_ANY_URI)
}

fn iri_term(s: &str) -> TermOrVar {
    TermOrVar::Term(ValueTerm::Iri(s.into()))
}

fn lit_term(value: &str, datatype: &str, lang: Option<&str>) -> TermOrVar {
    TermOrVar::Term(ValueTerm::Literal(Literal {
        value: value.into(),
        datatype: datatype.into(),
        lang: lang.map(Into::into),
    }))
}

#[test]
fn parses_prefix_select_bgp_lists_paths_and_literals() {
    let q = parse_query(
        r#"
        PREFIX ex: <http://example.org/ns#>
        PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>
        SELECT $this ?a ?b WHERE {
          $this a ex:Item ;
                ex:child/ex:label ?a , "ok"@en ;
                ex:count -1 ;
                ex:ratio 0.5 ;
                ex:flag true ;
                ex:at "2026-12-07T00:00:00Z"^^xsd:dateTime ; .
          ?a ?p ?b
        }
        "#,
    )
    .expect("valid query");

    assert_eq!(q.prefixes, ex_prefixes());
    assert_eq!(
        q.projection,
        vec![
            SelectItem::Var("this".into()),
            SelectItem::Var("a".into()),
            SelectItem::Var("b".into()),
        ]
    );
    let Pattern::Bgp(triples) = &q.body[0] else {
        panic!("expected BGP, got {:?}", q.body);
    };
    assert_eq!(q.body.len(), 1);
    assert_eq!(
        triples,
        &vec![
            TriplePattern {
                subject: TermOrVar::Var("this".into()),
                predicate: Predicate::Iri(RDF_TYPE.into()),
                object: iri_term("http://example.org/ns#Item"),
            },
            TriplePattern {
                subject: TermOrVar::Var("this".into()),
                predicate: Predicate::Sequence(vec![
                    "http://example.org/ns#child".into(),
                    "http://example.org/ns#label".into(),
                ]),
                object: TermOrVar::Var("a".into()),
            },
            TriplePattern {
                subject: TermOrVar::Var("this".into()),
                predicate: Predicate::Sequence(vec![
                    "http://example.org/ns#child".into(),
                    "http://example.org/ns#label".into(),
                ]),
                object: lit_term("ok", RDF_LANG_STRING, Some("en")),
            },
            TriplePattern {
                subject: TermOrVar::Var("this".into()),
                predicate: Predicate::Iri("http://example.org/ns#count".into()),
                object: lit_term("-1", XSD_INTEGER, None),
            },
            TriplePattern {
                subject: TermOrVar::Var("this".into()),
                predicate: Predicate::Iri("http://example.org/ns#ratio".into()),
                object: lit_term("0.5", XSD_DECIMAL, None),
            },
            TriplePattern {
                subject: TermOrVar::Var("this".into()),
                predicate: Predicate::Iri("http://example.org/ns#flag".into()),
                object: lit_term("true", XSD_BOOLEAN, None),
            },
            TriplePattern {
                subject: TermOrVar::Var("this".into()),
                predicate: Predicate::Iri("http://example.org/ns#at".into()),
                object: lit_term(
                    "2026-12-07T00:00:00Z",
                    "http://www.w3.org/2001/XMLSchema#dateTime",
                    None,
                ),
            },
            TriplePattern {
                subject: TermOrVar::Var("a".into()),
                predicate: Predicate::Var("p".into()),
                object: TermOrVar::Var("b".into()),
            },
        ]
    );
}

#[test]
fn parses_graph_patterns_precedence_builtins_casts_and_aggregates() {
    let q = parse_query_with_prefixes(
        r#"
        SELECT $this ?out (COUNT(?v) AS ?n) (COUNT(*) AS ?all) (SAMPLE(?v) AS ?s) (MAX(?v) AS ?m) WHERE {
          VALUES ?k { "a" "b" }
          VALUES (?x ?y) { (ex:one 1) (ex:two -2) }
          $this ex:kind ?k ; ex:val ?v .
          OPTIONAL { $this ex:opt ?o }
          { FILTER NOT EXISTS { $this ex:ref ?r . FILTER REGEX(STR(?r), "^[a-z]+$", "i") }
            BIND (IF(!BOUND(?o), COALESCE(?v, 0), ABS(?v - ?o) + ROUND(?v * 2 / 3)) AS ?out) }
          UNION
          { FILTER (EXISTS { $this ex:ok true } && (STR(?v) NOT IN ("x", "y") || ?v IN (1, 2)))
            FILTER (isLiteral(?v) && LANG(?v) = "" && DATATYPE(?v) = xsd:string &&
                    STRLEN(REPLACE(LCASE(STR(?v)), "a", "")) > 0 && !STRENDS(?v, ".tmp") &&
                    ?v != xsd:integer(?v + 1))
            BIND (CONCAT("id:", STR(?v)) AS ?out) }
        }
        GROUP BY $this ?out
        HAVING (COUNT(?v) > 0)
        "#,
        &ex_prefixes(),
    )
    .expect("full v1+v2 query must parse");

    assert_eq!(q.projection.len(), 6);
    assert_eq!(q.group_by.len(), 2);
    assert_eq!(q.having.len(), 1);
    assert!(matches!(q.body[0], Pattern::Values { .. }));
    assert!(matches!(q.body[1], Pattern::Values { .. }));
    assert!(matches!(q.body[2], Pattern::Bgp(_)));
    assert!(matches!(q.body[3], Pattern::Optional(_)));
    assert!(matches!(q.body[4], Pattern::Union(ref branches) if branches.len() == 2));

    // Operator precedence: `||` < `&&` < `=` < `+`/`-` < `*`/`/` < unary `-`/`!`.
    let prec = parse_query("SELECT $this WHERE { FILTER (?a = 1 + 2 * 3 - 4 && !?b || ?c != -5) }")
        .expect("precedence query");
    let Pattern::Filter(expr) = &prec.body[0] else {
        panic!("expected filter");
    };
    let Expr::Binary(BinOp::Or, lhs, rhs) = expr else {
        panic!("expected top-level Or, got {expr:?}");
    };
    assert!(matches!(lhs.as_ref(), Expr::Binary(BinOp::And, _, _)));
    assert!(matches!(
        rhs.as_ref(),
        Expr::Binary(BinOp::NotEq, _, neg) if matches!(neg.as_ref(), Expr::Unary(UnaryOp::Neg, _))
    ));
}

#[test]
fn resolves_sh_prefixes_chaining_cycles_and_duplicate_rules() {
    let mut alloc = BlankAllocator::new();
    let mut scope = alloc.scope();
    let mut g = Graph::new();
    let c = Term::iri("http://example.org/c1");
    let ont_a = Term::iri("http://example.org/ontA");
    let ont_b = Term::iri("http://example.org/ontB");
    let d_ex = scope.fresh();
    let d_xsd = scope.fresh();
    let d_dup_same = scope.fresh();

    g.insert_term(c.clone(), SH_PREFIXES, ont_a.clone());
    g.insert_term(ont_a.clone(), SH_DECLARE, d_ex.clone());
    g.insert_term(d_ex.clone(), SH_PREFIX, Term::string("ex"));
    g.insert_term(d_ex, SH_NAMESPACE, any_uri("http://example.org/ns#"));
    // Cyclic owl:imports A <-> B with idempotent duplicate ex declaration.
    g.insert_term(ont_a.clone(), OWL_IMPORTS, ont_b.clone());
    g.insert_term(ont_b.clone(), OWL_IMPORTS, ont_a);
    g.insert_term(ont_b.clone(), SH_DECLARE, d_xsd.clone());
    g.insert_term(d_xsd.clone(), SH_PREFIX, Term::string("xsd"));
    g.insert_term(
        d_xsd,
        SH_NAMESPACE,
        any_uri("http://www.w3.org/2001/XMLSchema#"),
    );
    g.insert_term(ont_b, SH_DECLARE, d_dup_same.clone());
    g.insert_term(d_dup_same.clone(), SH_PREFIX, Term::string("ex"));
    g.insert_term(d_dup_same, SH_NAMESPACE, any_uri("http://example.org/ns#"));

    let resolved = resolve_sh_prefixes(&g, &c).expect("chained cycle + identical dup ok");
    assert_eq!(resolved, ex_prefixes());

    // Inline PREFIX matching sh:prefixes and shadowing sh:prefixes.
    let q_same = parse_constraint_select(
        &g,
        &c,
        "PREFIX ex: <http://example.org/ns#> SELECT $this WHERE { $this ex:p ?v }",
    )
    .expect("matching inline PREFIX ok");
    assert_eq!(q_same.prefixes["ex"], "http://example.org/ns#");

    let q_override = parse_constraint_select(
        &g,
        &c,
        "PREFIX ex: <http://override.org/#> SELECT $this WHERE { $this ex:p ?v }",
    )
    .expect("inline PREFIX overrides sh:prefixes per SPARQL 1.1");
    assert_eq!(q_override.prefixes["ex"], "http://override.org/#");

    // Conflicting duplicate sh:declare must refuse.
    let d_conflict = scope.fresh();
    g.insert_term(
        Term::iri("http://example.org/ontA"),
        SH_DECLARE,
        d_conflict.clone(),
    );
    g.insert_term(d_conflict.clone(), SH_PREFIX, Term::string("ex"));
    g.insert_term(d_conflict, SH_NAMESPACE, any_uri("http://conflict.org/ns#"));
    assert_eq!(
        resolve_sh_prefixes(&g, &c)
            .expect_err("conflicting duplicate prefix must refuse")
            .kind,
        RefusalKind::DuplicatePrefix
    );
}

#[test]
fn refuses_invalid_sh_prefixes_and_unresolved_imports() {
    let mut alloc = BlankAllocator::new();
    let mut scope = alloc.scope();

    // Unresolved external owl:imports.
    let mut g_imp = Graph::new();
    let c = Term::iri("http://example.org/c");
    let ont = Term::iri("http://example.org/ont");
    g_imp.insert_term(c.clone(), SH_PREFIXES, ont.clone());
    g_imp.insert_term(ont, OWL_IMPORTS, Term::iri("http://external.example/ont"));
    assert_eq!(
        resolve_sh_prefixes(&g_imp, &c)
            .expect_err("external import")
            .kind,
        RefusalKind::UnresolvedImport
    );

    // Non-xsd:anyURI namespace literal.
    let mut g_bad = Graph::new();
    let ont2 = Term::iri("http://example.org/ont2");
    let d = scope.fresh();
    g_bad.insert_term(c.clone(), SH_PREFIXES, ont2.clone());
    g_bad.insert_term(ont2, SH_DECLARE, d.clone());
    g_bad.insert_term(d.clone(), SH_PREFIX, Term::string("ex"));
    g_bad.insert_term(d, SH_NAMESPACE, Term::string("http://example.org/ns#"));
    assert_eq!(
        resolve_sh_prefixes(&g_bad, &c)
            .expect_err("wrong datatype")
            .kind,
        RefusalKind::InvalidPrefixDeclaration
    );
}

#[test]
fn refuses_appendix_a_this_violations_and_unsupported_features() {
    let p = ex_prefixes();
    let cases = [
        (
            "SELECT ?x WHERE { ?x ex:p 1 }",
            RefusalKind::MissingThisProjection,
        ),
        (
            "SELECT $this WHERE { VALUES $this { ex:a ex:b } }",
            RefusalKind::ThisInValues,
        ),
        (
            "SELECT $this WHERE { VALUES (?x ?this) { (1 ex:a) } }",
            RefusalKind::ThisInValues,
        ),
        (
            "SELECT $this WHERE { BIND (1 AS $this) }",
            RefusalKind::ThisRebound,
        ),
        (
            "SELECT (1 AS $this) WHERE { $this ex:p ?v }",
            RefusalKind::ThisRebound,
        ),
        (
            "SELECT $this WHERE { $this ex:p ?v } GROUP BY (?v AS $this)",
            RefusalKind::ThisRebound,
        ),
        (
            "SELECT $this WHERE { { SELECT ?x WHERE { $this ex:p ?x } } }",
            RefusalKind::ThisInSubquery,
        ),
        (
            "SELECT $this WHERE { { SELECT (COUNT(?c) AS ?n) WHERE { ?c a ex:Item } } FILTER (?n != 4) }",
            RefusalKind::SubqueryUnsupported,
        ),
        (
            "SELECT $this WHERE { { SELECT $this WHERE { $this ex:p ?x } } }",
            RefusalKind::SubqueryUnsupported,
        ),
        (
            "SELECT $this WHERE { $this ex:p ?x MINUS { $this ex:q ?x } }",
            RefusalKind::Lex,
        ),
        (
            "SELECT $this WHERE { SERVICE <http://example.org/ep> { $this ex:p ?x } }",
            RefusalKind::Lex,
        ),
        (
            "SELECT $this WHERE { $this unknown:p ?v }",
            RefusalKind::UnresolvedPrefix,
        ),
        (
            "SELECT $this WHERE { $this ex:p+ ?v }",
            RefusalKind::UnsupportedPath,
        ),
        (
            "SELECT $this WHERE { $this ex:p* ?v }",
            RefusalKind::UnsupportedPath,
        ),
        (
            "SELECT $this WHERE { $this ex:p ?v . FILTER (ex:arqFn(?v)) }",
            RefusalKind::UnsupportedFunction,
        ),
        (
            "SELECT $this WHERE { $this ex:p ?v . FILTER (BOUND(1)) }",
            RefusalKind::Syntax,
        ),
        (
            "SELECT $this WHERE { $this ex:p ?v . FILTER (COUNT(?v) > 0) }",
            RefusalKind::Syntax,
        ),
        (
            "SELECT $this WHERE { $this ex:p ?a $this ex:q ?b }",
            RefusalKind::Syntax,
        ),
        (
            "SELECT $this WHERE { \"lit\" ex:p ?v }",
            RefusalKind::Syntax,
        ),
        (
            "SELECT $this WHERE { $this ex:p ?v . FILTER (?v = 1 = 2) }",
            RefusalKind::Syntax,
        ),
        (
            "SELECT $this WHERE { VALUES (?a ?b) { (1) } }",
            RefusalKind::Syntax,
        ),
        (
            "SELECT $this WHERE { OPTIONAL { BIND (1 AS $this) } }",
            RefusalKind::ThisRebound,
        ),
        (
            "SELECT $this WHERE { FILTER EXISTS { VALUES $this { 1 } } }",
            RefusalKind::ThisInValues,
        ),
        (
            "SELECT $this WHERE { { SELECT (?x AS $this) WHERE { ?x ex:p 1 } } }",
            RefusalKind::ThisInSubquery,
        ),
        (
            "SELECT $this $this WHERE { $this ex:p ?v }",
            RefusalKind::Syntax,
        ),
        (
            "SELECT $this WHERE { $this ex:p ?v } ?trailing",
            RefusalKind::Syntax,
        ),
        ("", RefusalKind::Syntax),
    ];

    for (query, expected_kind) in cases {
        let err = parse_query_with_prefixes(query, &p)
            .expect_err(&format!("expected {expected_kind:?} for: {query}"));
        assert_eq!(err.kind, expected_kind, "query: {query}; got: {err}");
        assert!(err.span.is_some(), "expected span for: {query}");
        assert!(
            err.to_string().contains(expected_kind.code()),
            "display `{err}` must name `{}`",
            expected_kind.code()
        );
    }

    // Empty IN () and ungrouped COUNT + HAVING are valid SPARQL 1.1.
    let q_empty_in = parse_query_with_prefixes(
        "SELECT $this (COUNT(?v) AS ?n) WHERE { $this ex:p ?v . FILTER (?v IN ()) } HAVING (COUNT(?v) > 0)",
        &p,
    )
    .expect("empty IN and ungrouped HAVING must parse");
    assert!(q_empty_in.group_by.is_empty());
    assert_eq!(q_empty_in.having.len(), 1);
}

#[test]
fn refuses_deep_nesting_instead_of_overflowing_the_stack() {
    let p = ex_prefixes();
    let n = 10_000;
    let cases = [
        format!(
            "SELECT $this WHERE {{ FILTER {}1{} }}",
            "(".repeat(n),
            ")".repeat(n)
        ),
        format!("SELECT $this WHERE {{ FILTER ({}?x) }}", "!".repeat(n)),
        format!(
            "SELECT $this WHERE {}$this ex:p ?x{}",
            "{".repeat(n),
            "}".repeat(n)
        ),
        format!(
            "SELECT $this WHERE {{ {} $this ex:p ?x {} }}",
            "OPTIONAL {".repeat(n),
            "}".repeat(n)
        ),
        format!(
            "SELECT $this WHERE {{ FILTER EXISTS {}$this ex:p ?x{} }}",
            "{ FILTER EXISTS ".repeat(n),
            "}".repeat(n)
        ),
    ];
    for q in cases {
        let err = parse_query_with_prefixes(&q, &p).expect_err("deep nesting must be refused");
        assert_eq!(err.kind, RefusalKind::TooDeep, "got: {err}");
        assert!(err.span.is_some());
    }
    // Moderate nesting stays valid.
    let ok = format!(
        "SELECT $this WHERE {{ $this ex:p ?x . FILTER {}?x{} }}",
        "(".repeat(20),
        ")".repeat(20)
    );
    parse_query_with_prefixes(&ok, &p).expect("20 nested parens are fine");
}

#[test]
fn refuses_non_absolute_or_malformed_iris() {
    let p = ex_prefixes();
    for q in [
        "SELECT $this WHERE { $this <rel> ?v }",
        "SELECT $this WHERE { $this <#frag> ?v }",
        "PREFIX bad: <not-absolute> SELECT $this WHERE { $this bad:p ?v }",
        "SELECT $this WHERE { $this ex:p ?v . FILTER (?v = <rel>) }",
    ] {
        let err = parse_query_with_prefixes(q, &p).expect_err(q);
        assert_eq!(err.kind, RefusalKind::InvalidIri, "{q}: got {err}");
    }
    for q in [
        "SELECT $this WHERE { $this <urn:a b> ?v }",
        "PREFIX bad: <> SELECT $this WHERE { $this bad:p ?v }",
    ] {
        let err = parse_query_with_prefixes(q, &p).expect_err(q);
        assert_eq!(err.kind, RefusalKind::Lex, "{q}: got {err}");
    }
    // Absolute IRIs of any scheme remain accepted.
    parse_query_with_prefixes("SELECT $this WHERE { $this <urn:x:y> ?v }", &p).expect("urn ok");
    // A malformed pre-declared namespace (space, DEL, or C1 control) is refused when used.
    for bad_ns in ["ex ns", "http://a/\u{7f}", "http://a/\u{85}"] {
        let bad = BTreeMap::from([("ex".to_string(), bad_ns.to_string())]);
        let err = parse_query_with_prefixes("SELECT $this WHERE { $this ex:p ?v }", &bad)
            .expect_err("bad namespace");
        assert_eq!(err.kind, RefusalKind::InvalidIri, "namespace `{bad_ns:?}`");
    }
}

#[test]
fn refuses_malformed_sh_namespace() {
    let mut alloc = BlankAllocator::new();
    let mut scope = alloc.scope();
    let c = Term::iri("http://example.org/c");
    for ns in [
        "not an iri",
        "ex ns",
        "relative/path",
        "",
        "http://a/<b>",
        "http://a/\u{7f}",
        "http://a/\u{85}",
    ] {
        let mut g = Graph::new();
        let ont = Term::iri("http://example.org/ont");
        let d = scope.fresh();
        g.insert_term(c.clone(), SH_PREFIXES, ont.clone());
        g.insert_term(ont, SH_DECLARE, d.clone());
        g.insert_term(d.clone(), SH_PREFIX, Term::string("ex"));
        g.insert_term(d, SH_NAMESPACE, any_uri(ns));
        assert_eq!(
            resolve_sh_prefixes(&g, &c).expect_err(ns).kind,
            RefusalKind::InvalidPrefixDeclaration,
            "namespace `{ns}`"
        );
    }
}

#[test]
fn parses_ask_aggregates_and_extended_builtins() {
    use AggFunc::{Avg, Count, GroupConcat, Max, Min, Sample, Sum};
    let p = ex_prefixes();
    let ask_q = "PREFIX ex: <http://example.org/ns#> ASK WHERE { $this ex:p ?v . FILTER (?v > 0) }";
    let a = parse_ask(ask_q).expect("ask");
    assert_eq!((&a.prefixes["ex"], a.body.len()), (&p["ex"], 2));
    let pa = parse_sparql_with_prefixes("ASK { $this ex:p ?v }", &p).expect("ask");
    assert!(matches!(pa, ParsedQuery::Ask(q) if q.body.len() == 1));
    let ps = parse_sparql("SELECT $this WHERE { $this <urn:p> ?v }").expect("sel");
    assert!(matches!(ps, ParsedQuery::Select(_)));
    let e1 = parse_ask("SELECT $this WHERE { $this <urn:p> ?v }").expect_err("sel");
    let e2 = parse_ask("ASK { <urn:a> <urn:p> 1 } ?x").expect_err("trail");
    assert_eq!((e1.kind, e2.kind), (R::Syntax, R::Syntax));

    let q = parse_query_with_prefixes(
        r#"SELECT $this (COUNT(*) AS ?c0) (COUNT(DISTINCT *) AS ?c1) (SUM(DISTINCT ?v) AS ?su)
           (MIN(?v) AS ?mi) (MAX(?v) AS ?ma) (AVG(?v) AS ?av) (SAMPLE(?v) AS ?sa)
           (GROUP_CONCAT(?v) AS ?g0) (GROUP_CONCAT(DISTINCT ?v; SEPARATOR=",") AS ?g1)
           WHERE { $this ex:v ?v } GROUP BY $this"#,
        &p,
    )
    .expect("all 7 aggregates");
    let mut aggs = Vec::new();
    for item in &q.projection[1..] {
        if let SelectItem::Expr { expr, .. } = item {
            if let Expr::Aggregate {
                func,
                distinct,
                arg,
                separator,
            } = expr
            {
                aggs.push((*func, *distinct, arg.is_some(), separator.as_deref()));
            }
        }
    }
    assert_eq!(aggs.len(), 9);
    let mid: Vec<_> = aggs[3..8].iter().map(|x| x.0).collect();
    assert_eq!(mid, [Min, Max, Avg, Sample, GroupConcat]);
    assert_eq!(aggs[0], (Count, false, false, None));
    assert_eq!(aggs[1], (Count, true, false, None));
    assert_eq!(aggs[2], (Sum, true, true, None));
    assert_eq!(aggs[8], (GroupConcat, true, true, Some(",")));

    let bi = parse_query_with_prefixes(
        r#"SELECT $this WHERE { $this ex:v ?v . FILTER (isIRI(?v) && isURI(?v) && isBLANK(?v) &&
            isNUMERIC(?v) && sameTerm(?v, ?v) && IRI(?v) = URI(?v) && BNODE() != BNODE(?v) &&
            STRDT(?v, xsd:string) = STRLANG(?v, "en") && SUBSTR(?v, 1) = SUBSTR(?v, 1, 3) &&
            UCASE(?v) = ENCODE_FOR_URI(?v) && STRSTARTS(?v, "a") && CONTAINS(?v, "b") &&
            STRBEFORE(?v, "c") = STRAFTER(?v, "d") && LANGMATCHES("en", "*") &&
            CEIL(?v) = FLOOR(?v) && YEAR(?v) + MONTH(?v) + DAY(?v) + HOURS(?v) + MINUTES(?v) +
            SECONDS(?v) > 0 && TIMEZONE(?v) = TZ(?v)) }"#,
        &p,
    )
    .expect("all 28 extended builtins");
    assert_eq!(bi.body.len(), 2);

    for bad in [
        "ASK { $this ex:p ?v }",
        "SELECT $this (SUM(*) AS ?s) WHERE { $this ex:v ?v }",
        r#"SELECT $this (SUM(?v; SEPARATOR=",") AS ?s) WHERE { $this ex:v ?v }"#,
        "SELECT $this (GROUP_CONCAT(?v; SEPARATOR=1) AS ?s) WHERE { $this ex:v ?v }",
        "SELECT $this WHERE { $this ex:v ?v . FILTER (BNODE(1, 2)) }",
        "SELECT $this WHERE { $this ex:v ?v . FILTER (SUBSTR(?v)) }",
    ] {
        let err = parse_query_with_prefixes(bad, &p).expect_err(bad);
        assert_eq!(err.kind, RefusalKind::Syntax);
    }
}

#[test]
fn parses_parenthesized_sequence_paths() {
    let p = ex_prefixes();
    let q = parse_query_with_prefixes(
        r#"
        SELECT $this ?a ?b ?c WHERE {
          $this (<http://example.org/ns#p>/<http://example.org/ns#q>) ?a ;
                ((ex:x/ex:y)/ex:z) ?b ;
                (ex:single) ?c ;
                (a/ex:label) "ok" .
        }
        "#,
        &p,
    )
    .expect("parenthesized sequence paths must parse");

    let Pattern::Bgp(triples) = &q.body[0] else {
        panic!("expected BGP");
    };
    assert_eq!(triples.len(), 4);
    assert_eq!(
        triples[0].predicate,
        Predicate::Sequence(vec![
            "http://example.org/ns#p".into(),
            "http://example.org/ns#q".into(),
        ])
    );
    assert_eq!(
        triples[1].predicate,
        Predicate::Sequence(vec![
            "http://example.org/ns#x".into(),
            "http://example.org/ns#y".into(),
            "http://example.org/ns#z".into(),
        ])
    );
    assert_eq!(
        triples[2].predicate,
        Predicate::Iri("http://example.org/ns#single".into())
    );
    assert_eq!(
        triples[3].predicate,
        Predicate::Sequence(vec![RDF_TYPE.into(), "http://example.org/ns#label".into()])
    );

    for (src, want) in [
        (
            "SELECT $this WHERE { $this (ex:p/ex:q)* ?v }",
            RefusalKind::UnsupportedPath,
        ),
        (
            "SELECT $this WHERE { $this (ex:p)+ ?v }",
            RefusalKind::UnsupportedPath,
        ),
        ("SELECT $this WHERE { $this () ?v }", RefusalKind::Syntax),
        ("SELECT $this WHERE { $this (?p) ?v }", RefusalKind::Syntax),
        (
            "SELECT $this WHERE { $this (ex:p/ex:q ?v }",
            RefusalKind::Syntax,
        ),
    ] {
        let err = parse_query_with_prefixes(src, &p).expect_err(src);
        assert_eq!(err.kind, want, "{src}");
    }

    let open = "(".repeat(140);
    let close = ")".repeat(140);
    let deep = format!("SELECT $this WHERE {{ $this {open}ex:p{close} ?v }}");
    let err = parse_query_with_prefixes(&deep, &p).expect_err("deep path parens");
    assert_eq!(err.kind, RefusalKind::TooDeep);
}
