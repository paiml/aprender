//! PVSHACL-002 Phase 0 PR-1 — Security, DoS, and W3C SHACL 1.0 Soundness Regression Suite.

use std::collections::{BTreeMap, BTreeSet};

use provable_contracts::ontology::index::TripleIndex;
use provable_contracts::ontology::path::{eval_path, parse_property_path, PathError, PropertyPath};
use provable_contracts::ontology::rdf::{is_valid_iri_syntax, BlankAllocator, Graph, Term};
use provable_contracts::ontology::shacl_bridge::validate_rdf_shapes;
use provable_contracts::ontology::shacl_core_eval::CoreEvalError;
use provable_contracts::ontology::shacl_parse_rdf::{parse_rdf_shapes, RdfShapeParseError};
use provable_contracts::ontology::shacl_sparql_eval::validate_shacl_full;
use provable_contracts::ontology::sparql::check::{
    check_sparql_source, SafetyViolationKind, EXIT_MALFORMED, EXIT_REFUSED,
};
use provable_contracts::ontology::sparql::eval::eval_select;
use provable_contracts::ontology::sparql::expr::{
    concat, iri_fn, replace, MAX_STRING_RESULT_BYTES,
};
use provable_contracts::ontology::sparql::parse::{parse_sparql_with_prefixes, ParsedQuery};
use provable_contracts::ontology::turtle_parse::{self, Source, Texts};

fn parse_ttl(src: &str) -> TripleIndex {
    let mut blanks = BlankAllocator::new();
    let g = turtle_parse::read(
        src,
        "test.ttl",
        Source::Turtle(None),
        Texts::Any,
        &mut blanks,
    )
    .expect("valid turtle fixture");
    TripleIndex::from_graph(&g)
}

#[test]
fn term_ord_matches_cmp_canonical_and_try_insert_triple_never_panics() {
    let terms = [
        Term::blank(0),
        Term::blank(7),
        Term::iri("urn:a"),
        Term::iri("urn:b"),
        Term::string("a"),
        Term::integer(1),
    ];
    for a in &terms {
        for b in &terms {
            assert_eq!(a.cmp(b), a.cmp_canonical(b), "{a:?} vs {b:?}");
        }
    }
    let mut g = Graph::new();
    assert!(g
        .try_insert_triple(Term::string("lit"), Term::iri("urn:p"), Term::iri("urn:o"))
        .is_err());
    assert!(g
        .try_insert_triple(Term::iri("urn:s"), Term::blank(1), Term::iri("urn:o"))
        .is_err());
    assert!(g
        .try_insert_triple(
            Term::iri("urn:s> <urn:evil"),
            Term::iri("urn:p"),
            Term::iri("urn:o")
        )
        .is_err());
    assert_eq!(
        g.try_insert_triple(Term::iri("urn:s"), Term::iri("urn:p"), Term::iri("urn:o")),
        Ok(true)
    );
    assert_eq!(
        g.try_insert_triple(Term::iri("urn:s"), Term::iri("urn:p"), Term::iri("urn:o")),
        Ok(false)
    );
}

#[test]
fn triple_index_precomputes_max_blank_id() {
    let mut g = Graph::new();
    assert_eq!(TripleIndex::from_graph(&g).max_blank_id(), None);
    g.insert_term(Term::blank(4), "urn:p", Term::blank(19));
    g.insert("urn:s", "urn:p", Term::iri("urn:o"));
    assert_eq!(TripleIndex::from_graph(&g).max_blank_id(), Some(19));
}

#[test]
fn sparql_iri_strlang_and_concat_block_injection_and_oom() {
    assert_eq!(
        iri_fn(&Term::string("urn:ok:1")),
        Some(Term::iri("urn:ok:1"))
    );
    assert_eq!(iri_fn(&Term::string("urn:bad> <urn:evil")), None);
    assert_eq!(iri_fn(&Term::string("urn:bad\nline")), None);
    assert_eq!(iri_fn(&Term::string("no_scheme")), None);

    let big = Term::string("a".repeat(MAX_STRING_RESULT_BYTES / 2 + 1));
    assert_eq!(concat(&[&big, &big]), None);

    // STRLANG injection via malformed language tag must evaluate to None (no binding).
    let idx = parse_ttl("@prefix ex: <http://example.org/> . ex:s ex:p \"hello\" .");
    let pfx = BTreeMap::from([("ex".into(), "http://example.org/".into())]);
    let ParsedQuery::Select(q) = parse_sparql_with_prefixes(
        "SELECT $this ?x WHERE { $this ex:p ?v . BIND(STRLANG(?v, \"en .\\n<http://example.org/evil> <http://example.org/p> <http://example.org/o>\") AS ?x) }",
        &pfx,
    )
    .expect("parse") else {
        panic!("expected SELECT");
    };
    let mut pre = BTreeMap::new();
    pre.insert("this".into(), Term::iri("http://example.org/s"));
    let rows = eval_select(&idx, &q, &pre, 1_000).expect("eval");
    assert_eq!(rows.len(), 1);
    assert!(
        !rows[0].contains_key("x"),
        "malformed BCP-47 tag must be rejected"
    );
}

#[test]
fn sparql_aggregates_preserve_prebound_this_and_reject_sample_and_dynamic_regex() {
    let pfx = BTreeMap::from([("ex".into(), "http://example.org/".into())]);
    let pre = BTreeSet::new();

    // GROUP BY omitting projected $this must be statically refused (exit 3).
    let err = check_sparql_source(
        "SELECT $this (COUNT(?v) AS ?c) WHERE { $this ex:p ?v } GROUP BY ?v",
        &pfx,
        &pre,
    )
    .expect_err("GROUP BY dropping $this must fail");
    assert_eq!(err.exit_code, EXIT_REFUSED);
    assert!(err
        .diagnostics
        .iter()
        .any(|d| d.kind == SafetyViolationKind::DropsPrebound));

    // SAMPLE aggregate must be statically refused (exit 3) for determinism.
    let err = check_sparql_source(
        "SELECT $this (SAMPLE(?v) AS ?s) WHERE { $this ex:p ?v } GROUP BY $this",
        &pfx,
        &pre,
    )
    .expect_err("SAMPLE must be refused");
    assert_eq!(err.exit_code, EXIT_REFUSED);

    // Dynamic (non-literal, non-prebound) REGEX pattern must be refused (exit 3).
    let err = check_sparql_source(
        "SELECT $this WHERE { $this ex:p ?v ; ex:pat ?p . FILTER(REGEX(?v, ?p)) }",
        &pfx,
        &pre,
    )
    .expect_err("dynamic REGEX must be refused");
    assert_eq!(err.exit_code, EXIT_REFUSED);

    // Ungrouped aggregate preserves pre-bound $this at runtime.
    let idx = parse_ttl("@prefix ex: <http://example.org/> . ex:a ex:p 1, 2 .");
    let ParsedQuery::Select(q) = parse_sparql_with_prefixes(
        "SELECT $this (COUNT(?v) AS ?c) WHERE { $this ex:p ?v }",
        &pfx,
    )
    .expect("parse") else {
        panic!("expected SELECT");
    };
    let mut bind = BTreeMap::new();
    bind.insert("this".into(), Term::iri("http://example.org/a"));
    let rows = eval_select(&idx, &q, &bind, 1_000).expect("eval");
    assert_eq!(rows.len(), 1);
    assert_eq!(
        rows[0].get("this"),
        Some(&Term::iri("http://example.org/a"))
    );
    assert_eq!(rows[0].get("c"), Some(&Term::integer(2)));
}

#[test]
fn shacl_parse_refuses_unknown_predicates_and_enforces_strict_deactivated_true() {
    let bad_shapes = parse_ttl(
        "@prefix sh: <http://www.w3.org/ns/shacl#> .
         @prefix ex: <http://example.org/> .
         ex:S a sh:NodeShape ; sh:targetClass ex:C ; sh:minCunt 1 .",
    );
    let err = parse_rdf_shapes(&bad_shapes).expect_err("typo sh:minCunt must fail closed");
    assert!(matches!(err, RdfShapeParseError::Unsupported(_)));

    // W3C §2.1.5: sh:deactivated "1"^^xsd:boolean does NOT deactivate a shape.
    let shapes_one = parse_ttl(
        "@prefix sh: <http://www.w3.org/ns/shacl#> .
         @prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
         @prefix ex: <http://example.org/> .
         ex:S a sh:NodeShape ;
              sh:targetClass ex:C ;
              sh:deactivated \"1\"^^xsd:boolean ;
              sh:property [ sh:path ex:p ; sh:minCount 1 ] .",
    );
    let data = parse_ttl("@prefix ex: <http://example.org/> . ex:a a ex:C .");
    let report = validate_shacl_full(&data, &shapes_one).expect("validate");
    assert!(
        !report.conforms(),
        "\"1\"^^xsd:boolean must NOT deactivate shape"
    );
}

#[test]
fn diamond_property_path_hits_ast_node_cap_without_oom() {
    let mut g = Graph::new();
    let mut alloc = BlankAllocator::new();
    let mut cur = Term::iri("http://example.org/leaf");
    // Build a 15-level binary diamond of sh:alternativePath (2^15 = 32768 > MAX_PATH_AST_NODES=4096).
    for _ in 0..15 {
        let cell1 = alloc.fresh();
        let cell2 = alloc.fresh();
        let alt = alloc.fresh();
        g.insert_term(
            cell1.clone(),
            "http://www.w3.org/1999/02/22-rdf-syntax-ns#first",
            cur.clone(),
        );
        g.insert_term(
            cell1.clone(),
            "http://www.w3.org/1999/02/22-rdf-syntax-ns#rest",
            cell2.clone(),
        );
        g.insert_term(
            cell2.clone(),
            "http://www.w3.org/1999/02/22-rdf-syntax-ns#first",
            cur,
        );
        g.insert_term(
            cell2,
            "http://www.w3.org/1999/02/22-rdf-syntax-ns#rest",
            Term::iri("http://www.w3.org/1999/02/22-rdf-syntax-ns#nil"),
        );
        g.insert_term(
            alt.clone(),
            "http://www.w3.org/ns/shacl#alternativePath",
            cell1,
        );
        cur = alt;
    }
    let idx = TripleIndex::from_graph(&g);
    let err = parse_property_path(&idx, &cur).expect_err("diamond path must hit AST cap");
    assert!(matches!(err, PathError::MalformedPath(_)));
}

#[test]
fn validate_shacl_full_refused_exit_3_dominates_malformed_exit_2() {
    // Shape 1 has an invalid regex (Core Malformed, exit 2),
    // Shape 2 has a forbidden SPARQL SAMPLE (Refused, exit 3).
    // Prechecking SPARQL before Core ensures exit 3 dominates exit 2.
    let shapes = parse_ttl(
        "@prefix sh: <http://www.w3.org/ns/shacl#> .
         @prefix ex: <http://example.org/> .
         ex:S1 a sh:NodeShape ;
               sh:targetClass ex:C ;
               sh:property [ sh:path ex:p ; sh:pattern \"[unclosed\" ] .
         ex:S2 a sh:NodeShape ;
               sh:targetClass ex:C ;
               sh:sparql [ sh:select \"SELECT $this (SAMPLE(?v) AS ?x) WHERE { $this <http://example.org/p> ?v } GROUP BY $this\" ] .",
    );
    let data = parse_ttl("@prefix ex: <http://example.org/> . ex:a a ex:C ; ex:p \"ok\" .");
    let err = validate_shacl_full(&data, &shapes).expect_err("must refuse");
    assert_eq!(err.exit_code(), EXIT_REFUSED);

    // SPARQL Malformed(2) on ex:S1 MUST NOT mask SPARQL Refused(3) on ex:S2.
    let shapes_two_sparql = parse_ttl(
        "@prefix sh: <http://www.w3.org/ns/shacl#> .
         @prefix ex: <http://example.org/> .
         ex:S1 a sh:NodeShape ;
               sh:targetClass ex:C ;
               sh:sparql [ sh:select \"SELECT $this WHERE { BROKEN SYNTAX\" ] .
         ex:S2 a sh:NodeShape ;
               sh:targetClass ex:C ;
               sh:sparql [ sh:select \"SELECT $this (SAMPLE(?v) AS ?x) WHERE { $this <http://example.org/p> ?v } GROUP BY $this\" ] .",
    );
    let err2 = validate_shacl_full(&data, &shapes_two_sparql).expect_err("must refuse");
    assert_eq!(err2.exit_code(), EXIT_REFUSED);
}

#[test]
fn group_by_preserves_prebound_params_and_accepts_parenthesized_this() {
    let data = parse_ttl("@prefix ex: <http://example.org/> . ex:a a ex:C ; ex:p \"x\" .");
    // Component with GROUP BY $this HAVING (COUNT(?v) < $minItems) must NOT drop $minItems.
    let shapes = parse_ttl(
        "@prefix sh: <http://www.w3.org/ns/shacl#> .
         @prefix ex: <http://example.org/> .
         ex:MinItemsComponent a sh:ConstraintComponent ;
             sh:parameter [ sh:path ex:minItems ] ;
             sh:validator [
                 a sh:SPARQLSelectValidator ;
                 sh:select \"SELECT $this WHERE { $this <http://example.org/p> ?v } GROUP BY $this HAVING (COUNT(?v) < $minItems)\" ;
             ] .
         ex:S a sh:NodeShape ; sh:targetClass ex:C ; ex:minItems 2 .",
    );
    let report = validate_shacl_full(&data, &shapes).expect("validate component");
    assert!(
        !report.conforms(),
        "HAVING (COUNT(?v) < $minItems) must fire violation when count=1 < minItems=2"
    );

    // Valid SPARQL 1.1 GROUP BY (?this) must NOT be falsely rejected as DropsPrebound.
    let shapes_paren = parse_ttl(
        "@prefix sh: <http://www.w3.org/ns/shacl#> .
         @prefix ex: <http://example.org/> .
         ex:S a sh:NodeShape ;
              sh:targetClass ex:C ;
              sh:sparql [ sh:select \"SELECT $this (COUNT(?v) AS ?c) WHERE { $this <http://example.org/p> ?v } GROUP BY (?this)\" ] .",
    );
    let report_paren = validate_shacl_full(&data, &shapes_paren).expect("GROUP BY (?this) valid");
    assert!(!report_paren.conforms());
}

#[test]
fn replace_encode_uri_group_concat_and_literal_insertion_block_dos_and_injection() {
    // REPLACE expansion bomb must return None without OOM.
    let big = "a".repeat(20_000);
    let bomb = replace(
        &Term::string(&big),
        &Term::string("a"),
        &Term::string("b".repeat(100)),
        None,
    );
    assert!(bomb.is_none(), "REPLACE expansion bomb must abort cleanly");

    // Backreference expansion bomb ($0 repeated).
    let backref_bomb = replace(
        &Term::string("x".repeat(5_000)),
        &Term::string("x+"),
        &Term::string("$0".repeat(20)),
        None,
    );
    assert!(
        backref_bomb.is_none(),
        "REPLACE $0 backreference bomb must abort cleanly"
    );

    // IRI syntax rejects C1 control, empty post-scheme, invalid %, and multiple #.
    assert!(!is_valid_iri_syntax("http:"));
    assert!(!is_valid_iri_syntax("http://example.org/\u{009B}x"));
    assert!(!is_valid_iri_syntax("http://example.org/%ZZ"));
    assert!(!is_valid_iri_syntax("http://example.org/a#b#c"));
    assert!(is_valid_iri_syntax("http://example.org/a%20b#frag"));

    // Graph::try_insert_triple rejects crafted literal datatype and language tags.
    let mut g = Graph::new();
    let bad_dt = Term::typed("v", "urn:dt> .\n<urn:evil> <urn:p> <urn:o");
    assert!(g
        .try_insert_triple(Term::iri("urn:s"), Term::iri("urn:p"), bad_dt)
        .is_err());
    let bad_lang = Term::Literal {
        value: "hi".into(),
        datatype: "http://www.w3.org/1999/02/22-rdf-syntax-ns#langString".into(),
        lang: Some("en .\n<urn:e> <urn:p> <urn:o>".into()),
    };
    assert!(g
        .try_insert_triple(Term::iri("urn:s"), Term::iri("urn:p"), bad_lang)
        .is_err());
    let wrong_dt_lang = Term::Literal {
        value: "hi".into(),
        datatype: "http://www.w3.org/2001/XMLSchema#string".into(),
        lang: Some("en".into()),
    };
    assert!(g
        .try_insert_triple(Term::iri("urn:s"), Term::iri("urn:p"), wrong_dt_lang)
        .is_err());

    // Non-vacuous STRDT IRI rejection: pass an invalid Term::Iri (not a string literal) via pre-binding.
    let empty_idx = TripleIndex::from_graph(&Graph::new());
    let q_strdt = "SELECT $this WHERE { BIND(STRDT(\"v\", $badDt) AS ?x) FILTER(BOUND(?x)) }";
    let ParsedQuery::Select(parsed_strdt) =
        parse_sparql_with_prefixes(q_strdt, &BTreeMap::new()).expect("parse STRDT")
    else {
        panic!("expected SELECT");
    };
    let pre_bad_dt = BTreeMap::from([
        ("this".into(), Term::iri("http://example.org/a")),
        ("badDt".into(), Term::iri("http://bad>iri")),
    ]);
    assert!(eval_select(&empty_idx, &parsed_strdt, &pre_bad_dt, 10_000)
        .expect("eval STRDT invalid IRI")
        .is_empty());
    // Positive control: valid Term::Iri succeeds in STRDT.
    let pre_good_dt = BTreeMap::from([
        ("this".into(), Term::iri("http://example.org/a")),
        ("badDt".into(), Term::iri("http://example.org/customDt")),
    ]);
    assert_eq!(
        eval_select(&empty_idx, &parsed_strdt, &pre_good_dt, 10_000)
            .expect("eval STRDT valid IRI")
            .len(),
        1
    );

    // ENCODE_FOR_URI byte cap (30 KiB spaces -> 90 KiB > 64 KiB -> unbound).
    let q_enc = "SELECT $this WHERE { BIND(ENCODE_FOR_URI($big) AS ?x) FILTER(BOUND(?x)) }";
    let ParsedQuery::Select(parsed_enc) =
        parse_sparql_with_prefixes(q_enc, &BTreeMap::new()).expect("parse ENCODE_FOR_URI")
    else {
        panic!("expected SELECT");
    };
    let pre_big = BTreeMap::from([
        ("this".into(), Term::iri("http://example.org/a")),
        ("big".into(), Term::string(" ".repeat(30_000))),
    ]);
    assert!(eval_select(&empty_idx, &parsed_enc, &pre_big, 10_000)
        .expect("eval ENCODE_FOR_URI cap")
        .is_empty());

    // GROUP_CONCAT canonical sort AND byte cap (> 64 KiB -> unbound).
    let pre = BTreeMap::from([("this".into(), Term::iri("http://example.org/a"))]);
    let data_gc = parse_ttl(
        "@prefix ex: <http://example.org/> .
         ex:a ex:p \"zebra\", \"alpha\", \"mid\" .",
    );
    let q_gc = "SELECT $this (GROUP_CONCAT(?v; SEPARATOR=\",\") AS ?joined) WHERE { $this <http://example.org/p> ?v }";
    let ParsedQuery::Select(parsed_gc) =
        parse_sparql_with_prefixes(q_gc, &BTreeMap::new()).expect("parse GROUP_CONCAT")
    else {
        panic!("expected SELECT");
    };
    let rows_gc = eval_select(&data_gc, &parsed_gc, &pre, 10_000).expect("eval");
    assert_eq!(
        rows_gc[0].get("joined"),
        Some(&Term::string("alpha,mid,zebra"))
    );
    let mut big_gc_g = Graph::new();
    for idx in 0..8 {
        big_gc_g.insert_term(
            Term::iri("http://example.org/a"),
            "http://example.org/p",
            Term::string(format!("{idx}:{}", "z".repeat(10_000))),
        );
    }
    let big_gc_idx = TripleIndex::from_graph(&big_gc_g);
    let rows_big_gc = eval_select(&big_gc_idx, &parsed_gc, &pre, 10_000).expect("eval big gc");
    assert_eq!(
        rows_big_gc[0].get("joined"),
        None,
        "GROUP_CONCAT > 64 KiB must return unbound"
    );
}

#[test]
fn dynamic_this_regex_bad_flags_and_unsupported_shacl_predicates_refuse() {
    let data = parse_ttl("@prefix ex: <http://example.org/> . ex:a a ex:C ; ex:p \"abc\" .");

    // $this used as regex pattern MUST be refused (data-graph attacker control).
    let q_this_re =
        "SELECT $this WHERE { $this <http://example.org/p> ?v FILTER(REGEX(?v, $this)) }";
    let bound_this = BTreeSet::from(["this".to_string()]);
    let err = check_sparql_source(q_this_re, &BTreeMap::new(), &bound_this)
        .expect_err("must refuse $this regex");
    assert_eq!(err.exit_code, EXIT_REFUSED);

    // Invalid literal flags MUST be caught even when pattern is a pre-bound component parameter.
    let bound_pat = BTreeSet::from(["this".to_string(), "pat".to_string()]);
    let q_bad_flag =
        "SELECT $this WHERE { $this <http://example.org/p> ?v FILTER(REGEX(?v, $pat, \"z\")) }";
    assert!(check_sparql_source(q_bad_flag, &BTreeMap::new(), &bound_pat).is_err());

    // sh:entailment and sh:shapesGraph MUST be refused with EXIT_REFUSED (3).
    let shapes_ent = parse_ttl(
        "@prefix sh: <http://www.w3.org/ns/shacl#> .
         @prefix ex: <http://example.org/> .
         ex:G sh:entailment <http://www.w3.org/ns/entailment/RDFS> .
         ex:S a sh:NodeShape ; sh:targetClass ex:C .",
    );
    let err_ent = validate_shacl_full(&data, &shapes_ent).expect_err("must refuse sh:entailment");
    assert_eq!(err_ent.exit_code(), EXIT_REFUSED);

    let shapes_sg = parse_ttl(
        "@prefix sh: <http://www.w3.org/ns/shacl#> .
         @prefix ex: <http://example.org/> .
         ex:D sh:shapesGraph ex:Other .
         ex:S a sh:NodeShape ; sh:targetClass ex:C .",
    );
    let err_sg = validate_shacl_full(&data, &shapes_sg).expect_err("must refuse sh:shapesGraph");
    assert_eq!(err_sg.exit_code(), EXIT_REFUSED);
}

#[test]
fn unsupported_xsd_datatype_refuses_even_under_sh_not() {
    // Build the data graph directly so we exercise shacl_core_eval::datatype_ok on xsd:gYear.
    let mut g = Graph::new();
    g.insert_term(
        Term::iri("http://example.org/a"),
        "http://www.w3.org/1999/02/22-rdf-syntax-ns#type",
        Term::iri("http://example.org/C"),
    );
    g.insert_term(
        Term::iri("http://example.org/a"),
        "http://example.org/yr",
        Term::typed("2026", "http://www.w3.org/2001/XMLSchema#gYear"),
    );
    let data = TripleIndex::from_graph(&g);
    // Direct unsupported xsd:gYear must Refuse (exit 3), not false-Violation (exit 1).
    let shapes_direct = parse_ttl(
        "@prefix sh: <http://www.w3.org/ns/shacl#> .
         @prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
         @prefix ex: <http://example.org/> .
         ex:S a sh:NodeShape ; sh:targetClass ex:C ;
              sh:property [ sh:path ex:yr ; sh:datatype xsd:gYear ] .",
    );
    let err_direct = validate_shacl_full(&data, &shapes_direct).expect_err("must refuse xsd:gYear");
    assert_eq!(err_direct.exit_code(), EXIT_REFUSED);

    // Negated under sh:not MUST ALSO Refuse (exit 3) — never fail open!
    let shapes_not = parse_ttl(
        "@prefix sh: <http://www.w3.org/ns/shacl#> .
         @prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
         @prefix ex: <http://example.org/> .
         ex:S a sh:NodeShape ; sh:targetClass ex:C ;
              sh:not [ sh:property [ sh:path ex:yr ; sh:datatype xsd:gYear ] ] .",
    );
    let err_not =
        validate_shacl_full(&data, &shapes_not).expect_err("sh:not must refuse xsd:gYear");
    assert_eq!(err_not.exit_code(), EXIT_REFUSED);

    // Core Malformed(2) (InvalidRegex) on ex:S1 must NOT mask Core Refused(3) (xsd:gYear) on ex:S2.
    let shapes_core_dom = parse_ttl(
        "@prefix sh: <http://www.w3.org/ns/shacl#> .
         @prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
         @prefix ex: <http://example.org/> .
         ex:S1 a sh:NodeShape ; sh:targetClass ex:C ;
               sh:property [ sh:path ex:yr ; sh:pattern \"[unclosed\" ] .
         ex:S2 a sh:NodeShape ; sh:targetClass ex:C ;
               sh:property [ sh:path ex:yr ; sh:datatype xsd:gYear ] .",
    );
    let err_dom = validate_shacl_full(&data, &shapes_core_dom)
        .expect_err("Core Refused must dominate Malformed");
    assert_eq!(err_dom.exit_code(), EXIT_REFUSED);
}

#[test]
fn hash_join_optional_and_component_validation_edge_cases() {
    // Deterministic hash join with OPTIONAL unbound variables.
    let data = parse_ttl(
        "@prefix ex: <http://example.org/> .
         ex:a ex:p ex:x ; ex:q \"1\" .
         ex:b ex:p ex:y .
         ex:x ex:r \"rx\" .
         ex:y ex:r \"ry\" .",
    );
    let q = "SELECT $this ?s ?r ?q WHERE { ?s <http://example.org/p> ?o . OPTIONAL { ?s <http://example.org/q> ?q } ?o <http://example.org/r> ?r }";
    let ParsedQuery::Select(parsed) =
        parse_sparql_with_prefixes(q, &BTreeMap::new()).expect("parse join+optional")
    else {
        panic!("expected SELECT");
    };
    let pre_join = BTreeMap::from([("this".into(), Term::iri("http://example.org/root"))]);
    let rows = eval_select(&data, &parsed, &pre_join, 10_000).expect("eval");
    assert_eq!(rows.len(), 2);
    let by_s: BTreeMap<Term, (Option<Term>, Option<Term>)> = rows
        .into_iter()
        .map(|r| {
            (
                r.get("s").expect("?s").clone(),
                (r.get("r").cloned(), r.get("q").cloned()),
            )
        })
        .collect();
    assert_eq!(
        by_s.get(&Term::iri("http://example.org/a")),
        Some(&(Some(Term::string("rx")), Some(Term::string("1"))))
    );
    assert_eq!(
        by_s.get(&Term::iri("http://example.org/b")),
        Some(&(Some(Term::string("ry")), None))
    );

    // Zero-validator sh:ConstraintComponent and non-IRI sh:targetSubjectsOf refuse/fail.
    let zero_val = parse_ttl(
        "@prefix sh: <http://www.w3.org/ns/shacl#> .
         @prefix ex: <http://example.org/> .
         ex:EmptyComp a sh:ConstraintComponent ; sh:parameter [ sh:path ex:p ] .",
    );
    assert!(parse_rdf_shapes(&zero_val).is_err());

    let bad_tso = parse_ttl(
        "@prefix sh: <http://www.w3.org/ns/shacl#> .
         @prefix ex: <http://example.org/> .
         ex:S a sh:NodeShape ; sh:targetSubjectsOf \"not-an-iri\" .",
    );
    assert!(parse_rdf_shapes(&bad_tso).is_err());

    let bad_too = parse_ttl(
        "@prefix sh: <http://www.w3.org/ns/shacl#> .
         @prefix ex: <http://example.org/> .
         ex:S a sh:NodeShape ; sh:targetObjectsOf \"not-an-iri\" .",
    );
    assert!(parse_rdf_shapes(&bad_too).is_err());

    // $value dynamic regex refusal (ASK validator).
    let bound_val = BTreeSet::from(["this".to_string(), "value".to_string()]);
    let q_val_re = "ASK { FILTER(REGEX($this, $value)) }";
    let err_val = check_sparql_source(q_val_re, &BTreeMap::new(), &bound_val)
        .expect_err("must refuse $value regex");
    assert_eq!(err_val.exit_code, EXIT_REFUSED);

    // shacl_bridge::validate_rdf_shapes preserves CoreEvalError::Unsupported on sh:entailment.
    let shapes_ent = parse_ttl(
        "@prefix sh: <http://www.w3.org/ns/shacl#> .
         @prefix ex: <http://example.org/> .
         ex:G sh:entailment <http://www.w3.org/ns/entailment/RDFS> .
         ex:S a sh:NodeShape ; sh:targetClass ex:C .",
    );
    let bridge_err =
        validate_rdf_shapes(&data, &shapes_ent).expect_err("bridge must return Unsupported");
    assert!(matches!(bridge_err, CoreEvalError::Unsupported(_)));
}

#[test]
fn component_regex_static_validation_optional_param_rebind_and_runtime_dominance() {
    let data = parse_ttl("@prefix ex: <http://example.org/> . ex:a a ex:C ; ex:p \"abc\" .");

    // Pre-bound component $pat with invalid regex must FAIL CLOSED (exit 2), NOT fail open under !REGEX.
    let bad_comp_pat = parse_ttl(
        "@prefix sh: <http://www.w3.org/ns/shacl#> .
         @prefix ex: <http://example.org/> .
         ex:RegexComp a sh:ConstraintComponent ;
             sh:parameter [ sh:path ex:pat ] ;
             sh:validator [
                 a sh:SPARQLSelectValidator ;
                 sh:select \"SELECT $this WHERE { $this <http://example.org/p> ?v FILTER(!REGEX(?v, $pat)) }\" ;
             ] .
         ex:S a sh:NodeShape ; sh:targetClass ex:C ; ex:pat \"[unclosed\" .",
    );
    let err_pat =
        validate_shacl_full(&data, &bad_comp_pat).expect_err("bad component $pat must fail closed");
    assert_eq!(err_pat.exit_code(), EXIT_MALFORMED);

    // Optional component parameter omitted on shape MUST still reject BIND rebinding (exit 3).
    let opt_rebind = parse_ttl(
        "@prefix sh: <http://www.w3.org/ns/shacl#> .
         @prefix ex: <http://example.org/> .
         ex:OptComp a sh:ConstraintComponent ;
             sh:parameter [ sh:path ex:req ] ;
             sh:parameter [ sh:path ex:opt ; sh:optional true ] ;
             sh:validator [
                 a sh:SPARQLSelectValidator ;
                 sh:select \"SELECT $this WHERE { $this <http://example.org/p> ?v BIND(\\\"x\\\" AS $opt) }\" ;
             ] .
         ex:S a sh:NodeShape ; sh:targetClass ex:C ; ex:req \"1\" .",
    );
    let err_opt = validate_shacl_full(&data, &opt_rebind)
        .expect_err("rebind of omitted optional param must refuse");
    assert_eq!(err_opt.exit_code(), EXIT_REFUSED);

    // sh:deactivated "1"^^xsd:boolean on sh:sparql MUST NOT deactivate the SPARQL constraint.
    let sparql_deact_one = parse_ttl(
        "@prefix sh: <http://www.w3.org/ns/shacl#> .
         @prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
         @prefix ex: <http://example.org/> .
         ex:S a sh:NodeShape ; sh:targetClass ex:C ;
              sh:sparql [ sh:deactivated \"1\"^^xsd:boolean ;
                          sh:select \"SELECT $this WHERE { $this <http://example.org/p> ?v }\" ] .",
    );
    let rep_deact = validate_shacl_full(&data, &sparql_deact_one).expect("validate");
    assert!(
        !rep_deact.conforms(),
        "sh:deactivated \"1\"^^xsd:boolean must NOT deactivate sh:sparql"
    );

    // sh:pattern 256 KiB NFA/DFA cap rejects pathological counted repetition.
    let big_pat = parse_ttl(
        "@prefix sh: <http://www.w3.org/ns/shacl#> .
         @prefix ex: <http://example.org/> .
         ex:S a sh:NodeShape ; sh:targetClass ex:C ;
              sh:property [ sh:path ex:p ; sh:pattern \"(a{1000}){1000}\" ] .",
    );
    let err_big_pat = validate_shacl_full(&data, &big_pat).expect_err("oversized regex must fail");
    assert_eq!(err_big_pat.exit_code(), EXIT_MALFORMED);

    // eval_path Sequence/Alternative step charging hits StepLimitExceeded under tight budget.
    let seq_path = PropertyPath::Sequence(vec![
        PropertyPath::Predicate("http://example.org/p".into()),
        PropertyPath::Predicate("http://example.org/p".into()),
    ]);
    let err_steps = eval_path(&data, &Term::iri("http://example.org/a"), &seq_path, 1)
        .expect_err("tight step budget must trip on Sequence");
    assert!(matches!(err_steps, PathError::BudgetExhausted));

    // Runtime SPARQL ?failure = true (Refused, exit 3) on ex:S2 dominates Malformed(2) on ex:S1.
    let shapes_runtime_dom = parse_ttl(
        "@prefix sh: <http://www.w3.org/ns/shacl#> .
         @prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
         @prefix ex: <http://example.org/> .
         ex:S1 a sh:NodeShape ; sh:targetClass ex:C ;
               sh:sparql [ sh:select \"SELECT $this WHERE { BROKEN SYNTAX\" ] .
         ex:S2 a sh:NodeShape ; sh:targetClass ex:C ;
               sh:sparql [ sh:select \"SELECT $this (true AS ?failure) WHERE { $this <http://example.org/p> ?v }\" ] .",
    );
    let err_rt_dom = validate_shacl_full(&data, &shapes_runtime_dom)
        .expect_err("runtime ?failure=true Refused(3) must dominate Malformed(2)");
    assert_eq!(err_rt_dom.exit_code(), EXIT_REFUSED);

    // Core sh:and with InvalidRegex (exit 2) before unsupported xsd:gYear (exit 3) -> EXIT_REFUSED (3).
    let mut g_yr = Graph::new();
    g_yr.insert_term(
        Term::iri("http://example.org/a"),
        "http://www.w3.org/1999/02/22-rdf-syntax-ns#type",
        Term::iri("http://example.org/C"),
    );
    g_yr.insert_term(
        Term::iri("http://example.org/a"),
        "http://example.org/yr",
        Term::typed("2026", "http://www.w3.org/2001/XMLSchema#gYear"),
    );
    let data_yr = TripleIndex::from_graph(&g_yr);
    let shapes_and_dom = parse_ttl(
        "@prefix sh: <http://www.w3.org/ns/shacl#> .
         @prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
         @prefix ex: <http://example.org/> .
         ex:S a sh:NodeShape ; sh:targetClass ex:C ;
              sh:and (
                [ sh:property [ sh:path ex:yr ; sh:pattern \"[bad\" ] ]
                [ sh:property [ sh:path ex:yr ; sh:datatype xsd:gYear ] ]
              ) .",
    );
    let err_and = validate_shacl_full(&data_yr, &shapes_and_dom)
        .expect_err("Core sh:and Refused(3) must dominate InvalidRegex(2)");
    assert_eq!(err_and.exit_code(), EXIT_REFUSED);

    // Same-shape Malformed(2) + runtime ?failure = true (Refused, exit 3) -> EXIT_REFUSED (3).
    let same_shape_dom = parse_ttl(
        "@prefix sh: <http://www.w3.org/ns/shacl#> .
         @prefix ex: <http://example.org/> .
         ex:S a sh:NodeShape ; sh:targetClass ex:C ;
              sh:sparql [ sh:select \"SELECT $this WHERE { BROKEN SYNTAX\" ] ;
              sh:sparql [ sh:select \"SELECT $this (true AS ?failure) WHERE { $this <http://example.org/p> ?v }\" ] .",
    );
    let err_same = validate_shacl_full(&data, &same_shape_dom)
        .expect_err("same-shape runtime ?failure=true must dominate Malformed(2)");
    assert_eq!(err_same.exit_code(), EXIT_REFUSED);

    // sh:deactivated "1"^^xsd:boolean on sh:validator MUST NOT deactivate the validator.
    let val_deact_one = parse_ttl(
        "@prefix sh: <http://www.w3.org/ns/shacl#> .
         @prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
         @prefix ex: <http://example.org/> .
         ex:DeactComp a sh:ConstraintComponent ;
             sh:parameter [ sh:path ex:tag ] ;
             sh:validator [
                 a sh:SPARQLSelectValidator ;
                 sh:deactivated \"1\"^^xsd:boolean ;
                 sh:select \"SELECT $this WHERE { $this <http://example.org/p> ?v }\" ;
             ] .
         ex:S a sh:NodeShape ; sh:targetClass ex:C ; ex:tag \"go\" .",
    );
    let rep_val_deact = validate_shacl_full(&data, &val_deact_one).expect("validate");
    assert!(
        !rep_val_deact.conforms(),
        "sh:deactivated \"1\"^^xsd:boolean must NOT deactivate sh:validator"
    );

    // Pre-bound component invalid $flags ("z") and non-string $pat (123) fail closed (exit 2).
    let bad_comp_flags = parse_ttl(
        "@prefix sh: <http://www.w3.org/ns/shacl#> .
         @prefix ex: <http://example.org/> .
         ex:FlagComp a sh:ConstraintComponent ;
             sh:parameter [ sh:path ex:pat ] ;
             sh:parameter [ sh:path ex:flags ] ;
             sh:validator [
                 a sh:SPARQLSelectValidator ;
                 sh:select \"SELECT $this WHERE { $this <http://example.org/p> ?v FILTER(!REGEX(?v, $pat, $flags)) }\" ;
             ] .
         ex:S a sh:NodeShape ; sh:targetClass ex:C ; ex:pat \"abc\" ; ex:flags \"z\" .",
    );
    assert_eq!(
        validate_shacl_full(&data, &bad_comp_flags)
            .expect_err("bad component $flags must fail closed")
            .exit_code(),
        EXIT_MALFORMED
    );

    let non_str_comp_pat = parse_ttl(
        "@prefix sh: <http://www.w3.org/ns/shacl#> .
         @prefix ex: <http://example.org/> .
         ex:PatComp a sh:ConstraintComponent ;
             sh:parameter [ sh:path ex:pat ] ;
             sh:validator [
                 a sh:SPARQLSelectValidator ;
                 sh:select \"SELECT $this WHERE { $this <http://example.org/p> ?v FILTER(!REGEX(?v, $pat)) }\" ;
             ] .
         ex:S a sh:NodeShape ; sh:targetClass ex:C ; ex:pat 123 .",
    );
    assert_eq!(
        validate_shacl_full(&data, &non_str_comp_pat)
            .expect_err("non-string component $pat must fail closed")
            .exit_code(),
        EXIT_MALFORMED
    );
}
