use super::*;
use crate::ontology::sparql::parse::{AskQuery, Literal, Query};

fn empty_pfx() -> BTreeMap<String, String> {
    BTreeMap::new()
}

fn vars(names: &[&str]) -> BTreeSet<String> {
    names.iter().map(|s| (*s).to_string()).collect()
}

fn assert_refused(src: &str, prebound: &[&str], expected_kind: SafetyViolationKind) {
    let err = check_sparql_source(src, &empty_pfx(), &vars(prebound))
        .expect_err(&format!("expected refusal for `{src}`"));
    assert_eq!(err.exit_code, EXIT_REFUSED, "wrong exit for `{src}`: {err}");
    assert!(
        err.diagnostics.iter().any(|d| d.kind == expected_kind),
        "expected {expected_kind:?} for `{src}`, got {:?}",
        err.diagnostics
    );
}

#[test]
fn falsify_shacl_004_refuses_service_and_update_queries() {
    assert_refused(
        "SELECT ?this WHERE { SERVICE <http://example.org/ep> { ?s ?p ?o } }",
        &[],
        SafetyViolationKind::UnsupportedConstruct,
    );
    assert_refused(
        "SERVICE <http://example.org/ep> { ?s ?p ?o }",
        &[],
        SafetyViolationKind::UnsupportedConstruct,
    );
    assert_refused(
        "INSERT DATA { <urn:a> <urn:b> <urn:c> }",
        &[],
        SafetyViolationKind::UnsupportedConstruct,
    );
    assert_refused(
        "DELETE WHERE { ?s ?p ?o }",
        &[],
        SafetyViolationKind::UnsupportedConstruct,
    );
}

#[test]
fn falsify_shacl_004_refuses_nondeterministic_and_dataset_constructs() {
    for src in [
        "SELECT ?this WHERE { ?this <urn:p> ?o . BIND(NOW() AS ?t) }",
        "SELECT ?this WHERE { ?this <urn:p> ?o . BIND(RAND() AS ?r) }",
        "SELECT ?this WHERE { ?this <urn:p> ?o . BIND(UUID() AS ?u) }",
        "SELECT ?this WHERE { ?this <urn:p> ?o . BIND(STRUUID() AS ?u) }",
        "SELECT ?this FROM <urn:g> WHERE { ?this <urn:p> ?o }",
        "SELECT ?this WHERE { GRAPH <urn:g> { ?this <urn:p> ?o } }",
    ] {
        assert_refused(src, &[], SafetyViolationKind::UnsupportedConstruct);
    }
}

#[test]
fn falsify_shacl_004_refuses_this_rebind_and_minus() {
    assert_refused(
        "SELECT ?this WHERE { BIND(1 AS ?this) }",
        &[],
        SafetyViolationKind::RebindsPrebound,
    );
    assert_refused(
        "SELECT ?this WHERE { VALUES ?this { <urn:a> } }",
        &[],
        SafetyViolationKind::RebindsPrebound,
    );
    assert_refused(
        "SELECT (1 AS ?this) WHERE { ?this <urn:p> ?o }",
        &[],
        SafetyViolationKind::RebindsPrebound,
    );
    assert_refused(
        "SELECT ?this WHERE { ?this <urn:p> ?o . MINUS { ?x <urn:q> ?y } }",
        &[],
        SafetyViolationKind::MinusDropsPrebound,
    );
}

#[test]
fn falsify_shacl_004_refuses_custom_prebound_rebind_across_clauses() {
    for src in [
        "SELECT ?this WHERE { ?this <urn:p> ?o . BIND(5 AS ?minCount) }",
        "SELECT ?this WHERE { ?this <urn:p> ?o . VALUES ?minCount { 5 } }",
        "SELECT ?this (5 AS ?minCount) WHERE { ?this <urn:p> ?o }",
        "SELECT ?this WHERE { ?this <urn:p> ?o . OPTIONAL { BIND(5 AS ?minCount) } }",
        "SELECT ?this WHERE { { ?this <urn:p> ?o } UNION { BIND(5 AS ?minCount) } }",
        "SELECT ?this WHERE { ?this <urn:p> ?o . FILTER EXISTS { BIND(5 AS ?minCount) } }",
        "SELECT ?this WHERE { ?this <urn:p> ?o } GROUP BY (?this) (?o AS ?minCount)",
        "ASK { $this <urn:p> ?o . BIND(5 AS ?minCount) }",
    ] {
        assert_refused(src, &["minCount"], SafetyViolationKind::RebindsPrebound);
    }
}

#[test]
fn falsify_shacl_004_rejects_invalid_regex_as_malformed_exit_2() {
    for src in [
        r#"SELECT $this WHERE { $this <urn:p> ?v . FILTER(REGEX(?v, "[unclosed")) }"#,
        r#"SELECT $this WHERE { $this <urn:p> ?v . FILTER(REGEX(?v, "^[a-z]+$", "z")) }"#,
        r#"SELECT $this WHERE { $this <urn:p> ?v . BIND(REPLACE(?v, "(bad", "x") AS ?r) }"#,
    ] {
        let err = check_sparql_source(src, &empty_pfx(), &vars(&[]))
            .expect_err(&format!("expected invalid regex for `{src}`"));
        assert_eq!(err.exit_code, EXIT_MALFORMED, "wrong exit for `{src}`");
        assert_eq!(err.diagnostics[0].kind, SafetyViolationKind::InvalidRegex);
    }
}

#[test]
fn falsify_shacl_004_accepts_valid_select_and_ask_queries() {
    let sel = r#"SELECT $this WHERE { $this <urn:p> ?v . FILTER(REGEX(STR(?v), "^[a-z]+$")) }"#;
    assert!(matches!(
        check_sparql_source(sel, &empty_pfx(), &vars(&[])),
        Ok(ParsedQuery::Select(_))
    ));

    let ask = "ASK { $this <urn:p> $value }";
    assert!(matches!(
        check_sparql_source(ask, &empty_pfx(), &vars(&["value"])),
        Ok(ParsedQuery::Ask(_))
    ));

    let with_flags = r#"SELECT $this WHERE {
        $this <urn:p> ?v .
        FILTER(REGEX(?v, "^[a-z]+$", "im"))
        BIND(REPLACE(?v, "a+", "b", "i") AS ?out)
    }"#;
    assert!(check_sparql_source(with_flags, &empty_pfx(), &vars(&["minCount"])).is_ok());
}

#[test]
fn check_prebind_safety_always_protects_this_on_direct_ast() {
    let lit = Expr::Term(ValueTerm::Literal(Literal {
        value: "1".into(),
        datatype: "http://www.w3.org/2001/XMLSchema#integer".into(),
        lang: None,
    }));
    let ask_rebind_this = ParsedQuery::Ask(AskQuery {
        prefixes: empty_pfx(),
        body: vec![Pattern::Bind {
            expr: lit.clone(),
            var: "this".into(),
        }],
    });
    let diags = check_prebind_safety(&ask_rebind_this, &BTreeSet::new()).unwrap_err();
    assert_eq!(diags[0].kind, SafetyViolationKind::RebindsPrebound);

    let sel_rebind_this = ParsedQuery::Select(Query {
        prefixes: empty_pfx(),
        projection: vec![SelectItem::Expr {
            expr: lit,
            alias: "this".into(),
        }],
        body: vec![],
        group_by: vec![],
        having: vec![],
    });
    let diags = check_prebind_safety(&sel_rebind_this, &BTreeSet::new()).unwrap_err();
    assert_eq!(diags[0].kind, SafetyViolationKind::RebindsPrebound);
}

#[test]
fn malformed_syntax_maps_to_exit_2_and_displays_cleanly() {
    let err = check_sparql_source("SELECT ?this WHERE {", &empty_pfx(), &vars(&[])).unwrap_err();
    assert_eq!(err.exit_code, EXIT_MALFORMED);
    assert!(err.to_string().starts_with("exit 2:"));
}
