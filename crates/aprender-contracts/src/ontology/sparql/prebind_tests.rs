use super::*;
use crate::ontology::rdf::{BlankAllocator, BlankScope, Graph};
use crate::ontology::sparql::check::{SafetyViolationKind, EXIT_REFUSED};

fn any_uri(s: &str) -> Term {
    Term::Literal {
        value: s.into(),
        datatype: XSD_ANY_URI.into(),
        lang: None,
    }
}

fn add_decl(g: &mut Graph, scope: &mut BlankScope<'_>, ont: &Term, pfx: &str, ns: &str) {
    let d = scope.fresh();
    g.insert_term(ont.clone(), SH_DECLARE, d.clone());
    g.insert_term(d.clone(), SH_PREFIX, Term::string(pfx));
    g.insert_term(d, SH_NAMESPACE, any_uri(ns));
}

#[test]
fn substitute_path_handles_variants_and_preserves_strings_iris_and_comments() {
    let pred = PropertyPath::Predicate("http://example.org/name".into());
    let seq = PropertyPath::Sequence(vec![
        PropertyPath::Predicate("http://example.org/a".into()),
        PropertyPath::Predicate("http://example.org/b".into()),
    ]);
    let inv = PropertyPath::Inverse(Box::new(pred.clone()));
    let zom = PropertyPath::ZeroOrMore(Box::new(pred.clone()));

    let src = "SELECT $this ?value WHERE { $this $PATH ?value ; ?PATH ?v2 . \
               FILTER(?value != \"$PATH\" && ?v2 != '$PATH' && ?value != \"\\\"$PATH\\\"\" \
               && ?value != <urn:$PATH> && BOUND(?PATH_EXTRA)) } # $PATH\n";
    let out = substitute_path(src, &pred);
    assert!(out.contains("$this <http://example.org/name> ?value ; <http://example.org/name> ?v2"));
    assert!(out.contains("\"$PATH\""));
    assert!(out.contains("'$PATH'"));
    assert!(out.contains("\"\\\"$PATH\\\"\""));
    assert!(out.contains("<urn:$PATH>"));
    assert!(out.contains("BOUND(?PATH_EXTRA)"));
    assert!(out.ends_with("# $PATH\n"));

    assert_eq!(
        substitute_path("$this $PATH ?v", &seq),
        "$this (<http://example.org/a>/<http://example.org/b>) ?v"
    );
    assert_eq!(
        substitute_path("$this $PATH ?v", &inv),
        "$this ^(<http://example.org/name>) ?v"
    );
    assert_eq!(
        substitute_path("$this $PATH ?v", &zom),
        "$this (<http://example.org/name>)* ?v"
    );
}

#[test]
fn resolve_sh_prefixes_traverses_chained_and_cyclic_imports_and_refuses_conflicts() {
    let mut alloc = BlankAllocator::new();
    let mut scope = alloc.scope();
    let mut g = Graph::new();
    let (ont_a, ont_b, ont_c) = (
        Term::iri("http://example.org/ontA"),
        Term::iri("http://example.org/ontB"),
        Term::iri("http://example.org/ontC"),
    );
    add_decl(&mut g, &mut scope, &ont_a, "ex", "http://example.org/ns#");
    add_decl(
        &mut g,
        &mut scope,
        &ont_b,
        "xsd",
        "http://www.w3.org/2001/XMLSchema#",
    );
    // Idempotent duplicate declaration in chained import + cycle C -> A.
    add_decl(&mut g, &mut scope, &ont_c, "ex", "http://example.org/ns#");
    add_decl(
        &mut g,
        &mut scope,
        &ont_c,
        "sh",
        "http://www.w3.org/ns/shacl#",
    );
    g.insert_term(ont_a.clone(), OWL_IMPORTS, ont_b.clone());
    g.insert_term(ont_b, OWL_IMPORTS, ont_c.clone());
    g.insert_term(ont_c, OWL_IMPORTS, ont_a.clone());

    let idx = TripleIndex::from_graph(&g);
    let resolved = resolve_sh_prefixes(&idx, std::slice::from_ref(&ont_a)).expect("cycle-safe BFS");
    assert_eq!(
        resolved,
        BTreeMap::from([
            ("ex".into(), "http://example.org/ns#".into()),
            ("sh".into(), "http://www.w3.org/ns/shacl#".into()),
            ("xsd".into(), "http://www.w3.org/2001/XMLSchema#".into()),
        ])
    );

    // Conflicting duplicate prefix must be refused.
    add_decl(&mut g, &mut scope, &ont_a, "ex", "http://conflict.org/ns#");
    let conflict_idx = TripleIndex::from_graph(&g);
    assert!(matches!(
        resolve_sh_prefixes(&conflict_idx, std::slice::from_ref(&ont_a)),
        Err(PrebindError::ConflictingPrefix(p, _, _)) if p == "ex"
    ));

    // Malformed sh:declare (missing sh:namespace) must be refused.
    let mut bad_g = Graph::new();
    let bad_decl = scope.fresh();
    bad_g.insert_term(ont_a.clone(), SH_DECLARE, bad_decl.clone());
    bad_g.insert_term(bad_decl, SH_PREFIX, Term::string("ex"));
    let bad_idx = TripleIndex::from_graph(&bad_g);
    assert!(matches!(
        resolve_sh_prefixes(&bad_idx, &[ont_a]),
        Err(PrebindError::MalformedDeclare(_))
    ));
}

#[test]
fn prepare_shacl_query_accepts_valid_select_ask_and_refuses_prebind_rebind_exit_3() {
    let prefixes = BTreeMap::from([("ex".into(), "http://example.org/ns#".into())]);
    let path = PropertyPath::Predicate("http://example.org/ns#label".into());
    let env = PrebindEnv::for_focus(Term::iri("http://example.org/n1"))
        .with_value(Term::string("hello"))
        .with_param("maxLen", Term::integer(4));
    assert_eq!(
        env.var_names(),
        BTreeSet::from(["maxLen".into(), "this".into(), "value".into()])
    );

    let sel = "SELECT $this ?v WHERE { $this $PATH ?v . FILTER(STRLEN(STR(?v)) > $maxLen) }";
    let parsed_sel =
        prepare_shacl_query(sel, &prefixes, Some(&path), &env).expect("valid SHACL SELECT");
    assert!(matches!(parsed_sel, ParsedQuery::Select(_)));

    let ask = "ASK { $this $PATH ?v . FILTER(STRLEN(STR(?v)) <= $maxLen) }";
    let parsed_ask =
        prepare_shacl_query(ask, &prefixes, Some(&path), &env).expect("valid SHACL ASK");
    assert!(matches!(parsed_ask, ParsedQuery::Ask(_)));

    // Rebinding $this or prebound parameter $maxLen via BIND -> exit 3.
    for bad_q in [
        "SELECT $this WHERE { BIND(1 AS ?this) }",
        "SELECT $this WHERE { BIND(1 AS ?maxLen) }",
    ] {
        let err = prepare_shacl_query(bad_q, &prefixes, None, &env)
            .expect_err("BIND rebinding must fail closed");
        let PrebindError::Safety(fail) = err else {
            panic!("expected Safety error for `{bad_q}`, got {err:?}");
        };
        assert_eq!(fail.exit_code, EXIT_REFUSED);
        assert_eq!(
            fail.diagnostics[0].kind,
            SafetyViolationKind::RebindsPrebound
        );
    }
}

#[test]
fn interpolate_message_formats_terms_and_preserves_unknown_placeholders() {
    let pre = PrebindEnv::for_focus(Term::iri("http://example.org/node/1"))
        .with_param("pattern", Term::string("^[a-z]+$"))
        .with_param("bnode", Term::blank(7));
    let row = BTreeMap::from([("value".into(), Term::string("BAD_123"))]);

    let tpl =
        "Focus {$this} value {?value} failed {$pattern} at {$bnode}; keep {$missing} {?none} {$}";
    let rendered = interpolate_message(tpl, &row, &pre);
    assert_eq!(
        rendered,
        "Focus http://example.org/node/1 value BAD_123 failed ^[a-z]+$ at _:b7; keep {$missing} {?none} {$}"
    );
}
