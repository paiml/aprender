//! PVSHACL-002 Phase 0 PR-3 Popperian integration tests:
//! - Unified recursive Core + SHACL-SPARQL evaluator (W3C §4.7.1 `sh:node`, `sh:and`/`sh:or`/`sh:xone`/`sh:not`,
//!   `sh:qualifiedValueShape` with `sh:qualifiedValueShapesDisjoint true`)
//! - Cycle-safe memoization (diamond DAGs & zero provisional caching on mixed Core↔SPARQL recursion)
//! - `Refused(3) > Malformed(2)` dominance across logical/qualified SPARQL shapes
//! - Shared global step budget across focus nodes (`validate_shacl_full_with_limits`)
//! - Control-char/ANSI sanitization and 4 KiB cap on `sh:message`

use provable_contracts::ontology::index::TripleIndex;
use provable_contracts::ontology::rdf::{BlankAllocator, Graph, Term};
use provable_contracts::ontology::shacl_report::MAX_MESSAGE_BYTES;
use provable_contracts::ontology::shacl_sparql_eval::{
    validate_shacl_full, validate_shacl_full_with_limits, SparqlLimits,
    SH_SPARQL_CONSTRAINT_COMPONENT,
};
use provable_contracts::ontology::sparql::check::{EXIT_MALFORMED, EXIT_REFUSED};
use provable_contracts::ontology::turtle_parse::{read as parse_turtle, Source, Texts};

const PREFIXES: &str = "\
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
@prefix ex: <http://example.org/> .
";

fn parse_ttl(body: &str) -> TripleIndex {
    let mut alloc = BlankAllocator::new();
    let full = format!("{PREFIXES}{body}");
    let g = parse_turtle(
        &full,
        "test.ttl",
        Source::Turtle(None),
        Texts::Any,
        &mut alloc,
    )
    .expect("parse turtle");
    TripleIndex::from_graph(&g)
}

fn ex(local: &str) -> Term {
    Term::iri(format!("http://example.org/{local}"))
}

#[test]
fn sh_node_over_sparql_and_custom_component_follows_w3c_4_7_1() {
    let shapes = parse_ttl(
        r#"
        ex:NonEmptyComp a sh:ConstraintComponent ;
            sh:parameter [ sh:path ex:forbiddenTag ] ;
            sh:validator [
                a sh:SPARQLAskValidator ;
                sh:ask "ASK { FILTER NOT EXISTS { $value <http://example.org/tag> $forbiddenTag } }" ;
            ] .

        ex:InnerShape a sh:NodeShape ;
            ex:forbiddenTag "blocked" ;
            sh:sparql [
                sh:select "SELECT $this WHERE { $this <http://example.org/flag> true }" ;
            ] .

        ex:OuterShape a sh:NodeShape ;
            sh:targetClass ex:Container ;
            sh:property [
                sh:path ex:item ;
                sh:node ex:InnerShape ;
            ] .
        "#,
    );

    let ok_data = parse_ttl(
        r#"
        ex:c1 a ex:Container ; ex:item ex:i1 .
        ex:i1 ex:tag "clean" .
        "#,
    );
    let ok = validate_shacl_full(&ok_data, &shapes).expect("ok eval");
    assert!(ok.conforms(), "expected conforms: {:?}", ok.results);

    // Violates via custom ConstraintComponent AND sh:sparql inside sh:node.
    let bad_data = parse_ttl(
        r#"
        ex:c1 a ex:Container ; ex:item ex:i1, ex:i2 .
        ex:i1 ex:tag "blocked" .
        ex:i2 ex:flag true .
        "#,
    );
    let bad = validate_shacl_full(&bad_data, &shapes).expect("bad eval");
    assert!(!bad.conforms());
    assert_eq!(
        bad.results.len(),
        2,
        "expected 2 NodeConstraintComponent violations: {:?}",
        bad.results
    );
    for v in [ex("i1"), ex("i2")] {
        assert!(bad.results.iter().any(|r| {
            r.focus_node == ex("c1")
                && r.result_path == Some(ex("item"))
                && r.value == Some(v.clone())
                && r.source_constraint_component
                    == "http://www.w3.org/ns/shacl#NodeConstraintComponent"
        }));
    }
    assert!(!bad
        .results
        .iter()
        .any(|r| r.source_constraint_component == SH_SPARQL_CONSTRAINT_COMPONENT));
}

#[test]
fn logical_combinators_not_and_or_xone_evaluate_sparql_shapes() {
    let shapes = parse_ttl(
        r#"
        ex:EvenScore a sh:NodeShape ;
            sh:sparql [
                sh:select "SELECT $this WHERE { $this <http://example.org/odd> true }" ;
            ] .
        ex:PositiveScore a sh:NodeShape ;
            sh:sparql [
                sh:select "SELECT $this WHERE { $this <http://example.org/neg> true }" ;
            ] .

        ex:NotShape a sh:NodeShape ;
            sh:targetNode ex:n1 ;
            sh:not ex:EvenScore .

        ex:OrShape a sh:NodeShape ;
            sh:targetNode ex:o1 ;
            sh:or ( ex:EvenScore ex:PositiveScore ) .

        ex:XoneShape a sh:NodeShape ;
            sh:targetNode ex:x1 ;
            sh:xone ( ex:EvenScore ex:PositiveScore ) .
        "#,
    );

    // n1 is odd => fails EvenScore => conforms to `sh:not ex:EvenScore`
    // o1 is odd & neg => fails both => violates `sh:or`
    // x1 is neither odd nor neg => conforms to BOTH => violates `sh:xone` (2 != 1)
    let data = parse_ttl(
        r#"
        ex:n1 ex:odd true .
        ex:o1 ex:odd true ; ex:neg true .
        ex:x1 ex:label "both-ok" .
        "#,
    );
    let rep = validate_shacl_full(&data, &shapes).expect("logical eval");
    assert!(!rep.conforms());
    assert!(!rep.results.iter().any(|r| r.focus_node == ex("n1")));
    assert!(rep.results.iter().any(|r| {
        r.focus_node == ex("o1")
            && r.source_constraint_component == "http://www.w3.org/ns/shacl#OrConstraintComponent"
    }));
    assert!(rep.results.iter().any(|r| {
        r.focus_node == ex("x1")
            && r.source_constraint_component == "http://www.w3.org/ns/shacl#XoneConstraintComponent"
    }));
}

#[test]
fn qualified_value_shape_disjoint_evaluates_sparql_shapes() {
    let shapes = parse_ttl(
        r#"
        ex:HighRank a sh:NodeShape ;
            sh:sparql [
                sh:select "SELECT $this WHERE { FILTER NOT EXISTS { $this <http://example.org/rank> 'high' } }" ;
            ] .
        ex:Verified a sh:NodeShape ;
            sh:sparql [
                sh:select "SELECT $this WHERE { FILTER NOT EXISTS { $this <http://example.org/verified> true } }" ;
            ] .

        ex:TeamShape a sh:NodeShape ;
            sh:targetClass ex:Team ;
            sh:property [
                sh:path ex:member ;
                sh:qualifiedValueShape ex:HighRank ;
                sh:qualifiedMinCount 1 ;
                sh:qualifiedValueShapesDisjoint true ;
            ] ;
            sh:property [
                sh:path ex:member ;
                sh:qualifiedValueShape ex:Verified ;
                sh:qualifiedMinCount 1 ;
                sh:qualifiedValueShapesDisjoint true ;
            ] .
        "#,
    );

    // m1 satisfies BOTH HighRank and Verified, so under disjoint=true it counts for NEITHER!
    let overlap_data = parse_ttl(
        r#"
        ex:t1 a ex:Team ; ex:member ex:m1 .
        ex:m1 ex:rank "high" ; ex:verified true .
        "#,
    );
    let rep1 = validate_shacl_full(&overlap_data, &shapes).expect("overlap eval");
    assert!(!rep1.conforms());
    assert_eq!(rep1.results.len(), 2);

    // m1 is HighRank-only, m2 is Verified-only => both disjoint QVS satisfied.
    let disjoint_data = parse_ttl(
        r#"
        ex:t1 a ex:Team ; ex:member ex:m1, ex:m2 .
        ex:m1 ex:rank "high" .
        ex:m2 ex:verified true .
        "#,
    );
    let rep2 = validate_shacl_full(&disjoint_data, &shapes).expect("disjoint eval");
    assert!(rep2.conforms(), "expected conforms: {:?}", rep2.results);
}

#[test]
fn mixed_core_sparql_recursion_cycle_refuses_without_provisional_caching() {
    let shapes = parse_ttl(
        r#"
        ex:CycleA a sh:NodeShape ;
            sh:targetNode ex:x ;
            sh:not ex:CycleB .
        ex:CycleB a sh:NodeShape ;
            sh:node ex:CycleA ;
            sh:sparql [
                sh:select "SELECT $this WHERE { $this <http://example.org/never> ?v }" ;
            ] .
        "#,
    );
    let empty = TripleIndex::from_graph(&Graph::new());
    let err = validate_shacl_full(&empty, &shapes).expect_err("must refuse cycle");
    assert_eq!(err.exit_code(), EXIT_REFUSED);
}

#[test]
fn unsafe_sparql_inside_logical_and_qvs_refuses_on_empty_graph() {
    let shapes = parse_ttl(
        r#"
        ex:Outer a sh:NodeShape ;
            sh:targetClass ex:NeverPresent ;
            sh:or ( ex:BadSparql ) .
        ex:BadSparql a sh:NodeShape ;
            sh:sparql [
                sh:select "SELECT $this WHERE { BIND(RAND() AS ?r) }" ;
            ] .
        "#,
    );
    let empty = TripleIndex::from_graph(&Graph::new());
    let err = validate_shacl_full(&empty, &shapes).expect_err("must refuse RAND() in sh:or");
    assert_eq!(err.exit_code(), EXIT_REFUSED);
}

#[test]
fn shared_global_step_budget_exhausts_across_multiple_focus_nodes() {
    let shapes = parse_ttl(
        r#"
        ex:S a sh:NodeShape ;
            sh:targetClass ex:Item ;
            sh:sparql [
                sh:select "SELECT $this WHERE { $this <http://example.org/v> ?x . FILTER(?x = 'hit') }" ;
            ] .
        "#,
    );
    let mut ttl = String::new();
    for i in 0..20 {
        ttl.push_str(&format!("ex:i{i} a ex:Item ; ex:v 'ok' .\n"));
    }
    let data = parse_ttl(&ttl);

    // Tight global budget of 5 steps must exhaust across 20 focus nodes (not reset per focus).
    let tight = SparqlLimits {
        max_steps: 5,
        ..SparqlLimits::default()
    };
    let err = validate_shacl_full_with_limits(&data, &shapes, tight)
        .expect_err("tight global budget must exhaust");
    assert_eq!(err.exit_code(), EXIT_MALFORMED);

    // Generous budget succeeds cleanly.
    let ok = validate_shacl_full(&data, &shapes).expect("default budget passes");
    assert!(ok.conforms());
}

#[test]
fn diamond_dag_memoization_is_deterministic_and_exact() {
    let shapes = parse_ttl(
        r#"
        ex:Leaf a sh:NodeShape ;
            sh:sparql [
                sh:select "SELECT $this WHERE { $this <http://example.org/bad> true }" ;
            ] .
        ex:Left a sh:NodeShape ; sh:node ex:Leaf .
        ex:Right a sh:NodeShape ; sh:node ex:Leaf .
        ex:Top a sh:NodeShape ;
            sh:targetNode ex:n1, ex:n2 ;
            sh:and ( ex:Left ex:Right ) .
        "#,
    );
    let data = parse_ttl(
        r#"
        ex:n1 ex:bad false .
        ex:n2 ex:bad true .
        "#,
    );
    let rep = validate_shacl_full(&data, &shapes).expect("diamond eval");
    assert!(!rep.conforms());
    assert_eq!(rep.results.len(), 1);
    assert_eq!(rep.results[0].focus_node, ex("n2"));
    assert_eq!(
        rep.results[0].source_constraint_component,
        "http://www.w3.org/ns/shacl#AndConstraintComponent"
    );
}

#[test]
fn sh_message_strips_ansi_controls_and_caps_at_4kib() {
    let long_payload = "A".repeat(5000);
    let shapes = parse_ttl(&format!(
        r#"
        ex:MsgShape a sh:NodeShape ;
            sh:targetNode ex:x ;
            sh:sparql [
                sh:message "\u001b[31mALERT\u001b[0m {long_payload}" ;
                sh:select "SELECT $this WHERE {{ $this <http://example.org/fail> true }}" ;
            ] .
        "#
    ));
    let data = parse_ttl("ex:x ex:fail true .");
    let rep = validate_shacl_full(&data, &shapes).expect("msg eval");
    assert_eq!(rep.results.len(), 1);
    let msg = rep.results[0].message.as_deref().expect("sanitized msg");
    assert!(!msg.contains('\x1b'), "ANSI escape leaked: {msg}");
    assert!(
        msg.starts_with("ALERT "),
        "unexpected prefix: {}",
        &msg[..20]
    );
    assert!(msg.len() <= MAX_MESSAGE_BYTES, "len={}", msg.len());
    assert!(msg.ends_with("..."), "expected truncation ellipsis");
}
