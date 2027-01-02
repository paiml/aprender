//! PVSHACL-002 Phase 2 PR-2 — Popperian integration tests for the 4 native Turtle shape modules
//! under `contracts/shapes/`:
//! 1. `dag-acyclicity.ttl`
//! 2. `numeric-and-pair-invariants.ttl`
//! 3. `tiered-evidence.ttl`
//! 4. `components-paiml.ttl`

use provable_contracts::ontology::index::TripleIndex;
use provable_contracts::ontology::rdf::{BlankAllocator, ONT_BASE};
use provable_contracts::ontology::shacl_merge::{
    discover_native_shape_files, merge_contract_dir_shapes,
};
use provable_contracts::ontology::shacl_meta::validate_meta_shacl;
use provable_contracts::ontology::shacl_sparql_eval::validate_shacl_full;
use provable_contracts::ontology::turtle_parse::{read as read_turtle, Source, Texts};
use std::path::PathBuf;

fn repo_contracts_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join("contracts")
}

fn parse_data_ttl(ttl: &str) -> TripleIndex {
    let mut alloc = BlankAllocator::default();
    let g = read_turtle(
        ttl,
        "fixture.ttl",
        Source::Turtle(Some(ONT_BASE)),
        Texts::Valid,
        &mut alloc,
    )
    .expect("valid data turtle");
    TripleIndex::from_graph(&g)
}

fn load_native_only_shapes_index() -> TripleIndex {
    let contracts_dir = repo_contracts_dir();
    let unified = merge_contract_dir_shapes(&contracts_dir, &[]).expect(
        "all 4 native contracts/shapes/*.ttl modules must merge and pass DX-3 + Meta-SHACL",
    );
    TripleIndex::from_graph(&unified.merged_graph)
}

#[test]
fn all_four_native_ttl_modules_discovered_and_meta_shacl_valid() {
    let contracts_dir = repo_contracts_dir();
    let files = discover_native_shape_files(&contracts_dir).expect("discover native shapes");
    let names: Vec<String> = files
        .iter()
        .filter_map(|p| p.file_name().and_then(|n| n.to_str()).map(String::from))
        .collect();
    for expected in [
        "components-paiml.ttl",
        "dag-acyclicity.ttl",
        "numeric-and-pair-invariants.ttl",
        "tiered-evidence.ttl",
    ] {
        assert!(
            names.iter().any(|n| n == expected),
            "missing native shape module {expected}; found {names:?}"
        );
    }

    let unified = merge_contract_dir_shapes(&contracts_dir, &[])
        .expect("merge native contracts/shapes/*.ttl must pass DX-3 + Meta-SHACL");
    let shapes_idx = TripleIndex::from_graph(&unified.merged_graph);
    let meta = validate_meta_shacl(&shapes_idx).expect("meta-shacl run");
    assert!(
        meta.conforms(),
        "Meta-SHACL violations on native shape library: {:?}",
        meta.results
    );
}

#[test]
fn clean_positive_fixture_conforms_to_all_four_native_modules() {
    let shapes_idx = load_native_only_shapes_index();
    let data = parse_data_ttl(
        r#"
        @prefix ont: <https://ont.paiml.dev/v1alpha1/> .
        @prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

        ont:contract_a a ont:Contract ;
            ont:id "contract-a" ;
            ont:depends_on ont:contract_b .

        ont:contract_b a ont:Contract ;
            ont:id "contract-b" ;
            ont:refines ont:contract_c .

        ont:contract_c a ont:Contract ;
            ont:id "contract-c" .

        ont:csv_sample <https://ont.paiml.dev/v1alpha1/csv/rows> 42 .
        ont:model_m1 <https://ont.paiml.dev/v1alpha1/model/tensorCount> 12 ;
            <https://ont.paiml.dev/v1alpha1/model/sha256> "00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4" .
        ont:issue_i1 <https://ont.paiml.dev/v1alpha1/issue/number> 100 .
        ont:receipt_r1 ont:actualSha256 "00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4" ;
            ont:declaredSha256 "00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4" .
        ont:cmp_c1 a <https://ont.paiml.dev/v1alpha1/parity/Comparator> ;
            <https://ont.paiml.dev/v1alpha1/parity/kind> "self" ;
            <https://ont.paiml.dev/v1alpha1/parity/reason> "self-consistency check" .
        "#,
    );
    let report = validate_shacl_full(&data, &shapes_idx).expect("full validation on clean fixture");
    assert!(
        report.conforms(),
        "clean fixture must have 0 violations, got: {:?}",
        report.results
    );
}

#[test]
fn planted_defect_dag_acyclicity_catches_depends_on_and_refines_cycles() {
    let shapes_idx = load_native_only_shapes_index();
    let data = parse_data_ttl(
        r#"
        @prefix ont: <https://ont.paiml.dev/v1alpha1/> .

        ont:contract_a a ont:Contract ;
            ont:id "a" ;
            ont:depends_on ont:contract_b .
        ont:contract_b a ont:Contract ;
            ont:id "b" ;
            ont:depends_on ont:contract_d .
        ont:contract_d a ont:Contract ;
            ont:id "d" ;
            ont:depends_on ont:contract_a .
        ont:contract_c a ont:Contract ;
            ont:id "c" ;
            ont:refines ont:contract_c .
        "#,
    );
    let report = validate_shacl_full(&data, &shapes_idx).expect("validate planted cycles");
    assert!(
        !report.conforms(),
        "planted DAG cycles must trigger violations"
    );
    let msgs: Vec<&str> = report
        .results
        .iter()
        .map(|r| r.message.as_deref().unwrap_or(""))
        .collect();
    assert!(
        msgs.iter().any(|m| m.contains("depends_on")),
        "expected depends_on cycle violation, got {msgs:?}"
    );
    assert!(
        msgs.iter().any(|m| m.contains("refines")),
        "expected refines cycle violation, got {msgs:?}"
    );
}

#[test]
fn planted_defect_numeric_and_pair_invariants_fire() {
    let shapes_idx = load_native_only_shapes_index();
    let data = parse_data_ttl(
        r#"
        @prefix ont: <https://ont.paiml.dev/v1alpha1/> .

        ont:contract_a a ont:Contract ;
            ont:id "a" ;
            ont:depends_on ont:contract_b ;
            ont:refines ont:contract_b .
        ont:contract_b a ont:Contract ;
            ont:id "b" .
        ont:csv_bad <https://ont.paiml.dev/v1alpha1/csv/rows> -5 .
        ont:receipt_bad ont:actualSha256 "aaaa" ;
            ont:declaredSha256 "bbbb" .
        "#,
    );
    let report =
        validate_shacl_full(&data, &shapes_idx).expect("validate planted numeric/pair defects");
    assert!(!report.conforms());
    let msgs: Vec<&str> = report
        .results
        .iter()
        .map(|r| r.message.as_deref().unwrap_or(""))
        .collect();
    assert!(
        msgs.iter().any(|m| m.contains("depends_on and refines")),
        "{msgs:?}"
    );
    assert!(msgs.iter().any(|m| m.contains("csv/rows")), "{msgs:?}");
    assert!(msgs.iter().any(|m| m.contains("actualSha256")), "{msgs:?}");
}

#[test]
fn planted_defect_tiered_evidence_closed_xone_and_qvs_fire() {
    let shapes_idx = load_native_only_shapes_index();
    let data = parse_data_ttl(
        r#"
        @prefix ont: <https://ont.paiml.dev/v1alpha1/> .

        ont:cmp_bad a <https://ont.paiml.dev/v1alpha1/parity/Comparator> ;
            <https://ont.paiml.dev/v1alpha1/parity/kind> "unknown-kind" ;
            <https://ont.paiml.dev/v1alpha1/parity/reason> "ok" ;
            ont:unexpectedExtra "closed-violation" .

        ont:contract_no_id ont:depends_on "not-an-iri" .
        "#,
    );
    let report =
        validate_shacl_full(&data, &shapes_idx).expect("validate planted tiered-evidence defects");
    assert!(!report.conforms());
    assert!(
        report.results.len() >= 3,
        "expected closed + xone + targetObjectsOf/QVS violations, got {:?}",
        report.results
    );
}

#[test]
fn planted_defect_custom_constraint_components_fire() {
    let shapes_idx = load_native_only_shapes_index();
    let data = parse_data_ttl(
        r#"
        @prefix ont: <https://ont.paiml.dev/v1alpha1/> .

        ont:model_bad_sha <https://ont.paiml.dev/v1alpha1/model/sha256> "NOT-A-VALID-SHA256" .
        ont:contract_bad_id a ont:Contract ;
            ont:id "  padded  " .
        "#,
    );
    let report =
        validate_shacl_full(&data, &shapes_idx).expect("validate planted component defects");
    assert!(!report.conforms());
    let msgs: Vec<&str> = report
        .results
        .iter()
        .map(|r| r.message.as_deref().unwrap_or(""))
        .collect();
    assert!(msgs.iter().any(|m| m.contains("SHA-256")), "{msgs:?}");
    assert!(msgs.iter().any(|m| m.contains("whitespace")), "{msgs:?}");
}
