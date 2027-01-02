//! PVSHACL-002 Phase 1 PR-1 — Popperian integration tests for Meta-SHACL (`shacl-shacl`),
//! Transitive Shape Ratchet (`shacl_ratchet`), and `shape_scopes` in Σ (`ontology.yaml`).

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use provable_contracts::ontology::index::TripleIndex;
use provable_contracts::ontology::owl;
use provable_contracts::ontology::rdf::{BlankAllocator, Term};
use provable_contracts::ontology::shacl_meta::{
    meta_shacl_index, validate_meta_shacl, META_SHACL_TTL,
};
use provable_contracts::ontology::shacl_ratchet::{
    compare_armed_closures, compute_shape_digests, ont_shape_scope_iri, transitive_shape_digest,
    verify_digest_baseline, RatchetDrift, ShapeScope,
};
use provable_contracts::ontology::shacl_report::Severity;
use provable_contracts::ontology::sigma::{Sigma, SigmaError};
use provable_contracts::ontology::turtle_parse::{read as parse_turtle, Source, Texts};

fn parse_ttl(src: &str) -> TripleIndex {
    let mut blanks = BlankAllocator::new();
    let graph = parse_turtle(
        src,
        "test.ttl",
        Source::Turtle(None),
        Texts::Any,
        &mut blanks,
    )
    .expect("valid turtle");
    TripleIndex::from_graph(&graph)
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates dir")
        .parent()
        .expect("repo root")
        .to_path_buf()
}

// ── 1. Meta-SHACL (`shacl-shacl`) ────────────────────────────────────────────

#[test]
fn meta_shacl_embedded_matches_committed_file_byte_for_byte() {
    let path = repo_root().join("contracts/shapes/meta-shacl.ttl");
    let disk = std::fs::read_to_string(&path).expect("read contracts/shapes/meta-shacl.ttl");
    assert_eq!(
        META_SHACL_TTL, disk,
        "META_SHACL_TTL must match contracts/shapes/meta-shacl.ttl byte-for-byte"
    );
}

#[test]
fn meta_shacl_self_validates_with_zero_violations() {
    let meta_idx = meta_shacl_index().expect("parse meta-shacl");
    let report = validate_meta_shacl(&meta_idx).expect("validate meta-shacl against itself");
    assert!(
        report.results.is_empty(),
        "meta-shacl.ttl must self-validate cleanly: {:?}",
        report.results
    );
}

#[test]
fn meta_shacl_validates_repo_contracts_shapes_ttl() {
    let path = repo_root().join("contracts/shapes.ttl");
    let src = std::fs::read_to_string(&path).expect("read contracts/shapes.ttl");
    let idx = parse_ttl(&src);
    let report = validate_meta_shacl(&idx).expect("meta-shacl evaluation on contracts/shapes.ttl");
    assert!(
        report.results.is_empty(),
        "contracts/shapes.ttl must satisfy meta-shacl: {:?}",
        report.results
    );
}

#[test]
fn meta_shacl_rejects_planted_structural_defects() {
    let cases: &[(&str, &str)] = &[
        (
            "invalid_severity",
            r#"
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/> .
ex:S a sh:NodeShape ; sh:severity ex:Fatal .
"#,
        ),
        (
            "non_boolean_deactivated",
            r#"
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/> .
ex:S a sh:NodeShape ; sh:deactivated "yes" .
"#,
        ),
        (
            "negative_min_count",
            r#"
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/> .
ex:S a sh:NodeShape ;
  sh:property [ sh:path ex:p ; sh:minCount -1 ] .
"#,
        ),
        (
            "property_shape_missing_path",
            r#"
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/> .
ex:P a sh:PropertyShape ; sh:minCount 1 .
"#,
        ),
        (
            "sparql_constraint_missing_select",
            r#"
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/> .
ex:C a sh:SPARQLConstraint ; sh:message "missing select" .
"#,
        ),
        (
            "literal_target_class",
            r#"
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/> .
ex:S a sh:NodeShape ; sh:targetClass "NotAnIri" .
"#,
        ),
        (
            "constraint_component_missing_parameter",
            r#"
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/> .
ex:MyComp a sh:ConstraintComponent .
"#,
        ),
    ];

    for (name, ttl) in cases {
        let idx = parse_ttl(ttl);
        let report = validate_meta_shacl(&idx).expect("meta-shacl runs");
        assert!(
            report
                .results
                .iter()
                .any(|r| r.severity == Severity::Violation),
            "planted meta-shacl defect `{name}` must produce at least one Violation, got {:?}",
            report.results
        );
    }
}

// ── 2. Transitive Shape Ratchet ──────────────────────────────────────────────

#[test]
fn transitive_digest_is_alpha_invariant_under_blank_node_renumbering() {
    let ttl_a = r#"
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/> .
ex:Root a sh:NodeShape ;
  sh:targetClass ex:Thing ;
  sh:property _:b1 ;
  sh:property _:b2 .
_:b1 sh:path ex:a ; sh:minCount 1 .
_:b2 sh:path ex:b ; sh:maxCount 3 ; sh:in ( "x" "y" ) .
"#;
    let ttl_b = r#"
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/> .
ex:Root a sh:NodeShape ;
  sh:targetClass ex:Thing ;
  sh:property _:z99 ;
  sh:property _:z10 .
_:z10 sh:path ex:b ; sh:maxCount 3 ; sh:in ( "x" "y" ) .
_:z99 sh:path ex:a ; sh:minCount 1 .
"#;
    let idx_a = parse_ttl(ttl_a);
    let idx_b = parse_ttl(ttl_b);
    let root = Term::iri("http://example.org/Root");
    assert_eq!(
        transitive_shape_digest(&idx_a, &root),
        transitive_shape_digest(&idx_b, &root),
        "blank-node renumbering must not change transitive digest"
    );
}

#[test]
fn transitive_digest_catches_nested_node_qvs_logic_and_component_mutations() {
    let base = r#"
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/> .
ex:Armed a sh:NodeShape ;
  sh:targetClass ex:Item ;
  sh:node ex:HelperNode ;
  sh:and ( ex:LogicBranch ) ;
  sh:property [
    sh:path ex:child ;
    sh:qualifiedValueShape ex:QvsTarget ;
    sh:qualifiedMinCount 1 ;
    ex:customParam 5 ;
  ] .
ex:HelperNode a sh:NodeShape ;
  sh:property [ sh:path ex:h ; sh:minCount 1 ] .
ex:LogicBranch a sh:NodeShape ;
  sh:property [ sh:path ex:l ; sh:minCount 1 ] .
ex:QvsTarget a sh:NodeShape ;
  sh:property [ sh:path ex:q ; sh:minCount 1 ] .
ex:CustomComp a sh:ConstraintComponent ;
  sh:parameter [ sh:path ex:customParam ] ;
  sh:validator [ sh:select "SELECT $this WHERE { $this <http://example.org/x> ?v }" ] .
"#;
    let root = Term::iri("http://example.org/Armed");
    let base_idx = parse_ttl(base);
    let base_sha = transitive_shape_digest(&base_idx, &root);

    let mutations: &[(&str, &str, &str)] = &[
        (
            "nested_sh_node",
            "sh:path ex:h ; sh:minCount 1",
            "sh:path ex:h ; sh:minCount 0",
        ),
        (
            "logic_sh_and",
            "sh:path ex:l ; sh:minCount 1",
            "sh:path ex:l ; sh:minCount 0",
        ),
        (
            "qvs_target",
            "sh:path ex:q ; sh:minCount 1",
            "sh:path ex:q ; sh:minCount 0",
        ),
        (
            "custom_component_validator",
            "SELECT $this WHERE { $this <http://example.org/x> ?v }",
            "SELECT $this WHERE { $this <http://example.org/y> ?v }",
        ),
    ];

    for (label, from, to) in mutations {
        let mutated = base.replace(from, to);
        assert_ne!(mutated, base, "mutation {label} must actually alter source");
        let m_idx = parse_ttl(&mutated);
        let m_sha = transitive_shape_digest(&m_idx, &root);
        assert_ne!(
            base_sha, m_sha,
            "transitive digest must change when `{label}` is mutated"
        );
    }
}

#[test]
fn transitive_digest_handles_cyclic_sh_node_deterministically() {
    let cyclic = r#"
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/> .
ex:A a sh:NodeShape ; sh:node ex:B .
ex:B a sh:NodeShape ; sh:node ex:A .
"#;
    let idx = parse_ttl(cyclic);
    let a = Term::iri("http://example.org/A");
    let d1 = transitive_shape_digest(&idx, &a);
    let d2 = transitive_shape_digest(&idx, &a);
    assert_eq!(d1.len(), 64);
    assert_eq!(d1, d2);
}

#[test]
fn compare_armed_closures_detects_removal_deactivation_severity_and_blessing() {
    let old_ttl = r#"
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/> .
ex:S1 a sh:NodeShape ; sh:property [ sh:path ex:a ; sh:minCount 1 ] .
ex:S2 a sh:NodeShape ; sh:severity sh:Violation ; sh:property [ sh:path ex:b ; sh:minCount 1 ] .
ex:S3 a sh:NodeShape ; sh:property [ sh:path ex:c ; sh:minCount 1 ] .
ex:S4 a sh:NodeShape ; sh:property [ sh:path ex:d ; sh:minCount 1 ] .
"#;
    let new_ttl = r#"
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/> .
ex:S1 a sh:NodeShape ; sh:deactivated true ; sh:property [ sh:path ex:a ; sh:minCount 1 ] .
ex:S2 a sh:NodeShape ; sh:severity sh:Warning ; sh:property [ sh:path ex:b ; sh:minCount 1 ] .
ex:S4 a sh:NodeShape ; sh:property [ sh:path ex:d ; sh:minCount 2 ] .
"#;
    let old_idx = parse_ttl(old_ttl);
    let new_idx = parse_ttl(new_ttl);
    let armed = vec![
        Term::iri("http://example.org/S1"),
        Term::iri("http://example.org/S2"),
        Term::iri("http://example.org/S3"),
        Term::iri("http://example.org/S4"),
    ];

    let blessed = BTreeSet::from(["http://example.org/S4".to_owned()]);
    let drifts = compare_armed_closures(&old_idx, &new_idx, &armed, &blessed);

    assert!(drifts.contains(&RatchetDrift::Deactivated {
        shape: "http://example.org/S1".to_owned()
    }));
    assert!(drifts.contains(&RatchetDrift::SeverityLowered {
        shape: "http://example.org/S2".to_owned(),
        old: Severity::Violation,
        new: Severity::Warning,
    }));
    assert!(drifts.contains(&RatchetDrift::ShapeRemoved {
        shape: "http://example.org/S3".to_owned()
    }));
    assert!(
        !drifts.iter().any(|d| matches!(
            d,
            RatchetDrift::ClosureChanged { shape, .. } if shape == "http://example.org/S4"
        )),
        "blessed shape S4 must not emit ClosureChanged: {drifts:?}"
    );

    // Baseline verification helper round-trip
    let baseline: BTreeMap<String, String> = compute_shape_digests(&old_idx, &armed);
    let b_drifts = verify_digest_baseline(&baseline, &old_idx, &armed, &BTreeSet::new());
    assert!(b_drifts.is_empty(), "identical graph must have zero drift");
}

#[test]
fn shape_scope_parsing_and_iri() {
    assert_eq!(ShapeScope::parse("pr"), Some(ShapeScope::Pr));
    assert_eq!(ShapeScope::parse("release"), Some(ShapeScope::Release));
    assert_eq!(ShapeScope::parse("manual"), Some(ShapeScope::Manual));
    assert_eq!(ShapeScope::parse("nightly"), None);
    assert_eq!(ShapeScope::default().as_str(), "pr");
    assert!(ont_shape_scope_iri().ends_with("/shapeScope"));
}

// ── 3. `shape_scopes` in Σ (`contracts/ontology.yaml`) ───────────────────────

#[test]
fn repo_ontology_yaml_declares_shape_scopes_and_exports_owl_cleanly() {
    let path = repo_root().join("contracts/ontology.yaml");
    let yaml = std::fs::read_to_string(&path).expect("read contracts/ontology.yaml");
    let sigma = Sigma::from_yaml(&yaml).expect("parse ontology.yaml");
    sigma
        .check_integrity()
        .expect("ontology.yaml check_integrity");
    assert_eq!(
        sigma.effective_shape_scopes(),
        vec!["pr", "release", "manual"]
    );
    owl::export(&sigma).expect("OWL 2 EL export succeeds with shape_scopes");
}

#[test]
fn sigma_parses_explicit_shape_scopes_with_reader_and_exports_owl() {
    let yaml = r#"
schema: sigma-v1
concepts:
  C: { doc: "c" }
shape_scopes: [pr, release, manual]
readers:
  concepts: ontology/sigma.rs
  shape_scopes: ontology/sigma.rs, ontology/shacl_ratchet.rs
"#;
    let sigma = Sigma::from_yaml(yaml).expect("parse explicit shape_scopes");
    sigma
        .check_integrity()
        .expect("explicit shape_scopes check_integrity");
    assert_eq!(sigma.shape_scopes, vec!["pr", "release", "manual"]);
    assert_eq!(
        sigma.effective_shape_scopes(),
        vec!["pr", "release", "manual"]
    );
    owl::export(&sigma).expect("OWL 2 EL export succeeds with explicit shape_scopes");
}

#[test]
fn sigma_rejects_unclaimed_or_duplicate_shape_scopes() {
    let missing_reader = r#"
schema: sigma-v1
concepts:
  C: { doc: "c" }
shape_scopes: [pr, release]
readers:
  concepts: ontology/sigma.rs
"#;
    let s1 = Sigma::from_yaml(missing_reader).expect("parse");
    assert_eq!(
        s1.check_integrity(),
        Err(SigmaError::KeyWithoutReader {
            key: "shape_scopes".to_owned()
        })
    );

    let duplicate = r#"
schema: sigma-v1
concepts:
  C: { doc: "c" }
shape_scopes: [pr, pr]
readers:
  concepts: ontology/sigma.rs
  shape_scopes: ontology/sigma.rs
"#;
    let s2 = Sigma::from_yaml(duplicate).expect("parse");
    assert!(matches!(
        s2.check_integrity(),
        Err(SigmaError::MalformedShapeScope { .. })
    ));
}
