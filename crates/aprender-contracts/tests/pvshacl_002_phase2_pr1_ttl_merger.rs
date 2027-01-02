//! PVSHACL-002 Phase 2 PR-1 — Popperian integration tests for the unified native
//! `contracts/shapes/*.ttl` merger, per-file blank-node scoping, typed cross-file IRI
//! collision checks, post-merge DX-3 + Meta-SHACL validation, RDFC-1.0 canonicalization,
//! and Gate 12 integration.

use std::path::Path;

use provable_contracts::lint::shapes_gate::{collect_shapes, run_shapes_gate, ShapesOutcome};
use provable_contracts::ontology::index::TripleIndex;
use provable_contracts::ontology::rdf::{BlankAllocator, Graph, Term, RDF_TYPE};
use provable_contracts::ontology::shacl_merge::{
    discover_native_shape_files, merge_contract_dir_shapes, merge_turtle_sources,
    serialize_canonical_turtle, ShapeMergeError,
};
use provable_contracts::ontology::shacl_sparql_eval::validate_shacl_full;
use provable_contracts::ontology::turtle_parse::{read as parse_turtle, Source, Texts};
use provable_contracts::ontology::verdict::Verdict;

fn workspace_contracts_dir() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join("contracts")
}

#[test]
fn discovery_is_lexicographic_and_excludes_meta_shacl_and_yaml() {
    let dir = tempfile::tempdir().expect("tempdir");
    let shapes_dir = dir.path().join("shapes");
    std::fs::create_dir_all(&shapes_dir).expect("mkdir shapes");
    std::fs::write(shapes_dir.join("z-last.ttl"), "").expect("write z");
    std::fs::write(shapes_dir.join("a-first.ttl"), "").expect("write a");
    std::fs::write(shapes_dir.join("meta-shacl.ttl"), "").expect("write meta-shacl");
    std::fs::write(shapes_dir.join("notes.yaml"), "foo: bar\n").expect("write yaml");

    let found = discover_native_shape_files(dir.path()).expect("discover");
    let names: Vec<String> = found
        .iter()
        .map(|p| {
            p.file_name()
                .expect("file name")
                .to_string_lossy()
                .into_owned()
        })
        .collect();
    assert_eq!(names, vec!["a-first.ttl", "z-last.ttl"]);
}

#[cfg(unix)]
#[test]
fn discovery_refuses_symlinked_ttl_file_with_exit_3() {
    let dir = tempfile::tempdir().expect("tempdir");
    let shapes_dir = dir.path().join("shapes");
    std::fs::create_dir_all(&shapes_dir).expect("mkdir shapes");
    let outside = dir.path().join("outside.ttl");
    std::fs::write(&outside, "").expect("write outside");
    std::os::unix::fs::symlink(&outside, shapes_dir.join("escape.ttl")).expect("symlink");

    let err = discover_native_shape_files(dir.path()).expect_err("symlink must be refused");
    assert_eq!(err.exit_code(), 3);
    assert!(matches!(err, ShapeMergeError::UnsafePath { .. }), "{err}");
}

#[test]
fn per_file_blank_node_scoping_prevents_collision_and_enforces_both() {
    let file_a = r#"
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/> .

ex:ShapeA a sh:NodeShape ;
    sh:targetClass ex:Widget ;
    sh:property _:b0 .

_:b0 sh:path ex:name ;
    sh:minCount 1 .
"#;
    let file_b = r#"
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/> .

ex:ShapeB a sh:NodeShape ;
    sh:targetClass ex:Widget ;
    sh:property _:b0 .

_:b0 sh:path ex:version ;
    sh:minCount 1 .
"#;

    let merged = merge_turtle_sources(&[("a.ttl", file_a), ("b.ttl", file_b)])
        .expect("distinct _:b0 across files must merge cleanly");

    let mut data = Graph::new();
    data.insert(
        "http://example.org/w1",
        RDF_TYPE,
        Term::iri("http://example.org/Widget"),
    );
    let data_idx = TripleIndex::from_graph(&data);

    let report = validate_shacl_full(&data_idx, &merged.index).expect("validate");
    assert_eq!(
        report.results.len(),
        2,
        "both ShapeA (ex:name) and ShapeB (ex:version) must fire independently: {:?}",
        report.results
    );
}

#[test]
fn cross_file_iri_collisions_are_refused_with_exit_3_while_refs_are_allowed() {
    // 1. Duplicate sh:NodeShape across two .ttl files -> exit 3.
    let s1 = r#"
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/> .
ex:DupShape a sh:NodeShape ; sh:targetClass ex:Thing .
"#;
    let s2 = r#"
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/> .
ex:DupShape a sh:NodeShape ; sh:targetClass ex:Other .
"#;
    let err = merge_turtle_sources(&[("a.ttl", s1), ("b.ttl", s2)])
        .expect_err("duplicate NodeShape IRI across files must fail");
    assert_eq!(err.exit_code(), 3);
    assert!(matches!(err, ShapeMergeError::IriCollision { .. }), "{err}");

    // 2. Incompatible rdf:type across files (NodeShape vs PropertyShape) -> exit 3.
    let s_prop = r#"
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/> .
ex:DupShape a sh:PropertyShape ; sh:path ex:p .
"#;
    let err = merge_turtle_sources(&[("a.ttl", s1), ("b.ttl", s_prop)])
        .expect_err("conflicting SHACL types across files must fail");
    assert_eq!(err.exit_code(), 3);
    assert!(matches!(err, ShapeMergeError::IriCollision { .. }), "{err}");

    // 3. Duplicate sh:ConstraintComponent across files -> exit 3.
    let c1 = r#"
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/> .
ex:MyComp a sh:ConstraintComponent ;
    sh:parameter [ sh:path ex:param ] ;
    sh:validator [ a sh:SPARQLAskValidator ; sh:ask "ASK { FILTER(true) }" ] .
"#;
    let err = merge_turtle_sources(&[("c1.ttl", c1), ("c2.ttl", c1)])
        .expect_err("duplicate ConstraintComponent across files must fail");
    assert_eq!(err.exit_code(), 3);
    assert!(matches!(err, ShapeMergeError::IriCollision { .. }), "{err}");

    // 4. Cross-file object reference (a.ttl defines SharedProp, b.ttl references it) -> ALLOWED.
    let def_prop = r#"
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/> .
ex:SharedProp a sh:PropertyShape ;
    sh:path ex:label ;
    sh:minCount 1 .
"#;
    let ref_prop = r#"
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/> .
ex:ConsumerShape a sh:NodeShape ;
    sh:targetClass ex:Item ;
    sh:property ex:SharedProp .
"#;
    merge_turtle_sources(&[("defs.ttl", def_prop), ("use.ttl", ref_prop)])
        .expect("cross-file object reference must be allowed");
}

#[test]
fn yaml_vs_native_ttl_iri_collision_is_refused() {
    let dir = tempfile::tempdir().expect("tempdir");
    let contract_yaml = r#"
metadata:
  version: "1.0.0"
  description: "collision test"
  kind: schema
shape:
  targetClass: Contract
  properties:
    - path: id
      minCount: 1
"#;
    std::fs::write(dir.path().join("dup-v1.yaml"), contract_yaml).expect("write yaml");
    std::fs::create_dir_all(dir.path().join("shapes")).expect("mkdir shapes");
    let conflicting_ttl = r#"
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ont: <https://ont.paiml.dev/v1alpha1/> .
<https://ont.paiml.dev/v1alpha1/shape/dup-v1> a sh:NodeShape ;
    sh:targetClass ont:Contract .
"#;
    std::fs::write(dir.path().join("shapes/dup.ttl"), conflicting_ttl).expect("write ttl");

    let (yaml_shapes, _) = collect_shapes(dir.path()).expect("collect yaml");
    let err = merge_contract_dir_shapes(dir.path(), &yaml_shapes)
        .expect_err("YAML vs native .ttl IRI collision must be refused");
    assert_eq!(err.exit_code(), 3);
    assert!(matches!(err, ShapeMergeError::IriCollision { .. }), "{err}");
}

#[test]
fn post_merge_dx3_refusal_dominates_malformed_regex_and_meta_shacl_rejects_bad_shapes() {
    // 1. Forbidden SPARQL (RAND()) + malformed regex -> exit 3 (Refused dominates Malformed).
    let bad_sparql_and_regex = r#"
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/> .

ex:BadBoth a sh:NodeShape ;
    sh:targetClass ex:Thing ;
    sh:property [
        sh:path ex:name ;
        sh:pattern "[unclosed" ;
    ] ;
    sh:sparql [
        sh:select "SELECT $this WHERE { BIND(RAND() AS ?r) }" ;
    ] .
"#;
    let err = merge_turtle_sources(&[("bad.ttl", bad_sparql_and_regex)])
        .expect_err("RAND() must be refused with exit 3");
    assert_eq!(
        err.exit_code(),
        3,
        "Refused(3) must dominate Malformed(2): {err}"
    );

    // 2. Meta-SHACL violation: sh:PropertyShape missing sh:path -> exit 2 (Malformed).
    let bad_meta = r#"
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/> .

ex:MissingPath a sh:PropertyShape ;
    sh:minCount 1 .
"#;
    let err = merge_turtle_sources(&[("bad_meta.ttl", bad_meta)])
        .expect_err("PropertyShape missing sh:path must fail Meta-SHACL");
    assert_eq!(
        err.exit_code(),
        2,
        "expected Meta-SHACL Malformed(2): {err}"
    );
    assert!(err.to_string().contains("meta-shacl"), "{err}");
}

#[test]
fn rdfc10_canonicalization_is_alpha_invariant_and_roundtrip_idempotent() {
    let variant_a = r#"
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

ex:AlphaShape a sh:NodeShape ;
    sh:targetClass ex:Record ;
    sh:property _:first ;
    sh:property _:second .

_:first sh:path ex:title ; sh:minCount 1 ; sh:datatype xsd:string .
_:second sh:path ex:score ; sh:minInclusive 0 .
"#;

    // Renamed blank nodes + reversed declaration order.
    let variant_b = r#"
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

_:zzz sh:minInclusive 0 ; sh:path ex:score .
_:aaa sh:datatype xsd:string ; sh:minCount 1 ; sh:path ex:title .

ex:AlphaShape sh:property _:zzz ;
    sh:property _:aaa ;
    sh:targetClass ex:Record ;
    a sh:NodeShape .
"#;

    let merged_a = merge_turtle_sources(&[("a.ttl", variant_a)]).expect("merge a");
    let merged_b = merge_turtle_sources(&[("b.ttl", variant_b)]).expect("merge b");
    assert_eq!(
        merged_a.canonical_turtle, merged_b.canonical_turtle,
        "RDFC-1.0 canonical Turtle must be byte-identical across blank-node renames and triple permutations"
    );

    // Fixed-point round-trip idempotence: parse(serialize(g)) -> serialize == serialize(g).
    let mut alloc = BlankAllocator::new();
    let reparsed = parse_turtle(
        &merged_a.canonical_turtle,
        "roundtrip.ttl",
        Source::Turtle(None),
        Texts::Any,
        &mut alloc,
    )
    .expect("canonical turtle must parse cleanly");
    let reserialized = serialize_canonical_turtle(&reparsed);
    assert_eq!(
        merged_a.canonical_turtle, reserialized,
        "RDFC-1.0 canonical serialization must be an exact fixed point"
    );
}

#[test]
fn gate_12_evaluates_native_ttl_shapes_and_catches_planted_violation() {
    let dir = tempfile::tempdir().expect("tempdir");
    // Minimal contract with a YAML shape so Gate 12's pc_shape fires, plus a native .ttl shape.
    let contract_yaml = r#"
metadata:
  version: "1.0.0"
  description: "native ttl gate test"
  kind: schema
shape:
  targetClass: Contract
  properties:
    - path: id
      minCount: 1
"#;
    std::fs::write(dir.path().join("base-v1.yaml"), contract_yaml).expect("write contract");
    std::fs::create_dir_all(dir.path().join("shapes")).expect("mkdir shapes");
    // Native .ttl shape requiring every ont:Contract to carry a non-existent predicate `ont:mustExistNative`.
    let native_ttl = r#"
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ont: <https://ont.paiml.dev/v1alpha1/> .

<https://ont.paiml.dev/v1alpha1/shape/native-must-exist> a sh:NodeShape ;
    sh:targetClass ont:Contract ;
    sh:property [
        sh:path <https://ont.paiml.dev/v1alpha1/mustExistNative> ;
        sh:minCount 1 ;
        sh:message "native ttl shape requires ont:mustExistNative" ;
    ] .
"#;
    std::fs::write(dir.path().join("shapes/native-must-exist.ttl"), native_ttl)
        .expect("write native ttl");

    let outcome = run_shapes_gate(dir.path());
    match outcome {
        ShapesOutcome::Ran { result, findings } => {
            assert_eq!(
                result.verdict,
                Verdict::Fail,
                "armed native .ttl shape violation must fail Gate 12"
            );
            assert!(
                findings
                    .iter()
                    .any(|f| f.message.contains("native-must-exist")
                        && f.message
                            .contains("native ttl shape requires ont:mustExistNative")),
                "expected finding naming native-must-exist, got: {findings:?}"
            );
        }
        other => panic!("expected ShapesOutcome::Ran with Fail verdict, got: {other:?}"),
    }
}

#[test]
fn live_workspace_contracts_merge_passes_dx3_and_meta_shacl_and_matches_tracked_shapes_ttl() {
    let contracts_dir = workspace_contracts_dir();
    let (yaml_shapes, _) = collect_shapes(&contracts_dir).expect("collect workspace shapes");
    let unified = merge_contract_dir_shapes(&contracts_dir, &yaml_shapes)
        .expect("workspace merge must pass DX-3 and Meta-SHACL");
    assert!(unified.check.shapes_n > 0);
    let tracked = std::fs::read_to_string(contracts_dir.join("shapes.ttl"))
        .expect("read tracked contracts/shapes.ttl");
    assert_eq!(
        unified.merged_turtle, tracked,
        "merged shapes.ttl must match tracked contracts/shapes.ttl byte-for-byte"
    );
}
