//! Integration tests for the unified `gate_graph` RDF extractor (`paiml/aprender#8380`).
//!
//! Covers:
//! - Unified extraction of gate/action contracts, `forjar.yaml`, and `.github/workflows/*.yml`
//!   into one deterministic, byte-identical, blank-node-free N-Triples graph.
//! - Planted faults for all three extractors:
//!   1. A workflow file excluded by an expected-list / glob mismatch (`UNMEASURED`, names file).
//!   2. A `forjar.yaml` with an unparseable resource (`UNMEASURED`, names file).
//!   3. A gate contract with an unknown YAML key (`UNMEASURED`, names file).
//! - Unallowlisted CI workflow step extracted with `ci:stepClass = "none"`.

use std::path::{Path, PathBuf};
use std::process::Command;

use provable_contracts::ontology::extract::ci_step_extract::ci;
use provable_contracts::ontology::extract::forjar_extract::fj;
use provable_contracts::ontology::extract::gate_contract::gate;
use provable_contracts::ontology::extract::gate_graph::{extract_all, GateGraphExpected};
use provable_contracts::ontology::rdf::Term;

fn crate_fixture(rel: &str) -> String {
    let p = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(rel);
    std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("read {}: {e}", p.display()))
}

fn build_git_repo(files: &[(&str, &str)]) -> tempfile::TempDir {
    let dir = tempfile::tempdir().expect("tempdir");
    let run = |args: &[&str]| {
        let st = Command::new("git")
            .arg("-C")
            .arg(dir.path())
            .args(args)
            .status()
            .expect("git");
        assert!(st.success(), "git {args:?} failed");
    };
    run(&["init", "-q"]);
    run(&["config", "user.email", "test@example.com"]);
    run(&["config", "user.name", "Test"]);
    for (rel, body) in files {
        let p: PathBuf = dir.path().join(rel);
        if let Some(parent) = p.parent() {
            std::fs::create_dir_all(parent).expect("mkdir");
        }
        std::fs::write(&p, body).expect("write");
        run(&["add", rel]);
    }
    run(&["commit", "-q", "-m", "fixture"]);
    dir
}

fn conforming_files() -> Vec<(&'static str, String)> {
    let gate_yaml = crate_fixture("gate_extract/conforming/contracts/gates/fmt-gate.yaml");
    let action_yaml = crate_fixture("gate_extract/conforming/contracts/actions/release-tag.yaml");
    let forjar_yaml = "version: '1.0'\nname: test\nresources:\n  fmt-gate:\n    type: gate\n  release-tag:\n    type: action\n    depends_on:\n      - fmt-gate\n".to_string();
    let ci_yaml = "name: CI\non: push\njobs:\n  check:\n    runs-on: ubuntu-latest\n    steps:\n      - id: checkout\n        uses: actions/checkout@v4\n      - id: gate\n        run: forjar gate fmt-gate\n      - id: adhoc\n        run: echo custom-step\n".to_string();
    vec![
        ("contracts/gates/fmt-gate.yaml", gate_yaml),
        ("contracts/actions/release-tag.yaml", action_yaml),
        ("forjar.yaml", forjar_yaml),
        (".github/workflows/ci.yml", ci_yaml),
    ]
}

#[test]
fn unified_gate_graph_is_deterministic_and_combines_all_three_extractors() {
    let owned = conforming_files();
    let refs: Vec<(&str, &str)> = owned.iter().map(|(k, v)| (*k, v.as_str())).collect();
    let repo = build_git_repo(&refs);

    let (g1, stats1) = extract_all(repo.path(), None).expect("first extract succeeds");
    let (g2, stats2) = extract_all(repo.path(), None).expect("second extract succeeds");
    assert_eq!(stats1, stats2);
    assert_eq!(stats1.gate_contract_files, 2);
    assert_eq!(stats1.forjar_files, 1);
    assert!(!g1.has_blank_nodes(), "must contain zero blank nodes");

    let nt1 = g1.to_ntriples();
    assert_eq!(nt1, g2.to_ntriples(), "two runs must be byte-identical");
    assert!(!nt1.contains("_:"), "N-Triples must contain no blank nodes");

    // All three vocabularies present in one graph.
    assert!(!g1.instances_of(&gate("Contract")).is_empty());
    assert!(!g1.instances_of(&fj("Resource")).is_empty());
    assert!(!g1.instances_of(&ci("Step")).is_empty());

    // Unallowlisted step is extracted with class "none".
    let step_classes: Vec<&Term> = g1
        .iter()
        .filter(|t| t.predicate == ci("stepClass"))
        .map(|t| &t.object)
        .collect();
    assert!(step_classes.contains(&&Term::string("allowlisted_setup")));
    assert!(step_classes.contains(&&Term::string("forjar_gate")));
    assert!(step_classes.contains(&&Term::string("none")));
}

#[test]
fn planted_fault_workflow_glob_mismatch_is_unmeasured() {
    let owned = conforming_files();
    let refs: Vec<(&str, &str)> = owned.iter().map(|(k, v)| (*k, v.as_str())).collect();
    let repo = build_git_repo(&refs);

    let bad_expected = GateGraphExpected {
        gate_contracts: None,
        forjar_files: None,
        workflows: Some(vec![".github/workflows/typo.yml".to_string()]),
    };
    let err = extract_all(repo.path(), Some(&bad_expected)).expect_err("must fail closed");
    assert!(err.starts_with("UNMEASURED:"), "got: {err}");
    assert!(
        err.contains("ci.yml") || err.contains("typo.yml"),
        "got: {err}"
    );
}

#[test]
fn planted_fault_unparseable_forjar_resource_is_unmeasured() {
    let mut owned = conforming_files();
    owned[2].1 = "version: '1.0'\nname: bad\nresources:\n  broken:\n    type: [not, a, scalar]\n"
        .to_string();
    let refs: Vec<(&str, &str)> = owned.iter().map(|(k, v)| (*k, v.as_str())).collect();
    let repo = build_git_repo(&refs);

    let err = extract_all(repo.path(), None).expect_err("must fail closed");
    assert!(err.starts_with("UNMEASURED:"), "got: {err}");
    assert!(err.contains("forjar.yaml"), "must name file, got: {err}");
}

#[test]
fn planted_fault_contract_unknown_key_is_unmeasured() {
    let mut owned = conforming_files();
    owned[0].1.push_str("\nunknown_extra_field: oops\n");
    let refs: Vec<(&str, &str)> = owned.iter().map(|(k, v)| (*k, v.as_str())).collect();
    let repo = build_git_repo(&refs);

    let err = extract_all(repo.path(), None).expect_err("must fail closed");
    assert!(err.starts_with("UNMEASURED:"), "got: {err}");
    assert!(err.contains("fmt-gate.yaml"), "must name file, got: {err}");
}

#[test]
fn glob_pathspec_does_not_match_nested_yaml_under_gates_or_workflows() {
    let mut owned = conforming_files();
    owned.push((
        "contracts/gates/nested/ignored.yaml",
        "not: a top-level gate".to_string(),
    ));
    owned.push((
        ".github/workflows/nested/ignored.yml",
        "not: a top-level workflow".to_string(),
    ));
    let refs: Vec<(&str, &str)> = owned.iter().map(|(k, v)| (*k, v.as_str())).collect();
    let repo = build_git_repo(&refs);

    let (_g, stats) = extract_all(repo.path(), None).expect("nested files ignored by :(glob)");
    assert_eq!(stats.gate_contract_files, 2);
}
