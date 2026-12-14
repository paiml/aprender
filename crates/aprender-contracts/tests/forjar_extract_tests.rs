//! TDD tests for `forjar_extract` (aprender#8380, Slice 2).

use std::path::{Path, PathBuf};
use std::process::Command;

use provable_contracts::ontology::extract::forjar_extract::{
    discover_forjar_files, extract_file_into, extract_from_files, extract_repo, fj,
    git_ls_forjar_files, independent_resource_key_count, resource_iri, ForjarError,
};
use provable_contracts::ontology::rdf::{Graph, Term, RDF_TYPE};

fn extract_file(file: &str, yaml: &str) -> Result<Graph, ForjarError> {
    let mut g = Graph::new();
    extract_file_into(&mut g, file, yaml)?;
    Ok(g)
}

fn fixture_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/forjar_extract")
}

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("crates/aprender-contracts is two levels below workspace root")
        .to_path_buf()
}

fn read_fixture(rel: &str) -> String {
    let p = fixture_root().join(rel);
    std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("failed to read {}: {e}", p.display()))
}

fn git_init_and_commit(dir: &Path, files: &[(&str, &str)]) {
    let run = |args: &[&str]| {
        let st = Command::new("git")
            .arg("-C")
            .arg(dir)
            .args(args)
            .status()
            .expect("git command runs");
        assert!(st.success(), "git {args:?} failed");
    };
    run(&["init", "-q"]);
    run(&["config", "user.email", "test@example.com"]);
    run(&["config", "user.name", "Test"]);
    for (rel, body) in files {
        let p = dir.join(rel);
        if let Some(parent) = p.parent() {
            std::fs::create_dir_all(parent).expect("create parent dir");
        }
        std::fs::write(&p, body).expect("write fixture file");
        run(&["add", rel]);
    }
    run(&["commit", "-q", "-m", "fixture"]);
}

#[test]
fn conforming_fixture_matches_expected_ntriples_and_is_deterministic() {
    let yaml = read_fixture("conforming/forjar.yaml");
    let expected = read_fixture("conforming/expected.nt");

    let g1 = extract_file("conforming/forjar.yaml", &yaml).expect("conforming fixture extracts");
    let g2 = extract_file("conforming/forjar.yaml", &yaml).expect("second extraction succeeds");

    assert!(!g1.has_blank_nodes(), "must emit zero blank nodes");
    let nt1 = g1.to_ntriples();
    let nt2 = g2.to_ntriples();
    assert!(!nt1.contains("_:"), "serialized output has no blank nodes");
    assert_eq!(nt1, nt2, "extractions must be byte-identical");
    assert_eq!(nt1, expected, "output must match checked-in expected.nt");

    // Verify all required classes and predicates are populated.
    assert_eq!(g1.instances_of(&fj("GateResource")).len(), 1);
    assert_eq!(g1.instances_of(&fj("ActionResource")).len(), 1);
    assert_eq!(g1.instances_of(&fj("Loop")).len(), 2);
    assert_eq!(g1.instances_of(&fj("Resource")).len(), 5);
    assert!(g1
        .instances_of(&fj("GateResource"))
        .contains(&&Term::iri(resource_iri(
            "conforming/forjar.yaml",
            "check-gate"
        ))));
    assert_eq!(
        g1.objects(
            &resource_iri("conforming/forjar.yaml", "verify-hosts"),
            &fj("dependsOn"),
        )
        .len(),
        2
    );
}

#[test]
fn real_repo_forjar_files_extract_cleanly() {
    let root = workspace_root();
    let files = [
        "crates/aprender-contracts-staging/lean/forjar.yaml".to_string(),
        "scripts/qwen4-oracle/forjar.yaml".to_string(),
        "crates/aprender-contracts/tests/fixtures/forjar_extract/conforming/forjar.yaml"
            .to_string(),
    ];
    let discovered: Vec<PathBuf> = files.iter().map(|f| root.join(f)).collect();
    let g = extract_from_files(&root, &discovered, &files).expect("real repo forjar files extract");
    assert!(!g.has_blank_nodes());
    assert!(g.instances_of(&fj("Resource")).len() >= 11);
    assert!(g
        .objects(
            &resource_iri("scripts/qwen4-oracle/forjar.yaml", "qwen4-oracle-build"),
            &fj("dependsOn"),
        )
        .contains(&&Term::iri(resource_iri(
            "scripts/qwen4-oracle/forjar.yaml",
            "qwen4-oracle-patch",
        ))));
}

#[test]
fn planted_fault_unparseable_resource_is_unmeasured_and_named() {
    let yaml = read_fixture("fault_unparseable.forjar.yaml");
    let err = extract_file("fault_unparseable.forjar.yaml", &yaml)
        .expect_err("unparseable resource must fail");
    let msg = err.to_string();
    assert!(msg.contains("UNMEASURED"), "got: {msg}");
    assert!(msg.contains("fault_unparseable.forjar.yaml"), "got: {msg}");
}

#[test]
fn planted_fault_non_mapping_resource_names_file_and_key() {
    let yaml = "version: '1.0'\nresources:\n  bad-res: \"not-a-mapping\"\n";
    let err = extract_file("nonmap/forjar.yaml", yaml).expect_err("non-mapping resource must fail");
    let msg = err.to_string();
    assert!(msg.contains("UNMEASURED"), "got: {msg}");
    assert!(msg.contains("nonmap/forjar.yaml"), "got: {msg}");
    assert!(msg.contains("bad-res"), "got: {msg}");
}

#[test]
fn planted_fault_unknown_resource_kind_is_unmeasured_and_named() {
    let yaml = read_fixture("fault_unknown_kind.forjar.yaml");
    let err = extract_file("fault_unknown_kind.forjar.yaml", &yaml)
        .expect_err("unknown resource kind must fail");
    let msg = err.to_string();
    assert!(msg.contains("UNMEASURED"), "got: {msg}");
    assert!(msg.contains("fault_unknown_kind.forjar.yaml"), "got: {msg}");
    assert!(msg.contains("mystery-widget"), "got: {msg}");
}

#[test]
fn planted_fault_malformed_depends_on_is_unmeasured_and_named() {
    let yaml = read_fixture("fault_bad_depends_on.forjar.yaml");
    let err = extract_file("fault_bad_depends_on.forjar.yaml", &yaml)
        .expect_err("scalar depends_on must fail");
    let msg = err.to_string();
    assert!(msg.contains("UNMEASURED"), "got: {msg}");
    assert!(
        msg.contains("fault_bad_depends_on.forjar.yaml"),
        "got: {msg}"
    );
    assert!(msg.contains("bad-dep-task"), "got: {msg}");

    let empty_dep = "version: '1.0'\nresources:\n  t:\n    type: task\n    depends_on: [\"\"]\n";
    let err2 = extract_file("empty_dep/forjar.yaml", empty_dep).expect_err("empty dep must fail");
    assert!(err2.to_string().contains("UNMEASURED"));
    assert!(err2.to_string().contains("empty_dep/forjar.yaml"));
    assert!(err2.to_string().contains("t"));
}

#[test]
fn planted_fault_glob_excluded_and_file_count_mismatch_are_unmeasured() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let conforming = read_fixture("conforming/forjar.yaml");
    let extra = read_fixture("fault_glob_excluded.forjar.yaml");
    git_init_and_commit(
        tmp.path(),
        &[("a/forjar.yaml", &conforming), ("b/forjar.yaml", &extra)],
    );

    // Healthy full extraction succeeds via git ls-files cross-check.
    let full = extract_repo(tmp.path()).expect("full repo extracts cleanly");
    assert_eq!(full.instances_of(&fj("Resource")).len(), 6);

    // Simulate a glob typo that misses b/forjar.yaml in discovery while git ls-files sees both.
    let tracked = git_ls_forjar_files(tmp.path()).expect("git ls-files");
    assert_eq!(tracked, vec!["a/forjar.yaml", "b/forjar.yaml"]);
    let missing_disc = vec![tmp.path().join("a/forjar.yaml")];
    let err_missing = extract_from_files(tmp.path(), &missing_disc, &tracked)
        .expect_err("glob-excluded file must fail");
    let msg_missing = err_missing.to_string();
    assert!(msg_missing.contains("UNMEASURED"), "got: {msg_missing}");
    assert!(msg_missing.contains("b/forjar.yaml"), "got: {msg_missing}");

    // Also test extra untracked file discovered on disk not in git ls-files.
    let untracked = tmp.path().join("c/forjar.yaml");
    std::fs::create_dir_all(untracked.parent().expect("parent")).expect("mkdir");
    std::fs::write(&untracked, &extra).expect("write untracked");
    let disc_all = discover_forjar_files(tmp.path());
    assert_eq!(disc_all.len(), 3);
    let err_extra = extract_repo(tmp.path()).expect_err("extra untracked file must fail");
    let msg_extra = err_extra.to_string();
    assert!(msg_extra.contains("UNMEASURED"), "got: {msg_extra}");
    assert!(msg_extra.contains("c/forjar.yaml"), "got: {msg_extra}");
}

#[test]
fn independent_resource_key_count_handles_blocks_comments_and_mismatches() {
    let yaml_with_blocks = "\
# leading comment
version: '1.0'
description: |
  multiline header
resources: # inline comment
  # comment inside resources
  one:
    type: task
    command: |
      echo line1
      echo line2
  two:
    type: gate
    depends_on:
      - one
policy:
  failure: stop_on_first
";
    assert_eq!(independent_resource_key_count(yaml_with_blocks), Ok(2));

    let mut g = Graph::new();
    let count = extract_file_into(&mut g, "blk/forjar.yaml", yaml_with_blocks)
        .expect("block scalar forjar extracts");
    assert_eq!(count, 2);
    assert_eq!(
        g.objects(&resource_iri("blk/forjar.yaml", "two"), RDF_TYPE)
            .len(),
        2
    );

    // Duplicate key or missing resources section is rejected with UNMEASURED.
    let dup = "resources:\n  dup:\n    type: file\n  dup:\n    type: file\n";
    let dup_err = extract_file("dup/forjar.yaml", dup).expect_err("duplicate key must fail");
    assert!(dup_err.to_string().contains("UNMEASURED"));
    assert!(dup_err.to_string().contains("dup/forjar.yaml"));

    let missing_res = "version: '1.0'\nname: empty\n";
    let missing_err =
        extract_file("nores/forjar.yaml", missing_res).expect_err("missing resources");
    assert!(missing_err.to_string().contains("UNMEASURED"));
    assert!(missing_err.to_string().contains("nores/forjar.yaml"));
}

#[cfg(unix)]
#[test]
fn symlink_loops_and_symlinked_dirs_do_not_hang_or_mismatch() {
    use std::os::unix::fs::symlink;

    let tmp = tempfile::tempdir().expect("tempdir");
    let conforming = read_fixture("conforming/forjar.yaml");
    git_init_and_commit(tmp.path(), &[("real/forjar.yaml", &conforming)]);
    symlink(".", tmp.path().join("l1")).expect("symlink l1");
    symlink(".", tmp.path().join("l2")).expect("symlink l2");
    symlink("real", tmp.path().join("linkdir")).expect("symlink linkdir");

    let run = |args: &[&str]| {
        let st = Command::new("git")
            .arg("-C")
            .arg(tmp.path())
            .args(args)
            .status()
            .expect("git");
        assert!(st.success(), "git {args:?} failed");
    };
    run(&["add", "l1", "l2", "linkdir"]);
    run(&["commit", "-q", "-m", "symlinks"]);

    let disc = discover_forjar_files(tmp.path());
    assert_eq!(disc, vec![tmp.path().join("real/forjar.yaml")]);
    let g = extract_repo(tmp.path()).expect("symlinks must not hang or mismatch");
    assert_eq!(g.instances_of(&fj("Resource")).len(), 5);
}

#[test]
fn trimmed_duplicate_resource_ids_are_rejected_as_unmeasured() {
    let yaml =
        "version: '1.0'\nresources:\n  \"dup\":\n    type: file\n  \"dup \":\n    type: task\n";
    let err = extract_file("dup_ws/forjar.yaml", yaml).expect_err("trimmed collision must fail");
    let msg = err.to_string();
    assert!(msg.contains("UNMEASURED"), "got: {msg}");
    assert!(msg.contains("dup_ws/forjar.yaml"), "got: {msg}");
    assert!(msg.contains("dup"), "got: {msg}");
}

#[test]
fn non_ascii_utf8_paths_extract_cleanly_from_git_repo() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let conforming = read_fixture("conforming/forjar.yaml");
    git_init_and_commit(tmp.path(), &[("café/forjar.yaml", &conforming)]);

    let tracked = git_ls_forjar_files(tmp.path()).expect("git ls-files");
    assert_eq!(tracked, vec!["café/forjar.yaml"]);
    let g = extract_repo(tmp.path()).expect("UTF-8 path must extract cleanly");
    assert_eq!(g.instances_of(&fj("Resource")).len(), 5);
}

#[test]
fn extract_file_into_is_atomic_on_error() {
    let conforming = read_fixture("conforming/forjar.yaml");
    let mut g = extract_file("seed/forjar.yaml", &conforming).expect("seed");
    let before_len = g.len();
    let before_nt = g.to_ntriples();

    let partial_bad = "\
version: '1.0'
resources:
  a-ok:
    type: task
  b-bad:
    type: unknown_xyz
";
    let err = extract_file_into(&mut g, "partial/forjar.yaml", partial_bad)
        .expect_err("bad second resource must fail");
    assert!(err.to_string().contains("UNMEASURED"));
    assert!(err.to_string().contains("b-bad"));
    assert_eq!(g.len(), before_len, "graph len must remain unchanged");
    assert_eq!(
        g.to_ntriples(),
        before_nt,
        "graph triples must be untouched"
    );

    let dup_bad = "resources:\n  a-ok:\n    type: task\n  a-ok:\n    type: task\n";
    let err2 =
        extract_file_into(&mut g, "dup/forjar.yaml", dup_bad).expect_err("duplicate key must fail");
    assert!(err2.to_string().contains("UNMEASURED"));
    assert_eq!(g.len(), before_len);
    assert_eq!(g.to_ntriples(), before_nt);
}

#[test]
fn multiline_quoted_yaml_and_dir_target_parity_extract_cleanly() {
    let yaml = "\
description: \"hello
resources:
  fake: 1\"
note: it's fine
resources:
  one:
    type: task
    command: \"echo hello
  world \\\"ok\\\"
col0\"
  two:
    type: gate
    command: 'it''s
  multiline'
";
    assert_eq!(independent_resource_key_count(yaml), Ok(2));
    let g = extract_file("mq/forjar.yaml", yaml).expect("multiline quotes extract");
    assert_eq!(g.instances_of(&fj("Resource")).len(), 2);

    let tmp = tempfile::tempdir().expect("tempdir");
    let extra = read_fixture("fault_glob_excluded.forjar.yaml");
    git_init_and_commit(
        tmp.path(),
        &[
            ("forjar.yaml/x", "not-a-forjar-manifest"),
            ("forjar.yaml/forjar.yaml", &extra),
            ("target/forjar.yaml", &extra),
        ],
    );
    let tracked = git_ls_forjar_files(tmp.path()).expect("git ls-files");
    assert_eq!(
        tracked,
        vec!["forjar.yaml/forjar.yaml", "target/forjar.yaml"]
    );
    let repo_g = extract_repo(tmp.path()).expect("dir/target parity succeeds");
    assert_eq!(repo_g.instances_of(&fj("Resource")).len(), 2);

    // Cargo target/ cache with CACHEDIR.TAG is ignored cleanly during discovery.
    let cache = tempfile::tempdir().expect("cache tempdir");
    git_init_and_commit(cache.path(), &[("a/forjar.yaml", &extra)]);
    std::fs::create_dir_all(cache.path().join("target")).expect("mkdir target");
    std::fs::write(
        cache.path().join("target/CACHEDIR.TAG"),
        "Signature: 8a477f597d28d172789f06886806bc55\n",
    )
    .expect("write CACHEDIR.TAG");
    std::fs::write(cache.path().join("target/forjar.yaml"), &extra).expect("write cached copy");
    let cache_g = extract_repo(cache.path()).expect("Cargo target cache skipped");
    assert_eq!(cache_g.instances_of(&fj("Resource")).len(), 1);
}
