// Tests for cross-project contract usage index.

use super::*;
use crate::query::planted_tree::{commit, PlantedTree};

#[test]
fn extract_contract_stem_basic() {
    let content = r#"#[contract("softmax-kernel-v1", equation = "softmax")]"#;
    assert_eq!(
        extract_contract_stem(content),
        Some("softmax-kernel-v1".to_string())
    );
}

#[test]
fn extract_contract_stem_with_yaml() {
    let content = r#"contract("rmsnorm-kernel-v1.yaml", equation = "rmsnorm")"#;
    assert_eq!(
        extract_contract_stem(content),
        Some("rmsnorm-kernel-v1".to_string())
    );
}

#[test]
fn extract_equation_basic() {
    let content = r#"#[contract("softmax-kernel-v1", equation = "softmax")]"#;
    assert_eq!(extract_equation(content), Some("softmax".to_string()));
}

#[test]
fn extract_equation_missing() {
    let content = r#"#[contract("softmax-kernel-v1")]"#;
    assert_eq!(extract_equation(content), None);
}

#[test]
fn extract_patterns_kaizen() {
    let patterns = extract_patterns("// KAIZEN-050: fused softmax backward");
    assert_eq!(patterns, vec!["KAIZEN-050"]);
}

#[test]
fn extract_patterns_contract_id() {
    let patterns = extract_patterns("// C-XENT-002: refs softmax-kernel-v1");
    assert_eq!(patterns, vec!["C-XENT-002"]);
}

#[test]
fn extract_patterns_multiple() {
    let patterns = extract_patterns("KAIZEN-050 and KAIZEN-051 and C-SM-001");
    assert_eq!(patterns.len(), 3);
    assert!(patterns.contains(&"KAIZEN-050".to_string()));
    assert!(patterns.contains(&"KAIZEN-051".to_string()));
    assert!(patterns.contains(&"C-SM-001".to_string()));
}

#[test]
fn extract_patterns_none() {
    let patterns = extract_patterns("just regular code");
    assert!(patterns.is_empty());
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap()
}

/// The index of a planted checkout. The tree is returned so that it outlives the index.
fn planted_index() -> (PlantedTree, CrossProjectIndex) {
    let tree = PlantedTree::new();
    let index = CrossProjectIndex::build(&tree.path("checkout"));
    (tree, index)
}

fn names(projects: &[ProjectEntry]) -> Vec<&str> {
    projects.iter().map(|p| p.name.as_str()).collect()
}

#[test]
fn discover_real_sibling_projects() {
    let tree = PlantedTree::new();
    let root = tree.path("checkout").canonicalize().expect("checkout");
    let projects = discover_projects(root.parent().expect("parent"), &root);
    // Not the checkout itself, and not the folder without a Cargo.toml.
    assert_eq!(names(&projects), ["aprender", "entrenar", "trueno"]);
    let bound: Vec<bool> = projects.iter().map(|p| p.has_binding).collect();
    assert_eq!(bound, [false, true, false]);
}

#[test]
fn build_cross_project_index() {
    let (_tree, index) = planted_index();
    assert_eq!(index.project_count(), 3);
    // Three in aprender and one in trueno; none from the checkout.
    assert_eq!(index.total_call_sites(), 4);
}

#[test]
fn call_sites_for_known_contract() {
    let (_tree, index) = planted_index();
    let sites = index.call_sites_for("metrics-regression-v1");
    assert_eq!(sites.len(), 1);
    assert_eq!(sites[0].project, "aprender");
    assert_eq!(sites[0].file, "src/metrics/mod.rs");
    assert_eq!(sites[0].line, 1);
    assert_eq!(sites[0].equation.as_deref(), Some("r_squared"));
}

/// Hermetic fixture: `<tmp>/self` (the contracts repo) beside `<tmp>/aprender`
/// (a consumer with an in-tree `contracts/aprender/binding.yaml`). Does not
/// depend on any directory outside the tempdir (#6573).
fn binding_fixture() -> tempfile::TempDir {
    let tmp = tempfile::tempdir().unwrap();
    std::fs::create_dir_all(tmp.path().join("self")).unwrap();
    let consumer = tmp.path().join("aprender");
    std::fs::create_dir_all(consumer.join("contracts/aprender")).unwrap();
    std::fs::write(consumer.join("Cargo.toml"), "[package]\nname = \"aprender\"\n").unwrap();
    std::fs::write(
        consumer.join("contracts/aprender/binding.yaml"),
        "version: 1.0.0\ntarget_crate: aprender\nbindings:\n- contract: softmax-kernel-v1.yaml\n  equation: softmax\n  module_path: aprender::nn::softmax\n  function: softmax\n  status: implemented\n",
    )
    .unwrap();
    tmp
}

#[test]
fn binding_refs_for_aprender() {
    let tmp = binding_fixture();
    let index = CrossProjectIndex::build(&tmp.path().join("self"));
    let refs = index.binding_refs_for("softmax-kernel-v1");
    assert!(!refs.is_empty(), "Should find binding ref for softmax");
    assert_eq!(refs[0].project, "aprender");
}

#[test]
fn kaizen_refs_in_trueno() {
    let (_tree, index) = planted_index();
    let refs = index.kaizen_refs_for("KAIZEN-015");
    assert_eq!(refs.len(), 1);
    assert_eq!(refs[0].project, "trueno");
    assert_eq!(refs[0].file, "src/lib.rs");
    assert_eq!(refs[0].line, 1);
    // KAIZEN-016 stands in a commit message only.
    assert!(index.kaizen_refs_for("KAIZEN-016").is_empty());
}

#[test]
fn parse_contract_annotation_line() {
    let line = "/home/user/aprender/src/metrics/mod.rs:39:#[provable_contracts_macros::contract(\"metrics-regression-v1\", equation = \"r_squared\")]";
    let project_path = Path::new("/home/user/aprender");
    let site = parse_contract_annotation(line, "aprender", project_path).unwrap();
    assert_eq!(site.contract_stem, "metrics-regression-v1");
    assert_eq!(site.equation, Some("r_squared".to_string()));
    assert_eq!(site.line, 39);
    assert_eq!(site.project, "aprender");
}

#[test]
fn find_binding_path_real() {
    // The real in-tree binding of this monorepo, no sibling dirs involved.
    let bp = find_binding_path(&repo_root(), "aprender");
    assert!(bp.is_some(), "Should find contracts/aprender/binding.yaml in-tree");
    let tmp = binding_fixture();
    let bp = find_binding_path(&tmp.path().join("aprender"), "aprender");
    assert!(bp.is_some(), "Should find fixture in-tree binding.yaml");
}

#[test]
fn call_sites_for_unknown_contract() {
    let (_tree, index) = planted_index();
    assert_eq!(index.total_call_sites(), 4, "the tree has call sites");
    assert!(index.call_sites_for("nonexistent-contract-v1").is_empty());
}

#[test]
fn cross_project_index_accessors() {
    let (_tree, index) = planted_index();
    assert_eq!(index.project_count(), 3);
    assert_eq!(index.total_call_sites(), 4);
    assert_eq!(index.call_sites_for("softmax-kernel-v1").len(), 2);
    assert_eq!(index.binding_refs_for("softmax-kernel-v1").len(), 1);
}

#[test]
fn commit_refs_discovered() {
    let (_tree, index) = planted_index();
    let total: usize = index.commit_refs.values().map(Vec::len).sum();
    assert_eq!(total, 2, "trueno's one commit names two patterns");
    for pattern in ["KAIZEN-016", "C-SM-001"] {
        let refs = index.commit_refs_for(pattern);
        assert_eq!(refs.len(), 1, "{pattern}");
        assert_eq!(refs[0].project, "trueno");
        assert_eq!(refs[0].commit_hash.len(), 12);
    }
}

#[test]
fn commit_refs_for_unknown() {
    let (_tree, index) = planted_index();
    let known = index.commit_refs_for("KAIZEN-016");
    assert_eq!(known.len(), 1, "the tree has commit refs");
    assert!(index.commit_refs_for("NONEXISTENT-999").is_empty());
}

#[test]
fn commit_refs_inside_a_git_hook() {
    const CHECKOUT: &str = "PLANTED_CHECKOUT_UNDER_A_HOOK";
    // The child half: it has the variables of a hook, and the other tests keep theirs.
    if let Some(checkout) = std::env::var_os(CHECKOUT) {
        let index = CrossProjectIndex::build(Path::new(&checkout));
        let own = index.commit_refs_for("KAIZEN-016").len();
        let hooks = index.commit_refs_for("C-HOOK-999").len();
        assert_eq!((own, hooks), (1, 0), "trueno's commit, not the hook's");
        return;
    }
    let tree = PlantedTree::new();
    let hooked = tree.path("elsewhere/hooked");
    std::fs::create_dir_all(&hooked).expect("mkdir");
    commit(&hooked, "chore: C-HOOK-999");
    let module = module_path!().split_once("::").expect("inside the crate").1;
    let test = format!("{module}::commit_refs_inside_a_git_hook");
    let child = std::process::Command::new(std::env::current_exe().expect("test binary"))
        .args(["--exact", &test])
        .env(CHECKOUT, tree.path("checkout"))
        .env("GIT_DIR", hooked.join(".git"))
        .env("GIT_COMMON_DIR", hooked.join(".git"))
        .env("GIT_WORK_TREE", tree.path("no-such/work-tree"))
        .env("GIT_INDEX_FILE", hooked.join(".git/index"))
        .output()
        .expect("run this test again");
    let said = String::from_utf8_lossy(&child.stdout);
    assert!(child.status.success(), "{said}");
    assert!(said.contains("1 passed"), "the child ran no test: {said}");
}

#[test]
fn build_with_extra_project() {
    let tree = PlantedTree::new();
    let missing = tree.path("no-such-project");
    // Build with a non-existent extra path — should not crash, and adds nothing.
    let index = CrossProjectIndex::build_with_extra(&tree.path("checkout"), Some(&missing));
    assert_eq!(names(&index.projects), ["aprender", "entrenar", "trueno"]);
}

#[test]
fn build_with_extra_duplicate() {
    let tree = PlantedTree::new();
    let found = tree.path("aprender");
    // Build with an extra path that's already discovered — should not duplicate.
    let index = CrossProjectIndex::build_with_extra(&tree.path("checkout"), Some(&found));
    assert_eq!(names(&index.projects), ["aprender", "entrenar", "trueno"]);
    assert_eq!(index.total_call_sites(), 4);
}
