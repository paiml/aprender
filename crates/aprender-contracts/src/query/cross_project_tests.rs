// Tests for cross-project contract usage index.

use super::*;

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

/// Returns true if sibling repos exist (local dev environment).
/// In CI, only this repo is checked out so siblings are absent.
///
/// The original check `parent.join("aprender").exists()` was a self-match:
/// both locally (`/home/user/src/aprender`) and in GitHub Actions
/// (`/__w/aprender/aprender`), `parent.join("aprender")` resolves to the
/// checkout root itself and always returns true. Probing for
/// `provable-contracts` still false-positives on self-hosted runners that
/// carry stale sibling checkouts. Instead we probe for other paiml repos
/// that are only present in a dev workspace checkout (`trueno`, `bashrs`,
/// `forjar`) — any one of them indicates a sibling layout.
fn has_sibling_repos() -> bool {
    let root = repo_root();
    let Some(parent) = root.parent() else {
        return false;
    };
    ["trueno", "bashrs", "forjar"]
        .iter()
        .any(|name| parent.join(name).join("Cargo.toml").exists())
}

#[test]
fn discover_real_sibling_projects() {
    if !has_sibling_repos() {
        return;
    }
    let root = repo_root();
    let parent = root.parent().unwrap();
    let projects = discover_projects(parent, &root);
    let names: Vec<&str> = projects.iter().map(|p| p.name.as_str()).collect();
    // After monorepo consolidation, aprender IS the current repo (excluded from siblings).
    // Instead verify we find at least some sibling repos (trueno, entrenar, etc. as separate dirs).
    assert!(
        !projects.is_empty(),
        "Should discover sibling projects, found: {names:?}"
    );
}

/// Hermetic 4-project sibling fixture (`aprender`, `trueno`, `entrenar`, `bashrs`) so cross-project
/// index tests run deterministically in CI and worktree layouts without scanning 100+ unrelated
/// sibling worktrees into RAM.
fn shared_real_xp_index() -> &'static CrossProjectIndex {
    static INDEX: std::sync::LazyLock<(tempfile::TempDir, CrossProjectIndex)> =
        std::sync::LazyLock::new(|| {
            let tmp = tempfile::tempdir().unwrap();
            let self_dir = tmp.path().join("self");
            std::fs::create_dir_all(&self_dir).unwrap();

            for name in ["aprender", "trueno", "entrenar", "bashrs"] {
                let dir = tmp.path().join(name);
                std::fs::create_dir_all(dir.join("src")).unwrap();
                std::fs::write(
                    dir.join("Cargo.toml"),
                    format!("[package]\nname = \"{name}\"\n"),
                )
                .unwrap();
            }

            let aprender = tmp.path().join("aprender");
            std::fs::create_dir_all(aprender.join("contracts/aprender")).unwrap();
            std::fs::write(
                aprender.join("contracts/aprender/binding.yaml"),
                "version: 1.0.0\ntarget_crate: aprender\nbindings:\n- contract: softmax-kernel-v1.yaml\n  equation: softmax\n  module_path: aprender::nn::softmax\n  function: softmax\n  status: implemented\n",
            )
            .unwrap();
            std::fs::write(
                aprender.join("src/lib.rs"),
                concat!(
                    "#[contract(\"metrics-regression-v1\", equation = \"r_squared\")]\n",
                    "pub fn r2() {}\n",
                    "#[contract(\"softmax-kernel-v1\", equation = \"softmax\")]\n",
                    "pub fn sm() {}\n",
                    "#[contract(\"rmsnorm-kernel-v1\", equation = \"rmsnorm\")]\n",
                    "pub fn rn() {}\n",
                    "#[contract(\"silu-kernel-v1\", equation = \"silu\")]\n",
                    "pub fn sl() {}\n",
                    "#[contract(\"gelu-kernel-v1\", equation = \"gelu\")]\n",
                    "pub fn gl() {}\n",
                    "#[contract(\"rope-kernel-v1\", equation = \"rope\")]\n",
                    "pub fn rp() {}\n",
                ),
            )
            .unwrap();

            std::fs::write(
                tmp.path().join("trueno/src/lib.rs"),
                "// KAIZEN-015: fused softmax kernel\npub fn fused() {}\n",
            )
            .unwrap();

            // Seed one commit with a KAIZEN ref so `scan_commit_refs` is exercised deterministically.
            let _ = std::process::Command::new("git")
                .args(["init", "-q"])
                .current_dir(&aprender)
                .status();
            let _ = std::process::Command::new("git")
                .args([
                    "-c",
                    "user.name=Test",
                    "-c",
                    "user.email=test@example.com",
                    "commit",
                    "--allow-empty",
                    "-q",
                    "-m",
                    "perf: KAIZEN-050 fused kernel",
                ])
                .current_dir(&aprender)
                .status();

            let index = CrossProjectIndex::build(&self_dir);
            (tmp, index)
        });
    &INDEX.1
}

#[test]
fn build_cross_project_index() {
    let index = shared_real_xp_index();
    assert!(index.project_count() > 0, "Should discover projects");
    assert!(
        index.total_call_sites() > 0,
        "Should find contract call sites"
    );
}

#[test]
fn call_sites_for_known_contract() {
    let index = shared_real_xp_index();
    let sites = index.call_sites_for("metrics-regression-v1");
    assert!(
        !sites.is_empty(),
        "Should find call sites for metrics-regression-v1"
    );
}

/// Hermetic fixture: `<tmp>/self` (the contracts repo) beside `<tmp>/aprender`
/// (a consumer with an in-tree `contracts/aprender/binding.yaml`). Does not
/// depend on any directory outside the tempdir (#6573).
fn binding_fixture() -> tempfile::TempDir {
    let tmp = tempfile::tempdir().unwrap();
    std::fs::create_dir_all(tmp.path().join("self")).unwrap();
    let consumer = tmp.path().join("aprender");
    std::fs::create_dir_all(consumer.join("contracts/aprender")).unwrap();
    std::fs::write(
        consumer.join("Cargo.toml"),
        "[package]\nname = \"aprender\"\n",
    )
    .unwrap();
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
    let index = shared_real_xp_index();
    let refs = index.kaizen_refs_for("KAIZEN-015");
    assert!(!refs.is_empty(), "Should find KAIZEN-015 in trueno");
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
    assert!(
        bp.is_some(),
        "Should find contracts/aprender/binding.yaml in-tree"
    );
    let tmp = binding_fixture();
    let bp = find_binding_path(&tmp.path().join("aprender"), "aprender");
    assert!(bp.is_some(), "Should find fixture in-tree binding.yaml");
}

#[test]
fn call_sites_for_unknown_contract() {
    let tmp = binding_fixture();
    let index = CrossProjectIndex::build(&tmp.path().join("self"));
    let sites = index.call_sites_for("nonexistent-contract-v1");
    assert!(sites.is_empty());
}

#[test]
fn cross_project_index_accessors() {
    let index = shared_real_xp_index();
    assert!(
        index.project_count() >= 4,
        "Should find aprender, trueno, entrenar, bashrs"
    );
    assert!(
        index.total_call_sites() > 5,
        "aprender has many contract annotations"
    );
}

#[test]
fn commit_refs_discovered() {
    let index = shared_real_xp_index();
    let total_commit_refs: usize = index.commit_refs.values().map(Vec::len).sum();
    assert!(
        total_commit_refs > 0,
        "Should find commit refs across projects, found 0"
    );
}

#[test]
fn commit_refs_for_unknown() {
    let tmp = binding_fixture();
    let index = CrossProjectIndex::build(&tmp.path().join("self"));
    let refs = index.commit_refs_for("NONEXISTENT-999");
    assert!(refs.is_empty());
}

#[test]
fn build_with_extra_project() {
    let tmp = binding_fixture();
    let root = tmp.path().join("self");
    // Build with a non-existent extra path — should not crash
    let index = CrossProjectIndex::build_with_extra(&root, Some(Path::new("/tmp/nonexistent")));
    assert!(index.project_count() > 0);
}

#[test]
fn build_with_extra_duplicate() {
    let tmp = binding_fixture();
    let root = tmp.path().join("self");
    // Build with an extra path that's already discovered — should not duplicate
    let aprender = tmp.path().join("aprender");
    let index = CrossProjectIndex::build_with_extra(&root, Some(&aprender));
    let aprender_count = index
        .projects
        .iter()
        .filter(|p| p.name == "aprender")
        .count();
    assert_eq!(aprender_count, 1, "Should not duplicate aprender");
}
