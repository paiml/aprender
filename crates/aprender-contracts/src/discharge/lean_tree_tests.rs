//! `metadata.lean_tree`: a contract is judged against the Lean tree it names, and only there.

use super::*;

/// `lean` (main) and `lean-aeneas`, one theorem each, and one contract for each.
fn fixture(second: &str) -> tempfile::TempDir {
    let d = tempfile::tempdir().expect("tempdir");
    let put = |rel: &str, text: &str| {
        let p = d.path().join(rel);
        std::fs::create_dir_all(p.parent().expect("parent")).expect("mkdir");
        std::fs::write(p, text).expect("write");
    };
    for (dir, t) in [("lean", "main_thm"), ("lean-aeneas", "rust_thm")] {
        let module = "ProvableContracts.Theorems.K.A";
        put(
            &format!("{dir}/ProvableContracts.lean"),
            &format!("import {module}\n"),
        );
        put(
            &format!("{dir}/ProvableContracts/Theorems/K/A.lean"),
            &format!("namespace ProvableContracts.K\ntheorem {t} : True := trivial\nend ProvableContracts.K\n"),
        );
    }
    put("lean-aeneas/formalization.yaml", "tree: aeneas\n");
    put(
        "contracts/main-v1.yaml",
        "metadata:\n  version: 1.0.0\nequations:\n  e:\n    lean_theorem: ProvableContracts.K.main_thm\n",
    );
    put(
        "contracts/rust-v1.yaml",
        &format!("metadata:\n  version: 1.0.0\n  lean_tree: {second}\nequations:\n  e:\n    lean_theorem: ProvableContracts.K.rust_thm\n"),
    );
    d
}

fn bound(d: &tempfile::TempDir, dir: &str) -> (Vec<String>, Vec<String>) {
    let tree = Tree::load(&d.path().join(dir)).expect("tree");
    let b = bind(&tree, &d.path().join("contracts"));
    (
        b.roots.into_iter().map(|r| r.fqn).collect(),
        b.missing.into_iter().map(|(stem, _)| stem).collect(),
    )
}

#[test]
fn each_tree_binds_its_own_contracts() {
    let d = fixture("aeneas");
    let none: Vec<String> = Vec::new();
    assert_eq!(
        bound(&d, "lean"),
        (vec!["ProvableContracts.K.main_thm".into()], none.clone())
    );
    assert_eq!(
        bound(&d, "lean-aeneas"),
        (vec!["ProvableContracts.K.rust_thm".into()], none)
    );
}

/// A misspelt tree must not make a contract disappear from every check.
#[test]
fn a_tree_that_is_not_there_is_missing_not_skipped() {
    let d = fixture("aeneass");
    assert_eq!(bound(&d, "lean").1, vec!["rust-v1".to_string()]);
}
