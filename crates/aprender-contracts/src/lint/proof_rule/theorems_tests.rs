use super::*;
use crate::discharge::summary::{Module, Summary};

const HEAD: &str = r"
namespace ProvableContracts.T
theorem old (n : Nat) : n + 0 = n := by simp
theorem renamed (n : Nat) : n + 0 = n := by simp
theorem fresh (n : Nat) : 0 + n = n := by simp
theorem nothing : True := trivial
theorem echo (a : Nat) : a = a := rfl
theorem bound : let x := 1; x = 1 := rfl
theorem bound_instance : letI x := 1; x = 1 := rfl
theorem unlisted (n : Nat) : n * 1 = n := by simp
theorem one_is_two : 1 = 2 := rfl
end ProvableContracts.T
";

const BASE: &str = r"
namespace ProvableContracts.T
theorem old (n : Nat) : n + 0 = n := by simp
end ProvableContracts.T
";

/// A Lean dir holding one module, and beside it a green summary of tree `t` listing every theorem but `unlisted`.
fn side(source: &str) -> tempfile::TempDir {
    let root = tempfile::tempdir().expect("tempdir");
    let lean = root.path().join("lean");
    std::fs::create_dir_all(lean.join("ProvableContracts")).expect("mkdir");
    std::fs::write(
        lean.join("ProvableContracts.lean"),
        "import ProvableContracts.T\n",
    )
    .expect("write");
    std::fs::write(lean.join("ProvableContracts/T.lean"), source).expect("write");
    let theorems = ["old", "renamed", "fresh", "nothing", "echo", "bound"]
        .map(|n| format!("ProvableContracts.T.{n}"));
    let summary = Summary {
        tree_sha: Some("t".to_string()),
        build_exit: Some(0),
        lake_exit: Some(0),
        leanchecker_exit: Some(0),
        axioms_ok: true,
        escapes_ok: true,
        challenges_closed: Some("1/1".to_string()),
        modules: vec![Module {
            path: "ProvableContracts/T.lean".to_string(),
            blake3: "b".to_string(),
            theorems: theorems.to_vec(),
        }],
        ..Summary::default()
    };
    std::fs::write(root.path().join("discharge-summary.json"), summary.render()).expect("write");
    root
}

fn refusal(head_tree: &str, theorem: &str) -> Option<String> {
    let (head, base) = (side(HEAD), side(BASE));
    let proofs = load(
        &head.path().join("lean"),
        &base.path().join("lean"),
        Some(head_tree),
    )
    .expect("trees");
    proofs.refusal(&format!("ProvableContracts.T.{theorem}"))
}

#[test]
fn a_new_statement_that_is_discharged_counts_and_nothing_else_does() {
    assert_eq!(refusal("t", "fresh"), None);
    for (theorem, why) in [
        ("old", "already proved"),
        ("renamed", "already proved"),
        ("nothing", "says nothing"),
        ("echo", "says nothing"),
        ("bound", "`let`"),
        ("bound_instance", "`let`"),
        ("unlisted", "not in the discharge summary"),
        ("one_is_two", "not in the discharge summary"),
        ("gone", "no theorem"),
    ] {
        let got = refusal("t", theorem).unwrap_or_default();
        assert!(got.contains(why), "{theorem}: {got:?}");
    }
    let stale = refusal("another tree", "fresh").unwrap_or_default();
    assert!(
        stale.contains("stale discharge")
            && stale.contains("pv discharge run")
            && stale.contains("274 s"),
        "{stale}"
    );
}

/// A theorem that is only written down, `1 = 2 := rfl`, counts in no state of the summary.
#[test]
fn a_name_in_the_tree_is_no_proof_without_a_green_summary() {
    let (head, base) = (side(HEAD), side(BASE));
    let summary = head.path().join("discharge-summary.json");
    let refused = || {
        let proofs = load(
            &head.path().join("lean"),
            &base.path().join("lean"),
            Some("t"),
        )
        .expect("trees");
        proofs
            .refusal("ProvableContracts.T.one_is_two")
            .expect("refused")
    };
    let green = std::fs::read_to_string(&summary).expect("summary");
    std::fs::write(
        &summary,
        green.replace("\"build_exit\": 0", "\"build_exit\": 1"),
    )
    .expect("write");
    assert!(refused().contains("red discharge"), "{}", refused());
    std::fs::remove_file(&summary).expect("remove");
    assert!(
        refused().contains("discharge-summary.json"),
        "{}",
        refused()
    );
}
