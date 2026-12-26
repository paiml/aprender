//! Each rule of the gate, met and broken, over a small repo: a workspace crate `srv` (the area `inference`), a Lean
//! tree with one theorem and its summary, and the registry. No Lean runs.

use std::path::Path;
use std::process::Command;

use super::base::{self, Refusal};
use super::judge::{locate, lowered, Tree, Verdict};
use super::registry::{Registry, Removed, REGISTRY_FILE};

const THEOREM: &str = "ProvableContracts.A.holds";
const PROVED: &str = "{theorem: A.holds, status: proved}";
const EXEMPT: &str = "{theorem: none, status: not-applicable, reason: reads a file from the disk, test: 'crates/srv/src/lib.rs::checks'}";

/// `(id, lean entry)`; an empty entry writes no `lean:`.
fn contract(obligations: &[(&str, &str)]) -> String {
    let mut s = String::from(
        "metadata:\n  version: \"1.0.0\"\n  description: d\n  references: [r]\nequations:\n  e:\n    formula: x\nproof_obligations:\n",
    );
    for (id, lean) in obligations {
        s.push_str(&format!(
            "- id: {id}\n  type: invariant\n  property: {id} holds\n"
        ));
        if !lean.is_empty() {
            s.push_str(&format!("  lean: {lean}\n"));
        }
    }
    s
}

struct Repo(tempfile::TempDir);

impl Repo {
    /// Base: `a.yaml` with P (proved), X (exempt) and O (open); one open obligation recorded.
    fn new() -> Self {
        let r = Self(tempfile::tempdir().expect("tempdir"));
        r.write("Cargo.toml", "[workspace]\nmembers = [\"crates/*\"]\n");
        r.write("crates/srv/Cargo.toml", "[package]\nname = \"srv\"\n");
        r.write(
            "crates/srv/src/lib.rs",
            "#[test]\nfn checks() {}\n#[test]\n#[ignore]\nfn sleeps() {}\n",
        );
        r.write(
            "contracts/a.yaml",
            &contract(&[("P", PROVED), ("X", EXEMPT), ("O", "")]),
        );
        r.write(
            &format!("contracts/{REGISTRY_FILE}"),
            r#"{"command": "c",
                "code": {"inference": {"paths": ["crates/srv/"], "modules": ["srv"]}},
                "open": {"inference": 1},
                "contracts": {"inference": ["a.yaml"]}}"#,
        );
        r.write("lean/ProvableContracts/Theorems/A.lean", "theorem holds\n");
        r.write(
            "lean/Challenge/A.lean",
            "theorem _root_.PvlChallenge.ProvableContracts.A.holds : True\n",
        );
        r.git(&["init", "-q", "-b", "main"]);
        r.commit("base");
        r.discharge();
        r.commit("summary");
        r.git(&["checkout", "-q", "-b", "work"]);
        r
    }

    fn root(&self) -> &Path {
        self.0.path()
    }

    fn write(&self, rel: &str, text: &str) {
        let p = self.root().join(rel);
        std::fs::create_dir_all(p.parent().expect("parent")).expect("mkdir");
        std::fs::write(p, text).expect("write");
    }

    fn git(&self, args: &[&str]) -> String {
        let o = Command::new("git")
            .args([
                "-c",
                "user.name=t",
                "-c",
                "user.email=t@t",
                "-c",
                "commit.gpgsign=false",
            ])
            .args(args)
            .current_dir(self.root())
            .output()
            .expect("git");
        assert!(o.status.success(), "{args:?}: {o:?}");
        String::from_utf8_lossy(&o.stdout).trim().to_string()
    }

    fn commit(&self, message: &str) {
        self.git(&["add", "-A"]);
        self.git(&["commit", "-q", "--no-verify", "-m", message]);
    }

    /// What `pv discharge run` would write for HEAD.
    fn discharge(&self) {
        let sha = self.git(&["rev-parse", "HEAD:lean"]);
        let file = "ProvableContracts/Theorems/A.lean";
        let bytes = std::fs::read(self.root().join("lean").join(file)).expect("read");
        let hash = blake3::hash(&bytes).to_hex();
        self.write(
            "discharge-summary.json",
            &format!(
                r#"{{"tree_sha": "{sha}", "toolchain": null, "mathlib_rev": null, "build_exit": 0, "lake_exit": 0,
                    "leanchecker_exit": 0, "axioms_ok": true, "escapes_ok": true, "challenges_closed": "1/1",
                    "modules": [{{"path": "{file}", "blake3": "{hash}", "theorems": ["{THEOREM}"]}}]}}"#
            ),
        );
    }

    fn registry(&self, change: impl FnOnce(&mut Registry)) {
        let dir = self.root().join("contracts");
        let mut reg = Registry::load(&dir).expect("registry");
        change(&mut reg);
        std::fs::write(dir.join(REGISTRY_FILE), reg.render()).expect("write");
    }

    fn tree(&self) -> Tree {
        let (root, contracts) = locate(&self.root().join("contracts")).expect("locate");
        let registry = Registry::load(&root.join(&contracts)).expect("registry");
        Tree {
            root,
            contracts,
            registry,
        }
    }

    fn judge(&self) -> Verdict {
        let tree = self.tree();
        let base = base::read(&tree.root, &tree.contracts, "main").expect("base");
        tree.judge(&base).expect("judged")
    }

    fn accepts(&self) -> Verdict {
        let v = self.judge();
        assert_eq!(v.rejects, Vec::<String>::new());
        v
    }

    /// Fails with exactly the findings that hold these texts, in this order.
    fn rejects(&self, want: &[&str]) {
        let got = self.judge().rejects;
        assert_eq!(got.len(), want.len(), "{got:#?}");
        for (g, w) in got.iter().zip(want) {
            assert!(g.contains(w), "`{g}` does not say `{w}`");
        }
    }
}

fn removed(what: &str) -> Removed {
    Removed {
        what: what.into(),
        reason: "said twice, b.yaml keeps it".into(),
    }
}

#[test]
fn an_untouched_tree_passes_with_its_counts() {
    let v = Repo::new().accepts();
    let t = &v.tallies["inference"];
    assert_eq!(
        (t.contracts, t.silent, t.proved, t.exempt, t.open),
        (1, 0, 1, 1, 1)
    );
}

/// Only P's claim changes; O stays the one recorded open obligation.
#[test]
fn a_proof_counts_only_with_every_link() {
    let claims = [
        (
            "{theorem: A.other, status: proved}",
            "lists no theorem `A.other`",
        ),
        ("{theorem: A.holds, status: wip}", "`lean.status: wip`"),
        ("{theorem: A.holds, status: sorry}", "`lean.status: sorry`"),
    ];
    for (lean, why) in claims {
        let r = Repo::new();
        r.write("contracts/a.yaml", &contract(&[("P", lean), ("X", EXEMPT)]));
        r.registry(|g| g.removed.push(removed("a.yaml#O")));
        r.rejects(&[why]);
    }
    let full = "{theorem: ProvableContracts.A.holds, status: proved}";
    let r = Repo::new();
    r.write("contracts/a.yaml", &contract(&[("P", full), ("X", EXEMPT)]));
    r.registry(|g| g.removed.push(removed("a.yaml#O")));
    r.accepts();
}

#[test]
fn a_statement_no_challenge_pins_is_open() {
    let r = Repo::new();
    r.write("lean/Challenge/A.lean", "-- nothing\n");
    r.commit("unpinned");
    r.discharge();
    r.rejects(&["2 open obligations, 1 recorded"]);
}

#[test]
fn a_stale_or_red_summary_proves_nothing() {
    let r = Repo::new();
    r.write("lean/ProvableContracts/Theorems/A.lean", "theorem holds'\n");
    // Not committed: HEAD's tree is still the discharged one, the file is not.
    r.rejects(&["2 open obligations"]);
    r.commit("changed proof");
    r.rejects(&["2 open obligations"]);
    r.discharge();
    r.accepts();
    let summary = r.root().join("discharge-summary.json");
    let text = std::fs::read_to_string(&summary).expect("read");
    r.write(
        "discharge-summary.json",
        &text.replace("\"lake_exit\": 0", "\"lake_exit\": 1"),
    );
    r.rejects(&["2 open obligations"]);
    std::fs::remove_file(summary).expect("remove");
    r.rejects(&["2 open obligations"]);
}

#[test]
fn an_exemption_needs_a_reason_and_a_test_that_runs() {
    let cases = [
        ("status: not-applicable", "does not say why"),
        ("status: not-applicable, reason: n/a, test: 'crates/srv/src/lib.rs::checks'", "does not say why"),
        ("status: not-applicable, reason: reads a file from the disk", "names no Rust test"),
        ("status: not-applicable, reason: reads a file from the disk, test: 'crates/srv/src/lib.rs::gone'", "does not exist"),
        ("status: not-applicable, reason: reads a file from the disk, test: 'crates/srv/src/lib.rs::sleeps'", "ignore"),
    ];
    for (lean, why) in cases {
        let r = Repo::new();
        let lean = format!("{{theorem: none, {lean}}}");
        r.write(
            "contracts/a.yaml",
            &contract(&[("P", PROVED), ("X", &lean)]),
        );
        r.registry(|g| g.removed.push(removed("a.yaml#O")));
        r.rejects(&[why]);
    }
}

#[test]
fn a_changed_contract_has_nothing_open() {
    let r = Repo::new();
    let text = contract(&[("P", PROVED), ("X", EXEMPT), ("O", "")]);
    r.write("contracts/a.yaml", &format!("# touched\n{text}"));
    r.rejects(&["a.yaml changed and O is open"]);
    // Committed or not is the same change.
    r.commit("touched");
    r.rejects(&["a.yaml changed and O is open"]);
    r.write(
        "contracts/a.yaml",
        &contract(&[("P", PROVED), ("X", EXEMPT), ("O", PROVED)]),
    );
    r.accepts();
}

#[test]
fn a_renamed_contract_is_a_changed_contract() {
    let r = Repo::new();
    r.git(&["mv", "contracts/a.yaml", "contracts/z.yaml"]);
    r.rejects(&[
        "a.yaml is listed in an area and cannot be read",
        "z.yaml is in no area",
        "a.yaml#P",
        "a.yaml#X",
        "a.yaml#O",
    ]);
    let list = |g: &mut Registry| {
        g.contracts
            .insert("inference".into(), ["z.yaml".to_string()].into());
    };
    r.registry(list);
    r.rejects(&["z.yaml changed and O is open"]);
    let all = contract(&[("P", PROVED), ("X", EXEMPT), ("O", PROVED)]);
    r.write("contracts/z.yaml", &all);
    r.accepts();
}

#[test]
fn a_new_contract_of_an_area_must_be_listed_and_closed() {
    let r = Repo::new();
    let open = contract(&[("N", "")]);
    // Any of the three ties is enough.
    r.write(
        "contracts/n.yaml",
        &format!("# crates/srv/src/lib.rs\n{open}"),
    );
    r.rejects(&["n.yaml is in no area (inference: its text names `crates/srv/`)"]);
    r.write(
        "contracts/n.yaml",
        &format!("# cargo test -p srv --lib\n{open}"),
    );
    r.rejects(&["n.yaml is in no area (inference: its text names `-p srv`)"]);
    // A longer package name is another package, and without a tie the contract is only named.
    r.write(
        "contracts/n.yaml",
        &format!("# cargo test -p srv-other\n{open}"),
    );
    assert!(r.accepts().notes[0].contains("n.yaml is new and in no area"));
    r.write(
        "contracts/binding.yaml",
        "version: '1'\ntarget_crate: srv\nbindings:\n- {contract: n.yaml, equation: e, module_path: 'srv::x', status: implemented}\n",
    );
    r.rejects(&["n.yaml is in no area (inference: binding.yaml binds it to `srv::x`)"]);
    std::fs::remove_file(r.root().join("contracts/binding.yaml")).expect("remove");
    r.write(
        "crates/srv/src/lib.rs",
        "#[contract(\"n\", equation = \"e\")]\n#[test]\nfn checks() {}\n",
    );
    r.rejects(&["n.yaml is in no area (inference: named in crates/srv/src/lib.rs)"]);
    // Listed: it is judged. Outside with a reason: it is not.
    let list = |g: &mut Registry| {
        let of = g.contracts.get_mut("inference").expect("area");
        of.insert("n.yaml".into());
    };
    r.registry(list);
    r.rejects(&[
        "2 open obligations, 1 recorded",
        "n.yaml changed and N is open",
    ]);
    r.write("contracts/n.yaml", &contract(&[("N", PROVED)]));
    r.accepts();
    r.registry(|g| {
        g.contracts
            .get_mut("inference")
            .expect("area")
            .remove("n.yaml");
        g.outside.insert("n.yaml".into(), "x".into());
    });
    r.rejects(&["n.yaml is under `outside` without a written reason"]);
    r.registry(|g| {
        g.outside
            .insert("n.yaml".into(), "a rule about release notes".into());
    });
    r.accepts();
}

#[test]
fn the_recorded_number_only_falls() {
    let r = Repo::new();
    r.registry(|g| {
        g.open.insert("inference".into(), 2);
    });
    r.rejects(&["the recorded number was raised by hand, 1 to 2"]);
    let r = Repo::new();
    r.write(
        "contracts/a.yaml",
        &contract(&[("P", PROVED), ("X", EXEMPT), ("O", PROVED)]),
    );
    let v = r.accepts();
    let next = lowered(&r.tree().registry, &v).expect("one lower");
    assert_eq!(next.open["inference"], 0);
    r.registry(|g| *g = next);
    let v = r.accepts();
    assert_eq!(lowered(&r.tree().registry, &v), None);
    // A number that is too low is a rise, and `lowered` never raises one.
    let r = Repo::new();
    r.registry(|g| {
        g.open.insert("inference".into(), 0);
    });
    r.rejects(&["1 open obligations, 0 recorded"]);
    assert_eq!(lowered(&r.tree().registry, &r.judge()), None);
}

#[test]
fn a_removal_is_recorded_in_the_same_change() {
    let less = contract(&[("P", PROVED), ("X", EXEMPT)]);
    let r = Repo::new();
    r.write("contracts/a.yaml", &less);
    r.rejects(&["a.yaml#O was removed"]);
    r.registry(|g| {
        g.removed.push(Removed {
            what: "a.yaml#O".into(),
            reason: "gone".into(),
        });
    });
    r.rejects(&["a.yaml#O is under `removed` without a written reason"]);
    r.registry(|g| g.removed = vec![removed("a.yaml#O")]);
    assert_eq!(r.accepts().notes, ["removed with a reason: a.yaml#O"]);

    // A record that was already at the base covers nothing new.
    let r = Repo::new();
    r.registry(|g| g.removed = vec![removed("a.yaml#O")]);
    r.commit("old record");
    r.git(&["branch", "-f", "main"]);
    r.write("contracts/a.yaml", &less);
    r.rejects(&["a.yaml#O was removed"]);
}

#[test]
fn a_whole_contract_leaves_only_with_a_record() {
    let r = Repo::new();
    std::fs::remove_file(r.root().join("contracts/a.yaml")).expect("remove");
    r.registry(|g| {
        g.contracts.insert("inference".into(), [].into());
    });
    r.rejects(&["a.yaml#P was removed", "a.yaml#X", "a.yaml#O"]);
    r.registry(|g| g.removed.push(removed("a.yaml")));
    r.accepts();

    // The file stays, the area drops it: the same thing.
    let r = Repo::new();
    r.registry(|g| {
        g.contracts.insert("inference".into(), [].into());
        g.outside
            .insert("a.yaml".into(), "it is about something else".into());
    });
    r.rejects(&["a.yaml#P was removed", "a.yaml#X", "a.yaml#O"]);
}

#[test]
fn the_code_of_an_area_does_not_shrink_unseen() {
    let r = Repo::new();
    r.registry(|g| {
        g.code.get_mut("inference").expect("area").modules.clear();
    });
    r.rejects(&["code:srv was removed"]);
    r.registry(|g| g.removed.push(removed("code:srv")));
    r.accepts();
}

#[test]
fn a_code_change_alone_is_information() {
    let r = Repo::new();
    r.write("crates/srv/src/new.rs", "fn f() {}\n");
    let v = r.accepts();
    assert_eq!(
        v.notes,
        ["inference: 1 file(s) of its code changed and none of its contracts"]
    );
}

#[test]
fn a_changed_statement_is_named() {
    let r = Repo::new();
    let all = contract(&[("P", PROVED), ("X", EXEMPT), ("O", PROVED)]);
    r.write("contracts/a.yaml", &all.replace("P holds", "nothing much"));
    assert_eq!(r.accepts().notes, ["a.yaml#P states something else now"]);
}

#[test]
fn a_base_that_is_not_there_is_no_pass() {
    let r = Repo::new();
    let read = base::read(r.root(), "contracts", "origin/main");
    assert!(matches!(read, Err(Refusal::NoBase(_))));
}

/// A checkout one commit deep shares no commit with the ref: the ref itself is the base.
#[test]
fn without_a_common_commit_the_ref_is_the_base() {
    let r = Repo::new();
    let tip = base::read(r.root(), "contracts", "main").expect("base").sha;
    r.git(&["checkout", "-q", "--orphan", "alone"]);
    r.commit("no common commit");
    let base = base::read(r.root(), "contracts", "main").expect("base");
    assert_eq!((base.sha, base.changes), (tip, vec![]));
    std::fs::write(r.root().join("new.txt"), "x").expect("write");
    let base = base::read(r.root(), "contracts", "main").expect("base");
    assert_eq!(base.changes.len(), 1);
}

/// The change that brings the registry has no numbers to compare with; the count already holds.
#[test]
fn the_first_registry_starts_the_gate() {
    let r = Repo::new();
    let path = r.root().join("contracts").join(REGISTRY_FILE);
    let text = std::fs::read_to_string(&path).expect("read");
    std::fs::remove_file(&path).expect("remove");
    r.commit("before the gate");
    r.git(&["branch", "-f", "main"]);
    std::fs::write(&path, text).expect("write");
    assert!(r.accepts().notes[0].starts_with("the gate starts here"));
    r.registry(|g| {
        g.open.insert("inference".into(), 0);
    });
    r.rejects(&["1 open obligations, 0 recorded"]);
}

/// This repo's own registry is sound: every listed contract is there, every tie is placed, no number is exceeded.
#[test]
fn the_registry_of_this_repo_holds() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../contracts");
    if !dir.join(REGISTRY_FILE).is_file() {
        return; // a published crate has no contracts beside it
    }
    let (root, contracts) = locate(&dir).expect("locate");
    let registry = Registry::load(&dir).expect("registry");
    assert_eq!(registry.defects(&root), Vec::<String>::new());
    let files = super::evidence::contract_files(&dir);
    for c in registry
        .contracts
        .values()
        .flatten()
        .chain(registry.outside.keys())
    {
        assert!(files.contains(c), "{contracts}/{c} is listed and not there");
    }
}
