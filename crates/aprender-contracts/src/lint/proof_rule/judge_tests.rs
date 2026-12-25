use super::*;
use crate::discharge::summary::{current_tree_sha, summary_path, Module, Summary};
use crate::lint::proof_rule::theorems::load;

const LIB: &str = "pub fn scale(x: f32) -> f32 {\n    x * 2.0\n}\npub const TABLE: &str = include_str!(\"../../../assets/t.txt\");\n#[test]\nfn ties_it() {}\n";
const SCOPE: &str = r#"
scope:
  in:
  - { why: code, paths: ["crates/c/**", "Cargo.toml"] }
  out:
  - { why: proofs, paths: ["crates/aprender-contracts-staging/**"] }
  data:
  - { why: a build script reads it, paths: ["contracts/binding.yaml"] }
"#;
/// HEAD's scope when the change takes its own crate out.
const TAKEN_OUT: &str = r#"
scope:
  in:
  - { why: code, paths: ["Cargo.toml"] }
  out:
  - { why: not code any more, paths: ["crates/c/**", "crates/aprender-contracts-staging/**"] }
"#;
const OLD: &str = "theorem old (n : Nat) : n + 0 = n := by simp\n";
const FRESH: &str = "theorem fresh (n : Nat) : 0 + n = n := by simp\n";
const CLAIM: &str = "lean_proofs:\n  - { item: \"c::scale\", theorem: ProvableContracts.T.@, test: \"crates/c/src/lib.rs::ties_it\" }\n";
const BINDS: &str =
    "proof_obligations:\n  - { property: p, lean_theorem: ProvableContracts.T.@ }\n";
const CITES: &str =
    "falsification_tests:\n  - { id: F-1, test: \"cargo test -p c --lib ties_it\" }\n";

fn sh_git(dir: &Path, args: &[&str]) {
    let ok = std::process::Command::new("git")
        .arg("-C")
        .arg(dir)
        .args([
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@t",
            "-c",
            "commit.gpgsign=false",
        ])
        .args(args)
        .env_remove("GIT_DIR")
        .env_remove("GIT_WORK_TREE")
        .env_remove("GIT_INDEX_FILE")
        .status()
        .expect("git")
        .success();
    assert!(ok, "git {args:?}");
}

fn write(dir: &Path, path: &str, text: &str) {
    let at = dir.join(path);
    std::fs::create_dir_all(at.parent().expect("parent")).expect("mkdir");
    std::fs::write(at, text).expect("write");
}

/// Put a file or a folder of BASE's copy where the rule asked for it.
fn copy(from: &Path, to: &Path) {
    if from.is_dir() {
        for entry in std::fs::read_dir(from).expect("dir") {
            let name = entry.expect("entry").file_name();
            copy(&from.join(&name), &to.join(&name));
        }
    } else if from.is_file() {
        std::fs::create_dir_all(to.parent().expect("parent")).expect("mkdir");
        std::fs::copy(from, to).expect("copy");
    }
}

fn module(theorems: &str) -> String {
    format!("namespace ProvableContracts.T\n{theorems}end ProvableContracts.T\n")
}

fn all_three(theorem: &str) -> String {
    format!("{CLAIM}{BINDS}{CITES}").replace('@', theorem)
}

/// A repository of one crate at BASE, a copy of BASE to take files from, and where the rule puts them.
struct Repo {
    root: tempfile::TempDir,
    base: tempfile::TempDir,
    was: tempfile::TempDir,
}

impl Repo {
    fn new() -> Self {
        let dir = || tempfile::tempdir().expect("tempdir");
        let repo = Self {
            root: dir(),
            base: dir(),
            was: dir(),
        };
        let module_path = format!("{LEAN_DIR}/ProvableContracts/T.lean");
        let root_path = format!("{LEAN_DIR}/ProvableContracts.lean");
        for (path, text) in [
            ("Cargo.toml", "[workspace]\nmembers = [\"crates/c\"]\n"),
            ("crates/c/Cargo.toml", "[package]\nname = \"c\"\n"),
            ("crates/c/src/lib.rs", LIB),
            ("assets/t.txt", "1\n"),
            ("contracts/binding.yaml", "a: 1\n"),
            (module_path.as_str(), module(OLD).as_str()),
            (root_path.as_str(), "import ProvableContracts.T\n"),
        ] {
            repo.write(path, text);
            write(repo.base.path(), path, text);
        }
        sh_git(repo.root.path(), &["init", "-q"]);
        repo.commit();
        let head = ["update-ref", "refs/remotes/origin/main", "HEAD"];
        sh_git(repo.root.path(), &head);
        repo
    }

    fn write(&self, path: &str, text: &str) {
        write(self.root.path(), path, text);
    }

    fn commit(&self) {
        sh_git(self.root.path(), &["add", "."]);
        sh_git(self.root.path(), &["commit", "-q", "-m", "c"]);
    }

    /// The module with both theorems, committed, and a green summary of `tree` (the committed one when `None`).
    fn prove(&self, tree: Option<&str>) {
        let both = module(&format!("{OLD}{FRESH}"));
        self.write(&format!("{LEAN_DIR}/ProvableContracts/T.lean"), &both);
        sh_git(self.root.path(), &["add", LEAN_DIR]);
        let lean_commit = ["commit", "-q", "--allow-empty", "-m", "lean"];
        sh_git(self.root.path(), &lean_commit);
        let lean = self.root.path().join(LEAN_DIR);
        let theorems = ["old", "fresh"].map(|n| format!("ProvableContracts.T.{n}"));
        let summary = Summary {
            tree_sha: tree.map(String::from).or_else(|| current_tree_sha(&lean)),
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
        std::fs::write(summary_path(&lean), summary.render()).expect("write");
    }

    /// Judge the work tree with `scope` at HEAD, [`SCOPE`] at BASE and one contract holding `yaml`.
    fn judged(&self, scope: &str, yaml: &str) -> Judged {
        let root = self.root.path();
        let change = Change::read(root).expect("change");
        let scope = Scope::parse(scope).expect("scope");
        let was_scope = Scope::parse(SCOPE).expect("scope");
        let doc = serde_yaml::from_str(&format!("metadata: {{}}\n{yaml}")).expect("yaml");
        let documents = [("c".to_string(), "contracts/c.yaml".to_string(), doc)];
        let extract = |paths: &[&str]| -> Result<(), String> {
            for path in paths {
                copy(&self.base.path().join(path), &self.was.path().join(path));
            }
            Ok(())
        };
        extract(&[LEAN_DIR]).expect("lean");
        let lean = root.join(LEAN_DIR);
        let tree = current_tree_sha(&lean);
        let proofs = load(&lean, &self.was.path().join(LEAN_DIR), tree.as_deref()).expect("trees");
        let input = Input {
            root,
            was_root: self.was.path(),
            extract: &extract,
            change: &change,
            scope: &scope,
            was_scope: Some(&was_scope),
            documents: &documents,
            was_documents: &[],
            proofs: &proofs,
        };
        judge(&input).expect("judged")
    }
}

/// The one finding, which must be of `rule` and hold each of `parts`.
fn one(judged: &Judged, rule: &str, parts: &[&str]) {
    assert_eq!(judged.findings.len(), 1, "{:?}", judged.findings);
    let (got, why) = &judged.findings[0];
    assert_eq!(*got, rule, "{why}");
    for part in parts {
        assert!(why.contains(part), "`{part}` not in: {why}");
    }
}

fn items(judged: &Judged) -> Vec<&str> {
    judged.items.iter().map(String::as_str).collect()
}

#[test]
fn a_changed_function_needs_a_new_theorem_that_is_bound_tested_and_discharged() {
    let repo = Repo::new();
    repo.write("crates/c/src/lib.rs", &LIB.replace("2.0", "3.0"));
    let bare = repo.judged(SCOPE, "");
    assert_eq!(items(&bare), ["c::scale"]);
    let without = ["`c::scale` changed without a proof", "no `lean_proofs:`"];
    one(&bare, "PV-ONT-035", &without);
    let old = repo.judged(SCOPE, &all_three("old"));
    one(&old, "PV-ONT-035", &["already proved"]);
    repo.prove(None);
    let proved = repo.judged(SCOPE, &all_three("fresh"));
    assert!(proved.findings.is_empty(), "{:?}", proved.findings);
    for (left_out, why) in [(BINDS, "is not bound"), (CITES, "same file")] {
        let yaml = all_three("fresh").replace(&left_out.replace('@', "fresh"), "");
        one(&repo.judged(SCOPE, &yaml), "PV-ONT-035", &[why]);
    }
    let module_path = format!("{LEAN_DIR}/ProvableContracts/T.lean");
    repo.write(&module_path, &module(&format!("{OLD}{FRESH}-- more\n")));
    let dirty = repo.judged(SCOPE, &all_three("fresh"));
    one(&dirty, "PV-ONT-035", &["not committed", "pv discharge run"]);
}

#[test]
fn a_comment_needs_nothing_and_a_lean_change_needs_a_fresh_summary() {
    let repo = Repo::new();
    let commented = LIB.replace("pub fn scale", "// a note\n/// Doubles.\npub fn scale");
    repo.write("crates/c/src/lib.rs", &commented);
    let judged = repo.judged(SCOPE, "");
    assert_eq!(items(&judged), Vec::<&str>::new());
    assert!(judged.findings.is_empty(), "{:?}", judged.findings);
    repo.prove(Some("another tree"));
    let stale = repo.judged(SCOPE, "");
    let parts = ["the Lean tree changed", "stale discharge", "274 s"];
    one(&stale, "PV-ONT-035", &parts);
    repo.prove(None);
    let fresh = repo.judged(SCOPE, "");
    assert!(fresh.findings.is_empty(), "{:?}", fresh.findings);
}

#[test]
fn data_the_code_reads_is_part_of_it() {
    let repo = Repo::new();
    repo.write("assets/t.txt", "2\n");
    let read_in = repo.judged(SCOPE, "");
    assert_eq!(items(&read_in), ["file:assets/t.txt"]);
    one(&read_in, "PV-ONT-035", &["file:assets/t.txt"]);
    repo.write("assets/t.txt", "1\n");
    repo.write("contracts/binding.yaml", "a: 2\n");
    let built_in = repo.judged(SCOPE, "");
    assert_eq!(items(&built_in), ["file:contracts/binding.yaml"]);
}

#[test]
fn a_change_cannot_take_itself_out_and_a_new_file_must_be_named() {
    let repo = Repo::new();
    repo.write("crates/c/src/lib.rs", &LIB.replace("2.0", "3.0"));
    let taken_out = repo.judged(TAKEN_OUT, "");
    assert_eq!(items(&taken_out), ["c::scale"]);
    one(&taken_out, "PV-ONT-035", &["`c::scale`"]);
    repo.write("crates/c/src/lib.rs", LIB);
    repo.write("crates/d/src/lib.rs", "pub fn new() {}\n");
    let unnamed = repo.judged(SCOPE, "");
    let parts = ["crates/d/src/lib.rs", "exactly one side"];
    one(&unnamed, "PV-ONT-036", &parts);
}
