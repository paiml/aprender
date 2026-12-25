use std::path::Path;

use crate::lint::proof_rule::scope::SCOPE_FILE;
use crate::lint::ratchet_gates::RatchetOutcome;
use crate::lint::refinement_gate::{run_refinement_gate, LEAN_DIR};
use crate::lint::rules::RuleSeverity;
use crate::lint::GateExtra;

const SCOPE: &str = "scope:\n  in:\n  - { why: code, paths: [\"crates/c/**\"] }\n  out:\n  - { why: proofs, paths: [\"crates/aprender-contracts-staging/**\"] }\n";

/// What the gate said.
struct Said {
    passed: bool,
    rule: bool,
    items: usize,
    /// The entries let through as inner counters.
    counters: u64,
    findings: Vec<(String, String)>,
}

fn gate(root: &Path) -> Said {
    match run_refinement_gate(&root.join("contracts")) {
        RatchetOutcome::Ran { result, findings } => {
            let passed = result.passed;
            let Some(GateExtra::Refinement(c)) = result.extra else {
                panic!("no counters")
            };
            // A note is not a violation.
            let refused = findings.iter().filter(|f| f.severity != RuleSeverity::Info);
            assert_eq!(refused.count(), c.violations);
            let report = serde_json::to_value(&c).expect("json");
            let counters = report
                .get("inner_counters")
                .and_then(serde_json::Value::as_u64);
            let findings = findings.into_iter().map(|f| (f.rule_id, f.message));
            Said {
                passed,
                rule: c.proof_rule,
                items: c.proof_items,
                counters: counters.unwrap_or(0),
                findings: findings.collect(),
            }
        }
        RatchetOutcome::Declined(why) => panic!("declined: {why}"),
    }
}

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

fn write(root: &Path, path: &str, text: &str) {
    let at = root.join(path);
    std::fs::create_dir_all(at.parent().expect("parent")).expect("mkdir");
    std::fs::write(at, text).expect("write");
}

/// Make the work tree BASE.
fn commit(root: &Path) {
    sh_git(root, &["add", "."]);
    sh_git(root, &["commit", "-q", "-m", "c"]);
    sh_git(root, &["update-ref", "refs/remotes/origin/main", "HEAD"]);
}

fn scope_at() -> String {
    format!("contracts/{SCOPE_FILE}")
}

/// A repository with one crate, a Lean root and a record of no models.
fn repo() -> tempfile::TempDir {
    let d = tempfile::tempdir().expect("tempdir");
    for (path, text) in [
        (format!("{LEAN_DIR}/formalization.yaml"), "models: []\n"),
        (format!("{LEAN_DIR}/ProvableContracts.lean"), ""),
        ("contracts/c.yaml".to_string(), "x: 1\n"),
        (
            "crates/c/Cargo.toml".to_string(),
            "[package]\nname = \"c\"\n",
        ),
        (
            "crates/c/src/lib.rs".to_string(),
            "pub fn f() -> u32 {\n    1\n}\n",
        ),
    ] {
        write(d.path(), &path, text);
    }
    sh_git(d.path(), &["init", "-q"]);
    commit(d.path());
    d
}

#[test]
fn the_gate_asks_for_proofs_only_where_a_scope_contract_is() {
    let d = repo();
    write(
        d.path(),
        "crates/c/src/lib.rs",
        "pub fn f() -> u32 {\n    2\n}\n",
    );
    let off = gate(d.path());
    assert!(off.passed && !off.rule, "{:?}", off.findings);
    write(d.path(), &scope_at(), SCOPE);
    let on = gate(d.path());
    assert!(!on.passed && on.rule && on.items == 1, "{:?}", on.findings);
    assert_eq!(on.findings.len(), 1, "{:?}", on.findings);
    assert_eq!(on.findings[0].0, "PV-ONT-035");
    assert!(on.findings[0].1.contains("`c::f` changed without a proof"));
    // A scope that does not read is not an empty scope.
    write(d.path(), &scope_at(), "scope: {}\n");
    let broken = gate(d.path());
    assert!(!broken.passed, "{:?}", broken.findings);
    assert!(broken.findings[0]
        .1
        .contains("the proof rule could not run"));
}

#[test]
fn a_change_cannot_take_the_rule_away_and_a_rule_that_cannot_look_fails() {
    let d = repo();
    write(d.path(), &scope_at(), SCOPE);
    commit(d.path());
    let clean = gate(d.path());
    assert!(
        clean.passed && clean.rule && clean.items == 0,
        "{:?}",
        clean.findings
    );
    std::fs::remove_file(d.path().join(scope_at())).expect("remove");
    let removed = gate(d.path());
    assert!(!removed.passed && removed.rule, "{:?}", removed.findings);
    assert!(removed.findings[0].1.contains("was removed"));
    // The models' half declines. Where the rule is on that fails: a declined gate would read as skipped.
    write(d.path(), &scope_at(), SCOPE);
    std::fs::remove_file(d.path().join(LEAN_DIR).join("formalization.yaml")).expect("remove");
    let declined = gate(d.path());
    let has = |said: &Said, part: &str| said.findings.iter().any(|(_, why)| why.contains(part));
    assert!(!declined.passed && has(&declined, "the refinement gate could not run"));
    // No git, so no BASE: both halves say so.
    let bare = tempfile::tempdir().expect("tempdir");
    write(bare.path(), &scope_at(), SCOPE);
    write(
        bare.path(),
        &format!("{LEAN_DIR}/formalization.yaml"),
        "models: []\n",
    );
    let blind = gate(bare.path());
    assert!(!blind.passed && has(&blind, "no BASE to compare with"));
    assert!(
        has(&blind, "the proof rule could not run"),
        "{:?}",
        blind.findings
    );
}

/// Two functions, a test that runs and one that is switched off.
const COUNTS: &str = "pub fn depth(s: &str) -> usize {\n    s.len()\n}\npub fn price(x: u32) -> u32 {\n    x\n}\n#[test]\nfn ties_it() {}\n#[test]\n#[ignore]\nfn never_runs() {}\n";
const CODE: &str = "crates/c/src/lib.rs";
const CONTRACT: &str = "contracts/c.yaml";

/// A repository of [`COUNTS`] as BASE, with the rule on.
fn counting() -> tempfile::TempDir {
    let d = repo();
    let workspace = "[workspace]\nmembers = [\"crates/c\"]\n";
    write(d.path(), "Cargo.toml", workspace);
    write(d.path(), CODE, COUNTS);
    write(d.path(), &scope_at(), SCOPE);
    commit(d.path());
    d
}

/// Change the body of `depth`.
fn deepen(root: &Path, body: &str) {
    write(
        root,
        CODE,
        &COUNTS.replace("    s.len()", &format!("    {body}")),
    );
}

/// A contract with one counter entry that cites its own test.
fn entry(item: &str, test: &str, form: &str) -> String {
    format!(
        "inner_counters:\n  - {{ item: \"{item}\", counter: nesting, why: only the walk reads it, \
         test: \"{CODE}::{test}\", form: \"{form}\" }}\nfalsification_tests:\n  - {{ id: F-1, test: \
         \"cargo test -p c --lib {test}\" }}\n"
    )
}

/// One finding holds every part.
fn has(said: &Said, parts: &[&str]) -> bool {
    let all = |why: &str| parts.iter().all(|p| why.contains(p));
    said.findings.iter().any(|(_, why)| all(why))
}

/// The form the gate prints for the item it refuses.
fn form_of(said: &Said, item: &str) -> String {
    let mut about = said.findings.iter().filter(|(_, why)| why.contains(item));
    about
        .find_map(|(_, why)| why.split("[form ").nth(1))
        .and_then(|rest| rest.split(']').next())
        .unwrap_or_else(|| panic!("no form printed for {item}: {:?}", said.findings))
        .to_string()
}

/// Change `depth` and take the form its refusal prints.
fn deepened() -> (tempfile::TempDir, String) {
    let d = counting();
    deepen(d.path(), "s.len() + 1");
    let form = form_of(&gate(d.path()), "`c::depth`");
    (d, form)
}

#[test]
fn an_inner_counter_with_a_test_owes_no_theorem_and_its_name_is_printed() {
    let (d, form) = deepened();
    write(d.path(), CONTRACT, &entry("c::depth", "ties_it", &form));
    let said = gate(d.path());
    assert!(said.passed && said.counters == 1, "{:?}", said.findings);
    assert_eq!(said.findings.len(), 1, "{:?}", said.findings);
    assert_eq!(said.findings[0].0, "PV-ONT-037");
    let parts = [
        "`c::depth`",
        "inner counter",
        "`nesting`",
        "only the walk reads it",
        CONTRACT,
    ];
    assert!(has(&said, &parts), "{:?}", said.findings);
    // The entry was for that form. The next change of the item is not covered.
    deepen(d.path(), "s.len() + 2");
    let stale = gate(d.path());
    assert!(!stale.passed && stale.counters == 0, "{:?}", stale.findings);
    let parts = [
        "`c::depth` changed without a proof",
        "judged for form",
        &form,
    ];
    assert!(has(&stale, &parts), "{:?}", stale.findings);
    // One entry is one item, not its neighbours.
    let both = COUNTS.replace("    s.len()", "    s.len() + 1");
    write(d.path(), CODE, &both.replace("    x\n", "    x + 1\n"));
    let two = gate(d.path());
    assert!(!two.passed && two.counters == 1, "{:?}", two.findings);
    assert!(has(&two, &["`c::price` changed without a proof"]));
}

#[test]
fn an_entry_needs_a_test_that_exists_runs_and_is_cited_in_its_own_file() {
    let (d, form) = deepened();
    let good = entry("c::depth", "ties_it", &form);
    let uncited = good.split("falsification_tests").next().expect("the entry");
    for (yaml, why) in [
        (entry("c::depth", "gone", &form), "gone` does not exist"),
        (entry("c::depth", "never_runs", &form), "never_runs"),
        (uncited.to_string(), "same file"),
    ] {
        write(d.path(), CONTRACT, &yaml);
        let said = gate(d.path());
        assert!(!said.passed && said.counters == 0, "{:?}", said.findings);
        let parts = ["`c::depth` changed without a proof", why];
        assert!(has(&said, &parts), "{why}: {:?}", said.findings);
    }
}

#[test]
fn an_entry_is_no_way_round_the_rule() {
    let (d, form) = deepened();
    let good = entry("c::depth", "ties_it", &form);
    let claim = format!(
        "lean_proofs:\n  - {{ item: \"c::depth\", theorem: T.t, test: \"{CODE}::ties_it\" }}\n"
    );
    for (yaml, parts) in [
        (format!("{good}{claim}"), ["`c::depth`", "has both"]),
        (
            entry("c::*", "ties_it", &form),
            ["`c::*`", "does not change"],
        ),
        (
            entry("c::price", "ties_it", &form),
            ["`c::price`", "does not change"],
        ),
        (
            entry(&format!("file:{CODE}"), "ties_it", &form),
            ["file:", "never a file"],
        ),
        (
            good.replace("form:", "until: 2030, form:"),
            ["`inner_counters` is not", "until"],
        ),
        (
            good.replace("inner_counters:", "inner_counter:"),
            ["`c::depth` changed without", "[form "],
        ),
    ] {
        write(d.path(), CONTRACT, &yaml);
        let said = gate(d.path());
        assert!(
            !said.passed && said.counters == 0,
            "{yaml}: {:?}",
            said.findings
        );
        assert!(has(&said, &parts), "{parts:?}: {:?}", said.findings);
    }
}

#[test]
fn an_old_entry_is_silent_until_its_item_changes_and_cannot_be_rewritten_ahead() {
    let (d, form) = deepened();
    write(d.path(), CONTRACT, &entry("c::depth", "ties_it", &form));
    // The change and its entry are BASE from here on.
    commit(d.path());
    let quiet = gate(d.path());
    assert!(
        quiet.passed && quiet.findings.is_empty(),
        "{:?}",
        quiet.findings
    );
    // A form written before the change it is meant for.
    write(
        d.path(),
        CONTRACT,
        &entry("c::depth", "ties_it", "0123456789abcdef"),
    );
    let ahead = gate(d.path());
    assert!(
        has(&ahead, &["`c::depth`", "does not change"]),
        "{:?}",
        ahead.findings
    );
    write(d.path(), CONTRACT, &entry("c::depth", "ties_it", &form));
    // Taking the counter away: the form BASE had is the one that was judged.
    let without = COUNTS.replace("pub fn depth(s: &str) -> usize {\n    s.len()\n}\n", "");
    write(d.path(), CODE, &without);
    let gone = gate(d.path());
    assert!(gone.passed && gone.counters == 1, "{:?}", gone.findings);
}
