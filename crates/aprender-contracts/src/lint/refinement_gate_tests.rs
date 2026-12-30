//! ONT-001 ONT-3b (#4073) — the refinement gate: ghosts, malformed entries, and HEAD against BASE for both
//! counts (unrefined, ORPHANED-ROOT), measured from source by one scanner. The planted falsifiers are
//! `a_new_unproven_module_at_head_is_033_and_named` and `a_bound_root_leaving_the_cone_at_head_is_034_and_named`.

use super::*;

const SM: &str = "ProvableContracts/Theorems/Softmax/Kernel.lean";
const GELU: &str = "ProvableContracts/Theorems/Gelu/Bound.lean";
const SILU: &str = "ProvableContracts/Theorems/Silu/Mono.lean";

/// One side: `<tmp>/lean` (root importing `imports`, the three theorem files always present on disk) and
/// `<tmp>/contracts` (one contract binding the Gelu theorem by label). `formalization` `None` = no file.
fn side(imports: &[&str], formalization: Option<&str>) -> tempfile::TempDir {
    let d = tempfile::tempdir().expect("tempdir");
    let put = |rel: &str, text: &str| {
        let p = d.path().join(rel);
        std::fs::create_dir_all(p.parent().expect("parent")).expect("mkdir");
        std::fs::write(p, text).expect("write");
    };
    let root: String = imports
        .iter()
        .map(|p| format!("import {}\n", p.trim_end_matches(".lean").replace('/', ".")))
        .collect();
    put(
        "lean/ProvableContracts.lean",
        &format!("/- root -/\n{root}"),
    );
    for (path, ns, thm) in [
        (SM, "Softmax", "sm_kernel"),
        (GELU, "Gelu", "gelu_bound"),
        (SILU, "Silu", "silu_mono"),
    ] {
        put(
            &format!("lean/{path}"),
            &format!("namespace ProvableContracts.{ns}\ntheorem {thm} : True := trivial\nend ProvableContracts.{ns}\n"),
        );
    }
    put(
        "contracts/gelu-v1.yaml",
        "equations:\n  e:\n    lean_theorem: Theorems.Gelu\n",
    );
    if let Some(f) = formalization {
        put("lean/formalization.yaml", f);
    }
    d
}

fn resolver(p: &str) -> Result<(), String> {
    if p.ends_with("::real") {
        Ok(())
    } else {
        Err(format!("no item {p}"))
    }
}

fn gate(head: &tempfile::TempDir, base: &tempfile::TempDir) -> RatchetOutcome {
    run_with(
        &head.path().join("lean"),
        &head.path().join("contracts"),
        &base.path().join("lean"),
        &base.path().join("contracts"),
        "base-fixture",
        resolver,
    )
}

fn ran(o: RatchetOutcome) -> (Verdict, Vec<LintFinding>, RefinementCounters) {
    match o {
        RatchetOutcome::Ran { result, findings } => {
            let Some(GateExtra::Refinement(c)) = result.extra else {
                panic!("no counters")
            };
            assert_eq!(result.passed, result.verdict == Verdict::Pass);
            (result.verdict, findings, *c)
        }
        RatchetOutcome::Declined(why) => panic!("declined: {why}"),
    }
}

fn rules(f: &[LintFinding]) -> Vec<&str> {
    f.iter().map(|f| f.rule_id.as_str()).collect()
}

/// Models for `modules`, each `kind`, `model_of` ending in `a`.
fn models(kind: &str, a: &str, modules: &[&str]) -> String {
    let mut s = String::from("models:\n");
    for m in modules {
        s += &format!("  - {{ module: {m}, model_of: c::m::{a}, relation: {{ kind: {kind}, evidence: e }} }}\n");
    }
    s
}

#[test]
fn equal_head_and_base_pass_and_report_both_counts_for_both_sides() {
    let f = models("extraction", "real", &[SM]);
    let (head, base) = (side(&[SM, GELU], Some(&f)), side(&[SM, GELU], Some(&f)));
    let (v, f, c) = ran(gate(&head, &base));
    assert_eq!((v, f.len()), (Verdict::Pass, 0), "{:?}", rules(&f));
    assert_eq!(
        (c.models, c.resolved, c.l4_models, c.theorem_modules),
        (1, 1, 1, 2)
    );
    assert_eq!(
        (
            c.unrefined,
            c.base_unrefined,
            c.orphaned_roots,
            c.base_orphaned_roots
        ),
        (1, 1, 0, 0)
    );
    assert_eq!(c.base, "base-fixture");
    assert_eq!(c.base_theorem_modules, 2);
    assert_eq!(c.pc_resolver, crate::ontology::witness::FIRED);
}

#[test]
fn named_lists_twelve_then_counts_the_rest() {
    let items: Vec<String> = (0..13).map(|i| format!("m{i}")).collect();
    let refs: Vec<&String> = items.iter().collect();
    assert_eq!(named(&refs[..1]), "m0");
    assert!(!named(&refs[..NAMED]).contains("more"));
    assert!(named(&refs).ends_with("m11 and 1 more"), "{}", named(&refs));
}

/// The real entry point: no formalization.yaml is one decline, and a formalization outside git is another.
#[test]
fn the_entry_point_declines_without_a_formalization_and_without_a_base() {
    let d = tempfile::tempdir().expect("tmp");
    let contracts = d.path().join("contracts");
    std::fs::create_dir_all(&contracts).expect("mkdir");
    let why = |o: RatchetOutcome| match o {
        RatchetOutcome::Declined(w) => w,
        _ => panic!("expected a decline"),
    };
    assert!(why(run_refinement_gate(&contracts)).contains("formalization.yaml beside the corpus"));
    let lean = d.path().join(LEAN_DIR);
    std::fs::create_dir_all(&lean).expect("mkdir");
    std::fs::write(lean.join("formalization.yaml"), "models: []\n").expect("write");
    assert!(why(run_refinement_gate(&contracts)).starts_with("no BASE to compare with"));
}

#[test]
fn a_new_unproven_module_at_head_is_033_and_named() {
    // The planted falsifier: HEAD imports one more theorem-bearing module and models nothing for it.
    let f = models("extraction", "real", &[SM, GELU]);
    let base = side(&[SM, GELU], Some(&f));
    let head = side(&[SM, GELU, SILU], Some(&f));
    let (v, f, c) = ran(gate(&head, &base));
    assert_eq!((v, rules(&f)), (Verdict::Fail, vec!["PV-ONT-033"]));
    assert!(f[0].message.contains(SILU), "{}", f[0].message);
    assert_eq!((c.unrefined, c.base_unrefined, c.new_unrefined), (1, 0, 1));

    // The same module modelled at HEAD is not new: Pass.
    let fh = models("extraction", "real", &[SM, GELU, SILU]);
    let head = side(&[SM, GELU, SILU], Some(&fh));
    assert_eq!(ran(gate(&head, &base)).0, Verdict::Pass);
}

#[test]
fn a_module_losing_its_model_at_head_is_033() {
    let base = side(&[SM, GELU], Some(&models("extraction", "real", &[SM])));
    let head = side(&[SM, GELU], Some("models: []\n"));
    let (v, f, c) = ran(gate(&head, &base));
    assert_eq!((v, rules(&f)), (Verdict::Fail, vec!["PV-ONT-033"]));
    assert!(f[0].message.contains(SM), "{}", f[0].message);
    assert_eq!((c.unrefined, c.base_unrefined), (2, 1));
}

#[test]
fn a_bound_root_leaving_the_cone_at_head_is_034_and_named() {
    // The planted falsifier: the contract binds Gelu; HEAD drops its import, BASE has it.
    let f = models("extraction", "real", &[SM]);
    let base = side(&[SM, GELU], Some(&f));
    let head = side(&[SM], Some(&f));
    let (v, f, c) = ran(gate(&head, &base));
    assert_eq!((v, rules(&f)), (Verdict::Fail, vec!["PV-ONT-034"]));
    assert!(
        f[0].message.contains("ProvableContracts.Gelu.gelu_bound"),
        "{}",
        f[0].message
    );
    assert_eq!(
        (
            c.orphaned_roots,
            c.base_orphaned_roots,
            c.new_orphaned_roots
        ),
        (1, 0, 1)
    );
    // Fewer unrefined at HEAD (Gelu left the cone) earns nothing against the orphan.
    assert_eq!((c.unrefined, c.base_unrefined), (0, 1));
}

#[test]
fn an_orphan_base_already_had_is_not_new() {
    let f = models("extraction", "real", &[SM]);
    let (head, base) = (side(&[SM], Some(&f)), side(&[SM], Some(&f)));
    let (v, f, c) = ran(gate(&head, &base));
    assert_eq!((v, f.len()), (Verdict::Pass, 0), "{:?}", rules(&f));
    assert_eq!((c.orphaned_roots, c.base_orphaned_roots), (1, 1));
}

#[test]
fn draining_orphans_into_the_cone_trades_one_count_for_the_other() {
    // BASE orphans Gelu; HEAD imports it with no model: 034 is fixed, 033 names Gelu. Both counts, one run.
    let f = models("extraction", "real", &[SM]);
    let base = side(&[SM], Some(&f));
    let head = side(&[SM, GELU], Some(&f));
    let (v, f, c) = ran(gate(&head, &base));
    assert_eq!((v, rules(&f)), (Verdict::Fail, vec!["PV-ONT-033"]));
    assert!(f[0].message.contains(GELU));
    assert_eq!(
        (
            c.orphaned_roots,
            c.base_orphaned_roots,
            c.unrefined,
            c.base_unrefined
        ),
        (0, 1, 1, 0)
    );
}

#[test]
fn a_base_without_formalization_has_every_theorem_module_unrefined() {
    let base = side(&[SM, GELU], None);
    let head = side(&[SM, GELU], Some(&models("extraction", "real", &[SM])));
    let (v, f, c) = ran(gate(&head, &base));
    assert_eq!((v, f.len()), (Verdict::Pass, 0), "{:?}", rules(&f));
    assert_eq!((c.unrefined, c.base_unrefined), (1, 2));
}

#[test]
fn a_ghost_model_of_is_named_and_refines_nothing() {
    let base = side(&[SM, GELU], Some("models: []\n"));
    let head = side(&[SM, GELU], Some(&models("extraction", "ghost", &[SM])));
    let (v, f, c) = ran(gate(&head, &base));
    assert_eq!((v, rules(&f)), (Verdict::Fail, vec!["PV-ONT-031"]));
    assert_eq!((c.ghosts, c.l4_models, c.unrefined), (1, 0, 2));

    // Level 3 needs a good test since 2026-12-23, so the fixture brings one (on Gelu).
    let head = proof(&witnessed(Some(TEST)), GOOD_SRC, CONTRACT);
    let (v, _, c) = ran(gate(&head, &base));
    assert_eq!(v, Verdict::Pass);
    assert_eq!(
        (c.l3_models, c.l4_models, c.unrefined),
        (1, 0, 2),
        "test_witnessed refines nothing"
    );
}

#[test]
fn a_malformed_entry_or_a_module_outside_the_cone_is_032() {
    let base = side(&[SM, GELU], Some("models: []\n"));
    let head = side(
        &[SM, GELU],
        Some(&models("extraction", "real", &["X.lean"])),
    );
    assert_eq!(rules(&ran(gate(&head, &base)).1), vec!["PV-ONT-032"]);
    let head = side(&[SM, GELU], Some(&models("extraction", "real", &[SILU])));
    assert_eq!(
        rules(&ran(gate(&head, &base)).1),
        vec!["PV-ONT-032"],
        "Silu is on disk but not imported"
    );
    let head = side(
        &[SM, GELU],
        Some("models:\n  - { module: X.lean, relation: { kind: extraction, evidence: e } }\n"),
    );
    assert_eq!(rules(&ran(gate(&head, &base)).1), vec!["PV-ONT-032"]);
}

#[test]
fn no_head_tree_no_head_formalization_or_no_base_tree_declines() {
    let good = side(&[SM, GELU], Some("models: []\n"));
    let empty = tempfile::tempdir().expect("tempdir");
    let bare = side(&[SM, GELU], None);
    for (head, base, why) in [
        (&empty, &good, "no HEAD tree"),
        (&bare, &good, "no HEAD formalization.yaml"),
        (&good, &empty, "no BASE tree"),
    ] {
        assert!(
            matches!(gate(head, base), RatchetOutcome::Declined(_)),
            "{why}"
        );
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

/// A repo whose origin/main holds `formalization.yaml` under LEAN_DIR and one contract.
fn repo() -> tempfile::TempDir {
    let d = tempfile::tempdir().expect("tmp");
    let lean = d.path().join(LEAN_DIR);
    std::fs::create_dir_all(&lean).expect("mkdir");
    std::fs::create_dir_all(d.path().join("contracts")).expect("mkdir");
    std::fs::write(lean.join("formalization.yaml"), "models: []\n").expect("write");
    std::fs::write(d.path().join("contracts/c.yaml"), "x: 1\n").expect("write");
    sh_git(d.path(), &["init", "-q"]);
    sh_git(d.path(), &["add", "."]);
    sh_git(d.path(), &["commit", "-q", "-m", "base"]);
    sh_git(
        d.path(),
        &["update-ref", "refs/remotes/origin/main", "HEAD"],
    );
    d
}

#[test]
fn base_is_extracted_from_git_at_the_merge_base() {
    let d = repo();
    let lean = d.path().join(LEAN_DIR);
    std::fs::write(lean.join("formalization.yaml"), "models: [head-only]\n").expect("write");
    let b = BaseTree::extract(d.path(), &d.path().join("contracts")).expect("extract");
    let head = git(d.path(), &["rev-parse", "HEAD"]).expect("head");
    assert_eq!(
        b.label,
        format!("merge-base(HEAD, origin/main) {}", &head[..12])
    );
    let text = std::fs::read_to_string(b.lean.join("formalization.yaml")).expect("base file");
    assert_eq!(text, "models: []\n");
    assert!(b.contracts.join("c.yaml").is_file());
    let scratch = b.dir.clone();
    drop(b);
    assert!(
        !scratch.exists(),
        "BASE scratch left behind: {}",
        scratch.display()
    );
}

#[test]
#[cfg(unix)]
fn archive_fails_when_tar_cannot_write() {
    let d = repo();
    let commit = git(d.path(), &["rev-parse", "HEAD"]).expect("head");
    let out = tempfile::tempdir().expect("tmp");
    // A target under a regular file: `tar -C` fails with ENOTDIR, git archive does not (one
    // small file fits the pipe). Not chmod 0o555: CI runs as root, and root writes through it.
    let file = out.path().join("not-a-dir");
    std::fs::write(&file, "").expect("file");
    let dir = file.join("base");
    let b = BaseTree {
        lean: dir.join(LEAN_DIR),
        contracts: dir.join("contracts"),
        dir,
        label: "t".into(),
    };
    let r = b.archive(d.path(), &commit, &[LEAN_DIR]);
    assert!(r.is_err(), "{r:?}");
}

/// The ONT-3b spec probe reads `.unrefined_baseline`; the gate measures it at the merge-base in the same run
/// (never a stored count), so the JSON carries it beside `base_unrefined`.
#[test]
fn the_json_names_the_measured_baseline_unrefined_baseline() {
    let base = side(&[SM, GELU], None);
    let head = side(&[SM, GELU], Some(&models("extraction", "real", &[SM])));
    let (_, _, c) = ran(gate(&head, &base));
    let j = serde_json::to_value(&c).expect("counters serialize");
    assert_eq!(j["base_unrefined"], 2);
    assert_eq!(j["unrefined_baseline"], j["base_unrefined"], "{j}");
}

// PV-ONT-033, the owner's decision of 2026-12-23: a proof with a named test is level 3.

const TEST: &str = "crates/k/src/t.rs::falsify_gelu_001";
const GOOD_SRC: &str = "#[cfg(test)]\nmod tests {\n    #[test]\n    fn falsify_gelu_001() {}\n}\n";
const BINDS: &str = "equations:\n  e:\n    lean_theorem: Theorems.Gelu\n";
const CONTRACT: &str = "equations:\n  e:\n    lean_theorem: Theorems.Gelu\nfalsification_tests:\n  - id: F-1\n    test: cargo test -p k --lib falsify_gelu\n";

fn put(d: &tempfile::TempDir, rel: &str, text: &str) {
    let p = d.path().join(rel);
    std::fs::create_dir_all(p.parent().expect("parent")).expect("mkdir");
    std::fs::write(p, text).expect("write");
}

/// A side whose proof is Gelu: `src` is `crates/k/src/t.rs`, `contract` replaces `gelu-v1`.
fn proof(f: &str, src: &str, contract: &str) -> tempfile::TempDir {
    let d = side(&[SM, GELU], Some(f));
    put(&d, "Cargo.toml", "[workspace]\nmembers = [\"crates/k\"]\n");
    put(&d, "crates/k/Cargo.toml", "[package]\nname = \"k\"\n");
    put(&d, "crates/k/src/lib.rs", "mod t;\n");
    put(&d, "crates/k/src/t.rs", src);
    put(&d, "contracts/gelu-v1.yaml", contract);
    d
}

/// Gelu's `test_witnessed` entry, with or without its `test:`.
fn witnessed(test: Option<&str>) -> String {
    let line = test.map_or_else(String::new, |t| format!(", test: \"{t}\""));
    format!("models:\n  - {{ module: {GELU}, model_of: c::m::real, relation: {{ kind: test_witnessed, evidence: e{line} }} }}\n")
}

/// Exactly one 033, naming Gelu and `reason`.
fn red(head: &tempfile::TempDir, base: &tempfile::TempDir, reason: &str) {
    let (v, f, c) = ran(gate(head, base));
    assert_eq!(
        (v, rules(&f), c.new_unrefined),
        (Verdict::Fail, vec!["PV-ONT-033"], 1),
        "{reason}: {:?}",
        f.iter().map(|f| &f.message).collect::<Vec<_>>()
    );
    let m = &f[0].message;
    assert!(m.contains(GELU) && m.contains(reason), "{reason}: {m}");
}

/// BASE without Gelu in the cone: at HEAD it is a new proof.
fn without_gelu() -> tempfile::TempDir {
    side(&[SM], Some("models: []\n"))
}

#[test]
fn a_new_proof_with_a_good_test_is_level_3_plain_and_in_proptest() {
    let in_proptest = "proptest! {\n    #![proptest_config(c())]\n    /// doc\n    #[test]\n    fn falsify_gelu_001(x in 0..3u8) { prop_assert!(x < 3); }\n}\n";
    let tokio = "#[tokio::test]\nasync fn falsify_gelu_001() {}\n";
    let by_name = format!("{BINDS}falsification_tests:\n  - id: F-1\n    name: falsify_gelu_001\n");
    let by_path =
        format!("{BINDS}falsification_tests:\n  - id: F-1\n    test: t::falsify_gelu_001\n");
    for (src, contract) in [
        (GOOD_SRC, CONTRACT),
        (in_proptest, CONTRACT),
        (tokio, by_name.as_str()),
        (GOOD_SRC, by_path.as_str()),
    ] {
        let head = proof(&witnessed(Some(TEST)), src, contract);
        let (v, f, c) = ran(gate(&head, &without_gelu()));
        assert_eq!((v, f.len()), (Verdict::Pass, 0), "{src}: {:?}", rules(&f));
        assert_eq!((c.l3_models, c.new_unrefined), (1, 0), "{src}");
    }
}

#[test]
fn a_new_proof_without_a_model_or_a_named_test_is_033() {
    let base = without_gelu();
    let case = |f: &str, reason: &str| red(&proof(f, GOOD_SRC, CONTRACT), &base, reason);
    case("models: []\n", "no model");
    case(&witnessed(None), "names no test");
    case(
        &witnessed(Some("crates/k/src/t.rs::nope")),
        "does not exist",
    );
    case(
        &witnessed(Some("crates/k/tests/t.rs::falsify_gelu_001")),
        "is not a lib test",
    );
}

/// One case per reason; `discharge/tested_tests.rs` holds the rest.
#[test]
fn a_test_that_does_not_run_is_033() {
    let base = without_gelu();
    let case = |src: &str, reason: &str| {
        red(&proof(&witnessed(Some(TEST)), src, CONTRACT), &base, reason);
    };
    let f = "fn falsify_gelu_001() {}";
    case(&format!("#[test]\n#[ignore]\n{f}\n"), "is ignored");
    let cfg = "cfg other than cfg(test)";
    case(&format!("#![cfg(feature = \"x\")]\n#[test]\n{f}\n"), cfg);
    case(&format!("{f}\n"), "has no test attribute");
}

#[test]
fn a_test_behind_a_default_feature_counts_unless_every_command_switches_it_off() {
    let base = without_gelu();
    let head = |contract: &str| {
        let d = proof(&witnessed(Some(TEST)), GOOD_SRC, contract);
        let manifest = "[package]\nname = \"k\"\n[features]\ndefault = [\"x\"]\nx = []\n";
        put(&d, "crates/k/Cargo.toml", manifest);
        put(
            &d,
            "crates/k/src/lib.rs",
            "#[cfg(feature = \"x\")]\nmod t;\n",
        );
        d
    };
    let bare = CONTRACT.replace("-p k", "-p k --no-default-features");
    let both = format!("{bare}  - id: F-2\n    test: cargo test -p k --lib falsify_gelu\n");
    for contract in [CONTRACT, both.as_str()] {
        let (v, f, c) = ran(gate(&head(contract), &base));
        let got = (v, f.len(), c.l3_models);
        assert_eq!(got, (Verdict::Pass, 0, 1), "{contract}: {:?}", rules(&f));
    }
    red(&head(&bare), &base, "with --no-default-features");
    // A test that needs no feature runs with the flag too.
    let free = proof(&witnessed(Some(TEST)), GOOD_SRC, &bare);
    assert_eq!(ran(gate(&free, &base)).0, Verdict::Pass);
}

#[test]
fn a_model_of_that_does_not_resolve_earns_no_level() {
    let ghost = witnessed(Some(TEST)).replace("c::m::real", "c::m::ghost");
    let head = proof(&ghost, GOOD_SRC, CONTRACT);
    let (_, f, _) = ran(gate(&head, &without_gelu()));
    assert_eq!(rules(&f), vec!["PV-ONT-031", "PV-ONT-033"]);
    let m = &f[1].message;
    assert!(m.contains("model_of does not resolve"), "{m}");
}

#[test]
fn the_contract_that_binds_the_module_must_name_the_test() {
    let base = without_gelu();
    let other = CONTRACT.replace("falsify_gelu", "other_name");
    let reason = "no contract that binds this module names the test";
    red(
        &proof(&witnessed(Some(TEST)), GOOD_SRC, &other),
        &base,
        reason,
    );
    // A second contract names the test but binds no theorem of the module.
    let head = proof(&witnessed(Some(TEST)), GOOD_SRC, BINDS);
    put(
        &head,
        "contracts/other-v1.yaml",
        "falsification_tests:\n  - id: F-1\n    test: cargo test -p k --lib falsify_gelu\n",
    );
    red(&head, &base, reason);
    // Two files of one stem: `by_contract` cannot say which binds, so neither ties.
    let head = proof(&witnessed(Some(TEST)), GOOD_SRC, BINDS);
    put(&head, "contracts/sub/gelu-v1.yaml", CONTRACT);
    red(&head, &base, reason);
}

#[test]
fn a_new_proof_with_sorry_is_033_though_the_summary_lists_no_theorem() {
    let head = proof(&witnessed(Some(TEST)), GOOD_SRC, CONTRACT);
    put(
        &head,
        &format!("lean/{GELU}"),
        "namespace ProvableContracts.Gelu\ntheorem gelu_bound : True := by sorry\nend ProvableContracts.Gelu\n",
    );
    red(&head, &without_gelu(), "sorry in line 2");
}

#[test]
fn a_level_lost_against_base_is_033() {
    // 4 at BASE, 3 at HEAD.
    let four = side(&[SM, GELU], Some(&models("extraction", "real", &[GELU])));
    let good = proof(&witnessed(Some(TEST)), GOOD_SRC, CONTRACT);
    red(&good, &four, "level 3 at HEAD, 4 at BASE");
    // BASE claimed 3; HEAD drops the line, or ignores the test.
    let gone = proof(&witnessed(None), GOOD_SRC, CONTRACT);
    red(&gone, &good, "names no test");
    let off = "#[test]\n#[ignore]\nfn falsify_gelu_001() {}\n";
    let ignored = proof(&witnessed(Some(TEST)), off, CONTRACT);
    red(&ignored, &good, "is ignored");
    // BASE's claim stands though its model_of resolves nowhere now: a rename cannot hide the loss.
    let renamed = proof(
        &witnessed(Some(TEST)).replace("c::m::real", "c::m::old"),
        GOOD_SRC,
        CONTRACT,
    );
    red(
        &proof("models: []\n", GOOD_SRC, CONTRACT),
        &renamed,
        "no model",
    );
}

#[test]
fn an_old_module_without_a_model_stays_as_it_is() {
    let f = "models: []\n";
    let (v, f, c) = ran(gate(
        &side(&[SM, GELU], Some(f)),
        &side(&[SM, GELU], Some(f)),
    ));
    assert_eq!((v, f.len(), c.new_unrefined), (Verdict::Pass, 0, 0));
}

#[test]
fn an_old_proof_whose_test_file_loses_its_mod_line_is_033() {
    let base = proof(&witnessed(Some(TEST)), GOOD_SRC, CONTRACT);
    let head = proof(&witnessed(Some(TEST)), GOOD_SRC, CONTRACT);
    put(&head, "crates/k/src/lib.rs", "");
    red(&head, &base, "is in a file no `mod` line reaches");
}

/// Each was accepted before, with no test run behind it, or none that the contract names.
#[test]
fn a_test_the_crate_does_not_run_or_the_contract_does_not_name_is_033() {
    let base = without_gelu();
    let (lib, manifest) = ("crates/k/src/lib.rs", "crates/k/Cargo.toml");
    let cfg = "cfg other than cfg(test)";
    let off = "[package]\nname = \"k\"\n[lib]\ntest = false\n";
    let excluded = "[workspace]\nmembers = [\"crates/*\"]\nexclude = [\"crates/k\"]\n";
    let other = "[workspace]\nmembers = [\"crates/other\"]\n";
    for (file, text, reason) in [
        (lib, "", "no `mod` line reaches"),
        (lib, "#[cfg(any())]\nmod t;\n", cfg),
        (lib, "#[cfg(feature = \"x\")]\nmod t;\n", cfg),
        (manifest, off, "switches lib tests off"),
        ("Cargo.toml", excluded, "the workspace leaves out"),
        ("Cargo.toml", other, "the workspace leaves out"),
    ] {
        let head = proof(&witnessed(Some(TEST)), GOOD_SRC, CONTRACT);
        put(&head, file, text);
        red(&head, &base, reason);
    }
    for command in [
        "cargo test -p other --lib falsify_gelu",
        "cargo test -p k --test other falsify_gelu",
        "cargo test -p k --lib falsify_gelu -- --skip falsify_gelu_001",
        "'never run: cargo test -p k --lib falsify_gelu'",
    ] {
        let contract = CONTRACT.replace("cargo test -p k --lib falsify_gelu", command);
        let head = proof(&witnessed(Some(TEST)), GOOD_SRC, &contract);
        red(&head, &base, "no contract that binds this module names");
    }
}

#[test]
fn the_right_package_or_none_and_lib_beside_another_target_pass() {
    let path_mod = "#[cfg(test)]\n#[path = \"t.rs\"]\nmod tests;\n";
    for command in [
        "cargo test --lib falsify_gelu",
        "cargo test -p other -p k --lib falsify_gelu",
        "cargo test -p k --test other --lib falsify_gelu",
    ] {
        let contract = CONTRACT.replace("cargo test -p k --lib falsify_gelu", command);
        let head = proof(&witnessed(Some(TEST)), GOOD_SRC, &contract);
        put(&head, "crates/k/src/lib.rs", path_mod);
        let (v, f, c) = ran(gate(&head, &without_gelu()));
        assert_eq!(
            (v, f.len(), c.l3_models),
            (Verdict::Pass, 0, 1),
            "{command}"
        );
    }
}

#[test]
fn an_escape_in_a_new_module_is_033_at_every_level() {
    let base = without_gelu();
    for (model, body, reason) in [
        (
            witnessed(Some(TEST)),
            "sorryAx _ false",
            "sorryAx in line 2",
        ),
        (
            models("extraction", "real", &[GELU]),
            "by sorry",
            "sorry in line 2",
        ),
        (
            models("simulation", "real", &[GELU]),
            "_root_.sorryAx _ false",
            "sorryAx in line 2",
        ),
    ] {
        let head = proof(&model, GOOD_SRC, CONTRACT);
        put(
            &head,
            &format!("lean/{GELU}"),
            &format!("namespace ProvableContracts.Gelu\ntheorem gelu_bound : True := {body}\nend ProvableContracts.Gelu\n"),
        );
        red(&head, &base, reason);
    }
}
