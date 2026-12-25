use super::super::{DischargeDeclined, DischargeRejected, LEANCHECKER_THREADS};
use super::*;

const NAME: &str = "ProvableContracts.Gelu.gelu_bound";
const VECTORS: &str =
    "ok    sha256 \"\" = e3\nok    sha256 \"abc\" = ba\nok    sha256 \"abcdb\" = 24\n";

/// A Lean dir with one Challenge file, a contract, and a `lake` that logs each call and answers from files beside it:
/// `gate.out`, `gate.err` and `gate.rc` for `--gate`, `build.rc` for `lake build`, `version` for `--version`. Every
/// other call passes.
struct Fx {
    dir: tempfile::TempDir,
}

impl Fx {
    fn new() -> Self {
        let fx = Self {
            dir: tempfile::tempdir().expect("tempdir"),
        };
        fx.put(
            "lean/Challenge/gelu-v1.lean",
            &format!("theorem _root_.PvlChallenge.{NAME} : True := sorry\n"),
        );
        fx.put(&format!("lean/{COMPARATOR}"), "-- stub\n");
        fx.put("lean/Axioms.lean", "-- stub\n");
        fx.put("lean/.lake/build/lib/lean/A.olean", "olean");
        fx.put("contracts/gelu-v1.yaml", "lean_theorem: Gelu\n");
        fx.put("version", "Lake version 5\n");
        fx.put("build.rc", "0");
        fx.gate(0, &closing(&row("[]")), "");
        fx.put(
            "lake",
            "#!/bin/sh\nd=$(dirname \"$0\")\necho \"$*\" >> \"$d/calls\"\ncase \"$*\" in\n  \
             --version) cat \"$d/version\"; exit 0 ;;\n  \
             build*) echo 'stale: A'; exit \"$(cat \"$d/build.rc\")\" ;;\n  \
             *--gate*) sh \"$d/during\"; cat \"$d/gate.out\"; cat \"$d/gate.err\" >&2; exit \"$(cat \"$d/gate.rc\")\" ;;\n\
             esac\nexit 0\n",
        );
        fx.put("during", "");
        let p = fx.path("lake");
        let mode = std::os::unix::fs::PermissionsExt::from_mode(0o755);
        std::fs::set_permissions(p, mode).expect("chmod");
        fx
    }

    fn path(&self, rel: &str) -> PathBuf {
        self.dir.path().join(rel)
    }

    fn put(&self, rel: &str, text: &str) {
        let p = self.path(rel);
        std::fs::create_dir_all(p.parent().expect("parent")).expect("mkdir");
        std::fs::write(p, text).expect("write");
    }

    fn gate(&self, rc: i32, out: &str, err: &str) {
        self.put("gate.rc", &rc.to_string());
        self.put("gate.out", out);
        self.put("gate.err", err);
    }

    fn plan(&self) -> Plan {
        Plan {
            no_lake: false,
            comparator: true,
            leanchecker: None,
            cache: Some(Keyed {
                contracts: [self.path("contracts/gelu-v1.yaml")].into(),
                flags: "strict".to_string(),
            }),
        }
    }

    /// Run the Lean steps of `plan`. The report, and the calls `lake` got other than `--version`.
    fn run(&self, plan: &Plan) -> (Report, Vec<String>) {
        let _ = std::fs::remove_file(self.path("calls"));
        let bin = self.path("lake").to_string_lossy().into_owned();
        let lake = Lake {
            bin: &bin,
            timeout_s: 60,
        };
        let mut r = Report::default();
        match &plan.cache {
            Some(k) => through_cache(lake, &self.path("lean"), plan, k, &mut r),
            None => {
                fresh(lake, &self.path("lean"), plan, &mut r);
            }
        }
        let calls = std::fs::read_to_string(self.path("calls")).unwrap_or_default();
        let calls = calls.lines().filter(|c| *c != "--version");
        (r, calls.map(str::to_string).collect())
    }

    fn entries(&self) -> Vec<PathBuf> {
        std::fs::read_dir(self.path("lean").join(cache::CACHE_DIR))
            .map(|rd| rd.flatten().map(|e| e.path()).collect())
            .unwrap_or_default()
    }
}

fn row(axioms: &str) -> String {
    let h = "a".repeat(64);
    format!("{{\"name\": \"{NAME}\", \"challenge_type_hash\": \"{h}\", \"solution_type_hash\": \"{h}\", \"axioms\": {axioms}}}\n")
}

/// The output of a `--gate` whose three steps all ended with 0.
fn closing(rows: &str) -> String {
    format!("pvl-step axioms 0\n{VECTORS}pvl-step self-test 0\n{rows}pvl-step rows 0\n")
}

fn has(r: &Report, needle: &str) -> bool {
    r.lines.iter().any(|l| l.contains(needle))
}

#[test]
fn one_lean_start_serves_the_pins_the_self_test_and_the_rows() {
    let fx = Fx::new();
    let (r, calls) = fx.run(&fx.plan());
    assert!(open(&r), "{:?}", r.lines);
    assert_eq!(
        calls,
        [
            "build --no-build",
            "env lean --run scripts/Comparator.lean --gate Axioms.lean Challenge/gelu-v1.lean"
        ]
    );
    let at = |n: &str| r.lines.iter().position(|l| l.starts_with(n)).expect(n);
    assert!(at("ok    Axioms.lean") < at("ok    scripts/Comparator.lean --self-test"));
    assert!(at("ok    scripts/Comparator.lean --self-test") < at("COMPARATOR 1/1"));
    assert_eq!((r.lake_exit, r.leanchecker_exit), (Some(0), None));
}

#[test]
fn a_second_check_of_the_same_inputs_is_served_and_says_so() {
    let fx = Fx::new();
    let (r, _) = fx.run(&fx.plan());
    assert!(has(&r, "wrote "), "{:?}", r.lines);
    let (r, calls) = fx.run(&fx.plan());
    assert!(calls.is_empty(), "Lean ran: {calls:?}");
    assert!(
        open(&r) && has(&r, "CACHED  Lean did not run"),
        "{:?}",
        r.lines
    );
    assert!(has(&r, "COMPARATOR 1/1"), "the stored rows are judged");
    assert_eq!(r.lake_exit, None, "no Lean step ran");
}

#[test]
fn an_altered_input_runs_lean_again() {
    let fx = Fx::new();
    fx.run(&fx.plan());
    for (rel, text) in [
        ("lean/Axioms.lean", "-- stuc\n"),
        ("lean/.lake/build/lib/lean/A.olean", "oleao"),
        ("contracts/gelu-v1.yaml", "lean_theorem: Gelv\n"),
        ("version", "Lake version 6\n"),
    ] {
        let old = std::fs::read_to_string(fx.path(rel)).expect("read");
        fx.put(rel, text);
        assert_eq!(fx.run(&fx.plan()).1.len(), 2, "{rel}");
        fx.put(rel, &old);
        assert_eq!(fx.run(&fx.plan()).1.len(), 0, "{rel} restored");
    }
    let mut plan = fx.plan();
    plan.cache.as_mut().expect("cache").flags = "not strict".to_string();
    assert_eq!(fx.run(&plan).1.len(), 2, "flags");
}

/// The pins, the self-test and the rows each reject with their own line, later steps are not judged, and nothing that
/// is not a clean accept is stored.
#[test]
fn each_failing_step_rejects_by_name_and_is_not_stored() {
    let self_test = "pvl-step axioms 0\nok    sha256 \"\" = e3\npvl-step self-test 0\n";
    let cases = [
        (
            1,
            "pvl-step axioms 1\n".to_string(),
            "Axioms.lean did not elaborate",
            Some(1),
        ),
        (
            1,
            "pvl-step axioms 0\nFAIL  sha256\npvl-step self-test 1\n".into(),
            "FAIL  scripts/Comparator.lean --self-test exited 1",
            Some(0),
        ),
        (0, self_test.into(), "with 1/3 FIPS vectors ok", Some(0)),
        (
            1,
            closing("").replace("rows 0", "rows 1"),
            "did not elaborate; its rows",
            Some(0),
        ),
        (0, closing(&row("[\"sorryAx\"]")), "FAIL  SORRY", Some(0)),
        (0, closing("not a row\n"), "line 1", Some(0)),
        (0, closing(""), "MISSING-ROW", Some(0)),
        // A run that ended early, whatever its exit: the step without its line was not judged.
        (
            0,
            String::new(),
            "without a verdict on its step `axioms`",
            Some(0),
        ),
        (
            134,
            String::new(),
            "without a verdict on its step `axioms`",
            Some(134),
        ),
        (
            0,
            "pvl-step axioms 0\n".into(),
            "without a verdict on its step `self-test`",
            Some(0),
        ),
        (
            0,
            closing(&row("[]")).replace("pvl-step rows 0\n", ""),
            "without a verdict on its step `rows`",
            Some(0),
        ),
        (
            0,
            "pvl-step rows 0\n".into(),
            "without a verdict on its step `axioms`",
            Some(0),
        ),
        // Every step passed and the process still failed.
        (139, closing(&row("[]")), "exited 139", Some(0)),
    ];
    for (rc, out, needle, lake_exit) in cases {
        let fx = Fx::new();
        fx.gate(rc, &out, "Axioms.lean:3:0: error: AXIOMS x: [sorryAx]\n");
        let (r, _) = fx.run(&fx.plan());
        assert!(r.reject && has(&r, needle), "{out:?}: {:?}", r.lines);
        assert_eq!(r.lake_exit, lake_exit, "{out:?}");
        assert!(fx.entries().is_empty(), "stored: {out:?}");
        assert_eq!(
            fx.run(&fx.plan()).1.len(),
            2,
            "a rejection is measured anew"
        );
    }
    let fx = Fx::new();
    fx.gate(
        1,
        "pvl-step axioms 1\n",
        "Axioms.lean:3:0: error: AXIOMS x\n",
    );
    assert!(has(
        &fx.run(&fx.plan()).0,
        "  Axioms.lean:3:0: error: AXIOMS x"
    ));
}

/// Lean reads `.olean` files, so a build older than its sources is not judged, and no verdict on it is stored.
#[test]
fn a_build_that_is_not_current_declines_before_lean_starts() {
    let fx = Fx::new();
    fx.put("build.rc", "3");
    for cache in [true, false] {
        let mut plan = fx.plan();
        plan.cache = plan.cache.filter(|_| cache);
        let (r, calls) = fx.run(&plan);
        assert_eq!(calls, ["build --no-build"]);
        let why = r.decline.expect("declines");
        assert!(why.contains("not current with its sources"), "{why}");
        assert!(!r.reject && r.lines.iter().any(|l| l.contains("stale: A")));
        assert!(fx.entries().is_empty());
    }
}

#[test]
fn an_input_edited_while_lean_runs_is_not_stored() {
    let fx = Fx::new();
    fx.put(
        "during",
        &format!(
            "echo '-- edit' >> '{}'\n",
            fx.path("lean/Axioms.lean").display()
        ),
    );
    let (r, _) = fx.run(&fx.plan());
    assert!(
        open(&r) && has(&r, "an input changed while Lean ran"),
        "{:?}",
        r.lines
    );
    assert!(fx.entries().is_empty());
}

#[test]
fn a_corrupt_entry_and_a_stored_rejection_are_misses() {
    let fx = Fx::new();
    fx.run(&fx.plan());
    let p = fx.entries().pop().expect("stored");
    let good = std::fs::read_to_string(&p).expect("read");
    std::fs::write(&p, good.replace("gelu_bound", "gelu_bounc")).expect("w");
    let (r, calls) = fx.run(&fx.plan());
    assert!(
        open(&r) && calls.len() == 2 && has(&r, "cache entry ignored"),
        "{:?}",
        r.lines
    );
    assert_eq!(
        std::fs::read_to_string(&p).expect("read"),
        good,
        "written anew"
    );

    // A well-formed entry whose rows do not accept: judged, not believed.
    let key = p.file_stem().expect("stem").to_string_lossy().into_owned();
    for rows in [Some(row("[\"sorryAx\"]")), Some(String::new()), None] {
        let m = Measured {
            self_test: Some(VECTORS.to_string()),
            rows,
        };
        cache::store(&fx.path("lean"), &key, &m).expect("store");
        let (r, calls) = fx.run(&fx.plan());
        assert!(open(&r) && calls.len() == 2, "{:?}", r.lines);
        assert!(!has(&r, "FAIL") && !has(&r, "CACHED  "), "{:?}", r.lines);
    }
}

/// `--no-cache` and `--leanchecker` neither read an entry nor write one.
#[test]
fn a_plan_without_a_cache_reads_and_writes_nothing() {
    let fx = Fx::new();
    let mut off = fx.plan();
    off.cache = None;
    let (r, calls) = fx.run(&off);
    assert!(open(&r) && calls.len() == 2);
    assert!(fx.entries().is_empty(), "nothing written");
    fx.run(&fx.plan());
    let (r, calls) = fx.run(&off);
    assert!(calls.len() == 2 && !has(&r, "CACHED"), "an entry was read");
}

#[test]
fn the_axiom_pins_alone_are_served_too_and_not_to_a_check_with_the_comparator() {
    let fx = Fx::new();
    let mut plan = fx.plan();
    plan.comparator = false;
    let (r, calls) = fx.run(&plan);
    assert!(open(&r), "{:?}", r.lines);
    assert_eq!(calls, ["build --no-build", "env lean Axioms.lean"]);
    assert!(fx.run(&plan).1.is_empty());
    // The same key with the comparator asked for: the entry holds no rows, so it does not answer.
    assert_eq!(fx.run(&fx.plan()).1.len(), 2);
}

#[test]
fn no_lake_declines_and_a_settled_report_starts_nothing() {
    let fx = Fx::new();
    let none = Lake {
        bin: "/nonexistent/lake",
        timeout_s: 5,
    };
    let lean = fx.path("lean");
    let e = finish(none, Report::default(), &lean, &fx.plan()).expect_err("declines");
    assert!(e.downcast_ref::<DischargeDeclined>().is_some(), "{e}");
    let mut skip = fx.plan();
    skip.no_lake = true;
    finish(none, Report::default(), &lean, &skip).expect("--no-lake");
    let bad = Report {
        reject: true,
        ..Report::default()
    };
    let e = finish(none, bad, &lean, &fx.plan()).expect_err("rejects");
    assert!(e.downcast_ref::<DischargeRejected>().is_some(), "{e}");
}

#[test]
fn the_leanchecker_runs_after_the_other_steps() {
    let fx = Fx::new();
    let mut plan = fx.plan();
    plan.cache = None;
    plan.leanchecker = Some(Leanchecker {
        timeout_s: 5,
        ulimit_v_kib: None,
        threads: LEANCHECKER_THREADS,
        scope: None,
    });
    let (r, calls) = fx.run(&plan);
    assert_eq!(
        calls.last().map(String::as_str),
        Some("env printenv LEAN_SYSROOT")
    );
    assert!(r.decline.is_some(), "the stub names no toolchain");
}

#[test]
fn text_after_the_last_marker_is_no_step() {
    let s = steps("a\npvl-step x 0\npvl-step y\nb\npvl-step two words 1\nc\n");
    let got: Vec<_> = s
        .iter()
        .map(|s| (s.name.as_str(), s.rc, s.out.as_str()))
        .collect();
    assert_eq!(got, [("x", 0, "a\n"), ("two words", 1, "pvl-step y\nb\n")]);
}
