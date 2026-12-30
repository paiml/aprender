use super::super::{DischargeDeclined, DischargeRejected, LEANCHECKER_THREADS};
use super::*;

const NAME: &str = "ProvableContracts.Gelu.gelu_bound";
const VECTORS: &str =
    "ok    sha256 \"\" = e3\nok    sha256 \"abc\" = ba\nok    sha256 \"abcdb\" = 24\n";

/// A Lean dir with one Challenge file, a contract, and a `lake` that logs each call and answers from files beside it:
/// `<step>.rc`, `.out` and `.err` for the steps `axioms`, `self-test` and `rows`, `build.rc` for `lake build`, `version`
/// for `--version`. Every other call passes.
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
        fx.step("axioms", 0, "", "");
        fx.step("self-test", 0, VECTORS, "");
        fx.step("rows", 0, &row("[]"), "");
        fx.put(
            "lake",
            "#!/bin/sh\nd=$(dirname \"$0\")\necho \"$*\" >> \"$d/calls\"\n\
             step() { cat \"$d/$1.out\"; cat \"$d/$1.err\" >&2; exit \"$(cat \"$d/$1.rc\")\"; }\ncase \"$*\" in\n  \
             --version) cat \"$d/version\"; exit 0 ;;\n  \
             build*) echo 'stale: A'; exit \"$(cat \"$d/build.rc\")\" ;;\n  \
             *' lean Axioms.lean') sh \"$d/during\"; step axioms ;;\n  \
             *--self-test*) step self-test ;;\n  \
             *--run*) step rows ;;\n\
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

    fn step(&self, name: &str, rc: i32, out: &str, err: &str) {
        self.put(&format!("{name}.rc"), &rc.to_string());
        self.put(&format!("{name}.out"), out);
        self.put(&format!("{name}.err"), err);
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

/// The calls of a check that is not served from the cache.
const FRESH: [&str; 4] = [
    "build --no-build",
    "env lean Axioms.lean",
    "env lean --run scripts/Comparator.lean --self-test Axioms.lean",
    "env lean --run scripts/Comparator.lean Challenge/gelu-v1.lean",
];

fn has(r: &Report, needle: &str) -> bool {
    r.lines.iter().any(|l| l.contains(needle))
}

#[test]
fn a_check_runs_the_pins_the_self_test_and_the_rows_in_this_order() {
    let fx = Fx::new();
    let (r, calls) = fx.run(&fx.plan());
    assert!(open(&r), "{:?}", r.lines);
    assert_eq!(calls, FRESH);
    let at = |n: &str| r.lines.iter().position(|l| l.starts_with(n)).expect(n);
    let self_test = at("ok    lake env lean --run scripts/Comparator.lean --self-test");
    assert!(at("ok    lake env lean Axioms.lean") < self_test);
    assert!(self_test < at("COMPARATOR 1/1"));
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
        assert_eq!(fx.run(&fx.plan()).1, FRESH, "{rel}");
        fx.put(rel, &old);
        assert_eq!(fx.run(&fx.plan()).1.len(), 0, "{rel} restored");
    }
    let mut plan = fx.plan();
    plan.cache.as_mut().expect("cache").flags = "not strict".to_string();
    assert_eq!(fx.run(&plan).1, FRESH, "flags");
}

/// The pins, the self-test and the rows each reject with their own line, later steps do not start, and nothing that is
/// not a clean accept is stored.
#[test]
fn each_failing_step_rejects_by_name_and_is_not_stored() {
    let error = "Axioms.lean:3:0: error: AXIOMS x: [sorryAx]\n";
    let sorry = row("[\"sorryAx\"]");
    let one_vector = "ok    sha256 \"\" = e3\n";
    // The step that fails, its exit and output, a line of the report, and how many calls were made.
    let cases = [
        ("axioms", 1, "", "  Axioms.lean:3:0: error: AXIOMS x", 2),
        ("axioms", 134, "", "FAIL  lake env lean Axioms.lean", 2),
        ("self-test", 1, VECTORS, "--self-test exited 1", 3),
        ("self-test", 139, VECTORS, "--self-test exited 139", 3),
        ("self-test", 0, one_vector, "with 1/3 FIPS vectors ok", 3),
        ("self-test", 0, "", "with 0/3 FIPS vectors ok", 3),
        ("rows", 1, "", "did not elaborate; its rows", 4),
        ("rows", 139, &row("[]"), "exited 139", 4),
        ("rows", 0, &sorry, "FAIL  SORRY", 4),
        ("rows", 0, "not a row\n", "line 1", 4),
        ("rows", 0, "", "MISSING-ROW", 4),
    ];
    for (step, rc, out, needle, calls) in cases {
        let fx = Fx::new();
        fx.step(step, rc, out, error);
        for _ in 0..2 {
            let (r, made) = fx.run(&fx.plan());
            assert!(r.reject && has(&r, needle), "{needle}: {:?}", r.lines);
            assert_eq!(made, FRESH[..calls], "{needle}: measured anew");
            assert!(fx.entries().is_empty(), "stored: {needle}");
        }
    }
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
        open(&r) && calls == FRESH && has(&r, "cache entry ignored"),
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
        assert!(open(&r) && calls == FRESH, "{:?}", r.lines);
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
    assert!(open(&r) && calls == FRESH);
    assert!(fx.entries().is_empty(), "nothing written");
    fx.run(&fx.plan());
    let (r, calls) = fx.run(&off);
    assert!(calls == FRESH && !has(&r, "CACHED"), "an entry was read");
}

#[test]
fn the_axiom_pins_alone_are_served_too_and_not_to_a_check_with_the_comparator() {
    let fx = Fx::new();
    let mut plan = fx.plan();
    plan.comparator = false;
    let (r, calls) = fx.run(&plan);
    assert!(open(&r), "{:?}", r.lines);
    assert_eq!(calls, FRESH[..2]);
    assert!(fx.run(&plan).1.is_empty());
    // The same key with the comparator asked for: the entry holds no rows, so it does not answer.
    assert_eq!(fx.run(&fx.plan()).1, FRESH);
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
