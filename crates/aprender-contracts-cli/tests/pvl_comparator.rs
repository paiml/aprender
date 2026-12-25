//! PVL-001 EV-7b (#4201) — `pv discharge check --comparator`, end to end with a stub `lake` on PATH.
//!
//! The spec's RED: a solution that proves a WEAKER statement than its Challenge pins → rc 1 (MISMATCH), and a
//! solution on `sorry` → rc 1. No Challenge file, or zero rows → rc 2, never a pass. The stub replays rows the
//! committed `scripts/Comparator.lean` produced on a real Lean tree; the real run needs the built tree and
//! Mathlib, and is measured on lambda (see #4201). The last test pins the committed script to the row shape the
//! parser reads, so the two cannot drift apart silently.

use std::path::{Path, PathBuf};
use std::process::Command;

use provable_contracts::discharge::comparator::{CHALLENGE_NS, COMPARATOR, SORRY_AXIOM};

fn pv_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_pv"))
}

/// sha256 hashes `scripts/Comparator.lean` printed for `gelu_pos (x : Nat) (h : 0 < x) : 0 < g x`, and for the
/// same theorem with its hypothesis strengthened to `1 < x` (measured with Lean v4.29.0-rc4, 2026-09-24).
const PINNED: &str = "902d0aa1835a8af24db87013bf140f155ab57b9002d3665f37294f2a3623b6fd";
const WEAKER: &str = "66afc7f44f64333e7cc3a4c495e91ce8d3e376d8e813accc9542f2a9f5397224";
const NAME: &str = "ProvableContracts.Gelu.gelu_pos";

struct Fx {
    dir: tempfile::TempDir,
}

impl Fx {
    /// A one-theorem tree with `Axioms.lean` generated, a Challenge file and the comparator script in place.
    fn new() -> Self {
        let fx = Self {
            dir: tempfile::tempdir().expect("tempdir"),
        };
        fx.write(
            "lean/ProvableContracts.lean",
            "import ProvableContracts.Theorems.Gelu.Bound\n",
        );
        fx.write(
            "lean/ProvableContracts/Theorems/Gelu/Bound.lean",
            "namespace ProvableContracts.Gelu\ntheorem gelu_bound : True := trivial\nend ProvableContracts.Gelu\n",
        );
        fx.write(
            "contracts/gelu-v1.yaml",
            "equations:\n  e:\n    lean_theorem: Theorems.Gelu\n",
        );
        fx.write(
            "lean/Challenge/gelu-v1.lean",
            &format!("-- EV-7a writes this\ntheorem _root_.{CHALLENGE_NS}.{NAME} (x : Nat) (h : 0 < x) : 0 < g x := sorry\n"),
        );
        fx.write(
            &format!("lean/{COMPARATOR}"),
            "-- the real one is committed\n",
        );
        let g = fx.pv(&["discharge", "gen-axioms", "lean"]);
        assert_eq!(g.0, 0, "gen-axioms: {}", g.1);
        fx
    }

    fn path(&self, rel: &str) -> PathBuf {
        self.dir.path().join(rel)
    }

    fn write(&self, rel: &str, text: &str) {
        let p = self.path(rel);
        std::fs::create_dir_all(p.parent().expect("parent")).expect("mkdir");
        std::fs::write(p, text).expect("write");
    }

    /// `bin/lake` on the test's PATH: `env lean --run <script> --gate Axioms.lean <files>` passes the axiom pins and
    /// the 3 FIPS vectors (the real script's own check; pv reads it before trusting a hash), prints `rows` and exits
    /// `rc`; every other call passes.
    fn stub_lake(&self, rc: i32, rows: &str) {
        self.write("rows.ndjson", rows);
        self.write(
            "bin/lake",
            &format!(
                "#!/bin/sh\nif [ \"$5\" = --gate ]; then printf 'pvl-step axioms 0\\nok    sha256 \"\" = e3\\nok    sha256 \"abc\" = ba\\nok    sha256 \"abcdbcde\" = 24\\npvl-step self-test 0\\n'; cat '{}'; echo 'pvl-step rows {rc}'; echo 'stub comparator rc {rc}' >&2; exit {rc}; fi\nexit 0\n",
                self.path("rows.ndjson").display()
            ),
        );
        let p = self.path("bin/lake");
        let mut perm = std::fs::metadata(&p).expect("meta").permissions();
        std::os::unix::fs::PermissionsExt::set_mode(&mut perm, 0o755);
        std::fs::set_permissions(&p, perm).expect("chmod");
    }

    /// Runs pv with PATH = the fixture's `bin/` (the stub lake, if any), then the system dirs — no real `lake`.
    fn pv(&self, args: &[&str]) -> (i32, String) {
        let path = format!("{}:/usr/bin:/bin", self.path("bin").display());
        let out = Command::new(pv_bin())
            .current_dir(self.dir.path())
            .env("PATH", path)
            .args(args)
            .output()
            .expect("spawn pv");
        (
            out.status.code().unwrap_or(-1),
            format!(
                "{}{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            ),
        )
    }

    fn check(&self) -> (i32, String) {
        self.pv(&["discharge", "check", "lean", "--comparator"])
    }
}

fn row(sol: &str, axioms: &str) -> String {
    format!(
        "{{\"name\": \"{NAME}\", \"challenge_type_hash\": \"{PINNED}\", \"solution_type_hash\": {sol}, \"axioms\": {axioms}}}\n"
    )
}

fn assert_rc(r: &(i32, String), code: i32, needle: &str) {
    assert_eq!(r.0, code, "{}", r.1);
    assert!(r.1.contains(needle), "missing {needle:?}\n{}", r.1);
}

#[test]
fn a_solution_of_the_pinned_statement_accepts() {
    let fx = Fx::new();
    fx.stub_lake(0, &row(&format!("\"{PINNED}\""), "[\"propext\"]"));
    assert_rc(&fx.check(), 0, "COMPARATOR 1/1 challenge(s) closed");
}

#[test]
fn a_solution_of_a_weaker_statement_rejects() {
    let fx = Fx::new();
    fx.stub_lake(0, &row(&format!("\"{WEAKER}\""), "[]"));
    let r = fx.check();
    assert_rc(&r, 1, &format!("FAIL  MISMATCH {NAME}"));
    assert!(r.1.contains(WEAKER) && r.1.contains(PINNED), "{}", r.1);
}

/// #4237 (cop ruling): differing hashes close iff the comparator measured the types defeq at `.instances`.
#[test]
fn differing_hashes_close_only_when_defeq_at_instances() {
    for (d, rc, needle) in [
        ("true", 0, format!("MATCH(instances) {NAME}")),
        ("false", 1, format!("FAIL  MISMATCH {NAME}")),
    ] {
        let fx = Fx::new();
        let r = row(&format!("\"{WEAKER}\""), "[\"propext\"]").replace(
            ", \"axioms\"",
            &format!(", \"defeq_instances\": {d}, \"axioms\""),
        );
        fx.stub_lake(0, &r);
        assert_rc(&fx.check(), rc, &needle);
    }
}

#[test]
fn a_sorry_solution_rejects() {
    let fx = Fx::new();
    fx.stub_lake(0, &row(&format!("\"{PINNED}\""), "[\"sorryAx\"]"));
    assert_rc(&fx.check(), 1, &format!("FAIL  SORRY {NAME}"));
}

#[test]
fn a_missing_solution_rejects() {
    let fx = Fx::new();
    fx.stub_lake(0, &row("null", "null"));
    assert_rc(&fx.check(), 1, &format!("FAIL  MISSING-ROOT {NAME}"));
}

#[test]
fn a_challenge_that_does_not_elaborate_rejects() {
    let fx = Fx::new();
    fx.stub_lake(1, "");
    let r = fx.check();
    assert_rc(&r, 1, "did not elaborate");
    assert!(r.1.contains("stub comparator rc 1"), "{}", r.1);
}

/// Zero rows AND zero declared roots: nothing was compared, a decline.
#[test]
fn zero_rows_declines() {
    let fx = Fx::new();
    fx.write("lean/Challenge/gelu-v1.lean", "-- EV-7a writes this\n");
    fx.stub_lake(0, "");
    assert_rc(&fx.check(), 2, "0 challenge rows");
}

/// #4240: `rowsOf` drops an `isInternal` root and it emits no row — the declared root is counted, rc 1.
#[test]
fn a_declared_root_with_no_row_rejects_as_missing_row() {
    let fx = Fx::new();
    let dropped = "ProvableContracts.Gelu._private_lemma";
    fx.write(
        "lean/Challenge/gelu-v1.lean",
        &format!(
            "theorem _root_.{CHALLENGE_NS}.{NAME} (x : Nat) (h : 0 < x) : 0 < g x := sorry\n\
             theorem _root_.{CHALLENGE_NS}.{dropped} : True := sorry\n"
        ),
    );
    fx.stub_lake(0, &row(&format!("\"{PINNED}\""), "[\"propext\"]"));
    let r = fx.check();
    assert_rc(&r, 1, &format!("FAIL  MISSING-ROW {dropped}"));
    assert!(
        r.1.contains("COMPARATOR 1/1"),
        "judge_rows still sees one row: {}",
        r.1
    );
    assert!(r.1.contains("1 row(s), 2 declared root(s)"), "{}", r.1);
}

/// Zero rows against a declared root is a missing row (rc 1), never the vacuity decline.
#[test]
fn zero_rows_against_a_declared_root_rejects() {
    let fx = Fx::new();
    fx.stub_lake(0, "");
    assert_rc(&fx.check(), 1, &format!("FAIL  MISSING-ROW {NAME}"));
}

#[test]
fn a_row_no_challenge_file_declares_rejects() {
    let fx = Fx::new();
    let ghost = row(&format!("\"{PINNED}\""), "[]").replace(NAME, "ProvableContracts.Gelu.ghost");
    fx.stub_lake(
        0,
        &format!("{}{ghost}", row(&format!("\"{PINNED}\""), "[]")),
    );
    assert_rc(
        &fx.check(),
        1,
        "FAIL  UNEXPECTED-ROW ProvableContracts.Gelu.ghost",
    );
}

#[test]
fn no_challenge_file_declines() {
    let fx = Fx::new();
    fx.stub_lake(0, &row(&format!("\"{PINNED}\""), "[]"));
    std::fs::remove_dir_all(fx.path("lean/Challenge")).expect("rm");
    assert_rc(&fx.check(), 2, "no Challenge/*.lean");
}

#[test]
fn no_lake_declines() {
    let fx = Fx::new();
    assert_rc(&fx.check(), 2, "decline:");
}

#[test]
fn comparator_and_no_lake_conflict() {
    let fx = Fx::new();
    let r = fx.pv(&["discharge", "check", "lean", "--no-lake", "--comparator"]);
    assert_eq!(r.0, 2, "clap refuses the pair: {}", r.1);
    assert!(r.1.contains("cannot be used with"), "{}", r.1);
}

/// The committed script emits exactly the fields `Row` parses, under the namespace and sorry axiom the judge
/// uses, hashes with sha256 (cop ruling on #4201: not a 64-bit hash) and carries the FIPS self-test.
#[test]
fn the_committed_comparator_script_matches_the_row_shape() {
    let f = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../aprender-contracts-staging/lean")
        .join(COMPARATOR);
    let text = std::fs::read_to_string(&f).expect("scripts/Comparator.lean is committed");
    for needle in [
        "\\\"name\\\": ",
        "\\\"challenge_type_hash\\\": ",
        "\\\"solution_type_hash\\\": ",
        "\\\"defeq_instances\\\": ",
        "withTransparency .instances (Meta.isDefEq a b)",
        "if c == s then pure none else some <$> defeqInstances",
        "(`inst_a, `hyp, false), (`inst_a, `rhs, false),",
        "(`inst_a, `dflt, false)] do",
        "is not in the environment",
        "\\\"axioms\\\": ",
        &format!("`{CHALLENGE_NS}"),
        "def sha256 ",
        "--self-test",
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        "autoImplicit",
    ] {
        assert!(text.contains(needle), "Comparator.lean lacks {needle:?}");
    }
    assert!(
        text.contains("def typeHash (e : Expr) : String := sha256 (canon e).toUTF8")
            && !text.contains("hash (canon"),
        "the statement hash must be sha256 over canon, not Lean's 64-bit hash"
    );
    // A failed import is the root cause and `processCommands` drops the header's messages: measured on the
    // lambda run of EV-7a's 39 files, 19 withheld files printed only `Unknown identifier ℝ`, never the missing
    // `.olean`. The header's errors are printed and the file withheld before any command runs.
    assert!(
        text.contains("let hdr := messages.toList.filter (·.severity == .error)"),
        "Comparator.lean must print processHeader's errors (a missing .olean) and withhold the file"
    );
    assert_eq!(SORRY_AXIOM, "sorryAx");
    // `--gate` closes its three steps under the names pv waits for.
    for step in ["\"axioms\"", "\"self-test\"", "\"rows\""] {
        assert!(text.contains(&format!("close {step}")), "{step}");
    }
    assert!(text.contains("s!\"pvl-step {name} {rc}\""));
}

// -- The comparator is started for a few Challenge files at a time: one process keeps every file it has
// elaborated, about 3 GB each. Each row below plants its fault in a file that is not among the first four, and
// nothing may be judged less than in one start with all files.

/// A `lake` that answers file by file: a start prints the rows of the files it was given, exits 1 if one of them
/// is marked `bad`, sleeps if one is marked `hang`, and writes its files to `calls`.
const LAKE_BY_FILE: &str = r#"#!/bin/sh
d='@DIR@'
if [ "$5" = --self-test ]; then
  echo self-test >> "$d/calls"
  [ -e "$d/self-test-fails" ] && exit 1
  [ -e "$d/self-test-rewrites" ] && echo x >> "$d/lean/scripts/Comparator.lean"
  printf 'ok    sha256 a\nok    sha256 b\nok    sha256 c\n'; exit 0
fi
[ "$3" = --run ] || exit 0
shift 4
echo "$*" >> "$d/calls"
rc=0
for f in "$@"; do
  n=${f##*/}
  [ -e "$d/hang/$n" ] && sleep 60
  [ -e "$d/rows/$n" ] && cat "$d/rows/$n"
  [ -e "$d/bad/$n" ] && rc=1
  [ -e "$d/slow/$n" ] && sleep 2
  [ -e "$d/add/$n" ] && echo x > "$d/lean/Challenge/z99.lean"
  [ -e "$d/rewrite/$n" ] && echo x >> "$d/lean/scripts/Comparator.lean"
done
exit $rc
"#;

fn root(i: usize) -> String {
    format!("ProvableContracts.Gelu.r{i:02}")
}

fn declares(i: usize) -> String {
    format!(
        "theorem _root_.{CHALLENGE_NS}.{} : True := sorry\n",
        root(i)
    )
}

fn closes(i: usize, sol: &str) -> String {
    row(&format!("\"{sol}\""), "[]").replace(NAME, &root(i))
}

fn challenge(i: usize) -> String {
    format!("lean/Challenge/e{i:02}.lean")
}

/// `n` Challenge files `e01.lean`.., each declaring one root and answered by one closing row.
fn many(n: usize) -> Fx {
    let fx = Fx::new();
    std::fs::remove_file(fx.path("lean/Challenge/gelu-v1.lean")).expect("rm");
    for i in 1..=n {
        fx.write(&challenge(i), &declares(i));
        fx.write(&format!("rows/e{i:02}.lean"), &closes(i, PINNED));
    }
    fx.write(
        "bin/lake",
        &LAKE_BY_FILE.replace("@DIR@", &fx.dir.path().display().to_string()),
    );
    let p = fx.path("bin/lake");
    let mut perm = std::fs::metadata(&p).expect("meta").permissions();
    std::os::unix::fs::PermissionsExt::set_mode(&mut perm, 0o755);
    std::fs::set_permissions(&p, perm).expect("chmod");
    fx
}

fn calls(fx: &Fx) -> Vec<String> {
    std::fs::read_to_string(fx.path("calls"))
        .unwrap_or_default()
        .lines()
        .map(str::to_string)
        .collect()
}

/// The files of every start, in order. The self-test ran first, there was more than one start, and none was
/// given more than four files (about 12 GB).
fn starts(fx: &Fx) -> Vec<String> {
    let c = calls(fx);
    assert_eq!(c.first().map(String::as_str), Some("self-test"), "{c:?}");
    let starts = &c[1..];
    assert!(
        starts.len() > 1 && starts.iter().all(|s| s.split(' ').count() <= 4),
        "a few files per start: {starts:?}"
    );
    starts
        .iter()
        .flat_map(|s| s.split(' ').map(str::to_string))
        .collect()
}

#[test]
fn many_files_are_compared_a_few_per_start_and_each_exactly_once() {
    let fx = many(9);
    let r = fx.check();
    assert_rc(&r, 0, "COMPARATOR 9/9 challenge(s) closed");
    assert!(r.1.contains("9 row(s), 9 declared root(s)"), "{}", r.1);
    assert!(r.1.contains("(9 file(s))"), "{}", r.1);
    let on_disk: Vec<String> = (1..=9).map(|i| format!("Challenge/e{i:02}.lean")).collect();
    assert_eq!(starts(&fx), on_disk);
}

#[test]
fn a_start_that_exits_nonzero_rejects_though_every_row_was_printed() {
    let fx = many(9);
    fx.write("bad/e06.lean", "");
    assert_rc(&fx.check(), 1, "exited 1");
    starts(&fx);
}

#[test]
fn a_start_that_prints_no_row_rejects() {
    let fx = many(9);
    for i in 5..=9 {
        fx.write(&challenge(i), "-- declares nothing\n");
        std::fs::remove_file(fx.path(&format!("rows/e{i:02}.lean"))).expect("rm");
    }
    assert_rc(&fx.check(), 1, "printed no row");
    starts(&fx);
}

#[test]
fn an_unreadable_row_in_the_last_start_rejects() {
    let fx = many(9);
    fx.write("rows/e09.lean", "not a row\n");
    assert_rc(&fx.check(), 1, "comparator output line");
    starts(&fx);
}

#[test]
fn a_time_out_in_one_start_rejects() {
    let fx = many(9);
    fx.write("hang/e06.lean", "");
    let r = fx.pv(&[
        "discharge",
        "check",
        "lean",
        "--comparator",
        "--lake-timeout",
        "5",
    ]);
    assert_rc(&r, 1, "timed out after 5s");
    starts(&fx);
}

/// The judge sees the rows of every start at once, against the roots of every file.
#[test]
fn a_fault_in_a_later_start_is_still_named() {
    let missing = many(9);
    std::fs::remove_file(missing.path("rows/e06.lean")).expect("rm");
    assert_rc(
        &missing.check(),
        1,
        &format!("FAIL  MISSING-ROW {}", root(6)),
    );
    starts(&missing);

    let twice = many(9);
    twice.write(&challenge(9), &declares(1));
    twice.write("rows/e09.lean", &closes(1, PINNED));
    assert_rc(
        &twice.check(),
        1,
        &format!("FAIL  DUPLICATE {CHALLENGE_NS}.{}", root(1)),
    );
    starts(&twice);

    let weaker = many(9);
    weaker.write("rows/e09.lean", &closes(9, WEAKER));
    assert_rc(&weaker.check(), 1, &format!("FAIL  MISMATCH {}", root(9)));
    starts(&weaker);
}

#[test]
fn a_failing_self_test_starts_no_comparison() {
    let fx = many(9);
    fx.write("self-test-fails", "");
    assert_rc(&fx.check(), 1, "--self-test");
    assert_eq!(calls(&fx), ["self-test"]);
}

/// `--lake-timeout` is one limit for all starts together: three starts of 2 s each do not fit into 5 s.
#[test]
fn starts_that_each_fit_the_limit_but_not_together_time_out() {
    let fx = many(9);
    for i in [1, 5, 9] {
        fx.write(&format!("slow/e{i:02}.lean"), "");
    }
    let r = fx.pv(&[
        "discharge",
        "check",
        "lean",
        "--comparator",
        "--lake-timeout",
        "5",
    ]);
    assert_rc(&r, 1, "timed out after 5s");
    starts(&fx);
}

/// A file that rewrites the judge while it is elaborated would be judged by its own script in the next start.
#[test]
fn a_script_that_changes_during_a_start_stops_the_next_one() {
    let fx = many(9);
    fx.write("rewrite/e01.lean", "");
    assert_rc(&fx.check(), 1, "Comparator.lean changed");
    assert_eq!(calls(&fx).len(), 2, "{:?}", calls(&fx));
}

/// The script that was tested is the one that judges.
#[test]
fn a_script_that_changes_during_the_self_test_starts_no_comparison() {
    let fx = many(9);
    fx.write("self-test-rewrites", "");
    assert_rc(&fx.check(), 1, "Comparator.lean changed");
    assert_eq!(calls(&fx), ["self-test"]);
}

/// Two starts are already several: the second prints no row.
#[test]
fn two_starts_of_which_one_prints_no_row_reject() {
    let fx = many(6);
    for i in 4..=6 {
        fx.write(&challenge(i), "-- declares nothing\n");
        std::fs::remove_file(fx.path(&format!("rows/e{i:02}.lean"))).expect("rm");
    }
    let r = fx.check();
    assert_rc(&r, 1, "printed no row");
    assert!(r.1.contains("(start 2/2, "), "{}", r.1);
    starts(&fx);
}

/// The files compared are counted against the directory as it stands after the last start.
#[test]
fn a_challenge_file_that_appears_during_a_start_rejects() {
    let fx = many(9);
    fx.write("add/e01.lean", "");
    assert_rc(&fx.check(), 1, "9 of 10 Challenge file(s) compared");
    starts(&fx);
}
