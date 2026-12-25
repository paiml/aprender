//! The Lean half of `pv discharge check`: is the build current, one Lean process for every step, and the verdict cache.

use std::collections::BTreeSet;
use std::ffi::OsStr;
use std::path::{Path, PathBuf};

use provable_contracts::discharge::cache::{self, Measured};
use provable_contracts::discharge::comparator::{self, COMPARATOR};
use provable_contracts::discharge::{Report, AXIOMS_FILE};

use super::{
    compare, elaborate, errors, judge_rows, judge_self_test, open, raw_exit, recheck, tail,
    verdict, Bounded, Lake, Leanchecker, Res, TIMED_OUT,
};

/// What `Comparator.lean --gate` prints to close a step: `pvl-step <name> <rc>`.
const STEP: &str = "pvl-step ";

/// Which Lean steps to run.
#[derive(Debug, Clone)]
pub(super) struct Plan {
    pub no_lake: bool,
    pub comparator: bool,
    pub leanchecker: Option<Leanchecker>,
    /// `None` = the cache is neither read nor written.
    pub cache: Option<Keyed>,
}

/// The parts of the cache key only the caller knows.
#[derive(Debug, Clone)]
pub(super) struct Keyed {
    pub contracts: BTreeSet<PathBuf>,
    pub flags: String,
}

/// The Lean steps, unless `r` is already settled, then the verdict.
pub(super) fn finish(lake: Lake<'_>, mut r: Report, lean_dir: &Path, plan: &Plan) -> Res {
    if open(&r) && !plan.no_lake {
        match &plan.cache {
            Some(k) => through_cache(lake, lean_dir, plan, k, &mut r),
            None => {
                fresh(lake, lean_dir, plan, &mut r);
            }
        }
    }
    verdict(r, lean_dir)
}

/// The stored verdict on exactly these inputs, or a fresh one, stored when it is a clean accept.
fn through_cache(lake: Lake<'_>, lean_dir: &Path, plan: &Plan, k: &Keyed, r: &mut Report) {
    let key = match key(lake, lean_dir, k) {
        Ok(key) => key,
        Err(e) => {
            r.lines.push(format!("note  verdict cache not used: {e}"));
            fresh(lake, lean_dir, plan, r);
            return;
        }
    };
    match cache::lookup(lean_dir, &key) {
        Ok(Some(m)) => {
            if replay(&m, &key, lean_dir, plan, r) {
                return;
            }
            r.lines
                .push("note  the cached verdict is not an accept: ignored".to_string());
        }
        Ok(None) => {}
        Err(e) => r.lines.push(format!("note  cache entry ignored: {e}")),
    }
    let Some(m) = fresh(lake, lean_dir, plan, r).filter(|_| open(r)) else {
        return;
    };
    // An input edited while Lean ran: the verdict may be on either version.
    if self::key(lake, lean_dir, k).as_ref() != Ok(&key) {
        r.lines
            .push("note  verdict not cached: an input changed while Lean ran".to_string());
        return;
    }
    r.lines.push(match cache::store(lean_dir, &key, &m) {
        Ok(p) => format!("wrote {}", p.display()),
        Err(e) => format!("note  verdict not cached: {e}"),
    });
}

fn key(lake: Lake<'_>, lean_dir: &Path, k: &Keyed) -> Result<String, String> {
    let tool = match lake.run(&["--version"], lean_dir) {
        Ok(Bounded::Done(o)) if o.status.success() => {
            String::from_utf8_lossy(&o.stdout).into_owned()
        }
        Ok(_) => return Err("`lake --version` failed".to_string()),
        Err(e) => return Err(format!("lake could not be run ({e})")),
    };
    let env: Vec<(String, String)> = std::env::vars_os()
        .map(|(k, v)| {
            (
                k.to_string_lossy().into_owned(),
                v.to_string_lossy().into_owned(),
            )
        })
        .collect();
    cache::key(&cache::Inputs {
        lean_dir,
        contracts: &k.contracts,
        flags: &k.flags,
        tool: &tool,
        command_source: concat!(
            include_str!("discharge.rs"),
            include_str!("discharge_cached.rs")
        ),
        env: &env,
    })
}

/// Judge a stored measurement as a fresh one is judged. `false`, and `r` untouched, unless that accepts.
fn replay(m: &Measured, key: &str, lean_dir: &Path, plan: &Plan, r: &mut Report) -> bool {
    let mut out = r.clone();
    out.lines.push(format!(
        "CACHED  Lean did not run: a clean accept of the same inputs is stored in {}",
        cache::entry_path(lean_dir, key).display()
    ));
    out.lines.push(format!("ok    {AXIOMS_FILE} (cached)"));
    match (plan.comparator, &m.self_test, &m.rows) {
        (false, None, None) => {}
        (true, Some(self_test), Some(rows)) => {
            let files = comparator::challenge_files(lean_dir);
            let what = format!("{COMPARATOR} --self-test (cached)");
            if judge_self_test(&what, 0, self_test, "", &mut out) {
                let what = format!("{COMPARATOR} ({} file(s), cached)", files.len());
                judge_rows(&what, rows, lean_dir, &files, &mut out);
            }
        }
        _ => return false,
    }
    let accepted = open(&out);
    if accepted {
        *r = out;
    }
    accepted
}

/// Run the steps. `Some` holds what they printed when every one of them ran to its end; `r` says how it was judged.
fn fresh(lake: Lake<'_>, lean_dir: &Path, plan: &Plan, r: &mut Report) -> Option<Measured> {
    if !build_is_current(lake, lean_dir, r) {
        return None;
    }
    let files = comparator::challenge_files(lean_dir);
    let comparable = !files.is_empty() && lean_dir.join(COMPARATOR).is_file();
    let measured = if plan.comparator && comparable {
        gate(lake, lean_dir, &files, r)
    } else {
        elaborate(lake, lean_dir, r);
        if plan.comparator && open(r) {
            // Declines: there is nothing to compare, or nothing to compare it with.
            compare(lake, lean_dir, r);
        }
        Some(Measured::default())
    };
    if let Some(lc) = plan.leanchecker.filter(|_| open(r)) {
        recheck(lake, lean_dir, lc, r);
    }
    measured
}

/// `lake build --no-build`: Lean reads the `.olean` files and never the sources, so on a build older than its sources
/// every step below would judge proofs that are no longer there. Not current declines: nothing was judged.
fn build_is_current(lake: Lake<'_>, lean_dir: &Path, r: &mut Report) -> bool {
    let what = "lake build --no-build";
    match lake.run(&["build", "--no-build"], lean_dir) {
        Ok(Bounded::Done(o)) if o.status.success() => {
            r.lines.push(format!("ok    {what}"));
            return true;
        }
        Ok(Bounded::Done(o)) => {
            let text = format!(
                "{}{}",
                String::from_utf8_lossy(&o.stdout),
                String::from_utf8_lossy(&o.stderr)
            );
            r.lines
                .push(format!("{what} exited {}:", raw_exit(o.status)));
            r.lines.extend(tail(&text));
            r.decline = Some(format!(
                "the built tree under {} is not current with its sources: run build.sh first",
                lean_dir.display()
            ));
        }
        Ok(Bounded::TimedOut(pgid)) => {
            r.lines.push(lake.timed_out(what, pgid));
            r.reject = true;
        }
        Err(e) => {
            r.decline = Some(format!(
                "lake could not be run ({e}): {AXIOMS_FILE} was not elaborated"
            ));
        }
    }
    false
}

/// `lake env lean --run scripts/Comparator.lean --gate Axioms.lean Challenge/*.lean`: the axiom pins, the comparator's
/// self-test and its rows in one process, judged one after the other as three separate calls would be.
fn gate(lake: Lake<'_>, lean_dir: &Path, files: &[PathBuf], r: &mut Report) -> Option<Measured> {
    let what = format!(
        "lake env lean --run {COMPARATOR} --gate {AXIOMS_FILE} ({} file(s))",
        files.len()
    );
    let mut args: Vec<&OsStr> = ["env", "lean", "--run", COMPARATOR, "--gate", AXIOMS_FILE]
        .map(OsStr::new)
        .to_vec();
    args.extend(files.iter().map(|f| f.as_os_str()));
    let o = match lake.run(&args, lean_dir) {
        Ok(Bounded::Done(o)) => o,
        Ok(Bounded::TimedOut(pgid)) => {
            r.lake_exit = Some(TIMED_OUT);
            r.lines.push(lake.timed_out(&what, pgid));
            r.reject = true;
            return None;
        }
        Err(e) => {
            r.decline = Some(format!(
                "lake could not be run ({e}): {AXIOMS_FILE} was not elaborated"
            ));
            return None;
        }
    };
    let (stdout, stderr) = (
        String::from_utf8_lossy(&o.stdout),
        String::from_utf8_lossy(&o.stderr),
    );
    let exit = raw_exit(o.status);
    let mut steps = steps(&stdout).into_iter();
    let mut next = |name: &str, r: &mut Report| {
        let step = steps.next().filter(|s| s.name == name);
        if step.is_none() {
            r.lines.push(format!(
                "FAIL  {what} exited {exit} without a verdict on its step `{name}`"
            ));
            r.lines.extend(tail(&stderr));
            r.reject = true;
        }
        step
    };

    let axioms = next("axioms", r);
    r.lake_exit = Some(axioms.as_ref().map_or(exit, |s| s.rc));
    let axioms = axioms?;
    if axioms.rc != 0 {
        r.lines
            .push(format!("FAIL  {AXIOMS_FILE} did not elaborate"));
        r.lines.extend(errors(&stderr));
        r.reject = true;
        return None;
    }
    r.lines.push(format!("ok    {AXIOMS_FILE}"));

    let self_test = next("self-test", r)?;
    let name = format!("{COMPARATOR} --self-test");
    if !judge_self_test(&name, self_test.rc, &self_test.out, &stderr, r) {
        return None;
    }

    let rows = next("rows", r)?;
    if rows.rc != 0 || exit != 0 {
        r.lines.push(format!(
            "FAIL  {what} exited {exit} -- a Challenge file did not elaborate; its rows were withheld"
        ));
        r.lines.extend(tail(&stderr));
        r.reject = true;
        return None;
    }
    judge_rows(&what, &rows.out, lean_dir, files, r);
    Some(Measured {
        self_test: Some(self_test.out),
        rows: Some(rows.out),
    })
}

/// One closed step of `--gate`: its name, its exit, and what it printed.
#[derive(Debug, PartialEq, Eq)]
struct Step {
    name: String,
    rc: i32,
    out: String,
}

/// The steps `stdout` closes. Text after the last marker belongs to a step that never ended, and is not one.
fn steps(stdout: &str) -> Vec<Step> {
    let mut out = Vec::new();
    let mut body = String::new();
    for line in stdout.lines() {
        let closed = line
            .strip_prefix(STEP)
            .and_then(|s| s.rsplit_once(' '))
            .and_then(|(name, rc)| Some((name.to_string(), rc.parse().ok()?)));
        if let Some((name, rc)) = closed {
            let out_of_step = std::mem::take(&mut body);
            out.push(Step {
                name,
                rc,
                out: out_of_step,
            });
        } else {
            body.push_str(line);
            body.push('\n');
        }
    }
    out
}

#[cfg(test)]
#[path = "discharge_cached_tests.rs"]
mod tests;
