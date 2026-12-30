//! Drift detection — detect stale contracts via git timestamps.
//!
//! A contract is "stale" if it was modified after the binding file was
//! last updated, meaning the binding may reference an outdated version.
//!
//! `drift = 1.0 - (stale_contracts / total_bound_contracts)`

use std::collections::HashSet;
use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};
use std::process::Command;

/// How far before the binding's own commit the search for later changes still goes.
///
/// `git log` stops at the first commits older than its bound. With committer clocks that disagree
/// a parent can be newer than its child, and a bound at the binding's exact timestamp would hide
/// such a parent. A day covers the skew.
const CLOCK_SKEW_ALLOWANCE_SECS: u64 = 24 * 60 * 60;

/// Detect which bound contracts are stale relative to a binding file.
///
/// A contract is stale if its last commit (`git log -1 --format=%ct -- <file>`) is more recent
/// than the binding file's. That query walks back to the last commit that touched the file,
/// however old, so asking it once per contract walked most of the history once per contract. One
/// query over all the contracts first names those that changed since the binding, and only they
/// are asked for their timestamp.
///
/// Returns the set of stale contract stems (filenames like "softmax-kernel-v1.yaml").
pub fn detect_stale_contracts<S: std::hash::BuildHasher>(
    contract_dir: &Path,
    binding_path: &Path,
    bound_stems: &HashSet<&str, S>,
) -> HashSet<String> {
    stale_contracts(
        &|| Command::new("git"),
        contract_dir,
        binding_path,
        bound_stems,
    )
}

/// [`detect_stale_contracts`] with the `git` command to start from as an argument.
fn stale_contracts<S: std::hash::BuildHasher>(
    git: &dyn Fn() -> Command,
    contract_dir: &Path,
    binding_path: &Path,
    bound_stems: &HashSet<&str, S>,
) -> HashSet<String> {
    let binding_ts = last_commit_ts(git, binding_path);
    if binding_ts == 0 {
        // No git history for binding — can't detect drift
        return HashSet::new();
    }

    let bound: Vec<(&str, PathBuf)> = bound_stems
        .iter()
        .map(|stem| (*stem, contract_dir.join(stem)))
        .filter(|(_, path)| path.exists())
        .collect();
    let paths: Vec<&Path> = bound.iter().map(|(_, path)| path.as_path()).collect();
    let changed = changed_since(
        git,
        &paths,
        binding_ts.saturating_sub(CLOCK_SKEW_ALLOWANCE_SECS),
    );
    bound
        .iter()
        // Without an answer every contract is asked, as if there were no first query.
        .filter(|(_, path)| {
            changed
                .as_ref()
                .is_none_or(|names| path.file_name().is_none_or(|name| names.contains(name)))
        })
        .filter(|(_, path)| last_commit_ts(git, path) > binding_ts)
        .map(|(stem, _)| (*stem).to_string())
        .collect()
}

/// Compute drift score from stale contract count.
///
/// `drift = 1.0 - (stale / total)` where:
/// - `stale` = number of bound contracts modified after binding
/// - `total` = total number of bound contracts
///
/// Returns 1.0 (perfect freshness) when no contracts are stale,
/// and 0.0 when all bound contracts are stale.
#[allow(clippy::cast_precision_loss)]
pub fn compute_drift(stale_count: usize, total_bound: usize) -> f64 {
    if total_bound == 0 {
        return 1.0;
    }
    1.0 - (stale_count as f64 / total_bound as f64)
}

/// The file names of those `paths` that a commit not older than `oldest` (a unix timestamp)
/// changed. `None` when git gives no answer.
///
/// The set may hold too much but not too little: names are compared without their directory, and
/// `--full-history -m` also lists changes that the history of a single path leaves out.
fn changed_since(
    git: &dyn Fn() -> Command,
    paths: &[&Path],
    oldest: u64,
) -> Option<HashSet<OsString>> {
    if paths.is_empty() {
        return Some(HashSet::new());
    }
    let output = git()
        .args(["-c", "core.quotePath=false", "log", "--full-history", "-m"])
        .arg(format!("--max-age={oldest}"))
        .args(["--format=", "--name-only", "--"])
        .args(paths)
        .output()
        .ok()
        .filter(|o| o.status.success())?;
    // Not lossy: a name that is not UTF-8 gives no answer, and then every contract is asked.
    let listed = String::from_utf8(output.stdout).ok()?;
    Some(
        listed
            .lines()
            .filter_map(|line| Path::new(line).file_name())
            .map(OsStr::to_os_string)
            .collect(),
    )
}

/// Get the unix timestamp of the last git commit that touched a file.
///
/// Returns 0 if the file is not tracked by git or git is unavailable.
fn last_commit_ts(git: &dyn Fn() -> Command, path: &Path) -> u64 {
    match git()
        .args(["log", "-1", "--format=%ct", "--"])
        .arg(path)
        .output()
    {
        Ok(o) if o.status.success() => {
            let s = String::from_utf8_lossy(&o.stdout);
            s.trim().parse().unwrap_or(0)
        }
        _ => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compute_drift_no_stale() {
        assert!((compute_drift(0, 10) - 1.0).abs() < 1e-9);
    }

    #[test]
    fn compute_drift_all_stale() {
        assert!((compute_drift(5, 5) - 0.0).abs() < 1e-9);
    }

    #[test]
    fn compute_drift_partial() {
        assert!((compute_drift(2, 10) - 0.8).abs() < 1e-9);
    }

    #[test]
    fn compute_drift_empty_total() {
        assert!((compute_drift(0, 0) - 1.0).abs() < 1e-9);
    }

    #[test]
    #[ignore] // Requires git repo — skipped in container CI
    fn git_ts_for_real_contract() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../contracts/softmax-kernel-v1.yaml");
        let ts = last_commit_ts(&|| Command::new("git"), &path);
        assert!(ts > 0, "softmax contract should have a git timestamp");
    }

    #[test]
    fn git_ts_nonexistent_file() {
        let ts = last_commit_ts(&|| Command::new("git"), Path::new("/nonexistent/file.yaml"));
        assert_eq!(ts, 0);
    }

    /// `git` in `dir`, whatever repository the test process itself was started for.
    fn git_in(dir: &Path) -> Command {
        let mut git = Command::new("git");
        git.current_dir(dir)
            .env_remove("GIT_DIR")
            .env_remove("GIT_WORK_TREE")
            .env_remove("GIT_INDEX_FILE");
        git
    }

    /// Runs git in `dir` with both commit dates set to `date`.
    fn commit_step(dir: &Path, date: u64, args: &[&str]) {
        let stamp = format!("{date} +0000");
        let status = git_in(dir)
            .args(["-c", "user.name=drift"])
            .args(["-c", "user.email=drift@example.invalid"])
            .args(["-c", "commit.gpgsign=false"])
            .args(["-c", "core.hooksPath=.no-hooks"])
            .args(args)
            .env("GIT_COMMITTER_DATE", &stamp)
            .env("GIT_AUTHOR_DATE", &stamp)
            .status()
            .expect("git is runnable");
        assert!(status.success(), "git {args:?} failed");
    }

    /// In a throwaway repository, so the answer does not depend on this checkout's history: the
    /// stale set is the one that asking every contract for its last commit gives, also for a
    /// commit with the binding's own timestamp, a newer commit under a slightly older one, a
    /// change that only a merged branch made, and a name git would quote.
    #[test]
    fn the_stale_set_equals_asking_every_contract() {
        const DAY: u64 = 24 * 60 * 60;
        const START: u64 = 1_700_000_000;
        let binding_ts = START + 10 * DAY;
        let repo = tempfile::tempdir().expect("tempdir");
        let dir = repo.path();
        let commit = |file: &str, date: u64| {
            std::fs::write(dir.join(file), format!("date: {date}\n")).expect("write");
            commit_step(dir, date, &["add", file]);
            commit_step(dir, date, &["commit", "-q", "-m", file]);
        };
        commit_step(dir, START, &["init", "-q", "-b", "main"]);
        commit("ancient.yaml", START);
        commit("rewritten.yaml", START + DAY);
        commit("merged.yaml", START + DAY);
        commit("binding.yaml", binding_ts);
        commit("same-second.yaml", binding_ts);
        commit_step(dir, binding_ts, &["checkout", "-q", "-b", "side"]);
        commit("merged.yaml", binding_ts + 30);
        commit_step(dir, binding_ts, &["checkout", "-q", "main"]);
        commit("newer.yaml", binding_ts + 1);
        commit("caf\u{e9}.yaml", binding_ts + 2);
        commit("rewritten.yaml", binding_ts + 60);
        // An hour older than the binding and than its own parent.
        commit("skewed.yaml", binding_ts - 3600);
        commit_step(
            dir,
            binding_ts + 90,
            &["merge", "-q", "--no-ff", "-m", "merge", "side"],
        );
        std::fs::write(dir.join("untracked.yaml"), "x: 1\n").expect("write");

        let git = || git_in(dir);
        let bound: HashSet<&str> = [
            "ancient.yaml",
            "rewritten.yaml",
            "merged.yaml",
            "same-second.yaml",
            "newer.yaml",
            "caf\u{e9}.yaml",
            "skewed.yaml",
            "untracked.yaml",
            "absent.yaml",
        ]
        .into();
        let one_by_one: HashSet<String> = bound
            .iter()
            .filter(|name| dir.join(name).exists())
            .filter(|name| last_commit_ts(&git, &dir.join(name)) > binding_ts)
            .map(|name| (*name).to_string())
            .collect();
        let want = [
            "rewritten.yaml",
            "merged.yaml",
            "newer.yaml",
            "caf\u{e9}.yaml",
        ];
        assert_eq!(one_by_one, want.map(String::from).into());
        let binding = dir.join("binding.yaml");
        assert_eq!(stale_contracts(&git, dir, &binding, &bound), one_by_one);

        // Not vacuous: the first query does leave out what did not change.
        let (old, new) = (dir.join("ancient.yaml"), dir.join("newer.yaml"));
        let changed = changed_since(&git, &[&old, &new], binding_ts).expect("git answers");
        assert_eq!(changed, HashSet::from([OsString::from("newer.yaml")]));
        // And when it gives no answer, every contract is still asked.
        let first_query_fails = || {
            let mut sh = Command::new("sh");
            sh.current_dir(dir)
                .args(["-c", r#"[ "$1" != -c ] && exec git "$@"; exit 9"#, "sh"]);
            sh
        };
        assert_eq!(changed_since(&first_query_fails, &[&new], binding_ts), None);
        assert_eq!(
            stale_contracts(&first_query_fails, dir, &binding, &bound),
            one_by_one
        );
    }

    #[test]
    fn detect_stale_with_real_files() {
        let contract_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../contracts");
        let binding_path = contract_dir.join("aprender/binding.yaml");

        let mut bound = HashSet::new();
        bound.insert("softmax-kernel-v1.yaml");

        let stale = detect_stale_contracts(&contract_dir, &binding_path, &bound);
        // Result depends on actual git history — just check it doesn't panic
        assert!(stale.len() <= 1);
    }

    /// The answer is that of asking git about one contract after the other.
    #[test]
    fn detect_stale_equals_one_contract_at_a_time() {
        let contract_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../contracts");
        let mut names: Vec<String> = std::fs::read_dir(&contract_dir)
            .expect("contracts/")
            .flatten()
            .map(|entry| entry.file_name().to_string_lossy().into_owned())
            .filter(|name| name.ends_with(".yaml"))
            .collect();
        names.sort();
        let mut bound: Vec<&str> = names.iter().step_by(35).map(String::as_str).collect();
        assert!(
            bound.len() > 32,
            "too few for several threads: {}",
            bound.len()
        );
        let times: Vec<u64> = bound
            .iter()
            .map(|name| last_commit_ts(&|| Command::new("git"), &contract_dir.join(name)))
            .collect();
        // The oldest contract stands in for the binding: whatever is newer is stale.
        let (oldest, binding_ts) = (0..times.len())
            .map(|i| (bound[i], times[i]))
            .min_by_key(|(_, ts)| *ts)
            .expect("a contract");
        let expected: HashSet<String> = bound
            .iter()
            .zip(&times)
            .filter(|(_, ts)| binding_ts > 0 && **ts > binding_ts)
            .map(|(name, _)| (*name).to_string())
            .collect();
        bound.push("nonexistent-contract-v1.yaml");
        let bound: HashSet<&str> = bound.into_iter().collect();
        assert_eq!(
            detect_stale_contracts(&contract_dir, &contract_dir.join(oldest), &bound),
            expected
        );
    }

    #[test]
    fn detect_stale_no_git_binding() {
        // Binding path with no git history → early return, no stale contracts
        let contract_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../contracts");
        let mut bound = HashSet::new();
        bound.insert("softmax-kernel-v1.yaml");
        let stale = detect_stale_contracts(
            &contract_dir,
            Path::new("/tmp/nonexistent-binding.yaml"),
            &bound,
        );
        assert!(stale.is_empty());
    }

    #[test]
    fn detect_stale_missing_contract_file() {
        // Bound stem that doesn't exist on disk → skip (continue branch)
        let contract_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../contracts");
        let binding_path = contract_dir.join("aprender/binding.yaml");
        let mut bound = HashSet::new();
        bound.insert("nonexistent-contract-v1.yaml");
        let stale = detect_stale_contracts(&contract_dir, &binding_path, &bound);
        assert!(stale.is_empty());
    }
}
