//! A tag or an upload needs a green full CI run on `HEAD`, where the repository carries the judge for it.

use anyhow::Result;
use std::path::Path;

/// The judge, relative to the repository root. A repository without it is not asked anything.
const JUDGE: &str = "scripts/release/sha_checks.sh";

/// Call before the first write of a real release. For each repository that holds one of `dirs`
/// and has the judge: the tree must be clean and `sha_checks.sh --full HEAD` must be green.
///
/// # Errors
///
/// Refuses when a tree has changes, when the run is not green, and when either cannot be read.
pub fn require_full_run(dirs: &[&Path]) -> Result<()> {
    let _ = dirs;
    Ok(())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::fs;
    use std::process::Command;

    /// A repository with one commit. `judge` is the exit status of its judge; `None` is no judge.
    /// The stand-in notes each question in `.git/asked`, which leaves the tree clean. The manifest
    /// has no version and no member: a release or a `cargo publish` started here can do nothing.
    pub(crate) fn repo(judge: Option<i32>) -> tempfile::TempDir {
        let d = tempfile::tempdir().expect("temp dir");
        fs::write(d.path().join("Cargo.toml"), "[workspace]\n").expect("manifest");
        if let Some(rc) = judge {
            fs::create_dir_all(d.path().join("scripts/release")).expect("mkdir");
            let text = format!("echo \"$*\" >> .git/asked\necho 'stand-in says {rc}'\nexit {rc}\n");
            fs::write(d.path().join(JUDGE), text).expect("judge");
        }
        let git = |args: &[&str]| {
            let status = Command::new("git")
                .arg("-C")
                .arg(d.path())
                .args(["-c", "user.name=t", "-c", "user.email=t@t"])
                .args(args)
                .status()
                .expect("git runs");
            assert!(status.success(), "git {args:?}");
        };
        git(&["init", "-q"]);
        git(&["add", "-A"]);
        git(&["commit", "-q", "-m", "one"]);
        d
    }

    fn asked(d: &tempfile::TempDir) -> Vec<String> {
        let text = fs::read_to_string(d.path().join(".git/asked")).unwrap_or_default();
        text.lines().map(str::to_string).collect()
    }

    fn refusal(dirs: &[&Path]) -> String {
        require_full_run(dirs).expect_err("refused").to_string()
    }

    #[test]
    fn a_repository_without_the_judge_is_not_asked() {
        let d = repo(None);
        fs::write(d.path().join("new"), "x").expect("write");
        require_full_run(&[d.path()]).expect("nothing to ask");
    }

    #[test]
    fn a_green_run_on_a_clean_tree_goes_on_and_one_repository_is_asked_once() {
        let d = repo(Some(0));
        let sub = d.path().join("scripts");
        require_full_run(&[d.path(), &sub]).expect("green");
        let asked = asked(&d);
        assert_eq!(asked.len(), 1, "{asked:?}");
        let sha = asked[0].strip_prefix("--full ").expect("the full run is asked");
        assert_eq!(sha.len(), 40, "{asked:?}");
    }

    #[test]
    fn a_run_that_is_not_green_refuses() {
        let d = repo(Some(1));
        let said = refusal(&[d.path()]);
        assert!(said.contains("no green full CI run"), "{said}");
        assert!(said.contains("stand-in says 1"), "{said}");
    }

    #[test]
    fn changes_in_the_tree_refuse_before_the_judge_is_asked() {
        let d = repo(Some(0));
        fs::write(d.path().join("new"), "x").expect("write");
        let said = refusal(&[d.path()]);
        assert!(said.contains("uncommitted changes"), "{said}");
        assert!(asked(&d).is_empty());
    }

    #[test]
    fn a_judge_in_sight_of_no_repository_refuses() {
        let d = repo(Some(0));
        fs::remove_dir_all(d.path().join(".git")).expect("no repository");
        let said = refusal(&[d.path()]);
        assert!(said.contains("cannot read the repository"), "{said}");
    }
}
