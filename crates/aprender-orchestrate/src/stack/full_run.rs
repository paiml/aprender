//! A tag or an upload needs a green full CI run on `HEAD`, where the repository carries the judge for it.

use anyhow::{anyhow, bail, Result};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

/// The judge, relative to the repository root. A repository without it is not asked anything.
const JUDGE: &str = "scripts/release/sha_checks.sh";

/// Call before the first write of a real release. For each repository that holds one of `dirs`
/// and has the judge: the tree must be clean and `sha_checks.sh --full HEAD` must be green.
///
/// # Errors
///
/// Refuses when a tree has changes, when the run is not green, and when either cannot be read.
pub fn require_full_run(dirs: &[&Path]) -> Result<()> {
    let mut asked: Vec<PathBuf> = Vec::new();
    for dir in dirs {
        let Some(root) = judged_root(dir)? else {
            continue;
        };
        if !asked.contains(&root) {
            ask(&root)?;
            asked.push(root);
        }
    }
    Ok(())
}

fn git(dir: &Path, args: &[&str]) -> Result<Output> {
    Command::new("git")
        .arg("-C")
        .arg(dir)
        .args(args)
        .output()
        .map_err(|e| anyhow!("git did not run: {e}; nothing was tagged or published"))
}

/// The root of the repository of `dir` when it has the judge, `None` when it has none.
fn judged_root(dir: &Path) -> Result<Option<PathBuf>> {
    let top = git(dir, &["rev-parse", "--show-toplevel"])?;
    if !top.status.success() {
        // Nothing to ask without a repository, unless the judge is in sight and git failed to read.
        if dir.canonicalize()?.ancestors().any(|a| a.join(JUDGE).is_file()) {
            bail!(
                "git cannot read the repository of {}; nothing was tagged or published",
                dir.display()
            );
        }
        return Ok(None);
    }
    let root = PathBuf::from(String::from_utf8_lossy(&top.stdout).trim_end());
    let committed = git(&root, &["cat-file", "-e", &format!("HEAD:{JUDGE}")])?;
    let judged = committed.status.success() || root.join(JUDGE).is_file();
    Ok(judged.then_some(root))
}

fn ask(root: &Path) -> Result<()> {
    let tree = git(root, &["status", "--porcelain", "--untracked-files=normal"])?;
    if !tree.status.success() || !tree.stdout.is_empty() {
        bail!(
            "{} has uncommitted changes, or they cannot be read; nothing was tagged or published",
            root.display()
        );
    }
    let head = git(root, &["rev-parse", "--verify", "HEAD"])?;
    if !head.status.success() {
        bail!("the HEAD of {} cannot be read; nothing was tagged or published", root.display());
    }
    let sha = String::from_utf8_lossy(&head.stdout).trim().to_string();
    let judged = Command::new("bash")
        .args([JUDGE, "--full", &sha])
        .current_dir(root)
        .output()
        .map_err(|e| anyhow!("{JUDGE} did not run: {e}; nothing was tagged or published"))?;
    if !judged.status.success() {
        let said = String::from_utf8_lossy(&judged.stdout);
        bail!("no green full CI run on {sha}; nothing was tagged or published. {}", said.trim());
    }
    Ok(())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::fs;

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
