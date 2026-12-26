//! The tree at the merge base, read out of git.

use std::path::Path;
use std::process::Command;

use super::registry::{Registry, REGISTRY_FILE};

/// Why there is no base to compare with.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Refusal {
    /// The ref is not there: nothing can be judged.
    NoBase(String),
    /// Git or a file of the base could not be read.
    Broken(String),
}

/// One changed file, relative to the repo root. `old` is `None` for a new file, `new` for a deleted one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Change {
    pub old: Option<String>,
    pub new: Option<String>,
}

#[derive(Debug, Clone, Default)]
pub struct Base {
    /// The merge base of HEAD and the ref, or the ref itself where they share no commit.
    pub sha: String,
    /// `None`: the base had no gate yet.
    pub registry: Option<Registry>,
    /// Merge base to work tree, new files included.
    pub changes: Vec<Change>,
}

fn git(root: &Path, args: &[&str]) -> Result<String, String> {
    let o = Command::new("git")
        .args(args)
        .current_dir(root)
        .output()
        .map_err(|e| format!("git: {e}"))?;
    if o.status.success() {
        Ok(String::from_utf8_lossy(&o.stdout).into_owned())
    } else {
        let err = String::from_utf8_lossy(&o.stderr);
        Err(format!("git {}: {}", args.join(" "), err.trim()))
    }
}

/// The base for `reference`; `contracts` is the contracts directory relative to `root`.
pub fn read(root: &Path, contracts: &str, reference: &str) -> Result<Base, Refusal> {
    let commit = format!("{reference}^{{commit}}");
    let tip = git(root, &["rev-parse", "--verify", "--quiet", &commit]).map_err(|_| {
        Refusal::NoBase(format!(
            "no commit `{reference}` here: fetch it, or name another with --base"
        ))
    })?;
    // CI checks out one commit deep, so HEAD and the ref share none. The ref is pinned there to the commit this
    // tree was built on. Where it is not, its own changes count as well: more is judged, never less.
    let sha = git(root, &["merge-base", "HEAD", reference]).unwrap_or(tip);
    let sha = sha.trim().to_string();
    let broken = Refusal::Broken;
    let registry_path = format!("{contracts}/{REGISTRY_FILE}");
    let listed = git(
        root,
        &["ls-tree", "--name-only", &sha, "--", &registry_path],
    );
    let registry = if listed.map_err(broken)?.trim().is_empty() {
        None
    } else {
        let text = file_at(root, &sha, &registry_path).map_err(broken)?;
        Some(Registry::parse(&text).map_err(|e| broken(format!("at {sha}: {e}")))?)
    };
    let diff = git(
        root,
        &[
            "diff",
            "--no-ext-diff",
            "--relative",
            "--name-status",
            "-z",
            "-M",
            "-l0",
            &sha,
        ],
    );
    let mut changes = parse_diff(&diff.map_err(broken)?);
    let new = git(root, &["ls-files", "-z", "--others", "--exclude-standard"]);
    let new = new.map_err(broken)?;
    changes.extend(new.split('\0').filter(|p| !p.is_empty()).map(|p| Change {
        old: None,
        new: Some(p.to_string()),
    }));
    Ok(Base {
        sha,
        registry,
        changes,
    })
}

/// `path` (relative to `root`) as it was in `sha`.
pub fn file_at(root: &Path, sha: &str, path: &str) -> Result<String, String> {
    git(root, &["show", &format!("{sha}:./{path}")])
}

/// `git diff --name-status -z`: `M\0path\0`, `R087\0old\0new\0`.
fn parse_diff(text: &str) -> Vec<Change> {
    let mut parts = text.split('\0').filter(|p| !p.is_empty());
    let mut out = Vec::new();
    while let Some(status) = parts.next() {
        let Some(path) = parts.next().map(str::to_string) else {
            break;
        };
        out.push(match status.as_bytes().first() {
            Some(b'R') => Change {
                old: Some(path),
                new: parts.next().map(str::to_string),
            },
            Some(b'C') => Change {
                old: None,
                new: parts.next().map(str::to_string),
            },
            Some(b'A') => Change {
                old: None,
                new: Some(path),
            },
            Some(b'D') => Change {
                old: Some(path),
                new: None,
            },
            _ => Change {
                old: Some(path.clone()),
                new: Some(path),
            },
        });
    }
    out
}
