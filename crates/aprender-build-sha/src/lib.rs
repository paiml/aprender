//! Stamp `APR_GIT_SHA` into a binary at build time (#4219).
//!
//! Call [`emit`] from a package's `build.rs`; the binary then reads the value
//! with `env!("APR_GIT_SHA")` and prints `<name> <version> (<sha>)` from
//! `--version`, the shape `apr` has printed since #597.
//!
//! Contract: apr-version-traceability-v1 F-VERSION-001..004 (paiml/aprender#597,
//! #1862). `APR_GIT_SHA` is resolved with a multi-source fallback hierarchy:
//!   1. `APR_GIT_SHA_OVERRIDE` env var (CI/release hook)
//!   2. `.cargo_vcs_info.json` `git.sha1` — written by `cargo package` into every published
//!      tarball, so a crates.io install knows its commit (#4110). Ahead of `git rev-parse`
//!      because an unpacked crate may sit inside SOME OTHER repository whose HEAD is not ours
//!   3. `git rev-parse --short=9 HEAD` (dev builds from worktree or primary checkout; retried with
//!      the enclosing checkout marked safe.directory when git refuses a checkout owned by another
//!      user — binary-release.yml builds as root in a container over the runner's checkout)
//!      then, with no git binary that answers, HEAD read straight from `.git` (#4254: the
//!      release asset said "v0.69.1+no-git" inside the sibling build container)
//!   4. committed `.git-sha` file
//!   5. `v{CARGO_PKG_VERSION}+no-git` (informative fallback — never bare "unknown")
//!
//! This logic was moved out of `crates/apr-cli/build.rs`; the pure resolution
//! order is factored into [`resolve`] so it can be tested without running git,
//! and `emit_tests` compiles this file as a build script and runs it for real.
//!
//! Every rung stamps [`SHORT_SHA_LEN`] hex digits (#5256). A bare `--short` lets git pick the
//! length from the object count: it printed 10 at 0.71.2 while the release comparators
//! (`scripts/release/models_t1.sh`, the release workflows) ask for `--short=9`, so a correct
//! binary read as NOT-THE-RELEASE. Git may still lengthen `--short=9` to keep it unique; a
//! comparator that asks the same repository for `--short=9` lengthens with it.

/// The one length every rung stamps, and the one every comparator asks git for.
pub const SHORT_SHA_LEN: usize = 9;
/// `git rev-parse` flag for [`SHORT_SHA_LEN`]; `emit_tests` pins the two together.
const SHORT_ARG: &str = "--short=9";

/// The env var key `#[contract(contract, equation = equation)]` reads.
///
/// A producer (a consuming crate's `build.rs`) must emit its
/// `cargo:rustc-env` vars under exactly this key, plus `_PRE_COUNT`,
/// `_PRE_<i>`, `_POST_COUNT` and `_POST_<i>`. Call this instead of
/// re-deriving the format: a hand-rolled copy that drifts makes every
/// condition land under a name the macro never reads (#2699 §4). It is
/// tested equal to the macro's own `contract_env_key!`.
///
/// It lives in this dependency-free crate because every producer is a `build.rs`: when it lived
/// in `aprender-contracts`, each build compiled that whole crate a second time for the host, to
/// call these three lines. `aprender-contracts` re-exports it as
/// `provable_contracts::build_helper::env_key` and carries the equality test against the macro.
/// It stays in this file, not a module of its own: `emit_tests` compiles `lib.rs` alone.
#[must_use]
pub fn env_key(contract: &str, equation: &str) -> String {
    let contract_part = contract.to_uppercase().replace(['-', '.'], "_");
    let equation_part = equation.to_uppercase().replace(['-', '.'], "_");
    format!("CONTRACT_{contract_part}_{equation_part}")
}

/// Resolve `APR_GIT_SHA`, print it as `cargo:rustc-env`, and register the
/// rerun-if-changed triggers. Call once from `build.rs`.
pub fn emit() {
    let sha = resolve_git_sha();
    println!("cargo:rustc-env=APR_GIT_SHA={sha}");

    // In dev (`PROFILE=debug`) builds, skip `.git` rerun triggers for non-`apr-cli`
    // crates (all library crates and secondary binaries) so commits do not invalidate
    // their build scripts. `apr-cli` keeps `.git` triggers in debug because
    // `scripts/apr_bin.sh` checks `target/debug/apr --version` against live `HEAD`.
    // For skipped crates in debug, `APR_GIT_SHA` refreshes only on `build.rs` edits,
    // `APR_GIT_SHA_OVERRIDE` changes, or `cargo clean`. Release builds (`PROFILE=release`)
    // keep full `.git` rerun triggers for all crates.
    let is_debug = std::env::var("PROFILE").as_deref() == Ok("debug");
    let is_apr_cli = std::env::var("CARGO_PKG_NAME").as_deref() == Ok("apr-cli");
    if !is_debug || is_apr_cli {
        register_git_rerun_triggers();
    }

    println!("cargo:rerun-if-env-changed=APR_GIT_SHA_OVERRIDE");
    // #4614: watch each file only when it exists; a missing watched path makes Cargo
    // rerun this script, and rebuild the crate, on every invocation.
    for watched in [".git-sha", ".cargo_vcs_info.json"] {
        if std::path::Path::new(watched).exists() {
            println!("cargo:rerun-if-changed={watched}");
        }
    }
}

/// The pure resolution order. Each argument is the raw result of one source,
/// `None` when that source was unavailable. The first non-empty (after trim)
/// source wins; `v{version}+no-git` is the fallback.
#[must_use]
pub fn resolve(
    override_env: Option<&str>,
    vcs_info: Option<&str>,
    git_head: Option<&str>,
    sha_file: Option<&str>,
    version: Option<&str>,
) -> String {
    // 1. Explicit override from CI/release
    if let Some(s) = nonblank(override_env) {
        return s.to_string();
    }
    // 2. The commit `cargo package` recorded (crates.io / packaged builds)
    if let Some(s) = nonblank(vcs_info) {
        return s.to_string();
    }
    // 3. Live git hash from worktree (works for both primary checkouts and worktrees)
    if let Some(s) = nonblank(git_head) {
        return s.to_string();
    }
    // 4. Committed .git-sha fallback (updated by release script at publish time)
    if let Some(s) = nonblank(sha_file) {
        return s.to_string();
    }
    // 5. Informative fallback — never bare "unknown"
    format!("v{}+no-git", version.unwrap_or("0.0.0"))
}

fn nonblank(s: Option<&str>) -> Option<&str> {
    s.map(str::trim).filter(|s| !s.is_empty())
}

/// Watch what a commit or checkout moves, and nothing else. `refs/heads` is shared by every
/// worktree of the repository, so watching it stamps this build on another branch's commit.
/// Registered, only when present: this worktree's HEAD, the loose ref HEAD names, the shared
/// `packed-refs` and this worktree's HEAD reflog. A detached HEAD names no branch, so
/// `refs/heads` is never watched for it. When HEAD names a branch whose loose ref is absent
/// and there is no reflog (a packed-only branch), `refs/heads` stays watched: a commit creates
/// a loose ref there.
fn register_git_rerun_triggers() {
    let (Some(git_dir), Some(common_dir)) = (
        run_git(&["rev-parse", "--git-dir"]),
        run_git(&["rev-parse", "--git-common-dir"]),
    ) else {
        return;
    };
    let (git_dir, common_dir) = (
        std::path::Path::new(&git_dir),
        std::path::Path::new(&common_dir),
    );
    let head = std::fs::read_to_string(git_dir.join("HEAD")).unwrap_or_default();
    let loose = head
        .trim()
        .strip_prefix("ref:")
        .map(|name| common_dir.join(name.trim()));
    let reflog = git_dir.join("logs/HEAD");
    let mut watched = vec![
        git_dir.join("HEAD"),
        common_dir.join("packed-refs"),
        reflog.clone(),
    ];
    watched.extend(loose.clone());
    if loose.as_ref().is_some_and(|p| !p.exists()) && !reflog.exists() {
        watched.push(common_dir.join("refs/heads"));
    }
    for path in watched.iter().filter(|p| p.exists()) {
        println!("cargo:rerun-if-changed={}", path.display());
    }
}

fn run_git(args: &[&str]) -> Option<String> {
    let out = std::process::Command::new("git").args(args).output().ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if s.is_empty() {
        None
    } else {
        Some(s)
    }
}

fn resolve_git_sha() -> String {
    // Sources are consulted lazily and in order, as the original apr-cli
    // build.rs did: git is not run when an earlier source answers, and
    // `.git-sha` is not read when git answers.
    let override_env = std::env::var("APR_GIT_SHA_OVERRIDE").ok();
    if let Some(s) = nonblank(override_env.as_deref()) {
        return s.to_string();
    }
    if let Some(sha) = vcs_info_sha() {
        return sha;
    }
    // `trusted_git_retry`: the release binaries are built as root in a container over the
    // runner-owned checkout, where git refuses the repo as "dubious ownership" (#4110)
    let head = ["rev-parse", SHORT_ARG, "HEAD"];
    // #4254: and when no git binary answers at all (the sibling build container over a
    // bind-mounted checkout), read HEAD straight from the checkout's own `.git`.
    let git_head = run_git(&head)
        .or_else(|| trusted_git_retry(&head))
        .or_else(read_head_sha_from_dot_git);
    let sha_file = match git_head {
        Some(_) => None,
        None => std::fs::read_to_string(".git-sha").ok(),
    };
    let version = std::env::var("CARGO_PKG_VERSION").ok();
    resolve(
        None,
        None,
        git_head.as_deref(),
        sha_file.as_deref(),
        version.as_deref(),
    )
}

/// #4254: the commit HEAD names, read from `.git` without the git binary.
///
/// Walks up from `CARGO_MANIFEST_DIR` to the first `.git`, which is either the git
/// directory or, in a worktree, a file `gitdir: <path>` (whose `commondir` holds the
/// shared refs). HEAD is a bare SHA when detached (a tag checkout) or `ref: <name>`,
/// resolved as a loose ref, then through `packed-refs`. Short form, 9 hex digits.
fn read_head_sha_from_dot_git() -> Option<String> {
    use std::path::{Path, PathBuf};
    let start = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").ok()?);
    let dot_git = start
        .ancestors()
        .map(|d| d.join(".git"))
        .find(|p| p.exists())?;
    let git_dir: PathBuf = if dot_git.is_file() {
        let text = std::fs::read_to_string(&dot_git).ok()?;
        let rel = text.trim().strip_prefix("gitdir:")?.trim();
        let p = Path::new(rel);
        if p.is_absolute() {
            p.to_path_buf()
        } else {
            dot_git.parent()?.join(p)
        }
    } else {
        dot_git
    };
    let common_dir = match std::fs::read_to_string(git_dir.join("commondir")) {
        Ok(c) => {
            let p = Path::new(c.trim());
            if p.is_absolute() {
                p.to_path_buf()
            } else {
                git_dir.join(p)
            }
        }
        Err(_) => git_dir.clone(),
    };
    let head = std::fs::read_to_string(git_dir.join("HEAD")).ok()?;
    let head = head.trim();
    let full = match head.strip_prefix("ref:") {
        None => head.to_string(),
        Some(name) => {
            let name = name.trim();
            [&git_dir, &common_dir]
                .iter()
                .find_map(|d| std::fs::read_to_string(d.join(name)).ok())
                .map(|s| s.trim().to_string())
                .or_else(|| {
                    let packed = std::fs::read_to_string(common_dir.join("packed-refs")).ok()?;
                    packed.lines().find_map(|l| {
                        let (sha, r) = l.split_once(' ')?;
                        (r.trim() == name).then(|| sha.to_string())
                    })
                })?
        }
    };
    let is_sha = full.len() >= 40 && full.bytes().all(|b| b.is_ascii_hexdigit());
    is_sha.then(|| full[..SHORT_SHA_LEN].to_string())
}

/// `git.sha1` from `.cargo_vcs_info.json`, shortened to [`SHORT_SHA_LEN`] hex digits (what
/// `git rev-parse --short=9` prints), with `-dirty` when cargo packaged a dirty tree.
/// Parsed by hand: this crate has no dependencies, and the file is cargo's own fixed shape.
fn vcs_info_sha() -> Option<String> {
    let dir = std::env::var("CARGO_MANIFEST_DIR").unwrap_or_else(|_| ".".to_string());
    let text = std::fs::read_to_string(format!("{dir}/.cargo_vcs_info.json")).ok()?;
    let after = &text[text.find("\"sha1\"")? + "\"sha1\"".len()..];
    let open = after.find('"')?;
    let value = &after[open + 1..];
    let sha = &value[..value.find('"')?];
    if sha.len() != 40 || !sha.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let dirty = text.contains("\"dirty\": true") || text.contains("\"dirty\":true");
    Some(format!(
        "{}{}",
        &sha[..SHORT_SHA_LEN],
        if dirty { "-dirty" } else { "" }
    ))
}

/// `git <args>` again, with the checkout that encloses this package marked `safe.directory`.
///
/// git refuses a repository owned by another user ("detected dubious ownership"), and the release
/// lane builds as root in a container over the runner-owned checkout, so every published binary
/// printed `+no-git` (#4110). The exception goes in a private GLOBAL config under OUT_DIR:
/// git ignores `safe.directory` given by `-c` or GIT_CONFIG_* before 2.39 (measured, 2.34.1).
/// Only the checkout found by walking up from CARGO_MANIFEST_DIR is trusted, never `*`, and
/// `rev-parse` runs no hooks. This build is already compiling that checkout's code.
fn trusted_git_retry(args: &[&str]) -> Option<String> {
    let manifest = std::env::var("CARGO_MANIFEST_DIR").ok()?;
    let top = std::path::Path::new(&manifest)
        .ancestors()
        .find(|d| d.join(".git").exists())?;
    let config =
        std::path::Path::new(&std::env::var("OUT_DIR").ok()?).join("apr-safe-directory.gitconfig");
    std::fs::write(
        &config,
        format!("[safe]\n\tdirectory = {}\n", top.display()),
    )
    .ok()?;
    let out = std::process::Command::new("git")
        .args(args)
        .env("GIT_CONFIG_GLOBAL", &config)
        .output()
        .ok()?;
    let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
    (out.status.success() && !s.is_empty()).then_some(s)
}

#[cfg(test)]
mod emit_tests;

#[cfg(test)]
mod tests {
    use super::resolve;

    #[test]
    fn override_wins_over_everything() {
        assert_eq!(
            resolve(
                Some(" abc123456 \n"),
                None,
                Some("def456789"),
                Some("0123456789"),
                Some("1.2.3")
            ),
            "abc123456"
        );
    }

    #[test]
    fn blank_override_falls_through_to_git() {
        assert_eq!(
            resolve(
                Some("  "),
                None,
                Some("def456789"),
                Some("0123456789"),
                Some("1.2.3")
            ),
            "def456789"
        );
        assert_eq!(
            resolve(None, None, Some("def456789"), None, None),
            "def456789"
        );
    }

    #[test]
    fn packaged_commit_wins_over_git() {
        assert_eq!(
            resolve(None, Some("d8a6df53a"), Some("def456789"), None, None),
            "d8a6df53a"
        );
        assert_eq!(
            resolve(Some("rel123"), Some("d8a6df53a"), None, None, None),
            "rel123"
        );
    }

    #[test]
    fn sha_file_used_only_without_git() {
        assert_eq!(
            resolve(None, None, None, Some("0123456789\n"), Some("1.2.3")),
            "0123456789"
        );
    }

    #[test]
    fn no_git_fallback_names_the_version_never_unknown() {
        assert_eq!(
            resolve(None, None, None, None, Some("0.69.0")),
            "v0.69.0+no-git"
        );
        assert_eq!(
            resolve(Some(""), None, None, Some(" \n"), Some("0.69.0")),
            "v0.69.0+no-git"
        );
        assert_eq!(resolve(None, None, None, None, None), "v0.0.0+no-git");
    }
}
