//! #4110 — a crates.io install of apr names its commit, never `+no-git`. Since #4219 every
//! workspace [[bin]] stamps its SHA through this crate, so the table runs against it.
//!
//! The 0.69.1 post-publish install printed `apr 0.69.1 (v0.69.1+no-git)` (0.68.1 did too) although
//! the published tarball carried the commit: `cargo package` writes `.cargo_vcs_info.json` into
//! every crate. These tests compile the SHIPPED `lib.rs` plus a `fn main() { emit() }` with rustc and run it the way cargo runs a
//! build script (CARGO_MANIFEST_DIR, CARGO_PKG_VERSION, cwd = the package dir) in a temp package
//! dir with no `.git` of ours above it. The vcs file is byte-exact from the real apr-cli-0.69.1 crate.
//! The release binaries printed `+no-git` too: binary-release.yml builds as root in a container over
//! the runner-owned checkout, and git refuses it ("dubious ownership"); row `foreign-owner`.
//! `planted_regressions_turn_red` re-runs the table on three planted copies of `lib.rs` — the vcs
//! rung removed (the pre-#4110 script), the vcs rung behind `git rev-parse`, and the safe.directory
//! retry removed — and requires each to fail, so the table cannot pass vacuously.

use std::path::{Path, PathBuf};
use std::process::Command;

const LIB_RS: &str = include_str!("lib.rs");

/// What a package's `build.rs` compiles to: this crate's code, entered through [`super::emit`].
fn shipped() -> String {
    format!("{LIB_RS}\nfn main() {{\n    emit();\n}}\n")
}
const VCS_CALL: &str = "    if let Some(sha) = vcs_info_sha() {";

/// Byte-exact `.cargo_vcs_info.json` of apr-cli-0.69.1 as downloaded from crates.io.
const VCS_REAL: &str = "{\n  \"git\": {\n    \"sha1\": \"d8a6df53a6c7104ef4eabfd2284908f93f1d6a3f\"\n  },\n  \"path_in_vcs\": \"crates/apr-cli\"\n}";
const VCS_DIRTY: &str = "{\n  \"git\": {\n    \"sha1\": \"d8a6df53a6c7104ef4eabfd2284908f93f1d6a3f\",\n    \"dirty\": true\n  },\n  \"path_in_vcs\": \"crates/apr-cli\"\n}";
const VCS_BAD: &str =
    "{\n  \"git\": {\n    \"sha1\": \"not-a-sha\"\n  },\n  \"path_in_vcs\": \"crates/apr-cli\"\n}";

fn compile(source: &str, dir: &Path, name: &str) -> PathBuf {
    let src = dir.join(format!("{name}.rs"));
    let bin = dir.join(name);
    std::fs::write(&src, source).expect("write build script copy");
    let rustc = std::env::var("RUSTC").unwrap_or_else(|_| "rustc".to_string());
    let out = Command::new(rustc)
        .args([
            "--edition",
            "2021",
            "--crate-name",
            "build_script_build",
            "-o",
        ])
        .arg(&bin)
        .arg(&src)
        .output()
        .expect("rustc must be runnable: this test compiles the shipped build-sha source");
    assert!(
        out.status.success(),
        "rustc rejected {name}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    bin
}

fn git(dir: &Path, args: &[&str]) -> String {
    let out = Command::new("git")
        .args([
            "-c",
            "core.hooksPath=/dev/null",
            "-c",
            "user.email=f@x",
            "-c",
            "user.name=f",
        ])
        .args(args)
        .current_dir(dir)
        .output()
        .expect("git must be runnable");
    assert!(
        out.status.success(),
        "git {args:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).trim().to_string()
}

/// A fresh package dir under `root`; the vcs file written when given; optionally its own repo.
fn package(root: &Path, name: &str, vcs: Option<&str>) -> PathBuf {
    let dir = root.join(name);
    std::fs::create_dir_all(&dir).expect("mkdir package");
    if let Some(v) = vcs {
        std::fs::write(dir.join(".cargo_vcs_info.json"), v).expect("write vcs file");
    }
    dir
}

/// Runs the compiled build script like cargo does; returns the APR_GIT_SHA it emits.
/// `ceiling` stops git's upward search there (None: search freely, as a real install would).
fn run(bin: &Path, pkg: &Path, ceiling: Option<&Path>, env: &[(&str, &str)]) -> String {
    stdout_of(bin, pkg, ceiling, env)
        .lines()
        .find_map(|l| l.strip_prefix("cargo:rustc-env=APR_GIT_SHA="))
        .unwrap_or("<none>")
        .to_string()
}

/// Every `cargo:rerun-if-changed=` path the build script registers, joined onto `pkg`.
fn watched(bin: &Path, pkg: &Path, ceiling: Option<&Path>) -> Vec<PathBuf> {
    stdout_of(bin, pkg, ceiling, &[])
        .lines()
        .filter_map(|l| l.strip_prefix("cargo:rerun-if-changed="))
        .map(|p| pkg.join(p))
        .collect()
}

fn stdout_of(bin: &Path, pkg: &Path, ceiling: Option<&Path>, env: &[(&str, &str)]) -> String {
    let out_dir = pkg.join("target-out");
    std::fs::create_dir_all(&out_dir).expect("mkdir OUT_DIR");
    let mut cmd = Command::new(bin);
    cmd.current_dir(pkg)
        .env("CARGO_MANIFEST_DIR", pkg)
        .env("OUT_DIR", &out_dir)
        .env("CARGO_PKG_VERSION", "9.9.9")
        .env_remove("APR_GIT_SHA_OVERRIDE")
        .env_remove("PROFILE")
        .env_remove("CARGO_PKG_NAME")
        .env(
            "GIT_CEILING_DIRECTORIES",
            ceiling.unwrap_or_else(|| Path::new("/nonexistent")),
        )
        .envs(env.iter().copied());
    scrub_git_env(&mut cmd);
    let out = cmd.output().expect("run build script");
    String::from_utf8_lossy(&out.stdout).into_owned()
}

/// A repository with one commit at `root/name`.
fn repo(root: &Path, name: &str) -> PathBuf {
    let dir = root.join(name);
    std::fs::create_dir_all(&dir).expect("mkdir repo");
    git(&dir, &["init", "-q"]);
    git(&dir, &["commit", "-q", "--allow-empty", "-m", "init"]);
    dir
}

/// A linked worktree of `main` on a new branch `name`, at `root/name`.
fn linked(root: &Path, main: &Path, name: &str) -> PathBuf {
    let wt = root.join(name);
    let arg = wt.display().to_string();
    git(main, &["worktree", "add", "-q", "-b", name, arg.as_str()]);
    wt
}

/// Modification time of a watched path, `None` when it cannot be read.
fn mtime(p: &Path) -> Option<std::time::SystemTime> {
    std::fs::metadata(p).and_then(|m| m.modified()).ok()
}

/// git's own test knob, in a config-free environment so a runner's global or system
/// `safe.directory=*` cannot mask it: makes git see another owner.
const OTHER_OWNER: [(&str, &str); 3] = [
    ("GIT_TEST_ASSUME_DIFFERENT_OWNER", "1"),
    ("GIT_CONFIG_GLOBAL", "/dev/null"),
    ("GIT_CONFIG_SYSTEM", "/dev/null"),
];

/// Precondition of the `foreign-owner` row: plain git, under [`OTHER_OWNER`], must refuse a repo
/// it owns. There is no skip and no third state: a git that does not refuse (no knob, or a config
/// source that still leaks past the scrub) fails the test, naming what to look at.
fn assert_foreign_owner_simulable() {
    let tmp = tempfile::tempdir().expect("tempdir");
    git(tmp.path(), &["init", "-q"]);
    let mut probe = Command::new("git");
    probe
        .args(["rev-parse", "--git-dir"])
        .current_dir(tmp.path())
        .envs(OTHER_OWNER);
    scrub_git_env(&mut probe);
    assert!(
        !probe.output().expect("git").status.success(),
        "cannot simulate a checkout owned by another user: this git ignores GIT_TEST_ASSUME_DIFFERENT_OWNER \
         (no knob, or a config source leaked past the scrub: see `git config --show-origin safe.directory`)"
    );
}

/// Drop every environment source that could hand git a `safe.directory` or a repo of its own.
fn scrub_git_env(cmd: &mut Command) {
    cmd.env_remove("GIT_DIR")
        .env_remove("GIT_WORK_TREE")
        .env_remove("GIT_CONFIG_COUNT")
        .env_remove("GIT_CONFIG_PARAMETERS");
}

/// The case table. Returns the names of the rows that landed wrong (empty = all as expected).
fn table(build_rs: &str, label: &str) -> Vec<String> {
    let tmp = tempfile::tempdir().expect("tempdir");
    let root = tmp.path();
    let bin = compile(build_rs, root, label);
    let mut wrong = Vec::new();
    let mut expect = |row: &str, got: String, want: &str| {
        if got != want {
            wrong.push(format!("{row}: got {got:?}, want {want:?}"));
        }
    };
    let pkgs = root.join("pkgs");
    let p = package(&pkgs, "packaged", Some(VCS_REAL));
    expect("packaged", run(&bin, &p, Some(&pkgs), &[]), "d8a6df53a");
    // an unrelated repository ABOVE the unpacked crate, with a commit, and no ceiling between them
    let foreign = package(&pkgs, "foreign", None);
    git(&foreign, &["init", "-q"]);
    git(
        &foreign,
        &["commit", "-q", "--allow-empty", "-m", "foreign"],
    );
    let p = package(&foreign, "crate", Some(VCS_REAL));
    expect("foreign-repo", run(&bin, &p, None, &[]), "d8a6df53a");
    let p = package(&pkgs, "dirty", Some(VCS_DIRTY));
    expect("dirty", run(&bin, &p, Some(&pkgs), &[]), "d8a6df53a-dirty");
    let p = package(&pkgs, "malformed", Some(VCS_BAD));
    expect(
        "malformed",
        run(&bin, &p, Some(&pkgs), &[]),
        "v9.9.9+no-git",
    );
    let p = package(&pkgs, "no-vcs", None);
    expect("no-vcs", run(&bin, &p, Some(&pkgs), &[]), "v9.9.9+no-git");
    let p = package(&pkgs, "override", Some(VCS_REAL));
    expect(
        "override",
        run(
            &bin,
            &p,
            Some(&pkgs),
            &[("APR_GIT_SHA_OVERRIDE", "release123")],
        ),
        "release123",
    );
    // a dev checkout: no vcs file, its own repo -> `git rev-parse --short=9 HEAD`, the string the
    // release comparators build their want from (`scripts/release/models_t1.sh`, #5256)
    let dev = package(&pkgs, "dev", None);
    git(&dev, &["init", "-q"]);
    git(&dev, &["commit", "-q", "--allow-empty", "-m", "dev"]);
    let head = git(&dev, &["rev-parse", "--short=9", "HEAD"]);
    expect("dev-checkout", run(&bin, &dev, None, &[]), &head);
    // #5256: a repository above git's auto-abbreviation threshold. core.abbrev=12 makes a bare
    // `--short` print 12 digits, as the object count made it print 10 at 0.71.2; the stamp must
    // still equal the comparator's `--short=9` (must-match) ...
    let big = package(&pkgs, "above-threshold", None);
    git(&big, &["init", "-q"]);
    git(&big, &["config", "core.abbrev", "12"]);
    git(&big, &["commit", "-q", "--allow-empty", "-m", "a"]);
    assert_eq!(
        git(&big, &["rev-parse", "--short", "HEAD"]).len(),
        12,
        "core.abbrev=12 did not lengthen a bare --short: the above-threshold rows would be vacuous"
    );
    let want_a = git(&big, &["rev-parse", "--short=9", "HEAD"]);
    let stamp_a = run(&bin, &big, None, &[]);
    expect("above-threshold", stamp_a.clone(), &want_a);
    // ... and a binary stamped at the previous commit must not read as this one (must-not-match)
    git(&big, &["commit", "-q", "--allow-empty", "-m", "b"]);
    let want_b = git(&big, &["rev-parse", "--short=9", "HEAD"]);
    expect(
        "above-threshold-old-commit",
        format!("stamp {stamp_a} == want {want_b}: {}", stamp_a == want_b),
        &format!("stamp {stamp_a} == want {want_b}: false"),
    );
    // the release lane: root in a container over the runner-owned checkout. git's own test knob
    // makes it see another owner; the precondition proves plain git really refuses the repo here
    assert_foreign_owner_simulable();
    expect("foreign-owner", run(&bin, &dev, None, &OTHER_OWNER), &head);
    wrong
}

#[test]
fn packaged_build_rs_names_its_commit() {
    let wrong = table(&shipped(), "shipped");
    assert!(
        wrong.is_empty(),
        "shipped build-sha rows landed wrong: {wrong:#?}"
    );
}

#[test]
fn planted_regressions_turn_red() {
    let shipped = shipped();
    assert_eq!(
        shipped.matches(VCS_CALL).count(),
        1,
        "the vcs rung call site moved; re-anchor the plants"
    );
    let no_rung = shipped.replace(VCS_CALL, "    if let Some(sha) = None::<String> {");
    let git_first = shipped.replace(
        VCS_CALL,
        "    if let Some(sha) = run_git(&[\"rev-parse\", \"--short\", \"HEAD\"]).or_else(vcs_info_sha) {",
    );
    let w1 = table(&no_rung, "plant_no_rung");
    assert!(
        w1.iter().any(|r| r.starts_with("packaged:")),
        "no-vcs-rung plant survived: {w1:#?}"
    );
    // #4254 split the chain across lines and appended the `.git` read after the retry.
    let retry = "\n        .or_else(|| trusted_git_retry(&head))";
    assert_eq!(
        shipped.matches(retry).count(),
        1,
        "the git retry call site moved; re-anchor the plant"
    );
    // #5256: the `.git` read prints the same --short=9 digits the retry does, so with the retry
    // gone it answers the foreign-owner row byte-for-byte. Before #5256 this plant went red only
    // because the two rungs printed different lengths. Remove both, so the row can only be
    // answered by the retry.
    let dot_git = "\n        .or_else(read_head_sha_from_dot_git)";
    assert_eq!(
        shipped.matches(dot_git).count(),
        1,
        "the .git read call site moved; re-anchor the plant"
    );
    let w3 = table(
        &shipped.replace(retry, "").replace(dot_git, ""),
        "plant_no_retry",
    );
    assert!(
        w3.iter().any(|r| r.starts_with("foreign-owner:")),
        "no-retry plant survived: {w3:#?}"
    );
    let w2 = table(&git_first, "plant_git_first");
    assert!(
        w2.iter().any(|r| r.starts_with("foreign-repo:")),
        "git-first plant survived: {w2:#?}"
    );
    assert!(
        !w2.iter().any(|r| r.starts_with("packaged:")),
        "git-first plant should still pass packaged: {w2:#?}"
    );
    // #5256: the git rung back on git's auto length, the 0.71.2 NOT-THE-RELEASE build.
    let fixed = "const SHORT_ARG: &str = \"--short=9\";";
    assert_eq!(
        shipped.matches(fixed).count(),
        1,
        "the SHORT_ARG declaration moved; re-anchor the plant"
    );
    let w4 = table(
        &shipped.replace(fixed, "const SHORT_ARG: &str = \"--short\";"),
        "plant_auto_short",
    );
    assert!(
        w4.iter().any(|r| r.starts_with("above-threshold:")),
        "auto-length plant survived: {w4:#?}"
    );
}

#[test]
fn short_arg_names_short_sha_len() {
    assert_eq!(
        super::SHORT_ARG,
        format!("--short={}", super::SHORT_SHA_LEN)
    );
}

/// Row: a linked worktree on `feature` never watches the shared `refs/heads` directory, so a
/// commit on another branch in the primary checkout does not stamp this worktree's build.
#[test]
fn rerun_linked_worktree_does_not_watch_other_branches() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let root = tmp.path();
    let bin = compile(&shipped(), root, "rerun_linked");
    let main = repo(root, "main");
    git(&main, &["branch", "other"]);
    let wt = linked(root, &main, "feature");
    let lines = watched(&bin, &wt, Some(root));
    let shared_dir = lines.iter().filter(|p| p.ends_with("refs/heads")).count();
    let other = lines
        .iter()
        .filter(|p| p.to_string_lossy().contains("refs/heads/other"))
        .count();
    assert_eq!(
        (shared_dir, other),
        (0, 0),
        "linked worktree watches another branch: {lines:#?}"
    );
    assert!(
        lines.iter().any(|p| p.ends_with("refs/heads/feature")),
        "linked worktree does not watch its own branch ref: {lines:#?}"
    );
}

/// A repository with its HEAD detached at its one commit: no branch names that commit.
fn detached(root: &Path, name: &str) -> PathBuf {
    let dir = repo(root, name);
    git(&dir, &["checkout", "-q", "--detach"]);
    dir
}

/// Row: a detached HEAD is watched through its own HEAD file and reflog, never the directory.
#[test]
fn rerun_detached_head_watches_head_not_refs() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let root = tmp.path();
    let bin = compile(&shipped(), root, "rerun_detached");
    let main = detached(root, "main");
    let lines = watched(&bin, &main, Some(root));
    assert!(
        lines.iter().any(|p| p.ends_with(".git/HEAD")),
        "detached HEAD does not watch HEAD: {lines:#?}"
    );
    assert!(
        !lines.iter().any(|p| p.ends_with("refs/heads")),
        "detached HEAD watches the shared refs directory: {lines:#?}"
    );
}

/// Row: a detached HEAD with no reflog (`core.logAllRefUpdates=false`). A detached HEAD names no
/// branch, so no commit can move any ref under `refs/heads`: the shared directory is not watched.
#[test]
fn rerun_detached_head_without_reflog_skips_refs() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let root = tmp.path();
    let bin = compile(&shipped(), root, "rerun_detached_no_reflog");
    let main = detached(root, "main");
    git(&main, &["config", "core.logAllRefUpdates", "false"]);
    std::fs::remove_dir_all(main.join(".git/logs")).expect("drop the reflog");
    let lines = watched(&bin, &main, Some(root));
    assert!(
        lines.iter().any(|p| p.ends_with(".git/HEAD")),
        "detached HEAD without a reflog does not watch HEAD: {lines:#?}"
    );
    assert!(
        !lines.iter().any(|p| p.ends_with("refs/heads")),
        "detached HEAD without a reflog watches the shared refs directory: {lines:#?}"
    );
}

/// Row: after `pack-refs --prune` with no reflog, the branch lives only in `packed-refs`. A commit
/// writes a loose ref into `refs/heads`, so some registered path must change: the directory
/// fallback. A packed-only branch must never leave the stamp watching nothing.
#[test]
fn rerun_packed_only_branch_watches_something_that_moves_on_commit() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let root = tmp.path();
    let bin = compile(&shipped(), root, "rerun_packed");
    let main = repo(root, "main");
    git(&main, &["pack-refs", "--all", "--prune"]);
    std::fs::remove_dir_all(main.join(".git/logs")).expect("drop the reflog");
    let before = watched(&bin, &main, Some(root));
    let stamps: Vec<_> = before.iter().map(|p| mtime(p)).collect();
    git(&main, &["commit", "-q", "--allow-empty", "-m", "next"]);
    let moved = before.iter().zip(&stamps).any(|(p, old)| mtime(p) != *old);
    assert!(
        moved,
        "no registered path changed on a commit to a packed-only branch: {before:#?}"
    );
}

/// Row: every registered path exists, in each layout the narrowing has to handle.
#[test]
fn rerun_every_watched_path_exists() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let root = tmp.path();
    let bin = compile(&shipped(), root, "rerun_exists");
    let main = repo(root, "main");
    let wt = linked(root, &main, "feature");
    let detached = repo(root, "detached");
    git(&detached, &["checkout", "-q", "--detach"]);
    let packed = repo(root, "packed");
    git(&packed, &["pack-refs", "--all", "--prune"]);
    std::fs::remove_dir_all(packed.join(".git/logs")).expect("drop the reflog");
    for pkg in [&main, &wt, &detached, &packed] {
        let missing: Vec<_> = watched(&bin, pkg, Some(root))
            .into_iter()
            .filter(|p| !p.exists())
            .collect();
        assert!(
            missing.is_empty(),
            "{} registers paths that do not exist: {missing:#?}",
            pkg.display()
        );
    }
}

/// Dev builds (`PROFILE=debug`) of non-`apr-cli` crates stamp `APR_GIT_SHA` and keep
/// `rerun-if-env-changed`, but skip `.git` rerun triggers so commits do not invalidate
/// library build scripts. `apr-cli` keeps `.git/HEAD` triggers in debug (for
/// `scripts/apr_bin.sh`), and `PROFILE=release` keeps them for every crate.
#[test]
fn dev_profile_skips_git_rerun_triggers() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let root = tmp.path();
    let bin = compile(&shipped(), root, "dev_profile_skip_git");
    let main = repo(root, "main");
    let expected_sha = git(&main, &["rev-parse", "--short=9", "HEAD"]);

    let debug_lib = stdout_of(
        &bin,
        &main,
        Some(root),
        &[("PROFILE", "debug"), ("CARGO_PKG_NAME", "aprender-core")],
    );
    assert!(
        debug_lib.contains(&format!("cargo:rustc-env=APR_GIT_SHA={expected_sha}")),
        "debug lib build must still stamp APR_GIT_SHA: {debug_lib}"
    );
    assert!(
        debug_lib.contains("cargo:rerun-if-env-changed=APR_GIT_SHA_OVERRIDE"),
        "debug lib build must keep rerun-if-env-changed: {debug_lib}"
    );
    let debug_lib_watched: Vec<&str> = debug_lib
        .lines()
        .filter_map(|l| l.strip_prefix("cargo:rerun-if-changed="))
        .collect();
    assert!(
        debug_lib_watched.is_empty(),
        "debug lib build must not register .git rerun triggers: {debug_lib_watched:#?}"
    );

    let debug_apr = stdout_of(
        &bin,
        &main,
        Some(root),
        &[("PROFILE", "debug"), ("CARGO_PKG_NAME", "apr-cli")],
    );
    assert!(
        debug_apr
            .lines()
            .filter_map(|l| l.strip_prefix("cargo:rerun-if-changed="))
            .any(|p| p.ends_with(".git/HEAD")),
        "debug apr-cli build must still watch .git/HEAD for apr_bin.sh: {debug_apr}"
    );

    let release_lib = stdout_of(
        &bin,
        &main,
        Some(root),
        &[("PROFILE", "release"), ("CARGO_PKG_NAME", "aprender-core")],
    );
    assert!(
        release_lib.contains(&format!("cargo:rustc-env=APR_GIT_SHA={expected_sha}")),
        "release build must stamp APR_GIT_SHA: {release_lib}"
    );
    assert!(
        release_lib
            .lines()
            .filter_map(|l| l.strip_prefix("cargo:rerun-if-changed="))
            .any(|p| p.ends_with(".git/HEAD")),
        "release build must watch .git/HEAD: {release_lib}"
    );
}
