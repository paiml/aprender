//! Bounded Phase B verifier: pre-execution `syn` AST security scanner, isolated
//! ephemeral test-file injection + hardened Bubblewrap (`bwrap`) dual-worktree
//! execution, anti-spray reward shaping, zero-signal group filtering, and Stage-A
//! ReST-SFT JSONL export.

use std::collections::HashMap;
use std::fs;
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use syn::visit::{self, Visit};

use super::envelope::validate_repo_relative_path;

static EPHEMERAL_SEQ: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct RolloutItem {
    pub diff_id: String,
    pub base_worktree: String,
    pub mutant_worktree: String,
    pub is_clean_control: bool,
    pub pass: String,
    pub reasoning_effort: String,
    pub rollout_idx: u32,
    pub verdict: String,
    pub stage0_valid: bool,
    pub think_tokens: usize,
    #[serde(default)]
    pub prompt: String,
    #[serde(default)]
    pub raw_completion: String,
    pub findings: Vec<CandidateFinding>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct CandidateFinding {
    pub id: String,
    pub file: String,
    pub artifact_kind: String,
    pub artifact_code: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FindingReceipt {
    pub finding_id: String,
    pub compiles_cleanly: bool,
    pub fails_on_mutant: bool,
    pub passes_on_base: bool,
    pub reward_millipoints: i32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScoredRollout {
    pub diff_id: String,
    pub rollout_idx: u32,
    pub reward_milli: i32,
    pub advantage: f64,
    pub think_tokens: usize,
    #[serde(default)]
    pub is_clean_control: bool,
    #[serde(default)]
    pub prompt: String,
    #[serde(default)]
    pub raw_completion: String,
    pub finding_receipts: Vec<FindingReceipt>,
}

#[derive(Debug, Clone, Serialize)]
pub struct RestSftRow {
    pub diff_id: String,
    pub reward_milli: i32,
    pub instruction: String,
    pub response: String,
}

pub(crate) struct EphemeralDirGuard(PathBuf);

impl Drop for EphemeralDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

pub(crate) struct EphemeralFileGuard(PathBuf);

impl Drop for EphemeralFileGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

struct AstSecurityVisitor {
    violation: Option<String>,
}

const FORBIDDEN_PATH_SEGMENTS: [&str; 25] = [
    "fs",
    "process",
    "net",
    "os",
    "arch",
    "env",
    "File",
    "Command",
    "TcpStream",
    "TcpListener",
    "UdpSocket",
    "UnixStream",
    "UnixListener",
    "UnixDatagram",
    "OpenOptions",
    "create_dir",
    "create_dir_all",
    "remove_file",
    "remove_dir",
    "remove_dir_all",
    "hard_link",
    "symlink",
    "set_permissions",
    "write",
    "rename",
];

fn check_use_tree(tree: &syn::UseTree, violation: &mut Option<String>) {
    if violation.is_some() {
        return;
    }
    match tree {
        syn::UseTree::Path(p) => {
            let id = p.ident.to_string();
            if FORBIDDEN_PATH_SEGMENTS.contains(&id.as_str()) {
                *violation = Some(format!("disallowed import namespace: {id}"));
                return;
            }
            check_use_tree(&p.tree, violation);
        }
        syn::UseTree::Name(n) => {
            let id = n.ident.to_string();
            if FORBIDDEN_PATH_SEGMENTS.contains(&id.as_str()) {
                *violation = Some(format!("disallowed imported symbol: {id}"));
            }
        }
        syn::UseTree::Rename(r) => {
            let id = r.ident.to_string();
            if FORBIDDEN_PATH_SEGMENTS.contains(&id.as_str()) {
                *violation = Some(format!("disallowed renamed import: {id}"));
            }
        }
        syn::UseTree::Glob(_) => {
            *violation = Some("disallowed glob import in generated rust_test".to_string());
        }
        syn::UseTree::Group(g) => {
            for item in &g.items {
                check_use_tree(item, violation);
            }
        }
    }
}

impl<'ast> Visit<'ast> for AstSecurityVisitor {
    fn visit_attribute(&mut self, attr: &'ast syn::Attribute) {
        let last = attr
            .path()
            .segments
            .last()
            .map(|s| s.ident.to_string())
            .unwrap_or_default();
        if last == "path" {
            self.violation = Some("disallowed #[path = ...] attribute in rust_test".to_string());
        } else if last == "cfg_attr" {
            let tokens = format!("{}", attr.meta.to_token_stream_string());
            if tokens.contains("path") {
                self.violation =
                    Some("disallowed #[cfg_attr(..., path = ...)] in rust_test".to_string());
            }
        }
        visit::visit_attribute(self, attr);
    }

    fn visit_item_use(&mut self, item: &'ast syn::ItemUse) {
        check_use_tree(&item.tree, &mut self.violation);
        visit::visit_item_use(self, item);
    }

    fn visit_item_extern_crate(&mut self, _item: &'ast syn::ItemExternCrate) {
        self.violation = Some("disallowed extern crate in generated rust_test".to_string());
    }

    fn visit_item_foreign_mod(&mut self, _item: &'ast syn::ItemForeignMod) {
        self.violation = Some("disallowed extern FFI block in generated rust_test".to_string());
    }

    fn visit_expr_unsafe(&mut self, _expr: &'ast syn::ExprUnsafe) {
        self.violation = Some("disallowed unsafe block in generated rust_test".to_string());
    }

    fn visit_item_fn(&mut self, item: &'ast syn::ItemFn) {
        if item.sig.unsafety.is_some() {
            self.violation = Some("disallowed unsafe fn in generated rust_test".to_string());
        }
        visit::visit_item_fn(self, item);
    }

    fn visit_item_trait(&mut self, item: &'ast syn::ItemTrait) {
        if item.unsafety.is_some() {
            self.violation = Some("disallowed unsafe trait in generated rust_test".to_string());
        }
        visit::visit_item_trait(self, item);
    }

    fn visit_item_impl(&mut self, item: &'ast syn::ItemImpl) {
        if item.unsafety.is_some() {
            self.violation = Some("disallowed unsafe impl in generated rust_test".to_string());
        }
        visit::visit_item_impl(self, item);
    }

    fn visit_item_macro(&mut self, item: &'ast syn::ItemMacro) {
        let last = item
            .mac
            .path
            .segments
            .last()
            .map(|s| s.ident.to_string())
            .unwrap_or_default();
        if last == "macro_rules" {
            self.violation = Some("disallowed macro_rules! definition in rust_test".to_string());
        }
        visit::visit_item_macro(self, item);
    }

    fn visit_macro(&mut self, mac: &'ast syn::Macro) {
        let last = mac
            .path
            .segments
            .last()
            .map(|s| s.ident.to_string())
            .unwrap_or_default();
        if matches!(
            last.as_str(),
            "include_str" | "include_bytes" | "include" | "asm" | "global_asm" | "macro_rules"
        ) {
            self.violation = Some(format!("disallowed macro '{last}!' in generated rust_test"));
        }
        visit::visit_macro(self, mac);
    }

    fn visit_path(&mut self, path: &'ast syn::Path) {
        let segments: Vec<String> = path.segments.iter().map(|s| s.ident.to_string()).collect();
        let joined = segments.join("::");
        if segments.iter().any(|seg| {
            matches!(
                seg.as_str(),
                "fs" | "process"
                    | "net"
                    | "os"
                    | "arch"
                    | "env"
                    | "File"
                    | "Command"
                    | "TcpStream"
                    | "TcpListener"
                    | "UdpSocket"
                    | "UnixStream"
                    | "UnixListener"
                    | "UnixDatagram"
                    | "OpenOptions"
            )
        }) {
            self.violation = Some(format!("disallowed host capability in test: {joined}"));
        }
        visit::visit_path(self, path);
    }
}

trait MetaDisplay {
    fn to_token_stream_string(&self) -> String;
}

impl MetaDisplay for syn::Meta {
    fn to_token_stream_string(&self) -> String {
        match self {
            syn::Meta::List(l) => l.tokens.to_string(),
            syn::Meta::Path(p) => p
                .segments
                .iter()
                .map(|s| s.ident.to_string())
                .collect::<Vec<_>>()
                .join("::"),
            syn::Meta::NameValue(nv) => nv
                .path
                .segments
                .iter()
                .map(|s| s.ident.to_string())
                .collect::<Vec<_>>()
                .join("::"),
        }
    }
}

/// Pre-execution `syn` AST security scanner for generated `rust_test` artifacts.
pub fn scan_rust_test_ast(code: &str) -> Result<(), String> {
    let parsed = syn::parse_file(code).map_err(|e| format!("AST parse error: {e}"))?;
    let mut visitor = AstSecurityVisitor { violation: None };
    visitor.visit_file(&parsed);
    match visitor.violation {
        Some(err) => Err(err),
        None => Ok(()),
    }
}

/// Walk upward from `worktree_root/rel_file` to find the nearest member crate `Cargo.toml`.
/// Refuses any `rel_file` that fails repo-relative path validation.
pub fn resolve_owning_crate_dir(worktree_root: &Path, rel_file: &str) -> Result<PathBuf, String> {
    validate_repo_relative_path(rel_file)?;
    let mut cursor = worktree_root.join(rel_file);
    while let Some(parent) = cursor.parent() {
        if parent.join("Cargo.toml").is_file() && parent != worktree_root {
            return Ok(parent.to_path_buf());
        }
        if parent == worktree_root {
            break;
        }
        cursor = parent.to_path_buf();
    }
    Ok(worktree_root.to_path_buf())
}

/// Anti-spray multi-finding deterministic integer millipoint reward aggregation (PO-009):
/// `R_milli = max(-1000, sum(r_j).div_euclid(k) - 150 * count(r_j < 1000))`.
pub fn aggregate_finding_rewards_milli(per_finding_milli: &[i32]) -> i32 {
    if per_finding_milli.is_empty() || per_finding_milli.len() > 3 {
        return -1000;
    }
    let k = per_finding_milli.len() as i32;
    let sum: i32 = per_finding_milli.iter().copied().sum();
    let non_splitting = per_finding_milli.iter().filter(|&&r| r < 1000).count() as i32;
    (sum.div_euclid(k) - 150 * non_splitting).max(-1000)
}

/// Normalize GRPO advantages per `diff_id` group and drop zero-signal groups
/// where `min(reward_milli) == max(reward_milli)`.
pub fn normalize_and_filter_groups(scored: Vec<ScoredRollout>) -> (Vec<ScoredRollout>, usize) {
    let mut by_diff: HashMap<String, Vec<ScoredRollout>> = HashMap::new();
    for item in scored {
        by_diff.entry(item.diff_id.clone()).or_default().push(item);
    }

    let mut kept = Vec::new();
    let mut dropped_groups = 0usize;

    let mut keys: Vec<String> = by_diff.keys().cloned().collect();
    keys.sort();

    for key in keys {
        let Some(mut group) = by_diff.remove(&key) else {
            continue;
        };
        if group.is_empty() {
            continue;
        }
        let min_r = group.iter().map(|x| x.reward_milli).min().unwrap_or(0);
        let max_r = group.iter().map(|x| x.reward_milli).max().unwrap_or(0);
        if min_r == max_r {
            dropped_groups += 1;
            continue;
        }

        let n = group.len() as f64;
        let mean = group.iter().map(|x| f64::from(x.reward_milli)).sum::<f64>() / n;
        let var = group
            .iter()
            .map(|x| (f64::from(x.reward_milli) - mean).powi(2))
            .sum::<f64>()
            / n;
        let std = var.sqrt();

        for item in &mut group {
            item.advantage = (f64::from(item.reward_milli) - mean) / (std + 1.0e-8);
        }
        group.sort_by_key(|item| item.rollout_idx);
        kept.extend(group);
    }
    (kept, dropped_groups)
}

/// Export verified rollouts into Stage-A ReST-SFT JSONL rows:
/// keeps mutant splitters (`reward_milli >= min_reward_milli`) AND verified clean-control `PASS`
/// rollouts (`is_clean_control && reward_milli >= 500`) so SFT preserves clean-PASS calibration.
pub fn export_rest_sft_rows(scored: &[ScoredRollout], min_reward_milli: i32) -> Vec<RestSftRow> {
    scored
        .iter()
        .filter(|r| {
            !r.raw_completion.is_empty()
                && (r.reward_milli >= min_reward_milli
                    || (r.is_clean_control && r.reward_milli >= 500))
        })
        .map(|r| RestSftRow {
            diff_id: r.diff_id.clone(),
            reward_milli: r.reward_milli,
            instruction: r.prompt.clone(),
            response: r.raw_completion.clone(),
        })
        .collect()
}

/// Classify `cargo test` execution output into `(compiled_cleanly, test_passed)`.
/// `libtest` writes `test result: FAILED.` to `stdout` while `cargo test` exits `101`.
pub fn classify_cargo_test_outcome(
    exit_code: Option<i32>,
    stdout: &str,
    stderr: &str,
) -> (bool, bool) {
    let Some(code) = exit_code else {
        return (false, false);
    };
    if code == 0 {
        return (true, true);
    }
    if stderr.contains("could not compile") || stderr.contains("error[E") {
        return (false, false);
    }
    let ran_tests = stdout.contains("test result: FAILED")
        || stdout.contains("running ")
        || stderr.contains("test result: FAILED");
    if ran_tests {
        return (true, false);
    }
    (false, false)
}

fn sanitize_test_stem(finding_id: &str, rollout_idx: u32) -> String {
    let clean: String = finding_id
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    let seq = EPHEMERAL_SEQ.fetch_add(1, Ordering::Relaxed);
    format!("critic_repro_{clean}_r{rollout_idx}_{seq}")
}

/// Write `artifact_code` into `<crate_dir>/tests/<test_stem>.rs` protected by an
/// RAII `EphemeralFileGuard` so partial failures never leak files.
pub(crate) fn inject_ephemeral_test(
    worktree_root: &Path,
    rel_file: &str,
    test_stem: &str,
    code: &str,
) -> Result<(EphemeralFileGuard, PathBuf), String> {
    let crate_dir = resolve_owning_crate_dir(worktree_root, rel_file)?;
    let tests_dir = crate_dir.join("tests");
    fs::create_dir_all(&tests_dir)
        .map_err(|e| format!("failed creating {}: {e}", tests_dir.display()))?;
    let test_path = tests_dir.join(format!("{test_stem}.rs"));
    fs::write(&test_path, code)
        .map_err(|e| format!("failed writing ephemeral test {}: {e}", test_path.display()))?;
    let rel_manifest = crate_dir
        .strip_prefix(worktree_root)
        .unwrap_or_else(|_| Path::new(""))
        .join("Cargo.toml");
    Ok((EphemeralFileGuard(test_path), rel_manifest))
}

pub(crate) fn build_bwrap_command(
    worktree: &Path,
    vendor_dir: &Path,
    target_dir: &Path,
    target_ro: bool,
    inner_args: &[String],
) -> Command {
    let mut cmd = Command::new("/usr/bin/bwrap");
    cmd.args([
        "--unshare-all",
        "--new-session",
        "--cap-drop",
        "ALL",
        "--clearenv",
        "--die-with-parent",
        "--ro-bind",
        "/usr",
        "/usr",
        "--ro-bind",
        "/lib",
        "/lib",
        "--ro-bind-try",
        "/lib64",
        "/lib64",
        "--ro-bind",
        "/bin",
        "/bin",
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--tmpfs",
        "/tmp",
        "--dir",
        "/tmp/home",
        "--setenv",
        "PATH",
        "/usr/local/cargo/bin:/usr/local/bin:/usr/bin:/bin",
        "--setenv",
        "HOME",
        "/tmp/home",
        "--setenv",
        "CARGO_HOME",
        "/cargo-vendor",
        "--setenv",
        "CARGO_NET_OFFLINE",
        "true",
        "--setenv",
        "CARGO_TARGET_DIR",
        "/tmp/target",
    ]);
    let target_bind = if target_ro { "--ro-bind" } else { "--bind" };
    cmd.arg(target_bind).arg(target_dir).arg("/tmp/target");
    if vendor_dir.exists() {
        cmd.arg("--ro-bind").arg(vendor_dir).arg("/cargo-vendor");
    }
    cmd.arg("--ro-bind").arg(worktree).arg("/work");
    cmd.args(["--chdir", "/work", "--"]);
    cmd.args(inner_args);
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
    cmd
}

/// Extract a compiled test binary path from one `cargo test --no-run --message-format=json` line.
fn parse_compiled_test_artifact_line(line: &str, test_stem: &str) -> Option<String> {
    let val = serde_json::from_str::<serde_json::Value>(line).ok()?;
    if val.get("reason").and_then(|v| v.as_str()) != Some("compiler-artifact") {
        return None;
    }
    let target_name = val
        .get("target")
        .and_then(|t| t.get("name"))
        .and_then(|n| n.as_str());
    let exe = val.get("executable").and_then(|e| e.as_str());
    if target_name == Some(test_stem) {
        exe.map(str::to_string)
    } else {
        None
    }
}

/// Parse `cargo test --no-run --message-format=json` stdout to find the compiled test binary path.
pub(crate) fn extract_compiled_test_executable(stdout: &str, test_stem: &str) -> Option<String> {
    stdout
        .lines()
        .find_map(|line| parse_compiled_test_artifact_line(line, test_stem))
}

fn spawn_artifact_line_scanner<R: Read + Send + 'static>(
    pipe: Option<R>,
    test_stem: String,
) -> Option<thread::JoinHandle<Option<String>>> {
    pipe.map(|p| {
        thread::spawn(move || {
            let reader = BufReader::new(p);
            let mut found = None;
            for line in reader.lines().map_while(Result::ok) {
                if found.is_none() {
                    found = parse_compiled_test_artifact_line(&line, &test_stem);
                }
            }
            found
        })
    })
}

const MAX_PIPE_CAPTURE_BYTES: usize = 1024 * 1024;

fn spawn_pipe_reader<R: Read + Send + 'static>(
    pipe: Option<R>,
) -> Option<thread::JoinHandle<String>> {
    pipe.map(|mut p| {
        thread::spawn(move || {
            let mut captured = Vec::new();
            let mut chunk = [0u8; 8192];
            while let Ok(n) = p.read(&mut chunk) {
                if n == 0 {
                    break;
                }
                if captured.len() < MAX_PIPE_CAPTURE_BYTES {
                    let take = (MAX_PIPE_CAPTURE_BYTES - captured.len()).min(n);
                    captured.extend_from_slice(&chunk[..take]);
                }
            }
            String::from_utf8_lossy(&captured).into_owned()
        })
    })
}

fn wait_with_timeout(
    child: &mut std::process::Child,
    timeout_secs: u64,
) -> Result<Option<std::process::ExitStatus>, String> {
    let deadline = Instant::now() + Duration::from_secs(timeout_secs);
    loop {
        match child.try_wait() {
            Ok(Some(st)) => return Ok(Some(st)),
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Ok(None);
                }
                thread::sleep(Duration::from_millis(25));
            }
            Err(e) => return Err(format!("bwrap try_wait error: {e}")),
        }
    }
}

fn run_bwrap_raw(
    worktree: &Path,
    vendor_dir: &Path,
    target_dir: &Path,
    target_ro: bool,
    inner_args: &[String],
    timeout_secs: u64,
) -> Result<(Option<i32>, String, String), String> {
    let mut cmd = build_bwrap_command(worktree, vendor_dir, target_dir, target_ro, inner_args);
    let mut child = cmd
        .spawn()
        .map_err(|e| format!("bwrap spawn failed: {e}"))?;

    let stdout_handle = spawn_pipe_reader(child.stdout.take());
    let stderr_handle = spawn_pipe_reader(child.stderr.take());
    let status = wait_with_timeout(&mut child, timeout_secs)?;

    let stdout = stdout_handle
        .and_then(|h| h.join().ok())
        .unwrap_or_default();
    let stderr = stderr_handle
        .and_then(|h| h.join().ok())
        .unwrap_or_default();

    Ok((status.and_then(|st| st.code()), stdout, stderr))
}

fn run_bwrap_compile_step(
    worktree: &Path,
    vendor_dir: &Path,
    target_dir: &Path,
    compile_args: &[String],
    test_stem: &str,
    timeout_secs: u64,
) -> Result<Option<String>, String> {
    let mut cmd = build_bwrap_command(worktree, vendor_dir, target_dir, false, compile_args);
    let mut child = cmd
        .spawn()
        .map_err(|e| format!("bwrap compile spawn failed: {e}"))?;

    let exe_handle = spawn_artifact_line_scanner(child.stdout.take(), test_stem.to_string());
    let stderr_handle = spawn_pipe_reader(child.stderr.take());
    let status = wait_with_timeout(&mut child, timeout_secs)?;
    let _ = stderr_handle.and_then(|h| h.join().ok());
    let exe_path = exe_handle.and_then(|h| h.join().ok()).flatten();

    if status.and_then(|st| st.code()) != Some(0) {
        return Ok(None);
    }
    Ok(exe_path)
}

fn run_two_stage_rust_test(
    worktree: &Path,
    vendor_dir: &Path,
    rel_manifest: &Path,
    test_stem: &str,
    timeout_secs: u64,
) -> Result<(bool, bool), String> {
    let seq = EPHEMERAL_SEQ.fetch_add(1, Ordering::Relaxed);
    let target_dir =
        std::env::temp_dir().join(format!("apr-critic-target-{}-{seq}", std::process::id()));
    fs::create_dir_all(&target_dir).map_err(|e| format!("create persistent target dir: {e}"))?;
    let _target_guard = EphemeralDirGuard(target_dir.clone());

    let compile_args = vec![
        "cargo".to_string(),
        "test".to_string(),
        "--offline".to_string(),
        "--no-run".to_string(),
        "--message-format=json".to_string(),
        "--manifest-path".to_string(),
        rel_manifest.to_string_lossy().into_owned(),
        "--test".to_string(),
        test_stem.to_string(),
    ];
    let compile_timeout = timeout_secs.max(180);
    let Some(exe_path) = run_bwrap_compile_step(
        worktree,
        vendor_dir,
        &target_dir,
        &compile_args,
        test_stem,
        compile_timeout,
    )?
    else {
        return Ok((false, false));
    };

    // Step 2b: execute compiled binary directly under --ro-bind /work and --ro-bind /tmp/target
    let run_args = vec![exe_path, "--nocapture".to_string()];
    let (code_b, out_b, err_b) = run_bwrap_raw(
        worktree,
        vendor_dir,
        &target_dir,
        true,
        &run_args,
        timeout_secs,
    )?;
    Ok(classify_cargo_test_outcome(code_b, &out_b, &err_b))
}

fn run_bwrap_non_rust_command(
    worktree: &Path,
    vendor_dir: &Path,
    inner_args: &[String],
    timeout_secs: u64,
) -> Result<(bool, bool), String> {
    let seq = EPHEMERAL_SEQ.fetch_add(1, Ordering::Relaxed);
    let target_dir =
        std::env::temp_dir().join(format!("apr-critic-aux-{}-{seq}", std::process::id()));
    fs::create_dir_all(&target_dir).map_err(|e| format!("create aux target dir: {e}"))?;
    let _target_guard = EphemeralDirGuard(target_dir.clone());
    let (code, _out, _err) = run_bwrap_raw(
        worktree,
        vendor_dir,
        &target_dir,
        false,
        inner_args,
        timeout_secs,
    )?;
    let Some(rc) = code else {
        return Ok((false, false));
    };
    Ok((matches!(rc, 0 | 1), rc == 0))
}

fn short_circuit_reward_milli(item: &RolloutItem) -> Option<i32> {
    if !item.stage0_valid {
        return Some(-1000);
    }
    if item.is_clean_control {
        return Some(if item.verdict == "PASS" && item.findings.is_empty() {
            500
        } else {
            -1000
        });
    }
    if item.verdict == "PASS" {
        return Some(if item.findings.is_empty() {
            -150
        } else {
            -1000
        });
    }
    if item.verdict != "BLOCK" || item.findings.is_empty() || item.findings.len() > 3 {
        return Some(-1000);
    }
    None
}

fn prescreen_findings(findings: &[CandidateFinding]) -> bool {
    findings.iter().all(|f| {
        matches!(
            f.artifact_kind.as_str(),
            "rust_test" | "shacl_query" | "pmat_rule" | "bashrs_lint"
        ) && validate_repo_relative_path(&f.file).is_ok()
            && (f.artifact_kind != "rust_test" || scan_rust_test_ast(&f.artifact_code).is_ok())
    })
}

/// Score a single rollout using Stage-0 validity, clean-control short-circuits,
/// repo-relative path validation, AST security scan, and dual-worktree `bwrap` execution.
pub fn score_single_rollout(
    item: &RolloutItem,
    vendor_dir: &Path,
    timeout_secs: u64,
) -> ScoredRollout {
    if let Some(reward_milli) = short_circuit_reward_milli(item) {
        return short_circuit_rollout(item, reward_milli);
    }
    if !prescreen_findings(&item.findings) {
        return short_circuit_rollout(item, -1000);
    }

    let mut scores = Vec::with_capacity(item.findings.len());
    let mut receipts = Vec::with_capacity(item.findings.len());

    for f in &item.findings {
        let (r_k, receipt) = verify_single_finding(item, f, vendor_dir, timeout_secs);
        scores.push(r_k);
        receipts.push(receipt);
    }

    ScoredRollout {
        diff_id: item.diff_id.clone(),
        rollout_idx: item.rollout_idx,
        reward_milli: aggregate_finding_rewards_milli(&scores),
        advantage: 0.0,
        think_tokens: item.think_tokens,
        is_clean_control: item.is_clean_control,
        prompt: item.prompt.clone(),
        raw_completion: item.raw_completion.clone(),
        finding_receipts: receipts,
    }
}

fn short_circuit_rollout(item: &RolloutItem, reward_milli: i32) -> ScoredRollout {
    ScoredRollout {
        diff_id: item.diff_id.clone(),
        rollout_idx: item.rollout_idx,
        reward_milli,
        advantage: 0.0,
        think_tokens: item.think_tokens,
        is_clean_control: item.is_clean_control,
        prompt: item.prompt.clone(),
        raw_completion: item.raw_completion.clone(),
        finding_receipts: Vec::new(),
    }
}

fn verify_single_finding(
    item: &RolloutItem,
    f: &CandidateFinding,
    vendor_dir: &Path,
    timeout_secs: u64,
) -> (i32, FindingReceipt) {
    let mutant_root = Path::new(&item.mutant_worktree);
    let base_root = Path::new(&item.base_worktree);

    let (mut_res, base_res) = if f.artifact_kind == "rust_test" {
        let test_stem = sanitize_test_stem(&f.id, item.rollout_idx);
        let mut_inj = inject_ephemeral_test(mutant_root, &f.file, &test_stem, &f.artifact_code);
        let base_inj = inject_ephemeral_test(base_root, &f.file, &test_stem, &f.artifact_code);
        let (Ok((_m_guard, m_manifest)), Ok((_b_guard, b_manifest))) = (mut_inj, base_inj) else {
            return (
                -250,
                FindingReceipt {
                    finding_id: f.id.clone(),
                    compiles_cleanly: false,
                    fails_on_mutant: false,
                    passes_on_base: false,
                    reward_millipoints: -250,
                },
            );
        };
        let mr = run_two_stage_rust_test(
            mutant_root,
            vendor_dir,
            &m_manifest,
            &test_stem,
            timeout_secs,
        )
        .unwrap_or((false, false));
        let br =
            run_two_stage_rust_test(base_root, vendor_dir, &b_manifest, &test_stem, timeout_secs)
                .unwrap_or((false, false));
        (mr, br)
    } else {
        let args = match f.artifact_kind.as_str() {
            "shacl_query" => vec![
                "pv".to_string(),
                "shape-validate".to_string(),
                "--shapes".to_string(),
                "contracts/qwen4-critic.shapes.ttl".to_string(),
                f.file.clone(),
            ],
            "pmat_rule" => vec!["pmat".to_string(), "quality-gate".to_string()],
            _ => vec!["bashrs".to_string(), "lint".to_string(), f.file.clone()],
        };
        let mr = run_bwrap_non_rust_command(mutant_root, vendor_dir, &args, timeout_secs)
            .unwrap_or((false, false));
        let br = run_bwrap_non_rust_command(base_root, vendor_dir, &args, timeout_secs)
            .unwrap_or((false, false));
        (mr, br)
    };

    let compiles = mut_res.0 && base_res.0;
    let fails_on_mutant = compiles && !mut_res.1;
    let passes_on_base = compiles && base_res.1;
    let r_k = if fails_on_mutant && passes_on_base {
        1000
    } else if compiles {
        150
    } else {
        -250
    };

    (
        r_k,
        FindingReceipt {
            finding_id: f.id.clone(),
            compiles_cleanly: compiles,
            fails_on_mutant,
            passes_on_base,
            reward_millipoints: r_k,
        },
    )
}

/// Score a batch of rollouts with a bounded worker thread pool (`max_workers >= 1`),
/// preserving deterministic input order and filling any failed slot with a Stage-0 error (`-1000`).
pub fn score_batch_bounded(
    items: Vec<RolloutItem>,
    vendor_dir: &Path,
    max_workers: usize,
    timeout_secs: u64,
) -> Vec<ScoredRollout> {
    let workers = max_workers.max(1).min(items.len().max(1));
    if workers == 1 {
        return items
            .iter()
            .map(|item| score_single_rollout(item, vendor_dir, timeout_secs))
            .collect();
    }

    let fallbacks: Vec<ScoredRollout> = items
        .iter()
        .map(|item| short_circuit_rollout(item, -1000))
        .collect();
    let total = items.len();
    let queue = Arc::new(Mutex::new(
        items.into_iter().enumerate().collect::<Vec<_>>(),
    ));
    let slots: Arc<Mutex<Vec<Option<ScoredRollout>>>> = Arc::new(Mutex::new(vec![None; total]));
    let vendor = Arc::new(vendor_dir.to_path_buf());

    let mut handles = Vec::with_capacity(workers);
    for _ in 0..workers {
        let q = Arc::clone(&queue);
        let s = Arc::clone(&slots);
        let v = Arc::clone(&vendor);
        handles.push(thread::spawn(move || loop {
            let next = {
                let Ok(mut guard) = q.lock() else {
                    break;
                };
                guard.pop()
            };
            let Some((idx, item)) = next else {
                break;
            };
            let scored = score_single_rollout(&item, &v, timeout_secs);
            if let Ok(mut out) = s.lock() {
                if let Some(slot) = out.get_mut(idx) {
                    *slot = Some(scored);
                }
            }
        }));
    }

    for h in handles {
        let _ = h.join();
    }

    let completed = match slots.lock() {
        Ok(mut guard) => std::mem::take(&mut *guard),
        Err(_) => vec![None; total],
    };
    completed
        .into_iter()
        .zip(fallbacks)
        .map(|(maybe, fallback)| maybe.unwrap_or(fallback))
        .collect()
}
