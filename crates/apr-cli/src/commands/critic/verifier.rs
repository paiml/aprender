//! Bounded Phase B verifier: pre-execution `syn` AST security scanner, isolated
//! ephemeral test-file injection + hardened Bubblewrap (`bwrap`) dual-worktree
//! execution, anti-spray reward shaping, zero-signal group filtering, and Stage-A
//! ReST-SFT JSONL export.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use syn::visit::{self, Visit};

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
    pub reward: f64,
    pub advantage: f64,
    pub think_tokens: usize,
    #[serde(default)]
    pub prompt: String,
    #[serde(default)]
    pub raw_completion: String,
    pub finding_receipts: Vec<FindingReceipt>,
}

#[derive(Debug, Clone, Serialize)]
pub struct RestSftRow {
    pub diff_id: String,
    pub reward: f64,
    pub instruction: String,
    pub response: String,
}

struct AstSecurityVisitor {
    violation: Option<String>,
}

impl<'ast> Visit<'ast> for AstSecurityVisitor {
    fn visit_attribute(&mut self, attr: &'ast syn::Attribute) {
        if attr.path().is_ident("path") {
            self.violation = Some("disallowed #[path = ...] attribute in rust_test".to_string());
        }
        visit::visit_attribute(self, attr);
    }

    fn visit_macro(&mut self, mac: &'ast syn::Macro) {
        let is_inc = mac.path.is_ident("include_str")
            || mac.path.is_ident("include_bytes")
            || mac.path.is_ident("include");
        if is_inc {
            let tokens = mac.tokens.to_string();
            if tokens.contains("..") || tokens.contains("\"/") {
                self.violation = Some("disallowed path escape in include macro".to_string());
            }
        }
        visit::visit_macro(self, mac);
    }

    fn visit_path(&mut self, path: &'ast syn::Path) {
        let joined = path
            .segments
            .iter()
            .map(|s| s.ident.to_string())
            .collect::<Vec<_>>()
            .join("::");
        let forbidden = [
            "std::net",
            "std::process::Command",
            "std::fs::write",
            "std::fs::remove_file",
            "std::fs::remove_dir",
            "std::fs::remove_dir_all",
            "std::fs::OpenOptions",
            "OpenOptions",
        ];
        if forbidden.iter().any(|bad| joined.contains(bad)) {
            self.violation = Some(format!("disallowed host capability in test: {joined}"));
        }
        visit::visit_path(self, path);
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
pub fn resolve_owning_crate_dir(worktree_root: &Path, rel_file: &str) -> PathBuf {
    let mut cursor = worktree_root.join(rel_file);
    while let Some(parent) = cursor.parent() {
        if parent.join("Cargo.toml").is_file() && parent != worktree_root {
            return parent.to_path_buf();
        }
        if parent == worktree_root {
            break;
        }
        cursor = parent.to_path_buf();
    }
    worktree_root.to_path_buf()
}

/// Anti-spray multi-finding reward aggregation:
/// `R = max(-1.0, mean(r_j) - 0.15 * count(r_j < 1.0))`.
pub fn aggregate_finding_rewards(per_finding: &[f64]) -> f64 {
    if per_finding.is_empty() {
        return -1.0;
    }
    let k = per_finding.len() as f64;
    let mean = per_finding.iter().sum::<f64>() / k;
    let non_splitting = per_finding.iter().filter(|&&r| r < 1.0).count() as f64;
    (mean - 0.15 * non_splitting).max(-1.0)
}

/// Normalize GRPO advantages per `diff_id` group and drop zero-signal groups (`std < 1e-6`).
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
        let n = group.len() as f64;
        if n == 0.0 {
            continue;
        }
        let mean = group.iter().map(|x| x.reward).sum::<f64>() / n;
        let var = group.iter().map(|x| (x.reward - mean).powi(2)).sum::<f64>() / n;
        let std = var.sqrt();

        if std < 1.0e-6 {
            dropped_groups += 1;
            continue;
        }

        for item in &mut group {
            item.advantage = (item.reward - mean) / (std + 1.0e-8);
        }
        group.sort_by_key(|item| item.rollout_idx);
        kept.extend(group);
    }
    (kept, dropped_groups)
}

/// Export verified rollouts (`reward >= min_reward`) into Stage-A ReST-SFT JSONL lines.
pub fn export_rest_sft_rows(scored: &[ScoredRollout], min_reward: f64) -> Vec<RestSftRow> {
    scored
        .iter()
        .filter(|r| r.reward >= min_reward && !r.raw_completion.is_empty())
        .map(|r| RestSftRow {
            diff_id: r.diff_id.clone(),
            reward: r.reward,
            instruction: r.prompt.clone(),
            response: r.raw_completion.clone(),
        })
        .collect()
}

fn sanitize_test_stem(finding_id: &str) -> String {
    let clean: String = finding_id
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    format!("critic_repro_{clean}")
}

/// Write `artifact_code` into `<crate_dir>/tests/<test_stem>.rs` and return the path to clean up.
fn inject_ephemeral_test(
    worktree_root: &Path,
    rel_file: &str,
    finding_id: &str,
    code: &str,
) -> Result<(PathBuf, String, PathBuf), String> {
    let crate_dir = resolve_owning_crate_dir(worktree_root, rel_file);
    let tests_dir = crate_dir.join("tests");
    fs::create_dir_all(&tests_dir)
        .map_err(|e| format!("failed creating {}: {e}", tests_dir.display()))?;
    let test_stem = sanitize_test_stem(finding_id);
    let test_path = tests_dir.join(format!("{test_stem}.rs"));
    fs::write(&test_path, code)
        .map_err(|e| format!("failed writing ephemeral test {}: {e}", test_path.display()))?;
    let rel_manifest = crate_dir
        .strip_prefix(worktree_root)
        .unwrap_or_else(|_| Path::new(""))
        .join("Cargo.toml");
    Ok((test_path, test_stem, rel_manifest))
}

fn run_bwrap_command(
    worktree: &Path,
    vendor_dir: &Path,
    inner_args: &[String],
    timeout_secs: u64,
) -> Result<(bool, bool), String> {
    let mut cmd = Command::new("/usr/bin/bwrap");
    cmd.args([
        "--unshare-all",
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
        "--setenv",
        "PATH",
        "/usr/local/cargo/bin:/usr/local/bin:/usr/bin:/bin",
        "--setenv",
        "CARGO_NET_OFFLINE",
        "true",
    ]);
    if vendor_dir.exists() {
        cmd.arg("--ro-bind").arg(vendor_dir).arg("/cargo-vendor");
    }
    cmd.arg("--bind").arg(worktree).arg("/work");
    cmd.args(["--chdir", "/work", "--"]);
    cmd.args(inner_args);
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("bwrap spawn failed: {e}"))?;
    let deadline = Instant::now() + Duration::from_secs(timeout_secs);

    loop {
        match child.try_wait() {
            Ok(Some(_)) => {
                let output = child
                    .wait_with_output()
                    .map_err(|e| format!("bwrap wait_with_output failed: {e}"))?;
                let stderr = String::from_utf8_lossy(&output.stderr);
                let compiled = (!stderr.contains("could not compile")
                    && output.status.code() != Some(101))
                    || stderr.contains("test result: FAILED");
                return Ok((compiled, output.status.success()));
            }
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Ok((false, false));
                }
                thread::sleep(Duration::from_millis(50));
            }
            Err(e) => return Err(format!("bwrap try_wait error: {e}")),
        }
    }
}

/// Score a single rollout using Stage-0 validity, clean-control short-circuits,
/// AST security scan, and dual-worktree `bwrap` execution.
pub fn score_single_rollout(
    item: &RolloutItem,
    vendor_dir: &Path,
    timeout_secs: u64,
) -> ScoredRollout {
    if !item.stage0_valid {
        return short_circuit_rollout(item, -1.00);
    }
    if item.is_clean_control {
        let r = if item.verdict == "PASS" && item.findings.is_empty() {
            0.50
        } else {
            -1.00
        };
        return short_circuit_rollout(item, r);
    }
    if item.verdict == "PASS" {
        return short_circuit_rollout(item, 0.00);
    }

    let mut scores = Vec::with_capacity(item.findings.len());
    let mut receipts = Vec::with_capacity(item.findings.len());

    for f in &item.findings {
        if f.artifact_kind == "rust_test" && scan_rust_test_ast(&f.artifact_code).is_err() {
            return short_circuit_rollout(item, -1.00);
        }
        let (r_k, receipt) = verify_single_finding(item, f, vendor_dir, timeout_secs);
        scores.push(r_k);
        receipts.push(receipt);
    }

    ScoredRollout {
        diff_id: item.diff_id.clone(),
        rollout_idx: item.rollout_idx,
        reward: aggregate_finding_rewards(&scores),
        advantage: 0.0,
        think_tokens: item.think_tokens,
        prompt: item.prompt.clone(),
        raw_completion: item.raw_completion.clone(),
        finding_receipts: receipts,
    }
}

fn short_circuit_rollout(item: &RolloutItem, reward: f64) -> ScoredRollout {
    ScoredRollout {
        diff_id: item.diff_id.clone(),
        rollout_idx: item.rollout_idx,
        reward,
        advantage: 0.0,
        think_tokens: item.think_tokens,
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
) -> (f64, FindingReceipt) {
    let mutant_root = Path::new(&item.mutant_worktree);
    let base_root = Path::new(&item.base_worktree);

    let (mut_cleanup, base_cleanup, cmd_args) = if f.artifact_kind == "rust_test" {
        let mut_inj = inject_ephemeral_test(mutant_root, &f.file, &f.id, &f.artifact_code);
        let base_inj = inject_ephemeral_test(base_root, &f.file, &f.id, &f.artifact_code);
        match (mut_inj, base_inj) {
            (Ok((m_path, test_stem, rel_manifest)), Ok((b_path, _, _))) => {
                let args = vec![
                    "cargo".to_string(),
                    "test".to_string(),
                    "--offline".to_string(),
                    "--manifest-path".to_string(),
                    rel_manifest.to_string_lossy().into_owned(),
                    "--test".to_string(),
                    test_stem,
                ];
                (Some(m_path), Some(b_path), args)
            }
            _ => {
                return (
                    -0.25,
                    FindingReceipt {
                        finding_id: f.id.clone(),
                        compiles_cleanly: false,
                        fails_on_mutant: false,
                        passes_on_base: false,
                        reward_millipoints: -250,
                    },
                );
            }
        }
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
        (None, None, args)
    };

    let (mut_compiles, mut_passes) =
        run_bwrap_command(mutant_root, vendor_dir, &cmd_args, timeout_secs)
            .unwrap_or((false, false));
    let (base_compiles, base_passes) =
        run_bwrap_command(base_root, vendor_dir, &cmd_args, timeout_secs).unwrap_or((false, false));

    if let Some(p) = mut_cleanup {
        let _ = fs::remove_file(p);
    }
    if let Some(p) = base_cleanup {
        let _ = fs::remove_file(p);
    }

    let compiles = mut_compiles && base_compiles;
    let fails_on_mutant = compiles && !mut_passes;
    let passes_on_base = compiles && base_passes;
    let r_k = if fails_on_mutant && passes_on_base {
        1.00
    } else if compiles {
        0.15
    } else {
        -0.25
    };

    (
        r_k,
        FindingReceipt {
            finding_id: f.id.clone(),
            compiles_cleanly: compiles,
            fails_on_mutant,
            passes_on_base,
            reward_millipoints: (r_k * 1000.0) as i32,
        },
    )
}

/// Score a batch of rollouts with a bounded worker thread pool (`max_workers >= 1`).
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

    let queue = Arc::new(Mutex::new(
        items.into_iter().enumerate().collect::<Vec<_>>(),
    ));
    let results = Arc::new(Mutex::new(Vec::<(usize, ScoredRollout)>::new()));
    let vendor = Arc::new(vendor_dir.to_path_buf());

    let mut handles = Vec::with_capacity(workers);
    for _ in 0..workers {
        let q = Arc::clone(&queue);
        let res = Arc::clone(&results);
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
            if let Ok(mut out) = res.lock() {
                out.push((idx, scored));
            }
        }));
    }

    for h in handles {
        let _ = h.join();
    }

    let mut collected = match results.lock() {
        Ok(mut guard) => std::mem::take(&mut *guard),
        Err(_) => Vec::new(),
    };
    collected.sort_by_key(|(idx, _)| *idx);
    collected.into_iter().map(|(_, s)| s).collect()
}
