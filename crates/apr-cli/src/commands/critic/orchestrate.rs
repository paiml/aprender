//! Pure-Rust Stage-A ReST-SFT loop orchestrator (`apr critic orchestrate`).
//!
//! Coordinates co-tenant GPU lock acquisition (`create_new` atomic lock guard),
//! rollout generation, bounded Phase B verification, ReST-SFT export,
//! `apr finetune --qlora`, and SHACL receipt validation without shell JSON parsing.

use std::fs::{self, OpenOptions};
use std::path::{Path, PathBuf};
use std::process::Command;

use serde::{Deserialize, Serialize};

use super::envelope::validate_iri_token;

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct OrchestrateConfig {
    pub epoch_id: String,
    pub model_path: String,
    pub corpus_jsonl: String,
    pub work_dir: String,
    pub gpu_lock_path: String,
    pub vendor_dir: String,
    pub max_workers: usize,
    pub min_reward: f64,
    pub lora_rank: u32,
    pub shapes_ttl: String,
    #[serde(default)]
    pub receipt_json: Option<String>,
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct PlannedStage {
    pub name: String,
    pub command: Vec<String>,
    pub stdout_redirect: Option<String>,
}

struct AtomicLockGuard(PathBuf);

impl Drop for AtomicLockGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

/// Atomically acquire a co-tenant GPU lockfile via `O_CREAT | O_EXCL` (`create_new`).
pub fn acquire_gpu_lock(lock_path: &Path) -> Result<PathBuf, String> {
    if let Some(parent) = lock_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed creating lock dir {}: {e}", parent.display()))?;
        }
    }
    OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(lock_path)
        .map_err(|e| {
            format!(
                "ANDON HALT: co-tenant GPU lock unavailable at {} ({e})",
                lock_path.display()
            )
        })?;
    Ok(lock_path.to_path_buf())
}

/// Build the ordered Stage-A ReST-SFT execution plan from `OrchestrateConfig`.
pub fn build_stage_plan(cfg: &OrchestrateConfig) -> Result<Vec<PlannedStage>, String> {
    validate_iri_token("epoch_id", &cfg.epoch_id)?;

    let rollouts = format!("{}/rollouts-{}.jsonl", cfg.work_dir, cfg.epoch_id);
    let scored = format!("{}/scored-{}.jsonl", cfg.work_dir, cfg.epoch_id);
    let sft_data = format!("{}/rest-sft-{}.jsonl", cfg.work_dir, cfg.epoch_id);
    let candidate_lora = format!("{}/lora-{}.safetensors", cfg.work_dir, cfg.epoch_id);
    let receipt_json = cfg
        .receipt_json
        .clone()
        .unwrap_or_else(|| format!("{}/receipt-{}.json", cfg.work_dir, cfg.epoch_id));
    let receipt_nt = format!("{}/receipt-{}.nt", cfg.work_dir, cfg.epoch_id);

    Ok(vec![
        PlannedStage {
            name: "gpu-lock-acquire".to_string(),
            command: vec!["acquire-lock".to_string(), cfg.gpu_lock_path.clone()],
            stdout_redirect: None,
        },
        PlannedStage {
            name: "phase-a-rollout".to_string(),
            command: vec![
                "apr".to_string(),
                "run".to_string(),
                cfg.model_path.clone(),
                "--batch-jsonl".to_string(),
                cfg.corpus_jsonl.clone(),
                "--temperature".to_string(),
                "0.8".to_string(),
                "--top-p".to_string(),
                "0.95".to_string(),
                "--max-tokens".to_string(),
                "2048".to_string(),
            ],
            stdout_redirect: Some(rollouts.clone()),
        },
        PlannedStage {
            name: "phase-b-verify-and-export-sft".to_string(),
            command: vec![
                "apr".to_string(),
                "critic".to_string(),
                "verify".to_string(),
                "--rollouts".to_string(),
                rollouts,
                "--out".to_string(),
                scored,
                "--max-workers".to_string(),
                cfg.max_workers.max(1).to_string(),
                "--vendor-dir".to_string(),
                cfg.vendor_dir.clone(),
                "--export-sft".to_string(),
                sft_data.clone(),
                "--min-reward".to_string(),
                format!("{:.2}", cfg.min_reward),
            ],
            stdout_redirect: None,
        },
        PlannedStage {
            name: "phase-c-rest-sft-finetune".to_string(),
            command: vec![
                "apr".to_string(),
                "finetune".to_string(),
                cfg.model_path.clone(),
                "--method".to_string(),
                "qlora".to_string(),
                "--quantize-nf4".to_string(),
                "--rank".to_string(),
                cfg.lora_rank.to_string(),
                "--data".to_string(),
                sft_data,
                "--output".to_string(),
                candidate_lora,
            ],
            stdout_redirect: None,
        },
        PlannedStage {
            name: "graduation-receipt-nt".to_string(),
            command: vec![
                "apr".to_string(),
                "critic".to_string(),
                "emit-nt".to_string(),
                "--receipt".to_string(),
                receipt_json,
                "--out".to_string(),
                receipt_nt.clone(),
            ],
            stdout_redirect: None,
        },
        PlannedStage {
            name: "graduation-shacl-validate".to_string(),
            command: vec![
                "pv".to_string(),
                "shape-validate".to_string(),
                "--shapes".to_string(),
                cfg.shapes_ttl.clone(),
                receipt_nt,
            ],
            stdout_redirect: None,
        },
    ])
}

/// Run or dry-run the Stage-A orchestrator plan.
pub fn run_orchestrate(
    cfg: &OrchestrateConfig,
    dry_run: bool,
) -> Result<Vec<PlannedStage>, String> {
    let stages = build_stage_plan(cfg)?;
    if dry_run {
        return Ok(stages);
    }

    let lock_path = acquire_gpu_lock(Path::new(&cfg.gpu_lock_path))?;
    let _lock_guard = AtomicLockGuard(lock_path);
    fs::create_dir_all(&cfg.work_dir)
        .map_err(|e| format!("failed creating work_dir {}: {e}", cfg.work_dir))?;

    for stage in stages.iter().skip(1) {
        let Some((bin, args)) = stage.command.split_first() else {
            continue;
        };
        if let Some(ref out_file) = stage.stdout_redirect {
            let output = Command::new(bin)
                .args(args)
                .output()
                .map_err(|e| format!("stage '{}' failed to spawn '{bin}': {e}", stage.name))?;
            if !output.status.success() {
                return Err(format!(
                    "stage '{}' exited with non-zero status: {}",
                    stage.name, output.status
                ));
            }
            fs::write(out_file, &output.stdout)
                .map_err(|e| format!("stage '{}' write {out_file}: {e}", stage.name))?;
        } else {
            let status = Command::new(bin)
                .args(args)
                .status()
                .map_err(|e| format!("stage '{}' failed to spawn '{bin}': {e}", stage.name))?;
            if !status.success() {
                return Err(format!(
                    "stage '{}' exited with non-zero status: {status}",
                    stage.name
                ));
            }
        }
    }
    Ok(stages)
}
