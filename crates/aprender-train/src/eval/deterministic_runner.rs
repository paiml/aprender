//! Deterministic Evaluation Runner (PVHF-001 H1).
//!
//! Executes held-out evaluation tasks in canonical `(suite_id, task_id)` order under
//! strictly greedy decoding (`temperature == 0.0`) and emits a SHA-256 sealed receipt.

use super::heldout_manifest::{sha256_hex, HeldoutManifest, ManifestError};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Errors returned by [`DeterministicEvalConfig`] and [`run_deterministic_eval`].
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum EvalRunnerError {
    /// Non-zero temperature violates greedy determinism.
    #[error("non-deterministic temperature {temperature} (must be 0.0)")]
    NonDeterministicTemperature { temperature: f32 },
    /// `max_tokens` must be >= 1.
    #[error("invalid max_tokens: 0 (must be >= 1)")]
    InvalidMaxTokens,
    /// Task list is empty (anti-vacuity).
    #[error("evaluation task list is empty")]
    EmptyTasks,
    /// Manifest validation or lookup error.
    #[error(transparent)]
    Manifest(#[from] ManifestError),
}

/// Configuration for [`run_deterministic_eval`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DeterministicEvalConfig {
    /// Fixed seed recorded in the receipt.
    pub seed: u64,
    /// Decoding temperature — must be exactly `0.0` for bitwise reproducibility.
    pub temperature: f32,
    /// Maximum generation tokens per task.
    pub max_tokens: usize,
}

impl Default for DeterministicEvalConfig {
    fn default() -> Self {
        Self { seed: 42, temperature: 0.0, max_tokens: 512 }
    }
}

impl DeterministicEvalConfig {
    /// Validates greedy determinism invariants fail-closed.
    pub fn validate(&self) -> Result<(), EvalRunnerError> {
        if !self.temperature.is_finite() || self.temperature != 0.0 {
            return Err(EvalRunnerError::NonDeterministicTemperature {
                temperature: self.temperature,
            });
        }
        if self.max_tokens == 0 {
            return Err(EvalRunnerError::InvalidMaxTokens);
        }
        Ok(())
    }
}

/// A single held-out evaluation task.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvalTask {
    /// Suite identifier (must exist in the pinned [`HeldoutManifest`]).
    pub suite_id: String,
    /// Unique task identifier within the suite.
    pub task_id: String,
    /// Input prompt passed to the model.
    pub prompt: String,
    /// Expected normalized answer for exact-match grading.
    pub expected: String,
}

/// Outcome of a single evaluated task.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaskEvalOutcome {
    /// Suite identifier.
    pub suite_id: String,
    /// Task identifier.
    pub task_id: String,
    /// Whether the model's output matched `expected` after trimming.
    pub passed: bool,
    /// SHA-256 digest of the raw model output.
    pub output_sha256: String,
}

/// Per-suite summary metrics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SuiteScore {
    /// Number of tasks passed.
    pub passed: usize,
    /// Total number of tasks evaluated in this suite.
    pub total: usize,
    /// Pass rate in `[0.0, 1.0]`.
    pub pass_rate: f64,
}

/// Cryptographically sealed deterministic evaluation receipt.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeterministicEvalReceipt {
    /// Canonical SHA-256 digest of the [`HeldoutManifest`].
    pub manifest_sha256: String,
    /// Seed recorded for the run.
    pub seed: u64,
    /// Per-suite pass rates keyed canonically by `suite_id`.
    pub suite_scores: BTreeMap<String, SuiteScore>,
    /// Canonical per-task outcomes ordered by `(suite_id, task_id)`.
    pub outcomes: Vec<TaskEvalOutcome>,
    /// Aggregate pass rate across all evaluated tasks.
    pub aggregate_pass_rate: f64,
    /// SHA-256 seal over the canonical receipt payload.
    pub receipt_sha256: String,
}

/// Runs deterministic evaluation over `tasks`, canonically ordered by `(suite_id, task_id)`.
pub fn run_deterministic_eval<F>(
    manifest: &HeldoutManifest,
    tasks: &[EvalTask],
    config: DeterministicEvalConfig,
    mut infer: F,
) -> Result<DeterministicEvalReceipt, EvalRunnerError>
where
    F: FnMut(&str) -> String,
{
    config.validate()?;
    manifest.validate()?;
    if tasks.is_empty() {
        return Err(EvalRunnerError::EmptyTasks);
    }

    let known: std::collections::HashSet<&str> =
        manifest.suites.iter().map(|s| s.id.as_str()).collect();
    let mut ordered: Vec<&EvalTask> = tasks.iter().collect();
    ordered.sort_by(|a, b| (&a.suite_id, &a.task_id).cmp(&(&b.suite_id, &b.task_id)));

    let mut outcomes = Vec::with_capacity(ordered.len());
    let mut counts: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let mut total_passed = 0usize;

    for task in ordered {
        if !known.contains(task.suite_id.as_str()) {
            return Err(EvalRunnerError::Manifest(ManifestError::UnknownSuite {
                id: task.suite_id.clone(),
            }));
        }
        let raw_out = infer(&task.prompt);
        let passed = raw_out.trim() == task.expected.trim();
        if passed {
            total_passed += 1;
        }
        let entry = counts.entry(task.suite_id.clone()).or_insert((0, 0));
        entry.1 += 1;
        if passed {
            entry.0 += 1;
        }
        outcomes.push(TaskEvalOutcome {
            suite_id: task.suite_id.clone(),
            task_id: task.task_id.clone(),
            passed,
            output_sha256: sha256_hex(raw_out.as_bytes()),
        });
    }

    let suite_scores: BTreeMap<String, SuiteScore> = counts
        .into_iter()
        .map(|(k, (p, t))| (k, SuiteScore { passed: p, total: t, pass_rate: p as f64 / t as f64 }))
        .collect();
    let aggregate_pass_rate = total_passed as f64 / outcomes.len() as f64;
    let manifest_sha256 = manifest.canonical_sha256()?;

    let mut receipt = DeterministicEvalReceipt {
        manifest_sha256,
        seed: config.seed,
        suite_scores,
        outcomes,
        aggregate_pass_rate,
        receipt_sha256: String::new(),
    };
    let canonical = serde_json::to_vec(&receipt)
        .map_err(|e| EvalRunnerError::Manifest(ManifestError::Parse(e.to_string())))?;
    receipt.receipt_sha256 = sha256_hex(&canonical);
    Ok(receipt)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eval::heldout_manifest::{EvalTier, HeldoutSuite};

    fn fixture_manifest() -> HeldoutManifest {
        let h = sha256_hex(b"fixture");
        HeldoutManifest {
            schema: "pvhf-heldout-manifest/v1".to_string(),
            version: "1.0.0".to_string(),
            suites: vec![
                HeldoutSuite {
                    id: "w3c-shacl-heldout".to_string(),
                    tier: EvalTier::TierA,
                    item_count: 2,
                    sha256: h.clone(),
                    cutoff: None,
                    description: "Tier A".to_string(),
                },
                HeldoutSuite {
                    id: "vericontest".to_string(),
                    tier: EvalTier::TierB,
                    item_count: 1,
                    sha256: h.clone(),
                    cutoff: None,
                    description: "Tier B".to_string(),
                },
                HeldoutSuite {
                    id: "mmlu-pro".to_string(),
                    tier: EvalTier::TierC,
                    item_count: 1,
                    sha256: h,
                    cutoff: None,
                    description: "Tier C".to_string(),
                },
            ],
        }
    }

    #[test]
    fn test_deterministic_eval_rejects_nonzero_temp_and_empty_tasks() {
        let m = fixture_manifest();
        let bad_cfg = DeterministicEvalConfig { temperature: 0.7, ..Default::default() };
        assert!(matches!(
            run_deterministic_eval(&m, &[], bad_cfg, |_| String::new()),
            Err(EvalRunnerError::NonDeterministicTemperature { .. })
        ));
        assert!(matches!(
            run_deterministic_eval(&m, &[], DeterministicEvalConfig::default(), |_| String::new()),
            Err(EvalRunnerError::EmptyTasks)
        ));
    }

    #[test]
    fn test_deterministic_eval_is_order_invariant_and_bitwise_reproducible() {
        let m = fixture_manifest();
        let tasks_a = vec![
            EvalTask {
                suite_id: "w3c-shacl-heldout".to_string(),
                task_id: "t2".to_string(),
                prompt: "2+2".to_string(),
                expected: "4".to_string(),
            },
            EvalTask {
                suite_id: "w3c-shacl-heldout".to_string(),
                task_id: "t1".to_string(),
                prompt: "3+3".to_string(),
                expected: "6".to_string(),
            },
            EvalTask {
                suite_id: "vericontest".to_string(),
                task_id: "v1".to_string(),
                prompt: "lean".to_string(),
                expected: "QED".to_string(),
            },
        ];
        let mut tasks_b = tasks_a.clone();
        tasks_b.reverse();

        let oracle = |p: &str| match p {
            "2+2" => "4".to_string(),
            "3+3" => "6".to_string(),
            _ => "wrong".to_string(),
        };

        let r1 = run_deterministic_eval(&m, &tasks_a, DeterministicEvalConfig::default(), oracle)
            .expect("eval 1");
        let r2 = run_deterministic_eval(&m, &tasks_b, DeterministicEvalConfig::default(), oracle)
            .expect("eval 2");

        assert_eq!(r1.receipt_sha256, r2.receipt_sha256, "receipt must be order-invariant");
        assert_eq!(r1.outcomes, r2.outcomes);
        assert!((r1.suite_scores["w3c-shacl-heldout"].pass_rate - 1.0).abs() < 1e-12);
        assert!((r1.suite_scores["vericontest"].pass_rate - 0.0).abs() < 1e-12);
        assert!((r1.aggregate_pass_rate - (2.0 / 3.0)).abs() < 1e-12);
    }
}
