//! Five-Artifact Verified Record Dataset (`ruchy-five-artifact-v1`, APR-AUDIT-03, #9636).
//! Content-addressed JSONL parser with SHA-256 verification, deduplication, and trust-tier filtering.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashSet;

/// Frozen interchange schema version (`contracts/ruchy-five-artifact-v1.yaml`).
pub const SCHEMA_VERSION: &str = "ruchy-five-artifact-v1";

/// Production fine-tuning gate floor for novel self-play records (`APR-AUDIT-03`).
pub const MIN_PRODUCTION_NOVEL_RECORDS: usize = 50;

/// Single verified 5-artifact record following `ruchy-five-artifact-v1`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FiveArtifactRecord {
    pub schema_version: String,
    pub synthetic_fixture: bool,
    pub record_sha256: String,
    pub ast_norm_sha256: String,
    pub origin: String,
    pub split: String,
    pub source_skin: String,
    pub ruchy_src: String,
    pub rust_src: String,
    pub lean_src: String,
    pub lean_status: String,
    pub obligations_total: u32,
    pub obligations_proved: u32,
    pub rattle_src: String,
    pub rattle_status: String,
    pub pv_contract_yaml: String,
    pub wasm_b64: String,
    pub wasm_size_bytes: u32,
    pub hidden_inputs_passed: u32,
}

impl FiveArtifactRecord {
    /// Compute canonical `record_sha256` (`SHA-256(concat(len64_le(f) || utf8(f)))`).
    #[must_use]
    pub fn compute_record_sha256(&self) -> String {
        let mut h = Sha256::new();
        let fields = [
            &self.ast_norm_sha256,
            &self.rust_src,
            &self.lean_src,
            &self.rattle_src,
            &self.pv_contract_yaml,
            &self.wasm_b64,
        ];
        for field in fields {
            h.update((field.len() as u64).to_le_bytes());
            h.update(field.as_bytes());
        }
        format!("{:x}", h.finalize())
    }

    /// Validate schema, split/fixture hygiene, AST digest, obligations, and canonical SHA-256.
    pub fn validate(&self) -> Result<(), String> {
        let (proved, total) = (self.obligations_proved, self.obligations_total);
        if self.schema_version != SCHEMA_VERSION {
            return Err(format!("unsupported schema_version: {}", self.schema_version));
        }
        if !matches!(self.split.as_str(), "train" | "dev" | "fixture") {
            return Err(format!("disallowed split (anti-leakage): {}", self.split));
        }
        if self.synthetic_fixture != (self.split == "fixture") {
            return Err(format!("synthetic_fixture inconsistent with split: {}", self.split));
        }
        let hex_ok = self.ast_norm_sha256.len() == 64
            && self
                .ast_norm_sha256
                .bytes()
                .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase());
        if !hex_ok {
            return Err(format!("invalid ast_norm_sha256: {}", self.ast_norm_sha256));
        }
        if proved > total {
            return Err(format!("invalid obligations: proved ({proved}) > total ({total})"));
        }
        if self.lean_status == "proved" && proved != total {
            return Err(format!("lean_status=proved requires proved == total ({proved}/{total})"));
        }
        let expected = self.compute_record_sha256();
        if self.record_sha256 != expected {
            return Err(format!(
                "record_sha256 mismatch: expected {expected}, got {}",
                self.record_sha256
            ));
        }
        Ok(())
    }
}

/// Trust-tier filter for selecting records from a `FiveArtifactDataset`.
#[derive(Debug, Clone, Default)]
pub struct TrustTierFilter {
    /// Require `lean_status == "proved"`.
    pub require_lean_proved: bool,
    /// Require `rattle_status` in `{"memory-safe-proved", "contract-proved"}`.
    pub require_rattle_proved: bool,
    /// Exclude `synthetic_fixture == true` rows (mandatory for production training).
    pub exclude_synthetic: bool,
    /// Minimum hidden inputs passed (default `0`; set `>= 8` for self-play training).
    pub min_hidden_inputs: u32,
}

/// Content-addressed, deduplicated dataset of `ruchy-five-artifact-v1` records.
#[derive(Debug, Clone, Default)]
pub struct FiveArtifactDataset {
    records: Vec<FiveArtifactRecord>,
}

impl FiveArtifactDataset {
    /// Parse and validate a `ruchy-five-artifact-v1` JSONL payload, deduplicating
    /// by either `record_sha256` or `ast_norm_sha256` in deterministic order.
    pub fn from_jsonl(jsonl: &str) -> Result<Self, String> {
        let mut records = Vec::new();
        let mut seen_rec = HashSet::new();
        let mut seen_ast = HashSet::new();
        for (idx, line) in jsonl.lines().enumerate() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let rec: FiveArtifactRecord = serde_json::from_str(trimmed)
                .map_err(|e| format!("line {}: invalid JSON: {e}", idx + 1))?;
            rec.validate().map_err(|e| format!("line {}: {e}", idx + 1))?;
            if !seen_rec.contains(&rec.record_sha256) && !seen_ast.contains(&rec.ast_norm_sha256) {
                seen_rec.insert(rec.record_sha256.clone());
                seen_ast.insert(rec.ast_norm_sha256.clone());
                records.push(rec);
            }
        }
        if records.is_empty() {
            return Err("empty FiveArtifactDataset (anti-vacuity)".to_string());
        }
        Ok(Self { records })
    }

    /// Return all deduplicated records.
    #[must_use]
    pub fn records(&self) -> &[FiveArtifactRecord] {
        &self.records
    }

    /// Number of deduplicated records.
    #[must_use]
    pub fn len(&self) -> usize {
        self.records.len()
    }

    /// True if the dataset contains no records.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    /// Filter records by trust tier.
    #[must_use]
    pub fn filter(&self, f: &TrustTierFilter) -> Vec<&FiveArtifactRecord> {
        let rattle_ok = |s: &str| matches!(s, "memory-safe-proved" | "contract-proved");
        self.records
            .iter()
            .filter(|r| {
                (!f.require_lean_proved || r.lean_status == "proved")
                    && (!f.require_rattle_proved || rattle_ok(&r.rattle_status))
                    && (!f.exclude_synthetic || !r.synthetic_fixture)
                    && r.hidden_inputs_passed >= f.min_hidden_inputs
            })
            .collect()
    }

    /// Count genuine non-synthetic novel `"train"` self-play records (`origin == "self_play_novel"`).
    #[must_use]
    pub fn novel_self_play_count(&self) -> usize {
        self.records
            .iter()
            .filter(|r| !r.synthetic_fixture && r.split == "train" && r.origin == "self_play_novel")
            .count()
    }

    /// Check whether the dataset meets the production `aprender-train` floor (`>= 50` novel records).
    #[must_use]
    pub fn ready_for_production_training(&self) -> bool {
        self.novel_self_play_count() >= MIN_PRODUCTION_NOVEL_RECORDS
    }
}

#[cfg(test)]
#[path = "five_artifact_tests.rs"]
mod tests;
