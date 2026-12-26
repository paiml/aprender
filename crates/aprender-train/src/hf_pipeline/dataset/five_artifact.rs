//! Five-Artifact Verified Record Dataset (`ruchy-five-artifact-v1`, APR-AUDIT-03, #9636).
//!
//! Parses content-addressed JSONL shards containing verified 5-artifact bundles
//! (`.ruchy`, `.rs`, `.lean`, `.rt`, `.contract.yaml`, plus Direct WASM) with
//! strict SHA-256 verification, deduplication, and trust-tier filtering.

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
    /// Compute canonical `record_sha256`: `SHA-256(concat(len64_le(f) || utf8(f)))`
    /// over `[ast_norm_sha256, rust_src, lean_src, rattle_src, pv_contract_yaml, wasm_b64]`.
    #[must_use]
    pub fn compute_record_sha256(&self) -> String {
        let mut h = Sha256::new();
        for field in [
            &self.ast_norm_sha256,
            &self.rust_src,
            &self.lean_src,
            &self.rattle_src,
            &self.pv_contract_yaml,
            &self.wasm_b64,
        ] {
            h.update((field.len() as u64).to_le_bytes());
            h.update(field.as_bytes());
        }
        format!("{:x}", h.finalize())
    }

    /// Validate schema version, obligation bounds, split hygiene, and canonical SHA-256.
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != SCHEMA_VERSION {
            return Err(format!(
                "unsupported schema_version: expected {SCHEMA_VERSION}, got {}",
                self.schema_version
            ));
        }
        if !matches!(self.split.as_str(), "train" | "dev" | "fixture") {
            return Err(format!("disallowed split (anti-leakage): {}", self.split));
        }
        if self.obligations_proved > self.obligations_total {
            return Err(format!(
                "invalid obligations: proved ({}) > total ({})",
                self.obligations_proved, self.obligations_total
            ));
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
    /// by `(record_sha256, ast_norm_sha256)` in deterministic order.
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
            if seen_rec.insert(rec.record_sha256.clone())
                && seen_ast.insert(rec.ast_norm_sha256.clone())
            {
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
        self.records
            .iter()
            .filter(|r| {
                (!f.require_lean_proved || r.lean_status == "proved")
                    && (!f.require_rattle_proved
                        || matches!(
                            r.rattle_status.as_str(),
                            "memory-safe-proved" | "contract-proved"
                        ))
                    && (!f.exclude_synthetic || !r.synthetic_fixture)
                    && r.hidden_inputs_passed >= f.min_hidden_inputs
            })
            .collect()
    }

    /// Count genuine non-synthetic novel self-play records (`origin == "self_play_novel"`).
    #[must_use]
    pub fn novel_self_play_count(&self) -> usize {
        self.records
            .iter()
            .filter(|r| !r.synthetic_fixture && r.origin == "self_play_novel")
            .count()
    }

    /// Check whether the dataset meets the production `aprender-train` floor (`>= 50` novel records).
    #[must_use]
    pub fn ready_for_production_training(&self) -> bool {
        self.novel_self_play_count() >= MIN_PRODUCTION_NOVEL_RECORDS
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_record(
        ast_hex: &str,
        lean_status: &str,
        rattle_status: &str,
        synthetic: bool,
    ) -> FiveArtifactRecord {
        let mut r = FiveArtifactRecord {
            schema_version: SCHEMA_VERSION.to_string(),
            synthetic_fixture: synthetic,
            record_sha256: String::new(),
            ast_norm_sha256: ast_hex.to_string(),
            origin: if synthetic { "synthetic_fixture" } else { "self_play_novel" }.to_string(),
            split: if synthetic { "fixture" } else { "train" }.to_string(),
            source_skin: "ruchy".to_string(),
            ruchy_src: "def add(x: Int, y: Int) : Int := x + y".to_string(),
            rust_src: "pub fn add(x: i64, y: i64) -> i64 { x.wrapping_add(y) }".to_string(),
            lean_src: "theorem add_ok : True := trivial".to_string(),
            lean_status: lean_status.to_string(),
            obligations_total: 2,
            obligations_proved: if lean_status == "proved" { 2 } else { 0 },
            rattle_src: "#![dialect(Rust)]
fn main() -> u8 { 0 }"
                .to_string(),
            rattle_status: rattle_status.to_string(),
            pv_contract_yaml: "contract: add-v1
"
            .to_string(),
            wasm_b64: "AGFzbQEAAAA=".to_string(),
            wasm_size_bytes: 8,
            hidden_inputs_passed: 8,
        };
        r.record_sha256 = r.compute_record_sha256();
        r
    }

    #[test]
    fn falsify_five_artifact_001_parses_golden_and_filters_trust_tiers() {
        let r1 = sample_record(&"a".repeat(64), "proved", "memory-safe-proved", true);
        let r2 = sample_record(&"b".repeat(64), "unproved", "refused", true);
        let r3 = sample_record(&"c".repeat(64), "proved", "parsed", false);
        let jsonl = format!(
            "{}
{}
{}
{}
",
            serde_json::to_string(&r1).unwrap(),
            serde_json::to_string(&r1).unwrap(), // duplicate must be deduped
            serde_json::to_string(&r2).unwrap(),
            serde_json::to_string(&r3).unwrap(),
        );
        let ds = FiveArtifactDataset::from_jsonl(&jsonl).expect("parse valid jsonl");
        assert!(!ds.is_empty());
        assert_eq!(ds.records().len(), 3);
        assert_eq!(ds.len(), 3, "duplicate row must be deduplicated");
        assert_eq!(ds.novel_self_play_count(), 1);
        assert!(!ds.ready_for_production_training(), "1 < 50 must not pass production gate");

        let strict_proved = ds.filter(&TrustTierFilter {
            require_lean_proved: true,
            require_rattle_proved: true,
            exclude_synthetic: false,
            min_hidden_inputs: 8,
        });
        assert_eq!(strict_proved.len(), 1);
        assert_eq!(strict_proved[0].ast_norm_sha256, "a".repeat(64));

        let prod_only = ds.filter(&TrustTierFilter {
            require_lean_proved: true,
            require_rattle_proved: false,
            exclude_synthetic: true,
            min_hidden_inputs: 8,
        });
        assert_eq!(prod_only.len(), 1);
        assert_eq!(prod_only[0].ast_norm_sha256, "c".repeat(64));
    }

    #[test]
    fn falsify_five_artifact_002_rejects_tampered_sha_and_sealed_split_leakage() {
        let mut tampered = sample_record(&"d".repeat(64), "proved", "memory-safe-proved", false);
        tampered.rust_src.push_str(" // tampered");
        let err = FiveArtifactDataset::from_jsonl(&serde_json::to_string(&tampered).unwrap())
            .expect_err("tampered payload must fail SHA-256 verification");
        assert!(err.contains("record_sha256 mismatch"), "got: {err}");

        let mut leaked = sample_record(&"e".repeat(64), "proved", "memory-safe-proved", false);
        leaked.split = "sealed_test".to_string();
        leaked.record_sha256 = leaked.compute_record_sha256();
        let err2 = FiveArtifactDataset::from_jsonl(&serde_json::to_string(&leaked).unwrap())
            .expect_err("sealed_test split must be rejected for anti-leakage");
        assert!(err2.contains("disallowed split"), "got: {err2}");
    }

    #[test]
    fn falsify_five_artifact_003_matches_canonical_ruchy_fixture_sha256() {
        let row = r##"{"ast_norm_sha256": "3fa49221b77d41c77ce80e17c0d74e34b823f0c4af9d45b9e9121bb67fb06c1b", "hidden_inputs_passed": 10, "lean_src": "theorem add_ok : True := trivial", "lean_status": "proved", "obligations_proved": 2, "obligations_total": 2, "origin": "synthetic_fixture", "pv_contract_yaml": "contract: add-v1\nstatus: synthetic\n", "rattle_src": "#![dialect(Rust)]\nfn add(x: i64, y: i64) -> i64 { x + y }\nfn main() -> u8 { 0 }", "rattle_status": "memory-safe-proved", "record_sha256": "b8a270f893587ac28e4b3445ea904fac3c91cad156591c272ba9cbcf2bb4cf56", "ruchy_src": "def add(x: Int, y: Int) : Int := x + y", "rust_src": "pub fn add(x: i64, y: i64) -> i64 { x.wrapping_add(y) }", "schema_version": "ruchy-five-artifact-v1", "source_skin": "ruchy", "split": "fixture", "synthetic_fixture": true, "wasm_b64": "AGFzbQEAAAA=", "wasm_size_bytes": 8}"##;
        let ds = FiveArtifactDataset::from_jsonl(row)
            .expect("canonical ruchy-five-artifact-v1 row must verify bit-for-bit");
        assert_eq!(ds.len(), 1);
    }
}
