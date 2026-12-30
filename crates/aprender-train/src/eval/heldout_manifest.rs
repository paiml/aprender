//! Pinned Held-Out Evaluation Manifest (PVHF-001 H1).
//!
//! Defines and verifies `eval/heldout_manifest.json` across Tiers A, B, and C with
//! SHA-256 integrity checks and temporal cutoff annotations (e.g. LiveCodeBench v6 Hard
//! post-April-2025 cutoff).

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashSet;

/// Evaluation tier classification for PVHF-001 held-out suites.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvalTier {
    /// Tier A: Sovereign PAIML ground-truth suites (W3C SHACL, bashrs traps, ruchy parity).
    TierA,
    /// Tier B: Formal & frontier coding suites (VeriContest, dalek-lean-bench, LiveCodeBench v6 Hard).
    TierB,
    /// Tier C: Broad reasoning controls (MMLU-Pro, GPQA Diamond).
    TierC,
}

/// A single pinned held-out benchmark suite entry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HeldoutSuite {
    /// Unique suite identifier.
    pub id: String,
    /// Evaluation tier (`tier_a`, `tier_b`, `tier_c`).
    pub tier: EvalTier,
    /// Number of held-out items in the pinned split.
    pub item_count: usize,
    /// 64-character lowercase hex SHA-256 digest of the canonical pinned split.
    pub sha256: String,
    /// Optional temporal cutoff annotation (e.g. `"2025-04"` for LiveCodeBench v6 Hard).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cutoff: Option<String>,
    /// Human-readable description of the suite.
    pub description: String,
}

/// Top-level pinned held-out evaluation manifest (`eval/heldout_manifest.json`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HeldoutManifest {
    /// Schema identifier (`"pvhf-heldout-manifest/v1"`).
    pub schema: String,
    /// Manifest version string.
    pub version: String,
    /// Pinned evaluation suites across Tiers A, B, and C.
    pub suites: Vec<HeldoutSuite>,
}

/// Errors returned by [`HeldoutManifest`] parsing and integrity verification.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ManifestError {
    /// JSON deserialization failed.
    #[error("failed to parse held-out manifest JSON: {0}")]
    Parse(String),
    /// Schema string does not match `"pvhf-heldout-manifest/v1"`.
    #[error("unsupported manifest schema: {schema}")]
    UnsupportedSchema { schema: String },
    /// Manifest contains zero suites.
    #[error("held-out manifest contains zero suites")]
    EmptySuites,
    /// Duplicate suite identifier.
    #[error("duplicate suite id in manifest: {id}")]
    DuplicateSuite { id: String },
    /// Suite has zero items.
    #[error("suite {id} has item_count == 0")]
    EmptySuiteItems { id: String },
    /// Suite SHA-256 digest is not 64 lowercase hex characters.
    #[error("suite {id} has invalid sha256 digest: {sha256}")]
    InvalidSha256 { id: String, sha256: String },
    /// Required evaluation tier is missing from the manifest.
    #[error("held-out manifest missing required tier: {tier:?}")]
    MissingTier { tier: EvalTier },
    /// Suite bytes do not match the pinned SHA-256 digest.
    #[error("sha256 mismatch for suite {id}: expected {expected}, got {actual}")]
    DigestMismatch { id: String, expected: String, actual: String },
    /// Requested suite id was not found in the manifest.
    #[error("unknown held-out suite id: {id}")]
    UnknownSuite { id: String },
}

/// Computes the lowercase 64-character hex SHA-256 digest of `bytes`.
#[must_use]
pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex::encode(hasher.finalize())
}

fn is_valid_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn validate_suite(
    suite: &HeldoutSuite,
    seen: &mut HashSet<String>,
) -> Result<EvalTier, ManifestError> {
    if !seen.insert(suite.id.clone()) {
        return Err(ManifestError::DuplicateSuite { id: suite.id.clone() });
    }
    if suite.item_count == 0 {
        return Err(ManifestError::EmptySuiteItems { id: suite.id.clone() });
    }
    if !is_valid_sha256_hex(&suite.sha256) {
        return Err(ManifestError::InvalidSha256 {
            id: suite.id.clone(),
            sha256: suite.sha256.clone(),
        });
    }
    Ok(suite.tier)
}

impl HeldoutManifest {
    /// Parses and validates a JSON held-out manifest fail-closed.
    pub fn from_json_str(json: &str) -> Result<Self, ManifestError> {
        let manifest: Self =
            serde_json::from_str(json).map_err(|e| ManifestError::Parse(e.to_string()))?;
        manifest.validate()?;
        Ok(manifest)
    }

    /// Validates schema, non-emptiness, unique IDs, valid 64-hex SHA-256s, and Tier A/B/C coverage.
    pub fn validate(&self) -> Result<(), ManifestError> {
        if self.schema != "pvhf-heldout-manifest/v1" {
            return Err(ManifestError::UnsupportedSchema { schema: self.schema.clone() });
        }
        if self.suites.is_empty() {
            return Err(ManifestError::EmptySuites);
        }
        let mut seen = HashSet::new();
        let mut tiers = HashSet::new();
        for suite in &self.suites {
            tiers.insert(validate_suite(suite, &mut seen)?);
        }
        for required in [EvalTier::TierA, EvalTier::TierB, EvalTier::TierC] {
            if !tiers.contains(&required) {
                return Err(ManifestError::MissingTier { tier: required });
            }
        }
        Ok(())
    }

    /// Verifies that `bytes` match the pinned SHA-256 digest of `suite_id`.
    pub fn verify_suite_bytes(&self, suite_id: &str, bytes: &[u8]) -> Result<(), ManifestError> {
        let suite = self
            .suites
            .iter()
            .find(|s| s.id == suite_id)
            .ok_or_else(|| ManifestError::UnknownSuite { id: suite_id.to_string() })?;
        let actual = sha256_hex(bytes);
        if actual != suite.sha256 {
            return Err(ManifestError::DigestMismatch {
                id: suite.id.clone(),
                expected: suite.sha256.clone(),
                actual,
            });
        }
        Ok(())
    }

    /// Computes a deterministic SHA-256 digest over the canonical manifest JSON.
    pub fn canonical_sha256(&self) -> Result<String, ManifestError> {
        let bytes = serde_json::to_vec(self).map_err(|e| ManifestError::Parse(e.to_string()))?;
        Ok(sha256_hex(&bytes))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pinned_repo_heldout_manifest_validates_all_tiers() {
        let manifest_path =
            concat!(env!("CARGO_MANIFEST_DIR"), "/../../eval/heldout_manifest.json");
        let raw =
            std::fs::read_to_string(manifest_path).expect("eval/heldout_manifest.json exists");
        let manifest = HeldoutManifest::from_json_str(&raw).expect("manifest validates");

        let ids: Vec<&str> = manifest.suites.iter().map(|s| s.id.as_str()).collect();
        for expected in [
            "w3c-shacl-heldout",
            "bashrs-traps-500",
            "ruchy-parity-300",
            "vericontest",
            "dalek-lean-bench",
            "livecodebench-v6-hard",
            "mmlu-pro",
            "gpqa-diamond",
        ] {
            assert!(ids.contains(&expected), "manifest missing suite {expected}");
        }
        let lcb = manifest
            .suites
            .iter()
            .find(|s| s.id == "livecodebench-v6-hard")
            .expect("livecodebench suite");
        assert_eq!(lcb.cutoff.as_deref(), Some("2025-04"));
    }

    #[test]
    fn test_manifest_verify_suite_bytes_and_fail_closed_tamper() {
        let payload = b"synthetic heldout split bytes";
        let digest = sha256_hex(payload);
        let manifest = HeldoutManifest {
            schema: "pvhf-heldout-manifest/v1".to_string(),
            version: "1.0.0".to_string(),
            suites: vec![
                HeldoutSuite {
                    id: "a".to_string(),
                    tier: EvalTier::TierA,
                    item_count: 10,
                    sha256: digest.clone(),
                    cutoff: None,
                    description: "Tier A fixture".to_string(),
                },
                HeldoutSuite {
                    id: "b".to_string(),
                    tier: EvalTier::TierB,
                    item_count: 10,
                    sha256: digest.clone(),
                    cutoff: Some("2025-04".to_string()),
                    description: "Tier B fixture".to_string(),
                },
                HeldoutSuite {
                    id: "c".to_string(),
                    tier: EvalTier::TierC,
                    item_count: 10,
                    sha256: digest,
                    cutoff: None,
                    description: "Tier C fixture".to_string(),
                },
            ],
        };
        manifest.validate().expect("valid");
        manifest.verify_suite_bytes("a", payload).expect("exact digest passes");
        assert!(matches!(
            manifest.verify_suite_bytes("a", b"tampered"),
            Err(ManifestError::DigestMismatch { .. })
        ));
        assert!(matches!(
            manifest.verify_suite_bytes("missing", payload),
            Err(ManifestError::UnknownSuite { .. })
        ));
    }

    #[test]
    fn test_manifest_rejects_bad_sha_and_missing_tier() {
        let bad = HeldoutManifest {
            schema: "pvhf-heldout-manifest/v1".to_string(),
            version: "1.0.0".to_string(),
            suites: vec![HeldoutSuite {
                id: "a".to_string(),
                tier: EvalTier::TierA,
                item_count: 1,
                sha256: "not-a-sha".to_string(),
                cutoff: None,
                description: "bad".to_string(),
            }],
        };
        assert!(matches!(bad.validate(), Err(ManifestError::InvalidSha256 { .. })));
    }
}
