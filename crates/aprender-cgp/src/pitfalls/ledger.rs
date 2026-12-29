//! Disproven-optimization ledger loader and flag/proposal checker.
//!
//! Parses YAML matching the `contracts/disproven-optimizations-v1.yaml` schema
//! so `cgp doctor` can flag previously falsified tuning flags and proposals.

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Top-level disproven-optimization ledger.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DisprovenLedger {
    #[serde(default)]
    pub version: String,
    #[serde(default)]
    pub entries: Vec<DisprovenEntry>,
}

/// A single disproven optimization record.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DisprovenEntry {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub flags: Vec<String>,
    #[serde(default)]
    pub keywords: Vec<String>,
    #[serde(default)]
    pub hardware: Vec<String>,
    #[serde(default)]
    pub measured_impact: String,
    #[serde(default)]
    pub rationale: String,
    #[serde(default)]
    pub alternative: Option<String>,
}

impl DisprovenLedger {
    /// Parse a ledger from YAML text.
    pub fn from_yaml(yaml: &str) -> Result<Self> {
        serde_saphyr::from_str_with_options(
            yaml,
            serde_saphyr::options! {
                strict_booleans: true,
                merge_keys: serde_saphyr::MergeKeyPolicy::AsOrdinary,
                emit_comments: false,
                reject_non_finite_typeless_float: false
            },
        )
        .context("failed to parse disproven-optimizations YAML")
    }

    /// Load a ledger from disk.
    pub fn from_path(path: &Path) -> Result<Self> {
        let content = std::fs::read_to_string(path)
            .with_context(|| format!("failed to read ledger {}", path.display()))?;
        Self::from_yaml(&content)
    }

    /// Return entries whose registered flags match `flag` (case-insensitive,
    /// normalizing leading dashes and `_` vs `-`).
    pub fn check_flag(&self, flag: &str) -> Vec<&DisprovenEntry> {
        let needle = normalize_flag(flag);
        if needle.is_empty() {
            return Vec::new();
        }
        self.entries
            .iter()
            .filter(|e| e.flags.iter().any(|f| normalize_flag(f) == needle))
            .collect()
    }

    /// Return entries matching a free-text optimization proposal by flag,
    /// keyword, or entry name (case-insensitive).
    pub fn check_proposal(&self, proposal: &str) -> Vec<&DisprovenEntry> {
        let lower = proposal.to_ascii_lowercase();
        if lower.trim().is_empty() {
            return Vec::new();
        }
        let norm_prop = normalize_flag(&lower);
        self.entries
            .iter()
            .filter(|e| {
                lower.contains(&e.name.to_ascii_lowercase())
                    || e.keywords
                        .iter()
                        .any(|k| !k.is_empty() && lower.contains(&k.to_ascii_lowercase()))
                    || e.flags.iter().any(|f| {
                        let nf = normalize_flag(f);
                        !nf.is_empty()
                            && (lower.contains(&f.to_ascii_lowercase()) || norm_prop.contains(&nf))
                    })
            })
            .collect()
    }
}

fn normalize_flag(raw: &str) -> String {
    raw.trim()
        .trim_start_matches('-')
        .split('=')
        .next()
        .unwrap_or("")
        .to_ascii_lowercase()
        .replace('_', "-")
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE_YAML: &str = r#"
version: "1.0"
entries:
  - id: DISP-001
    name: "Force FP32 KV cache on bandwidth-bound decode"
    flags: ["--kv-cache-f32", "--no-kv-quant"]
    keywords: ["fp32 kv", "unquantized kv"]
    hardware: ["discrete-gpu", "uma"]
    measured_impact: "-38% decode tok/s"
    rationale: "Doubles KV cache DRAM traffic during memory-bound decode."
    alternative: "Use Q8_0 or FP16 KV cache."
  - id: DISP-002
    name: "Oversubscribe CPU threads beyond physical cores"
    flags: ["--threads=hyperthread-max"]
    keywords: ["hyperthreading", "smt oversubscribe"]
    hardware: ["x86_64"]
    measured_impact: "-14% GEMV throughput"
    rationale: "SMT siblings contend on L1/L2 and AVX-512 execution ports."
"#;

    #[test]
    fn test_check_flag_normalizes_dashes_and_underscores() {
        let ledger = DisprovenLedger::from_yaml(SAMPLE_YAML).unwrap();
        assert_eq!(ledger.entries.len(), 2);
        let hits = ledger.check_flag("kv_cache_f32=1");
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].id, "DISP-001");
        assert!(ledger.check_flag("--unknown-flag").is_empty());
    }

    #[test]
    fn test_check_proposal_matches_keywords_and_flags() {
        let ledger = DisprovenLedger::from_yaml(SAMPLE_YAML).unwrap();
        let hits = ledger.check_proposal("Try enabling hyperthreading for GEMV");
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].id, "DISP-002");

        let hits2 = ledger.check_proposal("Set --no-kv-quant for higher accuracy");
        assert_eq!(hits2.len(), 1);
        assert_eq!(hits2[0].id, "DISP-001");
    }

    #[test]
    fn test_invalid_yaml_errors() {
        assert!(DisprovenLedger::from_yaml(":::not valid yaml::: [").is_err());
    }
}
