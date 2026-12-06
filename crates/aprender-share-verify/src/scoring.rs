use std::collections::BTreeMap;
use std::fmt::Write as _;

use serde::{Deserialize, Serialize};

use crate::manifest::{sha256_hex, to_canonical_json_bytes};

/// Ordered hard-fail Jidoka verification gates (`G1`–`G5`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum GateId {
    G1PvContract,
    G2ShaclGraph,
    G3WasmNotebookZeroJs,
    G4ArtifactIntegrity,
    G5QualityAndCoverage,
}

impl GateId {
    #[must_use]
    pub const fn code(self) -> &'static str {
        match self {
            Self::G1PvContract => "G1",
            Self::G2ShaclGraph => "G2",
            Self::G3WasmNotebookZeroJs => "G3",
            Self::G4ArtifactIntegrity => "G4",
            Self::G5QualityAndCoverage => "G5",
        }
    }

    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::G1PvContract => "pv-contract",
            Self::G2ShaclGraph => "shacl-graph",
            Self::G3WasmNotebookZeroJs => "wasm-notebook-zerojs",
            Self::G4ArtifactIntegrity => "artifact-integrity",
            Self::G5QualityAndCoverage => "quality-and-coverage",
        }
    }
}

/// Deterministic pass/fail outcome of a single Jidoka gate.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GateRecord {
    pub id: GateId,
    pub code: String,
    pub name: String,
    pub passed: bool,
    pub findings: Vec<String>,
}

impl GateRecord {
    #[must_use]
    pub fn pass(id: GateId) -> Self {
        Self {
            id,
            code: id.code().to_string(),
            name: id.name().to_string(),
            passed: true,
            findings: Vec::new(),
        }
    }

    #[must_use]
    pub fn fail(id: GateId, mut findings: Vec<String>) -> Self {
        findings.sort();
        Self {
            id,
            code: id.code().to_string(),
            name: id.name().to_string(),
            passed: false,
            findings,
        }
    }
}

/// 5-pillar direct-evidence integer score breakdown (`0..=100`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScoreBreakdown {
    pub pv_shacl: u8,
    pub runtime_safety: u8,
    pub coverage: u8,
    pub size_budget: u8,
    pub shareability: u8,
    pub total: u8,
}

impl ScoreBreakdown {
    #[must_use]
    pub fn zero() -> Self {
        Self {
            pv_shacl: 0,
            runtime_safety: 0,
            coverage: 0,
            size_budget: 0,
            shareability: 0,
            total: 0,
        }
    }

    #[must_use]
    pub fn as_btreemap(self) -> BTreeMap<String, u8> {
        BTreeMap::from([
            ("coverage".to_string(), self.coverage),
            ("pv_shacl".to_string(), self.pv_shacl),
            ("runtime_safety".to_string(), self.runtime_safety),
            ("shareability".to_string(), self.shareability),
            ("size_budget".to_string(), self.size_budget),
        ])
    }
}

/// Final letter grade derived strictly from `ScoreBreakdown` + Jidoka gate state + LCOV verification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Grade {
    #[serde(rename = "A+")]
    APlus,
    A,
    B,
    C,
    D,
    F,
}

impl Grade {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::APlus => "A+",
            Self::A => "A",
            Self::B => "B",
            Self::C => "C",
            Self::D => "D",
            Self::F => "F",
        }
    }

    /// Derive grade from `score`, requiring `comply_passed` and preventing `A+` without verified LCOV.
    #[must_use]
    pub const fn from_score(score: u8, comply_passed: bool, coverage_verified: bool) -> Self {
        if !comply_passed {
            return Self::F;
        }
        if score >= 95 && coverage_verified {
            Self::APlus
        } else if score >= 90 {
            Self::A
        } else if score >= 80 {
            Self::B
        } else if score >= 70 {
            Self::C
        } else if score >= 60 {
            Self::D
        } else {
            Self::F
        }
    }
}

/// Deterministic JSON attestation with canonical `attestation_sha256` computed over its own pre-image.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Attestation {
    pub schema: String,
    pub slug: String,
    pub kind: String,
    pub version: String,
    pub rev: String,
    pub comply: String,
    pub grade: Grade,
    pub score: u8,
    pub proof_tier: String,
    pub coverage_verified: bool,
    pub coverage_percent_x100: Option<u64>,
    pub measured_gzip_bytes: u64,
    pub max_gzip_bytes: u64,
    pub rubric: BTreeMap<String, u8>,
    pub gates: Vec<GateRecord>,
    pub assets: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attestation_sha256: Option<String>,
}

impl Attestation {
    /// Compute canonical JSON pre-image SHA-256 (with `attestation_sha256: None`) and populate it.
    ///
    /// # Errors
    ///
    /// Returns `Err` if canonical JSON encoding fails.
    pub fn try_seal(mut self) -> Result<Self, String> {
        self.attestation_sha256 = None;
        let preimage = to_canonical_json_bytes(&self)?;
        self.attestation_sha256 = Some(sha256_hex(&preimage));
        Ok(self)
    }

    /// Pretty deterministic JSON string ready to write to `attestation.json`.
    #[must_use]
    pub fn to_json_pretty(&self) -> String {
        serde_json::to_string_pretty(self).unwrap_or_default()
    }
}

/// Verify that `attestation.json` contains a matching canonical `attestation_sha256`.
///
/// # Errors
///
/// Returns `Err` on malformed JSON, unknown fields, canonicalization errors, or missing `attestation_sha256`.
pub fn verify_attestation_digest(json_text: &str) -> Result<bool, String> {
    let mut parsed: Attestation =
        serde_json::from_str(json_text).map_err(|e| format!("invalid attestation JSON: {e}"))?;
    let Some(recorded) = parsed.attestation_sha256.take() else {
        return Err("attestation missing `attestation_sha256`".to_string());
    };
    let preimage = to_canonical_json_bytes(&parsed)?;
    Ok(sha256_hex(&preimage) == recorded)
}

/// Compute gzip size budget margin score (`0..=15`).
#[must_use]
pub fn score_size_budget(measured: u64, max_budget: u64, g4_passed: bool) -> u8 {
    if !g4_passed || max_budget == 0 || measured > max_budget {
        return 0;
    }
    let headroom_pct = ((max_budget - measured).saturating_mul(100)) / max_budget;
    if headroom_pct >= 10 {
        15
    } else {
        10 + u8::try_from(headroom_pct / 2).unwrap_or(4)
    }
}

#[derive(Serialize)]
struct SarifReport<'a> {
    version: &'static str,
    #[serde(rename = "$schema")]
    schema: &'static str,
    runs: Vec<SarifRun<'a>>,
}

#[derive(Serialize)]
struct SarifRun<'a> {
    tool: SarifTool,
    results: Vec<SarifResult<'a>>,
}

#[derive(Serialize)]
struct SarifTool {
    driver: SarifDriver,
}

#[derive(Serialize)]
struct SarifDriver {
    name: &'static str,
    #[serde(rename = "informationUri")]
    information_uri: &'static str,
}

#[derive(Serialize)]
struct SarifResult<'a> {
    #[serde(rename = "ruleId")]
    rule_id: &'a str,
    level: &'static str,
    message: SarifText<'a>,
    locations: Vec<SarifLocation>,
}

#[derive(Serialize)]
struct SarifText<'a> {
    text: &'a str,
}

#[derive(Serialize)]
struct SarifLocation {
    #[serde(rename = "physicalLocation")]
    physical_location: SarifPhysicalLocation,
}

#[derive(Serialize)]
struct SarifPhysicalLocation {
    #[serde(rename = "artifactLocation")]
    artifact_location: SarifArtifactLocation,
}

#[derive(Serialize)]
struct SarifArtifactLocation {
    uri: &'static str,
}

/// Full end-to-end compliance and rubric report returned by [`crate::verify::verify_bundle`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ComplianceReport {
    pub slug: String,
    pub comply_passed: bool,
    pub grade: Grade,
    pub score: u8,
    pub proof_tier: String,
    pub strict: bool,
    pub coverage_verified: bool,
    pub coverage_percent_x100: Option<u64>,
    pub rubric: ScoreBreakdown,
    pub gates: Vec<GateRecord>,
    pub attestation: Option<Attestation>,
}

impl ComplianceReport {
    /// Human-readable compliance and rubric table.
    #[must_use]
    pub fn format_table(&self) -> String {
        let mut out = String::new();
        let status = if self.comply_passed { "PASS" } else { "FAIL" };
        let _ = writeln!(
            out,
            "COMPLY: {status} | slug={} | grade={} | score={}/100 | tier={} | coverage_verified={}",
            self.slug,
            self.grade.as_str(),
            self.score,
            self.proof_tier,
            self.coverage_verified
        );
        for g in &self.gates {
            let gs = if g.passed { "PASS" } else { "FAIL" };
            let _ = writeln!(out, "  {} ({}): {}", g.code, g.name, gs);
            for msg in &g.findings {
                let _ = writeln!(out, "    - {msg}");
            }
        }
        out
    }

    /// SARIF v2.1.0 JSON report mapping every failing gate finding cleanly.
    #[must_use]
    pub fn format_sarif(&self) -> String {
        let mut results = Vec::new();
        for g in &self.gates {
            for msg in &g.findings {
                results.push(SarifResult {
                    rule_id: &g.code,
                    level: "error",
                    message: SarifText { text: msg },
                    locations: vec![SarifLocation {
                        physical_location: SarifPhysicalLocation {
                            artifact_location: SarifArtifactLocation { uri: "VERIFY.toml" },
                        },
                    }],
                });
            }
        }
        let sarif = SarifReport {
            version: "2.1.0",
            schema: "https://json.schemastore.org/sarif-2.1.0.json",
            runs: vec![SarifRun {
                tool: SarifTool {
                    driver: SarifDriver {
                        name: "aprender-share-verify",
                        information_uri: "https://github.com/paiml/aprender",
                    },
                },
                results,
            }],
        };
        serde_json::to_string_pretty(&sarif).unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grade_caps_at_a_without_verified_coverage_and_attestation_digest_round_trips() {
        assert_eq!(Grade::from_score(100, false, true), Grade::F);
        assert_eq!(Grade::from_score(95, true, true), Grade::APlus);
        assert_eq!(Grade::from_score(95, true, false), Grade::A);
        assert_eq!(Grade::from_score(90, true, false), Grade::A);
        assert_eq!(Grade::from_score(80, true, false), Grade::B);
        assert_eq!(Grade::from_score(70, true, false), Grade::C);
        assert_eq!(Grade::from_score(60, true, false), Grade::D);
        assert_eq!(Grade::from_score(59, true, true), Grade::F);
        assert_eq!(
            [
                Grade::APlus.as_str(),
                Grade::A.as_str(),
                Grade::B.as_str(),
                Grade::C.as_str(),
                Grade::D.as_str(),
                Grade::F.as_str(),
            ],
            ["A+", "A", "B", "C", "D", "F"]
        );

        assert_eq!(score_size_budget(50, 100, true), 15);
        assert_eq!(score_size_budget(96, 100, true), 12);
        assert_eq!(score_size_budget(101, 100, true), 0);

        let att = Attestation {
            schema: "apr-share-attestation/v1".to_string(),
            slug: "demo".to_string(),
            kind: "wasm".to_string(),
            version: "1.0.0".to_string(),
            rev: "0".repeat(40),
            comply: "PASS".to_string(),
            grade: Grade::APlus,
            score: 100,
            proof_tier: "L3".to_string(),
            coverage_verified: true,
            coverage_percent_x100: Some(10_000),
            measured_gzip_bytes: 50,
            max_gzip_bytes: 100,
            rubric: ScoreBreakdown::zero().as_btreemap(),
            gates: vec![GateRecord::pass(GateId::G1PvContract)],
            assets: BTreeMap::from([("a.wasm".to_string(), "1".repeat(64))]),
            attestation_sha256: None,
        }
        .try_seal()
        .expect("seal");

        let json = att.to_json_pretty();
        assert!(verify_attestation_digest(&json).expect("verify"));
        let tampered = json.replace("\"score\": 100", "\"score\": 99");
        assert!(!verify_attestation_digest(&tampered).expect("tampered"));
        assert!(verify_attestation_digest("{").is_err());
        let mut unsealed = att;
        unsealed.attestation_sha256 = None;
        let no_sha = unsealed.to_json_pretty();
        assert!(verify_attestation_digest(&no_sha).is_err());
        let extra_field = json.replace("\"schema\":", "\"injected\": 1,\n  \"schema\":");
        assert!(verify_attestation_digest(&extra_field).is_err());

        let fail_rep = ComplianceReport {
            slug: "bad".to_string(),
            comply_passed: false,
            grade: Grade::F,
            score: 0,
            proof_tier: "L1".to_string(),
            strict: false,
            coverage_verified: false,
            coverage_percent_x100: None,
            rubric: ScoreBreakdown::zero(),
            gates: vec![GateRecord::fail(
                GateId::G1PvContract,
                vec!["err".to_string()],
            )],
            attestation: None,
        };
        assert!(fail_rep.format_table().contains("err"));
        assert!(fail_rep.format_sarif().contains("\"ruleId\": \"G1\""));
    }
}
