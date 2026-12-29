//! Hardware and runtime pitfall detection for `cgp doctor`.
//!
//! Pure-Rust probes over sysfs, procfs, `nvidia-smi`, and `sysctl` with zero
//! C dependencies and graceful degradation when tools or GPUs are absent
//! (`FALSIFY-CGP-012`).

pub mod amd;
pub mod apple;
pub mod ledger;
pub mod linux;
pub mod nvidia;

use serde::{Deserialize, Serialize};

/// Severity classification for a detected hardware or configuration pitfall.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Severity {
    Ok,
    Warn,
    Critical,
}

impl std::fmt::Display for Severity {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Severity::Ok => write!(f, "OK"),
            Severity::Warn => write!(f, "WARN"),
            Severity::Critical => write!(f, "CRITICAL"),
        }
    }
}

/// A single pitfall finding emitted by a platform probe.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PitfallFinding {
    pub id: String,
    pub severity: Severity,
    pub category: String,
    pub summary: String,
    pub remediation: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub measured_value: Option<String>,
}

impl PitfallFinding {
    /// Construct a new finding.
    pub fn new(
        id: impl Into<String>,
        severity: Severity,
        category: impl Into<String>,
        summary: impl Into<String>,
        remediation: impl Into<String>,
        measured_value: Option<String>,
    ) -> Self {
        Self {
            id: id.into(),
            severity,
            category: category.into(),
            summary: summary.into(),
            remediation: remediation.into(),
            measured_value,
        }
    }
}

/// Run all platform pitfall probes gracefully (non-panicking, fast).
pub fn run_all_checks() -> Vec<PitfallFinding> {
    let mut findings = Vec::new();
    findings.extend(linux::collect());
    findings.extend(nvidia::collect());
    findings.extend(amd::collect());
    findings.extend(apple::collect());
    findings
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_severity_ordering_and_serde() {
        assert!(Severity::Ok < Severity::Warn);
        assert!(Severity::Warn < Severity::Critical);
        assert_eq!(serde_json::to_string(&Severity::Warn).unwrap(), "\"warn\"");
    }

    #[test]
    fn test_run_all_checks_graceful() {
        let findings = run_all_checks();
        for f in &findings {
            assert!(!f.id.is_empty());
            assert!(!f.summary.is_empty());
        }
    }
}
