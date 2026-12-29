//! Privacy-scrubbed Roofline Bundle v1 (`apr-roofline-bundle-v1`) serializer
//! and anti-leak verifier.
//!
//! Ensures exported benchmark/fit bundles never leak hostnames, usernames, or
//! local home directory paths (`/home/`, `/Users/`, `C:\Users\`).

use crate::analysis::fit::CoupledCeiling;
use crate::analysis::placement::PlacementPlan;
use crate::metrics::energy::EnergySummary;
use crate::pitfalls::PitfallFinding;
use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};

/// Canonical schema identifier for v1 roofline bundles.
pub const ROOFLINE_BUNDLE_SCHEMA: &str = "apr-roofline-bundle-v1";

/// Privacy-safe roofline + placement + pitfall bundle for sharing and CI archiving.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RooflineBundleV1 {
    pub schema: String,
    pub hardware_class: String,
    pub model_architecture: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quant_bits: Option<f64>,
    pub coupled_ceiling: CoupledCeiling,
    pub placement: PlacementPlan,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub energy: Option<EnergySummary>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pitfalls: Vec<PitfallFinding>,
}

impl RooflineBundleV1 {
    /// Construct a new bundle stamped with [`ROOFLINE_BUNDLE_SCHEMA`].
    pub fn new(
        hardware_class: impl Into<String>,
        model_architecture: impl Into<String>,
        quant_bits: Option<f64>,
        coupled_ceiling: CoupledCeiling,
        placement: PlacementPlan,
        energy: Option<EnergySummary>,
        pitfalls: Vec<PitfallFinding>,
    ) -> Self {
        Self {
            schema: ROOFLINE_BUNDLE_SCHEMA.to_string(),
            hardware_class: hardware_class.into(),
            model_architecture: model_architecture.into(),
            quant_bits,
            coupled_ceiling,
            placement,
            energy,
            pitfalls,
        }
    }

    /// Serialize to pretty JSON and verify zero privacy leaks before returning.
    pub fn to_scrubbed_json(&self) -> Result<String> {
        if self.schema != ROOFLINE_BUNDLE_SCHEMA {
            bail!(
                "invalid bundle schema '{}': expected '{}'",
                self.schema,
                ROOFLINE_BUNDLE_SCHEMA
            );
        }
        let json =
            serde_json::to_string_pretty(self).context("failed to serialize RooflineBundleV1")?;
        validate_privacy(&json)?;
        Ok(json)
    }
}

/// Anti-leak verifier rejecting local user paths, OS usernames, and hostnames.
pub fn validate_privacy(payload: &str) -> Result<()> {
    let mut dynamic_tokens: Vec<String> = Vec::new();
    for var in ["USER", "LOGNAME", "USERNAME", "HOSTNAME"] {
        if let Ok(val) = std::env::var(var) {
            let trimmed = val.trim();
            if trimmed.len() >= 3 {
                dynamic_tokens.push(trimmed.to_string());
            }
        }
    }
    if let Ok(host) = std::fs::read_to_string("/etc/hostname") {
        let trimmed = host.trim();
        if trimmed.len() >= 3 {
            dynamic_tokens.push(trimmed.to_string());
        }
    }
    let refs: Vec<&str> = dynamic_tokens.iter().map(String::as_str).collect();
    validate_privacy_with_denylist(payload, &refs)
}

/// Anti-leak verifier with an explicit caller-provided denylist of hostnames/usernames.
pub fn validate_privacy_with_denylist(payload: &str, denylist: &[&str]) -> Result<()> {
    const FORBIDDEN_PATHS: &[&str] = &["/home/", "/Users/", "C:\\Users\\", "C:\\\\Users\\\\"];
    for pat in FORBIDDEN_PATHS {
        if payload.contains(pat) {
            bail!("privacy violation: bundle contains forbidden local path pattern '{pat}'");
        }
    }
    let lower = payload.to_ascii_lowercase();
    for token in denylist {
        let t = token.trim();
        if t.len() >= 3 && contains_token(&lower, &t.to_ascii_lowercase()) {
            bail!("privacy violation: bundle contains sensitive host/user identifier");
        }
    }
    Ok(())
}

/// Match whole identifier tokens (delimited by non-alphanumeric boundaries) so
/// short common words cannot cause false positives while hostnames/usernames are caught.
fn contains_token(haystack: &str, needle: &str) -> bool {
    let mut start = 0;
    while let Some(rel) = haystack[start..].find(needle) {
        let idx = start + rel;
        let end = idx + needle.len();
        let before_ok = idx == 0 || !haystack.as_bytes()[idx - 1].is_ascii_alphanumeric();
        let after_ok = end == haystack.len() || !haystack.as_bytes()[end].is_ascii_alphanumeric();
        if before_ok && after_ok {
            return true;
        }
        start = idx + 1;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::fit::CoupledCeiling;

    fn sample_bundle(hw: &str) -> RooflineBundleV1 {
        RooflineBundleV1::new(
            hw,
            "qwen2",
            Some(4.5),
            CoupledCeiling {
                bw_ceiling: 180.0,
                compute_ceiling: 4200.0,
                graph_host_ceiling: 2000.0,
                p2_dram_ceiling: 180.0,
                gdn_recurrent_state_bytes: 0,
                coupled_ceiling: 180.0,
                limiter: "bandwidth".to_string(),
            },
            PlacementPlan::FullGpu,
            None,
            vec![],
        )
    }

    #[test]
    fn test_clean_bundle_roundtrips_and_passes_privacy() {
        let bundle = sample_bundle("discrete-24gb-gddr6x");
        let json = bundle.to_scrubbed_json().unwrap();
        assert!(json.contains(ROOFLINE_BUNDLE_SCHEMA));
        let parsed: RooflineBundleV1 = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed, bundle);
    }

    #[test]
    fn test_validate_privacy_rejects_paths_usernames_and_hostnames() {
        assert!(
            validate_privacy_with_denylist(r#"{"path":"/home/alice/model.apr"}"#, &[]).is_err()
        );
        assert!(
            validate_privacy_with_denylist(r#"{"path":"/Users/bob/model.gguf"}"#, &[]).is_err()
        );
        assert!(
            validate_privacy_with_denylist(r#"{"path":"C:\\Users\\carol\\model.apr"}"#, &[])
                .is_err()
        );
        assert!(validate_privacy_with_denylist(
            r#"{"host":"workstation-42"}"#,
            &["workstation-42"]
        )
        .is_err());
        assert!(validate_privacy_with_denylist(r#"{"owner":"alice"}"#, &["alice"]).is_err());
        assert!(validate_privacy_with_denylist(
            r#"{"hardware":"discrete-24gb"}"#,
            &["alice", "box99"]
        )
        .is_ok());
    }
}
