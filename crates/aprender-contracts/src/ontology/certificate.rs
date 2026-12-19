//! PV-ENT-04: `VerdictCertificate` (`pv-verdict-cert/v1`) and 5-stratum `ProofUnitBundle`.
//! Enforces Rattle's honest verdict ceiling: any `trusted`/`foreign` entry or axiom caps at `VerifiedForeign`.

use crate::ontology::verdict::{Reason, Verdict};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Schema identifier for emitted verdict certificates.
pub const CERT_SCHEMA: &str = "pv-verdict-cert/v1";

/// 5-stratum partition of a proof unit (Rattle `spec`/`impl`/`proof`/`trusted`/`foreign`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[rustfmt::skip]
pub struct ProofUnitBundle {
    pub spec: Vec<String>, pub impl_files: Vec<String>, pub proof: Vec<String>,
    pub trusted: Vec<String>, pub foreign: Vec<String>,
}

impl ProofUnitBundle {
    /// True when the bundle contains any `trusted` or `foreign` stratum files.
    #[must_use]
    pub fn has_tcb_escapes(&self) -> bool {
        !self.trusted.is_empty() || !self.foreign.is_empty()
    }

    /// Total files across all 5 strata.
    #[must_use]
    pub fn total_files(&self) -> usize {
        self.spec.len()
            + self.impl_files.len()
            + self.proof.len()
            + self.trusted.len()
            + self.foreign.len()
    }
}

/// Honest verification strength ceiling recorded on a [`VerdictCertificate`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
#[rustfmt::skip]
pub enum CertStrength { Proven, VerifiedStatic, VerifiedForeign, Declined, Failed }

/// Digest-pinned verification certificate (`pv-verdict-cert/v1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[rustfmt::skip]
pub struct VerdictCertificate {
    pub schema: String, pub entity_id: String, pub artifact_sha256: String,
    pub clean: bool, pub axioms: Vec<String>, pub bundle: ProofUnitBundle,
    pub strength: CertStrength, pub verdict: String, pub cert_sha256: String,
}

impl VerdictCertificate {
    /// Construct an honest, digest-pinned certificate from a K3 [`Verdict`], cache cleanliness,
    /// transitive `axioms`, `approved_axioms` allowlist, and 5-stratum [`ProofUnitBundle`].
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        entity_id: impl Into<String>,
        artifact_sha256: impl Into<String>,
        verdict: Verdict,
        clean: bool,
        mut axioms: Vec<String>,
        approved_axioms: &[&str],
        bundle: ProofUnitBundle,
        require_cold_clean: bool,
    ) -> Self {
        axioms.sort();
        axioms.dedup();
        let has_unapproved = axioms
            .iter()
            .any(|a| !approved_axioms.contains(&a.as_str()));
        let effective = if verdict == Verdict::Pass && has_unapproved {
            Verdict::Unknown(Reason::UnapprovedAxiom)
        } else if require_cold_clean && !clean && verdict == Verdict::Pass {
            Verdict::Unknown(Reason::UncleanCache)
        } else {
            verdict
        };
        let strength = match effective {
            Verdict::Fail => CertStrength::Failed,
            Verdict::Unknown(_) => CertStrength::Declined,
            Verdict::Pass if !axioms.is_empty() || bundle.has_tcb_escapes() => {
                CertStrength::VerifiedForeign
            }
            Verdict::Pass if !bundle.proof.is_empty() => CertStrength::Proven,
            Verdict::Pass => CertStrength::VerifiedStatic,
        };
        let entity_id = entity_id.into();
        let artifact_sha256 = artifact_sha256.into();
        let verdict_str = effective.to_string();
        let strength_str = format!("{strength:?}");
        let mut h = Sha256::new();
        for s in [
            CERT_SCHEMA,
            &entity_id,
            &artifact_sha256,
            &verdict_str,
            &strength_str,
        ] {
            h.update((s.len() as u64).to_le_bytes());
            h.update(s.as_bytes());
        }
        h.update([u8::from(clean)]);
        for list in [
            &axioms,
            &bundle.spec,
            &bundle.impl_files,
            &bundle.proof,
            &bundle.trusted,
            &bundle.foreign,
        ] {
            h.update((list.len() as u64).to_le_bytes());
            for item in list {
                h.update((item.len() as u64).to_le_bytes());
                h.update(item.as_bytes());
            }
        }
        let cert_sha256 = format!("{:x}", h.finalize());
        Self {
            schema: CERT_SCHEMA.to_string(),
            entity_id,
            artifact_sha256,
            clean,
            axioms,
            bundle,
            strength,
            verdict: verdict_str,
            cert_sha256,
        }
    }
}

#[cfg(test)]
#[path = "certificate_tests.rs"]
mod tests;
