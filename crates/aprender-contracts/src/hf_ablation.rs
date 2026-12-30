//! PVHF-001 H0 — Fail-closed Hugging Face release ablation gate (`contracts/hf-release-ablation-v1.yaml`).
//!
//! Mirrors `ProvableContracts.Theorems.Release.AblationGate.releaseApproved` in Lean 4
//! and pairs with the hardened SHACL 1.0 gate in `contracts/hf-model-card-v1.ttl`.

/// Paired evaluation metrics for a release arm in basis points (`0..=10_000`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArmMetrics {
    /// Number of paired evaluation items in the cohort.
    pub cohort_size: u64,
    /// Pass rate in basis points (`0..=10_000`).
    pub pass_bps: u64,
    /// Retention drop relative to baseline in basis points (`0..=10_000`).
    pub retention_drop_bps: u64,
    /// Whether `safetensors <-> .apr` parity passed (`max |delta logit| <= 1e-3`).
    pub parity_pass: bool,
}

/// Fail-closed publication gate for claiming ungated Arm 3 beats equal-compute SFT Arm 1.
#[provable_contracts_macros::contract("hf-release-ablation-v1", equation = "release_gate_approval")]
#[must_use]
pub fn release_approved(
    arm1: ArmMetrics,
    arm3: ArmMetrics,
    min_gain_bps: u64,
    max_forget_bps: u64,
) -> bool {
    arm1.cohort_size > 0
        && arm1.cohort_size == arm3.cohort_size
        && arm3.pass_bps >= arm1.pass_bps.saturating_add(min_gain_bps)
        && arm3.retention_drop_bps <= max_forget_bps
        && arm1.parity_pass
        && arm3.parity_pass
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ontology::index::TripleIndex;
    use crate::ontology::rdf::BlankAllocator;
    use crate::ontology::shacl_sparql_eval::validate_shacl_full;
    use crate::ontology::turtle_parse::parse as parse_turtle;

    const HF_SHAPES_TTL: &str = include_str!("../../../contracts/hf-model-card-v1.ttl");

    const SHA40: &str = "0123456789abcdef0123456789abcdef01234567";
    const SHA64_A: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    const SHA64_B: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";

    fn valid_card_ttl(
        parity_delta: &str,
        mcnemar_p: &str,
        arm3_cohort: u64,
        arm3_drop: u64,
        arm_ids: [&str; 5],
        primary_arm3: bool,
    ) -> String {
        let mut s = format!(
            "@prefix hf: <https://paiml.com/ns/hf-release#> .\n\
             @prefix xsd: <http://www.w3.org/2001/XMLSchema#> .\n\
             hf:rel1 a hf:ModelRelease ;\n\
               hf:baseModelRev \"{SHA40}\" ;\n\
               hf:safetensorsSha256 \"{SHA64_A}\" ;\n\
               hf:aprSha256 \"{SHA64_B}\" ;\n\
               hf:parityMaxLogitDelta \"{parity_delta}\"^^xsd:decimal ;\n\
               hf:contaminationOverlapCount 0 ;\n\
               hf:leanSorryCount 0 ;\n\
               hf:mcnemarPValue \"{mcnemar_p}\"^^xsd:decimal ;\n\
               hf:hasArmResult hf:r0, hf:r1, hf:r2, hf:r3, hf:r4 .\n"
        );
        let passes = [4000u64, 5200, 6100, 6400, 6900];
        for (i, arm) in arm_ids.iter().enumerate() {
            let cohort = if i == 3 { arm3_cohort } else { 500 };
            let drop = if i == 3 { arm3_drop } else { 50 };
            let is_primary = if i == 3 { primary_arm3 } else { i == 1 };
            s.push_str(&format!(
                "hf:r{i} hf:armId \"{arm}\" ;\n\
                   hf:benchmark \"vericontest-v1\" ;\n\
                   hf:isPrimary {is_primary} ;\n\
                   hf:cohortSize {cohort} ;\n\
                   hf:passBps {} ;\n\
                   hf:retentionDropBps {drop} ;\n\
                   hf:verdictLogSha256 \"{SHA64_A}\" .\n",
                passes[i]
            ));
        }
        s
    }

    fn run_gate(data_ttl: &str) -> crate::ontology::shacl_report::ValidationReport {
        let mut blanks = BlankAllocator::new();
        let shapes_g = parse_turtle(HF_SHAPES_TTL, "hf-model-card-v1.ttl", None, &mut blanks)
            .expect("hf-model-card-v1.ttl parses");
        let data_g = parse_turtle(data_ttl, "model_card.ttl", None, &mut blanks)
            .expect("model card data parses");
        let shapes_idx = TripleIndex::from_graph(&shapes_g);
        let data_idx = TripleIndex::from_graph(&data_g);
        validate_shacl_full(&data_idx, &shapes_idx).expect("SHACL validation runs")
    }

    #[test]
    fn valid_release_card_and_release_approved_conform() {
        let all_arms = [
            "arm0_base",
            "arm1_sft_control",
            "arm2_shacl_rlvr",
            "arm3_self_play_ungated",
            "arm3g_runtime_gated",
        ];
        let report = run_gate(&valid_card_ttl("0.0005", "0.003", 500, 120, all_arms, true));
        assert!(report.conforms(), "{:#?}", report.results);

        let arm1 = ArmMetrics {
            cohort_size: 500,
            pass_bps: 5200,
            retention_drop_bps: 50,
            parity_pass: true,
        };
        let arm3 = ArmMetrics {
            cohort_size: 500,
            pass_bps: 6400,
            retention_drop_bps: 120,
            parity_pass: true,
        };
        assert!(release_approved(arm1, arm3, 1000, 200));
    }

    #[test]
    fn falsify_hf_001_mismatched_cohort_sizes_fail_closed() {
        let all_arms = [
            "arm0_base",
            "arm1_sft_control",
            "arm2_shacl_rlvr",
            "arm3_self_play_ungated",
            "arm3g_runtime_gated",
        ];
        let report = run_gate(&valid_card_ttl("0.0005", "0.003", 501, 120, all_arms, true));
        assert!(!report.conforms(), "mismatched cohort must fail SHACL gate");

        let arm1 = ArmMetrics {
            cohort_size: 500,
            pass_bps: 5200,
            retention_drop_bps: 50,
            parity_pass: true,
        };
        let arm3 = ArmMetrics {
            cohort_size: 501,
            pass_bps: 6400,
            retention_drop_bps: 120,
            parity_pass: true,
        };
        assert!(!release_approved(arm1, arm3, 1000, 200));
    }

    #[test]
    fn falsify_hf_002_parity_drift_above_ceiling_fails_closed() {
        let all_arms = [
            "arm0_base",
            "arm1_sft_control",
            "arm2_shacl_rlvr",
            "arm3_self_play_ungated",
            "arm3g_runtime_gated",
        ];
        let report = run_gate(&valid_card_ttl("0.002", "0.003", 500, 120, all_arms, true));
        assert!(!report.conforms(), "parity delta 0.002 > 0.001 must fail");

        let arm1 = ArmMetrics {
            cohort_size: 500,
            pass_bps: 5200,
            retention_drop_bps: 50,
            parity_pass: true,
        };
        let arm3 = ArmMetrics {
            cohort_size: 500,
            pass_bps: 6400,
            retention_drop_bps: 120,
            parity_pass: false,
        };
        assert!(!release_approved(arm1, arm3, 1000, 200));
    }

    #[test]
    fn falsify_hf_003_vacuous_arms_missing_primary_retention_and_mcnemar_fail_closed() {
        let all_arms = [
            "arm0_base",
            "arm1_sft_control",
            "arm2_shacl_rlvr",
            "arm3_self_play_ungated",
            "arm3g_runtime_gated",
        ];
        // 1. Vacuous-arm loophole: 5 copies of arm0_base must fail qualifiedMinCount.
        let dup_arms = ["arm0_base"; 5];
        assert!(
            !run_gate(&valid_card_ttl("0.0005", "0.003", 500, 120, dup_arms, true)).conforms(),
            "duplicate arm0_base must fail qualifiedMinCount"
        );
        // 2. NOT EXISTS guard: omitting primary flag on arm3 must fail.
        assert!(
            !run_gate(&valid_card_ttl(
                "0.0005", "0.003", 500, 120, all_arms, false
            ))
            .conforms(),
            "missing paired primary benchmark must fail NOT EXISTS guard"
        );
        // 3. Retention drop > 200 bps must fail.
        assert!(
            !run_gate(&valid_card_ttl("0.0005", "0.003", 500, 201, all_arms, true)).conforms(),
            "retentionDropBps 201 > 200 must fail"
        );
        // 4. McNemar p-value >= 0.01 must fail.
        assert!(
            !run_gate(&valid_card_ttl("0.0005", "0.01", 500, 120, all_arms, true)).conforms(),
            "mcnemarPValue 0.01 >= 0.01 must fail"
        );
    }
}
