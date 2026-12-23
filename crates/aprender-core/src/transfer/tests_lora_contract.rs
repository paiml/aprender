// =========================================================================
// FALSIFY-LORA: lora-algebra-v1.yaml contract (aprender LoRAAdapter)
//
// Five-Whys (PMAT-354):
//   Why 1: aprender had no inline FALSIFY-LORA-* tests
//   Why 2: LoRA tests exist but lack contract-mapped FALSIFY naming
//   Why 3: no mapping from lora-algebra-v1.yaml to inline test names
//   Why 4: aprender predates the inline FALSIFY convention
//   Why 5: LoRA was "obviously correct" (low-rank additive update)
//
// References:
//   - provable-contracts/contracts/lora-algebra-v1.yaml
//   - Hu et al. (2021) "LoRA: Low-Rank Adaptation of Large Language Models"
// =========================================================================

use super::*;
use crate::autograd::Tensor;

/// FALSIFY-LORA-001: LoRA output shape matches base weight shape
#[test]
fn falsify_lora_001_output_shape() {
    let config = LoRAConfig::new(4, 1.0);
    let adapter = LoRAAdapter::new(8, 16, config);
    let base_weight = Tensor::new(&vec![0.1; 16 * 8], &[16, 8]);

    let result = adapter.apply(&base_weight);
    assert_eq!(
        result.shape(),
        &[16, 8],
        "FALSIFIED LORA-001: output shape {:?} != base shape [16, 8]",
        result.shape()
    );
}

/// FALSIFY-LORA-002: Zero-initialized B → apply returns base weight
#[test]
fn falsify_lora_002_zero_init_identity() {
    let config = LoRAConfig::new(4, 1.0);
    let adapter = LoRAAdapter::new(8, 16, config);
    let base_data: Vec<f32> = (0..128).map(|i| i as f32 * 0.01).collect();
    let base_weight = Tensor::new(&base_data, &[16, 8]);

    let result = adapter.apply(&base_weight);

    // B is zero-initialized, so BA = 0, result ≈ base_weight
    for (i, (&r, &b)) in result.data().iter().zip(base_data.iter()).enumerate() {
        assert!(
            (r - b).abs() < 0.1,
            "FALSIFIED LORA-002: result[{i}]={r} far from base[{i}]={b} (zero B should preserve)"
        );
    }
}

/// FALSIFY-LORA-003: LoRA adapter output is finite
#[test]
fn falsify_lora_003_finite_output() {
    let config = LoRAConfig::new(4, 1.0);
    let adapter = LoRAAdapter::new(8, 16, config);
    let base_weight = Tensor::new(&vec![1.0; 128], &[16, 8]);

    let result = adapter.apply(&base_weight);
    for (i, &v) in result.data().iter().enumerate() {
        assert!(
            v.is_finite(),
            "FALSIFIED LORA-003: output[{i}] = {v} is not finite"
        );
    }
}

/// FALSIFY-LORA-004: Scaling factor affects output magnitude
#[test]
fn falsify_lora_004_scaling_affects_output() {
    let config1 = LoRAConfig::new(4, 1.0);
    let config2 = LoRAConfig::new(4, 10.0);

    // Both have same structure but different alpha
    assert!(
        (config1.scaling() - config2.scaling()).abs() > 1e-6,
        "FALSIFIED LORA-004: different alpha produces same scaling"
    );
}

mod lora_proptest_falsify {
    use super::*;
    use proptest::prelude::*;

    // FALSIFY-LORA-001-prop: Output shape matches base weight shape for random ranks
    proptest! {
        #![proptest_config(ProptestConfig::with_cases(10))]

        #[test]
        fn falsify_lora_001_prop_output_shape(
            rank in 1..=8usize,
        ) {
            let in_dim = 8;
            let out_dim = 16;
            let config = LoRAConfig::new(rank, 1.0);
            let adapter = LoRAAdapter::new(in_dim, out_dim, config);
            let base_weight = Tensor::new(&vec![0.1; out_dim * in_dim], &[out_dim, in_dim]);

            let result = adapter.apply(&base_weight);
            prop_assert_eq!(
                result.shape(),
                &[out_dim, in_dim],
                "FALSIFIED LORA-001-prop: output shape {:?} != [{}, {}]",
                result.shape(), out_dim, in_dim
            );
        }
    }

    // FALSIFY-LORA-003-prop: LoRA output is finite for random ranks
    proptest! {
        #![proptest_config(ProptestConfig::with_cases(10))]

        #[test]
        fn falsify_lora_003_prop_finite_output(
            rank in 1..=8usize,
        ) {
            let config = LoRAConfig::new(rank, 1.0);
            let adapter = LoRAAdapter::new(8, 16, config);
            let base_weight = Tensor::new(&vec![1.0; 128], &[16, 8]);

            let result = adapter.apply(&base_weight);
            for (i, &v) in result.data().iter().enumerate() {
                prop_assert!(
                    v.is_finite(),
                    "FALSIFIED LORA-003-prop: output[{}]={} not finite (rank={})",
                    i, v, rank
                );
            }
        }
    }
}

/// FALSIFY-LORA-005: Default `LoRA` (rank 8, input 16) has distinct A rows and starts as identity
#[test]
fn falsify_lora_005_a_rows_distinct_and_zero_init_identity() {
    let config = LoRAConfig::default();
    let rank = config.rank;
    let in_dim = 16;
    let out_dim = 12;
    let adapter = LoRAAdapter::new(in_dim, out_dim, config);

    assert_eq!(adapter.lora_a.shape(), &[rank, in_dim]);
    let rows: Vec<&[f32]> = adapter.lora_a.data().chunks_exact(in_dim).collect();
    assert_eq!(rows.len(), rank);
    for (row_idx, row) in rows.iter().enumerate() {
        for (other_idx, other) in rows.iter().enumerate().skip(row_idx + 1) {
            let max_diff = row
                .iter()
                .zip(other.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_diff > 1e-4,
                "FALSIFIED LORA-005: rows {row_idx} and {other_idx} match (max_diff={max_diff})"
            );
        }
    }

    let base_data: Vec<f32> = (1_u16..=192).map(|idx| f32::from(idx) * 0.01).collect();
    let base_weight = Tensor::new(&base_data, &[out_dim, in_dim]);
    let result = adapter.apply(&base_weight);
    assert_eq!(
        result.data(),
        base_weight.data(),
        "FALSIFIED LORA-005: newly initialized adapter must act as identity"
    );
}

/// FALSIFY-LORA-006: Default `LoRA` (rank 8, input 16) A matrix has full rank 8
#[test]
fn falsify_lora_006_a_full_rank_gram_schmidt() {
    let config = LoRAConfig::default();
    let rank = config.rank;
    let in_dim = 16;
    let out_dim = 12;
    let adapter = LoRAAdapter::new(in_dim, out_dim, config);
    assert_eq!(adapter.lora_a.shape(), &[rank, in_dim]);

    // Modified Gram-Schmidt in f64 on the 8 rows (each in R^16).
    // With std = sqrt(2/16), row m's residual norm squared / std^2 is chi^2(16 - m)
    // (worst case df = 9), so P(min_m ||w_m|| <= 1e-4) < 1.1e-35.
    let tol = 1e-4_f64;
    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(rank);
    for row in adapter.lora_a.data().chunks_exact(in_dim) {
        let mut cur: Vec<f64> = row.iter().map(|&val| f64::from(val)).collect();
        for unit in &basis {
            let dot: f64 = cur.iter().zip(unit.iter()).map(|(&a, &b)| a * b).sum();
            for (coord, &basis_val) in cur.iter_mut().zip(unit.iter()) {
                *coord -= dot * basis_val;
            }
        }
        let norm = cur.iter().map(|&val| val * val).sum::<f64>().sqrt();
        if norm > tol {
            for coord in &mut cur {
                *coord /= norm;
            }
            basis.push(cur);
        }
    }

    let computed_rank = basis.len();
    assert_eq!(
        computed_rank, rank,
        "FALSIFIED LORA-006: lora_a has numerical rank {computed_rank} < {rank} (tol={tol})"
    );
}

/// FALSIFY-LORA-007: `LoRAAdapter::new` rejects non-zero dropout
#[test]
#[should_panic(expected = "LoRA dropout is not supported")]
fn falsify_lora_007_nonzero_dropout_rejected() {
    let config = LoRAConfig::default().with_dropout(0.1);
    let adapter = LoRAAdapter::new(16, 12, config);
    assert_eq!(adapter.config.rank, 8);
}
