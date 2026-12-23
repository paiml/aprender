//! The rules of the scored pruning methods that the Lean theorems in
//! `Theorems/Models/PruneMergeScores.lean` state, checked on the real functions.
use super::mask::{generate_column_mask, generate_row_mask, SparsityMask};
use super::{SparseGPTImportance, WandaImportance, WidthPruner};
use crate::autograd::Tensor;

/// Weights and scores of 6 rows and 4 columns; rows 1 and 3 score the same.
fn table() -> (Tensor, Tensor) {
    let row = [5.0_f32, 1.0, 9.0, 1.0, 3.0, 7.0];
    let col = [0.1_f32, 0.4, 0.2, 0.3];
    let mut scores = Vec::new();
    for r in row {
        scores.extend(col.iter().map(|c| r * c));
    }
    let weights: Vec<f32> = (1..=24_u8).map(f32::from).collect();
    (
        Tensor::new(&weights, &[6, 4]),
        Tensor::new(&scores, &[6, 4]),
    )
}

fn masked(mask: &SparsityMask, weights: &Tensor) -> Vec<f32> {
    let mut out = weights.clone();
    mask.apply(&mut out).expect("same shape");
    out.data().to_vec()
}

/// `row_mask_whole_rows`, `col_mask_whole_columns`.
#[test]
fn row_and_column_masks_take_the_lowest_whole_lines() {
    let (weights, scores) = table();
    let rows = masked(&generate_row_mask(&scores, 0.5).expect("mask"), &weights);
    let cols = masked(&generate_column_mask(&scores, 0.5).expect("mask"), &weights);
    for r in 0..6 {
        for c in 0..4 {
            let old = weights.data()[r * 4 + c];
            let row_goes = [1, 3, 4].contains(&r);
            assert_eq!(rows[r * 4 + c], if row_goes { 0.0 } else { old }, "row {r}");
            let col_goes = [0, 2].contains(&c);
            assert_eq!(cols[r * 4 + c], if col_goes { 0.0 } else { old }, "col {c}");
        }
    }
    // One of the two equal rows, not both and not none.
    let one = masked(&generate_row_mask(&scores, 0.2).expect("mask"), &weights);
    assert_eq!(one.iter().filter(|v| **v == 0.0).count(), 4);
}

/// `top_places_spec`.
#[test]
fn width_pruning_keeps_the_strongest_channels_in_their_order() {
    let pruner = WidthPruner::new(2, 3, 1);
    let activations = Tensor::new(&[3.0, -8.0, 0.5, 5.0, 3.0, 8.0, 0.5, -5.0], &[2, 4]);
    let importance = pruner
        .compute_channel_importance(&activations, &activations)
        .expect("importance");
    let (hidden, inner) = pruner.select_channels_to_keep(&importance).expect("select");
    assert_eq!(hidden, [1, 3]);
    assert_eq!(inner, [0, 1, 3]);
}

/// `wanda_effect`, `wanda_mean_square_right`: with the mean square of the input the score is how much
/// the output moves (root mean square) when the weight goes.
#[test]
fn wanda_score_of_a_mean_square_is_the_change_of_the_output() {
    let inputs = [[3.0_f32, 0.5], [-1.0, 2.0], [2.0, -0.5]];
    let weights = [0.7_f32, -2.0];
    let mean_square: Vec<f32> = (0..2)
        .map(|j| inputs.iter().map(|x| x[j] * x[j]).sum::<f32>() / 3.0)
        .collect();
    let scores = WandaImportance::new("layer")
        .compute_from_tensors(
            &Tensor::new(&weights, &[1, 2]),
            &Tensor::new(&mean_square, &[2]),
        )
        .expect("scores");
    for j in 0..2 {
        let moved = inputs
            .iter()
            .map(|x| (weights[j] * x[j]).powi(2))
            .sum::<f32>()
            / 3.0;
        assert!((scores.data()[j] - moved.sqrt()).abs() < 1e-5, "weight {j}");
    }
}

/// `sparsegpt_score_least`, `sparsegpt_score_reached`: no change of the other weights makes up for a
/// removed weight better than the score says, and one change reaches it.
#[test]
fn sparsegpt_score_is_the_least_damage() {
    let inputs = Tensor::new(
        &[
            1.0, 2.0, 0.5, -1.0, 0.0, 1.5, 2.0, 1.0, -1.0, 0.5, -2.0, 1.0,
        ],
        &[4, 3],
    );
    let weights = [0.8_f32, -1.5, 0.3];
    let gpt = SparseGPTImportance::new("layer").with_damp(0.1);
    let h = gpt.compute_hessian(&inputs).expect("hessian");
    let g = gpt.compute_hessian_inverse(&h).expect("inverse");
    let scores = gpt
        .compute_saliency(&Tensor::new(&weights, &[1, 3]), &g)
        .expect("saliency");
    let damage = |d: &[f32]| -> f32 {
        (0..3)
            .flat_map(|i| (0..3).map(move |k| (i, k)))
            .map(|(i, k)| d[i] * h.data()[i * 3 + k] * d[k])
            .sum()
    };
    for j in 0..3 {
        let score = scores.data()[j];
        let share = -weights[j] / g.data()[j * 3 + j];
        let best: Vec<f32> = (0..3).map(|i| share * g.data()[i * 3 + j]).collect();
        assert!((damage(&best) - score).abs() < 1e-3 * score, "weight {j}");
        for change in [-0.5_f32, 0.0, 0.4] {
            let mut other = [change, change * 0.5, -change];
            other[j] = -weights[j];
            assert!(damage(&other) >= score * 0.999, "weight {j}, {other:?}");
        }
    }
}

// ---- faults found, not repaired: each of these is red today ----
#[test]
fn fault_unstructured_mask_of_equal_scores_prunes_the_share() {
    let mask = super::mask::generate_unstructured_mask(&Tensor::new(&[1.0; 4], &[4]), 0.25);
    assert_eq!(
        mask.expect("mask").num_zeros(),
        1,
        "1 of 4 equal scores was to go"
    );
}

#[test]
fn fault_wanda_ranks_by_the_norm_of_the_input() {
    use super::calibration::ActivationStats;
    let mut stats = ActivationStats::new(2);
    stats.update(&Tensor::new(&[9.0, 1.0, -9.0, 1.0], &[2, 2]));
    let s = WandaImportance::new("l")
        .compute_from_tensors(&Tensor::new(&[1.0, 4.0], &[1, 2]), &stats.input_norms)
        .expect("scores");
    assert!(
        s.data()[0] > s.data()[1],
        "output moves by 9 and 4, scores {:?}",
        s.data()
    );
}

#[test]
fn fault_sparsegpt_compute_sees_the_loud_input() {
    use super::calibration::{ActivationStats, CalibrationContext};
    use super::importance::Importance;
    let mut stats = ActivationStats::new(100);
    let mut x = vec![1.0_f32; 100];
    x[0] = 3.0;
    stats.update(&Tensor::new(&x, &[1, 100]));
    let mut ctx = CalibrationContext::new("t".into());
    ctx.add_layer_stats("l".into(), stats);
    let mut layer = crate::nn::Linear::new(100, 1);
    let mut w = vec![1.5_f32; 100];
    w[0] = 1.0;
    use crate::nn::Module;
    *layer.parameters_mut()[0] = Tensor::new(&w, &[1, 100]);
    let s = SparseGPTImportance::new("l")
        .compute(&layer, Some(&ctx))
        .expect("scores");
    let v = s.values.data();
    assert!(v[0] > v[1], "loud {} quiet {}", v[0], v[1]);
}
