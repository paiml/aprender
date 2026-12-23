//! Proof-backed falsification tests for model merging and library pruning.
//!
//! Each test exercises the real production function and backs a theorem in
//! `ProvableContracts.Theorems.Models.PruneMerge`.

use aprender::autograd::Tensor;
use aprender::format::converter::load_model_tensors;
use aprender::format::{apr_merge, MergeOptions, MergeStrategy};
use aprender::pruning::{
    generate_column_mask, generate_row_mask, ActivationStats, WandaImportance,
};
use aprender::serialization::safetensors::save_safetensors;
use std::collections::BTreeMap;
use std::path::Path;
use tempfile::tempdir;

fn write_st(path: &Path, tensors: &[(&str, &[f32], &[usize])]) {
    let mut map = BTreeMap::new();
    for &(name, data, shape) in tensors {
        map.insert(name.to_string(), (data.to_vec(), shape.to_vec()));
    }
    save_safetensors(path, &map).expect("write safetensors fixture");
}

fn load_vec(path: &Path, name: &str) -> Vec<f32> {
    load_model_tensors(path)
        .expect("load merged model")
        .remove(name)
        .expect("expected tensor in output")
        .0
}

#[test]
fn weighted_merge_algebra_and_invariants() {
    let dir = tempdir().expect("tempdir");
    let a = dir.path().join("a.safetensors");
    let b = dir.path().join("b.safetensors");
    write_st(&a, &[("w", &[2.0, 6.0], &[2])]);
    write_st(&b, &[("w", &[10.0, 2.0], &[2])]);

    // Convex mean: 0.25 * [2, 6] + 0.75 * [10, 2] = [8, 3]
    let out_ab = dir.path().join("ab.safetensors");
    apr_merge(
        &[&a, &b],
        &out_ab,
        MergeOptions {
            strategy: MergeStrategy::Weighted,
            weights: Some(vec![0.25, 0.75]),
            ..Default::default()
        },
    )
    .expect("weighted merge ab");
    let ab = load_vec(&out_ab, "w");
    assert!((ab[0] - 8.0).abs() < 1e-5 && (ab[1] - 3.0).abs() < 1e-5);
    assert!(ab[0] >= 2.0 && ab[0] <= 10.0 && ab[1] >= 2.0 && ab[1] <= 6.0);

    // Permutation invariance: (b, a) with [0.75, 0.25] matches (a, b) with [0.25, 0.75]
    let out_ba = dir.path().join("ba.safetensors");
    apr_merge(
        &[&b, &a],
        &out_ba,
        MergeOptions {
            strategy: MergeStrategy::Weighted,
            weights: Some(vec![0.75, 0.25]),
            ..Default::default()
        },
    )
    .expect("weighted merge ba");
    let ba = load_vec(&out_ba, "w");
    assert!((ba[0] - ab[0]).abs() < 1e-5 && (ba[1] - ab[1]).abs() < 1e-5);

    // Equal models return the same model back
    let out_eq = dir.path().join("eq.safetensors");
    apr_merge(
        &[&a, &a],
        &out_eq,
        MergeOptions {
            strategy: MergeStrategy::Weighted,
            weights: Some(vec![0.3, 0.7]),
            ..Default::default()
        },
    )
    .expect("equal models merge");
    let eq = load_vec(&out_eq, "w");
    assert!((eq[0] - 2.0).abs() < 1e-5 && (eq[1] - 6.0).abs() < 1e-5);

    // Weight 1 selects that model
    let out_u = dir.path().join("unit.safetensors");
    apr_merge(
        &[&a, &b],
        &out_u,
        MergeOptions {
            strategy: MergeStrategy::Weighted,
            weights: Some(vec![1.0, 0.0]),
            ..Default::default()
        },
    )
    .expect("unit weight merge");
    let u = load_vec(&out_u, "w");
    assert!((u[0] - 2.0).abs() < 1e-5 && (u[1] - 6.0).abs() < 1e-5);
}

#[test]
fn slerp_first_weight_selects_first_model() {
    let dir = tempdir().expect("tempdir");
    let a = dir.path().join("a.safetensors");
    let b = dir.path().join("b.safetensors");
    write_st(&a, &[("w", &[1.0, 0.0], &[2])]);
    write_st(&b, &[("w", &[0.0, 1.0], &[2])]);

    let out_a = dir.path().join("out_a.safetensors");
    apr_merge(
        &[&a, &b],
        &out_a,
        MergeOptions {
            strategy: MergeStrategy::Slerp,
            weights: Some(vec![1.0, 0.0]),
            ..Default::default()
        },
    )
    .expect("slerp [1, 0]");
    let da = load_vec(&out_a, "w");
    assert!(
        (da[0] - 1.0).abs() < 1e-4 && da[1].abs() < 1e-4,
        "weights [1,0] must give first model [1,0], got {da:?}"
    );

    let out_b = dir.path().join("out_b.safetensors");
    apr_merge(
        &[&a, &b],
        &out_b,
        MergeOptions {
            strategy: MergeStrategy::Slerp,
            weights: Some(vec![0.0, 1.0]),
            ..Default::default()
        },
    )
    .expect("slerp [0, 1]");
    let db = load_vec(&out_b, "w");
    assert!(
        db[0].abs() < 1e-4 && (db[1] - 1.0).abs() < 1e-4,
        "weights [0,1] must give second model [0,1], got {db:?}"
    );
}

#[test]
fn slerp_unit_norm_parallel_and_opposite() {
    let dir = tempdir().expect("tempdir");
    let e0 = dir.path().join("e0.safetensors");
    let e1 = dir.path().join("e1.safetensors");
    let neg_e0 = dir.path().join("neg_e0.safetensors");
    let p1 = dir.path().join("p1.safetensors");
    let p2 = dir.path().join("p2.safetensors");
    write_st(&e0, &[("w", &[1.0, 0.0], &[2])]);
    write_st(&e1, &[("w", &[0.0, 1.0], &[2])]);
    write_st(&neg_e0, &[("w", &[-1.0, 0.0], &[2])]);
    write_st(&p1, &[("w", &[3.0, 4.0], &[2])]);
    write_st(&p2, &[("w", &[6.0, 8.0], &[2])]);

    let opts = MergeOptions {
        strategy: MergeStrategy::Slerp,
        weights: Some(vec![0.5, 0.5]),
        ..Default::default()
    };

    // Orthogonal unit vectors keep unit L2 norm
    let out_u = dir.path().join("unit.safetensors");
    apr_merge(&[&e0, &e1], &out_u, opts.clone()).expect("slerp unit");
    let du = load_vec(&out_u, "w");
    let norm = (du[0] * du[0] + du[1] * du[1]).sqrt();
    assert!((norm - 1.0).abs() < 1e-4, "expected unit norm, got {norm}");

    // Parallel vectors (b = 2a) fall back to lerp: [4.5, 6.0]
    let out_p = dir.path().join("par.safetensors");
    apr_merge(&[&p1, &p2], &out_p, opts.clone()).expect("slerp parallel");
    let dp = load_vec(&out_p, "w");
    assert!((dp[0] - 4.5).abs() < 1e-4 && (dp[1] - 6.0).abs() < 1e-4);

    // Opposite vectors (b = -a) at t = 0.5 collapse to [0, 0] (no |pi - omega| guard)
    let out_o = dir.path().join("opp.safetensors");
    apr_merge(&[&e0, &neg_e0], &out_o, opts).expect("slerp opposite");
    let do_v = load_vec(&out_o, "w");
    assert!(do_v[0].abs() < 1e-4 && do_v[1].abs() < 1e-4);
}

#[test]
fn merge_keeps_every_reference_tensor_once() {
    let dir = tempdir().expect("tempdir");
    let a = dir.path().join("a.safetensors");
    let b = dir.path().join("b.safetensors");
    let bad = dir.path().join("bad.safetensors");
    write_st(
        &a,
        &[
            ("a", &[1.0, 2.0], &[2]),
            ("b", &[3.0], &[1]),
            ("c", &[4.0], &[1]),
        ],
    );
    write_st(
        &b,
        &[
            ("a", &[5.0, 6.0], &[2]),
            ("b", &[7.0], &[1]),
            ("c", &[8.0], &[1]),
        ],
    );
    write_st(
        &bad,
        &[
            ("a", &[5.0, 6.0], &[2]),
            ("b", &[7.0], &[1]),
            ("d", &[8.0], &[1]),
        ],
    );

    let out = dir.path().join("merged.safetensors");
    let report = apr_merge(&[&a, &b], &out, MergeOptions::default()).expect("average merge");
    let tensors = load_model_tensors(&out).expect("load merged");
    let keys: Vec<&str> = tensors.keys().map(String::as_str).collect();
    assert_eq!(report.tensor_count, 3);
    assert_eq!(keys, vec!["a", "b", "c"]);

    // Mismatched tensor set must be rejected
    let out_bad = dir.path().join("bad_out.safetensors");
    assert!(apr_merge(&[&a, &bad], &out_bad, MergeOptions::default()).is_err());
}

#[test]
fn structured_row_and_column_masks_zero_whole_slices() {
    let row_scores = Tensor::new(&[1.0, 1.0, 5.0, 5.0], &[2, 2]);
    let rmask = generate_row_mask(&row_scores, 0.5).expect("row mask");
    let r = rmask.tensor().data();
    assert!(
        r[0].abs() < 1e-6 && r[1].abs() < 1e-6,
        "lowest-score row 0 must be zeroed, got {r:?}"
    );
    assert!(
        (r[2] - 1.0).abs() < 1e-6 && (r[3] - 1.0).abs() < 1e-6,
        "higher-score row 1 must stay 1, got {r:?}"
    );

    let col_scores = Tensor::new(&[1.0, 5.0, 1.0, 5.0], &[2, 2]);
    let cmask = generate_column_mask(&col_scores, 0.5).expect("col mask");
    let c = cmask.tensor().data();
    assert!(
        c[0].abs() < 1e-6 && c[2].abs() < 1e-6,
        "lowest-score col 0 must be zeroed, got {c:?}"
    );
    assert!(
        (c[1] - 1.0).abs() < 1e-6 && (c[3] - 1.0).abs() < 1e-6,
        "higher-score col 1 must stay 1, got {c:?}"
    );
}

#[test]
fn wanda_score_matches_weight_times_input_norm() {
    // W = [[2, 1]], X = [[4, 9]] -> L2 norms [4, 9]
    // True Wanda |w| * ||x||_2 gives [8, 9] (col 0 < col 1).
    // Current code double-square-roots stats.input_norms, giving [4, 3] (col 0 > col 1).
    let mut stats = ActivationStats::new(2);
    stats.update(&Tensor::new(&[4.0, 9.0], &[1, 2]));
    let weights = Tensor::new(&[2.0, 1.0], &[1, 2]);
    let scores = WandaImportance::new("layer0")
        .compute_from_tensors(&weights, &stats.input_norms)
        .expect("wanda scores");
    let s = scores.data();
    assert!(
        (s[0] - 8.0).abs() < 1e-4 && (s[1] - 9.0).abs() < 1e-4 && s[0] < s[1],
        "expected Wanda |w|*||x||_2 = [8.0, 9.0] with s[0] < s[1], got {s:?}"
    );
}
