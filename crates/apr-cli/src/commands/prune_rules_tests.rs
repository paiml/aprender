//! The rules of `apr prune` that the Lean theorems in `Theorems/Models/PruneMerge.lean` and
//! `PruneMergeLayers.lean` state, checked on the real functions.
use super::*;
use std::collections::BTreeMap;

type Tensors = BTreeMap<String, (Vec<f32>, Vec<usize>)>;

/// `prune_zero_count`, `prune_order`: weights of different size.
#[test]
fn magnitude_pruning_zeroes_the_promised_number_and_keeps_the_largest() {
    // 40 different magnitudes with mixed signs, not in order.
    let data: Vec<f32> = (0..40_u16)
        .map(|i| f32::from(i * 7 % 40 + 1) * if i % 3 == 0 { -0.5 } else { 0.5 })
        .collect();
    let input = Tensors::from([("w".to_string(), (data.clone(), vec![5, 8]))]);
    for (share, zeros) in [(0.25_f32, 10), (0.5, 20), (0.625, 25), (0.99, 39)] {
        let (out, shape) = &prune_magnitude(&input, share)["w"];
        assert_eq!(shape, &[5, 8]);
        assert_eq!(out.iter().filter(|v| **v == 0.0).count(), zeros, "{share}");
        let mut gone = 0.0_f32;
        let mut stays = f32::INFINITY;
        for (new, old) in out.iter().zip(&data) {
            if *new == 0.0 {
                gone = gone.max(old.abs());
            } else {
                assert_eq!(new, old, "a weight that stays is unchanged");
                stays = stays.min(old.abs());
            }
        }
        assert!(gone < stays, "{share}: {gone} went, {stays} stayed");
    }
}

/// `prune_depth_exact`, `newNumber_no_gap`, `prune_depth_layers`.
#[test]
fn depth_pruning_removes_the_named_layers_and_leaves_no_gap() {
    let mut input = Tensors::new();
    for layer in 0..12_u8 {
        for part in ["attn", "mlp"] {
            let name = format!("model.layers.{layer}.{part}.weight");
            input.insert(name, (vec![f32::from(layer)], vec![1]));
        }
    }
    input.insert("model.norm.weight".to_string(), (vec![99.0], vec![1]));

    let out = prune_depth(&input, "1,4,10").expect("prune");
    assert_eq!(out.len(), 9 * 2 + 1);
    assert_eq!(out["model.norm.weight"].0, [99.0]);
    for (new, old) in [0.0, 2.0, 3.0, 5.0, 6.0, 7.0, 8.0, 9.0, 11.0]
        .iter()
        .enumerate()
    {
        for part in ["attn", "mlp"] {
            let value = out.get(&format!("model.layers.{new}.{part}.weight"));
            assert_eq!(value.map(|v| &v.0), Some(&vec![*old]), "new layer {new}");
        }
    }
    for refused in ["12", "0,40", "5-4", "0-11"] {
        assert!(prune_depth(&input, refused).is_err(), "{refused}");
    }
}

/// The methods that only the library knows (`PruneMergeScores.lean`) are refused by name.
#[test]
fn prune_methods_without_an_implementation_are_refused() {
    let file = tempfile::NamedTempFile::with_suffix(".apr").expect("temp file");
    for method in ["structured", "width", "wanda", "sparsegpt"] {
        let refusal = validate_prune_params(file.path(), method, 0.5, 0.0);
        let message = refusal.expect_err(method).to_string();
        assert!(message.contains(method), "{method}: {message}");
    }
    for method in ["magnitude", "depth"] {
        assert!(validate_prune_params(file.path(), method, 0.5, 0.0).is_ok());
    }
}

// ---- faults found, not repaired: each of these is red today ----
#[test]
fn fault_equal_weights_are_pruned_by_the_share() {
    let input = Tensors::from([("w".to_string(), (vec![5.0, 5.0, -5.0, 5.0], vec![4]))]);
    let out = &prune_magnitude(&input, 0.5)["w"].0;
    let zeros = out.iter().filter(|v| **v == 0.0).count();
    assert_eq!(zeros, 2, "half of {:?} gave {out:?}", input["w"].0);
}

#[test]
fn fault_sparsity_seventy_percent_of_ten_is_seven() {
    let data: Vec<f32> = (1..=10_u8).map(f32::from).collect();
    let input = Tensors::from([("w".to_string(), (data, vec![10]))]);
    let zeros = |s| prune_magnitude(&input, s)["w"].0.iter().filter(|v| **v == 0.0).count();
    assert_eq!((zeros(0.7), zeros(1.0)), (7, 10), "shares 0.7 and 1.0 of ten weights");
}
