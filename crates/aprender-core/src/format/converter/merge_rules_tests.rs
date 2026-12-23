//! The rules of merging that the Lean theorems in `Theorems/Models/PruneMerge.lean` and
//! `PruneMergeSlerp.lean` state, checked on the real functions.
use super::*;

type Tensors = BTreeMap<String, (Vec<f32>, Vec<usize>)>;

fn tensors(entries: &[(&str, &[f32])]) -> Tensors {
    entries
        .iter()
        .map(|(name, data)| ((*name).to_string(), (data.to_vec(), vec![data.len()])))
        .collect()
}

fn merge_weighted(models: &[Tensors], weights: &[f32]) -> Result<Tensors> {
    let dir = tempdir().expect("tempdir");
    let paths: Vec<PathBuf> = (0..models.len())
        .map(|i| dir.path().join(format!("m{i}.safetensors")))
        .collect();
    for (path, model) in paths.iter().zip(models) {
        create_test_model(path, model).expect("write input");
    }
    let out = dir.path().join("out.safetensors");
    let options = MergeOptions {
        strategy: MergeStrategy::Weighted,
        weights: Some(weights.to_vec()),
        ..Default::default()
    };
    apr_merge(&paths, out.clone(), options)?;
    load_model_tensors(&out)
}

fn assert_close(got: &[f32], want: &[f32], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}");
    for (g, w) in got.iter().zip(want) {
        assert!((g - w).abs() < 1e-5, "{what}: {got:?}, expected {want:?}");
    }
}

/// `mergeAt_eq`, `merge_order`, `merge_weight_on_one`, `merge_equal_models`.
#[test]
fn weighted_merge_is_a_mean_and_ignores_the_order() {
    let a = tensors(&[("w", &[2.0, -4.0])]);
    let b = tensors(&[("w", &[6.0, 8.0])]);
    let c = tensors(&[("w", &[1.0, 1.0])]);

    let ab = merge_weighted(&[a.clone(), b.clone()], &[3.0, 1.0]).expect("merge");
    assert_close(&ab["w"].0, &[3.0, -1.0], "3:1 of 2,6 and of -4,8");
    let ba = merge_weighted(&[b.clone(), a.clone()], &[1.0, 3.0]).expect("merge");
    assert_close(&ba["w"].0, &ab["w"].0, "models exchanged with weights");

    let only_b = merge_weighted(&[a.clone(), b.clone(), c], &[0.0, 1.0, 0.0]).expect("merge");
    assert_eq!(only_b["w"].0, b["w"].0, "all weight on the second model");
    let same = merge_weighted(&[a.clone(), a.clone(), a.clone()], &[0.5, 0.25, 0.25]);
    assert_close(&same.expect("merge")["w"].0, &a["w"].0, "equal models");
}

/// `merged_keeps_every_tensor`, `compatible_same_names`.
#[test]
fn merged_model_has_every_tensor_once_and_drops_none() {
    let a = tensors(&[("a", &[1.0]), ("b", &[2.0]), ("c.d", &[3.0])]);
    let b = tensors(&[("a", &[3.0]), ("b", &[4.0]), ("c.d", &[5.0])]);
    let merged = merge_weighted(&[a.clone(), b.clone()], &[0.5, 0.5]).expect("merge");
    assert_eq!(
        merged,
        tensors(&[("a", &[2.0]), ("b", &[3.0]), ("c.d", &[4.0])])
    );

    let mut more = b;
    more.insert("extra".to_string(), (vec![9.0], vec![1]));
    for pair in [[a.clone(), more.clone()], [more, a]] {
        assert!(
            merge_weighted(&pair, &[0.5, 0.5]).is_err(),
            "a tensor that only one model has must not be dropped in silence"
        );
    }
}

/// `slerp_unit`, `slerp_parallel`, `slerp_swap`, `nlerp_length`.
#[test]
fn slerp_keeps_length_one_and_ignores_the_order() {
    let at = |degrees: f32| {
        let r = degrees.to_radians();
        vec![r.cos(), r.sin()]
    };
    let a = at(20.0);
    for degrees in [20.0, 20.5, 65.0, 110.0, 190.0] {
        let b = at(degrees);
        for t in [0.0, 0.25, 0.5, 0.9, 1.0] {
            for f in [slerp_vectors, nuslerp_vectors] {
                let v = f(&a, &b, t);
                let what = format!("angle {}, share {t}: {v:?}", degrees - 20.0);
                assert!((vector_norm(&v) - 1.0).abs() < 1e-5, "{what}");
                assert_close(&f(&b, &a, 1.0 - t), &v, &what);
            }
        }
        assert_close(&slerp_vectors(&a, &b, 0.0), &a, "share 0 is the first");
        assert_close(&slerp_vectors(&a, &b, 1.0), &b, "share 1 is the second");
    }
}

/// `slerpMerge_first_weight`, `slerpMerge_order`: the command, not only the formula. Goes red when
/// the first weight is taken as the share of the second model.
#[test]
fn slerp_gives_the_first_weight_to_the_first_model() {
    let dir = tempdir().expect("tempdir");
    let path = |name: &str| dir.path().join(format!("{name}.safetensors"));
    let (a, b) = ([1.0_f32, 0.0], [0.0_f32, 1.0]);
    create_test_model(&path("a"), &tensors(&[("w", &a)])).expect("write a");
    create_test_model(&path("b"), &tensors(&[("w", &b)])).expect("write b");
    for strategy in [MergeStrategy::Slerp, MergeStrategy::NuSlerp] {
        let merge = |first: &str, second: &str, weights: &[f32]| {
            let options = MergeOptions {
                strategy,
                weights: Some(weights.to_vec()),
                ..Default::default()
            };
            apr_merge(&[path(first), path(second)], path("out"), options)?;
            Ok::<_, AprenderError>(load_model_tensors(&path("out"))?["w"].0.clone())
        };
        assert_close(&merge("a", "b", &[1.0, 0.0]).expect("merge"), &a, "1,0");
        assert_close(&merge("a", "b", &[0.0, 1.0]).expect("merge"), &b, "0,1");
        assert_close(&merge("a", "b", &[1.0]).expect("merge"), &a, "single 1");
        let one = merge("a", "b", &[3.0, 1.0]).expect("merge");
        let two = merge("b", "a", &[1.0, 3.0]).expect("merge");
        assert!(
            one[0] > 0.9 && one[1] < 0.4,
            "3,1 leans to the first: {one:?}"
        );
        assert_close(&two, &one, "models exchanged with weights");
        for refused in [
            vec![1.5],
            vec![0.0, 0.0],
            vec![2.0, -1.0],
            vec![1.0, 1.0, 1.0],
        ] {
            assert!(merge("a", "b", &refused).is_err(), "{refused:?}");
        }
    }
}

// ---- faults found, not repaired: each of these is red today ----
#[test]
fn fault_slerp_of_opposite_scalars_stays_in_range() {
    let v = slerp_vectors(&[1.0], &[-2.0], 0.5);
    assert!(v[0].abs() <= 2.0, "slerp([1], [-2], 0.5) = {v:?}");
}

#[test]
fn fault_slerp_of_nearly_opposite_vectors_stays_in_range() {
    let v = slerp_vectors(&[1.0, 0.0], &[-1.0, 1e-9], 0.5);
    assert!(v.iter().all(|x| x.abs() <= 2.0), "slerp = {v:?}");
}

#[test]
fn fault_nuslerp_of_a_mirror_image_is_not_empty() {
    let v = nuslerp_vectors(&[0.6, 0.8], &[-0.6, -0.8], 0.5);
    assert!(v.iter().any(|x| *x != 0.0), "nuslerp = {v:?}");
}

#[test]
fn fault_library_weighted_merge_refuses_a_negative_weight() {
    let (a, b) = (tensors(&[("w", &[0.0])]), tensors(&[("w", &[1.0])]));
    let got = merge_weighted(&[a, b], &[2.0, -1.0]);
    assert!(got.is_err(), "0 and 1 with weights 2, -1 gave {:?}", got.map(|m| m["w"].0.clone()));
}
