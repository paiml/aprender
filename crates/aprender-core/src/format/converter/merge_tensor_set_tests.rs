//! `apr_merge` gives exactly the tensors of every input model, compared with the Lean theorems in
//! `ProvableContracts/Theorems/Claims/DataAndCommands.lean`
//! (contracts/apr-model-lifecycle-v1.yaml, `merge_weight_conservation`).

use super::*;

type Tensors = BTreeMap<String, (Vec<f32>, Vec<usize>)>;

/// The model a strategy walks over in the Lean file (`MergeWalk`), and `None` for Passthrough,
/// which the theorem leaves out. No `_`: a new strategy needs an answer here first.
fn walks_over(strategy: MergeStrategy) -> Option<&'static str> {
    match strategy {
        MergeStrategy::Average
        | MergeStrategy::Weighted
        | MergeStrategy::Slerp
        | MergeStrategy::NuSlerp
        | MergeStrategy::Sce => Some("first"),
        MergeStrategy::MultiSlerp => Some("chain"),
        MergeStrategy::Ties
        | MergeStrategy::Dare
        | MergeStrategy::TaskArithmetic
        | MergeStrategy::Della
        | MergeStrategy::Breadcrumbs => Some("base"),
        MergeStrategy::Passthrough => None,
    }
}

const STRATEGIES: [MergeStrategy; 11] = [
    MergeStrategy::Average,
    MergeStrategy::Weighted,
    MergeStrategy::Slerp,
    MergeStrategy::NuSlerp,
    MergeStrategy::Sce,
    MergeStrategy::MultiSlerp,
    MergeStrategy::Ties,
    MergeStrategy::Dare,
    MergeStrategy::TaskArithmetic,
    MergeStrategy::Della,
    MergeStrategy::Breadcrumbs,
];

/// Four tensors of different shapes; `k` moves the numbers.
fn model(k: f32) -> Tensors {
    let tensor = |shape: &[usize]| {
        let len: usize = shape.iter().product();
        let data = (0..len).map(|i| (i as f32 + 1.0) * k - 1.0).collect();
        (data, shape.to_vec())
    };
    BTreeMap::from([
        ("embed.weight".to_string(), tensor(&[4, 2])),
        ("layers.0.bias".to_string(), tensor(&[3])),
        ("layers.0.weight".to_string(), tensor(&[2, 3])),
        ("norm.weight".to_string(), tensor(&[1])),
    ])
}

/// Names with shapes: what must survive a merge.
fn names_and_shapes(model: &Tensors) -> Vec<(String, Vec<usize>)> {
    model
        .iter()
        .map(|(name, (_, shape))| (name.clone(), shape.clone()))
        .collect()
}

/// Write the models, call the real `apr_merge`, read the file it wrote.
fn merge(strategy: MergeStrategy, inputs: &[Tensors], base: &Tensors) -> Result<Tensors> {
    let dir = tempdir().expect("tempdir");
    let file = |name: &str| dir.path().join(format!("{name}.safetensors"));
    let mut paths = Vec::new();
    for (i, tensors) in inputs.iter().enumerate() {
        let path = file(&format!("input{i}"));
        create_test_model(&path, tensors)?;
        paths.push(path);
    }
    let base_model = file("base");
    create_test_model(&base_model, base)?;
    let options = MergeOptions {
        strategy,
        weights: Some(vec![0.5; inputs.len()]),
        base_model: Some(base_model),
        drop_rate: 0.5,
        ..Default::default()
    };
    let report = apr_merge(&paths, file("merged"), options)?;
    let merged = load_model_tensors(&file("merged"))?;
    assert_eq!(report.tensor_count, merged.len(), "{strategy:?}: report");
    Ok(merged)
}

/// As many inputs as the strategy takes: two for SLERP, else three.
fn inputs_for(strategy: MergeStrategy) -> Vec<Tensors> {
    let two_only = matches!(strategy, MergeStrategy::Slerp | MergeStrategy::NuSlerp);
    let count = if two_only { 2 } else { 3 };
    (1..=count).map(|k| model(k as f32)).collect()
}

#[test]
fn every_merge_strategy_keeps_exactly_the_tensors_of_every_input() {
    for strategy in STRATEGIES {
        assert!(walks_over(strategy).is_some(), "{strategy:?}");
        let inputs = inputs_for(strategy);
        let merged = merge(strategy, &inputs, &model(0.5)).expect("merge");
        for input in &inputs {
            assert_eq!(
                names_and_shapes(&merged),
                names_and_shapes(input),
                "{strategy:?}"
            );
        }
    }
}

/// The ways in which a model can differ from `model(k)`: one more tensor, one less, another name,
/// another shape of the same size.
fn other_models() -> [(&'static str, Tensors); 4] {
    let mut extra = model(2.0);
    extra.insert("extra.weight".to_string(), (vec![1.0], vec![1]));
    let mut fewer = model(2.0);
    fewer.remove("norm.weight");
    let mut renamed = model(2.0);
    let tensor = renamed.remove("norm.weight").expect("norm.weight");
    renamed.insert("norm.gain".to_string(), tensor);
    let mut reshaped = model(2.0);
    reshaped.insert("layers.0.weight".to_string(), (vec![1.0; 6], vec![3, 2]));
    [
        ("extra", extra),
        ("fewer", fewer),
        ("renamed", renamed),
        ("reshaped", reshaped),
    ]
}

#[test]
fn every_merge_strategy_refuses_a_model_with_other_tensors() {
    for strategy in STRATEGIES {
        for (what, other) in other_models() {
            let mut inputs = inputs_for(strategy);
            *inputs.last_mut().expect("inputs") = other.clone();
            let refused = merge(strategy, &inputs, &model(0.5)).is_err();
            assert!(refused, "{strategy:?}: last model, {what}");
            if walks_over(strategy) == Some("base") {
                let refused = merge(strategy, &inputs_for(strategy), &other).is_err();
                assert!(refused, "{strategy:?}: base model, {what}");
            }
        }
    }
}

// SCRATCH, not committed.
#[test]
fn scratch_dare_with_one_weight_for_two_models() {
    let dir = tempdir().expect("tempdir");
    let mut paths = Vec::new();
    for i in 0..3 {
        let path = dir.path().join(format!("m{i}.safetensors"));
        create_test_model(&path, &model(i as f32 + 1.0)).expect("write");
        paths.push(path);
    }
    let options = MergeOptions {
        strategy: MergeStrategy::Dare,
        weights: Some(vec![1.0]),
        base_model: Some(paths[2].clone()),
        ..Default::default()
    };
    let out = std::panic::catch_unwind(|| {
        apr_merge(&paths[..2], dir.path().join("out.safetensors"), options)
    });
    println!("SCRATCH dare one weight: panicked={}", out.is_err());
}
