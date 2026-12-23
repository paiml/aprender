use super::*;
use aprender::format::v2::{AprV2Flags, AprV2Metadata, AprV2Reader, AprV2Writer};

fn write_tiny_apr(path: &Path, values: &[f32]) {
    let mut meta = AprV2Metadata {
        architecture: Some("llama".to_string()),
        num_layers: Some(1),
        hidden_size: Some(values.len()),
        ..Default::default()
    };
    meta.custom.insert(
        "tokenizer.vocabulary".into(),
        serde_json::json!(["<bos>", "a"]),
    );
    let mut writer = AprV2Writer::new(meta);
    writer.set_header_flags(AprV2Flags::from_bits(AprV2Flags::HAS_VOCAB));
    writer.add_f32_tensor("w", vec![values.len()], values);
    std::fs::write(path, writer.write().expect("serialize")).expect("write");
}

#[test]
fn cli_merge_to_apr_writes_loadable_apr_with_metadata_and_flags() {
    let dir = tempfile::tempdir().expect("tempdir");
    let a = dir.path().join("a.apr");
    let b = dir.path().join("b.apr");
    let out = dir.path().join("merged.apr");
    write_tiny_apr(&a, &[1.0, 3.0]);
    write_tiny_apr(&b, &[5.0, 7.0]);

    run(
        &[a, b],
        "average",
        Some(&out),
        None,
        None,
        0.9,
        0.2,
        42,
        true,
        false,
        false,
    )
    .expect("merge average to apr");

    let bytes = std::fs::read(&out).expect("read merged");
    let reader = AprV2Reader::from_bytes(&bytes).expect("valid APR v2");
    assert!(reader.header().flags.is_row_major());
    assert!(reader.header().flags.contains(AprV2Flags::HAS_VOCAB));
    assert_eq!(reader.metadata().architecture.as_deref(), Some("llama"));
    assert!(reader
        .metadata()
        .custom
        .contains_key("tokenizer.vocabulary"));
    assert_eq!(reader.get_f32_tensor("w"), Some(vec![3.0, 5.0]));
}

#[test]
fn cli_merge_slerp_honors_weight_order() {
    let dir = tempfile::tempdir().expect("tempdir");
    let a = dir.path().join("a.apr");
    let b = dir.path().join("b.apr");
    let out = dir.path().join("slerp.apr");
    write_tiny_apr(&a, &[1.0, 0.0]);
    write_tiny_apr(&b, &[0.0, 1.0]);

    run(
        &[a, b],
        "slerp",
        Some(&out),
        Some(vec![1.0, 0.0]),
        None,
        0.9,
        0.2,
        42,
        true,
        false,
        false,
    )
    .expect("merge slerp");

    let bytes = std::fs::read(&out).expect("read");
    let reader = AprV2Reader::from_bytes(&bytes).expect("valid APR v2");
    let w = reader.get_f32_tensor("w").expect("tensor w");
    assert!((w[0] - 1.0).abs() < 1e-4 && w[1].abs() < 1e-4, "{w:?}");
}

#[test]
fn cli_merge_refuses_ignored_weights_on_average_and_ties() {
    let dir = tempfile::tempdir().expect("tempdir");
    let a = dir.path().join("a.apr");
    let b = dir.path().join("b.apr");
    let base = dir.path().join("base.apr");
    let out = dir.path().join("out.apr");
    write_tiny_apr(&a, &[1.0, 0.0]);
    write_tiny_apr(&b, &[0.0, 1.0]);
    write_tiny_apr(&base, &[0.0, 0.0]);

    for (strategy, base_opt, plan) in [
        ("average", None, false),
        ("average", None, true),
        ("ties", Some(base.clone()), false),
        ("ties", Some(base), true),
    ] {
        let err = run(
            &[a.clone(), b.clone()],
            strategy,
            Some(&out),
            Some(vec![0.7, 0.3]),
            base_opt,
            0.9,
            0.2,
            42,
            true,
            plan,
            false,
        )
        .expect_err("must refuse --weights when strategy ignores it");
        assert!(
            err.to_string().contains("--weights"),
            "{strategy} (plan={plan}): {err}"
        );
        assert!(!out.exists(), "{strategy} wrote output");
    }
}

#[test]
fn cli_merge_plan_refuses_unwritable_output_and_invalid_options() {
    let dir = tempfile::tempdir().expect("tempdir");
    let a = dir.path().join("a.apr");
    let b = dir.path().join("b.apr");
    let c = dir.path().join("c.apr");
    write_tiny_apr(&a, &[1.0, 0.0]);
    write_tiny_apr(&b, &[0.0, 1.0]);
    write_tiny_apr(&c, &[0.5, 0.5]);

    // Unsupported output format (.gguf) refused in --plan
    let gguf = dir.path().join("out.gguf");
    assert!(run(
        &[a.clone(), b.clone()],
        "average",
        Some(&gguf),
        None,
        None,
        0.9,
        0.2,
        42,
        true,
        true,
        false,
    )
    .is_err());

    // SLERP with 3 models refused in --plan
    assert!(run(
        &[a.clone(), b.clone(), c],
        "slerp",
        None,
        None,
        None,
        0.9,
        0.2,
        42,
        true,
        true,
        false,
    )
    .is_err());

    // TIES without --base-model refused in --plan
    assert!(run(
        &[a.clone(), b.clone()],
        "ties",
        None,
        None,
        None,
        0.9,
        0.2,
        42,
        true,
        true,
        false,
    )
    .is_err());

    // Single SLERP weight out of [0, 1] refused in --plan
    assert!(run(
        &[a.clone(), b.clone()],
        "slerp",
        None,
        Some(vec![1.5]),
        None,
        0.9,
        0.2,
        42,
        true,
        true,
        false,
    )
    .is_err());

    // DARE delta scales [0, 0] and [1, 1] remain valid and un-normalized in CLI.
    let base = dir.path().join("base.apr");
    write_tiny_apr(&base, &[2.0, 3.0]);
    let out_zero = dir.path().join("dare_zero.apr");
    run(
        &[a, b],
        "dare",
        Some(&out_zero),
        Some(vec![0.0, 0.0]),
        Some(base),
        0.5,
        0.2,
        42,
        true,
        false,
        false,
    )
    .expect("DARE with [0,0] delta scale must succeed");
    let reader =
        AprV2Reader::from_bytes(&std::fs::read(&out_zero).expect("read")).expect("valid APR v2");
    assert_eq!(reader.get_f32_tensor("w"), Some(vec![2.0, 3.0]));
}
