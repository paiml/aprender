//! Tests for honest wall-clock + per-part telemetry in `apr profile`.

use super::*;
use std::collections::BTreeSet;

#[cfg(all(feature = "inference", feature = "training"))]
fn assert_cpu_measured(results: &RealProfileResults, passes: usize) -> BTreeSet<String> {
    let m = results.measured.as_ref().expect("measured must be Some");
    let sum: f64 = m.parts.iter().map(|(_, ms)| *ms).sum();
    assert!(
        (sum + m.unaccounted_ms - m.wall_ms).abs() < 1e-9,
        "sum ({sum}) + unaccounted ({}) != wall ({})",
        m.unaccounted_ms,
        m.wall_ms
    );
    assert!(m.unaccounted_ms >= 0.0, "unaccounted must be >= 0");
    assert!(m.load_ms > 0.0, "load_ms must be > 0");

    let names: BTreeSet<String> = m.parts.iter().map(|(n, _)| n.clone()).collect();
    assert!(
        names.contains("ResidualAdd"),
        "expected ResidualAdd in parts: {names:?}"
    );

    let lm = results
        .hotspots
        .iter()
        .find(|h| h.name == "LmHead")
        .expect("LmHead hotspot");
    assert_eq!(lm.count, passes);

    let res = results
        .hotspots
        .iter()
        .find(|h| h.name == "ResidualAdd")
        .expect("ResidualAdd hotspot");
    assert_eq!(res.count, 2 * results.num_layers * passes);

    assert!(
        results.per_layer_us.is_empty(),
        "no per-layer time is measured"
    );

    // JSON round-trip and focus invariance on parts.
    let v: serde_json::Value =
        serde_json::from_str(&json_results(results)).expect("valid profile JSON");
    assert_eq!(v["backend"], "cpu");
    assert!(v["ttft_ms"].is_null());
    assert_eq!(
        v["parts"].as_array().expect("parts array").len(),
        m.parts.len()
    );
    assert!(v["per_layer_us"].is_null());
    let filtered = filter_results_by_focus(results, ProfileFocus::Mlp);
    let fv: serde_json::Value =
        serde_json::from_str(&json_results(&filtered)).expect("valid filtered JSON");
    assert_eq!(
        fv["parts"].as_array().expect("unfiltered parts").len(),
        m.parts.len()
    );

    names
}

#[test]
#[cfg(all(feature = "inference", feature = "training"))]
fn gguf_and_apr_cpu_share_measured_parts_and_counts() {
    let dir = tempfile::tempdir().expect("tempdir");
    let st = crate::commands::finetune_base::tests::write_tiny_safetensors(
        dir.path(),
        "tiny.safetensors",
    );
    let gguf = dir.path().join("tiny.gguf");
    std::fs::write(
        &gguf,
        crate::commands::finetune_base::tests::tiny_gguf_bytes(),
    )
    .expect("write tiny gguf");
    let apr = dir.path().join("tiny.apr");
    aprender::format::apr_import(
        &st.display().to_string(),
        &apr,
        aprender::format::ImportOptions::default(),
    )
    .expect("import safetensors to apr");

    let passes = 3;
    let gguf_res = profile_gguf_real(&gguf, 1, passes).expect("profile gguf");
    let apr_res = profile_apr_real(&apr, 1, passes).expect("profile apr");

    let gguf_names = assert_cpu_measured(&gguf_res, passes);
    let apr_names = assert_cpu_measured(&apr_res, passes);
    assert_eq!(
        gguf_names, apr_names,
        "GGUF and APR must emit the same set of part names"
    );
}

#[test]
fn measured_new_refuses_double_counting_and_invalid_inputs() {
    // Same part listed twice so sum > wall_ms.
    let err = Measured::new(
        10.0,
        vec![("QkvProjection".into(), 6.0), ("QkvProjection".into(), 6.0)],
        1.0,
    )
    .expect_err("double-counted parts must be refused");
    assert!(err.contains("a part is counted twice"), "{err}");

    // Non-positive or non-finite wall_ms.
    for bad_wall in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(
            Measured::new(bad_wall, vec![("Op".into(), 0.0)], 0.0).is_err(),
            "wall_ms={bad_wall} must be refused"
        );
    }

    // No parts.
    assert!(Measured::new(10.0, vec![], 0.0).is_err());

    // Negative or non-finite part time.
    for bad_part in [-0.01, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(
            Measured::new(10.0, vec![("Op".into(), bad_part)], 0.0).is_err(),
            "part={bad_part} must be refused"
        );
    }

    // Valid measurement computes unaccounted_ms accurately.
    let ok = Measured::new(10.0, vec![("A".into(), 6.0), ("B".into(), 3.5)], 2.0)
        .expect("valid measurement");
    assert!((ok.unaccounted_ms - 0.5).abs() < 1e-12);
    assert!(!ok.unaccounted_high());
}

#[test]
fn unaccounted_above_10_percent_flag_in_json_and_text() {
    let low = Measured::new(10.0, vec![("Op".into(), 9.5)], 1.0).expect("low");
    let edge = Measured::new(10.0, vec![("Op".into(), 9.0)], 1.0).expect("edge");
    let high = Measured::new(10.0, vec![("Op".into(), 8.0)], 1.0).expect("high");

    assert!(!low.unaccounted_high());
    assert!(!edge.unaccounted_high());
    assert!(high.unaccounted_high());

    let mk = |m: Measured| RealProfileResults {
        model_path: "m.gguf".to_string(),
        architecture: "llama".to_string(),
        backend: "cpu".to_string(),
        is_real_data: true,
        measured: Some(m),
        ..Default::default()
    };

    let low_json: serde_json::Value =
        serde_json::from_str(&json_results(&mk(low.clone()))).expect("low json");
    assert_eq!(
        low_json["unaccounted_above_10_percent"],
        serde_json::json!(false)
    );
    assert!(low_json["per_layer_us"].is_null());
    assert!(low_json["ttft_ms"].is_null());

    let high_json: serde_json::Value =
        serde_json::from_str(&json_results(&mk(high.clone()))).expect("high json");
    assert_eq!(
        high_json["unaccounted_above_10_percent"],
        serde_json::json!(true)
    );

    let low_text = wall_clock_text(Some(&low));
    assert!(!low_text.contains("Warning:"), "{low_text}");
    let high_text = wall_clock_text(Some(&high));
    assert!(high_text.contains("Warning:"), "{high_text}");
    assert!(wall_clock_text(None).contains("not measured"));
}

#[test]
#[cfg(all(feature = "inference", feature = "training"))]
fn safetensors_without_sibling_is_unmeasured_and_fails_cli_entry_points() {
    let st_dir = tempfile::tempdir().expect("st tempdir");
    let st = crate::commands::finetune_base::tests::write_tiny_safetensors(
        st_dir.path(),
        "lonely.safetensors",
    );

    let res = profile_safetensors_real(&st, 1, 2).expect("static analysis fallback");
    assert!(res.measured.is_none());

    let v: serde_json::Value =
        serde_json::from_str(&json_results(&res)).expect("safetensors JSON must parse");
    for key in [
        "wall_ms",
        "parts",
        "unaccounted_ms",
        "unaccounted_above_10_percent",
        "load_ms",
        "ttft_ms",
        "per_layer_us",
    ] {
        assert!(v[key].is_null(), "{key} must be null, got {}", v[key]);
    }
    assert!(v["timing"]["avg_inference_us"].is_null());
    assert!(v["timing"]["throughput_tok_s"].is_null());

    let run_err = run(
        &st,
        false,
        OutputFormat::Json,
        ProfileFocus::All,
        false,
        10.0,
        None,
        false,
        false,
        false,
        false,
        None,
        1,
        2,
        1,
        false,
        true,
    )
    .expect_err("run() must fail when unmeasured");
    assert!(run_err.to_string().contains("not measured"), "{run_err}");

    let ci_err = run_ci(
        &st,
        OutputFormat::Json,
        &CiAssertions {
            max_p99_ms: Some(100.0),
            ..Default::default()
        },
        1,
        2,
    )
    .expect_err("run_ci() must fail before judging assertions");
    assert!(ci_err.to_string().contains("not measured"), "{ci_err}");

    let gguf_dir = tempfile::tempdir().expect("gguf tempdir");
    let gguf = gguf_dir.path().join("ok.gguf");
    std::fs::write(
        &gguf,
        crate::commands::finetune_base::tests::tiny_gguf_bytes(),
    )
    .expect("write gguf");
    std::fs::copy(
        st_dir.path().join("tokenizer.json"),
        gguf_dir.path().join("tokenizer.json"),
    )
    .expect("copy tokenizer");

    let cmp_a = run_cross_format_comparison(&st, &gguf, 1, 2, 1, true)
        .expect_err("comparison must fail when left side is unmeasured");
    assert!(cmp_a.to_string().contains("not measured"), "{cmp_a}");

    let cmp_b = run_cross_format_comparison(&gguf, &st, 1, 2, 1, true)
        .expect_err("comparison must fail when right side is unmeasured");
    assert!(cmp_b.to_string().contains("not measured"), "{cmp_b}");
}

/// The timed path computes what the untimed one computes.
#[test]
#[cfg(all(feature = "inference", feature = "training"))]
fn timed_forward_gives_the_same_logits_as_the_plain_one() {
    let dir = tempfile::tempdir().expect("tempdir");
    let gguf = dir.path().join("tiny.gguf");
    std::fs::write(
        &gguf,
        crate::commands::finetune_base::tests::tiny_gguf_bytes(),
    )
    .expect("write tiny gguf");
    let mapped = MappedGGUFModel::from_path(&gguf).expect("map");
    let model = OwnedQuantizedModel::from_mapped(&mapped).expect("model");

    let tokens = [1, 5, 9];
    let plain = model.forward(&tokens).expect("forward");
    let timed = model
        .forward_profiled(&tokens, &mut BrickProfiler::new())
        .expect("forward_profiled");

    assert_eq!(plain.len(), timed.len());
    for (a, b) in plain.iter().zip(&timed) {
        assert!((a - b).abs() < 1e-4, "{a} != {b}");
    }
}
