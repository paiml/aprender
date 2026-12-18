use super::{eval_session_force_cpu, eval_session_force_cpu_for, load_qwen35_session_with};
use crate::commands::bench::qwen4_cuda_notice;
use crate::error::CliError;

fn record_loader(
    tag: &'static str,
    force_cpu: bool,
) -> std::result::Result<(&'static str, bool), &'static str> {
    Ok((tag, force_cpu))
}

fn fail_loader(_tag: &'static str, _force_cpu: bool) -> std::result::Result<(), &'static str> {
    Err("boom")
}

#[test]
fn eval_session_force_cpu_matches_build_features_and_truth_table() {
    assert!(!eval_session_force_cpu_for(true));
    assert!(eval_session_force_cpu_for(false));

    let (tag, passed) = load_qwen35_session_with("mapped", record_loader).expect("ok");
    assert_eq!(tag, "mapped");
    #[cfg(not(feature = "cuda"))]
    {
        assert!(eval_session_force_cpu());
        assert!(passed);
    }
    #[cfg(feature = "cuda")]
    {
        assert!(!eval_session_force_cpu());
        assert!(!passed);
    }
    let err = load_qwen35_session_with("mapped", fail_loader).unwrap_err();
    assert!(
        matches!(err, CliError::ValidationFailed(ref s) if s == "Qwen3.5 hybrid: boom"),
        "expected ValidationFailed, got: {err:?}"
    );
    assert_eq!(err.exit_code_value(), 5);

    // Benchmark CUDA notice truth table (kills `use_cuda && !quiet` -> `!quiet` or `use_cuda`).
    assert!(qwen4_cuda_notice(true, false).is_some());
    assert!(qwen4_cuda_notice(true, true).is_none());
    assert!(qwen4_cuda_notice(false, false).is_none());
    assert!(qwen4_cuda_notice(false, true).is_none());
}

#[cfg(feature = "inference")]
#[test]
fn qwen35_eval_open_seam_and_gguf_bench_mmap_error_propagate() {
    use super::run_qwen35_session_evaluation_with;
    use crate::commands::bench::mmap_gguf_for_bench;
    use crate::commands::eval::{Dataset, EvalConfig};
    use aprender::format::gguf::{export_tensors_to_gguf, GgmlType, GgufTensor, GgufValue};
    use realizar::gguf::MappedGGUFModel;
    use std::path::Path;
    use std::time::Instant;
    use tempfile::NamedTempFile;

    let mut gguf = NamedTempFile::with_suffix(".gguf").expect("temp gguf");
    let t = GgufTensor {
        name: "a.weight".to_string(),
        shape: vec![4],
        dtype: GgmlType::F32,
        data: vec![0u8; 16],
    };
    let meta = vec![(
        "general.architecture".to_string(),
        GgufValue::String("qwen35".to_string()),
    )];
    export_tensors_to_gguf(&mut gguf, &[t], &meta).expect("export gguf");
    let mapped = MappedGGUFModel::from_path(gguf.path()).expect("mmap gguf");
    let cfg = EvalConfig {
        dataset: Dataset::WikiText2,
        text: Some("hello world".to_string()),
        max_tokens: 8,
        threshold: 20.0,
    };
    let mut recorded_force_cpu = None;
    let mut recorded_tensors = 0usize;
    let err = run_qwen35_session_evaluation_with(&mapped, &cfg, true, Instant::now(), |m, fc| {
        recorded_force_cpu = Some(fc);
        recorded_tensors = m.model.tensors.len();
        Err::<_, &'static str>("seam_boom")
    })
    .unwrap_err();
    assert_eq!(recorded_tensors, 1);
    #[cfg(not(feature = "cuda"))]
    assert_eq!(recorded_force_cpu, Some(true));
    #[cfg(feature = "cuda")]
    assert_eq!(recorded_force_cpu, Some(false));
    assert!(
        matches!(err, CliError::ValidationFailed(ref s) if s == "Qwen3.5 hybrid: seam_boom"),
        "expected ValidationFailed, got: {err:?}"
    );
    assert_eq!(err.exit_code_value(), 5);

    // Mmap failure in mmap_gguf_for_bench propagates as ValidationFailed (exit 5).
    let Err(berr) = mmap_gguf_for_bench(Path::new("/nonexistent/q4_verb_04_missing.gguf")) else {
        panic!("expected mmap failure for missing file");
    };
    assert!(
        matches!(berr, CliError::ValidationFailed(ref s) if s.contains("Failed to mmap model:")),
        "expected mmap ValidationFailed, got: {berr:?}"
    );
    assert_eq!(berr.exit_code_value(), 5);
}
