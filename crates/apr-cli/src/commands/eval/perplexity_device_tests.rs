use super::{eval_session_force_cpu, eval_session_force_cpu_for, load_qwen35_session_with};
use crate::commands::bench::{log_qwen4_cuda_notice, qwen4_cuda_notice};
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

    // Benchmark CUDA notice truth table + injectable emitter exact text.
    let expected = "Note: qwen4exp CUDA session pending Pillar 1; running Qwen4CpuSession on CPU.";
    assert_eq!(qwen4_cuda_notice(true, false), Some(expected));
    assert!(qwen4_cuda_notice(true, true).is_none());
    assert!(qwen4_cuda_notice(false, false).is_none());
    assert!(qwen4_cuda_notice(false, true).is_none());

    let mut emitted = Vec::<String>::new();
    log_qwen4_cuda_notice(true, false, |m| emitted.push(m.to_string()));
    log_qwen4_cuda_notice(true, true, |m| emitted.push(m.to_string()));
    log_qwen4_cuda_notice(false, false, |m| emitted.push(m.to_string()));
    assert_eq!(emitted, vec![expected.to_string()]);
}

#[cfg(feature = "inference")]
#[test]
fn qwen35_eval_open_seam_and_gguf_bench_mmap_error_propagate() {
    use super::{
        run_qwen35_session_evaluation, run_qwen35_session_evaluation_with, Qwen35EvalSession,
    };
    use crate::commands::bench::mmap_gguf_for_bench;
    use crate::commands::eval::{Dataset, EvalConfig};
    use aprender::format::gguf::{export_tensors_to_gguf, GgmlType, GgufTensor, GgufValue};
    use realizar::gguf::MappedGGUFModel;
    use std::path::Path;
    use std::time::Instant;
    use tempfile::NamedTempFile;

    struct FakeSession {
        notices: Vec<String>,
        on_gpu: bool,
    }
    impl Qwen35EvalSession for FakeSession {
        fn notices(&self) -> &[String] {
            &self.notices
        }
        fn on_gpu(&self) -> bool {
            self.on_gpu
        }
        fn score_tokens(&mut self, tokens: &[u32]) -> crate::error::Result<(f32, f32)> {
            assert!(tokens.len() >= 2);
            Ok((4.5, 1.504))
        }
    }

    let mut gguf = NamedTempFile::with_suffix(".gguf").expect("temp gguf");
    let t = GgufTensor {
        name: "a.weight".to_string(),
        shape: vec![4],
        dtype: GgmlType::F32,
        data: vec![0u8; 16],
    };
    let meta = vec![
        (
            "general.architecture".to_string(),
            GgufValue::String("qwen35".to_string()),
        ),
        (
            "tokenizer.ggml.tokens".to_string(),
            GgufValue::ArrayString(vec!["a".to_string(), "b".to_string(), "c".to_string()]),
        ),
    ];
    export_tensors_to_gguf(&mut gguf, &[t], &meta).expect("export gguf");
    let mapped = MappedGGUFModel::from_path(gguf.path()).expect("mmap gguf");
    let cfg = EvalConfig {
        dataset: Dataset::WikiText2,
        text: Some("abc".to_string()),
        max_tokens: 8,
        threshold: 20.0,
    };

    // 1. Ok path through run_qwen35_session_evaluation_with with FakeSession.
    let mut recorded_force_cpu = None;
    let ok_res =
        run_qwen35_session_evaluation_with(&mapped, &cfg, true, Instant::now(), |m, fc| {
            recorded_force_cpu = Some(fc);
            assert_eq!(m.model.tensors.len(), 1);
            Ok::<_, &'static str>(FakeSession {
                notices: vec!["fake notice".to_string()],
                on_gpu: !fc,
            })
        })
        .expect("fake session eval ok");
    #[cfg(not(feature = "cuda"))]
    assert_eq!(recorded_force_cpu, Some(true));
    #[cfg(feature = "cuda")]
    assert_eq!(recorded_force_cpu, Some(false));
    assert!((ok_res.perplexity - 4.5).abs() < 1e-6);
    assert!(ok_res.passed);
    assert!(ok_res.tokens_evaluated >= 2);

    // 2. Err path through run_qwen35_session_evaluation_with.
    let err = run_qwen35_session_evaluation_with(&mapped, &cfg, true, Instant::now(), |_, _| {
        Err::<FakeSession, &'static str>("seam_boom")
    })
    .unwrap_err();
    assert!(
        matches!(err, CliError::ValidationFailed(ref s) if s == "Qwen3.5 hybrid: seam_boom"),
        "expected ValidationFailed, got: {err:?}"
    );
    assert_eq!(err.exit_code_value(), 5);

    // 3. Real production run_qwen35_session_evaluation call site exercises Qwen35Session::load.
    let prod_err = run_qwen35_session_evaluation(&mapped, &cfg, true, Instant::now()).unwrap_err();
    assert!(
        matches!(prod_err, CliError::ValidationFailed(ref s) if s.starts_with("Qwen3.5 hybrid:")),
        "expected Qwen3.5 hybrid error, got: {prod_err:?}"
    );
    assert_eq!(prod_err.exit_code_value(), 5);

    // 4. Mmap failure in mmap_gguf_for_bench propagates as ValidationFailed (exit 5).
    let Err(berr) = mmap_gguf_for_bench(Path::new("/nonexistent/q4_verb_04_missing.gguf")) else {
        panic!("expected mmap failure for missing file");
    };
    assert!(
        matches!(berr, CliError::ValidationFailed(ref s) if s.contains("Failed to mmap model:")),
        "expected mmap ValidationFailed, got: {berr:?}"
    );
    assert_eq!(berr.exit_code_value(), 5);
}
