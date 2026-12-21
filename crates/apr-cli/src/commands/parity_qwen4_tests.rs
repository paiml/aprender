// #8079: unit tests for Qwen4 (`qwen4exp`) parity dispatch, refusal lifting, and step measurement.

#[cfg(all(test, feature = "inference"))]
mod parity_qwen4_tests {
    use super::{
        is_qwen4_parity_arch, measure_qwen4_steps, parity_arm, parity_refusal_for, ParityArm,
        Verdict,
    };
    use crate::error::CliError;

    #[test]
    fn qwen4_parity_arch_admits_ascii_spellings_and_rejects_non_ascii_and_others() {
        for arch in [
            "qwen4exp",
            "qwen4",
            "qwen4_exp",
            "qwen4moe",
            "qwen4_moe",
            "QWEN4EXP",
        ] {
            assert!(is_qwen4_parity_arch(arch), "{arch} must be admitted");
            assert_eq!(
                parity_arm(arch),
                ParityArm::Qwen4,
                "{arch} must route to ParityArm::Qwen4"
            );
            assert!(
                parity_refusal_for(arch, Vec::<&str>::new()).is_none(),
                "{arch} must not be refused by parity_refusal_for"
            );
        }
        for rejected in [
            "日本語",
            "qwen4exp\u{00e9}",
            "qwen3_5moe",
            "qwen3moe",
            "qwen35",
            "llama",
            "",
        ] {
            assert!(
                !is_qwen4_parity_arch(rejected),
                "{rejected:?} must not match Qwen4"
            );
            assert_ne!(
                parity_arm(rejected),
                ParityArm::Qwen4,
                "{rejected:?} must not take Qwen4 arm"
            );
        }
        assert!(parity_refusal_for("qwen3_5moe", Vec::<&str>::new()).is_some());
        let msg = crate::commands::parity_per_op::per_op_refusal("qwen4exp")
            .expect("qwen4exp must be refused by --per-op");
        assert!(msg.contains("Qwen4 (qwen4exp)"), "got: {msg}");
    }

    #[test]
    fn measure_qwen4_steps_rejects_empty_tokens() {
        let err = measure_qwen4_steps(&[], |_| Ok(vec![1.0]), |_| Ok(vec![1.0]), false)
            .err()
            .expect("empty tokens must error");
        assert!(matches!(err, CliError::ValidationFailed(_)));
        assert_eq!(err.exit_code(), std::process::ExitCode::from(5));
        assert_eq!(
            err.to_string(),
            "Validation failed: Qwen4 parity requires at least 1 token"
        );
    }

    #[test]
    fn measure_qwen4_steps_computes_pass_and_preserves_cpu_gpu_order() {
        let mut cpu_seen = Vec::new();
        let mut gpu_seen = Vec::new();
        let metrics = measure_qwen4_steps(
            &[11, 22],
            |t| {
                cpu_seen.push(t);
                Ok(if t == 11 {
                    vec![0.1, 2.0, 0.2]
                } else {
                    vec![3.0, 0.1, 0.2]
                })
            },
            |t| {
                gpu_seen.push(t);
                Ok(if t == 11 {
                    vec![0.1, 2.0, 0.2]
                } else {
                    vec![0.2, 0.1, 3.0]
                })
            },
            true,
        )
        .expect("measurement succeeds");
        assert_eq!(cpu_seen, vec![11, 22]);
        assert_eq!(gpu_seen, vec![11, 22]);
        assert_eq!(metrics.len(), 2);
        assert_eq!(metrics[0].position, 0);
        assert_eq!(metrics[0].token_id, 11);
        assert_eq!(metrics[0].cpu_argmax, 1);
        assert_eq!(metrics[0].gpu_argmax, 1);
        assert!((metrics[0].cosine_similarity - 1.0).abs() < 1e-6);
        assert_eq!(metrics[0].verdict(), Verdict::Pass);
        // Position 1: CPU argmax is 0, GPU argmax is 2 — kills cpu/gpu swap mutants.
        assert_eq!(metrics[1].position, 1);
        assert_eq!(metrics[1].token_id, 22);
        assert_eq!(metrics[1].cpu_argmax, 0);
        assert_eq!(metrics[1].gpu_argmax, 2);
        assert!(metrics[1].verdict().is_fail());
    }

    #[test]
    fn measure_qwen4_steps_propagates_cpu_and_gpu_errors_with_position() {
        let mut gpu_calls = 0usize;
        let err = measure_qwen4_steps(
            &[10, 20],
            |t| {
                if t == 20 {
                    Err("cpu boom".into())
                } else {
                    Ok(vec![1.0, 0.0])
                }
            },
            |_| {
                gpu_calls += 1;
                Ok(vec![1.0, 0.0])
            },
            false,
        )
        .err()
        .expect("cpu error must propagate");
        assert_eq!(
            gpu_calls, 1,
            "gpu_step must not run after cpu_step fails at pos 1"
        );
        assert_eq!(err.exit_code(), std::process::ExitCode::from(8));
        assert_eq!(
            err.to_string(),
            "Inference failed: Qwen4 CPU forward failed at pos 1: cpu boom"
        );

        let gpu_err = measure_qwen4_steps(
            &[10],
            |_| Ok(vec![1.0, 0.0]),
            |_| Err("gpu oops".into()),
            false,
        )
        .err()
        .expect("gpu error must propagate");
        assert_eq!(gpu_err.exit_code(), std::process::ExitCode::from(8));
        assert_eq!(
            gpu_err.to_string(),
            "Inference failed: Qwen4 GPU forward failed at pos 0: gpu oops"
        );
    }

    #[test]
    fn run_qwen4_wires_open_32k_cuda_and_shared_outcome_verbatim() {
        let src = include_str!("parity_qwen4.rs");
        let start = src.find("fn run_qwen4(").expect("run_qwen4 present");
        let body = &src[start..];
        for needle in [
            "let max_seq = tokens.len().saturating_add(1);",
            "Qwen4CpuRunner::open_32k(file, max_seq)",
            "Qwen4CpuRunner::open_32k_cuda(file, max_seq, 0)",
            "CliError::BackendUnavailable(format!(\"Qwen4 CUDA load failed: {e}\"))",
            "measure_qwen4_steps(\n        tokens,\n        |t| cpu.forward_token(t),\n        |t| gpu.forward_token(t),\n        verbose,\n    )?;",
            "emit_parity_outcome(file, &metrics, h, nh, nkv, json)",
        ] {
            assert!(body.contains(needle), "run_qwen4 missing `{needle}`");
        }
    }
}
