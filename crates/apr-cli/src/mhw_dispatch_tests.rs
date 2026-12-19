//! MHW-00b unit tests: `--gpu-layers` on `apr run`/`bench`/`eval` and fail-closed
//! explicit `--backend` refusal (zero silent CPU fallback).

use crate::{
    check_run_backend, parse_gpu_layers_flags, resolve_eval_device, resolve_with_gpu_layers, Cli,
    Commands, ExtendedCommands,
};
use clap::Parser;

fn with_large_stack(f: impl FnOnce() + Send + 'static) {
    std::thread::Builder::new()
        .stack_size(16 * 1024 * 1024)
        .spawn(f)
        .expect("spawn test thread")
        .join()
        .expect("test thread panicked");
}

#[test]
fn mhw_00b_run_parses_gpu_layers_and_backends() {
    with_large_stack(|| {
        let cli = Cli::try_parse_from([
            "apr",
            "run",
            "model.gguf",
            "--backend",
            "auto",
            "--gpu-layers",
            "all",
        ])
        .expect("apr run --backend auto --gpu-layers all must parse");
        match *cli.command {
            Commands::Run {
                gpu_layers,
                backend,
                ..
            } => {
                assert_eq!(gpu_layers.as_deref(), Some("all"));
                assert_eq!(backend.backend.as_deref(), Some("auto"));
            }
            other => panic!("expected Commands::Run, got {other:?}"),
        }
    });
}

#[test]
fn mhw_00b_bench_and_eval_parse_gpu_layers() {
    with_large_stack(|| {
        let bench = Cli::try_parse_from(["apr", "bench", "model.gguf", "--gpu-layers", "24"])
            .expect("apr bench --gpu-layers 24 must parse");
        match *bench.command {
            Commands::Extended(ExtendedCommands::Bench { gpu_layers, .. }) => {
                assert_eq!(gpu_layers.as_deref(), Some("24"));
            }
            other => panic!("expected ExtendedCommands::Bench, got {other:?}"),
        }

        let eval = Cli::try_parse_from(["apr", "eval", "model.gguf", "--gpu-layers", "0"])
            .expect("apr eval --gpu-layers 0 must parse");
        match *eval.command {
            Commands::Extended(ExtendedCommands::Eval { gpu_layers, .. }) => {
                assert_eq!(gpu_layers.as_deref(), Some("0"));
            }
            other => panic!("expected ExtendedCommands::Eval, got {other:?}"),
        }
    });
}

#[test]
fn mhw_00b_parse_gpu_layers_flags_semantics() {
    assert_eq!(parse_gpu_layers_flags(None).unwrap(), (false, false));
    assert_eq!(parse_gpu_layers_flags(Some("0")).unwrap(), (true, false));
    assert_eq!(parse_gpu_layers_flags(Some("all")).unwrap(), (false, true));
    assert_eq!(
        parse_gpu_layers_flags(Some("auto")).unwrap(),
        (false, false)
    );
    assert!(parse_gpu_layers_flags(Some("banana")).is_err());
}

#[test]
fn mhw_00b_run_partial_gpu_layers_fails_closed() {
    let err = parse_gpu_layers_flags(Some("16"))
        .expect_err("partial --gpu-layers 16 must fail closed rather than silently dropping N");
    assert!(
        err.to_string().contains("16"),
        "error must name dropped count: {err}"
    );
}

#[test]
fn mhw_00b_eval_gpu_layers_zero_forces_cpu_device() {
    let (layers_cpu, layers_accel) = parse_gpu_layers_flags(Some("0")).unwrap();
    assert_eq!(resolve_eval_device("cuda", layers_cpu, layers_accel), "cpu");
    assert_eq!(resolve_eval_device("cuda", false, false), "cuda");
    assert_eq!(resolve_eval_device("cpu", false, false), "cpu");
    assert_eq!(resolve_eval_device("cpu", false, true), "cuda");

    // --backend auto combined with --gpu or --gpu-layers all must still request AnyAccelerator
    let req = crate::registry::Request {
        no_gpu: false,
        gpu: false,
        backend: Some("auto"),
        layers_want_accelerator: true,
    };
    assert_eq!(req.wanted(), crate::registry::Wanted::AnyAccelerator);
    let req_gpu = crate::registry::Request {
        no_gpu: false,
        gpu: true,
        backend: Some("auto"),
        layers_want_accelerator: false,
    };
    assert_eq!(req_gpu.wanted(), crate::registry::Wanted::AnyAccelerator);

    // Pin registry::Request::wanted() for wgpu, metal, rocm, hybrid, and distributed backends
    for (b, want) in [
        ("wgpu", crate::registry::Wanted::Kind("wgpu")),
        ("metal", crate::registry::Wanted::Kind("metal")),
        ("rocm", crate::registry::Wanted::Kind("hip")),
        ("hybrid", crate::registry::Wanted::Kind("hybrid")),
        ("distributed", crate::registry::Wanted::Kind("distributed")),
    ] {
        let r = crate::registry::Request {
            no_gpu: false,
            gpu: false,
            backend: Some(b),
            layers_want_accelerator: false,
        };
        assert_eq!(r.wanted(), want, "wanted() mismatch for backend={b}");
    }

    // Pin effective_no_gpu tuple (true, false) for cpu, no-gpu, --gpu-layers 0, and --gpu --gpu-layers 0
    assert_eq!(
        crate::run_accel_plan(false, false, Some("cpu"), None).expect("cpu"),
        (true, false)
    );
    assert_eq!(
        crate::run_accel_plan(false, true, None, None).expect("no-gpu"),
        (true, false)
    );
    assert_eq!(
        crate::run_accel_plan(false, false, None, Some("0")).expect("gl0"),
        (true, false)
    );
    assert_eq!(
        crate::run_accel_plan(true, false, None, Some("0")).expect("gpu+gl0"),
        (false, false)
    );
    assert_eq!(
        crate::run_accel_plan(true, true, None, None).expect("gpu+no-gpu"),
        (false, false)
    );
    assert!(crate::run_accelerator_forced(false, false, None, true));
    assert!(!crate::run_accelerator_forced(false, false, None, false));
    assert!(crate::run_accelerator_forced(
        false,
        false,
        Some("metal"),
        false
    ));
    // Default-build pin through run_accel_decision kills layers_want_accel->false at the call site
    assert_eq!(
        crate::run_accel_decision(false, false, None, Some("all")).expect("decision all"),
        (true, false, true)
    );
    // S1-S4: pin backend, no_gpu, layers_force_cpu, and check_run_backend inside run_accel_plan
    assert_eq!(
        crate::run_accel_plan(false, false, Some("gpu"), None).expect("gpu backend"),
        (false, true)
    );
    assert_eq!(
        crate::run_accel_plan(false, true, Some("gpu"), None).expect("no-gpu + gpu backend"),
        (true, false)
    );
    assert_eq!(
        crate::run_accel_plan(false, false, Some("gpu"), Some("0")).expect("gl0 + gpu backend"),
        (true, false)
    );
    assert!(
        crate::run_accel_plan(false, false, Some("metal"), None).is_err(),
        "unbuilt explicit --backend metal must fail check_run_backend"
    );
    assert_eq!(
        crate::run_accel_plan(false, true, None, Some("0")).expect("no-gpu+gl0"),
        (true, false)
    );
    assert_eq!(
        crate::run_accel_plan(false, false, Some("auto"), None).expect("auto"),
        (false, false)
    );
    #[cfg(not(any(feature = "cuda", feature = "wgpu")))]
    assert!(matches!(
        crate::run_accel_plan(true, false, None, None),
        Err(crate::error::CliError::FeatureDisabled(_))
    ));

    // --backend cpu --gpu-layers all and --no-gpu --gpu-layers all must fail with ValidationFailed
    let err_cpu = crate::run_accel_plan(false, false, Some("cpu"), Some("all"))
        .expect_err("--backend cpu --gpu-layers all must fail");
    assert!(
        matches!(err_cpu, crate::error::CliError::ValidationFailed(_)),
        "expected ValidationFailed, got {err_cpu:?}"
    );
    let err_nogpu = crate::run_accel_plan(false, true, None, Some("all"))
        .expect_err("--no-gpu --gpu-layers all must fail");
    assert!(
        matches!(err_nogpu, crate::error::CliError::ValidationFailed(_)),
        "expected ValidationFailed, got {err_nogpu:?}"
    );
    // Both --no-gpu AND --backend cpu with --gpu-layers all must fail (kills || -> ^)
    let err_both = crate::run_accel_plan(false, true, Some("cpu"), Some("all"))
        .expect_err("--no-gpu --backend cpu --gpu-layers all must fail");
    assert!(
        matches!(err_both, crate::error::CliError::ValidationFailed(_)),
        "expected ValidationFailed, got {err_both:?}"
    );
    // Plain --gpu-layers all without --no-gpu/--backend cpu must NOT return ValidationFailed
    // (kills `(no_gpu || backend_forces_cpu) -> true`; on default build returns FeatureDisabled)
    let res_all = crate::run_accel_plan(false, false, None, Some("all"));
    assert!(
        !matches!(res_all, Err(crate::error::CliError::ValidationFailed(_))),
        "unexpected ValidationFailed on --gpu-layers all: {res_all:?}"
    );
    #[cfg(not(any(feature = "cuda", feature = "wgpu")))]
    assert!(
        matches!(res_all, Err(crate::error::CliError::FeatureDisabled(_))),
        "expected FeatureDisabled on default build, got {res_all:?}"
    );
    #[cfg(any(feature = "cuda", feature = "wgpu"))]
    assert_eq!(res_all.expect("gpu build --gpu-layers all"), (false, true));

    let tmp_dir = std::env::temp_dir().join(format!("mhw-00b-eval-{}", std::process::id()));
    std::fs::create_dir_all(&tmp_dir).expect("create temp dir");
    let tmp_model = tmp_dir.join("dummy.bin");
    std::fs::write(&tmp_model, b"not-a-valid-model").expect("write dummy model");
    let tmp_jsonl = tmp_dir.join("humaneval.jsonl");
    std::fs::write(
        &tmp_jsonl,
        r#"{"task_id":"HumanEval/0","prompt":"def f():\n","canonical_solution":"    return 1\n","test":"assert f() == 1","entry_point":"f"}"#,
    )
    .expect("write humaneval jsonl");

    // On a build without GPU accelerators, bench/eval --gpu-layers all on an EXISTING file
    // must fail closed with FeatureDisabled (kills deleting accel::ensure_available).
    if !cfg!(any(
        feature = "cuda",
        feature = "wgpu",
        feature = "metal",
        feature = "rocm"
    )) {
        let err = resolve_with_gpu_layers(&tmp_model, Some("all"))
            .expect_err("bench/eval --gpu-layers all without accelerator must fail closed");
        assert!(
            matches!(err, crate::error::CliError::FeatureDisabled(_)),
            "expected FeatureDisabled, got {err:?}"
        );
    }

    // End-to-end ExtendedCommands::Eval dispatch test (kills passing raw `device` at :1558):
    // without CUDA feature, --device cuda fails with "CUDA not available", while
    // --device cuda --gpu-layers 0 forces CPU and never hits the CUDA path.
    if !cfg!(feature = "cuda") {
        let m = tmp_model.to_string_lossy().into_owned();
        let d = tmp_jsonl.to_string_lossy().into_owned();
        with_large_stack(move || {
            let cli_cuda = Cli::try_parse_from([
                "apr",
                "eval",
                &m,
                "--task",
                "humaneval",
                "--data",
                &d,
                "--device",
                "cuda",
            ])
            .expect("parse eval cuda");
            let err_cuda = crate::execute_command(&cli_cuda)
                .expect_err("eval --device cuda without cuda feature must fail");
            assert!(
                err_cuda.to_string().contains("CUDA not available"),
                "expected CUDA error without --gpu-layers 0, got: {err_cuda}"
            );

            let cli_cpu = Cli::try_parse_from([
                "apr",
                "eval",
                &m,
                "--task",
                "humaneval",
                "--data",
                &d,
                "--device",
                "cuda",
                "--gpu-layers",
                "0",
            ])
            .expect("parse eval cuda --gpu-layers 0");
            let err_cpu = crate::execute_command(&cli_cpu)
                .expect_err("dummy gguf must fail on CPU load, not CUDA");
            assert!(
                !err_cpu.to_string().contains("CUDA not available"),
                "--gpu-layers 0 must bypass CUDA path, got: {err_cpu}"
            );
        });
    }

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn mhw_00b_explicit_backend_fail_closed_vs_auto_and_cpu() {
    assert!(check_run_backend(None).is_ok());
    assert!(check_run_backend(Some("auto")).is_ok());
    assert!(check_run_backend(Some("cpu")).is_ok());

    if !cfg!(feature = "metal") {
        assert!(check_run_backend(Some("metal")).is_err());
    }
    if !cfg!(feature = "rocm") {
        assert!(check_run_backend(Some("rocm")).is_err());
    }
    if !cfg!(feature = "wgpu") {
        assert!(check_run_backend(Some("wgpu")).is_err());
    }
    if !cfg!(feature = "cuda") {
        assert!(check_run_backend(Some("cuda")).is_err());
    }
    if !cfg!(any(
        feature = "cuda",
        feature = "wgpu",
        feature = "metal",
        feature = "rocm"
    )) {
        assert!(check_run_backend(Some("hybrid")).is_err());
        assert!(check_run_backend(Some("distributed")).is_err());
    }
}
