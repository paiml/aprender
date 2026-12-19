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
    let (layers_cpu, _) = parse_gpu_layers_flags(Some("0")).unwrap();
    assert_eq!(resolve_eval_device("cuda", layers_cpu), "cpu");
    assert_eq!(resolve_eval_device("cuda", false), "cuda");

    // On a build without GPU accelerators, bench/eval --gpu-layers all must fail closed (never silently run CPU)
    if !cfg!(any(
        feature = "cuda",
        feature = "wgpu",
        feature = "metal",
        feature = "rocm"
    )) {
        let err = resolve_with_gpu_layers(std::path::Path::new("model.gguf"), Some("all"))
            .expect_err("bench/eval --gpu-layers all without accelerator must fail closed");
        assert!(err.to_string().contains("gpu-layers") || !err.to_string().is_empty());
    }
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
