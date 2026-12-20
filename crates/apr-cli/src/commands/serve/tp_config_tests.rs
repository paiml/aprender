use super::*;

#[cfg(feature = "inference")]
const TWO_GPU_JSON: &str = r#"{"schema":"apr.backend-registry.v1","discovered_at_unix":1776000000,"source":"fixture","reserve_bytes":0,"reserve_basis":"test","selected":{"kind":"cuda","device_index":0,"reason":"test"},"entries":[
    {"kind":"cuda","api":"cuda-driver","device_index":0,"device_uid":"dev-0","device_name":"GPU0","vendor":"nvidia","vendor_id":4318,"device_type":"discrete-gpu","mem_total":16000000000,"mem_free":16000000000,"mem_kind":{"kind":"discrete"},"compute_class":"sm_89","caps":[],"source":{"kind":"compiled-in"},"status":{"state":"ready"},"transport":null},
    {"kind":"cuda","api":"cuda-driver","device_index":1,"device_uid":"dev-1","device_name":"GPU1","vendor":"nvidia","vendor_id":4318,"device_type":"discrete-gpu","mem_total":16000000000,"mem_free":16000000000,"mem_kind":{"kind":"discrete"},"compute_class":"sm_89","caps":[],"source":{"kind":"compiled-in"},"status":{"state":"ready"},"transport":null}
]}"#;

#[cfg(feature = "inference")]
const ONE_GPU_CPU_JSON: &str = r#"{"schema":"apr.backend-registry.v1","discovered_at_unix":1776000000,"source":"fixture","reserve_bytes":0,"reserve_basis":"test","selected":{"kind":"cuda","device_index":0,"reason":"test"},"entries":[
    {"kind":"cuda","api":"cuda-driver","device_index":0,"device_uid":"dev-0","device_name":"GPU0","vendor":"nvidia","vendor_id":4318,"device_type":"discrete-gpu","mem_total":16000000000,"mem_free":16000000000,"mem_kind":{"kind":"discrete"},"compute_class":"sm_89","caps":[],"source":{"kind":"compiled-in"},"status":{"state":"ready"},"transport":null},
    {"kind":"cpu","api":"cpu","device_index":null,"device_uid":null,"device_name":"Host CPU","vendor":"host","vendor_id":null,"device_type":"cpu","mem_total":null,"mem_free":null,"mem_kind":{"kind":"discrete"},"compute_class":"avx512","caps":[],"source":{"kind":"compiled-in"},"status":{"state":"ready"},"transport":null}
]}"#;

#[test]
fn resolve_tp_pins_every_branch_and_exact_error_text() {
    // auto: 0 or 1 GPU -> SingleDevice; 2+ GPUs -> LocalTensorParallel { world_size: gpus }.
    for spelling in ["auto", "AUTO", " auto "] {
        assert_eq!(
            resolve_tp(spelling, 0).expect("auto 0"),
            TpPlan::SingleDevice
        );
        assert_eq!(
            resolve_tp(spelling, 1).expect("auto 1"),
            TpPlan::SingleDevice
        );
        assert_eq!(
            resolve_tp(spelling, 2).expect("auto 2"),
            TpPlan::LocalTensorParallel { world_size: 2 }
        );
        assert_eq!(
            resolve_tp(spelling, 4).expect("auto 4"),
            TpPlan::LocalTensorParallel { world_size: 4 }
        );
    }

    // Explicit N: 1 -> SingleDevice (even on 0-GPU host), 2 on 4 GPUs -> world_size 2 (NOT 4).
    assert_eq!(
        resolve_tp("1", 0).expect("tp 1 on 0 gpu"),
        TpPlan::SingleDevice
    );
    assert_eq!(
        resolve_tp(" 1 ", 2).expect("tp 1 trimmed"),
        TpPlan::SingleDevice
    );
    assert_eq!(
        resolve_tp("2", 4).expect("tp 2 on 4 gpu"),
        TpPlan::LocalTensorParallel { world_size: 2 }
    );
    assert_eq!(
        resolve_tp("2", 2).expect("tp 2 on 2 gpu"),
        TpPlan::LocalTensorParallel { world_size: 2 }
    );

    // 0 -> InvalidInput (exit 4) with exact message.
    let zero_err = resolve_tp("0", 2).expect_err("--tp 0 must fail");
    assert_eq!(zero_err.exit_code_value(), 4);
    assert_eq!(zero_err.to_string(), "Invalid input: --tp must be >= 1");

    // Non-numeric -> InvalidInput (exit 4) with exact message.
    let bogus_err = resolve_tp(" bogus ", 2).expect_err("non-numeric --tp must fail");
    assert_eq!(bogus_err.exit_code_value(), 4);
    assert_eq!(
        bogus_err.to_string(),
        "Invalid input: --tp expects `auto` or integer >= 1; got \"bogus\""
    );

    // Shortage (n > gpus) -> BackendUnavailable (exit 14) with exact message.
    let short_err = resolve_tp("3", 2).expect_err("--tp 3 on 2 GPUs must fail");
    assert_eq!(short_err.exit_code_value(), 14);
    assert_eq!(
        short_err.to_string(),
        "Backend unavailable: --tp 3 requested but only 2 GPU(s) available"
    );
}

#[cfg(not(feature = "inference"))]
#[test]
fn enforce_tp_for_serve_no_inference_pins_all_tp_cases() {
    let mut cfg = crate::commands::serve::ServerConfig::default();
    assert_eq!(
        enforce_tp_for_serve(&cfg).expect("None -> SingleDevice"),
        TpPlan::SingleDevice
    );
    for ok_tp in ["1", "auto", "AUTO"] {
        cfg.tensor_parallel = Some(ok_tp.into());
        assert_eq!(
            enforce_tp_for_serve(&cfg).expect("1/auto -> SingleDevice on 0-GPU build"),
            TpPlan::SingleDevice
        );
    }
    cfg.tensor_parallel = Some("0".into());
    let zero_err = enforce_tp_for_serve(&cfg).expect_err("--tp 0 must exit 4");
    assert_eq!(zero_err.exit_code_value(), 4);
    assert_eq!(zero_err.to_string(), "Invalid input: --tp must be >= 1");

    cfg.tensor_parallel = Some("banana".into());
    let bad_err = enforce_tp_for_serve(&cfg).expect_err("--tp banana must exit 4");
    assert_eq!(bad_err.exit_code_value(), 4);
    assert_eq!(
        bad_err.to_string(),
        "Invalid input: --tp expects `auto` or integer >= 1; got \"banana\""
    );

    cfg.tensor_parallel = Some("2".into());
    let gpu_err = enforce_tp_for_serve(&cfg).expect_err("--tp 2 on 0-GPU build must exit 14");
    assert_eq!(gpu_err.exit_code_value(), 14);
    assert_eq!(
        gpu_err.to_string(),
        "Backend unavailable: --tp 2 requested but only 0 GPU(s) available"
    );

    // Also drive serve::run directly on non-inference builds to pin serve/mod.rs:335 wiring.
    let model = std::env::temp_dir().join(format!("apr-fuj15c-noinf-{}.gguf", std::process::id()));
    std::fs::write(&model, b"GGUF").expect("write stub gguf");
    let run_gpu_err = crate::commands::serve::run(&model, &cfg)
        .expect_err("serve::run with --tp 2 on non-inference build must exit 14");
    assert_eq!(run_gpu_err.exit_code_value(), 14);
    assert_eq!(
        run_gpu_err.to_string(),
        "Backend unavailable: --tp 2 requested but only 0 GPU(s) available"
    );
    cfg.tensor_parallel = Some("0".into());
    let run_zero_err = crate::commands::serve::run(&model, &cfg)
        .expect_err("serve::run with --tp 0 on non-inference build must exit 4");
    assert_eq!(run_zero_err.exit_code_value(), 4);
    assert_eq!(run_zero_err.to_string(), "Invalid input: --tp must be >= 1");
    let _ = std::fs::remove_file(&model);
}

#[cfg(feature = "inference")]
#[test]
fn enforce_tp_from_registry_pins_auto_degraded_cpu_exclusion_and_errors() {
    let reg_2gpu =
        BackendRegistry::from_fixture_json(TWO_GPU_JSON, "2gpu.json").expect("2gpu fixture");
    let reg_1gpu_cpu = BackendRegistry::from_fixture_json(ONE_GPU_CPU_JSON, "1gpu-cpu.json")
        .expect("1gpu+cpu fixture");

    // None short-circuits to SingleDevice WITHOUT invoking the registry provider
    // (kills eager evaluation or deleting the `let Some(tp_raw) = tp else` early return).
    assert_eq!(
        enforce_tp_from_registry(None, || -> std::result::Result<&BackendRegistry, String> {
            panic!("registry provider must not be invoked when --tp is None")
        })
        .expect("tp=None must short-circuit before invoking registry"),
        TpPlan::SingleDevice
    );
    let default_cfg = crate::commands::serve::ServerConfig::default();
    assert_eq!(
        enforce_tp_for_serve(&default_cfg).expect("default ServerConfig must short-circuit"),
        TpPlan::SingleDevice
    );

    // Registry Err fails closed exit 14 with exact message for all non-None --tp values.
    for tp in ["auto", "0", "1", "2", "bogus"] {
        let e = enforce_tp_from_registry(Some(tp), || Err("registry down".into()))
            .expect_err("registry error must fail closed exit 14");
        assert_eq!(e.exit_code_value(), 14, "{tp:?}");
        assert_eq!(
            e.to_string(),
            "Backend unavailable: backend registry unavailable: registry down"
        );
    }

    // 1 ready GPU + 1 ready CPU -> --tp auto resolves SingleDevice (kills kind != Cpu mutant).
    assert_eq!(
        enforce_tp_from_registry(Some("auto"), || Ok(&reg_1gpu_cpu))
            .expect("1 ready GPU + 1 ready CPU"),
        TpPlan::SingleDevice
    );

    // 1 ready GPU + 1 UNAVAILABLE CPU -> --tp auto still resolves SingleDevice (kills e.kind != Cpu && removal).
    let mut reg_unavail_cpu = reg_1gpu_cpu.clone();
    reg_unavail_cpu.entries[1].status = Status::Unavailable(trueno::registry::Reason::NoDevice);
    assert_eq!(
        enforce_tp_from_registry(Some("auto"), || Ok(&reg_unavail_cpu))
            .expect("1 ready GPU + 1 unavailable CPU must exclude CPU"),
        TpPlan::SingleDevice
    );

    // 1 ready GPU + 1 unavailable GPU -> --tp auto / AUTO / " auto " fails closed exit 14 with exact text.
    let mut reg_degraded = reg_2gpu.clone();
    reg_degraded.entries[1].status = Status::Unavailable(trueno::registry::Reason::NoDevice);
    for spelling in ["auto", "AUTO", " auto "] {
        let e = enforce_tp_from_registry(Some(spelling), || Ok(&reg_degraded))
            .expect_err("degraded GPU under --tp auto must fail closed");
        assert_eq!(e.exit_code_value(), 14, "{spelling:?}");
        assert_eq!(
            e.to_string(),
            "Backend unavailable: --tp auto refused: GPU Cuda (GPU1) is unavailable (Unavailable(NoDevice))"
        );
    }

    // Degraded registry with explicit --tp 1 succeeds; --tp 2 fails on GPU count (kills is_some_and -> is_some).
    assert_eq!(
        enforce_tp_from_registry(Some("1"), || Ok(&reg_degraded))
            .expect("--tp 1 succeeds on degraded 1-ready registry"),
        TpPlan::SingleDevice
    );
    let deg_tp2 = enforce_tp_from_registry(Some("2"), || Ok(&reg_degraded))
        .expect_err("--tp 2 on 1-ready degraded registry must fail on GPU count");
    assert_eq!(deg_tp2.exit_code_value(), 14);
    assert_eq!(
        deg_tp2.to_string(),
        "Backend unavailable: --tp 2 requested but only 1 GPU(s) available"
    );

    // 2 ready GPUs: --tp auto and --tp 2 both fail closed exit 14 on single-device serve with exact world_size text.
    for tp in ["auto", "2"] {
        let e = enforce_tp_from_registry(Some(tp), || Ok(&reg_2gpu))
            .expect_err("multi-GPU TP must fail closed on single-device serve");
        assert_eq!(e.exit_code_value(), 14, "{tp:?}");
        assert_eq!(
            e.to_string(),
            "Backend unavailable: --tp 2 resolved 2-GPU TP, but single-device apr serve cannot execute multi-GPU TP"
        );
    }
    // 4-GPU registry with --tp 2 must report 2-GPU TP (not 4-GPU TP).
    let mut reg_4gpu = reg_2gpu.clone();
    for idx in 2..4u32 {
        let mut e = reg_2gpu.entries[0].clone();
        e.device_index = Some(idx);
        e.device_uid = Some(format!("dev-{idx}"));
        e.device_name = format!("GPU{idx}");
        reg_4gpu.entries.push(e);
    }
    let tp2_on_4 = enforce_tp_from_registry(Some("2"), || Ok(&reg_4gpu))
        .expect_err("--tp 2 on 4 GPUs must fail closed with 2-GPU TP");
    assert_eq!(tp2_on_4.exit_code_value(), 14);
    assert_eq!(
        tp2_on_4.to_string(),
        "Backend unavailable: --tp 2 resolved 2-GPU TP, but single-device apr serve cannot execute multi-GPU TP"
    );
}

#[cfg(feature = "inference")]
#[test]
fn subproc_dispatch_serve_subcommand_tp_hermetic() {
    use clap::Parser;
    if std::env::var_os("APR_TEST_SUBPROC_TP_SERVE").is_none() {
        let pid = std::process::id();
        let fix = std::env::temp_dir().join(format!("apr-fuj15c-reg-{pid}.json"));
        std::fs::write(&fix, TWO_GPU_JSON).expect("write 2gpu fixture");
        let out = std::process::Command::new(std::env::current_exe().expect("current_exe"))
            .args([
                "--exact",
                "commands::serve::tp_config::tests::subproc_dispatch_serve_subcommand_tp_hermetic",
                "--nocapture",
            ])
            .env("APR_TEST_SUBPROC_TP_SERVE", "1")
            .env("APR_REGISTRY_FIXTURE", &fix)
            .env("RUST_MIN_STACK", "16777216")
            .env_remove("APR_RESERVE_BYTES")
            .output()
            .expect("spawn hermetic tp subprocess");
        let _ = std::fs::remove_file(&fix);
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            out.status.success(),
            "child failed: stdout={stdout} stderr={stderr}"
        );
        assert!(
            stdout.contains("running 1 test") && stdout.contains("1 passed"),
            "child did not run test: stdout={stdout}"
        );
        return;
    }

    let model = std::env::temp_dir().join(format!("apr-fuj15c-model-{}.gguf", std::process::id()));
    std::fs::write(&model, b"GGUF").expect("write stub gguf");
    let model_str = model.to_string_lossy().into_owned();

    // 1. CLI -> dispatch_serve_subcommand -> serve::run with --tp auto on 2-GPU fixture -> exit 14.
    let cli_auto = crate::Cli::try_parse_from(["apr", "serve", "run", &model_str, "--tp", "auto"])
        .expect("parse --tp auto");
    let crate::Commands::Serve { command } = &*cli_auto.command else {
        panic!("expected Serve command");
    };
    let auto_err = crate::dispatch_serve_subcommand(command, false, false)
        .expect_err("--tp auto on 2-GPU fixture must fail closed exit 14");
    assert_eq!(auto_err.exit_code_value(), 14);
    assert_eq!(
        auto_err.to_string(),
        "Backend unavailable: --tp 2 resolved 2-GPU TP, but single-device apr serve cannot execute multi-GPU TP"
    );

    // 2. CLI -> dispatch_serve_subcommand -> serve::run with --tp 0 -> exit 4 with exact text.
    let cli_zero = crate::Cli::try_parse_from(["apr", "serve", "run", &model_str, "--tp", "0"])
        .expect("parse --tp 0");
    let crate::Commands::Serve { command: cmd0 } = &*cli_zero.command else {
        panic!("expected Serve command");
    };
    let zero_err = crate::dispatch_serve_subcommand(cmd0, false, false)
        .expect_err("--tp 0 must fail closed exit 4");
    assert_eq!(zero_err.exit_code_value(), 4);
    assert_eq!(zero_err.to_string(), "Invalid input: --tp must be >= 1");
    let _ = std::fs::remove_file(&model);

    // 3. Verify Debug impl on ServeCommands & ServerConfig includes tp field.
    assert!(format!("{command:?}").contains("tp: Some"));
    let mut cfg = crate::commands::serve::ServerConfig::default();
    cfg.tensor_parallel = Some("2".into());
    assert!(format!("{cfg:?}").contains("tensor_parallel: Some(\"2\")"));
}

#[cfg(feature = "inference")]
#[test]
fn subproc_enforce_tp_for_serve_bad_fixture() {
    if std::env::var_os("APR_TEST_SUBPROC_TP_BAD_FIX").is_none() {
        let out = std::process::Command::new(std::env::current_exe().expect("current_exe"))
            .args([
                "--exact",
                "commands::serve::tp_config::tests::subproc_enforce_tp_for_serve_bad_fixture",
                "--nocapture",
            ])
            .env("APR_TEST_SUBPROC_TP_BAD_FIX", "1")
            .env("APR_REGISTRY_FIXTURE", "/nonexistent-fuj15c.json")
            .env_remove("APR_RESERVE_BYTES")
            .output()
            .expect("spawn bad-fixture subprocess");
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            out.status.success(),
            "child failed: stdout={stdout} stderr={stderr}"
        );
        assert!(
            stdout.contains("running 1 test") && stdout.contains("1 passed"),
            "child did not run test: stdout={stdout}"
        );
        return;
    }

    // tensor_parallel: None must short-circuit to SingleDevice BEFORE touching the broken registry
    // (kills deleting the is_none() early return or flipping is_none -> is_some).
    let default_cfg = crate::commands::serve::ServerConfig::default();
    assert_eq!(
        enforce_tp_for_serve(&default_cfg)
            .expect("tensor_parallel: None must short-circuit even with bad APR_REGISTRY_FIXTURE"),
        TpPlan::SingleDevice
    );

    let expected_reg_err = crate::registry::current()
        .expect_err("nonexistent APR_REGISTRY_FIXTURE must error")
        .to_string();
    assert!(
        expected_reg_err.contains("nonexistent-fuj15c.json"),
        "unexpected registry error: {expected_reg_err}"
    );
    let mut cfg = crate::commands::serve::ServerConfig::default();
    cfg.tensor_parallel = Some("auto".into());
    let err = enforce_tp_for_serve(&cfg).expect_err("bad fixture must fail closed exit 14");
    assert_eq!(err.exit_code_value(), 14);
    assert_eq!(
        err.to_string(),
        format!("Backend unavailable: backend registry unavailable: {expected_reg_err}")
    );
}
