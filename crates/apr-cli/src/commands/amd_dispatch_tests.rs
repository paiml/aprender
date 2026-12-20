use super::*;
use trueno::registry::Reason;

fn reg_with_entries(hip_ready: bool, wgpu_ready: bool) -> BackendRegistry {
    let mut reg = BackendRegistry::from_fixture_json(
        r#"{"schema":"apr.backend-registry.v1","discovered_at_unix":1776000000,"source":"fixture","reserve_bytes":0,"reserve_basis":"test","selected":{"kind":"cpu","device_index":null,"reason":"test"},"entries":[
            {"kind":"hip","api":"hip","device_index":0,"device_uid":"hip-0","device_name":"RX 7700S","vendor":"AMD","vendor_id":4098,"device_type":"discrete-gpu","mem_total":8589934592,"mem_free":8589934592,"mem_kind":{"kind":"discrete"},"compute_class":"gfx1102","caps":[],"source":{"kind":"compiled-in"},"status":{"state":"ready"},"transport":null},
            {"kind":"wgpu","api":"wgpu","device_index":0,"device_uid":"wgpu-0","device_name":"RADV NAVI10","vendor":"AMD","vendor_id":4098,"device_type":"discrete-gpu","mem_total":17179869184,"mem_free":17179869184,"mem_kind":{"kind":"discrete"},"compute_class":"vulkan","caps":[],"source":{"kind":"compiled-in"},"status":{"state":"ready"},"transport":null}
        ]}"#,
        "amd.json",
    )
    .expect("fixture");
    if !hip_ready {
        reg.entries[0].status = Status::Unavailable(Reason::NoDevice);
    }
    if !wgpu_ready {
        reg.entries[1].status = Status::Unavailable(Reason::NoDevice);
    }
    reg
}

#[test]
fn amd_arch_table_and_registry_dispatch_cover_all_arms_and_fail_closed() {
    for (arch, expected, wf) in [
        ("gfx1010", AmdArch::Rdna1Gfx1010, 32),
        ("gfx1011", AmdArch::Rdna1Gfx1010, 32),
        ("gfx1012", AmdArch::Rdna1Gfx1010, 32),
        ("gfx1013", AmdArch::Rdna1Gfx1010, 32),
        ("gfx1100", AmdArch::Rdna3Gfx11, 32),
        ("gfx1101", AmdArch::Rdna3Gfx11, 32),
        ("gfx1102", AmdArch::Rdna3Gfx11, 32),
        ("gfx1103", AmdArch::Rdna3Gfx11, 32),
        ("gfx1150", AmdArch::Rdna3Gfx11, 32),
        ("gfx1151", AmdArch::Rdna3Gfx11, 32),
        ("gfx1030", AmdArch::OtherRdnaWave32, 32),
        ("gfx1031", AmdArch::OtherRdnaWave32, 32),
        ("gfx1032", AmdArch::OtherRdnaWave32, 32),
        ("gfx1033", AmdArch::OtherRdnaWave32, 32),
        ("gfx1034", AmdArch::OtherRdnaWave32, 32),
        ("gfx1035", AmdArch::OtherRdnaWave32, 32),
        ("gfx1036", AmdArch::OtherRdnaWave32, 32),
        ("gfx1200", AmdArch::OtherRdnaWave32, 32),
        ("gfx1201", AmdArch::OtherRdnaWave32, 32),
        ("gfx900", AmdArch::CdnaWave64, 64),
        ("gfx902", AmdArch::CdnaWave64, 64),
        ("gfx904", AmdArch::CdnaWave64, 64),
        ("gfx906", AmdArch::CdnaWave64, 64),
        ("gfx908", AmdArch::CdnaWave64, 64),
        ("gfx90a", AmdArch::CdnaWave64, 64),
        ("gfx90c", AmdArch::CdnaWave64, 64),
        ("gfx940", AmdArch::CdnaWave64, 64),
        ("gfx941", AmdArch::CdnaWave64, 64),
        ("gfx942", AmdArch::CdnaWave64, 64),
        ("gfx950", AmdArch::CdnaWave64, 64),
    ] {
        let got = AmdArch::from_gcn_arch(arch).expect("supported arch");
        assert_eq!(got, expected, "{arch}");
        assert_eq!(got.wavefront_size(), wf, "{arch}");
    }
    assert_eq!(
        AmdArch::from_gcn_arch("gfx1102:sramecc+:xnack-").expect("target features"),
        AmdArch::Rdna3Gfx11
    );
    assert_eq!(
        AmdArch::from_gcn_arch("gfx1100_0").expect("underscore suffix"),
        AmdArch::Rdna3Gfx11
    );

    // Invalid charset / path traversal / empty -> InvalidInput (exit 4).
    for bad in ["", "gfx9/../evil", "gfx1102 ", "gfx1102!", "gfx1102\\"] {
        let e = AmdArch::from_gcn_arch(bad).expect_err("bad charset must fail");
        assert!(matches!(e, CliError::InvalidInput(_)), "{bad:?}: {e:?}");
        assert_eq!(e.exit_code_value(), 4, "{bad:?}");
    }
    // Unknown/fabricated gfx targets -> BackendUnavailable (exit 14).
    for unsup in [
        "sm_89",
        "gfx9999",
        "gfx9Z",
        "gfx101zzz",
        "gfxdead",
        "GFX1102",
    ] {
        let e = AmdArch::from_gcn_arch(unsup).expect_err("unknown arch must fail");
        assert!(
            matches!(e, CliError::BackendUnavailable(_)),
            "{unsup:?}: {e:?}"
        );
        assert_eq!(e.exit_code_value(), 14, "{unsup:?}");
        assert_eq!(
            e.to_string(),
            format!("Backend unavailable: unsupported AMD gcnArchName {unsup:?}")
        );
    }

    // Ready HIP -> RocmHipNative (both explicit and auto).
    let both_ready = reg_with_entries(true, true);
    assert_eq!(
        select_amd_dispatch_from_registry("gfx1102", &both_ready, true).expect("explicit hip"),
        AmdDispatchRoute::RocmHipNative {
            arch: AmdArch::Rdna3Gfx11,
            wavefront_size: 32,
            device_name: "RX 7700S".into(),
        }
    );
    assert_eq!(
        select_amd_dispatch_from_registry("gfx942", &both_ready, false).expect("auto hip"),
        AmdDispatchRoute::RocmHipNative {
            arch: AmdArch::CdnaWave64,
            wavefront_size: 64,
            device_name: "RX 7700S".into(),
        }
    );

    // HIP unavailable + WGPU ready: auto routes to RADV Vulkan; explicit ROCm fails closed (exit 14).
    let radv_only = reg_with_entries(false, true);
    assert_eq!(
        select_amd_dispatch_from_registry("gfx1010", &radv_only, false).expect("auto radv"),
        AmdDispatchRoute::RadvVulkanQuantized {
            arch: AmdArch::Rdna1Gfx1010,
            wavefront_size: 32,
            device_name: "RADV NAVI10".into(),
        }
    );
    let exp_err = select_amd_dispatch_from_registry("gfx1010", &radv_only, true)
        .expect_err("explicit rocm without Ready HIP must exit 14");
    assert_eq!(exp_err.exit_code_value(), 14);
    assert_eq!(
        exp_err.to_string(),
        "Backend unavailable: explicit ROCm/HIP requested (gfx1010), but no Ready HIP backend is available"
    );

    // Neither HIP nor WGPU ready -> exit 14 even in auto mode.
    let none_ready = reg_with_entries(false, false);
    let none_err = select_amd_dispatch_from_registry("gfx1102", &none_ready, false)
        .expect_err("no ready AMD backend must exit 14");
    assert_eq!(none_err.exit_code_value(), 14);
    assert_eq!(
        none_err.to_string(),
        "Backend unavailable: no Ready ROCm/HIP or RADV Vulkan backend available for AMD (gfx1102)"
    );

    // Registry error propagates as exit 14 with exact formatted message (kills dropping prefix).
    let reg_err = check_rocm_backend(Some("gfx1102"), Err("bad registry".into()))
        .expect_err("registry error must fail closed with exit 14");
    assert_eq!(reg_err.exit_code_value(), 14);
    assert_eq!(
        reg_err.to_string(),
        "Backend unavailable: backend registry unavailable: bad registry"
    );

    // check_rocm_backend with Ok(&radv_only) (HIP unavailable, WGPU Ready) MUST fail closed exit 14
    // (kills `explicit_rocm: true -> false` mutant in check_rocm_backend).
    let rocm_no_hip = check_rocm_backend(Some("gfx1010"), Ok(&radv_only))
        .expect_err("check_rocm_backend must never silently downgrade to RADV Vulkan");
    assert_eq!(rocm_no_hip.exit_code_value(), 14);
    assert_eq!(
        check_rocm_backend(Some("gfx1102"), Ok(&both_ready))
            .expect("check_rocm_backend with Ready HIP"),
        AmdDispatchRoute::RocmHipNative {
            arch: AmdArch::Rdna3Gfx11,
            wavefront_size: 32,
            device_name: "RX 7700S".into(),
        }
    );

    // Override wins over derived compute_class (kills override.or(derived) swap).
    assert_eq!(
        check_rocm_backend(Some("gfx1010"), Ok(&both_ready))
            .expect("explicit override must beat derived gfx1102"),
        AmdDispatchRoute::RocmHipNative {
            arch: AmdArch::Rdna1Gfx1010,
            wavefront_size: 32,
            device_name: "RX 7700S".into(),
        }
    );

    // Env unset (None) AND empty override (Some("")): derives arch from Ready HIP compute_class (gfx942 -> Wave64).
    let mut gfx942_reg = both_ready.clone();
    gfx942_reg.entries[0].compute_class = Some("gfx942".into());
    gfx942_reg.entries[0].device_name = "MI300X".into();
    for ov in [None, Some("")] {
        assert_eq!(
            check_rocm_backend(ov, Ok(&gfx942_reg)).expect("derive gfx942 from registry"),
            AmdDispatchRoute::RocmHipNative {
                arch: AmdArch::CdnaWave64,
                wavefront_size: 64,
                device_name: "MI300X".into(),
            }
        );
    }
    // Env unset + Ready HIP entry missing compute_class -> fail closed exit 14.
    let mut missing_cc = both_ready.clone();
    missing_cc.entries[0].compute_class = None;
    let cc_err = check_rocm_backend(None, Ok(&missing_cc))
        .expect_err("missing compute_class with env unset must fail closed exit 14");
    assert_eq!(cc_err.exit_code_value(), 14);
    assert_eq!(
        cc_err.to_string(),
        "Backend unavailable: explicit ROCm/HIP requested, but no Ready HIP backend with gcnArchName is available"
    );

    // Non-Ready HIP with malformed compute_class ("gfx9/../x") and env unset -> exit 14 (NOT 4),
    // killing deletion of `matches!(e.status, Status::Ready)` in derive.
    let mut bad_unavail = radv_only.clone();
    bad_unavail.entries[0].compute_class = Some("gfx9/../x".into());
    let unavail_err = check_rocm_backend(None, Ok(&bad_unavail))
        .expect_err("non-Ready HIP compute_class must be ignored -> exit 14");
    assert_eq!(unavail_err.exit_code_value(), 14);
    assert_eq!(
        unavail_err.to_string(),
        "Backend unavailable: explicit ROCm/HIP requested, but no Ready HIP backend with gcnArchName is available"
    );

    // Ready HIP with malformed compute_class ("gfx9/../x") and env unset -> exit 4 InvalidInput
    // (kills `AmdArch::from_gcn_arch(gcn_arch)? -> .unwrap_or(...)` at amd_dispatch.rs:59).
    let mut ready_bad_cc = both_ready.clone();
    ready_bad_cc.entries[0].compute_class = Some("gfx9/../x".into());
    let ready_bad_err = check_rocm_backend(None, Ok(&ready_bad_cc))
        .expect_err("Ready HIP with malformed compute_class must fail with exit 4");
    assert_eq!(ready_bad_err.exit_code_value(), 4);
    assert_eq!(
        ready_bad_err.to_string(),
        "Invalid input: invalid AMD gcnArchName \"gfx9/../x\""
    );
    let direct_bad_err = select_amd_dispatch_from_registry("gfx9/../x", &both_ready, true)
        .expect_err("select_amd_dispatch_from_registry must reject malformed gcn_arch with exit 4");
    assert_eq!(direct_bad_err.exit_code_value(), 4);
    assert_eq!(
        direct_bad_err.to_string(),
        "Invalid input: invalid AMD gcnArchName \"gfx9/../x\""
    );

    // Two Ready HIP entries (gfx1102 first, gfx942 second): derive picks first (kills .find -> .last).
    let mut two_hip = both_ready.clone();
    let mut second_hip = two_hip.entries[0].clone();
    second_hip.device_index = Some(1);
    second_hip.device_name = "Second HIP".into();
    second_hip.compute_class = Some("gfx942".into());
    two_hip.entries.push(second_hip);
    assert_eq!(
        check_rocm_backend(None, Ok(&two_hip)).expect("derive first Ready HIP"),
        AmdDispatchRoute::RocmHipNative {
            arch: AmdArch::Rdna3Gfx11,
            wavefront_size: 32,
            device_name: "RX 7700S".into(),
        }
    );
    assert_eq!(
        select_amd_dispatch_from_registry("gfx1102", &two_hip, true).expect("first hip"),
        AmdDispatchRoute::RocmHipNative {
            arch: AmdArch::Rdna3Gfx11,
            wavefront_size: 32,
            device_name: "RX 7700S".into(),
        }
    );
    let mut two_wgpu = radv_only.clone();
    let mut second_wgpu = two_wgpu.entries[1].clone();
    second_wgpu.device_index = Some(1);
    second_wgpu.device_name = "Second WGPU".into();
    two_wgpu.entries.push(second_wgpu);
    assert_eq!(
        select_amd_dispatch_from_registry("gfx1010", &two_wgpu, false).expect("first wgpu"),
        AmdDispatchRoute::RadvVulkanQuantized {
            arch: AmdArch::Rdna1Gfx1010,
            wavefront_size: 32,
            device_name: "RADV NAVI10".into(),
        }
    );
}

#[test]
fn check_run_backend_wires_case_insensitive_rocm_and_hip_fail_closed() {
    struct EnvGuard(Option<std::ffi::OsString>);
    impl Drop for EnvGuard {
        fn drop(&mut self) {
            match self.0.take() {
                Some(v) => std::env::set_var("APR_AMD_GCN_ARCH", v),
                None => std::env::remove_var("APR_AMD_GCN_ARCH"),
            }
        }
    }
    let _guard = EnvGuard(std::env::var_os("APR_AMD_GCN_ARCH"));
    let radv_only = reg_with_entries(false, true);
    let both_ready = reg_with_entries(true, true);

    // Setting APR_AMD_GCN_ARCH to a path-traversal string proves both check_run_backend_with_registry
    // AND production check_run_backend delegate cleanly and read the env var (exiting 4 InvalidInput
    // even if the host has Ready HIP OR a broken APR_REGISTRY_FIXTURE).
    std::env::set_var("APR_AMD_GCN_ARCH", "gfx9/../evil");
    let mut sink = Vec::new();
    let env_err = crate::check_run_backend_with_registry(Some("rocm"), Ok(&radv_only), &mut sink)
        .expect_err("malformed APR_AMD_GCN_ARCH must fail with exit 4");
    assert_eq!(env_err.exit_code_value(), 4);
    assert_eq!(
        env_err.to_string(),
        "Invalid input: invalid AMD gcnArchName \"gfx9/../evil\""
    );
    let env_reg_err =
        crate::check_run_backend_with_registry(Some("rocm"), Err("bad".into()), &mut sink)
            .expect_err("malformed APR_AMD_GCN_ARCH must fail with exit 4 even if registry errs");
    assert_eq!(env_reg_err.exit_code_value(), 4);
    let prod_err = crate::check_run_backend(Some("rocm"))
        .expect_err("production check_run_backend must delegate cleanly");
    assert_eq!(prod_err.exit_code_value(), 4);
    std::env::remove_var("APR_AMD_GCN_ARCH");
    assert!(crate::check_run_backend(Some("cpu")).is_ok());

    // Injected registry with HIP unavailable: all case variants of rocm/hip fail closed with exit 14.
    for flag in ["rocm", "ROCM", "hip", "HIP"] {
        sink.clear();
        let e = crate::check_run_backend_with_registry(Some(flag), Ok(&radv_only), &mut sink)
            .expect_err("explicit --backend rocm|hip without Ready HIP must fail closed");
        assert_eq!(e.exit_code_value(), 14, "--backend {flag}");
        assert!(sink.is_empty());
    }

    // Observe exact emitted banner bytes via &mut Vec<u8> across all case variants (kills writeln! deletion,
    // b.to_ascii_lowercase() / literal "rocm" / b != "cpu" -> ==/true/false, and suffix mutants).
    for flag in ["rocm", "ROCM", "hip", "HIP"] {
        let mut out = Vec::new();
        crate::check_run_backend_with_registry(Some(flag), Ok(&both_ready), &mut out)
            .expect("rocm/hip with Ready HIP");
        assert_eq!(
            String::from_utf8(out).expect("utf8"),
            format!("Backend override: {flag} (RocmHipNative {{ arch: Rdna3Gfx11, wavefront_size: 32, device_name: \"RX 7700S\" }})\n")
        );
    }
    let mut wgpu_out = Vec::new();
    crate::check_run_backend_with_registry(Some("wgpu"), Ok(&radv_only), &mut wgpu_out)
        .expect("wgpu banner");
    assert_eq!(
        String::from_utf8(wgpu_out).expect("utf8"),
        "Backend override: wgpu\n"
    );
    let mut cpu_out = Vec::new();
    crate::check_run_backend_with_registry(Some("cpu"), Ok(&radv_only), &mut cpu_out)
        .expect("cpu banner");
    assert!(cpu_out.is_empty());
    let mut none_out = Vec::new();
    crate::check_run_backend_with_registry(None, Ok(&radv_only), &mut none_out)
        .expect("none banner");
    assert!(none_out.is_empty());

    // Self-subprocess test of production check_run_backend(Some("rocm")) with a fresh process OnceLock:
    // kills both `&mut stderr() -> &mut sink()` AND `registry::current() -> Err(...)` mutants.
    let fix = std::env::temp_dir().join(format!("apr-fuj14b-hip-{}.json", std::process::id()));
    std::fs::write(
        &fix,
        r#"{"schema":"apr.backend-registry.v1","discovered_at_unix":1776000000,"source":"fixture","reserve_bytes":0,"reserve_basis":"test","selected":{"kind":"hip","device_index":0,"reason":"test"},"entries":[{"kind":"hip","api":"hip","device_index":0,"device_uid":"hip-0","device_name":"RX 7700S","vendor":"AMD","vendor_id":4098,"device_type":"discrete-gpu","mem_total":8589934592,"mem_free":8589934592,"mem_kind":{"kind":"discrete"},"compute_class":"gfx1102","caps":[],"source":{"kind":"compiled-in"},"status":{"state":"ready"},"transport":null}]}"#,
    )
    .expect("write hip fixture");
    let out = std::process::Command::new(std::env::current_exe().expect("current_exe"))
        .args([
            "--exact",
            "commands::amd_dispatch::tests::subproc_check_run_backend_rocm_emits_stderr",
            "--nocapture",
        ])
        .env("APR_TEST_SUBPROC_ROCM", "1")
        .env("APR_REGISTRY_FIXTURE", &fix)
        .env("APR_AMD_GCN_ARCH", "gfx1102")
        .output()
        .expect("spawn self test subprocess");
    let _ = std::fs::remove_file(&fix);
    let out_stdout = String::from_utf8_lossy(&out.stdout);
    let out_stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "subprocess failed: stdout={out_stdout} stderr={out_stderr}"
    );
    assert!(
        out_stdout.contains("running 1 test") && out_stdout.contains("1 passed"),
        "subprocess did not run 1 test: stdout={out_stdout}"
    );
    assert!(
        out_stderr.contains(
            "Backend override: rocm (RocmHipNative { arch: Rdna3Gfx11, wavefront_size: 32, device_name: \"RX 7700S\" })\n"
        ),
        "expected exact stderr banner, got: {out_stderr}"
    );

    // Self-subprocess test with APR_REGISTRY_FIXTURE=/nonexistent-fuj14b.json:
    // kills `.map_err(|_| String::new())` in dispatch.rs::check_run_backend.
    let bad_out = std::process::Command::new(std::env::current_exe().expect("current_exe"))
        .args([
            "--exact",
            "commands::amd_dispatch::tests::subproc_check_run_backend_rocm_bad_fixture",
            "--nocapture",
        ])
        .env("APR_TEST_SUBPROC_BAD_FIX", "1")
        .env("APR_REGISTRY_FIXTURE", "/nonexistent-fuj14b.json")
        .env("APR_AMD_GCN_ARCH", "gfx1102")
        .output()
        .expect("spawn bad-fixture subprocess");
    let bad_stdout = String::from_utf8_lossy(&bad_out.stdout);
    let bad_stderr = String::from_utf8_lossy(&bad_out.stderr);
    assert!(
        bad_out.status.success(),
        "bad-fixture subprocess failed: stdout={bad_stdout} stderr={bad_stderr}"
    );
    assert!(
        bad_stdout.contains("running 1 test") && bad_stdout.contains("1 passed"),
        "bad-fixture subprocess did not run 1 test: stdout={bad_stdout}"
    );
}

#[test]
fn subproc_check_run_backend_rocm_emits_stderr() {
    if std::env::var_os("APR_TEST_SUBPROC_ROCM").is_none() {
        return;
    }
    crate::check_run_backend(Some("rocm"))
        .expect("production check_run_backend must succeed with Ready HIP fixture");
}

#[test]
fn subproc_check_run_backend_rocm_bad_fixture() {
    if std::env::var_os("APR_TEST_SUBPROC_BAD_FIX").is_none() {
        return;
    }
    let expected_reg_err = crate::registry::current()
        .expect_err("nonexistent APR_REGISTRY_FIXTURE must error")
        .to_string();
    assert!(
        expected_reg_err.contains("nonexistent-fuj14b.json"),
        "unexpected registry error: {expected_reg_err}"
    );
    let err = crate::check_run_backend(Some("rocm"))
        .expect_err("nonexistent APR_REGISTRY_FIXTURE must exit 14");
    assert_eq!(err.exit_code_value(), 14);
    assert_eq!(
        err.to_string(),
        format!("Backend unavailable: backend registry unavailable: {expected_reg_err}")
    );
}
