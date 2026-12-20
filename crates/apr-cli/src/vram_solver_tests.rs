//! F-FUJ-02 falsification suite: cross-verb `BackendRegistry::from_fixture_json`
//! tests at 16 GiB (hybrid-only) and 2 GiB (GPU-unfit, discrete + UMA) + mutation kills.

use super::*;
use crate::commands::serve::GpuLayerRequest;
use trueno::registry::BackendRegistry;

const GIB: u64 = 1024 * 1024 * 1024;

fn qwen4_35b_profile() -> ModelMemoryProfile {
    ModelMemoryProfile {
        total_layers: 40,
        weights_bytes: 20 * GIB,
        kv_bytes: GIB,
        gdn_state_bytes: 512 * 1024 * 1024,
        activation_bytes: 512 * 1024 * 1024,
    }
}

fn fixture_json(
    kind: &str,
    name: &str,
    mem_total: u64,
    mem_free: u64,
    mem_kind_json: &str,
) -> String {
    let api = if kind == "cuda" { "cuda-driver" } else { kind };
    format!(
        r#"{{
  "schema": "apr.backend-registry.v1",
  "discovered_at_unix": 1776000000,
  "source": "fixture",
  "reserve_bytes": 0,
  "reserve_basis": "test",
  "entries": [
    {{
      "kind": "{kind}",
      "api": "{api}",
      "device_index": 0,
      "device_uid": "dev-0",
      "device_name": "{name}",
      "vendor": "TestVendor",
      "vendor_id": 4318,
      "device_type": "discrete-gpu",
      "mem_total": {mem_total},
      "mem_free": {mem_free},
      "mem_kind": {mem_kind_json},
      "compute_class": "sm_89",
      "caps": [],
      "source": {{ "kind": "compiled-in" }},
      "status": {{ "state": "ready" }},
      "transport": null
    }},
    {{
      "kind": "cpu",
      "api": "cpu",
      "device_index": null,
      "device_uid": null,
      "device_name": "Test Host CPU",
      "vendor": "host",
      "vendor_id": null,
      "device_type": "cpu",
      "mem_total": null,
      "mem_free": null,
      "mem_kind": {{ "kind": "discrete" }},
      "compute_class": "avx512",
      "caps": [],
      "source": {{ "kind": "compiled-in" }},
      "status": {{ "state": "ready" }},
      "transport": null
    }}
  ],
  "selected": {{
    "kind": "{kind}",
    "device_index": 0,
    "reason": "fixture"
  }}
}}"#
    )
}

#[test]
fn f_fuj_02_16gib_discrete_auto_picks_hybrid_and_explicit_all_exits_14() {
    let json = fixture_json(
        "cuda",
        "RTX 4080 16GB",
        16 * GIB,
        16 * GIB,
        r#"{"kind":"discrete"}"#,
    );
    let reg = BackendRegistry::from_fixture_json(&json, "16gib-cuda.json").expect("valid fixture");
    let profile = qwen4_35b_profile();

    // Auto-ladder at 16 GiB must pick CUDA+CPU Hybrid (0 < K < 40).
    let auto = solve_placement(&reg, &PlacementRequest::default(), &profile).expect("auto hybrid");
    assert_eq!(auto.backend, "cuda+cpu");
    assert_eq!(auto.mode, PlacementMode::Hybrid);
    assert!(auto.gpu_layers_resolved > 0 && auto.gpu_layers_resolved < 40);
    assert_eq!(auto.gpu_layers_total, 40);
    assert!(auto.reserve_bytes <= 16 * GIB);
    let banner = auto.stderr_banner();
    assert!(banner.starts_with("[apr] backend=cuda+cpu device=\"RTX 4080 16GB\""));
    assert!(banner.contains("hybrid_moe_spill"));
    assert_eq!(
        auto.to_json_value()["gpu_layers_resolved"],
        auto.gpu_layers_resolved
    );

    // Explicit --gpu-layers all must fail closed with BackendUnavailable (exit 14).
    let err = solve_placement(
        &reg,
        &PlacementRequest {
            gpu_layers: Some(GpuLayerRequest::All),
            ..Default::default()
        },
        &profile,
    )
    .expect_err("all must fail closed at 16 GiB");
    assert!(
        matches!(err, CliError::BackendUnavailable(_)),
        "got {err:?}"
    );
    assert_eq!(err.exit_code_value(), 14);

    // Explicit --gpu must also fail closed with exit 14.
    let err_gpu = solve_placement(
        &reg,
        &PlacementRequest {
            gpu: true,
            ..Default::default()
        },
        &profile,
    )
    .expect_err("--gpu must fail closed at 16 GiB");
    assert_eq!(err_gpu.exit_code_value(), 14);

    // Explicit --gpu-layers N that fits must succeed as Hybrid.
    let exact = solve_placement(
        &reg,
        &PlacementRequest {
            gpu_layers: Some(GpuLayerRequest::Exact(10)),
            ..Default::default()
        },
        &profile,
    )
    .expect("10 layers fit in 16 GiB");
    assert_eq!(exact.gpu_layers_resolved, 10);
    assert_eq!(exact.mode, PlacementMode::Hybrid);
}

#[test]
fn f_fuj_02_2gib_discrete_and_uma_auto_falls_to_cpu_and_explicit_exits_14() {
    let profile = qwen4_35b_profile();

    // 2 GiB discrete CUDA: cannot fit even 1 layer + KV + GDN + 15% headroom -> CPU fallback.
    let d_json = fixture_json(
        "cuda",
        "Tiny GPU 2GB",
        2 * GIB,
        2 * GIB,
        r#"{"kind":"discrete"}"#,
    );
    let d_reg = BackendRegistry::from_fixture_json(&d_json, "2gib-discrete.json").expect("fixture");
    let d_auto = solve_placement(&d_reg, &PlacementRequest::default(), &profile).expect("cpu");
    assert_eq!(d_auto.backend, "cpu");
    assert_eq!(d_auto.mode, PlacementMode::CpuOnly);
    assert_eq!(d_auto.gpu_layers_resolved, 0);

    let d_err = solve_placement(
        &d_reg,
        &PlacementRequest {
            backend: Some("cuda"),
            ..Default::default()
        },
        &profile,
    )
    .expect_err("explicit cuda on 2 GiB must fail closed");
    assert_eq!(d_err.exit_code_value(), 14);

    // 2 GiB UMA Metal: 25% headroom enforced; explicit --backend metal exits 14.
    let u_json = fixture_json(
        "metal",
        "Apple UMA 2GB",
        2 * GIB,
        2 * GIB,
        r#"{"kind":"unified","working_set_limit":2147483648}"#,
    );
    let u_reg = BackendRegistry::from_fixture_json(&u_json, "2gib-uma.json").expect("fixture");
    let u_auto = solve_placement(&u_reg, &PlacementRequest::default(), &profile).expect("cpu");
    assert_eq!(u_auto.backend, "cpu");
    assert_eq!(u_auto.gpu_layers_resolved, 0);

    let u_err = solve_placement(
        &u_reg,
        &PlacementRequest {
            backend: Some("metal"),
            ..Default::default()
        },
        &profile,
    )
    .expect_err("explicit metal on 2 GiB UMA must fail closed");
    assert_eq!(u_err.exit_code_value(), 14);
}

#[test]
fn headroom_distinguishes_discrete_15pct_and_uma_25pct_and_working_set_limit() {
    let profile = ModelMemoryProfile {
        total_layers: 10,
        weights_bytes: 10 * GIB,
        kv_bytes: 0,
        gdn_state_bytes: 0,
        activation_bytes: 0,
    };
    let req_discrete = profile.required_bytes(10, false).expect("discrete");
    let req_uma = profile.required_bytes(10, true).expect("uma");
    assert_eq!(req_discrete, 10 * GIB + (10 * GIB * 15).div_ceil(100));
    assert_eq!(req_uma, 10 * GIB + (10 * GIB * 25).div_ceil(100));
    assert!(req_uma > req_discrete);

    // 12 GiB free: fits discrete (11.5 GiB) but NOT UMA (12.5 GiB).
    let d_json = fixture_json(
        "cuda",
        "Discrete 12G",
        12 * GIB,
        12 * GIB,
        r#"{"kind":"discrete"}"#,
    );
    let d_reg = BackendRegistry::from_fixture_json(&d_json, "12g-d.json").expect("fixture");
    let d_dec = solve_placement(&d_reg, &PlacementRequest::default(), &profile).expect("fits");
    assert_eq!(d_dec.mode, PlacementMode::FullGpu);
    assert_eq!(d_dec.gpu_layers_resolved, 10);

    let u_json = fixture_json(
        "metal",
        "UMA 12G",
        16 * GIB,
        12 * GIB,
        r#"{"kind":"unified","working_set_limit":null}"#,
    );
    let u_reg = BackendRegistry::from_fixture_json(&u_json, "12g-u.json").expect("fixture");
    let u_err = solve_placement(
        &u_reg,
        &PlacementRequest {
            backend: Some("metal"),
            ..Default::default()
        },
        &profile,
    )
    .expect_err("12 GiB UMA cannot fit 12.5 GiB with 25% reserve");
    assert_eq!(u_err.exit_code_value(), 14);
}

#[test]
fn explicit_cpu_and_feature_disabled_and_invalid_inputs_behave_honestly() {
    let json = fixture_json(
        "cuda",
        "RTX 4090",
        24 * GIB,
        24 * GIB,
        r#"{"kind":"discrete"}"#,
    );
    let reg = BackendRegistry::from_fixture_json(&json, "24g.json").expect("fixture");
    let profile = qwen4_35b_profile();

    // --no-gpu wins over --gpu; --gpu-layers 0 and --backend cpu also force CpuOnly on 24 GiB CUDA.
    let cpu = solve_placement(
        &reg,
        &PlacementRequest {
            gpu: true,
            no_gpu: true,
            ..Default::default()
        },
        &profile,
    )
    .expect("cpu");
    assert_eq!(cpu.backend, "cpu");
    assert_eq!(cpu.mode, PlacementMode::CpuOnly);
    assert_eq!(cpu.gpu_layers_resolved, 0);

    let ngl0 = solve_placement(
        &reg,
        &PlacementRequest {
            gpu_layers: Some(GpuLayerRequest::None),
            ..Default::default()
        },
        &profile,
    )
    .expect("--gpu-layers 0");
    assert_eq!(ngl0.backend, "cpu");
    assert_eq!(ngl0.mode, PlacementMode::CpuOnly);
    assert_eq!(ngl0.gpu_layers_resolved, 0);

    let bcpu = solve_placement(
        &reg,
        &PlacementRequest {
            backend: Some("cpu"),
            ..Default::default()
        },
        &profile,
    )
    .expect("--backend cpu");
    assert_eq!(bcpu.backend, "cpu");
    assert_eq!(bcpu.mode, PlacementMode::CpuOnly);

    // Exact(total) when all layers fit -> FullGpu (kills n >= total and layers <= total mutants).
    let big_json = fixture_json(
        "cuda",
        "RTX 4090 32G",
        32 * GIB,
        32 * GIB,
        r#"{"kind":"discrete"}"#,
    );
    let big_reg = BackendRegistry::from_fixture_json(&big_json, "32g.json").expect("fixture");
    let exact_all = solve_placement(
        &big_reg,
        &PlacementRequest {
            gpu_layers: Some(GpuLayerRequest::Exact(40)),
            ..Default::default()
        },
        &profile,
    )
    .expect("Exact(40) fits on 32 GiB");
    assert_eq!(exact_all.backend, "cuda");
    assert_eq!(exact_all.mode, PlacementMode::FullGpu);
    assert_eq!(exact_all.gpu_layers_resolved, 40);

    // Uncompiled backend (metal not in fixture) -> FeatureDisabled (exit 9).
    let feat = solve_placement(
        &reg,
        &PlacementRequest {
            backend: Some("metal"),
            ..Default::default()
        },
        &profile,
    )
    .expect_err("not compiled");
    assert!(matches!(feat, CliError::FeatureDisabled(_)), "got {feat:?}");
    assert_eq!(feat.exit_code_value(), 9);

    // Zero total_layers rejected.
    let zero = ModelMemoryProfile {
        total_layers: 0,
        ..profile
    };
    assert!(zero.required_bytes(0, false).is_err());
    assert!(zero.max_fitting_layers(24 * GIB, false).is_err());
    assert!(solve_placement(&reg, &PlacementRequest::default(), &zero).is_err());

    // layers_on_gpu > total_layers rejected.
    assert!(profile.required_bytes(41, false).is_err());
    let over = solve_placement(
        &reg,
        &PlacementRequest {
            gpu_layers: Some(GpuLayerRequest::Exact(41)),
            ..Default::default()
        },
        &profile,
    )
    .expect_err("41 > 40");
    assert_eq!(over.exit_code_value(), 14);

    // Unknown backend name rejected.
    assert!(solve_placement(
        &reg,
        &PlacementRequest {
            backend: Some("tpu"),
            ..Default::default()
        },
        &profile,
    )
    .is_err());
}

#[test]
fn serve_refusal_and_resolve_gpu_layers_return_exit_14_and_hybrid_policy() {
    use crate::commands::serve::{offload_report, resolve_gpu_layers, ServerConfig};

    let mut cfg = ServerConfig::default();
    cfg.backend = Some("cuda".to_string());
    cfg.gpu_layers = Some(GpuLayerRequest::All);
    let err = cfg
        .refuse_unengaged_accelerator("VRAM exhausted")
        .expect_err("explicit");
    assert!(
        matches!(err, CliError::BackendUnavailable(_)),
        "got {err:?}"
    );
    assert_eq!(err.exit_code_value(), 14);

    let err_all = resolve_gpu_layers(GpuLayerRequest::All, 40, 20).expect_err("all > fits");
    assert_eq!(err_all.exit_code_value(), 14);
    let err_n = resolve_gpu_layers(GpuLayerRequest::Exact(30), 40, 20).expect_err("N > fits");
    assert_eq!(err_n.exit_code_value(), 14);

    let partial = offload_report(&cfg, 20, 40);
    assert_eq!(partial.offload_policy, "hybrid_moe_spill");
    assert_eq!(partial.gpu_layers_resolved, 20);
    assert_eq!(offload_report(&cfg, 0, 40).offload_policy, "all_or_nothing");
    assert_eq!(
        offload_report(&cfg, 40, 40).offload_policy,
        "all_or_nothing"
    );
}

#[test]
fn non_multiple_of_100_div_ceil_and_exact_plus_minus_1_byte_thresholds() {
    // 101 B weights: discrete 15% = 101 + ceil(1515/100) = 117 B; UMA 25% = 101 + ceil(2525/100) = 127 B.
    let p = ModelMemoryProfile {
        total_layers: 1,
        weights_bytes: 101,
        kv_bytes: 0,
        gdn_state_bytes: 0,
        activation_bytes: 0,
    };
    assert_eq!(p.required_bytes(1, false).expect("discrete"), 117);
    assert_eq!(p.required_bytes(1, true).expect("uma"), 127);

    // Exact 117 B discrete fits; 116 B fails with exit 14.
    let d117 = BackendRegistry::from_fixture_json(
        &fixture_json("cuda", "Exact117", 117, 117, r#"{"kind":"discrete"}"#),
        "117.json",
    )
    .expect("fixture");
    assert_eq!(
        solve_placement(
            &d117,
            &PlacementRequest {
                backend: Some("cuda"),
                ..Default::default()
            },
            &p
        )
        .expect("117 fits")
        .mode,
        PlacementMode::FullGpu
    );
    let d116 = BackendRegistry::from_fixture_json(
        &fixture_json("cuda", "Short116", 116, 116, r#"{"kind":"discrete"}"#),
        "116.json",
    )
    .expect("fixture");
    assert_eq!(
        solve_placement(
            &d116,
            &PlacementRequest {
                backend: Some("cuda"),
                ..Default::default()
            },
            &p
        )
        .expect_err("116 fails")
        .exit_code_value(),
        14
    );

    // Exact 127 B UMA working_set_limit fits; 126 B fails with exit 14 (kills res >= cap).
    let u127 = BackendRegistry::from_fixture_json(
        &fixture_json(
            "metal",
            "Uma127",
            512,
            512,
            r#"{"kind":"unified","working_set_limit":127}"#,
        ),
        "u127.json",
    )
    .expect("fixture");
    assert_eq!(
        solve_placement(
            &u127,
            &PlacementRequest {
                backend: Some("metal"),
                ..Default::default()
            },
            &p
        )
        .expect("127 fits")
        .mode,
        PlacementMode::FullGpu
    );
    let u126 = BackendRegistry::from_fixture_json(
        &fixture_json(
            "metal",
            "Uma126",
            512,
            512,
            r#"{"kind":"unified","working_set_limit":126}"#,
        ),
        "u126.json",
    )
    .expect("fixture");
    assert_eq!(
        solve_placement(
            &u126,
            &PlacementRequest {
                backend: Some("metal"),
                ..Default::default()
            },
            &p
        )
        .expect_err("126 fails")
        .exit_code_value(),
        14
    );
}

#[test]
fn kills_remaining_r2_solver_mutants_zero_k_bsearch_status_div_ceil_and_kinds() {
    // (A) 2.5 GiB discrete CUDA on 35B profile: k == 0 must fall to CpuOnly (not 0/40 Hybrid).
    let profile = qwen4_35b_profile();
    let d25 = BackendRegistry::from_fixture_json(
        &fixture_json(
            "cuda",
            "Small2.5G",
            2 * GIB + 512 * 1024 * 1024,
            2 * GIB + 512 * 1024 * 1024,
            r#"{"kind":"discrete"}"#,
        ),
        "2.5g.json",
    )
    .expect("fixture");
    let dec = solve_placement(&d25, &PlacementRequest::default(), &profile).expect("cpu");
    assert_eq!(dec.backend, "cpu");
    assert_eq!(dec.mode, PlacementMode::CpuOnly);
    assert_eq!(dec.gpu_layers_resolved, 0);

    // (B) max_fitting_layers exact counts + boundary (kills <= -> < and lo <= hi mutants).
    let p4 = ModelMemoryProfile {
        total_layers: 4,
        weights_bytes: 400,
        kv_bytes: 0,
        gdn_state_bytes: 0,
        activation_bytes: 0,
    };
    assert_eq!(p4.max_fitting_layers(114, false).expect("0"), 0);
    assert_eq!(p4.max_fitting_layers(115, false).expect("1"), 1);
    assert_eq!(p4.max_fitting_layers(229, false).expect("1"), 1);
    assert_eq!(p4.max_fitting_layers(230, false).expect("2"), 2);
    assert_eq!(p4.max_fitting_layers(460, false).expect("4"), 4);

    // (E) Non-divisible multi-layer div_ceil (10/3 = ceil 4, +15% = 5; floor 3 would give 4).
    let p3 = ModelMemoryProfile {
        total_layers: 3,
        weights_bytes: 10,
        kv_bytes: 0,
        gdn_state_bytes: 0,
        activation_bytes: 0,
    };
    assert_eq!(p3.required_bytes(1, false).expect("ceil"), 5);

    // (C & D) NotCompiled entry -> FeatureDisabled (9); CompiledIn+Unavailable(NoDevice) -> BackendUnavailable (14).
    let status_json = r#"{
  "schema": "apr.backend-registry.v1",
  "discovered_at_unix": 1776000000,
  "source": "fixture",
  "reserve_bytes": 0,
  "reserve_basis": "test",
  "entries": [
    {
      "kind": "hip", "api": "hip", "device_index": null, "device_uid": null,
      "device_name": "", "vendor": "", "vendor_id": null, "device_type": "",
      "mem_total": null, "mem_free": null, "mem_kind": {"kind": "discrete"},
      "compute_class": null, "caps": [],
      "source": {"kind": "not-compiled"},
      "status": {"state": "unavailable", "kind": "not-compiled"},
      "transport": null
    },
    {
      "kind": "wgpu", "api": "wgpu", "device_index": 0, "device_uid": "wgpu-0",
      "device_name": "Offline WGPU", "vendor": "AMD", "vendor_id": 4098, "device_type": "discrete-gpu",
      "mem_total": 17179869184, "mem_free": 17179869184, "mem_kind": {"kind": "discrete"},
      "compute_class": null, "caps": [],
      "source": {"kind": "compiled-in"},
      "status": {"state": "unavailable", "kind": "no-device"},
      "transport": "vulkan"
    },
    {
      "kind": "cpu", "api": "cpu", "device_index": null, "device_uid": null,
      "device_name": "Host CPU", "vendor": "host", "vendor_id": null, "device_type": "cpu",
      "mem_total": null, "mem_free": null, "mem_kind": {"kind": "discrete"},
      "compute_class": "avx512", "caps": [],
      "source": {"kind": "compiled-in"}, "status": {"state": "ready"}, "transport": null
    }
  ],
  "selected": {"kind": "cpu", "device_index": null, "reason": "no gpu"}
}"#;
    let sreg = BackendRegistry::from_fixture_json(status_json, "status.json").expect("fixture");
    // (F) Exercise "hip", "rocm", "wgpu", and "gpu" arms of parse_kind / explicit_kind.
    assert_eq!(
        solve_placement(
            &sreg,
            &PlacementRequest {
                backend: Some("hip"),
                ..Default::default()
            },
            &p4
        )
        .expect_err("hip not compiled")
        .exit_code_value(),
        9
    );
    assert_eq!(
        solve_placement(
            &sreg,
            &PlacementRequest {
                backend: Some("rocm"),
                ..Default::default()
            },
            &p4
        )
        .expect_err("rocm alias not compiled")
        .exit_code_value(),
        9
    );
    assert_eq!(
        solve_placement(
            &sreg,
            &PlacementRequest {
                backend: Some("wgpu"),
                ..Default::default()
            },
            &p4
        )
        .expect_err("wgpu compiled but unavailable -> 14")
        .exit_code_value(),
        14
    );
    assert_eq!(
        solve_placement(
            &sreg,
            &PlacementRequest {
                backend: Some("gpu"),
                ..Default::default()
            },
            &p4
        )
        .expect_err("gpu compiled (wgpu) but unavailable -> 14")
        .exit_code_value(),
        14
    );

    // (F1) Single NotCompiled marker (source=not-compiled, status=ready) -> FeatureDisabled (9) (kills && -> ||).
    let one_nc_json = status_json.replace(
        r#""status": {"state": "unavailable", "kind": "not-compiled"}"#,
        r#""status": {"state": "ready"}"#,
    );
    let one_nc_reg =
        BackendRegistry::from_fixture_json(&one_nc_json, "one-nc.json").expect("fixture");
    assert_eq!(
        solve_placement(
            &one_nc_reg,
            &PlacementRequest {
                backend: Some("hip"),
                ..Default::default()
            },
            &p4
        )
        .expect_err("source=not-compiled must return exit 9 even if status=ready")
        .exit_code_value(),
        9
    );

    // (F2) One-layer hybrid fit (3 GiB discrete CUDA on 35B profile -> 1/40 hybrid; kills k > 0 -> k > 1).
    let d3 = BackendRegistry::from_fixture_json(
        &fixture_json(
            "cuda",
            "OneLayer3G",
            3 * GIB,
            3 * GIB,
            r#"{"kind":"discrete"}"#,
        ),
        "3g.json",
    )
    .expect("fixture");
    let hyb1 =
        solve_placement(&d3, &PlacementRequest::default(), &profile).expect("1-layer hybrid");
    assert_eq!(hyb1.backend, "cuda+cpu");
    assert_eq!(hyb1.mode, PlacementMode::Hybrid);
    assert_eq!(hyb1.gpu_layers_resolved, 1);

    // (F3) Auto-ladder & explicit --gpu with ready wgpu and ready hip entries (kills deleting Wgpu/Hip).
    let wgpu_reg = BackendRegistry::from_fixture_json(
        &fixture_json(
            "wgpu",
            "RADV W5700X",
            16 * GIB,
            16 * GIB,
            r#"{"kind":"discrete"}"#,
        ),
        "wgpu16.json",
    )
    .expect("fixture");
    let auto_wgpu =
        solve_placement(&wgpu_reg, &PlacementRequest::default(), &p4).expect("auto wgpu");
    assert_eq!(auto_wgpu.backend, "wgpu");
    assert_eq!(auto_wgpu.mode, PlacementMode::FullGpu);
    let exp_wgpu = solve_placement(
        &wgpu_reg,
        &PlacementRequest {
            gpu: true,
            ..Default::default()
        },
        &p4,
    )
    .expect("--gpu wgpu");
    assert_eq!(exp_wgpu.backend, "wgpu");

    let hip_reg = BackendRegistry::from_fixture_json(
        &fixture_json(
            "hip",
            "RX 7700S HIP",
            16 * GIB,
            16 * GIB,
            r#"{"kind":"discrete"}"#,
        ),
        "hip16.json",
    )
    .expect("fixture");
    let auto_hip = solve_placement(&hip_reg, &PlacementRequest::default(), &p4).expect("auto hip");
    assert_eq!(auto_hip.backend, "hip");
    assert_eq!(auto_hip.mode, PlacementMode::FullGpu);
    let exp_hip = solve_placement(
        &hip_reg,
        &PlacementRequest {
            gpu: true,
            ..Default::default()
        },
        &p4,
    )
    .expect("--gpu hip");
    assert_eq!(exp_hip.backend, "hip");

    // GQA KV formula: 28 layers, ctx 4096, kv_heads 4, head_dim 128, fp16 (2B), non-hybrid -> 234,881,024 B (0.219 GiB) KV, 0 GDN -> FITS 10 GiB VRAM!
    let d10 = BackendRegistry::from_fixture_json(
        &fixture_json(
            "cuda",
            "RTX 10G",
            10 * GIB,
            10 * GIB,
            r#"{"kind":"discrete"}"#,
        ),
        "10g.json",
    )
    .expect("fixture");
    let fits_4k = ModelMemoryProfile::from_session_dims(28, 8 * GIB, 4096, 4, 128, 2, false);
    assert_eq!(fits_4k.kv_bytes, 234_881_024);
    assert_eq!(fits_4k.gdn_state_bytes, 0);
    assert_eq!(fits_4k.activation_bytes, 2048);
    let ok_4k = solve_placement(
        &d10,
        &PlacementRequest {
            gpu: true,
            ..Default::default()
        },
        &fits_4k,
    )
    .expect("8 GiB + 0.219 GiB GQA KV + 15% headroom (~9.45 GiB) must fit 10 GiB VRAM");
    assert_eq!(ok_4k.mode, PlacementMode::FullGpu);

    // Hybrid GDN adds bounded recurrent state; non-hybrid does not.
    let hyb_p = ModelMemoryProfile::from_session_dims(28, 8 * GIB, 4096, 4, 128, 2, true);
    assert_eq!(hyb_p.gdn_state_bytes, 229_376);

    // Same 8 GiB weights at 32k ctx -> 1,879,048,192 B (1.75 GiB) KV -> ~11.21 GiB > 10 GiB -> exit 14.
    let oom_32k = ModelMemoryProfile::from_session_dims(28, 8 * GIB, 32_768, 4, 128, 2, false);
    assert_eq!(oom_32k.kv_bytes, 1_879_048_192);
    let kv_oom = solve_placement(
        &d10,
        &PlacementRequest {
            gpu: true,
            ..Default::default()
        },
        &oom_32k,
    )
    .expect_err("8 GiB weights + 1.75 GiB KV at 32k ctx must exit 14 on 10 GiB VRAM");
    assert_eq!(kv_oom.exit_code_value(), 14);

    // Ready wgpu entry with mem_free == null must NOT admit explicit --backend wgpu --gpu-layers all.
    let wgpu_null = fixture_json("wgpu", "Unknown WGPU", 0, 0, r#"{"kind":"discrete"}"#).replacen(
        "\"mem_free\":0",
        "\"mem_free\":null",
        1,
    );
    let reg_null =
        BackendRegistry::from_fixture_json(&wgpu_null, "wgpu-null.json").expect("fixture");
    let null_err = solve_placement(
        &reg_null,
        &PlacementRequest {
            backend: Some("wgpu"),
            gpu_layers: Some(GpuLayerRequest::All),
            ..Default::default()
        },
        &fits_4k,
    )
    .expect_err("wgpu with mem_free=null must fail closed with exit 14 on --gpu-layers all");
    assert_eq!(null_err.exit_code_value(), 14);
}

#[test]
fn working_set_limit_cap_and_auto_ladder_metal_and_overflow_guarded() {
    let profile = ModelMemoryProfile {
        total_layers: 10,
        weights_bytes: 10 * GIB,
        kv_bytes: 0,
        gdn_state_bytes: 0,
        activation_bytes: 0,
    };
    // UMA has 32 GiB mem_free but working_set_limit=8 GiB -> cannot fit 12.5 GiB!
    let capped = fixture_json(
        "metal",
        "Apple UMA Capped",
        32 * GIB,
        32 * GIB,
        r#"{"kind":"unified","working_set_limit":8589934592}"#,
    );
    let reg_cap = BackendRegistry::from_fixture_json(&capped, "uma-cap.json").expect("fixture");
    let err = solve_placement(
        &reg_cap,
        &PlacementRequest {
            backend: Some("metal"),
            ..Default::default()
        },
        &profile,
    )
    .expect_err("working_set_limit must cap UMA fit");
    assert_eq!(err.exit_code_value(), 14);

    // Auto-ladder picks Metal when CUDA absent and 32 GiB UMA fits 12.5 GiB.
    let ok_uma = fixture_json(
        "metal",
        "Apple M4 32GB",
        32 * GIB,
        32 * GIB,
        r#"{"kind":"unified","working_set_limit":24696061952}"#,
    );
    let reg_ok = BackendRegistry::from_fixture_json(&ok_uma, "m4-32g.json").expect("fixture");
    let dec = solve_placement(&reg_ok, &PlacementRequest::default(), &profile).expect("metal");
    assert_eq!(dec.backend, "metal");
    assert_eq!(dec.mode, PlacementMode::FullGpu);
    assert_eq!(dec.gpu_layers_resolved, 10);

    // Overflow in required_bytes returns Err instead of wrapping.
    let huge = ModelMemoryProfile {
        total_layers: 1,
        weights_bytes: u64::MAX,
        kv_bytes: u64::MAX,
        gdn_state_bytes: 0,
        activation_bytes: 0,
    };
    assert!(huge.required_bytes(1, false).is_err());
}
