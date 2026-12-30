use super::*;

fn mech() -> MechanismProof {
    MechanismProof {
        device: "cuda".into(),
        sm: "sm_89".into(),
        features: "cuda".into(),
        git_sha: "abc1234".into(),
    }
}

#[test]
fn phase_split_rejects_invalid_timings() {
    let ok = PhaseSplit::new(-0.0, -0.0, 10.0).expect("valid");
    assert_eq!(ok.load_ms, 0.0);
    assert!(ok.load_ms.is_sign_positive());
    assert_eq!(ok.ttft_ms, 0.0);
    assert!(ok.ttft_ms.is_sign_positive());
    assert_eq!(ok.steady_decode_ms, 10.0);

    for (l, t, s) in [
        (-0.1, 0.0, 10.0),
        (f64::NAN, 0.0, 10.0),
        (f64::INFINITY, 0.0, 10.0),
        (0.0, -0.1, 10.0),
        (0.0, f64::INFINITY, 10.0),
        (0.0, 0.0, 0.0),
        (0.0, 0.0, -1.0),
        (0.0, 0.0, f64::NAN),
        (0.0, 0.0, f64::INFINITY),
    ] {
        assert!(
            PhaseSplit::new(l, t, s).is_err(),
            "must reject ({l},{t},{s})"
        );
    }
}

#[test]
fn reconciliation_rejects_drift_and_non_finite_and_tracks_cpu_fallbacks() {
    assert_eq!(WALL_RECONCILE_TOL, 0.01);
    let phases = PhaseSplit::new(12.0, 4.5, 10.0).expect("phases");
    let rows = vec![
        KernelRow {
            name: "q4k_gemv".into(),
            calls: 40,
            ms: 6.0,
            backend: KernelBackend::Gpu {
                device: "RTX 4090".into(),
                sm: "sm_89".into(),
            },
        },
        KernelRow {
            name: "lm_head".into(),
            calls: 1,
            ms: 1.5,
            backend: KernelBackend::CpuFallback {
                tensor: "output.weight".into(),
                quant: "Q6_K".into(),
            },
        },
    ];

    // Exact reconciliation: 6.0 + 1.5 + 2.5 == 10.0 (0% drift).
    let rep = ProfileTelemetryReport::new(phases, rows.clone(), 2.5, mech()).expect("reconciled");
    assert_eq!(rep.unaccounted_ms, 2.5);
    assert_eq!(rep.cpu_fallback_tensors, vec!["output.weight(Q6_K)"]);

    // Exact IEEE-754 boundary: steady=100.0, sum=100.0, unaccounted=1.0 -> drift == 1.0 == limit.
    let p100 = PhaseSplit::new(0.0, 0.0, 100.0).expect("p100");
    let r100 = vec![KernelRow {
        name: "gemv".into(),
        calls: 1,
        ms: 100.0,
        backend: KernelBackend::Gpu {
            device: "cuda".into(),
            sm: "sm_89".into(),
        },
    }];
    assert!(ProfileTelemetryReport::new(p100, r100.clone(), 1.0, mech()).is_ok());
    let over100 = ProfileTelemetryReport::new(p100, r100, 1.0001, mech()).unwrap_err();
    assert!(
        over100.contains("wall-time reconciliation drift"),
        "{over100}"
    );

    // Boundary on 10.0ms: +1.0% ok, +1.01% and -1.01% rejected.
    assert!(ProfileTelemetryReport::new(phases, rows.clone(), 2.6, mech()).is_ok());
    assert!(ProfileTelemetryReport::new(phases, rows.clone(), 2.601, mech()).is_err());
    assert!(ProfileTelemetryReport::new(phases, rows.clone(), 2.399, mech()).is_err());

    // Negative, NaN, and INFINITY unaccounted_ms all rejected (blocks over-attribution cancel).
    for bad_unacc in [-40.0, f64::NAN, f64::INFINITY] {
        let err = ProfileTelemetryReport::new(phases, rows.clone(), bad_unacc, mech()).unwrap_err();
        assert!(err.contains("invalid unaccounted_ms"), "{err}");
    }
    let over_rows = vec![KernelRow {
        name: "q4k_gemv".into(),
        calls: 1,
        ms: 50.0,
        backend: KernelBackend::Gpu {
            device: "cuda".into(),
            sm: "sm_89".into(),
        },
    }];
    assert!(ProfileTelemetryReport::new(phases, over_rows, -40.0, mech()).is_err());

    // Unvalidated PhaseSplit struct literals fail closed in new().
    for bad_steady in [f64::NAN, f64::INFINITY, 0.0] {
        let bad_phases = PhaseSplit {
            load_ms: 0.0,
            ttft_ms: 0.0,
            steady_decode_ms: bad_steady,
        };
        assert!(ProfileTelemetryReport::new(bad_phases, vec![], 0.0, mech()).is_err());
    }

    // Negative kernel ms rejected even when unaccounted_ms compensates to zero drift.
    let mut bad_rows = rows.clone();
    bad_rows[0].ms = -0.01;
    let neg_err = ProfileTelemetryReport::new(phases, bad_rows, 8.51, mech()).unwrap_err();
    assert!(neg_err.contains("invalid kernel ms"), "{neg_err}");

    // Zero kernel ms is valid (kills `< 0.0` -> `<= 0.0`) and -0.0 is canonicalized.
    let mut zero_rows = rows.clone();
    zero_rows[0].ms = -0.0;
    let zrep = ProfileTelemetryReport::new(phases, zero_rows, 8.5, mech()).expect("zero ms");
    assert!(zrep.rows[0].ms.is_sign_positive());

    let mut nan_rows = rows;
    nan_rows[0].ms = f64::NAN;
    assert!(ProfileTelemetryReport::new(phases, nan_rows, 2.5, mech()).is_err());
}

#[test]
fn from_inputs_reconciles_unaccounted_ms_and_classifies_gpu_vs_cpu_fallbacks() {
    let gpu = ProfileTelemetryReport::from_inputs(
        10_000.0,
        "cuda",
        &[("q4k", 40, 6_000.0), ("gdn", 30, 1_500.0)],
    )
    .expect("gpu report");
    assert_eq!(gpu.phases.load_ms, 0.0);
    assert_eq!(gpu.phases.ttft_ms, 0.0);
    assert_eq!(gpu.phases.steady_decode_ms, 10.0);
    assert!((gpu.unaccounted_ms - 2.5).abs() < 1e-9);
    assert!(gpu.cpu_fallback_tensors.is_empty());
    assert_eq!(gpu.rows[0].calls, 40);
    assert!(matches!(gpu.rows[0].backend, KernelBackend::Gpu { .. }));
    assert_eq!(gpu.mechanism.device, "cuda");
    assert_eq!(gpu.mechanism.sm, "unknown");
    let expected_feats = match (cfg!(feature = "inference"), cfg!(feature = "cuda")) {
        (true, true) => "inference,cuda",
        (true, false) => "inference",
        (false, true) => "cuda",
        (false, false) => "none",
    };
    assert_eq!(gpu.mechanism.features, expected_feats);
    assert_eq!(compiled_features(), expected_feats);
    assert_eq!(
        gpu.mechanism.git_sha,
        option_env!("APR_GIT_SHA").unwrap_or("unknown")
    );

    let wgpu = ProfileTelemetryReport::from_inputs(5_000.0, "wgpu", &[("attn", 10, 4_000.0)])
        .expect("wgpu report");
    assert!(wgpu.cpu_fallback_tensors.is_empty());
    assert_eq!(
        wgpu.rows[0].backend,
        KernelBackend::Gpu {
            device: "wgpu".into(),
            sm: "unknown".into(),
        }
    );

    // Descriptive GPU backend + separate "cpu" and "fallback" hotspots + -0.0 canonicalization.
    let mixed = ProfileTelemetryReport::from_inputs(
        5_000.0,
        "CUDA (RTX 4090)",
        &[
            ("q4k_gemv", 10, -0.0),
            ("cpu_embed", 1, 500.0),
            ("fallback_lm_head", 1, 500.0),
        ],
    )
    .expect("mixed GPU + CPU fallbacks");
    assert!(mixed.rows[0].ms.is_sign_positive());
    assert_eq!(
        mixed.rows[0].backend,
        KernelBackend::Gpu {
            device: "CUDA (RTX 4090)".into(),
            sm: "unknown".into(),
        }
    );
    assert_eq!(
        mixed.cpu_fallback_tensors,
        vec!["cpu_embed(cpu)", "fallback_lm_head(cpu)"]
    );
    for gpu_name in ["cuda-0", "wgpu-vulkan"] {
        let r = ProfileTelemetryReport::from_inputs(1_000.0, gpu_name, &[("k", 1, 500.0)])
            .expect("gpu backend");
        assert!(
            matches!(r.rows[0].backend, KernelBackend::Gpu { .. }),
            "{gpu_name}"
        );
    }
    let non_gpu = ProfileTelemetryReport::from_inputs(1_000.0, "cudart", &[("k", 1, 500.0)])
        .expect("non-gpu prefix");
    assert_eq!(non_gpu.cpu_fallback_tensors, vec!["k(cpu)"]);

    let cpu = ProfileTelemetryReport::from_inputs(
        10_000.0,
        "cpu",
        &[("embed", 1, 2_000.0), ("lm_head", 1, 3_000.0)],
    )
    .expect("cpu report");
    assert!((cpu.unaccounted_ms - 5.0).abs() < 1e-9);
    assert_eq!(cpu.cpu_fallback_tensors, vec!["embed(cpu)", "lm_head(cpu)"]);

    // Serde tagged enum + JSON round-trip pin.
    let j = serde_json::to_string(&cpu.rows[0].backend).expect("serde");
    assert!(j.contains(r#""kind":"cpu_fallback""#), "{j}");
    let jg = serde_json::to_string(&gpu.rows[0].backend).expect("serde gpu");
    assert!(jg.contains(r#""kind":"gpu""#), "{jg}");
    let parsed: serde_json::Value =
        serde_json::from_str(&serde_json::to_string(&gpu).expect("report json")).expect("valid");
    assert_eq!(parsed["phases"]["steady_decode_ms"], 10.0);
}

#[test]
fn from_inputs_fails_closed_on_invalid_totals_hotspots_and_over_attribution() {
    for bad_total in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let err = ProfileTelemetryReport::from_inputs(bad_total, "cuda", &[]).unwrap_err();
        assert!(err.contains("invalid total_inference_us"), "{err}");
    }
    for bad_time in [-0.01, f64::NAN, f64::INFINITY] {
        let err = ProfileTelemetryReport::from_inputs(10_000.0, "cuda", &[("x", 1, bad_time)])
            .unwrap_err();
        assert!(err.contains("invalid hotspot time_us"), "{err}");
    }
    let ok_jitter = ProfileTelemetryReport::from_inputs(10_000.0, "cuda", &[("q4k", 1, 10_090.0)])
        .expect("+0.9% over-attribution within 1% tolerance");
    assert_eq!(ok_jitter.unaccounted_ms, 0.0);

    let over_err =
        ProfileTelemetryReport::from_inputs(10_000.0, "cuda", &[("q4k", 1, 10_110.0)]).unwrap_err();
    assert!(
        over_err.contains("wall-time reconciliation drift"),
        "{over_err}"
    );
}
