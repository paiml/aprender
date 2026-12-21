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
    let ok = PhaseSplit::new(0.0, 0.0, 10.0).expect("valid");
    assert_eq!(ok.load_ms, 0.0);
    assert_eq!(ok.ttft_ms, 0.0);
    assert_eq!(ok.steady_decode_ms, 10.0);

    for (l, t, s) in [
        (-0.1, 0.0, 10.0),
        (f64::NAN, 0.0, 10.0),
        (0.0, -0.1, 10.0),
        (0.0, f64::INFINITY, 10.0),
        (0.0, 0.0, 0.0),
        (0.0, 0.0, -1.0),
        (0.0, 0.0, f64::NAN),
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

    // Boundary: +1% drift (0.10ms on 10.0ms) is accepted; +1.01% (0.101ms) is rejected.
    assert!(ProfileTelemetryReport::new(phases, rows.clone(), 2.6, mech()).is_ok());
    let drift_err = ProfileTelemetryReport::new(phases, rows.clone(), 2.61, mech()).unwrap_err();
    assert!(
        drift_err.contains("wall-time reconciliation drift"),
        "{drift_err}"
    );
    assert!(ProfileTelemetryReport::new(phases, rows.clone(), 2.39, mech()).is_err());

    // Non-finite unaccounted_ms rejected.
    assert!(ProfileTelemetryReport::new(phases, rows.clone(), f64::NAN, mech()).is_err());

    // Negative or NaN kernel ms rejected.
    let mut bad_rows = rows.clone();
    bad_rows[0].ms = -0.01;
    assert!(ProfileTelemetryReport::new(phases, bad_rows, 2.5, mech()).is_err());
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
    assert_eq!(gpu.phases.steady_decode_ms, 10.0);
    assert!((gpu.unaccounted_ms - 2.5).abs() < 1e-9);
    assert!(gpu.cpu_fallback_tensors.is_empty());
    assert_eq!(gpu.rows[0].calls, 40);
    assert!(matches!(gpu.rows[0].backend, KernelBackend::Gpu { .. }));

    let wgpu = ProfileTelemetryReport::from_inputs(5_000.0, "wgpu", &[("attn", 10, 4_000.0)])
        .expect("wgpu report");
    assert!(wgpu.cpu_fallback_tensors.is_empty());

    let cpu = ProfileTelemetryReport::from_inputs(
        10_000.0,
        "cpu",
        &[("embed", 1, 2_000.0), ("lm_head", 1, 3_000.0)],
    )
    .expect("cpu report");
    assert!((cpu.unaccounted_ms - 5.0).abs() < 1e-9);
    assert_eq!(cpu.cpu_fallback_tensors, vec!["embed(cpu)", "lm_head(cpu)"]);

    // Serde tagged enum pin.
    let j = serde_json::to_string(&cpu.rows[0].backend).expect("serde");
    assert!(j.contains(r#""kind":"cpu_fallback""#), "{j}");
    let jg = serde_json::to_string(&gpu.rows[0].backend).expect("serde gpu");
    assert!(jg.contains(r#""kind":"gpu""#), "{jg}");
}
