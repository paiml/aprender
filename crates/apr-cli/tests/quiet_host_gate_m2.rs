//! Falsification tests for CRUX Magnitude M-2 (#8150) quiet-host gate.

use apr_cli::quiet_host_gate::{evaluate_quiet_host, HostSample, QuietHostPolicy};

#[test]
fn m2_negative_control_busy_gpu_refused_with_reason() {
    let sample = HostSample {
        gpu_util_pct: Some(42.0),
        gpu_temp_c: Some(48.0),
        cpu_load_1m: 0.5,
        cpu_cores: 16,
    };
    let trace = evaluate_quiet_host(&sample, QuietHostPolicy::default());
    assert!(!trace.admitted);
    let reason = trace.reason.expect("refusal must explain why");
    assert!(reason.contains("GPU busy"), "unexpected reason: {reason}");
}

#[test]
fn m2_negative_control_no_temp_sensor_judged_on_idleness_alone() {
    let sample = HostSample {
        gpu_util_pct: Some(1.0),
        gpu_temp_c: None,
        cpu_load_1m: 0.8,
        cpu_cores: 16,
    };
    let trace = evaluate_quiet_host(&sample, QuietHostPolicy::default());
    assert!(trace.admitted);
    assert!(trace.judged_on_idleness_alone);
    assert!(trace
        .notes
        .iter()
        .any(|n| n.contains("judged on idleness alone")));
}

#[test]
fn m2_refuses_hot_gpu_and_busy_cpu() {
    let hot = HostSample {
        gpu_util_pct: Some(0.0),
        gpu_temp_c: Some(81.0),
        cpu_load_1m: 0.4,
        cpu_cores: 16,
    };
    let hot_trace = evaluate_quiet_host(&hot, QuietHostPolicy::default());
    assert!(!hot_trace.admitted);
    assert!(hot_trace
        .reason
        .as_deref()
        .unwrap_or("")
        .contains("thermally elevated"));

    let busy_cpu = HostSample {
        gpu_util_pct: Some(0.0),
        gpu_temp_c: Some(40.0),
        cpu_load_1m: 12.0,
        cpu_cores: 8,
    };
    let cpu_trace = evaluate_quiet_host(&busy_cpu, QuietHostPolicy::default());
    assert!(!cpu_trace.admitted);
    assert!(cpu_trace
        .reason
        .as_deref()
        .unwrap_or("")
        .contains("CPU busy"));
}
