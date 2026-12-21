//! Default-CI unit tests for P2 (`qwen35_decode_graph_enabled`, `qwen35_decode_graph_from_env`,
//! and `qwen35_use_device_greedy`).

use super::{qwen35_decode_graph_enabled, qwen35_decode_graph_from_env, qwen35_use_device_greedy};

#[test]
fn qwen35_decode_graph_from_env_pins_all_env_names_and_values() {
    let lookup = |pairs: &[(&str, &str)]| {
        let map: std::collections::HashMap<String, String> = pairs
            .iter()
            .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
            .collect();
        qwen35_decode_graph_from_env(move |k| map.get(k).cloned())
    };
    assert!(lookup(&[]));
    assert!(lookup(&[("QWEN35_CUDA_GRAPH", "1")]));
    assert!(!lookup(&[("QWEN35_CUDA_GRAPH", "off")]));
    assert!(!lookup(&[("CPU_RMSNORM", "1")]));
    assert!(!lookup(&[("CORRECTNESS_MODE", "1")]));
    assert!(lookup(&[("CPU_RMSNORM", "0"), ("CORRECTNESS_MODE", "2")]));
}

#[test]
fn qwen35_decode_graph_defaults_on_unless_disabled_or_cpu_diagnostic() {
    assert!(qwen35_decode_graph_enabled(None, false));
    assert!(qwen35_decode_graph_enabled(Some("1"), false));
    assert!(qwen35_decode_graph_enabled(Some("true"), false));
    assert!(qwen35_decode_graph_enabled(Some(""), false));
    for off in ["0", "false", "FALSE", "off", " OFF ", " 0 "] {
        assert!(
            !qwen35_decode_graph_enabled(Some(off), false),
            "expected graph disabled for QWEN35_CUDA_GRAPH={off:?}"
        );
    }
    assert!(!qwen35_decode_graph_enabled(None, true));
    assert!(!qwen35_decode_graph_enabled(Some("1"), true));
    assert!(!qwen35_decode_graph_enabled(Some("0"), true));
}

#[test]
fn qwen35_device_greedy_gate_requires_validated_gpu_matching_kv_len_single_decode() {
    // Valid single-token decode step after prefill (state_kv_len == Some(start), start > 0).
    assert!(qwen35_use_device_greedy(true, true, Some(1), 1, 2, false));
    assert!(qwen35_use_device_greedy(
        true,
        true,
        Some(21),
        21,
        22,
        false
    ));
    // Every single guard must independently refuse when violated.
    assert!(!qwen35_use_device_greedy(false, true, Some(1), 1, 2, false));
    assert!(!qwen35_use_device_greedy(true, false, Some(1), 1, 2, false));
    assert!(!qwen35_use_device_greedy(true, true, None, 1, 2, false));
    assert!(!qwen35_use_device_greedy(true, true, Some(2), 1, 2, false));
    assert!(!qwen35_use_device_greedy(true, true, Some(0), 0, 1, false));
    assert!(!qwen35_use_device_greedy(true, true, Some(1), 1, 3, false));
    assert!(!qwen35_use_device_greedy(true, true, Some(1), 1, 1, false));
    assert!(!qwen35_use_device_greedy(true, true, Some(1), 1, 2, true));
}
