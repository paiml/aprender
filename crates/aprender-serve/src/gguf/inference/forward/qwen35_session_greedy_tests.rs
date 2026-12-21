//! Default-CI unit tests for Qwen3.5 CUDA decode graph default-ON env resolution (P2 / #8079).

use super::qwen35_decode_graph_from_env;
use std::collections::HashMap;

fn env_eval(pairs: &[(&str, &str)]) -> bool {
    let map: HashMap<&str, &str> = pairs.iter().copied().collect();
    qwen35_decode_graph_from_env(|k| map.get(k).map(|v| (*v).to_string()))
}

#[test]
fn qwen35_decode_graph_defaults_on_and_honors_opt_out_and_diagnostic_knobs() {
    // Default ON when no env vars are set.
    assert!(env_eval(&[]));

    // Explicit opt-in values keep graph ON.
    for v in ["1", "true", "on", "yes", "TRUE", " 1 "] {
        assert!(env_eval(&[("QWEN35_CUDA_GRAPH", v)]), "expected ON for {v}");
    }

    // Explicit opt-out values (ASCII case-insensitive, whitespace-trimmed) disable graph.
    for v in [
        "0",
        "false",
        "off",
        "no",
        "FALSE",
        "OFF",
        "NO",
        " 0 ",
        "\tfalse\n",
        " Off ",
        " no ",
    ] {
        assert!(
            !env_eval(&[("QWEN35_CUDA_GRAPH", v)]),
            "expected OFF for {v:?}"
        );
    }

    // Non-1 values for diagnostic knobs do NOT disable the graph.
    assert!(env_eval(&[("CPU_RMSNORM", "0")]));
    assert!(env_eval(&[("CORRECTNESS_MODE", "0")]));
    assert!(env_eval(&[("CPU_RMSNORM", "false")]));
    assert!(env_eval(&[("CORRECTNESS_MODE", "true")]));

    // CPU_RMSNORM=1 and CORRECTNESS_MODE=1 disable the graph even when QWEN35_CUDA_GRAPH=1.
    assert!(!env_eval(&[("CPU_RMSNORM", "1")]));
    assert!(!env_eval(&[("CORRECTNESS_MODE", "1")]));
    assert!(!env_eval(&[
        ("QWEN35_CUDA_GRAPH", "1"),
        ("CPU_RMSNORM", "1")
    ]));
    assert!(!env_eval(&[
        ("QWEN35_CUDA_GRAPH", "1"),
        ("CORRECTNESS_MODE", "1")
    ]));
}
