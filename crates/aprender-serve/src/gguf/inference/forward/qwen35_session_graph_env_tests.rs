//! Default-CI unit tests for Qwen3.5 CUDA decode graph default-ON env resolution (#4233 / #8079).

use super::{qwen35_decode_graph_from_env, QWEN35_GRAPH_OPT_OUT_VALUES};
use std::collections::HashMap;

fn env_eval(pairs: &[(&str, &str)]) -> bool {
    let map: HashMap<&str, &str> = pairs.iter().copied().collect();
    qwen35_decode_graph_from_env(|k| map.get(k).map(|v| (*v).to_string()))
}

#[test]
fn qwen35_decode_graph_defaults_on_and_honors_opt_out_and_diagnostic_knobs() {
    // Pin the exact opt-out set (kills adding or removing ANY opt-out token).
    assert_eq!(QWEN35_GRAPH_OPT_OUT_VALUES, &["0", "false", "off", "no"]);

    // Default ON when no env vars are set.
    assert!(env_eval(&[]));

    // Explicit opt-in, empty, unknown, and near-miss values keep graph ON
    // (kills empty/unknown -> OFF and extra-token opt-out mutations).
    for v in [
        "1", "true", "on", "yes", "TRUE", " 1 ", "", "   ", "2", "n", "disabled", "of", "00",
        "nope", "disable", "f",
    ] {
        assert!(
            env_eval(&[("QWEN35_CUDA_GRAPH", v)]),
            "expected ON for {v:?}"
        );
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
        "\u{a0}no",
    ] {
        assert!(
            !env_eval(&[("QWEN35_CUDA_GRAPH", v)]),
            "expected OFF for {v:?}"
        );
    }

    // Diagnostic knobs use exact == "1" matching layer_norm_gpu.rs:161,194,
    // token_logits.rs:85-92, and modules_utilities.rs:294-297
    // (kills adding .trim(), matching "", or non-"1" matches on CPU_RMSNORM / CORRECTNESS_MODE).
    for v in ["", "0", "false", "true", " 1 ", "1 ", " 1"] {
        assert!(
            env_eval(&[("CPU_RMSNORM", v)]),
            "CPU_RMSNORM={v:?} must keep graph ON"
        );
        assert!(
            env_eval(&[("CORRECTNESS_MODE", v)]),
            "CORRECTNESS_MODE={v:?} must keep graph ON"
        );
    }

    // Exact CPU_RMSNORM=1 and CORRECTNESS_MODE=1 disable the graph even when QWEN35_CUDA_GRAPH=1.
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
