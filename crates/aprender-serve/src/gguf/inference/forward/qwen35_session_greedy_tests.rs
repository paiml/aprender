//! Default-CI unit tests for P2 (`qwen35_decode_graph_enabled`, `qwen35_decode_graph_from_env`,
//! `qwen35_decode_graph_active`, `qwen35_use_device_greedy`, `qwen35_degrade_or_fallback`,
//! `qwen35_greedy_step_or_recover`, and `qwen35_finalize_graphed_step`).

use super::{
    qwen35_decode_graph_active, qwen35_decode_graph_enabled, qwen35_decode_graph_from_env,
    qwen35_degrade_or_fallback, qwen35_finalize_graphed_step, qwen35_greedy_step_or_recover,
    qwen35_use_device_greedy,
};
use crate::error::RealizarError;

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
    assert!(lookup(&[
        ("CPU_RMSNORM", "true"),
        ("CORRECTNESS_MODE", "true")
    ]));
}

#[test]
fn qwen35_decode_graph_defaults_on_unless_disabled_or_cpu_diagnostic() {
    for on in ["1", "true", "", "no", "00", "disabled"] {
        assert!(
            qwen35_decode_graph_enabled(Some(on), false),
            "expected graph enabled for QWEN35_CUDA_GRAPH={on:?}"
        );
    }
    assert!(qwen35_decode_graph_enabled(None, false));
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
fn qwen35_decode_graph_active_truth_table() {
    assert!(qwen35_decode_graph_active(true, false));
    assert!(!qwen35_decode_graph_active(true, true));
    assert!(!qwen35_decode_graph_active(false, false));
    assert!(!qwen35_decode_graph_active(false, true));
}

#[test]
fn qwen35_degrade_or_fallback_disables_graph_before_cpu_fallback() {
    let (mut disabled, mut fell_back) = (false, false);
    qwen35_degrade_or_fallback(
        true,
        || disabled = true,
        || {
            fell_back = true;
            Ok(())
        },
    )
    .expect("graph disarm succeeds");
    assert!(disabled && !fell_back);

    let (mut disabled, mut fell_back) = (false, false);
    qwen35_degrade_or_fallback(
        false,
        || disabled = true,
        || {
            fell_back = true;
            Ok(())
        },
    )
    .expect("cpu fallback succeeds");
    assert!(!disabled && fell_back);

    let err = qwen35_degrade_or_fallback(
        false,
        || {},
        || {
            Err(RealizarError::InvalidShape {
                reason: "fb".into(),
            })
        },
    )
    .expect_err("fallback err propagates");
    assert!(err.to_string().contains("fb"));
}

#[test]
fn qwen35_greedy_step_or_recover_pins_token_index_and_recovery_tiebreak() {
    let tokens = [99u32, 77, 55];
    let step = qwen35_greedy_step_or_recover(
        &tokens,
        1,
        |tok, pos| {
            assert_eq!((tok, pos), (77, 1));
            Ok(123)
        },
        |_| panic!("recover must not run on Ok"),
    )
    .expect("ok step");
    assert_eq!(step.token, 123);
    assert!(step.logits.is_none());

    let recovered = qwen35_greedy_step_or_recover(
        &tokens,
        2,
        |tok, pos| {
            assert_eq!((tok, pos), (55, 2));
            Err(RealizarError::InvalidShape {
                reason: "gpu boom".into(),
            })
        },
        |reason| {
            assert!(reason.contains("position 2") && reason.contains("gpu boom"));
            Ok(vec![1.0, 5.0, 5.0, 2.0])
        },
    )
    .expect("recovered step");
    assert_eq!(recovered.token, 1, "argmax tie must pick lowest index");
    assert!(recovered.logits.is_none());

    let err = qwen35_greedy_step_or_recover(
        &tokens,
        1,
        |_, _| {
            Err(RealizarError::InvalidShape {
                reason: "gpu boom".into(),
            })
        },
        |_| {
            Err(RealizarError::InvalidShape {
                reason: "recover boom".into(),
            })
        },
    )
    .expect_err("recover err propagates");
    assert!(err.to_string().contains("recover boom"));
}

#[test]
fn qwen35_finalize_graphed_step_syncs_on_ok_and_surfaces_sync_err() {
    let mut synced = false;
    let v = qwen35_finalize_graphed_step(Ok(42u32), || {
        synced = true;
        Ok(())
    })
    .expect("ok + sync ok");
    assert_eq!(v, 42);
    assert!(synced);

    let err = qwen35_finalize_graphed_step(Ok(42u32), || {
        Err(RealizarError::InvalidShape {
            reason: "ok sync fail".into(),
        })
    })
    .expect_err("ok + sync err must fail");
    assert!(err.to_string().contains("ok sync fail"));

    let mut synced = false;
    let err = qwen35_finalize_graphed_step::<u32>(
        Err(RealizarError::InvalidShape {
            reason: "primary fail".into(),
        }),
        || {
            synced = true;
            Ok(())
        },
    )
    .expect_err("primary err preserved");
    assert!(synced);
    assert!(err.to_string().contains("primary fail"));

    let err = qwen35_finalize_graphed_step::<u32>(
        Err(RealizarError::InvalidShape {
            reason: "primary fail".into(),
        }),
        || {
            Err(RealizarError::InvalidShape {
                reason: "sync boom".into(),
            })
        },
    )
    .expect_err("both primary and sync errs surfaced");
    let msg = err.to_string();
    assert!(msg.contains("primary fail") && msg.contains("sync boom"));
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
