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

#[test]
fn qwen35_cuda_glue_seams_are_pinned_verbatim() {
    let read_code = |rel: &str| -> String {
        std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(rel))
            .expect(rel)
            .lines()
            .filter(|l| !l.trim_start().starts_with("//"))
            .collect::<Vec<_>>()
            .join("\n")
    };

    let session = read_code("src/gguf/inference/forward/qwen35_session.rs");
    // (b) + (c) degrade_graph_or_fall_back GPU disarm + decode_graph_active check
    let degrade_golden = concat!(
        "fn degrade_graph_or_fall_back(&mut self, reason: &str) -> Result<()> {\n",
        "        #[cfg(feature = \"cuda\")] let active = matches!(&self.backend, Backend::Gpu(g) if g.model.decode_graph_active());\n",
        "        #[cfg(not(feature = \"cuda\"))] let active = false;\n",
        "        qwen35_degrade_or_fallback(active, || {\n",
        "            eprintln!(\"[aprender#4233] qwen35 decode graph failed ({reason}); disabling graph and retrying eager GPU\");\n",
        "            #[cfg(feature = \"cuda\")] if let Backend::Gpu(g) = &mut self.backend { g.model.set_decode_graph(false); }\n",
        "        }, || self.fall_back_to_cpu(reason))\n",
        "    }",
    );
    assert!(
        session.contains(degrade_golden),
        "degrade_graph_or_fall_back must match pinned golden verbatim"
    );

    // (d) forward() Err(Step::Gpu) retries from start = 0 after degrade_graph_or_fall_back
    let fwd_err_golden = concat!(
        "                Err(Step::Gpu(reason)) => {\n",
        "                    self.degrade_graph_or_fall_back(&reason)?;\n",
        "                    start = 0;\n",
        "                },",
    );
    assert!(
        session.contains(fwd_err_golden),
        "forward() GPU retry arm must reset start = 0"
    );

    // (a) + (d) forward_greedy() passes tokens[start] and recovers via degrade + forward(tokens, 0)
    let greedy_golden = concat!(
        "fn forward_greedy(&mut self, tokens: &[u32], start: usize, read_logits: bool) -> Result<Option<crate::session::GreedyStep>> {\n",
        "        #[cfg(feature = \"cuda\")] {\n",
        "            let (on_gpu, validated, kv_len) = match &self.backend {\n",
        "                Backend::Gpu(g) => (true, g.validated, g.state.as_ref().map(|s| s.kv_len)),\n",
        "                Backend::Cpu(_) => (false, false, None),\n",
        "            };\n",
        "            if !qwen35_use_device_greedy(on_gpu, validated, kv_len, start, tokens.len(), read_logits) { return Ok(None); }\n",
        "            let gpu_res = match &mut self.backend {\n",
        "                Backend::Gpu(g) => match g.state.as_mut() { Some(st) => g.model.forward_single_greedy(tokens[start], st, start), None => return Ok(None) },\n",
        "                Backend::Cpu(_) => return Ok(None),\n",
        "            };\n",
        "            return Ok(Some(qwen35_greedy_step_or_recover(tokens, start, |_, _| gpu_res, |reason| { self.degrade_graph_or_fall_back(reason)?; self.forward(tokens, 0) })?));\n",
        "        }\n",
        "        #[cfg(not(feature = \"cuda\"))] { let _ = (tokens, start, read_logits); Ok(None) }\n",
        "    }",
    );
    assert!(
        session.contains(greedy_golden),
        "forward_greedy must match pinned golden verbatim"
    );

    // (e) + (f) forward_qwen35_cuda_graph.rs graph_enabled() + run_graphed_step() sync_stream finalize
    let graph = read_code("src/gguf/cuda/forward_qwen35_cuda_graph.rs");
    let graph_env_golden = concat!(
        "pub(super) fn graph_enabled() -> bool {\n",
        "    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();\n",
        "    *ENABLED.get_or_init(|| {\n",
        "        crate::gguf::qwen35_session::qwen35_decode_graph_from_env(|k| std::env::var(k).ok())\n",
        "    })\n",
        "}",
    );
    assert!(
        graph.contains(graph_env_golden),
        "graph_enabled() must delegate std::env::var to qwen35_decode_graph_from_env"
    );
    let finalize_golden = concat!(
        "        let result = crate::gguf::qwen35_session::qwen35_finalize_graphed_step(\n",
        "            self.graph_step_to_logits(&mut graph, &row, &pos, state, position)\n",
        "                .and_then(|()| finish(self)),\n",
        "            || {\n",
        "                self.executor\n",
        "                    .sync_stream()\n",
        "                    .map_err(|e| gpu_err(\"qwen35_cuda_graph_sync\", &e))\n",
        "            },\n",
        "        );",
    );
    assert!(
        graph.contains(finalize_golden),
        "run_graphed_step must finalize through qwen35_finalize_graphed_step with sync_stream()"
    );

    // (g) forward_qwen35_cuda.rs decode_graph_active routing in forward_single + forward_single_greedy
    let cuda = read_code("src/gguf/cuda/forward_qwen35_cuda.rs");
    assert!(cuda.contains(concat!(
        "        if self.decode_graph_active() {\n",
        "            return self.forward_single_graphed(token, state, position);\n",
        "        }",
    )));
    assert!(cuda.contains(concat!(
        "        if self.decode_graph_active() {\n",
        "            return self.forward_single_graphed_greedy(token, state, position);\n",
        "        }",
    )));
}
