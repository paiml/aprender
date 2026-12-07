//! #7285 / #7470: CUDA executor, parity gate, batched KV, and GPU probe must size
//! per-head width from `GGUFConfig::head_dim()`, never `hidden_dim / num_heads`.
//!
//! Qwen3-0.6B has `hidden_dim=1024`, `num_heads=16`, `num_kv_heads=8`, and
//! `attention.key_length=128` (`q_dim=2048 != hidden_dim`, `kv_dim=1024`). Dividing
//! `hidden_dim / num_heads` yields 64, which halves GPU head width from layer 0
//! Q/K projections onward and fails the load-time parity gate (cosine ~0.453).

use crate::gguf::{ArchConstraints, GGUFConfig};

fn qwen3_0_6b_config() -> GGUFConfig {
    GGUFConfig {
        architecture: "qwen3".to_string(),
        constraints: ArchConstraints::from_architecture("qwen3"),
        hidden_dim: 1024,
        intermediate_dim: 3072,
        num_layers: 28,
        num_heads: 16,
        num_kv_heads: 8,
        vocab_size: 151_936,
        context_length: 40_960,
        rope_theta: 1_000_000.0,
        eps: 1e-6,
        rope_type: 2,
        explicit_head_dim: Some(128),
        query_pre_attn_scalar: None,
        bos_token_id: None,
        eos_token_id: Some(151_645),
    }
}

#[test]
fn qwen3_0_6b_head_dim_uses_explicit_key_length_not_hidden_over_heads() {
    let cfg = qwen3_0_6b_config();
    assert_eq!(cfg.hidden_dim / cfg.num_heads, 64);
    assert_eq!(cfg.head_dim(), 128);
    assert_eq!(cfg.q_dim(), 2048);
    assert_eq!(cfg.kv_dim(), 1024);
}

/// Non-comment production lines (before the first `#[cfg(test)]` or `#[cfg(all(test, ...))]`
/// test module) that hand-derive head_dim as `hidden_dim / num_heads`.
fn hand_derived_head_dim_lines(src: &str) -> Vec<String> {
    let prod = src
        .split("#[cfg(test)]\nmod ")
        .next()
        .unwrap_or(src)
        .split("#[cfg(all(test,")
        .next()
        .unwrap_or(src);
    prod.lines()
        .filter(|l| !l.trim_start().starts_with("//"))
        .map(|l| l.split_whitespace().collect::<String>())
        .filter(|l| l.contains("hidden_dim/") && l.contains("num_heads"))
        .collect()
}

#[test]
fn no_cuda_or_gpu_probe_site_divides_hidden_dim_by_num_heads() {
    let sites = [
        ("gguf/cuda/mod.rs", include_str!("cuda/mod.rs")),
        (
            "gguf/cuda/mod_parity_gate.rs",
            include_str!("cuda/mod_parity_gate.rs"),
        ),
        (
            "gguf/cuda/generate_batched_streaming.rs",
            include_str!("cuda/generate_batched_streaming.rs"),
        ),
        (
            "infer/inference_result.rs",
            include_str!("../infer/inference_result.rs"),
        ),
        (
            "infer/gguf_gpu_generate.rs",
            include_str!("../infer/gguf_gpu_generate.rs"),
        ),
    ];
    let mut bad = Vec::new();
    for (name, src) in sites {
        for line in hand_derived_head_dim_lines(src) {
            bad.push(format!("{name}: {line}"));
        }
    }
    assert!(
        bad.is_empty(),
        "use GGUFConfig::head_dim()/kv_dim() (#7285), not hidden_dim / num_heads:\n{}",
        bad.join("\n")
    );
}

#[test]
fn hand_derived_guard_catches_regression_and_ignores_comments() {
    assert_eq!(
        hand_derived_head_dim_lines(
            "let head_dim = model.config.hidden_dim / model.config.num_heads;"
        )
        .len(),
        1
    );
    assert!(hand_derived_head_dim_lines(
        "// hidden_dim / num_heads\nlet head_dim = config.head_dim();"
    )
    .is_empty());
}
