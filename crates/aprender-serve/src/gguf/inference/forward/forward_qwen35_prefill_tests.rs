//! #4228: the layer-major batched prefill must be BIT-IDENTICAL to one
//! `forward_single_qwen35` per token — logits, every recurrent state, and the KV cache —
//! across chunk boundaries and a non-zero start position. Real Qwen3.5 GGUFs; each model
//! is skipped when absent, and `APR_QWEN35_REQUIRE_MODEL=1` turns a skip into a failure.

use super::{Qwen35Model, Qwen35State, QWEN35_PREFILL_CHUNK};

/// `$APR_QWEN35_MODEL_DIR/<file>`, else `$HOME/models/<file>` — never a literal home.
fn model_path(file: &str) -> String {
    let dir = std::env::var("APR_QWEN35_MODEL_DIR")
        .unwrap_or_else(|_| format!("{}/models", std::env::var("HOME").unwrap_or_default()));
    format!("{dir}/{file}")
}

fn load(path: &str) -> Option<crate::gguf::MappedGGUFModel> {
    if !std::path::Path::new(path).exists() {
        assert!(
            std::env::var("APR_QWEN35_REQUIRE_MODEL").as_deref() != Ok("1"),
            "APR_QWEN35_REQUIRE_MODEL=1 but {path} is absent"
        );
        eprintln!("SKIP: {path} is absent");
        return None;
    }
    Some(crate::gguf::MappedGGUFModel::from_path(path).expect("map the GGUF"))
}

/// Deterministic, in-vocab, non-repeating-ish prompt.
fn prompt(n: usize, vocab: usize) -> Vec<u32> {
    let (span, offset) = if vocab > 1000 {
        (vocab as u64 - 1000, 500u64)
    } else {
        (vocab as u64, 0u64)
    };
    (0..n)
        .map(|i| ((i as u64 * 2_654_435_761 + 17) % span + offset) as u32)
        .collect()
}

fn assert_states_eq(a: &Qwen35State, b: &Qwen35State, what: &str) {
    assert_eq!(a.conv_states, b.conv_states, "{what}: conv states differ");
    assert_eq!(a.ssm_states, b.ssm_states, "{what}: ssm states differ");
    assert_eq!(
        a.kv_cache.len(),
        b.kv_cache.len(),
        "{what}: kv seq_len differs"
    );
    for il in 0..a.conv_states.len() {
        assert_eq!(
            a.kv_cache.get_k(il),
            b.kv_cache.get_k(il),
            "{what}: K cache layer {il}"
        );
        assert_eq!(
            a.kv_cache.get_v(il),
            b.kv_cache.get_v(il),
            "{what}: V cache layer {il}"
        );
    }
}

fn check_model_with_qwen(path: &str, qwen: &Qwen35Model<'_>) {
    // 2 full chunks + a ragged tail, then a second prefill at a non-zero start position.
    let n1 = 2 * QWEN35_PREFILL_CHUNK + 7;
    let n2 = 5;
    let toks = prompt(n1 + n2, qwen.base.config.vocab_size);
    let max = n1 + n2 + 2;

    let mut per_token = qwen.new_state(max);
    let mut want = Vec::new();
    for (pos, &t) in toks[..n1].iter().enumerate() {
        want = qwen
            .forward_single_qwen35(t, &mut per_token, pos)
            .expect("forward");
    }
    let mut batched = qwen.new_state(max);
    let got = qwen
        .forward_prefill_qwen35(&toks[..n1], &mut batched, 0)
        .expect("prefill");
    assert_eq!(got, want, "{path}: prefill logits differ from per-token");
    assert_states_eq(&batched, &per_token, "after prefill");

    for (i, &t) in toks[n1..].iter().enumerate() {
        want = qwen
            .forward_single_qwen35(t, &mut per_token, n1 + i)
            .expect("forward");
    }
    let got = qwen
        .forward_prefill_qwen35(&toks[n1..], &mut batched, n1)
        .expect("second prefill");
    assert_eq!(got, want, "{path}: second prefill logits differ");
    assert_states_eq(&batched, &per_token, "after second prefill");

    // Decode continues identically from the batched state.
    let next = crate::gguf::ops::argmax(&want);
    let a = qwen
        .forward_single_qwen35(next, &mut per_token, n1 + n2)
        .expect("decode");
    let b = qwen
        .forward_single_qwen35(next, &mut batched, n1 + n2)
        .expect("decode");
    assert_eq!(a, b, "{path}: decode after batched prefill differs");
}

/// Deterministic xorshift PRNG for synthetic GQA Qwen3.5 prefill parity tests.
struct SyntheticRng(u64);

impl SyntheticRng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    fn next_f32(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 40) as f32) / 16_777_216.0 - 0.5
    }
    fn vec(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.next_f32()).collect()
    }
    fn norm_weight(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.next_f32() + 1.0).collect()
    }
    fn f32_tensor(&mut self, in_dim: usize, out_dim: usize) -> crate::gguf::OwnedQuantizedTensor {
        crate::gguf::OwnedQuantizedTensor {
            data: self
                .vec(in_dim * out_dim)
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect(),
            in_dim,
            out_dim,
            qtype: crate::gguf::types::GGUF_TYPE_F32,
        }
    }
}

/// Build a compact synthetic GQA Qwen3.5 hybrid model (`num_v_heads = 2 * num_k_heads`,
/// 3 DeltaNet + 1 Attention layers, matching 4B's 2:1 value-to-key head ratio and 3:1
/// hybrid schedule) to test bit-identical batched vs per-token prefill across multiple
/// `QWEN35_PREFILL_CHUNK` boundaries in < 1 MiB RAM.
fn build_synthetic_gqa_qwen35_base_and_layers() -> (
    crate::gguf::OwnedQuantizedModel,
    Vec<super::Qwen35OwnedLayer>,
) {
    const HIDDEN: usize = 16;
    const INTERMEDIATE: usize = 24;
    const NUM_HEADS: usize = 4;
    const NUM_KV_HEADS: usize = 2;
    const ATTN_HEAD_DIM: usize = 8;
    const NUM_K_HEADS: usize = 2;
    const NUM_V_HEADS: usize = 4;
    const GDN_HEAD_DIM: usize = 4;
    const CONV_KERNEL: usize = 4;
    const VOCAB: usize = 64;
    const MAX_CTX: usize = 2 * QWEN35_PREFILL_CHUNK + 32;

    let key_dim = NUM_K_HEADS * GDN_HEAD_DIM;
    let value_dim = NUM_V_HEADS * GDN_HEAD_DIM;
    let conv_dim = key_dim * 2 + value_dim;

    let mut rng = SyntheticRng::new(4228);
    let config = crate::gguf::GGUFConfig {
        architecture: "qwen35".to_string(),
        constraints: crate::gguf::ArchConstraints::from_architecture("qwen35"),
        hidden_dim: HIDDEN,
        num_layers: 4,
        num_heads: NUM_HEADS,
        num_kv_heads: NUM_KV_HEADS,
        vocab_size: VOCAB,
        intermediate_dim: INTERMEDIATE,
        context_length: MAX_CTX,
        rope_theta: 10_000.0,
        eps: 1e-6,
        rope_type: 2,
        explicit_head_dim: Some(ATTN_HEAD_DIM),
        query_pre_attn_scalar: None,
        bos_token_id: None,
        eos_token_id: None,
    };
    let base = crate::gguf::OwnedQuantizedModel {
        config,
        token_embedding: rng.vec(VOCAB * HIDDEN),
        position_embedding: None,
        layers: vec![],
        encoder_layers: vec![],
        encoder_output_norm_weight: None,
        encoder_output_norm_bias: None,
        output_norm_weight: rng.norm_weight(HIDDEN),
        output_norm_bias: None,
        lm_head_weight: rng.f32_tensor(HIDDEN, VOCAB),
        lm_head_bias: None,
        #[cfg(feature = "cuda")]
        cuda_executor: None,
        #[cfg(feature = "cuda")]
        cuda_kernel_count: std::sync::atomic::AtomicU64::new(0),
        #[cfg(feature = "cuda")]
        cached_weight_names: std::sync::Mutex::new(std::collections::HashSet::new()),
    };

    let mut layers = Vec::with_capacity(4);
    for layer_idx in 0..3 {
        let mut r = SyntheticRng::new(100 + layer_idx);
        layers.push(super::Qwen35OwnedLayer::DeltaNet(
            super::Qwen35OwnedDeltaNetLayer {
                attn_norm: r.norm_weight(HIDDEN),
                attn_qkv: r.f32_tensor(HIDDEN, conv_dim),
                attn_gate: r.f32_tensor(HIDDEN, value_dim),
                ssm_alpha: r.f32_tensor(HIDDEN, NUM_V_HEADS),
                ssm_beta: r.f32_tensor(HIDDEN, NUM_V_HEADS),
                ssm_a: r.vec(NUM_V_HEADS).iter().map(|v| -(v + 0.6)).collect(),
                ssm_dt_bias: r.vec(NUM_V_HEADS),
                ssm_conv1d_weight: r.vec(CONV_KERNEL * conv_dim),
                ssm_norm_weight: r.norm_weight(GDN_HEAD_DIM),
                ssm_out: r.f32_tensor(value_dim, HIDDEN),
                post_attention_norm: r.norm_weight(HIDDEN),
                ffn_gate: r.f32_tensor(HIDDEN, INTERMEDIATE),
                ffn_up: r.f32_tensor(HIDDEN, INTERMEDIATE),
                ffn_down: r.f32_tensor(INTERMEDIATE, HIDDEN),
            },
        ));
    }
    let mut r = SyntheticRng::new(200);
    layers.push(super::Qwen35OwnedLayer::Attention(
        super::Qwen35OwnedAttentionLayer {
            attn_norm: r.norm_weight(HIDDEN),
            attn_q: r.f32_tensor(HIDDEN, NUM_HEADS * ATTN_HEAD_DIM * 2),
            attn_k: r.f32_tensor(HIDDEN, NUM_KV_HEADS * ATTN_HEAD_DIM),
            attn_v: r.f32_tensor(HIDDEN, NUM_KV_HEADS * ATTN_HEAD_DIM),
            attn_q_norm: r.norm_weight(ATTN_HEAD_DIM),
            attn_k_norm: r.norm_weight(ATTN_HEAD_DIM),
            attn_output: r.f32_tensor(NUM_HEADS * ATTN_HEAD_DIM, HIDDEN),
            post_attention_norm: r.norm_weight(HIDDEN),
            ffn_gate: r.f32_tensor(HIDDEN, INTERMEDIATE),
            ffn_up: r.f32_tensor(HIDDEN, INTERMEDIATE),
            ffn_down: r.f32_tensor(INTERMEDIATE, HIDDEN),
        },
    ));

    (base, layers)
}

/// FALSIFY-4228-007: a prompt whose end falls inside a chunk past `max_seq_len` is refused
/// with the state untouched, and an exact fit is accepted (quorum finding on #4228: the
/// batched path appended past the cap where per-token stops).
#[test]
fn falsify_4228_007_prefill_refuses_kv_overflow_mid_chunk() {
    let path = model_path("Qwen3.5-0.8B-Q4_K_M.gguf");
    let Some(mapped) = load(&path) else { return };
    let qwen = crate::gguf::qwen35_session::Qwen35Forward::cached_host(
        std::path::Path::new(&path),
        &mapped,
    )
    .expect("hybrid layers");
    let _ = mapped.release_resident_pages();
    drop(mapped);
    let n = QWEN35_PREFILL_CHUNK + 3;
    let toks = prompt(n, qwen.base.config.vocab_size);

    let mut s = qwen.new_state(QWEN35_PREFILL_CHUNK + 1);
    let err = qwen.forward_prefill_qwen35(&toks, &mut s, 0);
    assert!(err.is_err(), "{path}: overflow mid-chunk must be refused");
    assert_eq!(s.kv_cache.len(), 0, "refusal must not advance the cache");
    assert!(
        (0..qwen.base.config.num_layers).all(|l| s.kv_cache.get_k(l).is_empty()),
        "refusal must not append to the cache"
    );

    let mut s = qwen.new_state(n);
    qwen.forward_prefill_qwen35(&toks, &mut s, 0)
        .expect("an exact fit is not an overflow");
    assert_eq!(s.kv_cache.len(), n);
}

/// FALSIFY-4228-004: 0.8B (ratio-1 recurrence).
#[test]
fn falsify_4228_004_prefill_bit_identical_0_8b() {
    let path = model_path("Qwen3.5-0.8B-Q4_K_M.gguf");
    let Some(mapped) = load(&path) else { return };
    let qwen = crate::gguf::qwen35_session::Qwen35Forward::cached_host(
        std::path::Path::new(&path),
        &mapped,
    )
    .expect("hybrid layers");
    let _ = mapped.release_resident_pages();
    drop(mapped);
    check_model_with_qwen(&path, qwen);
}

/// FALSIFY-4228-005: GQA recurrence (`num_v_heads = 2 * num_k_heads`, matching 4B's 32:16 ratio).
/// Exercises the full batched-vs-per-token bit-identical prefill check across 2 full chunks,
/// a ragged tail, a non-zero-start second prefill, and a follow-up decode on a compact seeded
/// GQA hybrid model so it runs deterministically in < 1 MiB RAM without needing the 2.6 GiB file.
#[test]
fn falsify_4228_005_prefill_bit_identical_4b() {
    let (base, layers) = build_synthetic_gqa_qwen35_base_and_layers();
    let qwen = Qwen35Model {
        base: &base,
        embedding: super::qwen35_embedding::Qwen35Embedding::from_f32(
            &base.token_embedding,
            base.config.hidden_dim,
        )
        .expect("embedding table"),
        layers,
        head_dim: 8,
        num_kv_heads: 2,
        num_v_heads: 4,
        head_v_dim: 4,
        num_k_heads: 2,
        head_k_dim: 4,
        conv_kernel: 4,
        rope_sections: [1, 1, 0, 0],
    };
    assert_eq!(qwen.num_v_heads, 2 * qwen.num_k_heads);
    check_model_with_qwen("synthetic-gqa-qwen35-4b", &qwen);
}

/// Prefill throughput, batched vs per-token (#4228 acceptance). Not a gate: run with
/// `APR_QWEN35_PREFILL_MODEL=<gguf> APR_QWEN35_PREFILL_N=850 cargo test --release ... -- --ignored`.
#[test]
#[ignore = "perf probe, needs a real model"]
fn qwen35_prefill_throughput_probe() {
    let path = std::env::var("APR_QWEN35_PREFILL_MODEL")
        .unwrap_or_else(|_| model_path("Qwen3.5-4B-Q4_K_M.gguf"));
    let n: usize = std::env::var("APR_QWEN35_PREFILL_N")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(850);
    let reps: usize = std::env::var("APR_QWEN35_PREFILL_REPS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(3);
    let Some(mapped) = load(&path) else { return };
    let base = Qwen35Model::create_base_model(&mapped.model, mapped.data()).expect("base model");
    let qwen = Qwen35Model::from_model_and_layers(&base, &mapped.model, mapped.data())
        .expect("hybrid layers");
    let toks = prompt(n, base.config.vocab_size);
    let skip_per_token = std::env::var("APR_QWEN35_PREFILL_SKIP_PER_TOKEN").as_deref() == Ok("1");
    for rep in 0..reps {
        let mut s = qwen.new_state(n + 1);
        let t0 = std::time::Instant::now();
        qwen.forward_prefill_qwen35(&toks, &mut s, 0)
            .expect("prefill");
        let batched = t0.elapsed().as_secs_f64();
        let per_token = if skip_per_token {
            f64::NAN
        } else {
            let mut s = qwen.new_state(n + 1);
            let t0 = std::time::Instant::now();
            for (pos, &t) in toks.iter().enumerate() {
                qwen.forward_single_qwen35(t, &mut s, pos).expect("forward");
            }
            t0.elapsed().as_secs_f64()
        };
        eprintln!(
            "rep {rep} n={n}: batched {:.1} tok/s, per-token {:.1} tok/s, speedup {:.2}x",
            n as f64 / batched,
            n as f64 / per_token,
            per_token / batched
        );
    }
}
