//! Prefill and embedding skip the LM head where its logits are never read. The reference
//! is the loop they replaced: the full single-token forward at every position. Logits,
//! hidden states and the KV cache must come out with the same bits.

use crate::gguf::test_helpers::create_test_model_with_config;
use crate::gguf::{
    ArchConstraints, GGUFConfig, InferenceScratchBuffer, OwnedQuantizedKVCache,
    OwnedQuantizedModel, OwnedQuantizedTensor,
};

const TOKENS: [u32; 7] = [3, 1, 4, 1, 59, 26, 0];

/// Two layers of pseudo-random Q4_K weights: an RMSNorm/RoPE/SwiGLU model (`llama`) or a
/// LayerNorm/learned-position/GELU one (`gpt2`).
fn model(architecture: &str) -> OwnedQuantizedModel {
    let mut model = create_test_model_with_config(&GGUFConfig {
        architecture: architecture.to_string(),
        constraints: ArchConstraints::from_architecture(architecture),
        hidden_dim: 256,
        num_layers: 2,
        num_heads: 4,
        num_kv_heads: 2,
        vocab_size: 67,
        intermediate_dim: 512,
        context_length: 32,
        rope_theta: 10000.0,
        eps: 1e-5,
        rope_type: 0,
        explicit_head_dim: None,
        query_pre_attn_scalar: None,
        bos_token_id: None,
        eos_token_id: None,
    });
    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    for v in &mut model.token_embedding {
        *v = (next() % 2001) as f32 / 1000.0 - 1.0;
    }
    let mut fill = |t: &mut OwnedQuantizedTensor| {
        for block in t.data.chunks_exact_mut(144) {
            for b in block.iter_mut() {
                *b = next() as u8;
            }
            // Scale and minimum: small positive halves.
            block[1] = 0x10 | (block[1] & 3);
            block[3] = 0x10 | (block[3] & 3);
        }
    };
    let mut second = model.layers[0].clone();
    for layer in [&mut model.layers[0], &mut second] {
        if let crate::gguf::OwnedQKVWeights::Fused(w) = &mut layer.qkv_weight {
            fill(w);
        }
        fill(&mut layer.attn_output_weight);
        fill(&mut layer.ffn_up_weight);
        fill(&mut layer.ffn_down_weight);
        layer.ffn_gate_weight.iter_mut().for_each(&mut fill);
        // The helper has no FFN norm; without one the activations overflow.
        layer.ffn_norm_weight = Some(vec![1.0; 256]);
        layer.ffn_norm_bias = layer.attn_norm_bias.clone();
    }
    model.layers.push(second);
    fill(&mut model.lm_head_weight);
    model
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn cache_bits(cache: &OwnedQuantizedKVCache) -> (usize, Vec<Vec<u32>>) {
    let layers = (0..2).flat_map(|l| [bits(cache.get_k(l)), bits(cache.get_v(l))]);
    (cache.len(), layers.collect())
}

/// The replaced loop.
fn every_position(
    model: &OwnedQuantizedModel,
    tokens: &[u32],
    cache: &mut OwnedQuantizedKVCache,
    start: usize,
) -> Vec<f32> {
    let mut logits = Vec::new();
    for (pos, &token) in tokens.iter().enumerate().skip(start) {
        logits = model
            .forward_single_with_cache(token, cache, pos)
            .expect("forward");
    }
    logits
}

#[test]
fn prefill_returns_the_last_logits_and_cache_of_the_full_forwards() {
    for arch in ["llama", "gpt2"] {
        let model = model(arch);
        let new_cache = || OwnedQuantizedKVCache::from_config(&model.config, 32);
        for len in 0..=TOKENS.len() {
            let (mut want_cache, mut got_cache) = (new_cache(), new_cache());
            let want = every_position(&model, &TOKENS[..len], &mut want_cache, 0);
            let got = model
                .forward_tokens_with_cache(&TOKENS[..len], &mut got_cache, 0)
                .expect("prefill");
            assert_eq!(got.len(), if len == 0 { 0 } else { 67 });
            assert_eq!(bits(&got), bits(&want), "{arch} {len} tokens");
            assert_eq!(cache_bits(&got_cache), cache_bits(&want_cache), "{arch}");
            if len == 0 {
                continue;
            }
            let distinct = want.iter().any(|x| *x != want[0]);
            assert!(distinct, "{arch}: all logits are {}", want[0]);
            // A turn that extends what the cache holds.
            let mut all = TOKENS[..len].to_vec();
            all.extend_from_slice(&TOKENS);
            let want = every_position(&model, &all, &mut want_cache, len);
            let got = model
                .forward_tokens_with_cache(&all, &mut got_cache, len)
                .expect("extend");
            assert_eq!(bits(&got), bits(&want), "{arch} {len} + 7 tokens");
            assert_eq!(cache_bits(&got_cache), cache_bits(&want_cache), "{arch}");
        }
    }
}

#[test]
fn hidden_states_equal_the_ones_of_the_full_scratch_forward() {
    for arch in ["llama", "gpt2"] {
        let model = model(arch);
        let mut scratch = InferenceScratchBuffer::from_config(&model.config);
        let mut cache = OwnedQuantizedKVCache::from_config(&model.config, TOKENS.len());
        let mut want = Vec::new();
        for (pos, &token) in TOKENS.iter().enumerate() {
            model
                .forward_single_with_scratch(token, &mut cache, pos, &mut scratch)
                .expect("forward");
            want.extend_from_slice(&scratch.normed[..256]);
        }
        let got = model.forward_hidden_states(&TOKENS).expect("hidden");
        assert_eq!(bits(&got), bits(&want), "{arch}");
    }
}

/// A model whose LM head cannot run is refused with the same error as before, by the
/// embedding path too, which no longer needs that head.
#[test]
fn a_broken_lm_head_is_still_refused() {
    let mut model = model("llama");
    model.lm_head_weight.data.truncate(144);
    let mut cache = OwnedQuantizedKVCache::from_config(&model.config, 32);
    let want = model
        .forward_single_with_cache(TOKENS[0], &mut cache, 0)
        .expect_err("lm head")
        .to_string();
    cache.reset();
    let got = model
        .forward_tokens_with_cache(&TOKENS, &mut cache, 0)
        .expect_err("prefill")
        .to_string();
    assert_eq!(got, want);

    let mut scratch = InferenceScratchBuffer::from_config(&model.config);
    cache.reset();
    let want = model
        .forward_single_with_scratch(TOKENS[0], &mut cache, 0, &mut scratch)
        .expect_err("lm head")
        .to_string();
    let got = model.forward_hidden_states(&TOKENS).expect_err("hidden");
    assert_eq!(got.to_string(), want);
}

/// A `qwen3moe` GGUF with two layers of four experts, two of them used per token.
fn moe_file() -> Vec<u8> {
    let mut state = 0x2545_F491_4F6C_DD1D_u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let (hidden, vocab, experts) = (256u64, 67u64, 4u64);
    let mut file = crate::gguf::test_factory::GGUFBuilder::new()
        .architecture("qwen3moe")
        .hidden_dim("qwen3moe", 256)
        .num_layers("qwen3moe", 2)
        .num_heads("qwen3moe", 4)
        .num_kv_heads("qwen3moe", 2)
        .context_length("qwen3moe", 32)
        .rope_freq_base("qwen3moe", 10000.0)
        .rms_epsilon("qwen3moe", 1e-6)
        .ffn_hidden_dim("qwen3moe", 256)
        .add_u32("qwen3moe.attention.key_length", 64)
        .add_u32("qwen3moe.attention.value_length", 64)
        .add_u32("qwen3moe.expert_count", 4)
        .add_u32("qwen3moe.expert_used_count", 2)
        .add_u32("qwen3moe.expert_feed_forward_length", 256);
    let mut quantized = vec![("output.weight".to_string(), vec![hidden, vocab])];
    let mut plain = vec![
        ("token_embd.weight".to_string(), vec![hidden, vocab]),
        ("output_norm.weight".to_string(), vec![hidden]),
    ];
    for layer in 0..2 {
        let name = |part: &str| format!("blk.{layer}.{part}.weight");
        plain.push((name("attn_norm"), vec![hidden]));
        plain.push((name("ffn_norm"), vec![hidden]));
        plain.push((name("attn_q_norm"), vec![64]));
        plain.push((name("attn_k_norm"), vec![64]));
        plain.push((name("ffn_gate_inp"), vec![hidden, experts]));
        quantized.push((name("attn_q"), vec![hidden, 256]));
        quantized.push((name("attn_k"), vec![hidden, 128]));
        quantized.push((name("attn_v"), vec![hidden, 128]));
        quantized.push((name("attn_output"), vec![256, hidden]));
        for part in ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"] {
            quantized.push((name(part), vec![hidden, hidden, experts]));
        }
    }
    for (name, dims) in plain {
        let n: u64 = dims.iter().product();
        let norm = name.contains("norm");
        let data: Vec<f32> = (0..n)
            .map(|_| {
                if norm {
                    1.0
                } else {
                    (next() % 2001) as f32 / 1000.0 - 1.0
                }
            })
            .collect();
        file = file.add_f32_tensor(&name, &dims, &data);
    }
    for (name, dims) in quantized {
        let n: u64 = dims.iter().product();
        let mut data: Vec<u8> = (0..n / 256 * 144).map(|_| next() as u8).collect();
        for block in data.chunks_exact_mut(144) {
            // Scale and minimum: small positive halves.
            block[1] = 0x10 | (block[1] & 3);
            block[3] = 0x10 | (block[3] & 3);
        }
        file = file.add_q4_k_tensor(&name, &dims, &data);
    }
    file.build()
}

/// The Qwen3-MoE session skips the head of every prompt token but the last. The reference is the
/// full forward at every position.
#[test]
fn moe_prefill_returns_the_last_logits_of_the_full_forwards() {
    use crate::gguf::moe_session::Qwen3MoeForward;
    use crate::gguf::qwen3_moe_load::load_qwen3_moe_layer;
    use crate::session::ArchForward;

    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("moe.gguf");
    std::fs::write(&path, moe_file()).expect("write");
    let mapped = crate::gguf::MappedGGUFModel::from_path(&path).expect("map");
    let model = OwnedQuantizedModel::from_mapped(&mapped).expect("model");
    let experts: Vec<_> = (0..2)
        .map(|l| load_qwen3_moe_layer(&mapped.model, mapped.data(), l).expect("experts"))
        .collect();
    let mut session = Qwen3MoeForward::cpu(&mapped, &model).expect("session");
    session.reserve(32).expect("reserve");

    let mut cache = OwnedQuantizedKVCache::from_config(&model.config, 32);
    let every_position: Vec<Vec<f32>> = TOKENS
        .iter()
        .enumerate()
        .map(|(pos, &token)| {
            model
                .forward_single_qwen3_moe_with_cache(
                    token,
                    &mut cache,
                    pos,
                    &experts,
                    4,
                    2,
                    256,
                    mapped.data(),
                )
                .expect("forward")
        })
        .collect();
    assert_ne!(bits(&every_position[5]), bits(&every_position[6]));
    // A prompt, a turn of several tokens on top of it, and a decode step.
    for (start, end) in [(0, 3), (3, 6), (6, 7), (0, 7), (0, 1)] {
        let got = session.forward(&TOKENS[..end], start).expect("session");
        assert_eq!(bits(&got), bits(&every_position[end - 1]), "{start}..{end}");
    }
}
