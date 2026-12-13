//! Parity test: Qwen4 merged LoRA adapter logits & prompt log-probabilities equal unmerged logits.
//!
//! Covers `#8638` G10:
//! 1. Applies non-zero attention + FFN/shared-expert LoRA adapters (`scale = alpha / rank != 1.0`)
//!    configured via `Qwen4TargetPreset::AttentionPlusSharedExpert`, runs the real `lora-adapter`
//!    CLI merge path into standalone SafeTensors, verifies zero residual `lora_*` tensors and
//!    bit-identical frozen router/routed-expert/PLE tensors, reloads via
//!    `Transformer::from_safetensors`, and asserts both logit parity and per-token prompt
//!    log-probability parity across multi-token evaluation prompts.
//! 2. Verifies exact `W_base + scale * (B @ A)` merge math on Qwen4 hybrid tensor names
//!    (`linear_attn.*` and `mlp.shared_expert.{gate,up,down}_proj`) while keeping router and
//!    routed-expert tensors bit-identical.

use entrenar::cli::run_command;
use entrenar::config::{Cli, Command, MergeArgs, MergeMethod};
use entrenar::lora::{resolve_qwen4_targets, save_adapter_peft, LoRALayer, Qwen4TargetPreset};
use entrenar::transformer::{Transformer, TransformerConfig};
use entrenar::Tensor;
use safetensors::tensor::{Dtype, TensorView};
use safetensors::SafeTensors;
use std::collections::BTreeMap;
use std::path::Path;

fn tensor_shape(name: &str, cfg: &TransformerConfig) -> Vec<usize> {
    let h = cfg.hidden_size;
    let q = cfg.q_dim();
    let kv = cfg.num_kv_heads * cfg.head_dim();
    let inter = cfg.intermediate_size;
    let v = cfg.vocab_size;
    if name.ends_with("embed_tokens.weight") || name == "lm_head.weight" {
        vec![v, h]
    } else if name.ends_with("q_proj.weight") {
        vec![q, h]
    } else if name.ends_with("k_proj.weight") || name.ends_with("v_proj.weight") {
        vec![kv, h]
    } else if name.ends_with("o_proj.weight") {
        vec![h, q]
    } else if name.ends_with("gate_proj.weight") || name.ends_with("up_proj.weight") {
        vec![inter, h]
    } else if name.ends_with("down_proj.weight") {
        vec![h, inter]
    } else {
        vec![h]
    }
}

fn save_safetensors_with_extras(
    model: &Transformer,
    cfg: &TransformerConfig,
    extras: &[(String, Vec<usize>, Vec<f32>)],
    path: &Path,
) {
    let mut owned: Vec<(String, Vec<usize>, Vec<f32>)> = model
        .named_parameters()
        .iter()
        .map(|(name, t)| {
            let slice = t.data().as_slice().expect("contiguous param").to_vec();
            (name.clone(), tensor_shape(name, cfg), slice)
        })
        .collect();
    owned.extend_from_slice(extras);
    write_f32_safetensors(&owned, path);
}

fn write_f32_safetensors(tensors: &[(String, Vec<usize>, Vec<f32>)], path: &Path) {
    let mut views: BTreeMap<String, TensorView<'_>> = BTreeMap::new();
    for (name, shape, data) in tensors {
        let view = TensorView::new(Dtype::F32, shape.clone(), bytemuck::cast_slice(data))
            .expect("valid f32 tensor view");
        views.insert(name.clone(), view);
    }
    let bytes = safetensors::serialize(&views, None).expect("serialize safetensors");
    std::fs::write(path, bytes).expect("write safetensors");
}

fn fill_deterministic_lora(layer: &mut LoRALayer, seed: usize) {
    for (k, val) in layer.lora_a_mut().data_mut().iter_mut().enumerate() {
        *val = ((seed * 17 + k) as f32 * 0.23).sin() * 0.16;
    }
    for (k, val) in layer.lora_b_mut().data_mut().iter_mut().enumerate() {
        *val = ((seed * 31 + k) as f32 * 0.19).cos() * 0.14;
    }
}

fn max_abs_diff(lhs: &Tensor, rhs: &Tensor) -> f32 {
    assert_eq!(lhs.len(), rhs.len(), "logit tensor lengths must match");
    lhs.data().iter().zip(rhs.data().iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max)
}

/// Exact teacher-forced prompt token log-probabilities: `log P(prompt[t] | prompt[..t])`
/// for `t in 1..prompt.len()`, computed from next-token logits at position `t - 1`.
fn prompt_logprobs(logits: &Tensor, prompt: &[u32], vocab_size: usize) -> Vec<f32> {
    assert_eq!(logits.len(), prompt.len() * vocab_size);
    let data = logits.data();
    let slice = data.as_slice().expect("contiguous logits");
    (1..prompt.len())
        .map(|t| {
            let row = &slice[(t - 1) * vocab_size..t * vocab_size];
            let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let lse = max_v + row.iter().map(|&x| (x - max_v).exp()).sum::<f32>().ln();
            row[prompt[t] as usize] - lse
        })
        .collect()
}

fn run_lora_merge(base_path: &Path, adapter_dir: &Path, merged_path: &Path) {
    run_command(Cli {
        command: Command::Merge(MergeArgs {
            models: vec![],
            output: merged_path.to_path_buf(),
            method: MergeMethod::LoraAdapter,
            weight: None,
            density: None,
            weights: None,
            base: Some(base_path.to_path_buf()),
            adapter: Some(adapter_dir.to_path_buf()),
        }),
        verbose: false,
        quiet: true,
    })
    .expect("lora-adapter CLI merge");
}

#[test]
fn qwen4_merged_lora_logits_and_prompt_logprobs_match_unmerged() {
    let preset = Qwen4TargetPreset::from_name(Qwen4TargetPreset::NAME).expect("preset");
    assert!(!resolve_qwen4_targets(&[Qwen4TargetPreset::NAME]).expect("resolve preset").is_empty());
    for frozen in ["router", "experts.0.gate_proj", "ple", "mtp"] {
        assert!(resolve_qwen4_targets(&[frozen]).is_err(), "{frozen} must be refused");
    }

    let mut cfg = TransformerConfig::tiny();
    cfg.hidden_size = 16;
    cfg.num_attention_heads = 4;
    cfg.num_kv_heads = 2;
    cfg.intermediate_size = 32;
    cfg.num_hidden_layers = 2;
    cfg.vocab_size = 32;
    cfg.tie_word_embeddings = false;

    let base_model = Transformer::new(&cfg);
    let (rank, alpha) = (4usize, 10.0f32); // scale = 2.5 != 1.0
    let (h, q_dim, kv_dim, inter) =
        (cfg.hidden_size, cfg.q_dim(), cfg.num_kv_heads * cfg.head_dim(), cfg.intermediate_size);

    let params: BTreeMap<String, &Tensor> = base_model.named_parameters().into_iter().collect();
    let mut adapter_specs: Vec<(String, LoRALayer)> = Vec::new();
    let mut attn_only_layers: Vec<LoRALayer> = Vec::new();
    let mut seed = 1usize;
    for layer_idx in 0..cfg.num_hidden_layers {
        let projs = [
            ("self_attn.q_proj", q_dim, h, true),
            ("self_attn.k_proj", kv_dim, h, true),
            ("self_attn.v_proj", kv_dim, h, true),
            ("self_attn.o_proj", h, q_dim, true),
            ("mlp.gate_proj", inter, h, false),
            ("mlp.up_proj", inter, h, false),
            ("mlp.down_proj", h, inter, false),
        ];
        for (suffix, d_out, d_in, is_attn) in projs {
            let module_path = format!("model.layers.{layer_idx}.{suffix}");
            let base_w =
                (*params.get(&format!("{module_path}.weight")).expect("base weight")).clone();
            let mut lora = LoRALayer::new(base_w, d_out, d_in, rank, alpha);
            fill_deterministic_lora(&mut lora, seed);
            seed += 1;
            if is_attn {
                attn_only_layers.push(lora.clone());
            }
            adapter_specs.push((module_path, lora));
        }
    }

    // Include frozen Qwen4 MoE router, routed-expert, and PLE tensors in base checkpoint.
    let frozen_extras: Vec<(String, Vec<usize>, Vec<f32>)> = (0..cfg.num_hidden_layers)
        .flat_map(|i| {
            [
                (
                    format!("model.layers.{i}.mlp.gate.weight"),
                    vec![4, h],
                    (0..4 * h).map(|k| ((i * 11 + k) as f32 * 0.13).sin()).collect(),
                ),
                (
                    format!("model.layers.{i}.mlp.experts.0.gate_proj.weight"),
                    vec![8, h],
                    (0..8 * h).map(|k| ((i * 29 + k) as f32 * 0.17).cos()).collect(),
                ),
                (
                    format!("model.layers.{i}.ple_embed.weight"),
                    vec![cfg.vocab_size, 4],
                    (0..cfg.vocab_size * 4).map(|k| ((i * 7 + k) as f32 * 0.11).sin()).collect(),
                ),
            ]
        })
        .collect();

    let tmp = tempfile::tempdir().expect("tempdir");
    let base_path = tmp.path().join("qwen4_base.safetensors");
    let adapter_dir = tmp.path().join("qwen4_adapter");
    let merged_path = tmp.path().join("qwen4_merged.safetensors");
    save_safetensors_with_extras(&base_model, &cfg, &frozen_extras, &base_path);

    let lora_cfg = preset.to_lora_config(rank, alpha);
    let adapter_refs: Vec<(&str, &LoRALayer)> =
        adapter_specs.iter().map(|(name, l)| (name.as_str(), l)).collect();
    save_adapter_peft(&adapter_refs, &lora_cfg, None, &adapter_dir).expect("save PEFT adapter");

    run_lora_merge(&base_path, &adapter_dir, &merged_path);

    let merged_bytes = std::fs::read(&merged_path).expect("read merged");
    let merged_st = SafeTensors::deserialize(&merged_bytes).expect("parse merged");
    assert!(!merged_st.names().is_empty(), "merged checkpoint must contain tensors");
    assert!(
        !merged_st.names().iter().any(|n| n.to_ascii_lowercase().contains("lora_")),
        "merged checkpoint must not contain residual LoRA tensors: {:?}",
        merged_st.names()
    );
    for (name, _, expected) in &frozen_extras {
        let got = merged_st.tensor(name).expect("frozen tensor preserved");
        assert_eq!(
            got.data(),
            bytemuck::cast_slice::<f32, u8>(expected),
            "frozen Qwen4 tensor {name} must stay bit-identical across merge"
        );
    }

    let merged_model =
        Transformer::from_safetensors(&merged_path, &cfg).expect("load merged model");
    let lora_layers: Vec<LoRALayer> = adapter_specs.into_iter().map(|(_, l)| l).collect();

    let eval_prompts: [&[u32]; 3] = [&[1, 5, 9, 3], &[2, 7, 4, 8, 6], &[10, 0, 15, 22, 3, 18]];
    let mut worst_logit_diff = 0.0f32;
    let mut worst_lp_diff = 0.0f32;
    for (idx, prompt) in eval_prompts.iter().enumerate() {
        let base_logits = base_model.forward(prompt);
        let attn_only_logits = base_model.forward_with_lora(prompt, &attn_only_layers);
        let unmerged_logits = base_model.forward_with_lora(prompt, &lora_layers);
        let merged_logits = merged_model.forward(prompt);

        let adapter_effect = max_abs_diff(&unmerged_logits, &base_logits);
        let ffn_effect = max_abs_diff(&unmerged_logits, &attn_only_logits);
        let logit_diff = max_abs_diff(&merged_logits, &unmerged_logits);
        assert!(adapter_effect > 1e-2, "prompt[{idx}] adapter_effect={adapter_effect}");
        assert!(ffn_effect > 1e-2, "prompt[{idx}] FFN LoRA must alter logits: {ffn_effect}");
        worst_logit_diff = worst_logit_diff.max(logit_diff);

        let base_lp = prompt_logprobs(&base_logits, prompt, cfg.vocab_size);
        let unmerged_lp = prompt_logprobs(&unmerged_logits, prompt, cfg.vocab_size);
        let merged_lp = prompt_logprobs(&merged_logits, prompt, cfg.vocab_size);
        assert_eq!(merged_lp.len(), prompt.len() - 1);
        for &lp in &merged_lp {
            assert!(lp.is_finite() && lp <= 0.0, "invalid prompt logprob: {lp}");
        }
        let lp_shift =
            merged_lp.iter().zip(&base_lp).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let lp_diff =
            merged_lp.iter().zip(&unmerged_lp).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(lp_shift > 1e-3, "prompt[{idx}] logprobs must shift under adapter: {lp_shift}");
        worst_lp_diff = worst_lp_diff.max(lp_diff);
        eprintln!(
            "qwen4 prompt[{idx}]: effect={adapter_effect:.3e} ffn={ffn_effect:.3e} logit_diff={logit_diff:.3e} lp_diff={lp_diff:.3e}"
        );
    }

    // Measured worst-case across prompts: logit_diff=1.118e-7, lp_diff=2.384e-7 (~f32 rounding).
    const PARITY_TOL: f32 = 1e-6;
    assert!(worst_logit_diff <= PARITY_TOL, "logit parity {worst_logit_diff:.3e} > {PARITY_TOL}");
    assert!(worst_lp_diff <= PARITY_TOL, "logprob parity {worst_lp_diff:.3e} > {PARITY_TOL}");
}

#[test]
fn qwen4_shared_expert_and_linear_attn_merge_preserves_frozen_router() {
    let (rank, alpha) = (4usize, 10.0f32); // scale = 2.5
    let preset = Qwen4TargetPreset::AttentionPlusSharedExpert;
    let specs = [
        ("model.layers.0.linear_attn.in_proj_qkv", 24usize, 16usize, 1usize),
        ("model.layers.0.linear_attn.out_proj", 16, 16, 2),
        ("model.layers.0.mlp.shared_expert.gate_proj", 20, 16, 3),
        ("model.layers.0.mlp.shared_expert.up_proj", 20, 16, 4),
        ("model.layers.0.mlp.shared_expert.down_proj", 16, 20, 5),
    ];
    let mut base_tensors: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    let mut adapters: Vec<(String, LoRALayer)> = Vec::new();
    for (path, d_out, d_in, seed) in specs {
        let w: Vec<f32> =
            (0..d_out * d_in).map(|k| ((seed * 13 + k) as f32 * 0.11).sin()).collect();
        let mut lora = LoRALayer::new(Tensor::from_vec(w.clone(), false), d_out, d_in, rank, alpha);
        fill_deterministic_lora(&mut lora, seed + 10);
        base_tensors.push((format!("{path}.weight"), vec![d_out, d_in], w));
        adapters.push((path.to_string(), lora));
    }
    let router_w: Vec<f32> = (0..64).map(|k| (k as f32 * 0.37).sin()).collect();
    let expert_w: Vec<f32> = (0..128).map(|k| (k as f32 * 0.29).cos()).collect();
    base_tensors.push((
        "model.layers.0.mlp.gate.weight".to_string(),
        vec![4, 16],
        router_w.clone(),
    ));
    base_tensors.push((
        "model.layers.0.mlp.experts.0.gate_proj.weight".to_string(),
        vec![8, 16],
        expert_w.clone(),
    ));

    let tmp = tempfile::tempdir().expect("tempdir");
    let base_path = tmp.path().join("hybrid_base.safetensors");
    let adapter_dir = tmp.path().join("hybrid_adapter");
    let merged_path = tmp.path().join("hybrid_merged.safetensors");
    write_f32_safetensors(&base_tensors, &base_path);

    let lora_cfg = preset.to_lora_config(rank, alpha);
    let refs: Vec<(&str, &LoRALayer)> = adapters.iter().map(|(n, l)| (n.as_str(), l)).collect();
    save_adapter_peft(&refs, &lora_cfg, None, &adapter_dir).expect("save PEFT");
    run_lora_merge(&base_path, &adapter_dir, &merged_path);

    let bytes = std::fs::read(&merged_path).expect("read merged");
    let st = SafeTensors::deserialize(&bytes).expect("parse merged");
    assert!(!st.names().iter().any(|n| n.to_ascii_lowercase().contains("lora_")));
    assert_eq!(
        st.tensor("model.layers.0.mlp.gate.weight").unwrap().data(),
        bytemuck::cast_slice::<f32, u8>(&router_w)
    );
    assert_eq!(
        st.tensor("model.layers.0.mlp.experts.0.gate_proj.weight").unwrap().data(),
        bytemuck::cast_slice::<f32, u8>(&expert_w)
    );
    for (path, mut lora) in adapters {
        lora.merge();
        let expected = lora.base_weight().data().to_vec();
        let got_bytes = st.tensor(&format!("{path}.weight")).expect("merged tensor").data();
        let got: &[f32] = bytemuck::cast_slice(got_bytes);
        let diff = got.iter().zip(&expected).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(diff <= 1e-6, "{path}: merged weight diff {diff:.3e} > 1e-6");
    }
}
