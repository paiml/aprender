//! Parity test: merged LoRA adapter logits equal unmerged adapter logits on eval prompts.
//!
//! Covers `#8635` D4: applies trained non-zero LoRA Q/V adapters (`scale = alpha / rank != 1.0`),
//! runs the real `lora-adapter` CLI merge path into a standalone SafeTensors checkpoint,
//! verifies zero LoRA tensors remain, reloads via `Transformer::from_safetensors`, and
//! asserts logits parity across distinct multi-token evaluation prompts.

use entrenar::cli::run_command;
use entrenar::config::{Cli, Command, MergeArgs, MergeMethod};
use entrenar::lora::{save_adapter_peft, LoRAConfig, LoRALayer};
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

fn save_base_safetensors(model: &Transformer, cfg: &TransformerConfig, path: &Path) {
    let named = model.named_parameters();
    let owned: Vec<(String, Vec<usize>, Vec<f32>)> = named
        .iter()
        .map(|(name, t)| {
            let slice = t.data().as_slice().expect("contiguous param").to_vec();
            (name.clone(), tensor_shape(name, cfg), slice)
        })
        .collect();
    let mut views: BTreeMap<String, TensorView<'_>> = BTreeMap::new();
    for (name, shape, data) in &owned {
        let view = TensorView::new(Dtype::F32, shape.clone(), bytemuck::cast_slice(data))
            .expect("valid base tensor view");
        views.insert(name.clone(), view);
    }
    let bytes = safetensors::serialize(&views, None).expect("serialize base safetensors");
    std::fs::write(path, bytes).expect("write base safetensors");
}

fn fill_deterministic_lora(layer: &mut LoRALayer, seed: usize) {
    let a = layer.lora_a_mut().data_mut();
    for (k, val) in a.iter_mut().enumerate() {
        *val = ((seed * 17 + k) as f32 * 0.23).sin() * 0.18;
    }
    let b = layer.lora_b_mut().data_mut();
    for (k, val) in b.iter_mut().enumerate() {
        *val = ((seed * 31 + k) as f32 * 0.19).cos() * 0.15;
    }
}

fn max_abs_diff(lhs: &Tensor, rhs: &Tensor) -> f32 {
    assert_eq!(lhs.len(), rhs.len(), "logit tensor lengths must match");
    lhs.data().iter().zip(rhs.data().iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max)
}

#[test]
fn merged_lora_logits_match_unmerged_adapter_logits_on_eval_prompts() {
    let mut cfg = TransformerConfig::tiny();
    cfg.hidden_size = 16;
    cfg.num_attention_heads = 4;
    cfg.num_kv_heads = 2; // GQA: q_dim=16 != kv_hidden=8
    cfg.intermediate_size = 32;
    cfg.num_hidden_layers = 2;
    cfg.vocab_size = 32;
    cfg.tie_word_embeddings = false;

    let base_model = Transformer::new(&cfg);
    let rank = 4usize;
    let alpha = 10.0f32; // scale = alpha / rank = 2.5 != 1.0
    let q_dim = cfg.q_dim();
    let kv_dim = cfg.num_kv_heads * cfg.head_dim();
    let hidden = cfg.hidden_size;

    let params: BTreeMap<String, &Tensor> = base_model.named_parameters().into_iter().collect();
    let mut adapter_specs: Vec<(String, LoRALayer)> = Vec::new();
    for layer_idx in 0..cfg.num_hidden_layers {
        for (proj, d_out, seed) in
            [("q_proj", q_dim, layer_idx * 2 + 1), ("v_proj", kv_dim, layer_idx * 2 + 2)]
        {
            let module_path = format!("model.layers.{layer_idx}.self_attn.{proj}");
            let base_w =
                (*params.get(&format!("{module_path}.weight")).expect("base projection weight"))
                    .clone();
            let mut lora = LoRALayer::new(base_w, d_out, hidden, rank, alpha);
            fill_deterministic_lora(&mut lora, seed);
            adapter_specs.push((module_path, lora));
        }
    }

    let tmp = tempfile::tempdir().expect("tempdir");
    let base_path = tmp.path().join("base.safetensors");
    let adapter_dir = tmp.path().join("adapter");
    let merged_path = tmp.path().join("merged.safetensors");
    save_base_safetensors(&base_model, &cfg, &base_path);

    let lora_cfg = LoRAConfig::new(rank, alpha).target_qv_projections();
    let adapter_refs: Vec<(&str, &LoRALayer)> =
        adapter_specs.iter().map(|(name, l)| (name.as_str(), l)).collect();
    save_adapter_peft(&adapter_refs, &lora_cfg, None, &adapter_dir).expect("save PEFT adapter");

    run_command(Cli {
        command: Command::Merge(MergeArgs {
            models: vec![],
            output: merged_path.clone(),
            method: MergeMethod::LoraAdapter,
            weight: None,
            density: None,
            weights: None,
            base: Some(base_path),
            adapter: Some(adapter_dir),
        }),
        verbose: false,
        quiet: true,
    })
    .expect("lora-adapter CLI merge");

    let merged_bytes = std::fs::read(&merged_path).expect("read merged.safetensors");
    let merged_st = SafeTensors::deserialize(&merged_bytes).expect("parse merged.safetensors");
    assert!(!merged_st.names().is_empty(), "merged checkpoint must contain tensors");
    assert!(
        !merged_st.names().iter().any(|n| n.to_ascii_lowercase().contains("lora_")),
        "merged checkpoint must not contain residual LoRA tensors: {:?}",
        merged_st.names()
    );

    let merged_model =
        Transformer::from_safetensors(&merged_path, &cfg).expect("load merged model");
    let lora_layers: Vec<LoRALayer> = adapter_specs.into_iter().map(|(_, l)| l).collect();

    let eval_prompts: [&[u32]; 3] = [&[1, 5, 9, 3], &[2, 7, 4, 8, 6], &[10, 0, 15, 22, 3, 18]];
    let mut worst_parity_diff = 0.0f32;
    for (idx, prompt) in eval_prompts.iter().enumerate() {
        let base_logits = base_model.forward(prompt);
        let unmerged_logits = base_model.forward_with_lora(prompt, &lora_layers);
        let merged_logits = merged_model.forward(prompt);

        assert_eq!(base_logits.len(), prompt.len() * cfg.vocab_size);
        let adapter_effect = max_abs_diff(&unmerged_logits, &base_logits);
        let parity_diff = max_abs_diff(&merged_logits, &unmerged_logits);
        eprintln!(
            "prompt[{idx}] len={}: adapter_effect={adapter_effect:.6e}, merged_vs_unmerged={parity_diff:.6e}",
            prompt.len()
        );
        assert!(
            adapter_effect > 1e-2,
            "adapter must materially alter logits on prompt {idx}: {adapter_effect}"
        );
        worst_parity_diff = worst_parity_diff.max(parity_diff);
    }

    // Measured worst-case max_abs_diff across prompts above: 5.960464e-8 (~f32 rounding).
    // Tight 1e-6 bound leaves ~16x float margin while catching any merge/scale/shape bug.
    const PARITY_TOLERANCE: f32 = 1e-6;
    assert!(
        worst_parity_diff <= PARITY_TOLERANCE,
        "merged logits diverged from unmerged adapter logits: max_abs_diff={worst_parity_diff:.6e} > {PARITY_TOLERANCE:.6e}"
    );
}
