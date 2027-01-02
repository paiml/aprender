//! ENT-269 trained-adapter loading tests for `InstructPipeline` (#4698).

use super::*;

/// Tiny Q/V LoRA layers plus the layer count `load_trained_adapter` is given.
fn tiny_layers() -> (Vec<LoRALayer>, usize) {
    let model_config = TransformerConfig { num_kv_heads: 1, ..TransformerConfig::tiny() };
    let model = Transformer::new(&model_config);
    let config = InstructConfig { lora_rank: 4, ..InstructConfig::default() };
    let layers = InstructPipeline::build_lora_layers(&model, &model_config, &config);
    (layers, model_config.num_hidden_layers)
}

/// Every A and B weight, in order, so a test can tell whether anything moved.
fn snapshot(layers: &[LoRALayer]) -> Vec<Vec<f32>> {
    layers.iter().flat_map(|l| [l.lora_a().data().to_vec(), l.lora_b().data().to_vec()]).collect()
}

/// #4698 falsifier: an `adapter_model.safetensors` that cannot be read refuses the
/// load and names the file; it never falls through to fresh adapters. No file at
/// all is still fresh adapters, untouched.
#[test]
fn unreadable_trained_adapter_refuses_the_load_4698() {
    let dir = tempfile::tempdir().expect("tempdir");
    let (mut layers, num_layers) = tiny_layers();
    assert!(!layers.is_empty(), "rank 4 must build LoRA layers");
    let before = snapshot(&layers);

    InstructPipeline::load_trained_adapter(dir.path(), &mut layers, num_layers)
        .expect("no adapter file means fresh adapters");
    assert_eq!(snapshot(&layers), before, "no adapter file must leave the layers untouched");

    // A valid adapter_config.json beside the junk weights, so the refusal comes from the
    // safetensors parser and not from a missing or bad config.
    let config = r#"{"peft_type":"LORA","r":4,"lora_alpha":8.0,"target_modules":["q_proj","v_proj"],"lora_dropout":0.0,"bias":"none"}"#;
    crate::lora::PeftAdapterConfig::from_json(config).expect("fixture config must parse");
    std::fs::write(dir.path().join("adapter_config.json"), config).expect("write config");
    std::fs::write(dir.path().join("adapter_model.safetensors"), b"not a safetensors file")
        .expect("write adapter");
    let err = InstructPipeline::load_trained_adapter(dir.path(), &mut layers, num_layers)
        .expect_err("an unreadable trained adapter must refuse the load");
    let msg = err.to_string();
    assert!(
        msg.contains("Failed to load adapter_model.safetensors"),
        "the refusal must come from the safetensors parser, got: {msg}"
    );
    assert!(
        msg.contains(&dir.path().join("adapter_model.safetensors").display().to_string()),
        "the refusal must name the file, got: {msg}"
    );
    assert_eq!(snapshot(&layers), before, "a refused load must leave the layers untouched");
}

/// Writes a valid PEFT adapter holding one 1x1 tensor called `tensor_name`.
fn write_one_tensor_adapter(dir: &std::path::Path, tensor_name: &str) {
    let config = r#"{"peft_type":"LORA","r":4,"lora_alpha":32.0,"target_modules":["q_proj","v_proj"],"lora_dropout":0.0,"bias":"none"}"#;
    std::fs::write(dir.join("adapter_config.json"), config).expect("write config");
    let bytes = [0u8; 4];
    let view = safetensors::tensor::TensorView::new(safetensors::Dtype::F32, vec![1, 1], &bytes)
        .expect("valid F32 view");
    let out = safetensors::serialize(vec![(tensor_name, view)], None).expect("serialize");
    std::fs::write(dir.join("adapter_model.safetensors"), out).expect("write adapter");
}

/// FT-21 falsifier: a valid adapter whose only tensor names a layer the model does not
/// have refuses the load. It must not report success with the tensor silently dropped.
#[test]
fn out_of_range_adapter_layer_refuses_the_load() {
    let dir = tempfile::tempdir().expect("tempdir");
    let (mut layers, num_layers) = tiny_layers();
    let before = snapshot(&layers);
    write_one_tensor_adapter(
        dir.path(),
        "base_model.model.model.layers.99.self_attn.q_proj.lora_A.weight",
    );

    let err = InstructPipeline::load_trained_adapter(dir.path(), &mut layers, num_layers)
        .expect_err("a partly matching trained adapter must refuse the load");
    let msg = err.to_string();
    assert!(msg.contains("injected 0/1 adapter tensors"), "wrong refusal, got: {msg}");
    assert_eq!(snapshot(&layers), before, "a refused load must leave the layers untouched");
}

/// FT-21 falsifier: an in-range tensor next to an out-of-range one refuses the load
/// without writing the in-range one. A refused load must not half-mutate the model.
#[test]
fn mixed_adapter_refusal_leaves_the_layers_untouched() {
    let dir = tempfile::tempdir().expect("tempdir");
    let (mut layers, num_layers) = tiny_layers();
    let before = snapshot(&layers);
    let in_range = "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight";
    let a_len = layers[0].lora_a().data().len();
    let out_of_range = "base_model.model.model.layers.99.self_attn.q_proj.lora_A.weight";
    write_adapter(dir.path(), &[(in_range, a_len), (out_of_range, a_len)]);

    let err = InstructPipeline::load_trained_adapter(dir.path(), &mut layers, num_layers)
        .expect_err("a partly matching trained adapter must refuse the load");
    let msg = err.to_string();
    assert!(msg.contains("injected 1/2 adapter tensors"), "wrong refusal, got: {msg}");
    assert_eq!(snapshot(&layers), before, "a refused load must leave the layers untouched");
}

/// Writes a valid PEFT adapter holding F32 tensors of the given names and lengths.
fn write_adapter(dir: &std::path::Path, tensors: &[(&str, usize)]) {
    write_one_tensor_adapter(dir, "unused");
    // Tensor i holds the value i + 1 everywhere, so each slot can be told apart.
    let bytes: Vec<Vec<u8>> = tensors
        .iter()
        .enumerate()
        .map(|(i, &(_, n))| (0..n).flat_map(|_| ((i + 1) as f32).to_le_bytes()).collect())
        .collect();
    let views = tensors.iter().zip(&bytes).map(|(&(name, n), b)| {
        let view = safetensors::tensor::TensorView::new(safetensors::Dtype::F32, vec![n], b)
            .expect("valid F32 view");
        (name, view)
    });
    let out = safetensors::serialize(views, None).expect("serialize");
    std::fs::write(dir.join("adapter_model.safetensors"), out).expect("write adapter");
}

/// FT-21 falsifier: only q_proj/v_proj lora_A/lora_B weights of the right size load.
/// Anything else must refuse, never land in the V or lora_B slot by default.
#[test]
fn foreign_or_missized_adapter_tensor_refuses_the_load() {
    let (mut layers, num_layers) = tiny_layers();
    let before = snapshot(&layers);
    let a_len = layers[0].lora_a().data().len();
    let prefix = "base_model.model.model.layers.0.self_attn";
    for (suffix, len) in [
        ("k_proj.lora_A.weight", a_len),
        ("o_proj.lora_A.weight", a_len),
        ("q_proj.lora_magnitude_vector", a_len),
        ("q_proj.lora_A.bias", a_len),
        ("q_proj.layers.1.self_attn.q_proj.lora_A.weight", a_len),
        ("q_proj.extra.lora_A.weight", a_len),
        ("q_proj.lora_A.weight", a_len + 1),
    ] {
        let dir = tempfile::tempdir().expect("tempdir");
        let name = format!("{prefix}.{suffix}");
        write_adapter(dir.path(), &[(&name, len)]);
        let err = InstructPipeline::load_trained_adapter(dir.path(), &mut layers, num_layers)
            .expect_err(suffix);
        assert!(err.to_string().contains("injected 0/1 adapter tensors"), "{suffix}: {err}");
        assert_eq!(snapshot(&layers), before, "{suffix} must leave the layers untouched");
    }
}

/// FT-21 falsifier: two tensors that map to the same slot refuse the load.
#[test]
fn duplicate_slot_adapter_refuses_the_load() {
    let dir = tempfile::tempdir().expect("tempdir");
    let (mut layers, num_layers) = tiny_layers();
    let before = snapshot(&layers);
    let a_len = layers[0].lora_a().data().len();
    write_adapter(
        dir.path(),
        &[
            ("base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight", a_len),
            ("other.layers.0.self_attn.q_proj.lora_A.weight", a_len),
        ],
    );

    let err = InstructPipeline::load_trained_adapter(dir.path(), &mut layers, num_layers)
        .expect_err("a duplicated slot must refuse the load");
    assert!(err.to_string().contains("injected 1/2 adapter tensors"), "{err}");
    assert_eq!(snapshot(&layers), before, "a refused load must leave the layers untouched");
}

/// Every q/v A and B tensor of every layer, at its slot's size.
fn full_adapter(layers: &[LoRALayer]) -> Vec<(String, usize)> {
    let mut out = Vec::new();
    for (i, layer) in layers.iter().enumerate() {
        let proj = if i % 2 == 0 { "q_proj" } else { "v_proj" };
        let base = format!("base_model.model.model.layers.{}.self_attn.{proj}", i / 2);
        out.push((format!("{base}.lora_A.weight"), layer.lora_a().data().len()));
        out.push((format!("{base}.lora_B.weight"), layer.lora_b().data().len()));
    }
    out
}

fn borrowed(tensors: &[(String, usize)]) -> Vec<(&str, usize)> {
    tensors.iter().map(|(name, len)| (name.as_str(), *len)).collect()
}

/// FT-21 falsifier: an adapter whose tensors all fit but leaves a configured slot
/// empty (here the last lora_B) refuses the load.
#[test]
fn incomplete_adapter_refuses_the_load() {
    let dir = tempfile::tempdir().expect("tempdir");
    let (mut layers, num_layers) = tiny_layers();
    let before = snapshot(&layers);
    let mut tensors = full_adapter(&layers);
    tensors.pop();
    write_adapter(dir.path(), &borrowed(&tensors));

    let err = InstructPipeline::load_trained_adapter(dir.path(), &mut layers, num_layers)
        .expect_err("an incomplete adapter must refuse the load");
    assert!(err.to_string().contains("1 configured slots empty"), "{err}");
    assert_eq!(snapshot(&layers), before, "a refused load must leave the layers untouched");
}

/// FT-21 falsifier: an adapter trained at another lora_alpha/r scale refuses the load.
#[test]
fn foreign_scale_adapter_refuses_the_load() {
    let dir = tempfile::tempdir().expect("tempdir");
    let (mut layers, num_layers) = tiny_layers();
    let before = snapshot(&layers);
    write_adapter(dir.path(), &borrowed(&full_adapter(&layers)));
    let config = r#"{"peft_type":"LORA","r":4,"lora_alpha":8.0,"target_modules":["q_proj","v_proj"],"lora_dropout":0.0,"bias":"none"}"#;
    std::fs::write(dir.path().join("adapter_config.json"), config).expect("write config");

    let err = InstructPipeline::load_trained_adapter(dir.path(), &mut layers, num_layers)
        .expect_err("a scale mismatch must refuse the load");
    assert!(err.to_string().contains("adapter scale 2"), "{err}");
    assert_eq!(snapshot(&layers), before, "a refused load must leave the layers untouched");
}

/// FT-21 falsifier: an adapter whose config also targets a module this pipeline
/// cannot load refuses, even when every q/v tensor is present.
#[test]
fn unloadable_target_module_adapter_refuses_the_load() {
    let dir = tempfile::tempdir().expect("tempdir");
    let (mut layers, num_layers) = tiny_layers();
    let before = snapshot(&layers);
    write_adapter(dir.path(), &borrowed(&full_adapter(&layers)));
    let config = r#"{"peft_type":"LORA","r":4,"lora_alpha":32.0,"target_modules":["k_proj","q_proj","v_proj"],"lora_dropout":0.0,"bias":"none"}"#;
    std::fs::write(dir.path().join("adapter_config.json"), config).expect("write config");

    let err = InstructPipeline::load_trained_adapter(dir.path(), &mut layers, num_layers)
        .expect_err("a target the pipeline cannot load must refuse");
    assert!(err.to_string().contains("targets k_proj"), "{err}");
    assert_eq!(snapshot(&layers), before, "a refused load must leave the layers untouched");
}

/// FT-21 falsifier: tensors for a module the config does not target refuse the load.
#[test]
fn untargeted_slot_adapter_refuses_the_load() {
    let dir = tempfile::tempdir().expect("tempdir");
    let (mut layers, num_layers) = tiny_layers();
    let before = snapshot(&layers);
    write_adapter(dir.path(), &borrowed(&full_adapter(&layers)));
    let config = r#"{"peft_type":"LORA","r":4,"lora_alpha":32.0,"target_modules":["v_proj"],"lora_dropout":0.0,"bias":"none"}"#;
    std::fs::write(dir.path().join("adapter_config.json"), config).expect("write config");

    let err = InstructPipeline::load_trained_adapter(dir.path(), &mut layers, num_layers)
        .expect_err("untargeted tensors must refuse");
    let msg = err.to_string();
    assert!(msg.contains(&format!("{} slots its config does not target", num_layers * 2)), "{msg}");
    assert_eq!(snapshot(&layers), before, "a refused load must leave the layers untouched");
}

/// FT-21 falsifier: r = 0 gives no scale to compare against, so the load refuses.
#[test]
fn zero_rank_adapter_config_refuses_the_load() {
    let dir = tempfile::tempdir().expect("tempdir");
    let (mut layers, num_layers) = tiny_layers();
    let before = snapshot(&layers);
    write_adapter(dir.path(), &borrowed(&full_adapter(&layers)));
    let config = r#"{"peft_type":"LORA","r":0,"lora_alpha":0.0,"target_modules":["q_proj","v_proj"],"lora_dropout":0.0,"bias":"none"}"#;
    std::fs::write(dir.path().join("adapter_config.json"), config).expect("write config");

    let err = InstructPipeline::load_trained_adapter(dir.path(), &mut layers, num_layers)
        .expect_err("a NaN scale must refuse");
    assert!(err.to_string().contains("does not match the layer scale"), "{err}");
    assert_eq!(snapshot(&layers), before, "a refused load must leave the layers untouched");
}

/// FT-21 falsifier: a config rank the layers do not have refuses, even at an equal scale.
#[test]
fn foreign_rank_adapter_config_refuses_the_load() {
    let dir = tempfile::tempdir().expect("tempdir");
    let (mut layers, num_layers) = tiny_layers();
    let before = snapshot(&layers);
    write_adapter(dir.path(), &borrowed(&full_adapter(&layers)));
    let config = r#"{"peft_type":"LORA","r":8,"lora_alpha":64.0,"target_modules":["q_proj","v_proj"],"lora_dropout":0.0,"bias":"none"}"#;
    std::fs::write(dir.path().join("adapter_config.json"), config).expect("write config");

    let err = InstructPipeline::load_trained_adapter(dir.path(), &mut layers, num_layers)
        .expect_err("a foreign rank must refuse");
    assert!(err.to_string().contains("adapter rank 8"), "{err}");
    assert_eq!(snapshot(&layers), before, "a refused load must leave the layers untouched");
}

/// FT-21 falsifier: per-module or alternative scaling fields refuse the load.
#[test]
fn unsupported_scaling_field_refuses_the_load() {
    for field in [
        r#""alpha_pattern":{"model.layers.0.self_attn.q_proj":64}"#,
        r#""rank_pattern":{"model.layers.0.self_attn.q_proj":8}"#,
        r#""use_rslora":true"#,
        r#""use_dora":true"#,
        r#""alora_invocation_tokens":[1,2]"#,
        r#""init_lora_weights":"pissa""#,
        r#""init_lora_weights":"olora""#,
    ] {
        let dir = tempfile::tempdir().expect("tempdir");
        let (mut layers, num_layers) = tiny_layers();
        let before = snapshot(&layers);
        write_adapter(dir.path(), &borrowed(&full_adapter(&layers)));
        let config = format!(
            r#"{{"peft_type":"LORA","r":4,"lora_alpha":32.0,"target_modules":["q_proj","v_proj"],"lora_dropout":0.0,"bias":"none",{field}}}"#
        );
        std::fs::write(dir.path().join("adapter_config.json"), config).expect("write config");

        let err = InstructPipeline::load_trained_adapter(dir.path(), &mut layers, num_layers)
            .expect_err(field);
        assert!(err.to_string().contains("cannot apply"), "{field}: {err}");
        assert_eq!(snapshot(&layers), before, "{field}: layers must stay untouched");
    }
}

/// Default values of those fields, as HF PEFT writes them, still load.
#[test]
fn default_scaling_fields_still_load() {
    let dir = tempfile::tempdir().expect("tempdir");
    let (mut layers, num_layers) = tiny_layers();
    write_adapter(dir.path(), &borrowed(&full_adapter(&layers)));
    let config = r#"{"peft_type":"LORA","r":4,"lora_alpha":32.0,"target_modules":["q_proj","v_proj"],"lora_dropout":0.0,"bias":"none","alpha_pattern":{},"rank_pattern":{},"use_rslora":false,"use_dora":false,"init_lora_weights":true}"#;
    std::fs::write(dir.path().join("adapter_config.json"), config).expect("write config");

    InstructPipeline::load_trained_adapter(dir.path(), &mut layers, num_layers)
        .expect("defaults load");
}

/// The in-range twin of the falsifiers above: a complete adapter fills every slot.
#[test]
fn in_range_adapter_layer_loads() {
    let dir = tempfile::tempdir().expect("tempdir");
    let (mut layers, num_layers) = tiny_layers();
    write_adapter(dir.path(), &borrowed(&full_adapter(&layers)));

    InstructPipeline::load_trained_adapter(dir.path(), &mut layers, num_layers)
        .expect("a complete adapter must load");
    // Tensor i of `full_adapter` (A, B per layer) holds i + 1, matching `snapshot` order.
    for (i, slot) in snapshot(&layers).iter().enumerate() {
        let want = (i + 1) as f32;
        assert!(slot.iter().all(|&x| x == want), "slot {i} must hold {want}");
    }
}

#[test]
fn embedded_tokenizer_preserves_padded_vocab_size_and_special_tokens_8542() {
    use aprender::format::v2::{AprV2Metadata, AprV2Writer};
    let dir = tempfile::tempdir().expect("tempdir");
    let apr_path = dir.path().join("qwen2_padded.apr");
    let mut meta = AprV2Metadata::new("qwen2");
    let vocab: Vec<&str> =
        "< | im start > <|endoftext|> <|im_start|> <|im_end|> <unk> <unk> <unk> <unk>"
            .split_whitespace()
            .collect();
    meta.custom.insert("tokenizer.vocabulary".into(), serde_json::json!(vocab));
    meta.custom.insert("tokenizer.merges".into(), serde_json::json!(["< |"]));
    let mut writer = AprV2Writer::new(meta);
    writer.add_f32_tensor("model.embed_tokens.weight", vec![12, 4], &[0.1; 48]);
    writer.write_to(&mut std::fs::File::create(&apr_path).unwrap()).unwrap();

    let tok = InstructPipeline::extract_embedded_tokenizer(&apr_path).expect("extract tokenizer");
    assert_eq!(tok.vocab_size(), 12, "padded APR vocab_size must stay 12, not collapse <unk>");
    assert_eq!(tok.encode("<|im_start|>"), vec![6], "special token must encode atomically");
    assert_eq!(tok.decode(&[10]), "<unk>", "padded slot must remain decodable");
}

/// #8542 item 4: a merge with no space is skipped, as `load_from_json` skips it
/// (`split_once`). The valid merge next to it must still apply.
#[test]
fn embedded_tokenizer_skips_malformed_merge_keeps_valid_merge_8542() {
    use aprender::format::v2::{AprV2Metadata, AprV2Writer};
    let dir = tempfile::tempdir().expect("tempdir");
    let apr_path = dir.path().join("qwen2_merges.apr");
    let mut meta = AprV2Metadata::new("qwen2");
    meta.custom.insert("tokenizer.vocabulary".into(), serde_json::json!(["a", "b", "ab"]));
    meta.custom.insert("tokenizer.merges".into(), serde_json::json!(["a b", "nospace"]));
    let mut writer = AprV2Writer::new(meta);
    writer.add_f32_tensor("model.embed_tokens.weight", vec![3, 4], &[0.1; 12]);
    writer.write_to(&mut std::fs::File::create(&apr_path).unwrap()).unwrap();

    let tok = InstructPipeline::extract_embedded_tokenizer(&apr_path).expect("extract tokenizer");
    assert_eq!(tok.encode("ab"), vec![2], "valid merge \"a b\" must still apply");
}

/// LoRA target refusals at the two file-loading entry points. The refusal comes before
/// any file is parsed, so an empty directory or a non-APR file is enough to reach it.
#[test]
fn from_pretrained_and_from_apr_refuse_empty_targets_before_loading_8542() {
    use super::LoraModule;
    let dir = tempfile::tempdir().expect("tempdir");
    let apr_path = dir.path().join("model.apr");
    std::fs::write(&apr_path, b"not an apr file").expect("write fixture");
    let model_config = TransformerConfig { num_kv_heads: 1, ..TransformerConfig::tiny() };
    let config = || InstructConfig {
        lora_rank: 4,
        lora_target_modules: Vec::new(),
        ..InstructConfig::default()
    };
    let err = InstructPipeline::from_pretrained(dir.path(), &model_config, config())
        .err()
        .expect("from_pretrained must refuse empty targets before reading weights");
    assert!(err.to_string().contains("LoRA target modules"), "from_pretrained: got {err}");
    let err = InstructPipeline::from_apr(&apr_path, &model_config, config())
        .err()
        .expect("from_apr must refuse empty targets before parsing the file");
    assert!(err.to_string().contains("LoRA target modules"), "from_apr: got {err}");

    let _all = LoraModule::ALL;
}

#[test]
fn all_linear_peft_adapter_loads_into_all_linear_layers() {
    use super::LoraModule;
    let dir = tempfile::tempdir().expect("tempdir");
    let model_config = TransformerConfig { num_kv_heads: 1, ..TransformerConfig::tiny() };
    let model = Transformer::new(&model_config);
    let config = InstructConfig {
        lora_rank: 4,
        lora_target_modules: LoraModule::ALL.to_vec(),
        ..InstructConfig::default()
    };
    let mut layers = InstructPipeline::build_lora_layers(&model, &model_config, &config);
    let mut tensors = Vec::new();
    for (idx, layer) in layers.iter().enumerate() {
        let l = idx / 7;
        let m = layer.target().expect("tagged");
        let grp = match m {
            LoraModule::GateProj | LoraModule::UpProj | LoraModule::DownProj => "mlp",
            _ => "self_attn",
        };
        let base = format!("base_model.model.model.layers.{l}.{grp}.{}", m.name());
        tensors.push((format!("{base}.lora_A.weight"), layer.lora_a().data().len()));
        tensors.push((format!("{base}.lora_B.weight"), layer.lora_b().data().len()));
    }
    write_adapter(dir.path(), &borrowed(&tensors));
    let peft_cfg = r#"{"peft_type":"LORA","r":4,"lora_alpha":32.0,"target_modules":["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],"lora_dropout":0.0,"bias":"none"}"#;
    std::fs::write(dir.path().join("adapter_config.json"), peft_cfg).expect("write config");

    InstructPipeline::load_trained_adapter(dir.path(), &mut layers, model_config.num_hidden_layers)
        .expect("all-linear PEFT adapter must load");
    for (i, slot) in snapshot(&layers).iter().enumerate() {
        let want = (i + 1) as f32;
        assert!(slot.iter().all(|&x| x == want), "slot {i} must hold {want}");
    }
}

#[test]
fn from_apr_refuses_tokenizer_exceeding_model_vocab_g6() {
    use aprender::format::v2::{AprV2Metadata, AprV2Writer};
    let dir = tempfile::tempdir().expect("tempdir");
    let apr_path = dir.path().join("oob_vocab.apr");
    let mut m = AprV2Metadata::new("llama");
    m.custom.insert("tokenizer.vocabulary".into(), serde_json::json!(["a", "b", "c", "d", "e"]));
    m.custom.insert("tokenizer.merges".into(), serde_json::json!(["a b"]));
    let mut w = AprV2Writer::new(m);
    w.add_f32_tensor("model.embed_tokens.weight", vec![4, 4], &[0.1; 16]);
    w.add_f32_tensor("model.norm.weight", vec![4], &[1.0; 4]);
    w.write_to(&mut std::fs::File::create(&apr_path).expect("c")).expect("w");
    let mut cfg = TransformerConfig::tiny();
    (cfg.hidden_size, cfg.num_attention_heads, cfg.num_kv_heads) = (4, 1, 1);
    (cfg.intermediate_size, cfg.num_hidden_layers, cfg.vocab_size) = (8, 0, 4);
    let res = InstructPipeline::from_apr(&apr_path, &cfg, InstructConfig::default());
    let err = res.err().expect("vocab 5 > model vocab 4 must refuse");
    assert!(err.to_string().contains("vocab"), "{err}");
}

#[test]
fn from_pretrained_refuses_tokenizer_exceeding_model_vocab_g6() {
    use safetensors::tensor::{Dtype, TensorView};
    let dir = tempfile::tempdir().expect("tempdir");
    let tok_json = r#"{
        "version": "1.0",
        "model": {
            "type": "BPE",
            "vocab": {"a": 0, "b": 1, "c": 2, "d": 3, "e": 4, "f": 5},
            "merges": ["a b"]
        }
    }"#;
    std::fs::write(dir.path().join("tokenizer.json"), tok_json).expect("write tokenizer");
    let emb = vec![0u8; 4 * 4 * 4];
    let norm = vec![0u8; 4 * 4];
    let views = vec![
        ("model.embed_tokens.weight", TensorView::new(Dtype::F32, vec![4, 4], &emb).expect("emb")),
        ("model.norm.weight", TensorView::new(Dtype::F32, vec![4], &norm).expect("norm")),
    ];
    safetensors::serialize_to_file(views, None, &dir.path().join("model.safetensors"))
        .expect("write safetensors");
    let mut cfg = TransformerConfig::tiny();
    (cfg.hidden_size, cfg.num_attention_heads, cfg.num_kv_heads) = (4, 1, 1);
    (cfg.intermediate_size, cfg.num_hidden_layers, cfg.vocab_size) = (8, 0, 4);
    cfg.hf_model_type = Some("qwen4_exp".into());
    let res = InstructPipeline::from_pretrained(dir.path(), &cfg, InstructConfig::default());
    let err = res.err().expect("from_pretrained vocab 6 > model vocab 4 must refuse");
    assert!(err.to_string().contains("Tokenizer vocab_size"), "{err}");
}

#[test]
fn from_pretrained_refuses_oversized_tokenizer_before_reading_weights_g6() {
    let dir = tempfile::tempdir().expect("tempdir");
    let tok_json = r#"{
        "version": "1.0",
        "model": {
            "type": "BPE",
            "vocab": {"a": 0, "b": 1, "c": 2, "d": 3, "e": 4, "f": 5},
            "merges": ["a b"]
        }
    }"#;
    std::fs::write(dir.path().join("tokenizer.json"), tok_json).expect("write tokenizer");
    let mut cfg = TransformerConfig::tiny();
    (cfg.hidden_size, cfg.num_attention_heads, cfg.num_kv_heads) = (4, 1, 1);
    (cfg.intermediate_size, cfg.num_hidden_layers, cfg.vocab_size) = (8, 0, 4);
    let err = InstructPipeline::from_pretrained(dir.path(), &cfg, InstructConfig::default())
        .err()
        .expect("early tokenizer check must refuse before looking for safetensors");
    assert!(err.to_string().contains("Tokenizer vocab_size"), "{err}");
}

#[test]
fn from_pretrained_preserves_padded_lm_head_g6() {
    use safetensors::tensor::{Dtype, TensorView};
    let dir = tempfile::tempdir().expect("tempdir");
    let tok_json = r#"{
        "version": "1.0",
        "model": {
            "type": "BPE",
            "vocab": {"a": 0, "b": 1, "c": 2, "d": 3},
            "merges": ["a b"]
        }
    }"#;
    std::fs::write(dir.path().join("tokenizer.json"), tok_json).expect("write tokenizer");
    let emb = vec![0u8; 8 * 4 * 4];
    let head = vec![0u8; 8 * 4 * 4];
    let norm = vec![0u8; 4 * 4];
    let views = vec![
        ("model.embed_tokens.weight", TensorView::new(Dtype::F32, vec![8, 4], &emb).expect("emb")),
        ("lm_head.weight", TensorView::new(Dtype::F32, vec![8, 4], &head).expect("head")),
        ("model.norm.weight", TensorView::new(Dtype::F32, vec![4], &norm).expect("norm")),
    ];
    safetensors::serialize_to_file(views, None, &dir.path().join("model.safetensors"))
        .expect("write safetensors");
    let mut cfg = TransformerConfig::tiny();
    (cfg.hidden_size, cfg.num_attention_heads, cfg.num_kv_heads) = (4, 1, 1);
    (cfg.intermediate_size, cfg.num_hidden_layers, cfg.vocab_size) = (8, 0, 8);
    cfg.hf_model_type = Some("qwen4_exp".into());
    cfg.tie_word_embeddings = false;
    let p = InstructPipeline::from_pretrained(dir.path(), &cfg, InstructConfig::default())
        .expect("padded lm_head 8 >= tokenizer 4 must load");
    assert_eq!(p.model_config().vocab_size, 8);
}

#[test]
fn from_pretrained_refuses_sparse_added_token_exceeding_model_vocab_g6() {
    let dir = tempfile::tempdir().expect("tempdir");
    let tok_json = r#"{
        "version": "1.0",
        "added_tokens": [{"id": 100, "content": "<|im_start|>", "special": true}],
        "model": {
            "type": "BPE",
            "vocab": {"a": 0, "b": 1, "c": 2, "d": 3},
            "merges": ["a b"]
        }
    }"#;
    std::fs::write(dir.path().join("tokenizer.json"), tok_json).expect("write tokenizer");
    let mut cfg = TransformerConfig::tiny();
    (cfg.hidden_size, cfg.num_attention_heads, cfg.num_kv_heads) = (4, 1, 1);
    (cfg.intermediate_size, cfg.num_hidden_layers, cfg.vocab_size) = (8, 0, 8);
    let err = InstructPipeline::from_pretrained(dir.path(), &cfg, InstructConfig::default())
        .err()
        .expect("sparse added_token id 100 >= model_vocab_size 8 must refuse");
    assert!(err.to_string().contains("Tokenizer vocab_size (101)"), "{err}");
}
