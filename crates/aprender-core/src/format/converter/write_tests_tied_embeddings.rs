
#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    type F32Map = BTreeMap<String, (Vec<f32>, Vec<usize>)>;
    type RawMap = BTreeMap<String, (Vec<u8>, Vec<usize>, bool)>;

    fn resolve_f32_tied_embeddings(tensors: &F32Map) -> (F32Map, bool) {
        let mut tensors = tensors.clone();
        let tied = tie_f32_lm_head(&mut tensors, &BTreeMap::new()).tied;
        (tensors, tied)
    }

    fn resolve_tied_embeddings(
        tensors: &BTreeMap<String, GgufRawTensor>,
    ) -> (BTreeMap<String, GgufRawTensor>, bool) {
        let mut tensors = tensors.clone();
        let tied = tie_gguf_lm_head(&mut tensors);
        (tensors, tied)
    }

    // The tie steps as they were when they copied the whole maps, kept as a reference.
    fn old_tie_f32<'a>(
        tensors: &'a BTreeMap<String, (Vec<f32>, Vec<usize>)>,
        f16_raw: &BTreeMap<String, (Vec<u8>, Vec<usize>, bool)>,
    ) -> (
        std::borrow::Cow<'a, BTreeMap<String, (Vec<f32>, Vec<usize>)>>,
        bool,
    ) {
        // #8542: a raw F16/BF16 lm_head is judged on its bytes; its f32 entry is an empty
        // placeholder and must not read as "zero".
        let raw_lm_head = f16_raw.get("lm_head.weight");
        let has_lm_head = raw_lm_head.is_some() || tensors.contains_key("lm_head.weight");

        // GH-88: Detect degenerate lm_head (tied weights stored as near-zeros in SafeTensors).
        let lm_head_is_zero = match raw_lm_head {
            Some((raw, _, _)) => {
                // Both +0.0 and -0.0 (sign bit 15) are degenerate, as the F32 path's `x == 0.0`.
                let zero_units = raw
                    .chunks_exact(2)
                    .filter(|c| matches!(u16::from_le_bytes([c[0], c[1]]), 0 | 0x8000))
                    .count();
                raw.is_empty() || zero_units * 1000 >= (raw.len() / 2) * 999
            }
            None => {
                has_lm_head
                    && tensors
                        .get("lm_head.weight")
                        .map(|(data, _)| {
                            let zero_count = data.iter().filter(|&&x| x == 0.0).count();
                            data.is_empty() || zero_count * 1000 >= data.len() * 999
                        })
                        .unwrap_or(false)
            }
        };

        let needs_synthesis = !has_lm_head || lm_head_is_zero;

        if !needs_synthesis {
            return (std::borrow::Cow::Borrowed(tensors), false);
        }

        let mut result = tensors.clone();
        let embed_key = tensors.keys().find(|k| is_embed_tensor_name(k)).cloned();
        if let Some(embed_name) = embed_key {
            if let Some((embed_data, embed_shape)) = tensors.get(&embed_name) {
                result.insert(
                    "lm_head.weight".to_string(),
                    (embed_data.clone(), embed_shape.clone()),
                );
            }
        }
        let has_tied = result.contains_key("lm_head.weight");
        (std::borrow::Cow::Owned(result), has_tied)
    }

    fn old_tie_raw<'a>(
        tensors_with_lm_head: &BTreeMap<String, (Vec<f32>, Vec<usize>)>,
        f16_raw: &'a BTreeMap<String, (Vec<u8>, Vec<usize>, bool)>,
        synthesized: bool,
    ) -> std::borrow::Cow<'a, BTreeMap<String, (Vec<u8>, Vec<usize>, bool)>> {
        if !synthesized || !tensors_with_lm_head.keys().any(|k| is_embed_tensor_name(k)) {
            // No embedding replaced lm_head: a raw lm_head is the real payload, keep it.
            return std::borrow::Cow::Borrowed(f16_raw);
        }
        let raw_embed = f16_raw.iter().find(|(k, _)| is_embed_tensor_name(k));
        let mut owned = f16_raw.clone();
        match raw_embed {
            // Raw embed replaces lm_head: the raw embed bytes are the raw lm_head.
            Some((_, embed)) => {
                owned.insert("lm_head.weight".to_string(), embed.clone());
            }
            // F32 embed replaces lm_head: a raw lm_head is stale and would shadow it.
            None => {
                owned.remove("lm_head.weight");
            }
        }
        std::borrow::Cow::Owned(owned)
    }

    /// Tying in place gives the maps, and the "tied" answer, of the copying steps: with the
    /// embedding and the lm_head each as f32, as raw F16, all zero, or missing.
    #[test]
    fn tying_in_place_matches_the_copying_steps() {
        let values = |v: f32| (vec![v; 2000], vec![1000, 2]);
        let raw = |unit: u16| (unit.to_le_bytes().repeat(2000), vec![1000, 2], false);
        let put = |f32s: &mut F32Map, raws: &mut RawMap, name: &str, kind: usize| match kind {
            0 => {}
            1 => drop(f32s.insert(name.into(), values(0.5))),
            2 => drop(f32s.insert(name.into(), values(-0.0))),
            3 => drop(f32s.insert(name.into(), (vec![], vec![1000, 2]))),
            _ => {
                f32s.insert(name.into(), (vec![], vec![1000, 2]));
                raws.insert(name.into(), raw([0x3800, 0, 0x8000][kind - 4]));
            }
        };
        for embed_name in ["model.embed_tokens.weight", "wte.weight", "other.weight"] {
            for (embed, lm_head) in (0..7).flat_map(|e| (0..7).map(move |l| (e, l))) {
                let (mut f32s, mut raws) = (F32Map::new(), RawMap::new());
                f32s.insert("model.norm.weight".into(), values(1.0));
                put(&mut f32s, &mut raws, embed_name, embed);
                put(&mut f32s, &mut raws, "lm_head.weight", lm_head);

                let (want_f32, want_tied) = old_tie_f32(&f32s, &raws);
                let synthesized = matches!(want_f32, std::borrow::Cow::Owned(_));
                let want_raw = old_tie_raw(&want_f32, &raws, synthesized);

                let (mut got_f32, mut got_raw) = (f32s.clone(), raws.clone());
                let tie = tie_f32_lm_head(&mut got_f32, &got_raw);
                if tie.copied_embedding {
                    tie_raw_lm_head(&mut got_raw);
                }
                let case = format!("{embed_name} {embed} {lm_head}");
                assert_eq!(tie.tied, want_tied, "{case}");
                assert_eq!(got_f32, *want_f32, "{case}");
                assert_eq!(got_raw, *want_raw, "{case}");
            }
        }
    }

    // =========================================================================
    // resolve_f32_tied_embeddings
    // =========================================================================

    #[test]
    fn test_resolve_f32_tied_no_lm_head_has_embed_tokens_gh219() {
        let mut tensors: BTreeMap<String, (Vec<f32>, Vec<usize>)> = BTreeMap::new();
        tensors.insert(
            "model.embed_tokens.weight".to_string(),
            (vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]),
        );
        tensors.insert(
            "model.layers.0.self_attn.q_proj.weight".to_string(),
            (vec![5.0, 6.0], vec![1, 2]),
        );

        let (result, has_tied) = resolve_f32_tied_embeddings(&tensors);

        assert!(has_tied);
        assert!(result.contains_key("lm_head.weight"));
        let (data, shape) = &result["lm_head.weight"];
        assert_eq!(data, &[1.0, 2.0, 3.0, 4.0]);
        assert_eq!(shape, &[2, 2]);
    }

    #[test]
    fn test_resolve_f32_tied_already_has_lm_head_gh219() {
        let mut tensors: BTreeMap<String, (Vec<f32>, Vec<usize>)> = BTreeMap::new();
        tensors.insert(
            "model.embed_tokens.weight".to_string(),
            (vec![1.0, 2.0], vec![1, 2]),
        );
        tensors.insert(
            "lm_head.weight".to_string(),
            (vec![3.0, 4.0], vec![1, 2]),
        );

        let (result, has_tied) = resolve_f32_tied_embeddings(&tensors);

        assert!(!has_tied);
        // lm_head should remain unchanged
        assert_eq!(result["lm_head.weight"].0, vec![3.0, 4.0]);
    }

    #[test]
    fn test_resolve_f32_tied_no_lm_head_no_embed_gh219() {
        let mut tensors: BTreeMap<String, (Vec<f32>, Vec<usize>)> = BTreeMap::new();
        tensors.insert(
            "model.layers.0.weight".to_string(),
            (vec![1.0], vec![1]),
        );

        let (result, has_tied) = resolve_f32_tied_embeddings(&tensors);

        assert!(!has_tied);
        assert!(!result.contains_key("lm_head.weight"));
    }

    #[test]
    fn test_resolve_f32_tied_gguf_token_embd_gh219() {
        let mut tensors: BTreeMap<String, (Vec<f32>, Vec<usize>)> = BTreeMap::new();
        tensors.insert(
            "token_embd.weight".to_string(),
            (vec![10.0, 20.0], vec![1, 2]),
        );

        let (result, has_tied) = resolve_f32_tied_embeddings(&tensors);

        assert!(has_tied);
        assert_eq!(result["lm_head.weight"].0, vec![10.0, 20.0]);
    }

    #[test]
    fn test_resolve_f32_tied_gpt2_wte_gh219() {
        let mut tensors: BTreeMap<String, (Vec<f32>, Vec<usize>)> = BTreeMap::new();
        tensors.insert(
            "wte.weight".to_string(),
            (vec![7.0, 8.0, 9.0], vec![3]),
        );

        let (result, has_tied) = resolve_f32_tied_embeddings(&tensors);

        assert!(has_tied);
        assert_eq!(result["lm_head.weight"].0, vec![7.0, 8.0, 9.0]);
    }

    // =========================================================================
    // resolve_tied_embeddings (raw GgufRawTensor version)
    // =========================================================================

    #[test]
    fn test_resolve_tied_raw_no_lm_head_gh219() {
        let mut tensors: BTreeMap<String, GgufRawTensor> = BTreeMap::new();
        tensors.insert(
            "model.embed_tokens.weight".to_string(),
            GgufRawTensor {
                data: vec![1, 2, 3, 4],
                shape: vec![2, 2],
                dtype: 0,
            },
        );

        let (result, has_tied) = resolve_tied_embeddings(&tensors);

        assert!(has_tied);
        assert!(result.contains_key("lm_head.weight"));
        assert_eq!(result["lm_head.weight"].data, vec![1, 2, 3, 4]);
    }

    #[test]
    fn test_resolve_tied_raw_has_output_weight_gh219() {
        let mut tensors: BTreeMap<String, GgufRawTensor> = BTreeMap::new();
        tensors.insert(
            "model.embed_tokens.weight".to_string(),
            GgufRawTensor {
                data: vec![1, 2],
                shape: vec![2],
                dtype: 0,
            },
        );
        tensors.insert(
            "output.weight".to_string(),
            GgufRawTensor {
                data: vec![3, 4],
                shape: vec![2],
                dtype: 0,
            },
        );

        let (result, has_tied) = resolve_tied_embeddings(&tensors);

        assert!(!has_tied);
        // output.weight counts as lm_head, so no tie
        assert!(!result.contains_key("lm_head.weight"));
    }

    #[test]
    fn test_resolve_tied_raw_has_lm_head_weight_gh219() {
        let mut tensors: BTreeMap<String, GgufRawTensor> = BTreeMap::new();
        tensors.insert(
            "lm_head.weight".to_string(),
            GgufRawTensor {
                data: vec![5, 6],
                shape: vec![2],
                dtype: 0,
            },
        );

        let (result, has_tied) = resolve_tied_embeddings(&tensors);

        assert!(!has_tied);
        assert_eq!(result.len(), 1);
    }

    // =========================================================================
    // insert_f32_tokenizer_metadata
    // =========================================================================

    #[test]
    fn test_insert_f32_tokenizer_metadata_full_gh219() {
        let tok = GgufTokenizer {
            vocabulary: vec!["hello".to_string(), "world".to_string()],
            merges: vec!["h e".to_string(), "ll o".to_string()],
            model_type: Some("bpe".to_string()),
            bos_token_id: Some(1),
            eos_token_id: Some(2),
            architecture: Some("qwen2".to_string()),
            model_name: Some("test-model".to_string()),
            ..Default::default()
        };
        let mut custom = std::collections::HashMap::new();

        insert_f32_tokenizer_metadata(&tok, &mut custom);

        assert!(custom.contains_key("tokenizer.vocabulary"));
        assert!(custom.contains_key("tokenizer.vocab_size"));
        assert!(custom.contains_key("tokenizer.model_type"));
        assert!(custom.contains_key("tokenizer.bos_token_id"));
        assert!(custom.contains_key("tokenizer.eos_token_id"));
        assert!(custom.contains_key("tokenizer.architecture"));
        assert!(custom.contains_key("tokenizer.model_name"));
        assert!(custom.contains_key("tokenizer.merges"));

        // Check vocab_size value
        assert_eq!(
            custom["tokenizer.vocab_size"],
            serde_json::Value::Number(serde_json::Number::from(2))
        );
    }

    #[test]
    fn test_insert_f32_tokenizer_metadata_minimal_gh219() {
        let tok = GgufTokenizer::default(); // all empty/None
        let mut custom = std::collections::HashMap::new();

        insert_f32_tokenizer_metadata(&tok, &mut custom);

        // Empty vocabulary means no vocab keys inserted
        assert!(!custom.contains_key("tokenizer.vocabulary"));
        assert!(!custom.contains_key("tokenizer.vocab_size"));
        assert!(!custom.contains_key("tokenizer.model_type"));
        assert!(!custom.contains_key("tokenizer.bos_token_id"));
        assert!(!custom.contains_key("tokenizer.eos_token_id"));
        assert!(!custom.contains_key("tokenizer.merges"));
    }

    #[test]
    fn test_insert_f32_tokenizer_metadata_vocab_only_gh219() {
        let tok = GgufTokenizer {
            vocabulary: vec!["a".to_string(), "b".to_string(), "c".to_string()],
            ..Default::default()
        };
        let mut custom = std::collections::HashMap::new();

        insert_f32_tokenizer_metadata(&tok, &mut custom);

        assert!(custom.contains_key("tokenizer.vocabulary"));
        assert_eq!(
            custom["tokenizer.vocab_size"],
            serde_json::Value::Number(serde_json::Number::from(3))
        );
        // No other keys should be present
        assert!(!custom.contains_key("tokenizer.model_type"));
        assert!(!custom.contains_key("tokenizer.merges"));
    }

    // =========================================================================
    // insert_tokenizer_metadata (raw/GGUF version)
    // =========================================================================

    #[test]
    fn test_insert_tokenizer_metadata_full_gh219() {
        let tok = GgufTokenizer {
            vocabulary: vec!["x".to_string()],
            merges: vec!["a b".to_string()],
            model_type: Some("spm".to_string()),
            bos_token_id: Some(0),
            eos_token_id: Some(1),
            token_type: vec![1, 3],
            padding_token_id: Some(99),
            add_bos_token: Some(true),
            chat_template: Some("{{prompt}}".to_string()),
            ..Default::default()
        };
        let mut custom = std::collections::HashMap::new();

        insert_tokenizer_metadata(&tok, &mut custom);

        assert!(custom.contains_key("tokenizer.vocabulary"));
        assert!(custom.contains_key("tokenizer.vocab_size"));
        assert!(custom.contains_key("tokenizer.model"));
        assert!(custom.contains_key("tokenizer.bos_token_id"));
        assert!(custom.contains_key("tokenizer.eos_token_id"));
        assert!(custom.contains_key("tokenizer.merges"));
        assert!(custom.contains_key("tokenizer.token_type"));
        assert!(custom.contains_key("tokenizer.padding_token_id"));
        assert!(custom.contains_key("tokenizer.add_bos_token"));
        assert!(custom.contains_key("tokenizer.chat_template"));
    }

    #[test]
    fn test_insert_tokenizer_metadata_empty_gh219() {
        let tok = GgufTokenizer::default();
        let mut custom = std::collections::HashMap::new();

        insert_tokenizer_metadata(&tok, &mut custom);

        assert!(custom.is_empty());
    }

    // =========================================================================
    // build_f32_custom_metadata
    // =========================================================================

    #[test]
    fn test_build_f32_custom_metadata_basic_gh219() {
        let mut tensors: BTreeMap<String, (Vec<f32>, Vec<usize>)> = BTreeMap::new();
        tensors.insert("weight".to_string(), (vec![1.0], vec![1]));
        let user_metadata = UserMetadata::new();

        let custom = build_f32_custom_metadata(&tensors, &user_metadata, false, None);

        assert!(custom.contains_key("tensor_shapes"));
        assert!(!custom.contains_key("tied_embeddings"));
        assert!(!custom.contains_key("source_metadata"));
    }

    #[test]
    fn test_build_f32_custom_metadata_with_tied_gh219() {
        let tensors: BTreeMap<String, (Vec<f32>, Vec<usize>)> = BTreeMap::new();
        let user_metadata = UserMetadata::new();

        let custom = build_f32_custom_metadata(&tensors, &user_metadata, true, None);

        assert!(custom.contains_key("tied_embeddings"));
        assert_eq!(
            custom["tied_embeddings"],
            serde_json::Value::Bool(true)
        );
    }

    #[test]
    fn test_build_f32_custom_metadata_with_user_metadata_gh219() {
        let tensors: BTreeMap<String, (Vec<f32>, Vec<usize>)> = BTreeMap::new();
        let mut user_metadata = UserMetadata::new();
        user_metadata.insert("format".to_string(), "pt".to_string());

        let custom = build_f32_custom_metadata(&tensors, &user_metadata, false, None);

        assert!(custom.contains_key("source_metadata"));
    }

    #[test]
    fn test_build_f32_custom_metadata_with_tokenizer_gh219() {
        let tensors: BTreeMap<String, (Vec<f32>, Vec<usize>)> = BTreeMap::new();
        let user_metadata = UserMetadata::new();
        let tok = GgufTokenizer {
            vocabulary: vec!["tok".to_string()],
            ..Default::default()
        };

        let custom = build_f32_custom_metadata(&tensors, &user_metadata, false, Some(&tok));

        assert!(custom.contains_key("tokenizer.vocabulary"));
    }

    #[test]
    fn test_build_f32_custom_metadata_tensor_shapes_gh219() {
        let mut tensors: BTreeMap<String, (Vec<f32>, Vec<usize>)> = BTreeMap::new();
        tensors.insert("a".to_string(), (vec![1.0, 2.0], vec![2]));
        tensors.insert("b".to_string(), (vec![1.0; 6], vec![2, 3]));
        let user_metadata = UserMetadata::new();

        let custom = build_f32_custom_metadata(&tensors, &user_metadata, false, None);

        let shapes = &custom["tensor_shapes"];
        assert!(shapes.is_object());
        let obj = shapes.as_object().unwrap();
        assert!(obj.contains_key("a"));
        assert!(obj.contains_key("b"));
        // Check shape of "b" is [2, 3]
        let b_shape = obj["b"].as_array().unwrap();
        assert_eq!(b_shape.len(), 2);
        assert_eq!(b_shape[0].as_u64().unwrap(), 2);
        assert_eq!(b_shape[1].as_u64().unwrap(), 3);
    }

    // =========================================================================
    // insert_model_config_metadata
    // =========================================================================

    #[test]
    fn test_insert_model_config_metadata_full_gh219() {
        let cfg = GgufModelConfig {
            architecture: Some("llama".to_string()),
            hidden_size: Some(4096),
            num_layers: Some(32),
            num_heads: Some(32),
            num_kv_heads: Some(8),
            vocab_size: Some(32000),
            intermediate_size: Some(11008),
            max_position_embeddings: Some(4096),
            rope_theta: Some(10000.0),
            rms_norm_eps: Some(1e-5),
            rope_type: Some(0),
            ..Default::default()
        };
        let mut custom = std::collections::HashMap::new();

        insert_model_config_metadata(&cfg, &mut custom);

        assert_eq!(custom["model.architecture"], serde_json::json!("llama"));
        assert_eq!(custom["model.hidden_size"], serde_json::json!(4096));
        assert_eq!(custom["model.num_layers"], serde_json::json!(32));
        assert_eq!(custom["model.num_heads"], serde_json::json!(32));
        assert_eq!(custom["model.num_kv_heads"], serde_json::json!(8));
        assert_eq!(custom["model.vocab_size"], serde_json::json!(32000));
        assert_eq!(custom["model.intermediate_size"], serde_json::json!(11008));
        assert_eq!(custom["model.max_position_embeddings"], serde_json::json!(4096));
        assert!(custom.contains_key("model.rope_theta"));
        assert!(custom.contains_key("model.rms_norm_eps"));
        assert!(custom.contains_key("model.rope_type"));
    }

    #[test]
    fn test_insert_model_config_metadata_empty_gh219() {
        let cfg = GgufModelConfig::default();
        let mut custom = std::collections::HashMap::new();

        insert_model_config_metadata(&cfg, &mut custom);

        assert!(custom.is_empty());
    }

    // =========================================================================
    // map_gguf_dtype
    // =========================================================================

    #[test]
    fn test_map_gguf_dtype_supported_gh219() {
        assert!(matches!(map_gguf_dtype(0, "test"), Ok(TensorDType::F32)));
        assert!(matches!(map_gguf_dtype(1, "test"), Ok(TensorDType::F16)));
        assert!(matches!(map_gguf_dtype(12, "test"), Ok(TensorDType::Q4K)));
        assert!(matches!(map_gguf_dtype(14, "test"), Ok(TensorDType::Q6K)));
        // APR-EMBED-001 EG-6: EmbeddingGemma 2 ships BF16 GGUFs.
        assert!(matches!(map_gguf_dtype(30, "test"), Ok(TensorDType::BF16)));
    }

    #[test]
    fn test_map_gguf_dtype_unsupported_with_suggestion_gh219() {
        // Q4_0 (2), Q4_1 (3), Q5_0 (6), Q8_0 (8), Q5_K (13)
        for dtype in [2, 3, 6, 8, 13] {
            let result = map_gguf_dtype(dtype, "test_tensor");
            assert!(result.is_err(), "dtype {dtype} should be unsupported");
            let msg = format!("{}", result.unwrap_err());
            assert!(msg.contains("test_tensor"), "Error should mention tensor name");
        }
    }

    #[test]
    fn test_map_gguf_dtype_unsupported_q5_1_q8_1_gh219() {
        for dtype in [7, 9] {
            let result = map_gguf_dtype(dtype, "layer.weight");
            assert!(result.is_err());
            let msg = format!("{}", result.unwrap_err());
            assert!(msg.contains("LAYOUT-002"));
        }
    }

    #[test]
    fn test_map_gguf_dtype_unknown_gh219() {
        let result = map_gguf_dtype(255, "unknown.tensor");
        assert!(result.is_err());
        let msg = format!("{}", result.unwrap_err());
        assert!(msg.contains("Unsupported GGUF dtype 255"));
    }

    // =========================================================================
    // FALSIFY: tied-embeddings-v1.yaml contract properties
    // =========================================================================

    /// FALSIFY-TE-001: Tied output shape equals embedding shape
    #[test]
    fn test_falsify_te001_tied_output_shape_equals_embedding_shape() {
        // For any embedding shape, the tied lm_head must have identical shape
        let shapes: &[Vec<usize>] = &[
            vec![151936, 896],
            vec![128256, 4096],
            vec![32000, 768],
            vec![1, 1],
        ];

        for shape in shapes {
            let mut tensors: BTreeMap<String, (Vec<f32>, Vec<usize>)> = BTreeMap::new();
            let data: Vec<f32> = (0..shape.iter().product::<usize>()).map(|i| i as f32).collect();
            tensors.insert(
                "model.embed_tokens.weight".to_string(),
                (data, shape.clone()),
            );

            let (result, has_tied) = resolve_f32_tied_embeddings(&tensors);
            assert!(has_tied, "FALSIFY-TE-001: should detect tied embeddings");
            let lm_shape = &result["lm_head.weight"].1;
            assert_eq!(lm_shape, shape,
                "FALSIFY-TE-001: tied lm_head shape {lm_shape:?} != embedding shape {shape:?}");
        }
    }

    /// FALSIFY-TE-002: Tied output data is bit-for-bit identical to embedding
    #[test]
    fn test_falsify_te002_tied_output_data_equals_embedding_data() {
        let data = vec![1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let shape = vec![3, 2];

        let mut tensors: BTreeMap<String, (Vec<f32>, Vec<usize>)> = BTreeMap::new();
        tensors.insert(
            "model.embed_tokens.weight".to_string(),
            (data.clone(), shape.clone()),
        );

        let (result, _) = resolve_f32_tied_embeddings(&tensors);
        let lm_data = &result["lm_head.weight"].0;
        assert_eq!(lm_data, &data,
            "FALSIFY-TE-002: tied lm_head data differs from embedding — must be bit-for-bit identical");
    }

    /// FALSIFY-TE-003: No extra parameters when embeddings are tied
    #[test]
    fn test_falsify_te003_no_extra_parameters_when_tied() {
        let mut tensors: BTreeMap<String, (Vec<f32>, Vec<usize>)> = BTreeMap::new();
        tensors.insert(
            "model.embed_tokens.weight".to_string(),
            (vec![1.0, 2.0], vec![1, 2]),
        );
        tensors.insert(
            "other.weight".to_string(),
            (vec![3.0], vec![1]),
        );

        let original_count = tensors.len();
        let (result, has_tied) = resolve_f32_tied_embeddings(&tensors);
        assert!(has_tied);

        // Tied adds exactly 1 tensor (lm_head.weight)
        assert_eq!(result.len(), original_count + 1,
            "FALSIFY-TE-003: tied embeddings should add exactly 1 tensor, not more");
    }

    /// FALSIFY-TE-004: Explicit lm_head is NOT overwritten by embedding
    #[test]
    fn test_falsify_te004_explicit_lm_head_not_overwritten() {
        let mut tensors: BTreeMap<String, (Vec<f32>, Vec<usize>)> = BTreeMap::new();
        tensors.insert(
            "model.embed_tokens.weight".to_string(),
            (vec![1.0, 2.0], vec![1, 2]),
        );
        tensors.insert(
            "lm_head.weight".to_string(),
            (vec![9.0, 8.0], vec![1, 2]),
        );

        let (result, has_tied) = resolve_f32_tied_embeddings(&tensors);
        assert!(!has_tied, "FALSIFY-TE-004: should NOT be tied when lm_head already exists");
        assert_eq!(result["lm_head.weight"].0, vec![9.0, 8.0],
            "FALSIFY-TE-004: explicit lm_head data was overwritten by embedding");
    }
}
