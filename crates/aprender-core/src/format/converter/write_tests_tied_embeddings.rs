
#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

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

        let (result, has_tied) = resolve_f32_tied_embeddings(tensors);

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

        let (result, has_tied) = resolve_f32_tied_embeddings(tensors);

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

        let (result, has_tied) = resolve_f32_tied_embeddings(tensors);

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

        let (result, has_tied) = resolve_f32_tied_embeddings(tensors);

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

        let (result, has_tied) = resolve_f32_tied_embeddings(tensors);

        assert!(has_tied);
        assert_eq!(result["lm_head.weight"].0, vec![7.0, 8.0, 9.0]);
    }

    /// The write path's borrowed views must hold what the owned resolution holds, for
    /// every case of the tie decision, and must share the embedding, not copy it.
    #[test]
    fn test_tied_views_equal_owned_resolution() {
        let entry = |v: &[f32]| (v.to_vec(), vec![1, v.len()]);
        let embed = ("model.embed_tokens.weight", entry(&[1.0, 2.0]));
        let other = ("model.norm.weight", entry(&[5.0]));
        let cases = [
            vec![embed.clone(), other.clone()],
            vec![embed.clone(), ("lm_head.weight", entry(&[0.0, -0.0]))],
            vec![embed.clone(), ("lm_head.weight", entry(&[3.0, 4.0]))],
            vec![other.clone(), ("lm_head.weight", entry(&[0.0, 0.0]))],
            vec![other.clone()],
        ];
        let expect_tied = [true, true, false, true, false];

        for (case, tied) in cases.into_iter().zip(expect_tied) {
            let tensors: F32Tensors = case.into_iter().map(|(k, v)| (k.to_string(), v)).collect();
            let (embed_name, has_tied) = tied_embedding_source(&tensors, &BTreeMap::new());
            let view = f32_view(&tensors, embed_name);
            if let Some(name) = embed_name {
                assert_eq!(view["lm_head.weight"].0.as_ptr(), tensors[name].0.as_ptr());
            }

            let (owned, owned_tied) = resolve_f32_tied_embeddings(tensors.clone());
            assert_eq!((has_tied, owned_tied), (tied, tied));
            assert_eq!(view, f32_view(&owned, None));
        }
    }

    /// #8542: with a tie, the raw embedding is the raw lm_head too, and a raw lm_head
    /// without a raw embedding is dropped; without a tie the raw map is unchanged.
    #[test]
    fn test_raw_f16_view_follows_tie_decision() {
        let mut raw: RawF16Tensors = BTreeMap::new();
        raw.insert("lm_head.weight".to_string(), (vec![0, 0], vec![1, 1], true));
        assert_eq!(raw_f16_view(&raw, false)["lm_head.weight"].0, &[0, 0]);
        assert!(raw_f16_view(&raw, true).is_empty());

        raw.insert(
            "model.embed_tokens.weight".to_string(),
            (vec![1, 2], vec![1, 1], false),
        );
        assert_eq!(raw_f16_view(&raw, false)["lm_head.weight"].0, &[0, 0]);
        let tied = raw_f16_view(&raw, true);
        assert_eq!(tied["lm_head.weight"], tied["model.embed_tokens.weight"]);
        assert_eq!(tied["lm_head.weight"].0, &[1, 2]);
    }

    /// Tie resolution as it was before the borrowed views (the map is cloned), with
    /// whether the result was `Cow::Owned`.
    fn old_resolve(tensors: &F32Tensors, raw: &RawF16Tensors) -> (F32Tensors, bool, bool) {
        let raw_lm_head = raw.get("lm_head.weight");
        let has_lm_head = raw_lm_head.is_some() || tensors.contains_key("lm_head.weight");
        let is_zero = match raw_lm_head {
            Some((bytes, _, _)) => {
                let units = bytes.chunks_exact(2);
                let zeros = units.filter(|c| matches!((c[0], c[1]), (0, 0 | 0x80)));
                bytes.is_empty() || zeros.count() * 1000 >= (bytes.len() / 2) * 999
            }
            None => tensors.get("lm_head.weight").is_some_and(|(data, _)| {
                let zeros = data.iter().filter(|&&x| x == 0.0).count();
                data.is_empty() || zeros * 1000 >= data.len() * 999
            }),
        };
        if has_lm_head && !is_zero {
            return (tensors.clone(), false, false);
        }
        let mut result = tensors.clone();
        if let Some(name) = tensors.keys().find(|k| old_is_embed(k)) {
            result.insert("lm_head.weight".to_string(), tensors[name].clone());
        }
        let has_tied = result.contains_key("lm_head.weight");
        (result, has_tied, true)
    }

    fn old_is_embed(k: &str) -> bool {
        k.contains("embed_tokens.weight") || k == "token_embd.weight" || k == "wte.weight"
    }

    /// The raw map as `tie_raw_lm_head` cloned and changed it.
    fn old_tie_raw(tied: &F32Tensors, raw: &RawF16Tensors, owned: bool) -> RawF16Tensors {
        let mut result = raw.clone();
        if owned && tied.keys().any(|k| old_is_embed(k)) {
            match raw.iter().find(|(k, _)| old_is_embed(k)) {
                Some((_, embed)) => result.insert("lm_head.weight".to_string(), embed.clone()),
                None => result.remove("lm_head.weight"),
            };
        }
        result
    }

    /// An f32 entry with the data as bits, to compare NaN and -0.0 too.
    fn f32_entry(name: &str, data: &[f32], shape: &[usize]) -> (String, Vec<u32>, Vec<usize>) {
        let bits = data.iter().map(|x| x.to_bits()).collect();
        (name.to_string(), bits, shape.to_vec())
    }

    /// Every entry of an f32 map in key order.
    fn f32_entries(map: &F32Tensors) -> Vec<(String, Vec<u32>, Vec<usize>)> {
        map.iter()
            .map(|(name, (data, shape))| f32_entry(name, data, shape))
            .collect()
    }

    /// Calls `check` with every combination of embeddings and `lm_head`, each as f32
    /// data, as raw bytes with an empty f32 placeholder, or absent.
    fn for_each_tie_case(check: impl Fn(&F32Tensors, &RawF16Tensors)) {
        let nan = f32::from_bits(0x7FC1_2345);
        let near_zero = |ones: usize| (0..1000).map(|i| f32::from(i < ones)).collect();
        let raw_near_zero = |ones: usize| (0..2000).map(|i| u8::from(i < 2 * ones)).collect();
        let f32_heads: Vec<Vec<f32>> = vec![
            vec![],
            vec![0.0, -0.0],
            vec![nan, -0.0],
            near_zero(1),
            near_zero(2),
        ];
        let raw_heads: Vec<Vec<u8>> = vec![
            vec![],
            vec![0, 0, 0, 0x80],
            vec![1, 0, 0, 0],
            vec![0, 0x7E, 0, 0],
            raw_near_zero(1),
            raw_near_zero(2),
        ];
        let embeds: [&[&str]; 6] = [
            &[],
            &["model.embed_tokens.weight"],
            &["wte.weight"],
            &["token_embd.weight", "wte.weight"],
            &["z.embed_tokens.weight", "token_embd.weight"],
            &["my.wte.weight"], // not an embedding name
        ];
        for names in embeds {
            // Bit `i` of `raw_mask` says that embedding `i` is raw.
            for raw_mask in 0..1_usize << names.len() {
                let mut tensors = F32Tensors::new();
                let mut raw = RawF16Tensors::new();
                tensors.insert("model.norm.weight".to_string(), (vec![5.0], vec![1]));
                for (i, name) in names.iter().enumerate() {
                    let data = if (raw_mask >> i) & 1 == 1 {
                        raw.insert((*name).to_string(), (vec![i as u8, 7], vec![1], i == 0));
                        vec![]
                    } else {
                        vec![nan, -0.0, i as f32]
                    };
                    tensors.insert((*name).to_string(), (data, vec![1, 3]));
                }
                check(&tensors, &raw);
                for head in &f32_heads {
                    let mut tensors = tensors.clone();
                    let entry = (head.clone(), vec![head.len()]);
                    tensors.insert("lm_head.weight".to_string(), entry);
                    check(&tensors, &raw);
                }
                for head in &raw_heads {
                    let (mut tensors, mut raw) = (tensors.clone(), raw.clone());
                    let entry = (head.clone(), vec![head.len() / 2], true);
                    raw.insert("lm_head.weight".to_string(), entry);
                    check(&tensors, &raw); // without the f32 placeholder
                    tensors.insert("lm_head.weight".to_string(), (vec![], vec![2]));
                    check(&tensors, &raw);
                }
            }
        }
    }

    #[test]
    fn test_tied_f32_resolution_equals_cloning_rule() {
        for_each_tie_case(|tensors, raw| {
            let (old, old_tied, _) = old_resolve(tensors, raw);
            let (embed_name, has_tied) = tied_embedding_source(tensors, raw);
            let view = f32_view(tensors, embed_name);
            let new: Vec<_> = view
                .iter()
                .map(|(name, (data, shape))| f32_entry(name, data, shape))
                .collect();
            assert_eq!(new, f32_entries(&old));
            assert_eq!(has_tied, old_tied);

            let (old, old_tied, _) = old_resolve(tensors, &RawF16Tensors::new());
            let (owned, has_tied) = resolve_f32_tied_embeddings(tensors.clone());
            assert_eq!(f32_entries(&owned), f32_entries(&old));
            assert_eq!(has_tied, old_tied);
        });
    }

    /// Includes the cases where the old flag (`Cow::Owned`) is true and the new one
    /// (`embed_name.is_some()`) is false: no embedding in the map.
    #[test]
    fn test_raw_f16_view_equals_cloning_rule() {
        let flags_differ = std::cell::Cell::new(false);
        for_each_tie_case(|tensors, raw| {
            let (tied, _, owned) = old_resolve(tensors, raw);
            let old = old_tie_raw(&tied, raw, owned);
            let (embed_name, _) = tied_embedding_source(tensors, raw);
            let view = raw_f16_view(raw, embed_name.is_some());
            let view = view.iter().map(|(name, (bytes, shape, is_bf16))| {
                ((*name).to_string(), (bytes.to_vec(), shape.to_vec(), *is_bf16))
            });
            assert!(view.eq(old), "{tensors:?} {raw:?}");
            flags_differ.set(flags_differ.get() || owned != embed_name.is_some());
        });
        assert!(flags_differ.get());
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

    /// Every subset of the names that the rule looks at, against the rule that cloned
    /// the map, inserted the embedding and looked for `lm_head.weight` in the result.
    #[test]
    fn test_resolve_tied_raw_equals_cloning_rule() {
        let names = [
            "lm_head.weight",
            "output.weight",
            "model.embed_tokens.weight",
            "token_embd.weight",
            "wte.weight",
            "my.wte.weight", // not an embedding name
        ];
        let entry = |name: &str, t: &GgufRawTensor| {
            (name.to_string(), t.data.clone(), t.shape.clone(), t.dtype)
        };
        for subset in 0..1_usize << names.len() {
            let mut tensors: BTreeMap<String, GgufRawTensor> = BTreeMap::new();
            for (i, name) in names.iter().enumerate().filter(|(i, _)| (subset >> i) & 1 == 1) {
                let (data, shape, dtype) = (vec![i as u8, 0x80], vec![i, 2], i as u32);
                tensors.insert((*name).to_string(), GgufRawTensor { data, shape, dtype });
            }

            let mut old = tensors.clone();
            let mut old_tied = false;
            if !tensors.keys().any(|k| k == "lm_head.weight" || k == "output.weight") {
                if let Some(name) = tensors.keys().find(|k| old_is_embed(k)) {
                    old.insert("lm_head.weight".to_string(), tensors[name].clone());
                }
                old_tied = old.contains_key("lm_head.weight");
            }

            let (view, has_tied) = resolve_tied_embeddings(&tensors);
            let new: Vec<_> = view.iter().map(|(name, t)| entry(name, t)).collect();
            let old: Vec<_> = old.iter().map(|(name, t)| entry(name, t)).collect();
            assert_eq!((new, has_tied), (old, old_tied), "subset {subset:#b}");
        }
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

        let custom =
            build_f32_custom_metadata(&f32_view(&tensors, None), &user_metadata, false, None);

        assert!(custom.contains_key("tensor_shapes"));
        assert!(!custom.contains_key("tied_embeddings"));
        assert!(!custom.contains_key("source_metadata"));
    }

    #[test]
    fn test_build_f32_custom_metadata_with_tied_gh219() {
        let tensors: BTreeMap<String, (Vec<f32>, Vec<usize>)> = BTreeMap::new();
        let user_metadata = UserMetadata::new();

        let custom =
            build_f32_custom_metadata(&f32_view(&tensors, None), &user_metadata, true, None);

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

        let custom =
            build_f32_custom_metadata(&f32_view(&tensors, None), &user_metadata, false, None);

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

        let view = f32_view(&tensors, None);
        let custom = build_f32_custom_metadata(&view, &user_metadata, false, Some(&tok));

        assert!(custom.contains_key("tokenizer.vocabulary"));
    }

    #[test]
    fn test_build_f32_custom_metadata_tensor_shapes_gh219() {
        let mut tensors: BTreeMap<String, (Vec<f32>, Vec<usize>)> = BTreeMap::new();
        tensors.insert("a".to_string(), (vec![1.0, 2.0], vec![2]));
        tensors.insert("b".to_string(), (vec![1.0; 6], vec![2, 3]));
        let user_metadata = UserMetadata::new();

        let custom =
            build_f32_custom_metadata(&f32_view(&tensors, None), &user_metadata, false, None);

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
            // Zeroed pages, with a mark at each end and in the middle.
            let len = shape.iter().product::<usize>();
            let mut data = vec![0.0_f32; len];
            (data[len / 2], data[0], data[len - 1]) = (2.0, 1.0, 3.0);
            let marks = [data[0], data[len / 2], data[len - 1]];
            tensors.insert(
                "model.embed_tokens.weight".to_string(),
                (data, shape.clone()),
            );

            let (result, has_tied) = resolve_f32_tied_embeddings(tensors);
            assert!(has_tied, "FALSIFY-TE-001: should detect tied embeddings");
            let (lm_data, lm_shape) = &result["lm_head.weight"];
            assert_eq!(lm_shape, shape,
                "FALSIFY-TE-001: tied lm_head shape {lm_shape:?} != embedding shape {shape:?}");
            assert_eq!(lm_data.len(), len);
            assert_eq!([lm_data[0], lm_data[len / 2], lm_data[len - 1]], marks);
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

        let (result, _) = resolve_f32_tied_embeddings(tensors);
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
        let (result, has_tied) = resolve_f32_tied_embeddings(tensors);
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

        let (result, has_tied) = resolve_f32_tied_embeddings(tensors);
        assert!(!has_tied, "FALSIFY-TE-004: should NOT be tied when lm_head already exists");
        assert_eq!(result["lm_head.weight"].0, vec![9.0, 8.0],
            "FALSIFY-TE-004: explicit lm_head data was overwritten by embedding");
    }
}
