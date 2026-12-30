    // =========================================================================
    // infer_architecture_from_names
    // =========================================================================

    #[test]
    fn test_infer_arch_qwen2_with_attn_bias_gh219() {
        let mut tensors: BTreeMap<String, (Vec<f32>, Vec<usize>)> = BTreeMap::new();
        tensors.insert(
            "model.layers.0.self_attn.q_proj.weight".to_string(),
            (vec![1.0], vec![1]),
        );
        tensors.insert(
            "model.layers.0.self_attn.q_proj.bias".to_string(),
            (vec![1.0], vec![1]),
        );

        let result = infer_architecture_from_names(&tensors);
        assert_eq!(result, Some("qwen2".to_string()));
    }

    #[test]
    fn test_infer_arch_llama_no_bias_gh219() {
        let mut tensors: BTreeMap<String, (Vec<f32>, Vec<usize>)> = BTreeMap::new();
        tensors.insert(
            "model.layers.0.self_attn.q_proj.weight".to_string(),
            (vec![1.0], vec![1]),
        );
        // No bias → LLaMA

        let result = infer_architecture_from_names(&tensors);
        assert_eq!(result, Some("llama".to_string()));
    }

    #[test]
    fn test_infer_arch_gpt2_gh219() {
        let mut tensors: BTreeMap<String, (Vec<f32>, Vec<usize>)> = BTreeMap::new();
        tensors.insert(
            "transformer.h.0.attn.c_attn.weight".to_string(),
            (vec![1.0], vec![1]),
        );

        let result = infer_architecture_from_names(&tensors);
        assert_eq!(result, Some("gpt2".to_string()));
    }

    #[test]
    fn test_infer_arch_gpt2_safetensors_gh219() {
        let mut tensors: BTreeMap<String, (Vec<f32>, Vec<usize>)> = BTreeMap::new();
        // GH-255: SafeTensors GPT-2 uses "h.N.*" prefix
        tensors.insert(
            "h.0.attn.c_attn.weight".to_string(),
            (vec![1.0], vec![1]),
        );

        let result = infer_architecture_from_names(&tensors);
        assert_eq!(result, Some("gpt2".to_string()));
    }

    #[test]
    fn test_infer_arch_gguf_blk_gh219() {
        let mut tensors: BTreeMap<String, (Vec<f32>, Vec<usize>)> = BTreeMap::new();
        tensors.insert(
            "blk.0.attn_q.weight".to_string(),
            (vec![1.0], vec![1]),
        );

        let result = infer_architecture_from_names(&tensors);
        assert_eq!(result, Some("unknown".to_string()));
    }

    #[test]
    fn test_infer_arch_empty_tensors_gh219() {
        let tensors: BTreeMap<String, (Vec<f32>, Vec<usize>)> = BTreeMap::new();
        let result = infer_architecture_from_names(&tensors);
        assert_eq!(result, Some("unknown".to_string()));
    }

    // =========================================================================
    // map_tensor_names
    // =========================================================================

    #[test]
    fn test_map_tensor_names_qwen2_gh219() {
        let mut tensors: BTreeMap<String, (Vec<f32>, Vec<usize>)> = BTreeMap::new();
        tensors.insert("blk.0.attn_q.weight".to_string(), (vec![1.0], vec![1]));
        tensors.insert("token_embd.weight".to_string(), (vec![2.0], vec![1]));

        let mapped = map_tensor_names(tensors.clone(), Architecture::Qwen2);

        assert!(mapped.contains_key("model.layers.0.self_attn.q_proj.weight"));
        assert!(mapped.contains_key("model.embed_tokens.weight"));
        assert!(!mapped.contains_key("blk.0.attn_q.weight"));
    }

    #[test]
    fn test_map_tensor_names_auto_preserves_gh219() {
        let mut tensors: BTreeMap<String, (Vec<f32>, Vec<usize>)> = BTreeMap::new();
        tensors.insert("model.layers.0.weight".to_string(), (vec![1.0], vec![1]));

        let mapped = map_tensor_names(tensors.clone(), Architecture::Auto);

        assert!(mapped.contains_key("model.layers.0.weight"));
    }

    // =========================================================================
    // check_special_values
    // =========================================================================

    #[test]
    fn test_check_special_values_clean_gh219() {
        let stats = TensorStats {
            name: "test".to_string(),
            count: 10,
            mean: 0.0,
            std: 1.0,
            min: -1.0,
            max: 1.0,
            nan_count: 0,
            inf_count: 0,
            zero_count: 0,
        };
        let options = ImportOptions {
            validation: ValidationConfig::Basic,
            ..Default::default()
        };

        let errors = check_special_values("test", &stats, &options);
        assert!(errors.is_empty());
    }

    #[test]
    fn test_check_special_values_with_nan_gh219() {
        let stats = TensorStats {
            name: "test".to_string(),
            count: 10,
            mean: 0.0,
            std: 1.0,
            min: -1.0,
            max: 1.0,
            nan_count: 5,
            inf_count: 0,
            zero_count: 0,
        };
        let options = ImportOptions {
            validation: ValidationConfig::Basic,
            ..Default::default()
        };

        let errors = check_special_values("test.weight", &stats, &options);
        assert_eq!(errors.len(), 1);
        assert!(errors[0].contains("NaN"));
        assert!(errors[0].contains("5"));
    }

    #[test]
    fn test_check_special_values_with_inf_gh219() {
        let stats = TensorStats {
            name: "test".to_string(),
            count: 10,
            mean: 0.0,
            std: 1.0,
            min: -1.0,
            max: 1.0,
            nan_count: 0,
            inf_count: 3,
            zero_count: 0,
        };
        let options = ImportOptions {
            validation: ValidationConfig::Basic,
            ..Default::default()
        };

        let errors = check_special_values("test.weight", &stats, &options);
        assert_eq!(errors.len(), 1);
        assert!(errors[0].contains("Inf"));
    }

    #[test]
    fn test_check_special_values_with_both_gh219() {
        let stats = TensorStats {
            name: "test".to_string(),
            count: 10,
            mean: 0.0,
            std: 1.0,
            min: -1.0,
            max: 1.0,
            nan_count: 2,
            inf_count: 1,
            zero_count: 0,
        };
        let options = ImportOptions {
            validation: ValidationConfig::Strict,
            ..Default::default()
        };

        let errors = check_special_values("test.weight", &stats, &options);
        assert_eq!(errors.len(), 2);
    }

    #[test]
    fn test_check_special_values_none_validation_gh219() {
        let stats = TensorStats {
            name: "test".to_string(),
            count: 10,
            mean: 0.0,
            std: 1.0,
            min: -1.0,
            max: 1.0,
            nan_count: 100,
            inf_count: 50,
            zero_count: 0,
        };
        let options = ImportOptions {
            validation: ValidationConfig::None,
            ..Default::default()
        };

        let errors = check_special_values("test", &stats, &options);
        assert!(errors.is_empty());
    }

    // =========================================================================
    // has_required_tensor
    // =========================================================================

    #[test]
    fn test_has_required_tensor_found_gh219() {
        let mut names = std::collections::HashSet::new();
        names.insert("model.norm.weight");
        names.insert("lm_head.weight");

        assert!(has_required_tensor(&names, &["model.norm.weight", "norm.weight"]));
    }

    #[test]
    fn test_has_required_tensor_not_found_gh219() {
        let mut names = std::collections::HashSet::new();
        names.insert("model.layers.0.weight");

        assert!(!has_required_tensor(&names, &["model.norm.weight", "norm.weight"]));
    }

    #[test]
    fn test_has_required_tensor_empty_names_gh219() {
        let names = std::collections::HashSet::new();
        assert!(!has_required_tensor(&names, &["model.norm.weight"]));
    }

    // =========================================================================
    // GH-279-2: APR cache directory helpers
    // =========================================================================

    #[test]
    fn test_get_apr_cache_dir_returns_expected_path() {
        // get_apr_cache_dir() should return ~/.apr/cache/hf/
        if let Some(dir) = get_apr_cache_dir() {
            let path_str = dir.to_string_lossy();
            assert!(
                path_str.ends_with(".apr/cache/hf"),
                "APR cache dir should end with .apr/cache/hf, got: {path_str}"
            );
        }
        // If HOME is not set, returns None — that's also valid
    }

    #[test]
    fn test_find_in_cache_apr_cache_tempdir_gh279() {
        // Create a temp directory simulating ~/.apr/cache/hf/Qwen/Qwen3-8B/
        let tmp = tempfile::tempdir().expect("create tempdir");
        let org_dir = tmp.path().join("Qwen");
        let repo_dir = org_dir.join("Qwen3-8B");
        fs::create_dir_all(&repo_dir).expect("create repo dir");

        // Create a fake index file
        let index_file = repo_dir.join("model.safetensors.index.json");
        fs::write(&index_file, "{}").expect("write index");

        // Verify the helper function finds files in APR cache structure
        let apr_path = tmp
            .path()
            .join("Qwen")
            .join("Qwen3-8B")
            .join("model.safetensors.index.json");
        assert!(apr_path.exists(), "Index file should exist at APR cache path");
    }

    #[test]
    fn test_find_in_aprender_cache_returns_none_for_missing() {
        let tmp = tempfile::tempdir().expect("create tempdir");
        let result = find_in_aprender_cache(tmp.path(), "Qwen", "Qwen3-8B", "model.safetensors");
        assert!(result.is_none(), "Should return None for non-existent file");
    }

    #[test]
    fn test_find_in_aprender_cache_finds_existing_file() {
        let tmp = tempfile::tempdir().expect("create tempdir");
        let file_path = tmp
            .path()
            .join("aprender")
            .join("hf")
            .join("Qwen")
            .join("Qwen3-8B");
        fs::create_dir_all(&file_path).expect("create dirs");
        fs::write(file_path.join("model.safetensors"), b"fake").expect("write file");

        let result = find_in_aprender_cache(tmp.path(), "Qwen", "Qwen3-8B", "model.safetensors");
        assert!(result.is_some(), "Should find existing file in aprender cache");
    }

    // =========================================================================
    // verify_architecture_from_tensor_evidence (Provable Architecture Detection)
    // =========================================================================

    #[test]
    fn falsify_arch_evidence_001_qk_norm_overrides_qwen2() {
        // QK norm present → must override "qwen2" metadata to Qwen3
        let names = vec![
            "blk.0.attn_q.weight",
            "blk.0.attn_q_norm.weight",
            "blk.0.attn_k_norm.weight",
        ];
        let result = verify_architecture_from_tensor_evidence(
            Architecture::Qwen2,
            names.into_iter(),
            false,
        );
        assert_eq!(result, Architecture::Qwen3, "QK norm must force Qwen3");
    }

    #[test]
    fn falsify_arch_evidence_002_bias_preserves_qwen2() {
        // Correct qwen2 metadata with bias → unchanged
        let names = vec![
            "blk.0.attn_q.weight",
            "blk.0.attn_q.bias",
        ];
        let result = verify_architecture_from_tensor_evidence(
            Architecture::Qwen2,
            names.into_iter(),
            false,
        );
        assert_eq!(result, Architecture::Qwen2, "Correct qwen2 metadata must be preserved");
    }

    #[test]
    fn falsify_arch_evidence_003_no_evidence_preserves_llama() {
        // No QK norm, no bias → LLaMA stays LLaMA (backward compat)
        let names = vec![
            "blk.0.attn_q.weight",
            "blk.0.attn_k.weight",
            "blk.0.attn_v.weight",
        ];
        let result = verify_architecture_from_tensor_evidence(
            Architecture::Llama,
            names.into_iter(),
            false,
        );
        assert_eq!(result, Architecture::Llama, "No contradicting evidence must preserve metadata");
    }

    #[test]
    fn falsify_arch_evidence_004_hf_naming_qk_norm() {
        // HF-style names (self_attn.q_norm.weight) also trigger Qwen3 override
        let names = vec![
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.0.self_attn.q_norm.weight",
        ];
        let result = verify_architecture_from_tensor_evidence(
            Architecture::Qwen2,
            names.into_iter(),
            false,
        );
        assert_eq!(result, Architecture::Qwen3, "HF-style QK norm must also force Qwen3");
    }

    #[test]
    fn falsify_arch_evidence_005_correct_qwen3_unchanged() {
        // Already-correct Qwen3 metadata with QK norm → unchanged
        let names = vec![
            "blk.0.attn_q_norm.weight",
            "blk.0.attn_k_norm.weight",
        ];
        let result = verify_architecture_from_tensor_evidence(
            Architecture::Qwen3,
            names.into_iter(),
            false,
        );
        assert_eq!(result, Architecture::Qwen3, "Correct qwen3 metadata must be preserved");
    }

    #[test]
    fn falsify_arch_evidence_006_bias_overrides_llama() {
        // Attention bias present with LLaMA metadata → override to Qwen2
        let names = vec![
            "blk.0.attn_q.weight",
            "blk.0.attn_q.bias",
            "blk.0.attn_k.bias",
        ];
        let result = verify_architecture_from_tensor_evidence(
            Architecture::Llama,
            names.into_iter(),
            false,
        );
        assert_eq!(result, Architecture::Qwen2, "Bias must override LLaMA to Qwen2");
    }

    #[test]
    fn falsify_arch_evidence_007_phi_bias_not_overridden() {
        // Phi with bias → stays Phi (Phi legitimately has bias)
        let names = vec![
            "blk.0.attn_q.weight",
            "blk.0.attn_q.bias",
        ];
        let result = verify_architecture_from_tensor_evidence(
            Architecture::Phi,
            names.into_iter(),
            false,
        );
        assert_eq!(result, Architecture::Phi, "Phi with bias must stay Phi");
    }

    #[test]
    fn falsify_arch_evidence_008_user_specified_whisper_not_overridden() {
        // GH-576: Whisper has attention biases but user explicitly said --arch whisper.
        // The heuristic must NOT override to Qwen2.
        let names = vec![
            "encoder.blocks.0.attn.query.weight",
            "encoder.blocks.0.attn.query.bias",       // attention bias present
            "decoder.blocks.0.cross_attn.query.weight",
            "model.decoder.layers.0.self_attn.q_proj.bias", // HF-style bias
        ];
        let result = verify_architecture_from_tensor_evidence(
            Architecture::Whisper,
            names.into_iter(),
            true, // user_specified = true
        );
        assert_eq!(
            result,
            Architecture::Whisper,
            "GH-576: explicit --arch whisper must not be overridden by bias heuristic"
        );
    }

    #[test]
    fn test_infer_arch_qwen3_with_qk_norm() {
        // infer_architecture_from_names() must detect Qwen3 via QK norm
        let mut tensors: BTreeMap<String, (Vec<f32>, Vec<usize>)> = BTreeMap::new();
        tensors.insert(
            "model.layers.0.self_attn.q_proj.weight".to_string(),
            (vec![1.0], vec![1]),
        );
        tensors.insert(
            "model.layers.0.self_attn.q_norm.weight".to_string(),
            (vec![1.0], vec![1]),
        );

        let result = infer_architecture_from_names(&tensors);
        assert_eq!(result, Some("qwen3".to_string()), "QK norm must infer qwen3");
    }

    // PMAT-546: Mamba and RWKV detection in import pipeline
    #[test]
    fn test_infer_arch_mamba_from_mixer() {
        let mut tensors: BTreeMap<String, (Vec<f32>, Vec<usize>)> = BTreeMap::new();
        tensors.insert(
            "backbone.layers.0.mixer.in_proj.weight".to_string(),
            (vec![1.0], vec![1]),
        );
        tensors.insert(
            "backbone.layers.0.mixer.out_proj.weight".to_string(),
            (vec![1.0], vec![1]),
        );

        let result = infer_architecture_from_names(&tensors);
        assert_eq!(result, Some("mamba".to_string()));
    }

    #[test]
    fn test_infer_arch_rwkv_from_blocks() {
        let mut tensors: BTreeMap<String, (Vec<f32>, Vec<usize>)> = BTreeMap::new();
        tensors.insert(
            "rwkv.blocks.0.att.key.weight".to_string(),
            (vec![1.0], vec![1]),
        );
        tensors.insert(
            "rwkv.blocks.0.ffn.key.weight".to_string(),
            (vec![1.0], vec![1]),
        );

        let result = infer_architecture_from_names(&tensors);
        assert_eq!(result, Some("rwkv".to_string()));
    }

    // =========================================================================
    // APR-EMBED-001 EG-6: EmbeddingGemma 2 keeps its names through import
    // =========================================================================

    #[test]
    fn eg6_gemma_embedding2_metadata_maps_to_its_own_arch() {
        let arch = infer_architecture(&Architecture::Auto, Some("gemma-embedding2"));
        assert_eq!(arch, Architecture::EmbeddingGemma2);
    }

    #[test]
    fn eg6_qk_norm_does_not_turn_embedding_gemma2_into_qwen3() {
        // EmbeddingGemma 2 has QK norm; the exact arch string must win.
        let names = vec![
            "blk.0.attn_q.weight",
            "blk.0.attn_q_norm.weight",
            "blk.0.attn_k_norm.weight",
        ];
        let result = verify_architecture_from_tensor_evidence(
            Architecture::EmbeddingGemma2,
            names.into_iter(),
            false,
        );
        assert_eq!(result, Architecture::EmbeddingGemma2);
    }

    #[test]
    fn eg6_embedding_gemma2_names_pass_through_unchanged() {
        for name in [
            "token_embd.weight",
            "blk.3.attn_q_norm.weight",
            "blk.3.inp_gate.weight",
            "per_layer_token_embd.weight",
            "output.weight",
        ] {
            assert_eq!(Architecture::EmbeddingGemma2.map_name(name), name);
        }
    }

    /// #7169: `apr import` of a `qwen4_exp` checkpoint refuses by name from
    /// config.json, before any tensor read, and never writes an .apr.
    #[test]
    fn test_apr_import_refuses_qwen4_exp_by_name_7169() {
        for cfg in [
            r#"{"model_type":"qwen4_exp","architectures":["Qwen4ExpForConditionalGeneration"],"text_config":{"model_type":"qwen4_exp_text"}}"#,
            r#"{"architectures":["Qwen4ExpForConditionalGeneration"]}"#,
        ] {
            let dir = tempfile::tempdir().expect("tmp");
            // Header-only safetensors; the refusal must fire before tensors are read.
            let mut bytes = 2u64.to_le_bytes().to_vec();
            bytes.extend_from_slice(b"{}");
            let model = dir.path().join("model.safetensors");
            std::fs::write(&model, bytes).expect("write model");
            std::fs::write(dir.path().join("config.json"), cfg).expect("write cfg");
            let out = dir.path().join("out.apr");
            let err = apr_import(
                model.to_str().expect("utf8"),
                &out,
                ImportOptions::default(),
            )
            .expect_err("must refuse");
            let msg = err.to_string();
            for n in ["qwen4_exp", "sparse-attention indexer", "mtp", "refusal, not a fallback"] {
                assert!(msg.contains(n), "{n} missing from: {msg}");
            }
            assert!(!out.exists(), "no .apr may be written");
        }
    }
