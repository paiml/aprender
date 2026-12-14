
#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    // =========================================================================
    // infer_embedding_dims
    // =========================================================================

    #[test]
    fn test_infer_embedding_dims_hf_order_gh219() {
        let mut tensors: BTreeMap<String, (Vec<f32>, Vec<usize>)> = BTreeMap::new();
        tensors.insert(
            "model.embed_tokens.weight".to_string(),
            (vec![0.0; 32000 * 4096], vec![32000, 4096]),
        );

        let result = infer_embedding_dims(&tensors);
        assert_eq!(result, Some((32000, 4096)));
    }

    #[test]
    fn test_infer_embedding_dims_gguf_order_gh219() {
        let mut tensors: BTreeMap<String, (Vec<f32>, Vec<usize>)> = BTreeMap::new();
        // GGUF: [hidden_size, vocab_size] — smaller first
        tensors.insert(
            "token_embd.weight".to_string(),
            (vec![0.0; 4096 * 32000], vec![4096, 32000]),
        );

        let result = infer_embedding_dims(&tensors);
        assert_eq!(result, Some((32000, 4096)));
    }

    #[test]
    fn test_infer_embedding_dims_wte_gh219() {
        let mut tensors: BTreeMap<String, (Vec<f32>, Vec<usize>)> = BTreeMap::new();
        tensors.insert(
            "wte.weight".to_string(),
            (vec![0.0; 50257 * 768], vec![50257, 768]),
        );

        let result = infer_embedding_dims(&tensors);
        assert_eq!(result, Some((50257, 768)));
    }

    #[test]
    fn test_infer_embedding_dims_no_embedding_gh219() {
        let mut tensors: BTreeMap<String, (Vec<f32>, Vec<usize>)> = BTreeMap::new();
        tensors.insert(
            "model.layers.0.weight".to_string(),
            (vec![0.0; 4], vec![2, 2]),
        );

        assert_eq!(infer_embedding_dims(&tensors), None);
    }

    #[test]
    fn test_infer_embedding_dims_1d_embedding_gh219() {
        let mut tensors: BTreeMap<String, (Vec<f32>, Vec<usize>)> = BTreeMap::new();
        tensors.insert(
            "model.embed_tokens.weight".to_string(),
            (vec![0.0; 100], vec![100]),
        );

        assert_eq!(infer_embedding_dims(&tensors), None);
    }

    // =========================================================================
    // count_transformer_layers
    // =========================================================================

    #[test]
    fn test_count_transformer_layers_hf_gh219() {
        let mut tensors: BTreeMap<String, (Vec<f32>, Vec<usize>)> = BTreeMap::new();
        for i in 0..4 {
            tensors.insert(
                format!("model.layers.{i}.self_attn.q_proj.weight"),
                (vec![1.0], vec![1]),
            );
        }

        assert_eq!(count_transformer_layers(&tensors), 4);
    }

    #[test]
    fn test_count_transformer_layers_gguf_gh219() {
        let mut tensors: BTreeMap<String, (Vec<f32>, Vec<usize>)> = BTreeMap::new();
        for i in 0..8 {
            tensors.insert(
                format!("blk.{i}.attn_q.weight"),
                (vec![1.0], vec![1]),
            );
        }

        assert_eq!(count_transformer_layers(&tensors), 8);
    }

    #[test]
    fn test_count_transformer_layers_gpt2_gh219() {
        let mut tensors: BTreeMap<String, (Vec<f32>, Vec<usize>)> = BTreeMap::new();
        for i in 0..12 {
            tensors.insert(
                format!("h.{i}.attn.c_attn.weight"),
                (vec![1.0], vec![1]),
            );
        }

        assert_eq!(count_transformer_layers(&tensors), 12);
    }

    #[test]
    fn test_count_transformer_layers_empty_gh219() {
        let tensors: BTreeMap<String, (Vec<f32>, Vec<usize>)> = BTreeMap::new();
        assert_eq!(count_transformer_layers(&tensors), 0);
    }

    #[test]
    fn test_count_transformer_layers_no_layer_tensors_gh219() {
        let mut tensors: BTreeMap<String, (Vec<f32>, Vec<usize>)> = BTreeMap::new();
        tensors.insert("model.embed_tokens.weight".to_string(), (vec![1.0], vec![1]));
        tensors.insert("model.norm.weight".to_string(), (vec![1.0], vec![1]));

        assert_eq!(count_transformer_layers(&tensors), 0);
    }

    // =========================================================================
    // find_projection_dim
    // =========================================================================

    #[test]
    fn test_find_projection_dim_found_gh219() {
        let mut tensors: BTreeMap<String, (Vec<f32>, Vec<usize>)> = BTreeMap::new();
        tensors.insert(
            "model.layers.0.self_attn.q_proj.weight".to_string(),
            (vec![0.0; 4096 * 4096], vec![4096, 4096]),
        );

        let result = find_projection_dim(&tensors, &["q_proj"]);
        assert_eq!(result, Some(4096));
    }

    #[test]
    fn test_find_projection_dim_rectangular_gh219() {
        let mut tensors: BTreeMap<String, (Vec<f32>, Vec<usize>)> = BTreeMap::new();
        // GQA: k_proj has smaller output dim
        tensors.insert(
            "model.layers.0.self_attn.k_proj.weight".to_string(),
            (vec![0.0; 1024 * 4096], vec![1024, 4096]),
        );

        let result = find_projection_dim(&tensors, &["k_proj"]);
        assert_eq!(result, Some(1024));
    }

    #[test]
    fn test_find_projection_dim_not_found_gh219() {
        let mut tensors: BTreeMap<String, (Vec<f32>, Vec<usize>)> = BTreeMap::new();
        tensors.insert("model.norm.weight".to_string(), (vec![1.0], vec![1]));

        assert_eq!(find_projection_dim(&tensors, &["q_proj"]), None);
    }

    #[test]
    fn test_find_projection_dim_1d_tensor_gh219() {
        let mut tensors: BTreeMap<String, (Vec<f32>, Vec<usize>)> = BTreeMap::new();
        tensors.insert(
            "model.layers.0.self_attn.q_proj.bias".to_string(),
            (vec![0.0; 4096], vec![4096]),
        );

        // 1D tensor should return None
        assert_eq!(find_projection_dim(&tensors, &["q_proj"]), None);
    }

    // =========================================================================
    // infer_gqa_heads / infer_mha_heads / infer_head_counts
    // =========================================================================

    #[test]
    fn test_infer_gqa_heads_qwen2_gh219() {
        // HEAD_DIMS tries [64,128,96,80]; 4096/64=64 heads, 512/64=8 kv heads
        let (n_heads, n_kv) = infer_gqa_heads(4096, 512);
        assert_eq!(n_heads, Some(64));
        assert_eq!(n_kv, Some(8));
    }

    #[test]
    fn test_infer_gqa_heads_llama3_gh219() {
        // HEAD_DIMS tries 64 first: 4096/64=64 heads, 1024/64=16 kv heads
        let (n_heads, n_kv) = infer_gqa_heads(4096, 1024);
        assert_eq!(n_heads, Some(64));
        assert_eq!(n_kv, Some(16));
    }

    #[test]
    fn test_infer_gqa_heads_no_match_gh219() {
        // Dimensions don't match any common head_dim
        let (n_heads, n_kv) = infer_gqa_heads(1000, 500);
        assert_eq!(n_heads, None);
        assert_eq!(n_kv, None);
    }

    #[test]
    fn test_infer_mha_heads_4096_gh219() {
        // HEAD_DIMS tries 64 first: 4096/64 = 64 heads
        let (n_heads, n_kv) = infer_mha_heads(4096);
        assert_eq!(n_heads, Some(64));
        assert_eq!(n_kv, Some(64));
    }

    #[test]
    fn test_infer_mha_heads_768_gh219() {
        // 768 / 64 = 12 heads (GPT-2 small)
        let (n_heads, n_kv) = infer_mha_heads(768);
        assert_eq!(n_heads, Some(12));
        assert_eq!(n_kv, Some(12));
    }

    #[test]
    fn test_infer_mha_heads_no_match_gh219() {
        // 100 doesn't divide evenly by any HEAD_DIM
        let (n_heads, n_kv) = infer_mha_heads(100);
        assert_eq!(n_heads, None);
        assert_eq!(n_kv, None);
    }

    #[test]
    fn test_infer_head_counts_gqa_gh219() {
        // GQA: kv < q → dispatches to infer_gqa_heads (head_dim=64 tried first)
        let (n_heads, n_kv) = infer_head_counts(Some(4096), Some(512), 4096);
        assert_eq!(n_heads, Some(64));
        assert_eq!(n_kv, Some(8));
    }

    #[test]
    fn test_infer_head_counts_mha_gh219() {
        // MHA: q == hidden_size → dispatches to infer_mha_heads (head_dim=64 first)
        let (n_heads, n_kv) = infer_head_counts(Some(4096), Some(4096), 4096);
        assert_eq!(n_heads, Some(64));
        assert_eq!(n_kv, Some(64));
    }

    #[test]
    fn test_infer_head_counts_no_q_dim_gh219() {
        let (n_heads, n_kv) = infer_head_counts(None, Some(512), 4096);
        assert_eq!(n_heads, None);
        assert_eq!(n_kv, None);
    }

    // =========================================================================
    // infer_intermediate_size_from_tensors
    // =========================================================================

    #[test]
    fn test_infer_intermediate_size_gate_proj_gh219() {
        let mut tensors: BTreeMap<String, (Vec<f32>, Vec<usize>)> = BTreeMap::new();
        tensors.insert(
            "model.layers.0.mlp.gate_proj.weight".to_string(),
            (vec![0.0; 4096 * 11008], vec![11008, 4096]),
        );

        let result = infer_intermediate_size_from_tensors(&tensors);
        assert_eq!(result, Some(11008));
    }

    #[test]
    fn test_infer_intermediate_size_ffn_gate_gh219() {
        let mut tensors: BTreeMap<String, (Vec<f32>, Vec<usize>)> = BTreeMap::new();
        tensors.insert(
            "blk.0.ffn_gate.weight".to_string(),
            (vec![0.0; 4096 * 11008], vec![4096, 11008]),
        );

        let result = infer_intermediate_size_from_tensors(&tensors);
        assert_eq!(result, Some(11008));
    }

    #[test]
    fn test_infer_intermediate_size_not_found_gh219() {
        let mut tensors: BTreeMap<String, (Vec<f32>, Vec<usize>)> = BTreeMap::new();
        tensors.insert("model.norm.weight".to_string(), (vec![1.0], vec![1]));

        assert_eq!(infer_intermediate_size_from_tensors(&tensors), None);
    }

    #[test]
    fn valid_vocab_2d_accepts_hf_and_gguf_transposed_rejects_mismatch_g6() {
        assert!(valid_vocab_2d(&[32, 16], 32, 16));
        assert!(valid_vocab_2d(&[16, 32], 32, 16));
        assert!(valid_vocab_2d(&[16, 32], 0, 16));
        assert!(!valid_vocab_2d(&[32, 32], 32, 16));
        assert!(!valid_vocab_2d(&[16, 16], 32, 16));
        assert!(!valid_vocab_2d(&[0, 16], 32, 16));
        assert!(!valid_vocab_2d(&[32], 32, 16));
    }

    #[test]
    fn validate_import_vocab_lm_head_gguf_transposed_and_mismatch_g6() {
        let mut tensors = BTreeMap::new();
        tensors.insert("token_embd.weight".to_string(), (vec![], vec![16, 32]));
        tensors.insert("output.weight".to_string(), (vec![], vec![16, 32]));
        let tok_ok = GgufTokenizer {
            vocabulary: (0..24).map(|i| format!("t{i}")).collect(),
            ..Default::default()
        };
        validate_import_vocab_lm_head(&tensors, 32, 16, Some(&tok_ok))
            .expect("GGUF [hidden, vocab] with padded vocab 32 >= tok 24 must pass");
        validate_import_vocab_lm_head(&tensors, 0, 16, Some(&tok_ok))
            .expect("GGUF [hidden, vocab] with inferred vocab_size=0 must use vocab=32");

        let tok_oob = GgufTokenizer {
            vocabulary: (0..40).map(|i| format!("t{i}")).collect(),
            ..Default::default()
        };
        let err = validate_import_vocab_lm_head(&tensors, 32, 16, Some(&tok_oob))
            .expect_err("tokenizer 40 > vocab 32 must refuse");
        assert!(err.to_string().contains("exceeds lm_head vocab"), "{err}");

        let mut mismatch = tensors.clone();
        mismatch.insert("output.weight".to_string(), (vec![], vec![16, 20]));
        let err = validate_import_vocab_lm_head(&mismatch, 32, 16, Some(&tok_ok))
            .expect_err("truncated GGUF output.weight must refuse");
        assert!(err.to_string().contains("mismatches"), "{err}");

        let mut orient_mismatch = tensors;
        orient_mismatch.insert("token_embd.weight".to_string(), (vec![], vec![32, 16]));
        let err = validate_import_vocab_lm_head(&orient_mismatch, 32, 16, Some(&tok_ok))
            .expect_err("embed [32,16] vs head [16,32] must refuse");
        assert!(err.to_string().contains("!="), "{err}");
    }

    include!("import_tests_infer_arch.rs");
}
