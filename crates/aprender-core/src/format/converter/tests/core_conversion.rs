
#[cfg(test)]
mod tests_conversion {
    use super::*;
    use crate::format::test_factory::harness::ConversionTestHarness;
    use crate::format::test_factory::PygmyConfig;

    fn create_test_safetensors(path: &Path, tensors: &BTreeMap<String, (Vec<f32>, Vec<usize>)>) {
        save_safetensors(path, tensors).expect("Failed to create test SafeTensors file");
    }

    /// Harness-based: pygmy LLaMA model imports to APR with read-back verification.
    #[test]
    fn test_convert_valid_safetensors() {
        let h = ConversionTestHarness::new()
            .with_safetensors(PygmyConfig::llama_style())
            .import_to_apr(ImportOptions {
                allow_no_config: true,
                ..ImportOptions::default()
            });

        // Verify the output APR has correct tensor data
        h.verify_apr().assert_passed();
    }

    /// Intentionally bad data: invalid LayerNorm mean=11 must fail strict validation.
    /// Uses Architecture::Llama (verified) with strict=true to bypass the unverified-arch
    /// check and reach the LayerNorm tensor validation path.
    #[test]
    fn test_convert_invalid_layernorm_fails_strict() {
        let dir = tempfile::tempdir().expect("tempdir");
        let input = dir.path().join("invalid_ln.safetensors");
        let output = dir.path().join("output.apr");

        let mut tensors = BTreeMap::new();
        tensors.insert(
            "decoder.layer_norm.weight".to_string(),
            (vec![11.0f32; 384], vec![384]),
        );
        create_test_safetensors(&input, &tensors);

        let options = ImportOptions {
            architecture: Architecture::Llama,
            validation: ValidationConfig::Strict,
            strict: true,
            allow_no_config: true,
            ..Default::default()
        };
        let result = apr_import(&input.to_string_lossy(), &output, options);

        assert!(
            result.is_err(),
            "Invalid LayerNorm should fail strict validation"
        );
        let err = result.unwrap_err().to_string();
        assert!(
            err.contains("mean=11")
                || err.contains("LayerNorm")
                || err.contains("outside expected range"),
            "Error should mention LayerNorm issue: {err}"
        );
    }

    /// Intentionally bad data: invalid LayerNorm passes in default (permissive) mode.
    #[test]
    fn test_convert_invalid_layernorm_force_succeeds() {
        let dir = tempfile::tempdir().expect("tempdir");
        let input = dir.path().join("force_ln.safetensors");
        let output = dir.path().join("output.apr");

        let mut tensors = BTreeMap::new();
        tensors.insert(
            "decoder.layer_norm.weight".to_string(),
            (vec![11.0f32; 384], vec![384]),
        );
        create_test_safetensors(&input, &tensors);

        let options = ImportOptions {
            validation: ValidationConfig::Strict,
            allow_no_config: true,
            ..Default::default()
        };
        let result = apr_import(&input.to_string_lossy(), &output, options);

        assert!(
            result.is_ok(),
            "Permissive mode should bypass validation: {:?}",
            result.err()
        );
    }

    /// Intentionally bad data: NaN values must fail validation.
    #[test]
    fn test_convert_nan_fails() {
        let dir = tempfile::tempdir().expect("tempdir");
        let input = dir.path().join("nan.safetensors");
        let output = dir.path().join("output.apr");

        let mut tensors = BTreeMap::new();
        tensors.insert(
            "test.weight".to_string(),
            (vec![1.0, f32::NAN, 3.0], vec![3]),
        );
        create_test_safetensors(&input, &tensors);

        let result = apr_import(
            &input.to_string_lossy(),
            &output,
            ImportOptions {
                allow_no_config: true,
                ..ImportOptions::default()
            },
        );

        assert!(result.is_err(), "NaN should fail validation");
        let err = result.unwrap_err().to_string();
        assert!(err.contains("NaN"), "Error should mention NaN: {err}");
    }

    /// Error path: nonexistent file must produce clear error.
    #[test]
    fn test_convert_nonexistent_file() {
        let dir = tempfile::tempdir().expect("tempdir");
        let nonexistent = dir.path().join("nonexistent_model_abc123.safetensors");
        let output = dir.path().join("out.apr");
        let result = apr_import(
            &nonexistent.to_string_lossy(),
            &output,
            ImportOptions {
                allow_no_config: true,
                ..ImportOptions::default()
            },
        );
        assert!(result.is_err(), "Nonexistent file should fail");
        let err = result.unwrap_err().to_string();
        assert!(
            err.contains("not found") || err.contains("No such file"),
            "Error should mention file not found: {err}"
        );
    }

    /// Error path: unsupported format (.gguf stub) must fail.
    #[test]
    fn test_convert_unsupported_format() {
        let dir = tempfile::tempdir().expect("tempdir");
        let input = dir.path().join("bad.gguf");
        let output = dir.path().join("out.apr");
        fs::write(&input, b"test").expect("Failed to create test file");

        let result = apr_import(
            &input.to_string_lossy(),
            &output,
            ImportOptions {
                allow_no_config: true,
                ..ImportOptions::default()
            },
        );
        assert!(result.is_err(), "Unsupported format should fail");
        let err = result.unwrap_err().to_string();
        assert!(
            err.contains("GGUF") || err.contains("not yet"),
            "Error should mention unsupported: {err}"
        );
    }

    /// GH-577: Whisper name mapping strips model.* prefix for whisper-apr.
    #[test]
    fn test_name_mapping_whisper() {
        use crate::format::v2::AprV2Reader;

        let dir = tempfile::tempdir().expect("tempdir");
        let input = dir.path().join("whisper.safetensors");
        let output = dir.path().join("whisper.apr");

        let mut tensors = BTreeMap::new();
        tensors.insert(
            "model.encoder.conv1.weight".to_string(),
            (vec![0.01f32; 100], vec![10, 10]),
        );
        tensors.insert(
            "model.decoder.layer_norm.weight".to_string(),
            (vec![1.0f32; 384], vec![384]),
        );
        create_test_safetensors(&input, &tensors);

        let options = ImportOptions {
            architecture: Architecture::Whisper,
            allow_no_config: true,
            ..Default::default()
        };
        let result = apr_import(&input.to_string_lossy(), &output, options);
        assert!(
            result.is_ok(),
            "Whisper mapping should work in permissive mode: {:?}",
            result.err()
        );

        // GH-577: Verify model. prefix is STRIPPED for whisper-apr compatibility.
        // whisper-apr's load_from_apr() expects encoder.* / decoder.* without model. prefix.
        let data = fs::read(&output).expect("Failed to read output");
        let reader = AprV2Reader::from_bytes(&data).expect("Failed to parse APR");
        let tensor_names = reader.tensor_names();

        assert!(
            tensor_names.contains(&"encoder.conv1.weight"),
            "GH-577: should strip 'model.' prefix for whisper-apr, got: {:?}",
            tensor_names
        );
        assert!(
            tensor_names.contains(&"decoder.layer_norm.weight"),
            "GH-577: should strip 'model.' prefix for whisper-apr, got: {:?}",
            tensor_names
        );
    }
}

#[cfg(test)]
mod tests_tensor_stats {
    use super::*;

    #[test]
    fn test_compute_stats_basic() {
        let data = vec![1.0f32, 2.0, 3.0, 4.0, 5.0];
        let stats = compute_tensor_stats("test", &data);

        assert_eq!(stats.count, 5);
        assert!((stats.mean - 3.0).abs() < 0.001, "Mean should be 3.0");
        assert_eq!(stats.min, 1.0);
        assert_eq!(stats.max, 5.0);
        assert_eq!(stats.nan_count, 0);
        assert_eq!(stats.inf_count, 0);
    }

    #[test]
    fn test_compute_stats_with_nan() {
        let data = vec![1.0f32, f32::NAN, 3.0];
        let stats = compute_tensor_stats("test", &data);

        assert_eq!(stats.nan_count, 1);
        assert_eq!(stats.count, 3);
        // Mean computed from valid values only
        assert!(
            (stats.mean - 2.0).abs() < 0.001,
            "Mean should be 2.0 (from valid values)"
        );
    }

    #[test]
    fn test_compute_stats_with_inf() {
        let data = vec![1.0f32, f32::INFINITY, f32::NEG_INFINITY, 3.0];
        let stats = compute_tensor_stats("test", &data);

        assert_eq!(stats.inf_count, 2);
        assert!(
            (stats.mean - 2.0).abs() < 0.001,
            "Mean should be 2.0 (from valid values)"
        );
    }

    #[test]
    fn test_compute_stats_empty() {
        let data: Vec<f32> = vec![];
        let stats = compute_tensor_stats("test", &data);

        assert_eq!(stats.count, 0);
        assert_eq!(stats.mean, 0.0);
        assert_eq!(stats.std, 0.0);
    }

    #[test]
    fn test_compute_stats_all_zeros() {
        let data = vec![0.0f32; 100];
        let stats = compute_tensor_stats("test", &data);

        assert_eq!(stats.zero_count, 100);
        assert_eq!(stats.mean, 0.0);
    }
}

#[cfg(test)]
mod tests_quantization {
    use super::*;

    #[test]
    fn test_quantize_int8_basic() {
        let data = vec![1.0f32, -1.0, 0.5, -0.5, 0.0];
        let quantized = quantize_int8(&data);

        assert_eq!(quantized.len(), data.len());
        // Values should be close but not exact due to quantization
        for (orig, quant) in data.iter().zip(quantized.iter()) {
            assert!((orig - quant).abs() < 0.02, "Quantization error too large");
        }
    }

    #[test]
    fn test_quantize_int8_preserves_zeros() {
        let data = vec![0.0f32; 10];
        let quantized = quantize_int8(&data);
        assert!(
            quantized.iter().all(|&v| v == 0.0),
            "Zeros should remain zeros"
        );
    }

    #[test]
    fn test_quantize_int8_empty() {
        let data: Vec<f32> = vec![];
        let quantized = quantize_int8(&data);
        assert!(quantized.is_empty());
    }

    #[test]
    fn test_quantize_int4_basic() {
        let data = vec![1.0f32, -1.0, 0.5, -0.5, 0.0];
        let quantized = quantize_int4(&data);

        assert_eq!(quantized.len(), data.len());
        // Int4 has more error than int8
        for (orig, quant) in data.iter().zip(quantized.iter()) {
            assert!(
                (orig - quant).abs() < 0.2,
                "Int4 quantization error too large"
            );
        }
    }

    #[test]
    fn test_quantize_fp16_basic() {
        let data = vec![1.0f32, -1.0, 0.5, -0.5, 0.0, 0.123456789];
        let quantized = quantize_fp16(&data);

        assert_eq!(quantized.len(), data.len());
        // FP16 should have minimal error for simple values
        assert_eq!(quantized[0], 1.0);
        assert_eq!(quantized[1], -1.0);
        assert_eq!(quantized[4], 0.0);
    }

    #[test]
    fn test_quantize_tensors_int8() {
        let mut tensors = BTreeMap::new();
        tensors.insert("test".to_string(), (vec![1.0f32, -1.0, 0.5], vec![3]));

        let native = NativeF32Tensors::new(tensors);
        let result = quantize_tensors(&native, &QuantizationType::Int8).unwrap();
        let result = result.as_ref();

        assert_eq!(result.len(), 1);
        assert!(result.contains_key("test"));
        let (data, shape) = result.get("test").unwrap();
        assert_eq!(shape, &vec![3]);
        assert_eq!(data.len(), 3);
    }

    #[test]
    fn valid_vocab_2d_accepts_hf_and_gguf_transposed_rejects_mismatch_g6() {
        use super::super::super::import::valid_vocab_2d;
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
        use super::super::super::import::validate_import_vocab_lm_head;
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

    #[test]
    fn apr_import_raw_gguf_refuses_truncated_output_and_oversized_tokenizer_g6() {
        use crate::format::gguf::{export_tensors_to_gguf, GgmlType, GgufTensor, GgufValue};

        let make_gguf = |path: &Path, out_vocab: u64, n_toks: usize| {
            let h = 16u64;
            let inter = 32u64;
            let t = |name: &str, shape: Vec<u64>, val: f32| -> GgufTensor {
                let n: usize = shape.iter().product::<u64>() as usize;
                let data: Vec<u8> = vec![val; n].into_iter().flat_map(f32::to_le_bytes).collect();
                GgufTensor { name: name.into(), shape, dtype: GgmlType::F32, data }
            };
            let tensors = vec![
                t("token_embd.weight", vec![h, 32], 0.05),
                t("output.weight", vec![h, out_vocab], 0.03),
                t("output_norm.weight", vec![h], 1.0),
                t("blk.0.attn_norm.weight", vec![h], 1.0),
                t("blk.0.attn_q.weight", vec![h, h], 0.02),
                t("blk.0.attn_k.weight", vec![h, h], 0.02),
                t("blk.0.attn_v.weight", vec![h, h], 0.02),
                t("blk.0.attn_output.weight", vec![h, h], 0.02),
                t("blk.0.ffn_norm.weight", vec![h], 1.0),
                t("blk.0.ffn_gate.weight", vec![h, inter], 0.02),
                t("blk.0.ffn_up.weight", vec![h, inter], 0.02),
                t("blk.0.ffn_down.weight", vec![inter, h], 0.02),
            ];
            let toks: Vec<String> = (0..n_toks).map(|i| format!("t{i}")).collect();
            let meta = vec![
                ("general.architecture".into(), GgufValue::String("llama".into())),
                ("llama.embedding_length".into(), GgufValue::Uint32(h as u32)),
                ("llama.block_count".into(), GgufValue::Uint32(1)),
                ("llama.attention.head_count".into(), GgufValue::Uint32(2)),
                ("llama.attention.head_count_kv".into(), GgufValue::Uint32(2)),
                ("llama.feed_forward_length".into(), GgufValue::Uint32(inter as u32)),
                ("llama.context_length".into(), GgufValue::Uint32(64)),
                ("tokenizer.ggml.model".into(), GgufValue::String("llama".into())),
                ("tokenizer.ggml.tokens".into(), GgufValue::ArrayString(toks)),
            ];
            let mut f = std::fs::File::create(path).expect("create gguf");
            export_tensors_to_gguf(&mut f, &tensors, &meta).expect("write gguf");
        };

        let dir = tempfile::tempdir().expect("tempdir");
        let trunc_gguf = dir.path().join("trunc.gguf");
        let trunc_apr = dir.path().join("trunc.apr");
        make_gguf(&trunc_gguf, 8, 24);
        let err = apr_import(&trunc_gguf.to_string_lossy(), &trunc_apr, ImportOptions::default())
            .expect_err("raw GGUF truncated output.weight must fail before writing APR");
        assert!(!trunc_apr.exists(), "refused raw GGUF import must not write APR: {err}");

        let oob_gguf = dir.path().join("oob.gguf");
        let oob_apr = dir.path().join("oob.apr");
        make_gguf(&oob_gguf, 32, 40);
        let err = apr_import(&oob_gguf.to_string_lossy(), &oob_apr, ImportOptions::default())
            .expect_err("raw GGUF oversized tokenizer (40 > 32) must fail before writing APR");
        assert!(!oob_apr.exists(), "refused raw GGUF import must not write APR: {err}");
    }

    #[test]
    fn apr_import_sharded_safetensors_refuses_truncated_lm_head_g6() {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut s0 = BTreeMap::new();
        s0.insert("model.embed_tokens.weight".into(), (vec![0.05f32; 32 * 16], vec![32, 16]));
        save_safetensors(&dir.path().join("shard-0.safetensors"), &s0).expect("write shard-0");

        let mut s1 = BTreeMap::new();
        s1.insert("lm_head.weight".into(), (vec![0.03f32; 16 * 16], vec![16, 16]));
        s1.insert("model.norm.weight".into(), (vec![1.0f32; 16], vec![16]));
        save_safetensors(&dir.path().join("shard-1.safetensors"), &s1).expect("write shard-1");

        let idx = r#"{
            "weight_map": {
                "model.embed_tokens.weight": "shard-0.safetensors",
                "lm_head.weight": "shard-1.safetensors",
                "model.norm.weight": "shard-1.safetensors"
            }
        }"#;
        let idx_path = dir.path().join("model.safetensors.index.json");
        std::fs::write(&idx_path, idx).expect("write index");
        std::fs::write(
            dir.path().join("config.json"),
            r#"{"model_type":"qwen2","vocab_size":32,"hidden_size":16}"#,
        )
        .expect("write config");
        let vocab_obj: Vec<String> = (0..24).map(|i| format!("\"t{i}\":{i}")).collect();
        std::fs::write(
            dir.path().join("tokenizer.json"),
            format!(r#"{{"model":{{"type":"BPE","vocab":{{{}}},"merges":[]}}}}"#, vocab_obj.join(",")),
        )
        .expect("write tokenizer");

        let out_apr = dir.path().join("sharded.apr");
        let err = apr_import(&idx_path.to_string_lossy(), &out_apr, ImportOptions::default())
            .expect_err("sharded SafeTensors truncated lm_head.weight [16,16] must fail closed");
        let msg = err.to_string();
        assert!(msg.contains("mismatches") || msg.contains("!="), "{msg}");
        assert!(!out_apr.exists(), "refused sharded import must not create output APR");
    }
}
