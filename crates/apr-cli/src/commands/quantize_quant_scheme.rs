#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use tempfile::NamedTempFile;

    #[test]
    fn test_quant_scheme_parse_int8() {
        let scheme: QuantScheme = "int8".parse().expect("parse int8");
        assert!(matches!(scheme, QuantScheme::Int8));
    }

    #[test]
    fn test_quant_scheme_parse_int4() {
        let scheme: QuantScheme = "int4".parse().expect("parse int4");
        assert!(matches!(scheme, QuantScheme::Int4));
    }

    #[test]
    fn test_quant_scheme_parse_fp16() {
        let scheme: QuantScheme = "fp16".parse().expect("parse fp16");
        assert!(matches!(scheme, QuantScheme::Fp16));
    }

    #[test]
    fn test_quant_scheme_parse_q4k() {
        let scheme: QuantScheme = "q4k".parse().expect("parse q4k");
        assert!(matches!(scheme, QuantScheme::Q4K));
    }

    #[test]
    fn test_quant_scheme_parse_q5k_and_q6k() {
        for s in ["q5k", "q5_k", "q5_k_m", "Q5_K_M"] {
            let scheme: QuantScheme = s.parse().expect("parse q5k");
            assert!(matches!(scheme, QuantScheme::Q5K));
            assert!(matches!(
                QuantizationType::from(scheme),
                QuantizationType::Q5K
            ));
        }
        for s in ["q6k", "q6_k", "Q6_K"] {
            let scheme: QuantScheme = s.parse().expect("parse q6k");
            assert!(matches!(scheme, QuantScheme::Q6K));
            assert!(matches!(
                QuantizationType::from(scheme),
                QuantizationType::Q6K
            ));
        }
    }

    #[test]
    fn test_estimate_memory_q5k_and_q6k() {
        let (input5, output5, ratio5) = estimate_memory(32_000_000, QuantScheme::Q5K);
        assert_eq!(input5, 32_000_000);
        assert_eq!(output5, 5_500_000); // 5.5 / 32
        assert!((ratio5 - (32.0 / 5.5)).abs() < 0.01);

        let (input6, output6, ratio6) = estimate_memory(32_000_000, QuantScheme::Q6K);
        assert_eq!(input6, 32_000_000);
        assert_eq!(output6, 6_562_500); // 6.5625 / 32
        assert!((ratio6 - (32.0 / 6.5625)).abs() < 0.01);
    }

    #[test]
    fn test_q5k_and_q6k_real_apr_and_gguf_roundtrip_fidelity() {
        use aprender::format::gguf::GgufReader;
        use aprender::format::v2::AprV2Reader;
        use aprender::format::AprV2DequantExt;
        use aprender::serialization::safetensors::save_safetensors;
        use std::collections::BTreeMap;

        let dir = std::env::temp_dir().join(format!("apr-q5k-q6k-rt-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("mkdir");
        let src = dir.join("model.safetensors");

        let rows = 8usize;
        let cols = 256usize;
        let orig_weights: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32) * 0.7).sin() * 0.5)
            .collect();
        let mut tensors: BTreeMap<String, (Vec<f32>, Vec<usize>)> = BTreeMap::new();
        tensors.insert(
            "model.layers.0.mlp.down_proj.weight".to_string(),
            (orig_weights.clone(), vec![rows, cols]),
        );
        save_safetensors(&src, &tensors).expect("write safetensors");

        // 1. Real APR quantization roundtrip for Q5K and Q6K (verifying TensorDType + fidelity)
        for (scheme_str, expected_dtype) in [
            ("q5_k_m", aprender::format::v2::TensorDType::Q5K),
            ("q6_k", aprender::format::v2::TensorDType::Q6K),
        ] {
            let out_apr = dir.join(format!("out-{scheme_str}.apr"));
            run(
                &src,
                scheme_str,
                Some(&out_apr),
                Some("apr"),
                None,
                false,
                true,
                true,
            )
            .expect("apr quantize must succeed");

            let bytes = std::fs::read(&out_apr).expect("read apr");
            let reader = AprV2Reader::from_bytes(&bytes).expect("parse apr");
            let entry = reader
                .get_tensor("model.layers.0.mlp.down_proj.weight")
                .expect("tensor present");
            assert_eq!(entry.dtype, expected_dtype);

            let restored = reader
                .get_tensor_as_f32("model.layers.0.mlp.down_proj.weight")
                .expect("dequantize back to f32");
            assert_eq!(restored.len(), orig_weights.len());
            let max_err = orig_weights
                .iter()
                .zip(restored.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err < 0.05,
                "{scheme_str} APR roundtrip max_err={max_err} exceeds 0.05"
            );
        }

        // 2. Real GGUF quantization roundtrip for Q5K (ggml type 13) and Q6K (ggml type 14)
        for (scheme_str, expected_ggml_id) in [("q5k", 13u32), ("q6k", 14u32)] {
            let out_gguf = dir.join(format!("out-{scheme_str}.gguf"));
            run(
                &src,
                scheme_str,
                Some(&out_gguf),
                Some("gguf"),
                None,
                false,
                true,
                true,
            )
            .expect("gguf quantize must succeed");
            let reader = GgufReader::from_file(&out_gguf).expect("parse gguf");
            let info = reader
                .tensors
                .iter()
                .find(|t| t.name == "blk.0.ffn_down.weight")
                .expect("gguf tensor present");
            assert_eq!(info.dtype, expected_ggml_id);
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_quant_scheme_parse_aliases() {
        assert!("i8".parse::<QuantScheme>().is_ok());
        assert!("i4".parse::<QuantScheme>().is_ok());
        assert!("q8_0".parse::<QuantScheme>().is_ok());
        assert!("q4_0".parse::<QuantScheme>().is_ok());
        assert!("f16".parse::<QuantScheme>().is_ok());
        assert!("half".parse::<QuantScheme>().is_ok());
        assert!("q4_k".parse::<QuantScheme>().is_ok());
        assert!("q4_k_m".parse::<QuantScheme>().is_ok());
    }

    #[test]
    fn test_quant_scheme_parse_unknown() {
        assert!("unknown".parse::<QuantScheme>().is_err());
    }

    #[test]
    fn test_quant_scheme_to_quant_type() {
        assert!(matches!(
            QuantizationType::from(QuantScheme::Int8),
            QuantizationType::Int8
        ));
        assert!(matches!(
            QuantizationType::from(QuantScheme::Q4K),
            QuantizationType::Q4K
        ));
    }

    #[test]
    fn test_estimate_memory_int4() {
        let (input, output, ratio) = estimate_memory(1_000_000, QuantScheme::Int4);
        assert_eq!(input, 1_000_000);
        assert_eq!(output, 125_000); // 4/32 = 0.125
        assert!((ratio - 8.0).abs() < 0.01);
    }

    #[test]
    fn test_estimate_memory_fp16() {
        let (_, output, ratio) = estimate_memory(1_000_000, QuantScheme::Fp16);
        assert_eq!(output, 500_000); // 16/32 = 0.5
        assert!((ratio - 2.0).abs() < 0.01);
    }

    #[test]
    fn test_run_file_not_found() {
        let result = run(
            Path::new("/nonexistent/model.apr"),
            "int4",
            Some(Path::new("/tmp/output.apr")),
            None,
            None,
            false,
            false,
            false,
        );
        assert!(result.is_err());
        assert!(matches!(result, Err(CliError::FileNotFound(_))));
    }

    #[test]
    fn test_run_unknown_scheme() {
        let input = NamedTempFile::with_suffix(".apr").expect("create temp file");
        let result = run(
            input.path(),
            "bad_scheme",
            Some(Path::new("/tmp/output.apr")),
            None,
            None,
            false,
            false,
            false,
        );
        assert!(result.is_err());
        match result {
            Err(CliError::ValidationFailed(msg)) => {
                assert!(msg.contains("Unknown quantization scheme"));
            }
            _ => panic!("Expected ValidationFailed"),
        }
    }

    #[test]
    fn test_run_overwrite_protection() {
        let input = NamedTempFile::with_suffix(".apr").expect("create input");
        let output = NamedTempFile::with_suffix(".apr").expect("create output");
        let result = run(
            input.path(),
            "int4",
            Some(output.path()),
            None,
            None,
            false,
            false, // force=false
            false,
        );
        assert!(result.is_err());
        match result {
            Err(CliError::ValidationFailed(msg)) => {
                assert!(msg.contains("already exists"));
            }
            _ => panic!("Expected overwrite protection error"),
        }
    }

    #[test]
    fn test_run_plan_mode() {
        let mut input = NamedTempFile::with_suffix(".apr").expect("create input");
        input.write_all(&[0u8; 1024]).expect("write");
        let result = run(
            input.path(),
            "int4",
            None, // plan mode doesn't need output
            None,
            None,
            true, // plan only
            false,
            false,
        );
        assert!(result.is_ok());
    }

    #[test]
    fn test_run_plan_json() {
        let mut input = NamedTempFile::with_suffix(".apr").expect("create input");
        input.write_all(&[0u8; 1024]).expect("write");
        let result = run(
            input.path(),
            "int4",
            None, // plan mode doesn't need output
            None,
            None,
            true,
            false,
            true, // json
        );
        assert!(result.is_ok());
    }

    #[test]
    fn test_run_invalid_apr_content() {
        let mut input = NamedTempFile::with_suffix(".apr").expect("create input");
        input.write_all(b"not valid APR data").expect("write");
        let result = run(
            input.path(),
            "int4",
            Some(Path::new("/tmp/output.apr")),
            None,
            None,
            false,
            false,
            false,
        );
        assert!(result.is_err());
    }

    #[test]
    fn test_batch_empty_schemes() {
        let input = NamedTempFile::with_suffix(".apr").expect("create input");
        let result = run_batch(input.path(), "", Path::new("/tmp/batch/"), false, false);
        assert!(result.is_err());
    }

    #[test]
    fn test_batch_invalid_scheme() {
        let input = NamedTempFile::with_suffix(".apr").expect("create input");
        let result = run_batch(
            input.path(),
            "int4,unknown",
            Path::new("/tmp/batch/"),
            false,
            false,
        );
        assert!(result.is_err());
    }

    // ── #2392 finding 3: `--plan -s q4k` returned a hardcoded 7.111x ratio ──

    /// Write a SafeTensors file whose tensors are deliberately a mix of
    /// Q4K-eligible and Q4K-ineligible: a big embedding table (skipped by name,
    /// stays F32) plus a projection whose row width is a clean multiple of 256.
    fn mixed_safetensors(path: &Path) {
        use aprender::serialization::safetensors::save_safetensors;
        use std::collections::BTreeMap;
        let mut t: BTreeMap<String, (Vec<f32>, Vec<usize>)> = BTreeMap::new();
        t.insert(
            "model.embed_tokens.weight".to_string(),
            (vec![0.5; 128 * 512], vec![128, 512]),
        );
        t.insert(
            "model.layers.0.mlp.down_proj.weight".to_string(),
            (vec![0.25; 128 * 512], vec![128, 512]),
        );
        save_safetensors(path, &t).expect("write safetensors fixture");
    }

    /// The CLI must actually ASK the shape-aware estimator. The flat model
    /// returns `file_size * 4.5 / 32` for Q4K no matter what is in the file —
    /// on a model that is half ineligible embedding, that is wildly optimistic.
    #[test]
    fn q4k_plan_uses_the_shape_aware_estimate_not_the_flat_ratio() {
        let dir = std::env::temp_dir().join(format!("apr-2392-f3cli-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("mkdir");
        let src = dir.join("mixed.safetensors");
        mixed_safetensors(&src);
        let file_size = std::fs::metadata(&src).expect("stat").len();

        let (_, planned, planned_ratio) = estimate_sizes(&src, file_size, QuantScheme::Q4K);
        let (_, flat, flat_ratio) = estimate_memory(file_size, QuantScheme::Q4K);
        let direct = aprender::format::q4k_output_size_estimate(&src);
        let _ = std::fs::remove_dir_all(&dir);

        assert_ne!(
            planned, flat,
            "#2392 finding 3: `--plan -s q4k` still returned the flat bits-per-weight \
             estimate ({flat} bytes, {flat_ratio:.3}x). That number is a constant function of \
             the file size — it was identical (7.111x) for a 4.8 MB, an 87 MB and a 992 MB \
             model, and 4.34x optimistic on a real one."
        );
        assert!(
            planned_ratio < flat_ratio,
            "#2392 finding 3: half of this model is a Q4K-ineligible embedding table that \
             stays F32, so the honest ratio ({planned_ratio:.3}x) must be below the flat \
             assumption ({flat_ratio:.3}x)"
        );
        assert_eq!(
            Some(planned),
            direct,
            "the CLI must report exactly what the estimator computed"
        );
    }

    /// The other three schemes were measured accurate against real conversions,
    /// so they must keep the flat model — this fix is Q4K-only by design.
    #[test]
    fn non_q4k_schemes_keep_the_flat_estimate() {
        let dir = std::env::temp_dir().join(format!("apr-2392-f3cli2-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("mkdir");
        let src = dir.join("mixed.safetensors");
        mixed_safetensors(&src);
        let file_size = std::fs::metadata(&src).expect("stat").len();

        for scheme in [QuantScheme::Int8, QuantScheme::Int4, QuantScheme::Fp16] {
            assert_eq!(
                estimate_sizes(&src, file_size, scheme),
                estimate_memory(file_size, scheme),
                "{scheme:?} must be unaffected by the Q4K estimator change"
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
