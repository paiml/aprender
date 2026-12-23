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

        let (_, planned, planned_ratio) =
            estimate_sizes(&src, file_size, QuantScheme::Q4K).expect("valid shape-aware plan");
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
                estimate_sizes(&src, file_size, scheme).expect("valid flat plan"),
                estimate_memory(file_size, scheme),
                "{scheme:?} must be unaffected by the Q4K estimator change"
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// FALSIFY-MLC-007 (#9098): --plan must fail closed on incomplete split shards,
    /// already-quantized inputs, and unreadable Q4K tensor indexes (no 7.11x fallback).
    #[test]
    fn quantize_plan_estimate_honesty_refuses_split_corrupt_and_already_quantized() {
        let dir = std::env::temp_dir().join(format!("apr-9098-honesty-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("mkdir");

        let split = dir.join("Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf");
        std::fs::write(&split, b"GGUF").expect("write split");
        let err = estimate_sizes(&split, 4, QuantScheme::Q4K).unwrap_err();
        assert!(err.to_string().contains("Incomplete split GGUF shard"));

        let q4 = dir.join("model-UD-Q4_K_M.gguf");
        std::fs::write(&q4, b"GGUF").expect("write q4");
        let err = estimate_sizes(&q4, 4, QuantScheme::Q4K).unwrap_err();
        assert!(err.to_string().contains("already quantized"));

        let bogus = dir.join("corrupt.safetensors");
        std::fs::write(&bogus, b"not-a-valid-tensor-file").expect("write bogus");
        let err = estimate_sizes(&bogus, 23, QuantScheme::Q4K).unwrap_err();
        assert!(err.to_string().contains("refusing silent F32 fallback"));

        let q5 = dir.join("model-Q5_0.gguf");
        std::fs::write(&q5, b"GGUF").expect("write q5");
        assert!(estimate_sizes(&q5, 4, QuantScheme::Fp16).is_err());

        for bad in [
            "model-00000-of-00002.gguf",
            "model-00003-of-00002.gguf",
            "model-00001-of-00000.gguf",
            "model-00005-of-00001.gguf",
            "model-00001-of-01025.gguf",
        ] {
            let p = dir.join(bad);
            std::fs::write(&p, b"GGUF").expect("write bad shard");
            let err = estimate_sizes(&p, 4, QuantScheme::Int8).unwrap_err();
            assert!(
                err.to_string().contains("Malformed split GGUF shard index"),
                "{bad}"
            );
        }
        for ok in [
            "model-00001-of-00001.gguf",
            "Mistral-7B-of-Instruct.gguf",
            "llama-2-7b-of-4bit.gguf",
        ] {
            let p = dir.join(ok);
            std::fs::write(&p, b"GGUF").expect("write single");
            assert!(estimate_sizes(&p, 4, QuantScheme::Int8).is_ok(), "{ok}");
        }
        #[rustfmt::skip]
        const BPW: &[(&str, f64)] = &[
            ("IQ1_S", 1.5625), ("IQ1_M", 1.75), ("IQ2_XXS", 2.0625), ("IQ2_XS", 2.3125),
            ("IQ2_S", 2.5625), ("Q2_K", 2.625), ("IQ3_XXS", 3.0625), ("IQ3_S", 3.4375),
            ("Q3_K", 3.4375), ("IQ4_NL", 4.5), ("IQ4_XS", 4.25), ("Q4_0", 4.5), ("Q4_1", 5.0),
            ("Q4_K", 4.5), ("Q5_0", 5.5), ("Q5_1", 6.0), ("Q5_K", 5.5), ("Q6_K", 6.5625), ("Q8_0", 8.5),
        ];
        for &(tag, exp) in BPW {
            assert_eq!(
                inferred_input_bpw(Path::new(&format!("m-{tag}.gguf"))),
                Some(exp),
                "{tag}"
            );
        }

        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod one_output_format_tests {
    use super::*;
    use aprender::format::v2::{AprV2Metadata, AprV2Writer};

    /// The format asked for and the name of the output must agree, before any work.
    #[test]
    fn quantize_refuses_a_format_that_the_output_would_not_hold() {
        let dir = tempfile::tempdir().expect("tempdir");
        let input = dir.path().join("m.apr");
        let mut writer = AprV2Writer::new(AprV2Metadata::new("llama"));
        writer.add_f32_tensor("w", vec![64, 64], &[0.5; 4096]);
        std::fs::write(&input, writer.write().expect("serialize")).expect("write");
        for (scheme, name, format) in [
            ("q4k", "o.safetensors", None),
            ("fp16", "o.apr", Some("safetensors")),
            ("fp16", "o.safetensors", Some("apr")),
            ("fp16", "o.apr", Some("bogus")),
            ("fp16", "o.apr", Some("gguf")),
        ] {
            let out = dir.path().join(name);
            let result = run(&input, scheme, Some(&out), format, None, false, false, false);
            let message = result.expect_err(&format!("{scheme} {name} {format:?} accepted")).to_string();
            assert!(message.contains("format"), "{scheme} {name} {format:?}: {message}");
            assert!(!out.exists());
        }
    }
}
