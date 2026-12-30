// GH-434 / ALB-093: Streaming APR→Q4K quantization tests.
//
// The full streaming path only activates for inputs ≥ 4 GiB; these tests
// exercise the streaming function directly on a pygmy fixture to verify
// parity with the full-load path on tensor count, shape, and dequant values.
#[cfg(test)]
mod tests_streaming_quantize {
    use crate::format::converter::{
        STREAMING_THRESHOLD_BYTES, qualifies_for_streaming_q4k, streaming_quantize_apr_to_q4k,
        streaming_quantize_peak_estimate,
    };
    use crate::format::test_factory::build_pygmy_apr_gguf_names;
    use crate::format::v2::{AprV2Reader, AprV2ReaderRef};
    use crate::format::AprV2DequantExt; // issue #2231 re-attached accessor

    #[test]
    fn streaming_quantize_roundtrips_all_tensors() {
        let dir = tempfile::tempdir().expect("tempdir");
        let input = dir.path().join("in.apr");
        let output = dir.path().join("out.apr");
        std::fs::write(&input, build_pygmy_apr_gguf_names()).expect("write input");

        let input_reader_bytes = std::fs::read(&input).expect("read input");
        let input_reader = AprV2Reader::from_bytes(&input_reader_bytes).expect("parse input apr");
        let input_tensor_count = input_reader.tensor_names().len();

        let count =
            streaming_quantize_apr_to_q4k(&input, &output, None).expect("streaming quantize");
        assert_eq!(count, input_tensor_count, "tensor count must match input");

        let bytes = std::fs::read(&output).expect("read output");
        let reader = AprV2Reader::from_bytes(&bytes).expect("parse output apr");
        assert_eq!(reader.tensor_names().len(), input_tensor_count);

        for name in reader.tensor_names() {
            let f32_data = reader
                .get_tensor_as_f32(&name)
                .unwrap_or_else(|| panic!("dequant failed for '{name}'"));
            assert!(!f32_data.is_empty(), "empty dequant for '{name}'");
            assert!(
                f32_data.iter().all(|v| v.is_finite()),
                "non-finite values in '{name}'"
            );
        }

        let q = reader.metadata().quantization.as_ref().expect("q meta");
        assert_eq!(q.quant_type, "q4_k");
        assert_eq!(q.bits, 4);
    }

    /// 300 x 256 values under a shape that claims 20,000 rows: every path that turns the
    /// file into another one refuses it by tensor name and writes nothing.
    #[test]
    fn a_shape_larger_than_the_data_is_refused() {
        use crate::format::converter::{
            apr_convert, apr_export, ConvertOptions, ExportFormat, ExportOptions,
        };
        use crate::format::v2::{AprV2Metadata, AprV2Writer, TensorDType};
        use crate::format::QuantizationType;

        let dir = tempfile::tempdir().expect("tempdir");
        let input = dir.path().join("in.apr");
        let output = dir.path().join("out");
        let name = "model.layers.0.mlp.up_proj.weight";
        let write_input = |rows: usize| {
            let data: Vec<u8> = (0..300 * 256)
                .flat_map(|i| (i as f32 * 0.01).sin().to_le_bytes())
                .collect();
            let mut writer = AprV2Writer::new(AprV2Metadata::new("test"));
            writer.add_tensor(name, TensorDType::F32, vec![rows, 256], data);
            std::fs::write(&input, writer.write().expect("write")).expect("write input");
        };
        let convert = |quantize| {
            apr_convert(&input, &output, ConvertOptions { quantize, ..Default::default() })
                .map(|_| ())
        };

        write_input(20_000);
        let export = ExportOptions {
            format: ExportFormat::SafeTensors,
            ..Default::default()
        };
        for (path, result) in [
            ("convert", convert(Some(QuantizationType::Q4K))),
            ("copy", convert(None)),
            (
                "streaming",
                streaming_quantize_apr_to_q4k(&input, &output, None).map(|_| ()),
            ),
            ("export", apr_export(&input, &output, export).map(|_| ())),
        ] {
            let err = result.expect_err(path).to_string();
            assert!(err.contains(name) && err.contains("20000"), "{path}: {err}");
            assert!(!output.exists(), "{path} wrote a file");
        }
        let report = crate::format::rosetta::RosettaStone::new()
            .validate(&input)
            .expect("validate reads the file");
        assert_eq!((report.is_valid, report.failed_tensor_count), (false, 1));

        write_input(300);
        convert(Some(QuantizationType::Q4K)).expect("the true shape converts");
    }

    #[test]
    fn qualifies_for_streaming_requires_threshold_and_apr_magic() {
        let dir = tempfile::tempdir().expect("tempdir");
        let small = dir.path().join("small.apr");
        std::fs::write(&small, build_pygmy_apr_gguf_names()).expect("write small");
        assert!(
            !qualifies_for_streaming_q4k(&small),
            "small APR must not qualify"
        );

        let not_apr = dir.path().join("bogus.bin");
        std::fs::write(&not_apr, vec![0u8; 16]).expect("write bogus");
        assert!(
            !qualifies_for_streaming_q4k(&not_apr),
            "non-APR must not qualify"
        );

        assert_eq!(STREAMING_THRESHOLD_BYTES, 4 * 1024 * 1024 * 1024);
    }

    #[test]
    fn peak_estimate_is_largest_tensor_working_set() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("input.apr");
        let bytes = build_pygmy_apr_gguf_names();
        std::fs::write(&path, &bytes).expect("write");

        let peak = streaming_quantize_peak_estimate(&path).expect("peak estimate");

        let reader = AprV2ReaderRef::from_bytes(&bytes).expect("parse");
        let expected = reader
            .tensor_names()
            .iter()
            .filter_map(|n| reader.get_tensor(n))
            .map(|e| {
                let n = e.element_count() as u64;
                n * 4 + (n * 9).div_ceil(16)
            })
            .max()
            .expect("nonempty");
        assert_eq!(peak, expected);
        assert!(peak > 0);
        assert!(
            peak < bytes.len() as u64,
            "streaming peak must be below file size"
        );
    }

    #[test]
    fn peak_estimate_rejects_non_apr() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("bogus.bin");
        std::fs::write(&path, vec![0u8; 128]).expect("write");
        assert!(streaming_quantize_peak_estimate(&path).is_none());
    }

    // GH-434 / FALSIFY-CONV-009: `apr_convert` must take the streaming path
    // whenever the input qualifies (≥ threshold + APR magic + Q4K quantize).
    //
    // We lower the threshold via the cfg(test) override so the pygmy fixture
    // qualifies. The streaming path is distinguishable from the full-load
    // path by a metadata fingerprint: streaming clones the source metadata
    // (preserving `model_type == "pygmy-gguf"`), whereas the full-load Q4K
    // builder hardcodes `model_type == "qwen2"`.
    #[test]
    fn apr_convert_short_circuits_to_streaming_when_threshold_qualifies() {
        use crate::format::converter::STREAMING_THRESHOLD_TEST_OVERRIDE;
        use crate::format::{ConvertOptions, QuantizationType, apr_convert};

        STREAMING_THRESHOLD_TEST_OVERRIDE.with(|c| c.set(1));
        let result = (|| -> Result<(), String> {
            let dir = tempfile::tempdir().map_err(|e| format!("tempdir: {e}"))?;
            let input = dir.path().join("in.apr");
            let output = dir.path().join("out.apr");
            std::fs::write(&input, build_pygmy_apr_gguf_names())
                .map_err(|e| format!("write: {e}"))?;

            let options = ConvertOptions {
                quantize: Some(QuantizationType::Q4K),
                ..Default::default()
            };
            apr_convert(&input, &output, options).map_err(|e| format!("convert: {e:?}"))?;

            let bytes = std::fs::read(&output).map_err(|e| format!("read out: {e}"))?;
            let reader = AprV2Reader::from_bytes(&bytes).map_err(|e| format!("parse: {e:?}"))?;
            let meta = reader.metadata();

            if meta.model_type != "pygmy-gguf" {
                return Err(format!(
                    "expected streaming metadata fingerprint 'pygmy-gguf', got '{}' (full-load path taken?)",
                    meta.model_type
                ));
            }
            let q = meta
                .quantization
                .as_ref()
                .ok_or_else(|| "missing quantization meta".to_string())?;
            if q.quant_type != "q4_k" {
                return Err(format!("expected q4_k, got '{}'", q.quant_type));
            }
            Ok(())
        })();
        STREAMING_THRESHOLD_TEST_OVERRIDE.with(|c| c.set(0));
        result.expect("streaming short-circuit assertion");
    }

    #[test]
    fn streaming_apr_q4k_merges_sibling_config_json_and_header_fills_rest() {
        use crate::format::converter::STREAMING_THRESHOLD_TEST_OVERRIDE;
        use crate::format::v2::{AprV2Metadata, AprV2Writer};
        use crate::format::{ConvertOptions, QuantizationType, apr_convert};

        struct ThresholdReset;
        impl Drop for ThresholdReset {
            fn drop(&mut self) {
                STREAMING_THRESHOLD_TEST_OVERRIDE.with(|c| c.set(0));
            }
        }
        let _reset = ThresholdReset;
        STREAMING_THRESHOLD_TEST_OVERRIDE.with(|c| c.set(1));

        let dir = tempfile::tempdir().expect("tempdir");
        let input = dir.path().join("model.apr");
        let output = dir.path().join("out-q4k.apr");

        let mut meta = AprV2Metadata::new("llama");
        meta.architecture = Some("llama".to_string());
        meta.hidden_size = Some(64);
        meta.num_layers = Some(1);
        meta.rope_theta = Some(500_000.0);
        meta.rms_norm_eps = Some(1e-5);
        meta.max_position_embeddings = Some(8192);
        meta.chat_template = Some("tpl-stream".to_string());
        meta.custom.insert(
            "tokenizer.vocabulary".to_string(),
            serde_json::json!(["<bos>", "hi"]),
        );
        let mut writer = AprV2Writer::new(meta);
        writer.add_f32_tensor("model.layers.0.self_attn.q_proj.weight", vec![64, 64], &vec![0.02; 64 * 64]);
        std::fs::write(&input, writer.write().expect("write apr")).expect("save apr");

        std::fs::write(
            dir.path().join("config.json"),
            serde_json::json!({
                "model_type": "mistral",
                "num_attention_heads": 8,
                "num_key_value_heads": 4,
                "max_position_embeddings": 16384,
            })
            .to_string(),
        )
        .expect("write config.json");

        apr_convert(
            &input,
            &output,
            ConvertOptions {
                quantize: Some(QuantizationType::Q4K),
                ..Default::default()
            },
        )
        .expect("streaming q4k with sibling config.json must succeed");

        let reader = AprV2Reader::from_bytes(&std::fs::read(&output).expect("read")).expect("parse");
        let out_meta = reader.metadata();
        assert_eq!(out_meta.architecture.as_deref(), Some("mistral"));
        assert_eq!(out_meta.model_type, "mistral");
        assert_eq!(out_meta.num_heads, Some(8));
        assert_eq!(out_meta.num_kv_heads, Some(4));
        assert_eq!(out_meta.max_position_embeddings, Some(16384));
        // Omitted from config.json -> filled from source APR header
        assert_eq!(out_meta.rope_theta, Some(500_000.0));
        assert_eq!(out_meta.rms_norm_eps, Some(1e-5));
        assert_eq!(out_meta.chat_template.as_deref(), Some("tpl-stream"));
        assert!(out_meta.custom.contains_key("tokenizer.vocabulary"));
        assert_eq!(
            out_meta.quantization.as_ref().map(|q| q.quant_type.as_str()),
            Some("q4_k")
        );
    }
}
