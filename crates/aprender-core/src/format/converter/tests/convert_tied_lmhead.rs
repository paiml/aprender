
// PMAT-918: `apr convert` must synthesize a tied lm_head for tied-embedding
// models so the converted `.apr` is runnable.
//
// Contract: contracts/tied-embeddings-v1.yaml
//   OBLIG-CONVERT-TIED-EMBEDDING-LMHEAD
//
// RED (pre-fix): for a tied-embedding source (only `model.embed_tokens.weight`,
// NO separate `lm_head.weight`/`output.weight`), every `apr_convert` save path
// (f32/int8/int4/fp16/Q4K) emitted an APR whose tensor index contained NO output
// projection. The artifact was non-self-describing and the Q4K path produced a
// model with no LM head at all.
//
// GREEN (post-fix): the synthesized `lm_head.weight` is present in EVERY quant
// path, bit-for-bit identical to the embedding, row-major `[vocab, hidden]`.
#[cfg(test)]
mod tests_convert_tied_lmhead {
    use super::*;
    use crate::format::v2::AprV2Reader;
    use std::collections::BTreeMap;

    /// Build a tiny tied-embedding SafeTensors fixture: one embedding tensor,
    /// NO `lm_head.weight`/`output.weight`. vocab=8, hidden=4.
    fn tied_embedding_safetensors(path: &std::path::Path) {
        let vocab = 8usize;
        let hidden = 4usize;
        let mut tensors: BTreeMap<String, (Vec<f32>, Vec<usize>)> = BTreeMap::new();
        let embed: Vec<f32> = (0..vocab * hidden).map(|i| (i as f32) * 0.01 - 0.1).collect();
        tensors.insert(
            "model.embed_tokens.weight".to_string(),
            (embed, vec![vocab, hidden]),
        );
        save_safetensors(path, &tensors).expect("write tied fixture safetensors");
    }

    /// Return the list of tensor names in an APR file on disk.
    fn apr_tensor_names(path: &std::path::Path) -> Vec<String> {
        let bytes = std::fs::read(path).expect("read apr");
        let reader = AprV2Reader::from_bytes(&bytes).expect("parse apr v2");
        reader.tensor_names().iter().map(|s| s.to_string()).collect()
    }

    fn convert_with(quant: Option<QuantizationType>) -> Vec<String> {
        let dir = tempfile::tempdir().expect("tempdir");
        let input = dir.path().join("tied.safetensors");
        let output = dir.path().join("out.apr");
        tied_embedding_safetensors(&input);

        let options = ConvertOptions {
            quantize: quant,
            compress: if quant.is_none() {
                Some(Compression::None)
            } else {
                None
            },
            ..Default::default()
        };
        apr_convert(
            input.to_string_lossy().as_ref(),
            output.to_string_lossy().as_ref(),
            options,
        )
        .expect("apr_convert must succeed");
        apr_tensor_names(&output)
    }

    fn has_lm_head(names: &[String]) -> bool {
        names.iter().any(|n| n == "lm_head.weight" || n == "output.weight")
    }

    /// FALSIFY-CONVERT-TIED-LMHEAD-001 (f32 path):
    /// converting a tied-embedding model MUST produce an APR with a resolvable
    /// output projection. RED before PMAT-918 (NONE present), GREEN after.
    #[test]
    fn test_convert_tied_synthesizes_lm_head_f32() {
        let names = convert_with(None);
        assert!(
            has_lm_head(&names),
            "FALSIFY-CONVERT-TIED-LMHEAD-001 (f32): tied-embedding `apr convert` \
             produced a non-runnable APR with NO lm_head.weight/output.weight. \
             Tensors present: {names:?}"
        );
    }

    /// FALSIFY-CONVERT-TIED-LMHEAD-001 (int8 path).
    #[test]
    fn test_convert_tied_synthesizes_lm_head_int8() {
        let names = convert_with(Some(QuantizationType::Int8));
        assert!(
            has_lm_head(&names),
            "FALSIFY-CONVERT-TIED-LMHEAD-001 (int8): tied-embedding `apr convert \
             --quantize int8` produced an APR with NO output projection. \
             Tensors present: {names:?}"
        );
    }

    /// FALSIFY-CONVERT-TIED-LMHEAD-001 (Q4K path): the Q4K save path previously
    /// had no tied-LM-head synthesis at all, so the converted model literally
    /// had no way to project to vocab logits.
    #[test]
    fn test_convert_tied_synthesizes_lm_head_q4k() {
        let names = convert_with(Some(QuantizationType::Q4K));
        assert!(
            has_lm_head(&names),
            "FALSIFY-CONVERT-TIED-LMHEAD-001 (Q4K): tied-embedding `apr convert \
             --quantize q4k` produced an APR with NO output projection. \
             Tensors present: {names:?}"
        );
    }

    /// FALSIFY-CONVERT-TIED-LMHEAD-002: the synthesized lm_head must keep the
    /// embedding shape `[vocab, hidden]` (row-major, LAYOUT-001) — NOT transposed.
    #[test]
    fn test_convert_tied_lm_head_shape_matches_embedding() {
        let dir = tempfile::tempdir().expect("tempdir");
        let input = dir.path().join("tied.safetensors");
        let output = dir.path().join("out.apr");
        tied_embedding_safetensors(&input);

        apr_convert(
            input.to_string_lossy().as_ref(),
            output.to_string_lossy().as_ref(),
            ConvertOptions {
                compress: Some(Compression::None),
                ..Default::default()
            },
        )
        .expect("apr_convert ok");

        let bytes = std::fs::read(&output).expect("read apr");
        let reader = AprV2Reader::from_bytes(&bytes).expect("parse apr");
        let embed = reader
            .get_tensor("model.embed_tokens.weight")
            .expect("embedding tensor present")
            .shape
            .clone();
        let lm_head = reader
            .get_tensor("lm_head.weight")
            .expect("synthesized lm_head present")
            .shape
            .clone();
        assert_eq!(
            lm_head, embed,
            "FALSIFY-CONVERT-TIED-LMHEAD-002: synthesized lm_head shape {lm_head:?} \
             must equal embedding shape {embed:?} (row-major [vocab, hidden])"
        );
    }

    /// Class cure: `AprV2DequantExt::get_tensor_as_f32`, `AprReader::read_tensor_as_f32`,
    /// `save_safetensors` shape guard, and all 4 export formats (GGUF raw, GGUF fp16,
    /// SafeTensors, MLX) on a tied APR with `AprQ8` embed + 0-byte `lm_head.weight`.
    #[test]
    fn test_tied_placeholder_readers_and_all_export_formats() {
        use crate::format::gguf::GgufReader;
        use crate::format::v2::{AprV2ReaderRef, TensorDType};
        use crate::serialization::apr::AprReader;

        let dir = tempfile::tempdir().expect("tempdir");
        let apr_in = dir.path().join("tied-q4k.apr");

        let embed: Vec<f32> = (0..32).map(|i| (i as f32) * 0.01 + 0.1).collect();
        let mut meta = AprV2Metadata::new("llama");
        meta.architecture = Some("llama".to_string());
        meta.vocab_size = Some(8);
        meta.hidden_size = Some(4);
        meta.num_layers = Some(1);
        meta.num_heads = Some(1);
        meta.num_kv_heads = Some(1);
        meta.intermediate_size = Some(8);
        meta.max_position_embeddings = Some(64);
        meta.rope_theta = Some(10_000.0);
        meta.rms_norm_eps = Some(1e-5);
        meta.quantization = Some(QuantizationMetadata {
            quant_type: "q4_k".to_string(),
            bits: 4,
            block_size: Some(256),
            symmetric: false,
        });
        meta.custom
            .insert("tied_embeddings".to_string(), serde_json::Value::Bool(true));
        meta.custom.insert(
            "tokenizer.vocabulary".to_string(),
            serde_json::json!(["<|endoftext|>", "a", "b", "c", "d", "e", "f", "g"]),
        );

        let mut writer = AprV2Writer::new(meta);
        writer.add_q8_tensor("model.embed_tokens.weight", vec![8, 4], &embed);
        writer.add_tensor("lm_head.weight", TensorDType::F32, vec![8, 4], Vec::new());
        writer.add_f32_tensor("model.norm.weight", vec![4], &[1.0; 4]);
        writer.add_f32_tensor("model.layers.0.input_layernorm.weight", vec![4], &[1.0; 4]);
        writer.add_f32_tensor(
            "model.layers.0.post_attention_layernorm.weight",
            vec![4],
            &[1.0; 4],
        );
        let q_w = vec![0.01f32; 256];
        for proj in [
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.0.self_attn.k_proj.weight",
            "model.layers.0.self_attn.v_proj.weight",
            "model.layers.0.self_attn.o_proj.weight",
            "model.layers.0.mlp.gate_proj.weight",
            "model.layers.0.mlp.up_proj.weight",
            "model.layers.0.mlp.down_proj.weight",
        ] {
            writer.add_q4k_raw_tensor(proj, vec![64, 4], quantize_q4_k_matrix(&q_w, &[64, 4]));
        }
        let apr_bytes = writer.write().expect("write apr");
        std::fs::write(&apr_in, &apr_bytes).expect("save apr");

        // 1. Both AprV2Reader and AprV2ReaderRef resolve 0-byte tied lm_head.weight
        // from model.embed_tokens.weight.
        let r_own = AprV2Reader::from_bytes(&apr_bytes).expect("parse own");
        let r_ref = AprV2ReaderRef::from_bytes(&apr_bytes).expect("parse ref");
        let embed_f32 = r_own
            .get_tensor_as_f32("model.embed_tokens.weight")
            .expect("decode AprQ8 embed");
        assert_eq!(
            r_own
                .get_tensor_as_f32("lm_head.weight")
                .expect("own tied lm_head"),
            embed_f32
        );
        assert_eq!(
            r_ref
                .get_tensor_as_f32("lm_head.weight")
                .expect("ref tied lm_head"),
            embed_f32
        );

        // 2. AprReader::read_tensor_as_f32 decodes AprQ8 AND resolves 0-byte tied lm_head.
        let apr_reader = AprReader::open(&apr_in).expect("open AprReader");
        let apr_embed = apr_reader
            .read_tensor_as_f32("model.embed_tokens.weight")
            .expect("AprReader AprQ8");
        assert_eq!(apr_embed.len(), 32);
        let apr_lm = apr_reader
            .read_tensor_as_f32("lm_head.weight")
            .expect("AprReader 0-byte tied lm_head");
        assert_eq!(apr_lm, apr_embed);

        // 3. Walk all 4 export formats: GGUF raw, GGUF --quantize fp16, SafeTensors, MLX.
        let gguf_raw = dir.path().join("raw.gguf");
        apr_export(
            &apr_in,
            &gguf_raw,
            ExportOptions {
                format: ExportFormat::Gguf,
                ..Default::default()
            },
        )
        .expect("export GGUF raw");
        let g1 = GgufReader::from_file(&gguf_raw).expect("parse raw GGUF");
        assert!(g1.tensors.iter().any(|t| t.name == "token_embd.weight"));
        assert!(!g1.tensors.iter().any(|t| t.name == "output.weight"));

        let gguf_fp16 = dir.path().join("fp16.gguf");
        apr_export(
            &apr_in,
            &gguf_fp16,
            ExportOptions {
                format: ExportFormat::Gguf,
                quantize: Some(QuantizationType::Fp16),
                ..Default::default()
            },
        )
        .expect("export GGUF fp16");
        let g2 = GgufReader::from_file(&gguf_fp16).expect("parse fp16 GGUF");
        let out_t = g2
            .tensors
            .iter()
            .find(|t| t.name == "output.weight")
            .expect("GGUF fp16 must include non-empty output.weight");
        assert!(
            out_t.dims.iter().product::<u64>() > 0,
            "GGUF fp16 output.weight must be non-empty"
        );

        let st_out = dir.path().join("exported.safetensors");
        apr_export(
            &apr_in,
            &st_out,
            ExportOptions {
                format: ExportFormat::SafeTensors,
                ..Default::default()
            },
        )
        .expect("export SafeTensors");
        let st = crate::serialization::safetensors::MappedSafeTensors::open(&st_out)
            .expect("open exported SafeTensors");
        assert!(st.get_metadata("model.embed_tokens.weight").is_some());

        let mlx_out = dir.path().join("mlx_dir");
        apr_export(
            &apr_in,
            &mlx_out,
            ExportOptions {
                format: ExportFormat::Mlx,
                ..Default::default()
            },
        )
        .expect("export MLX");

        // 4. Fail-closed: untied, orphaned, and mismatched 0-byte lm_head.weight
        // must be refused by get_tensor_as_f32 AND every export format, and
        // save_safetensors must refuse shape/data mismatch.
        let make_bad_apr = |fname: &str, tied_flag: bool, with_embed: bool, lm_shape: Vec<usize>| {
            let mut m = AprV2Metadata::new("llama");
            m.architecture = Some("llama".to_string());
            m.vocab_size = Some(8);
            m.hidden_size = Some(4);
            m.num_layers = Some(1);
            m.num_heads = Some(1);
            m.num_kv_heads = Some(1);
            m.intermediate_size = Some(8);
            m.max_position_embeddings = Some(64);
            m.rope_theta = Some(10_000.0);
            m.rms_norm_eps = Some(1e-5);
            m.quantization = Some(QuantizationMetadata {
                quant_type: "q4_k".to_string(),
                bits: 4,
                block_size: Some(256),
                symmetric: false,
            });
            if tied_flag {
                m.custom
                    .insert("tied_embeddings".to_string(), serde_json::Value::Bool(true));
            }
            let mut w = AprV2Writer::new(m);
            if with_embed {
                w.add_q8_tensor("model.embed_tokens.weight", vec![8, 4], &embed);
            }
            w.add_tensor("lm_head.weight", TensorDType::F32, lm_shape, Vec::new());
            w.add_f32_tensor("model.norm.weight", vec![4], &[1.0; 4]);
            let p = dir.path().join(fname);
            std::fs::write(&p, w.write().expect("write bad apr")).expect("save bad apr");
            p
        };
        for (label, p) in [
            ("untied", make_bad_apr("untied.apr", false, true, vec![8, 4])),
            ("orphaned", make_bad_apr("orphaned.apr", true, false, vec![8, 4])),
            ("mismatched", make_bad_apr("mismatched.apr", true, true, vec![4, 4])),
        ] {
            let b = std::fs::read(&p).expect("read bad");
            let br = AprV2Reader::from_bytes(&b).expect("parse bad");
            assert!(
                br.get_tensor_as_f32("lm_head.weight").is_none(),
                "{label}: 0-byte lm_head must return None"
            );
            let bad_ar = AprReader::open(&p).expect("open bad AprReader");
            assert!(
                bad_ar.read_tensor_as_f32("lm_head.weight").is_err(),
                "{label}: AprReader must refuse invalid 0-byte lm_head"
            );
            for (fmt_name, fmt, quant) in [
                ("gguf-raw", ExportFormat::Gguf, None),
                ("gguf-fp16", ExportFormat::Gguf, Some(QuantizationType::Fp16)),
                ("safetensors", ExportFormat::SafeTensors, None),
                ("mlx", ExportFormat::Mlx, None),
            ] {
                let out = dir.path().join(format!("{label}-{fmt_name}.out"));
                assert!(
                    apr_export(
                        &p,
                        &out,
                        ExportOptions {
                            format: fmt,
                            quantize: quant,
                            ..Default::default()
                        },
                    )
                    .is_err(),
                    "{label}/{fmt_name}: export must refuse invalid 0-byte lm_head"
                );
            }
        }

        let bad_st = dir.path().join("bad.safetensors");
        let mut bad_map: BTreeMap<String, (Vec<f32>, Vec<usize>)> = BTreeMap::new();
        bad_map.insert("lm_head.weight".to_string(), (Vec::new(), vec![8, 4]));
        assert!(save_safetensors(&bad_st, &bad_map).is_err());

        // 5. `output.weight` as 0-byte tied head resolves to embedding, while a
        // 0-byte non-output layer is refused even when `tied_embeddings = true`.
        let mut out_meta = AprV2Metadata::new("llama");
        out_meta.architecture = Some("llama".to_string());
        out_meta.vocab_size = Some(8);
        out_meta.hidden_size = Some(4);
        out_meta.custom
            .insert("tied_embeddings".to_string(), serde_json::Value::Bool(true));
        let mut ow = AprV2Writer::new(out_meta);
        ow.add_q8_tensor("model.embed_tokens.weight", vec![8, 4], &embed);
        ow.add_tensor("output.weight", TensorDType::F32, vec![8, 4], Vec::new());
        ow.add_tensor(
            "model.layers.0.input_layernorm.weight",
            TensorDType::F32,
            vec![4],
            Vec::new(),
        );
        let out_bytes = ow.write().expect("write output.weight apr");
        let out_path = dir.path().join("output_weight.apr");
        std::fs::write(&out_path, &out_bytes).expect("save output_weight apr");
        let or = AprV2Reader::from_bytes(&out_bytes).expect("parse output_weight");
        let o_emb = or.get_tensor_as_f32("model.embed_tokens.weight").expect("emb");
        let o_head = or.get_tensor_as_f32("output.weight").expect("0-byte output.weight");
        assert_eq!(o_head, o_emb);
        assert!(
            or.get_tensor_as_f32("model.layers.0.input_layernorm.weight").is_none(),
            "0-byte non-output layer must be refused"
        );
        let oar = AprReader::open(&out_path).expect("open output_weight AprReader");
        assert_eq!(
            oar.read_tensor_as_f32("output.weight").expect("AprReader output.weight"),
            o_emb
        );
        assert!(
            oar.read_tensor_as_f32("model.layers.0.input_layernorm.weight").is_err(),
            "AprReader must refuse 0-byte non-output layer"
        );

        // 6. Embedding shape mismatch: lm_head matches vocab/hidden [8, 4],
        // but embed_tokens has shape [4, 4] -> must be refused by both readers.
        let mut sm_meta = AprV2Metadata::new("llama");
        sm_meta.architecture = Some("llama".to_string());
        sm_meta.vocab_size = Some(8);
        sm_meta.hidden_size = Some(4);
        sm_meta.custom
            .insert("tied_embeddings".to_string(), serde_json::Value::Bool(true));
        let mut smw = AprV2Writer::new(sm_meta);
        smw.add_q8_tensor("model.embed_tokens.weight", vec![4, 4], &embed[..16]);
        smw.add_tensor("lm_head.weight", TensorDType::F32, vec![8, 4], Vec::new());
        let sm_bytes = smw.write().expect("write embed-shape-mismatch apr");
        let sm_path = dir.path().join("embed_shape_mismatch.apr");
        std::fs::write(&sm_path, &sm_bytes).expect("save embed_shape_mismatch apr");
        let smr = AprV2Reader::from_bytes(&sm_bytes).expect("parse embed_shape_mismatch");
        assert!(
            smr.get_tensor_as_f32("lm_head.weight").is_none(),
            "0-byte lm_head whose embed_tokens has a different shape must be refused"
        );
        let smar = AprReader::open(&sm_path).expect("open embed_shape_mismatch AprReader");
        assert!(
            smar.read_tensor_as_f32("lm_head.weight").is_err(),
            "AprReader must refuse 0-byte lm_head when embed_tokens shape disagrees"
        );
    }


    /// FALSIFY-CONVERT-TIED-LMHEAD-003 (SafeTensors -> Q4K):
    /// Q4K packs `model.embed_tokens.weight` as AprQ8 (4 + V*H bytes) and writes
    /// tied `lm_head.weight` as a shaped 0-byte F32 placeholder.
    #[test]
    fn test_convert_tied_q4k_packs_embed_q8_and_zero_byte_lm_head() {
        use crate::format::v2::TensorDType;

        let dir = tempfile::tempdir().expect("tempdir");
        let input = dir.path().join("tied.safetensors");
        let output = dir.path().join("out.apr");
        tied_embedding_safetensors(&input);

        apr_convert(
            input.to_string_lossy().as_ref(),
            output.to_string_lossy().as_ref(),
            ConvertOptions {
                quantize: Some(QuantizationType::Q4K),
                ..Default::default()
            },
        )
        .expect("apr_convert q4k ok");

        let bytes = std::fs::read(&output).expect("read apr");
        let reader = AprV2Reader::from_bytes(&bytes).expect("parse apr");
        let embed = reader
            .get_tensor("model.embed_tokens.weight")
            .expect("embedding present");
        let lm_head = reader
            .get_tensor("lm_head.weight")
            .expect("lm_head placeholder present");

        assert_eq!(embed.dtype, TensorDType::AprQ8, "embed must be AprQ8");
        assert_eq!(embed.size, 4 + 8 * 4, "AprQ8 embed must be 4 + V*H bytes");
        assert_eq!(lm_head.shape, vec![8, 4], "placeholder keeps [vocab, hidden]");
        assert_eq!(lm_head.dtype, TensorDType::F32, "placeholder uses F32 dtype");
        assert_eq!(lm_head.size, 0, "tied lm_head must be 0 bytes");
    }

    /// ET-00 path (`apr import` -> `.apr` with duplicated lm_head -> `apr quantize -s q4k`):
    /// an `.apr` whose `lm_head.weight` equals `model.embed_tokens.weight` collapses
    /// `lm_head.weight` to a 0-byte placeholder and packs the embedding at 8 bits.
    #[test]
    fn test_convert_tied_apr_deduplicates_identical_lm_head_q4k() {
        use crate::format::v2::{AprV2Metadata, AprV2Writer, TensorDType};

        let dir = tempfile::tempdir().expect("tempdir");
        let input = dir.path().join("imported.apr");
        let output = dir.path().join("quant.apr");

        let embed: Vec<f32> = (0..32).map(|i| (i as f32) * 0.02 - 0.3).collect();
        let mut meta = AprV2Metadata::new("llama");
        meta.architecture = Some("llama".to_string());
        meta.vocab_size = Some(8);
        meta.hidden_size = Some(4);
        let mut writer = AprV2Writer::new(meta);
        writer.add_f32_tensor("model.embed_tokens.weight", vec![8, 4], &embed);
        writer.add_f32_tensor("lm_head.weight", vec![8, 4], &embed);
        std::fs::write(&input, writer.write().expect("write apr")).expect("save apr");

        apr_convert(
            input.to_string_lossy().as_ref(),
            output.to_string_lossy().as_ref(),
            ConvertOptions {
                quantize: Some(QuantizationType::Q4K),
                ..Default::default()
            },
        )
        .expect("apr_convert apr->q4k ok");

        let bytes = std::fs::read(&output).expect("read apr");
        let reader = AprV2Reader::from_bytes(&bytes).expect("parse apr");
        let embed_t = reader.get_tensor("model.embed_tokens.weight").expect("embed");
        let lm_head_t = reader.get_tensor("lm_head.weight").expect("lm_head");
        assert_eq!(embed_t.dtype, TensorDType::AprQ8);
        assert_eq!(lm_head_t.size, 0, "duplicate lm_head must collapse to 0 bytes");
        assert_eq!(lm_head_t.shape, vec![8, 4]);
    }

    /// Genuinely untied model (`lm_head.weight != model.embed_tokens.weight`):
    /// Q4K keeps `lm_head.weight` materialized while packing `embed_tokens` as AprQ8.
    #[test]
    fn test_convert_untied_q4k_preserves_distinct_lm_head() {
        use crate::format::v2::TensorDType;

        let dir = tempfile::tempdir().expect("tempdir");
        let input = dir.path().join("untied.safetensors");
        let output = dir.path().join("out.apr");

        let embed: Vec<f32> = (0..32).map(|i| (i as f32) * 0.01 + 0.1).collect();
        let lm_head: Vec<f32> = (0..32).map(|i| -(i as f32) * 0.02 - 0.5).collect();
        let mut tensors: BTreeMap<String, (Vec<f32>, Vec<usize>)> = BTreeMap::new();
        tensors.insert("model.embed_tokens.weight".to_string(), (embed, vec![8, 4]));
        tensors.insert("lm_head.weight".to_string(), (lm_head, vec![8, 4]));
        save_safetensors(&input, &tensors).expect("write untied safetensors");

        apr_convert(
            input.to_string_lossy().as_ref(),
            output.to_string_lossy().as_ref(),
            ConvertOptions {
                quantize: Some(QuantizationType::Q4K),
                ..Default::default()
            },
        )
        .expect("apr_convert untied q4k ok");

        let bytes = std::fs::read(&output).expect("read apr");
        let reader = AprV2Reader::from_bytes(&bytes).expect("parse apr");
        let embed_t = reader.get_tensor("model.embed_tokens.weight").expect("embed");
        let lm_head_t = reader.get_tensor("lm_head.weight").expect("lm_head");
        assert_eq!(embed_t.dtype, TensorDType::AprQ8);
        assert_eq!(lm_head_t.dtype, TensorDType::F32);
        assert_eq!(lm_head_t.size, 32 * 4, "untied lm_head must stay materialized");
    }

    /// 135M SmolLM2 shape (vocab=49152, hidden=576, 30 layers, inter=1536, heads=9, kv=3, tied):
    /// Q4K payload must be <= 0.40x of the 16-bit source (269.0 MB).
    #[test]
    fn test_q4k_135m_shape_size_ratio_under_040() {
        let vocab = 49_152usize;
        let hidden = 576usize;
        let kv = 192usize;
        let inter = 1_536usize;
        let layers = 30usize;

        let mut source_f16_bytes = 0u64;
        let mut q4k_bytes = 0u64;

        let mut add = |name: &str, shape: &[usize], tied_zero: bool| {
            let elems: u64 = shape.iter().map(|&d| d as u64).product();
            if !tied_zero {
                source_f16_bytes += elems * 2;
                q4k_bytes += q4k_tensor_bytes(name, shape);
            }
        };

        add("model.embed_tokens.weight", &[vocab, hidden], false);
        add("lm_head.weight", &[vocab, hidden], true);
        add("model.norm.weight", &[hidden], false);
        for l in 0..layers {
            add(&format!("model.layers.{l}.input_layernorm.weight"), &[hidden], false);
            add(&format!("model.layers.{l}.post_attention_layernorm.weight"), &[hidden], false);
            add(&format!("model.layers.{l}.self_attn.q_proj.weight"), &[hidden, hidden], false);
            add(&format!("model.layers.{l}.self_attn.k_proj.weight"), &[kv, hidden], false);
            add(&format!("model.layers.{l}.self_attn.v_proj.weight"), &[kv, hidden], false);
            add(&format!("model.layers.{l}.self_attn.o_proj.weight"), &[hidden, hidden], false);
            add(&format!("model.layers.{l}.mlp.gate_proj.weight"), &[inter, hidden], false);
            add(&format!("model.layers.{l}.mlp.up_proj.weight"), &[inter, hidden], false);
            add(&format!("model.layers.{l}.mlp.down_proj.weight"), &[hidden, inter], false);
        }

        let ratio = q4k_bytes as f64 / source_f16_bytes as f64;
        assert!(
            ratio <= 0.40,
            "135M Q4K payload {q4k_bytes} / f16 source {source_f16_bytes} = {ratio:.4} > 0.40"
        );
    }

    /// Streaming Q4K writer (`streaming_quantize_apr_to_q4k`, used for >= 4 GiB models)
    /// must match the small writer on a tied `.apr` with duplicated full `lm_head.weight`:
    /// both emit `AprQ8` embed + 0-byte tied `lm_head.weight` + `tied_embeddings = true`.
    #[test]
    fn test_streaming_q4k_matches_small_writer_on_tied_apr() {
        use crate::format::v2::TensorDType;

        let dir = tempfile::tempdir().expect("tempdir");
        let apr_in = dir.path().join("full-tied.apr");
        let small_out = dir.path().join("small-q4k.apr");
        let stream_out = dir.path().join("stream-q4k.apr");

        let embed: Vec<f32> = (0..32).map(|i| (i as f32) * 0.01 + 0.1).collect();
        let mut meta = AprV2Metadata::new("llama");
        meta.architecture = Some("llama".to_string());
        meta.vocab_size = Some(8);
        meta.hidden_size = Some(4);
        meta.num_layers = Some(1);
        meta.num_heads = Some(1);
        meta.num_kv_heads = Some(1);
        let mut w = AprV2Writer::new(meta);
        w.add_f32_tensor("model.embed_tokens.weight", vec![8, 4], &embed);
        w.add_f32_tensor("lm_head.weight", vec![8, 4], &embed);
        w.add_f32_tensor("model.norm.weight", vec![4], &[1.0; 4]);
        std::fs::write(&apr_in, w.write().expect("write apr")).expect("save apr");

        apr_convert(
            apr_in.to_string_lossy().as_ref(),
            small_out.to_string_lossy().as_ref(),
            ConvertOptions {
                quantize: Some(QuantizationType::Q4K),
                ..Default::default()
            },
        )
        .expect("small writer q4k");
        streaming_quantize_apr_to_q4k(&apr_in, &stream_out, None).expect("streaming writer q4k");

        let r_small = AprV2Reader::from_bytes(&std::fs::read(&small_out).expect("read small"))
            .expect("parse small");
        let r_stream = AprV2Reader::from_bytes(&std::fs::read(&stream_out).expect("read stream"))
            .expect("parse stream");
        for (label, r) in [("small", &r_small), ("stream", &r_stream)] {
            assert_eq!(
                r.metadata()
                    .custom
                    .get("tied_embeddings")
                    .and_then(|v| v.as_bool()),
                Some(true),
                "{label}: tied_embeddings flag must be true"
            );
            let e = r.get_tensor("model.embed_tokens.weight").expect("embed");
            let l = r.get_tensor("lm_head.weight").expect("lm_head");
            assert_eq!(e.dtype, TensorDType::AprQ8, "{label}: embed must be AprQ8");
            assert_eq!(l.size, 0, "{label}: tied lm_head must be 0 bytes");
            assert_eq!(l.shape, vec![8, 4], "{label}: tied lm_head shape");
        }
        // Byte-for-byte tensor payload equality between small and streaming writers.
        for name in ["model.embed_tokens.weight", "lm_head.weight", "model.norm.weight"] {
            assert_eq!(
                r_small.get_tensor_data(name),
                r_stream.get_tensor_data(name),
                "small vs streaming bytes must match for {name}"
            );
        }

        // Untied head through streaming writer: distinct lm_head stays materialized
        // and tied_embeddings is not set.
        let untied_in = dir.path().join("untied.apr");
        let untied_out = dir.path().join("untied-stream-q4k.apr");
        let distinct_lm: Vec<f32> = (0..32).map(|i| -(i as f32) * 0.02 - 0.5).collect();
        let mut um = AprV2Metadata::new("llama");
        um.architecture = Some("llama".to_string());
        um.vocab_size = Some(8);
        um.hidden_size = Some(4);
        um.num_layers = Some(1);
        um.num_heads = Some(1);
        um.num_kv_heads = Some(1);
        let mut uw = AprV2Writer::new(um);
        uw.add_f32_tensor("model.embed_tokens.weight", vec![8, 4], &embed);
        uw.add_f32_tensor("lm_head.weight", vec![8, 4], &distinct_lm);
        uw.add_f32_tensor("model.norm.weight", vec![4], &[1.0; 4]);
        std::fs::write(&untied_in, uw.write().expect("write untied apr")).expect("save untied");

        streaming_quantize_apr_to_q4k(&untied_in, &untied_out, None)
            .expect("streaming untied q4k");
        let ru = AprV2Reader::from_bytes(&std::fs::read(&untied_out).expect("read untied"))
            .expect("parse untied");
        assert!(
            !ru.metadata().custom.contains_key("tied_embeddings"),
            "untied streaming output must not set tied_embeddings"
        );
        assert_eq!(
            ru.get_tensor("model.embed_tokens.weight").expect("e").dtype,
            TensorDType::AprQ8
        );
        let lu = ru.get_tensor("lm_head.weight").expect("untied lm_head");
        assert_eq!(lu.size, 32 * 4, "untied streaming lm_head must stay materialized");
    }
}
