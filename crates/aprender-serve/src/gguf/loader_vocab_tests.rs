
#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::test_factory::{build_minimal_llama_gguf, build_minimal_phi2_gguf};

    #[test]
    fn test_gguf_model_vocabulary_with_empty_strings() {
        use crate::gguf::test_factory::GGUFBuilder;
        let data = GGUFBuilder::new()
            .architecture("llama")
            .add_string_array("tokenizer.ggml.tokens", &["", "a", "", "b"])
            .build();
        let model = GGUFModel::from_bytes(&data).unwrap();
        let vocab = model.vocabulary();
        assert!(vocab.is_some());
        let vocab = vocab.unwrap();
        assert_eq!(vocab.len(), 4);
        assert_eq!(vocab[0], "");
        assert_eq!(vocab[1], "a");
    }

    #[test]
    fn test_gguf_model_encode_gpt2_style() {
        use crate::gguf::test_factory::GGUFBuilder;
        let data = GGUFBuilder::new()
            .architecture("qwen2")
            .add_string("tokenizer.ggml.model", "gpt2")
            .add_string_array("tokenizer.ggml.tokens", &["a", "b", "c", "ab", "bc"])
            .build();
        let model = GGUFModel::from_bytes(&data).unwrap();
        // With GPT-2 style tokenizer, encoding should find matches
        let tokens = model.encode("a");
        assert!(tokens.is_some());
    }

    /// `decode` as it was: over an owned copy of the whole vocabulary.
    fn reference_decode(model: &GGUFModel, ids: &[u32]) -> String {
        let Some(vocab) = model.vocabulary() else {
            return ids
                .iter()
                .map(|&t| char::from_u32(t.min(127)).unwrap_or('?'))
                .collect();
        };
        let gpt2 = matches!(
            model.metadata.get("tokenizer.ggml.model"),
            Some(GGUFValue::String(s)) if s == "gpt2" || s == "bpe"
        );
        let mut bytes = Vec::new();
        for &id in ids {
            let token = vocab.get(id as usize).map_or("�", String::as_str);
            push_token_bytes(token, gpt2, &mut bytes);
        }
        let raw = String::from_utf8_lossy(&bytes).into_owned();
        if gpt2 {
            raw
        } else {
            raw.replace('▁', " ")
        }
    }

    #[test]
    fn decode_matches_the_owned_vocabulary_for_every_id() {
        use crate::gguf::test_factory::GGUFBuilder;
        // Text, byte tokens (whole characters and lone halves), markers and an empty token.
        let tokens = [
            "<unk>", "", "a", "Ġthe", "Ċ", "Ã", "©", "▁word", "<0xC3>", "<0xA9>", "<0xZZ>", "中",
            "<|im_end|>", "\u{FFFD}",
        ];
        for (model_name, vocab) in [
            (Some("gpt2"), &tokens[..]),
            (Some("bpe"), &tokens[..]),
            (Some("llama"), &tokens[..]),
            (None, &tokens[..]),
            (Some("gpt2"), &[]),
        ] {
            let mut builder = GGUFBuilder::new()
                .architecture("llama")
                .add_string_array("tokenizer.ggml.tokens", vocab);
            if let Some(name) = model_name {
                builder = builder.add_string("tokenizer.ggml.model", name);
            }
            let model = GGUFModel::from_bytes(&builder.build()).expect("model");
            assert_eq!(model.vocabulary().is_some(), !vocab.is_empty());

            // Past the end, and far past it: the replacement character, never a panic.
            let ids: Vec<u32> = (0..tokens.len() as u32 + 3).chain([u32::MAX]).collect();
            assert_eq!(model.decode(&[]), reference_decode(&model, &[]));
            for &a in &ids {
                assert_eq!(model.decode(&[a]), reference_decode(&model, &[a]));
                for &b in &ids {
                    let pair = [a, b];
                    assert_eq!(model.decode(&pair), reference_decode(&model, &pair));
                }
            }
            // The streaming callers decode every prefix.
            for n in 0..ids.len() {
                assert_eq!(model.decode(&ids[..n]), reference_decode(&model, &ids[..n]));
            }
        }
    }

    /// The greedy match by its definition: the longest of all prefixes of at most 32
    /// characters, else one id per byte of the next character (0 without a byte token).
    fn reference_greedy(
        text: &str,
        ids_by_token: &std::collections::HashMap<&str, u32>,
    ) -> Vec<u32> {
        let mut remaining: Vec<char> = text.chars().collect();
        let mut ids = Vec::new();
        while !remaining.is_empty() {
            let hit = (1..=remaining.len().min(32)).rev().find_map(|n| {
                let prefix: String = remaining[..n].iter().collect();
                ids_by_token.get(prefix.as_str()).map(|&id| (n, id))
            });
            let taken = match hit {
                Some((n, id)) => {
                    ids.push(id);
                    n
                },
                None => {
                    ids.extend(remaining[0].to_string().bytes().map(|b| {
                        ids_by_token
                            .get(format!("<0x{b:02X}>").as_str())
                            .copied()
                            .unwrap_or(0)
                    }));
                    1
                },
            };
            remaining.drain(..taken);
        }
        ids
    }

    /// `GGUFModel::encode` as it was: every table built again for every text.
    fn encode_from_scratch(model: &GGUFModel, text: &str) -> Option<Vec<u32>> {
        use crate::gguf::{byte_level_bpe, spm_bpe};
        let vocab = model.vocabulary()?;
        if let Ok(bpe) = spm_bpe::SpmBpe::from_gguf(&model.metadata, &vocab) {
            return Some(bpe.encode(text));
        }
        let gpt2 = is_byte_level(model);
        if gpt2 {
            if let Ok(bpe) = byte_level_bpe::ByteLevelBpe::from_gguf(&model.metadata, &vocab) {
                return Some(bpe.encode(text));
            }
        }
        let ids: std::collections::HashMap<&str, u32> = vocab
            .iter()
            .enumerate()
            .map(|(id, token)| (token.as_str(), id as u32))
            .collect();
        let types = byte_level_bpe::token_types(&model.metadata);
        let specials = byte_level_bpe::special_tokens(&vocab, &types);
        let mut tokens = Vec::new();
        for fragment in byte_level_bpe::partition_specials(text, &specials) {
            match fragment {
                byte_level_bpe::Fragment::Special(id) => tokens.push(id),
                byte_level_bpe::Fragment::Raw(raw) => {
                    let spaced = match gpt2 || raw.starts_with(' ') {
                        true => raw.to_string(),
                        false => format!(" {raw}"),
                    };
                    let spelled = match gpt2 {
                        true => spaced.replace(' ', "Ġ").replace('\n', "Ċ"),
                        false => spaced.replace(' ', "▁"),
                    };
                    greedy_longest_match(&spelled, &ids, &mut tokens);
                },
            }
        }
        Some(tokens)
    }

    /// The tables are kept with the model they came from: several models in use at once, each
    /// asked many times, give what building the tables for every text gave.
    #[test]
    fn falsify_ptc_001_kept_tokenizer_tables_encode_as_tables_built_each_time() {
        use crate::gguf::test_factory::GGUFBuilder;
        let vocab = [
            "<unk>", "</s>", "▁", "▁he", "l", "lo", "Ġ", "Ġhe", "h", "e", "o", "Ċ", "<0xC3>", "<0xA9>",
            "<|im_end|>", "Ã", "©", "he", "lo", "hel",
        ];
        let merges = ["h e", "l o", "Ġ he"];
        let builder = |tokenizer: &str| {
            GGUFBuilder::new()
                .architecture("qwen2")
                .add_string("tokenizer.ggml.model", tokenizer)
                .add_string_array("tokenizer.ggml.tokens", &vocab)
        };
        let types: Vec<i32> = (0..vocab.len())
            .map(|id| if [1, 14].contains(&id) { 3 } else { 1 })
            .collect();
        let files = [
            builder("llama").build(),
            builder("llama")
                .add_i32_array("tokenizer.ggml.token_type", &types)
                .build(),
            builder("gemma4")
                .add_string_array("tokenizer.ggml.merges", &merges)
                .build(),
            // Refused by its reader: the greedy match.
            builder("gemma4").build(),
            builder("gpt2").build(),
            builder("gpt2")
                .add_string("tokenizer.ggml.pre", "qwen2")
                .add_string_array("tokenizer.ggml.merges", &merges)
                .build(),
            GGUFBuilder::new().architecture("qwen2").build(),
        ];
        let dir = tempfile::tempdir().expect("tempdir");
        let models: Vec<_> = files
            .iter()
            .enumerate()
            .map(|(i, bytes)| {
                let path = dir.path().join(format!("{i}.gguf"));
                std::fs::write(&path, bytes).expect("write");
                crate::gguf::MappedGGUFModel::from_path(&path).expect("map")
            })
            .collect();
        let texts = [
            "", " ", "hello", " hello\n", "hé</s>lo<|im_end|>", "xyz hello  hello", "中",
        ];
        let mut answers = Vec::new();
        for _ in 0..3 {
            for text in texts {
                for mapped in &models {
                    let want = encode_from_scratch(&mapped.model, text);
                    assert_eq!(mapped.encode(text), want, "{text:?}");
                    assert_eq!(mapped.model.encode(text), want, "{text:?}");
                    answers.push(want);
                }
            }
        }
        assert!(answers.iter().any(Option::is_none));
        // The models disagree, so one table for all of them would have failed. The greedy match
        // takes `hel`, which no merge builds.
        let hello = &answers[2 * models.len()..3 * models.len()];
        assert!(hello[0] != hello[4] && hello[0] != hello[2] && hello[4] != hello[5]);
    }

    #[test]
    fn greedy_longest_match_matches_its_definition_around_the_32_char_limit() {
        let mut vocab: Vec<String> = ["<unk>", "a", "b", "ab", "▁", "▁a", "中a", "<0xC3>"]
            .iter()
            .map(|s| (*s).to_string())
            .collect();
        for n in [2, 31, 32, 33] {
            vocab.push("a".repeat(n));
            vocab.push("中".repeat(n));
        }
        let ids_by_token: std::collections::HashMap<&str, u32> = vocab
            .iter()
            .enumerate()
            .map(|(id, t)| (t.as_str(), id as u32))
            .collect();

        let mut texts: Vec<String> = (0..80).map(|n| "a".repeat(n)).collect();
        texts.extend((0..80).map(|n| "中".repeat(n)));
        let mut state = 9u64;
        for len in 0..200 {
            let mut text = String::new();
            for _ in 0..len {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                text.push_str(["a", "a", "b", "▁", "中", "é", "🙂"][(state >> 33) as usize % 7]);
            }
            texts.push(text);
        }
        for text in &texts {
            let mut ids = Vec::new();
            greedy_longest_match(text, &ids_by_token, &mut ids);
            assert_eq!(ids, reference_greedy(text, &ids_by_token), "{text:?}");
        }
    }

    #[test]
    fn test_gguf_header_zero_counts() {
        // Valid GGUF with 0 tensors and 0 metadata
        let mut data = Vec::new();
        data.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        data.extend_from_slice(&GGUF_VERSION_V3.to_le_bytes());
        data.extend_from_slice(&0u64.to_le_bytes()); // tensor_count = 0
        data.extend_from_slice(&0u64.to_le_bytes()); // metadata_count = 0

        let model = GGUFModel::from_bytes(&data).unwrap();
        assert_eq!(model.header.tensor_count, 0);
        assert_eq!(model.header.metadata_count, 0);
        assert!(model.tensors.is_empty());
        assert!(model.metadata.is_empty());
    }

    #[test]
    fn test_gguf_model_empty_data() {
        let data: Vec<u8> = Vec::new();
        let result = GGUFModel::from_bytes(&data);
        assert!(result.is_err());
    }

    #[test]
    fn test_gguf_model_only_magic() {
        // Just the magic number, nothing else
        let data = GGUF_MAGIC.to_le_bytes().to_vec();
        let result = GGUFModel::from_bytes(&data);
        assert!(result.is_err());
    }

    #[test]
    fn test_gguf_model_tensor_data_alignment() {
        use crate::gguf::test_factory::GGUFBuilder;
        // Create model with varying metadata sizes to test alignment
        let data = GGUFBuilder::new()
            .architecture("llama")
            .hidden_dim("llama", 64)
            .add_string("some.long.metadata.key", "some value that adds length")
            .add_f32_tensor("test", &[4], &[1.0, 2.0, 3.0, 4.0])
            .build();
        let model = GGUFModel::from_bytes(&data).unwrap();
        // tensor_data_start must always be 32-byte aligned
        assert_eq!(model.tensor_data_start % GGUF_ALIGNMENT, 0);
    }

    // ========================================================================
    // T-COV-95: from_apr + to_apr_bytes roundtrip coverage
    // Targets: from_apr (173 uncov, 0%), to_apr_bytes (212 uncov, 3.6%)
    // ========================================================================

    /// Build a minimal GGUF with output.weight included (required by from_apr)
    fn build_llama_gguf_with_lm_head(
        vocab_size: usize,
        hidden_dim: usize,
        intermediate_dim: usize,
        num_heads: usize,
        num_kv_heads: usize,
    ) -> Vec<u8> {
        use crate::gguf::test_factory::*;
        let head_dim = hidden_dim / num_heads;
        let kv_dim = num_kv_heads * head_dim;

        let embed_data = create_f32_embedding_data(vocab_size, hidden_dim);
        let norm_data = create_f32_norm_weights(hidden_dim);
        let q_data = create_q4_k_data_2d(hidden_dim, hidden_dim);
        let k_data = create_q4_k_data_2d(hidden_dim, kv_dim);
        let v_data = create_q4_k_data_2d(hidden_dim, kv_dim);
        let attn_out_data = create_q4_k_data_2d(hidden_dim, hidden_dim);
        let ffn_up_data = create_q4_k_data_2d(hidden_dim, intermediate_dim);
        let ffn_down_data = create_q4_k_data_2d(intermediate_dim, hidden_dim);
        let ffn_gate_data = create_q4_k_data_2d(hidden_dim, intermediate_dim);
        let lm_head_data = create_q4_k_data_2d(hidden_dim, vocab_size);

        GGUFBuilder::new()
            .architecture("llama")
            .hidden_dim("llama", hidden_dim as u32)
            .num_layers("llama", 1)
            .num_heads("llama", num_heads as u32)
            .num_kv_heads("llama", num_kv_heads as u32)
            .context_length("llama", 256)
            .rope_freq_base("llama", 10000.0)
            .rms_epsilon("llama", 1e-5)
            .ffn_hidden_dim("llama", intermediate_dim as u32)
            .add_f32_tensor(
                "token_embd.weight",
                &[vocab_size as u64, hidden_dim as u64],
                &embed_data,
            )
            .add_f32_tensor("blk.0.attn_norm.weight", &[hidden_dim as u64], &norm_data)
            .add_q4_k_tensor(
                "blk.0.attn_q.weight",
                &[hidden_dim as u64, hidden_dim as u64],
                &q_data,
            )
            .add_q4_k_tensor(
                "blk.0.attn_k.weight",
                &[hidden_dim as u64, kv_dim as u64],
                &k_data,
            )
            .add_q4_k_tensor(
                "blk.0.attn_v.weight",
                &[hidden_dim as u64, kv_dim as u64],
                &v_data,
            )
            .add_q4_k_tensor(
                "blk.0.attn_output.weight",
                &[hidden_dim as u64, hidden_dim as u64],
                &attn_out_data,
            )
            .add_f32_tensor("blk.0.ffn_norm.weight", &[hidden_dim as u64], &norm_data)
            .add_q4_k_tensor(
                "blk.0.ffn_up.weight",
                &[hidden_dim as u64, intermediate_dim as u64],
                &ffn_up_data,
            )
            .add_q4_k_tensor(
                "blk.0.ffn_down.weight",
                &[intermediate_dim as u64, hidden_dim as u64],
                &ffn_down_data,
            )
            .add_q4_k_tensor(
                "blk.0.ffn_gate.weight",
                &[hidden_dim as u64, intermediate_dim as u64],
                &ffn_gate_data,
            )
            .add_f32_tensor("output_norm.weight", &[hidden_dim as u64], &norm_data)
            .add_q4_k_tensor(
                "output.weight",
                &[hidden_dim as u64, vocab_size as u64],
                &lm_head_data,
            )
            .build()
    }

    /// Helper: create a valid OwnedQuantizedModel via GGUF→convert→APR→from_apr
    fn build_model_via_gguf_roundtrip() -> (OwnedQuantizedModel, Vec<u8>) {
        use crate::convert::GgufToAprQ4KConverter;
        use std::io::Write as _;

        // 1. Build synthetic GGUF with LM head included
        let gguf_data = build_llama_gguf_with_lm_head(32, 64, 128, 4, 4);

        // 2. Write to temp file
        let mut gguf_tmp = tempfile::NamedTempFile::new().expect("create gguf tmp");
        gguf_tmp.write_all(&gguf_data).expect("write gguf");
        gguf_tmp.flush().expect("flush");

        // 3. Convert GGUF → APR via Q4KConverter
        let apr_tmp = tempfile::NamedTempFile::new().expect("create apr tmp");
        let apr_path = apr_tmp.path().to_path_buf();
        GgufToAprQ4KConverter::convert(gguf_tmp.path(), &apr_path).expect("q4k convert");

        // 4. Load APR via MappedAprModel
        let mapped = crate::apr::MappedAprModel::from_path(&apr_path).expect("map apr");
        let apr_bytes = std::fs::read(&apr_path).expect("read apr");

        // 5. Build OwnedQuantizedModel from APR
        let model = OwnedQuantizedModel::from_apr(&mapped).expect("from_apr");
        (model, apr_bytes)
    }

    #[test]
    fn test_from_apr_loads_config_correctly() {
        let (model, _) = build_model_via_gguf_roundtrip();
        assert_eq!(model.config.architecture, "llama");
        assert_eq!(model.config.hidden_dim, 64);
        assert_eq!(model.config.num_layers, 1);
        assert_eq!(model.config.num_heads, 4);
        // C-03 (Meyer DbC): num_kv_heads defaults to num_heads when absent.
        // Q4K converter writes "num_key_value_heads" but AprMetadata reads "num_kv_heads",
        // so the field is None. Correct default = num_heads (non-GQA) = 4.
        assert_eq!(model.config.num_kv_heads, 4);
        assert_eq!(model.config.intermediate_dim, 128);
    }

    #[test]
    fn test_from_apr_loads_embeddings() {
        let (model, _) = build_model_via_gguf_roundtrip();
        // 32 vocab × 64 hidden = 2048 f32 values
        assert_eq!(model.token_embedding.len(), 32 * 64);
    }

    #[test]
    fn test_from_apr_loads_layers() {
        let (model, _) = build_model_via_gguf_roundtrip();
        assert_eq!(model.layers.len(), 1, "should have 1 layer");
        let layer = &model.layers[0];
        assert_eq!(layer.attn_norm_weight.len(), 64, "attn norm = hidden_dim");
        assert!(layer.ffn_norm_weight.is_some(), "should have ffn norm");
        assert!(layer.ffn_gate_weight.is_some(), "should have ffn gate");
    }

    #[test]
    fn test_from_apr_loads_output_norm() {
        let (model, _) = build_model_via_gguf_roundtrip();
        assert_eq!(model.output_norm_weight.len(), 64);
    }

    #[test]
    fn test_from_apr_loads_lm_head() {
        let (model, _) = build_model_via_gguf_roundtrip();
        assert!(
            !model.lm_head_weight.data.is_empty(),
            "lm head should have data"
        );
    }

    #[test]
    fn test_to_apr_bytes_produces_valid_header() {
        let (model, _) = build_model_via_gguf_roundtrip();
        let apr_bytes = model.to_apr_bytes().expect("to_apr_bytes");
        assert!(apr_bytes.len() >= crate::apr::HEADER_SIZE);
        assert_eq!(&apr_bytes[0..4], &crate::apr::MAGIC);
        assert_eq!(apr_bytes[4], 2, "version major");
    }

    /// An unrecognized GGML quant type must ABORT the APR write, not be labelled F32.
    ///
    /// `apr_qtype_to_dtype` used `.map_or("F32", ..)`, and its result is written
    /// straight into the APR tensor index. A model carrying a quant type this
    /// build does not know therefore had its quantized bytes emitted LABELLED
    /// F32 — a structurally valid file whose reader decodes Q-blocks as raw
    /// floats and produces garbage weights, silently. Same class as the GPU
    /// `unwrap_or(Q4K)` that `gpu_unsupported_quant_qtype` exists to prevent;
    /// the conversion path simply had no equivalent gate.
    ///
    /// Asserts on `to_apr_bytes()` rather than on the helper, so it proves the
    /// failure PROPAGATES rather than merely that the helper can return Err.
    #[test]
    fn unknown_qtype_aborts_apr_write_instead_of_labelling_it_f32() {
        let (mut model, _) = build_model_via_gguf_roundtrip();

        // Control: the untouched model converts cleanly, so a later failure is
        // attributable to the qtype and not to the fixture.
        model
            .to_apr_bytes()
            .expect("control: unmodified model must convert");

        // 99 is not in GgmlQuantType::from_id's table.
        model.lm_head_weight.qtype = 99;

        // `.map(|b| b.len())` so a regression reports "wrote N bytes" instead of
        // dumping the whole APR file into the failure message.
        let err = model
            .to_apr_bytes()
            .map(|b| format!("wrote {} bytes instead of failing", b.len()))
            .expect_err("an unknown quant type must abort the APR write");
        let msg = err.to_string();
        assert!(
            msg.contains("99"),
            "the error must name the offending quant type: {msg}"
        );
        assert!(
            !msg.is_empty() && msg.to_lowercase().contains("quant"),
            "the error must say what went wrong: {msg}"
        );
    }

    #[test]
    fn test_to_apr_bytes_tensor_count_nonzero() {
        let (model, _) = build_model_via_gguf_roundtrip();
        let apr_bytes = model.to_apr_bytes().expect("to_apr_bytes");
        let tensor_count = u32::from_le_bytes(apr_bytes[8..12].try_into().unwrap());
        // 1 embed + (2 norms + 7 weights) per layer + output norm + lm head
        assert!(
            tensor_count >= 10,
            "should have at least 10 tensors, got {tensor_count}"
        );
    }

    #[test]
    fn test_to_apr_bytes_metadata_valid_json() {
        let (model, _) = build_model_via_gguf_roundtrip();
        let apr_bytes = model.to_apr_bytes().expect("to_apr_bytes");

        let metadata_offset = u64::from_le_bytes(apr_bytes[12..20].try_into().unwrap()) as usize;
        let metadata_len = u32::from_le_bytes(apr_bytes[20..24].try_into().unwrap()) as usize;
        let metadata: serde_json::Value =
            serde_json::from_slice(&apr_bytes[metadata_offset..metadata_offset + metadata_len])
                .expect("valid JSON metadata");

        assert_eq!(metadata["architecture"], "llama");
        assert_eq!(metadata["hidden_size"], 64);
        assert_eq!(metadata["num_layers"], 1);
    }

    /// A weight-tied export writes the LM head with its full shape and ZERO
    /// bytes — the embedding matrix IS the head. Selecting that placeholder
    /// handed matmul an empty buffer, so `apr run` / `apr serve` / `apr code`
    /// died on the qwen2.5-coder-0.5b APR with HTTP 500 "matmul weight has
    /// EMPTY data buffer ... likely a MoE per-expert tensor" — on a dense
    /// model, which sends the reader after entirely the wrong thing.
    #[test]
    fn test_from_apr_ties_lm_head_to_embedding_when_head_is_zero_length() {
        use std::io::Write as _;

        let (mut model, _) = build_model_via_gguf_roundtrip();
        let hidden_dim = model.config.hidden_dim;
        let vocab_size = model.config.vocab_size;

        // Reproduce the export: `output.weight` keeps its shape, loses its data.
        model.lm_head_weight.data.clear();
        let apr_bytes = model.to_apr_bytes().expect("to_apr_bytes");

        let mut tmp = tempfile::NamedTempFile::new().expect("create tmp");
        tmp.write_all(&apr_bytes).expect("write");
        tmp.flush().expect("flush");

        let mapped = crate::apr::MappedAprModel::from_path(tmp.path()).expect("map");
        let reloaded = OwnedQuantizedModel::from_apr(&mapped)
            .expect("a tied-embedding APR must load, not trip over the empty head");

        assert!(
            !reloaded.lm_head_weight.data.is_empty(),
            "lm_head must fall back to the embedding matrix, not stay empty"
        );

        // Behaviour, not shape: the head projection has to actually run — this
        // is the call that returned InvalidShape("matmul weight has EMPTY data
        // buffer") — AND every logit must equal the dot product of the hidden
        // state with that token's embedding row. A transposed or misaligned
        // tie still produces finite numbers, so asserting finiteness alone
        // would let the wrong orientation through.
        let hidden_state: Vec<f32> =
            (0..hidden_dim).map(|i| 0.01 + (i % 7) as f32 * 0.003).collect();
        let logits = reloaded
            .fused_matmul(&hidden_state, &reloaded.lm_head_weight)
            .expect("lm_head matmul must succeed for a tied-embedding model");
        assert_eq!(logits.len(), vocab_size, "one logit per vocab entry");
        for token in 0..vocab_size {
            let row = &reloaded.token_embedding[token * hidden_dim..(token + 1) * hidden_dim];
            let expected: f32 =
                row.iter().zip(hidden_state.iter()).map(|(w, x)| w * x).sum();
            assert!(
                (logits[token] - expected).abs() <= 1e-3 * expected.abs().max(1.0),
                "logit[{token}] = {} but the tied head must give <hidden, embed[{token}]> = {expected}",
                logits[token]
            );
        }
    }

    #[test]
    fn test_to_apr_bytes_roundtrip_loadable() {
        let (model, _) = build_model_via_gguf_roundtrip();
        let apr_bytes = model.to_apr_bytes().expect("to_apr_bytes");

        // Write to file and load back via MappedAprModel
        let mut tmp = tempfile::NamedTempFile::new().expect("create tmp");
        {
            use std::io::Write;
            tmp.write_all(&apr_bytes).expect("write");
            tmp.flush().expect("flush");
        }

        let mapped = crate::apr::MappedAprModel::from_path(tmp.path()).expect("map");
        let model2 = OwnedQuantizedModel::from_apr(&mapped).expect("from_apr round 2");

        assert_eq!(model2.config.architecture, model.config.architecture);
        assert_eq!(model2.config.hidden_dim, model.config.hidden_dim);
        assert_eq!(model2.config.num_layers, model.config.num_layers);
        assert_eq!(model2.layers.len(), model.layers.len());
        assert_eq!(model2.token_embedding.len(), model.token_embedding.len());
        assert_eq!(
            model2.output_norm_weight.len(),
            model.output_norm_weight.len()
        );
    }

    #[test]
    fn test_to_apr_bytes_data_offset_after_tensor_index() {
        let (model, _) = build_model_via_gguf_roundtrip();
        let apr_bytes = model.to_apr_bytes().expect("to_apr_bytes");

        let tensor_index_offset = u64::from_le_bytes(apr_bytes[24..32].try_into().unwrap());
        let data_offset = u64::from_le_bytes(apr_bytes[32..40].try_into().unwrap());
        assert!(
            data_offset > tensor_index_offset,
            "data offset must follow tensor index"
        );
        assert!(
            (apr_bytes.len() as u64) >= data_offset,
            "file must be at least as large as data offset"
        );
    }

    #[test]
    fn test_to_apr_bytes_metadata_has_model_fields() {
        let (model, _) = build_model_via_gguf_roundtrip();
        let apr_bytes = model.to_apr_bytes().expect("to_apr_bytes");

        let metadata_offset = u64::from_le_bytes(apr_bytes[12..20].try_into().unwrap()) as usize;
        let metadata_len = u32::from_le_bytes(apr_bytes[20..24].try_into().unwrap()) as usize;
        let metadata: serde_json::Value =
            serde_json::from_slice(&apr_bytes[metadata_offset..metadata_offset + metadata_len])
                .expect("valid JSON");

        // to_apr_bytes writes model config fields (not quantization)
        assert_eq!(metadata["architecture"], "llama");
        assert_eq!(metadata["hidden_size"], 64);
        assert_eq!(metadata["num_layers"], 1);
        assert_eq!(metadata["num_heads"], 4);
        assert!(metadata["vocab_size"].as_u64().unwrap() > 0);
    }

    #[test]
    fn test_from_apr_gqa_model() {
        use crate::convert::GgufToAprQ4KConverter;

        // GQA: 8 heads, 2 KV heads
        let gguf_data = build_llama_gguf_with_lm_head(32, 128, 256, 8, 2);
        let mut gguf_tmp = tempfile::NamedTempFile::new().unwrap();
        {
            use std::io::Write;
            gguf_tmp.write_all(&gguf_data).unwrap();
            gguf_tmp.flush().unwrap();
        }

        let apr_tmp = tempfile::NamedTempFile::new().unwrap();
        GgufToAprQ4KConverter::convert(gguf_tmp.path(), apr_tmp.path()).unwrap();

        let mapped = crate::apr::MappedAprModel::from_path(apr_tmp.path()).unwrap();
        let model = OwnedQuantizedModel::from_apr(&mapped).unwrap();

        assert_eq!(model.config.num_heads, 8);
        // PMAT-111: AprMetadata now has alias "num_key_value_heads" for num_kv_heads,
        // so the Q4K converter's "num_key_value_heads" field is correctly parsed.
        // GQA model has 2 KV heads (build_llama_gguf_with_lm_head args: n_head=8, n_head_kv=2).
        assert_eq!(model.config.num_kv_heads, 2);
        assert_eq!(model.config.hidden_dim, 128);
    }
include!("loader_gguf_model.rs");
include!("loader_gguf_model_02.rs");
include!("loader_gguf_read.rs");
}
