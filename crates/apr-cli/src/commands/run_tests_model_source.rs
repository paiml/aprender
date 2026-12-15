
    #[test]
    fn test_model_source_display_hf() {
        let source = ModelSource::HuggingFace {
            org: "test".to_string(),
            repo: "model".to_string(),
            file: Some("model.gguf".to_string()),
        };
        let _debug = format!("{:?}", source);
    }

    #[test]
    fn test_model_source_clone() {
        let source = ModelSource::Url("https://example.com/model.apr".to_string());
        let cloned = source.clone();
        assert_eq!(source, cloned);
    }

    #[test]
    fn test_run_options_custom() {
        let options = RunOptions {
            max_tokens: 100,
            benchmark: true,
            verbose: true,
            ..Default::default()
        };
        assert_eq!(options.max_tokens, 100);
        assert!(options.benchmark);
    }

    #[test]
    fn test_run_result_debug() {
        let result = RunResult {
            logprobs: None,
            text: "Hello".to_string(),
            duration_secs: 0.1,
            cached: true,
            tokens_generated: Some(5),
            tok_per_sec: None,
            used_gpu: None,
            gpu_attempted: None,
            generated_tokens: None,
            token_texts: None,
            usage: Default::default(),
            constraint_refusal: None,
        };
        let _debug = format!("{:?}", result);
        assert_eq!(result.tokens_generated, Some(5));
    }

    #[test]
    fn test_extract_shard_files_empty_json() {
        let json = "{}";
        let files = extract_shard_files(json);
        assert!(files.is_empty());
    }

    #[test]
    fn test_extract_shard_files_invalid_json() {
        let json = "not valid json";
        let files = extract_shard_files(json);
        assert!(files.is_empty());
    }

    #[test]
    fn test_cache_path_url_contains_urls_dir() {
        let source = ModelSource::Url("https://example.com/model.apr".to_string());
        let cache = source.cache_path();
        assert!(cache.to_string_lossy().contains("urls"));
    }

    #[test]
    fn test_cache_path_hf_with_file() {
        let source = ModelSource::HuggingFace {
            org: "test".to_string(),
            repo: "model".to_string(),
            file: Some("model-q4.gguf".to_string()),
        };
        let cache = source.cache_path();
        assert!(cache.to_string_lossy().contains("test"));
        assert!(cache.to_string_lossy().contains("model"));
    }

    #[test]
    fn test_find_model_in_dir_returns_dir_if_no_model() {
        let result = find_model_in_dir(Path::new("/nonexistent/directory"));
        // Returns Ok with the directory path if no model found
        assert!(result.is_ok());
        assert_eq!(result.expect("value"), PathBuf::from("/nonexistent/directory"));
    }

    #[test]
    fn test_glob_first_no_match() {
        let result = glob_first(Path::new("/nonexistent/*.gguf"));
        assert!(result.is_none());
    }

    #[test]
    fn test_resolve_model_local_returns_path() {
        let source = ModelSource::Local(PathBuf::from("/nonexistent/model.apr"));
        let result = resolve_model(&source, false, false);
        // Local paths return Ok (existence check happens later)
        assert!(result.is_ok());
        assert_eq!(result.expect("value"), PathBuf::from("/nonexistent/model.apr"));
    }

    #[test]
    fn test_resolve_model_offline_hf() {
        let source = ModelSource::HuggingFace {
            org: "test".to_string(),
            repo: "model".to_string(),
            file: None,
        };
        let result = resolve_model(&source, false, true);
        assert!(result.is_err());
    }

    #[test]
    fn test_find_cached_model_not_exists() {
        let result = find_cached_model("nonexistent_org", "nonexistent_repo", None);
        assert!(result.is_none());
    }

    #[test]
    fn test_run_model_invalid_source() {
        let options = RunOptions::default();
        let result = run_model("hf://", &options);
        assert!(result.is_err());
    }

    #[test]
    fn test_run_options_with_trace() {
        let options = RunOptions {
            trace: true,
            trace_verbose: true,
            trace_steps: Some(vec!["embed".to_string()]),
            ..Default::default()
        };
        assert!(options.trace);
        assert!(options.trace_verbose);
    }

    #[test]
    fn test_run_result_clone() {
        let result = RunResult {
            logprobs: None,
            text: "Test".to_string(),
            duration_secs: 1.0,
            cached: false,
            tokens_generated: None,
            tok_per_sec: None,
            used_gpu: None,
            gpu_attempted: None,
            generated_tokens: None,
            token_texts: None,
            usage: Default::default(),
            constraint_refusal: None,
        };
        let cloned = result.clone();
        assert_eq!(result.text, cloned.text);
    }

    // ========================================================================
    // ========================================================================

    // ========================================================================
    // ModelSource::parse edge cases
    // ========================================================================

    /// HuggingFace paths with file at parts[2] containing a dot.
    /// Verifies the file detection triggers on dots in the third segment.
    #[test]
    fn parse_hf_file_with_dot_in_third_segment() {
        let source = ModelSource::parse("hf://org/repo/model-q4.gguf").expect("should parse");
        match source {
            ModelSource::HuggingFace { org, repo, file } => {
                assert_eq!(org, "org");
                assert_eq!(repo, "repo");
                assert_eq!(file, Some("model-q4.gguf".to_string()));
            }
            other => panic!("Expected HuggingFace, got {other:?}"),
        }
    }

    /// HuggingFace paths with subdirectory (no dot in parts[2]) treat it as
    /// non-file. Documents current behavior: file detection requires a dot
    /// in the third path segment specifically.
    /// Bug class: subdirectory path silently dropped instead of joined.
    #[test]
    fn parse_hf_subdir_without_dot_is_not_file() {
        let source = ModelSource::parse("hf://org/repo/subdir/model.gguf").expect("should parse");
        match source {
            ModelSource::HuggingFace { file, .. } => {
                // "subdir" has no dot, so file detection does not trigger
                assert_eq!(
                    file, None,
                    "Third segment without dot should not trigger file detection"
                );
            }
            other => panic!("Expected HuggingFace, got {other:?}"),
        }
    }

    /// HuggingFace with exactly two path segments and no file (no dot).
    /// Bug class: third segment without a dot being treated as a file.
    #[test]
    fn parse_hf_three_segments_no_extension() {
        let source = ModelSource::parse("hf://org/repo/branch").expect("should parse");
        match source {
            ModelSource::HuggingFace { file, .. } => {
                assert_eq!(
                    file, None,
                    "Segment without dot should not be treated as file"
                );
            }
            other => panic!("Expected HuggingFace, got {other:?}"),
        }
    }

    /// Empty string should parse as a local path (not panic or error).
    /// Bug class: unwrap on empty string in strip_prefix.
    #[test]
    fn parse_empty_string_is_local() {
        let source = ModelSource::parse("").expect("should parse");
        assert_eq!(source, ModelSource::Local(PathBuf::from("")));
    }

    /// Path with dots but no scheme should be local, not URL.
    /// Bug class: "model.v2.apr" misinterpreted as URL scheme.
    #[test]
    fn parse_dotted_filename_is_local() {
        let source = ModelSource::parse("model.v2.safetensors").expect("should parse");
        assert_eq!(
            source,
            ModelSource::Local(PathBuf::from("model.v2.safetensors"))
        );
    }

    /// `hf://org/` has an empty repo segment. It must be refused, not parsed into a
    /// HuggingFace source with `repo: ""` (cache dir `hf/org/`, request for `org/`).
    /// Bug class: empty path segment accepted as a valid name.
    #[test]
    fn parse_hf_empty_repo_is_rejected() {
        assert!(ModelSource::parse("hf://org/").is_err());
        assert!(ModelSource::parse("hf://org//model.gguf").is_err());
    }

    /// `hf:///repo` has an empty org segment and must be refused.
    #[test]
    fn parse_hf_empty_org_is_rejected() {
        assert!(ModelSource::parse("hf:///repo").is_err());
    }

    // ========================================================================
    // md5_hash: avalanche and distribution properties
    // ========================================================================

    /// Single-bit difference must produce different hash (avalanche property).
    /// Bug class: hash function ignoring low bits of input bytes.
    #[test]
    fn md5_hash_single_byte_difference() {
        let h1 = md5_hash(b"aaaa");
        let h2 = md5_hash(b"aaab");
        assert_ne!(h1, h2, "Single byte change must produce different hash");
        // Verify reasonable bit spread (at least 8 bits differ)
        let diff_bits = (h1 ^ h2).count_ones();
        assert!(
            diff_bits >= 8,
            "Expected avalanche effect (>=8 bits differ), got {diff_bits}"
        );
    }

    /// Hash of all-zero bytes should not be zero (weak hash detection).
    /// Bug class: XOR-only hash returning zero for zero input.
    #[test]
    fn md5_hash_zero_bytes_nonzero() {
        let h = md5_hash(&[0u8; 100]);
        assert_ne!(h, 0, "Hash of zero bytes must not be zero");
    }

    /// Hash should be order-dependent (not a commutative operation).
    /// Bug class: hash treating input as a multiset rather than sequence.
    #[test]
    fn md5_hash_order_dependent() {
        let h1 = md5_hash(b"ab");
        let h2 = md5_hash(b"ba");
        assert_ne!(h1, h2, "Hash must be order-dependent");
    }

    /// Long input should not overflow or panic.
    /// Bug class: integer overflow in accumulator.
    #[test]
    fn md5_hash_large_input() {
        let data = vec![0xFFu8; 10_000];
        let h = md5_hash(&data);
        let _ = h; // No panic = pass
    }

    // ========================================================================
    // extract_shard_files: malformed JSON edge cases
    // ========================================================================

    /// Keys containing colons should not confuse the colon-based splitting.
    /// Bug class: rfind(':') matching inside tensor name instead of delimiter.
    #[test]
    fn extract_shard_files_colon_in_key() {
        let json = r#"{
            "weight_map": {
                "model:layer:0.weight": "shard-00001.safetensors"
            }
        }"#;
        let files = extract_shard_files(json);
        assert_eq!(files.len(), 1);
        assert!(files.contains("shard-00001.safetensors"));
    }

    /// Whitespace-heavy formatting should not break parsing.
    /// Bug class: trim not handling \r\n on Windows-style JSON.
    #[test]
    fn extract_shard_files_crlf_formatting() {
        let json = "{\r\n  \"weight_map\": {\r\n    \"a\": \"model-00001.safetensors\"\r\n  }\r\n}";
        let files = extract_shard_files(json);
        assert_eq!(files.len(), 1);
    }

    // ========================================================================
    // ========================================================================
