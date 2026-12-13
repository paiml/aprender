
// ============================================================================
// is_legacy_gguf_quant tests (GH-219)
// ============================================================================

// PMAT-782: Q4_0/Q4_1/Q5_0 GPU GEMV kernels now use the correct GGML "candle"
// interleaved nibble layout and PASS the cpu↔gpu parity gate (cosine≈0.9998), so
// they are GPU-eligible. Q5_1 has NO GPU kernel and stays gated.

#[test]
fn test_is_legacy_gguf_quant_q4_0_gh219() {
    assert!(!is_legacy_gguf_quant(2)); // Q4_0 — fixed candle layout, GPU-eligible
}

#[test]
fn test_is_legacy_gguf_quant_q4_1_gh219() {
    assert!(!is_legacy_gguf_quant(3)); // Q4_1 — PMAT-782 candle layout, GPU-eligible
}

#[test]
fn test_is_legacy_gguf_quant_q5_0_gh219() {
    assert!(!is_legacy_gguf_quant(6)); // Q5_0 — fixed candle layout, GPU-eligible
}

/// #3885: this row asserted Q5_1 was gated to CPU, which was true until Q5_1
/// got a GEMV kernel measured EXACT against the CPU decoder on device (64 rows,
/// 0.000e0, with the 5th bit and the affine min each planted and proven RED).
/// It is now the CONVERSE: Q5_1 is GPU-eligible, on the same terms that moved
/// Q4_1 and Q5_0 above it. The row is re-aimed, not deleted — the property it
/// guards (a type without a verified kernel must gate to CPU) still needs an
/// example, and IQ3_XXS below carries it.
#[test]
fn test_is_legacy_gguf_quant_q5_1_gh219() {
    assert!(!is_legacy_gguf_quant(7)); // Q5_1 — #3885 GEMV kernel, GPU-eligible
}

/// The property `test_is_legacy_gguf_quant_q5_1_gh219` used to carry, on a type
/// that genuinely has no kernel. It was IQ3_XXS(18) until #3963 measured
/// IQ3_XXS's kernel; re-aimed at IQ2_XS(17), a real ggml type with no GPU kernel.
#[test]
fn test_is_legacy_gguf_quant_gates_a_type_with_no_kernel() {
    assert!(is_legacy_gguf_quant(17)); // IQ2_XS — no GPU GEMV kernel
}

#[test]
fn test_is_legacy_gguf_quant_non_legacy_types_gh219() {
    // GPU-eligible types (have a real WeightQuantType GEMV kernel) → NOT gated.
    // Q4_K = 12, Q5_K = 13, Q6_K = 14, Q8_0 = 8, F32 = 0
    assert!(!is_legacy_gguf_quant(0));  // F32
    assert!(!is_legacy_gguf_quant(8));  // Q8_0
    assert!(!is_legacy_gguf_quant(12)); // Q4_K
    assert!(!is_legacy_gguf_quant(13)); // Q5_K
    assert!(!is_legacy_gguf_quant(14)); // Q6_K
    // PMAT-783 gated F16(1) because no GGUF GPU GEMV kernel existed and
    // resolve_qtype would have read it as Q4K garbage. #3477 wrote that kernel
    // and measured it (217/217 exact, `88d25d265`), and #3850 replaced the
    // silent Q4K fallback with a refusal, so both halves of that reasoning are
    // now addressed rather than assumed.
    assert!(!is_legacy_gguf_quant(1));
    assert!(!is_legacy_gguf_quant(30)); // BF16 — #3908 GEMV kernel, measured 0 ULP
}

#[test]
fn test_is_legacy_gguf_quant_edge_values_gh219() {
    // PMAT-783: every type WITHOUT a verified GPU kernel fails closed to CPU.
    assert!(is_legacy_gguf_quant(4)); // Q4_2 (removed) — no kernel
    assert!(is_legacy_gguf_quant(5)); // Q4_3 (removed) — no kernel
    assert!(!is_legacy_gguf_quant(10)); // Q2_K — #3960 GEMV kernel
    assert!(!is_legacy_gguf_quant(11)); // Q3_K — #8599 GEMV kernel
    assert!(is_legacy_gguf_quant(100)); // IQ* / unknown — no kernel
    assert!(is_legacy_gguf_quant(u32::MAX));
}

// ============================================================================
// log_cpu_backend tests (GH-219)
// ============================================================================

#[test]
fn test_log_cpu_backend_not_verbose_gh219() {
    // Should return immediately without printing
    log_cpu_backend(false, false);
    log_cpu_backend(false, true);
}

#[test]
fn test_log_cpu_backend_verbose_legacy_gh219() {
    log_cpu_backend(true, true);
}

#[test]
fn test_log_cpu_backend_verbose_non_legacy_gh219() {
    log_cpu_backend(true, false);
}

// ============================================================================
// clean_model_output tests (GH-219)
// ============================================================================

#[test]
fn test_clean_model_output_strips_im_start_assistant_newline_gh219() {
    let raw = "<|im_start|>assistant\nHello world";
    assert_eq!(clean_model_output(raw), "Hello world");
}

#[test]
fn test_clean_model_output_strips_im_start_assistant_no_newline_gh219() {
    let raw = "<|im_start|>assistantHello world";
    assert_eq!(clean_model_output(raw), "Hello world");
}

#[test]
fn test_clean_model_output_strips_im_end_gh219() {
    let raw = "Hello world<|im_end|>";
    assert_eq!(clean_model_output(raw), "Hello world");
}

#[test]
fn test_clean_model_output_strips_endoftext_gh219() {
    let raw = "Hello world<|endoftext|>";
    assert_eq!(clean_model_output(raw), "Hello world");
}

#[test]
fn test_clean_model_output_strips_multiple_markers_gh219() {
    let raw = "<|im_start|>assistant\nHello<|im_end|><|endoftext|>";
    assert_eq!(clean_model_output(raw), "Hello");
}

#[test]
fn test_clean_model_output_trims_whitespace_gh219() {
    let raw = "  Hello world  ";
    assert_eq!(clean_model_output(raw), "Hello world");
}

#[test]
fn test_clean_model_output_empty_after_strip_gh219() {
    let raw = "<|im_start|>assistant\n<|im_end|><|endoftext|>";
    assert_eq!(clean_model_output(raw), "");
}

#[test]
fn test_clean_model_output_no_markers_gh219() {
    let raw = "Hello, how are you?";
    assert_eq!(clean_model_output(raw), "Hello, how are you?");
}

#[test]
fn test_clean_model_output_preserves_content_markers_gh219() {
    // Content with angle brackets that aren't ChatML markers
    let raw = "The formula is <x> + <y> = <z>";
    assert_eq!(clean_model_output(raw), "The formula is <x> + <y> = <z>");
}

#[test]
fn test_clean_model_output_empty_input_gh219() {
    assert_eq!(clean_model_output(""), "");
}

// ============================================================================
// tok_per_sec tests (GH-219)
// ============================================================================

#[test]
fn test_tok_per_sec_normal_gh219() {
    // 100 tokens in 1000ms = 100 tok/s
    let tps = tok_per_sec(100, 1000.0);
    assert!((tps - 100.0).abs() < 0.01);
}

#[test]
fn test_tok_per_sec_fast_gh219() {
    // 50 tokens in 100ms = 500 tok/s
    let tps = tok_per_sec(50, 100.0);
    assert!((tps - 500.0).abs() < 0.01);
}

#[test]
fn test_tok_per_sec_zero_time_gh219() {
    let tps = tok_per_sec(10, 0.0);
    // Should handle divide by zero gracefully (infinity or 0)
    assert!(tps.is_infinite() || tps == 0.0);
}

#[test]
fn test_tok_per_sec_zero_tokens_gh219() {
    let tps = tok_per_sec(0, 1000.0);
    assert!((tps - 0.0).abs() < 0.01);
}

#[test]
fn test_tok_per_sec_single_token_gh219() {
    // 1 token in 50ms = 20 tok/s
    let tps = tok_per_sec(1, 50.0);
    assert!((tps - 20.0).abs() < 0.01);
}

// ============================================================================
// InferenceResult struct tests (GH-219)
// ============================================================================

#[test]
fn test_inference_result_debug_gh219() {
    let result = InferenceResult {
        generation_ms: None,
        text: "Hello".to_string(),
        tokens: vec![1, 2, 3],
        input_token_count: 1,
        generated_token_count: 2,
        inference_ms: 50.0,
        tok_per_sec: 40.0,
        load_ms: 10.0,
        format: "Mock".to_string(),
        used_gpu: false,
        gpu_attempted: false,
    };
    let debug = format!("{:?}", result);
    assert!(debug.contains("Hello"));
    assert!(debug.contains("Mock"));
}

#[test]
fn test_inference_result_clone_gh219() {
    let result = InferenceResult {
        generation_ms: None,
        text: "test".to_string(),
        tokens: vec![100, 101],
        input_token_count: 0,
        generated_token_count: 2,
        inference_ms: 25.0,
        tok_per_sec: 80.0,
        load_ms: 5.0,
        format: "GGUF".to_string(),
        used_gpu: true,
        gpu_attempted: true,
    };
    let cloned = result.clone();
    assert_eq!(cloned.text, result.text);
    assert_eq!(cloned.tokens, result.tokens);
    assert_eq!(cloned.used_gpu, result.used_gpu);
}

// ============================================================================
// validate_model_path tests (GH-219)
// ============================================================================

#[test]
fn test_validate_model_path_traversal_gh219() {
    let path = std::path::Path::new("/tmp/../etc/passwd");
    let result = validate_model_path(path);
    assert!(result.is_err());
    let err = result.unwrap_err().to_string();
    assert!(err.contains("traversal") || err.contains(".."));
}

#[test]
fn test_validate_model_path_invalid_extension_gh219() {
    // Create a temp file with invalid extension
    let path = std::path::Path::new("/tmp/test_file.txt");
    std::fs::write(path, b"test").ok();
    let result = validate_model_path(path);
    assert!(result.is_err());
    let _ = std::fs::remove_file(path);
}

#[test]
fn test_validate_model_path_no_extension_gh219() {
    let path = std::path::Path::new("/tmp/modelfile");
    std::fs::write(path, b"test").ok();
    let result = validate_model_path(path);
    assert!(result.is_err());
    let _ = std::fs::remove_file(path);
}

#[test]
fn test_validate_model_path_valid_gguf_gh219() {
    let path = std::path::Path::new("/tmp/test_model_gh219.gguf");
    std::fs::write(path, b"test data for gguf").ok();
    let result = validate_model_path(path);
    assert!(result.is_ok());
    let _ = std::fs::remove_file(path);
}

#[test]
fn test_validate_model_path_valid_safetensors_gh219() {
    let path = std::path::Path::new("/tmp/test_model_gh219.safetensors");
    std::fs::write(path, b"test data").ok();
    let result = validate_model_path(path);
    assert!(result.is_ok());
    let _ = std::fs::remove_file(path);
}

#[test]
fn test_validate_model_path_valid_apr_gh219() {
    let path = std::path::Path::new("/tmp/test_model_gh219.apr");
    std::fs::write(path, b"test data").ok();
    let result = validate_model_path(path);
    assert!(result.is_ok());
    let _ = std::fs::remove_file(path);
}

#[test]
fn test_validate_model_path_valid_bin_gh219() {
    let path = std::path::Path::new("/tmp/test_model_gh219.bin");
    std::fs::write(path, b"test data").ok();
    let result = validate_model_path(path);
    assert!(result.is_ok());
    let _ = std::fs::remove_file(path);
}

#[test]
fn test_validate_model_path_valid_json_gh219() {
    let path = std::path::Path::new("/tmp/test_model_gh219.json");
    std::fs::write(path, b"{}").ok();
    let result = validate_model_path(path);
    assert!(result.is_ok());
    let _ = std::fs::remove_file(path);
}

#[test]
fn test_validate_model_path_nonexistent_gh219() {
    let path = std::path::Path::new("/tmp/definitely_does_not_exist_gh219.gguf");
    let result = validate_model_path(path);
    assert!(result.is_err());
}

#[test]
fn test_validate_model_path_directory_gh219() {
    let path = std::path::Path::new("/tmp");
    // /tmp has no model extension, so it fails on extension check first
    let result = validate_model_path(path);
    assert!(result.is_err());
}

// ============================================================================
// print_gguf_verbose_info smoke test (GH-219)
// No panic with various architecture strings
// ============================================================================

// Note: print_gguf_verbose_info requires OwnedQuantizedModel which can't be
// constructed without actual GGUF data, so we test the architecture matching
// logic directly via the `match` arm equivalents:

#[test]
fn test_gguf_arch_matching_logic_gh219() {
    let test_cases = vec![
        ("qwen2", "Qwen2"),
        ("qwen", "Qwen2"),
        ("llama", "LLaMA"),
        ("mistral", "Mistral"),
        ("phi", "Phi"),
        ("phi3", "Phi"),
        ("unknown_arch", "Transformer"),
        ("", "Transformer"),
    ];
    for (input, expected) in test_cases {
        let result = match input.to_lowercase().as_str() {
            "qwen2" | "qwen" => "Qwen2",
            "llama" => "LLaMA",
            "mistral" => "Mistral",
            "phi" | "phi3" => "Phi",
            _ => "Transformer",
        };
        assert_eq!(result, expected, "Arch '{}' should map to '{}'", input, expected);
    }
}

// ============================================================================
// mock_config and InferenceConfig builder tests (GH-219)
// ============================================================================

#[test]
fn test_mock_config_creates_valid_config_gh219() {
    let config = mock_config("Hello world");
    assert_eq!(config.prompt.as_deref(), Some("Hello world"));
    assert_eq!(config.max_tokens, 16);
    assert!(config.use_mock_backend);
}

#[test]
fn test_mock_config_empty_prompt_gh219() {
    let config = mock_config("");
    assert_eq!(config.prompt.as_deref(), Some(""));
    assert!(config.use_mock_backend);
}

#[test]
fn test_inference_config_with_mock_backend_gh219() {
    let config = InferenceConfig::new("/dev/null").with_mock_backend();
    assert!(config.use_mock_backend);
}

// ============================================================================
// run_mock_inference tests (GH-219)
// ============================================================================

#[test]
fn test_run_mock_inference_basic_gh219() {
    let config = mock_config("What is Rust?");
    let result = run_mock_inference(&config).unwrap();
    assert_eq!(result.format, "Mock");
    assert!(!result.used_gpu);
    assert!(result.text.contains("mock response for:"));
    assert!(result.text.contains("What is Rust?"));
    assert_eq!(result.load_ms, 10.0);
    assert!(result.inference_ms > 0.0);
    assert!(result.tok_per_sec > 0.0);
}

#[test]
fn test_run_mock_inference_with_tokens_gh219() {
    let config = InferenceConfig::new("/dev/null")
        .with_input_tokens(vec![1, 2, 3])
        .with_max_tokens(8)
        .with_mock_backend();
    let result = run_mock_inference(&config).unwrap();
    assert_eq!(result.input_token_count, 3);
    assert_eq!(result.generated_token_count, 8);
    // Total tokens = input (3) + generated (8) = 11
    assert_eq!(result.tokens.len(), 11);
}

#[test]
fn test_run_mock_inference_negative_temperature_gh219() {
    let mut config = mock_config("test");
    config.temperature = -1.0;
    let result = run_mock_inference(&config);
    assert!(result.is_err());
}

#[test]
fn test_run_mock_inference_zero_max_tokens_gh219() {
    let config = InferenceConfig::new("/dev/null")
        .with_prompt("test")
        .with_max_tokens(0)
        .with_mock_backend();
    let result = run_mock_inference(&config);
    assert!(result.is_err());
}

#[test]
fn test_run_mock_inference_no_prompt_no_tokens_gh219() {
    let config = InferenceConfig::new("/dev/null")
        .with_max_tokens(4)
        .with_mock_backend();
    let result = run_mock_inference(&config).unwrap();
    // Falls back to BOS token [1]
    assert_eq!(result.input_token_count, 1);
}

#[test]
fn test_run_mock_inference_max_tokens_capped_gh219() {
    let config = InferenceConfig::new("/dev/null")
        .with_prompt("test")
        .with_max_tokens(1000) // Capped to 32 by mock
        .with_mock_backend();
    let result = run_mock_inference(&config).unwrap();
    assert_eq!(result.generated_token_count, 32); // min(1000, 32) = 32
}

#[test]
fn test_run_mock_inference_trace_output_gh219() {
    let trace_path = "/tmp/realizar_mock_trace_gh219.json";
    let config = InferenceConfig::new("/dev/null")
        .with_prompt("trace test")
        .with_max_tokens(4)
        .with_trace_output(trace_path)
        .with_mock_backend();
    let result = run_mock_inference(&config).unwrap();
    assert_eq!(result.format, "Mock");

    // Verify trace file was written
    let trace_content = std::fs::read_to_string(trace_path).unwrap();
    assert!(trace_content.contains("\"mock\": true"));
    assert!(trace_content.contains("\"input_tokens\":"));
    let _ = std::fs::remove_file(trace_path);
}
