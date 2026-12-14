use super::*;

// ---------------------------------------------------------------------------
// is_auto_exempt — length boundaries
// ---------------------------------------------------------------------------

#[test]
fn test_is_auto_exempt_short_boundary_le_4() {
    for name in ["", "a", "ab", "abc", "abcd", "_", "a_b", "a_bc", "____"] {
        assert!(
            is_auto_exempt(name),
            "expected short name '{name}' (len {}) to be auto-exempt",
            name.len()
        );
    }
}

#[test]
fn test_is_auto_exempt_length_5_with_underscore_rejected() {
    // Length 5 enters the underscore branch rather than short-circuiting at len <= 4.
    for name in ["a_bcd", "x_yzw", "fn_ab", "op_v2"] {
        assert!(
            !is_auto_exempt(name),
            "expected 5-char compound '{name}' without exempt affix to be rejected"
        );
    }
}

#[test]
fn test_is_auto_exempt_single_word_length_15_vs_16_boundary() {
    let len15 = "abcdefghijklmno";
    let len16 = "abcdefghijklmnop";
    assert_eq!(len15.len(), 15);
    assert_eq!(len16.len(), 16);

    assert!(is_auto_exempt(len15));
    assert!(!is_auto_exempt(len16));
    assert!(!is_auto_exempt("flashattentionv2"));
    assert!(!is_auto_exempt("quantizedmatmulkernel"));
}

// ---------------------------------------------------------------------------
// is_auto_exempt — compound names & false-positive rejections
// ---------------------------------------------------------------------------

#[test]
fn test_is_auto_exempt_compound_affix_matches() {
    for name in [
        "is_finite",
        "has_weights",
        "get_shape",
        "set_device",
        "compute_rmsnorm",
        "validate_layer",
        "attention_weight",
        "rope_tolerance",
        "cache_size",
        "get_layer_count",
    ] {
        assert!(
            is_auto_exempt(name),
            "expected compound name '{name}' to be auto-exempt"
        );
    }
}

#[test]
fn test_is_auto_exempt_false_positive_rejections() {
    // Domain functions and near-misses that share substrings with exempt rules
    // must NOT be auto-exempted.
    for name in [
        "ssm_scan",
        "matmul_kernel",
        "flash_attention",
        "rmsnorm_forward",
        "softmax_backward",
        "silu_activation",
        "cross_entropy_loss",
        "kv_cache_update",
        "island_model",
        "setup_kernel",
        "without_bias",
        "non_default_impl",
        "custom_defaults",
        "my_clone",
        "zero_copy",
        "tensor_shapes",
        "item_counts",
        "layer_sizes",
        "do_get_kernel",
        "un_set_bit",
    ] {
        assert!(
            !is_auto_exempt(name),
            "expected domain/near-miss name '{name}' NOT to be auto-exempt"
        );
    }
}

// ---------------------------------------------------------------------------
// is_exact_exempt
// ---------------------------------------------------------------------------

#[test]
fn test_is_exact_exempt_known_entries() {
    // Includes first ("abort"), last ("zero"), and interior sorted entries.
    for name in [
        "abort",
        "clone",
        "default",
        "dequantize",
        "eq",
        "forward",
        "len",
        "length",
        "lenient",
        "mul",
        "quantize",
        "softmax",
        "transpose",
        "unregister",
        "unsubscribe",
        "zero",
    ] {
        assert!(
            is_exact_exempt(name),
            "expected '{name}' to be in exact-exempt list"
        );
    }
}

#[test]
fn test_is_exact_exempt_boundaries_and_false_positives() {
    for name in [
        "",
        "a",
        "aborts",
        "zeros",
        "zzzz",
        "Abort",
        "DEFAULT",
        "Zero",
        "is",
        "get",
        "set",
        "new",
        "rmsnorm",
        "matmul",
        "flash_attention",
        "softmax_backward",
        "my_clone",
    ] {
        assert!(
            !is_exact_exempt(name),
            "expected '{name}' NOT to match exact-exempt list"
        );
    }
}

// ---------------------------------------------------------------------------
// matches_prefix
// ---------------------------------------------------------------------------

#[test]
fn test_matches_prefix_valid_prefixes() {
    // Includes first ("apply_"), last ("with_"), and representative entries.
    for name in [
        "apply_mask",
        "as_slice",
        "bench_matmul",
        "build_graph",
        "calculate_loss",
        "can_fuse",
        "check_bounds",
        "clone_into_buf",
        "compute_grad",
        "convert_dtype",
        "create_session",
        "default_eps",
        "emit_event",
        "exec_kernel",
        "extract_features",
        "find_root",
        "format_report",
        "from_bytes",
        "generate_ids",
        "get_tensor",
        "handle_error",
        "has_bias",
        "hash_key",
        "into_owned",
        "is_empty",
        "load_weights",
        "lookup_token",
        "make_layer",
        "must_succeed",
        "needs_pad",
        "new_tensor",
        "next_batch",
        "on_step",
        "parse_header",
        "prev_token",
        "print_summary",
        "process_chunk",
        "render_svg",
        "resolve_path",
        "run_epoch",
        "save_model",
        "search_index",
        "set_lr",
        "should_stop",
        "test_helper",
        "to_f32",
        "transform_input",
        "try_decode",
        "validate_shape",
        "with_capacity",
        "is_",
        "with_",
    ] {
        assert!(
            matches_prefix(name),
            "expected '{name}' to match an exempt prefix"
        );
    }
}

#[test]
fn test_matches_prefix_false_positives_and_boundaries() {
    for name in [
        "",
        "_",
        "is",
        "get",
        "set",
        "new",
        "with",
        "apply",
        "compute",
        "island_model",
        "getter_fn",
        "setup_layer",
        "newton_step",
        "without_norm",
        "format",
        "_is_valid",
        "_get_value",
        "my_is_valid",
        "do_compute_loss",
        "foo_with",
        "Is_valid",
        "GET_value",
        "bar_ref",
        "baz_count",
    ] {
        assert!(
            !matches_prefix(name),
            "expected '{name}' NOT to match any exempt prefix"
        );
    }
}

// ---------------------------------------------------------------------------
// matches_suffix
// ---------------------------------------------------------------------------

#[test]
fn test_matches_suffix_valid_suffixes() {
    // Includes first ("_as"), last ("_with"), and representative entries.
    for name in [
        "cast_as",
        "flush_async",
        "element_at",
        "sort_by",
        "layer_config",
        "token_count",
        "raw_data",
        "use_default",
        "last_error",
        "scale_factor",
        "debug_flag",
        "wait_for",
        "load_from",
        "node_id",
        "found_in",
        "row_index",
        "model_info",
        "values_iter",
        "cache_key",
        "op_kind",
        "seq_len",
        "log_level",
        "mem_limit",
        "layer_list",
        "vocab_map",
        "eval_mode",
        "slice_mut",
        "layer_name",
        "size_of",
        "value_opt",
        "unwrap_or",
        "weights_path",
        "l2_penalty",
        "dropout_prob",
        "data_ptr",
        "learning_rate",
        "data_ref",
        "step_result",
        "param_set",
        "hidden_size",
        "model_state",
        "exit_status",
        "as_str",
        "label_string",
        "run_sync",
        "grad_threshold",
        "write_to",
        "norm_tolerance",
        "dtype_type",
        "scalar_value",
        "to_vec",
        "attn_weight",
        "merge_with",
        "_as",
        "_with",
    ] {
        assert!(
            matches_suffix(name),
            "expected '{name}' to match an exempt suffix"
        );
    }
}

#[test]
fn test_matches_suffix_false_positives_and_boundaries() {
    for name in [
        "",
        "_",
        "as",
        "ref",
        "mut",
        "count",
        "with",
        "size",
        "rate",
        "unref",
        "commut",
        "discount",
        "herewith",
        "resize",
        "iterate",
        "ref_count_extra",
        "size_bytes",
        "count_items",
        "with_bar",
        "foo_refs",
        "bar_counts",
        "baz_sizes",
        "custom_defaults",
        "tensor_shape",
        "foo_REF",
        "bar_Count",
        "baz_WITH",
        "is_ready",
        "compute_kernel",
    ] {
        assert!(
            !matches_suffix(name),
            "expected '{name}' NOT to match any exempt suffix"
        );
    }
}
