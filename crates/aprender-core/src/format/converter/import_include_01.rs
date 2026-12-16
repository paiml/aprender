/// Refuse a `qwen4_exp` checkpoint by name (same text as `aprender-serve`, one source
/// in `apr_format::qwen4_exp`). Reads only the sibling `config.json`.
fn refuse_qwen4_exp(model_path: &Path) -> Result<()> {
    let Some(cfg) = find_config_json(model_path) else {
        return Ok(());
    };
    let Ok(text) = fs::read_to_string(cfg) else {
        return Ok(());
    };
    let Ok(raw) = serde_json::from_str::<serde_json::Value>(&sanitize_hf_json(&text)) else {
        return Ok(());
    };
    match apr_format::qwen4_exp::refusal_for_json(&raw) {
        Some(message) => Err(AprenderError::FormatError { message }),
        None => Ok(()),
    }
}

/// Refuse Qwen4 GGUF / metadata architecture names (`qwen4exp`, `qwen4_moe`,
/// `qwen4_exp`, etc.) before tensor-evidence inference can misclassify them as
/// Qwen3 and emit a misleading `"may be malformed"` error (paiml/aprender#8079).
fn refuse_qwen4_arch(arch: Option<&str>) -> Result<()> {
    let Some(raw) = arch else {
        return Ok(());
    };
    if let Some(message) = apr_format::qwen4_exp::refusal_for(Some(raw), &[]) {
        return Err(AprenderError::FormatError { message });
    }
    let lower = raw.to_ascii_lowercase();
    if matches!(
        lower.as_str(),
        "qwen4exp" | "qwen4moe" | "qwen4_moe" | "qwen4_moe_text"
    ) {
        return Err(AprenderError::FormatError {
            message: apr_format::qwen4_exp::refusal_reason(
                &apr_format::qwen4_exp::UNSUPPORTED_OP_NAMES,
            ),
        });
    }
    Ok(())
}

/// Infer architecture from user option or model config string.
fn infer_architecture(user_arch: &Architecture, config_arch: Option<&str>) -> Architecture {
    if *user_arch != Architecture::Auto {
        return user_arch.clone();
    }
    config_arch
        .and_then(Architecture::from_model_type)
        .unwrap_or(Architecture::Auto)
}

/// CONTRACT: Tensor evidence is ground truth. Metadata strings are CLAIMS.
///
/// QK norm presence ⟹ Qwen3 (unique to Qwen3, never in Qwen2/LLaMA/Phi).
/// Attention bias presence ⟹ Qwen2 or Phi (never in Qwen3/LLaMA).
/// This is provable — logical implication, not heuristic.
///
/// GH-576 FIX: When user explicitly passed `--arch` (not auto),
/// the evidence check is informational only — we log a warning
/// but respect the user's choice. The override was incorrectly
/// replacing whisper (which has attention biases) with Qwen2.
fn verify_architecture_from_tensor_evidence<S: AsRef<str>>(
    metadata_arch: Architecture,
    tensor_names: impl Iterator<Item = S>,
    user_specified: bool,
) -> Architecture {
    // APR-EMBED-001 EG-6: EmbeddingGemma 2 carries QK norm too. Its exact
    // `general.architecture` string is the evidence, and Qwen3 naming would
    // mangle it.
    if metadata_arch == Architecture::EmbeddingGemma2 {
        return metadata_arch;
    }
    let mut has_qk_norm = false;
    let mut has_attn_bias = false;

    for name in tensor_names {
        let n = name.as_ref();
        if n.contains("attn_q_norm.weight") || n.contains("self_attn.q_norm.weight") {
            has_qk_norm = true;
        }
        if n.contains("attn_q.bias") || n.contains("self_attn.q_proj.bias") {
            has_attn_bias = true;
        }
        if has_qk_norm {
            break; // QK norm is conclusive, no need to scan further
        }
    }

    // GH-576: If user explicitly specified --arch, respect it.
    // Log evidence as informational but do NOT override.
    if user_specified {
        if has_qk_norm && metadata_arch != Architecture::Qwen3 {
            eprintln!(
                "[ARCH-EVIDENCE] Info: QK norm detected (suggests Qwen3), \
                 but respecting user-specified --arch {:?}",
                metadata_arch
            );
        }
        if has_attn_bias && !matches!(metadata_arch, Architecture::Qwen2 | Architecture::Phi) {
            eprintln!(
                "[ARCH-EVIDENCE] Info: attention bias detected (suggests Qwen2), \
                 but respecting user-specified --arch {:?}",
                metadata_arch
            );
        }
        return metadata_arch;
    }

    if has_qk_norm && metadata_arch != Architecture::Qwen3 {
        eprintln!(
            "[ARCH-EVIDENCE] Override: QK norm detected → Qwen3 (metadata claimed: {:?})",
            metadata_arch
        );
        return Architecture::Qwen3;
    }

    if has_attn_bias && !matches!(metadata_arch, Architecture::Qwen2 | Architecture::Phi) {
        eprintln!(
            "[ARCH-EVIDENCE] Override: attention bias detected → Qwen2 (metadata claimed: {:?})",
            metadata_arch
        );
        return Architecture::Qwen2;
    }

    metadata_arch
}

/// Emit warnings for unverified architectures; error in strict mode.
fn warn_unverified_architecture(arch: &Architecture, strict: bool) -> Result<()> {
    if arch.is_inference_verified() {
        return Ok(());
    }
    eprintln!(
        "[PMAT-224] WARNING: Architecture '{}' has not been verified for inference.",
        arch.display_name()
    );
    eprintln!(
        "[PMAT-224] Verified architectures: Qwen2, Qwen3, Qwen3.5, LLaMA, Phi. Use --strict to reject unverified."
    );
    if strict {
        return Err(AprenderError::FormatError {
            message: format!(
                "Architecture '{}' is not verified for inference (--strict mode). \
                 Remove --strict to import anyway, or specify --arch qwen2/llama.",
                arch.display_name()
            ),
        });
    }
    Ok(())
}

/// Validate F32 tensors against layout contract.
///
/// Provable precondition: tensors map must be non-empty.
#[provable_contracts_macros::requires(!tensors.is_empty())]
fn validate_contract_f32(
    layout: &crate::format::layout_contract::LayoutContract,
    tensors: &BTreeMap<String, (Vec<f32>, Vec<usize>)>,
    vocab_size: usize,
    hidden_dim: usize,
    strict: bool,
) -> Result<()> {
    if vocab_size == 0 || hidden_dim == 0 {
        eprintln!(
            "[CONTRACT] WARNING: Cannot validate contract - missing vocab_size or hidden_dim"
        );
        return Ok(());
    }
    for (name, (_data, shape)) in tensors {
        if let Err(e) = layout.validate_apr_shape(name, shape, vocab_size, hidden_dim) {
            eprintln!(
                "[CONTRACT-VIOLATION] {}: {} (see contracts/tensor-layout-v1.yaml)",
                name, e
            );
            if strict {
                return Err(AprenderError::FormatError {
                    message: format!("Contract violation: {e}"),
                });
            }
        }
    }
    eprintln!(
        "[CONTRACT] Validated {} tensors against tensor-layout-v1.yaml (vocab={}, hidden={})",
        tensors.len(),
        vocab_size,
        hidden_dim
    );
    Ok(())
}

include!("source_load_result.rs");
include!("tokenizer_loader.rs");
include!("safe_tensors_load_result.rs");
include!("tensor_accumulator.rs");
include!("import_tests_infer.rs");
