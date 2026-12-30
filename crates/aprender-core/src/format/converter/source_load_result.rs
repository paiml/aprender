/// Resolve GGUF tokenizer: use embedded, external, or error.
fn resolve_gguf_tokenizer(
    embedded: &GgufTokenizer,
    gguf_path: &Path,
    external_path: Option<&Path>,
) -> Result<GgufTokenizer> {
    if !embedded.vocabulary.is_empty() {
        if embedded.merges.is_empty() {
            eprintln!(
                "[PMAT-232] WARNING: GGUF file has vocabulary but no BPE merges. \
                 Text encoding may fail for multi-character tokens."
            );
        } else {
            eprintln!(
                "[PMAT-232] Tokenizer validated: {} vocab tokens, {} merge rules",
                embedded.vocabulary.len(),
                embedded.merges.len()
            );
        }
        return Ok(embedded.clone());
    }
    // No embedded tokenizer — try external
    if let Some(tokenizer_path) = external_path {
        eprintln!(
            "[PMAT-232] GGUF has no embedded tokenizer, trying external: {}",
            tokenizer_path.display()
        );
        return load_tokenizer_from_explicit_path(tokenizer_path).ok_or_else(|| {
            AprenderError::FormatError {
                message: format!(
                    "Failed to load external tokenizer from '{}'. \
                     Ensure the file is a valid HuggingFace tokenizer.json.",
                    tokenizer_path.display()
                ),
            }
        });
    }
    Err(AprenderError::FormatError {
        message: format!(
            "GGUF file '{}' has no embedded tokenizer vocabulary. \
             Solutions: (1) Use a GGUF with embedded tokenizer, or \
             (2) Provide --tokenizer /path/to/tokenizer.json, or \
             (3) Use SafeTensors format with sibling tokenizer.json, or \
             (4) Import from HuggingFace source: apr import hf://ORG/REPO -o model.apr",
            gguf_path.display()
        ),
    })
}

/// Get XDG cache directory or fallback.
fn get_xdg_cache_dir() -> PathBuf {
    std::env::var("XDG_CACHE_HOME")
        .ok()
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            std::env::var("HOME")
                .map(|h| PathBuf::from(h).join(".cache"))
                .unwrap_or_else(|_| PathBuf::from(".cache"))
        })
}

/// Get `HuggingFace` cache directory.
fn get_hf_cache_dir() -> PathBuf {
    std::env::var("HF_HOME")
        .ok()
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            std::env::var("HOME")
                .map(|h| PathBuf::from(h).join(".cache").join("huggingface"))
                .unwrap_or_else(|_| PathBuf::from(".cache").join("huggingface"))
        })
}

/// Check aprender cache for a file.
fn find_in_aprender_cache(
    cache_base: &Path,
    org: &str,
    repo: &str,
    filename: &str,
) -> Option<PathBuf> {
    let apr_cache = cache_base
        .join("aprender")
        .join("hf")
        .join(org)
        .join(repo)
        .join(filename);
    apr_cache.exists().then_some(apr_cache)
}

/// Check `HuggingFace` hub cache for a file.
fn find_in_hf_hub_cache(
    cache_base: &Path,
    org: &str,
    repo: &str,
    filename: &str,
) -> Option<PathBuf> {
    let hf_cache = cache_base
        .join("hub")
        .join(format!("models--{org}--{repo}"));

    if !hf_cache.exists() {
        return None;
    }

    let snapshot_dir = hf_cache.join("snapshots");
    let entries = fs::read_dir(&snapshot_dir).ok()?;

    for entry in entries.flatten() {
        let file_path = entry.path().join(filename);
        if file_path.exists() {
            return Some(file_path);
        }
    }
    None
}

/// Get the APR CLI cache directory (~/.apr/cache/hf/).
///
/// This is where `apr pull` stores downloaded models (sharded SafeTensors, etc.).
/// Separate from the library cache (`~/.cache/aprender/hf/`).
fn get_apr_cache_dir() -> Option<PathBuf> {
    std::env::var("HOME")
        .ok()
        .map(|h| PathBuf::from(h).join(".apr").join("cache").join("hf"))
}

/// Find a model file in standard cache locations
fn find_in_cache(org: &str, repo: &str, filename: &str) -> Option<PathBuf> {
    let cache_paths = [get_xdg_cache_dir(), get_hf_cache_dir()];

    for cache_base in &cache_paths {
        if let Some(path) = find_in_aprender_cache(cache_base, org, repo, filename) {
            return Some(path);
        }
        if let Some(path) = find_in_hf_hub_cache(cache_base, org, repo, filename) {
            return Some(path);
        }
    }

    // GH-279-2: Check ~/.apr/cache/hf/ (where `apr pull` stores sharded models)
    if let Some(apr_cache_base) = get_apr_cache_dir() {
        let apr_path = apr_cache_base.join(org).join(repo).join(filename);
        if apr_path.exists() {
            return Some(apr_path);
        }
    }

    None
}

/// Download a file from HuggingFace Hub
#[cfg(feature = "hf-hub-integration")]
fn download_from_hf(repo_id: &str, filename: &str) -> Result<PathBuf> {
    use hf_hub::api::sync::ApiBuilder;

    // Build API client (uses HF_TOKEN if available)
    let token = std::env::var("HF_TOKEN").ok();
    let mut builder = ApiBuilder::new();
    if let Some(t) = token {
        builder = builder.with_token(Some(t));
    }

    let api = builder.build().map_err(|e| {
        let resource = format!("{repo_id}/{filename}");
        let err = parse_import_error(&e.to_string(), &resource);
        AprenderError::from(err)
    })?;

    // Get repo handle
    let repo = api.model(repo_id.to_string());

    // Download the file (GH-129: parse error for actionable messages)
    let path = repo.get(filename).map_err(|e| {
        let resource = format!("{repo_id}/{filename}");
        let err = parse_import_error(&e.to_string(), &resource);
        AprenderError::from(err)
    })?;

    Ok(path)
}

/// Result of loading source tensors (may include tokenizer data)
#[derive(Debug)]
pub(crate) struct SourceLoadResult {
    /// Tensor data (name -> (data, shape))
    pub(crate) tensors: BTreeMap<String, (Vec<f32>, Vec<usize>)>,
    /// GH-205 + GH-353: Raw F16/BF16 tensor bytes for passthrough (name -> (bytes, shape, is_bf16))
    /// Tensors in this map should NOT be converted - write raw to APR
    pub(crate) f16_raw_tensors: BTreeMap<String, (Vec<u8>, Vec<usize>, bool)>,
    /// Tokenizer data (only present for GGUF files)
    pub(crate) tokenizer: Option<GgufTokenizer>,
    /// Model config (CRITICAL for inference - from GGUF)
    pub(crate) model_config: Option<GgufModelConfig>,
    /// PMAT-223: User metadata from SafeTensors `__metadata__` section
    pub(crate) user_metadata: UserMetadata,
}

/// Sanitize non-standard JSON from HuggingFace config files (GH-268).
///
/// Some HuggingFace models (e.g., Mamba2 variants) include JavaScript literals
/// like `Infinity`, `-Infinity`, and `NaN` which are not valid JSON.
/// This function replaces them with JSON-compatible equivalents before parsing.
pub fn sanitize_hf_json(content: &str) -> String {
    // Replace -Infinity BEFORE Infinity to avoid partial match
    content
        .replace("-Infinity", "-1e308")
        .replace("Infinity", "1e308")
        .replace("NaN", "null")
}

/// Look up a `u64` JSON field by trying multiple key aliases in order.
///
/// Returns the first matching key's value as `usize`, or `None` if no alias matches.
/// This is the data-driven replacement for the repeated pattern:
///   `json.get("primary").or_else(|| json.get("alias1")).and_then(Value::as_u64).map(|v| v as usize)`
fn json_usize_with_aliases(json: &serde_json::Value, keys: &[&str]) -> Option<usize> {
    keys.iter()
        .find_map(|&k| json.get(k))
        .and_then(serde_json::Value::as_u64)
        .map(|v| v as usize)
}

/// Look up an `f64` JSON field by trying multiple key aliases in order.
///
/// Returns the first matching key's value as `f64`, or `None`.
fn json_f64_opt_with_aliases(json: &serde_json::Value, keys: &[&str]) -> Option<f64> {
    keys.iter()
        .find_map(|&k| json.get(k))
        .and_then(serde_json::Value::as_f64)
}

/// HuggingFace config.json field alias table.
///
/// Each entry maps a semantic field to its known key names across architectures.
/// GH-235: GPT-2 uses n_embd, n_head, n_layer, n_inner, n_positions.
/// GH-265: BLOOM, GPT-Neo, OPT, GPT-BigCode also use non-standard key names.
const CONFIG_ALIASES_HIDDEN_SIZE: &[&str] = &["hidden_size", "n_embd", "n_embed", "d_model"];
const CONFIG_ALIASES_NUM_LAYERS: &[&str] = &["num_hidden_layers", "n_layer", "num_layers"];
const CONFIG_ALIASES_NUM_HEADS: &[&str] = &[
    "num_attention_heads",
    "n_head",
    "num_heads",
    "encoder_attention_heads",
    "decoder_attention_heads",
];
const CONFIG_ALIASES_INTERMEDIATE: &[&str] = &["intermediate_size", "n_inner", "ffn_dim"];
const CONFIG_ALIASES_MAX_POS: &[&str] = &["max_position_embeddings", "n_positions", "n_ctx"];
/// GH-278: LLaMA/Qwen use "rms_norm_eps", GPT-2/BERT use "layer_norm_epsilon".
const CONFIG_ALIASES_NORM_EPS: &[&str] = &["rms_norm_eps", "layer_norm_epsilon", "layer_norm_eps"];

/// Locate the `config.json` belonging to `model_path`.
///
/// #2392 (dogfood 0.63.0, finding 6, second half): this used to accept only a
/// bare sibling `config.json`. The Pacha cache stores everything for one model
/// under a shared hash stem — `<hash>.safetensors`, `<hash>.tokenizer.json`,
/// `<hash>.config.json` — and `tokenizer_loader.rs` in this same binary
/// explicitly understands that layout ("[BUG-TOK-002] Found tokenizer at Pacha
/// cache path"). The config loader did not, so `apr convert` on a Pacha model
/// silently fell back to shape inference and produced an APR with no
/// `num_heads`/`num_kv_heads`/`rope_theta` — which `apr run` then rejected with
/// "C-03: APR model missing 'num_heads' metadata" even though every one of those
/// values was sitting in a file next to the weights.
fn find_config_json(model_path: &Path) -> Option<PathBuf> {
    let standard = model_path.with_file_name("config.json");
    if standard.exists() {
        return Some(standard);
    }
    // Pacha cache layout: `<stem>.config.json`, same stem rule the tokenizer
    // loader uses (strip trailing extensions like `.converted` from the stem).
    let stem = model_path.file_stem()?.to_str()?;
    let base_stem = stem.split('.').next().unwrap_or(stem);
    let pacha = model_path.with_file_name(format!("{base_stem}.config.json"));
    if pacha.exists() {
        eprintln!(
            "[#2392] Found model config at Pacha cache path: {}",
            pacha.display()
        );
        return Some(pacha);
    }
    None
}

/// Load model config from config.json alongside the model file (PMAT-098)
///
/// This is the preferred way to get model config for SafeTensors models.
/// Falls back to shape inference if config.json is not found.
pub(crate) fn load_model_config_from_json(model_path: &Path) -> Option<GgufModelConfig> {
    load_model_config_from_json_inner(model_path, true)
}

/// Load only fields explicitly stated in a sibling `config.json`, leaving
/// omitted fields as `None` instead of filling loader defaults.
///
/// Used when overlaying a sibling `config.json` onto an existing `.apr` header
/// so stated values (including `rope_theta = 10000.0` or `rms_norm_eps = 1e-6`)
/// override the header while omitted keys preserve the header's values.
pub(crate) fn load_stated_config_from_json(model_path: &Path) -> Option<GgufModelConfig> {
    load_model_config_from_json_inner(model_path, false)
}

fn load_model_config_from_json_inner(
    model_path: &Path,
    fill_defaults: bool,
) -> Option<GgufModelConfig> {
    let config_path = find_config_json(model_path)?;

    let content = fs::read_to_string(&config_path).ok()?;
    let sanitized = sanitize_hf_json(&content);
    let raw: serde_json::Value = serde_json::from_str(&sanitized).ok()?;
    let json = merge_text_config(&raw);

    // Parse HuggingFace config.json format using alias lookup tables
    let hidden_size = json_usize_with_aliases(&json, CONFIG_ALIASES_HIDDEN_SIZE);
    let num_layers = json_usize_with_aliases(&json, CONFIG_ALIASES_NUM_LAYERS);
    let num_heads = json_usize_with_aliases(&json, CONFIG_ALIASES_NUM_HEADS);

    let stated_kv_heads = json_usize_with_aliases(&json, &["num_key_value_heads"]);
    let num_kv_heads = if fill_defaults {
        stated_kv_heads.or(num_heads) // Default to num_heads if not specified (no GQA)
    } else {
        stated_kv_heads
    };

    let vocab_size = json_usize_with_aliases(&json, &["vocab_size"]);

    let stated_intermediate = json_usize_with_aliases(&json, CONFIG_ALIASES_INTERMEDIATE);
    let intermediate_size = if fill_defaults {
        stated_intermediate.or_else(|| hidden_size.map(|h| 4 * h)) // BLOOM/GPT-Neo default
    } else {
        stated_intermediate
    };

    let max_position_embeddings = json_usize_with_aliases(&json, CONFIG_ALIASES_MAX_POS);

    // Qwen3.5 moved rope_theta under `rope_parameters` (#4418).
    let stated_rope_theta = json_f64_opt_with_aliases(&json, &["rope_theta"]).or_else(|| {
        json.get("rope_parameters")
            .and_then(|r| r.get("rope_theta"))
            .and_then(serde_json::Value::as_f64)
    });
    let rope_theta = if fill_defaults {
        Some(stated_rope_theta.unwrap_or(10000.0) as f32)
    } else {
        stated_rope_theta.map(|v| v as f32)
    };
    let stated_rms_norm_eps = json_f64_opt_with_aliases(&json, CONFIG_ALIASES_NORM_EPS);
    let rms_norm_eps = if fill_defaults {
        Some(stated_rms_norm_eps.unwrap_or(1e-6) as f32)
    } else {
        stated_rms_norm_eps.map(|v| v as f32)
    };

    // MoE + explicit head_dim — these are present in HF config.json but were previously
    // hardcoded to None below, so a MoE SafeTensors model (Mixtral/Qwen3-MoE/DeepSeek-MoE)
    // silently converted to a DENSE .apr (num_experts=None ⇒ realizar skips the MoE FFN),
    // and an explicit head_dim was dropped (realizar falls back to hidden/heads → wrong
    // RoPE/attention dims for Qwen3/Gemma2/Phi3). Read them like every other field.
    let head_dim = json_usize_with_aliases(&json, &["head_dim"]);
    let num_experts = json_usize_with_aliases(
        &json,
        &["num_local_experts", "num_experts", "n_routed_experts"],
    );
    let num_experts_per_tok =
        json_usize_with_aliases(&json, &["num_experts_per_tok", "num_experts_per_token"]);
    let moe_intermediate_size = json_usize_with_aliases(&json, &["moe_intermediate_size"]);

    let architecture = json
        .get("model_type")
        .and_then(|v| v.as_str())
        .map(ToString::to_string);

    // PMAT-690 P0-K: Extract `architectures[0]` (HuggingFace class name like
    // "Qwen2ForCausalLM") separately from `model_type` (family lowercase like
    // "qwen2"). Downstream `apr pretrain --init` reads `hf_architecture` to
    // stamp the trained checkpoint's metadata; without it, the §81-§83
    // packaging cascade has nothing to propagate. See feedback memory
    // `feedback_upstream_metadata_masquerade.md`.
    let hf_architecture = json
        .get("architectures")
        .and_then(|v| v.as_array())
        .and_then(|arr| arr.first())
        .and_then(|v| v.as_str())
        .map(ToString::to_string);
    let hf_model_type = architecture.clone();

    // PMAT-114: Infer rope_type from architecture
    // Qwen2/Qwen2.5/Qwen3, Phi, and GPT-NeoX models use NEOX-style RoPE (type 2)
    // GH-311: Added GPT-NeoX family (Pythia)
    let rope_type = match architecture.as_deref() {
        Some("qwen2" | "qwen2.5" | "qwen" | "qwen3" | "qwen3_5" | "qwen3.5") => Some(2),
        Some("phi" | "phi3" | "phi4") => Some(2),
        Some("gpt-neox" | "gpt_neox" | "gptneox" | "pythia") => Some(2),
        Some(_) => Some(0),
        None => fill_defaults.then_some(0),
    };

    Some(GgufModelConfig {
        architecture,
        hf_architecture,
        hf_model_type,
        hidden_size,
        num_layers,
        num_heads,
        num_kv_heads,
        vocab_size,
        intermediate_size,
        max_position_embeddings,
        rope_theta,
        rms_norm_eps,
        rope_type,
        head_dim,
        num_experts,
        num_experts_per_tok,
        moe_intermediate_size,
        linear_attn_hparams: linear_attn_hparams_from_config(&json),
    })
}

/// Multimodal HF configs (Qwen3.5 `Qwen3_5ForConditionalGeneration`) nest the
/// language model's dimensions under `text_config`. Merge it in as the base so
/// the alias lookups see them; top-level keys win, so `model_type` stays the
/// outer family name (`qwen3_5`). Without this the import recorded no
/// hidden_size / num_heads at all (#4418).
fn merge_text_config(raw: &serde_json::Value) -> serde_json::Value {
    let (Some(top), Some(text)) = (
        raw.as_object(),
        raw.get("text_config")
            .and_then(serde_json::Value::as_object),
    ) else {
        return raw.clone();
    };
    let mut merged = text.clone();
    for (k, v) in top {
        merged.insert(k.clone(), v.clone());
    }
    serde_json::Value::Object(merged)
}

/// Keys of the Qwen3.5 hybrid (Gated DeltaNet + full attention) block that
/// `GgufModelConfig` does not model. The GGUF exporter needs every one of them
/// to write `qwen35.ssm.*`, `full_attention_interval` and the rope sections.
const LINEAR_ATTN_HPARAM_KEYS: &[&str] = &[
    "linear_conv_kernel_dim",
    "linear_key_head_dim",
    "linear_num_key_heads",
    "linear_num_value_heads",
    "linear_value_head_dim",
    "full_attention_interval",
    "layer_types",
    "mtp_num_hidden_layers",
];

/// Collect the hybrid linear-attention hyperparameters, or `None` for a model
/// that has none (every non-hybrid architecture).
pub(crate) fn linear_attn_hparams_from_config(
    json: &serde_json::Value,
) -> Option<serde_json::Map<String, serde_json::Value>> {
    json.get("linear_num_value_heads")?;
    let mut out = serde_json::Map::new();
    for &k in LINEAR_ATTN_HPARAM_KEYS {
        if let Some(v) = json.get(k) {
            out.insert(k.to_string(), v.clone());
        }
    }
    // partial_rotary_factor and mrope_section live under rope_parameters in
    // Qwen3.5 (older configs put them at the top level or in rope_scaling).
    for src in ["rope_parameters", "rope_scaling"] {
        if let Some(r) = json.get(src).and_then(serde_json::Value::as_object) {
            for k in ["partial_rotary_factor", "mrope_section"] {
                if let Some(v) = r.get(k) {
                    out.entry(k.to_string()).or_insert_with(|| v.clone());
                }
            }
        }
    }
    if let Some(v) = json.get("partial_rotary_factor") {
        out.entry("partial_rotary_factor".to_string())
            .or_insert_with(|| v.clone());
    }
    Some(out)
}

/// Parse tokenizer from already-loaded JSON content.
///
/// Extracted from `load_tokenizer_from_json` for testability. This is the pure
/// JSON-parsing core that receives parsed JSON values directly, with no filesystem I/O.
///
/// # Arguments
/// * `json` - Parsed tokenizer.json content
/// * `config_json` - Optional parsed config.json content (for `vocab_size`, BOS/EOS)
pub(crate) fn parse_tokenizer_json(
    json: &serde_json::Value,
    config_json: Option<&serde_json::Value>,
) -> Option<GgufTokenizer> {
    // Step 1: Build token-to-id map from model.vocab + added_tokens
    let (token_to_id, base_vocab_len) = parse_vocab_from_model(json)?;

    let added_count = json
        .get("added_tokens")
        .and_then(|v| v.as_array())
        .map(|a| a.len())
        .unwrap_or(0);

    // Step 2: Build padded vocabulary vector (text_config-aware for multimodal configs)
    let merged_cfg = config_json.map(merge_text_config);
    let expected_vocab_size = merged_cfg
        .as_ref()
        .and_then(|cfg| cfg.get("vocab_size").and_then(|v| v.as_u64()))
        .map(|v| v as u32)
        .unwrap_or(0);

    let vocabulary = build_vocab_vector(&token_to_id, expected_vocab_size);

    eprintln!(
        "[BUG-EXPORT-004] Vocab: base={}, added={}, expected={}, final={}",
        base_vocab_len,
        added_count,
        expected_vocab_size,
        vocabulary.len()
    );

    if vocabulary.is_empty() {
        return None;
    }

    // Step 3: Extract BOS/EOS special token IDs
    let (bos_token_id, eos_token_id) = parse_special_tokens(json, merged_cfg.as_ref());

    Some(GgufTokenizer {
        vocabulary,
        merges: parse_merges(json),
        model_type: extract_model_type(json),
        bos_token_id,
        eos_token_id,
        architecture: None,
        model_name: None,
        ..Default::default()
    })
}

/// Extract model type string from tokenizer JSON.
fn extract_model_type(json: &serde_json::Value) -> Option<String> {
    json.get("model")
        .and_then(|m| m.get("type"))
        .and_then(|t| t.as_str())
        .map(String::from)
}

/// Build a token-to-id map from the base vocabulary in `model.vocab`, then overlay
/// any entries from the `added_tokens` array.
///
/// Returns `(token_to_id_map, base_vocab_len)` or `None` if `model.vocab` is missing.
fn parse_vocab_from_model(
    json: &serde_json::Value,
) -> Option<(std::collections::BTreeMap<u32, String>, usize)> {
    let vocab_obj = json.get("model")?.get("vocab")?;
    let vocab_map = vocab_obj.as_object()?;
    let base_vocab_len = vocab_map.len();

    let mut token_to_id: std::collections::BTreeMap<u32, String> = vocab_map
        .iter()
        .filter_map(|(token, id)| Some((id.as_u64()? as u32, token.clone())))
        .collect();

    if let Some(added) = json.get("added_tokens").and_then(|v| v.as_array()) {
        for token in added {
            if let (Some(content), Some(id)) = (
                token.get("content").and_then(|v| v.as_str()),
                token.get("id").and_then(|v| v.as_u64()),
            ) {
                token_to_id.insert(id as u32, content.to_string());
            }
        }
    }

    Some((token_to_id, base_vocab_len))
}

/// Extract BOS/EOS token IDs.
///
/// BUG-EXPORT-004: Priority 1 is config.json (authoritative). Priority 2 is
/// inferring from `added_tokens` patterns in tokenizer.json (fallback via
/// `infer_bos_eos_from_added_tokens`).
fn parse_special_tokens(
    json: &serde_json::Value,
    config_json: Option<&serde_json::Value>,
) -> (Option<u32>, Option<u32>) {
    let mut bos_token_id = config_json
        .and_then(|cfg| cfg.get("bos_token_id"))
        .and_then(|v| v.as_u64())
        .map(|v| v as u32);
    let mut eos_token_id = config_json
        .and_then(|cfg| cfg.get("eos_token_id"))
        .and_then(|v| v.as_u64())
        .map(|v| v as u32);

    if config_json.is_some() && (bos_token_id.is_some() || eos_token_id.is_some()) {
        eprintln!(
            "[BUG-EXPORT-004] Read BOS/EOS from config.json: bos={:?}, eos={:?}",
            bos_token_id, eos_token_id
        );
    }

    // Fallback: infer from added_tokens (less reliable)
    if bos_token_id.is_none() || eos_token_id.is_none() {
        if let Some(added_tokens) = json.get("added_tokens").and_then(|v| v.as_array()) {
            (bos_token_id, eos_token_id) =
                infer_bos_eos_from_added_tokens(added_tokens, bos_token_id, eos_token_id);
        }
    }

    (bos_token_id, eos_token_id)
}

/// Extract BPE merge rules from `model.merges` (PMAT-171).
///
/// Handles two HuggingFace tokenizer.json merge formats:
/// - String format: `"Ġ Ġ"` (space-separated pair)
/// - Array format:  `["Ġ", "Ġ"]` (two-element array, used by Qwen3)
fn parse_merges(json: &serde_json::Value) -> Vec<String> {
    json.get("model")
        .and_then(|m| m.get("merges"))
        .and_then(|m| m.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|v| {
                    // Format 1: "Ġ Ġ" (single string with space separator)
                    if let Some(s) = v.as_str() {
                        return Some(s.to_string());
                    }
                    // Format 2: ["Ġ", "Ġ"] (two-element array — Qwen3 tokenizer.json)
                    if let Some(pair) = v.as_array() {
                        if let (Some(a), Some(b)) = (pair.first(), pair.get(1)) {
                            if let (Some(a_str), Some(b_str)) = (a.as_str(), b.as_str()) {
                                return Some(format!("{a_str} {b_str}"));
                            }
                        }
                    }
                    None
                })
                .collect()
        })
        .unwrap_or_default()
}

#[cfg(test)]
mod parse_merges_tests {
    use super::*;

    #[test]
    fn parse_merges_string_format() {
        let json: serde_json::Value = serde_json::json!({
            "model": {
                "type": "BPE",
                "vocab": {},
                "merges": ["Ġ t", "i n", "e r"]
            }
        });
        let merges = parse_merges(&json);
        assert_eq!(merges, vec!["Ġ t", "i n", "e r"]);
    }

    #[test]
    fn parse_merges_array_format_qwen3() {
        let json: serde_json::Value = serde_json::json!({
            "model": {
                "type": "BPE",
                "vocab": {},
                "merges": [["Ġ", "Ġ"], ["ĠĠ", "ĠĠ"], ["i", "n"]]
            }
        });
        let merges = parse_merges(&json);
        assert_eq!(merges, vec!["Ġ Ġ", "ĠĠ ĠĠ", "i n"]);
    }

    #[test]
    fn parse_merges_empty() {
        let json: serde_json::Value = serde_json::json!({
            "model": { "type": "BPE", "vocab": {}, "merges": [] }
        });
        assert!(parse_merges(&json).is_empty());
    }

    #[test]
    fn parse_merges_missing() {
        let json: serde_json::Value = serde_json::json!({
            "model": { "type": "BPE", "vocab": {} }
        });
        assert!(parse_merges(&json).is_empty());
    }
}

#[cfg(test)]
mod load_model_config_from_json_tests {
    use super::*;
    use std::io::Write;

    /// PMAT-690 P0-K invariant: `load_model_config_from_json` MUST extract
    /// `architectures[0]` into `hf_architecture` and `model_type` into
    /// `hf_model_type`. Without this, downstream `apr pretrain --init` has
    /// no source for the trained checkpoint's arch identity.
    #[test]
    fn loads_hf_architecture_from_architectures_array() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let model_path = tmp.path().join("model.safetensors");
        let config_path = tmp.path().join("config.json");
        // Write a synthetic Qwen2 config.json with both fields populated.
        let config_json = serde_json::json!({
            "model_type": "qwen2",
            "architectures": ["Qwen2ForCausalLM"],
            "hidden_size": 896,
            "num_hidden_layers": 24,
            "num_attention_heads": 14,
            "num_key_value_heads": 2,
            "vocab_size": 151_936,
            "intermediate_size": 4864,
            "max_position_embeddings": 32_768,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1_000_000.0,
        });
        let mut f = std::fs::File::create(&config_path).expect("create config.json");
        f.write_all(config_json.to_string().as_bytes())
            .expect("write config.json");

        let cfg = load_model_config_from_json(&model_path)
            .expect("load_model_config_from_json returned None");
        assert_eq!(cfg.architecture.as_deref(), Some("qwen2"));
        assert_eq!(cfg.hf_architecture.as_deref(), Some("Qwen2ForCausalLM"));
        assert_eq!(cfg.hf_model_type.as_deref(), Some("qwen2"));
    }

    /// FALSIFY-CONVERT-MOE-HEADDIM-001 (PMAT-833): `load_model_config_from_json` MUST read the
    /// MoE keys (num_experts / num_experts_per_tok / moe_intermediate_size) and an explicit
    /// `head_dim` from config.json. They were hardcoded to None, so a MoE SafeTensors model
    /// (Mixtral / Qwen3-MoE / DeepSeek-MoE) silently converted to a DENSE .apr (realizar gates
    /// the MoE FFN on `num_experts.is_some()`), and an explicit `head_dim` was dropped (realizar
    /// falls back to hidden/heads → wrong RoPE/attention dims for Qwen3/Gemma2/Phi3).
    #[test]
    fn loads_moe_and_head_dim_from_config() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let model_path = tmp.path().join("model.safetensors");
        let config_path = tmp.path().join("config.json");
        let config_json = serde_json::json!({
            "model_type": "mixtral",
            "architectures": ["MixtralForCausalLM"],
            "hidden_size": 4096,
            "num_hidden_layers": 32,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "vocab_size": 32000,
            "intermediate_size": 14336,
            "num_local_experts": 8,
            "num_experts_per_tok": 2,
            "head_dim": 128,
        });
        let mut f = std::fs::File::create(&config_path).expect("create config.json");
        f.write_all(config_json.to_string().as_bytes())
            .expect("write config.json");

        let cfg = load_model_config_from_json(&model_path).expect("config");
        // RED pre-fix: all None (hardcoded). GREEN post-fix: read from config.json.
        assert_eq!(
            cfg.num_experts,
            Some(8),
            "num_experts dropped → MoE model silently dense"
        );
        assert_eq!(cfg.num_experts_per_tok, Some(2));
        assert_eq!(
            cfg.head_dim,
            Some(128),
            "head_dim dropped → wrong RoPE/attention dims"
        );
    }

    /// PMAT-690 P0-K: empty/missing `architectures` array means
    /// `hf_architecture = None` (do not fabricate).
    #[test]
    fn missing_architectures_leaves_hf_architecture_none() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let model_path = tmp.path().join("model.safetensors");
        let config_path = tmp.path().join("config.json");
        let config_json = serde_json::json!({
            "model_type": "llama",
            "hidden_size": 4096,
            "num_hidden_layers": 32,
            "num_attention_heads": 32,
            "vocab_size": 32000,
        });
        let mut f = std::fs::File::create(&config_path).expect("create config.json");
        f.write_all(config_json.to_string().as_bytes())
            .expect("write config.json");

        let cfg = load_model_config_from_json(&model_path)
            .expect("load_model_config_from_json returned None");
        assert_eq!(cfg.architecture.as_deref(), Some("llama"));
        assert_eq!(cfg.hf_architecture, None);
        // hf_model_type mirrors model_type even when architectures[] is absent.
        assert_eq!(cfg.hf_model_type.as_deref(), Some("llama"));
    }

    /// PMAT-690 P0-K: when `architectures[]` contains multiple entries,
    /// we take the first (matches HuggingFace convention).
    #[test]
    fn picks_first_when_multiple_architectures() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let model_path = tmp.path().join("model.safetensors");
        let config_path = tmp.path().join("config.json");
        let config_json = serde_json::json!({
            "model_type": "qwen2",
            "architectures": ["Qwen2ForCausalLM", "Qwen2ForSequenceClassification"],
        });
        let mut f = std::fs::File::create(&config_path).expect("create config.json");
        f.write_all(config_json.to_string().as_bytes())
            .expect("write config.json");

        let cfg = load_model_config_from_json(&model_path)
            .expect("load_model_config_from_json returned None");
        assert_eq!(cfg.hf_architecture.as_deref(), Some("Qwen2ForCausalLM"));
    }

    #[test]
    fn parse_tokenizer_json_pads_to_text_config_vocab_g6() {
        let tok: serde_json::Value = serde_json::from_str(
            r#"{"model":{"type":"BPE","vocab":{"<unk>":0,"a":1,"b":2},"merges":[]},"added_tokens":[{"id":5,"content":"<|endoftext|>","special":true}]}"#,
        ).expect("tok");
        let cfg = serde_json::json!({"model_type":"qwen4_exp","text_config":{"vocab_size":8,"bos_token_id":5,"eos_token_id":5}});
        let got = parse_tokenizer_json(&tok, Some(&cfg)).expect("valid nested vocab");
        assert_eq!(
            (got.vocabulary.len(), got.bos_token_id, got.eos_token_id),
            (8, Some(5), Some(5))
        );
    }
}
