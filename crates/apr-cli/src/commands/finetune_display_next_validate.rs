/// Display next steps when no training data is provided.
fn display_next_steps(json_output: bool) {
    if !json_output {
        println!();
        println!("{}", "NEXT STEPS".white().bold());
        println!("{}", "─".repeat(50));
        println!("  Provide --data <train.jsonl> to start training.");
        println!("  Example: apr finetune model.apr --method lora --data train.jsonl -o adapter/");
    }
}

fn collect_adapter_candidates(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut found = Vec::new();
    let rd = std::fs::read_dir(dir)
        .map_err(|e| CliError::ValidationFailed(format!("Cannot read dir '{}': {e}", dir.display())))?;
    for entry in rd {
        let p = entry.map_err(|e| CliError::ValidationFailed(format!("Dir read error: {e}")))?.path();
        let ext_ok = p.extension().and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("safetensors") || e.eq_ignore_ascii_case("apr"));
        if !ext_ok { continue; }
        let m = std::fs::metadata(&p)
            .map_err(|e| CliError::ValidationFailed(format!("Candidate '{}' is broken/unreadable: {e}", p.display())))?;
        if m.is_file() {
            found.push(p);
        } else if !m.is_dir() {
            return Err(CliError::ValidationFailed(format!("Candidate '{}' is not a regular file", p.display())));
        }
    }
    found.sort();
    Ok(found)
}

/// Adapter file names `apr finetune` writes, most preferred first (#8635 D3). A `--task classify`
/// checkpoint holds `model.safetensors`, `model.apr` and the adapter-only `model.adapter.apr`.
const KNOWN_ADAPTER_NAMES: [&str; 4] = [
    "model.adapter.apr",
    "model.apr",
    "adapter_model.safetensors",
    "model.safetensors",
];

/// Among several candidates, the most preferred known adapter name; `None` when any candidate
/// has a name `apr finetune` does not write (an unrecognised weight file is never guessed past).
fn preferred_known_adapter(many: &[PathBuf]) -> Option<PathBuf> {
    let rank = |p: &PathBuf| {
        let name = p.file_name()?.to_str()?;
        KNOWN_ADAPTER_NAMES.iter().position(|k| *k == name)
    };
    if many.iter().any(|p| rank(p).is_none()) {
        return None;
    }
    many.iter().min_by_key(|p| rank(p)).cloned()
}

/// Resolve `--adapter <path>` for merge: accepts a regular file, or a directory with one
/// `.safetensors` (`model.safetensors`/`adapter_model.safetensors`) or `.apr` adapter file.
/// A directory holding several known adapter names takes the most preferred one.
fn resolve_adapter_path(adapter: &Path) -> Result<PathBuf> {
    if !adapter.exists() {
        return Err(CliError::FileNotFound(adapter.to_path_buf()));
    }
    let meta = std::fs::metadata(adapter)
        .map_err(|e| CliError::ValidationFailed(format!("Cannot inspect '{}': {e}", adapter.display())))?;
    if !meta.is_dir() {
        return if meta.is_file() {
            Ok(adapter.to_path_buf())
        } else {
            Err(CliError::ValidationFailed(format!("Adapter '{}' is not a regular file", adapter.display())))
        };
    }
    match collect_adapter_candidates(adapter)?.as_slice() {
        [] => Err(CliError::ValidationFailed(format!(
            "Adapter directory '{}' contains no adapter file (expected model.safetensors, adapter_model.safetensors, or single .apr)",
            adapter.display()
        ))),
        [only] => Ok(only.clone()),
        many => preferred_known_adapter(many).ok_or_else(|| {
            let names: Vec<_> = many.iter().filter_map(|p| p.file_name().map(|n| n.to_string_lossy())).collect();
            CliError::ValidationFailed(format!(
                "Adapter directory '{}' contains multiple adapter files ({}); pass --adapter <file>",
                adapter.display(),
                names.join(", ")
            ))
        }),
    }
}

/// Validate and resolve merge input paths.
fn validate_merge_paths<'a>(
    model_path: Option<&'a Path>,
    adapter_path: Option<&'a Path>,
) -> Result<(&'a Path, PathBuf)> {
    let model = model_path.ok_or_else(|| {
        CliError::ValidationFailed(
            "Model path required for merge. Usage: apr finetune merge model.apr --adapter adapter/"
                .to_string(),
        )
    })?;
    let adapter = adapter_path.ok_or_else(|| {
        CliError::ValidationFailed(
            "Adapter path required for merge. Use --adapter <path>".to_string(),
        )
    })?;
    if !model.exists() {
        return Err(CliError::FileNotFound(model.to_path_buf()));
    }
    Ok((model, resolve_adapter_path(adapter)?))
}

/// Read LoRA rank/alpha from the trainer's sidecar `metadata.json`
/// (written next to safetensors checkpoints by `apr finetune`; the
/// safetensors `__metadata__` block may carry only epoch/val_loss).
fn read_sidecar_lora_params(adapter: &Path) -> (Option<u32>, Option<f32>) {
    let Some(dir) = adapter.parent() else {
        return (None, None);
    };
    let (mut rank, mut alpha) = (None, None);
    // trainer sidecar first, then the PEFT `adapter_config.json` (`r`, `lora_alpha`).
    for file in ["metadata.json", "adapter_config.json"] {
        let Ok(text) = std::fs::read_to_string(dir.join(file)) else {
            continue;
        };
        let Ok(json) = serde_json::from_str::<serde_json::Value>(&text) else {
            continue;
        };
        rank = rank.or_else(|| {
            json.get("lora_rank")
                .or_else(|| json.get("r"))
                .and_then(serde_json::Value::as_u64)
                .and_then(|v| u32::try_from(v).ok())
        });
        alpha = alpha.or_else(|| {
            json.get("lora_alpha")
                .and_then(serde_json::Value::as_f64)
                .map(|v| v as f32)
        });
    }
    (rank, alpha)
}

/// Read LoRA rank/alpha from adapter metadata.
fn read_adapter_lora_params(adapter: &Path) -> Result<(u32, f32)> {
    // Handle safetensors adapter (from wgpu training pipeline)
    // Parse safetensors header to extract lora_rank/lora_alpha from metadata
    if adapter.extension().map(|e| e == "safetensors").unwrap_or(false) {
        let file = std::fs::File::open(adapter)
            .map_err(|e| CliError::ValidationFailed(format!("Read adapter: {e}")))?;
        let mut buf = [0u8; 8];
        std::io::Read::read_exact(&mut &file, &mut buf)
            .map_err(|e| CliError::ValidationFailed(format!("Read header: {e}")))?;
        let header_len = u64::from_le_bytes(buf) as usize;
        let mut header = vec![0u8; header_len];
        std::io::Read::read_exact(&mut (&file), &mut header)
            .map_err(|e| CliError::ValidationFailed(format!("Read header: {e}")))?;
        let header_str = String::from_utf8_lossy(&header);
        // Parse lora_rank and lora_alpha from JSON metadata
        let header_rank = header_str.split("\"lora_rank\"")
            .nth(1).and_then(|s| s.split('"').nth(1))
            .and_then(|v| v.parse::<u32>().ok());
        let header_alpha = header_str.split("\"lora_alpha\"")
            .nth(1).and_then(|s| s.split('"').nth(1))
            .and_then(|v| v.parse::<f32>().ok());
        // C-APR-MERGE-RUNNABLE: fall back to the trainer's sidecar
        // metadata.json before defaulting — a defaulted alpha silently
        // mis-scales the merged delta (scale = alpha/rank).
        let (sidecar_rank, sidecar_alpha) = read_sidecar_lora_params(adapter);
        let rank = header_rank.or(sidecar_rank).unwrap_or(64);
        let alpha = header_alpha.or(sidecar_alpha).ok_or_else(missing_alpha_err)?;
        return validate_lora_scale(rank, alpha);
    }
    // APR format adapter
    let reader = aprender::serialization::apr::AprReader::open(adapter)
        .map_err(|e| CliError::ValidationFailed(format!("Failed to read adapter: {e}")))?;
    let rank = reader
        .get_metadata("lora_rank")
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(16) as u32;
    let alpha = reader
        .get_metadata("lora_alpha")
        .and_then(serde_json::Value::as_f64)
        .ok_or_else(missing_alpha_err)? as f32;
    validate_lora_scale(rank, alpha)
}

/// The merge scale is `lora_alpha / lora_rank`. A zero or negative alpha merges nothing or
/// flips the delta's sign, a non-finite alpha poisons the weights, and rank 0 divides by zero:
/// refuse each one by field name instead of reporting a success.
fn validate_lora_scale(rank: u32, alpha: f32) -> Result<(u32, f32)> {
    if rank == 0 {
        return Err(CliError::ValidationFailed(
            "adapter lora_rank must be > 0 (got 0); refusing a merge with scale = lora_alpha / 0"
                .to_string(),
        ));
    }
    if !alpha.is_finite() || alpha <= 0.0 {
        return Err(CliError::ValidationFailed(format!(
            "adapter lora_alpha must be finite and > 0 (got {alpha}); refusing a zero, negative \
             or non-finite merge scale"
        )));
    }
    Ok((rank, alpha))
}

/// FT-20 (#7023): a defaulted alpha silently changes the merge scale (alpha/rank).
fn missing_alpha_err() -> CliError {
    CliError::ValidationFailed(
        "adapter carries no lora_alpha (header, metadata.json sidecar, PEFT adapter_config.json or APR metadata); \
         refusing to guess a scale. Re-export the adapter with lora_alpha."
            .to_string(),
    )
}

/// True for an adapter A-matrix name: entrenar `.lora_a` or PEFT `.lora_A.weight`.
fn is_lora_a_name(n: &str) -> bool {
    n.ends_with(".lora_a") || n.ends_with(".lora_A.weight")
}

/// True for an adapter B-matrix name: entrenar `.lora_b` or PEFT `.lora_B.weight`.
fn is_lora_b_name(n: &str) -> bool {
    n.ends_with(".lora_b") || n.ends_with(".lora_B.weight")
}

/// "merged / targets" for the merge summary. The denominator is the number of LoRA targets the
/// adapter carries (one per `.lora_a`), NOT the base model's total tensor count: a merge only
/// touches adapter targets, so "48 / 291" read as a partial merge (PMAT-6393).
fn merge_targets_label(merged: u64, targets: usize) -> String {
    format!("{merged} / {targets} LoRA targets")
}

/// Display merge result.
#[allow(clippy::disallowed_methods)]
fn display_merge_result(
    model: &Path,
    adapter: &Path,
    output_path: &Path,
    output_size: u64,
    merged_count: u64,
    lora_targets: usize,
    total_tensors: usize,
    lora_rank: u32,
    lora_alpha: f32,
    json_output: bool,
) {
    if json_output {
        let json = serde_json::json!({
            "status": "merged",
            "base_model": model.display().to_string(),
            "adapter": adapter.display().to_string(),
            "output": output_path.display().to_string(),
            "output_size": output_size,
            "merged_layers": merged_count,
            "merged_targets": merged_count,
            "lora_targets": lora_targets,
            "total_tensors": total_tensors,
            // deprecated alias of total_tensors (base tensor count, not layers); kept for consumers
            "total_layers": total_tensors,
            "rank": lora_rank,
            "alpha": lora_alpha,
        });
        println!(
            "{}",
            serde_json::to_string_pretty(&json).unwrap_or_default()
        );
    } else {
        output::pipeline_stage("Merging", output::StageStatus::Done);
        println!();
        output::subheader("Merge Complete");
        println!(
            "{}",
            output::kv_table(&[
                ("LoRA targets merged", merge_targets_label(merged_count, lora_targets)),
                ("Base tensors", total_tensors.to_string()),
                (
                    "Output size",
                    humansize::format_size(output_size, humansize::BINARY)
                ),
                ("Output", output_path.display().to_string()),
            ])
        );
    }
}

/// C-APR-MERGE-RUNNABLE: merge writes an APR v2 container — refuse
/// format-in-disguise outputs (an APR container named `.safetensors` is
/// rejected by every loader AND by `safetensors` itself).
fn validate_merge_output_extension(out: &Path) -> Result<()> {
    match out.extension().and_then(|e| e.to_str()) {
        Some("apr") => Ok(()),
        other => Err(CliError::ValidationFailed(format!(
            "apr finetune --merge writes an APR v2 container; -o must end in .apr \
             (got: {}). Use `apr export --format {}` on the merged .apr for other formats.",
            out.display(),
            other.unwrap_or("safetensors"),
        ))),
    }
}

/// GH-376-style preset: (num_heads, num_kv_heads, intermediate_size) by
/// (architecture, hidden_size) for imports that lost head counts.
fn arch_preset_dims(arch: &str, hidden: usize) -> Option<(usize, usize, usize)> {
    if !arch.starts_with("qwen2") {
        return None;
    }
    match hidden {
        896 => Some((14, 2, 4864)),   // Qwen2.5-0.5B
        1536 => Some((12, 2, 8960)),  // Qwen2.5-1.5B
        3584 => Some((28, 4, 18944)), // Qwen2.5-7B
        _ => None,
    }
}

/// Parse a transformer block index from an HF (`model.layers.N.`) or
/// GGUF (`blk.N.`) style tensor name.
fn parse_layer_index(name: &str) -> Option<usize> {
    let rest = name
        .strip_prefix("model.layers.")
        .or_else(|| name.strip_prefix("blk."))?;
    rest.split('.').next()?.parse().ok()
}

/// GGUF-style projection component → HF-style projection name
/// (entrenar trainers always use the HF spelling in adapter tensor names).
fn gguf_proj_to_hf(proj: &str) -> Option<&'static str> {
    match proj {
        "attn_q" => Some("q_proj"),
        "attn_k" => Some("k_proj"),
        "attn_v" => Some("v_proj"),
        "attn_output" => Some("o_proj"),
        "ffn_gate" => Some("gate_proj"),
        "ffn_up" => Some("up_proj"),
        "ffn_down" => Some("down_proj"),
        _ => None,
    }
}

/// Candidate adapter `(lora_a, lora_b)` tensor names for a base tensor.
///
/// Conventions produced by this toolchain (C-APR-MERGE-RUNNABLE):
/// 1. Legacy full-name: `{base}.lora_a` / `{base}.lora_b`
/// 2. Entrenar trainer checkpoints (`cuda_trainer.rs` / `wgpu_checkpoint.rs`):
///    `lora.{layer}.{proj}.lora_a` — resolved against BOTH HF-named bases
///    (`model.layers.{N}.self_attn.q_proj.weight`) and GGUF-named bases
///    (`blk.{N}.attn_q.weight`, the `apr convert` import layout).
fn adapter_pair_names(base_name: &str) -> Vec<(String, String)> {
    let mut candidates = vec![(
        format!("{base_name}.lora_a"),
        format!("{base_name}.lora_b"),
    )];
    // PEFT: `base_model.model.<module>.lora_A.weight` / `.lora_B.weight`
    if let Some(stem) = base_name.strip_suffix(".weight") {
        for prefix in ["base_model.model.", ""] {
            candidates.push((
                format!("{prefix}{stem}.lora_A.weight"),
                format!("{prefix}{stem}.lora_B.weight"),
            ));
        }
    }
    if let (Some(layer), Some(proj)) = (
        parse_layer_index(base_name),
        base_name
            .strip_suffix(".weight")
            .and_then(|s| s.rsplit('.').next()),
    ) {
        candidates.push((
            format!("lora.{layer}.{proj}.lora_a"),
            format!("lora.{layer}.{proj}.lora_b"),
        ));
        if let Some(hf_proj) = gguf_proj_to_hf(proj) {
            let group = if matches!(hf_proj, "gate_proj" | "up_proj" | "down_proj") {
                "mlp"
            } else {
                "self_attn"
            };
            let m = format!("model.layers.{layer}.{group}.{hf_proj}");
            for prefix in ["base_model.model.", ""] {
                candidates.push((
                    format!("{prefix}{m}.lora_A.weight"),
                    format!("{prefix}{m}.lora_B.weight"),
                ));
            }
            candidates.push((
                format!("lora.{layer}.{hf_proj}.lora_a"),
                format!("lora.{layer}.{hf_proj}.lora_b"),
            ));
        }
    }
    candidates
}

/// Backfill architecture + C-03 dims from tensor shapes/names when the base
/// metadata (post-canonicalization) still lacks them (C-APR-MERGE-RUNNABLE).
fn backfill_arch_dims(
    md: &mut aprender::format::v2::AprV2Metadata,
    tensors: &[aprender::format::rosetta::TensorInfo],
) {
    // vocab/hidden from embedding shape [vocab, hidden]
    if let Some(t) = tensors.iter().find(|t| {
        matches!(
            t.name.as_str(),
            "model.embed_tokens.weight" | "token_embd.weight" | "tok_embeddings.weight"
        )
    }) {
        if t.shape.len() == 2 {
            md.vocab_size = md.vocab_size.or(Some(t.shape[0]));
            md.hidden_size = md.hidden_size.or(Some(t.shape[1]));
        }
    }
    // num_layers = max block index + 1
    if md.num_layers.is_none() {
        md.num_layers = tensors
            .iter()
            .filter_map(|t| parse_layer_index(&t.name))
            .max()
            .map(|m| m + 1);
    }
    // intermediate_size from FFN gate/up shape [intermediate, hidden]
    if md.intermediate_size.is_none() {
        md.intermediate_size = tensors
            .iter()
            .find(|t| {
                t.shape.len() == 2
                    && (t.name.contains("mlp.gate_proj.weight")
                        || t.name.contains("ffn_gate.weight")
                        || t.name.contains("mlp.up_proj.weight")
                        || t.name.contains("ffn_up.weight"))
            })
            .map(|t| t.shape[0]);
    }
    // architecture from tensor-name pattern: Q/K/V projection *biases* are the
    // qwen2 signature (llama-family has none).
    if md.architecture.is_none() {
        let has_attn_bias = tensors.iter().any(|t| {
            t.name.ends_with("self_attn.q_proj.bias") || t.name.ends_with("attn_q.bias")
        });
        if has_attn_bias {
            md.architecture = Some("qwen2".to_string());
        }
    }
    // head counts via preset (not derivable from shapes without head_dim)
    if md.num_heads.is_none() || md.num_kv_heads.is_none() {
        if let (Some(arch), Some(hidden)) = (md.architecture.clone(), md.hidden_size) {
            if let Some((heads, kv_heads, intermediate)) = arch_preset_dims(&arch, hidden) {
                md.num_heads = md.num_heads.or(Some(heads));
                md.num_kv_heads = md.num_kv_heads.or(Some(kv_heads));
                md.intermediate_size = md.intermediate_size.or(Some(intermediate));
            }
        }
    }
}

/// Assert exactly one spelling of a metadata dimension is present and it is a
/// positive integer. More than one spelling (even a `null`-valued canonical
/// field next to an HF alias) makes realizar's serde-aliased deserializer fail
/// with "duplicate field" — which its loader swallows into EMPTY metadata.
fn gate_one_numeric(
    map: &serde_json::Map<String, serde_json::Value>,
    keys: &[&str],
    what: &str,
) -> Result<()> {
    let present: Vec<&&str> = keys.iter().filter(|k| map.contains_key(**k)).collect();
    if present.len() > 1 {
        return Err(CliError::ValidationFailed(format!(
            "merged metadata has {n} spellings of {what} ({present:?}) — realizar's \
             alias-aware parser rejects duplicates and silently drops ALL metadata",
            n = present.len(),
        )));
    }
    let key = present.first().ok_or_else(|| {
        CliError::ValidationFailed(format!("merged metadata missing {what} (C-03)"))
    })?;
    let ok = map
        .get(**key)
        .and_then(serde_json::Value::as_u64)
        .is_some_and(|v| v > 0);
    if ok {
        Ok(())
    } else {
        Err(CliError::ValidationFailed(format!(
            "merged metadata {what} ({key}) is not a positive integer"
        )))
    }
}

/// Structural half of the post-merge gate: re-open the written container and
/// assert the RAW metadata JSON satisfies realizar's load requirements
/// (C-01 architecture, C-03 dims — exactly one spelling each) and carries a
/// loadable embedded tokenizer (vocabulary + merges|scores, PMAT-171/172).
fn gate_metadata_structural(bytes: &[u8]) -> Result<()> {
    let header =
        aprender::format::v2::AprV2Header::from_bytes(bytes).map_err(|e| {
            CliError::ValidationFailed(format!("post-merge gate: header re-parse failed: {e}"))
        })?;
    let start = usize::try_from(header.metadata_offset).unwrap_or(usize::MAX);
    let end = start.saturating_add(header.metadata_size as usize);
    let raw = bytes.get(start..end).ok_or_else(|| {
        CliError::ValidationFailed("post-merge gate: metadata section out of bounds".to_string())
    })?;
    let value: serde_json::Value = serde_json::from_slice(raw).map_err(|e| {
        CliError::ValidationFailed(format!("post-merge gate: metadata is not valid JSON: {e}"))
    })?;
    let map = value.as_object().ok_or_else(|| {
        CliError::ValidationFailed("post-merge gate: metadata is not a JSON object".to_string())
    })?;

    // C-01: architecture (realizar cannot infer model type without it)
    let arch_ok = map
        .get("architecture")
        .and_then(serde_json::Value::as_str)
        .is_some_and(|a| !a.is_empty());
    if !arch_ok {
        return Err(CliError::ValidationFailed(
            "merged metadata missing 'architecture' (C-01)".to_string(),
        ));
    }
    // C-03 dims, one spelling each (realizar serde-alias groups)
    gate_one_numeric(map, &["hidden_size", "hidden_dim", "d_model", "n_embd"], "hidden_size")?;
    gate_one_numeric(
        map,
        &["num_layers", "n_layers", "num_hidden_layers", "n_layer"],
        "num_layers",
    )?;
    gate_one_numeric(
        map,
        &["num_heads", "n_heads", "num_attention_heads", "n_head"],
        "num_heads",
    )?;
    gate_one_numeric(
        map,
        &["intermediate_size", "ffn_dim", "intermediate_dim", "n_inner"],
        "intermediate_size",
    )?;
    // num_kv_heads is optional (defaults to num_heads) but must not be duplicated
    let kv_present = ["num_kv_heads", "n_kv_heads", "num_key_value_heads"]
        .iter()
        .filter(|k| map.contains_key(**k))
        .count();
    if kv_present > 1 {
        return Err(CliError::ValidationFailed(
            "merged metadata has multiple spellings of num_kv_heads".to_string(),
        ));
    }

    // Embedded tokenizer (PMAT-172: APR must be self-contained; PMAT-171 BPE
    // loader needs vocabulary + merges; GH-366 SentencePiece needs scores).
    let vocab_len = map
        .get("tokenizer.vocabulary")
        .and_then(serde_json::Value::as_array)
        .map_or(0, Vec::len);
    if vocab_len == 0 {
        return Err(CliError::ValidationFailed(
            "merged model has no embedded tokenizer (tokenizer.vocabulary missing/empty). \
             Re-convert the base with `apr convert` so it carries an embedded tokenizer \
             (PMAT-172: APR files must be self-contained)."
                .to_string(),
        ));
    }
    if let Some(mv) = map.get("vocab_size").and_then(|v| v.as_u64()).filter(|&v| v > 0) {
        // Padded lm_head/vocab_size (e.g. Qwen2.5/Qwen4) allows vocab_len <= mv; only > mv causes OOB.
        if vocab_len > mv as usize {
            return Err(CliError::ValidationFailed(format!(
                "vocab len {vocab_len} > vocab_size {mv}"
            )));
        }
    }
    let merges_len = map
        .get("tokenizer.merges")
        .and_then(serde_json::Value::as_array)
        .map_or(0, Vec::len);
    let scores_len = map
        .get("tokenizer.scores")
        .and_then(serde_json::Value::as_array)
        .map_or(0, Vec::len);
    if merges_len == 0 && scores_len == 0 {
        return Err(CliError::ValidationFailed(
            "merged model tokenizer is not loadable: needs tokenizer.merges (BPE, PMAT-171) \
             or tokenizer.scores (SentencePiece, GH-366) alongside tokenizer.vocabulary"
                .to_string(),
        ));
    }
    Ok(())
}

/// Oracle half of the post-merge gate: load the output through REALIZAR's own
/// deserializer + config extraction — the exact code path `apr run` uses.
#[cfg(feature = "inference")]
fn gate_realizar_oracle(out: &Path) -> Result<()> {
    let mapped = realizar::apr::MappedAprModel::from_path(out).map_err(|e| {
        CliError::ValidationFailed(format!("post-merge gate: realizar mmap load failed: {e}"))
    })?;
    let vocab_size = mapped.metadata.vocab_size.unwrap_or(0);
    realizar::gguf::GGUFConfig::from_apr(&mapped, vocab_size).map_err(|e| {
        CliError::ValidationFailed(format!(
            "post-merge gate: realizar config extraction failed (C-01/C-03): {e}"
        ))
    })?;
    let model = realizar::apr::AprV2Model::load(out).map_err(|e| {
        CliError::ValidationFailed(format!("post-merge gate: realizar APR load failed: {e}"))
    })?;
    let tokenizer_loads = model.load_embedded_bpe_tokenizer().is_some()
        || model.load_embedded_sentencepiece_tokenizer().is_some();
    if tokenizer_loads {
        Ok(())
    } else {
        Err(CliError::ValidationFailed(
            "post-merge gate: realizar cannot load an embedded tokenizer from the merged model"
                .to_string(),
        ))
    }
}

/// Fail-closed post-write gate (C-APR-MERGE-RUNNABLE): re-open the output and
/// assert it is directly runnable. On failure the output is DELETED — merge
/// must never leave an unrunnable artifact on disk.
fn verify_merged_runnable(out: &Path) -> Result<()> {
    let bytes = std::fs::read(out).map_err(|e| {
        CliError::ValidationFailed(format!("post-merge gate: cannot re-read output: {e}"))
    })?;
    aprender::format::v2::AprV2Reader::from_bytes(&bytes).map_err(|e| {
        CliError::ValidationFailed(format!("post-merge gate: output is not valid APR v2: {e}"))
    })?;
    gate_metadata_structural(&bytes)?;
    #[cfg(feature = "inference")]
    gate_realizar_oracle(out)?;
    Ok(())
}

/// FT-20 (#7023): refuse a partial merge (adapter LoRA tensors that matched no base tensor)
/// before anything is written (the per-pair no-change check lives in `run_merge`).
fn check_merge_complete(
    adapter_names: &std::collections::HashSet<String>,
    matched: &std::collections::HashSet<String>,
) -> Result<()> {
    let mut unmatched: Vec<&str> = adapter_names
        .iter()
        .filter(|n| (is_lora_a_name(n) || is_lora_b_name(n)) && !matched.contains(*n))
        .map(String::as_str)
        .collect();
    unmatched.sort_unstable();
    if !unmatched.is_empty() {
        return Err(CliError::ValidationFailed(format!(
            "partial merge refused: {} adapter LoRA tensor(s) matched no base tensor: {}",
            unmatched.len(),
            unmatched.join(", ")
        )));
    }
    Ok(())
}

/// FT-20 (#7023): validate one adapter pair against its base tensor's real dimensions and
/// return the pair's rank. A is `[r, in]`, B is `[out, r]`, the base is `[out, in]`.
fn check_pair_dims(
    base_name: &str,
    base_shape: &[usize],
    a_name: &str,
    a_shape: Option<Vec<usize>>,
    b_name: &str,
    b_shape: Option<Vec<usize>>,
) -> Result<u32> {
    let bad = |why: String| {
        CliError::ValidationFailed(format!(
            "adapter pair {a_name}/{b_name} does not fit base tensor {base_name} \
             (base shape {base_shape:?}, A shape {a_shape:?}, B shape {b_shape:?}): {why}; \
             refusing a partial merge"
        ))
    };
    let (Some(a), Some(b)) = (a_shape.as_deref(), b_shape.as_deref()) else {
        return Err(bad("adapter tensor missing from its header".to_string()));
    };
    let ([out, inp], [ar, ai], [bo, br]) = (base_shape, a, b) else {
        return Err(bad("A, B and base must all be 2-D".to_string()));
    };
    if ar != br || ai != inp || bo != out || *ar == 0 {
        return Err(bad("expected A [r, in] and B [out, r] for base [out, in]".to_string()));
    }
    u32::try_from(*ar).map_err(|_| bad("rank out of range".to_string()))
}

/// Run adapter merge (finetune merge)
#[allow(clippy::disallowed_methods)]
fn run_merge(
    model_path: Option<&Path>,
    adapter_path: Option<&Path>,
    output_path: Option<&Path>,
    json_output: bool,
) -> Result<()> {
    let (model, adapter) = validate_merge_paths(model_path, adapter_path)?;
    let out = output_path.unwrap_or(Path::new("merged.apr"));
    validate_merge_output_extension(out)?;

    if !json_output {
        output::header("APR Finetune — Merge Adapter");
        println!(
            "{}",
            output::kv_table(&[
                ("Base model", model.display().to_string()),
                ("Adapter", adapter.display().to_string()),
                ("Output", out.display().to_string()),
            ])
        );
        println!();
        output::pipeline_stage("Merging", output::StageStatus::Running);
    }

    let rosetta = aprender::format::rosetta::RosettaStone::new();
    let base_report = rosetta
        .inspect(model)
        .map_err(|e| CliError::ValidationFailed(format!("Failed to inspect base model: {e}")))?;
    let adapter_report = rosetta
        .inspect(&adapter)
        .map_err(|e| CliError::ValidationFailed(format!("Failed to inspect adapter: {e}")))?;

    let (lora_rank, lora_alpha) = read_adapter_lora_params(&adapter)?;

    let adapter_names: std::collections::HashSet<String> = adapter_report
        .tensors
        .iter()
        .map(|t| t.name.clone())
        .collect();

    let engine = MergeEngine::new();
    let mut merged_count = 0u64;
    let mut matched_a: std::collections::HashSet<String> = std::collections::HashSet::new();

    // Read base model as V2 to preserve metadata INCLUDING embedded tokenizer.
    // Previous code used AprWriter (v1) which lost the tokenizer section.
    let base_bytes = std::fs::read(model)
        .map_err(|e| CliError::ValidationFailed(format!("Failed to read base model: {e}")))?;
    let base_v2 = aprender::format::v2::AprV2Reader::from_bytes(&base_bytes)
        .map_err(|e| CliError::ValidationFailed(format!("Failed to parse base model as V2: {e}")))?;
    let mut metadata = base_v2.metadata().clone();

    // Add merge provenance to metadata
    metadata.custom.insert(
        "merge_source".to_string(),
        serde_json::json!(model.display().to_string()),
    );
    metadata.custom.insert(
        "merge_adapter".to_string(),
        serde_json::json!(adapter.display().to_string()),
    );
    metadata.custom.insert("lora_rank".to_string(), serde_json::json!(lora_rank));
    metadata.custom.insert("lora_alpha".to_string(), serde_json::json!(lora_alpha));

    // C-APR-MERGE-RUNNABLE: import-produced bases carry HF-alias dimension
    // keys (num_hidden_layers, …) in `custom`. Re-serializing the cloned
    // metadata used to emit BOTH `"num_layers": null` (typed field) AND the
    // alias — poisoning realizar's alias-aware parser with "duplicate field",
    // which its loader swallowed into EMPTY metadata (C-01 + lost tokenizer).
    // Canonicalize aliases into typed fields, then backfill anything still
    // missing from tensor shapes / GH-376-style presets.
    metadata.canonicalize_hf_aliases();
    backfill_arch_dims(&mut metadata, &base_report.tensors);
    // Merged tensors are written as F32 — drop stale quantization markers
    // cloned from a quantized base.
    metadata.quantization = None;
    if metadata.model_type.starts_with("transformer_lm") {
        metadata.model_type = "transformer_lm".to_string();
    }

    let mut writer = aprender::format::v2::AprV2Writer::new(metadata);
    let mut base_loader = aprender::format::rosetta::TensorLoader::new(model);
    let mut adapter_loader = aprender::format::rosetta::TensorLoader::new(&adapter);

    for ti in &base_report.tensors {
        let base_data = base_loader
            .load_f32(&ti.name)
            .map_err(|e| CliError::ValidationFailed(format!("Failed to load {}: {e}", ti.name)))?;

        let pair = adapter_pair_names(&ti.name)
            .into_iter()
            .find(|(a, b)| adapter_names.contains(a) && adapter_names.contains(b));

        let merged = if let Some((a_name, b_name)) = pair {
            let lora_a = adapter_loader
                .load_f32(&a_name)
                .map_err(|e| CliError::ValidationFailed(format!("Failed to load {a_name}: {e}")))?;
            let lora_b = adapter_loader
                .load_f32(&b_name)
                .map_err(|e| CliError::ValidationFailed(format!("Failed to load {b_name}: {e}")))?;

            // Fail closed on a pair whose real dimensions cannot produce this base
            // tensor: A is [r, in], B is [out, r], base is [out, in] (a flat element
            // count alone accepts transposed pairs and rank mismatches).
            let dims = |n: &str| {
                adapter_report
                    .tensors
                    .iter()
                    .find(|t| t.name == n)
                    .map(|t| t.shape.clone())
            };
            let rank = check_pair_dims(&ti.name, &ti.shape, &a_name, dims(&a_name), &b_name, dims(&b_name))?;

            merged_count += 1;
            let out = engine.merge(&base_data, &lora_a, &lora_b, lora_alpha, rank);
            if out.iter().zip(&base_data).all(|(o, b)| o.to_bits() == b.to_bits()) {
                return Err(CliError::ValidationFailed(format!(
                    "merge changed no weight for adapter pair {a_name}/{b_name} on {}; \
                     refusing to write",
                    ti.name
                )));
            }
            matched_a.insert(a_name);
            matched_a.insert(b_name);
            out
        } else {
            base_data
        };

        writer.add_f32_tensor(&ti.name, ti.shape.clone(), &merged);
    }
    // Unmap the inputs before `out` is written: it may be one of them.
    drop((base_loader, adapter_loader));

    // FALSIFY-APR-MERGE-RUNNABLE-005: a merge that merges NOTHING while the
    // adapter carries LoRA tensors is a silent no-op (wrong naming scheme) —
    // fail loudly instead of shipping a byte-identical copy of the base.
    let adapter_lora_count = adapter_names.iter().filter(|n| is_lora_a_name(n)).count();
    if merged_count == 0 && adapter_lora_count > 0 {
        let example = adapter_names
            .iter()
            .find(|n| is_lora_a_name(n))
            .cloned()
            .unwrap_or_default();
        return Err(CliError::ValidationFailed(format!(
            "Adapter contains {adapter_lora_count} LoRA tensor pairs but NONE matched any base \
             tensor (example adapter tensor: {example}). Supported namings: \
             '{{base_tensor}}.lora_a', 'lora.{{layer}}.{{proj}}.lora_a' or PEFT \
             'base_model.model.<module>.lora_A.weight'. \
             Refusing to write a no-op merge."
        )));
    }

    check_merge_complete(&adapter_names, &matched_a)?;

    let bytes = writer.write().map_err(|e| {
        CliError::ValidationFailed(format!("Failed to serialize merged model: {e}"))
    })?;
    std::fs::write(out, &bytes)
        .map_err(|e| CliError::ValidationFailed(format!("Failed to write output: {e}")))?;

    // FALSIFY-APR-MERGE-RUNNABLE-001: fail-closed post-write gate. The merged
    // file must be directly runnable by `apr run` (C-01/C-03 metadata +
    // loadable embedded tokenizer). On failure: delete the output, error loud.
    if let Err(e) = verify_merged_runnable(out) {
        let _ = std::fs::remove_file(out);
        return Err(CliError::ValidationFailed(format!(
            "Post-merge runnability gate FAILED — output deleted ({}): {e}",
            out.display()
        )));
    }

    display_merge_result(
        model,
        &adapter,
        out,
        bytes.len() as u64,
        merged_count,
        adapter_lora_count,
        base_report.tensors.len(),
        lora_rank,
        lora_alpha,
        json_output,
    );
    Ok(())
}

/// Check if a tensor name is eligible for LoRA adaptation.
#[allow(dead_code)]
fn is_lora_eligible(name: &str) -> bool {
    // Target attention and MLP projection layers
    let targets = [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
        "attn_q",
        "attn_k",
        "attn_v",
        "attn_output",
        "ffn_gate",
        "ffn_up",
        "ffn_down",
        "self_attn",
        "mlp",
    ];
    // Must be a weight tensor (not bias, norm, embedding)
    let is_weight = name.ends_with(".weight") || name.ends_with("weight");
    let is_excluded = name.contains("embed")
        || name.contains("norm")
        || name.contains("bias")
        || name.contains("lm_head")
        || name.contains("token_embd")
        || name.contains("wte")
        || name.contains("wpe");

    is_weight && !is_excluded && targets.iter().any(|t| name.contains(t))
}

/// Deterministic pseudo-random seed from tensor name + index.
#[allow(dead_code)]
fn hash_seed(name: &str, idx: usize) -> u64 {
    // Simple FNV-1a inspired hash for deterministic initialization
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for b in name.bytes() {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash ^= idx as u64;
    hash = hash.wrapping_mul(0x0100_0000_01b3);
    hash
}

/// Parse model size string (e.g., "7B", "1.5B", "70B")
fn parse_model_size(size: &str) -> Result<u64> {
    let size = size.to_uppercase();
    let (num_str, multiplier) = if size.ends_with('B') {
        (&size[..size.len() - 1], 1_000_000_000u64)
    } else if size.ends_with('M') {
        (&size[..size.len() - 1], 1_000_000u64)
    } else {
        return Err(CliError::ValidationFailed(format!(
            "Invalid model size format: {size}. Use: 7B, 1.5B, 70B, etc."
        )));
    };

    let num: f64 = num_str.parse().map_err(|_| {
        CliError::ValidationFailed(format!("Invalid number in model size: {num_str}"))
    })?;

    let params = num * multiplier as f64;
    // NaN fails both comparisons; infinity fails the second.
    if !(params >= 1.0 && params < u64::MAX as f64) {
        return Err(CliError::ValidationFailed(format!(
            "Model size must be at least 1 parameter and fit in 64 bits: {size}"
        )));
    }
    Ok(params as u64)
}

/// Estimate parameters from GGUF metadata or file size fallback.
/// GH-625: file_size * 2 overestimates (Q4_K_M has mixed dtypes + F32 biases).
fn estimate_params_from_file(path: &Path) -> Result<u64> {
    // Try RosettaStone inspection for accurate param count
    if let Ok(report) = aprender::format::rosetta::RosettaStone::new().inspect(path) {
        if report.total_params > 0 {
            return Ok(report.total_params as u64);
        }
    }
    // Fallback: file size heuristic (Q4 ≈ 0.5 bytes/param)
    let metadata = std::fs::metadata(path)
        .map_err(|e| CliError::ValidationFailed(format!("Cannot read model file: {e}")))?;
    Ok(metadata.len() * 2)
}

/// Format parameter count for display
fn format_params(params: u64) -> String {
    if params >= 1_000_000_000 {
        format!("{:.1}B", params as f64 / 1_000_000_000.0)
    } else if params >= 1_000_000 {
        format!("{:.1}M", params as f64 / 1_000_000.0)
    } else {
        format!("{params}")
    }
}

#[cfg(test)]
mod g6_vocab_merge_tests {
    use super::gate_metadata_structural;
    use aprender::format::v2::{AprV2Metadata, AprV2Writer};
    fn apr(vs: usize, tv: usize) -> Vec<u8> {
        let mut m = AprV2Metadata {
            architecture: Some("qwen2".into()),
            hidden_size: Some(4), num_layers: Some(1), num_heads: Some(1),
            intermediate_size: Some(4), vocab_size: Some(vs), ..AprV2Metadata::new("qwen2")
        };
        let v: Vec<String> = (0..tv).map(|i| format!("t{i}")).collect();
        m.custom.insert("tokenizer.vocabulary".into(), serde_json::json!(v));
        m.custom.insert("tokenizer.merges".into(), serde_json::json!(["t0 t1"]));
        AprV2Writer::new(m).write().expect("apr")
    }
    #[test]
    fn gate_metadata_structural_allows_padded_lm_head_and_refuses_tokenizer_exceeding_vocab_g6() {
        assert!(gate_metadata_structural(&apr(6, 6)).is_ok());
        assert!(gate_metadata_structural(&apr(6, 5)).is_ok());
        assert!(gate_metadata_structural(&apr(6, 7)).is_err());
    }
}

