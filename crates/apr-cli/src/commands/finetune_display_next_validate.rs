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
fn validate_merge_output_extension(out: &Path, direct_q4k: bool) -> Result<()> {
    match out.extension().and_then(|e| e.to_str()) {
        Some("apr") => Ok(()),
        Some("gguf") if direct_q4k => Ok(()),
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
    let mapped = aprender::bundle::MappedFile::open(out).map_err(|e| {
        CliError::ValidationFailed(format!("post-merge gate: cannot mmap output: {e}"))
    })?;
    aprender::format::v2::AprV2ReaderRef::from_bytes(mapped.as_slice()).map_err(|e| {
        CliError::ValidationFailed(format!("post-merge gate: output is not valid APR v2: {e}"))
    })?;
    gate_metadata_structural(mapped.as_slice())?;
    drop(mapped);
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
/// Predicate for direct Q4K streaming merge: quantize 2D+ weight projections
/// (including untied `lm_head.weight` / `output.weight`) with >= 256 elements,
/// keeping embeddings, norms, scales, and biases in full precision.
/// Quantizing `lm_head.weight` to Q4K ensures `realizar`'s ALB-095 Q4K GPU path
/// dispatches untied `lm_head` via `quantized_gemv` instead of falling back to
/// `embed_tokens` on CPU (`apr_q4k.rs:1277-1305`).
fn should_merge_quantize_q4k(name: &str, shape: &[usize], data_len: usize) -> bool {
    shape.len() >= 2
        && data_len >= 256
        && !name.contains("bias")
        && !name.contains("norm")
        && !name.contains("scale")
        && !name.contains("embed")
        && !name.contains("embd")
        && !name.contains("wte")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MergeProfile {
    Unquantized,
    Q4K,
    NagiV3CuMp,
    NagiV3Cu,
}

impl MergeProfile {
    fn is_quantized(self) -> bool {
        !matches!(self, Self::Unquantized)
    }

    fn uses_swiglu_gauge(self) -> bool {
        matches!(self, Self::NagiV3Cu)
    }

    fn parse_env(profile_env: Option<&str>, direct_q4k_env: Option<&str>) -> Result<Self> {
        match profile_env.map(str::trim).filter(|s| !s.is_empty()) {
            Some("q4k") => Ok(Self::Q4K),
            Some("nagi-v3-cu-mp") => Ok(Self::NagiV3CuMp),
            Some("nagi-v3-cu") => Ok(Self::NagiV3Cu),
            Some(other) => Err(CliError::ValidationFailed(format!(
                "Unknown APR_MERGE_PROFILE='{other}'; expected one of: q4k, nagi-v3-cu-mp, nagi-v3-cu"
            ))),
            None => {
                if direct_q4k_env == Some("1") {
                    Ok(Self::Q4K)
                } else {
                    Ok(Self::Unquantized)
                }
            }
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Unquantized => "unquantized",
            Self::Q4K => "q4k",
            Self::NagiV3CuMp => "nagi-v3-cu-mp",
            Self::NagiV3Cu => "nagi-v3-cu",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MergeQuantTarget {
    F32,
    Q4K,
    Q6K,
}

fn extract_layer_index(name: &str) -> Option<usize> {
    let rest = name
        .strip_prefix("model.layers.")
        .or_else(|| name.strip_prefix("layers."))
        .or_else(|| name.strip_prefix("blk."))?;
    let (idx_str, _) = rest.split_once('.')?;
    idx_str.parse::<usize>().ok()
}

fn select_merge_quant_target(
    name: &str,
    shape: &[usize],
    data_len: usize,
    num_layers: usize,
    profile: MergeProfile,
) -> MergeQuantTarget {
    if shape.len() < 2
        || data_len < 256
        || name.contains("bias")
        || name.contains("norm")
        || name.contains("scale")
    {
        return MergeQuantTarget::F32;
    }
    match profile {
        MergeProfile::Unquantized => MergeQuantTarget::F32,
        MergeProfile::Q4K => {
            if should_merge_quantize_q4k(name, shape, data_len) {
                MergeQuantTarget::Q4K
            } else {
                MergeQuantTarget::F32
            }
        }
        MergeProfile::NagiV3CuMp | MergeProfile::NagiV3Cu => {
            // Output head (lm_head / output.weight) -> Q6_K (critical logit precision).
            if name == "lm_head.weight" || name == "output.weight" {
                return MergeQuantTarget::Q6K;
            }
            // Token embeddings -> Q6_K (shrinks 2.18 GB F32 -> 426 MB while keeping 6-bit precision).
            if name.contains("embed") || name.contains("embd") || name.contains("wte") {
                return MergeQuantTarget::Q6K;
            }
            // All K/V projections -> Q6_K (fast cuBLAS prefill + GEMV path in aprender-serve).
            if name.ends_with(".k_proj.weight")
                || name.ends_with(".v_proj.weight")
                || name.ends_with(".attn_k.weight")
                || name.ends_with(".attn_v.weight")
            {
                return MergeQuantTarget::Q6K;
            }
            // Boundary layers (first 4 and last 2): elevate down_proj & o_proj to Q6_K.
            if let Some(layer_idx) = extract_layer_index(name) {
                let is_boundary = layer_idx < 4
                    || (num_layers > 0 && layer_idx.saturating_add(2) >= num_layers);
                if is_boundary
                    && (name.ends_with(".down_proj.weight")
                        || name.ends_with(".ffn_down.weight")
                        || name.ends_with(".o_proj.weight")
                        || name.ends_with(".attn_output.weight"))
                {
                    return MergeQuantTarget::Q6K;
                }
            }
            MergeQuantTarget::Q4K
        }
    }
}

/// Expected raw byte length of a Q6_K tensor (row-padded for 2D matrices,
/// matching `trueno_quant::quantize_q6_k_matrix`).
fn expected_q6k_bytes(shape: &[usize]) -> Option<usize> {
    const SUPER_BLOCK_SIZE: usize = 256;
    const SUPER_BLOCK_BYTES: usize = 210;
    if shape.len() == 2 {
        let blocks_per_row = shape[1].div_ceil(SUPER_BLOCK_SIZE);
        shape[0]
            .checked_mul(blocks_per_row)?
            .checked_mul(SUPER_BLOCK_BYTES)
    } else {
        let elems = shape.iter().try_fold(1usize, |a, &d| a.checked_mul(d))?;
        elems.div_ceil(SUPER_BLOCK_SIZE).checked_mul(SUPER_BLOCK_BYTES)
    }
}

/// Stream-quantize an F32 weight tensor to Q6_K bytes, using Rayon across
/// super-block chunks for large 256-aligned 2D matrices. Rejects non-finite values fail-closed.
fn quantize_q6k_streaming(name: &str, data: &[f32], shape: &[usize]) -> Result<Vec<u8>> {
    use rayon::prelude::*;
    let expected_elems = shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d));
    if expected_elems != Some(data.len()) {
        return Err(CliError::ValidationFailed(format!(
            "Tensor {name} has {} elements, expected {expected_elems:?} for shape {shape:?}",
            data.len()
        )));
    }
    if let Some((idx, &v)) = data.iter().enumerate().find(|(_, v)| !v.is_finite()) {
        return Err(CliError::ValidationFailed(format!(
            "Non-finite value ({v}) at index {idx} in tensor {name}; refusing Q6K quantization"
        )));
    }
    if shape.len() == 2
        && shape[1] > 0
        && shape[1].is_multiple_of(256)
        && data.len().is_multiple_of(256)
        && data.len() >= 65_536
    {
        let chunk = 256 * 16;
        let aligned = data.len() - (data.len() % chunk);
        let mut out: Vec<u8> = data[..aligned]
            .par_chunks_exact(chunk)
            .flat_map(trueno_quant::quantize_q6_k)
            .collect();
        if aligned < data.len() {
            let tail: Vec<u8> = data[aligned..]
                .par_chunks_exact(256)
                .flat_map(trueno_quant::quantize_q6_k)
                .collect();
            out.extend_from_slice(&tail);
        }
        return Ok(out);
    }
    Ok(trueno_quant::quantize_q6_k_matrix(data, shape))
}

fn swiglu_up_sibling_name(down_name: &str) -> Option<String> {
    if let Some(prefix) = down_name.strip_suffix(".mlp.down_proj.weight") {
        return Some(format!("{prefix}.mlp.up_proj.weight"));
    }
    if let Some(prefix) = down_name.strip_suffix(".ffn_down.weight") {
        return Some(format!("{prefix}.ffn_up.weight"));
    }
    None
}

#[derive(Debug, Clone, Copy)]
struct SwiGluGaugeStats {
    min_d: f32,
    max_d: f32,
    probe_rel_err: f32,
}

fn swiglu_probe_forward(
    up: &[f32],
    down: &[f32],
    intermediate: usize,
    hidden: usize,
    x: &[f32],
    g: &[f32],
) -> Vec<f32> {
    let mut h = vec![0.0f64; intermediate];
    for i in 0..intermediate {
        let row = &up[i * hidden..(i + 1) * hidden];
        let mut acc = 0.0f64;
        for j in 0..hidden {
            acc += f64::from(row[j]) * f64::from(x[j]);
        }
        h[i] = acc * f64::from(g[i]);
    }
    let mut y = vec![0.0f32; hidden];
    for r in 0..hidden {
        let row = &down[r * intermediate..(r + 1) * intermediate];
        let mut acc = 0.0f64;
        for i in 0..intermediate {
            acc += f64::from(row[i]) * h[i];
        }
        y[r] = acc as f32;
    }
    y
}

/// Apply exact SwiGLU diagonal gauge balancing across `(W_up, W_down)`:
/// `W_up'[i, :] = d_i * W_up[i, :]`, `W_down'[:, i] = W_down[:, i] / d_i`,
/// where `d_i = sqrt(max_abs(col_i(W_down)) / max_abs(row_i(W_up)))` clamped
/// to `[1/clamp_max, clamp_max]`. Preserves `W_down * (g ⊙ (W_up * x))`
/// identically in real arithmetic; fail-closed on probe drift > 1e-4.
fn apply_swiglu_diagonal_gauge(
    up: &mut [f32],
    up_shape: &[usize],
    down: &mut [f32],
    down_shape: &[usize],
    clamp_max: f32,
) -> Result<SwiGluGaugeStats> {
    if up_shape.len() != 2 || down_shape.len() != 2 {
        return Err(CliError::ValidationFailed(format!(
            "SwiGLU gauge requires 2D tensors, got up={up_shape:?}, down={down_shape:?}"
        )));
    }
    let intermediate = up_shape[0];
    let hidden = up_shape[1];
    if down_shape[0] != hidden || down_shape[1] != intermediate {
        return Err(CliError::ValidationFailed(format!(
            "SwiGLU gauge shape mismatch: up={up_shape:?} vs down={down_shape:?}"
        )));
    }
    if up.len() != intermediate * hidden || down.len() != hidden * intermediate {
        return Err(CliError::ValidationFailed(
            "SwiGLU gauge buffer length mismatch".to_string(),
        ));
    }
    if !(clamp_max >= 1.0 && clamp_max.is_finite()) {
        return Err(CliError::ValidationFailed(format!(
            "SwiGLU gauge clamp_max must be finite >= 1.0, got {clamp_max}"
        )));
    }

    // Deterministic unit-scale probe vectors for fail-closed invariance check.
    let x: Vec<f32> = (0..hidden)
        .map(|j| (((j.wrapping_mul(2654435761) >> 16) & 0xFF) as f32 - 127.5) / 128.0)
        .collect();
    let g: Vec<f32> = (0..intermediate)
        .map(|i| (((i.wrapping_mul(2246822519) >> 16) & 0xFF) as f32 - 127.5) / 128.0)
        .collect();
    let y_before = swiglu_probe_forward(up, down, intermediate, hidden, &x, &g);

    let mut max_down = vec![0.0f32; intermediate];
    for r in 0..hidden {
        let row = &down[r * intermediate..(r + 1) * intermediate];
        for i in 0..intermediate {
            let a = row[i].abs();
            if a > max_down[i] {
                max_down[i] = a;
            }
        }
    }

    let clamp_min = 1.0 / clamp_max;
    let mut scales = vec![1.0f32; intermediate];
    let mut min_d = f32::INFINITY;
    let mut max_d = 0.0f32;
    for i in 0..intermediate {
        let row = &up[i * hidden..(i + 1) * hidden];
        let mut max_up = 0.0f32;
        for &v in row {
            let a = v.abs();
            if a > max_up {
                max_up = a;
            }
        }
        let d = if max_up > 1e-8 && max_down[i] > 1e-8 {
            (max_down[i] / max_up).sqrt().clamp(clamp_min, clamp_max)
        } else {
            1.0
        };
        scales[i] = d;
        if d < min_d {
            min_d = d;
        }
        if d > max_d {
            max_d = d;
        }
    }

    for i in 0..intermediate {
        let d = scales[i];
        if (d - 1.0).abs() > 1e-7 {
            let row = &mut up[i * hidden..(i + 1) * hidden];
            for v in row {
                *v *= d;
            }
        }
    }
    for r in 0..hidden {
        let row = &mut down[r * intermediate..(r + 1) * intermediate];
        for i in 0..intermediate {
            let d = scales[i];
            if (d - 1.0).abs() > 1e-7 {
                row[i] /= d;
            }
        }
    }

    let y_after = swiglu_probe_forward(up, down, intermediate, hidden, &x, &g);
    let mut max_diff = 0.0f32;
    let mut max_ref = 0.0f32;
    for (&a, &b) in y_after.iter().zip(y_before.iter()) {
        if !a.is_finite() {
            return Err(CliError::ValidationFailed(
                "SwiGLU gauge produced non-finite probe output".to_string(),
            ));
        }
        max_diff = max_diff.max((a - b).abs());
        max_ref = max_ref.max(b.abs());
    }
    let probe_rel_err = max_diff / (max_ref + 1e-6);
    if probe_rel_err > 1e-4 {
        return Err(CliError::ValidationFailed(format!(
            "SwiGLU gauge invariance check FAILED: rel_err={probe_rel_err:.3e} > 1e-4"
        )));
    }

    Ok(SwiGluGaugeStats {
        min_d,
        max_d,
        probe_rel_err,
    })
}

/// Expected raw byte length of a Q4_K tensor (row-padded for 2D matrices,
/// matching `trueno_quant::quantize_q4_k_matrix`).
fn expected_q4k_bytes(shape: &[usize]) -> Option<usize> {
    const SUPER_BLOCK_SIZE: usize = 256;
    const SUPER_BLOCK_BYTES: usize = 144;
    if shape.len() == 2 {
        let blocks_per_row = shape[1].div_ceil(SUPER_BLOCK_SIZE);
        shape[0]
            .checked_mul(blocks_per_row)?
            .checked_mul(SUPER_BLOCK_BYTES)
    } else {
        let elems = shape.iter().try_fold(1usize, |a, &d| a.checked_mul(d))?;
        elems.div_ceil(SUPER_BLOCK_SIZE).checked_mul(SUPER_BLOCK_BYTES)
    }
}

/// Decode a base tensor to F32, handling row-padded 2D Q4_K / Q6_K tensors
/// (`shape[1] % 256 != 0`, GH-202) without shifting subsequent rows.
fn decode_base_tensor_f32(
    base_v2: &aprender::format::v2::AprV2ReaderRef<'_>,
    name: &str,
    shape: &[usize],
) -> Result<Vec<f32>> {
    use aprender::format::v2::TensorDType;
    use aprender::format::AprV2DequantExt;
    if let (Some(entry), Some(raw)) = (base_v2.get_tensor(name), base_v2.get_tensor_data(name)) {
        if shape.len() == 2 && !shape[1].is_multiple_of(256) {
            let block_bytes_and_fn: Option<(usize, fn(&[u8], usize) -> Vec<f32>)> =
                match entry.dtype {
                    TensorDType::Q4K => Some((144, trueno_quant::dequantize_q4_k_to_f32)),
                    TensorDType::Q6K => Some((210, trueno_quant::dequantize_q6_k_to_f32)),
                    _ => None,
                };
            if let Some((block_bytes, dequant_row)) = block_bytes_and_fn {
                let rows = shape[0];
                let cols = shape[1];
                let row_bytes = cols
                    .div_ceil(256)
                    .checked_mul(block_bytes)
                    .ok_or_else(|| {
                        CliError::ValidationFailed(format!(
                            "{:?} row byte overflow for {name}",
                            entry.dtype
                        ))
                    })?;
                let expected = rows.checked_mul(row_bytes).ok_or_else(|| {
                    CliError::ValidationFailed(format!(
                        "{:?} row size overflow for {name}",
                        entry.dtype
                    ))
                })?;
                if raw.len() != expected {
                    return Err(CliError::ValidationFailed(format!(
                        "{:?} tensor {name} has {} bytes, expected {expected} for shape {shape:?}",
                        entry.dtype,
                        raw.len()
                    )));
                }
                let total_elems = rows.checked_mul(cols).ok_or_else(|| {
                    CliError::ValidationFailed(format!(
                        "{:?} element count overflow for {name}",
                        entry.dtype
                    ))
                })?;
                let mut out = Vec::with_capacity(total_elems);
                for r in 0..rows {
                    let slice = &raw[r * row_bytes..(r + 1) * row_bytes];
                    let row_f32 = dequant_row(slice, cols);
                    out.extend_from_slice(&row_f32);
                }
                return Ok(out);
            }
        }
    }
    base_v2.get_tensor_as_f32(name).ok_or_else(|| {
        CliError::ValidationFailed(format!("Failed to decode base tensor {name}"))
    })
}

/// Stream-quantize an F32 weight tensor to Q4_K bytes, using Rayon across
/// super-block chunks for large 256-aligned 2D matrices (byte-identical to
/// `quantize_q4_k_matrix`). Rejects non-finite values fail-closed.
fn quantize_q4k_streaming(name: &str, data: &[f32], shape: &[usize]) -> Result<Vec<u8>> {
    use rayon::prelude::*;
    let expected_elems = shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d));
    if expected_elems != Some(data.len()) {
        return Err(CliError::ValidationFailed(format!(
            "Tensor {name} has {} elements, expected {expected_elems:?} for shape {shape:?}",
            data.len()
        )));
    }
    if let Some((idx, &v)) = data.iter().enumerate().find(|(_, v)| !v.is_finite()) {
        return Err(CliError::ValidationFailed(format!(
            "Non-finite value ({v}) at index {idx} in tensor {name}; refusing Q4K quantization"
        )));
    }
    if shape.len() == 2
        && shape[1] > 0
        && shape[1].is_multiple_of(256)
        && data.len().is_multiple_of(256)
        && data.len() >= 65_536
    {
        let chunk = 256 * 16;
        let aligned = data.len() - (data.len() % chunk);
        let mut out: Vec<u8> = data[..aligned]
            .par_chunks_exact(chunk)
            .flat_map(trueno_quant::quantize_q4_k)
            .collect();
        if aligned < data.len() {
            let tail: Vec<u8> = data[aligned..]
                .par_chunks_exact(256)
                .flat_map(trueno_quant::quantize_q4_k)
                .collect();
            out.extend_from_slice(&tail);
        }
        return Ok(out);
    }
    Ok(trueno_quant::quantize_q4_k_matrix(data, shape))
}

fn gguf_align_pad(len: u64) -> usize {
    let a = aprender::format::gguf::GGUF_DEFAULT_ALIGNMENT as u64;
    ((a - (len % a)) % a) as usize
}

/// Map HuggingFace tensor names to GGML/GGUF tensor names (fail closed on unknown names).
fn hf_to_gguf_tensor_name(name: &str) -> Result<String> {
    if name.starts_with("blk.")
        || matches!(
            name,
            "token_embd.weight" | "output_norm.weight" | "output.weight"
        )
    {
        return Ok(name.to_string());
    }
    match name {
        "model.embed_tokens.weight" | "embed_tokens.weight" | "transformer.wte.weight" => {
            return Ok("token_embd.weight".to_string());
        }
        "model.norm.weight" | "norm.weight" | "transformer.ln_f.weight" => {
            return Ok("output_norm.weight".to_string());
        }
        "lm_head.weight" => return Ok("output.weight".to_string()),
        _ => {}
    }
    if let Some(rest) = name
        .strip_prefix("model.layers.")
        .or_else(|| name.strip_prefix("layers."))
    {
        if let Some((layer_idx, suffix)) = rest.split_once('.') {
            let mapped = match suffix {
                "input_layernorm.weight" => Some("attn_norm.weight"),
                "post_attention_layernorm.weight" => Some("ffn_norm.weight"),
                "self_attn.q_proj.weight" => Some("attn_q.weight"),
                "self_attn.q_proj.bias" => Some("attn_q.bias"),
                "self_attn.k_proj.weight" => Some("attn_k.weight"),
                "self_attn.k_proj.bias" => Some("attn_k.bias"),
                "self_attn.v_proj.weight" => Some("attn_v.weight"),
                "self_attn.v_proj.bias" => Some("attn_v.bias"),
                "self_attn.o_proj.weight" => Some("attn_output.weight"),
                "self_attn.o_proj.bias" => Some("attn_output.bias"),
                "self_attn.q_norm.weight" => Some("attn_q_norm.weight"),
                "self_attn.k_norm.weight" => Some("attn_k_norm.weight"),
                "mlp.gate_proj.weight" => Some("ffn_gate.weight"),
                "mlp.up_proj.weight" => Some("ffn_up.weight"),
                "mlp.down_proj.weight" => Some("ffn_down.weight"),
                _ => None,
            };
            if let Some(m) = mapped {
                return Ok(format!("blk.{layer_idx}.{m}"));
            }
        }
    }
    Err(CliError::ValidationFailed(format!(
        "Cannot map tensor '{name}' to GGUF name; refusing silent drop"
    )))
}

/// Build GGUF architecture + tokenizer metadata from APR v2 metadata.
fn build_gguf_metadata_from_apr(
    meta: &aprender::format::v2::AprV2Metadata,
) -> Result<Vec<(String, aprender::format::gguf::GgufValue)>> {
    use aprender::format::gguf::GgufValue;

    let raw_arch = meta
        .architecture
        .as_deref()
        .unwrap_or("qwen2")
        .to_lowercase();
    let arch = match raw_arch.as_str() {
        "qwen2forcausallm" | "qwen2.5" => "qwen2".to_string(),
        "qwen3forcausallm" => "qwen3".to_string(),
        "llamaforcausallm" => "llama".to_string(),
        "mistralforcausallm" => "mistral".to_string(),
        "gemmaforcausallm" => "gemma".to_string(),
        "gemma2forcausallm" => "gemma2".to_string(),
        "phi3forcausallm" => "phi3".to_string(),
        other => other
            .strip_suffix("forcausallm")
            .unwrap_or(other)
            .to_string(),
    };
    let req = |v: Option<usize>, field: &str| -> Result<usize> {
        v.ok_or_else(|| {
            CliError::ValidationFailed(format!("Missing {field} in metadata for GGUF export"))
        })
    };
    let hidden_size = req(meta.hidden_size, "hidden_size")?;
    let num_layers = req(meta.num_layers, "num_layers")?;
    let num_heads = req(meta.num_heads, "num_heads")?;
    if num_heads == 0 {
        return Err(CliError::ValidationFailed(
            "num_heads must be > 0 for GGUF export".to_string(),
        ));
    }
    let num_kv_heads = meta.num_kv_heads.unwrap_or(num_heads);
    let vocab_size = req(meta.vocab_size, "vocab_size")?;
    let intermediate_size = req(meta.intermediate_size, "intermediate_size")?;
    let max_pos = meta
        .max_position_embeddings
        .filter(|&v| v > 0)
        .unwrap_or(32768);
    let rope_theta = meta.rope_theta.unwrap_or(
        if arch.starts_with("qwen2") || arch.starts_with("qwen3") {
            1_000_000.0
        } else {
            10_000.0
        },
    );
    let rms_norm_eps = meta.rms_norm_eps.unwrap_or(1e-6);
    let head_dim = meta.head_dim.unwrap_or(hidden_size / num_heads);
    let model_name = meta.name.clone().unwrap_or_else(|| "model".to_string());

    let mut kv = vec![
        ("general.architecture".to_string(), GgufValue::String(arch.clone())),
        ("general.name".to_string(), GgufValue::String(model_name)),
        ("general.quantization_version".to_string(), GgufValue::Uint32(2)),
        ("general.file_type".to_string(), GgufValue::Uint32(15)),
        (format!("{arch}.context_length"), GgufValue::Uint32(max_pos as u32)),
        (format!("{arch}.embedding_length"), GgufValue::Uint32(hidden_size as u32)),
        (format!("{arch}.block_count"), GgufValue::Uint32(num_layers as u32)),
        (format!("{arch}.feed_forward_length"), GgufValue::Uint32(intermediate_size as u32)),
        (format!("{arch}.attention.head_count"), GgufValue::Uint32(num_heads as u32)),
        (format!("{arch}.attention.head_count_kv"), GgufValue::Uint32(num_kv_heads as u32)),
        (
            format!("{arch}.attention.layer_norm_rms_epsilon"),
            GgufValue::Float32(rms_norm_eps),
        ),
        (format!("{arch}.rope.dimension_count"), GgufValue::Uint32(head_dim as u32)),
        (format!("{arch}.rope.freq_base"), GgufValue::Float32(rope_theta)),
        (format!("{arch}.vocab_size"), GgufValue::Uint32(vocab_size as u32)),
    ];

    let custom = &meta.custom;
    let raw_tok_model = custom
        .get("tokenizer.model")
        .and_then(|v| v.as_str())
        .or_else(|| custom.get("tokenizer.model_type").and_then(|v| v.as_str()))
        .unwrap_or("gpt2");
    let tok_model = if raw_tok_model.eq_ignore_ascii_case("bpe") {
        "gpt2"
    } else {
        raw_tok_model
    };
    kv.push((
        "tokenizer.ggml.model".to_string(),
        GgufValue::String(tok_model.to_string()),
    ));
    let pre = custom
        .get("tokenizer.pre_type")
        .and_then(|v| v.as_str())
        .unwrap_or(if arch.starts_with("qwen2") || arch.starts_with("qwen3") {
            "qwen2"
        } else {
            "default"
        });
    kv.push((
        "tokenizer.ggml.pre".to_string(),
        GgufValue::String(pre.to_string()),
    ));

    let mut resolved_tokens: Vec<String> = Vec::new();
    if let Some(arr) = custom.get("tokenizer.vocabulary").and_then(|v| v.as_array()) {
        resolved_tokens = arr
            .iter()
            .filter_map(|v| v.as_str().map(String::from))
            .collect();
        if !resolved_tokens.is_empty() {
            for i in resolved_tokens.len()..vocab_size {
                resolved_tokens.push(format!("<|pad_{i}|>"));
            }
            kv.push((
                "tokenizer.ggml.tokens".to_string(),
                GgufValue::ArrayString(resolved_tokens.clone()),
            ));
        }
    }
    if let Some(arr) = custom.get("tokenizer.merges").and_then(|v| v.as_array()) {
        let merges: Vec<String> = arr
            .iter()
            .filter_map(|v| v.as_str().map(String::from))
            .collect();
        if !merges.is_empty() {
            kv.push((
                "tokenizer.ggml.merges".to_string(),
                GgufValue::ArrayString(merges),
            ));
        }
    }
    let u32_from_scalar_or_array = |key: &str| -> Option<u32> {
        let val = custom.get(key)?;
        val.as_u64()
            .or_else(|| val.as_array().and_then(|a| a.first()).and_then(|v| v.as_u64()))
            .and_then(|n| u32::try_from(n).ok())
    };
    if let Some(bos) = u32_from_scalar_or_array("tokenizer.bos_token_id") {
        kv.push(("tokenizer.ggml.bos_token_id".to_string(), GgufValue::Uint32(bos)));
    }
    let eos = u32_from_scalar_or_array("tokenizer.eos_token_id")
        .or_else(|| {
            ["<|im_end|>", "<|endoftext|>", "</s>"]
                .iter()
                .find_map(|tok| resolved_tokens.iter().position(|t| t == tok))
                .and_then(|idx| u32::try_from(idx).ok())
        })
        .or_else(|| {
            if (arch.starts_with("qwen2") || arch.starts_with("qwen3")) && vocab_size > 151_645 {
                Some(151_645)
            } else {
                None
            }
        });
    if let Some(eos_id) = eos {
        kv.push(("tokenizer.ggml.eos_token_id".to_string(), GgufValue::Uint32(eos_id)));
    }
    if let Some(pad) = u32_from_scalar_or_array("tokenizer.padding_token_id") {
        kv.push(("tokenizer.ggml.padding_token_id".to_string(), GgufValue::Uint32(pad)));
    }
    if !resolved_tokens.is_empty() {
        if let Some(arr) = custom.get("tokenizer.token_type").and_then(|v| v.as_array()) {
            let mut types: Vec<i32> = arr
                .iter()
                .filter_map(|v| v.as_i64().map(|n| n as i32))
                .collect();
            if !types.is_empty() {
                types.truncate(resolved_tokens.len());
                if types.len() < resolved_tokens.len() {
                    // LLAMA_TOKEN_TYPE_UNUSED = 5 so padded <|pad_i|> slots stay non-emittable
                    // under response_format constraint_vocab() masking.
                    types.resize(resolved_tokens.len(), 5);
                }
                kv.push((
                    "tokenizer.ggml.token_type".to_string(),
                    GgufValue::ArrayInt32(types),
                ));
            }
        }
    }
    if let Some(add_bos) = custom
        .get("tokenizer.add_bos_token")
        .and_then(|v| v.as_bool())
    {
        kv.push((
            "tokenizer.ggml.add_bos_token".to_string(),
            GgufValue::Bool(add_bos),
        ));
    }
    let chat_tmpl = meta.chat_template.as_deref().or_else(|| {
        custom
            .get("tokenizer.chat_template")
            .and_then(|v| v.as_str())
    });
    if let Some(tmpl) = chat_tmpl {
        kv.push((
            "tokenizer.chat_template".to_string(),
            GgufValue::String(tmpl.to_string()),
        ));
    }
    Ok(kv)
}

/// Constant-memory streaming GGUF v3 writer: writes tensor payloads to an
/// unlinked temp file (respects `TMPDIR`) and streams header + metadata +
/// tensor index + payloads to the final `.gguf` file on `finalize`.
struct GgufStreamingWriter {
    metadata: Vec<(String, aprender::format::gguf::GgufValue)>,
    tensor_infos: Vec<aprender::format::gguf::GgufTensorInfo>,
    data_writer: std::io::BufWriter<std::fs::File>,
    data_offset: u64,
}

impl GgufStreamingWriter {
    fn new(meta: &aprender::format::v2::AprV2Metadata) -> Result<Self> {
        let metadata = build_gguf_metadata_from_apr(meta)?;
        let tmp = tempfile::tempfile().map_err(|e| {
            CliError::ValidationFailed(format!("Failed to create GGUF temp file: {e}"))
        })?;
        Ok(Self {
            metadata,
            tensor_infos: Vec::new(),
            data_writer: std::io::BufWriter::with_capacity(4 * 1024 * 1024, tmp),
            data_offset: 0,
        })
    }

    fn gguf_dims(shape: &[usize]) -> Vec<u64> {
        if shape.len() == 2 {
            vec![shape[1] as u64, shape[0] as u64]
        } else {
            shape.iter().map(|&d| d as u64).collect()
        }
    }

    fn write_padding(&mut self, byte_len: u64) -> Result<()> {
        use std::io::Write;
        let pad = gguf_align_pad(byte_len);
        if pad > 0 {
            let zeros = [0u8; 32];
            self.data_writer.write_all(&zeros[..pad]).map_err(|e| {
                CliError::ValidationFailed(format!("Failed to write GGUF padding: {e}"))
            })?;
        }
        self.data_offset = self
            .data_offset
            .checked_add(byte_len)
            .and_then(|v| v.checked_add(pad as u64))
            .ok_or_else(|| CliError::ValidationFailed("GGUF data offset overflow".to_string()))?;
        Ok(())
    }

    fn add_raw(
        &mut self,
        name: &str,
        dtype: aprender::format::gguf::GgmlType,
        shape: &[usize],
        raw: &[u8],
    ) -> Result<()> {
        use std::io::Write;
        if raw.is_empty() {
            return Ok(());
        }
        let gguf_name = hf_to_gguf_tensor_name(name)?;
        let dims = Self::gguf_dims(shape);
        self.tensor_infos.push(aprender::format::gguf::GgufTensorInfo {
            name: gguf_name,
            n_dims: dims.len() as u32,
            dims,
            dtype,
            offset: self.data_offset,
        });
        self.data_writer.write_all(raw).map_err(|e| {
            CliError::ValidationFailed(format!("Failed to stream GGUF tensor {name}: {e}"))
        })?;
        self.write_padding(raw.len() as u64)
    }

    fn add_f32(&mut self, name: &str, shape: &[usize], data: &[f32]) -> Result<()> {
        use std::io::Write;
        let expected = shape.iter().try_fold(1usize, |a, &d| a.checked_mul(d));
        if expected != Some(data.len()) {
            return Err(CliError::ValidationFailed(format!(
                "GGUF F32 tensor {name}: {} elements != shape {shape:?}",
                data.len()
            )));
        }
        let byte_len = data
            .len()
            .checked_mul(4)
            .ok_or_else(|| CliError::ValidationFailed(format!("Byte overflow for {name}")))?;
        let gguf_name = hf_to_gguf_tensor_name(name)?;
        let dims = Self::gguf_dims(shape);
        self.tensor_infos.push(aprender::format::gguf::GgufTensorInfo {
            name: gguf_name,
            n_dims: dims.len() as u32,
            dims,
            dtype: aprender::format::gguf::GgmlType::F32,
            offset: self.data_offset,
        });
        for &v in data {
            self.data_writer.write_all(&v.to_le_bytes()).map_err(|e| {
                CliError::ValidationFailed(format!("Failed to stream GGUF F32 {name}: {e}"))
            })?;
        }
        self.write_padding(byte_len as u64)
    }

    fn finalize(mut self, out: &Path) -> Result<()> {
        use aprender::format::gguf::{write_metadata_kv, GgufHeader, GGUF_VERSION};
        use std::io::{Seek, SeekFrom, Write};

        self.data_writer.flush().map_err(|e| {
            CliError::ValidationFailed(format!("Failed to flush GGUF temp file: {e}"))
        })?;
        let mut data_file = self.data_writer.into_inner().map_err(|e| {
            CliError::ValidationFailed(format!("Failed to unwrap GGUF temp file: {e}"))
        })?;
        data_file.seek(SeekFrom::Start(0)).map_err(|e| {
            CliError::ValidationFailed(format!("Failed to rewind GGUF temp file: {e}"))
        })?;

        let mut header_buf = Vec::new();
        let header = GgufHeader {
            version: GGUF_VERSION,
            tensor_count: self.tensor_infos.len() as u64,
            metadata_kv_count: self.metadata.len() as u64,
        };
        header
            .write_to(&mut header_buf)
            .map_err(|e| CliError::ValidationFailed(format!("GGUF header write failed: {e}")))?;
        for (k, v) in &self.metadata {
            write_metadata_kv(&mut header_buf, k, v).map_err(|e| {
                CliError::ValidationFailed(format!("GGUF metadata '{k}' write failed: {e}"))
            })?;
        }
        for info in &self.tensor_infos {
            info.write_to(&mut header_buf).map_err(|e| {
                CliError::ValidationFailed(format!("GGUF tensor info '{}' failed: {e}", info.name))
            })?;
        }
        let header_pad = gguf_align_pad(header_buf.len() as u64);

        let out_file = std::fs::File::create(out).map_err(|e| {
            CliError::ValidationFailed(format!("Failed to create {}: {e}", out.display()))
        })?;
        let mut out_writer = std::io::BufWriter::with_capacity(4 * 1024 * 1024, out_file);
        out_writer.write_all(&header_buf).map_err(|e| {
            CliError::ValidationFailed(format!("Failed to write GGUF header: {e}"))
        })?;
        if header_pad > 0 {
            let zeros = [0u8; 32];
            out_writer.write_all(&zeros[..header_pad]).map_err(|e| {
                CliError::ValidationFailed(format!("Failed to write GGUF header padding: {e}"))
            })?;
        }
        std::io::copy(&mut data_file, &mut out_writer).map_err(|e| {
            CliError::ValidationFailed(format!("Failed to stream GGUF tensor data: {e}"))
        })?;
        out_writer.flush().map_err(|e| {
            CliError::ValidationFailed(format!("Failed to flush GGUF output: {e}"))
        })?;
        Ok(())
    }
}

enum MergeOutputWriter {
    Apr(aprender::format::v2::AprV2StreamingWriter),
    Gguf(GgufStreamingWriter),
}

impl MergeOutputWriter {
    fn add_q4k_raw_tensor(&mut self, name: &str, shape: Vec<usize>, raw: &[u8]) -> Result<()> {
        match self {
            Self::Apr(w) => w.add_q4k_raw_tensor(name, shape, raw).map_err(|e| {
                CliError::ValidationFailed(format!("Failed to write Q4K {name}: {e}"))
            }),
            Self::Gguf(w) => {
                w.add_raw(name, aprender::format::gguf::GgmlType::Q4K, &shape, raw)
            }
        }
    }

    fn add_q6k_raw_tensor(&mut self, name: &str, shape: Vec<usize>, raw: &[u8]) -> Result<()> {
        match self {
            Self::Apr(w) => w
                .add_tensor(name, aprender::format::v2::TensorDType::Q6K, shape, raw)
                .map_err(|e| {
                    CliError::ValidationFailed(format!("Failed to write Q6K {name}: {e}"))
                }),
            Self::Gguf(w) => {
                w.add_raw(name, aprender::format::gguf::GgmlType::Q6K, &shape, raw)
            }
        }
    }

    fn add_f32_tensor(&mut self, name: &str, shape: Vec<usize>, data: &[f32]) -> Result<()> {
        match self {
            Self::Apr(w) => w.add_f32_tensor(name, shape, data).map_err(|e| {
                CliError::ValidationFailed(format!("Failed to write F32 {name}: {e}"))
            }),
            Self::Gguf(w) => w.add_f32(name, &shape, data),
        }
    }

    fn add_f16_tensor(&mut self, name: &str, shape: Vec<usize>, data: &[f32]) -> Result<()> {
        match self {
            Self::Apr(w) => w.add_f16_tensor(name, shape, data).map_err(|e| {
                CliError::ValidationFailed(format!("Failed to write F16 {name}: {e}"))
            }),
            Self::Gguf(_) => Err(CliError::ValidationFailed(format!(
                "Unexpected F16 merged write in direct GGUF mode for {name}"
            ))),
        }
    }

    fn add_raw_f16_tensor(
        &mut self,
        name: &str,
        shape: Vec<usize>,
        raw: &[u8],
        is_bf16: bool,
    ) -> Result<()> {
        match self {
            Self::Apr(w) => w
                .add_raw_f16_tensor(name, shape, raw, is_bf16)
                .map_err(|e| {
                    CliError::ValidationFailed(format!("Failed to stream F16/BF16 {name}: {e}"))
                }),
            Self::Gguf(_) => Err(CliError::ValidationFailed(format!(
                "Unexpected raw F16/BF16 write in direct GGUF mode for {name}"
            ))),
        }
    }

    fn add_tensor(
        &mut self,
        name: &str,
        dtype: aprender::format::v2::TensorDType,
        shape: Vec<usize>,
        raw: &[u8],
    ) -> Result<()> {
        use aprender::format::gguf::GgmlType;
        use aprender::format::v2::TensorDType;
        match self {
            Self::Apr(w) => w.add_tensor(name, dtype, shape, raw).map_err(|e| {
                CliError::ValidationFailed(format!("Failed to stream {name}: {e}"))
            }),
            Self::Gguf(w) => {
                if raw.is_empty() {
                    return Ok(());
                }
                let ggml = match dtype {
                    TensorDType::F32 => GgmlType::F32,
                    TensorDType::F16 => GgmlType::F16,
                    TensorDType::Q4K => GgmlType::Q4K,
                    TensorDType::Q6K => GgmlType::Q6K,
                    other => {
                        return Err(CliError::ValidationFailed(format!(
                            "Unsupported dtype {other:?} for GGUF streaming on {name}"
                        )));
                    }
                };
                w.add_raw(name, ggml, &shape, raw)
            }
        }
    }

    fn finalize(self, out: &Path) -> Result<()> {
        match self {
            Self::Apr(w) => w.finalize(out).map_err(|e| {
                CliError::ValidationFailed(format!("Failed to finalize merged model: {e}"))
            }),
            Self::Gguf(w) => w.finalize(out),
        }
    }
}

fn verify_merged_gguf_runnable(out: &Path) -> Result<()> {
    #[cfg(feature = "inference")]
    {
        let mapped = realizar::gguf::MappedGGUFModel::from_path(out)
            .map_err(|e| CliError::ValidationFailed(format!("GGUF mmap gate failed: {e}")))?;
        let _cfg = realizar::gguf::ValidatedModelConfig::from_gguf(&mapped.model)
            .map_err(|e| CliError::ValidationFailed(format!("GGUF validated config gate failed: {e}")))?;
        let cv = mapped.model.constraint_vocab().ok_or_else(|| {
            CliError::ValidationFailed(
                "GGUF gate failed: missing tokenizer vocabulary or eos_token_id (required for response_format constraints)".to_string(),
            )
        })?;
        cv.validate().map_err(|e| {
            CliError::ValidationFailed(format!("GGUF constraint vocab gate failed: {e}"))
        })?;
        Ok(())
    }
    #[cfg(not(feature = "inference"))]
    {
        let mut f = std::fs::File::open(out)
            .map_err(|e| CliError::ValidationFailed(format!("GGUF open failed: {e}")))?;
        let mut magic = [0u8; 4];
        std::io::Read::read_exact(&mut f, &mut magic)
            .map_err(|e| CliError::ValidationFailed(format!("GGUF header read failed: {e}")))?;
        if &magic != b"GGUF" {
            return Err(CliError::ValidationFailed(
                "Output file missing GGUF magic".to_string(),
            ));
        }
        Ok(())
    }
}

#[allow(clippy::disallowed_methods)]
fn run_merge(
    model_path: Option<&Path>,
    adapter_path: Option<&Path>,
    output_path: Option<&Path>,
    json_output: bool,
) -> Result<()> {
    let profile_env = std::env::var("APR_MERGE_PROFILE").ok();
    let direct_q4k_env = std::env::var("APR_MERGE_Q4K").ok();
    let profile = MergeProfile::parse_env(profile_env.as_deref(), direct_q4k_env.as_deref())?;
    run_merge_with_profile(model_path, adapter_path, output_path, json_output, profile)
}

#[allow(clippy::disallowed_methods)]
fn run_merge_inner(
    model_path: Option<&Path>,
    adapter_path: Option<&Path>,
    output_path: Option<&Path>,
    json_output: bool,
    direct_q4k: bool,
) -> Result<()> {
    let profile = if direct_q4k {
        MergeProfile::Q4K
    } else {
        MergeProfile::Unquantized
    };
    run_merge_with_profile(model_path, adapter_path, output_path, json_output, profile)
}

#[allow(clippy::too_many_arguments)]
fn write_quantized_merge_tensor(
    writer: &mut MergeOutputWriter,
    name: &str,
    shape: &[usize],
    data: &[f32],
    target: MergeQuantTarget,
    q4k_count: &mut u64,
    q6k_count: &mut u64,
) -> Result<()> {
    match target {
        MergeQuantTarget::Q4K => {
            let q4k = quantize_q4k_streaming(name, data, shape)?;
            writer.add_q4k_raw_tensor(name, shape.to_vec(), &q4k)?;
            *q4k_count += 1;
        }
        MergeQuantTarget::Q6K => {
            let q6k = quantize_q6k_streaming(name, data, shape)?;
            writer.add_q6k_raw_tensor(name, shape.to_vec(), &q6k)?;
            *q6k_count += 1;
        }
        MergeQuantTarget::F32 => {
            writer.add_f32_tensor(name, shape.to_vec(), data)?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn decode_and_merge_f32_tensor(
    base_v2: &aprender::format::v2::AprV2ReaderRef<'_>,
    rosetta: &aprender::format::rosetta::RosettaStone,
    adapter: &Path,
    adapter_report: &aprender::format::rosetta::InspectionReport,
    adapter_names: &std::collections::HashSet<String>,
    engine: &MergeEngine,
    lora_alpha: f32,
    ti: &aprender::format::rosetta::TensorInfo,
    merged_count: &mut u64,
    matched_a: &mut std::collections::HashSet<String>,
) -> Result<Vec<f32>> {
    let pair = adapter_pair_names(&ti.name)
        .into_iter()
        .find(|(a, b)| adapter_names.contains(a) && adapter_names.contains(b));
    let base_data = decode_base_tensor_f32(base_v2, &ti.name, &ti.shape)?;
    if let Some((a_name, b_name)) = pair {
        let lora_a = rosetta
            .load_tensor_f32(adapter, &a_name)
            .map_err(|e| CliError::ValidationFailed(format!("Failed to load {a_name}: {e}")))?;
        let lora_b = rosetta
            .load_tensor_f32(adapter, &b_name)
            .map_err(|e| CliError::ValidationFailed(format!("Failed to load {b_name}: {e}")))?;
        let dims = |n: &str| {
            adapter_report
                .tensors
                .iter()
                .find(|t| t.name == n)
                .map(|t| t.shape.clone())
        };
        let rank = check_pair_dims(
            &ti.name,
            &ti.shape,
            &a_name,
            dims(&a_name),
            &b_name,
            dims(&b_name),
        )?;
        *merged_count += 1;
        let merged = engine.merge(&base_data, &lora_a, &lora_b, lora_alpha, rank);
        if merged
            .iter()
            .zip(&base_data)
            .all(|(o, b)| o.to_bits() == b.to_bits())
        {
            return Err(CliError::ValidationFailed(format!(
                "merge changed no weight for adapter pair {a_name}/{b_name} on {}; \
                 refusing to write",
                ti.name
            )));
        }
        matched_a.insert(a_name);
        matched_a.insert(b_name);
        Ok(merged)
    } else {
        Ok(base_data)
    }
}

#[allow(clippy::disallowed_methods)]
fn run_merge_with_profile(
    model_path: Option<&Path>,
    adapter_path: Option<&Path>,
    output_path: Option<&Path>,
    json_output: bool,
    profile: MergeProfile,
) -> Result<()> {
    let direct_q4k = profile.is_quantized();
    let (model, adapter) = validate_merge_paths(model_path, adapter_path)?;
    let out = output_path.unwrap_or(Path::new("merged.apr"));
    validate_merge_output_extension(out, direct_q4k)?;
    let direct_gguf = direct_q4k && out.extension().and_then(|e| e.to_str()) == Some("gguf");

    // Refuse in-place overwrite so a mid-write or post-gate failure cannot
    // delete the caller's base model or adapter.
    let same_path = |a: &Path, b: &Path| {
        a == b
            || std::fs::canonicalize(a)
                .ok()
                .zip(std::fs::canonicalize(b).ok())
                .is_some_and(|(ca, cb)| ca == cb)
    };
    if same_path(out, model) || same_path(out, &adapter) {
        return Err(CliError::ValidationFailed(
            "Output path must differ from base model and adapter paths".to_string(),
        ));
    }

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

    // Stream base model via mmap + AprV2ReaderRef (zero full-file heap copies;
    // avoids rosetta.inspect(model) which allocates 2x base file size in RAM).
    let mapped_base = aprender::bundle::MappedFile::open(model)
        .map_err(|e| CliError::ValidationFailed(format!("Failed to mmap base model: {e}")))?;
    #[cfg(unix)]
    {
        let _ = mapped_base.advise_sequential();
    }
    let base_v2 = aprender::format::v2::AprV2ReaderRef::from_bytes(mapped_base.as_slice())
        .map_err(|e| CliError::ValidationFailed(format!("Failed to parse base model as V2: {e}")))?;

    let base_tensors: Vec<aprender::format::rosetta::TensorInfo> = base_v2
        .tensor_names()
        .into_iter()
        .filter_map(|name| {
            let e = base_v2.get_tensor(name)?;
            Some(aprender::format::rosetta::TensorInfo {
                name: e.name.clone(),
                dtype: format!("{:?}", e.dtype),
                shape: e.shape.clone(),
                size_bytes: usize::try_from(e.size).unwrap_or(0),
                stats: None,
            })
        })
        .collect();

    let rosetta = aprender::format::rosetta::RosettaStone::new();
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
    backfill_arch_dims(&mut metadata, &base_tensors);
    if direct_q4k {
        metadata.quantization = Some(aprender::format::v2::QuantizationMetadata {
            quant_type: "q4_k".to_string(),
            bits: 4,
            block_size: Some(256),
            symmetric: false,
        });
        metadata.param_count = base_tensors
            .iter()
            .map(|t| t.shape.iter().try_fold(1u64, |acc, &d| acc.checked_mul(d as u64)).unwrap_or(0))
            .fold(0u64, u64::saturating_add);
        metadata.total_size = 0;
        if metadata.original_format.is_none() {
            metadata.original_format = Some("apr".to_string());
        }
    } else {
        // Merged tensors are written unquantized (preserving F16/BF16 or F32) —
        // drop stale quantization markers cloned from a quantized base.
        metadata.quantization = None;
    }
    if metadata.model_type.starts_with("transformer_lm") {
        metadata.model_type = "transformer_lm".to_string();
    }

    metadata.custom.insert(
        "merge_profile".to_string(),
        serde_json::json!(profile.as_str()),
    );
    let num_layers = metadata.num_layers.unwrap_or(0);

    let mut writer = if direct_gguf {
        MergeOutputWriter::Gguf(GgufStreamingWriter::new(&metadata)?)
    } else {
        MergeOutputWriter::Apr(
            aprender::format::v2::AprV2StreamingWriter::new(metadata).map_err(|e| {
                CliError::ValidationFailed(format!("Failed to initialize streaming writer: {e}"))
            })?,
        )
    };

    let mut handled_tensors: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut q4k_written = 0u64;
    let mut q6k_written = 0u64;
    let mut layers_gauged = 0u64;
    let mut gauge_min_d = f32::INFINITY;
    let mut gauge_max_d = 0.0f32;
    let mut gauge_max_err = 0.0f32;

    for ti in &base_tensors {
        if handled_tensors.contains(&ti.name) {
            continue;
        }

        // Phase 2b (Nagi-v3-CU): pair (down_proj, up_proj) and apply exact SwiGLU diagonal gauge.
        if profile.uses_swiglu_gauge() {
            if let Some(up_name) = swiglu_up_sibling_name(&ti.name) {
                if let Some(up_ti) = base_tensors.iter().find(|t| t.name == up_name) {
                    let mut down_f32 = decode_and_merge_f32_tensor(
                        &base_v2,
                        &rosetta,
                        &adapter,
                        &adapter_report,
                        &adapter_names,
                        &engine,
                        lora_alpha,
                        ti,
                        &mut merged_count,
                        &mut matched_a,
                    )?;
                    let mut up_f32 = decode_and_merge_f32_tensor(
                        &base_v2,
                        &rosetta,
                        &adapter,
                        &adapter_report,
                        &adapter_names,
                        &engine,
                        lora_alpha,
                        up_ti,
                        &mut merged_count,
                        &mut matched_a,
                    )?;
                    let stats = apply_swiglu_diagonal_gauge(
                        &mut up_f32,
                        &up_ti.shape,
                        &mut down_f32,
                        &ti.shape,
                        8.0,
                    )?;
                    layers_gauged += 1;
                    gauge_min_d = gauge_min_d.min(stats.min_d);
                    gauge_max_d = gauge_max_d.max(stats.max_d);
                    gauge_max_err = gauge_max_err.max(stats.probe_rel_err);

                    let down_target = select_merge_quant_target(
                        &ti.name,
                        &ti.shape,
                        down_f32.len(),
                        num_layers,
                        profile,
                    );
                    write_quantized_merge_tensor(
                        &mut writer,
                        &ti.name,
                        &ti.shape,
                        &down_f32,
                        down_target,
                        &mut q4k_written,
                        &mut q6k_written,
                    )?;
                    drop(down_f32);

                    let up_target = select_merge_quant_target(
                        &up_ti.name,
                        &up_ti.shape,
                        up_f32.len(),
                        num_layers,
                        profile,
                    );
                    write_quantized_merge_tensor(
                        &mut writer,
                        &up_ti.name,
                        &up_ti.shape,
                        &up_f32,
                        up_target,
                        &mut q4k_written,
                        &mut q6k_written,
                    )?;
                    drop(up_f32);

                    handled_tensors.insert(up_ti.name.clone());
                    continue;
                }
            }
        }

        let base_dtype = base_v2.get_tensor(&ti.name).map(|e| e.dtype);

        let pair = adapter_pair_names(&ti.name)
            .into_iter()
            .find(|(a, b)| adapter_names.contains(a) && adapter_names.contains(b));

        if let Some((a_name, b_name)) = pair {
            let base_data = decode_base_tensor_f32(&base_v2, &ti.name, &ti.shape)?;
            let lora_a = rosetta
                .load_tensor_f32(&adapter, &a_name)
                .map_err(|e| CliError::ValidationFailed(format!("Failed to load {a_name}: {e}")))?;
            let lora_b = rosetta
                .load_tensor_f32(&adapter, &b_name)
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
            let merged = engine.merge(&base_data, &lora_a, &lora_b, lora_alpha, rank);
            if merged.iter().zip(&base_data).all(|(o, b)| o.to_bits() == b.to_bits()) {
                return Err(CliError::ValidationFailed(format!(
                    "merge changed no weight for adapter pair {a_name}/{b_name} on {}; \
                     refusing to write",
                    ti.name
                )));
            }
            drop(base_data);
            matched_a.insert(a_name);
            matched_a.insert(b_name);

            if direct_q4k {
                let target = select_merge_quant_target(
                    &ti.name,
                    &ti.shape,
                    merged.len(),
                    num_layers,
                    profile,
                );
                write_quantized_merge_tensor(
                    &mut writer,
                    &ti.name,
                    &ti.shape,
                    &merged,
                    target,
                    &mut q4k_written,
                    &mut q6k_written,
                )?;
                drop(merged);
            } else if base_dtype == Some(aprender::format::v2::TensorDType::F16) {
                writer
                    .add_f16_tensor(&ti.name, ti.shape.clone(), &merged)
                    .map_err(|e| {
                        CliError::ValidationFailed(format!("Failed to write F16 {}: {e}", ti.name))
                    })?;
            } else {
                writer
                    .add_f32_tensor(&ti.name, ti.shape.clone(), &merged)
                    .map_err(|e| {
                        CliError::ValidationFailed(format!("Failed to write F32 {}: {e}", ti.name))
                    })?;
            }
        } else if let (Some(dtype), Some(raw)) = (base_dtype, base_v2.get_tensor_data(&ti.name)) {
            if raw.is_empty() {
                // Preserve 0-byte tied-embedding placeholders without tripping shape checks.
                writer
                    .add_tensor(&ti.name, dtype, ti.shape.clone(), &[])
                    .map_err(|e| {
                        CliError::ValidationFailed(format!("Failed to stream empty {}: {e}", ti.name))
                    })?;
            } else if direct_q4k {
                let elems = ti
                    .shape
                    .iter()
                    .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                    .ok_or_else(|| {
                        CliError::ValidationFailed(format!("Shape overflow for {}", ti.name))
                    })?;
                let target =
                    select_merge_quant_target(&ti.name, &ti.shape, elems, num_layers, profile);
                match target {
                    MergeQuantTarget::Q4K => {
                        if dtype == aprender::format::v2::TensorDType::Q4K
                            && expected_q4k_bytes(&ti.shape) == Some(raw.len())
                        {
                            writer.add_q4k_raw_tensor(&ti.name, ti.shape.clone(), raw)?;
                            q4k_written += 1;
                        } else {
                            let base_data = decode_base_tensor_f32(&base_v2, &ti.name, &ti.shape)?;
                            write_quantized_merge_tensor(
                                &mut writer,
                                &ti.name,
                                &ti.shape,
                                &base_data,
                                MergeQuantTarget::Q4K,
                                &mut q4k_written,
                                &mut q6k_written,
                            )?;
                        }
                    }
                    MergeQuantTarget::Q6K => {
                        if dtype == aprender::format::v2::TensorDType::Q6K
                            && expected_q6k_bytes(&ti.shape) == Some(raw.len())
                        {
                            writer.add_q6k_raw_tensor(&ti.name, ti.shape.clone(), raw)?;
                            q6k_written += 1;
                        } else {
                            let base_data = decode_base_tensor_f32(&base_v2, &ti.name, &ti.shape)?;
                            write_quantized_merge_tensor(
                                &mut writer,
                                &ti.name,
                                &ti.shape,
                                &base_data,
                                MergeQuantTarget::Q6K,
                                &mut q4k_written,
                                &mut q6k_written,
                            )?;
                        }
                    }
                    MergeQuantTarget::F32 => {
                        if dtype == aprender::format::v2::TensorDType::F32
                            && elems.checked_mul(4) == Some(raw.len())
                        {
                            writer
                                .add_tensor(&ti.name, dtype, ti.shape.clone(), raw)
                                .map_err(|e| {
                                    CliError::ValidationFailed(format!(
                                        "Failed to stream F32 {}: {e}",
                                        ti.name
                                    ))
                                })?;
                        } else {
                            let base_data = decode_base_tensor_f32(&base_v2, &ti.name, &ti.shape)?;
                            writer
                                .add_f32_tensor(&ti.name, ti.shape.clone(), &base_data)
                                .map_err(|e| {
                                    CliError::ValidationFailed(format!(
                                        "Failed to write F32 {}: {e}",
                                        ti.name
                                    ))
                                })?;
                        }
                    }
                }
            } else if dtype == aprender::format::v2::TensorDType::F16 {
                writer
                    .add_raw_f16_tensor(&ti.name, ti.shape.clone(), raw, false)
                    .map_err(|e| {
                        CliError::ValidationFailed(format!("Failed to stream F16 {}: {e}", ti.name))
                    })?;
            } else if dtype == aprender::format::v2::TensorDType::BF16 {
                writer
                    .add_raw_f16_tensor(&ti.name, ti.shape.clone(), raw, true)
                    .map_err(|e| {
                        CliError::ValidationFailed(format!("Failed to stream BF16 {}: {e}", ti.name))
                    })?;
            } else if dtype == aprender::format::v2::TensorDType::F32
                && ti
                    .shape
                    .iter()
                    .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                    .and_then(|elems| elems.checked_mul(4))
                    == Some(raw.len())
            {
                writer
                    .add_tensor(&ti.name, dtype, ti.shape.clone(), raw)
                    .map_err(|e| {
                        CliError::ValidationFailed(format!("Failed to stream F32 {}: {e}", ti.name))
                    })?;
            } else {
                let base_data = decode_base_tensor_f32(&base_v2, &ti.name, &ti.shape)?;
                writer
                    .add_f32_tensor(&ti.name, ti.shape.clone(), &base_data)
                    .map_err(|e| {
                        CliError::ValidationFailed(format!("Failed to write F32 {}: {e}", ti.name))
                    })?;
            }
        } else {
            let base_data = decode_base_tensor_f32(&base_v2, &ti.name, &ti.shape)?;
            writer
                .add_f32_tensor(&ti.name, ti.shape.clone(), &base_data)
                .map_err(|e| {
                    CliError::ValidationFailed(format!("Failed to write F32 {}: {e}", ti.name))
                })?;
        }
    }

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

    drop(base_v2);
    drop(mapped_base);

    if let Err(e) = writer.finalize(out) {
        let _ = std::fs::remove_file(out);
        return Err(e);
    }
    let out_len = std::fs::metadata(out).map_or(0, |m| m.len());

    // FALSIFY-APR-MERGE-RUNNABLE-001: fail-closed post-write gate. The merged
    // file must be directly runnable by `apr run` / `apr serve`. On failure:
    // delete the output, error loud.
    let gate_res = if direct_gguf {
        verify_merged_gguf_runnable(out)
    } else {
        verify_merged_runnable(out)
    };
    if let Err(e) = gate_res {
        let _ = std::fs::remove_file(out);
        return Err(CliError::ValidationFailed(format!(
            "Post-merge runnability gate FAILED — output deleted ({}): {e}",
            out.display()
        )));
    }

    if !json_output && direct_q4k {
        eprintln!(
            "[merge] profile={} q4k_tensors={} q6k_tensors={} layers_gauged={} gauge_d=[{:.3},{:.3}] max_probe_rel_err={:.2e}",
            profile.as_str(),
            q4k_written,
            q6k_written,
            layers_gauged,
            if layers_gauged > 0 { gauge_min_d } else { 1.0 },
            if layers_gauged > 0 { gauge_max_d } else { 1.0 },
            gauge_max_err,
        );
    }

    display_merge_result(
        model,
        &adapter,
        out,
        out_len,
        merged_count,
        adapter_lora_count,
        base_tensors.len(),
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

    #[test]
    fn falsify_streaming_merge_preserves_f16_and_passes_runnable_gate() {
        use super::{run_merge_inner, verify_merged_runnable};
        use aprender::format::v2::{AprV2ReaderRef, TensorDType};
        use aprender::format::AprV2DequantExt;
        use std::collections::HashMap;

        let dir = tempfile::tempdir().expect("tempdir");
        let base_path = dir.path().join("base.apr");
        let adapter_path = dir.path().join("adapter.safetensors");
        let out_path = dir.path().join("merged.apr");

        let mut m = AprV2Metadata {
            architecture: Some("qwen2".into()),
            hidden_size: Some(4),
            num_layers: Some(1),
            num_heads: Some(1),
            num_kv_heads: Some(1),
            intermediate_size: Some(4),
            vocab_size: Some(6),
            ..AprV2Metadata::new("qwen2")
        };
        let vocab: Vec<String> = (0..6).map(|i| format!("t{i}")).collect();
        m.custom.insert("tokenizer.vocabulary".into(), serde_json::json!(vocab));
        m.custom.insert("tokenizer.merges".into(), serde_json::json!(["t0 t1"]));

        let q_base = vec![1.0f32; 16];
        let emb_base: Vec<f32> = (0..24).map(|i| 0.125 * (i as f32 + 1.0)).collect();
        let norm_base = vec![1.0f32, 0.5, 0.25, 2.0];

        let mut bw = AprV2Writer::new(m);
        bw.add_f16_tensor("model.layers.0.self_attn.q_proj.weight", vec![4, 4], &q_base);
        bw.add_f16_tensor("model.embed_tokens.weight", vec![6, 4], &emb_base);
        bw.add_f32_tensor("model.norm.weight", vec![4], &norm_base);
        let base_bytes = bw.write().expect("write base");
        std::fs::write(&base_path, &base_bytes).expect("save base");

        let base_reader = AprV2ReaderRef::from_bytes(&base_bytes).expect("read base");
        let emb_raw_before = base_reader
            .get_tensor_data("model.embed_tokens.weight")
            .expect("base embed raw")
            .to_vec();

        // Rank-2 LoRA adapter (alpha=4.0, rank=2 => scale=2.0).
        // A [2, 4] = all 0.5, B [4, 2] = all 0.25 => (B @ A)[i,j] = 0.25 => delta = 0.5 => merged = 1.5.
        let lora_a = vec![0.5f32; 8];
        let lora_b = vec![0.25f32; 8];
        let a_bytes: Vec<u8> = lora_a.iter().flat_map(|f| f.to_le_bytes()).collect();
        let b_bytes: Vec<u8> = lora_b.iter().flat_map(|f| f.to_le_bytes()).collect();
        let tensors = vec![
            (
                "lora.0.q_proj.lora_a".to_string(),
                safetensors::tensor::TensorView::new(safetensors::Dtype::F32, vec![2, 4], &a_bytes)
                    .expect("view a"),
            ),
            (
                "lora.0.q_proj.lora_b".to_string(),
                safetensors::tensor::TensorView::new(safetensors::Dtype::F32, vec![4, 2], &b_bytes)
                    .expect("view b"),
            ),
        ];
        let mut st_meta = HashMap::new();
        st_meta.insert("lora_rank".to_string(), "2".to_string());
        st_meta.insert("lora_alpha".to_string(), "4.0".to_string());
        let st_bytes = safetensors::serialize(tensors, &Some(st_meta)).expect("serialize st");
        std::fs::write(&adapter_path, &st_bytes).expect("save adapter");

        run_merge_inner(Some(&base_path), Some(&adapter_path), Some(&out_path), true, false)
            .expect("streaming merge succeeds");
        verify_merged_runnable(&out_path).expect("merged output passes runnable gate");

        let out_bytes = std::fs::read(&out_path).expect("read merged");
        let out_reader = AprV2ReaderRef::from_bytes(&out_bytes).expect("parse merged");

        // 1. Merged q_proj preserves F16 dtype and applies exact LoRA delta (+0.5 -> 1.5)
        let q_entry = out_reader
            .get_tensor("model.layers.0.self_attn.q_proj.weight")
            .expect("q_proj");
        assert_eq!(q_entry.dtype, TensorDType::F16, "merged q_proj must stay F16");
        let q_got = out_reader
            .get_tensor_as_f32("model.layers.0.self_attn.q_proj.weight")
            .expect("q_proj f32");
        for (i, &v) in q_got.iter().enumerate() {
            assert!(
                (v - 1.5).abs() < 1e-2,
                "q_proj[{i}]={v}, expected 1.5"
            );
        }

        // 2. Untouched embed_tokens stays F16 and is byte-identical (no F32 bloat)
        let emb_entry = out_reader
            .get_tensor("model.embed_tokens.weight")
            .expect("embed_tokens");
        assert_eq!(
            emb_entry.dtype,
            TensorDType::F16,
            "untouched F16 tensor must not be expanded to F32"
        );
        let emb_raw_after = out_reader
            .get_tensor_data("model.embed_tokens.weight")
            .expect("merged embed raw");
        assert_eq!(emb_raw_after, emb_raw_before.as_slice(), "untouched F16 must be bit-exact");

        // 3. F32 norm stays F32
        let norm_entry = out_reader.get_tensor("model.norm.weight").expect("norm");
        assert_eq!(norm_entry.dtype, TensorDType::F32, "F32 tensor must stay F32");
    }

    #[test]
    fn falsify_streaming_merge_direct_q4k_passes_runnable_gate() {
        use super::{run_merge_inner, verify_merged_runnable};
        use aprender::format::v2::{AprV2ReaderRef, TensorDType};
        use aprender::format::AprV2DequantExt;
        use std::collections::HashMap;

        let dir = tempfile::tempdir().expect("tempdir");
        let base_path = dir.path().join("base.apr");
        let adapter_path = dir.path().join("adapter.safetensors");
        let out_path = dir.path().join("merged-q4k.apr");

        // 256-aligned hidden_size exercises Rayon par_chunks_exact (>=65_536) and
        // matches flat Q4_K super-block layout without row padding.
        let mut m = AprV2Metadata {
            architecture: Some("qwen2".into()),
            hidden_size: Some(256),
            num_layers: Some(1),
            num_heads: Some(4),
            num_kv_heads: Some(2),
            intermediate_size: Some(256),
            vocab_size: Some(6),
            ..AprV2Metadata::new("qwen2")
        };
        let mut vocab: Vec<String> = (0..5).map(|i| format!("t{i}")).collect();
        vocab.push("<|im_end|>".to_string());
        m.custom
            .insert("tokenizer.vocabulary".into(), serde_json::json!(vocab));
        m.custom
            .insert("tokenizer.merges".into(), serde_json::json!(["t0 t1"]));

        // Zero-straddling per 32-element sub-block so Q4_K sub-block ranges are non-zero
        // both before and after the +0.5 LoRA delta (constant positive blocks collapse in Q4_K).
        let q_base: Vec<f32> = (0..256 * 256)
            .map(|i| ((i % 32) as f32 - 16.0) * 0.05)
            .collect();
        let k_base: Vec<f32> = (0..256 * 256)
            .map(|i| ((i % 32) as f32 - 16.0) * 0.04)
            .collect();
        let emb_base: Vec<f32> = (0..6 * 256).map(|i| 0.01 * ((i % 32) as f32 + 1.0)).collect();
        let lm_head_base: Vec<f32> = (0..6 * 256)
            .map(|i| ((i % 32) as f32 - 16.0) * 0.03)
            .collect();
        let norm_base = vec![1.0f32; 256];

        let mut bw = AprV2Writer::new(m);
        bw.add_f16_tensor("model.layers.0.self_attn.q_proj.weight", vec![256, 256], &q_base);
        bw.add_f16_tensor("model.layers.0.self_attn.k_proj.weight", vec![256, 256], &k_base);
        bw.add_f16_tensor("model.embed_tokens.weight", vec![6, 256], &emb_base);
        bw.add_f16_tensor("lm_head.weight", vec![6, 256], &lm_head_base);
        bw.add_f32_tensor("model.norm.weight", vec![256], &norm_base);
        std::fs::write(&base_path, bw.write().expect("write base")).expect("save base");

        // Rank-2 LoRA (alpha=4.0, rank=2 => scale=2.0).
        // A [2, 256] = 0.5, B [256, 2] = 0.25 => (B @ A)[i,j] = 0.25 => delta = 0.5 => merged = q_base + 0.5.
        let lora_a = vec![0.5f32; 2 * 256];
        let lora_b = vec![0.25f32; 256 * 2];
        let a_bytes: Vec<u8> = lora_a.iter().flat_map(|f| f.to_le_bytes()).collect();
        let b_bytes: Vec<u8> = lora_b.iter().flat_map(|f| f.to_le_bytes()).collect();
        let tensors = vec![
            (
                "lora.0.q_proj.lora_a".to_string(),
                safetensors::tensor::TensorView::new(safetensors::Dtype::F32, vec![2, 256], &a_bytes)
                    .expect("view a"),
            ),
            (
                "lora.0.q_proj.lora_b".to_string(),
                safetensors::tensor::TensorView::new(safetensors::Dtype::F32, vec![256, 2], &b_bytes)
                    .expect("view b"),
            ),
        ];
        let mut st_meta = HashMap::new();
        st_meta.insert("lora_rank".to_string(), "2".to_string());
        st_meta.insert("lora_alpha".to_string(), "4.0".to_string());
        let st_bytes = safetensors::serialize(tensors, &Some(st_meta)).expect("serialize st");
        std::fs::write(&adapter_path, &st_bytes).expect("save adapter");

        run_merge_inner(Some(&base_path), Some(&adapter_path), Some(&out_path), true, true)
            .expect("direct Q4K streaming merge succeeds");
        verify_merged_runnable(&out_path).expect("direct Q4K merged output passes runnable gate");

        let out_bytes = std::fs::read(&out_path).expect("read merged q4k");
        let out_reader = AprV2ReaderRef::from_bytes(&out_bytes).expect("parse merged q4k");

        assert_eq!(
            out_reader
                .metadata()
                .quantization
                .as_ref()
                .map(|q| q.quant_type.as_str()),
            Some("q4_k")
        );

        let q_entry = out_reader
            .get_tensor("model.layers.0.self_attn.q_proj.weight")
            .expect("q_proj");
        assert_eq!(q_entry.dtype, TensorDType::Q4K, "merged q_proj must be Q4K");
        let q_got = out_reader
            .get_tensor_as_f32("model.layers.0.self_attn.q_proj.weight")
            .expect("q_proj dequant");
        assert_eq!(q_got.len(), 256 * 256);
        for (i, &v) in q_got.iter().enumerate() {
            let expected = q_base[i] + 0.5;
            assert!(
                (v - expected).abs() < 0.1,
                "q_proj[{i}]={v}, expected ~{expected}"
            );
        }

        let k_entry = out_reader
            .get_tensor("model.layers.0.self_attn.k_proj.weight")
            .expect("k_proj");
        assert_eq!(k_entry.dtype, TensorDType::Q4K, "unmerged k_proj must be Q4K");
        let k_got = out_reader
            .get_tensor_as_f32("model.layers.0.self_attn.k_proj.weight")
            .expect("k_proj dequant");
        assert_eq!(k_got.len(), 256 * 256);
        for (i, &v) in k_got.iter().enumerate() {
            let expected = k_base[i];
            assert!(
                (v - expected).abs() < 0.1,
                "k_proj[{i}]={v}, expected ~{expected}"
            );
        }

        let emb_entry = out_reader
            .get_tensor("model.embed_tokens.weight")
            .expect("embed_tokens");
        assert_eq!(emb_entry.dtype, TensorDType::F32, "embeddings stay F32 in Q4K");
        let lm_head_entry = out_reader.get_tensor("lm_head.weight").expect("lm_head");
        assert_eq!(
            lm_head_entry.dtype,
            TensorDType::Q4K,
            "untied lm_head must be Q4K for ALB-095 GPU dispatch"
        );
        let lm_head_got = out_reader
            .get_tensor_as_f32("lm_head.weight")
            .expect("lm_head dequant");
        assert_eq!(lm_head_got.len(), 6 * 256);
        for (i, &v) in lm_head_got.iter().enumerate() {
            let expected = lm_head_base[i];
            assert!(
                (v - expected).abs() < 0.1,
                "lm_head[{i}]={v}, expected ~{expected}"
            );
        }
        let norm_entry = out_reader.get_tensor("model.norm.weight").expect("norm");
        assert_eq!(norm_entry.dtype, TensorDType::F32, "norm stays F32 in Q4K");
    }

    #[test]
    fn falsify_streaming_merge_direct_gguf_q4k_valid_and_exact() {
        use super::{run_merge_inner, verify_merged_gguf_runnable};
        use std::collections::HashMap;

        let dir = tempfile::tempdir().expect("tempdir");
        let base_path = dir.path().join("base.apr");
        let adapter_path = dir.path().join("adapter.safetensors");
        let out_path = dir.path().join("merged.gguf");

        let mut m = AprV2Metadata {
            architecture: Some("qwen2".into()),
            hidden_size: Some(256),
            num_layers: Some(1),
            num_heads: Some(4),
            num_kv_heads: Some(2),
            intermediate_size: Some(256),
            vocab_size: Some(6),
            ..AprV2Metadata::new("qwen2")
        };
        let mut vocab: Vec<String> = (0..5).map(|i| format!("t{i}")).collect();
        vocab.push("<|im_end|>".to_string());
        m.custom
            .insert("tokenizer.vocabulary".into(), serde_json::json!(vocab));
        m.custom
            .insert("tokenizer.merges".into(), serde_json::json!(["t0 t1"]));

        let q_base: Vec<f32> = (0..256 * 256)
            .map(|i| ((i % 32) as f32 - 16.0) * 0.05)
            .collect();
        let k_base: Vec<f32> = (0..128 * 256)
            .map(|i| ((i % 32) as f32 - 16.0) * 0.04)
            .collect();
        let v_base: Vec<f32> = (0..128 * 256)
            .map(|i| ((i % 32) as f32 - 16.0) * 0.03)
            .collect();
        let proj_base: Vec<f32> = (0..256 * 256)
            .map(|i| ((i % 32) as f32 - 16.0) * 0.02)
            .collect();
        let emb_base: Vec<f32> = (0..6 * 256).map(|i| 0.01 * ((i % 32) as f32 + 1.0)).collect();
        let lm_head_base: Vec<f32> = (0..6 * 256)
            .map(|i| ((i % 32) as f32 - 16.0) * 0.03)
            .collect();
        let norm_base = vec![1.0f32; 256];

        let mut bw = AprV2Writer::new(m);
        bw.add_f16_tensor("model.embed_tokens.weight", vec![6, 256], &emb_base);
        bw.add_f16_tensor("lm_head.weight", vec![6, 256], &lm_head_base);
        bw.add_f32_tensor("model.norm.weight", vec![256], &norm_base);
        bw.add_f32_tensor("model.layers.0.input_layernorm.weight", vec![256], &norm_base);
        bw.add_f32_tensor(
            "model.layers.0.post_attention_layernorm.weight",
            vec![256],
            &norm_base,
        );
        bw.add_f16_tensor("model.layers.0.self_attn.q_proj.weight", vec![256, 256], &q_base);
        bw.add_f16_tensor("model.layers.0.self_attn.k_proj.weight", vec![128, 256], &k_base);
        bw.add_f16_tensor("model.layers.0.self_attn.v_proj.weight", vec![128, 256], &v_base);
        bw.add_f16_tensor("model.layers.0.self_attn.o_proj.weight", vec![256, 256], &proj_base);
        bw.add_f16_tensor("model.layers.0.mlp.gate_proj.weight", vec![256, 256], &proj_base);
        bw.add_f16_tensor("model.layers.0.mlp.up_proj.weight", vec![256, 256], &proj_base);
        bw.add_f16_tensor("model.layers.0.mlp.down_proj.weight", vec![256, 256], &proj_base);
        std::fs::write(&base_path, bw.write().expect("write base")).expect("save base");

        let lora_a = vec![0.5f32; 2 * 256];
        let lora_b = vec![0.25f32; 256 * 2];
        let a_bytes: Vec<u8> = lora_a.iter().flat_map(|f| f.to_le_bytes()).collect();
        let b_bytes: Vec<u8> = lora_b.iter().flat_map(|f| f.to_le_bytes()).collect();
        let tensors = vec![
            (
                "lora.0.q_proj.lora_a".to_string(),
                safetensors::tensor::TensorView::new(safetensors::Dtype::F32, vec![2, 256], &a_bytes)
                    .expect("view a"),
            ),
            (
                "lora.0.q_proj.lora_b".to_string(),
                safetensors::tensor::TensorView::new(safetensors::Dtype::F32, vec![256, 2], &b_bytes)
                    .expect("view b"),
            ),
        ];
        let mut st_meta = HashMap::new();
        st_meta.insert("lora_rank".to_string(), "2".to_string());
        st_meta.insert("lora_alpha".to_string(), "4.0".to_string());
        let st_bytes = safetensors::serialize(tensors, &Some(st_meta)).expect("serialize st");
        std::fs::write(&adapter_path, &st_bytes).expect("save adapter");

        run_merge_inner(Some(&base_path), Some(&adapter_path), Some(&out_path), true, true)
            .expect("direct GGUF Q4K streaming merge succeeds");
        verify_merged_gguf_runnable(&out_path).expect("direct GGUF output passes runnable gate");

        #[cfg(feature = "inference")]
        {
            let mapped = realizar::gguf::MappedGGUFModel::from_path(&out_path)
                .expect("MappedGGUFModel loads merged.gguf");
            assert_eq!(mapped.model.eos_token_id(), Some(5), "EOS resolved from <|im_end|>");
            let owned = realizar::gguf::OwnedQuantizedModel::from_mapped(&mapped)
                .expect("OwnedQuantizedModel loads merged.gguf");
            assert_eq!(owned.layers().len(), 1);
            assert_eq!(owned.lm_head_weight().qtype, 12, "output.weight must be Q4K");

            let data = mapped.data();
            let data_start = mapped.model.tensor_data_start;
            let check_q4k = |tname: &str, expected: &[f32]| {
                let t = mapped
                    .model
                    .tensors
                    .iter()
                    .find(|t| t.name == tname)
                    .unwrap_or_else(|| panic!("missing GGUF tensor {tname}"));
                assert_eq!(t.qtype, 12, "{tname} must be Q4K");
                let start = data_start + t.offset as usize;
                let nbytes = (expected.len() / 256) * 144;
                let got = trueno_quant::dequantize_q4_k_to_f32(
                    &data[start..start + nbytes],
                    expected.len(),
                );
                for (i, (&g, &e)) in got.iter().zip(expected.iter()).enumerate() {
                    assert!(
                        (g - e).abs() < 0.1,
                        "{tname}[{i}]={g}, expected ~{e}"
                    );
                }
            };
            let q_expected: Vec<f32> = q_base.iter().map(|&v| v + 0.5).collect();
            check_q4k("blk.0.attn_q.weight", &q_expected);
            check_q4k("blk.0.attn_k.weight", &k_base);
            check_q4k("output.weight", &lm_head_base);
        }
    }

    #[test]
    fn falsify_unknown_merge_profile_fails_closed() {
        use super::MergeProfile;
        assert_eq!(MergeProfile::parse_env(None, None).unwrap(), MergeProfile::Unquantized);
        assert_eq!(MergeProfile::parse_env(None, Some("1")).unwrap(), MergeProfile::Q4K);
        assert_eq!(MergeProfile::parse_env(Some("q4k"), None).unwrap(), MergeProfile::Q4K);
        assert_eq!(
            MergeProfile::parse_env(Some("nagi-v3-cu-mp"), None).unwrap(),
            MergeProfile::NagiV3CuMp
        );
        assert_eq!(
            MergeProfile::parse_env(Some("nagi-v3-cu"), None).unwrap(),
            MergeProfile::NagiV3Cu
        );
        assert!(MergeProfile::parse_env(Some("bogus"), None).is_err());
    }

    #[test]
    fn falsify_nagi_v3_cu_schedule_assigns_q6k_to_sensitive_tensors() {
        use super::{select_merge_quant_target, MergeProfile, MergeQuantTarget};
        let p = MergeProfile::NagiV3Cu;
        let nl = 28;
        assert_eq!(
            select_merge_quant_target("lm_head.weight", &[152064, 3584], 152064 * 3584, nl, p),
            MergeQuantTarget::Q6K
        );
        assert_eq!(
            select_merge_quant_target(
                "model.embed_tokens.weight",
                &[152064, 3584],
                152064 * 3584,
                nl,
                p
            ),
            MergeQuantTarget::Q6K
        );
        assert_eq!(
            select_merge_quant_target("model.layers.14.self_attn.k_proj.weight", &[512, 3584], 512 * 3584, nl, p),
            MergeQuantTarget::Q6K
        );
        assert_eq!(
            select_merge_quant_target("model.layers.14.self_attn.v_proj.weight", &[512, 3584], 512 * 3584, nl, p),
            MergeQuantTarget::Q6K
        );
        assert_eq!(
            select_merge_quant_target("model.layers.0.mlp.down_proj.weight", &[3584, 18944], 3584 * 18944, nl, p),
            MergeQuantTarget::Q6K
        );
        assert_eq!(
            select_merge_quant_target("model.layers.27.mlp.down_proj.weight", &[3584, 18944], 3584 * 18944, nl, p),
            MergeQuantTarget::Q6K
        );
        assert_eq!(
            select_merge_quant_target("model.layers.14.mlp.down_proj.weight", &[3584, 18944], 3584 * 18944, nl, p),
            MergeQuantTarget::Q4K
        );
        assert_eq!(
            select_merge_quant_target("model.layers.14.mlp.up_proj.weight", &[18944, 3584], 18944 * 3584, nl, p),
            MergeQuantTarget::Q4K
        );
        assert_eq!(
            select_merge_quant_target("model.layers.14.self_attn.q_proj.weight", &[3584, 3584], 3584 * 3584, nl, p),
            MergeQuantTarget::Q4K
        );
        assert_eq!(
            select_merge_quant_target("model.layers.0.self_attn.k_proj.bias", &[512], 512, nl, p),
            MergeQuantTarget::F32
        );
        assert_eq!(
            select_merge_quant_target("model.layers.0.input_layernorm.weight", &[3584], 3584, nl, p),
            MergeQuantTarget::F32
        );
    }

    #[test]
    fn falsify_swiglu_gauge_preserves_fp32_output_and_reduces_q4k_mse() {
        use super::{apply_swiglu_diagonal_gauge, swiglu_probe_forward};
        let intermediate = 256usize;
        let hidden = 256usize;
        let mut up = vec![0.0f32; intermediate * hidden];
        let mut down = vec![0.0f32; hidden * intermediate];
        for i in 0..intermediate {
            // Skew: outlier channels are 25x larger in W_down than W_up,
            // creating extreme dynamic-range distortion across Q4_K super-blocks of W_down.
            let skew = if i % 16 == 0 { 25.0f32 } else { 1.0f32 };
            for j in 0..hidden {
                let base_u = (((i * 31 + j * 17) % 64) as f32 - 32.0) * 0.01;
                let base_d = (((i * 13 + j * 29) % 64) as f32 - 32.0) * 0.01;
                up[i * hidden + j] = base_u / skew;
                down[j * intermediate + i] = base_d * skew;
            }
        }
        let x: Vec<f32> = (0..hidden)
            .map(|j| (((j * 19 + 7) % 64) as f32 - 32.0) * 0.05)
            .collect();
        let g: Vec<f32> = (0..intermediate)
            .map(|i| (((i * 23 + 3) % 64) as f32 - 32.0) * 0.05)
            .collect();
        let y_exact = swiglu_probe_forward(&up, &down, intermediate, hidden, &x, &g);

        let quant_mse = |u: &[f32], d: &[f32]| -> f64 {
            let uq = trueno_quant::dequantize_q4_k_to_f32(&trueno_quant::quantize_q4_k(u), u.len());
            let dq = trueno_quant::dequantize_q4_k_to_f32(&trueno_quant::quantize_q4_k(d), d.len());
            let yq = swiglu_probe_forward(&uq, &dq, intermediate, hidden, &x, &g);
            y_exact
                .iter()
                .zip(yq.iter())
                .map(|(&a, &b)| {
                    let diff = f64::from(a - b);
                    diff * diff
                })
                .sum::<f64>()
                / (hidden as f64)
        };
        let mse_before = quant_mse(&up, &down);

        let stats = apply_swiglu_diagonal_gauge(
            &mut up,
            &[intermediate, hidden],
            &mut down,
            &[hidden, intermediate],
            8.0,
        )
        .expect("SwiGLU gauge succeeds");
        assert!(stats.probe_rel_err < 1e-5, "rel_err={}", stats.probe_rel_err);
        assert!(stats.max_d > 4.0, "expected strong balancing on 25x skew, got {}", stats.max_d);

        let y_after = swiglu_probe_forward(&up, &down, intermediate, hidden, &x, &g);
        let max_fp32_diff = y_exact
            .iter()
            .zip(y_after.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_fp32_diff < 1e-4, "max_fp32_diff={max_fp32_diff}");

        let mse_after = quant_mse(&up, &down);
        assert!(
            mse_after < mse_before,
            "expected SwiGLU gauge to strictly reduce Q4_K MSE: before={mse_before:.6e}, after={mse_after:.6e}"
        );
    }

    #[test]
    fn falsify_nagi_v3_cu_streaming_gguf_merge_passes_runnable_gate() {
        use super::{run_merge_with_profile, verify_merged_gguf_runnable, MergeProfile};
        use std::collections::HashMap;

        let dir = tempfile::tempdir().expect("tempdir");
        let base_path = dir.path().join("base.apr");
        let adapter_path = dir.path().join("adapter.safetensors");
        let out_path = dir.path().join("merged-nagi-v3.gguf");

        let mut m = AprV2Metadata {
            architecture: Some("qwen2".into()),
            hidden_size: Some(256),
            num_layers: Some(1),
            num_heads: Some(4),
            num_kv_heads: Some(2),
            intermediate_size: Some(256),
            vocab_size: Some(6),
            ..AprV2Metadata::new("qwen2")
        };
        let vocab = vec!["a", "b", "c", "d", "e", "<|im_end|>"];
        m.custom.insert("tokenizer.vocabulary".into(), serde_json::json!(vocab));
        m.custom.insert("tokenizer.merges".into(), serde_json::json!(["a b"]));

        let q_base: Vec<f32> = (0..256 * 256).map(|i| ((i % 32) as f32 - 16.0) * 0.05).collect();
        let k_base: Vec<f32> = (0..128 * 256).map(|i| ((i % 32) as f32 - 16.0) * 0.04).collect();
        let v_base: Vec<f32> = (0..128 * 256).map(|i| ((i % 32) as f32 - 16.0) * 0.03).collect();
        let proj_base: Vec<f32> = (0..256 * 256).map(|i| ((i % 32) as f32 - 16.0) * 0.02).collect();
        let emb_base: Vec<f32> = (0..6 * 256).map(|i| 0.01 * ((i % 32) as f32 + 1.0)).collect();
        let lm_head_base: Vec<f32> = (0..6 * 256).map(|i| ((i % 32) as f32 - 16.0) * 0.03).collect();
        let norm_base = vec![1.0f32; 256];

        let mut bw = AprV2Writer::new(m);
        bw.add_f16_tensor("model.embed_tokens.weight", vec![6, 256], &emb_base);
        bw.add_f16_tensor("lm_head.weight", vec![6, 256], &lm_head_base);
        bw.add_f32_tensor("model.norm.weight", vec![256], &norm_base);
        bw.add_f32_tensor("model.layers.0.input_layernorm.weight", vec![256], &norm_base);
        bw.add_f32_tensor("model.layers.0.post_attention_layernorm.weight", vec![256], &norm_base);
        bw.add_f16_tensor("model.layers.0.self_attn.q_proj.weight", vec![256, 256], &q_base);
        bw.add_f16_tensor("model.layers.0.self_attn.k_proj.weight", vec![128, 256], &k_base);
        bw.add_f16_tensor("model.layers.0.self_attn.v_proj.weight", vec![128, 256], &v_base);
        bw.add_f16_tensor("model.layers.0.self_attn.o_proj.weight", vec![256, 256], &proj_base);
        bw.add_f16_tensor("model.layers.0.mlp.gate_proj.weight", vec![256, 256], &proj_base);
        bw.add_f16_tensor("model.layers.0.mlp.up_proj.weight", vec![256, 256], &proj_base);
        bw.add_f16_tensor("model.layers.0.mlp.down_proj.weight", vec![256, 256], &proj_base);
        std::fs::write(&base_path, bw.write().expect("write base")).expect("save base");

        let lora_a = vec![0.5f32; 2 * 256];
        let lora_b = vec![0.25f32; 256 * 2];
        let a_bytes: Vec<u8> = lora_a.iter().flat_map(|f| f.to_le_bytes()).collect();
        let b_bytes: Vec<u8> = lora_b.iter().flat_map(|f| f.to_le_bytes()).collect();
        let tensors = vec![
            (
                "lora.0.q_proj.lora_a".to_string(),
                safetensors::tensor::TensorView::new(safetensors::Dtype::F32, vec![2, 256], &a_bytes)
                    .expect("view a"),
            ),
            (
                "lora.0.q_proj.lora_b".to_string(),
                safetensors::tensor::TensorView::new(safetensors::Dtype::F32, vec![256, 2], &b_bytes)
                    .expect("view b"),
            ),
        ];
        let mut st_meta = HashMap::new();
        st_meta.insert("lora_rank".to_string(), "2".to_string());
        st_meta.insert("lora_alpha".to_string(), "4.0".to_string());
        let st_bytes = safetensors::serialize(tensors, &Some(st_meta)).expect("serialize st");
        std::fs::write(&adapter_path, &st_bytes).expect("save adapter");

        run_merge_with_profile(
            Some(&base_path),
            Some(&adapter_path),
            Some(&out_path),
            true,
            MergeProfile::NagiV3Cu,
        )
        .expect("Nagi-v3-CU GGUF streaming merge succeeds");
        verify_merged_gguf_runnable(&out_path).expect("Nagi-v3-CU GGUF passes runnable gate");

        #[cfg(feature = "inference")]
        {
            let mapped = realizar::gguf::MappedGGUFModel::from_path(&out_path)
                .expect("MappedGGUFModel loads merged-nagi-v3.gguf");
            let owned = realizar::gguf::OwnedQuantizedModel::from_mapped(&mapped)
                .expect("OwnedQuantizedModel loads merged-nagi-v3.gguf");
            assert_eq!(owned.layers().len(), 1);
            assert_eq!(owned.lm_head_weight().qtype, 14, "output.weight must be Q6K (14)");
            let qtype_of = |tname: &str| {
                mapped
                    .model
                    .tensors
                    .iter()
                    .find(|t| t.name == tname)
                    .unwrap_or_else(|| panic!("missing GGUF tensor {tname}"))
                    .qtype
            };
            assert_eq!(qtype_of("token_embd.weight"), 14, "token_embd must be Q6K");
            assert_eq!(qtype_of("blk.0.attn_k.weight"), 14, "attn_k must be Q6K");
            assert_eq!(qtype_of("blk.0.attn_v.weight"), 14, "attn_v must be Q6K");
            assert_eq!(qtype_of("blk.0.ffn_down.weight"), 14, "boundary ffn_down must be Q6K");
            assert_eq!(qtype_of("blk.0.attn_q.weight"), 12, "attn_q must be Q4K");
            assert_eq!(qtype_of("blk.0.ffn_up.weight"), 12, "ffn_up must be Q4K");
        }
    }
}

