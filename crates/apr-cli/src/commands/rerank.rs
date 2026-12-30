//! `apr rerank` — BERT cross-encoder relevance scoring (GH-326 Phase 3).
//!
//! Loads a cross-encoder from an APR v2 file via
//! `aprender_core::models::bert::CrossEncoder::load_from_reader` (Phase 1)
//! and scores a single `(input_ids, token_type_ids)` pair. Tokenisation is
//! NOT applied here — callers pass pre-tokenised u32 arrays. A tokenizer-
//! aware mode is Phase 3b follow-up scope.
//!
//! Wires the per-CRUX-Sovereign-Stack flow:
//!
//!   $ apr import hf://cross-encoder/ms-marco-MiniLM-L-6-v2 -o rerank.apr
//!   $ apr tokenize encode "..." --format ids -o ids.json
//!   $ apr rerank rerank.apr --input-ids 101,2024,102,3456,102 \
//!         --token-type-ids 0,0,0,1,1
//!   → 0.8347 (relevance probability ∈ [0, 1])
//!
//! Phase 3b will add `apr rerank --query "..." --passage "..."` with the
//! tokeniser pre-fixed in by the loaded checkpoint.

use crate::error::{CliError, Result};
use aprender::format::v2::AprV2Reader;
use aprender::models::bert::{BertConfig, CrossEncoder};
use aprender::text::tokenize::WordPieceTokenizer;
use std::collections::HashMap;
use std::path::Path;

/// Parse a comma-delimited list of `u32` IDs.
fn parse_id_list(s: &str, flag: &str) -> Result<Vec<u32>> {
    s.split(',')
        .map(str::trim)
        .filter(|t| !t.is_empty())
        .map(|t| {
            t.parse::<u32>().map_err(|e| {
                CliError::ValidationFailed(format!("--{flag}: invalid u32 token {t:?}: {e}"))
            })
        })
        .collect()
}

/// Load a WordPiece `vocab.txt`: one token per line, line index = id (GH-326 Phase 3b).
///
/// Tokens with trailing whitespace are trimmed; empty lines become an empty
/// string token (which is harmless because real BERT vocabs never contain
/// empty strings). The returned map is suitable for
/// `WordPieceTokenizer::from_vocab`.
fn load_vocab_txt(path: &Path) -> Result<HashMap<String, u32>> {
    let text = std::fs::read_to_string(path).map_err(|e| {
        CliError::ValidationFailed(format!("Failed to read vocab {}: {e}", path.display()))
    })?;
    let mut map = HashMap::new();
    for (i, line) in text.lines().enumerate() {
        map.insert(line.trim_end().to_string(), i as u32);
    }
    Ok(map)
}

/// Load a HuggingFace Tokenizers-format `tokenizer.json`, extracting the
/// WordPiece `model.vocab` map AND merging in the `added_tokens` array
/// (where BERT's special tokens `[CLS]`/`[SEP]`/`[UNK]` actually live —
/// they are NOT inside `model.vocab` per the Tokenizers convention).
fn load_tokenizer_json(path: &Path) -> Result<HashMap<String, u32>> {
    let text = std::fs::read_to_string(path).map_err(|e| {
        CliError::ValidationFailed(format!(
            "Failed to read tokenizer.json {}: {e}",
            path.display()
        ))
    })?;
    let root: serde_json::Value = serde_json::from_str(&text).map_err(|e| {
        CliError::ValidationFailed(format!(
            "tokenizer.json {} is not valid JSON: {e}",
            path.display()
        ))
    })?;

    let mut map: HashMap<String, u32> = HashMap::new();

    // First merge `added_tokens` (special tokens live here).
    if let Some(added) = root.get("added_tokens").and_then(|v| v.as_array()) {
        for entry in added {
            let content = entry
                .get("content")
                .and_then(|v| v.as_str())
                .ok_or_else(|| {
                    CliError::ValidationFailed(format!(
                        "tokenizer.json {}: added_tokens entry missing `content`",
                        path.display()
                    ))
                })?;
            let id = entry.get("id").and_then(|v| v.as_u64()).ok_or_else(|| {
                CliError::ValidationFailed(format!(
                    "tokenizer.json {}: added_tokens entry missing `id`",
                    path.display()
                ))
            })?;
            map.insert(content.to_string(), id as u32);
        }
    }

    // Then merge `model.vocab` (the bulk WordPiece vocabulary).
    let vocab_obj = root
        .get("model")
        .and_then(|m| m.get("vocab"))
        .and_then(|v| v.as_object())
        .ok_or_else(|| {
            CliError::ValidationFailed(format!(
                "tokenizer.json {}: missing or non-object `model.vocab` \
                 (only WordPiece-style tokenizer.json is supported)",
                path.display()
            ))
        })?;
    for (token, id_val) in vocab_obj {
        let id = id_val.as_u64().ok_or_else(|| {
            CliError::ValidationFailed(format!(
                "tokenizer.json {}: model.vocab entry {token:?} has non-integer id",
                path.display()
            ))
        })?;
        map.insert(token.to_string(), id as u32);
    }

    Ok(map)
}

/// Dispatch vocab loading based on file extension — `.json` → HF Tokenizers
/// format; otherwise treat as legacy line-per-token `vocab.txt`.
fn load_vocab(path: &Path) -> Result<HashMap<String, u32>> {
    let is_json = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("json"));
    if is_json {
        load_tokenizer_json(path)
    } else {
        load_vocab_txt(path)
    }
}

/// A WordPiece tokenizer plus the special-token ids every BERT input needs.
///
/// Building one parses and hashes the whole vocabulary, so a command that
/// encodes many texts builds it once. Shared with `apr embed`.
pub(super) struct BertTokenizer {
    tokenizer: WordPieceTokenizer,
    cls_id: u32,
    sep_id: u32,
}

impl BertTokenizer {
    /// Check `vocab`, as loaded from `vocab_path`, for the required tokens.
    pub(super) fn new(vocab: HashMap<String, u32>, vocab_path: &Path) -> Result<Self> {
        let missing = |token: &str| {
            CliError::ValidationFailed(format!(
                "vocab {} missing required token {token}",
                vocab_path.display()
            ))
        };
        let cls_id = *vocab.get("[CLS]").ok_or_else(|| missing("[CLS]"))?;
        let sep_id = *vocab.get("[SEP]").ok_or_else(|| missing("[SEP]"))?;
        // [UNK] presence is verified by WordPieceTokenizer::from_vocab at encode
        // time; we surface a clearer error here if the user passes the wrong file.
        if !vocab.contains_key("[UNK]") {
            return Err(missing("[UNK]"));
        }
        Ok(Self {
            tokenizer: WordPieceTokenizer::from_vocab(vocab),
            cls_id,
            sep_id,
        })
    }

    /// Encode `text` without special tokens. `label` starts the error message.
    fn encode(&self, text: &str, label: &str) -> Result<Vec<u32>> {
        self.tokenizer
            .encode(text)
            .map_err(|e| CliError::ValidationFailed(format!("{label} failed: {e:?}")))
    }

    /// `[CLS] text [SEP]`, the single-segment input of a bi-encoder. Returns
    /// `(input_ids, token_type_ids)`; the latter is all 0s.
    pub(super) fn encode_single(&self, text: &str) -> Result<(Vec<u32>, Vec<u32>)> {
        let body_ids = self.encode(text, "tokenisation")?;
        let mut input_ids = Vec::with_capacity(body_ids.len() + 2);
        input_ids.push(self.cls_id);
        input_ids.extend(&body_ids);
        input_ids.push(self.sep_id);
        let token_type_ids = vec![0u32; input_ids.len()];
        Ok((input_ids, token_type_ids))
    }

    fn encode_query(&self, query: &str) -> Result<Vec<u32>> {
        self.encode(query, "query tokenisation")
    }

    /// `[CLS] query [SEP] passage [SEP]` (GH-326 Phase 3b) from an encoded
    /// query. Returns `(input_ids, token_type_ids)` ready to feed
    /// `CrossEncoder::forward`.
    ///
    /// `token_type_ids` is 0 for the `[CLS]`+query+first `[SEP]` segment and 1
    /// for the passage+second `[SEP]` segment, matching the HuggingFace BERT
    /// cross-encoder convention.
    fn encode_pair(&self, q_ids: &[u32], passage: &str) -> Result<(Vec<u32>, Vec<u32>)> {
        let p_ids = self.encode(passage, "passage tokenisation")?;

        let mut input_ids = Vec::with_capacity(1 + q_ids.len() + 1 + p_ids.len() + 1);
        input_ids.push(self.cls_id);
        input_ids.extend(q_ids);
        input_ids.push(self.sep_id);
        input_ids.extend(&p_ids);
        input_ids.push(self.sep_id);

        let mut token_type_ids = Vec::with_capacity(input_ids.len());
        token_type_ids.extend(std::iter::repeat_n(0u32, 1 + q_ids.len() + 1));
        token_type_ids.extend(std::iter::repeat_n(1u32, p_ids.len() + 1));

        Ok((input_ids, token_type_ids))
    }
}

/// Load the vocabulary and encode one (query, passage) pair.
fn tokenize_query_passage(
    query: &str,
    passage: &str,
    vocab_path: &Path,
) -> Result<(Vec<u32>, Vec<u32>)> {
    let tokenizer = BertTokenizer::new(load_vocab(vocab_path)?, vocab_path)?;
    let q_ids = tokenizer.encode_query(query)?;
    tokenizer.encode_pair(&q_ids, passage)
}

/// Entry point for `apr rerank` — loads the model, scores the pair, prints
/// the relevance probability (or raw logit) as text or JSON.
///
/// Two input modes:
/// - **ID mode (Phase 3)**: caller supplies `--input-ids` + `--token-type-ids`
///   as comma-delimited u32 lists.
/// - **Text mode (Phase 3b)**: caller supplies `--query` + `--passage` +
///   `--vocab` and the helper tokenises in-process using
///   `aprender::text::tokenize::WordPieceTokenizer`.
/// - **Batch mode (Phase 5)**: caller supplies `--query` + repeated
///   `--passages` + `--vocab`. Each passage is scored independently
///   against the same query. `--sort` orders output by descending
///   score; `--top-k N` limits to the top N (implies `--sort`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn run(
    model: &Path,
    input_ids_str: Option<&str>,
    token_type_ids_str: Option<&str>,
    query: Option<&str>,
    passage: Option<&str>,
    passages: &[String],
    sort: bool,
    top_k: usize,
    vocab: Option<&Path>,
    hidden_dim: usize,
    num_layers: usize,
    num_heads: usize,
    intermediate_dim: usize,
    vocab_size: usize,
    max_position_embeddings: usize,
    type_vocab_size: usize,
    num_labels: usize,
    with_pooler: bool,
    raw_logit: bool,
    json: bool,
) -> Result<()> {
    // APR-EMBED-001 EG-5 (I-3): a GGUF file of either kind is refused first, naming the verb that
    // serves it, before a vocabulary or a token id is read.
    crate::commands::model_kind_gate::refuse_gguf_path(model, "rerank")?;

    let config = BertConfig {
        hidden_dim,
        num_layers,
        num_heads,
        intermediate_dim,
        vocab_size,
        max_position_embeddings,
        type_vocab_size,
        layer_norm_eps: 1e-12,
        pad_token_id: 0,
    };

    // `CrossEncoder::new` builds `MultiHeadAttention`, which *asserts*
    // `hidden_dim % num_heads == 0`. `--hidden-dim` / `--num-heads` are
    // user-facing override flags, so reject bad combinations here instead of
    // aborting the process with a library panic. Checked before the model is
    // read so a bad flag costs no I/O.
    config
        .validate()
        .map_err(|e| CliError::ValidationFailed(format!("invalid BERT config: {e}")))?;

    // Single-pair mode: resolve and check the (input_ids, token_type_ids)
    // pair BEFORE the model is read, so a bad id also costs no I/O.
    let single_pair = if passages.is_empty() {
        Some(resolve_single_pair(
            &config,
            input_ids_str,
            token_type_ids_str,
            query,
            passage,
            vocab,
        )?)
    } else {
        None
    };

    // Load model once — reused across all passages in batch mode.
    let model_bytes = std::fs::read(model).map_err(|e| {
        CliError::ValidationFailed(format!("Failed to read {}: {e}", model.display()))
    })?;
    let reader = AprV2Reader::from_bytes(&model_bytes).map_err(|e| {
        CliError::ValidationFailed(format!(
            "Failed to parse APR v2 at {}: {e:?}",
            model.display()
        ))
    })?;

    let mut cross_encoder = CrossEncoder::placeholder(&config, num_labels, with_pooler);
    cross_encoder
        .load_from_reader(&reader, &config)
        .map_err(|e| CliError::ValidationFailed(format!("BERT weight loading failed: {e}")))?;

    // No single pair resolved ⟹ Phase 5 batch mode: `--query` + repeated
    // `--passages` + `--vocab`, each passage tokenised and checked in turn.
    let Some((input_ids, token_type_ids)) = single_pair else {
        return run_batch(
            &cross_encoder,
            &config,
            model,
            query,
            passages,
            vocab,
            sort,
            top_k,
            raw_logit,
            json,
        );
    };

    let logit_tensor = score_pair(&cross_encoder, &input_ids, &token_type_ids);
    let logits: &[f32] = logit_tensor.data();

    print_single_pair(model, &input_ids, &token_type_ids, logits, raw_logit, json);
    Ok(())
}

/// Single-pair mode: the (input_ids, token_type_ids) pair from the id flags or from the text
/// flags, checked against `config` before the model is read, so a bad id costs no I/O.
fn resolve_single_pair(
    config: &BertConfig,
    input_ids_str: Option<&str>,
    token_type_ids_str: Option<&str>,
    query: Option<&str>,
    passage: Option<&str>,
    vocab: Option<&Path>,
) -> Result<(Vec<u32>, Vec<u32>)> {
    let (input_ids, token_type_ids) =
        match (input_ids_str, token_type_ids_str, query, passage, vocab) {
            (Some(id_str), Some(tt_str), None, None, None) => {
                let input_ids = parse_id_list(id_str, "input-ids")?;
                let token_type_ids = parse_id_list(tt_str, "token-type-ids")?;
                (input_ids, token_type_ids)
            }
            (None, None, Some(q), Some(p), Some(vp)) => tokenize_query_passage(q, p, vp)?,
            _ => {
                return Err(CliError::ValidationFailed(
                    "apr rerank requires EITHER \
                 (--input-ids AND --token-type-ids) \
                 OR (--query AND --passage AND --vocab) \
                 OR (--query AND --passages... AND --vocab)"
                        .to_string(),
                ));
            }
        };

    if input_ids.is_empty() {
        return Err(CliError::ValidationFailed(
            "--input-ids must be non-empty".to_string(),
        ));
    }
    if input_ids.len() != token_type_ids.len() {
        return Err(CliError::ValidationFailed(format!(
            "--input-ids ({}) and --token-type-ids ({}) must have the same length",
            input_ids.len(),
            token_type_ids.len()
        )));
    }
    // `BertEmbeddings::forward` slices the embedding tables unchecked, so
    // an id past the end of a table aborts the process. Reject it here.
    config
        .validate_ids(&input_ids, &token_type_ids)
        .map_err(|e| CliError::ValidationFailed(format!("invalid tokens: {e}")))?;
    Ok((input_ids, token_type_ids))
}

/// Scores one (query, passage) pair without recording an autograd tape.
///
/// Reranking never calls `backward`, so a recorded tape would only hold every
/// intermediate tensor of every pair until the process ends.
fn score_pair(
    cross_encoder: &CrossEncoder,
    input_ids: &[u32],
    token_type_ids: &[u32],
) -> aprender::autograd::Tensor {
    aprender::autograd::no_grad(|| cross_encoder.forward(input_ids, token_type_ids))
}

/// Single-pair output: logits or sigmoid scores, as JSON or one line each.
fn print_single_pair(
    model: &Path,
    input_ids: &[u32],
    token_type_ids: &[u32],
    logits: &[f32],
    raw_logit: bool,
    json: bool,
) {
    if json {
        #[allow(clippy::disallowed_methods)]
        {
            let payload = if raw_logit {
                serde_json::json!({
                    "model": model.display().to_string(),
                    "input_ids": input_ids,
                    "token_type_ids": token_type_ids,
                    "logits": logits,
                })
            } else {
                let probs: Vec<f32> = logits.iter().map(|&l| 1.0 / (1.0 + (-l).exp())).collect();
                serde_json::json!({
                    "model": model.display().to_string(),
                    "input_ids": input_ids,
                    "token_type_ids": token_type_ids,
                    "scores": probs,
                })
            };
            println!(
                "{}",
                serde_json::to_string_pretty(&payload).unwrap_or_default()
            );
        }
        return;
    }

    // Single-pair text-mode output (continues below).
    if raw_logit {
        for (i, &l) in logits.iter().enumerate() {
            println!("logit[{i}] = {l:.6}");
        }
    } else {
        for (i, &l) in logits.iter().enumerate() {
            let score = 1.0 / (1.0 + (-l).exp());
            println!("score[{i}] = {score:.6}");
        }
    }
}

/// Phase 5 — batch ranking. Score each passage in `passages` against
/// `query` using the loaded `cross_encoder`. Emits one `score[i]` line
/// per passage (or a JSON array). With `--sort` or `--top-k`, the JSON
/// array is sorted by descending score and optionally truncated.
#[allow(clippy::too_many_arguments)]
fn run_batch(
    cross_encoder: &CrossEncoder,
    config: &BertConfig,
    model: &Path,
    query: Option<&str>,
    passages: &[String],
    vocab: Option<&Path>,
    sort: bool,
    top_k: usize,
    raw_logit: bool,
    json: bool,
) -> Result<()> {
    let (Some(query), Some(vocab)) = (query, vocab) else {
        return Err(CliError::ValidationFailed(
            "--passages requires both --query and --vocab".to_string(),
        ));
    };

    // The vocabulary and the query are the same for every passage.
    let tokenizer = BertTokenizer::new(load_vocab(vocab)?, vocab)?;
    let q_ids = tokenizer.encode_query(query)?;

    // Score every (query, passage) pair. Indices preserved so we can
    // include the original passage text in the JSON output even after
    // sort.
    let mut scored: Vec<(usize, f32, f32)> = Vec::with_capacity(passages.len());
    for (i, p) in passages.iter().enumerate() {
        let (input_ids, token_type_ids) = tokenizer.encode_pair(&q_ids, p)?;
        config
            .validate_ids(&input_ids, &token_type_ids)
            .map_err(|e| {
                CliError::ValidationFailed(format!("invalid tokens for passage {i}: {e}"))
            })?;
        let logit_tensor = score_pair(cross_encoder, &input_ids, &token_type_ids);
        let logit = logit_tensor.data()[0];
        let score = 1.0 / (1.0 + (-logit).exp());
        scored.push((i, logit, score));
    }

    // Sort descending by score if requested OR if --top-k is set.
    let do_sort = sort || top_k > 0;
    if do_sort {
        scored.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal));
    }
    let limit = if top_k > 0 {
        top_k.min(scored.len())
    } else {
        scored.len()
    };
    let scored = &scored[..limit];

    if json {
        #[allow(clippy::disallowed_methods)]
        {
            let array: Vec<serde_json::Value> = scored
                .iter()
                .map(|&(i, logit, score)| {
                    serde_json::json!({
                        "index": i,
                        "passage": passages[i],
                        "logit": logit,
                        "score": score,
                    })
                })
                .collect();
            let payload = serde_json::json!({
                "model": model.display().to_string(),
                "query": query,
                "num_passages": passages.len(),
                "returned": scored.len(),
                "sorted": do_sort,
                "results": array,
            });
            println!(
                "{}",
                serde_json::to_string_pretty(&payload).unwrap_or_default()
            );
        }
        return Ok(());
    }

    if raw_logit {
        for (i, logit, _score) in scored {
            println!("logit[{i}] = {logit:.6}");
        }
    } else {
        for (i, _logit, score) in scored {
            println!("score[{i}] = {score:.6}");
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Invoke `run` in `--input-ids` mode with MiniLM-L-6 defaults, allowing
    /// individual overrides. The model path is deliberately bogus: every
    /// argument-validation failure must be reported *before* the model is
    /// read, so a returned "Failed to read" means the guard did not fire.
    fn run_ids_mode(
        ids: &str,
        token_type_ids: &str,
        hidden_dim: usize,
        num_heads: usize,
    ) -> Result<()> {
        run(
            Path::new("/nonexistent/rerank-guard.apr"),
            Some(ids),
            Some(token_type_ids),
            None,
            None,
            &[],
            false,
            0,
            None,
            hidden_dim,
            6,
            num_heads,
            1536,
            30522,
            512,
            2,
            1,
            true,
            false,
            false,
        )
    }

    fn validation_message(res: Result<()>) -> String {
        match res.expect_err("must be rejected") {
            CliError::ValidationFailed(msg) => msg,
            other => panic!("expected ValidationFailed, got {other:?}"),
        }
    }

    /// Regression (dogfood 0.63.0): `apr rerank … --hidden-dim 999` aborted
    /// with `thread 'main' panicked at nn/transformer/mod.rs:124: embed_dim
    /// (999) must be divisible by num_heads (12)` and exit 101. It must now
    /// return a validation error naming both flag values.
    #[test]
    fn rerank_rejects_hidden_dim_not_divisible_by_num_heads() {
        let msg = validation_message(run_ids_mode("101,2024,102", "0,0,0", 999, 12));
        assert!(msg.contains("999") && msg.contains("12"), "{msg}");
        assert!(msg.contains("divisible"), "{msg}");
        assert!(
            !msg.contains("Failed to read"),
            "flags must be checked before the model is read: {msg}"
        );
    }

    /// Same defect reached through `--num-heads`: 384 % 7 != 0.
    #[test]
    fn rerank_rejects_num_heads_not_dividing_hidden_dim() {
        let msg = validation_message(run_ids_mode("101,2024,102", "0,0,0", 384, 7));
        assert!(msg.contains("384") && msg.contains("7"), "{msg}");
    }

    /// Regression (dogfood 0.63.0): `--input-ids 101,999999,102` aborted with
    /// `range start index 383999616 out of range for slice of length 11720448`
    /// from the unchecked embedding-table slice, exit 101.
    #[test]
    fn rerank_rejects_input_id_beyond_vocab_size() {
        let msg = validation_message(run_ids_mode("101,999999,102", "0,0,0", 384, 12));
        assert!(msg.contains("999999") && msg.contains("30522"), "{msg}");
        assert!(msg.contains("input_ids[1]"), "{msg}");
    }

    /// Same panic class via `--token-type-ids` (table has 2 rows).
    #[test]
    fn rerank_rejects_token_type_id_beyond_type_vocab_size() {
        let msg = validation_message(run_ids_mode("101,2024,102", "0,7,0", 384, 12));
        assert!(msg.contains("token_type_ids[1]"), "{msg}");
        assert!(msg.contains('7'), "{msg}");
    }

    /// Regression: a 600-token pair aborted with `sequence length 600 exceeds
    /// max_position_embeddings 512`.
    #[test]
    fn rerank_rejects_sequence_longer_than_position_table() {
        let ids = vec!["101"; 600].join(",");
        let tt = vec!["0"; 600].join(",");
        let msg = validation_message(run_ids_mode(&ids, &tt, 384, 12));
        assert!(msg.contains("600") && msg.contains("512"), "{msg}");
    }

    /// The guard must not reject legitimate input: with in-range ids and a
    /// valid config, `run` gets past argument validation and fails on the
    /// (deliberately missing) model file instead.
    #[test]
    fn rerank_accepts_in_range_ids_and_proceeds_to_model_load() {
        let msg = validation_message(run_ids_mode("101,2024,102,3456,102", "0,0,0,1,1", 384, 12));
        assert!(
            msg.contains("Failed to read"),
            "valid arguments must reach the model load, got: {msg}"
        );
    }

    #[test]
    fn parse_id_list_accepts_commas_and_spaces() {
        assert_eq!(
            parse_id_list("1,2,3", "input-ids").unwrap(),
            vec![1u32, 2, 3]
        );
        assert_eq!(
            parse_id_list(" 101, 2024, 102 ", "input-ids").unwrap(),
            vec![101u32, 2024, 102]
        );
    }

    #[test]
    fn parse_id_list_rejects_invalid_token() {
        let err = parse_id_list("1,xx,3", "input-ids").expect_err("xx must reject");
        match err {
            CliError::ValidationFailed(msg) => {
                assert!(msg.contains("input-ids"));
                assert!(msg.contains("xx"));
            }
            _ => panic!("expected ValidationFailed"),
        }
    }

    #[test]
    fn parse_id_list_skips_empty_tokens_from_trailing_comma() {
        assert_eq!(
            parse_id_list("1,2,3,", "input-ids").unwrap(),
            vec![1u32, 2, 3]
        );
    }

    /// Phase 3b — `load_vocab_txt` round-trip: each line index maps to the
    /// trimmed line content.
    #[test]
    fn load_vocab_txt_assigns_line_index_as_id() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("vocab.txt");
        std::fs::write(&path, "[PAD]\n[UNK]\n[CLS]\n[SEP]\nhello\n##world\n").unwrap();
        let map = load_vocab_txt(&path).expect("load");
        assert_eq!(map.get("[PAD]").copied(), Some(0));
        assert_eq!(map.get("[UNK]").copied(), Some(1));
        assert_eq!(map.get("[CLS]").copied(), Some(2));
        assert_eq!(map.get("[SEP]").copied(), Some(3));
        assert_eq!(map.get("hello").copied(), Some(4));
        assert_eq!(map.get("##world").copied(), Some(5));
    }

    /// Phase 3b — `tokenize_query_passage` emits `[CLS] q [SEP] p [SEP]`
    /// with `token_type_ids` 0 for query side, 1 for passage side.
    #[test]
    fn tokenize_query_passage_builds_correct_segment_pair() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("vocab.txt");
        // Minimal vocab: specials + words our test prompt uses (lower-case
        // because WordPieceTokenizer lower-cases input by default).
        std::fs::write(
            &path,
            "[PAD]\n[UNK]\n[CLS]\n[SEP]\nhello\nworld\nfoo\nbar\n",
        )
        .unwrap();
        let (input_ids, token_type_ids) =
            tokenize_query_passage("hello world", "foo bar", &path).expect("tokenize");

        // [CLS]=2, hello=4, world=5, [SEP]=3, foo=6, bar=7, [SEP]=3.
        assert_eq!(input_ids, vec![2u32, 4, 5, 3, 6, 7, 3]);
        // token_type_ids: 0 for [CLS]+query+first [SEP] (4 tokens), 1 for
        // passage+second [SEP] (3 tokens).
        assert_eq!(token_type_ids, vec![0u32, 0, 0, 0, 1, 1, 1]);
    }

    /// Phase 3b — `tokenize_query_passage` rejects vocabs missing required
    /// special tokens with a clear error.
    #[test]
    fn tokenize_query_passage_rejects_missing_cls() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("vocab.txt");
        // No [CLS] in this vocab — should error.
        std::fs::write(&path, "[PAD]\n[UNK]\n[SEP]\nhello\n").unwrap();
        let err =
            tokenize_query_passage("hello", "world", &path).expect_err("missing [CLS] must reject");
        match err {
            CliError::ValidationFailed(msg) => assert!(msg.contains("[CLS]"), "{msg}"),
            _ => panic!("expected ValidationFailed"),
        }
    }

    /// Phase 3b — `tokenize_query_passage` rejects vocabs missing `[SEP]`.
    #[test]
    fn tokenize_query_passage_rejects_missing_sep() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("vocab.txt");
        std::fs::write(&path, "[PAD]\n[UNK]\n[CLS]\nhello\n").unwrap();
        let err =
            tokenize_query_passage("hello", "world", &path).expect_err("missing [SEP] must reject");
        match err {
            CliError::ValidationFailed(msg) => assert!(msg.contains("[SEP]"), "{msg}"),
            _ => panic!("expected ValidationFailed"),
        }
    }

    /// The per-pair tokenisation that `run_batch` used to call: it loads the
    /// vocabulary and encodes the query again for every passage.
    fn tokenize_query_passage_reference(
        query: &str,
        passage: &str,
        vocab_path: &Path,
    ) -> Result<(Vec<u32>, Vec<u32>)> {
        let vocab = load_vocab(vocab_path)?;
        let id = |token: &str| {
            vocab.get(token).copied().ok_or_else(|| {
                CliError::ValidationFailed(format!(
                    "vocab {} missing required token {token}",
                    vocab_path.display()
                ))
            })
        };
        let (cls_id, sep_id, _) = (id("[CLS]")?, id("[SEP]")?, id("[UNK]")?);
        let tokenizer = WordPieceTokenizer::from_vocab(vocab);
        let q_ids = tokenizer.encode(query).expect("query");
        let p_ids = tokenizer.encode(passage).expect("passage");
        let input_ids = [&[cls_id], &q_ids[..], &[sep_id], &p_ids[..], &[sep_id]].concat();
        let query_len = q_ids.len() + 2;
        let token_type_ids = (0..input_ids.len())
            .map(|i| u32::from(i >= query_len))
            .collect();
        Ok((input_ids, token_type_ids))
    }

    /// One tokenizer reused for a batch gives every pair the ids it gets from
    /// a freshly loaded one, for both vocabulary formats.
    #[test]
    fn one_tokenizer_encodes_a_batch_like_a_fresh_one_per_pair() {
        let dir = tempfile::tempdir().expect("tempdir");
        let txt = dir.path().join("vocab.txt");
        std::fs::write(
            &txt,
            "[PAD]\n[UNK]\n[CLS]\n[SEP]\nhello\nwor\n##ld\n##s\nparis\n?\n,\nfoo\nfoo\n",
        )
        .expect("write");
        let json = dir.path().join("tokenizer.json");
        std::fs::write(
            &json,
            r###"{"added_tokens":[{"content":"[CLS]","id":101},{"content":"[SEP]","id":102},
                {"content":"[UNK]","id":100}],
                "model":{"vocab":{"hello":7,"wor":8,"##ld":9,"##s":10,"paris":11,"?":12}}}"###,
        )
        .expect("write");

        let texts = [
            "",
            "hello",
            "Hello worlds?",
            "PARIS, hello",
            "zzz unknown \u{e9}t\u{e9}",
            "  \t ",
            "foo???",
        ];
        for path in [&txt, &json] {
            let tokenizer =
                BertTokenizer::new(load_vocab(path).expect("vocab"), path).expect("tokenizer");
            for query in texts {
                let q_ids = tokenizer.encode_query(query).expect("query");
                for passage in texts {
                    let expected =
                        tokenize_query_passage_reference(query, passage, path).expect("reference");
                    assert_eq!(
                        tokenizer.encode_pair(&q_ids, passage).expect("pair"),
                        expected,
                        "{query:?} / {passage:?}"
                    );
                    assert_eq!(
                        tokenize_query_passage(query, passage, path).expect("one pair"),
                        expected
                    );
                }
            }
        }
    }

    /// The first missing special token is named, in the same order and with
    /// the same text as before; so is an unreadable file.
    #[test]
    fn vocabulary_errors_keep_their_text() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("vocab.txt");
        for vocab in ["", "[UNK]\n", "[CLS]\n", "[CLS]\n[SEP]\n", "[SEP]\n[UNK]\n"] {
            std::fs::write(&path, vocab).expect("write");
            assert_eq!(
                validation_message(tokenize_query_passage("a", "b", &path).map(|_| ())),
                validation_message(tokenize_query_passage_reference("a", "b", &path).map(|_| ())),
                "{vocab:?}"
            );
        }
        let missing = dir.path().join("absent.json");
        assert_eq!(
            validation_message(tokenize_query_passage("a", "b", &missing).map(|_| ())),
            validation_message(tokenize_query_passage_reference("a", "b", &missing).map(|_| ()))
        );
    }

    // ── `apr rerank --with-pooler` CLI surface ───────────────────────
    //
    // `--help` documents "Cross-encoders that skip the pooler should
    // pass `--with-pooler false`". A bare `bool` field derives a SetTrue
    // switch, so `default_value_t = true` pinned the pooler ON and the
    // documented `false` was rejected by the parser (exit 2), making
    // pooler-less cross-encoders unloadable.

    /// Parse a full `apr rerank …` argv and return the `with_pooler`
    /// field. `Err` carries clap's rendered error (what the user sees).
    fn parse_rerank_with_pooler(extra: &[&str]) -> std::result::Result<bool, String> {
        let extra: Vec<String> = extra.iter().map(|s| (*s).to_string()).collect();
        std::thread::Builder::new()
            .stack_size(16 * 1024 * 1024)
            .spawn(move || {
                use clap::Parser;
                let mut argv: Vec<String> = vec![
                    "apr".to_string(),
                    "rerank".to_string(),
                    "/tmp/_rerank_pooler/model.apr".to_string(),
                    "--vocab".to_string(),
                    "/tmp/_rerank_pooler/vocab.txt".to_string(),
                    "--query".to_string(),
                    "q".to_string(),
                    "--passages".to_string(),
                    "p".to_string(),
                ];
                argv.extend(extra);
                match crate::Cli::try_parse_from(&argv) {
                    Ok(cli) => match *cli.command {
                        crate::Commands::Extended(crate::ExtendedCommands::Rerank {
                            with_pooler,
                            ..
                        }) => Ok(with_pooler),
                        other => panic!("expected ExtendedCommands::Rerank, got {other:?}"),
                    },
                    Err(e) => Err(e.to_string()),
                }
            })
            .expect("spawn parse thread")
            .join()
            .expect("parse thread must not panic")
    }

    #[test]
    fn rerank_with_pooler_defaults_to_on_when_omitted() {
        assert_eq!(parse_rerank_with_pooler(&[]), Ok(true));
    }

    #[test]
    fn rerank_with_pooler_bare_flag_is_on() {
        assert_eq!(parse_rerank_with_pooler(&["--with-pooler"]), Ok(true));
    }

    #[test]
    fn rerank_with_pooler_space_separated_false_turns_it_off() {
        // Before the fix: "unexpected argument 'false' found" (exit 2).
        assert_eq!(
            parse_rerank_with_pooler(&["--with-pooler", "false"]),
            Ok(false),
            "`--with-pooler false` is documented in --help and MUST reach the handler as false"
        );
    }

    #[test]
    fn rerank_with_pooler_equals_false_turns_it_off() {
        assert_eq!(
            parse_rerank_with_pooler(&["--with-pooler=false"]),
            Ok(false)
        );
    }

    #[test]
    fn rerank_with_pooler_rejects_non_boolean_value() {
        let err = parse_rerank_with_pooler(&["--with-pooler", "sometimes"])
            .expect_err("non-boolean value must be rejected");
        assert!(err.contains("sometimes"), "{err}");
    }

    /// APR-EMBED-001 EG-5 (I-3): an EmbeddingGemma 2 GGUF is refused by kind, naming `apr embed`,
    /// before the vocabulary is read. EG-0 measured exit 5 on a missing `vocab.txt` naming no verb.
    #[cfg(feature = "inference")]
    #[test]
    fn falsify_eg5_rerank_refuses_embedding_gguf_before_the_vocab() {
        use std::io::Write;
        let bytes = crate::commands::model_kind_gate::tests::eg1_gguf("gemma-embedding2", None);
        let mut file = tempfile::NamedTempFile::new().expect("temp file");
        file.write_all(&bytes).expect("write");
        let err = run(
            file.path(),
            None,
            None,
            Some("query"),
            Some("passage"),
            &[],
            false,
            0,
            Some(Path::new("/nonexistent/eg5/vocab.txt")),
            384,
            6,
            12,
            1536,
            30522,
            512,
            2,
            1,
            true,
            false,
            false,
        )
        .expect_err("an embedding GGUF must be refused");
        assert_eq!(err.exit_code_value(), 6, "{err}");
        let msg = err.to_string();
        assert!(msg.contains("Use `apr embed`"), "{msg}");
        assert!(!msg.contains("vocab"), "{msg}");
    }

    /// FND-20261224-embed-tape-grows-per-text: `apr rerank` scored every pair with the
    /// tape on. Scoring several pairs must leave it empty with the same logits.
    #[test]
    fn rerank_pairs_record_no_tape() {
        use aprender::autograd::{clear_graph, graph_tape_len};
        let (config, bytes) = crate::commands::embed::tests::stub_bert(true);
        let reader = AprV2Reader::from_bytes(&bytes).expect("stub parses");
        let fresh = CrossEncoder::new(&config, 1, false);
        let mut model = CrossEncoder::new(&config, 1, false);
        model
            .load_from_reader(&reader, &config)
            .expect("cross encoder load");

        let pairs: [(&[u32], &[u32]); 3] = [
            (&[2, 7, 3, 9, 3], &[0, 0, 0, 1, 1]),
            (&[2, 11, 3, 5, 6, 3], &[0, 0, 0, 1, 1, 1]),
            (&[2, 39, 3, 4, 3], &[0, 0, 0, 1, 1]),
        ];
        clear_graph();
        for (ids, tt) in pairs {
            let got = score_pair(&model, ids, tt);
            assert_eq!(got.data(), model.forward(ids, tt).data());
        }
        clear_graph();
        for (ids, tt) in pairs {
            let _ = score_pair(&model, ids, tt);
            let _ = score_pair(&fresh, ids, tt);
        }
        assert_eq!(graph_tape_len(), 0, "inference must record nothing");
        for (ids, tt) in pairs {
            let _ = fresh.forward(ids, tt);
        }
        assert!(graph_tape_len() > 0, "the unguarded control must record");
        clear_graph();
    }
}
