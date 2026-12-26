//! Inference engine — bridges banco chat handler to realizar's forward pass.
//!
//! Gated behind `#[cfg(feature = "realizar")]`. Provides:
//! - `generate_sync()` — greedy/sampled token generation for non-streaming
//! - `generate_stream()` — yields tokens one at a time for SSE

#[cfg(feature = "realizar")]
use std::collections::HashMap;
#[cfg(feature = "realizar")]
use std::sync::Arc;

#[cfg(feature = "realizar")]
use realizar::gguf::{stream_decode::TokenText, OwnedQuantizedKVCache, OwnedQuantizedModel};

/// Result of a completed generation.
#[cfg(feature = "realizar")]
pub struct GenerationResult {
    pub text: String,
    pub token_count: u32,
    pub finish_reason: String,
}

/// Sampling parameters for token generation.
#[cfg(feature = "realizar")]
#[derive(Debug, Clone)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_k: u32,
    pub max_tokens: u32,
}

#[cfg(feature = "realizar")]
impl Default for SamplingParams {
    fn default() -> Self {
        Self { temperature: 0.7, top_k: 40, max_tokens: 256 }
    }
}

/// Generate a complete response synchronously (non-streaming).
///
/// Runs the autoregressive loop: embed → forward → sample → decode.
/// Returns the full generated text plus token count and finish reason.
#[cfg(feature = "realizar")]
pub fn generate_sync(
    model: &Arc<OwnedQuantizedModel>,
    vocab: &[String],
    prompt_tokens: &[u32],
    params: &SamplingParams,
) -> Result<GenerationResult, String> {
    let mut generated_tokens: Vec<u32> = Vec::new();
    let finish_reason = generate(model, vocab, prompt_tokens, params, &mut |token| {
        generated_tokens.push(token);
    })?;
    Ok(GenerationResult {
        text: decode_tokens(vocab, &generated_tokens),
        token_count: generated_tokens.len() as u32,
        finish_reason: finish_reason.to_string(),
    })
}

/// Generate tokens one at a time for streaming.
///
/// Returns an iterator-like vec of (token_text, is_last, finish_reason): one entry per
/// token, then one with the finish reason. A token that ends inside a character has the text
/// up to that character; the next one brings it.
/// For true async streaming we'd use a channel, but this is simpler for Phase 2b.
#[cfg(feature = "realizar")]
pub fn generate_stream_tokens(
    model: &Arc<OwnedQuantizedModel>,
    vocab: &[String],
    prompt_tokens: &[u32],
    params: &SamplingParams,
) -> Result<Vec<StreamToken>, String> {
    let mut tokens = Vec::new();
    let mut text = TokenText::new(is_byte_level(vocab));
    let mut sent = 0;
    let finish_reason = generate(model, vocab, prompt_tokens, params, &mut |token| {
        match vocab.get(token as usize) {
            Some(raw) => text.push(raw),
            None => text.push(&format!("<unk:{token}>")),
        };
        let settled = text.settled_len();
        tokens.push(StreamToken {
            text: text.as_str()[sent..settled].to_string(),
            finish_reason: None,
        });
        sent = settled;
    })?;
    // A character that never got its last byte.
    let rest = text.as_str()[sent..].to_string();
    tokens.push(StreamToken { text: rest, finish_reason: Some(finish_reason.to_string()) });
    Ok(tokens)
}

/// The autoregressive loop: prefill the prompt, then sample and feed back one token at a
/// time. Calls `on_token` for each token of the reply and returns why the reply ended.
///
/// Only logits that a token is drawn from are computed: those of the last prompt token,
/// and of every generated token except the last one that fits.
#[cfg(feature = "realizar")]
fn generate(
    model: &OwnedQuantizedModel,
    vocab: &[String],
    prompt_tokens: &[u32],
    params: &SamplingParams,
    on_token: &mut dyn FnMut(u32),
) -> Result<&'static str, String> {
    if prompt_tokens.is_empty() {
        return Err("prompt_tokens must not be empty".to_string());
    }

    let config = model.config();
    let head_dim = config.hidden_dim / config.num_heads;
    let kv_dim = config.num_kv_heads * head_dim;
    let max_tokens = params.max_tokens as usize;
    let mut cache =
        OwnedQuantizedKVCache::new(config.num_layers, kv_dim, prompt_tokens.len() + max_tokens);

    let mut logits = model
        .forward_tokens_with_cache(prompt_tokens, &mut cache, 0)
        .map_err(|e| format!("forward error in the prompt: {e}"))?;
    let eos_token = find_eos_token(vocab);

    for made in 0..max_tokens {
        let next_token = sample_token(&logits, params);
        if Some(next_token) == eos_token {
            return Ok("stop");
        }
        on_token(next_token);
        if made + 1 < max_tokens {
            let pos = prompt_tokens.len() + made;
            logits = model
                .forward_single_with_cache(next_token, &mut cache, pos)
                .map_err(|e| format!("forward error at pos {pos}: {e}"))?;
        }
    }
    Ok("length")
}

/// A single token in a streaming response.
#[cfg(feature = "realizar")]
pub struct StreamToken {
    pub text: String,
    pub finish_reason: Option<String>,
}

/// Sample a token from logits using temperature + top-k.
#[cfg(feature = "realizar")]
fn sample_token(logits: &[f32], params: &SamplingParams) -> u32 {
    if params.temperature <= 0.0 || params.top_k <= 1 {
        // Greedy: argmax
        return argmax(logits);
    }

    // Simple deterministic sampling using hash of logits as pseudo-random
    // (True random would use thread_rng, but this is reproducible for testing)
    let r = (logits_hash(logits) as f32) / (u64::MAX as f32);

    // Temperature scaling and top-k filtering
    let k = (params.top_k as usize).min(logits.len());
    let scaled = || logits.iter().map(|&l| l / params.temperature).enumerate().collect::<Vec<_>>();
    let mut pairs = scaled();
    if select_top_k(&mut pairs, k) {
        let drawn = draw(&pairs[..k], r);
        if !is_tied(&pairs, k, drawn) {
            return pairs[drawn].0 as u32;
        }
        pairs = scaled();
    }

    // Among equal values the token is the one that this sort of all pairs puts there.
    pairs.sort_unstable_by(by_value_desc);
    pairs[draw(&pairs[..k], r)].0 as u32
}

/// Move the `k` largest values to the front, in descending order. The order of equal
/// values, and of the rest, is unspecified.
///
/// Returns `false`, and leaves the pairs as they are, when a sort of all pairs is
/// needed (a NaN) or costs no more (`k` is nearly all of them, or all are equal).
#[cfg(feature = "realizar")]
fn select_top_k(pairs: &mut [(usize, f32)], k: usize) -> bool {
    if k == 0
        || k >= pairs.len() - pairs.len() / 8
        || pairs.iter().all(|p| p.1 == pairs[0].1)
        || pairs.iter().any(|p| p.1.is_nan())
    {
        return false;
    }
    pairs.select_nth_unstable_by(k - 1, by_value_desc);
    pairs[..k].sort_unstable_by(by_value_desc);
    true
}

/// Whether another pair has the value at position `at` of the selected `k`.
#[cfg(feature = "realizar")]
fn is_tied(pairs: &[(usize, f32)], k: usize, at: usize) -> bool {
    let value = pairs[at].1;
    let (top_k, rest) = pairs.split_at(k);
    (at > 0 && top_k[at - 1].1 == value)
        || top_k.get(at + 1).is_some_and(|p| p.1 == value)
        || (top_k[k - 1].1 == value && rest.iter().any(|p| p.1 == value))
}

/// Softmax over the top k, then the position where the cumulative probability passes `r`.
/// It depends on the values alone, not on the order of equal ones.
#[cfg(feature = "realizar")]
fn draw(top_k: &[(usize, f32)], r: f32) -> usize {
    let max_val = top_k[0].1;
    let exps: Vec<f32> = top_k.iter().map(|(_, v)| (v - max_val).exp()).collect();
    let sum: f32 = exps.iter().sum();
    let mut cumulative = 0.0;
    for (i, e) in exps.iter().enumerate() {
        cumulative += e / sum;
        if r < cumulative {
            return i;
        }
    }
    0
}

#[cfg(feature = "realizar")]
fn by_value_desc(a: &(usize, f32), b: &(usize, f32)) -> std::cmp::Ordering {
    b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
}

/// Argmax over a logit vector.
#[cfg(feature = "realizar")]
fn argmax(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i as u32)
        .unwrap_or(0)
}

/// Decode token IDs back to text using the vocabulary, as realizar decodes a GGUF's tokens.
#[cfg(feature = "realizar")]
fn decode_tokens(vocab: &[String], tokens: &[u32]) -> String {
    let mut text = TokenText::new(is_byte_level(vocab));
    for token in tokens.iter().filter_map(|&id| vocab.get(id as usize)) {
        text.push(token);
    }
    text.as_str().to_string()
}

/// Whether the vocabulary is a GPT-2 style one, which spells each byte as one glyph: it has
/// `Ġ`, the glyph of a space. A SentencePiece vocabulary can hold that letter too, but there
/// `▁` stands for the space, which no byte-level vocabulary has.
#[cfg(feature = "realizar")]
fn is_byte_level(vocab: &[String]) -> bool {
    vocab.iter().any(|token| token == "Ġ") && !vocab.iter().any(|token| token == "▁")
}

/// Find the EOS token ID in the vocabulary.
#[cfg(feature = "realizar")]
fn find_eos_token(vocab: &[String]) -> Option<u32> {
    // Common EOS tokens across model families
    let eos_candidates = ["</s>", "<|endoftext|>", "<|end|>", "<eos>", "<|im_end|>", "<|eot_id|>"];
    for candidate in &eos_candidates {
        if let Some(pos) = vocab.iter().position(|t| t == candidate) {
            return Some(pos as u32);
        }
    }
    None
}

/// Simple hash of logits for reproducible pseudo-random sampling.
#[cfg(feature = "realizar")]
fn logits_hash(logits: &[f32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &l in logits.iter().take(64) {
        h ^= l.to_bits() as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// Encode a text prompt into token IDs using the vocabulary.
///
/// Uses greedy longest-match tokenization. For production, the GGUF vocab
/// includes merge rules that `realizar::tokenizer::BPETokenizer` handles,
/// but for Phase 2b this simple approach works for basic generation.
///
/// Builds [`token_ids`] on every call; `ModelSlot::encode_text` keeps them per model.
#[cfg(feature = "realizar")]
pub fn encode_prompt(vocab: &[String], text: &str) -> Vec<u32> {
    if text.is_empty() {
        return Vec::new();
    }
    encode_with(&token_ids(vocab), text)
}

/// The id of each token of a vocabulary; the last one when a token is there twice.
#[cfg(feature = "realizar")]
pub(super) fn token_ids(vocab: &[String]) -> HashMap<String, u32> {
    vocab.iter().enumerate().map(|(i, t)| (t.clone(), i as u32)).collect()
}

/// [`encode_prompt`] with the vocabulary's [`token_ids`].
#[cfg(feature = "realizar")]
pub(super) fn encode_with(token_to_id: &HashMap<String, u32>, text: &str) -> Vec<u32> {
    // Greedy longest-match character by character
    let chars: Vec<char> = text.chars().collect();
    let mut tokens = Vec::new();
    let mut pos = 0;

    while pos < chars.len() {
        let mut best_len = 0;
        let mut best_id = None;

        // Try decreasing lengths from current position
        let max_len = (chars.len() - pos).min(32); // Cap at 32 chars per token
        for len in (1..=max_len).rev() {
            let substr: String = chars[pos..pos + len].iter().collect();
            if let Some(&id) = token_to_id.get(substr.as_str()) {
                best_len = len;
                best_id = Some(id);
                break;
            }
        }

        if let Some(id) = best_id {
            tokens.push(id);
            pos += best_len;
        } else {
            // Unknown character — use UNK token (usually 0)
            tokens.push(0);
            pos += 1;
        }
    }

    tokens
}

/// Compute a mean-pooled embedding using pre-tokenized IDs.
///
/// Looks up each token embedding via `model.embed()`,
/// and returns the mean across all token positions. The resulting vector
/// has `hidden_dim` dimensions.
///
/// Caller should use `ModelSlot::encode_text()` for proper BPE tokenization.
#[cfg(feature = "realizar")]
pub fn embed_tokens(model: &Arc<OwnedQuantizedModel>, token_ids: &[u32]) -> Option<Vec<f32>> {
    if token_ids.is_empty() {
        return None;
    }

    // Get raw embeddings [num_tokens * hidden_dim]
    let raw = model.embed(token_ids);
    let hidden_dim = model.config().hidden_dim;
    let num_tokens = token_ids.len();

    if raw.len() != num_tokens * hidden_dim {
        return None;
    }

    // Mean pool across tokens
    let mut pooled = vec![0.0f32; hidden_dim];
    for t in 0..num_tokens {
        let offset = t * hidden_dim;
        for d in 0..hidden_dim {
            pooled[d] += raw[offset + d];
        }
    }
    let scale = 1.0 / num_tokens as f32;
    for val in &mut pooled {
        *val *= scale;
    }

    // L2 normalize
    let norm: f32 = pooled.iter().map(|v| v * v).sum::<f32>().sqrt();
    if norm > f32::EPSILON {
        for val in &mut pooled {
            *val /= norm;
        }
    }

    Some(pooled)
}

// ============================================================================
// Tests (available without inference feature)
// ============================================================================

#[cfg(test)]
#[cfg(feature = "realizar")]
mod tests {
    use super::*;

    fn test_vocab() -> Vec<String> {
        vec![
            "<unk>".to_string(),
            "</s>".to_string(),
            "Hello".to_string(),
            " world".to_string(),
            "!".to_string(),
            "The".to_string(),
            " answer".to_string(),
            " is".to_string(),
            " 42".to_string(),
        ]
    }

    #[test]
    fn test_inf_001_argmax() {
        let logits = vec![0.1, 0.5, 0.3, 0.9, 0.2];
        assert_eq!(argmax(&logits), 3);
    }

    #[test]
    fn test_inf_002_argmax_empty() {
        let logits: Vec<f32> = Vec::new();
        assert_eq!(argmax(&logits), 0);
    }

    #[test]
    fn test_inf_003_decode_tokens() {
        let vocab = test_vocab();
        let tokens = vec![2, 3, 4]; // "Hello", " world", "!"
        assert_eq!(decode_tokens(&vocab, &tokens), "Hello world!");
    }

    #[test]
    fn test_inf_004_decode_unknown_token() {
        let vocab = test_vocab();
        let tokens = vec![2, 999]; // "Hello", out-of-range
        assert_eq!(decode_tokens(&vocab, &tokens), "Hello");
    }

    #[test]
    fn test_inf_005_find_eos_token() {
        let vocab = test_vocab();
        assert_eq!(find_eos_token(&vocab), Some(1)); // "</s>" is at index 1
    }

    #[test]
    fn test_inf_006_find_eos_missing() {
        let vocab = vec!["a".to_string(), "b".to_string()];
        assert_eq!(find_eos_token(&vocab), None);
    }

    #[test]
    fn test_inf_007_sample_greedy() {
        let logits = vec![0.1, 0.5, 0.3, 0.9, 0.2];
        let params = SamplingParams { temperature: 0.0, top_k: 1, max_tokens: 10 };
        assert_eq!(sample_token(&logits, &params), 3);
    }

    #[test]
    fn test_inf_008_encode_prompt() {
        let vocab = test_vocab();
        let tokens = encode_prompt(&vocab, "Hello world!");
        // Should find "Hello", " world", "!" but space handling depends on vocab
        // At minimum, should produce non-empty output
        assert!(!tokens.is_empty());
    }

    #[test]
    fn test_inf_009_encode_empty() {
        let vocab = test_vocab();
        assert!(encode_prompt(&vocab, "").is_empty());
    }

    #[test]
    fn test_inf_010_logits_hash_deterministic() {
        let logits = vec![0.1, 0.2, 0.3];
        let h1 = logits_hash(&logits);
        let h2 = logits_hash(&logits);
        assert_eq!(h1, h2);
    }

    #[test]
    fn test_inf_011_sampling_params_default() {
        let params = SamplingParams::default();
        assert!((params.temperature - 0.7).abs() < f32::EPSILON);
        assert_eq!(params.top_k, 40);
        assert_eq!(params.max_tokens, 256);
    }

    /// `sample_token` as it was: every pair sorted to read the first `k`.
    fn sample_by_full_sort(logits: &[f32], params: &SamplingParams) -> u32 {
        let mut indexed: Vec<(usize, f32)> =
            logits.iter().map(|&l| l / params.temperature).enumerate().collect();
        let k = (params.top_k as usize).min(indexed.len());
        indexed.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let top_k = &indexed[..k];
        let max_val = top_k[0].1;
        let exps: Vec<f32> = top_k.iter().map(|(_, v)| (v - max_val).exp()).collect();
        let sum: f32 = exps.iter().sum();
        let r = (logits_hash(logits) as f32) / (u64::MAX as f32);
        let mut cumulative = 0.0;
        for (i, e) in exps.iter().enumerate() {
            cumulative += e / sum;
            if r < cumulative {
                return top_k[i].0 as u32;
            }
        }
        top_k[0].0 as u32
    }

    /// Check every position of the selected top k against a sort of all pairs. Returns how
    /// many of them held a value that occurs once, and how many a tied one.
    fn compare_with_full_sort(logits: &[f32], temperature: f32, top_k: u32) -> (usize, usize) {
        let k = (top_k as usize).min(logits.len());
        let mut full: Vec<(usize, f32)> =
            logits.iter().map(|&l| l / temperature).enumerate().collect();
        let mut top = full.clone();
        full.sort_unstable_by(by_value_desc);
        if !select_top_k(&mut top, k) {
            return (0, 0);
        }
        let mut ties = 0;
        for at in 0..k {
            let value = full[at].1;
            assert_eq!(top[at].1, value);
            let tied = (at > 0 && full[at - 1].1 == value)
                || full.get(at + 1).is_some_and(|p| p.1 == value);
            assert_eq!(is_tied(&top, k, at), tied);
            assert!(tied || top[at] == full[at]);
            ties += usize::from(tied);
        }
        (k - ties, ties)
    }

    #[test]
    fn test_inf_012_top_k_equals_a_full_sort() {
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let (mut selected, mut sorted) = (0, 0);
        let small = [2usize, 3, 39, 40, 41, 42, 100, 200].repeat(20);
        for len in small.into_iter().chain([3000]) {
            // Few distinct values force ties, many make them rare.
            for distinct in [1u64, 2, 7, 60, 300, 1 << 40] {
                for top_k in [2u32, 3, 40, 199, 1500, 2999, 5000] {
                    let logits: Vec<f32> = (0..len)
                        .map(|_| (next() % distinct) as f32 / distinct as f32 - 0.3)
                        .collect();
                    let params = SamplingParams { temperature: 0.7, top_k, max_tokens: 1 };
                    assert_eq!(
                        sample_token(&logits, &params),
                        sample_by_full_sort(&logits, &params),
                        "len {len} distinct {distinct} k {top_k}"
                    );

                    let (untied, tied) = compare_with_full_sort(&logits, params.temperature, top_k);
                    selected += untied;
                    sorted += tied;
                }
            }
        }
        assert!(selected > 1000 && sorted > 1000, "selected {selected}, sorted {sorted}");
    }

    #[test]
    fn test_inf_013_a_value_whose_order_is_not_unique_is_tied() {
        let pairs = |v: &[f32]| v.iter().copied().enumerate().collect::<Vec<_>>();
        let tied = |v: &[f32], k: usize| {
            let mut pairs = pairs(v);
            assert!(select_top_k(&mut pairs, k));
            (0..k).map(|at| is_tied(&pairs, k, at)).collect::<Vec<_>>()
        };
        assert_eq!(tied(&[1.0, 3.0, 2.0, 0.0], 2), [false, false]);
        // Ties below the cut do not matter; at the cut or above it they do.
        assert_eq!(tied(&[1.0, 3.0, 2.0, 1.0], 2), [false, false]);
        assert_eq!(tied(&[2.0, 3.0, 2.0, 1.0], 2), [false, true]);
        assert_eq!(tied(&[3.0, 3.0, 2.0, 1.0], 2), [true, true]);
        assert_eq!(tied(&[2.0, 3.0, 3.0, 1.0], 3), [true, true, false]);
        assert_eq!(tied(&[0.0, 1.0, -0.0], 2), [false, true]);
        // Nothing to gain, or no order at all: left to the sort of all pairs.
        assert!(!select_top_k(&mut pairs(&[f32::NAN, 3.0, 2.0, 1.0]), 2));
        assert!(!select_top_k(&mut pairs(&[3.0, 3.0, 3.0, 3.0]), 2));
        assert!(!select_top_k(&mut pairs(&[1.0, 2.0]), 2));
        assert!(!select_top_k(&mut pairs(&[2.0, 1.0]), 2));
        assert!(!select_top_k(&mut pairs(&[]), 0));
    }

    #[test]
    fn test_inf_014_special_and_sorted_logits_equal_a_full_sort() {
        let ramp = |f: &dyn Fn(usize) -> f32| (0..500).map(f).collect::<Vec<f32>>();
        let cases = [
            ramp(&|i| i as f32),
            ramp(&|i| -(i as f32)),
            ramp(&|i| (i / 3) as f32 * 1e-3),
            ramp(&|_| 1.5),
            ramp(&|i| if i % 2 == 0 { 0.0 } else { -0.0 }),
            ramp(&|i| if i % 50 == 7 { i as f32 * 1e-3 } else { f32::NEG_INFINITY }),
            ramp(&|i| if i % 50 == 7 { f32::INFINITY } else { (i * 37 % 500) as f32 }),
            ramp(&|_| f32::NAN),
        ];
        for (n, logits) in cases.iter().enumerate() {
            for top_k in [2u32, 40, 250, 499, 500, u32::MAX] {
                let params = SamplingParams { temperature: 0.7, top_k, max_tokens: 1 };
                assert_eq!(
                    sample_token(logits, &params),
                    sample_by_full_sort(logits, &params),
                    "case {n} k {top_k}"
                );
            }
        }
    }

    /// GPT-2's table, as its authors build it: printable bytes stand for themselves, the
    /// others take U+0100 and up in turn.
    fn gpt2_glyphs() -> Vec<String> {
        let mut others = 0x100..;
        (0u8..=255)
            .map(|b| match b {
                b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF => char::from(b).to_string(),
                _ => others.next().and_then(char::from_u32).expect("a glyph").to_string(),
            })
            .collect()
    }

    /// Every byte from 0x7F up decoded wrongly: `é` came out as `Ã©`.
    #[test]
    fn falsify_bpe_decode_004_every_byte_comes_back() {
        let mut vocab = gpt2_glyphs();
        vocab.push("</s>".to_string());
        for text in ["é中", "naïve café 中文 💩 \u{7f}\u{80}\u{ad}\r\n", "plain text\n"] {
            let tokens: Vec<u32> = text.bytes().map(u32::from).collect();
            assert_eq!(decode_tokens(&vocab, &tokens), text);
        }
        // Each byte that is a whole character, and each two-byte one.
        for c in (0..0x800).filter_map(char::from_u32) {
            let text = c.to_string();
            let tokens: Vec<u32> = text.bytes().map(u32::from).collect();
            assert_eq!(decode_tokens(&vocab, &tokens), text);
        }
        assert_eq!(decode_tokens(&vocab, &[0xC3]), "\u{FFFD}");
    }

    #[test]
    fn test_inf_015_a_sentencepiece_vocabulary_is_text() {
        let vocab: Vec<String> =
            ["▁", "▁zażółć", "Ġ", "<0xC3>", "<0xA9>", "ł"].map(String::from).to_vec();
        assert_eq!(decode_tokens(&vocab, &[1, 0, 5, 2, 3, 4]), " zażółć łĠé");
    }

    /// One layer of pseudo-random Q4_K weights over a byte-level vocabulary.
    fn small_model(vocab_size: usize) -> Arc<OwnedQuantizedModel> {
        use realizar::gguf::{
            ArchConstraints, GGUFConfig, OwnedQKVWeights, OwnedQuantizedLayer, OwnedQuantizedTensor,
        };
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let token_embedding: Vec<f32> =
            (0..vocab_size * 256).map(|_| (next() % 2001) as f32 / 1000.0 - 1.0).collect();
        let mut weight = |in_dim: usize, out_dim: usize| {
            let mut data = vec![0u8; in_dim.div_ceil(256) * out_dim * 144];
            for block in data.chunks_exact_mut(144) {
                block.iter_mut().for_each(|b| *b = next() as u8);
                // Scale and minimum: small positive halves.
                block[1] = 0x10 | (block[1] & 3);
                block[3] = 0x10 | (block[3] & 3);
            }
            OwnedQuantizedTensor { data, in_dim, out_dim, qtype: realizar::gguf::GGUF_TYPE_Q4_K }
        };
        let layer = OwnedQuantizedLayer {
            post_attn_norm_weight: None,
            post_ffw_norm_weight: None,
            attn_norm_weight: vec![1.0; 256],
            attn_norm_bias: None,
            qkv_weight: OwnedQKVWeights::Fused(weight(256, 512)),
            qkv_bias: None,
            attn_output_weight: weight(256, 256),
            attn_output_bias: None,
            ffn_up_weight: weight(256, 512),
            ffn_up_bias: None,
            ffn_down_weight: weight(512, 256),
            ffn_down_bias: None,
            ffn_gate_weight: Some(weight(256, 512)),
            ffn_gate_bias: None,
            ffn_norm_weight: Some(vec![1.0; 256]),
            ffn_norm_bias: None,
            attn_q_norm_weight: None,
            attn_k_norm_weight: None,
        };
        let config = GGUFConfig {
            architecture: "llama".to_string(),
            constraints: ArchConstraints::from_architecture("llama"),
            hidden_dim: 256,
            num_layers: 1,
            num_heads: 4,
            num_kv_heads: 2,
            vocab_size,
            intermediate_dim: 512,
            context_length: 1024,
            rope_theta: 10000.0,
            eps: 1e-5,
            rope_type: 0,
            explicit_head_dim: None,
            query_pre_attn_scalar: None,
            bos_token_id: None,
            eos_token_id: None,
        };
        Arc::new(OwnedQuantizedModel::new_for_test(
            config,
            token_embedding,
            vec![layer],
            vec![1.0; 256],
            None,
            weight(256, vocab_size),
            None,
        ))
    }

    /// The loop [`generate`] replaced: every prompt token and every generated one through the
    /// whole model, LM head included.
    fn generate_with_every_logit(
        model: &OwnedQuantizedModel,
        vocab: &[String],
        prompt: &[u32],
        params: &SamplingParams,
    ) -> (Vec<u32>, &'static str) {
        let mut cache =
            OwnedQuantizedKVCache::new(1, 128, prompt.len() + params.max_tokens as usize);
        let mut logits = Vec::new();
        for (pos, &token) in prompt.iter().enumerate() {
            logits = model.forward_single_with_cache(token, &mut cache, pos).expect("forward");
        }
        let mut tokens = Vec::new();
        for _ in 0..params.max_tokens {
            let next = sample_token(&logits, params);
            if Some(next) == find_eos_token(vocab) {
                return (tokens, "stop");
            }
            let pos = prompt.len() + tokens.len();
            tokens.push(next);
            logits = model.forward_single_with_cache(next, &mut cache, pos).expect("forward");
        }
        (tokens, "length")
    }

    #[test]
    fn falsify_kce_007_generation_equals_the_loop_that_computed_every_logit() {
        let mut vocab = gpt2_glyphs();
        vocab.push("</s>".to_string());
        let model = small_model(vocab.len());
        let (mut stops, mut lengths, mut unfinished) = (0, 0, 0);
        for case in 0..60u32 {
            let prompt: Vec<u32> = (0..=case % 9).map(|i| (case * 37 + i * 101) % 257).collect();
            let params = SamplingParams {
                temperature: if case % 3 == 0 { 0.0 } else { 1.5 },
                top_k: 200,
                max_tokens: case % 7 * 6,
            };
            let (tokens, reason) = generate_with_every_logit(&model, &vocab, &prompt, &params);

            let whole = generate_sync(&model, &vocab, &prompt, &params).expect("generate");
            assert_eq!(whole.token_count as usize, tokens.len());
            assert_eq!(whole.finish_reason, reason);
            assert_eq!(whole.text, decode_tokens(&vocab, &tokens));

            let stream =
                generate_stream_tokens(&model, &vocab, &prompt, &params).expect("generate");
            assert_eq!(stream.len(), tokens.len() + 1, "one frame per token, one to finish");
            let (last, frames) = stream.split_last().expect("a last frame");
            assert_eq!(last.finish_reason.as_deref(), Some(reason));
            assert!(frames.iter().all(|f| f.finish_reason.is_none()));
            let text: String = stream.iter().map(|f| f.text.as_str()).collect();
            assert_eq!(text, whole.text);

            unfinished += usize::from(!last.text.is_empty());
            stops += usize::from(reason == "stop");
            lengths += usize::from(reason == "length" && !tokens.is_empty());
        }
        assert!(lengths > 10 && unfinished > 0, "{stops} {lengths} {unfinished}");
        let params = SamplingParams::default();
        assert!(generate_sync(&model, &vocab, &[], &params).is_err());
    }
}
