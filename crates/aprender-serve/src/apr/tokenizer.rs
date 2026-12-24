//! BPE Tokenizer for APR models (PMAT-802)
//!
//! Byte Pair Encoding tokenizer supporting APR v2 format models.
//!
//! ## Tokenizer Types
//!
//! - `BpeTokenizer`: Full tokenizer with encode/decode, requires tokenizer.json
//! - `SimpleTokenizer`: Decode-only tokenizer using embedded vocabulary (GH-156)
//!
//! For APR models, prefer `SimpleTokenizer` via `AprV2Model::load_embedded_tokenizer()`
//! as it uses the vocabulary embedded in the .apr file - no sibling files needed.

use super::bpe_merge_sweep::merge_segments;
use super::AprV2Model;
use std::collections::HashMap;

// ============================================================================
// SimpleTokenizer (GH-156): Decode-only tokenizer from embedded APR vocabulary
// ============================================================================

/// Simple decode-only tokenizer for APR models with embedded vocabulary.
///
/// Unlike `BpeTokenizer`, this doesn't require tokenizer.json - it uses
/// the vocabulary embedded directly in the APR file's metadata section.
///
/// # Example
///
/// ```rust,ignore
/// let model = AprV2Model::load("model.apr")?;
/// if let Some(tokenizer) = model.load_embedded_tokenizer() {
///     let text = tokenizer.decode(&[1, 2, 3]);
/// }
/// ```
#[derive(Debug, Clone)]
pub struct SimpleTokenizer {
    /// Vocabulary: index = token ID, value = token string
    pub id_to_token: Vec<String>,
    /// Beginning-of-sequence token ID (optional)
    pub bos_token_id: Option<u32>,
    /// End-of-sequence token ID (optional)
    pub eos_token_id: Option<u32>,
}

impl SimpleTokenizer {
    /// Create a new simple tokenizer from vocabulary
    #[must_use]
    pub fn new(vocab: Vec<String>, bos_id: Option<u32>, eos_id: Option<u32>) -> Self {
        Self {
            id_to_token: vocab,
            bos_token_id: bos_id,
            eos_token_id: eos_id,
        }
    }

    /// Decode token IDs to text
    ///
    /// Handles byte-level BPE encoding (Ġ = space prefix, Ċ = newline, etc.)
    #[must_use]
    pub fn decode(&self, token_ids: &[u32]) -> String {
        AprV2Model::decode_tokens(&self.id_to_token, token_ids)
    }

    /// Get vocabulary size
    #[must_use]
    pub fn vocab_size(&self) -> usize {
        self.id_to_token.len()
    }

    /// Check if token ID is end-of-sequence
    #[must_use]
    pub fn is_eos(&self, token_id: u32) -> bool {
        self.eos_token_id.is_some_and(|eos| token_id == eos)
    }

    /// Check if token ID is beginning-of-sequence
    #[must_use]
    pub fn is_bos(&self, token_id: u32) -> bool {
        self.bos_token_id.is_some_and(|bos| token_id == bos)
    }
}

// ============================================================================
// BpeTokenizer: Full encode/decode from tokenizer.json
// ============================================================================

/// BPE Tokenizer for encoding and decoding text
#[derive(Debug, Clone)]
pub struct BpeTokenizer {
    /// Token string to ID mapping
    pub token_to_id: HashMap<String, u32>,
    /// ID to token string mapping (index = ID)
    pub id_to_token: Vec<String>,
    /// BPE merge rules (first, second) pairs
    pub merge_rules: Vec<(String, String)>,
    /// Beginning-of-sequence token ID
    pub bos_id: Option<u32>,
    /// End-of-sequence token ID
    pub eos_id: Option<u32>,
    /// Special tokens (e.g., <|im_start|>, <|im_end|>) - GH-189 fix
    /// These are tokenized atomically, not split by BPE
    pub special_tokens: HashMap<String, u32>,
}

impl BpeTokenizer {
    /// Encode text to token IDs
    pub fn encode(&self, text: &str) -> Vec<u32> {
        // GH-189: Use special_tokens for atomic tokenization of chat markers
        bpe_encode(
            text,
            &self.token_to_id,
            &self.merge_rules,
            &self.special_tokens,
        )
    }

    /// Decode token IDs to text
    pub fn decode(&self, token_ids: &[u32]) -> String {
        AprV2Model::decode_tokens(&self.id_to_token, token_ids)
    }
}

/// Byte-level BPE encoding with special token support (F-REGR-231 fix)
///
/// Special tokens (like `<|im_start|>`, `<|im_end|>`) are handled atomically
/// and not split by BPE. This is critical for chat template markers.
pub(crate) fn bpe_encode(
    text: &str,
    vocab: &HashMap<String, u32>,
    merges: &[(String, String)],
    special_tokens: &HashMap<String, u32>,
) -> Vec<u32> {
    // F-REGR-231: Split text by special tokens first so that multi-char
    // sequences like <|im_start|> are preserved as single tokens
    let segments = split_by_special_tokens(text, special_tokens);

    // One pass over the merge rules serves every regular segment, so a chat prompt does not
    // pay for the rule table once per turn.
    let mut glyphs = String::with_capacity(text.len());
    let mut spans = Vec::new();
    for segment in &segments {
        if let TextSegment::Regular(s) = segment {
            let start = glyphs.len();
            for c in s.chars() {
                char_to_bpe_tokens(c, &mut glyphs);
            }
            spans.push(start..glyphs.len());
        }
    }
    let mut merged = merge_segments(&glyphs, &spans, merges).into_iter();

    let mut result = Vec::new();
    for segment in segments {
        match segment {
            TextSegment::Special(id) => {
                result.push(id);
            },
            TextSegment::Regular(_) => {
                let tokens = merged.next().unwrap_or_default();
                result.extend(bpe_encode_segment(&tokens, vocab));
            },
        }
    }
    result
}

/// Segment type for special token handling
pub(crate) enum TextSegment {
    Special(u32),
    Regular(String),
}

/// Split text by special tokens, preserving order
/// Try to match a special token at the start of remaining text
///
/// Returns (token_id, bytes_consumed) if matched.
fn try_match_special_at_start<'a>(
    remaining: &str,
    sorted_tokens: &[(&'a String, &'a u32)],
) -> Option<(u32, usize)> {
    for (token_str, &token_id) in sorted_tokens {
        if remaining.starts_with(token_str.as_str()) {
            return Some((token_id, token_str.len()));
        }
    }
    None
}

/// Find the byte position of the earliest special token in remaining text
fn find_earliest_special_pos(remaining: &str, sorted_tokens: &[(&String, &u32)]) -> usize {
    let mut earliest = remaining.len();
    for (token_str, _) in sorted_tokens {
        if let Some(pos) = remaining.find(token_str.as_str()) {
            earliest = earliest.min(pos);
        }
    }
    earliest
}

pub(crate) fn split_by_special_tokens(
    text: &str,
    special_tokens: &HashMap<String, u32>,
) -> Vec<TextSegment> {
    if special_tokens.is_empty() {
        return vec![TextSegment::Regular(text.to_string())];
    }

    let mut sorted_tokens: Vec<(&String, &u32)> = special_tokens.iter().collect();
    sorted_tokens.sort_by_key(|b| std::cmp::Reverse(b.0.len()));

    let mut segments = Vec::new();
    let mut remaining = text;

    while !remaining.is_empty() {
        if let Some((token_id, consumed)) = try_match_special_at_start(remaining, &sorted_tokens) {
            segments.push(TextSegment::Special(token_id));
            remaining = &remaining[consumed..];
        } else {
            let next_pos = find_earliest_special_pos(remaining, &sorted_tokens);
            if next_pos > 0 {
                segments.push(TextSegment::Regular(remaining[..next_pos].to_string()));
                remaining = &remaining[next_pos..];
            }
        }
    }

    segments
}

/// Append a character's byte-level BPE glyphs (GPT-2/Qwen style): one glyph PER UTF-8 BYTE.
///
/// PMAT-855: maps EACH of the char's UTF-8 bytes through the canonical `bytes_to_unicode` map
/// of [`byte_to_bpe_char`]. The prior body short-circuited every ASCII char to `c.to_string()`
/// — correct only for printable ASCII — and, worse, for non-ASCII chars iterated `s.chars()`
/// (the original single char) and cast it to `u8`, truncating a multi-byte codepoint to one
/// wrong byte instead of mapping its real UTF-8 bytes. Every glyph is its own initial token in
/// [`merge_segments`], so `é` (0xC3,0xA9) starts as `[Ã, ©]` and `中` (0xE4,0xB8,0xAD) as
/// `[ä, ¸, Ń]`, matching the HF vocab glyphs and letting merges run.
fn char_to_bpe_tokens(c: char, glyphs: &mut String) {
    let mut buf = [0u8; 4];
    glyphs.extend(
        c.encode_utf8(&mut buf)
            .bytes()
            .map(crate::gguf::utils::gpt2_byte_to_unicode),
    );
}

/// The ids of one regular segment's merged tokens; a token the vocabulary lacks is dropped.
fn bpe_encode_segment<'v>(
    tokens: &'v [&str],
    vocab: &'v HashMap<String, u32>,
) -> impl Iterator<Item = u32> + 'v {
    tokens.iter().filter_map(|&t| vocab.get(t).copied())
}

/// Convert a raw byte to its GPT-2/Qwen byte-level BPE character.
///
/// PMAT-855: the HuggingFace merge path (`BpeTokenizer::encode`) loads a vocab keyed on the
/// GPT-2 `bytes_to_unicode` glyphs (0xC3 → 'Ã', 0xA9 → '©', space → 'Ġ', '\n' → 'Ċ'), so EVERY
/// byte must map to its canonical glyph — the exact inverse of `gpt2_unicode_to_byte` (the
/// PMAT-837 decode helper). The prior body returned the SentencePiece/GGUF byte-fallback form
/// `<0xNN>` for bytes >= 0x80; those strings never exist in a GPT-2/Qwen vocab, so every accented
/// /CJK/emoji/smart-quote char was silently dropped by the `vocab.get` filter in
/// `bpe_encode_segment`, vanishing from the prompt before it reached the model. The `<0xNN>` form
/// belongs ONLY on the GGUF greedy byte-fallback path (`BPETokenizer::encode`), not here.
pub fn byte_to_bpe_char(b: u8) -> String {
    crate::gguf::utils::gpt2_byte_to_unicode(b).to_string()
}

include!("tokenizer_tests.rs");
