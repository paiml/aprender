#[allow(clippy::wildcard_imports)]
use super::*;
use crate::error::{AprenderError, Result};
use serde::Deserialize;
use std::collections::HashMap;

// ============================================================================
// Merge Format Compatibility (Qwen2 string vs Qwen3 array)
// ============================================================================

/// Deserialize BPE merges from either string or array format.
///
/// HuggingFace tokenizer.json uses two merge formats across model generations:
/// - **String format** (Qwen2, GPT-2, LLaMA): `"Ġ Ġ"` — space-separated pair
/// - **Array format** (Qwen3, newer models): `["Ġ", "Ġ"]` — 2-element array
///
/// This deserializer normalizes both to `"first second"` string format.
fn deserialize_merges<'de, D>(deserializer: D) -> std::result::Result<Vec<String>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    use serde::de::{self, SeqAccess, Visitor};
    use std::fmt;

    struct MergesVisitor;

    impl<'de> Visitor<'de> for MergesVisitor {
        type Value = Vec<String>;

        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str("a list of merge rules (strings or 2-element arrays)")
        }

        fn visit_seq<A>(self, mut seq: A) -> std::result::Result<Vec<String>, A::Error>
        where
            A: SeqAccess<'de>,
        {
            let mut merges = Vec::with_capacity(seq.size_hint().unwrap_or(0));

            while let Some(element) = seq.next_element::<MergeEntry>()? {
                match element {
                    MergeEntry::String(s) => merges.push(s),
                    MergeEntry::Array(pair) => {
                        if pair.len() == 2 {
                            merges.push(format!("{} {}", pair[0], pair[1]));
                        } else {
                            return Err(de::Error::custom(format!(
                                "merge array must have exactly 2 elements, got {}",
                                pair.len()
                            )));
                        }
                    }
                }
            }

            Ok(merges)
        }
    }

    /// A single merge entry: either `"a b"` or `["a", "b"]`.
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum MergeEntry {
        String(String),
        Array(Vec<String>),
    }

    deserializer.deserialize_seq(MergesVisitor)
}

impl Qwen2BpeTokenizer {
    // Source of truth: SpecialTokens::qwen2() from special-tokens-registry-v1.yaml
    /// Special token: <|`im_start`|>
    pub const IM_START_ID: u32 = crate::demo::SpecialTokens::qwen2().im_start_id;
    /// Special token: <|`im_end`|>
    pub const IM_END_ID: u32 = crate::demo::SpecialTokens::qwen2().im_end_id;
    /// Special token: <|endoftext|>
    pub const ENDOFTEXT_ID: u32 = crate::demo::SpecialTokens::qwen2().bos_id;

    /// Create a new Qwen2 tokenizer.
    #[must_use]
    pub fn new() -> Self {
        let config = BpeConfig::qwen2();
        let mut base = BpeTokenizer::new(config);

        // Add Qwen2 special tokens
        base.add_special_token("<|endoftext|>", Self::ENDOFTEXT_ID);
        base.add_special_token("<|im_start|>", Self::IM_START_ID);
        base.add_special_token("<|im_end|>", Self::IM_END_ID);

        // Add basic byte vocabulary (will be replaced when loading from file)
        for i in 0..=255u8 {
            if let Some(&c) = base.byte_encoder.get(&i) {
                let token = c.to_string();
                let id = u32::from(i);
                base.vocab.insert(token.clone(), id);
                base.id_to_token.insert(id, token);
            }
        }

        Self {
            base,
            im_start_id: Self::IM_START_ID,
            im_end_id: Self::IM_END_ID,
            endoftext_id: Self::ENDOFTEXT_ID,
        }
    }

    /// Check if token is EOS (end of sequence).
    #[must_use]
    pub fn is_eos(&self, token_id: u32) -> bool {
        token_id == self.im_end_id || token_id == self.endoftext_id
    }

    /// Check if token is BOS (beginning of sequence).
    #[must_use]
    pub fn is_bos(&self, token_id: u32) -> bool {
        token_id == self.im_start_id
    }

    /// Get vocabulary size.
    #[must_use]
    pub fn vocab_size(&self) -> usize {
        crate::demo::Qwen2Config::VOCAB_SIZE
    }

    /// Encode text to token IDs.
    #[must_use]
    pub fn encode(&self, text: &str) -> Vec<u32> {
        contract_pre_encode!();
        contract_pre_roundtrip_encoding!();
        contract_pre_tokenizer_consistency!();
        let result = self.base.encode(text);
        contract_post_tokenizer_consistency!(&result);
        result
    }

    /// Decode token IDs to text.
    #[must_use]
    pub fn decode(&self, ids: &[u32]) -> String {
        self.base.decode(ids)
    }

    /// Format a chat message with Qwen2 template.
    ///
    /// Format: `<|im_start|>role\nmessage<|im_end|>\n`
    #[must_use]
    pub fn format_chat(&self, role: &str, content: &str) -> String {
        format!("<|im_start|>{role}\n{content}<|im_end|>\n")
    }

    /// Format a complete chat conversation.
    ///
    /// # Arguments
    /// * `messages` - List of (role, content) pairs
    ///
    /// # Returns
    /// Formatted conversation string with chat template applied.
    #[must_use]
    pub fn format_conversation(&self, messages: &[(&str, &str)]) -> String {
        let mut result = String::new();
        for (role, content) in messages {
            result.push_str(&self.format_chat(role, content));
        }
        // Add assistant prefix for generation
        result.push_str("<|im_start|>assistant\n");
        result
    }

    /// Get the `im_start` token ID.
    #[must_use]
    pub fn im_start_id(&self) -> u32 {
        self.im_start_id
    }

    /// Get the `im_end` token ID.
    #[must_use]
    pub fn im_end_id(&self) -> u32 {
        self.im_end_id
    }

    /// Load tokenizer from tokenizer.json file path.
    ///
    /// # Arguments
    /// * `path` - Path to tokenizer.json file
    ///
    /// # Returns
    /// Loaded Qwen2 tokenizer with full vocabulary
    ///
    /// # Errors
    /// Returns error if file cannot be read or parsed.
    pub fn from_file<P: AsRef<std::path::Path>>(path: P) -> Result<Self> {
        let json =
            std::fs::read_to_string(path.as_ref()).map_err(|e| AprenderError::FormatError {
                message: format!("Failed to read tokenizer file: {e}"),
            })?;
        Self::from_json(&json)
    }

    /// Load tokenizer from JSON string.
    ///
    /// # Arguments
    /// * `json` - JSON string containing `HuggingFace` tokenizer format
    ///
    /// # Returns
    /// Loaded Qwen2 tokenizer with full vocabulary
    ///
    /// # Errors
    /// Returns error if JSON parsing fails.
    /// Build from vocabulary and merges already in memory — an `.apr`'s embedded
    /// tokenizer, without a sibling `tokenizer.json` on disk.
    ///
    /// The special-token ids are derived from the vocabulary exactly as
    /// [`Self::from_json`] does, so an embedded tokenizer and a sibling one that
    /// carry the same vocabulary produce the same ids.
    ///
    /// # Errors
    /// Returns an error when the vocabulary is empty.
    pub fn from_vocab_merges_data(vocab: &[String], merges: &[(String, String)]) -> Result<Self> {
        let base = load_from_vocab_merges(vocab, merges)?;
        Ok(Self::with_special_ids_from(base))
    }

    /// The special-token derivation shared by every constructor: read the three
    /// chat ids out of the vocabulary, falling back to the compiled-in defaults.
    /// Factored so a second constructor cannot drift from the first.
    fn with_special_ids_from(base: BpeTokenizer) -> Self {
        let im_start_id = base
            .vocab
            .get("<|im_start|>")
            .copied()
            .unwrap_or(Self::IM_START_ID);
        let im_end_id = base
            .vocab
            .get("<|im_end|>")
            .copied()
            .unwrap_or(Self::IM_END_ID);
        let endoftext_id = base
            .vocab
            .get("<|endoftext|>")
            .copied()
            .unwrap_or(Self::ENDOFTEXT_ID);
        Self {
            base,
            im_start_id,
            im_end_id,
            endoftext_id,
        }
    }

    pub fn from_json(json: &str) -> Result<Self> {
        let base = load_from_json(json)?;

        // Find special token IDs from the loaded vocabulary
        let im_start_id = base
            .vocab
            .get("<|im_start|>")
            .copied()
            .unwrap_or(Self::IM_START_ID);
        let im_end_id = base
            .vocab
            .get("<|im_end|>")
            .copied()
            .unwrap_or(Self::IM_END_ID);
        let endoftext_id = base
            .vocab
            .get("<|endoftext|>")
            .copied()
            .unwrap_or(Self::ENDOFTEXT_ID);

        Ok(Self {
            base,
            im_start_id,
            im_end_id,
            endoftext_id,
        })
    }
}

impl Default for Qwen2BpeTokenizer {
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
// Utility Functions
// ============================================================================

/// Create byte to Unicode character mapping.
///
/// GPT-2 uses a specific mapping to avoid issues with certain bytes.
#[must_use]
pub fn bytes_to_unicode() -> (HashMap<u8, char>, HashMap<char, u8>) {
    let mut encoder = HashMap::new();
    let mut decoder = HashMap::new();

    // Printable ASCII + Latin-1 supplement
    let mut n = 0u32;
    for b in 0..=255u8 {
        // Printable characters map to themselves
        let c = if (b'!'..=b'~').contains(&b)
            || (b'\xa1'..=b'\xac').contains(&b)
            || (b'\xae'..=b'\xff').contains(&b)
        {
            char::from(b)
        } else {
            // Non-printable map to Unicode offset
            let c = char::from_u32(256 + n).unwrap_or('?');
            n += 1;
            c
        };

        encoder.insert(b, c);
        decoder.insert(c, b);
    }

    (encoder, decoder)
}

// ============================================================================
// HuggingFace tokenizer.json Parsing Structures
// ============================================================================

/// `HuggingFace` tokenizer.json root structure.
#[derive(Debug, Deserialize)]
struct HfTokenizerJson {
    model: HfModel,
    #[serde(default)]
    added_tokens: Vec<HfAddedToken>,
}

/// BPE model section in tokenizer.json.
///
/// Supports both string-format merges (`"Ġ Ġ"`, Qwen2/GPT-2/LLaMA) and
/// array-format merges (`["Ġ", "Ġ"]`, Qwen3/newer HF models).
#[derive(Debug, Deserialize)]
struct HfModel {
    vocab: HashMap<String, u32>,
    #[serde(deserialize_with = "deserialize_merges")]
    merges: Vec<String>,
}

/// Added token entry.
#[derive(Debug, Deserialize)]
struct HfAddedToken {
    id: u32,
    content: String,
    #[serde(default)]
    special: bool,
}

/// Load tokenizer from `HuggingFace` tokenizer.json format.
///
/// Uses the optimized loading path (GH-378): pre-sized HashMaps, owned-string
/// moves, and fast merge loading. Applies to all vocab sizes via
/// `config_from_vocab_size` dispatch (Qwen2, Whisper, GPT-2, LLaMA).
///
/// # Arguments
/// * `json` - JSON string of tokenizer configuration
///
/// # Returns
/// Loaded tokenizer with vocabulary and merge rules
///
/// # Errors
/// Returns error if parsing fails.
pub fn load_from_json(json: &str) -> Result<BpeTokenizer> {
    if json.is_empty() {
        return Err(AprenderError::FormatError {
            message: "Empty tokenizer JSON".to_string(),
        });
    }

    let hf_tokenizer: HfTokenizerJson =
        serde_json::from_str(json).map_err(|e| AprenderError::FormatError {
            message: format!("Failed to parse tokenizer JSON: {e}"),
        })?;

    let vocab_size = hf_tokenizer.model.vocab.len();
    let merge_count = hf_tokenizer.model.merges.len();
    let config = config_from_vocab_size(vocab_size);

    // Pre-size all HashMaps to avoid rehashing (151K entries = ~15 rehash cycles avoided)
    let mut tokenizer = BpeTokenizer::with_capacity(config, vocab_size, merge_count);

    // Move vocab strings (saves 150K String clones vs borrow+clone)
    load_vocab_owned(&mut tokenizer, hf_tokenizer.model.vocab);

    // Process merges with split_once + owned strings (saves 150K Vec + String allocations)
    load_merges_fast(&mut tokenizer, hf_tokenizer.model.merges);

    load_added_tokens(&mut tokenizer, &hf_tokenizer.added_tokens);

    Ok(tokenizer)
}

/// Determine BPE config based on vocabulary size.
fn config_from_vocab_size(vocab_size: usize) -> BpeConfig {
    if vocab_size > 150_000 {
        BpeConfig::qwen2()
    } else if vocab_size > 50_000 {
        BpeConfig::whisper()
    } else if vocab_size > 40_000 {
        BpeConfig::gpt2()
    } else {
        BpeConfig::llama()
    }
}

/// Load vocabulary entries into a tokenizer (borrow path, used by `load_from_files`).
fn load_vocab_into(tokenizer: &mut BpeTokenizer, vocab: &HashMap<String, u32>) {
    for (token, id) in vocab {
        tokenizer.vocab.insert(token.clone(), *id);
        tokenizer.id_to_token.insert(*id, token.clone());
    }
}

/// Load vocabulary by consuming the deserialized HashMap.
///
/// Moves each String into `vocab` (zero-copy) and clones once for `id_to_token`.
/// Saves 150K String allocations vs the borrow path on Qwen2-scale vocabs.
fn load_vocab_owned(tokenizer: &mut BpeTokenizer, vocab: HashMap<String, u32>) {
    for (token, id) in vocab {
        tokenizer.id_to_token.insert(id, token.clone());
        tokenizer.vocab.insert(token, id); // move, not clone
    }
}

/// Load merge rules by consuming the deserialized Vec.
///
/// Uses `split_once` (no Vec allocation) and `add_merge_owned` (moves strings
/// instead of cloning). Saves ~300K String + 150K Vec allocations on Qwen2.
fn load_merges_fast(tokenizer: &mut BpeTokenizer, merges: Vec<String>) {
    for merge_str in merges {
        if let Some((first, second)) = merge_str.split_once(' ') {
            tokenizer.add_merge_owned(first.to_string(), second.to_string());
        }
    }
}

/// Load added tokens (special and regular) into a tokenizer.
fn load_added_tokens(tokenizer: &mut BpeTokenizer, added_tokens: &[HfAddedToken]) {
    for added in added_tokens {
        if added.special {
            tokenizer.add_special_token(&added.content, added.id);
        } else {
            tokenizer.vocab.insert(added.content.clone(), added.id);
            tokenizer
                .id_to_token
                .insert(added.id, added.content.clone());
        }
    }
}

/// Load tokenizer from vocab.json and merges.txt files.
///
/// # Arguments
/// * `vocab_json` - JSON string of vocabulary mapping (token -> id)
/// * `merges_txt` - Text file with merge rules (one "pair1 pair2" per line)
///
/// # Returns
/// Loaded tokenizer
///
/// # Errors
/// Returns error if parsing fails.
pub fn load_from_files(vocab_json: &str, merges_txt: &str) -> Result<BpeTokenizer> {
    if vocab_json.is_empty() {
        return Err(AprenderError::FormatError {
            message: "Empty vocabulary JSON".to_string(),
        });
    }

    let vocab: HashMap<String, u32> =
        serde_json::from_str(vocab_json).map_err(|e| AprenderError::FormatError {
            message: format!("Failed to parse vocabulary JSON: {e}"),
        })?;

    let config = config_from_vocab_size(vocab.len());
    let mut tokenizer = BpeTokenizer::new(config);

    load_vocab_into(&mut tokenizer, &vocab);
    load_merges_from_text(&mut tokenizer, merges_txt);

    Ok(tokenizer)
}

/// Build a tokenizer from vocabulary and merges ALREADY IN MEMORY.
///
/// `vocab[i]` is the token with id `i` — the layout an `.apr` embeds under
/// `tokenizer.vocabulary`, and the layout GGUF uses. `merges` is the ordered
/// merge table from `tokenizer.merges`.
///
/// WHY THIS EXISTS. `load_from_files` takes the two TEXT forms (`vocab.json`,
/// `merges.txt`), so every caller holding structured data had to serialise it back
/// to text to use the parser — or, as `apr chat` did, give up and report "no
/// tokenizer found" for a model that carries one. An `.apr` with vocab and merges
/// IS a complete tokenizer, and this is where the codebase says so once.
///
/// It reuses `load_from_files`'s own primitives — `config_from_vocab_size`,
/// `load_vocab_into`, `add_merge` — rather than round-tripping through JSON, so
/// there is one parser and not two.
///
/// # Errors
/// Returns an error when `vocab` is empty: a tokenizer with no vocabulary would
/// encode every input to the unknown token, which is worse than refusing.
pub fn load_from_vocab_merges(
    vocab: &[String],
    merges: &[(String, String)],
) -> Result<BpeTokenizer> {
    if vocab.is_empty() {
        return Err(AprenderError::FormatError {
            message: "Empty embedded vocabulary".to_string(),
        });
    }
    let config = config_from_vocab_size(vocab.len());
    let mut tokenizer = BpeTokenizer::with_capacity(config, vocab.len(), merges.len());
    for (id, token) in vocab.iter().enumerate() {
        let id = u32::try_from(id).unwrap_or(u32::MAX);
        tokenizer.id_to_token.insert(id, token.clone());
        // Last id wins for a duplicate token string, as `load_vocab_into` does (#8542).
        tokenizer.vocab.insert(token.clone(), id);
    }
    for (left, right) in merges {
        tokenizer.add_merge(left, right);
    }

    // CONTROL TOKENS MUST MATCH ATOMICALLY (#3920).
    //
    // `load_from_json` finishes with `load_added_tokens` -> `add_special_token`,
    // which registers a token so the BPE matches it WHOLE. The first version of
    // this function loaded the vocabulary and the merges and stopped there — the
    // control tokens were present in the vocab and nothing told the tokenizer they
    // were atomic, so BPE split them into pieces:
    //
    //     sibling    <|im_start|>user\n…   ->  [151644, 872, 198, …]   18 tokens
    //     embedded   same text             ->  [27, 91, 318, 4906, 91, 29, …]  32
    //                                          "<" "|" "im" "start" "|" ">"
    //
    // A model prompted that way receives no chat-turn structure at all, and on gx10
    // the longer prefill also took `chat` into a CUDA illegal address.
    //
    // THE RULE IS THE SHAPE, not a hardcoded list. A vocabulary entry delimited by
    // `<|` and `|>` is a ChatML control token; enumerating `im_start`/`im_end`/
    // `endoftext` by name would work today and silently miss whatever the next
    // vocabulary adds — which is exactly how the substring dispatch in #3918 came to
    // have three defects. The embedded metadata carries no `added_tokens` list, so
    // the shape is the only signal available.
    let specials: Vec<(String, u32)> = tokenizer
        .vocab
        .iter()
        .filter(|(t, _)| t.starts_with("<|") && t.ends_with("|>") && t.len() > 4)
        .map(|(t, &id)| (t.clone(), id))
        .collect();
    for (token, id) in specials {
        tokenizer.add_special_token(&token, id);
    }

    Ok(tokenizer)
}

/// Parse merge rules from merges.txt format (one "pair1 pair2" per line, skipping comments).
fn load_merges_from_text(tokenizer: &mut BpeTokenizer, merges_txt: &str) {
    for line in merges_txt.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.len() >= 2 {
            tokenizer.add_merge(parts[0], parts[1]);
        }
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
#[path = "tests.rs"]
mod tests;

#[cfg(test)]
mod embedded_vocab_merges_tests {
    use super::*;

    /// The constructor must produce a tokenizer that ENCODES — which is the whole
    /// point: a vocabulary alone gives a decode-only tokenizer, and `chat` encodes.
    #[test]
    fn vocab_and_merges_build_an_encoding_tokenizer() {
        let vocab: Vec<String> = vec![
            "a".into(),
            "b".into(),
            "ab".into(),
            "<|im_start|>".into(),
            "<|im_end|>".into(),
            "<|endoftext|>".into(),
        ];
        let merges = vec![("a".to_string(), "b".to_string())];
        let tok = Qwen2BpeTokenizer::from_vocab_merges_data(&vocab, &merges)
            .expect("vocab+merges is a complete tokenizer");
        // NOT `vocab_size()`: that reports the CONFIG's field (151936 by default),
        // not the number of tokens loaded, so it is the same for this 6-token
        // fixture and for a full Qwen vocabulary. Assert CONTENT instead.
        assert_eq!(
            tok.decode(&[0]),
            "a",
            "id 0 must be the embedded vocab's first token"
        );
        assert_eq!(
            tok.decode(&[2]),
            "ab",
            "id 2 must be the embedded vocab's third token"
        );
    }

    /// The special ids come from the VOCABULARY, exactly as `from_json` derives
    /// them — so an embedded tokenizer and a sibling one carrying the same
    /// vocabulary cannot disagree about `<|im_start|>`.
    #[test]
    fn special_ids_are_read_from_the_vocabulary_not_defaulted() {
        let mut vocab: Vec<String> = (0..40).map(|i| format!("t{i}")).collect();
        vocab[7] = "<|im_start|>".into();
        vocab[9] = "<|im_end|>".into();
        let tok = Qwen2BpeTokenizer::from_vocab_merges_data(&vocab, &[]).expect("builds");
        assert_eq!(
            tok.im_start_id(),
            7,
            "im_start must come from the vocab, not the default"
        );
        assert_eq!(
            tok.im_end_id(),
            9,
            "im_end must come from the vocab, not the default"
        );
    }

    /// THE TEST THAT WOULD HAVE CAUGHT #3920, and did not exist.
    ///
    /// The original tests asserted the tokenizer LOADS and that `decode` returns the
    /// right strings. Nothing asserted what it ENCODES. So a constructor that never
    /// registered the control tokens passed every one of them while splitting
    /// `<|im_start|>` into `"<" "|" "im" "start" "|" ">"` — measured on a real model
    /// as 32 tokens where the reference tokenizer produced 18.
    ///
    /// The fixture deliberately CONTAINS the pieces, so the BPE genuinely could
    /// split the control token. Without that this assertion would hold for the wrong
    /// reason: a vocabulary with no `<` or `|` cannot split it however the
    /// constructor behaves.
    #[test]
    fn a_control_token_encodes_to_exactly_one_id() {
        let vocab: Vec<String> = vec![
            "<".into(),
            "|".into(),
            "im".into(),
            "start".into(),
            ">".into(),
            "a".into(),
            "b".into(),
            "<|im_start|>".into(),
        ];
        let merges = vec![("a".to_string(), "b".to_string())];
        let tok = Qwen2BpeTokenizer::from_vocab_merges_data(&vocab, &merges).expect("builds");

        let ids = tok.encode("<|im_start|>");
        assert_eq!(
            ids.len(),
            1,
            "a control token must match ATOMICALLY; got {} ids ({ids:?}), which is the \
             BPE splitting it into the pieces this fixture also contains",
            ids.len()
        );
        assert_eq!(ids[0], 7, "and it must be the id the vocabulary gives it");
    }

    /// The OTHER two control tokens, because a fix that special-cased one string
    /// would pass the test above and still break `<|im_end|>`.
    #[test]
    fn every_chatml_control_token_encodes_to_exactly_one_id() {
        let vocab: Vec<String> = vec![
            "<".into(),
            "|".into(),
            "im".into(),
            "start".into(),
            "end".into(),
            "endoftext".into(),
            ">".into(),
            "a".into(),
            "<|im_start|>".into(),
            "<|im_end|>".into(),
            "<|endoftext|>".into(),
        ];
        let tok = Qwen2BpeTokenizer::from_vocab_merges_data(&vocab, &[]).expect("builds");
        for ctl in ["<|im_start|>", "<|im_end|>", "<|endoftext|>"] {
            let ids = tok.encode(ctl);
            assert_eq!(
                ids.len(),
                1,
                "{ctl} must match atomically; got {ids:?} — the fixture contains its \
                 pieces, so this is the BPE splitting it"
            );
        }
    }

    /// THE DIFFERENTIAL, and the assertion whose absence caused #3920.
    ///
    /// Per-token round-trips prove each control token is atomic. They do NOT prove
    /// the embedded tokenizer agrees with the REFERENCE one on ordinary text. This
    /// builds both from the same vocabulary and merges — one through
    /// `from_vocab_merges_data`, one through `from_json` with the control tokens
    /// declared in `added_tokens` as a real `tokenizer.json` does — and requires
    /// IDENTICAL id sequences.
    ///
    /// The real defect was found exactly this way, on a real model: 32 ids against
    /// the reference's 18.
    #[test]
    fn embedded_and_reference_tokenizers_produce_identical_ids() {
        let vocab: Vec<&str> = vec![
            "<",
            "|",
            "im",
            "start",
            "end",
            ">",
            "a",
            "b",
            "ab",
            " ",
            "user",
            "<|im_start|>",
            "<|im_end|>",
        ];
        let owned: Vec<String> = vocab.iter().map(|s| (*s).to_string()).collect();
        let merges = vec![("a".to_string(), "b".to_string())];

        let embedded =
            Qwen2BpeTokenizer::from_vocab_merges_data(&owned, &merges).expect("embedded builds");

        // The same data in HuggingFace `tokenizer.json` shape, with the control
        // tokens declared special — which is what a sibling file carries and what
        // the embedded metadata does NOT.
        let vocab_obj: String = owned
            .iter()
            .enumerate()
            .map(|(i, t)| format!("{}:{i}", serde_json::to_string(t).expect("json")))
            .collect::<Vec<_>>()
            .join(",");
        let json = format!(
            r#"{{"model":{{"vocab":{{{vocab_obj}}},"merges":["a b"]}},"added_tokens":[
                 {{"id":11,"content":"<|im_start|>","special":true}},
                 {{"id":12,"content":"<|im_end|>","special":true}}]}}"#
        );
        let reference = Qwen2BpeTokenizer::from_json(&json).expect("reference builds");

        for text in [
            "<|im_start|>user",
            "ab",
            "<|im_start|>user<|im_end|>",
            "a b ab",
        ] {
            assert_eq!(
                embedded.encode(text),
                reference.encode(text),
                "embedded and reference must agree on {text:?}"
            );
        }
    }

    /// The pieces are still encodable on their own — the registration must not
    /// swallow ordinary text that merely contains the delimiters.
    #[test]
    fn registering_control_tokens_does_not_break_ordinary_text() {
        let vocab: Vec<String> = vec![
            "<".into(),
            "|".into(),
            "im".into(),
            "start".into(),
            ">".into(),
            "a".into(),
            "b".into(),
            "<|im_start|>".into(),
        ];
        let tok = Qwen2BpeTokenizer::from_vocab_merges_data(&vocab, &[]).expect("builds");
        assert!(!tok.encode("ab").is_empty(), "ordinary text still encodes");
        assert!(
            !tok.encode("<").is_empty(),
            "a bare delimiter still encodes"
        );
    }

    /// An empty vocabulary is refused rather than silently producing a tokenizer
    /// that encodes everything to the unknown token.
    #[test]
    fn an_empty_vocabulary_is_refused() {
        assert!(Qwen2BpeTokenizer::from_vocab_merges_data(&[], &[]).is_err());
    }
}

#[cfg(test)]
mod duplicate_token_last_id_8542 {
    use super::*;

    /// Embedded vocab with a repeated token string: the last id wins, matching the
    /// file loader (`load_vocab_into`) and the pre-#8542 HashMap collect.
    #[test]
    fn duplicate_token_string_maps_to_its_last_id() {
        let vocab: Vec<String> = ["a", "b", "a"].iter().map(|s| s.to_string()).collect();
        let tok = load_from_vocab_merges(&vocab, &[]).expect("tokenizer");
        assert_eq!(
            tok.vocab.get("a"),
            Some(&2),
            "\"a\" must map to its last id"
        );
        assert_eq!(tok.vocab.get("b"), Some(&1));
    }

    /// #8542 item 6: `vocab_size()` counts every slot. Before, it reported `vocab.len()`
    /// (distinct strings), so a duplicated string shrank the reported size.
    #[test]
    fn duplicate_token_vocab_size_counts_every_slot() {
        let vocab: Vec<String> = ["a", "b", "a"].iter().map(|s| s.to_string()).collect();
        let tok = load_from_vocab_merges(&vocab, &[]).expect("tokenizer");
        assert_eq!(tok.vocab_size(), 3, "vocab_size must count all three slots");
    }

    /// #8542 item 5: every vocabulary slot is an id. The earlier duplicate slot 0 stays
    /// decodable as "a", which the pre-#8542 `HashMap` collect dropped from `id_to_token`.
    #[test]
    fn duplicate_token_keeps_every_slot_in_id_to_token() {
        let vocab: Vec<String> = ["a", "b", "a"].iter().map(|s| s.to_string()).collect();
        let tok = load_from_vocab_merges(&vocab, &[]).expect("tokenizer");
        assert_eq!(tok.id_to_token.get(&0).map(String::as_str), Some("a"));
        assert_eq!(tok.id_to_token.get(&1).map(String::as_str), Some("b"));
        assert_eq!(tok.id_to_token.get(&2).map(String::as_str), Some("a"));
    }

    /// #8542 item 5: the config is chosen from every slot (`vocab.len()`), not from the
    /// count of distinct strings. 150_000 distinct tokens plus one repeat is 150_001 slots.
    #[test]
    fn config_counts_every_slot_including_duplicates() {
        let mut vocab: Vec<String> = (0..150_000).map(|i| format!("t{i}")).collect();
        vocab.push("t0".to_string());
        let tok = load_from_vocab_merges(&vocab, &[]).expect("tokenizer");
        assert_eq!(
            tok.config.vocab_size,
            BpeConfig::qwen2().vocab_size,
            "150_001 slots must select the qwen2 config"
        );
    }

    /// #8542 item 5: a special token is registered from the last-wins vocab, so it
    /// encodes atomically to its last id.
    #[test]
    fn duplicate_special_token_encodes_atomically_to_last_id() {
        let vocab: Vec<String> = ["<|im_end|>", "a", "<|im_end|>"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let tok = load_from_vocab_merges(&vocab, &[]).expect("tokenizer");
        assert_eq!(tok.encode("<|im_end|>"), vec![2]);
    }
}
