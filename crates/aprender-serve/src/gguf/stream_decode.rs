//! The text of a reply, token by token.
//!
//! A live stream needs the decoded text after every token. Decoding the whole reply again
//! each time makes the work grow with the square of its length. [`StreamDecoder`] keeps the
//! text it has and reads only the bytes of the new token, and its text is always what
//! [`GGUFModel::decode`] gives for all tokens so far.

use super::loader::{is_byte_level, push_token_bytes};
use super::{GGUFModel, GGUFValue};

/// The text of a growing list of token strings.
///
/// A token can end inside a character. Its bytes wait for the next token, and until then the
/// text ends in one U+FFFD, as a lossy decode of all bytes does.
#[derive(Debug, Clone, Default)]
pub struct TokenText {
    byte_level: bool,
    text: String,
    /// `text[..settled]` is final: only the U+FFFD of an unfinished character follows it.
    settled: usize,
    /// The bytes of the unfinished character, at most three.
    pending: Vec<u8>,
}

impl TokenText {
    /// No tokens yet. `byte_level`: the vocabulary spells each byte as one glyph (GPT-2,
    /// Qwen); otherwise its tokens are text, with `▁` for a space (SentencePiece).
    #[must_use]
    pub fn new(byte_level: bool) -> Self {
        Self {
            byte_level,
            ..Self::default()
        }
    }

    /// Add one token of the vocabulary; returns the text of all tokens so far.
    pub fn push(&mut self, token: &str) -> &str {
        self.text.truncate(self.settled);
        push_token_bytes(token, self.byte_level, &mut self.pending);
        self.settle();
        self.settled = self.text.len();
        if !self.pending.is_empty() {
            self.text.push(char::REPLACEMENT_CHARACTER);
        }
        &self.text
    }

    /// Move every complete character of `pending` to `text`, and one U+FFFD for each run of
    /// bytes that can never become one: the reading of `String::from_utf8_lossy`.
    fn settle(&mut self) {
        let mut at = 0;
        loop {
            let (valid, invalid) = match std::str::from_utf8(&self.pending[at..]) {
                Ok(all) => (all, None),
                Err(e) => {
                    let (valid, _) = self.pending[at..].split_at(e.valid_up_to());
                    let valid = std::str::from_utf8(valid).unwrap_or_default();
                    (valid, Some(e.error_len()))
                },
            };
            if self.byte_level {
                self.text.push_str(valid);
            } else {
                self.text
                    .extend(valid.chars().map(|c| if c == '\u{2581}' { ' ' } else { c }));
            }
            at += valid.len();
            match invalid {
                Some(Some(bytes)) => {
                    self.text.push(char::REPLACEMENT_CHARACTER);
                    at += bytes;
                },
                Some(None) | None => break,
            }
        }
        self.pending.drain(..at);
    }

    /// The text of all tokens so far.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.text
    }

    /// Length of the text that no later token can change.
    #[must_use]
    pub fn settled_len(&self) -> usize {
        self.settled
    }
}

/// [`GGUFModel::decode`] for a reply that grows by one token at a time.
#[derive(Debug, Clone)]
pub struct StreamDecoder<'a> {
    /// `None`: the file has no vocabulary, and a token id is an ASCII code.
    vocab: Option<&'a [GGUFValue]>,
    text: TokenText,
}

impl<'a> StreamDecoder<'a> {
    /// A decoder over `model`'s vocabulary, with no tokens yet.
    #[must_use]
    pub fn new(model: &'a GGUFModel) -> Self {
        Self {
            vocab: model.token_values(),
            text: TokenText::new(is_byte_level(model)),
        }
    }

    /// Add one token; returns what [`GGUFModel::decode`] gives for all tokens so far.
    pub fn push(&mut self, token_id: u32) -> &str {
        let mut ascii = [0u8; 4];
        let token = match self.vocab {
            Some(vocab) => match vocab.get(token_id as usize) {
                Some(GGUFValue::String(token)) => token.as_str(),
                _ => "\u{FFFD}",
            },
            None => char::from_u32(token_id.min(127))
                .unwrap_or('?')
                .encode_utf8(&mut ascii),
        };
        self.text.push(token)
    }

    /// The text of all tokens so far.
    #[must_use]
    pub fn as_str(&self) -> &str {
        self.text.as_str()
    }

    /// Length of the text that no later token can change.
    #[must_use]
    pub fn settled_len(&self) -> usize {
        self.text.settled_len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::test_factory::GGUFBuilder;

    fn model(tokenizer: Option<&str>, vocab: &[&str]) -> GGUFModel {
        let mut builder = GGUFBuilder::new().architecture("qwen2");
        if let Some(name) = tokenizer {
            builder = builder
                .add_string("tokenizer.ggml.model", name)
                .add_string_array("tokenizer.ggml.tokens", vocab);
        }
        GGUFModel::from_bytes(&builder.build()).expect("synthetic GGUF")
    }

    /// Byte glyphs of whole and cut characters, bytes that are never UTF-8, `<0xNN>` tokens
    /// and glyphs that stand for no byte.
    const BYTE_LEVEL: &[&str] = &[
        "a",
        "Ġthe",
        "Ċ",
        "Ã",
        "©",
        "Ã©",
        "ä",
        "¸",
        "Ń",
        "ä¸",
        "ŃĠ",
        "ð",
        "ŁĴ",
        "©",
        "ðŁ",
        "ÿ",
        "À",
        "<0xE4>",
        "<0xB8>",
        "▁",
        "中",
        "<|im_end|>",
        "",
    ];
    const SENTENCE_PIECE: &[&str] = &[
        "▁", "▁the", "é", "中", "<0xE2>", "<0x96>", "<0x81>", "<0xF0>", "<0x9F>", "<0x92>",
        "<0xA9>", "<0xFF>", "<0xED>", "<0xA0>", "\u{FFFD}", "a", "",
    ];

    #[test]
    fn falsify_stream_decode_001_equals_decoding_everything_again() {
        let models = [
            model(Some("gpt2"), BYTE_LEVEL),
            model(Some("llama"), SENTENCE_PIECE),
            model(None, &[]),
        ];
        let (mut unfinished, mut invalid) = (0, 0);
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        for model in &models {
            for _ in 0..400 {
                let mut decoder = StreamDecoder::new(model);
                assert_eq!(decoder.as_str(), "");
                let mut ids = Vec::new();
                let mut settled = String::new();
                for _ in 0..40 {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    // One id past every vocabulary is among them.
                    ids.push((state >> 20) as u32 % 24);
                    let all = model.decode(&ids);
                    assert_eq!(decoder.push(ids[ids.len() - 1]), all, "{ids:?}");
                    assert_eq!(decoder.as_str(), all);
                    // What was final stays, and only one marker is not final.
                    let now = &all[..decoder.settled_len()];
                    assert!(now.starts_with(&settled));
                    assert!(all.len() == now.len() || &all[now.len()..] == "\u{FFFD}");
                    unfinished += usize::from(all.len() > now.len());
                    invalid += usize::from(now.contains('\u{FFFD}'));
                    settled = now.to_string();
                }
            }
        }
        assert!(unfinished > 1000 && invalid > 1000);
    }

    #[test]
    fn every_cut_of_every_utf8_length_gives_the_character_back() {
        for text in ["~", "é", "中", "💩", "▁"] {
            let bytes: Vec<String> = text.bytes().map(|b| format!("<0x{b:02X}>")).collect();
            for byte_level in [true, false] {
                let mut decoded = TokenText::new(byte_level);
                for (i, byte) in bytes.iter().enumerate() {
                    let last = i + 1 == bytes.len();
                    let want = match (last, byte_level) {
                        (false, _) => "\u{FFFD}",
                        (true, false) if text == "▁" => " ",
                        (true, _) => text,
                    };
                    assert_eq!(decoded.push(byte), want);
                    assert_eq!(decoded.settled_len(), if last { want.len() } else { 0 });
                }
            }
        }
    }
}
