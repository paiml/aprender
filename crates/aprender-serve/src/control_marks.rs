//! Message text is encoded as text: the chat template writes a model's control
//! tokens, and every entrance that renders messages calls [`refuse_control_marks`].

use crate::apr::AprV2Model;
use crate::gguf::{byte_level_bpe::token_types, GGUFModel, GGUFValue, MappedGGUFModel};
use crate::tokenizer::BPETokenizer;
use std::{borrow::Cow, path::Path};

/// Turn marks that are not written `<|name|>`.
#[rustfmt::skip]
const TURN_MARKS: [&str; 8] = [
    "<s>", "</s>", "<bos>", "<eos>", "<start_of_turn>", "<end_of_turn>", "[INST]", "[/INST]",
];

/// The texts the loaded file turns into control tokens.
#[derive(Debug, Clone)]
pub struct ControlMarks {
    marks: Vec<String>,
    /// No vocabulary was read, so every `<|name|>` counts too.
    unread: bool,
}

impl ControlMarks {
    /// Sort longest-first, then lexicographically, and deduplicate so `removed_from` is
    /// deterministic regardless of `HashMap` iteration order.
    fn canonicalize(&mut self) {
        self.marks
            .sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
        self.marks.dedup();
    }

    /// Every `<|name|>`, every token typed UNKNOWN (2) or CONTROL (3), turn marks typed 4
    /// (untyped: every present turn mark), and a bracketed BOS / EOS / end-of-turn id.
    pub fn from_vocab<'a>(
        vocab: impl IntoIterator<Item = (u32, &'a str)>,
        types: &[i32],
        ids: &[Option<u32>],
    ) -> Self {
        let vocab: Vec<(u32, &str)> = vocab.into_iter().collect();
        if vocab.is_empty() {
            return Self::unread();
        }
        let typed = types.len() == vocab.len();
        let named = |t: &str| t.len() > 4 && t.starts_with("<|") && t.ends_with("|>");
        let is_mark = |id: u32, token: &str| {
            let kind = types.get(id as usize).copied().filter(|_| typed);
            let turn = !typed || kind == Some(4);
            named(token)
                || matches!(kind, Some(2 | 3))
                || (turn && TURN_MARKS.contains(&token))
                || (ids.contains(&Some(id)) && token.starts_with(['<', '[']))
        };
        let mut out = Self {
            marks: vocab
                .iter()
                .filter(|&&(id, token)| !token.trim().is_empty() && is_mark(id, token))
                .map(|&(_, token)| token.to_string())
                .collect(),
            unread: false,
        };
        out.canonicalize();
        out
    }

    /// Include additional explicit special tokens (e.g. `tokenizer.json` `special: true`
    /// entries or embedded `special_tokens`) and re-canonicalize.
    #[must_use]
    pub fn with_extra_marks<'a>(mut self, extra: impl IntoIterator<Item = &'a str>) -> Self {
        self.marks.extend(
            extra
                .into_iter()
                .filter(|t| !t.trim().is_empty())
                .map(String::from),
        );
        self.canonicalize();
        self
    }

    /// From a loaded GGUF's own tokenizer metadata.
    pub fn from_gguf(model: &GGUFModel) -> Self {
        let vocab = model.vocabulary().unwrap_or_default();
        let end_of_turn = match model.metadata.get("tokenizer.ggml.eot_token_id") {
            Some(GGUFValue::UInt32(id)) => Some(*id),
            _ => None,
        };
        Self::from_vocab(
            (0u32..).zip(vocab.iter().map(String::as_str)),
            &token_types(&model.metadata),
            &[model.bos_token_id(), model.eos_token_id(), end_of_turn],
        )
    }

    /// From a loaded BPE tokenizer with explicit control token ids (e.g. BOS/EOS).
    pub fn from_tokenizer_with_ids(tokenizer: &BPETokenizer, ids: &[Option<u32>]) -> Self {
        Self::from_vocab(tokenizer.tokens(), &[], ids).with_extra_marks(tokenizer.special_tokens())
    }

    /// From a loaded BPE tokenizer, which has no type table.
    pub fn from_tokenizer(tokenizer: &BPETokenizer, eos: Option<u32>) -> Self {
        Self::from_tokenizer_with_ids(tokenizer, &[eos])
    }

    /// From the vocabulary embedded in an `.apr` file, or `None` when none is embedded.
    pub(crate) fn try_from_apr(model: &AprV2Model) -> Option<Self> {
        let metadata = model.metadata();
        let vocab = metadata.get_embedded_vocabulary().unwrap_or_default();
        if vocab.is_empty() {
            return None;
        }
        let ids = [
            metadata.get_embedded_bos_token_id(),
            metadata.get_embedded_eos_token_id(),
        ];
        Some(Self::from_vocab(
            (0u32..).zip(vocab.iter().map(String::as_str)),
            &[],
            &ids,
        ))
    }

    /// From the vocabulary embedded in an `.apr` file.
    pub fn from_apr(model: &AprV2Model) -> Self {
        Self::try_from_apr(model).unwrap_or_else(Self::unread)
    }

    fn from_sibling_tokenizer_json(path: &Path) -> Option<Self> {
        crate::safetensors::find_sibling_file(path, "tokenizer.json")
            .and_then(|p| std::fs::read_to_string(p).ok())
            .and_then(|text| Self::from_tokenizer_json(&text))
    }

    /// From a model file's own vocabulary: inside a GGUF or `.apr`, else in the
    /// `tokenizer.json` beside it.
    pub fn from_model_file(path: &Path) -> Self {
        match path.extension().and_then(|e| e.to_str()) {
            Some("gguf") => MappedGGUFModel::from_path(path)
                .ok()
                .map(|m| Self::from_gguf(&m.model)),
            Some("apr") => AprV2Model::load(path)
                .ok()
                .and_then(|m| Self::try_from_apr(&m))
                .or_else(|| Self::from_sibling_tokenizer_json(path)),
            _ => Self::from_sibling_tokenizer_json(path),
        }
        .unwrap_or_else(Self::unread)
    }

    /// From a `tokenizer.json`: its vocabulary (object or Unigram array), and its added
    /// tokens marked `special`.
    fn from_tokenizer_json(text: &str) -> Option<Self> {
        let json: serde_json::Value = serde_json::from_str(text).ok()?;
        let vocab_val = json.pointer("/model/vocab")?;
        let mut vocab: Vec<(u32, &str)> = match vocab_val {
            serde_json::Value::Object(words) => words
                .iter()
                .filter_map(|(word, id)| Some((u32::try_from(id.as_u64()?).ok()?, word.as_str())))
                .collect(),
            serde_json::Value::Array(entries) => entries
                .iter()
                .enumerate()
                .filter_map(|(i, entry)| {
                    let word = entry.as_array()?.first()?.as_str()?;
                    Some((u32::try_from(i).ok()?, word))
                })
                .collect(),
            _ => return None,
        };
        let mut special = Vec::new();
        for added in json["added_tokens"].as_array().into_iter().flatten() {
            let (Some(id), Some(word)) = (added["id"].as_u64(), added["content"].as_str()) else {
                continue;
            };
            vocab.push((u32::try_from(id).ok()?, word));
            if added["special"] == true && !word.trim().is_empty() {
                special.push(word);
            }
        }
        Some(Self::from_vocab(vocab, &[], &[]).with_extra_marks(special))
    }

    /// No vocabulary could be read: the turn marks and any `<|name|>`, said aloud.
    pub fn unread() -> Self {
        eprintln!("[control marks] no vocabulary read: turn marks and any <|name|> are refused");
        let mut out = Self {
            marks: TURN_MARKS.map(String::from).to_vec(),
            unread: true,
        };
        out.canonicalize();
        out
    }

    /// Does `text` spell one of the listed marks?
    fn listed_in(&self, text: &str) -> bool {
        self.marks.iter().any(|mark| text.contains(mark.as_str()))
    }

    /// Does `text` spell one of the marks?
    pub fn spelled_in(&self, text: &str) -> bool {
        self.listed_in(text) || (self.unread && a_name_in(text).is_some())
    }

    /// `text` without the marks it spells: a model's own reply, before it is remembered.
    #[must_use]
    pub fn removed_from(&self, text: &str) -> String {
        let mut text = text.to_string();
        while let Some(mark) = self.one_in(&text) {
            text = text.replace(&mark, "");
        }
        text
    }

    /// A mark that stands in `text`: a listed one, else a name where no vocabulary was read.
    fn one_in(&self, text: &str) -> Option<String> {
        let mut listed = self.marks.iter().map(String::as_str);
        let listed = listed.find(|mark| text.contains(mark));
        let named = || self.unread.then(|| a_name_in(text)).flatten();
        listed.or_else(named).map(String::from)
    }

    /// Adds `fields` to `joined` and asks its end for listed marks, as far back as a new
    /// listed mark can start, keeping `joined` bounded to its trailing window.
    fn listed_across<'a>(
        &self,
        joined: &mut String,
        fields: impl Iterator<Item = &'a str>,
        reach: usize,
    ) -> bool {
        let mut from = joined.len().saturating_sub(reach);
        while !joined.is_char_boundary(from) {
            from -= 1;
        }
        if from > 0 {
            joined.drain(..from);
        }
        joined.extend(fields);
        self.listed_in(joined)
    }
}

/// 5-state streaming automaton that recognizes `<|name|>` (non-empty, whitespace-free)
/// across concatenated chunks in O(N) time and O(1) space.
#[derive(Clone, Copy, Default)]
enum NameTail {
    #[default]
    Idle,
    Lt,
    Open,
    Name,
    NamePipe,
}

impl NameTail {
    /// Feeds `text` through the automaton; returns `true` iff a complete `<|name|>` was seen.
    fn feed(&mut self, text: &str) -> bool {
        for ch in text.chars() {
            if ch.is_whitespace() {
                *self = Self::Idle;
                continue;
            }
            match (*self, ch) {
                (Self::Idle, '<') => *self = Self::Lt,
                (Self::Idle, _) => {},
                (Self::Lt, '|') => *self = Self::Open,
                (Self::Lt, '<') => {},
                (Self::Lt, _) => *self = Self::Idle,
                (Self::Open, _) => *self = Self::Name,
                (Self::Name, '|') => *self = Self::NamePipe,
                (Self::Name, _) => {},
                (Self::NamePipe, '>') => return true,
                (Self::NamePipe, '|') => {},
                (Self::NamePipe, _) => *self = Self::Name,
            }
        }
        false
    }

    fn feed_all<'a>(&mut self, fields: impl Iterator<Item = &'a str>) -> bool {
        let mut matched = false;
        for f in fields {
            if self.feed(f) {
                matched = true;
            }
        }
        matched
    }
}

/// The first `<|name|>` in `text` whose name is not empty and has no whitespace.
fn a_name_in(text: &str) -> Option<&str> {
    text.split(char::is_whitespace).find_map(|run| {
        let from = run.find("<|")?;
        let name = from + 2 + run[from + 2..].chars().next()?.len_utf8();
        let close = name + run[name..].find("|>")?;
        Some(&run[from..close + 2])
    })
}

/// A field as the renderer writes it: a built-in format first breaks `<|` apart.
pub fn as_written(text: &str, own_template: bool) -> Cow<'_, str> {
    if own_template {
        Cow::Borrowed(text)
    } else {
        Cow::Owned(crate::chat_template::sanitize_special_tokens(text))
    }
}

/// Refuse messages (their fields in prompt order, role first) or tool text that spell a
/// control mark: in a field, or in fields or messages joined, trimmed or as they are.
///
/// # Errors
/// Names the message by its number (from 1) and never repeats its text.
pub fn refuse_control_marks(
    marks: &ControlMarks,
    messages: &[Vec<&str>],
    tools: &str,
) -> Result<(), String> {
    let longest = marks.marks.iter().map(String::len).max().unwrap_or(0);
    // a listed mark that ends in a new message starts less than its own length before it
    let reach = longest.saturating_sub(1);
    // a template may trim what it writes, or not
    let (mut trimmed, mut written) = (String::new(), String::new());
    let (mut trimmed_name, mut written_name) = (NameTail::default(), NameTail::default());
    for (number, fields) in (1..).zip(messages) {
        let whole: String = fields.iter().map(|f| f.trim()).collect();
        let body = fields.iter().skip(1).copied();
        let across_trimmed = marks.listed_across(&mut trimmed, body.clone().map(str::trim), reach)
            || (marks.unread && trimmed_name.feed_all(body.clone().map(str::trim)));
        let across_written = marks.listed_across(&mut written, body.clone(), reach)
            || (marks.unread && written_name.feed_all(body));
        if fields.iter().any(|f| marks.spelled_in(f))
            || marks.spelled_in(&whole)
            || marks.spelled_in(&fields.concat())
            || across_trimmed
            || across_written
        {
            return Err(format!(
                "message {number} contains a control mark of this model"
            ));
        }
    }
    if marks.spelled_in(tools) {
        return Err("a tool definition contains a control mark of this model".to_string());
    }
    Ok(())
}

#[cfg(test)]
#[path = "control_marks_tests.rs"]
mod tests;
