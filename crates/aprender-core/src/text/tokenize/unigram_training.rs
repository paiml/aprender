#[allow(clippy::wildcard_imports)]
use super::*;
use crate::text::Tokenizer;
use crate::AprenderError;
use std::collections::HashMap;

const UNIGRAM_SPECIAL_COUNT: usize = 1_000_000;
const UNIGRAM_MAX_NGRAM: usize = 16;

impl UnigramTokenizer {
    /// Train a Unigram tokenizer on the given corpus.
    ///
    /// The 4 reserved tokens (`<unk>`, `<s>`, `</s>`, `▁`) always survive
    /// pruning regardless of corpus token counts, so the resulting vocabulary
    /// never exceeds `vocab_size` and may be smaller when the corpus contains
    /// fewer distinct character n-grams. Frequency ties are broken
    /// lexicographically by token string.
    ///
    /// # Arguments
    ///
    /// * `corpus` - Slice of text documents to train on
    /// * `vocab_size` - Maximum vocabulary size (must be at least 10)
    pub fn train(corpus: &[&str], vocab_size: usize) -> Result<Self, AprenderError> {
        if vocab_size < 10 {
            return Err(AprenderError::InvalidHyperparameter {
                param: "vocab_size".to_string(),
                value: vocab_size.to_string(),
                constraint: "must be at least 10".to_string(),
            });
        }

        let unk_token = "<unk>".to_string();
        let bos_token = "<s>".to_string();
        let eos_token = "</s>".to_string();
        let word_boundary = "▁".to_string();

        let mut ngram_counts = Self::count_corpus_ngrams(corpus, &word_boundary);
        let reserved_tokens = [&unk_token, &bos_token, &eos_token, &word_boundary];
        let mut vocab_items: Vec<(String, usize)> = reserved_tokens
            .iter()
            .map(|&tok| {
                let extra = ngram_counts.remove(tok).unwrap_or(0);
                (tok.clone(), UNIGRAM_SPECIAL_COUNT.saturating_add(extra))
            })
            .collect();

        let mut regular_items: Vec<(String, usize)> = ngram_counts.into_iter().collect();
        regular_items.sort_by(|(t1, c1), (t2, c2)| c2.cmp(c1).then_with(|| t1.cmp(t2)));
        regular_items.truncate(vocab_size.saturating_sub(vocab_items.len()));

        vocab_items.extend(regular_items);
        vocab_items.sort_by(|(t1, c1), (t2, c2)| c2.cmp(c1).then_with(|| t1.cmp(t2)));

        let total: f64 = vocab_items.iter().map(|(_, c)| *c as f64).sum();
        let mut vocab: HashMap<String, (u32, f64)> = HashMap::with_capacity(vocab_items.len());
        let mut inverse_vocab: HashMap<u32, String> = HashMap::with_capacity(vocab_items.len());

        for (id, (token, count)) in vocab_items.into_iter().enumerate() {
            let log_prob = (count as f64 / total).ln();
            vocab.insert(token.clone(), (id as u32, log_prob));
            inverse_vocab.insert(id as u32, token);
        }

        Ok(Self {
            vocab,
            inverse_vocab,
            unk_token,
            bos_token,
            eos_token,
        })
    }

    fn count_corpus_ngrams(corpus: &[&str], word_boundary: &str) -> HashMap<String, usize> {
        let mut token_counts: HashMap<String, usize> = HashMap::new();
        for doc in corpus {
            let processed = Self::preprocess_text(doc, word_boundary);
            let chars: Vec<char> = processed.chars().collect();
            for start in 0..chars.len() {
                let limit = std::cmp::min(start + UNIGRAM_MAX_NGRAM, chars.len());
                for end in start + 1..=limit {
                    let ngram: String = chars[start..end].iter().collect();
                    *token_counts.entry(ngram).or_insert(0) += 1;
                }
            }
        }
        token_counts
    }

    fn preprocess_text(text: &str, word_boundary: &str) -> String {
        let mut processed = String::new();
        for w in text.split_whitespace() {
            processed.push_str(word_boundary);
            processed.push_str(w);
        }
        processed
    }

    /// Create from pre-built vocabulary with probabilities.
    #[must_use]
    pub fn from_vocab(vocab: HashMap<String, (u32, f64)>) -> Self {
        let inverse_vocab: HashMap<u32, String> =
            vocab.iter().map(|(k, (id, _))| (*id, k.clone())).collect();
        Self {
            vocab,
            inverse_vocab,
            unk_token: "<unk>".to_string(),
            bos_token: "<s>".to_string(),
            eos_token: "</s>".to_string(),
        }
    }

    /// Encode text using Viterbi algorithm for optimal segmentation.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, AprenderError> {
        let processed = Self::preprocess_text(text, "▁");
        if processed.is_empty() {
            return Ok(Vec::new());
        }

        let chars: Vec<char> = processed.chars().collect();
        let best = self.viterbi_forward(&chars);
        Ok(self.viterbi_backtrack(&best))
    }

    fn viterbi_forward(&self, chars: &[char]) -> Vec<(f64, usize, String)> {
        let n = chars.len();
        let mut best: Vec<(f64, usize, String)> =
            vec![(f64::NEG_INFINITY, 0, String::new()); n + 1];
        best[0] = (0.0, 0, String::new());

        for i in 0..n {
            if best[i].0 == f64::NEG_INFINITY {
                continue;
            }
            self.viterbi_step(chars, i, &mut best);
        }
        best
    }

    fn viterbi_step(&self, chars: &[char], i: usize, best: &mut [(f64, usize, String)]) {
        let limit = std::cmp::min(i + UNIGRAM_MAX_NGRAM, chars.len());
        for j in i + 1..=limit {
            let substr: String = chars[i..j].iter().collect();
            if let Some(&(_, log_prob)) = self.vocab.get(&substr) {
                let score = best[i].0 + log_prob;
                if score > best[j].0 {
                    best[j] = (score, i, substr);
                }
            }
        }

        if best[i + 1].0 == f64::NEG_INFINITY {
            let char_str = chars[i].to_string();
            let log_prob = self.vocab.get(&char_str).map_or(-100.0, |(_, p)| *p);
            best[i + 1] = (best[i].0 + log_prob, i, char_str);
        }
    }

    fn viterbi_backtrack(&self, best: &[(f64, usize, String)]) -> Vec<u32> {
        let unk_id = self.vocab.get(&self.unk_token).map(|&(id, _)| id);
        let mut tokens = Vec::new();
        let mut pos = best.len() - 1;

        while pos > 0 {
            let token = &best[pos].2;
            let prev = best[pos].1;
            if let Some(&(id, _)) = self.vocab.get(token) {
                tokens.push(id);
            } else if let Some(id) = unk_id {
                tokens.push(id);
            }
            pos = prev;
        }

        tokens.reverse();
        tokens
    }

    /// Decode token IDs back to text.
    pub fn decode(&self, ids: &[u32]) -> Result<String, AprenderError> {
        let word_boundary = '▁';
        let mut result = String::new();

        for &id in ids {
            let token = self.inverse_vocab.get(&id).map_or(&self.unk_token, |t| t);

            // Skip special tokens
            if token == &self.unk_token || token == &self.bos_token || token == &self.eos_token {
                continue;
            }

            // Replace word boundary with space
            for c in token.chars() {
                if c == word_boundary {
                    if !result.is_empty() {
                        result.push(' ');
                    }
                } else {
                    result.push(c);
                }
            }
        }

        Ok(result)
    }

    /// Get vocabulary size.
    #[must_use]
    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    /// Get reference to vocabulary (without probabilities).
    #[must_use]
    pub fn vocab_ids(&self) -> HashMap<String, u32> {
        self.vocab
            .iter()
            .map(|(k, (id, _))| (k.clone(), *id))
            .collect()
    }

    /// Get log probability of a token.
    #[must_use]
    pub fn log_prob(&self, token: &str) -> Option<f64> {
        self.vocab.get(token).map(|(_, p)| *p)
    }
}

impl Tokenizer for UnigramTokenizer {
    fn tokenize(&self, text: &str) -> Result<Vec<String>, AprenderError> {
        let ids = self.encode(text)?;
        let tokens: Vec<String> = ids
            .iter()
            .filter_map(|id| self.inverse_vocab.get(id).cloned())
            .collect();
        Ok(tokens)
    }
}

#[cfg(test)]
#[path = "tests.rs"]
mod tests;

#[cfg(test)]
#[path = "unigram_determinism_tests.rs"]
mod unigram_determinism_tests;
