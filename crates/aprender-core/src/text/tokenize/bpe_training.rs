impl BpeTokenizer {
    /// Train a BPE tokenizer on the given corpus.
    ///
    /// # Arguments
    ///
    /// * `corpus` - Slice of text documents to train on
    /// * `vocab_size` - Target vocabulary size (including special tokens)
    ///
    /// # Returns
    ///
    /// * `Ok(BpeTokenizer)` - Trained tokenizer
    /// * `Err(AprenderError)` - If `vocab_size` is too small
    ///
    /// # Examples
    ///
    /// ```
    /// use aprender::text::tokenize::BpeTokenizer;
    ///
    /// let corpus = vec!["hello world", "hello there", "world wide web"];
    /// let tokenizer = BpeTokenizer::train(&corpus, 100).expect("training should succeed");
    ///
    /// assert!(tokenizer.vocab_size() >= 26); // At least all letters
    /// ```
    pub fn train(corpus: &[&str], vocab_size: usize) -> Result<Self, AprenderError> {
        Self::train_with_special_tokens(corpus, vocab_size, SpecialTokens::default())
    }

    /// Train BPE with custom special tokens.
    ///
    /// # Arguments
    ///
    /// * `corpus` - Slice of text documents to train on
    /// * `vocab_size` - Target vocabulary size (including special tokens)
    /// * `special_tokens` - Custom special tokens configuration
    pub fn train_with_special_tokens(
        corpus: &[&str],
        vocab_size: usize,
        special_tokens: SpecialTokens,
    ) -> Result<Self, AprenderError> {
        if vocab_size < 10 {
            return Err(AprenderError::InvalidHyperparameter {
                param: "vocab_size".to_string(),
                value: vocab_size.to_string(),
                constraint: "must be at least 10".to_string(),
            });
        }

        // Byte-level BPE per tokenizer-bpe-v1 INV-BPE-003 / INV-BPE-007.
        // No whitespace split: every byte becomes a pre-tokenization atom via
        // `bytes_to_unicode`, so round-trip is byte-exact by construction.
        let end_of_word = String::new();
        let (byte_enc, _) = crate::text::bpe::bytes_to_unicode();

        let mut vocab: HashMap<String, u32> = HashMap::new();
        let mut next_id: u32 = 0;

        vocab.insert(special_tokens.unk.clone(), next_id);
        next_id += 1;

        if let Some(ref bos) = special_tokens.bos {
            vocab.insert(bos.clone(), next_id);
            next_id += 1;
        }
        if let Some(ref eos) = special_tokens.eos {
            vocab.insert(eos.clone(), next_id);
            next_id += 1;
        }
        if let Some(ref pad) = special_tokens.pad {
            vocab.insert(pad.clone(), next_id);
            next_id += 1;
        }

        // Seed vocab with all 256 byte-chars so INV-BPE-007 (full coverage)
        // holds regardless of which bytes appear in the training corpus.
        let mut byte_ids = [0u32; 256];
        for byte in 0u8..=255u8 {
            let token = byte_enc.get(&byte).copied().unwrap_or('?').to_string();
            byte_ids[usize::from(byte)] = *vocab.entry(token).or_insert_with(|| {
                let id = next_id;
                next_id += 1;
                id
            });
        }

        // Byte-encode each document; each document is one "word" for BPE
        // purposes (the algorithm merges any adjacent byte-chars, including
        // across whitespace). Equal documents are counted once, with their number.
        let mut word_counts: HashMap<Vec<u32>, u64> = HashMap::new();
        for doc in corpus {
            if !doc.is_empty() {
                let ids = doc.bytes().map(|b| byte_ids[usize::from(b)]).collect();
                *word_counts.entry(ids).or_insert(0) += 1;
            }
        }

        let merges = bpe_merge_loop(
            word_counts.into_iter().collect(),
            &mut vocab,
            &mut next_id,
            vocab_size,
        );

        // Build inverse vocab
        let inverse_vocab: HashMap<u32, String> =
            vocab.iter().map(|(k, v)| (*v, k.clone())).collect();

        Ok(Self {
            vocab,
            inverse_vocab,
            merges,
            special_tokens,
            end_of_word,
            byte_level: true,
        })
    }

    /// Create a BPE tokenizer from pre-built vocabulary and merges.
    ///
    /// # Arguments
    ///
    /// * `vocab` - Token to ID mapping
    /// * `merges` - Ordered list of merge rules
    #[must_use]
    pub fn from_vocab(vocab: HashMap<String, u32>, merges: Vec<(String, String)>) -> Self {
        let inverse_vocab: HashMap<u32, String> =
            vocab.iter().map(|(k, v)| (*v, k.clone())).collect();
        Self {
            vocab,
            inverse_vocab,
            merges,
            special_tokens: SpecialTokens::default(),
            end_of_word: "</w>".to_string(),
            byte_level: false,
        }
    }

    /// Load a BPE tokenizer from `HuggingFace` vocab.json and merges.txt files.
    ///
    /// This is the standard format used by GPT-2, Whisper, and many other models.
    ///
    /// # Arguments
    ///
    /// * `vocab_json` - JSON content of vocab.json (token -> id mapping)
    /// * `merges_txt` - Content of merges.txt (one merge per line)
    ///
    /// # Returns
    ///
    /// * `Ok(BpeTokenizer)` - Loaded tokenizer
    /// * `Err(AprenderError)` - If parsing fails
    ///
    /// # Examples
    ///
    /// ```
    /// use aprender::text::tokenize::BpeTokenizer;
    ///
    /// let vocab_json = r#"{"hello": 0, "world": 1, "<|endoftext|>": 2}"#;
    /// let merges_txt = "h e\nhe l\nhel lo";
    ///
    /// let tokenizer = BpeTokenizer::from_huggingface(vocab_json, merges_txt)
    ///     .expect("loading should succeed");
    /// assert_eq!(tokenizer.vocab_size(), 3);
    /// ```
    ///
    /// # Format Details
    ///
    /// The vocab.json file is a JSON object mapping tokens to IDs:
    /// ```json
    /// {"hello": 0, "world": 1, "<|endoftext|>": 50256}
    /// ```
    ///
    /// The merges.txt file contains one merge rule per line:
    /// ```text
    /// #version: 0.2
    /// h e
    /// he l
    /// hel lo
    /// ```
    ///
    /// # References
    ///
    /// - Sennrich et al. (2016): Neural Machine Translation of Rare Words with Subword Units
    /// - `HuggingFace` Tokenizers: <https://huggingface.co/docs/tokenizers>
    pub fn from_huggingface(vocab_json: &str, merges_txt: &str) -> Result<Self, AprenderError> {
        // Parse vocab.json - simple JSON parsing without external dependency
        let vocab = Self::parse_vocab_json(vocab_json)?;

        // Parse merges.txt
        let merges = Self::parse_merges_txt(merges_txt);

        // Detect end-of-word marker from vocab (GPT-2 uses "Ġ", others use "</w>")
        let end_of_word = if vocab.keys().any(|k| k.contains("Ġ")) {
            "Ġ".to_string()
        } else {
            "</w>".to_string()
        };

        // Detect special tokens from vocab
        let unk = vocab
            .keys()
            .find(|k| k.contains("unk") || k.contains("UNK"))
            .cloned()
            .unwrap_or_else(|| "<unk>".to_string());

        let eos = vocab
            .keys()
            .find(|k| k.contains("endoftext") || k.contains("</s>") || k.contains("eos"))
            .cloned();

        let bos = vocab
            .keys()
            .find(|k| k.contains("startoftext") || k.contains("<s>") || k.contains("bos"))
            .cloned();

        let pad = vocab
            .keys()
            .find(|k| k.contains("pad") || k.contains("PAD"))
            .cloned();

        let special_tokens = SpecialTokens { unk, bos, eos, pad };

        let inverse_vocab: HashMap<u32, String> =
            vocab.iter().map(|(k, v)| (*v, k.clone())).collect();

        // Auto-detect byte-level mode: GPT-2-family vocabs use `Ġ` as the
        // byte-encoded space and are byte-level everywhere else too.
        let byte_level = end_of_word == "Ġ";

        Ok(Self {
            vocab,
            inverse_vocab,
            merges,
            special_tokens,
            end_of_word,
            byte_level,
        })
    }

    /// Parse vocab.json content into a `HashMap`.
    ///
    /// Simple JSON parsing without external dependencies. Handles basic JSON format:
    /// `{"token1": 0, "token2": 1, ...}`
    fn parse_vocab_json(json: &str) -> Result<HashMap<String, u32>, AprenderError> {
        let json = json.trim();
        if !json.starts_with('{') || !json.ends_with('}') {
            return Err(AprenderError::Serialization(
                "Invalid vocab.json: must be a JSON object".to_string(),
            ));
        }

        let mut vocab = HashMap::new();
        let content = &json[1..json.len() - 1]; // Remove { and }

        if content.trim().is_empty() {
            return Ok(vocab);
        }

        // Parse key-value pairs
        let chars = content.chars();
        let mut in_string = false;
        let mut escape_next = false;
        let mut current_key = String::new();
        let mut current_value = String::new();
        let mut parsing_key = true;

        for c in chars {
            if escape_next {
                if parsing_key {
                    current_key.push(c);
                } else {
                    current_value.push(c);
                }
                escape_next = false;
                continue;
            }

            match c {
                '\\' => {
                    escape_next = true;
                }
                '"' => {
                    in_string = !in_string;
                }
                ':' if !in_string => {
                    parsing_key = false;
                }
                ',' if !in_string => {
                    // End of pair
                    let key = current_key.trim().to_string();
                    let value: u32 = current_value.trim().parse().map_err(|_| {
                        AprenderError::Serialization(format!(
                            "Invalid token ID for '{key}': '{current_value}'"
                        ))
                    })?;

                    if !key.is_empty() {
                        vocab.insert(key, value);
                    }

                    current_key.clear();
                    current_value.clear();
                    parsing_key = true;
                }
                _ if in_string => {
                    if parsing_key {
                        current_key.push(c);
                    } else {
                        current_value.push(c);
                    }
                }
                _ if !in_string && !c.is_whitespace()
                    && !parsing_key => {
                        current_value.push(c);
                    }
                _ => {}
            }
        }

        // Handle last pair
        let key = current_key.trim().to_string();
        if !key.is_empty() && !current_value.is_empty() {
            let value: u32 = current_value.trim().parse().map_err(|_| {
                AprenderError::Serialization(format!(
                    "Invalid token ID for '{key}': '{current_value}'"
                ))
            })?;
            vocab.insert(key, value);
        }

        Ok(vocab)
    }

    /// Parse merges.txt content into a list of merge rules.
    ///
    /// The format is one merge per line: "token1 token2"
    /// Lines starting with # are treated as comments.
    fn parse_merges_txt(content: &str) -> Vec<(String, String)> {
        let mut merges = Vec::new();

        for line in content.lines() {
            let line = line.trim();

            // Skip empty lines and comments
            if line.is_empty() || line.starts_with('#') {
                continue;
            }

            // Split on first space
            let parts: Vec<&str> = line.splitn(2, ' ').collect();
            if parts.len() != 2 {
                continue; // Skip malformed lines
            }

            let left = parts[0].to_string();
            let right = parts[1].to_string();

            if !left.is_empty() && !right.is_empty() {
                merges.push((left, right));
            }
        }

        merges
    }

    /// Check if a token is a special token (UNK, BOS, EOS, PAD).
    #[must_use]
    pub fn is_special_token(&self, token: &str) -> bool {
        token == self.special_tokens.unk
            || self.special_tokens.bos.as_deref() == Some(token)
            || self.special_tokens.eos.as_deref() == Some(token)
            || self.special_tokens.pad.as_deref() == Some(token)
    }

    /// Get the EOS token if configured.
    #[must_use]
    pub fn eos_token(&self) -> Option<&str> {
        self.special_tokens.eos.as_deref()
    }

    /// Get the BOS token if configured.
    #[must_use]
    pub fn bos_token(&self) -> Option<&str> {
        self.special_tokens.bos.as_deref()
    }

    /// Get the UNK token.
    #[must_use]
    pub fn unk_token(&self) -> &str {
        &self.special_tokens.unk
    }

    /// Get the end-of-word marker used by this tokenizer.
    ///
    /// Returns `</w>` for standard BPE or "Ġ" for GPT-2 style tokenizers.
    #[must_use]
    pub fn end_of_word_marker(&self) -> &str {
        &self.end_of_word
    }
}

/// A candidate merge in the max-heap: the larger count wins, then the smaller
/// `(left_id, right_id)`.
#[derive(Clone, Copy, PartialEq, Eq)]
struct BpeHeapEntry {
    count: i64,
    pair: (u32, u32),
}

impl Ord for BpeHeapEntry {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.count
            .cmp(&other.count)
            .then_with(|| other.pair.cmp(&self.pair))
    }
}

impl PartialOrd for BpeHeapEntry {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

/// Pair counts of the corpus, which words hold each pair, and a heap of candidates.
///
/// `counts[p]` is the number of times `p` stands next to each other, summed over the
/// words with their multiplicities. The heap holds an entry with the current count of
/// every pair whose count is positive, and may hold stale ones besides.
struct BpePairIndex {
    counts: HashMap<(u32, u32), i64>,
    words: HashMap<(u32, u32), std::collections::HashSet<usize>>,
    heap: std::collections::BinaryHeap<BpeHeapEntry>,
}

impl BpePairIndex {
    fn new(words: &[(Vec<u32>, u64)]) -> Self {
        let mut counts: HashMap<(u32, u32), i64> = HashMap::new();
        let mut index: HashMap<(u32, u32), std::collections::HashSet<usize>> = HashMap::new();
        for (ix, (ids, mult)) in words.iter().enumerate() {
            for w in ids.windows(2) {
                *counts.entry((w[0], w[1])).or_insert(0) += *mult as i64;
                index.entry((w[0], w[1])).or_default().insert(ix);
            }
        }
        let heap = counts
            .iter()
            .map(|(&pair, &count)| BpeHeapEntry { count, pair })
            .collect();
        Self {
            counts,
            words: index,
            heap,
        }
    }

    /// The pair with the largest count, the smaller pair on equal counts, or `None`
    /// when no pair is left. Entries whose count is no longer current are dropped.
    fn pop_best(&mut self) -> Option<(u32, u32)> {
        while let Some(entry) = self.heap.pop() {
            if entry.count > 0 && self.counts.get(&entry.pair) == Some(&entry.count) {
                return Some(entry.pair);
            }
        }
        None
    }

    /// Replaces the pairs of word `ix`, `old` before the merge and `new` after it,
    /// in the counts and in the word index, and lists every pair it touched.
    fn replace_word(
        &mut self,
        ix: usize,
        mult: i64,
        old: &mut Vec<(u32, u32)>,
        new: &mut Vec<(u32, u32)>,
        touched: &mut Vec<(u32, u32)>,
    ) {
        for p in old.iter() {
            *self.counts.entry(*p).or_insert(0) -= mult;
        }
        for p in new.iter() {
            *self.counts.entry(*p).or_insert(0) += mult;
        }
        old.sort_unstable();
        old.dedup();
        new.sort_unstable();
        new.dedup();
        for p in old.iter().filter(|p| new.binary_search(p).is_err()) {
            if let Some(set) = self.words.get_mut(p) {
                set.remove(&ix);
            }
        }
        for p in new.iter().filter(|p| old.binary_search(p).is_err()) {
            self.words.entry(*p).or_default().insert(ix);
        }
        touched.extend_from_slice(old);
        touched.extend_from_slice(new);
    }

    /// Pushes one entry with the current count for each touched pair still present.
    fn refresh(&mut self, touched: &mut Vec<(u32, u32)>) {
        touched.sort_unstable();
        touched.dedup();
        for p in touched.iter() {
            let count = self.counts.get(p).copied().unwrap_or(0);
            if count > 0 {
                self.heap.push(BpeHeapEntry { count, pair: *p });
            }
        }
        touched.clear();
    }
}

/// Merges every non-overlapping `(a, b)` of `ids`, left to right, into `merged`.
fn bpe_merge_word(ids: &mut Vec<u32>, a: u32, b: u32, merged: u32) {
    let mut write = 0;
    let mut read = 0;
    while read < ids.len() {
        if read + 1 < ids.len() && ids[read] == a && ids[read + 1] == b {
            ids[write] = merged;
            read += 2;
        } else {
            ids[write] = ids[read];
            read += 1;
        }
        write += 1;
    }
    ids.truncate(write);
}

/// Learns merges until the vocabulary holds `vocab_size` tokens or no pair is left.
///
/// Each step takes the most frequent adjacent pair (the smaller `(left_id, right_id)`
/// on equal counts), as recounting the whole corpus would, but keeps the counts
/// up to date instead: a merge visits only the words that hold the pair.
fn bpe_merge_loop(
    mut words: Vec<(Vec<u32>, u64)>,
    vocab: &mut HashMap<String, u32>,
    next_id: &mut u32,
    vocab_size: usize,
) -> Vec<(String, String)> {
    let mut id_to_token: HashMap<u32, String> =
        vocab.iter().map(|(k, v)| (*v, k.clone())).collect();
    let mut index = BpePairIndex::new(&words);
    let mut merges: Vec<(String, String)> = Vec::new();
    let (mut old, mut new, mut touched, mut affected) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());

    while vocab.len() < vocab_size {
        let Some((a, b)) = index.pop_best() else {
            break;
        };
        let left = id_to_token.get(&a).cloned().unwrap_or_default();
        let right = id_to_token.get(&b).cloned().unwrap_or_default();
        let merged = format!("{left}{right}");
        let merged_id = *vocab.entry(merged.clone()).or_insert_with(|| {
            let id = *next_id;
            *next_id += 1;
            id
        });
        id_to_token.entry(merged_id).or_insert(merged);
        merges.push((left, right));

        affected.clear();
        if let Some(set) = index.words.get(&(a, b)) {
            affected.extend(set.iter().copied());
        }
        for &ix in &affected {
            let (ids, mult) = &mut words[ix];
            old.clear();
            old.extend(ids.windows(2).map(|w| (w[0], w[1])));
            bpe_merge_word(ids, a, b, merged_id);
            new.clear();
            new.extend(ids.windows(2).map(|w| (w[0], w[1])));
            index.replace_word(ix, *mult as i64, &mut old, &mut new, &mut touched);
        }
        index.refresh(&mut touched);
        index.counts.remove(&(a, b));
        index.words.remove(&(a, b));
    }
    merges
}
