//! `RecursiveChunker` cuts a document into byte ranges. The version that built
//! a string per chunk is the reference for the contents.

use super::*;

struct Reference {
    separators: Vec<String>,
    chunk_size: usize,
    overlap: usize,
}

impl Reference {
    fn split_text(&self, text: &str, separator_idx: usize) -> Vec<String> {
        if text.len() <= self.chunk_size {
            return vec![text.to_string()];
        }

        if separator_idx >= self.separators.len() {
            // Fallback: split by characters
            return self.split_by_chars(text);
        }

        let separator = &self.separators[separator_idx];
        let parts: Vec<&str> = text.split(separator).collect();

        if parts.len() == 1 {
            // Separator not found, try next
            return self.split_text(text, separator_idx + 1);
        }

        self.merge_splits(&parts, separator, separator_idx)
    }

    fn merge_splits(&self, parts: &[&str], separator: &str, separator_idx: usize) -> Vec<String> {
        let mut chunks = Vec::new();
        let mut current = String::new();

        for part in parts {
            let potential = if current.is_empty() {
                (*part).to_string()
            } else {
                format!("{current}{separator}{part}")
            };

            if potential.len() <= self.chunk_size {
                current = potential;
            } else if current.is_empty() {
                // Single part too large, recurse
                chunks.extend(self.split_text(part, separator_idx + 1));
            } else {
                chunks.push(current);
                current = (*part).to_string();
            }
        }

        if !current.is_empty() {
            if current.len() <= self.chunk_size {
                chunks.push(current);
            } else {
                chunks.extend(self.split_text(&current, separator_idx + 1));
            }
        }

        chunks
    }

    fn split_by_chars(&self, text: &str) -> Vec<String> {
        let chars: Vec<char> = text.chars().collect();
        let mut chunks = Vec::new();
        let mut start = 0;

        while start < chars.len() {
            let end = (start + self.chunk_size).min(chars.len());
            let chunk: String = chars[start..end].iter().collect();
            chunks.push(chunk);

            if end >= chars.len() {
                break;
            }

            // Move start, accounting for overlap
            start = if end > self.overlap { end - self.overlap } else { end };
        }

        chunks
    }

    fn apply_overlap(&self, chunks: Vec<String>) -> Vec<String> {
        if self.overlap == 0 || chunks.len() <= 1 {
            return chunks;
        }

        let mut result = Vec::with_capacity(chunks.len());
        for (i, chunk) in chunks.iter().enumerate() {
            if i == 0 {
                result.push(chunk.clone());
            } else {
                // Add overlap from previous chunk
                let prev = &chunks[i - 1];
                let overlap_text = if prev.len() > self.overlap {
                    let start = prev.len() - self.overlap;
                    let start = ceil_char_boundary(prev, start);
                    &prev[start..]
                } else {
                    prev.as_str()
                };
                result.push(format!("{overlap_text}{chunk}"));
            }
        }
        result
    }

    fn contents(&self, text: &str) -> Vec<String> {
        self.apply_overlap(self.split_text(text, 0))
    }
}

fn next_rand(state: &mut u64) -> usize {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    (*state >> 16) as usize
}

fn random_text(state: &mut u64, pieces: usize) -> String {
    const PIECES: [&str; 12] = [
        "\n\n",
        "\n",
        ". ",
        " ",
        " ",
        " ",
        "a",
        "word",
        "\u{e9}t\u{e9}",
        "\u{4e16}",
        "longerword",
        ".",
    ];
    (0..pieces).map(|_| PIECES[next_rand(state) % PIECES.len()]).collect()
}

#[test]
fn contents_match_the_reference_and_spans_hold_them() {
    let mut state = 0x2545_F491_4F6C_DD1D;
    for case in 0..400 {
        let pieces = 1 + next_rand(&mut state) % 120;
        let text = random_text(&mut state, pieces);
        let chunk_size = 2 + next_rand(&mut state) % 40;
        let overlap = [0, 1, chunk_size / 4, chunk_size / 2][case % 4];
        let mut chunker = RecursiveChunker::new(chunk_size, overlap);
        if case % 5 == 0 {
            chunker = chunker.with_separators(vec!["word".to_string(), String::new()]);
        }
        let reference = Reference { separators: chunker.separators.clone(), chunk_size, overlap };
        let chunks = chunker.chunk(&Document::new(text.clone())).unwrap();
        let contents: Vec<&str> = chunks.iter().map(|c| c.content.as_str()).collect();
        assert_eq!(contents, reference.contents(&text), "{chunk_size} {overlap} {text:?}");

        let plain = reference.split_text(&text, 0);
        for (chunk, own) in chunks.iter().zip(&plain) {
            let span = &text[chunk.start_offset..chunk.end_offset];
            assert!(span.ends_with(own.as_str()), "{span:?} {own:?}");
            if overlap == 0 {
                assert_eq!(span, chunk.content);
            }
        }
        assert!(chunks.windows(2).all(|w| w[0].start_offset <= w[1].start_offset));
    }
}

/// The offsets used to be those of the search start: 0..10, 1..13 and 2..14.
#[test]
fn overlapping_chunks_carry_their_place_in_the_document() {
    let text = "first part. second one. third part";
    let chunks = RecursiveChunker::new(11, 2).chunk(&Document::new(text.to_string())).unwrap();
    let got: Vec<_> =
        chunks.iter().map(|c| (c.content.as_str(), c.start_offset, c.end_offset)).collect();
    assert_eq!(got, [("first part", 0, 10), ("rtsecond one", 8, 22), ("nethird part", 20, 34)]);
}

/// A repeated line has its own offsets, not those of its first occurrence.
#[test]
fn equal_chunks_have_different_offsets() {
    let text = "aa aa\n\nbb aa aa";
    let chunks = RecursiveChunker::new(5, 0).chunk(&Document::new(text.to_string())).unwrap();
    let got: Vec<_> =
        chunks.iter().map(|c| (c.content.as_str(), c.start_offset, c.end_offset)).collect();
    assert_eq!(got, [("aa aa", 0, 5), ("bb aa", 7, 12), ("aa", 13, 15)]);
}
