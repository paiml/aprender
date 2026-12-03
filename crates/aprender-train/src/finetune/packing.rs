//! Padding-free packing plan (FT-32, first slice).
//!
//! A pure function from sequence lengths to batches. No trainer wiring here.

/// One packed batch: the sequences it holds and the position id of every token.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackedBatch {
    /// Indices into the input `lens`, in input order.
    pub seq_indices: Vec<usize>,
    /// Position id of every token in the batch. Restarts at 0 for each sequence.
    pub position_ids: Vec<u32>,
}

/// Packs sequences into batches of at most `max_tokens` tokens, next-fit in input order:
/// a sequence joins the current batch while the total stays within `max_tokens`, else it
/// starts a new one. A length of 0 or above `max_tokens` is an error.
pub fn pack_sequences(lens: &[usize], max_tokens: usize) -> Result<Vec<PackedBatch>, String> {
    if let Some((i, &len)) = lens.iter().enumerate().find(|(_, &l)| l == 0 || l > max_tokens) {
        return Err(format!("sequence {i} has length {len}, outside 1..={max_tokens}"));
    }
    let empty = || PackedBatch { seq_indices: Vec::new(), position_ids: Vec::new() };
    let mut batches = Vec::new();
    let mut cur = empty();
    let mut used = 0usize;
    for (i, &len) in lens.iter().enumerate() {
        if used + len > max_tokens {
            batches.push(std::mem::replace(&mut cur, empty()));
            used = 0;
        }
        cur.seq_indices.push(i);
        for p in 0..len {
            cur.position_ids.push(u32::try_from(p).map_err(|e| e.to_string())?);
        }
        used += len;
    }
    if !cur.seq_indices.is_empty() {
        batches.push(cur);
    }
    Ok(batches)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// FT-32: positions restart at 0 for each sequence, and a sequence that would overflow
    /// the batch starts a new one.
    #[test]
    fn pack_restarts_positions_per_sequence() {
        let batches = pack_sequences(&[3, 2, 4], 5).expect("valid lengths must pack");
        assert_eq!(batches.len(), 2);
        assert_eq!(batches[0].seq_indices, vec![0, 1]);
        assert_eq!(batches[0].position_ids, vec![0, 1, 2, 0, 1]);
        assert_eq!(batches[1].seq_indices, vec![2]);
        assert_eq!(batches[1].position_ids, vec![0, 1, 2, 3]);
    }

    #[test]
    fn zero_or_oversize_length_is_refused() {
        assert!(pack_sequences(&[0], 5).is_err(), "a zero-length sequence must be refused");
        assert!(pack_sequences(&[6], 5).is_err(), "a sequence above max_tokens must be refused");
        assert_eq!(pack_sequences(&[], 5).expect("empty input packs to nothing"), vec![]);
    }

    #[test]
    fn length_equal_to_max_is_accepted_and_flushes() {
        // Pins `l > max_tokens` (a `>=` mutant refuses len == max) and the
        // full-batch-flush-before-next-sequence path.
        assert_eq!(
            pack_sequences(&[5, 1], 5).expect("len == max packs"),
            vec![
                PackedBatch { seq_indices: vec![0], position_ids: vec![0, 1, 2, 3, 4] },
                PackedBatch { seq_indices: vec![1], position_ids: vec![0] },
            ]
        );
    }
}
