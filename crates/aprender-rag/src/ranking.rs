//! Ranking of scored chunks that does not depend on hash map order

use crate::ChunkId;
use std::cmp::Ordering;
use std::collections::HashMap;

/// Sum of scores per chunk, in the order the chunks were first added
#[derive(Debug, Default)]
pub(crate) struct ScoreTable {
    rows: Vec<(ChunkId, f32)>,
    row_of: HashMap<ChunkId, usize>,
}

impl ScoreTable {
    /// Add `score` to the total of a chunk
    pub(crate) fn add(&mut self, id: ChunkId, score: f32) {
        let next = self.rows.len();
        let row = *self.row_of.entry(id).or_insert(next);
        if row == next {
            self.rows.push((id, 0.0));
        }
        self.rows[row].1 += score;
    }

    /// The chunks by descending score. Equal scores keep the order in which the
    /// chunks were first added.
    pub(crate) fn into_ranked(mut self) -> Vec<(ChunkId, f32)> {
        self.rows.sort_by(|a, b| by_score_desc(a.1, b.1));
        self.rows
    }
}

/// Higher scores first, NaN last
pub(crate) fn by_score_desc(a: f32, b: f32) -> Ordering {
    b.partial_cmp(&a).unwrap_or_else(|| a.is_nan().cmp(&b.is_nan()))
}
