//! Column feed hub for realtime maps (APR-MAP-001, MAP-8 slice 1, row #7516;
//! hardened under PMAT-7552).
//!
//! The feed itself is headless: no socket, no network code. The wire layer (`codec`,
//! `session`, and the `server`-gated `route`) is built on top of it. Each named f32
//! column carries a monotonic sequence number and a bounded ring of recent
//! change batches. A client that last saw `seq` resumes by replay when the
//! ring still holds the batches after it, and otherwise takes a full snapshot.
//! A deterministic column hash lets the client verify its mirror after a resume.

use std::collections::{BTreeMap, VecDeque};
use std::fmt;

/// One applied change batch: the sequence number it was assigned and the
/// `(cell, value)` pairs it wrote.
#[derive(Debug, Clone, PartialEq)]
pub struct Batch {
    /// Sequence number assigned by the hub.
    pub seq: u64,
    /// Cell writes, in order.
    pub changes: Vec<(u32, f32)>,
}

/// What a client gets back from [`FeedHub::resume`].
#[derive(Debug, Clone, PartialEq)]
pub enum Resume {
    /// The ring still holds every batch after the client's `last_seen`, in order.
    Replay(Vec<Batch>),
    /// The ring no longer reaches back to `last_seen` (or the client is ahead
    /// of the server): the full column at `seq`.
    Snapshot {
        /// Sequence number the snapshot is taken at.
        seq: u64,
        /// Every cell value of the column.
        values: Vec<f32>,
    },
}

/// Why a hub operation was refused. A refused call changes nothing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FeedError {
    /// No column with this name is registered.
    UnknownColumn(String),
    /// A cell index is not below the column length.
    CellOutOfRange {
        /// The offending cell index.
        cell: u32,
        /// The column length.
        cells: usize,
    },
    /// A column with this name is already registered; the existing column is
    /// left unchanged.
    DuplicateColumn(String),
}

impl fmt::Display for FeedError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownColumn(name) => write!(f, "no column named `{name}`"),
            Self::CellOutOfRange { cell, cells } => {
                write!(
                    f,
                    "cell {cell} is out of range for a column of {cells} cells"
                )
            },
            Self::DuplicateColumn(name) => write!(f, "column `{name}` is already registered"),
        }
    }
}

impl std::error::Error for FeedError {}

/// Why a [`Mirror`] refused a batch or a replay. A refused call changes nothing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MirrorError {
    /// The batch is past the next expected sequence number, so batches are missing.
    Gap {
        /// The sequence number the mirror had caught up to.
        have: u64,
        /// The sequence number of the refused batch.
        got: u64,
    },
    /// A cell index is not below the mirror's length.
    CellOutOfRange {
        /// The offending cell index.
        cell: u32,
        /// The mirror's length.
        cells: usize,
    },
}

impl fmt::Display for MirrorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Gap { have, got } => write!(
                f,
                "batch {got} leaves a gap after seq {have}: batches {} to {} are missing",
                have + 1,
                got - 1
            ),
            Self::CellOutOfRange { cell, cells } => {
                write!(
                    f,
                    "cell {cell} is out of range for a mirror of {cells} cells"
                )
            },
        }
    }
}

impl std::error::Error for MirrorError {}

#[derive(Debug)]
struct Column {
    values: Vec<f32>,
    seq: u64,
    ring: VecDeque<Batch>,
}

/// A set of named f32 columns with a bounded change ring per column.
#[derive(Debug)]
pub struct FeedHub {
    ring_cap: usize,
    columns: BTreeMap<String, Column>,
}

impl FeedHub {
    /// A hub that keeps the last `ring_cap` batches per column (at least 1).
    #[must_use]
    pub fn new(ring_cap: usize) -> Self {
        Self {
            ring_cap: ring_cap.max(1),
            columns: BTreeMap::new(),
        }
    }

    /// Create a column of `cells` cells, all `0.0`, at sequence 0.
    ///
    /// A name that is already registered is refused with
    /// [`FeedError::DuplicateColumn`]: the existing column keeps its values,
    /// its sequence number and its ring.
    pub fn register(&mut self, name: &str, cells: usize) -> Result<(), FeedError> {
        if self.columns.contains_key(name) {
            return Err(FeedError::DuplicateColumn(name.to_owned()));
        }
        self.columns.insert(
            name.to_owned(),
            Column {
                values: vec![0.0; cells],
                seq: 0,
                ring: VecDeque::new(),
            },
        );
        Ok(())
    }

    /// Apply a batch to `column` and return its new sequence number.
    /// Every cell is checked before any is written, so a refused batch is a no-op.
    pub fn apply(&mut self, column: &str, changes: &[(u32, f32)]) -> Result<u64, FeedError> {
        let ring_cap = self.ring_cap;
        let col = self
            .columns
            .get_mut(column)
            .ok_or_else(|| FeedError::UnknownColumn(column.to_owned()))?;
        let cells = col.values.len();
        if let Some(&(cell, _)) = changes.iter().find(|(c, _)| *c as usize >= cells) {
            return Err(FeedError::CellOutOfRange { cell, cells });
        }
        for &(cell, value) in changes {
            col.values[cell as usize] = value;
        }
        col.seq += 1;
        col.ring.push_back(Batch {
            seq: col.seq,
            changes: changes.to_vec(),
        });
        while col.ring.len() > ring_cap {
            col.ring.pop_front();
        }
        Ok(col.seq)
    }

    /// Current sequence number of `column`, if it exists.
    #[must_use]
    pub fn seq(&self, column: &str) -> Option<u64> {
        self.columns.get(column).map(|c| c.seq)
    }

    /// Current cell values of `column`, if it exists.
    #[must_use]
    pub fn values(&self, column: &str) -> Option<&[f32]> {
        self.columns.get(column).map(|c| c.values.as_slice())
    }

    /// What a client that last saw `last_seen` needs to catch up.
    #[must_use]
    pub fn resume(&self, column: &str, last_seen: u64) -> Option<Resume> {
        let col = self.columns.get(column)?;
        if last_seen > col.seq {
            return Some(snapshot(col));
        }
        if last_seen == col.seq {
            return Some(Resume::Replay(Vec::new()));
        }
        // The ring holds contiguous seqs ending at `col.seq`, so it reaches
        // back far enough exactly when its oldest seq is at most `last_seen + 1`.
        match col.ring.front() {
            Some(oldest) if oldest.seq <= last_seen + 1 => Some(Resume::Replay(
                col.ring
                    .iter()
                    .filter(|b| b.seq > last_seen)
                    .cloned()
                    .collect(),
            )),
            _ => Some(snapshot(col)),
        }
    }

    /// Deterministic FNV-1a hash over the column's value bits.
    #[must_use]
    pub fn hash(&self, column: &str) -> Option<u64> {
        self.columns.get(column).map(|c| hash_values(&c.values))
    }
}

fn snapshot(col: &Column) -> Resume {
    Resume::Snapshot {
        seq: col.seq,
        values: col.values.clone(),
    }
}

/// FNV-1a over the little-endian bit pattern of each value.
#[must_use]
pub fn hash_values(values: &[f32]) -> u64 {
    const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    values
        .iter()
        .flat_map(|v| v.to_bits().to_le_bytes())
        .fold(OFFSET, |h, b| (h ^ u64::from(b)).wrapping_mul(PRIME))
}

/// A client-side mirror of one column, kept in step by [`Resume`] results and
/// by single batches.
#[derive(Debug, Clone, PartialEq)]
pub struct Mirror {
    /// Sequence number the mirror has caught up to.
    pub seq: u64,
    /// Mirrored cell values.
    pub values: Vec<f32>,
}

/// Decide whether `batch` is new to a mirror at `seq` with `cells` cells.
/// `Ok(false)` means it is already included; `Ok(true)` means it applies;
/// an error means it must not be applied.
fn admit(seq: u64, cells: usize, batch: &Batch) -> Result<bool, MirrorError> {
    if batch.seq <= seq {
        return Ok(false);
    }
    if batch.seq - seq > 1 {
        return Err(MirrorError::Gap {
            have: seq,
            got: batch.seq,
        });
    }
    if let Some(&(cell, _)) = batch.changes.iter().find(|(c, _)| *c as usize >= cells) {
        return Err(MirrorError::CellOutOfRange { cell, cells });
    }
    Ok(true)
}

impl Mirror {
    /// A mirror that starts from a snapshot.
    #[must_use]
    pub fn from_snapshot(seq: u64, values: Vec<f32>) -> Self {
        Self { seq, values }
    }

    /// Bring the mirror up to date with a resume result. A refused replay
    /// changes nothing: the whole replay is checked before any batch is written.
    pub fn apply_resume(&mut self, resume: &Resume) -> Result<(), MirrorError> {
        match resume {
            Resume::Snapshot { seq, values } => {
                self.seq = *seq;
                self.values.clone_from(values);
                Ok(())
            },
            Resume::Replay(batches) => {
                let cells = self.values.len();
                let mut seq = self.seq;
                let mut fresh = Vec::new();
                for b in batches {
                    if admit(seq, cells, b)? {
                        seq = b.seq;
                        fresh.push(b);
                    }
                }
                for b in fresh {
                    self.write(b);
                }
                Ok(())
            },
        }
    }

    /// Apply one batch. Batches at or before the mirror's `seq` are already
    /// included and are skipped. A batch past the next expected seq (a gap)
    /// or with a cell out of range is refused and changes nothing.
    pub fn apply_batch(&mut self, batch: &Batch) -> Result<(), MirrorError> {
        if admit(self.seq, self.values.len(), batch)? {
            self.write(batch);
        }
        Ok(())
    }

    /// Write a batch that [`admit`] has already accepted.
    fn write(&mut self, batch: &Batch) {
        for &(cell, value) in &batch.changes {
            self.values[cell as usize] = value;
        }
        self.seq = batch.seq;
    }

    /// Hash of the mirror's values, comparable with [`FeedHub::hash`].
    #[must_use]
    pub fn hash(&self) -> u64 {
        hash_values(&self.values)
    }
}

pub mod codec;
#[cfg(feature = "server")]
pub mod route;
pub mod session;

#[cfg(test)]
mod codec_prop_tests;
#[cfg(test)]
mod codec_tests;
#[cfg(all(test, feature = "server"))]
mod route_tests;
#[cfg(test)]
mod session_tests;
#[cfg(test)]
mod tests;
