//! MAP-8 per-connection session (PMAT-7553, epic #7507). Target-neutral: it turns feed
//! state into encoded frames and never touches a socket.
//!
//! Protocol: the client sends [`Hello`] with its `last_seen_seq` and the server epoch it last
//! saw. [`Session::hello`] answers with the resume frames: Batch frames when the ring still
//! reaches back, otherwise one Snapshot. A client whose epoch differs from the server's
//! always gets a Snapshot, whatever its seq. After that the route forwards each live batch
//! through [`Session::live`], which drops anything the resume already covered.

use super::codec::{encode_batch, encode_snapshot, Hello};
use super::{hash_values, Batch, FeedError, FeedHub, Resume};

/// One connection's view of one column.
#[derive(Debug)]
pub struct Session {
    column: String,
    server_epoch: u64,
    sent_seq: u64,
}

/// A live batch arrived out of order: a batch was missed on this connection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionGap {
    /// The seq the session needed next.
    pub expected: u64,
    /// The seq that arrived.
    pub got: u64,
}

impl std::fmt::Display for SessionGap {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "live batch {} arrived, expected {}",
            self.got, self.expected
        )
    }
}

impl std::error::Error for SessionGap {}

impl Session {
    /// A session for `column` on a server whose restart id is `server_epoch`. Nothing sent yet.
    #[must_use]
    pub fn new(column: &str, server_epoch: u64) -> Self {
        Self {
            column: column.to_owned(),
            server_epoch,
            sent_seq: 0,
        }
    }

    /// Seq of the last frame this session has sent (or resumed to).
    #[must_use]
    pub fn sent_seq(&self) -> u64 {
        self.sent_seq
    }

    fn snapshot(&self, seq: u64, values: &[f32]) -> Vec<u8> {
        encode_snapshot(seq, hash_values(values), self.server_epoch, values)
    }

    /// Answer a Hello: the encoded resume frames, in send order. Advances `sent_seq`
    /// to the column's seq.
    ///
    /// # Errors
    /// Returns [`FeedError::UnknownColumn`] if the column is not registered.
    pub fn hello(&mut self, feed: &FeedHub, hello: Hello) -> Result<Vec<Vec<u8>>, FeedError> {
        let unknown = || FeedError::UnknownColumn(self.column.clone());
        let seq = feed.seq(&self.column).ok_or_else(unknown)?;
        let frames = if hello.epoch == self.server_epoch {
            match feed
                .resume(&self.column, hello.last_seen_seq)
                .ok_or_else(unknown)?
            {
                Resume::Replay(batches) => batches.iter().map(encode_batch).collect(),
                Resume::Snapshot { seq, values } => vec![self.snapshot(seq, &values)],
            }
        } else {
            // A different server incarnation: the client's seq means nothing here, so the
            // only safe resume is the whole column.
            let values = feed.values(&self.column).ok_or_else(unknown)?;
            vec![self.snapshot(seq, values)]
        };
        self.sent_seq = seq;
        Ok(frames)
    }

    /// Forward one live batch. `Ok(None)` if the resume already covered it, `Ok(Some(frame))`
    /// if it is the next batch, [`SessionGap`] if a batch was skipped.
    ///
    /// # Errors
    /// Returns [`SessionGap`] when `batch.seq` is beyond `sent_seq + 1`.
    pub fn live(&mut self, batch: &Batch) -> Result<Option<Vec<u8>>, SessionGap> {
        if batch.seq <= self.sent_seq {
            return Ok(None);
        }
        let expected = self.sent_seq.saturating_add(1);
        if batch.seq != expected {
            return Err(SessionGap {
                expected,
                got: batch.seq,
            });
        }
        self.sent_seq = batch.seq;
        Ok(Some(encode_batch(batch)))
    }
}
