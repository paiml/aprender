//! MAP-8 WebSocket route `/map/feed/:column` (PMAT-7553, epic #7507).
//!
//! A thin axum handler over [`super::session::Session`]. Server feature only; all
//! encoding and resume logic lives in the target-neutral modules. The shared state is
//! [`SharedFeed`]: the headless [`FeedHub`] behind a lock, the server epoch, and the live
//! broadcast channel.

use std::sync::{Arc, Mutex, MutexGuard};

use axum::Router;
use tokio::sync::broadcast;

use super::{Batch, FeedError, FeedHub};

/// A batch applied to a named column, as broadcast to live connections.
#[derive(Debug, Clone, PartialEq)]
pub struct LiveBatch {
    /// Column the batch was applied to.
    pub column: String,
    /// The applied batch, with its seq.
    pub batch: Batch,
}

/// Shared server state: the feed, the server epoch, and the live broadcast channel.
#[derive(Clone)]
pub struct SharedFeed {
    hub: Arc<Mutex<FeedHub>>,
    epoch: u64,
    live: broadcast::Sender<LiveBatch>,
}

impl SharedFeed {
    /// Wrap `hub` for serving. `epoch` is this server incarnation's restart id, chosen by the
    /// caller so tests are deterministic. `live_capacity` bounds the live channel.
    #[must_use]
    pub fn new(_hub: FeedHub, _epoch: u64, _live_capacity: usize) -> Self {
        todo!("RED: route not implemented")
    }

    /// This server's restart id.
    #[must_use]
    pub fn epoch(&self) -> u64 {
        todo!("RED: route not implemented")
    }

    /// Add a zeroed column of `cells` cells.
    ///
    /// # Errors
    /// Returns [`FeedError::DuplicateColumn`] if the name is taken.
    pub fn register(&self, _name: &str, _cells: usize) -> Result<(), FeedError> {
        todo!("RED: route not implemented")
    }

    /// Apply a batch and broadcast it. Returns the column's new seq.
    ///
    /// # Errors
    /// Returns the [`FeedError`] from [`FeedHub::apply`]; nothing is broadcast on error.
    pub fn apply(&self, _column: &str, _changes: &[(u32, f32)]) -> Result<u64, FeedError> {
        todo!("RED: route not implemented")
    }

    /// Run `f` against the feed under its lock.
    pub fn with_feed<T>(&self, _f: impl FnOnce(&FeedHub) -> T) -> T {
        todo!("RED: route not implemented")
    }

    fn lock(&self) -> MutexGuard<'_, FeedHub> {
        self.hub
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

/// The axum router serving `GET /map/feed/:column` as a WebSocket upgrade.
pub fn router(_feed: SharedFeed) -> Router {
    todo!("RED: route not implemented")
}
