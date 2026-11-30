//! MAP-8 WebSocket route `/map/feed/:column` (PMAT-7553, epic #7507).
//!
//! A thin axum handler over [`super::session::Session`]. Server feature only; all
//! encoding and resume logic lives in the target-neutral modules. The shared state is
//! [`SharedFeed`]: the headless [`FeedHub`] behind a lock, the server epoch, and the live
//! broadcast channel.

use std::sync::{Arc, Mutex, MutexGuard};

use axum::extract::ws::{close_code, CloseFrame, Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Path, State};
use axum::response::Response;
use axum::routing::get;
use axum::Router;
use tokio::sync::broadcast;

use super::codec::decode_hello;
use super::session::Session;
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
    pub fn new(hub: FeedHub, epoch: u64, live_capacity: usize) -> Self {
        // broadcast::channel panics on capacity 0.
        let (live, _) = broadcast::channel(live_capacity.max(1));
        Self {
            hub: Arc::new(Mutex::new(hub)),
            epoch,
            live,
        }
    }

    /// This server's restart id.
    #[must_use]
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Add a zeroed column of `cells` cells.
    ///
    /// # Errors
    /// Returns [`FeedError::DuplicateColumn`] if the name is taken.
    pub fn register(&self, name: &str, cells: usize) -> Result<(), FeedError> {
        self.lock().register(name, cells)
    }

    /// Apply a batch and broadcast it. Returns the column's new seq.
    ///
    /// # Errors
    /// Returns the [`FeedError`] from [`FeedHub::apply`]; nothing is broadcast on error.
    pub fn apply(&self, column: &str, changes: &[(u32, f32)]) -> Result<u64, FeedError> {
        let mut hub = self.lock();
        let seq = hub.apply(column, changes)?;
        // Broadcast under the same lock: live receivers see batches in seq order.
        // An Err from send only means no connection is listening.
        let _ = self.live.send(LiveBatch {
            column: column.to_owned(),
            batch: Batch {
                seq,
                changes: changes.to_vec(),
            },
        });
        Ok(seq)
    }

    /// Run `f` against the feed under its lock.
    pub fn with_feed<T>(&self, f: impl FnOnce(&FeedHub) -> T) -> T {
        f(&self.lock())
    }

    fn subscribe(&self) -> broadcast::Receiver<LiveBatch> {
        self.live.subscribe()
    }

    fn lock(&self) -> MutexGuard<'_, FeedHub> {
        self.hub
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

/// The axum router serving `GET /map/feed/:column` as a WebSocket upgrade.
pub fn router(feed: SharedFeed) -> Router {
    Router::new()
        .route("/map/feed/:column", get(ws_feed))
        .with_state(feed)
}

async fn ws_feed(
    ws: WebSocketUpgrade,
    Path(column): Path<String>,
    State(feed): State<SharedFeed>,
) -> Response {
    ws.on_upgrade(move |socket| serve_socket(socket, feed, column))
}

/// Read the client's Hello. `None` if the socket closes or the first binary frame is bad.
async fn read_hello(socket: &mut WebSocket) -> Option<super::codec::Hello> {
    loop {
        match socket.recv().await {
            Some(Ok(Message::Binary(bytes))) => return decode_hello(&bytes).ok(),
            Some(Ok(Message::Close(_)) | Err(_)) | None => return None,
            Some(Ok(_)) => {},
        }
    }
}

/// End the session with an error close frame whose reason names the cause.
async fn close_with_error(socket: &mut WebSocket, reason: &'static str) {
    let _ = socket
        .send(Message::Close(Some(CloseFrame {
            code: close_code::ERROR,
            reason: reason.into(),
        })))
        .await;
}

async fn serve_socket(mut socket: WebSocket, feed: SharedFeed, column: String) {
    // Subscribe before resuming: a batch applied during the resume is then also in the
    // live channel, and the session drops it if the resume already covered it.
    let mut live = feed.subscribe();
    let Some(hello) = read_hello(&mut socket).await else {
        return;
    };
    let mut session = Session::new(&column, feed.epoch());
    let Ok(frames) = feed.with_feed(|hub| session.hello(hub, hello)) else {
        return;
    };
    for frame in frames {
        if socket.send(Message::Binary(frame)).await.is_err() {
            return;
        }
    }
    loop {
        tokio::select! {
            incoming = socket.recv() => match incoming {
                Some(Ok(Message::Close(_)) | Err(_)) | None => return,
                Some(Ok(_)) => {},
            },
            received = live.recv() => match received {
                Ok(live_batch) if live_batch.column == column => {
                    match session.live(&live_batch.batch) {
                        Ok(Some(frame)) => {
                            if socket.send(Message::Binary(frame)).await.is_err() {
                                return;
                            }
                        },
                        Ok(None) => {},
                        Err(_) => {
                            close_with_error(&mut socket, "gap").await;
                            return;
                        },
                    }
                },
                Ok(_) => {},
                Err(broadcast::error::RecvError::Lagged(_)) => {
                    close_with_error(&mut socket, "lagged").await;
                    return;
                },
                Err(broadcast::error::RecvError::Closed) => return,
            },
        }
    }
}
