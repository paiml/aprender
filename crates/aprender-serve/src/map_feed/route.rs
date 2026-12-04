//! MAP-8 WebSocket route `/map/feed/:column` (PMAT-7553, epic #7507).
//!
//! A thin axum handler over [`super::session::Session`]. Server feature only; all
//! encoding and resume logic lives in the target-neutral modules. The shared state is
//! [`SharedFeed`]: the headless [`FeedHub`] behind a lock, the server epoch, and the live
//! broadcast channel.

use std::num::NonZeroU64;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use axum::extract::ws::{close_code, CloseFrame, Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Path, State};
use axum::response::Response;
use axum::routing::get;
use axum::Router;
use tokio::sync::broadcast;

use super::codec::{decode_hello, Hello};
use super::session::Session;
use super::{Batch, FeedError, FeedHub};

/// Bounds on a connection before its Hello. A Hello is 16 bytes, so the frame cap is
/// small; the deadline covers the whole pre-hello phase, control frames included.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RouteLimits {
    /// How long a client may take to send its Hello.
    pub hello_timeout: Duration,
    /// Largest incoming message or frame, in bytes.
    pub max_frame_bytes: usize,
}

impl Default for RouteLimits {
    fn default() -> Self {
        Self {
            hello_timeout: Duration::from_secs(5),
            max_frame_bytes: 64,
        }
    }
}

/// A batch applied to a named column, as broadcast to live connections.
#[derive(Debug, Clone, PartialEq)]
pub struct LiveBatch {
    /// Column the batch was applied to.
    pub column: String,
    /// The applied batch, with its seq.
    pub batch: Batch,
}

/// Shared server state: the feed, the server epoch, the live broadcast channel and the
/// pre-hello limits.
#[derive(Clone)]
pub struct SharedFeed {
    hub: Arc<Mutex<FeedHub>>,
    epoch: NonZeroU64,
    live: broadcast::Sender<LiveBatch>,
    limits: RouteLimits,
    /// Test-only: resume-frame sends that returned an error (the client vanished mid-resume).
    #[cfg(test)]
    resume_send_failures: Arc<std::sync::atomic::AtomicUsize>,
}

impl SharedFeed {
    /// Wrap `hub` for serving. `epoch` is this server incarnation's restart id, chosen by the
    /// caller so tests are deterministic. It is non-zero by type: zero is the client's "none".
    /// `live_capacity` bounds the live channel.
    #[must_use]
    pub fn new(hub: FeedHub, epoch: NonZeroU64, live_capacity: usize) -> Self {
        // broadcast::channel panics on capacity 0.
        let (live, _) = broadcast::channel(live_capacity.max(1));
        Self {
            hub: Arc::new(Mutex::new(hub)),
            epoch,
            live,
            limits: RouteLimits::default(),
            #[cfg(test)]
            resume_send_failures: Arc::default(),
        }
    }

    /// Replace the pre-hello limits.
    #[must_use]
    pub fn with_limits(mut self, limits: RouteLimits) -> Self {
        self.limits = limits;
        self
    }

    /// This server's restart id.
    #[must_use]
    pub fn epoch(&self) -> NonZeroU64 {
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

    /// Connections currently subscribed to the live channel: one per session past its Hello.
    #[cfg(test)]
    pub(super) fn live_receivers(&self) -> usize {
        self.live.receiver_count()
    }

    /// Resume-frame sends that failed because the client was gone.
    #[cfg(test)]
    pub(super) fn resume_send_failures(&self) -> usize {
        self.resume_send_failures
            .load(std::sync::atomic::Ordering::SeqCst)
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

/// A connection after its resume: the session, the resume frames to send, and the live
/// receiver. The receiver was subscribed before the resume read the feed.
pub(super) struct Opened {
    pub(super) session: Session,
    pub(super) frames: Vec<Vec<u8>>,
    pub(super) live: broadcast::Receiver<LiveBatch>,
}

/// Subscribe, then resume. This function owns that order: a batch applied after the resume
/// read is then already in `live`, and the session drops it only if the resume covered it.
/// `in_window` runs right after the resume read, where that race lives; production passes a
/// no-op, and the tests use it to apply a batch in the window.
pub(super) fn open_session(
    feed: &SharedFeed,
    column: &str,
    hello: Hello,
    in_window: impl FnOnce(),
) -> Result<Opened, FeedError> {
    let live = feed.subscribe();
    let mut session = Session::new(column, feed.epoch().get());
    let frames = feed.with_feed(|hub| session.hello(hub, hello))?;
    in_window();
    Ok(Opened {
        session,
        frames,
        live,
    })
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
    let max = feed.limits.max_frame_bytes;
    ws.max_message_size(max)
        .max_frame_size(max)
        .on_upgrade(move |socket| serve_socket(socket, feed, column))
}

/// What the pre-hello phase decided.
enum HelloStep {
    /// The client's Hello.
    Hello(Hello),
    /// Close with this code and reason.
    Refuse(u16, &'static str),
    /// The client sent a Close before a Hello; its reply is still queued and must be flushed.
    ClosedByClient,
    /// The connection ended before a Hello with no Close frame.
    Gone,
}

/// Read the client's Hello within `deadline`. The deadline covers the whole phase, so
/// control frames do not extend it.
async fn read_hello(socket: &mut WebSocket, deadline: Duration) -> HelloStep {
    match tokio::time::timeout(deadline, next_hello(socket)).await {
        Ok(step) => step,
        Err(_elapsed) => HelloStep::Refuse(close_code::POLICY, "hello timeout"),
    }
}

async fn next_hello(socket: &mut WebSocket) -> HelloStep {
    loop {
        match socket.recv().await {
            Some(Ok(Message::Binary(bytes))) => {
                return match decode_hello(&bytes) {
                    Ok(hello) => HelloStep::Hello(hello),
                    Err(_) => HelloStep::Refuse(close_code::POLICY, "bad hello"),
                };
            },
            Some(Ok(Message::Ping(_) | Message::Pong(_))) => {},
            Some(Ok(Message::Text(_))) => {
                return HelloStep::Refuse(close_code::UNSUPPORTED, "unsupported data");
            },
            Some(Ok(Message::Close(_))) => return HelloStep::ClosedByClient,
            None => return HelloStep::Gone,
            // Before a Hello, the only receive error the limits can produce is a frame over
            // `max_frame_bytes` (tungstenite's capacity error).
            Some(Err(_)) => return HelloStep::Refuse(close_code::SIZE, "too large"),
        }
    }
}

/// How long `close_with` waits for the client's Close reply before dropping the socket.
/// A bounded wait lets the close handshake finish, so the client does not see a reset.
const CLOSE_GRACE: Duration = Duration::from_millis(500);

/// End the session with a close frame carrying `code` and a reason that names the cause.
///
/// After sending the frame, waits up to [`CLOSE_GRACE`] for the client's Close reply. The
/// wait ends early on a Close, a receive error or end of stream. The timeout only bounds the wait; it is not an error.
async fn close_with(socket: &mut WebSocket, code: u16, reason: &'static str) {
    let sent = socket
        .send(Message::Close(Some(CloseFrame {
            code,
            reason: reason.into(),
        })))
        .await;
    if sent.is_err() {
        return;
    }
    let _ = tokio::time::timeout(CLOSE_GRACE, async {
        loop {
            match socket.recv().await {
                Some(Ok(Message::Close(_)) | Err(_)) | None => break,
                Some(Ok(_)) => {},
            }
        }
    })
    .await;
}

async fn serve_socket(mut socket: WebSocket, feed: SharedFeed, column: String) {
    let hello = match read_hello(&mut socket, feed.limits.hello_timeout).await {
        HelloStep::Hello(hello) => hello,
        HelloStep::Refuse(code, reason) => {
            close_with(&mut socket, code, reason).await;
            return;
        },
        HelloStep::ClosedByClient => {
            let _ = futures::SinkExt::close(&mut socket).await;
            return;
        },
        HelloStep::Gone => return,
    };
    let Ok(Opened {
        mut session,
        frames,
        mut live,
    }) = open_session(&feed, &column, hello, || {})
    else {
        return;
    };
    for frame in frames {
        if socket.send(Message::Binary(frame)).await.is_err() {
            #[cfg(test)]
            feed.resume_send_failures
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            return;
        }
    }
    loop {
        tokio::select! {
            incoming = socket.recv() => match incoming {
                Some(Ok(Message::Close(_))) => {
                    let _ = futures::SinkExt::close(&mut socket).await;
                    return;
                },
                Some(Err(_)) | None => return,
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
                            close_with(&mut socket, close_code::ERROR, "gap").await;
                            return;
                        },
                    }
                },
                Ok(_) => {},
                Err(broadcast::error::RecvError::Lagged(_)) => {
                    close_with(&mut socket, close_code::ERROR, "lagged").await;
                    return;
                },
                Err(broadcast::error::RecvError::Closed) => return,
            },
        }
    }
}
