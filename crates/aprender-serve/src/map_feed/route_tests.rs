//! MAP-8 route tests (PMAT-7553): a real axum server on 127.0.0.1:0 and a tokio-tungstenite
//! client that applies frames with the crate's [`Mirror`]. Covers the replay path, the
//! snapshot path (ring overflow), a restarted server whose seq is already past the client's,
//! the lagged-receiver close, and an unknown column.

use std::net::SocketAddr;
use std::num::NonZeroU64;
use std::time::Duration;

use futures::{SinkExt, StreamExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::time::{interval, timeout};
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::{connect_async, MaybeTlsStream, WebSocketStream};

use super::codec::{decode_server_frame, encode_hello, Hello, ServerFrame};
use super::route::{open_session, router, RouteLimits, SharedFeed};
use super::{hash_values, FeedHub, Mirror};

type Socket = WebSocketStream<MaybeTlsStream<TcpStream>>;

const COLUMN: &str = "elev";
const CELLS: usize = 16;
const EPOCH: u64 = 7;
const FRAME_WAIT: Duration = Duration::from_secs(5);

/// A server epoch. Zero is the client's "none", so a server epoch is never zero.
fn nonzero(epoch: u64) -> NonZeroU64 {
    NonZeroU64::new(epoch).expect("test epochs are non-zero")
}

/// A shared feed with `COLUMN` registered, a ring of `ring` batches and the given epoch.
fn shared(epoch: u64, ring: usize) -> SharedFeed {
    let shared = SharedFeed::new(FeedHub::new(ring), nonzero(epoch), 256);
    shared.register(COLUMN, CELLS).expect("register column");
    shared
}

/// Deterministic batch `step` of history `salt`. Two histories with different salts end
/// with different columns, so a mirror that replays the wrong history cannot match by luck.
fn changes(step: u32, salt: u32) -> Vec<(u32, f32)> {
    (0..3)
        .map(|k| {
            let cell = (step * 5 + k * 7 + salt) % CELLS as u32;
            let value = (step * 31 + k * 17 + salt * 101) as f32 * 0.125 - 3.0;
            (cell, value)
        })
        .collect()
}

/// Apply steps `from..to` of history `salt`.
fn apply_steps(shared: &SharedFeed, from: u32, to: u32, salt: u32) {
    for step in from..to {
        shared
            .apply(COLUMN, &changes(step, salt))
            .expect("apply batch");
    }
}

/// The server's `(seq, hash)` for `COLUMN`.
fn server_state(shared: &SharedFeed) -> (u64, u64) {
    shared.with_feed(|feed| {
        (
            feed.seq(COLUMN).expect("column"),
            feed.hash(COLUMN).expect("column"),
        )
    })
}

/// Bind `127.0.0.1:0` and serve `shared` on it in the background.
async fn spawn(shared: SharedFeed) -> SocketAddr {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("local addr");
    tokio::spawn(async move {
        let _ = axum::serve(listener, router(shared)).await;
    });
    addr
}

/// Open the WebSocket for `COLUMN` and send `hello` as the first binary frame.
async fn connect(addr: SocketAddr, hello: Hello) -> Socket {
    let url = format!("ws://{addr}/map/feed/{COLUMN}");
    let (mut ws, _) = connect_async(url).await.expect("websocket connects");
    ws.send(Message::Binary(encode_hello(hello)))
        .await
        .expect("hello sent");
    ws
}

/// Client state: the mirror, and the server epoch it last saw in a Snapshot.
struct Client {
    mirror: Mirror,
    epoch: u64,
}

impl Client {
    fn new() -> Self {
        Self {
            mirror: Mirror {
                seq: 0,
                values: vec![0.0; CELLS],
            },
            epoch: 0,
        }
    }

    fn hello(&self) -> Hello {
        Hello {
            last_seen_seq: self.mirror.seq,
            epoch: self.epoch,
        }
    }

    fn apply(&mut self, frame: &ServerFrame) {
        match frame {
            ServerFrame::Batch(batch) => self
                .mirror
                .apply_batch(batch)
                .expect("batch applies to the mirror"),
            ServerFrame::Snapshot {
                seq,
                hash,
                epoch,
                values,
            } => {
                assert_eq!(
                    hash_values(values),
                    *hash,
                    "snapshot hash matches its values"
                );
                self.mirror = Mirror::from_snapshot(*seq, values.clone());
                self.epoch = *epoch;
            },
        }
    }
}

/// Read frames into `client` until its mirror reaches `target`. Returns the frames read.
async fn read_until(ws: &mut Socket, client: &mut Client, target: u64) -> Vec<ServerFrame> {
    let mut frames = Vec::new();
    while client.mirror.seq < target {
        let msg = timeout(FRAME_WAIT, ws.next())
            .await
            .expect("a frame arrives before the wait ends")
            .expect("stream still open")
            .expect("no websocket error");
        let Message::Binary(bytes) = msg else {
            panic!("expected a binary frame, got {msg:?}");
        };
        let frame = decode_server_frame(&bytes).expect("frame decodes");
        client.apply(&frame);
        frames.push(frame);
    }
    frames
}

#[tokio::test]
async fn map_feed_route_replay_path_reconnects_to_server_hash() {
    let shared = shared(EPOCH, 64);
    apply_steps(&shared, 0, 5, 1);
    let addr = spawn(shared.clone()).await;

    let mut client = Client::new();
    let mut ws = connect(addr, client.hello()).await;
    let first = read_until(&mut ws, &mut client, 5).await;
    assert!(
        matches!(first.as_slice(), [ServerFrame::Snapshot { .. }]),
        "a first connect has no epoch, so it gets a snapshot, got {first:?}"
    );
    drop(ws);

    apply_steps(&shared, 5, 8, 1);
    let mut ws = connect(addr, client.hello()).await;
    let resumed = read_until(&mut ws, &mut client, 8).await;
    assert!(
        resumed.iter().all(|f| matches!(f, ServerFrame::Batch(_))),
        "the ring still reaches back, so the resume is a replay, got {resumed:?}"
    );
    assert_eq!(resumed.len(), 3, "exactly the three missed batches");
    assert_eq!(
        (client.mirror.seq, client.mirror.hash()),
        server_state(&shared)
    );
}

#[tokio::test]
async fn map_feed_route_snapshot_path_reconnects_to_server_hash() {
    let shared = shared(EPOCH, 2);
    apply_steps(&shared, 0, 5, 1);
    let addr = spawn(shared.clone()).await;

    let mut client = Client::new();
    let mut ws = connect(addr, client.hello()).await;
    read_until(&mut ws, &mut client, 5).await;
    drop(ws);

    // The ring holds two batches; the client is six behind, so the ring overflowed.
    apply_steps(&shared, 5, 15, 1);
    let mut ws = connect(addr, client.hello()).await;
    let resumed = read_until(&mut ws, &mut client, 15).await;
    assert!(
        matches!(resumed.as_slice(), [ServerFrame::Snapshot { .. }]),
        "the ring overflowed, so the resume is one snapshot, got {resumed:?}"
    );
    assert_eq!(
        (client.mirror.seq, client.mirror.hash()),
        server_state(&shared)
    );
}

#[tokio::test]
async fn map_feed_route_restarted_server_snapshots_even_when_seq_is_past_the_client() {
    let old = shared(1, 64);
    apply_steps(&old, 0, 10, 1);
    let old_addr = spawn(old).await;

    let mut client = Client::new();
    let mut ws = connect(old_addr, client.hello()).await;
    read_until(&mut ws, &mut client, 10).await;
    drop(ws);
    assert_eq!(client.epoch, 1, "the client learned the old epoch");

    // A restarted server: new epoch, and its seq (15) has passed the client's (10). Its
    // history differs, so replaying batches 11..15 onto the client's mirror would not match.
    let restarted = shared(2, 64);
    apply_steps(&restarted, 0, 15, 2);
    let new_addr = spawn(restarted.clone()).await;

    let mut ws = connect(new_addr, client.hello()).await;
    let frames = read_until(&mut ws, &mut client, 15).await;
    assert!(
        matches!(
            frames.as_slice(),
            [ServerFrame::Snapshot {
                seq: 15,
                epoch: 2,
                ..
            }]
        ),
        "a different epoch gets one snapshot at seq 15 under epoch 2, got {frames:?}"
    );
    assert_eq!(client.epoch, 2);
    assert_eq!(
        (client.mirror.seq, client.mirror.hash()),
        server_state(&restarted)
    );
}

#[tokio::test]
async fn map_feed_route_lagged_receiver_is_closed_with_an_error() {
    // Live capacity 1. The test applies 50 batches without yielding, so the connection's
    // receiver has lagged before its task runs again.
    let shared = SharedFeed::new(FeedHub::new(64), nonzero(EPOCH), 1);
    shared.register(COLUMN, CELLS).expect("register column");
    let addr = spawn(shared.clone()).await;

    let mut client = Client::new();
    let mut ws = connect(addr, client.hello()).await;
    // The empty column gets its one snapshot; by then the connection has subscribed.
    let first = timeout(FRAME_WAIT, ws.next())
        .await
        .expect("snapshot arrives")
        .expect("stream open")
        .expect("no websocket error");
    let Message::Binary(bytes) = first else {
        panic!("expected the snapshot frame, got {first:?}");
    };
    assert!(matches!(
        decode_server_frame(&bytes),
        Ok(ServerFrame::Snapshot { .. })
    ));

    apply_steps(&shared, 0, 50, 1);

    let closing = timeout(FRAME_WAIT, ws.next())
        .await
        .expect("the server closes the lagged connection")
        .expect("a close frame, not an open stream")
        .expect("no websocket error");
    match closing {
        Message::Close(Some(frame)) => {
            assert_eq!(
                u16::from(frame.code),
                1011,
                "an error close, not a normal one"
            );
            assert_eq!(frame.reason, "lagged", "the close names the lag");
        },
        other => panic!("expected an error close frame, got {other:?}"),
    }
}

#[tokio::test]
async fn map_feed_route_unknown_column_sends_no_frames() {
    let shared = shared(EPOCH, 8);
    let addr = spawn(shared).await;
    let url = format!("ws://{addr}/map/feed/nope");
    let (mut ws, _) = connect_async(url).await.expect("websocket connects");
    ws.send(Message::Binary(encode_hello(Hello {
        last_seen_seq: 0,
        epoch: 0,
    })))
    .await
    .expect("hello sent");
    let next = timeout(FRAME_WAIT, ws.next())
        .await
        .expect("the server answers");
    assert!(
        !matches!(next, Some(Ok(Message::Binary(_)))),
        "an unknown column gets no data frames, got {next:?}"
    );
}

/// Connect without sending a Hello.
async fn connect_silent(addr: SocketAddr) -> Socket {
    let url = format!("ws://{addr}/map/feed/{COLUMN}");
    connect_async(url).await.expect("websocket connects").0
}

/// Limits with a short hello deadline, so a silent client is cut off in tens of milliseconds.
fn fast_hello() -> RouteLimits {
    RouteLimits {
        hello_timeout: Duration::from_millis(200),
        ..RouteLimits::default()
    }
}

#[tokio::test]
async fn map_feed_route_forwards_a_live_batch_after_the_resume() {
    let shared = shared(EPOCH, 64);
    apply_steps(&shared, 0, 3, 1);
    let addr = spawn(shared.clone()).await;

    let mut client = Client::new();
    let mut ws = connect(addr, client.hello()).await;
    read_until(&mut ws, &mut client, 3).await;

    // The resume is done and the client is current. A batch applied now is live.
    apply_steps(&shared, 3, 4, 1);
    let live = read_until(&mut ws, &mut client, 4).await;
    assert!(
        matches!(live.as_slice(), [ServerFrame::Batch(batch)] if batch.seq == 4),
        "the live batch 4 is forwarded as one batch frame, got {live:?}"
    );
    assert_eq!(
        (client.mirror.seq, client.mirror.hash()),
        server_state(&shared)
    );
}

#[test]
fn map_feed_route_subscribes_before_the_resume_read() {
    // The race: a batch applied after the resume read but before the subscription would be
    // in neither. `open_session` subscribes first, so the window hook's batch is in `live`.
    let shared = shared(EPOCH, 64);
    apply_steps(&shared, 0, 3, 1);
    let writer = shared.clone();
    let opened = open_session(
        &shared,
        COLUMN,
        Hello {
            last_seen_seq: 3,
            epoch: EPOCH,
        },
        move || apply_steps(&writer, 3, 4, 1),
    )
    .expect("the column exists");

    assert!(
        opened.frames.is_empty(),
        "the client was current when the resume read the feed, so it sends nothing"
    );
    let mut live = opened.live;
    let received = live
        .try_recv()
        .expect("the batch applied in the resume window is already in the live channel");
    assert_eq!((received.column.as_str(), received.batch.seq), (COLUMN, 4));
    let mut session = opened.session;
    let frame = session
        .live(&received.batch)
        .expect("in order")
        .expect("not covered by the resume, so it is forwarded");
    assert!(matches!(
        decode_server_frame(&frame),
        Ok(ServerFrame::Batch(batch)) if batch.seq == 4
    ));
}

#[tokio::test]
async fn map_feed_route_closes_a_client_that_sends_no_hello_in_time() {
    let shared = shared(EPOCH, 8).with_limits(fast_hello());
    let addr = spawn(shared).await;
    let mut ws = connect_silent(addr).await;

    // Pings are control frames and must not reset the hello deadline.
    let (mut sink, mut stream) = ws.split();
    let mut ticker = interval(Duration::from_millis(20));
    let close = timeout(FRAME_WAIT, async {
        loop {
            tokio::select! {
                _ = ticker.tick() => {
                    let _ = sink.send(Message::Ping(Vec::new())).await;
                },
                msg = stream.next() => match msg {
                    Some(Ok(Message::Close(Some(frame)))) => return frame,
                    Some(Ok(_)) => {},
                    other => panic!("expected a close frame, got {other:?}"),
                },
            }
        }
    })
    .await
    .expect("the server closes before the test's own deadline");
    assert_eq!(u16::from(close.code), 1008, "a policy close");
    assert_eq!(close.reason, "hello timeout");
}

#[tokio::test]
async fn map_feed_route_closes_an_oversized_frame_before_hello() {
    let addr = spawn(shared(EPOCH, 8)).await;
    let mut ws = connect_silent(addr).await;
    // A Hello is 16 bytes. A megabyte binary frame is over the pre-hello limit.
    let _ = ws.send(Message::Binary(vec![0u8; 1 << 20])).await;
    let closing = timeout(FRAME_WAIT, ws.next())
        .await
        .expect("the server answers the oversized frame")
        .expect("a close frame, not an open stream")
        .expect("no websocket error");
    match closing {
        Message::Close(Some(frame)) => {
            assert_eq!(u16::from(frame.code), 1009, "a message-too-big close");
            assert_eq!(frame.reason, "too large");
        },
        other => panic!("expected a close frame, got {other:?}"),
    }
}

#[tokio::test]
async fn map_feed_route_closes_a_text_frame_before_hello() {
    let shared = shared(EPOCH, 8).with_limits(fast_hello());
    let addr = spawn(shared).await;
    let mut ws = connect_silent(addr).await;
    ws.send(Message::Text("hello".into()))
        .await
        .expect("text sent");
    let closing = timeout(FRAME_WAIT, ws.next())
        .await
        .expect("the server answers the text frame")
        .expect("a close frame, not an open stream")
        .expect("no websocket error");
    match closing {
        Message::Close(Some(frame)) => {
            assert_eq!(u16::from(frame.code), 1003, "an unsupported-data close");
            assert_eq!(frame.reason, "unsupported data");
        },
        other => panic!("expected a close frame, got {other:?}"),
    }
}

#[tokio::test]
async fn map_feed_route_snapshot_carries_the_nonzero_server_epoch() {
    let shared = shared(EPOCH, 64);
    apply_steps(&shared, 0, 3, 1);
    let addr = spawn(shared.clone()).await;

    // A fresh client sends epoch 0 ("none"), so it gets a snapshot stamped with the server epoch.
    let mut client = Client::new();
    let mut ws = connect(addr, client.hello()).await;
    let first = read_until(&mut ws, &mut client, 3).await;
    match first.as_slice() {
        [ServerFrame::Snapshot { epoch, .. }] => {
            assert_eq!(*epoch, EPOCH, "the snapshot names the server epoch");
            assert_ne!(*epoch, 0, "zero is the client's none, never a server epoch");
        },
        other => panic!("a fresh client gets one snapshot, got {other:?}"),
    }
}

#[tokio::test]
async fn map_feed_route_closes_an_undecodable_hello_with_a_policy_close() {
    let addr = spawn(shared(EPOCH, 8)).await;
    let mut ws = connect_silent(addr).await;
    // A Hello is exactly 16 bytes. Three bytes are refused with a close, never a panic.
    ws.send(Message::Binary(vec![1, 2, 3]))
        .await
        .expect("bad hello sent");
    let closing = timeout(FRAME_WAIT, ws.next())
        .await
        .expect("the server answers the bad hello")
        .expect("a close frame, not an open stream")
        .expect("no websocket error");
    match closing {
        Message::Close(Some(frame)) => {
            assert_eq!(u16::from(frame.code), 1008, "a policy close");
            assert_eq!(frame.reason, "bad hello");
        },
        other => panic!("expected a close frame, got {other:?}"),
    }
}

#[tokio::test]
async fn map_feed_route_ends_quietly_when_the_client_closes_before_hello() {
    let addr = spawn(shared(EPOCH, 8)).await;
    let mut ws = connect_silent(addr).await;
    ws.send(Message::Close(None)).await.expect("close sent");
    // Nothing is owed before a Hello, so the session ends with no data frame: either the
    // stream ends, or the server's Close reply arrives. Anything else is a failure.
    let next = timeout(FRAME_WAIT, ws.next())
        .await
        .expect("the server ends the session");
    match next {
        None | Some(Ok(Message::Close(_))) => {},
        other => panic!(
            "expected a quiet end (stream end or a close reply) before a hello, got {other:?}"
        ),
    }
}

#[tokio::test]
async fn map_feed_route_ignores_pings_and_other_column_batches_while_live() {
    let shared = shared(EPOCH, 64);
    shared
        .register("other", CELLS)
        .expect("register second column");
    apply_steps(&shared, 0, 3, 1);
    let addr = spawn(shared.clone()).await;

    let mut client = Client::new();
    let mut ws = connect(addr, client.hello()).await;
    read_until(&mut ws, &mut client, 3).await;

    // A client ping is a non-close message the live loop ignores.
    ws.send(Message::Ping(Vec::new())).await.expect("ping sent");
    // The Pong proves the Ping was read and ignored before the batches below are sent.
    loop {
        let msg = timeout(FRAME_WAIT, ws.next())
            .await
            .expect("the pong arrives")
            .expect("stream still open")
            .expect("no websocket error");
        if matches!(msg, Message::Pong(_)) {
            break;
        }
    }
    // A batch for another column arrives on the same channel and must not be forwarded.
    shared.apply("other", &changes(0, 9)).expect("apply other");
    apply_steps(&shared, 3, 4, 1);
    let live = read_until(&mut ws, &mut client, 4).await;
    assert!(
        matches!(live.as_slice(), [ServerFrame::Batch(batch)] if batch.seq == 4),
        "only the column's batch 4 is forwarded, got {live:?}"
    );
    assert_eq!(
        (client.mirror.seq, client.mirror.hash()),
        server_state(&shared)
    );
}

#[tokio::test]
async fn map_feed_route_ignores_client_data_after_the_resume() {
    let shared = shared(EPOCH, 64);
    apply_steps(&shared, 0, 3, 1);
    let addr = spawn(shared.clone()).await;

    let mut client = Client::new();
    let mut ws = connect(addr, client.hello()).await;
    read_until(&mut ws, &mut client, 3).await;

    // Binary data after the Hello is not a control message: the server reads it and goes on.
    // The Ping behind it is answered in order, so its Pong proves the data was read first.
    ws.send(Message::Binary(vec![1, 2, 3]))
        .await
        .expect("client data sent");
    ws.send(Message::Ping(Vec::new())).await.expect("ping sent");
    loop {
        let msg = timeout(FRAME_WAIT, ws.next())
            .await
            .expect("the pong arrives")
            .expect("stream still open")
            .expect("no websocket error");
        if matches!(msg, Message::Pong(_)) {
            break;
        }
    }

    apply_steps(&shared, 3, 4, 1);
    let live = read_until(&mut ws, &mut client, 4).await;
    assert!(
        matches!(live.as_slice(), [ServerFrame::Batch(batch)] if batch.seq == 4),
        "the connection still forwards live batches after ignoring client data, got {live:?}"
    );
    assert_eq!(
        (client.mirror.seq, client.mirror.hash()),
        server_state(&shared)
    );
}

/// Poll until `shared` has exactly `want` live receivers; fail if that does not happen in time.
async fn wait_for_live_receivers(shared: &SharedFeed, want: usize) {
    timeout(FRAME_WAIT, async {
        while shared.live_receivers() != want {
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
    })
    .await
    .unwrap_or_else(|_| panic!("live receivers never reached {want}"));
}

#[tokio::test]
async fn map_feed_route_survives_a_client_that_vanishes_during_the_resume() {
    // A snapshot of 2^21 cells is about 8 MiB, far more than the socket buffers hold. The
    // client drops the connection without reading, so the server's send fails mid-resume.
    let shared = SharedFeed::new(FeedHub::new(8), nonzero(EPOCH), 16);
    shared
        .register(COLUMN, 1 << 21)
        .expect("register a large column");
    apply_steps(&shared, 0, 1, 1);
    let addr = spawn(shared.clone()).await;

    // Epoch 0 is not this server's epoch, so the resume is a full snapshot.
    let gone = connect(addr, Client::new().hello()).await;
    // The session is past its Hello once it holds a live receiver; then the client vanishes.
    wait_for_live_receivers(&shared, 1).await;
    drop(gone);
    // The first session ends on its own (its send fails): its live receiver is released.
    wait_for_live_receivers(&shared, 0).await;
    // It ended through the send-failure path, not a panic (a panic also frees the receiver).
    assert_eq!(
        shared.resume_send_failures(),
        1,
        "the session must end by the failed resume send"
    );

    // The server outlived the broken send: a second client still syncs to the server's state.
    let mut client = Client::new();
    let mut ws = connect(addr, client.hello()).await;
    read_until(&mut ws, &mut client, 1).await;
    assert_eq!(
        (client.mirror.seq, client.mirror.hash()),
        server_state(&shared)
    );
}
