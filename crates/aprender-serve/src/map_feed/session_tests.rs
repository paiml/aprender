//! MAP-8 session tests (PMAT-7553): what a Hello gets back, epoch handling, and the live
//! dedup and gap rules. Headless: frames are decoded with the codec, no socket involved.

use super::codec::{decode_server_frame, Hello, ServerFrame};
use super::session::{Session, SessionGap};
use super::{hash_values, Batch, FeedError, FeedHub};

const EPOCH: u64 = 7;
const COLUMN: &str = "elev";

fn feed_with(ring: usize) -> FeedHub {
    let mut feed = FeedHub::new(ring);
    feed.register(COLUMN, 4).expect("register");
    feed
}

/// Apply `n` single-cell batches; batch `i` writes cell `i % 4`.
fn apply(feed: &mut FeedHub, n: u32) {
    for i in 0..n {
        feed.apply(COLUMN, &[(i % 4, (i + 1) as f32)])
            .expect("apply");
    }
}

fn decode_all(frames: &[Vec<u8>]) -> Vec<ServerFrame> {
    frames
        .iter()
        .map(|f| decode_server_frame(f).expect("frame decodes"))
        .collect()
}

fn batch_seqs(frames: &[ServerFrame]) -> Vec<u64> {
    frames
        .iter()
        .map(|f| match f {
            ServerFrame::Batch(b) => b.seq,
            other => panic!("expected a batch frame, got {other:?}"),
        })
        .collect()
}

fn hello(last_seen_seq: u64, epoch: u64) -> Hello {
    Hello {
        last_seen_seq,
        epoch,
    }
}

#[test]
fn map_feed_session_hello_replay_sends_missing_batches_in_order() {
    let mut feed = feed_with(8);
    apply(&mut feed, 4);
    let mut session = Session::new(COLUMN, EPOCH);
    let frames = session.hello(&feed, hello(1, EPOCH)).expect("known column");
    assert_eq!(batch_seqs(&decode_all(&frames)), vec![2, 3, 4]);
    assert_eq!(session.sent_seq(), 4);
}

#[test]
fn map_feed_session_hello_current_seq_sends_nothing() {
    let mut feed = feed_with(8);
    apply(&mut feed, 4);
    let mut session = Session::new(COLUMN, EPOCH);
    let frames = session.hello(&feed, hello(4, EPOCH)).expect("known column");
    assert!(frames.is_empty(), "already current, nothing to resume");
    assert_eq!(session.sent_seq(), 4);
}

#[test]
fn map_feed_session_hello_snapshot_when_ring_overflowed() {
    let mut feed = feed_with(2);
    apply(&mut feed, 5);
    let mut session = Session::new(COLUMN, EPOCH);
    let frames = session.hello(&feed, hello(1, EPOCH)).expect("known column");
    let decoded = decode_all(&frames);
    let [ServerFrame::Snapshot {
        seq,
        hash,
        epoch,
        values,
    }] = decoded.as_slice()
    else {
        panic!("expected exactly one snapshot, got {decoded:?}");
    };
    assert_eq!((*seq, *epoch), (5, EPOCH));
    assert_eq!(values.as_slice(), feed.values(COLUMN).expect("column"));
    assert_eq!(*hash, hash_values(values));
    assert_eq!(session.sent_seq(), 5);
}

#[test]
fn map_feed_session_hello_epoch_mismatch_sends_snapshot_even_when_seq_is_covered() {
    let mut feed = feed_with(8);
    apply(&mut feed, 4);
    let mut session = Session::new(COLUMN, EPOCH);
    // The ring holds batch 2..4, so a seq-only resume would replay. The epoch says the
    // client is talking to a different server incarnation: snapshot instead.
    let frames = session
        .hello(&feed, hello(1, EPOCH + 1))
        .expect("known column");
    let decoded = decode_all(&frames);
    assert_eq!(decoded.len(), 1, "one snapshot, no replay");
    assert!(
        matches!(
            &decoded[0],
            ServerFrame::Snapshot {
                seq: 4,
                epoch: EPOCH,
                ..
            }
        ),
        "snapshot at seq 4 under the server epoch, got {:?}",
        decoded[0]
    );
}

#[test]
fn map_feed_session_hello_zero_epoch_is_a_mismatch() {
    // Epoch 0 means the client has none: it cannot resume by seq against a live server.
    let mut feed = feed_with(8);
    apply(&mut feed, 2);
    let mut session = Session::new(COLUMN, EPOCH);
    let frames = session.hello(&feed, hello(2, 0)).expect("known column");
    assert!(
        matches!(
            decode_all(&frames).as_slice(),
            [ServerFrame::Snapshot {
                seq: 2,
                epoch: EPOCH,
                ..
            }]
        ),
        "epoch 0 gets a snapshot even when current"
    );
}

#[test]
fn map_feed_session_hello_client_seq_ahead_follows_feed_snapshot() {
    // The current FeedHub answers a client ahead of the server with a snapshot.
    let mut feed = feed_with(8);
    apply(&mut feed, 3);
    let mut session = Session::new(COLUMN, EPOCH);
    let frames = session.hello(&feed, hello(9, EPOCH)).expect("known column");
    assert!(
        matches!(
            decode_all(&frames).as_slice(),
            [ServerFrame::Snapshot { seq: 3, .. }]
        ),
        "a client ahead of the server gets a snapshot at the server seq"
    );
}

#[test]
fn map_feed_session_hello_unknown_column_is_feed_error() {
    let feed = feed_with(8);
    let mut session = Session::new("nope", EPOCH);
    assert_eq!(
        session.hello(&feed, hello(0, EPOCH)),
        Err(FeedError::UnknownColumn("nope".to_owned()))
    );
}

#[test]
fn map_feed_session_live_drops_batches_the_resume_already_sent() {
    let mut feed = feed_with(8);
    apply(&mut feed, 3);
    let mut session = Session::new(COLUMN, EPOCH);
    session.hello(&feed, hello(3, EPOCH)).expect("known column");
    let stale = Batch {
        seq: 2,
        changes: vec![(0, 9.0)],
    };
    let covered = Batch {
        seq: 3,
        changes: vec![(1, 9.0)],
    };
    assert_eq!(session.live(&stale), Ok(None));
    assert_eq!(session.live(&covered), Ok(None));
    assert_eq!(session.sent_seq(), 3);
}

#[test]
fn map_feed_session_live_forwards_the_next_batch_as_a_frame() {
    let mut feed = feed_with(8);
    apply(&mut feed, 3);
    let mut session = Session::new(COLUMN, EPOCH);
    session.hello(&feed, hello(3, EPOCH)).expect("known column");
    let next = Batch {
        seq: 4,
        changes: vec![(1, 9.0)],
    };
    let frame = session
        .live(&next)
        .expect("next batch is in order")
        .expect("next batch is forwarded");
    assert_eq!(
        decode_server_frame(&frame),
        Ok(ServerFrame::Batch(next.clone()))
    );
    assert_eq!(session.sent_seq(), 4);
}

#[test]
fn map_feed_session_live_gap_is_an_error_naming_both_seqs() {
    let mut feed = feed_with(8);
    apply(&mut feed, 3);
    let mut session = Session::new(COLUMN, EPOCH);
    session.hello(&feed, hello(3, EPOCH)).expect("known column");
    let skipped = Batch {
        seq: 6,
        changes: vec![(0, 1.0)],
    };
    assert_eq!(
        session.live(&skipped),
        Err(SessionGap {
            expected: 4,
            got: 6
        })
    );
    assert_eq!(session.sent_seq(), 3, "a refused batch advances nothing");
}

#[test]
fn map_feed_session_gap_display_names_both_seqs() {
    let gap = SessionGap {
        expected: 4,
        got: 6,
    };
    assert_eq!(gap.to_string(), "live batch 6 arrived, expected 4");
    let as_error: &dyn std::error::Error = &gap;
    assert_eq!(as_error.to_string(), "live batch 6 arrived, expected 4");
}
