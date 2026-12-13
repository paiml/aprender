use aprender_train_protocol::{
    crc32_ieee, recover_events_wal, spsc_ring, AndonCode, EventWalWriter, InlineStr, JobStatus,
    MetricF32, SequencedTrainEvent, Sha256Digest, TrainEventPayload, WalError,
};
use std::fs::{self, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::PathBuf;

fn temp_wal_path(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("aprender-wal-test-{}-{tag}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create test dir");
    dir.join("events.jsonl")
}

fn step_event(seq_id: u64, step: u64, loss: f32) -> SequencedTrainEvent {
    SequencedTrainEvent {
        seq_id,
        timestamp_unix_ms: 1_700_000_000_000 + seq_id,
        payload: TrainEventPayload::StepMetrics {
            step,
            epoch: 1,
            train_loss: MetricF32(loss),
            lr: MetricF32(1e-4),
            grad_norm: MetricF32(0.5),
            tokens_per_sec: MetricF32(1200.0),
        },
    }
}

#[test]
fn wal_roundtrip_preserves_distinct_synthetic_losses() {
    let p1 = temp_wal_path("loss-a");
    let p2 = temp_wal_path("loss-b");
    let mut w1 = EventWalWriter::open(&p1).expect("open wal a");
    let mut w2 = EventWalWriter::open(&p2).expect("open wal b");
    w1.append(&step_event(1, 1, 2.5)).expect("append a");
    w2.append(&step_event(1, 1, 0.75)).expect("append b");
    w1.sync().expect("sync a");
    w2.sync().expect("sync b");
    let r1 = recover_events_wal(&p1).expect("recover a");
    let r2 = recover_events_wal(&p2).expect("recover b");
    assert_ne!(r1.events, r2.events);
    let _ = fs::remove_dir_all(p1.parent().expect("parent"));
    let _ = fs::remove_dir_all(p2.parent().expect("parent"));
}

#[test]
fn f_wal_002_truncated_tail_recovers_all_prior_events_and_rejects_midfile_corruption() {
    let wal = temp_wal_path("f-wal-002");
    {
        let mut w = EventWalWriter::open(&wal).expect("open wal");
        for i in 0..10u64 {
            w.append(&step_event(i, i, 3.0 - (i as f32) * 0.1))
                .expect("append step");
        }
        w.append(&SequencedTrainEvent {
            seq_id: 10,
            timestamp_unix_ms: 1_700_000_000_010,
            payload: TrainEventPayload::StepMetrics {
                step: 10,
                epoch: 1,
                train_loss: MetricF32(f32::NAN),
                lr: MetricF32(1e-4),
                grad_norm: MetricF32(f32::INFINITY),
                tokens_per_sec: MetricF32(0.0),
            },
        })
        .expect("append nan/inf");
        w.append(&SequencedTrainEvent {
            seq_id: 11,
            timestamp_unix_ms: 1_700_000_000_011,
            payload: TrainEventPayload::AndonAlert {
                code: AndonCode::LossDivergence,
                message: InlineStr::from_trunc("spike 🦀 tail truncation test"),
            },
        })
        .expect("append utf8 alert");
        w.sync().expect("fsync wal");
    }

    let clean = recover_events_wal(&wal).expect("clean recovery");
    assert_eq!(clean.events.len(), 12);
    assert_eq!(clean.dropped_tail_bytes, 0);

    // Truncate mid-line inside the 12th (UTF-8) line.
    let raw = fs::read(&wal).expect("read raw wal");
    let trunc_len = raw.len().saturating_sub(15);
    let f = OpenOptions::new()
        .write(true)
        .open(&wal)
        .expect("open trunc");
    f.set_len(trunc_len as u64).expect("truncate wal");

    let rec = recover_events_wal(&wal).expect("recover after truncation");
    assert_eq!(rec.events.len(), 11, "all 11 prior lines must recover");
    assert!(rec.dropped_tail_bytes > 0);
    for (idx, ev) in rec.events.iter().enumerate() {
        assert_eq!(ev.seq_id, idx as u64);
    }

    // Reopening truncates the broken tail cleanly and allows monotonic continuation.
    {
        let mut w = EventWalWriter::open(&wal).expect("reopen wal");
        assert_eq!(w.last_seq_id(), Some(10));
        w.append(&SequencedTrainEvent {
            seq_id: 12,
            timestamp_unix_ms: 1_700_000_000_012,
            payload: TrainEventPayload::CheckpointSaved {
                step: 12,
                sha256: Sha256Digest([0xab; 32]),
                path: InlineStr::from_trunc("ckpt/step-12"),
            },
        })
        .expect("append after tail heal");
        w.sync().expect("sync healed wal");
    }
    let healed = recover_events_wal(&wal).expect("recover healed wal");
    assert_eq!(healed.events.len(), 12);
    assert_eq!(healed.dropped_tail_bytes, 0);
    assert_eq!(healed.events[11].seq_id, 12);

    // Corrupting a mid-file newline-terminated record must fail closed (never silently drop).
    let mut bytes = fs::read(&wal).expect("read healed wal");
    let first_nl = bytes
        .iter()
        .position(|&b| b == b'\n')
        .expect("first newline");
    let target = first_nl + 15;
    bytes[target] = if bytes[target] == b'0' { b'1' } else { b'0' };
    let mut wf = fs::File::create(&wal).expect("rewrite corrupt wal");
    wf.write_all(&bytes).expect("write corrupt wal");
    wf.flush().expect("flush");
    let err = recover_events_wal(&wal).expect_err("mid-file corruption must fail closed");
    assert!(matches!(err, WalError::CorruptLine(2, _)));

    let _ = fs::remove_dir_all(wal.parent().expect("parent"));
}

#[test]
fn wal_enforces_monotonic_seq_id_and_ieee_crc32() {
    assert_eq!(crc32_ieee(b"123456789"), 0xcbf4_3926);
    let wal = temp_wal_path("monotonic");
    let mut w = EventWalWriter::open(&wal).expect("open wal");
    w.append(&step_event(10, 1, 1.0)).expect("seq 10");
    assert!(matches!(
        w.append(&step_event(10, 2, 0.9)),
        Err(WalError::NonMonotonicSeq(10, 10))
    ));
    assert!(matches!(
        w.append(&step_event(9, 2, 0.9)),
        Err(WalError::NonMonotonicSeq(10, 9))
    ));
    w.sync().expect("sync");
    drop(w);
    let rec = recover_events_wal(&wal).expect("recover");
    assert_eq!(rec.events.len(), 1);
    assert_eq!(rec.events[0].seq_id, 10);

    // Non-UTF-8 crash-truncated tail also recovers earlier lines.
    let mut f = OpenOptions::new()
        .read(true)
        .append(true)
        .open(&wal)
        .expect("append raw");
    f.seek(SeekFrom::End(0)).expect("seek end");
    f.write_all(&[0xff, 0xfe, b'{'])
        .expect("write broken utf8 tail");
    drop(f);
    let mut check_buf = Vec::new();
    fs::File::open(&wal)
        .expect("open")
        .read_to_end(&mut check_buf)
        .expect("read");
    assert!(check_buf.ends_with(&[0xff, 0xfe, b'{']));
    let rec2 = recover_events_wal(&wal).expect("recover broken utf8 tail");
    assert_eq!(rec2.events.len(), 1);
    assert_eq!(rec2.dropped_tail_bytes, 3);

    let _ = fs::remove_dir_all(wal.parent().expect("parent"));
}

#[test]
fn f_wal_005_drain_ring_persists_events_and_single_overflow_andon_to_wal() {
    let wal = temp_wal_path("f-wal-005");
    let (mut prod, mut cons) = spsc_ring();
    for seq in 0..5_000u64 {
        let ev = if seq == 0 {
            SequencedTrainEvent {
                seq_id: 0,
                timestamp_unix_ms: 1_700_000_000_000,
                payload: TrainEventPayload::StateChanged {
                    from: JobStatus::Queued,
                    to: JobStatus::Running,
                },
            }
        } else {
            step_event(seq, seq, 1.0 / (seq as f32))
        };
        let _ = prod.try_push(ev);
    }

    let mut w = EventWalWriter::open(&wal).expect("open wal");
    let (drained, dropped, overflow) = w.drain_ring(&mut cons, 1_700_000_005_000).expect("drain 1");
    assert_eq!(drained, 4096);
    assert_eq!(dropped, 904);
    let overflow = overflow.expect("single TelemetryOverflow alert");
    assert_eq!(overflow.seq_id, 4096);
    match overflow.payload {
        TrainEventPayload::AndonAlert { code, message } => {
            assert_eq!(code, AndonCode::TelemetryOverflow);
            assert!(
                message.as_str().contains("904"),
                "msg: {}",
                message.as_str()
            );
        }
        other => panic!("unexpected payload: {other:?}"),
    }

    // Second drain with empty ring and 0 new drops emits no duplicate overflow alert.
    let (d2, dr2, ov2) = w.drain_ring(&mut cons, 1_700_000_005_020).expect("drain 2");
    assert_eq!(d2, 0);
    assert_eq!(dr2, 0);
    assert!(ov2.is_none());
    w.sync().expect("sync wal");
    drop(w);

    let rec = recover_events_wal(&wal).expect("recover 4097 events");
    assert_eq!(rec.events.len(), 4097);
    assert_eq!(rec.events.last().expect("last").seq_id, 4096);

    let _ = fs::remove_dir_all(wal.parent().expect("parent"));
}

#[test]
fn eof_single_byte_newline_truncation_drops_unterminated_tail_and_heals_cleanly() {
    let wal = temp_wal_path("eof-1byte-nl");
    {
        let mut w = EventWalWriter::open(&wal).expect("open wal");
        w.append(&step_event(0, 0, 2.5)).expect("append 0");
        w.append(&step_event(1, 1, 2.0)).expect("append 1");
        w.sync().expect("sync wal");
    }
    let raw = fs::read(&wal).expect("read raw wal");
    assert!(raw.ends_with(b"\n"));
    let trunc_len = raw.len() - 1; // Drop only the trailing '\n' of seq_id 1.
    OpenOptions::new()
        .write(true)
        .open(&wal)
        .expect("open trunc")
        .set_len(trunc_len as u64)
        .expect("truncate 1 byte");

    let rec = recover_events_wal(&wal).expect("recover after 1-byte newline drop");
    assert_eq!(rec.events.len(), 1, "unterminated record 1 must be dropped");
    assert_eq!(rec.events[0].seq_id, 0);
    assert!(rec.dropped_tail_bytes > 0);

    {
        let mut w = EventWalWriter::open(&wal).expect("reopen wal");
        assert_eq!(w.last_seq_id(), Some(0));
        w.append(&step_event(1, 1, 1.75))
            .expect("append replacement 1");
        w.sync().expect("sync healed wal");
    }
    let healed = recover_events_wal(&wal).expect("recover healed wal");
    assert_eq!(healed.events.len(), 2);
    assert_eq!(healed.dropped_tail_bytes, 0);
    assert_eq!(healed.events[0].seq_id, 0);
    assert_eq!(healed.events[1].seq_id, 1);

    // Reject '+' sign in 8-byte crc32 hex field instead of letting from_str_radix accept it.
    let (mut step, mut payload, mut crc) = (0u64, String::new(), u32::MAX);
    while crc >= 0x1000_0000 {
        payload = serde_json::to_string(&step_event(0, step, 0.0)).expect("serialize");
        crc = crc32_ieee(payload.as_bytes());
        step += 1;
    }
    let signed_crc_line = format!("{{\"crc32\":\"+{crc:07x}\",\"event\":{payload}}}\n");
    let bad_hex_wal = temp_wal_path("plus-crc-hex");
    fs::write(&bad_hex_wal, signed_crc_line).expect("write plus crc");
    assert!(matches!(
        recover_events_wal(&bad_hex_wal),
        Err(WalError::CorruptLine(1, _))
    ));
    let _ = fs::remove_dir_all(bad_hex_wal.parent().expect("parent"));

    let _ = fs::remove_dir_all(wal.parent().expect("parent"));
}
