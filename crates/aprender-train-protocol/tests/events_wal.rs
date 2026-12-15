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

fn signed_line(ev: &SequencedTrainEvent) -> String {
    let payload = serde_json::to_string(ev).expect("serialize event");
    let crc = crc32_ieee(payload.as_bytes());
    format!("{{\"crc32\":\"{crc:08x}\",\"event\":{payload}}}\n")
}

#[test]
fn wal_rejects_truncated_records_and_corrupt_crc32_lines() {
    assert_eq!(crc32_ieee(b""), 0);

    // Missing file returns empty default recovery; directory path returns WalError::Io.
    let missing = temp_wal_path("missing-file");
    let empty_rec = recover_events_wal(&missing).expect("missing file is empty");
    assert!(empty_rec.events.is_empty());
    assert_eq!(empty_rec.valid_bytes, 0);
    assert_eq!(empty_rec.dropped_tail_bytes, 0);
    let dir_err = recover_events_wal(missing.parent().expect("parent"))
        .expect_err("directory path must return Io error");
    assert!(matches!(dir_err, WalError::Io(_)));
    assert!(dir_err.to_string().contains("wal i/o:"));
    assert!(WalError::CorruptLine(3, "bad".into())
        .to_string()
        .contains("wal line 3: bad"));
    assert!(WalError::NonMonotonicSeq(5, 4)
        .to_string()
        .contains("non-monotonic seq 4 <= 5"));
    let _ = fs::remove_dir_all(missing.parent().expect("parent"));

    let wal = temp_wal_path("corrupt-cases");
    let line0 = signed_line(&step_event(0, 0, 1.5));
    let line1_ev = step_event(1, 1, 1.25);
    let line1_payload = serde_json::to_string(&line1_ev).expect("serialize line1");
    let line1_crc = crc32_ieee(line1_payload.as_bytes());
    let empty_obj_crc = crc32_ieee(b"{}");
    // Every envelope/shape case carries the CRC of the payload its own check slices out,
    // so the CRC check cannot be what rejects it: each case fails only through its own check.
    let crc_of = |payload: &str| format!("{:08x}", crc32_ieee(payload.as_bytes()));
    let trailing_crc = crc_of(&format!("{line1_payload}}}"));
    let serde_msg = serde_json::from_slice::<SequencedTrainEvent>(b"{}")
        .unwrap_err()
        .to_string();
    let bad_utf8: Vec<u8> = vec![0xff, 0xfe];
    let utf8_msg = std::str::from_utf8(&bad_utf8)
        .expect_err("0xff is never valid UTF-8")
        .to_string();

    // (raw line bytes, exact expected CorruptLine message)
    let corrupt_lines: Vec<(Vec<u8>, String)> = vec![
        (b"{\n".to_vec(), "missing crc32".to_string()),
        (b"{\"crc32\":\"\n".to_vec(), "invalid envelope".to_string()),
        // No event field, so there is no payload to checksum; the envelope check rejects first.
        (
            b"{\"crc32\":\"12345678\"\n".to_vec(),
            "invalid envelope".to_string(),
        ),
        (
            format!("{{\"crc32\":\"{}\",\"event\":}}\n", crc_of("")).into_bytes(),
            "invalid envelope".to_string(),
        ),
        (
            format!("{{\"crc32\":\"{}\",\"event\":1}}\n", crc_of("1")).into_bytes(),
            "invalid envelope".to_string(),
        ),
        (
            format!("{{\"crc32\":\"{}\",\"event\":{{}}\n", crc_of("{")).into_bytes(),
            "invalid envelope".to_string(),
        ),
        (
            format!("{{\"crc32\":\"{}\",\"other\":{{}}}}\n", crc_of("{}")).into_bytes(),
            "invalid envelope".to_string(),
        ),
        (
            format!("{{\"crc32\":\"{trailing_crc}\",\"event\":{line1_payload}}} \n").into_bytes(),
            "invalid envelope".to_string(),
        ),
        (
            format!("{{\"crc32\":\"{empty_obj_crc:08x}\",\"event\":{{}}}}\n").into_bytes(),
            serde_msg,
        ),
        (vec![0xff, 0xfe, b'\n'], utf8_msg),
        (
            format!(
                "{{\"crc32\":\"{:08x}\",\"event\":{line1_payload}}}\n",
                line1_crc ^ 0x1
            )
            .into_bytes(),
            "crc32 mismatch".to_string(),
        ),
        (
            format!(
                "{{\"crc32\":\"{:08x}\",\"event\":{line1_payload}}}\n",
                line1_crc ^ 0x1000_0000
            )
            .into_bytes(),
            "crc32 mismatch".to_string(),
        ),
        (
            format!("{{\"crc32\":\"00000000\",\"event\":{line1_payload}}}\n").into_bytes(),
            "crc32 mismatch".to_string(),
        ),
        (
            format!("{{\"crc32\":\"ffffffff\",\"event\":{line1_payload}}}\n").into_bytes(),
            "crc32 mismatch".to_string(),
        ),
        (
            format!("{{\"crc32\":\"zzzzzzzz\",\"event\":{line1_payload}}}\n").into_bytes(),
            "bad crc32".to_string(),
        ),
        (
            format!("{{\"crc32\":\"-0000001\",\"event\":{line1_payload}}}\n").into_bytes(),
            "bad crc32".to_string(),
        ),
        (
            format!("{{\"crc32\":\"        \",\"event\":{line1_payload}}}\n").into_bytes(),
            "bad crc32".to_string(),
        ),
        (
            format!(
                "{{\"crc32\":\"{line1_crc:08x}\",\"event\":{}}}\n",
                serde_json::to_string(&step_event(2, 1, 1.25)).expect("serialize mutated seq")
            )
            .into_bytes(),
            "crc32 mismatch".to_string(),
        ),
    ];

    for (idx, (bad, want)) in corrupt_lines.iter().enumerate() {
        let mut bytes = line0.as_bytes().to_vec();
        bytes.extend_from_slice(bad);
        fs::write(&wal, &bytes).expect("write corrupt case");
        let err = recover_events_wal(&wal).unwrap_err_or_panic(idx);
        assert!(
            matches!(&err, WalError::CorruptLine(2, m) if m == want),
            "case {idx} expected CorruptLine(2, {want:?}), got {err:?}"
        );
        assert!(matches!(
            EventWalWriter::open(&wal),
            Err(WalError::CorruptLine(2, ref m)) if m == want
        ));
    }

    // Uppercase CRC32 hex is accepted when checksum matches.
    let upper = format!("{line0}{{\"crc32\":\"{line1_crc:08X}\",\"event\":{line1_payload}}}\n");
    fs::write(&wal, upper).expect("write uppercase crc");
    let rec = recover_events_wal(&wal).expect("uppercase hex recovers");
    assert_eq!(rec.events.len(), 2);
    assert_eq!(rec.events[1].seq_id, 1);

    // Non-monotonic seq_id on disk (equal and decreasing) must fail closed during recovery.
    for dup_seq in [5_u64, 4_u64] {
        let content = format!(
            "{}{}",
            signed_line(&step_event(5, 1, 1.0)),
            signed_line(&step_event(dup_seq, 2, 0.9))
        );
        fs::write(&wal, content).expect("write non-monotonic wal");
        let err = recover_events_wal(&wal).expect_err("non-monotonic seq on disk must fail");
        assert!(matches!(err, WalError::NonMonotonicSeq(5, g) if g == dup_seq));
        assert!(matches!(
            EventWalWriter::open(&wal),
            Err(WalError::NonMonotonicSeq(5, g)) if g == dup_seq
        ));
    }

    let _ = fs::remove_dir_all(wal.parent().expect("parent"));
}

trait ExpectErrExt<T, E> {
    fn unwrap_err_or_panic(self, idx: usize) -> E;
}

impl<T: std::fmt::Debug, E> ExpectErrExt<T, E> for Result<T, E> {
    fn unwrap_err_or_panic(self, idx: usize) -> E {
        match self {
            Ok(v) => panic!("case {idx} unexpectedly succeeded: {v:?}"),
            Err(e) => e,
        }
    }
}

#[test]
fn wal_handles_blank_and_whitespace_only_lines() {
    let wal = temp_wal_path("blank-whitespace");

    // Empty file and blank-only files recover 0 events with 0 dropped tail bytes.
    fs::write(&wal, b"").expect("write empty");
    assert_eq!(recover_events_wal(&wal).expect("empty"), Default::default());
    fs::write(&wal, b"\n\r\n\n").expect("write blank lines");
    let blank_only = recover_events_wal(&wal).expect("blank-only");
    assert!(blank_only.events.is_empty());
    assert_eq!(blank_only.valid_bytes, 4);
    assert_eq!(blank_only.dropped_tail_bytes, 0);

    // Leading, intermediate, and trailing blank lines (\n and \r\n) and CRLF records recover.
    let l0 = signed_line(&step_event(0, 0, 2.0));
    let l1_crlf = format!(
        "{}\r\n",
        signed_line(&step_event(1, 1, 1.5)).trim_end_matches('\n')
    );
    let with_blanks = format!("\n{l0}\r\n\n{l1_crlf}\n");
    fs::write(&wal, &with_blanks).expect("write blanks around records");
    let rec = recover_events_wal(&wal).expect("recover with blanks");
    assert_eq!(rec.events.len(), 2);
    assert_eq!(rec.events[0].seq_id, 0);
    assert_eq!(rec.events[1].seq_id, 1);
    assert_eq!(rec.valid_bytes, with_blanks.len() as u64);
    assert_eq!(rec.dropped_tail_bytes, 0);

    // Blank lines still increment 1-based line_no for subsequent corrupt lines.
    let err = recover_events_wal(&{
        let p = wal.with_file_name("blank-lineno.jsonl");
        fs::write(&p, format!("\n\r\n{l0}\nbad\n")).expect("write");
        p
    })
    .expect_err("line 5 must fail");
    assert!(matches!(err, WalError::CorruptLine(5, _)));

    // Newline-terminated whitespace-only lines fail closed as CorruptLine.
    for ws in ["   \n", "\t\n", " \r\n"] {
        fs::write(&wal, format!("{l0}{ws}")).expect("write ws line");
        let err = recover_events_wal(&wal).expect_err("whitespace-only line must fail closed");
        assert!(matches!(err, WalError::CorruptLine(2, _)));
        assert!(matches!(
            EventWalWriter::open(&wal),
            Err(WalError::CorruptLine(2, _))
        ));
    }

    // Unterminated whitespace-only EOF tail is dropped and healed cleanly on reopen.
    fs::write(&wal, format!("{l0}   \t")).expect("write unterminated ws tail");
    let tail_rec = recover_events_wal(&wal).expect("recover unterminated ws tail");
    assert_eq!(tail_rec.events.len(), 1);
    assert_eq!(tail_rec.valid_bytes, l0.len() as u64);
    assert_eq!(tail_rec.dropped_tail_bytes, 4);
    {
        let mut w = EventWalWriter::open(&wal).expect("reopen after ws tail");
        w.append(&step_event(1, 1, 1.2)).expect("append seq 1");
        w.sync().expect("sync");
    }
    let healed = recover_events_wal(&wal).expect("recover healed ws tail");
    assert_eq!(healed.events.len(), 2);
    assert_eq!(healed.dropped_tail_bytes, 0);

    let _ = fs::remove_dir_all(wal.parent().expect("parent"));
}

#[test]
fn wal_unterminated_trailing_line_truncates_and_supports_subsequent_appends() {
    // Case 1: unterminated tail on line 1 (valid_bytes == 0, last_seq_id == None).
    let wal1 = temp_wal_path("unterminated-line1");
    let first_tail = b"{\"crc32\":\"deadbeef\",\"event\":{\"seq_id\":0";
    fs::write(&wal1, first_tail).expect("write line-1 tail");
    let rec1 = recover_events_wal(&wal1).expect("recover line-1 tail");
    assert!(rec1.events.is_empty());
    assert_eq!(rec1.valid_bytes, 0);
    assert_eq!(rec1.dropped_tail_bytes, first_tail.len() as u64);
    {
        let mut w = EventWalWriter::open(&wal1).expect("open heals line-1 tail");
        assert_eq!(w.last_seq_id(), None);
        w.append(&step_event(0, 0, 2.5)).expect("append 0");
        w.append(&step_event(1, 1, 2.0)).expect("append 1");
        w.sync().expect("sync");
    }
    let healed1 = recover_events_wal(&wal1).expect("recover after line-1 heal");
    assert_eq!(healed1.events.len(), 2);
    assert_eq!(healed1.dropped_tail_bytes, 0);
    assert_eq!(healed1.events[0].seq_id, 0);
    assert_eq!(healed1.events[1].seq_id, 1);
    let _ = fs::remove_dir_all(wal1.parent().expect("parent"));

    // Case 2: dropped tail is longer than the subsequent appended record (verifies set_len).
    let wal2 = temp_wal_path("unterminated-long-tail");
    let valid0 = signed_line(&step_event(0, 0, 3.0));
    let mut long_tail = String::from("{\"crc32\":\"00000000\",\"event\":");
    long_tail.push_str(&"x".repeat(512));
    fs::write(&wal2, format!("{valid0}{long_tail}")).expect("write long tail");
    let rec2 = recover_events_wal(&wal2).expect("recover long tail");
    assert_eq!(rec2.events.len(), 1);
    assert_eq!(rec2.valid_bytes, valid0.len() as u64);
    assert_eq!(rec2.dropped_tail_bytes, long_tail.len() as u64);

    let written_len = {
        let mut w = EventWalWriter::open(&wal2).expect("open heals long tail");
        assert_eq!(w.last_seq_id(), Some(0));
        let n = w.append(&step_event(1, 1, 2.25)).expect("append shorter 1");
        w.sync().expect("sync");
        n
    };
    let meta_len = fs::metadata(&wal2).expect("metadata").len();
    assert_eq!(meta_len, rec2.valid_bytes + written_len as u64);
    let healed2 = recover_events_wal(&wal2).expect("recover after long tail");
    assert_eq!(healed2.events.len(), 2);
    assert_eq!(healed2.dropped_tail_bytes, 0);

    // Case 3: blank lines + unterminated tail, multiple appends, then second reopen.
    let mut f = OpenOptions::new()
        .append(true)
        .open(&wal2)
        .expect("open append");
    f.write_all(b"\n\r\n{\"crc32\":\"abcd")
        .expect("append blanks + tail");
    drop(f);
    {
        let mut w = EventWalWriter::open(&wal2).expect("reopen after blanks + tail");
        assert_eq!(w.last_seq_id(), Some(1));
        w.append(&step_event(2, 2, 1.8)).expect("append 2");
        w.append(&step_event(3, 3, 1.4)).expect("append 3");
        w.sync().expect("sync");
    }
    {
        let mut w = EventWalWriter::open(&wal2).expect("second reopen");
        assert_eq!(w.last_seq_id(), Some(3));
        w.append(&step_event(4, 4, 1.1)).expect("append 4");
        w.sync().expect("sync");
    }
    let final_rec = recover_events_wal(&wal2).expect("final recover");
    assert_eq!(final_rec.dropped_tail_bytes, 0);
    let seqs: Vec<u64> = final_rec.events.iter().map(|e| e.seq_id).collect();
    assert_eq!(seqs, vec![0, 1, 2, 3, 4]);

    let _ = fs::remove_dir_all(wal2.parent().expect("parent"));
}
