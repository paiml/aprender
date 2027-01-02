use super::*;
use serde_json::json;
use std::io::Write as _;

fn sample_prompt_receipt() -> PromptReceipt {
    let h = sha256_hex(b"hello");
    PromptReceipt {
        input_bytes_sent: 5,
        input_bytes_consumed: 5,
        prompt_sha256: h.clone(),
        prompt_tokens: 2,
        completion_tokens: 4,
        actual_model_sha256: h,
    }
}

fn sample_exec_receipt(tool: &str) -> ToolExecutionReceipt {
    ToolExecutionReceipt {
        tool_name: tool.to_string(),
        exit_code: 0,
        elapsed_ms: 12,
        stdout_blake3: blake3::hash(b"ok").to_hex().to_string(),
        stderr_blake3: blake3::hash(b"").to_hex().to_string(),
    }
}

fn sample_turn_begin(turn_id: u64, epoch: u64) -> SessionRecord {
    SessionRecord::TurnBegin {
        turn_id,
        epoch,
        provider: "openai_responses".to_string(),
        resolved_model_id: "gpt-4.1-mini-2025-04-14".to_string(),
        validation_budget_remaining: 3,
        is_provider_turn: true,
        prompt_receipt: Some(sample_prompt_receipt()),
    }
}

fn forge_frame(
    seq: u64,
    turn_epoch: u64,
    session_id: &str,
    prev_hash: &str,
    record: SessionRecord,
) -> WalFrame {
    let ts_unix_ms = 1_700_000_000_000 + seq;
    let frame_hash = compute_frame_hash(
        WAL_SCHEMA_VERSION,
        seq,
        turn_epoch,
        session_id,
        ts_unix_ms,
        prev_hash,
        &record,
    )
    .expect("compute hash");
    WalFrame {
        schema_version: WAL_SCHEMA_VERSION,
        seq,
        turn_epoch,
        session_id: session_id.to_string(),
        ts_unix_ms,
        prev_hash: prev_hash.to_string(),
        frame_hash,
        record,
    }
}

#[test]
fn rejects_invalid_session_ids() {
    assert!(validate_session_id("").is_err());
    assert!(validate_session_id("../escape").is_err());
    assert!(validate_session_id("a/b").is_err());
    assert!(validate_session_id(&"x".repeat(65)).is_err());
    assert!(validate_session_id("sess_01-AB").is_ok());
}

#[test]
fn enforces_provider_turn_prompt_receipt_invariant() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut wal = WalSessionJournal::open(dir.path(), "sess_receipt").expect("open");
    let bad = SessionRecord::TurnBegin {
        turn_id: 1,
        epoch: 1,
        provider: "anthropic".to_string(),
        resolved_model_id: "m".to_string(),
        validation_budget_remaining: 2,
        is_provider_turn: true,
        prompt_receipt: None,
    };
    assert!(matches!(wal.append_durable(1, &bad), Err(JournalError::InvalidRecord(_))));
}

#[test]
fn chains_blake3_hashes_detects_metadata_tamper_and_projects_event_envelope() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut wal = WalSessionJournal::open(dir.path(), "sess_chain").expect("open");
    let f1 = wal.append_durable(1, &sample_turn_begin(1, 1)).expect("f1");
    assert_eq!(f1.seq, 1);
    assert_eq!(f1.prev_hash, GENESIS_PREV_HASH);

    let env = f1.to_event_envelope_v1().expect("project");
    assert_eq!(env.schema_version, WAL_SCHEMA_VERSION);
    assert_eq!(env.event_kind, "turn_begin");
    assert_eq!(env.frame_hash, f1.frame_hash);

    let args_hash = canonical_args_sha256(&json!({"b": 2, "a": 1}));
    assert_eq!(args_hash, canonical_args_sha256(&json!({"a": 1, "b": 2})));

    let f2 = wal
        .append_durable(
            1,
            &SessionRecord::ToolIntent {
                turn_id: 1,
                tool_call_id: "call_1".to_string(),
                tool_name: "read_file".to_string(),
                args_sha256: args_hash,
            },
        )
        .expect("f2");
    assert_eq!(f2.prev_hash, f1.frame_hash);

    let f3 = wal
        .append_durable(
            1,
            &SessionRecord::ToolOutcome {
                turn_id: 1,
                tool_call_id: "call_1".to_string(),
                kind: ToolOutcomeKind::Executed {
                    output_sha256: sha256_hex(b"ok"),
                    content: "ok".to_string(),
                    is_error: false,
                    exec_receipt: Box::new(sample_exec_receipt("read_file")),
                    external_receipt: Some(Box::new(VerifiedExternalReceipt {
                        server_id: "apr-browser".to_string(),
                        receipt_sha256: sha256_hex(b"r"),
                        signature_hex: "aa".repeat(64),
                        public_key_hex: "bb".repeat(32),
                    })),
                },
            },
        )
        .expect("f3");
    assert_eq!(f3.prev_hash, f2.frame_hash);

    wal.append_durable(
        1,
        &SessionRecord::TurnEnd {
            turn_id: 1,
            stop_reason: "end_turn".to_string(),
            validation_retries_used: 0,
        },
    )
    .expect("f4");

    let path = wal.journal_path().to_path_buf();
    let rec = recover_journal(&path).expect("recover");
    assert_eq!(rec.frames.len(), 4);
    assert!(rec.interrupted_tools.is_empty());
    assert!(!rec.had_corrupt_tail);

    // Tamper with `turn_epoch` metadata in frame 1 — hash verification MUST fail closed.
    let raw = fs::read_to_string(&path).expect("read");
    let tampered = raw.replacen("\"turn_epoch\":1", "\"turn_epoch\":2", 1);
    fs::write(&path, tampered).expect("write tampered");
    assert!(matches!(recover_journal(&path), Err(JournalError::ChainCorrupted { line: 1, .. })));
}

#[test]
fn detects_unterminated_eof_tail_and_interrupted_tool_intent_without_replay() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = {
        let mut wal = WalSessionJournal::open(dir.path(), "sess_crash").expect("open");
        wal.append_durable(1, &sample_turn_begin(1, 1)).expect("begin");
        wal.append_durable(
            1,
            &SessionRecord::ToolIntent {
                turn_id: 1,
                tool_call_id: "call_crash".to_string(),
                tool_name: "shell".to_string(),
                args_sha256: sha256_hex(b"{}"),
            },
        )
        .expect("intent");
        wal.journal_path().to_path_buf()
    };

    // Append unterminated partial bytes (no trailing '\n') simulating mid-write crash.
    let mut raw = OpenOptions::new().append(true).open(&path).expect("append");
    raw.write_all(b"{\"schema_version\":1,\"seq\":3,\"partial").expect("write");
    drop(raw);

    let rec = recover_journal(&path).expect("recover");
    assert!(rec.had_corrupt_tail);
    assert_eq!(rec.frames.len(), 2);
    assert_eq!(rec.interrupted_tools.len(), 1);
    assert_eq!(rec.interrupted_tools[0].tool_call_id, "call_crash");

    // Reopening truncates the uncommitted tail cleanly and resumes at seq 3.
    let mut reopened = WalSessionJournal::open(dir.path(), "sess_crash").expect("reopen");
    let f3 = reopened
        .append_durable(
            1,
            &SessionRecord::ToolOutcome {
                turn_id: 1,
                tool_call_id: "call_crash".to_string(),
                kind: ToolOutcomeKind::OutcomeUnknown {
                    reason: "interrupted after intent before outcome".to_string(),
                },
            },
        )
        .expect("outcome unknown");
    assert_eq!(f3.seq, 3);
}

#[test]
fn rejects_malformed_complete_final_line_and_single_writer_lock() {
    let dir = tempfile::tempdir().expect("tempdir");
    let wal = WalSessionJournal::open(dir.path(), "sess_lock").expect("open");
    assert!(matches!(
        WalSessionJournal::open(dir.path(), "sess_lock"),
        Err(JournalError::AlreadyLocked(_))
    ));
    let path = wal.journal_path().to_path_buf();
    drop(wal);

    // Complete line (with '\n') that is malformed MUST fail closed, not be treated as tail.
    fs::write(&path, b"{not valid json}\n").expect("write");
    assert!(matches!(recover_journal(&path), Err(JournalError::ChainCorrupted { line: 1, .. })));
}

#[cfg(unix)]
#[test]
fn enforces_private_0700_0600_modes_and_rejects_symlinks() {
    use std::os::unix::fs::{symlink, PermissionsExt};

    let dir = tempfile::tempdir().expect("tempdir");
    let wal = WalSessionJournal::open(dir.path(), "sess_perms").expect("open");
    let session_dir = dir.path().join("sess_perms");
    let lock_path = session_dir.join(".writer.lock");
    let journal_path = wal.journal_path().to_path_buf();

    assert_eq!(fs::metadata(&session_dir).expect("dir meta").permissions().mode() & 0o777, 0o700);
    assert_eq!(fs::metadata(&lock_path).expect("lock meta").permissions().mode() & 0o777, 0o600);
    assert_eq!(
        fs::metadata(&journal_path).expect("journal meta").permissions().mode() & 0o777,
        0o600
    );
    drop(wal);

    // 1. Symlink as session_dir
    let target_dir = dir.path().join("real_target_dir");
    fs::create_dir(&target_dir).expect("mkdir");
    symlink(&target_dir, dir.path().join("sess_sym_dir")).expect("symlink dir");
    assert!(matches!(
        WalSessionJournal::open(dir.path(), "sess_sym_dir"),
        Err(JournalError::UnsafePath(_))
    ));

    // 2. Symlink as .writer.lock
    let sess_lock_dir = dir.path().join("sess_sym_lock");
    fs::create_dir(&sess_lock_dir).expect("mkdir");
    let decoy = dir.path().join("decoy.txt");
    fs::write(&decoy, b"decoy").expect("write decoy");
    symlink(&decoy, sess_lock_dir.join(".writer.lock")).expect("symlink lock");
    assert!(matches!(
        WalSessionJournal::open(dir.path(), "sess_sym_lock"),
        Err(JournalError::UnsafePath(_))
    ));

    // 3. Symlink as journal.jsonl (both open and recover_journal)
    let sess_j_dir = dir.path().join("sess_sym_journal");
    fs::create_dir(&sess_j_dir).expect("mkdir");
    let sym_j = sess_j_dir.join("journal.jsonl");
    symlink(&decoy, &sym_j).expect("symlink journal");
    assert!(matches!(
        WalSessionJournal::open(dir.path(), "sess_sym_journal"),
        Err(JournalError::UnsafePath(_))
    ));
    assert!(matches!(recover_journal(&sym_j), Err(JournalError::UnsafePath(_))));
}

#[cfg(unix)]
#[test]
fn rejects_fifo_at_session_dir_without_blocking() {
    let dir = tempfile::tempdir().expect("tempdir");
    let fifo_path = dir.path().join("sess_fifo");
    let status =
        std::process::Command::new("mkfifo").arg(&fifo_path).status().expect("invoke mkfifo");
    assert!(status.success(), "mkfifo failed");

    let res = WalSessionJournal::open(dir.path(), "sess_fifo");
    assert!(matches!(res, Err(JournalError::UnsafePath(_))));
    drop(dir);
}

#[test]
fn rejects_turn_end_with_unresolved_intent_in_writer_and_recovery() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut wal = WalSessionJournal::open(dir.path(), "sess_unresolved").expect("open");
    let f1 = wal.append_durable(1, &sample_turn_begin(1, 1)).expect("begin");
    let f2 = wal
        .append_durable(
            1,
            &SessionRecord::ToolIntent {
                turn_id: 1,
                tool_call_id: "c_open".to_string(),
                tool_name: "shell".to_string(),
                args_sha256: sha256_hex(b"{}"),
            },
        )
        .expect("intent");

    // Writer must forbid TurnEnd while ToolIntent is unresolved.
    let end_rec = SessionRecord::TurnEnd {
        turn_id: 1,
        stop_reason: "end_turn".to_string(),
        validation_retries_used: 0,
    };
    assert!(matches!(wal.append_durable(1, &end_rec), Err(JournalError::InvalidRecord(_))));

    // Duplicate ToolIntent must also be rejected.
    assert!(matches!(
        wal.append_durable(
            1,
            &SessionRecord::ToolIntent {
                turn_id: 1,
                tool_call_id: "c_open".to_string(),
                tool_name: "shell".to_string(),
                args_sha256: sha256_hex(b"{}"),
            },
        ),
        Err(JournalError::InvalidRecord(_))
    ));

    // ToolOutcome with wrong turn_id or unknown tool_call_id must be rejected.
    assert!(matches!(
        wal.append_durable(
            1,
            &SessionRecord::ToolOutcome {
                turn_id: 2,
                tool_call_id: "c_open".to_string(),
                kind: ToolOutcomeKind::Rejected { reason: "bad".to_string() },
            },
        ),
        Err(JournalError::InvalidRecord(_))
    ));
    assert!(matches!(
        wal.append_durable(
            1,
            &SessionRecord::ToolOutcome {
                turn_id: 1,
                tool_call_id: "c_unknown".to_string(),
                kind: ToolOutcomeKind::Rejected { reason: "bad".to_string() },
            },
        ),
        Err(JournalError::InvalidRecord(_))
    ));

    // Manually forge a TurnEnd frame on disk while c_open is unresolved — recover_journal MUST fail closed.
    let forged_end = forge_frame(3, 1, "sess_unresolved", &f2.frame_hash, end_rec);
    let path = wal.journal_path().to_path_buf();
    drop(wal);
    let mut raw = OpenOptions::new().append(true).open(&path).expect("open");
    writeln!(raw, "{}", serde_json::to_string(&forged_end).expect("ser")).expect("write");
    drop(raw);
    let _ = f1;
    assert!(matches!(recover_journal(&path), Err(JournalError::ChainCorrupted { line: 3, .. })));
}

#[test]
fn truncate_uncommitted_tail_directly_and_syncs_writer_state() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut wal = WalSessionJournal::open(dir.path(), "sess_trunc").expect("open");
    wal.append_durable(1, &sample_turn_begin(1, 1)).expect("f1");
    let valid_len = fs::metadata(wal.journal_path()).expect("meta").len();

    // Inject partial uncommitted tail directly while handle is open.
    let mut raw = OpenOptions::new().append(true).open(wal.journal_path()).expect("append");
    raw.write_all(b"{\"schema_version\":1,\"seq\":2,\"broken").expect("write tail");
    drop(raw);

    let truncated_to = wal.truncate_uncommitted_tail().expect("truncate");
    assert_eq!(truncated_to, valid_len);
    assert_eq!(fs::metadata(wal.journal_path()).expect("meta").len(), valid_len);

    // Subsequent append continues cleanly at seq 2.
    let f2 = wal
        .append_durable(
            1,
            &SessionRecord::TurnEnd {
                turn_id: 1,
                stop_reason: "end_turn".to_string(),
                validation_retries_used: 0,
            },
        )
        .expect("f2");
    assert_eq!(f2.seq, 2);
    let rec = recover_journal(wal.journal_path()).expect("recover");
    assert_eq!(rec.frames.len(), 2);
    assert!(!rec.had_corrupt_tail);
}

#[test]
fn rejects_cross_session_substitution_epoch_regression_dup_keys_and_oversized_frame() {
    let dir = tempfile::tempdir().expect("tempdir");
    let sess_a_dir = dir.path().join("sess_a");
    let sess_b_dir = dir.path().join("sess_b");
    {
        let mut wal_a = WalSessionJournal::open(dir.path(), "sess_a").expect("open a");
        wal_a.append_durable(2, &sample_turn_begin(1, 2)).expect("begin");
        // Epoch regression in writer must fail.
        assert!(matches!(
            wal_a.append_durable(1, &sample_turn_begin(2, 1)),
            Err(JournalError::InvalidRecord(_))
        ));
        // TurnBegin.epoch != frame turn_epoch must fail.
        assert!(matches!(
            wal_a.append_durable(3, &sample_turn_begin(2, 2)),
            Err(JournalError::InvalidRecord(_))
        ));
        // Oversized frame must fail with FrameTooLarge.
        let big = "x".repeat(MAX_WAL_FRAME_BYTES);
        let big_hash = sha256_hex(big.as_bytes());
        assert!(matches!(
            wal_a.append_durable(
                2,
                &SessionRecord::ConversationItem {
                    turn_id: 1,
                    role: "user".to_string(),
                    content_sha256: big_hash,
                    payload: big,
                },
            ),
            Err(JournalError::FrameTooLarge(_))
        ));
    }

    // Copy sess_a's journal into sess_b — opening sess_b MUST reject session_id mismatch.
    fs::create_dir_all(&sess_b_dir).expect("mkdir b");
    fs::copy(sess_a_dir.join("journal.jsonl"), sess_b_dir.join("journal.jsonl")).expect("copy");
    assert!(matches!(
        WalSessionJournal::open(dir.path(), "sess_b"),
        Err(JournalError::ChainCorrupted { line: 1, .. })
    ));

    // Epoch regression in recovered file MUST fail closed.
    let reg_path = dir.path().join("epoch_reg.jsonl");
    let f1 = forge_frame(1, 5, "sess_reg", GENESIS_PREV_HASH, sample_turn_begin(1, 5));
    let f2 = forge_frame(2, 4, "sess_reg", &f1.frame_hash, sample_turn_begin(2, 4));
    let content = format!(
        "{}\n{}\n",
        serde_json::to_string(&f1).expect("s1"),
        serde_json::to_string(&f2).expect("s2")
    );
    fs::write(&reg_path, content).expect("write");
    assert!(matches!(
        recover_journal(&reg_path),
        Err(JournalError::ChainCorrupted { line: 2, .. })
    ));

    // Duplicate JSON keys in a WAL line MUST fail closed.
    let dup_path = dir.path().join("dup_keys.jsonl");
    fs::write(&dup_path, b"{\"schema_version\":1,\"schema_version\":1}\n").expect("write");
    assert!(matches!(
        recover_journal(&dup_path),
        Err(JournalError::ChainCorrupted { line: 1, .. })
    ));

    // Oversized WAL line during recovery MUST fail closed without OOM.
    let over_path = dir.path().join("oversized.jsonl");
    let mut big_line = vec![b'a'; MAX_WAL_FRAME_BYTES + 16];
    big_line.push(b'\n');
    fs::write(&over_path, big_line).expect("write");
    assert!(matches!(
        recover_journal(&over_path),
        Err(JournalError::ChainCorrupted { line: 1, .. })
    ));
}

#[test]
fn validates_payload_digests_and_external_receipt_hex() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut wal = WalSessionJournal::open(dir.path(), "sess_digests").expect("open");
    wal.append_durable(1, &sample_turn_begin(1, 1)).expect("begin");

    // Bad ConversationItem content_sha256
    assert!(matches!(
        wal.append_durable(
            1,
            &SessionRecord::ConversationItem {
                turn_id: 1,
                role: "user".to_string(),
                content_sha256: sha256_hex(b"wrong"),
                payload: "actual".to_string(),
            },
        ),
        Err(JournalError::InvalidRecord(_))
    ));

    // Register intent then test bad output_sha256 and bad external_receipt hex.
    wal.append_durable(
        1,
        &SessionRecord::ToolIntent {
            turn_id: 1,
            tool_call_id: "c1".to_string(),
            tool_name: "read".to_string(),
            args_sha256: sha256_hex(b"{}"),
        },
    )
    .expect("intent");

    assert!(matches!(
        wal.append_durable(
            1,
            &SessionRecord::ToolOutcome {
                turn_id: 1,
                tool_call_id: "c1".to_string(),
                kind: ToolOutcomeKind::Executed {
                    output_sha256: sha256_hex(b"mismatch"),
                    content: "ok".to_string(),
                    is_error: false,
                    exec_receipt: Box::new(sample_exec_receipt("read")),
                    external_receipt: None,
                },
            },
        ),
        Err(JournalError::InvalidRecord(_))
    ));

    assert!(matches!(
        wal.append_durable(
            1,
            &SessionRecord::ToolOutcome {
                turn_id: 1,
                tool_call_id: "c1".to_string(),
                kind: ToolOutcomeKind::Executed {
                    output_sha256: sha256_hex(b"ok"),
                    content: "ok".to_string(),
                    is_error: false,
                    exec_receipt: Box::new(sample_exec_receipt("read")),
                    external_receipt: Some(Box::new(VerifiedExternalReceipt {
                        server_id: "apr-browser".to_string(),
                        receipt_sha256: "NOT_HEX".to_string(),
                        signature_hex: "aa".repeat(64),
                        public_key_hex: "bb".repeat(32),
                    })),
                },
            },
        ),
        Err(JournalError::InvalidRecord(_))
    ));
}
