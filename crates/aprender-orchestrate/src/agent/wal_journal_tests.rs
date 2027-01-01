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
