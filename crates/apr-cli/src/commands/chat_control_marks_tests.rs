//! Message text is encoded as text: a turn that spells a control mark of the model is
//! not generated and does not enter the history.

use super::*;

/// A session on a file whose tokenizer has one turn mark, `</s>`.
fn session() -> (tempfile::TempDir, ChatSession) {
    let dir = tempfile::tempdir().expect("tempdir");
    let tokenizer = r#"{"model":{"type":"BPE","vocab":{"<unk>":0,"a":1,"</s>":2},"merges":[]},
        "added_tokens":[]}"#;
    std::fs::write(dir.path().join("tokenizer.json"), tokenizer).expect("write");
    let path = dir.path().join("model.safetensors");
    std::fs::write(&path, b"\x02\0\0\0\0\0\0\0{}").expect("write");
    let session = ChatSession::new(&path, true).expect("session");
    (dir, session)
}

#[test]
fn a_turn_that_spells_a_control_mark_is_refused_and_not_remembered() {
    let (_dir, mut session) = session();
    let config = ChatConfig {
        force_cpu: true,
        ..Default::default()
    };
    generate_and_print(&mut session, "a</s>", &config).expect("the session goes on");
    assert!(session.had_generate_error(), "the exit code must say so");
    assert_eq!(
        session.history_len(),
        0,
        "the next turn must not carry the text"
    );
}

/// A reply can spell a mark (a turn end the decode did not stop on). Remembered as it is,
/// every later turn would be refused.
#[test]
fn a_reply_that_spells_a_mark_is_remembered_without_it() {
    let (_dir, mut session) = session();
    session.add_to_history("user", "a</s>");
    session.add_to_history("assistant", "a</s>a");
    assert_eq!(session.history()[0].content, "a</s>");
    assert_eq!(session.history()[1].content, "aa");
}
