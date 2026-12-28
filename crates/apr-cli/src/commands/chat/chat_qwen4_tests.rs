//! `ProvableContracts/Theorems/Inference/ChatHistory.lean` proves the rows these tests read.
use super::{answer_part, Memory};
use crate::commands::lean_cases::{rows, workspace_file_or_skip};

const LEAN_REL: &str =
    "crates/aprender-contracts-staging/lean/ProvableContracts/Theorems/Inference/ChatHistory.lean";

/// FALSIFY-CHAT-HISTORY-8079: with thinking on the first end mark closes the thinking, and without
/// one there is no answer. With thinking off the whole reply is the answer.
#[test]
fn falsify_chat_history_8079_an_answer_is_that_of_the_lean_table() {
    let Some(lean) = workspace_file_or_skip(
        "falsify_chat_history_8079_an_answer_is_that_of_the_lean_table",
        LEAN_REL,
    ) else {
        return;
    };
    for (thinking, reply, answer) in rows::<(bool, String, Vec<String>)>(&lean, "answerCases") {
        let answer = answer.first().map(String::as_str);
        assert_eq!(answer_part(&reply, Some(thinking)), answer, "{reply:?}");
        if !thinking {
            assert_eq!(answer_part(&reply, None), answer, "{reply:?}");
        }
    }
}

/// The messages of the next turn after the lines of each row. That a failed turn is not kept is
/// decided in `turn`, which needs a model: the tests that type into the binary show it.
#[test]
fn falsify_chat_history_8079_a_turn_sends_the_messages_of_the_lean_table() {
    let Some(lean) = workspace_file_or_skip(
        "falsify_chat_history_8079_a_turn_sends_the_messages_of_the_lean_table",
        LEAN_REL,
    ) else {
        return;
    };
    type Row = (Vec<String>, Vec<(String, String)>, Vec<(String, String)>);
    for row in rows::<Row>(&lean, "talkCases") {
        let (system, lines, messages) = row.clone();
        let mut memory = Memory {
            system: system.first().cloned(),
            history: Vec::new(),
        };
        for (word, text) in &lines {
            if word != "ask" {
                memory.command(word, text);
            } else if memory.sent(text).iter().all(|m| m.content != "TOO LONG") {
                memory.keep(text, "Z");
            }
        }
        let sent = memory.sent("Q").into_iter();
        let sent: Vec<(String, String)> = sent.map(|m| (m.role, m.content)).collect();
        assert_eq!(sent, messages, "{row:?}");
    }
}
