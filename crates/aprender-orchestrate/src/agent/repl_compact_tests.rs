//! What `ProvableContracts.Claims.compact_keeps` and `compact_twice` prove of the formula, checked
//! on `compact_history`.

use super::*;
use crate::agent::driver::{Message, ToolCall, ToolResultMsg};
use proptest::prelude::*;

fn history() -> impl Strategy<Value = Vec<Message>> {
    prop::collection::vec(0u8..5, 0..40).prop_map(|kinds| {
        kinds
            .into_iter()
            .enumerate()
            .map(|(i, kind)| match kind {
                0 => Message::System(format!("system {i}")),
                1 => Message::User(format!("question {i}")),
                2 => Message::Assistant(format!("answer {i}")),
                3 => Message::AssistantToolUse(ToolCall {
                    id: format!("t{i}"),
                    name: "shell".into(),
                    input: serde_json::json!({ "command": i }),
                }),
                _ => Message::ToolResult(ToolResultMsg {
                    tool_use_id: format!("t{i}"),
                    content: format!("output {i}"),
                    is_error: false,
                }),
            })
            .collect()
    })
}

/// `Message` has no equality; its debug text shows every field.
fn texts<'a>(messages: impl IntoIterator<Item = &'a Message>) -> Vec<String> {
    messages.into_iter().map(|m| format!("{m:?}")).collect()
}

fn is_talk(m: &&Message) -> bool {
    !matches!(m, Message::AssistantToolUse(_) | Message::ToolResult(_))
}

proptest! {
    #[test]
    fn falsify_al_010_compaction_keeps_talk_and_the_last_ten(before in history()) {
        let mut once = before.clone();
        compact_history(&mut once);
        prop_assert_eq!(texts(once.iter().filter(is_talk)), texts(before.iter().filter(is_talk)));

        let old = before.len().saturating_sub(10);
        let expected: Vec<_> =
            before[..old].iter().filter(is_talk).chain(&before[old..]).cloned().collect();
        prop_assert_eq!(texts(&once), texts(&expected));

        let mut twice = once.clone();
        compact_history(&mut twice);
        prop_assert_eq!(texts(&twice), texts(&once));
    }
}
