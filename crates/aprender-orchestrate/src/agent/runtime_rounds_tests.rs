//! What `ProvableContracts.Claims.loop_guard_allows_max_rounds` and `window_keeps_newest` prove of
//! the formulas, checked on the agent loop: how often the model is asked, and what it is sent.

use super::*;
use crate::agent::memory::InMemorySubstrate;
use crate::agent::result::TokenUsage;
use async_trait::async_trait;
use proptest::prelude::*;
use std::sync::atomic::{AtomicU32, Ordering};

/// A model that never comes to an end: another tool call in every round.
#[derive(Default)]
struct EndlessDriver {
    asked: AtomicU32,
}

#[async_trait]
impl LlmDriver for EndlessDriver {
    async fn complete(&self, _: CompletionRequest) -> Result<CompletionResponse, AgentError> {
        let n = self.asked.fetch_add(1, Ordering::SeqCst);
        Ok(CompletionResponse {
            text: String::new(),
            stop_reason: StopReason::ToolUse,
            tool_calls: vec![ToolCall {
                id: format!("t{n}"),
                name: "none".into(),
                input: serde_json::json!({ "round": n }),
            }],
            usage: TokenUsage::default(),
        })
    }

    fn context_window(&self) -> usize {
        1_000_000
    }

    fn privacy_tier(&self) -> crate::serve::backends::PrivacyTier {
        crate::serve::backends::PrivacyTier::Sovereign
    }
}

#[tokio::test]
async fn falsify_al_001_exactly_max_iterations_rounds() {
    for max in [1, 2, 3, 20, 41] {
        let mut manifest = AgentManifest::default();
        manifest.resources.max_iterations = max;
        let driver = EndlessDriver::default();
        let (tools, memory) = (ToolRegistry::new(), InMemorySubstrate::new());
        let run = run_agent_loop(&manifest, "go", &driver, &tools, &memory, None).await;
        assert!(matches!(run, Err(AgentError::CircuitBreak(_))), "max {max}: the guard ends it");
        assert_eq!(driver.asked.load(Ordering::SeqCst), max, "rounds with max_iterations {max}");
    }
}

fn message(kind: u8, id: usize, bytes: usize) -> Message {
    let content = format!("{id}:{}", "x".repeat(bytes));
    match kind {
        0 => Message::User(content),
        1 => Message::Assistant(content),
        2 => Message::AssistantToolUse(ToolCall {
            id: format!("t{id}"),
            name: "file_write".into(),
            input: serde_json::json!({ "text": content }),
        }),
        _ => Message::ToolResult(ToolResultMsg {
            tool_use_id: format!("t{id}"),
            content,
            is_error: false,
        }),
    }
}

proptest! {
    #[test]
    fn falsify_al_011_what_is_sent_fits_and_ends_with_the_newest(
        shape in prop::collection::vec((0u8..4, 0usize..300), 1..12),
        room in 20usize..400,
    ) {
        let history: Vec<_> =
            shape.iter().enumerate().map(|(i, &(kind, bytes))| message(kind, i, bytes)).collect();
        let context = ContextManager::new(ContextConfig {
            window: ContextWindow::new(room, 0),
            strategy: TruncationStrategy::SlidingWindow,
            preserve_system: false,
            min_messages: 2,
        });
        let text = |m: &Message| format!("{m:?}");
        let question = history.iter().rfind(|m| matches!(m, Message::User(_)));
        if let Ok(sent) = truncate_messages(&history, &context) {
            let chat: Vec<_> = sent.iter().map(Message::to_chat_message).collect();
            prop_assert!(context.estimate_tokens(&chat) <= room, "more than the room");
            prop_assert_eq!(sent.last().map(text), history.last().map(text));
            let mut rest = history.iter();
            prop_assert!(sent.iter().all(|m| rest.any(|h| text(h) == text(m))), "order");
            if let Some(q) = question {
                prop_assert!(sent.iter().any(|m| text(m) == text(q)), "the question is gone");
            }
        }
    }
}
