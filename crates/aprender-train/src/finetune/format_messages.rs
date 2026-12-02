//! OpenAI `messages` row converter for instruction fine-tuning (FT-11a, data.format).
//!
//! Pure converter: one JSONL line `{"messages":[...]}` becomes one `InstructSample`.
//! No loader is wired here.
//!
//! Accepted shape, exactly: an optional leading `system` turn, then one `user`
//! turn, then one `assistant` turn. Anything else is an error.

use crate::finetune::instruct_corpus::InstructSample;
use serde::Deserialize;

#[derive(Deserialize)]
struct MessagesRow {
    messages: Vec<Message>,
}

#[derive(Deserialize)]
struct Message {
    role: String,
    content: String,
}

/// Convert one OpenAI `messages` JSONL line into an `InstructSample`.
///
/// # Errors
///
/// Returns `Err` for invalid JSON, a turn order other than
/// `[system?] user assistant`, or any empty content.
pub fn sample_from_messages(line: &str) -> Result<InstructSample, String> {
    let row: MessagesRow =
        serde_json::from_str(line).map_err(|e| format!("not an OpenAI messages row: {e}"))?;
    let (system, turns) = match row.messages.as_slice() {
        [first, rest @ ..] if first.role == "system" => (Some(first), rest),
        all => (None, all),
    };
    let (user, assistant) = match turns {
        [user, assistant] if user.role == "user" && assistant.role == "assistant" => {
            (user, assistant)
        }
        _ => return Err("expected [system?] user assistant".to_string()),
    };
    let system = match system {
        Some(s) if s.content.is_empty() => return Err("empty system content".to_string()),
        Some(s) => Some(s.content.clone()),
        None => None,
    };
    if user.content.is_empty() || assistant.content.is_empty() {
        return Err("empty user or assistant content".to_string());
    }
    Ok(InstructSample {
        instruction: user.content.clone(),
        response: assistant.content.clone(),
        system,
        metadata: None,
    })
}

#[cfg(test)]
mod tests {
    use super::sample_from_messages;

    #[test]
    fn openai_messages_row_maps_to_sample() {
        let line = r#"{"messages":[{"role":"system","content":"S"},{"role":"user","content":"Q"},{"role":"assistant","content":"A"}]}"#;
        let s = sample_from_messages(line).expect("valid row");
        assert_eq!(s.system.as_deref(), Some("S"));
        assert_eq!(s.instruction, "Q");
        assert_eq!(s.response, "A");
        assert!(s.metadata.is_none());
    }

    #[test]
    fn openai_messages_row_without_system_has_no_system() {
        let line =
            r#"{"messages":[{"role":"user","content":"Q"},{"role":"assistant","content":"A"}]}"#;
        let s = sample_from_messages(line).expect("valid row");
        assert_eq!(s.system, None);
        assert_eq!(s.instruction, "Q");
        assert_eq!(s.response, "A");
    }

    #[test]
    fn openai_messages_row_user_then_user_is_refused() {
        let line = r#"{"messages":[{"role":"user","content":"Q"},{"role":"user","content":"Q2"}]}"#;
        assert!(sample_from_messages(line).is_err());
    }

    #[test]
    fn openai_messages_row_more_turns_is_refused() {
        let line = r#"{"messages":[{"role":"user","content":"Q"},{"role":"assistant","content":"A"},{"role":"user","content":"Q2"},{"role":"assistant","content":"A2"}]}"#;
        assert!(sample_from_messages(line).is_err());
    }

    #[test]
    fn openai_messages_row_empty_content_is_refused() {
        let line =
            r#"{"messages":[{"role":"user","content":""},{"role":"assistant","content":"A"}]}"#;
        assert!(sample_from_messages(line).is_err());
    }

    #[test]
    fn openai_messages_row_missing_assistant_is_refused() {
        let line = r#"{"messages":[{"role":"user","content":"Q"}]}"#;
        assert!(sample_from_messages(line).is_err());
    }

    #[test]
    fn openai_messages_row_not_json_is_refused() {
        assert!(sample_from_messages("not json").is_err());
    }
}
