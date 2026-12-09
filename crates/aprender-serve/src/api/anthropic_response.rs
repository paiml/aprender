//! Anthropic Messages reply body, built from a chat reply.
//!
//! Pure mapping: no handler or route calls this yet. It turns the finish reason
//! of a chat completion into the Anthropic `stop_reason` wire value and lays out
//! the `message` object with its fixed key set.

use serde_json::{json, Value};

/// The Anthropic `stop_reason` of a finished message.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    /// The model finished its turn (`"stop"`).
    EndTurn,
    /// The token budget ran out (`"length"`).
    MaxTokens,
    /// A caller-supplied stop sequence matched.
    StopSequence,
}

impl StopReason {
    /// Maps a chat finish reason to its Anthropic stop reason.
    ///
    /// `"length"` becomes [`StopReason::MaxTokens`]; every other value, including
    /// `"stop"`, becomes [`StopReason::EndTurn`].
    #[must_use]
    pub fn from_finish_reason(reason: &str) -> Self {
        match reason {
            "length" => Self::MaxTokens,
            _ => Self::EndTurn,
        }
    }

    /// The wire string Anthropic clients expect.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::EndTurn => "end_turn",
            Self::MaxTokens => "max_tokens",
            Self::StopSequence => "stop_sequence",
        }
    }
}

/// Builds the Anthropic `message` body for one assistant text reply.
///
/// The object has exactly the keys `id`, `type`, `role`, `model`, `content`,
/// `stop_reason`, `stop_sequence` and `usage`. `stop_sequence` is always `null`
/// and `usage` holds integer token counts.
#[must_use]
pub fn build_message_body(
    id: &str,
    model: &str,
    text: &str,
    stop: StopReason,
    input_tokens: u64,
    output_tokens: u64,
) -> Value {
    json!({
        "id": id,
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": [{"type": "text", "text": text}],
        "stop_reason": stop.as_str(),
        "stop_sequence": Value::Null,
        "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens},
    })
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;

    #[test]
    fn body_has_exact_key_set() {
        let body = build_message_body("msg_1", "m", "hi", StopReason::EndTurn, 3, 4);
        let keys: BTreeSet<&str> = body
            .as_object()
            .expect("body is an object")
            .keys()
            .map(String::as_str)
            .collect();
        let expected: BTreeSet<&str> = [
            "id",
            "type",
            "role",
            "model",
            "content",
            "stop_reason",
            "stop_sequence",
            "usage",
        ]
        .into_iter()
        .collect();
        assert_eq!(keys, expected);
        assert_eq!(body["type"], "message");
        assert_eq!(body["role"], "assistant");
        assert!(body["stop_sequence"].is_null());
    }

    #[test]
    fn usage_values_are_integers() {
        let body = build_message_body("id", "m", "x", StopReason::MaxTokens, 17, 42);
        assert!(body["usage"]["input_tokens"].is_u64());
        assert!(body["usage"]["output_tokens"].is_u64());
        assert_eq!(body["usage"]["input_tokens"].as_u64(), Some(17));
        assert_eq!(body["usage"]["output_tokens"].as_u64(), Some(42));
    }

    #[test]
    fn each_stop_reason_maps_to_its_wire_string() {
        assert_eq!(StopReason::from_finish_reason("stop"), StopReason::EndTurn);
        assert_eq!(
            StopReason::from_finish_reason("length"),
            StopReason::MaxTokens
        );
        assert_eq!(StopReason::EndTurn.as_str(), "end_turn");
        assert_eq!(StopReason::MaxTokens.as_str(), "max_tokens");
        assert_eq!(StopReason::StopSequence.as_str(), "stop_sequence");
        let body = build_message_body("id", "m", "x", StopReason::MaxTokens, 1, 1);
        assert_eq!(body["stop_reason"], "max_tokens");
    }

    #[test]
    fn text_with_quotes_and_unicode_survives() {
        let text = "say \"hi\" — café 日本語 \\ done";
        let body = build_message_body("id", "m", text, StopReason::EndTurn, 0, 0);
        assert_eq!(body["content"][0]["type"], "text");
        assert_eq!(body["content"][0]["text"].as_str(), Some(text));
        let round: Value = serde_json::from_str(&body.to_string()).expect("body re-parses as JSON");
        assert_eq!(round["content"][0]["text"].as_str(), Some(text));
    }
}
