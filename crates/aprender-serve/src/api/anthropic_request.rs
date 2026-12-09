//! Anthropic Messages request parser (pure function, not routed).
//!
//! Turns a `POST /v1/messages` JSON body into a [`MessagesRequest`] or a
//! [`MessagesError`] that [`error_body`] renders in Anthropic's error shape.
//! Handlers and routes are deliberately not touched here.

use serde_json::{json, Value};

/// A parsed Messages request: only the fields the text path needs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MessagesRequest {
    /// Model identifier as sent by the client.
    pub model: String,
    /// Optional system prompt, with text blocks joined in order.
    pub system: Option<String>,
    /// `(role, text)` pairs in request order; role is `user` or `assistant`.
    pub messages: Vec<(String, String)>,
    /// Maximum tokens to generate; always positive.
    pub max_tokens: u32,
    /// Whether the client asked for a streamed response (default `false`).
    pub stream: bool,
}

/// A refused request, carrying the message shown to the client.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MessagesError {
    /// Human-readable reason; names the offending field or block type.
    pub message: String,
}

fn refuse(message: impl Into<String>) -> MessagesError {
    MessagesError {
        message: message.into(),
    }
}

/// Parse a Messages request body, refusing anything outside the text path.
pub fn parse_messages_request(body: &Value) -> Result<MessagesRequest, MessagesError> {
    let model = body
        .get("model")
        .and_then(Value::as_str)
        .filter(|m| !m.is_empty())
        .ok_or_else(|| refuse("`model` is required"))?;

    let max_tokens = match body.get("max_tokens").and_then(Value::as_u64) {
        Some(n) if n > 0 => {
            u32::try_from(n).map_err(|_| refuse("`max_tokens` exceeds the u32 range"))?
        },
        _ => {
            return Err(refuse(
                "`max_tokens` is required and must be a positive integer",
            ))
        },
    };

    let raw = body
        .get("messages")
        .and_then(Value::as_array)
        .filter(|a| !a.is_empty())
        .ok_or_else(|| refuse("`messages` must be a non-empty array"))?;

    let mut messages = Vec::with_capacity(raw.len());
    for (i, message) in raw.iter().enumerate() {
        let role = message.get("role").and_then(Value::as_str).unwrap_or("");
        if role != "user" && role != "assistant" {
            return Err(refuse(format!(
                "`messages[{i}].role` must be `user` or `assistant`"
            )));
        }
        let content = message
            .get("content")
            .ok_or_else(|| refuse(format!("`messages[{i}].content` is required")))?;
        messages.push((
            role.to_string(),
            text_of(content, &format!("messages[{i}].content"))?,
        ));
    }

    let system = match body.get("system") {
        None | Some(Value::Null) => None,
        Some(value) => Some(text_of(value, "system")?),
    };
    let stream = match body.get("stream") {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(_) => return Err(refuse("`stream` must be a boolean when present")),
    };

    Ok(MessagesRequest {
        model: model.to_string(),
        system,
        messages,
        max_tokens,
        stream,
    })
}

/// Flatten a string or an array of `{type:"text"}` blocks into one string.
/// Any other block type is refused and named in the message.
fn text_of(value: &Value, field: &str) -> Result<String, MessagesError> {
    match value {
        Value::String(s) => Ok(s.clone()),
        Value::Array(blocks) => {
            let mut out = String::new();
            for block in blocks {
                let kind = block
                    .get("type")
                    .and_then(Value::as_str)
                    .unwrap_or("<none>");
                if kind != "text" {
                    return Err(refuse(format!(
                        "`{field}` has unsupported block type `{kind}`; only `text` is accepted"
                    )));
                }
                let text = block
                    .get("text")
                    .and_then(Value::as_str)
                    .ok_or_else(|| refuse(format!("`{field}` text block has no string `text`")))?;
                out.push_str(text);
            }
            Ok(out)
        },
        _ => Err(refuse(format!(
            "`{field}` must be a string or an array of text blocks"
        ))),
    }
}

/// Render a refusal in Anthropic's error envelope.
pub fn error_body(err: &MessagesError) -> Value {
    json!({
        "type": "error",
        "error": { "type": "invalid_request_error", "message": err.message }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base() -> Value {
        json!({
            "model": "claude-test",
            "max_tokens": 16,
            "messages": [{"role": "user", "content": "hi"}]
        })
    }

    fn refused(body: &Value) -> String {
        parse_messages_request(body)
            .expect_err("request should be refused")
            .message
    }

    #[test]
    fn normal_body_parses() {
        let req = parse_messages_request(&base()).expect("valid body");
        assert_eq!(req.model, "claude-test");
        assert_eq!(req.max_tokens, 16);
        assert!(!req.stream);
        assert_eq!(req.system, None);
        assert_eq!(req.messages, vec![("user".to_string(), "hi".to_string())]);
    }

    #[test]
    fn stream_and_system_string_are_read() {
        let mut body = base();
        body["stream"] = json!(true);
        body["system"] = json!("be brief");
        let req = parse_messages_request(&body).expect("valid body");
        assert!(req.stream);
        assert_eq!(req.system.as_deref(), Some("be brief"));
    }

    #[test]
    fn absent_or_null_stream_defaults_to_false() {
        let mut body = base();
        assert!(!parse_messages_request(&body).expect("valid body").stream);
        body["stream"] = Value::Null;
        assert!(!parse_messages_request(&body).expect("valid body").stream);
    }

    #[test]
    fn non_boolean_stream_is_refused_and_named() {
        let mut body = base();
        body["stream"] = json!("true");
        assert!(refused(&body).contains("`stream` must be a boolean"));
        body["stream"] = json!(1);
        assert!(refused(&body).contains("`stream` must be a boolean"));
    }

    #[test]
    fn missing_max_tokens_gives_error_envelope() {
        let mut body = base();
        body.as_object_mut().expect("object").remove("max_tokens");
        let err = parse_messages_request(&body).expect_err("refused");
        let envelope = error_body(&err);
        assert_eq!(envelope["type"], "error");
        assert_eq!(envelope["error"]["type"], "invalid_request_error");
        assert!(envelope["error"]["message"]
            .as_str()
            .expect("message")
            .contains("max_tokens"));
    }

    #[test]
    fn zero_max_tokens_is_refused() {
        let mut body = base();
        body["max_tokens"] = json!(0);
        assert!(refused(&body).contains("max_tokens"));
    }

    #[test]
    fn oversized_max_tokens_is_refused() {
        let mut body = base();
        body["max_tokens"] = json!(u64::from(u32::MAX) + 1);
        assert!(refused(&body).contains("u32"));
    }

    #[test]
    fn missing_model_is_refused() {
        let mut body = base();
        body.as_object_mut().expect("object").remove("model");
        assert!(refused(&body).contains("model"));
    }

    #[test]
    fn empty_model_is_refused() {
        let mut body = base();
        body["model"] = json!("");
        assert!(refused(&body).contains("model"));
    }

    #[test]
    fn empty_messages_is_refused() {
        let mut body = base();
        body["messages"] = json!([]);
        assert!(refused(&body).contains("messages"));
    }

    #[test]
    fn bad_role_is_refused() {
        let mut body = base();
        body["messages"] = json!([{"role": "system", "content": "x"}]);
        assert!(refused(&body).contains("role"));
    }

    #[test]
    fn non_text_block_is_refused_and_named() {
        let mut body = base();
        body["messages"] = json!([{"role": "user", "content": [
            {"type": "text", "text": "look"},
            {"type": "image", "source": {}}
        ]}]);
        assert!(refused(&body).contains("`image`"));
    }

    #[test]
    fn non_text_system_block_is_refused_and_named() {
        let mut body = base();
        body["system"] = json!([{"type": "tool_use", "id": "t1"}]);
        assert!(refused(&body).contains("`tool_use`"));
    }

    #[test]
    fn missing_message_content_is_refused_and_named() {
        let mut body = base();
        body["messages"] = json!([{"role": "user"}]);
        assert!(refused(&body).contains("`messages[0].content` is required"));
    }

    #[test]
    fn text_block_without_string_text_is_refused() {
        let mut body = base();
        body["system"] = json!([{"type": "text", "text": 5}]);
        assert!(refused(&body).contains("text block has no string `text`"));
    }

    #[test]
    fn non_string_non_array_system_is_refused() {
        let mut body = base();
        body["system"] = json!(42);
        assert!(refused(&body).contains("must be a string or an array of text blocks"));
    }

    #[test]
    fn block_array_content_is_joined_in_order() {
        let mut body = base();
        body["system"] = json!([{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]);
        body["messages"] = json!([{"role": "assistant", "content": [
            {"type": "text", "text": "one "},
            {"type": "text", "text": "two "},
            {"type": "text", "text": "three"}
        ]}]);
        let req = parse_messages_request(&body).expect("valid body");
        assert_eq!(req.system.as_deref(), Some("ab"));
        assert_eq!(
            req.messages,
            vec![("assistant".to_string(), "one two three".to_string())]
        );
    }
}
