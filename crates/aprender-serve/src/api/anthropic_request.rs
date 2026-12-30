//! Anthropic Messages request parser (pure function, not routed).
//!
//! Turns a `POST /v1/messages` JSON body into a [`MessagesRequest`] or a
//! [`MessagesError`] that [`error_body`] renders in Anthropic's error shape.
//! Handlers and routes are deliberately not touched here.
//!
//! Every top-level field is in one of three classes:
//! - read: `model`, `max_tokens`, `messages`, `system`, `stream`, `temperature`, `seed`;
//! - ignored, because it does not change the answer: `metadata`,
//!   `service_tier`, `cache_control`;
//! - refused by name: everything else. That covers capabilities (`tools`,
//!   `tool_choice`, `thinking`), other sampling and stopping controls
//!   (`top_p`, `top_k`, `stop_sequences`), which [`MessagesRequest`] has no
//!   field to carry, and unknown names.
//!
//! An ignored or refused field whose value is `null` counts as absent. These
//! classes cover top-level fields only: in a message only `role` and `content`
//! are read, in a text block only `type` and `text`, and other keys there, such
//! as `cache_control`, are ignored.

use serde_json::{json, Value};

/// A parsed Messages request: only the fields the text path needs.
#[derive(Debug, Clone, PartialEq)]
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
    /// Optional sampling temperature (non-negative finite).
    pub temperature: Option<f32>,
    /// Optional random seed for deterministic sampling.
    pub seed: Option<u64>,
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

/// Top-level fields the parser reads.
const READ_FIELDS: [&str; 7] = [
    "model",
    "max_tokens",
    "messages",
    "system",
    "stream",
    "temperature",
    "seed",
];

/// Top-level fields accepted and dropped: none of them changes the answer.
const IGNORED_FIELDS: [&str; 3] = ["metadata", "service_tier", "cache_control"];

/// Refuse, by name, the first non-null top-level field that is neither read
/// nor safe to ignore.
fn refuse_unhonoured_fields(body: &Value) -> Result<(), MessagesError> {
    let Some(fields) = body.as_object() else {
        return Ok(()); // the `model` check refuses a non-object body
    };
    for (name, value) in fields {
        let known = READ_FIELDS.contains(&name.as_str()) || IGNORED_FIELDS.contains(&name.as_str());
        if !known && !value.is_null() {
            return Err(refuse(format!("`{name}` is not supported")));
        }
    }
    Ok(())
}

/// Parse a Messages request body.
///
/// Refuses a malformed body, any non-text content block, and any top-level
/// field that would change the answer but cannot be honoured (see the module
/// doc for the list).
pub fn parse_messages_request(body: &Value) -> Result<MessagesRequest, MessagesError> {
    refuse_unhonoured_fields(body)?;

    let model = body
        .get("model")
        .and_then(Value::as_str)
        .map(str::trim)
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
    let temperature = match body.get("temperature") {
        None | Some(Value::Null) => None,
        Some(v) => {
            let t = v
                .as_f64()
                .filter(|t| t.is_finite() && *t >= 0.0)
                .ok_or_else(|| refuse("`temperature` must be a non-negative finite number"))?;
            Some(t as f32)
        },
    };
    let seed = match body.get("seed") {
        None | Some(Value::Null) => None,
        Some(v) => Some(
            v.as_u64()
                .ok_or_else(|| refuse("`seed` must be a non-negative integer"))?,
        ),
    };

    Ok(MessagesRequest {
        model: model.to_string(),
        system,
        messages,
        max_tokens,
        stream,
        temperature,
        seed,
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
    fn tools_is_refused_and_named() {
        let mut body = base();
        body["tools"] = json!([{"name": "get_weather", "input_schema": {"type": "object"}}]);
        assert_eq!(refused(&body), "`tools` is not supported");
    }

    #[test]
    fn tool_choice_is_refused_and_named() {
        let mut body = base();
        body["tool_choice"] = json!({"type": "any"});
        assert_eq!(refused(&body), "`tool_choice` is not supported");
    }

    #[test]
    fn thinking_is_refused_and_named() {
        let mut body = base();
        body["thinking"] = json!({"type": "enabled", "budget_tokens": 1024});
        assert_eq!(refused(&body), "`thinking` is not supported");
    }

    #[test]
    fn sampling_and_stop_fields_are_refused_and_named() {
        for (field, value) in [
            ("top_p", json!(0.9)),
            ("top_k", json!(40)),
            ("stop_sequences", json!(["END"])),
        ] {
            let mut body = base();
            body[field] = value;
            assert_eq!(refused(&body), format!("`{field}` is not supported"));
        }
    }

    #[test]
    fn temperature_and_seed_are_parsed_and_validated() {
        let mut body = base();
        body["temperature"] = json!(0.0);
        body["seed"] = json!(42);
        let req = parse_messages_request(&body).expect("valid body");
        assert_eq!(req.temperature, Some(0.0));
        assert_eq!(req.seed, Some(42));

        let mut bad_temp = base();
        bad_temp["temperature"] = json!(-0.5);
        assert!(refused(&bad_temp).contains("temperature"));

        let mut bad_seed = base();
        bad_seed["seed"] = json!(-1);
        assert!(refused(&bad_seed).contains("seed"));
    }

    #[test]
    fn unknown_field_is_refused_and_named() {
        let mut body = base();
        body["no_such_field"] = json!(1);
        assert_eq!(refused(&body), "`no_such_field` is not supported");
    }

    #[test]
    fn null_unsupported_field_counts_as_absent() {
        let mut body = base();
        body["tools"] = Value::Null;
        body["temperature"] = Value::Null;
        assert_eq!(
            parse_messages_request(&body),
            parse_messages_request(&base())
        );
        assert!(parse_messages_request(&body).is_ok());
    }

    #[test]
    fn ignored_fields_do_not_change_the_parse() {
        let plain = parse_messages_request(&base()).expect("valid body");
        let mut body = base();
        body["metadata"] = json!({"user_id": "u1"});
        body["service_tier"] = json!("auto");
        body["cache_control"] = json!({"type": "ephemeral"});
        assert_eq!(parse_messages_request(&body).expect("valid body"), plain);
    }

    #[test]
    fn non_object_body_is_refused() {
        for body in [json!([]), json!("hi"), Value::Null] {
            assert_eq!(refused(&body), "`model` is required");
        }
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
