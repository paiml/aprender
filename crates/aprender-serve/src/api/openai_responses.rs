//! `POST /v1/responses`: request parsing and response body, text only.
//!
//! Pure functions. No handler, no route, no SSE, no function-call items.

use serde_json::{json, Value};

/// One turn of a Responses request, text only.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResponsesMessage {
    /// Role as sent; defaults to `user` when the item omits it.
    pub role: String,
    /// Text content. `input_text` parts are concatenated in order.
    pub text: String,
}

/// A parsed `/v1/responses` request.
#[derive(Debug, Clone, PartialEq)]
pub struct ResponsesRequest {
    /// Model id as sent, if any.
    pub model: Option<String>,
    /// System-level `instructions`, if any.
    pub instructions: Option<String>,
    /// Turns in order; a string `input` becomes one `user` turn.
    pub messages: Vec<ResponsesMessage>,
    /// Requested output cap, if any.
    pub max_output_tokens: Option<u32>,
    /// Optional sampling temperature (non-negative finite).
    pub temperature: Option<f32>,
    /// Optional random seed for deterministic sampling.
    pub seed: Option<u64>,
}

/// Why a Responses request was refused.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ResponsesError {
    /// The body is not a JSON object.
    #[error("request body must be a JSON object")]
    NotAnObject,
    /// Neither `input` nor `messages` is present.
    #[error("request body has neither `input` nor `messages`")]
    MissingInput,
    /// A content part has a type other than `input_text`.
    #[error("unsupported content part type `{0}` (only `input_text` is accepted)")]
    UnknownPart(String),
    /// A field has the wrong shape or value.
    #[error("malformed request: {0}")]
    Malformed(&'static str),
}

/// Parse a `/v1/responses` body. `input` may be a string or an array of
/// `{role, content}` items; `messages` is accepted as an alias for the array form.
pub fn parse_responses_request(body: &Value) -> Result<ResponsesRequest, ResponsesError> {
    let obj = body.as_object().ok_or(ResponsesError::NotAnObject)?;
    // A JSON `null` counts as absent, matching `instructions` and `max_output_tokens`.
    let present = |key: &str| obj.get(key).filter(|v| !v.is_null());
    let source = present("input")
        .or_else(|| present("messages"))
        .ok_or(ResponsesError::MissingInput)?;
    let messages = match source {
        Value::String(s) => vec![ResponsesMessage {
            role: "user".to_owned(),
            text: s.clone(),
        }],
        Value::Array(items) => items
            .iter()
            .map(parse_item)
            .collect::<Result<Vec<_>, _>>()?,
        _ => {
            return Err(ResponsesError::Malformed(
                "input must be a string or an array",
            ))
        },
    };
    let max_output_tokens = match obj.get("max_output_tokens") {
        None | Some(Value::Null) => None,
        Some(v) => Some(v.as_u64().and_then(|n| u32::try_from(n).ok()).ok_or(
            ResponsesError::Malformed("max_output_tokens must be a non-negative integer"),
        )?),
    };
    let temperature = match obj.get("temperature") {
        None | Some(Value::Null) => None,
        Some(v) => {
            let t = v.as_f64().filter(|t| t.is_finite() && *t >= 0.0).ok_or(
                ResponsesError::Malformed("temperature must be a non-negative finite number"),
            )?;
            Some(t as f32)
        },
    };
    let seed = match obj.get("seed") {
        None | Some(Value::Null) => None,
        Some(v) => Some(v.as_u64().ok_or(ResponsesError::Malformed(
            "seed must be a non-negative integer",
        ))?),
    };
    Ok(ResponsesRequest {
        model: optional_string(obj.get("model"), "model must be a string")?,
        instructions: optional_string(obj.get("instructions"), "instructions must be a string")?,
        messages,
        max_output_tokens,
        temperature,
        seed,
    })
}

fn optional_string(
    value: Option<&Value>,
    reason: &'static str,
) -> Result<Option<String>, ResponsesError> {
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(s.clone())),
        Some(_) => Err(ResponsesError::Malformed(reason)),
    }
}

fn parse_item(item: &Value) -> Result<ResponsesMessage, ResponsesError> {
    let map = item
        .as_object()
        .ok_or(ResponsesError::Malformed("input items must be objects"))?;
    let role = optional_string(map.get("role"), "role must be a string")?
        .unwrap_or_else(|| "user".to_owned());
    let text = content_text(map.get("content"))?;
    Ok(ResponsesMessage { role, text })
}

fn content_text(content: Option<&Value>) -> Result<String, ResponsesError> {
    match content {
        Some(Value::String(s)) => Ok(s.clone()),
        Some(Value::Array(parts)) => {
            let mut text = String::new();
            for part in parts {
                let p = part
                    .as_object()
                    .ok_or(ResponsesError::Malformed("content parts must be objects"))?;
                match p.get("type").and_then(Value::as_str) {
                    Some("input_text") => {
                        let t = p.get("text").and_then(Value::as_str).ok_or(
                            ResponsesError::Malformed("input_text part needs a string `text`"),
                        )?;
                        text.push_str(t);
                    },
                    Some(other) => return Err(ResponsesError::UnknownPart(other.to_owned())),
                    None => return Err(ResponsesError::Malformed("content part has no `type`")),
                }
            }
            Ok(text)
        },
        _ => Err(ResponsesError::Malformed(
            "content must be a string or an array of parts",
        )),
    }
}

/// Build the completed, text-only `response` object.
pub fn build_response_body(
    id: &str,
    model: &str,
    text: &str,
    input_tokens: u64,
    output_tokens: u64,
) -> Value {
    json!({
        "id": id,
        "object": "response",
        "status": "completed",
        "model": model,
        "output": [{
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": text, "annotations": []}],
        }],
        "usage": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens.saturating_add(output_tokens),
        },
    })
}

/// One Responses streaming event: its `type` name and its JSON payload.
#[derive(Debug, Clone, PartialEq)]
pub struct ResponseStreamEvent {
    /// Event `type`, e.g. `response.created`.
    pub name: &'static str,
    /// JSON payload written after `data: `.
    pub data: Value,
}

/// Build the ordered streaming events for one text reply.
///
/// Order: `response.created`, `response.in_progress`, `response.output_item.added`,
/// `response.content_part.added`, one `response.output_text.delta` per delta,
/// `response.output_text.done`, `response.content_part.done`,
/// `response.output_item.done`, `response.completed`. The order follows the
/// streamed text example in the OpenAI OpenAPI spec. Each payload carries a
/// `sequence_number` counting from 0.
pub fn response_stream_events(
    id: &str,
    model: &str,
    deltas: &[&str],
    input_tokens: u64,
    output_tokens: u64,
) -> Vec<ResponseStreamEvent> {
    let full: String = deltas.concat();
    let in_progress = json!({
        "id": id, "object": "response", "status": "in_progress", "model": model, "output": [],
    });
    let mut seq = 0u64;
    let mut ev = |name: &'static str, mut data: Value| {
        data["type"] = json!(name);
        data["sequence_number"] = json!(seq);
        seq += 1;
        ResponseStreamEvent { name, data }
    };
    let mut events = vec![
        ev("response.created", json!({"response": in_progress.clone()})),
        ev("response.in_progress", json!({"response": in_progress})),
        ev(
            "response.output_item.added",
            json!({"item": {"type": "message", "role": "assistant", "status": "in_progress", "content": []}}),
        ),
        ev(
            "response.content_part.added",
            json!({"part": {"type": "output_text", "text": "", "annotations": []}}),
        ),
    ];
    for d in deltas {
        events.push(ev("response.output_text.delta", json!({"delta": d})));
    }
    events.push(ev("response.output_text.done", json!({"text": full})));
    events.push(ev(
        "response.content_part.done",
        json!({"part": {"type": "output_text", "text": full, "annotations": []}}),
    ));
    events.push(ev(
        "response.output_item.done",
        json!({"item": {
            "type": "message", "role": "assistant", "status": "completed",
            "content": [{"type": "output_text", "text": full, "annotations": []}],
        }}),
    ));
    let done = build_response_body(id, model, &full, input_tokens, output_tokens);
    events.push(ev("response.completed", json!({"response": done})));
    events
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    /// The builder, fed two deltas, emits the vendored order with the delta run collapsed.
    #[test]
    fn stream_events_follow_vendored_fixture_order() {
        let Some(raw) = crate::lean_cases::workspace_file_or_skip(
            "stream_events_follow_vendored_fixture_order",
            "tests/fixtures/schemas/responses-stream-events.json",
        ) else {
            return;
        };
        let fixture: Value = serde_json::from_str(&raw).expect("fixture json");
        let documented: Vec<&str> = fixture["event_names_documented"]
            .as_array()
            .expect("array")
            .iter()
            .filter_map(Value::as_str)
            .collect();
        let events = response_stream_events("resp_1", "m", &["Hel", "lo"], 3, 2);
        let mut got: Vec<&str> = Vec::new();
        for e in &events {
            assert!(documented.contains(&e.name), "undocumented {}", e.name);
            if !(e.name == "response.output_text.delta" && got.last() == Some(&e.name)) {
                got.push(e.name);
            }
        }
        let want: Vec<&str> = fixture["event_names_emitted_for_text_reply"]
            .as_array()
            .expect("array")
            .iter()
            .filter_map(Value::as_str)
            .collect();
        assert_eq!(got, want);
        let seqs: Vec<u64> = events
            .iter()
            .map(|e| e.data["sequence_number"].as_u64().expect("seq"))
            .collect();
        assert_eq!(seqs, (0..events.len() as u64).collect::<Vec<_>>());
        assert_eq!(events[6].name, "response.output_text.done");
        assert_eq!(events[6].data["text"], "Hello");
    }

    #[test]
    fn string_input_parses() {
        let body = json!({"model": "m", "input": "What is 2+2?"});
        let req = parse_responses_request(&body).expect("string input parses");
        assert_eq!(req.model.as_deref(), Some("m"));
        assert_eq!(req.messages.len(), 1);
        assert_eq!(req.messages[0].role, "user");
        assert_eq!(req.messages[0].text, "What is 2+2?");
        assert_eq!(req.instructions, None);
        assert_eq!(req.max_output_tokens, None);
    }

    #[test]
    fn array_input_with_parts_and_options_parses() {
        let body = json!({
            "input": [
                {"role": "system", "content": "be brief"},
                {"role": "user", "content": [
                    {"type": "input_text", "text": "hi "},
                    {"type": "input_text", "text": "there"}
                ]}
            ],
            "instructions": "answer in English",
            "max_output_tokens": 16
        });
        let req = parse_responses_request(&body).expect("array input parses");
        assert_eq!(req.messages.len(), 2);
        assert_eq!(req.messages[0].role, "system");
        assert_eq!(req.messages[1].text, "hi there");
        assert_eq!(req.instructions.as_deref(), Some("answer in English"));
        assert_eq!(req.max_output_tokens, Some(16));
    }

    #[test]
    fn messages_alias_is_accepted() {
        let body = json!({"messages": [{"role": "user", "content": "ping"}]});
        let req = parse_responses_request(&body).expect("messages alias parses");
        assert_eq!(req.messages[0].text, "ping");
    }

    #[test]
    fn response_body_key_set_is_exact() {
        let body = build_response_body("resp_1", "m", "4", 3, 1);
        let keys: BTreeSet<&str> = body
            .as_object()
            .expect("object")
            .keys()
            .map(String::as_str)
            .collect();
        assert_eq!(
            keys,
            BTreeSet::from(["id", "model", "object", "output", "status", "usage"])
        );
        assert_eq!(body["object"], "response");
        assert_eq!(body["status"], "completed");
        assert_eq!(body["output"][0]["content"][0]["type"], "output_text");
        assert_eq!(body["output"][0]["content"][0]["annotations"], json!([]));
        assert_eq!(body["usage"]["total_tokens"], 4);
    }

    #[test]
    fn refuses_non_object_body() {
        let err = parse_responses_request(&json!("hello")).expect_err("non-object refused");
        assert_eq!(err, ResponsesError::NotAnObject);
    }

    #[test]
    fn refuses_body_without_input_or_messages() {
        let err = parse_responses_request(&json!({"model": "m"})).expect_err("no input refused");
        assert_eq!(err, ResponsesError::MissingInput);
    }

    #[test]
    fn refuses_unknown_part_type_by_name() {
        let body = json!({"input": [{"role": "user", "content": [
            {"type": "input_image", "image_url": "x"}
        ]}]});
        let err = parse_responses_request(&body).expect_err("unknown part refused");
        assert_eq!(err, ResponsesError::UnknownPart("input_image".to_owned()));
    }

    #[test]
    fn refuses_malformed_item() {
        let err = parse_responses_request(&json!({"input": [42]})).expect_err("bad item refused");
        assert_eq!(
            err,
            ResponsesError::Malformed("input items must be objects")
        );
    }

    #[test]
    fn null_input_falls_through_to_messages() {
        let body = json!({"input": null, "messages": [{"role": "user", "content": "ping"}]});
        let req = parse_responses_request(&body).expect("null input is absent");
        assert_eq!(req.messages[0].text, "ping");
    }

    #[test]
    fn refuses_input_that_is_neither_string_nor_array() {
        let err = parse_responses_request(&json!({"input": 5})).expect_err("number input refused");
        assert_eq!(
            err,
            ResponsesError::Malformed("input must be a string or an array")
        );
    }

    #[test]
    fn refuses_non_string_model() {
        let err = parse_responses_request(&json!({"model": 1, "input": "x"}))
            .expect_err("non-string model refused");
        assert_eq!(err, ResponsesError::Malformed("model must be a string"));
    }

    #[test]
    fn refuses_non_string_instructions() {
        let err = parse_responses_request(&json!({"instructions": [], "input": "x"}))
            .expect_err("non-string instructions refused");
        assert_eq!(
            err,
            ResponsesError::Malformed("instructions must be a string")
        );
    }

    #[test]
    fn refuses_non_string_role() {
        let body = json!({"input": [{"role": 3, "content": "x"}]});
        let err = parse_responses_request(&body).expect_err("non-string role refused");
        assert_eq!(err, ResponsesError::Malformed("role must be a string"));
    }

    #[test]
    fn refuses_bad_content_shape() {
        let body = json!({"input": [{"role": "user", "content": 7}]});
        let err = parse_responses_request(&body).expect_err("bad content refused");
        assert_eq!(
            err,
            ResponsesError::Malformed("content must be a string or an array of parts")
        );
    }

    #[test]
    fn refuses_non_object_content_part() {
        let body = json!({"input": [{"role": "user", "content": [42]}]});
        let err = parse_responses_request(&body).expect_err("non-object part refused");
        assert_eq!(
            err,
            ResponsesError::Malformed("content parts must be objects")
        );
    }

    #[test]
    fn refuses_input_text_without_string_text() {
        let body = json!({"input": [{"role": "user", "content": [
            {"type": "input_text", "text": 5}
        ]}]});
        let err = parse_responses_request(&body).expect_err("text-less part refused");
        assert_eq!(
            err,
            ResponsesError::Malformed("input_text part needs a string `text`")
        );
    }

    #[test]
    fn refuses_content_part_without_type() {
        let body = json!({"input": [{"role": "user", "content": [{"text": "x"}]}]});
        let err = parse_responses_request(&body).expect_err("typeless part refused");
        assert_eq!(err, ResponsesError::Malformed("content part has no `type`"));
    }

    #[test]
    fn refuses_negative_max_output_tokens() {
        let body = json!({"input": "x", "max_output_tokens": -1});
        let err = parse_responses_request(&body).expect_err("negative max refused");
        assert_eq!(
            err,
            ResponsesError::Malformed("max_output_tokens must be a non-negative integer")
        );
    }
}
