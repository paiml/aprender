//! Anthropic Messages API streaming events, as pure functions.
//!
//! No I/O and no handler dependency: [`message_events`] returns the ordered
//! event list for one assistant turn, and [`StreamEvent::to_sse`] renders each
//! event as a server-sent-events frame.

use serde_json::{json, Value};

/// One Anthropic streaming event: the SSE `event:` name and its JSON `data:` payload.
#[derive(Debug, Clone, PartialEq)]
pub struct StreamEvent {
    /// SSE event name, e.g. `message_start`.
    pub name: &'static str,
    /// JSON payload written after `data: `.
    pub data: Value,
}

impl StreamEvent {
    /// Render as one SSE frame: `event: <name>\ndata: <json>\n\n`.
    #[must_use]
    pub fn to_sse(&self) -> String {
        format!("event: {}\ndata: {}\n\n", self.name, self.data)
    }
}

/// Build the ordered events for one text message.
///
/// Order: `message_start`, `content_block_start` (index 0, text), one
/// `content_block_delta` (`text_delta`) per delta, `content_block_stop`,
/// `message_delta` (stop reason and output token count), `message_stop`.
#[must_use]
pub fn message_events(
    id: &str,
    model: &str,
    input_tokens: u64,
    deltas: &[&str],
    stop_reason: &'static str,
    output_tokens: u64,
) -> Vec<StreamEvent> {
    let mut events = Vec::with_capacity(deltas.len().saturating_add(5));
    events.push(StreamEvent {
        name: "message_start",
        data: json!({
            "type": "message_start",
            "message": {
                "id": id,
                "type": "message",
                "role": "assistant",
                "model": model,
                "content": [],
                "stop_reason": null,
                "stop_sequence": null,
                "usage": {"input_tokens": input_tokens, "output_tokens": 0}
            }
        }),
    });
    events.push(StreamEvent {
        name: "content_block_start",
        data: json!({
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "text", "text": ""}
        }),
    });
    for text in deltas {
        events.push(StreamEvent {
            name: "content_block_delta",
            data: json!({
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": text}
            }),
        });
    }
    events.push(StreamEvent {
        name: "content_block_stop",
        data: json!({"type": "content_block_stop", "index": 0}),
    });
    events.push(StreamEvent {
        name: "message_delta",
        data: json!({
            "type": "message_delta",
            "delta": {"stop_reason": stop_reason, "stop_sequence": null},
            "usage": {"output_tokens": output_tokens}
        }),
    });
    events.push(StreamEvent {
        name: "message_stop",
        data: json!({"type": "message_stop"}),
    });
    events
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(events: &[StreamEvent]) -> Vec<&'static str> {
        events.iter().map(|e| e.name).collect()
    }

    #[test]
    fn first_is_message_start_and_last_is_message_stop() {
        let events = message_events("msg_1", "m", 3, &["a", "b"], "end_turn", 2);
        assert_eq!(events.first().expect("first").name, "message_start");
        assert_eq!(events.last().expect("last").name, "message_stop");
    }

    #[test]
    fn middle_order_is_fixed_for_0_1_and_3_deltas() {
        let cases: [(&[&str], usize); 3] = [(&[], 0), (&["x"], 1), (&["a", "b", "c"], 3)];
        for (deltas, n) in cases {
            let events = message_events("id", "m", 1, deltas, "end_turn", 1);
            let mut expected = vec!["message_start", "content_block_start"];
            expected.extend(std::iter::repeat_n("content_block_delta", n));
            expected.extend(["content_block_stop", "message_delta", "message_stop"]);
            assert_eq!(names(&events), expected, "deltas={n}");
        }
    }

    #[test]
    fn sse_frame_matches_known_event_byte_for_byte() {
        let event = StreamEvent {
            name: "content_block_stop",
            data: json!({"type": "content_block_stop", "index": 0}),
        };
        // Compare against the serializer's own output so the test does not
        // depend on serde_json's map key order (sorted or insertion, per feature
        // unification in the workspace graph).
        assert_eq!(
            event.to_sse(),
            format!(
                "event: content_block_stop\ndata: {}\n\n",
                serde_json::to_string(&event.data).expect("serialize")
            )
        );
    }

    #[test]
    fn message_start_and_delta_payloads_carry_their_fields() {
        let events = message_events("msg_9", "claude-x", 7, &["a"], "max_tokens", 4);
        let start = &events[0].data["message"];
        assert_eq!(start["id"], "msg_9");
        assert_eq!(start["model"], "claude-x");
        assert_eq!(start["usage"]["input_tokens"], 7);
        assert_eq!(start["usage"]["output_tokens"], 0);
        assert_eq!(start["content"], json!([]));
        assert!(start["stop_reason"].is_null());

        let delta = &events[events.len() - 2];
        assert_eq!(delta.name, "message_delta");
        assert_eq!(delta.data["delta"]["stop_reason"], "max_tokens");
        assert_eq!(delta.data["usage"]["output_tokens"], 4);
    }

    #[test]
    fn delta_text_is_json_escaped() {
        let events = message_events("id", "m", 1, &["say \"hi\"\n\\"], "end_turn", 1);
        let sse = events[2].to_sse();
        assert!(sse.starts_with("event: content_block_delta\ndata: "));
        assert!(sse.contains(r#""text":"say \"hi\"\n\\""#), "got {sse}");
        let data = sse
            .lines()
            .find_map(|l| l.strip_prefix("data: "))
            .expect("data line");
        let parsed: Value = serde_json::from_str(data).expect("valid JSON");
        assert_eq!(parsed["delta"]["text"], "say \"hi\"\n\\");
    }
}
