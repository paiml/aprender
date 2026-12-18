//! AG-01 (#8991): Strict typed schema parsing for all 4 tool-call protocol fixtures
//! (`/v1/chat/completions`, `/v1/responses`, `/v1/messages`, `/api/chat`).

use super::{
    anthropic_request::parse_messages_request, ollama_handlers::OllamaChatRequest,
    openai_responses::parse_responses_request, ChatCompletionRequest, ChatCompletionResponse,
};
use serde::Deserialize;
use serde_json::Value;
use std::path::PathBuf;

macro_rules! strict {
    ($name:ident { $($f:ident : $t:ty),* $(,)? }) => {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        #[allow(dead_code)]
        struct $name { $($f: $t),* }
    };
}

strict!(FixtureRoot {
    schema_version: String,
    endpoints: FixtureEndpoints
});
strict!(FixtureEndpoints {
    openai_chat: Ep<ChatReq, ChatResp>,
    openai_responses: Ep<RespReq, RespResp>,
    anthropic_messages: Ep<AnthReq, AnthResp>,
    ollama_chat: Ep<OllamaReq, OllamaResp>,
});

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Ep<Req, Resp> {
    route: String,
    source_url: String,
    verified_date: String,
    #[allow(dead_code)]
    request: Req,
    #[allow(dead_code)]
    response: Resp,
    stream_events: Vec<String>,
}

strict!(ChatReq { model: String, messages: Vec<Value>, tools: Vec<Value>, tool_choice: Value, stream: bool });
strict!(ChatResp { id: String, object: String, created: i64, model: String, choices: Vec<Value>, usage: Value });
strict!(RespReq { model: String, input: Value, tools: Vec<Value>, tool_choice: Value, stream: bool });
strict!(RespResp { id: String, status: String, output: Vec<Value> });
strict!(AnthReq { model: String, max_tokens: u32, messages: Vec<Value>, tools: Vec<Value>, tool_choice: Value, stream: bool });
strict!(AnthResp { id: String, stop_reason: String, content: Vec<Value> });
strict!(OllamaReq { model: String, messages: Vec<Value>, tools: Vec<Value>, stream: bool });
strict!(OllamaResp {
    model: String,
    done: bool,
    message: Value
});

fn load_raw() -> String {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/tools/protocol_roundtrip.json");
    std::fs::read_to_string(&p).expect("read protocol_roundtrip.json")
}

fn check_stream_events(evs: &[String]) {
    assert!(!evs.is_empty());
    for ev in evs {
        if let Some(payload) = ev.strip_prefix("data: ") {
            assert!(payload == "[DONE]" || serde_json::from_str::<Value>(payload).is_ok());
        } else if ev.starts_with('{') {
            assert!(serde_json::from_str::<Value>(ev).is_ok());
        } else {
            assert!(ev.starts_with("event: "));
        }
    }
}

#[test]
fn ag01_all_four_tool_fixtures_parse_into_strict_and_real_crate_types() {
    let raw = load_raw();
    let typed: FixtureRoot = serde_json::from_str(&raw).expect("strict deny_unknown_fields parse");
    assert_eq!(typed.schema_version, "1");
    let e = &typed.endpoints;
    for (route, want, url, date, evs) in [
        (
            &e.openai_chat.route,
            "/v1/chat/completions",
            &e.openai_chat.source_url,
            &e.openai_chat.verified_date,
            &e.openai_chat.stream_events,
        ),
        (
            &e.openai_responses.route,
            "/v1/responses",
            &e.openai_responses.source_url,
            &e.openai_responses.verified_date,
            &e.openai_responses.stream_events,
        ),
        (
            &e.anthropic_messages.route,
            "/v1/messages",
            &e.anthropic_messages.source_url,
            &e.anthropic_messages.verified_date,
            &e.anthropic_messages.stream_events,
        ),
        (
            &e.ollama_chat.route,
            "/api/chat",
            &e.ollama_chat.source_url,
            &e.ollama_chat.verified_date,
            &e.ollama_chat.stream_events,
        ),
    ] {
        assert_eq!(route, want);
        assert!(url.starts_with("https://") && date.len() == 10);
        check_stream_events(evs);
    }

    let eps = &serde_json::from_str::<Value>(&raw).unwrap()["endpoints"];
    let chat_req: ChatCompletionRequest =
        serde_json::from_value(eps["openai_chat"]["request"].clone()).unwrap();
    assert_eq!(
        chat_req.tools.as_ref().unwrap()[0].function.name,
        "get_weather"
    );
    let chat_resp: ChatCompletionResponse =
        serde_json::from_value(eps["openai_chat"]["response"].clone()).unwrap();
    assert_eq!(
        chat_resp.choices[0].message.tool_calls.as_ref().unwrap()[0]
            .function
            .name,
        "get_weather"
    );

    let resp_req = parse_responses_request(&eps["openai_responses"]["request"]).unwrap();
    assert_eq!(resp_req.model.as_deref(), Some("qwen2.5-coder"));

    let ollama_req: OllamaChatRequest =
        serde_json::from_value(eps["ollama_chat"]["request"].clone()).unwrap();
    assert_eq!(ollama_req.model.as_deref(), Some("qwen2.5-coder"));

    // Pre-AG-03: parse_messages_request refuses unhonoured tool_choice/tools, parses base fields
    let err = parse_messages_request(&eps["anthropic_messages"]["request"]).unwrap_err();
    assert!(err.message.contains("tool_choice") || err.message.contains("tools"));
    let mut base = eps["anthropic_messages"]["request"].clone();
    base.as_object_mut().unwrap().remove("tools");
    base.as_object_mut().unwrap().remove("tool_choice");
    assert_eq!(
        parse_messages_request(&base).unwrap().model,
        "qwen2.5-coder"
    );
}

#[test]
fn ag01_rogue_fields_refused_by_strict_fixture_and_anthropic_parser() {
    let mut v: Value = serde_json::from_str(&load_raw()).unwrap();
    v["endpoints"]["ollama_chat"]["request"]["rogue_field"] = Value::from(1);
    assert!(serde_json::from_value::<FixtureRoot>(v).is_err());
    let rogue = serde_json::json!({
        "model": "qwen2.5-coder", "max_tokens": 16,
        "messages": [{"role": "user", "content": "hi"}], "rogue_field": 1
    });
    let err = parse_messages_request(&rogue).unwrap_err();
    assert!(err.message.contains("rogue_field"));
}
