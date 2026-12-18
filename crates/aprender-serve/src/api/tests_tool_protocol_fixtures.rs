//! AG-01 (#8991): Strict typed schema parsing for all 4 tool-call protocol fixtures
//! (`/v1/chat/completions`, `/v1/responses`, `/v1/messages`, `/api/chat`).

use super::{
    anthropic_request::parse_messages_request, ollama_handlers::OllamaChatRequest,
    openai_responses::parse_responses_request, ChatCompletionRequest, ChatCompletionResponse,
};
use serde::Deserialize;
use serde_json::Value;
use std::path::PathBuf;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FixtureRoot {
    schema_version: String,
    endpoints: FixtureEndpoints,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FixtureEndpoints {
    openai_chat: EndpointFixture<StrictChatReq, StrictChatResp>,
    openai_responses: EndpointFixture<StrictResponsesReq, StrictResponsesResp>,
    anthropic_messages: EndpointFixture<StrictAnthropicReq, StrictAnthropicResp>,
    ollama_chat: EndpointFixture<StrictOllamaReq, StrictOllamaResp>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct EndpointFixture<Req, Resp> {
    route: String,
    source_url: String,
    verified_date: String,
    request: Req,
    response: Resp,
    stream_events: Vec<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct StrictChatReq {
    model: String,
    messages: Vec<Value>,
    tools: Vec<Value>,
    tool_choice: Value,
    stream: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct StrictChatResp {
    id: String,
    object: String,
    created: i64,
    model: String,
    choices: Vec<Value>,
    usage: Value,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct StrictResponsesReq {
    model: String,
    input: Value,
    tools: Vec<Value>,
    tool_choice: Value,
    stream: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct StrictResponsesResp {
    id: String,
    status: String,
    output: Vec<Value>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct StrictAnthropicReq {
    model: String,
    max_tokens: u32,
    messages: Vec<Value>,
    tools: Vec<Value>,
    tool_choice: Value,
    stream: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct StrictAnthropicResp {
    id: String,
    stop_reason: String,
    content: Vec<Value>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct StrictOllamaReq {
    model: String,
    messages: Vec<Value>,
    tools: Vec<Value>,
    stream: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct StrictOllamaResp {
    model: String,
    done: bool,
    message: Value,
}

fn load_raw_fixture() -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/tools/protocol_roundtrip.json");
    std::fs::read_to_string(&path).expect("read protocol_roundtrip.json")
}

#[test]
fn ag01_all_four_tool_fixtures_parse_into_strict_and_real_crate_types() {
    let raw = load_raw_fixture();
    let typed: FixtureRoot = serde_json::from_str(&raw).expect("strict deny_unknown_fields parse");
    assert_eq!(typed.schema_version, "1");
    assert_eq!(typed.endpoints.openai_chat.route, "/v1/chat/completions");
    assert_eq!(typed.endpoints.openai_responses.route, "/v1/responses");
    assert_eq!(typed.endpoints.anthropic_messages.route, "/v1/messages");
    assert_eq!(typed.endpoints.ollama_chat.route, "/api/chat");
    for (url, date, evs) in [
        (
            &typed.endpoints.openai_chat.source_url,
            &typed.endpoints.openai_chat.verified_date,
            &typed.endpoints.openai_chat.stream_events,
        ),
        (
            &typed.endpoints.openai_responses.source_url,
            &typed.endpoints.openai_responses.verified_date,
            &typed.endpoints.openai_responses.stream_events,
        ),
        (
            &typed.endpoints.anthropic_messages.source_url,
            &typed.endpoints.anthropic_messages.verified_date,
            &typed.endpoints.anthropic_messages.stream_events,
        ),
        (
            &typed.endpoints.ollama_chat.source_url,
            &typed.endpoints.ollama_chat.verified_date,
            &typed.endpoints.ollama_chat.stream_events,
        ),
    ] {
        assert!(url.starts_with("https://") && date.len() == 10 && !evs.is_empty());
    }

    // Parse directly into the real crate request/response types and parsers
    let v: Value = serde_json::from_str(&raw).expect("valid json");
    let eps = &v["endpoints"];

    let chat_req: ChatCompletionRequest =
        serde_json::from_value(eps["openai_chat"]["request"].clone())
            .expect("ChatCompletionRequest");
    assert_eq!(chat_req.model, "qwen2.5-coder");
    assert_eq!(
        chat_req.tools.as_ref().unwrap()[0].function.name,
        "get_weather"
    );
    let chat_resp: ChatCompletionResponse =
        serde_json::from_value(eps["openai_chat"]["response"].clone())
            .expect("ChatCompletionResponse");
    assert_eq!(
        chat_resp.choices[0].message.tool_calls.as_ref().unwrap()[0]
            .function
            .name,
        "get_weather"
    );

    let resp_req =
        parse_responses_request(&eps["openai_responses"]["request"]).expect("ResponsesRequest");
    assert_eq!(resp_req.model.as_deref(), Some("qwen2.5-coder"));
    assert_eq!(resp_req.messages[0].text, "Weather in NYC?");

    let ollama_req: OllamaChatRequest =
        serde_json::from_value(eps["ollama_chat"]["request"].clone()).expect("OllamaChatRequest");
    assert_eq!(ollama_req.model.as_deref(), Some("qwen2.5-coder"));
    assert_eq!(ollama_req.messages.len(), 1);

    // Pre-AG-03: parse_messages_request refuses unhonoured `tools` by name, parses base fields cleanly
    let err = parse_messages_request(&eps["anthropic_messages"]["request"]).unwrap_err();
    assert!(
        err.message.contains("tool_choice") || err.message.contains("tools"),
        "expected tool_choice/tools refusal, got: {}",
        err.message
    );
    let mut base_anth = eps["anthropic_messages"]["request"].clone();
    base_anth.as_object_mut().unwrap().remove("tools");
    base_anth.as_object_mut().unwrap().remove("tool_choice");
    let anth_req = parse_messages_request(&base_anth).expect("MessagesRequest base");
    assert_eq!(anth_req.model, "qwen2.5-coder");
}

#[test]
fn ag01_rogue_fields_are_refused_by_strict_and_crate_parsers() {
    let mut v: Value = serde_json::from_str(&load_raw_fixture()).unwrap();
    v["endpoints"]["ollama_chat"]["request"]["rogue_field"] = Value::from(1);
    assert!(serde_json::from_value::<FixtureRoot>(v).is_err());

    let rogue_anth = serde_json::json!({
        "model": "qwen2.5-coder", "max_tokens": 16,
        "messages": [{"role": "user", "content": "hi"}], "rogue_field": 1
    });
    assert!(parse_messages_request(&rogue_anth).is_err());
}
