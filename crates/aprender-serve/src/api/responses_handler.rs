//! `POST /v1/responses` handler (#7484 G-02, G-03).

use std::convert::Infallible;

use axum::{
    extract::State,
    http::{header::CONTENT_TYPE, HeaderMap, StatusCode},
    response::{sse::Event, IntoResponse, Response, Sse},
    Extension, Json,
};

use super::{
    ollama_handlers::content_fragments,
    openai_chat_completions_handler,
    openai_responses::{
        build_response_body, parse_responses_request, response_stream_events, ResponseStreamEvent,
    },
    AppState, ChatCompletionRequest, ChatCompletionResponse, ChatMessage, ErrorResponse,
};
use crate::generate::CancelToken;

fn json_error(status: StatusCode, msg: impl Into<String>) -> Response {
    (status, Json(ErrorResponse { error: msg.into() })).into_response()
}

fn chat_msg(role: String, content: String) -> ChatMessage {
    ChatMessage {
        role,
        content,
        ..Default::default()
    }
}

fn to_chat_request(
    body: &serde_json::Value,
) -> Result<(String, ChatCompletionRequest, bool), String> {
    let req = parse_responses_request(body).map_err(|e| e.to_string())?;
    // `stream` is a boolean; anything else is refused rather than guessed at.
    let stream = match body.get("stream").filter(|v| !v.is_null()) {
        None => false,
        Some(v) => v
            .as_bool()
            .ok_or_else(|| "unsupported field `stream`".to_owned())?,
    };
    if let Some(k) = ["tools", "tool_choice"]
        .into_iter()
        .find(|&k| body.get(k).is_some_and(|v| !v.is_null()))
    {
        return Err(format!("unsupported field `{k}`"));
    }
    let model = req
        .model
        .as_deref()
        .map(str::trim)
        .filter(|m| !m.is_empty())
        .map(str::to_owned)
        .ok_or_else(|| "missing required field `model`".to_owned())?;
    if req.messages.is_empty() || req.messages.iter().all(|m| m.text.trim().is_empty()) {
        return Err("request `input` must not be empty".to_owned());
    }
    let sys = req
        .instructions
        .filter(|s| !s.is_empty())
        .map(|s| chat_msg("system".into(), s));
    let turns = req.messages.into_iter().map(|m| chat_msg(m.role, m.text));
    let chat = ChatCompletionRequest {
        model: model.clone(),
        messages: sys.into_iter().chain(turns).collect(),
        max_tokens: Some(req.max_output_tokens.map_or(256, |n| n as usize)),
        temperature: req.temperature,
        seed: req.seed,
        ..Default::default()
    };
    Ok((model, chat, stream))
}

/// The SSE events for one finished reply: split into deltas, then the ordered events.
///
/// Generation has already completed when this runs; the events are replayed, not
/// produced token by token.
fn reply_stream_events(
    id: &str,
    model: &str,
    text: &str,
    input_tokens: u64,
    output_tokens: u64,
) -> Vec<ResponseStreamEvent> {
    let frags = content_fragments(text);
    let deltas: Vec<&str> = frags.iter().map(String::as_str).collect();
    response_stream_events(id, model, &deltas, input_tokens, output_tokens)
}

/// `POST /v1/responses` — text-only OpenAI Responses API endpoint.
pub(crate) async fn responses_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
    Extension(cancel): Extension<CancelToken>,
    Json(body): Json<serde_json::Value>,
) -> Response {
    let (model, chat_req, stream) = match to_chat_request(&body) {
        Ok(pair) => pair,
        Err(msg) => {
            state.metrics.record_failure();
            return json_error(StatusCode::BAD_REQUEST, msg);
        },
    };
    let inner =
        openai_chat_completions_handler(State(state), headers, Extension(cancel), Json(chat_req))
            .await;
    let status = inner.status();
    let bytes = axum::body::to_bytes(inner.into_body(), usize::MAX)
        .await
        .unwrap_or_default();
    if !status.is_success() {
        return (status, [(CONTENT_TYPE, "application/json")], bytes).into_response();
    }
    let Ok(chat) = serde_json::from_slice::<ChatCompletionResponse>(&bytes) else {
        return json_error(StatusCode::INTERNAL_SERVER_ERROR, "bad response");
    };
    let text = chat
        .choices
        .into_iter()
        .next()
        .map_or(String::new(), |c| c.message.content);
    let id = format!(
        "resp_{}",
        chat.id.strip_prefix("chatcmpl-").unwrap_or(&chat.id)
    );
    let (in_tok, out_tok) = (
        chat.usage.prompt_tokens as u64,
        chat.usage.completion_tokens as u64,
    );
    if stream {
        let evts = reply_stream_events(&id, &model, &text, in_tok, out_tok);
        let iter = evts
            .into_iter()
            .map(|e| Ok::<_, Infallible>(Event::default().event(e.name).data(e.data.to_string())));
        return Sse::new(tokio_stream::iter(iter)).into_response();
    }
    let out = build_response_body(&id, &model, &text, in_tok, out_tok);
    (StatusCode::OK, Json(out)).into_response()
}

#[cfg(test)]
mod tests {
    use axum::body::Body;
    use axum::http::{Request, StatusCode};
    use serde_json::{json, Value};
    use tower::util::ServiceExt;

    use crate::api::{create_router, AppState};

    fn demo() -> AppState {
        static DEMO: std::sync::OnceLock<AppState> = std::sync::OnceLock::new();
        DEMO.get_or_init(|| AppState::demo().expect("demo")).clone()
    }

    async fn post(state: AppState, body: &str) -> (StatusCode, Value) {
        let req = Request::post("/v1/responses")
            .header("content-type", "application/json")
            .body(Body::from(body.to_owned()))
            .expect("req");
        let resp = create_router(state).oneshot(req).await.expect("resp");
        let s = resp.status();
        let b = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .expect("bytes");
        (s, serde_json::from_slice(&b).expect("json"))
    }

    #[tokio::test]
    async fn post_v1_responses_string_input_returns_completed_response() {
        let (status, b) = post(demo(), r#"{"model":"m","input":"What is 2+2?"}"#).await;
        assert_eq!(status, StatusCode::OK, "body: {b}");
        assert!(b["id"].as_str().is_some_and(|s| s.starts_with("resp_")));
        assert!(b["object"] == "response" && b["status"] == "completed" && b["model"] == "m");
        let m = &b["output"][0];
        assert!(m["type"] == "message" && m["role"] == "assistant" && m["status"] == "completed");
        assert!(m["content"][0]["type"] == "output_text" && m["content"][0]["text"].is_string());
        let u = &b["usage"];
        assert!(u["input_tokens"].as_u64() > Some(0) && u["output_tokens"].is_u64());
        assert_eq!(
            u["total_tokens"],
            u["input_tokens"].as_u64().unwrap_or(0) + u["output_tokens"].as_u64().unwrap_or(0)
        );
    }

    #[tokio::test]
    async fn post_v1_responses_array_input_with_instructions_returns_200() {
        let req = json!({"model": "m", "instructions": "Be brief.", "stream": false, "tools": null, "input": [{"role": "user", "content": [{"type": "input_text", "text": "Hi"}]}], "max_output_tokens": 8});
        let (status, b) = post(demo(), &req.to_string()).await;
        assert_eq!(status, StatusCode::OK, "body: {b}");
        assert_eq!(b["status"], "completed");
    }

    #[tokio::test]
    async fn post_v1_responses_refuses_missing_empty_or_unsupported_fields() {
        let mock = AppState::demo_mock().expect("mock");
        for (req, k) in [
            (r#"{"model":"m"}"#, "input"),
            (r#"{"model":"m","input":""}"#, "input"),
            (r#"{"input":"Hi"}"#, "model"),
            (r#"{"model":"  ","input":"Hi"}"#, "model"),
            (r#"{"model":"m","input":"Hi","stream":"yes"}"#, "stream"),
            (r#"{"model":"m","input":"Hi","tools":[{}]}"#, "tools"),
            (
                r#"{"model":"m","input":"Hi","tool_choice":"auto"}"#,
                "tool_choice",
            ),
            (
                r#"{"model":"m","input":"Hi","temperature":-1.0}"#,
                "temperature",
            ),
            (r#"{"model":"m","input":"Hi","seed":-1}"#, "seed"),
        ] {
            let (status, b) = post(mock.clone(), req).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{k}: {b}");
            assert!(b["error"].as_str().is_some_and(|e| e.contains(k)));
        }
    }

    #[tokio::test]
    async fn post_v1_responses_accepts_temperature_and_seed() {
        // Issue #9983: greedy sampling control (temperature=0.0, seed) on POST /v1/responses.
        let req = r#"{"model":"m","input":"What is 2+2?","max_output_tokens":8,"temperature":0.0,"seed":42}"#;
        let (s1, b1) = post(demo(), req).await;
        let (s2, b2) = post(demo(), req).await;
        assert_eq!(s1, StatusCode::OK, "body: {b1}");
        assert_eq!(s2, StatusCode::OK, "body: {b2}");
        assert_eq!(
            b1["output"][0]["content"][0]["text"],
            b2["output"][0]["content"][0]["text"]
        );
    }

    /// Split an SSE body into `(event, data)` pairs, in order.
    fn sse_frames(raw: &str) -> Vec<(String, Value)> {
        raw.split("\n\n")
            .filter(|f| !f.trim().is_empty())
            .map(|f| {
                let name = f
                    .lines()
                    .find_map(|l| l.strip_prefix("event: "))
                    .expect("event line")
                    .to_owned();
                let data = f
                    .lines()
                    .find_map(|l| l.strip_prefix("data: "))
                    .expect("data line");
                (name, serde_json::from_str(data).expect("data json"))
            })
            .collect()
    }

    /// The vendored key set: `event_names_emitted_for_text_reply` with each run of
    /// `response.output_text.delta` collapsed to one entry, as the stream emits it.
    fn fixture_text_order(test: &str) -> Option<Vec<String>> {
        let raw = crate::lean_cases::workspace_file_or_skip(
            test,
            "tests/fixtures/schemas/responses-stream-events.json",
        )?;
        let f: Value = serde_json::from_str(&raw).expect("fixture json");
        Some(
            f["event_names_emitted_for_text_reply"]
                .as_array()
                .expect("array")
                .iter()
                .map(|v| v.as_str().expect("str").to_owned())
                .collect(),
        )
    }

    #[tokio::test]
    async fn post_v1_responses_stream_event_order_matches_vendored_fixture() {
        let Some(raw_fixture) = crate::lean_cases::workspace_file_or_skip(
            "post_v1_responses_stream_event_order_matches_vendored_fixture",
            "tests/fixtures/schemas/responses-stream-events.json",
        ) else {
            return;
        };
        let Some(mut want) =
            fixture_text_order("post_v1_responses_stream_event_order_matches_vendored_fixture")
        else {
            return;
        };
        let req = r#"{"model":"m","input":"What is 2+2?","stream":true}"#;
        let resp = create_router(demo())
            .oneshot(
                Request::post("/v1/responses")
                    .header("content-type", "application/json")
                    .body(Body::from(req))
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(resp.status(), StatusCode::OK);
        let ct = resp.headers()["content-type"]
            .to_str()
            .expect("ct")
            .to_owned();
        assert!(ct.starts_with("text/event-stream"), "content-type: {ct}");
        let raw = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .expect("bytes");
        let frames = sse_frames(std::str::from_utf8(&raw).expect("utf8"));

        // Every emitted name is a documented name, and each frame's data `type` matches its event line.
        let fixture: Value = serde_json::from_str(&raw_fixture).expect("fixture json");
        let documented: Vec<&str> = fixture["event_names_documented"]
            .as_array()
            .expect("array")
            .iter()
            .filter_map(Value::as_str)
            .collect();
        for (name, data) in &frames {
            assert!(
                documented.contains(&name.as_str()),
                "undocumented event {name}"
            );
            assert_eq!(data["type"], name.as_str());
        }

        // Collapse each run of deltas to one entry and compare with the whole fixture
        // list. The delta entry is expected only when the completed frame's output
        // text is non-empty: the router's demo reply can be empty, and no fixed
        // non-empty reply can be injected through the router. The joined deltas must
        // equal that text.
        let (last_name, last) = frames.last().expect("frames");
        assert_eq!(last_name, "response.completed");
        let text = last["response"]["output"][0]["content"][0]["text"]
            .as_str()
            .expect("completed text");
        let deltas: Vec<&str> = frames
            .iter()
            .filter(|(n, _)| n == "response.output_text.delta")
            .map(|(_, d)| d["delta"].as_str().expect("delta str"))
            .collect();
        assert_eq!(deltas.concat(), text);
        let mut got: Vec<String> = Vec::new();
        for (name, _) in &frames {
            if name == "response.output_text.delta" && got.last() == Some(name) {
                continue;
            }
            got.push(name.clone());
        }
        if text.is_empty() {
            want.retain(|n| n != "response.output_text.delta");
        }
        assert_eq!(got, want);
        assert_eq!(last["response"]["status"], "completed");
        assert_eq!(last["response"]["object"], "response");
    }

    /// The fixture order with its one delta entry repeated `deltas` times. No entry
    /// is removed; the count comes from the reply's deltas.
    fn expand_deltas(order: Vec<String>, deltas: usize) -> Vec<String> {
        order
            .into_iter()
            .flat_map(|n| {
                let copies = if n == "response.output_text.delta" {
                    deltas
                } else {
                    1
                };
                vec![n; copies]
            })
            .collect()
    }

    /// A non-empty reply through the stream path: the full fixture order with the
    /// delta run included, and the deltas joined back to the reply text.
    #[test]
    fn stream_event_order_matches_vendored_fixture() {
        use super::reply_stream_events;
        let reply = "Hello, streamed world. Two plus two is four.";
        let events = reply_stream_events("resp_7484", "m", reply, 3, 5);
        let got: Vec<String> = events.iter().map(|e| e.name.to_owned()).collect();
        let deltas: Vec<&str> = events
            .iter()
            .filter(|e| e.name == "response.output_text.delta")
            .map(|e| e.data["delta"].as_str().expect("delta str"))
            .collect();
        assert!(
            deltas.len() > 1,
            "a non-empty reply must emit several deltas, got {}",
            deltas.len()
        );
        assert_eq!(deltas.concat(), reply);
        let Some(order) = fixture_text_order("stream_event_order_matches_vendored_fixture") else {
            return;
        };
        let want = expand_deltas(order, deltas.len());
        assert_eq!(got, want);
    }

    #[tokio::test]
    async fn post_v1_responses_stream_refuses_tools_and_non_boolean_stream() {
        let mock = AppState::demo_mock().expect("mock");
        for (req, k) in [
            (
                r#"{"model":"m","input":"Hi","stream":true,"tools":[{}]}"#,
                "tools",
            ),
            (
                r#"{"model":"m","input":"Hi","stream":true,"tool_choice":"auto"}"#,
                "tool_choice",
            ),
            (r#"{"model":"m","input":"Hi","stream":1}"#, "stream"),
        ] {
            let (status, b) = post(mock.clone(), req).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{k}: {b}");
            assert!(b["error"].as_str().is_some_and(|e| e.contains(k)));
        }
    }

    /// A non-empty reply through the stream path: deltas, done text and the completed
    /// body all carry the reply, and the completed body equals the non-stream body.
    #[test]
    fn stream_path_with_nonempty_reply_matches_non_stream_body() {
        use super::{build_response_body, reply_stream_events};
        let reply = "Hello, streamed world. Two plus two is four.";
        let (id, model) = ("resp_7484", "m");
        let events = reply_stream_events(id, model, reply, 3, 5);

        let deltas: Vec<&str> = events
            .iter()
            .filter(|e| e.name == "response.output_text.delta")
            .map(|e| e.data["delta"].as_str().expect("delta str"))
            .collect();
        assert!(!deltas.is_empty(), "a non-empty reply must emit deltas");
        assert_eq!(deltas.concat(), reply);

        let done = events
            .iter()
            .find(|e| e.name == "response.output_text.done")
            .expect("output_text.done");
        assert_eq!(done.data["text"], reply);

        let completed = events.last().expect("events");
        assert_eq!(completed.name, "response.completed");
        assert_eq!(
            completed.data["response"]["output"][0]["content"][0]["text"],
            reply
        );
        let non_stream = build_response_body(id, model, reply, 3, 5);
        assert_eq!(completed.data["response"], non_stream);
    }

    #[tokio::test]
    async fn post_v1_responses_without_loaded_model_returns_503() {
        let mock = AppState::demo_mock().expect("mock");
        let (status, b) = post(mock, r#"{"model":"m","input":"Hi"}"#).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "body: {b}");
    }

    fn validate_responses_body(body: &Value, schema: &Value) -> Result<(), String> {
        use crate::api::tests::anthropic_messages_7484::validate_object_keys;
        validate_object_keys(body, schema, "response")?;
        let output = body
            .get("output")
            .and_then(Value::as_array)
            .filter(|a| !a.is_empty())
            .ok_or_else(|| "response.output must be a non-empty array".to_owned())?;
        for (idx, item) in output.iter().enumerate() {
            validate_object_keys(item, &schema["output_message"], &format!("output[{idx}]"))?;
            let parts = item
                .get("content")
                .and_then(Value::as_array)
                .filter(|a| !a.is_empty())
                .ok_or_else(|| format!("output[{idx}].content must be a non-empty array"))?;
            for (pidx, part) in parts.iter().enumerate() {
                validate_object_keys(
                    part,
                    &schema["output_text_part"],
                    &format!("output[{idx}].content[{pidx}]"),
                )?;
            }
        }
        validate_object_keys(&body["usage"], &schema["usage"], "usage")
    }

    #[tokio::test]
    async fn post_v1_responses_key_set_matches_vendored_schema() {
        use crate::api::tests::anthropic_messages_7484::validate_schema_provenance;
        let schema: Value =
            serde_json::from_str(include_str!("tests/openai_responses_response.schema.json"))
                .expect("vendored responses schema is JSON");
        validate_schema_provenance(&schema);

        let (status, body) = post(demo(), r#"{"model":"m","input":"What is 2+2?"}"#).await;
        assert_eq!(status, StatusCode::OK, "body: {body}");
        validate_responses_body(&body, &schema)
            .expect("POST /v1/responses 200 OK body must match vendored schema");

        assert_eq!(body["object"], "response");
        assert_eq!(body["status"], "completed");
        assert_eq!(body["model"], "m");
        assert_eq!(body["output"][0]["type"], "message");
        assert_eq!(body["output"][0]["role"], "assistant");
        assert_eq!(body["output"][0]["status"], "completed");
        assert_eq!(body["output"][0]["content"][0]["type"], "output_text");
        assert!(body["output"][0]["content"][0]["text"].is_string());
        assert!(body["output"][0]["content"][0]["annotations"].is_array());
        assert!(body["usage"]["input_tokens"].is_u64());
        assert!(body["usage"]["output_tokens"].is_u64());
        assert!(body["usage"]["total_tokens"].is_u64());

        // Planted-defect negative checks: validator must reject missing or unexpected keys.
        let mut missing_status = body.clone();
        missing_status
            .as_object_mut()
            .expect("object")
            .remove("status");
        let err = validate_responses_body(&missing_status, &schema)
            .expect_err("missing status must fail schema check");
        assert!(err.contains("status"), "{err}");

        let mut missing_annotations = body.clone();
        missing_annotations["output"][0]["content"][0]
            .as_object_mut()
            .expect("content part object")
            .remove("annotations");
        let err = validate_responses_body(&missing_annotations, &schema)
            .expect_err("missing annotations must fail schema check");
        assert!(err.contains("annotations"), "{err}");

        let mut missing_total = body.clone();
        missing_total["usage"]
            .as_object_mut()
            .expect("usage object")
            .remove("total_tokens");
        let err = validate_responses_body(&missing_total, &schema)
            .expect_err("missing total_tokens must fail schema check");
        assert!(err.contains("total_tokens"), "{err}");

        let mut extra_key = body;
        extra_key
            .as_object_mut()
            .expect("object")
            .insert("unexpected_field".to_owned(), Value::Bool(true));
        let err = validate_responses_body(&extra_key, &schema)
            .expect_err("unexpected key must fail schema check");
        assert!(err.contains("unexpected_field"), "{err}");
    }
}
