//! `POST /v1/responses` handler (#7484 G-02, G-03).

use axum::{
    extract::State,
    http::{header::CONTENT_TYPE, HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    Extension, Json,
};

use super::{
    openai_chat_completions_handler,
    openai_responses::{build_response_body, parse_responses_request},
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

fn to_chat_request(body: &serde_json::Value) -> Result<(String, ChatCompletionRequest), String> {
    let req = parse_responses_request(body).map_err(|e| e.to_string())?;
    if let Some(k) = ["stream", "tools", "tool_choice"].into_iter().find(|&k| {
        body.get(k)
            .filter(|v| !v.is_null())
            .is_some_and(|v| k != "stream" || v.as_bool() != Some(false))
    }) {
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
        ..Default::default()
    };
    Ok((model, chat))
}

/// `POST /v1/responses` — text-only OpenAI Responses API endpoint.
pub(crate) async fn responses_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
    Extension(cancel): Extension<CancelToken>,
    Json(body): Json<serde_json::Value>,
) -> Response {
    let (model, chat_req) = match to_chat_request(&body) {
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
    let out = build_response_body(
        &id,
        &model,
        &text,
        chat.usage.prompt_tokens as u64,
        chat.usage.completion_tokens as u64,
    );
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
            (r#"{"model":"m","input":"Hi","stream":true}"#, "stream"),
            (r#"{"model":"m","input":"Hi","tools":[{}]}"#, "tools"),
            (
                r#"{"model":"m","input":"Hi","tool_choice":"auto"}"#,
                "tool_choice",
            ),
        ] {
            let (status, b) = post(mock.clone(), req).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{k}: {b}");
            assert!(b["error"].as_str().is_some_and(|e| e.contains(k)));
        }
    }

    #[tokio::test]
    async fn post_v1_responses_without_loaded_model_returns_503() {
        let mock = AppState::demo_mock().expect("mock");
        let (status, b) = post(mock, r#"{"model":"m","input":"Hi"}"#).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "body: {b}");
    }
}
