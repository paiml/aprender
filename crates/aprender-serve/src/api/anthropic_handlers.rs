//! Anthropic Messages API handler (`POST /v1/messages`, #7484 G-01).

use std::convert::Infallible;

use axum::{
    extract::State,
    http::{HeaderMap, StatusCode},
    response::{sse::Event, IntoResponse, Response, Sse},
    Extension, Json,
};
use serde_json::{json, Value};

use super::anthropic_request::{error_body, parse_messages_request};
use super::anthropic_response::{build_message_body, StopReason};
use super::anthropic_stream::message_events;
use super::ollama_handlers::content_fragments;
use super::{
    openai_chat_completions_handler, AppState, ChatCompletionRequest, ChatCompletionResponse,
    ChatMessage,
};
use crate::generate::CancelToken;

fn err_resp(status: StatusCode, msg: &str) -> Response {
    let kind = if status == StatusCode::NOT_FOUND {
        "not_found_error"
    } else if status.is_client_error() {
        "invalid_request_error"
    } else {
        "api_error"
    };
    (
        status,
        Json(json!({ "type": "error", "error": { "type": kind, "message": msg } })),
    )
        .into_response()
}

/// `POST /v1/messages` — Anthropic Messages API endpoint.
pub async fn anthropic_messages_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
    Extension(cancel): Extension<CancelToken>,
    Json(body): Json<Value>,
) -> Response {
    let req = match parse_messages_request(&body) {
        Ok(r) => r,
        Err(e) => return (StatusCode::BAD_REQUEST, Json(error_body(&e))).into_response(),
    };
    let sys = req
        .system
        .filter(|s| !s.is_empty())
        .map(|s| ("system".into(), s));
    let messages = sys
        .into_iter()
        .chain(req.messages)
        .map(|(role, content)| ChatMessage {
            role,
            content,
            ..Default::default()
        })
        .collect();
    let chat_req = ChatCompletionRequest {
        model: req.model.clone(),
        messages,
        max_tokens: Some(req.max_tokens as usize),
        temperature: req.temperature,
        seed: req.seed,
        ..Default::default()
    };
    let inner =
        openai_chat_completions_handler(State(state), headers, Extension(cancel), Json(chat_req))
            .await;
    let status = inner.status();
    let bytes = axum::body::to_bytes(inner.into_body(), usize::MAX)
        .await
        .unwrap_or_default();
    if !status.is_success() {
        let v: Value = serde_json::from_slice(&bytes).unwrap_or_default();
        let msg = v["error"].as_str().unwrap_or("generation unavailable");
        return err_resp(status, msg);
    }
    let Ok(chat) = serde_json::from_slice::<ChatCompletionResponse>(&bytes) else {
        return err_resp(StatusCode::INTERNAL_SERVER_ERROR, "invalid upstream body");
    };
    let (text, finish) = chat.choices.first().map_or(("", "stop"), |c| {
        (c.message.content.as_str(), c.finish_reason.as_str())
    });
    let stop = StopReason::from_finish_reason(finish);
    let raw_id = chat.id.strip_prefix("chatcmpl-").unwrap_or(&chat.id);
    let id = format!("msg_{raw_id}");
    let u = &chat.usage;
    let (in_tok, out_tok) = (u.prompt_tokens as u64, u.completion_tokens as u64);
    if req.stream {
        let frags = content_fragments(text);
        let deltas: Vec<&str> = frags.iter().map(String::as_str).collect();
        let evts = message_events(&id, &req.model, in_tok, &deltas, stop.as_str(), out_tok);
        let iter = evts
            .into_iter()
            .map(|e| Ok::<_, Infallible>(Event::default().event(e.name).data(e.data.to_string())));
        return Sse::new(tokio_stream::iter(iter)).into_response();
    }
    let reply = build_message_body(&id, &req.model, text, stop, in_tok, out_tok);
    Json(reply).into_response()
}
