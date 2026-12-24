// #8079: the HTTP routes of a `qwen4exp` server, mounted by `build_qwen4_router`. Refused by
// name: `stream`, tool calls and reasoning in earlier messages, and two thinking switches that
// disagree. Other fields this server does not act on are still ignored.

/// What the routes share: the one session, and the name and load time `/v1/models` lists.
#[cfg(feature = "inference")]
struct Qwen4Served {
    session: std::sync::Mutex<crate::commands::qwen4_run::Qwen4CpuSession>,
    model: String,
    loaded_at: i64,
}

#[cfg(feature = "inference")]
type Qwen4State = axum::extract::State<std::sync::Arc<Qwen4Served>>;

#[cfg(feature = "inference")]
const QWEN4_NO_STREAM: &str =
    "`stream` is not supported by the qwen4exp server yet (#8079); send \"stream\": false";

#[cfg(feature = "inference")]
fn qwen4_refusal(
    status: axum::http::StatusCode,
    why: impl std::fmt::Display,
) -> axum::response::Response {
    use axum::response::IntoResponse;
    (
        status,
        axum::Json(serde_json::json!({"error": why.to_string()})),
    )
        .into_response()
}

/// Decodes `prompt` and answers; `finish_reason` says whether an end mark or the budget ended it.
#[cfg(feature = "inference")]
fn qwen4_answer(served: &Qwen4Served, prompt: &str, max_tokens: usize) -> axum::response::Response {
    use axum::{http::StatusCode, response::IntoResponse, Json};
    let Ok(mut session) = served.session.lock() else {
        return qwen4_refusal(StatusCode::INTERNAL_SERVER_ERROR, "lock poisoned");
    };
    match session.generate(prompt, max_tokens) {
        Ok((toks, text, prompt_n, _)) => {
            let why = session.finish_reason(toks.len(), max_tokens, prompt_n);
            Json(serde_json::json!({
                "choices": [{"index": 0, "text": text, "message": {"role": "assistant", "content": text}, "finish_reason": why}],
                "usage": {"prompt_tokens": prompt_n, "completion_tokens": toks.len(), "total_tokens": prompt_n + toks.len()}
            }))
            .into_response()
        }
        Err(e) => qwen4_refusal(StatusCode::BAD_REQUEST, e),
    }
}

#[cfg(feature = "inference")]
async fn qwen4_models_handler(
    axum::extract::State(s): Qwen4State,
) -> axum::Json<realizar::api::OpenAIModelsResponse> {
    axum::Json(realizar::api::OpenAIModelsResponse {
        object: "list".to_string(),
        data: vec![realizar::api::OpenAIModel {
            id: s.model.clone(),
            object: "model".to_string(),
            created: s.loaded_at,
            owned_by: "realizar".to_string(),
        }],
    })
}

/// `POST /v1/completions`: the prompt goes in as typed.
#[cfg(feature = "inference")]
async fn qwen4_completions_handler(
    axum::extract::State(s): Qwen4State,
    axum::Json(req): axum::Json<serde_json::Value>,
) -> axum::response::Response {
    use axum::http::StatusCode;
    if req
        .get("stream")
        .is_some_and(|v| !v.is_null() && *v != false)
    {
        return qwen4_refusal(StatusCode::NOT_IMPLEMENTED, QWEN4_NO_STREAM);
    }
    let Some(prompt) = req.get("prompt").and_then(serde_json::Value::as_str) else {
        return qwen4_refusal(
            StatusCode::BAD_REQUEST,
            "/v1/completions reads `prompt`, a string; send `messages` to /v1/chat/completions",
        );
    };
    let max_tokens = req.get("max_tokens").and_then(serde_json::Value::as_u64);
    qwen4_answer(&s, prompt, max_tokens.unwrap_or(32) as usize)
}

/// A field of an earlier message that a chat template reads and this server does not pass on.
#[cfg(feature = "inference")]
fn qwen4_unrendered_field(body: &serde_json::Value) -> Option<&'static str> {
    use serde_json::Value;
    let messages = body.get("messages")?.as_array()?;
    let carries = |v: &Value| match v {
        Value::Null => false,
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        _ => true,
    };
    ["tool_calls", "reasoning_content", "reasoning"]
        .into_iter()
        .find(|field| messages.iter().any(|m| m.get(*field).is_some_and(carries)))
}

/// `POST /v1/chat/completions`: every message, through the chat template in the file, as
/// `apr run` renders it. Thinking is off unless the request turns it on.
#[cfg(feature = "inference")]
async fn qwen4_chat_handler(
    axum::extract::State(s): Qwen4State,
    axum::Json(mut body): axum::Json<serde_json::Value>,
) -> axum::response::Response {
    use axum::http::StatusCode;
    if let Some(field) = qwen4_unrendered_field(&body) {
        let why = format!(
            "`messages[].{field}` does not reach the chat template yet (#8079): refused, not dropped"
        );
        return qwen4_refusal(StatusCode::NOT_IMPLEMENTED, why);
    }
    // The shared request type requires `model`; this server never has.
    if let Some(o) = body.as_object_mut() {
        if matches!(o.get("model"), None | Some(serde_json::Value::Null)) {
            o.insert("model".to_string(), s.model.clone().into());
        }
    }
    let req: realizar::api::ChatCompletionRequest = match serde_json::from_value(body) {
        Ok(req) => req,
        Err(e) => return qwen4_refusal(StatusCode::UNPROCESSABLE_ENTITY, e),
    };
    if req.stream {
        return qwen4_refusal(StatusCode::NOT_IMPLEMENTED, QWEN4_NO_STREAM);
    }
    if let Some(why) = req.thinking_conflict() {
        return qwen4_refusal(StatusCode::BAD_REQUEST, why);
    }
    let messages: Vec<realizar::chat_template::ChatMessage> = req
        .messages
        .iter()
        .map(|m| realizar::chat_template::ChatMessage::new(&m.role, &m.content))
        .collect();
    let prompt = match s.session.lock() {
        Ok(session) => session.chat_text(&messages, req.thinking()),
        Err(_) => return qwen4_refusal(StatusCode::INTERNAL_SERVER_ERROR, "lock poisoned"),
    };
    match prompt {
        Ok(prompt) => qwen4_answer(&s, &prompt, req.max_tokens.unwrap_or(32)),
        Err(e) => qwen4_refusal(StatusCode::BAD_REQUEST, e),
    }
}
