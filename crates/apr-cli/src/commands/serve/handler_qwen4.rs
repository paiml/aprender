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

/// One field of a chat request; `None` if it is null or not there. Each field is read by itself,
/// so an error names it, and a field this route does not read cannot refuse the request.
#[cfg(feature = "inference")]
fn qwen4_field<T: serde::de::DeserializeOwned>(
    body: &serde_json::Value,
    name: &str,
) -> std::result::Result<Option<T>, (axum::http::StatusCode, String)> {
    let value = body[name].clone();
    serde_json::from_value(value).map_err(|e| {
        let why = format!("`{name}`: {e}");
        (axum::http::StatusCode::UNPROCESSABLE_ENTITY, why)
    })
}

/// What a chat request asks for: the text the model reads, by the chat template in the file as
/// `apr run` renders it, and `max_tokens`. Thinking is off unless the request turns it on.
#[cfg(feature = "inference")]
pub(crate) fn qwen4_chat_prompt(
    session: &crate::commands::qwen4_run::Qwen4CpuSession,
    body: &serde_json::Value,
) -> std::result::Result<(String, usize), (axum::http::StatusCode, String)> {
    use axum::http::StatusCode;
    if let Some(field) = qwen4_unrendered_field(body) {
        let why = format!(
            "`messages[].{field}` does not reach the chat template yet (#8079): refused, not dropped"
        );
        return Err((StatusCode::NOT_IMPLEMENTED, why));
    }
    // Clients send -1 for "not set". A request with both names keeps to both limits.
    let limit = |name: &str| match body[name].as_i64() {
        Some(-1) => Ok(None),
        _ => qwen4_field::<usize>(body, name),
    };
    let limits = [limit("max_tokens")?, limit("max_completion_tokens")?];
    let req = realizar::api::ChatCompletionRequest {
        messages: qwen4_field(body, "messages")?.unwrap_or_default(),
        stream: qwen4_field(body, "stream")?.unwrap_or_default(),
        think: qwen4_field(body, "think")?,
        chat_template_kwargs: qwen4_field(body, "chat_template_kwargs")?,
        ..Default::default()
    };
    if req.stream {
        return Err((StatusCode::NOT_IMPLEMENTED, QWEN4_NO_STREAM.to_string()));
    }
    if req.messages.is_empty() {
        let why = "`messages` is empty: send at least one message".to_string();
        return Err((StatusCode::BAD_REQUEST, why));
    }
    if let Some(why) = req.thinking_conflict() {
        return Err((StatusCode::BAD_REQUEST, why));
    }
    let messages: Vec<realizar::chat_template::ChatMessage> = req
        .messages
        .iter()
        .map(|m| {
            // The newer name of `system`: not every template knows it.
            let role = if m.role == "developer" {
                "system"
            } else {
                m.role.as_str()
            };
            realizar::chat_template::ChatMessage::new(role, &m.content)
        })
        .collect();
    let prompt = session
        .chat_text(&messages, req.thinking())
        .map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?;
    Ok((prompt, limits.into_iter().flatten().min().unwrap_or(32)))
}

/// `POST /v1/chat/completions`: every message, as [`qwen4_chat_prompt`] puts them.
#[cfg(feature = "inference")]
async fn qwen4_chat_handler(
    axum::extract::State(s): Qwen4State,
    axum::Json(body): axum::Json<serde_json::Value>,
) -> axum::response::Response {
    let asked = match s.session.lock() {
        Ok(session) => qwen4_chat_prompt(&session, &body),
        Err(_) => {
            let status = axum::http::StatusCode::INTERNAL_SERVER_ERROR;
            return qwen4_refusal(status, "lock poisoned");
        }
    };
    match asked {
        Ok((prompt, max_tokens)) => qwen4_answer(&s, &prompt, max_tokens),
        Err((status, why)) => qwen4_refusal(status, why),
    }
}
