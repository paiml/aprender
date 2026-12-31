// #8079: the HTTP routes of a `qwen4exp` server, mounted by `build_qwen4_router`. Refused by
// name: every field this server does not act on, unless its value changes nothing, and a `model`
// it does not serve.

/// Every startup option is named: a new field of [`ServerConfig`] does not compile until
/// somebody decides here that this server obeys it, refuses it by name or says on stderr that it
/// has no effect (#8079). Never add `..`.
#[cfg(feature = "inference")]
fn refuse_unbuilt_serve_options(config: &ServerConfig) -> Result<()> {
    let ServerConfig {
        // Obeyed: where it listens, who it answers, under which name and how long a context.
        port: _,
        host: _,
        api_key: _,
        model_path: _,
        model_name: _,
        context_length: _,
        // Nothing to do: this server sends no CORS header and has no `/metrics` or FP8 cache.
        cors: _,
        metrics: _,
        no_fp8_cache: _,
        // No flag sets these two.
        timeout_secs: _,
        max_concurrent: _,
        // Obeyed, or refused before this by `refuse_unengaged_accelerator`.
        gpu: _,
        // Obeyed: each asks for the CPU, and `--backend` does not take that back.
        no_gpu,
        gpu_layers,
        gpu_layers_defaulted: _,
        // `serve::run` refuses these two before the format is chosen, if they ask for a split.
        cluster: _,
        tensor_parallel: _,
        // Asks for more talk, not for another result: named on stderr, and the server starts.
        verbose,
        // Refused below, at a value that asks for something this server does not do.
        backend,
        batch,
        trace,
        trace_level,
        profile,
        ollama_compat,
        otlp_endpoint,
    } = config;
    if *verbose {
        eprintln!("Warning: --verbose has no effect on the qwen4exp server yet (#8079).");
    }
    let cpu_asked = *no_gpu || *gpu_layers == Some(super::types::GpuLayerRequest::None);
    let cpu_only = cpu_asked || backend.as_deref().is_none_or(|b| b == "cpu");
    let other_backend = !cpu_only && !config.wants_accelerator();
    let unbuilt = [
        (other_backend, "--backend"),
        (*batch, "--batch"),
        (*trace, "--trace"),
        (
            !matches!(trace_level.as_str(), "basic" | "none"),
            "--trace-level",
        ),
        (*profile, "--profile"),
        (*ollama_compat, "--ollama-compat"),
        (otlp_endpoint.is_some(), "--otlp-endpoint"),
    ];
    match unbuilt.iter().find(|(asked, _)| *asked) {
        Some((_, flag)) => Err(CliError::InvalidInput(format!(
            "{flag} is not built for the qwen4exp server yet (#8079): refused, not ignored"
        ))),
        None => Ok(()),
    }
}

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

/// Whether this server does what `v` asks (#8079): a value its sampler can draw with, or, for a
/// field it does not act on, the value that changes nothing.
#[cfg(feature = "inference")]
fn qwen4_obeys(field: &str, v: &serde_json::Value) -> bool {
    let within = |top: f64| v.as_f64().is_some_and(|n| (0.0..=top).contains(&n));
    match field {
        // A caller's label; settings of things that are refused unless off; and `stream`,
        // which has its own refusal.
        "user" | "stream_options" | "repeat_last_n" | "stream" => true,
        // Labels, and choices that name what happens anyway. No tool is called, in parallel or not.
        "metadata" => v.is_object(),
        "service_tier" => *v == "auto" || *v == "default",
        "prompt_cache_key" => v.is_string(),
        "modalities" => matches!(v.as_array().map(Vec::as_slice), Some([m]) if *m == "text"),
        "parallel_tool_calls" => v.is_boolean(),
        "model" => v.is_string(),
        "temperature" => within(f64::from(f32::MAX)),
        "top_p" => within(1.0),
        // Clients send -1 for "not set".
        "max_tokens" | "seed" => v.is_u64() || *v == -1,
        "top_k" => v.is_u64(),
        "logprobs" | "ignore_eos" | "echo" | "store" => *v == false,
        "presence_penalty" | "frequency_penalty" | "min_p" => v.as_f64() == Some(0.0),
        "repeat_penalty" | "repetition_penalty" => v.as_f64() == Some(1.0),
        "top_logprobs" => v.as_u64() == Some(0),
        "n" | "best_of" => v.as_u64() == Some(1),
        "stop" | "tools" | "functions" => v.as_array().is_some_and(Vec::is_empty),
        "tool_choice" | "function_call" => *v == "none" || *v == "auto",
        "response_format" => v["type"] == "text",
        "logit_bias" => v.as_object().is_some_and(serde_json::Map::is_empty),
        _ => false,
    }
}

/// Refuses a `model` this server does not serve, by the rule of the other servers, and the first
/// field of the body that the route would drop. `read` names what the route itself reads.
#[cfg(feature = "inference")]
fn qwen4_refused_field(
    body: &serde_json::Value,
    model: &str,
    read: &[&str],
) -> Option<axum::response::Response> {
    if let Some(refusal) = validate_request_model(body, model) {
        return Some(refusal);
    }
    let (name, _) = body.as_object()?.iter().find(|(name, v)| {
        !v.is_null() && !read.contains(&name.as_str()) && !qwen4_obeys(name, v)
    })?;
    // These are built: what is refused is a value or a type that cannot be used.
    let kind = match name.as_str() {
        "max_tokens" | "seed" => Some("a whole number of 0 or more, or -1 for the default"),
        "top_k" => Some("a whole number of 0 or more; 0 cuts nothing off"),
        "temperature" => Some("a number of 0 or more"),
        "top_p" => Some("a number from 0 to 1"),
        "model" => Some("a string"),
        _ => None,
    };
    if let Some(kind) = kind {
        let why = format!("`{name}` must be {kind} (#8079)");
        return Some(qwen4_refusal(axum::http::StatusCode::BAD_REQUEST, why));
    }
    let why =
        format!("`{name}` is not built for the qwen4exp server yet (#8079): refused, not dropped");
    Some(qwen4_refusal(axum::http::StatusCode::NOT_IMPLEMENTED, why))
}

/// What the request asks of the sampler. Without a temperature the decode is greedy, as before.
#[cfg(feature = "inference")]
fn qwen4_sampling(body: &serde_json::Value) -> crate::commands::qwen4_run::Qwen4Sampling {
    let number = |field: &str| body[field].as_f64().map(|n| n as f32);
    crate::commands::qwen4_run::Qwen4Sampling {
        temperature: number("temperature").unwrap_or(0.0),
        top_k: body["top_k"]
            .as_u64()
            .map_or(realizar::infer::DEFAULT_TOP_K, |k| k as usize),
        top_p: number("top_p"),
        seed: body["seed"]
            .as_u64()
            .unwrap_or(realizar::sampling::DEFAULT_SEED),
    }
}

/// Decodes `prompt` and answers; `finish_reason` says whether an end mark or the budget ended it.
/// `kind` is the start of the answer's `id`, and its `object`.
#[cfg(feature = "inference")]
fn qwen4_answer(
    served: &Qwen4Served,
    prompt: &str,
    max_tokens: usize,
    sampling: crate::commands::qwen4_run::Qwen4Sampling,
    [id, object]: [&str; 2],
) -> axum::response::Response {
    use axum::{http::StatusCode, response::IntoResponse, Json};
    let Ok(mut session) = served.session.lock() else {
        return qwen4_refusal(StatusCode::INTERNAL_SERVER_ERROR, "lock poisoned");
    };
    session.sampling = sampling;
    match session.generate(prompt, max_tokens) {
        Ok((toks, text, prompt_n, _)) => {
            let why = session.finish_reason(toks.len(), max_tokens, prompt_n);
            let now = std::time::SystemTime::now();
            let now = now
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default();
            Json(serde_json::json!({
                "id": format!("{id}-{:x}", now.as_nanos()), "object": object,
                "created": now.as_secs(), "model": served.model,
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
    if let Some(refusal) = qwen4_refused_field(&req, &s.model, &["prompt"]) {
        return refusal;
    }
    let max_tokens = req.get("max_tokens").and_then(serde_json::Value::as_u64);
    let max_tokens = max_tokens.unwrap_or(32) as usize;
    let kind = ["cmpl", "text_completion"];
    qwen4_answer(&s, prompt, max_tokens, qwen4_sampling(&req), kind)
}

/// A field of a message that carries something and does not reach the chat template: only
/// `role` and `content` are passed on. `name` is a label of the caller's and asks for nothing.
#[cfg(feature = "inference")]
fn qwen4_unrendered_field(body: &serde_json::Value) -> Option<&str> {
    use serde_json::Value;
    let messages = body.get("messages")?.as_array()?;
    let carries = |v: &Value| match v {
        Value::Null => false,
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        _ => true,
    };
    let mut fields = messages.iter().filter_map(Value::as_object).flatten();
    fields
        .find(|(name, v)| !matches!(name.as_str(), "role" | "content" | "name") && carries(v))
        .map(|(name, _)| name.as_str())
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
    let read = [
        "messages",
        "max_completion_tokens",
        "think",
        "chat_template_kwargs",
    ];
    if let Some(refusal) = qwen4_refused_field(&body, &s.model, &read) {
        return refusal;
    }
    let asked = match s.session.lock() {
        Ok(session) => {
            let messages = body["messages"].as_array().map_or(&[][..], Vec::as_slice);
            let fields = super::message_text::role_and_content(messages);
            if let Some(refused) =
                super::message_text::refusal(&session.control_marks(), &fields, "")
            {
                return refused;
            }
            qwen4_chat_prompt(&session, &body)
        }
        Err(_) => {
            let status = axum::http::StatusCode::INTERNAL_SERVER_ERROR;
            return qwen4_refusal(status, "lock poisoned");
        }
    };
    match asked {
        Ok((prompt, max_tokens)) => {
            let (sampling, kind) = (qwen4_sampling(&body), ["chatcmpl", "chat.completion"]);
            qwen4_answer(&s, &prompt, max_tokens, sampling, kind)
        }
        Err((status, why)) => qwen4_refusal(status, why),
    }
}
