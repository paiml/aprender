//! FUJ-11b (#8079): OpenAI SSE streaming, honest model ID & Prometheus `/metrics` SLOs for `qwen4exp`.
use crate::commands::serve::handlers::{
    format_openai_sse_chunk, format_openai_sse_done_chunk, resolve_serve_model_id,
};
use crate::commands::serve::ServerConfig;
use crate::error::{CliError, Result};
use axum::extract::State;
use axum::http::{header::CONTENT_TYPE, StatusCode};
use axum::response::IntoResponse;
use axum::routing::{get, post};
use axum::{Json, Router};
use realizar::metrics::MetricsCollector;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// Shared state for a resident `qwen4exp` server (session + honest model ID + Prometheus SLO metrics).
pub(crate) struct Qwen4ServeState {
    session: Mutex<crate::commands::qwen4_run::Qwen4CpuSession>,
    model_id: String,
    metrics: MetricsCollector,
}

#[rustfmt::skip]
async fn health_handler(State(st): State<Arc<Qwen4ServeState>>) -> impl IntoResponse {
    Json(serde_json::json!({"status": "ok", "backend": "cpu", "architecture": "qwen4exp", "model": st.model_id}))
}

#[rustfmt::skip]
async fn metrics_handler(State(st): State<Arc<Qwen4ServeState>>) -> impl IntoResponse {
    (StatusCode::OK, [(CONTENT_TYPE, "text/plain; version=0.0.4; charset=utf-8")], st.metrics.to_prometheus())
}

#[rustfmt::skip]
fn format_qwen4_sse_body(model: &str, pieces: &[String], prompt_n: usize, gen_n: usize, decode_tok_s: f64) -> String {
    let mut body = String::new();
    for piece in pieces {
        body.push_str("data: ");
        body.push_str(&format_openai_sse_chunk("qwen4-sse", model, piece));
        body.push_str("\n\n");
    }
    body.push_str("data: ");
    body.push_str(&format_openai_sse_done_chunk("qwen4-sse", model, prompt_n, gen_n as u32, decode_tok_s));
    body.push_str("\n\ndata: [DONE]\n\n");
    body
}

#[rustfmt::skip]
async fn complete_handler(State(st): State<Arc<Qwen4ServeState>>, Json(req): Json<serde_json::Value>) -> axum::response::Response {
    let prompt = req.get("prompt").and_then(serde_json::Value::as_str)
        .or_else(|| req.get("messages")?.as_array()?.last()?.get("content")?.as_str()).unwrap_or("");
    let max_tokens = req.get("max_tokens").and_then(serde_json::Value::as_u64).unwrap_or(32) as usize;
    let stream = req.get("stream").and_then(serde_json::Value::as_bool).unwrap_or(false);
    let model = resolve_serve_model_id(req.get("model").and_then(serde_json::Value::as_str), Some(&st.model_id), Some("qwen4exp"));
    let Ok(mut guard) = st.session.lock() else {
        st.metrics.record_failure();
        return (StatusCode::INTERNAL_SERVER_ERROR, Json(serde_json::json!({"error": "lock poisoned"}))).into_response();
    };
    let mut pieces = Vec::new();
    match guard.generate_timed_streaming(prompt, max_tokens, |_, piece| pieces.push(piece.to_string())) {
        Ok((toks, m)) => {
            let text: String = pieces.concat();
            st.metrics.record_success(toks.len(), Duration::from_secs_f64(((m.prefill_ms + m.decode_ms) / 1000.0).max(0.0)));
            st.metrics.record_ttft(Duration::from_secs_f64((m.prefill_ms / 1000.0).max(0.0)));
            st.metrics.record_tpot(m.decode_tokens as u64, Duration::from_secs_f64((m.decode_ms / 1000.0).max(0.0)));
            if stream {
                let body = format_qwen4_sse_body(&model, &pieces, m.prefill_tokens, toks.len(), m.decode_tok_s);
                return (StatusCode::OK, [(CONTENT_TYPE, "text/event-stream; charset=utf-8")], body).into_response();
            }
            Json(serde_json::json!({
                "model": model,
                "choices": [{"index": 0, "text": text, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": m.prefill_tokens, "completion_tokens": toks.len(), "total_tokens": m.prefill_tokens + toks.len()},
                "timings": {"pp_tok_s": m.prefill_tok_s, "tg_tok_s": m.decode_tok_s, "prefill_ms": m.prefill_ms, "decode_ms": m.decode_ms},
            })).into_response()
        }
        Err(e) => {
            st.metrics.record_failure();
            (StatusCode::BAD_REQUEST, Json(serde_json::json!({"error": e.to_string()}))).into_response()
        }
    }
}

/// #9100 / FUJ-11b: build the `qwen4exp` OpenAI SSE + Prometheus `/metrics` axum router.
#[rustfmt::skip]
pub(crate) fn build_qwen4_router(model_path: &Path, config: &ServerConfig) -> Result<Router> {
    if config.wants_accelerator() {
        config.refuse_unengaged_accelerator("No CUDA forward for architecture 'qwen4exp' yet (#8079); re-run with --no-gpu")?;
    }
    let session = crate::commands::qwen4_run::Qwen4CpuSession::open(model_path).map_err(|e| CliError::ModelLoadFailed(e.to_string()))?;
    let model_id = resolve_serve_model_id(None, model_path.file_stem().and_then(|s| s.to_str()), Some("qwen4exp"));
    let state = Arc::new(Qwen4ServeState { session: Mutex::new(session), model_id, metrics: MetricsCollector::new() });
    Ok(Router::new()
        .route("/health", get(health_handler))
        .route("/metrics", get(metrics_handler))
        .route("/v1/completions", post(complete_handler))
        .route("/v1/chat/completions", post(complete_handler))
        .with_state(state))
}

#[cfg(test)]
#[path = "qwen4_serve_tests.rs"]
mod tests;
