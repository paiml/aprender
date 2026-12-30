pub(crate) const DEFAULT_HOST: &str = "127.0.0.1";

fn decode_hex_32(hex: &str) -> Result<[u8; 32], &'static str> {
    if hex.len() != 64 {
        return Err("APR_API_KEY_HASH must be 64 hex chars (SHA-256)");
    }
    let mut out = [0u8; 32];
    for (i, slot) in out.iter_mut().enumerate() {
        let b = hex.as_bytes();
        let (Some(hi), Some(lo)) = (
            (b[i * 2] as char).to_digit(16),
            (b[i * 2 + 1] as char).to_digit(16),
        ) else {
            return Err("APR_API_KEY_HASH must contain only [0-9a-fA-F]");
        };
        *slot = u8::try_from((hi << 4) | lo).unwrap_or(0);
    }
    Ok(out)
}

pub(crate) fn sha256_32(input: &[u8]) -> [u8; 32] {
    use sha2::{Digest, Sha256};
    let mut out = [0u8; 32];
    out.copy_from_slice(&Sha256::digest(input));
    out
}

pub(crate) fn resolve_api_key_hash_from(
    flag_key: Option<&str>,
    env_hash: Option<&str>,
    env_plain: Option<&str>,
) -> Result<Option<[u8; 32]>, &'static str> {
    if let Some(key) = flag_key {
        if key.trim().is_empty() {
            return Err("--api-key must not be empty or whitespace-only");
        }
        return Ok(Some(sha256_32(key.as_bytes())));
    }
    if let Some(hex) = env_hash.filter(|h| !h.is_empty()) {
        return decode_hex_32(hex).map(Some);
    }
    Ok(env_plain
        .filter(|p| !p.is_empty())
        .map(|p| sha256_32(p.as_bytes())))
}

pub(crate) fn resolve_api_key_hash(
    flag_key: Option<&str>,
) -> Result<Option<[u8; 32]>, &'static str> {
    let read_env = |name| match std::env::var(name) {
        Ok(v) => Ok(Some(v)),
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(std::env::VarError::NotUnicode(_)) => Err("API key env var must be valid UTF-8"),
    };
    let (h, p) = (read_env("APR_API_KEY_HASH")?, read_env("APR_API_KEY")?);
    resolve_api_key_hash_from(flag_key, h.as_deref(), p.as_deref())
}

fn check_auth_headers(expected: Option<&[u8; 32]>, auth: Option<&str>, xkey: Option<&str>) -> bool {
    use subtle::ConstantTimeEq;
    let Some(expected) = expected else {
        return true;
    };
    let eq = |k: &str| bool::from(expected.ct_eq(&sha256_32(k.as_bytes())));
    auth.and_then(|v| v.strip_prefix("Bearer ")).is_some_and(eq) || xkey.is_some_and(eq)
}

async fn auth_middleware(
    axum::extract::State(expected): axum::extract::State<std::sync::Arc<Option<[u8; 32]>>>,
    req: axum::extract::Request,
    next: axum::middleware::Next,
) -> axum::response::Response {
    use axum::http::{header, HeaderValue, StatusCode};
    use axum::response::IntoResponse;

    let h = req.headers();
    let auth = h.get(header::AUTHORIZATION).and_then(|v| v.to_str().ok());
    let xkey = h.get("x-api-key").and_then(|v| v.to_str().ok());
    if check_auth_headers(expected.as_ref().as_ref(), auth, xkey) {
        return next.run(req).await;
    }
    let body = axum::Json(serde_json::json!({
        "error": "unauthorized",
        "message": "Missing or invalid Authorization: Bearer <key> or x-api-key: <key> header"
    }));
    let mut resp = (StatusCode::UNAUTHORIZED, body).into_response();
    resp.headers_mut()
        .insert(header::WWW_AUTHENTICATE, HeaderValue::from_static("Bearer"));
    resp
}

pub(crate) fn build_compiled_server_router<F>(
    expected_hash: Option<[u8; 32]>,
    infer: F,
) -> axum::Router
where
    F: Fn(String, usize) -> Result<(String, usize, usize), String> + Send + Sync + 'static,
{
    use axum::{extract::State, middleware, routing, Json, Router};
    use std::sync::Arc;
    type InferFn =
        Arc<dyn Fn(String, usize) -> Result<(String, usize, usize), String> + Send + Sync>;

    async fn health() -> Json<serde_json::Value> {
        Json(serde_json::json!({"status": "ok"}))
    }

    async fn chat_completions(
        State(infer): State<InferFn>,
        Json(body): Json<serde_json::Value>,
    ) -> Json<serde_json::Value> {
        let max_tokens = body
            .get("max_tokens")
            .and_then(serde_json::Value::as_u64)
            .and_then(|v| usize::try_from(v).ok())
            .unwrap_or(128);
        let prompt = body["messages"]
            .as_array()
            .and_then(|m| m.last())
            .and_then(|m| m["content"].as_str())
            .unwrap_or("")
            .to_string();
        match infer(prompt, max_tokens) {
            Ok((text, gen_n, in_n)) => Json(serde_json::json!({
                "choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": "stop", "index": 0}],
                "usage": {"completion_tokens": gen_n, "total_tokens": in_n + gen_n}
            })),
            Err(e) => Json(serde_json::json!({"error": {"message": e, "type": "inference_error"}})),
        }
    }

    let infer_state: InferFn = Arc::new(infer);
    Router::new()
        .route("/health", routing::get(health))
        .route("/v1/chat/completions", routing::post(chat_completions))
        .with_state(infer_state)
        .layer(middleware::from_fn_with_state(
            Arc::new(expected_hash),
            auth_middleware,
        ))
}

pub(crate) fn format_listen_addr(host: &str, port: u16) -> String {
    if host.contains(':') && !(host.starts_with('[') && host.ends_with(']')) {
        format!("[{host}]:{port}")
    } else {
        format!("{host}:{port}")
    }
}

pub(crate) async fn bind_compiled_listener(
    host: &str,
    port: u16,
) -> std::io::Result<tokio::net::TcpListener> {
    tokio::net::TcpListener::bind((host, port)).await
}

pub(crate) async fn serve_compiled_with_shutdown<F, S>(
    host: &str,
    port: u16,
    expected_hash: Option<[u8; 32]>,
    infer: F,
    ready: Option<std::sync::mpsc::Sender<std::net::SocketAddr>>,
    shutdown: S,
) -> std::io::Result<std::net::SocketAddr>
where
    F: Fn(String, usize) -> Result<(String, usize, usize), String> + Send + Sync + 'static,
    S: std::future::Future<Output = ()> + Send + 'static,
{
    let app = build_compiled_server_router(expected_hash, infer);
    let listener = bind_compiled_listener(host, port).await?;
    let bound = listener.local_addr()?;
    let display_addr = format_listen_addr(&bound.ip().to_string(), bound.port());
    eprintln!("[ok] Listening on http://{display_addr}");
    if let Some(tx) = ready {
        let _ = tx.send(bound);
    }
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown)
        .await?;
    Ok(bound)
}
