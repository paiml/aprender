//! HELIX-IDEA-009 — single-key auth for `apr serve`, presented as
//! `Authorization: Bearer <key>` or `x-api-key: <key>`.
//!
//! Contract: `contracts/apr-serve-api-key-auth-v1.yaml`
//! Pattern source: `helix-db/src/helix_gateway/key_verification.rs`
//! (re-implemented; no code lift).
//!
//! Comparison goes through `subtle::ConstantTimeEq` over fixed-length
//! SHA-256 digests so a probing attacker cannot leak the configured key
//! by timing the response.

use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq;

/// Digest held by [`AuthGate::deny_all`]: all zeros, which no SHA-256 preimage
/// is known to produce, so no bearer token matches it.
const DENY_ALL_HASH: [u8; 32] = [0u8; 32];

/// Configured authentication state for an `apr serve` instance.
///
/// `expected_hash == None` means auth is disabled — every request passes.
/// The startup path emits a stderr warning when this happens so operators
/// see the open door at boot.
#[derive(Clone, Debug, Default)]
pub struct AuthGate {
    expected_hash: Option<[u8; 32]>,
}

impl AuthGate {
    /// Construct an explicitly-disabled gate. Test fixtures use this; the
    /// production startup path uses [`Self::from_env`].
    #[must_use]
    pub fn disabled() -> Self {
        Self {
            expected_hash: None,
        }
    }

    /// Construct an enabled gate from a SHA-256 digest of the expected
    /// bearer token. Tests use this to avoid touching env vars.
    #[must_use]
    pub fn from_hash(expected_hash: [u8; 32]) -> Self {
        Self {
            expected_hash: Some(expected_hash),
        }
    }

    /// Construct an enabled gate from a plaintext API key.
    #[must_use]
    pub fn from_plain_key(key: &str) -> Self {
        Self::from_hash(sha256_32(key.as_bytes()))
    }

    /// A gate that is enabled and rejects every request. Fail-closed stand-in
    /// for a configuration that was set but unusable (#5479): the digest is
    /// not reachable from any bearer token.
    #[must_use]
    pub fn deny_all() -> Self {
        Self {
            expected_hash: Some(DENY_ALL_HASH),
        }
    }

    /// Pure core of [`Self::try_from_env`]. An empty value counts as unset.
    /// A non-empty `APR_API_KEY_HASH` must be 64 hex chars, else `Err` — a
    /// plaintext key never papers over a malformed hash.
    ///
    /// # Errors
    ///
    /// Returns the reason when `hash` is set, non-empty and not a SHA-256 hex digest.
    pub fn from_values(hash: Option<&str>, plain: Option<&str>) -> Result<Self, &'static str> {
        if let Some(hex) = hash.filter(|h| !h.is_empty()) {
            return decode_hex_32(hex).map(Self::from_hash);
        }
        match plain.filter(|p| !p.is_empty()) {
            Some(plain) => Ok(Self::from_plain_key(plain)),
            None => Ok(Self::disabled()),
        }
    }

    /// Pure core of [`Self::try_from_config_and_env`]. An explicit `--api-key`
    /// flag overrides `APR_API_KEY_HASH` and `APR_API_KEY`; an empty or
    /// whitespace-only flag (`Some("")`, `Some("   ")`) fails closed rather
    /// than falling open.
    ///
    /// # Errors
    ///
    /// Returns the reason when `flag_key` is `Some(k)` with `k.trim().is_empty()`,
    /// or when `flag_key` is `None` and `env_hash` is set, non-empty, and not a
    /// SHA-256 hex digest.
    pub fn from_flag_and_values(
        flag_key: Option<&str>,
        env_hash: Option<&str>,
        env_plain: Option<&str>,
    ) -> Result<Self, &'static str> {
        if let Some(key) = flag_key {
            if key.trim().is_empty() {
                return Err("--api-key must not be empty or whitespace-only");
            }
            return Ok(Self::from_plain_key(key));
        }
        Self::from_values(env_hash, env_plain)
    }

    /// Validate `--api-key` / `APR_API_KEY_HASH` / `APR_API_KEY` without emitting
    /// the unauthenticated warning, so callers can fail fast before loading weights.
    ///
    /// # Errors
    ///
    /// Same validation errors as [`Self::try_from_config_and_env`].
    pub fn validate_config_and_env(flag_key: Option<&str>) -> Result<(), &'static str> {
        let hash = std::env::var("APR_API_KEY_HASH").ok();
        let plain = std::env::var("APR_API_KEY").ok();
        Self::from_flag_and_values(flag_key, hash.as_deref(), plain.as_deref()).map(|_| ())
    }

    /// Read configuration from `--api-key` (if given) or env
    /// (`APR_API_KEY_HASH` wins over `APR_API_KEY`).
    /// Neither set → disabled with a single stderr warning.
    ///
    /// # Errors
    ///
    /// Refuses to start on an empty `--api-key ""` or a malformed
    /// `APR_API_KEY_HASH` (when `--api-key` is not provided).
    pub fn try_from_config_and_env(flag_key: Option<&str>) -> Result<Self, &'static str> {
        let hash = std::env::var("APR_API_KEY_HASH").ok();
        let plain = std::env::var("APR_API_KEY").ok();
        let gate = Self::from_flag_and_values(flag_key, hash.as_deref(), plain.as_deref())?;
        if !gate.is_enabled() {
            eprintln!(
                "[apr serve] WARNING: no --api-key, APR_API_KEY, or APR_API_KEY_HASH set; HTTP routes are unauthenticated",
            );
        }
        Ok(gate)
    }

    /// [`Self::try_from_config_and_env`] for callers that cannot return an error:
    /// an invalid configuration yields [`Self::deny_all`], never an open gate.
    #[must_use]
    pub fn from_config_and_env(flag_key: Option<&str>) -> Self {
        Self::try_from_config_and_env(flag_key).unwrap_or_else(|reason| {
            eprintln!("[apr serve] {reason}; rejecting all requests (fail closed)");
            Self::deny_all()
        })
    }

    /// Read configuration from env. `APR_API_KEY_HASH` (hex-encoded
    /// SHA-256) wins over `APR_API_KEY` (plaintext, hashed in-process).
    /// Neither set → disabled with a single stderr warning.
    ///
    /// # Errors
    ///
    /// A set, non-empty, malformed `APR_API_KEY_HASH` refuses to start.
    pub fn try_from_env() -> Result<Self, &'static str> {
        Self::try_from_config_and_env(None)
    }

    /// [`Self::try_from_env`] for callers that cannot return an error: a
    /// malformed `APR_API_KEY_HASH` yields [`Self::deny_all`], never an open gate.
    #[must_use]
    pub fn from_env() -> Self {
        Self::from_config_and_env(None)
    }

    /// True iff the gate has a configured hash.
    #[must_use]
    pub fn is_enabled(&self) -> bool {
        self.expected_hash.is_some()
    }

    /// Verify a presented `Authorization` header value.
    ///
    /// Returns `true` iff the gate is disabled OR the header is exactly
    /// `Bearer <key>` and `sha256(key) == expected_hash` (constant-time).
    /// All other shapes — missing header, wrong scheme, empty token —
    /// return `false`.
    #[must_use]
    pub fn check_bearer(&self, header: Option<&str>) -> bool {
        self.check_headers(header, None)
    }

    /// Verify the two header values a client may carry the key in.
    ///
    /// Returns `true` iff the gate is disabled, `authorization` is
    /// `Bearer <key>` matching `expected_hash`, or `x_api_key` is the bare
    /// `<key>` (no scheme prefix) matching `expected_hash`. Either header
    /// alone is enough, so a wrong value in one does not veto a right one
    /// in the other.
    #[must_use]
    pub fn check_headers(&self, authorization: Option<&str>, x_api_key: Option<&str>) -> bool {
        let Some(expected) = self.expected_hash.as_ref() else {
            return true;
        };
        authorization
            .and_then(|value| value.strip_prefix("Bearer "))
            .is_some_and(|token| digest_eq(expected, token))
            || x_api_key.is_some_and(|key| digest_eq(expected, key))
    }
}

fn digest_eq(expected: &[u8; 32], key: &str) -> bool {
    let presented = sha256_32(key.as_bytes());
    bool::from(expected.ct_eq(&presented))
}

fn sha256_32(input: &[u8]) -> [u8; 32] {
    let digest = Sha256::digest(input);
    let mut out = [0u8; 32];
    out.copy_from_slice(&digest);
    out
}

fn decode_hex_32(hex: &str) -> Result<[u8; 32], &'static str> {
    if hex.len() != 64 {
        return Err("APR_API_KEY_HASH must be 64 hex chars (SHA-256)");
    }
    let bytes = hex.as_bytes();
    let mut out = [0u8; 32];
    for (i, slot) in out.iter_mut().enumerate() {
        let hi = hex_digit(bytes[i * 2])?;
        let lo = hex_digit(bytes[i * 2 + 1])?;
        *slot = (hi << 4) | lo;
    }
    Ok(out)
}

fn hex_digit(b: u8) -> Result<u8, &'static str> {
    match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        b'A'..=b'F' => Ok(b - b'A' + 10),
        _ => Err("APR_API_KEY_HASH must contain only [0-9a-fA-F]"),
    }
}

/// Axum middleware closure that rejects unauthenticated requests with
/// `401 Unauthorized` + `WWW-Authenticate: Bearer` and a JSON envelope.
///
/// Wired into the per-router builder via
/// `axum::middleware::from_fn_with_state(Arc::new(gate), apply)`. The
/// gate is shared (Arc) so all routes on a router observe the same
/// configuration.
#[cfg(feature = "inference")]
pub async fn apply(
    axum::extract::State(gate): axum::extract::State<std::sync::Arc<AuthGate>>,
    req: axum::extract::Request,
    next: axum::middleware::Next,
) -> axum::response::Response {
    use axum::http::{header, HeaderValue, StatusCode};
    use axum::response::IntoResponse;

    let headers = req.headers();
    let authorization = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok());
    let x_api_key = headers.get("x-api-key").and_then(|v| v.to_str().ok());

    if gate.check_headers(authorization, x_api_key) {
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

/// Layer the auth gate onto an axum `Router`, independent of the
/// router's own state type. Callsites in each router builder use this
/// to share one implementation. The gate is wrapped in `Arc` once so
/// every route on the router observes the same snapshot, even after
/// post-startup env-var changes.
#[cfg(feature = "inference")]
#[must_use]
pub fn layer<S>(gate: AuthGate, router: axum::Router<S>) -> axum::Router<S>
where
    S: Clone + Send + Sync + 'static,
{
    router.layer(axum::middleware::from_fn_with_state(
        std::sync::Arc::new(gate),
        apply,
    ))
}

/// A router with [`layer`] on every route. Only [`gated`] makes one, and [`serve`], the one way
/// to start a server, takes nothing else.
#[cfg(feature = "inference")]
#[derive(Debug)]
pub struct Gated(axum::Router);

#[cfg(feature = "inference")]
impl Gated {
    /// The router, to ask it without a socket. To serve it, it goes through [`gated`] again.
    pub(crate) fn into_router(self) -> axum::Router {
        self.0
    }
}

/// [`layer`], with the type that says it was applied. A gate with no key set lets every
/// request pass, as before.
#[cfg(feature = "inference")]
#[must_use]
pub fn gated(gate: AuthGate, router: axum::Router) -> Gated {
    Gated(layer(gate, router))
}

/// Answer on `listener` until `shutdown` ends. The one place a router reaches a socket.
///
/// # Errors
/// The socket's error.
#[cfg(feature = "inference")]
pub async fn serve<F>(
    listener: tokio::net::TcpListener,
    app: Gated,
    shutdown: F,
) -> std::io::Result<()>
where
    F: std::future::Future<Output = ()> + Send + 'static,
{
    axum::serve(listener, app.0)
        .with_graceful_shutdown(shutdown)
        .await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disabled_gate_accepts_anything() {
        let g = AuthGate::disabled();
        assert!(g.check_bearer(None));
        assert!(g.check_bearer(Some("Bearer anything")));
        assert!(g.check_bearer(Some("garbage")));
        assert!(g.check_headers(None, None));
        assert!(g.check_headers(Some("garbage"), Some("wrong")));
        assert!(!g.is_enabled());
    }

    #[test]
    fn enabled_gate_rejects_missing_header() {
        let g = AuthGate::from_plain_key("s3cr3t");
        assert!(!g.check_bearer(None));
    }

    #[test]
    fn enabled_gate_rejects_wrong_scheme() {
        let g = AuthGate::from_plain_key("s3cr3t");
        assert!(!g.check_bearer(Some("Basic dXNlcjpwYXNz")));
        assert!(!g.check_bearer(Some("Bearer")));
    }

    #[test]
    fn enabled_gate_accepts_correct_bearer() {
        let g = AuthGate::from_plain_key("s3cr3t");
        assert!(g.check_bearer(Some("Bearer s3cr3t")));
    }

    #[test]
    fn enabled_gate_rejects_wrong_bearer() {
        let g = AuthGate::from_plain_key("s3cr3t");
        assert!(!g.check_bearer(Some("Bearer wrong")));
    }

    #[test]
    fn from_hash_matches_from_plain_key_for_same_secret() {
        let plain = "another-secret";
        let g_plain = AuthGate::from_plain_key(plain);
        let g_hash = AuthGate::from_hash(sha256_32(plain.as_bytes()));
        assert!(g_plain.check_bearer(Some(&format!("Bearer {plain}"))));
        assert!(g_hash.check_bearer(Some(&format!("Bearer {plain}"))));
    }

    #[test]
    fn decode_hex_32_round_trip() {
        let bytes = sha256_32(b"hello");
        let hex: String = bytes.iter().map(|b| format!("{b:02x}")).collect();
        let decoded = decode_hex_32(&hex).unwrap();
        assert_eq!(decoded, bytes);
    }

    #[test]
    fn decode_hex_32_rejects_wrong_length() {
        assert!(decode_hex_32("deadbeef").is_err());
        assert!(decode_hex_32(&"a".repeat(63)).is_err());
        assert!(decode_hex_32(&"a".repeat(65)).is_err());
    }

    #[test]
    fn decode_hex_32_rejects_non_hex_char() {
        let mut bad = "0".repeat(64);
        bad.replace_range(0..1, "Z");
        assert!(decode_hex_32(&bad).is_err());
    }

    // #5479: a bad APR_API_KEY_HASH must never yield an open gate.
    #[test]
    fn from_values_malformed_hash_is_an_error_not_a_disabled_gate() {
        for bad in ["zz", "abc", &"g".repeat(64), &"a".repeat(63), " "] {
            assert!(
                AuthGate::from_values(Some(bad), None).is_err(),
                "malformed hash {bad:?} must be refused"
            );
            assert!(
                AuthGate::from_values(Some(bad), Some("secret")).is_err(),
                "a plaintext key must not paper over malformed hash {bad:?}"
            );
        }
    }

    #[test]
    fn from_values_empty_hash_is_unset_so_the_plain_key_applies() {
        let g = AuthGate::from_values(Some(""), Some("secret")).expect("empty hash is unset");
        assert!(g.is_enabled());
        assert!(g.check_bearer(Some("Bearer secret")));
        assert!(!g.check_bearer(None));
    }

    #[test]
    fn from_values_valid_hash_wins_over_plain_key() {
        let hex = "a".repeat(64);
        let g = AuthGate::from_values(Some(&hex), Some("secret")).expect("valid hash");
        assert!(g.is_enabled());
        assert!(!g.check_bearer(Some("Bearer secret")));
    }

    #[test]
    fn from_values_neither_set_is_disabled() {
        assert!(!AuthGate::from_values(None, None).expect("ok").is_enabled());
        assert!(!AuthGate::from_values(Some(""), Some(""))
            .expect("ok")
            .is_enabled());
    }

    #[test]
    fn from_flag_and_values_cli_flag_overrides_env_and_refuses_empty() {
        let other_hash = "a".repeat(64);
        // Explicit --api-key overrides both env hash (even malformed) and env plain key.
        let g = AuthGate::from_flag_and_values(
            Some("cli-secret"),
            Some(&other_hash),
            Some("env-secret"),
        )
        .expect("explicit flag key succeeds");
        assert!(g.is_enabled());
        assert!(g.check_headers(Some("Bearer cli-secret"), None));
        assert!(g.check_headers(None, Some("cli-secret")));
        assert!(!g.check_headers(Some("Bearer env-secret"), None));
        assert!(!g.check_headers(None, Some("env-secret")));

        let g_over_bad_hash = AuthGate::from_flag_and_values(
            Some("cli-secret"),
            Some("malformed-not-64-hex"),
            Some("env-secret"),
        )
        .expect("explicit --api-key supersedes malformed APR_API_KEY_HASH");
        assert!(g_over_bad_hash.check_headers(None, Some("cli-secret")));

        // ServerConfig Debug must redact plaintext api_key.
        let cfg = super::super::types::ServerConfig {
            api_key: Some("super-secret-flag-key".to_string()),
            ..Default::default()
        };
        let dbg = format!("{cfg:?}");
        assert!(
            dbg.contains("<redacted>"),
            "Debug must show <redacted>: {dbg}"
        );
        assert!(
            !dbg.contains("super-secret-flag-key"),
            "Debug must never leak plaintext api_key: {dbg}"
        );

        // Empty or whitespace-only --api-key fails closed even when env vars are set or absent.
        for bad in ["", "   ", "\t\n"] {
            assert_eq!(
                AuthGate::from_flag_and_values(Some(bad), None, None).unwrap_err(),
                "--api-key must not be empty or whitespace-only"
            );
            assert_eq!(
                AuthGate::from_flag_and_values(Some(bad), Some(&other_hash), Some("env-secret"))
                    .unwrap_err(),
                "--api-key must not be empty or whitespace-only"
            );
            let deny = AuthGate::from_config_and_env(Some(bad));
            assert!(deny.is_enabled());
            assert!(!deny.check_headers(Some("Bearer "), None));
            assert!(!deny.check_headers(None, Some(bad)));
        }

        // None flag falls through to env precedence (hash > plain > disabled).
        let env_only = AuthGate::from_flag_and_values(None, None, Some("env-secret"))
            .expect("env fallback succeeds");
        assert!(env_only.check_headers(None, Some("env-secret")));
        assert!(AuthGate::from_flag_and_values(None, Some("not-hex"), Some("env-secret")).is_err());
    }

    #[test]
    fn deny_all_gate_rejects_every_request() {
        let g = AuthGate::deny_all();
        assert!(g.is_enabled());
        for h in [None, Some("Bearer "), Some("Bearer x"), Some("garbage")] {
            assert!(!g.check_bearer(h));
        }
        assert!(!g.check_headers(None, Some("")));
        assert!(!g.check_headers(None, Some("x")));
    }

    #[test]
    fn x_api_key_header_is_accepted() {
        let g = AuthGate::from_plain_key("s3cr3t");
        assert!(g.check_headers(None, Some("s3cr3t")));
        assert!(g.check_headers(Some("Bearer s3cr3t"), None));
        assert!(g.check_headers(Some("Bearer wrong"), Some("s3cr3t")));
        assert!(!g.check_headers(None, Some("wrong")));
        assert!(!g.check_headers(None, Some("Bearer s3cr3t")));
        assert!(!g.check_headers(None, Some("")));
        assert!(!g.check_headers(None, None));
        assert!(AuthGate::disabled().check_headers(None, None));
    }

    #[cfg(feature = "inference")]
    #[tokio::test]
    async fn middleware_reads_x_api_key_header() {
        use axum::{
            body::{to_bytes, Body},
            extract::Request,
            http::{header, StatusCode},
            routing::get,
        };
        use tower::ServiceExt;

        for (key, expected) in [
            (Some("s3cr3t"), StatusCode::OK),
            (Some("wrong"), StatusCode::UNAUTHORIZED),
            (None, StatusCode::UNAUTHORIZED),
        ] {
            let router = axum::Router::new().route("/", get(|| async { "ok" }));
            let mut req = Request::builder().uri("/");
            if let Some(key) = key {
                req = req.header("x-api-key", key);
            }
            let resp = layer(AuthGate::from_plain_key("s3cr3t"), router)
                .oneshot(req.body(Body::empty()).expect("request"))
                .await
                .expect("response");
            assert_eq!(resp.status(), expected, "x-api-key: {key:?}");
            if expected == StatusCode::UNAUTHORIZED {
                assert_eq!(
                    resp.headers()
                        .get(header::WWW_AUTHENTICATE)
                        .and_then(|v| v.to_str().ok()),
                    Some("Bearer"),
                    "401 must include WWW-Authenticate: Bearer for x-api-key={key:?}",
                );
                let bytes = to_bytes(resp.into_body(), 64 * 1024).await.expect("body");
                let json: serde_json::Value = serde_json::from_slice(&bytes).expect("json");
                assert_eq!(
                    json["error"].as_str(),
                    Some("unauthorized"),
                    "401 JSON envelope must carry error=unauthorized for x-api-key={key:?}",
                );
                assert!(
                    json["message"].as_str().is_some_and(|m| !m.is_empty()),
                    "401 JSON envelope must carry non-empty message for x-api-key={key:?}",
                );
            }
        }
    }

    #[cfg(feature = "inference")]
    #[tokio::test]
    async fn server_config_api_key_enforces_auth_on_safetensors_router() {
        use axum::{body::Body, extract::Request, http::StatusCode};
        use tower::ServiceExt;

        let cfg = super::super::types::ServerConfig {
            api_key: Some("flag-secret".to_string()),
            ..Default::default()
        };
        let state = super::super::safetensors::SafeTensorsState {
            transformer: None,
            tokenizer_info: None,
            model_path: "model.safetensors".to_string(),
        };
        let app = super::super::safetensors::gated_safetensors_app(
            serde_json::json!({"count": 0}),
            false,
            state,
            "model".to_string(),
            &cfg,
        )
        .expect("flag key builds gated safetensors router")
        .into_router();

        for (hdr, val, expected) in [
            (None, "", StatusCode::UNAUTHORIZED),
            (Some("x-api-key"), "wrong", StatusCode::UNAUTHORIZED),
            (Some("x-api-key"), "flag-secret", StatusCode::OK),
            (Some("authorization"), "Bearer flag-secret", StatusCode::OK),
        ] {
            let mut req = Request::builder().uri("/health");
            if let Some(h) = hdr {
                req = req.header(h, val);
            }
            let resp = app
                .clone()
                .oneshot(req.body(Body::empty()).expect("request"))
                .await
                .expect("response");
            assert_eq!(resp.status(), expected, "header={hdr:?} val={val:?}");
        }

        // Refusal path: empty and whitespace-only config.api_key fail closed on SafeTensors startup.
        for bad in ["", "   ", "\t\n"] {
            let bad_cfg = super::super::types::ServerConfig {
                api_key: Some(bad.to_string()),
                ..Default::default()
            };
            let bad_state = super::super::safetensors::SafeTensorsState {
                transformer: None,
                tokenizer_info: None,
                model_path: "model.safetensors".to_string(),
            };
            assert!(
                super::super::safetensors::gated_safetensors_app(
                    serde_json::json!({"count": 0}),
                    false,
                    bad_state,
                    "model".to_string(),
                    &bad_cfg,
                )
                .is_err(),
                "gated_safetensors_app must refuse bad api_key={bad:?}"
            );
        }
    }
}
