//! Falsifiers for aprender#2376 findings 7 and 8 — what the server TELLS a client
//! must match what the server DOES.
//!
//! Both are black-box: every assertion is something a client can observe from
//! outside with curl. Nothing here inspects a handler or counts a function call.
//!
//! - Finding 8 (route drift): the surface a client is told about must be exactly
//!   the surface that answers. Probed across every `RouterConfig`, in both
//!   directions — advertised ⇒ mounted, and unadvertised ⇒ absent.
//! - Finding 7 (error-body shape): no error may leave this server as `text/plain`,
//!   and none may name something a client cannot act on (a serde cursor position,
//!   a Rust constructor).

use axum::{
    body::Body,
    http::{Request, StatusCode},
};
use tower::util::ServiceExt;

use crate::api::{
    advertised_routes, advertised_routes_for, create_router_with_config, AppState,
    RouteCapabilities, RouterConfig,
};

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

/// Every `RouterConfig` a client can be served by. `cors` does not gate a route,
/// so varying it here would only slow the probe down.
fn all_configs() -> Vec<RouterConfig> {
    let mut configs = Vec::new();
    for openai_api in [true, false] {
        for metrics in [true, false] {
            configs.push(RouterConfig {
                openai_api,
                cors: true,
                metrics,
            });
        }
    }
    configs
}

fn router(config: &RouterConfig) -> axum::Router {
    create_router_with_config(AppState::with_cache(10), config.clone())
}

async fn body_string(response: axum::response::Response) -> String {
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("read body");
    String::from_utf8_lossy(&bytes).into_owned()
}

/// Dispatch one request against a fresh router built from `config`.
async fn probe(
    config: &RouterConfig,
    method: &str,
    path: &str,
    content_type: Option<&str>,
    body: &str,
) -> (StatusCode, Option<String>, String) {
    let mut request = Request::builder().method(method).uri(path);
    if let Some(content_type) = content_type {
        request = request.header("content-type", content_type);
    }
    let response = router(config)
        .oneshot(
            request
                .body(Body::from(body.to_string()))
                .expect("build request"),
        )
        .await
        .expect("dispatch");
    let status = response.status();
    let content_type = response
        .headers()
        .get(axum::http::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    (status, content_type, body_string(response).await)
}

/// The routes named in the live 404 body — i.e. what a client is actually told.
async fn advertised_over_http(config: &RouterConfig) -> Vec<String> {
    let (status, _, body) = probe(config, "GET", "/no/such/route", None, "").await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    let parsed: serde_json::Value = serde_json::from_str(&body).expect("json 404 body");
    parsed["routes"]
        .as_array()
        .expect("routes array in 404 body")
        .iter()
        .map(|r| r.as_str().unwrap_or_default().to_string())
        .collect()
}

/// Axum path params are placeholders; substitute something concrete to probe.
fn concrete(path: &str) -> String {
    path.replace(":request_id", "not-a-uuid")
}

// ---------------------------------------------------------------------------
// Finding 8: the advertised surface IS the mounted surface
// ---------------------------------------------------------------------------

/// Every route the server advertises must answer, under every configuration.
///
/// The 0.63.0+#2449 tree passes this for the default config and FAILS it for
/// `--no-metrics`: the 404 body advertised `GET /metrics`, `GET /metrics/dispatch`
/// and `POST /metrics/dispatch/reset` while the router had unmounted all three.
#[tokio::test]
async fn advertised_routes_answer_under_every_config() {
    for config in all_configs() {
        for route in advertised_over_http(&config).await {
            let (method, path) = route.split_once(' ').expect("METHOD /path");
            let (status, _, _) = probe(
                &config,
                method,
                &concrete(path),
                Some("application/json"),
                "{}",
            )
            .await;
            assert_ne!(
                status,
                StatusCode::NOT_FOUND,
                "openai_api={} metrics={}: `{route}` is advertised to clients but does not answer",
                config.openai_api,
                config.metrics,
            );
        }
    }
}

/// The other direction: a route the server does NOT advertise must not answer.
///
/// Without this, "advertise everything" would pass the test above. The candidate
/// universe is every route any configuration mounts, so a route silently dropped
/// from one config's list while still being mounted is caught here.
#[tokio::test]
async fn unadvertised_routes_do_not_answer() {
    let universe: std::collections::BTreeSet<String> = all_configs()
        .iter()
        // #3991: the universe is every route ANY state can mount, so a route gated on
        // a capability this fixture lacks is still probed — and must then 404.
        .flat_map(|config| advertised_routes_for(config, RouteCapabilities::all()))
        .collect();

    for config in all_configs() {
        let advertised: std::collections::BTreeSet<String> =
            advertised_over_http(&config).await.into_iter().collect();

        for route in &universe {
            if advertised.contains(route) {
                continue;
            }
            let (method, path) = route.split_once(' ').expect("METHOD /path");
            let (status, _, _) = probe(
                &config,
                method,
                &concrete(path),
                Some("application/json"),
                "{}",
            )
            .await;
            assert_eq!(
                status,
                StatusCode::NOT_FOUND,
                "openai_api={} metrics={}: `{route}` answers but is advertised to nobody",
                config.openai_api,
                config.metrics,
            );
        }
    }
}

/// The specific regression: `--no-metrics` must not leave telemetry endpoints in
/// the list a client is handed.
#[tokio::test]
async fn no_metrics_stops_advertising_metrics() {
    let config = RouterConfig {
        openai_api: true,
        cors: true,
        metrics: false,
    };
    let advertised = advertised_over_http(&config).await;
    assert!(
        !advertised.iter().any(|r| r == "GET /metrics"),
        "a server that unmounted /metrics must not advertise it: {advertised:?}"
    );

    // And the baseline: with metrics on, it IS advertised — so the assertion above
    // cannot be satisfied by never advertising anything.
    let config = RouterConfig {
        metrics: true,
        ..config
    };
    let advertised = advertised_over_http(&config).await;
    assert!(
        advertised.iter().any(|r| r == "GET /metrics"),
        "a server serving /metrics must advertise it: {advertised:?}"
    );
}

/// `advertised_routes` is what the CLI banner prints. It must agree with the list
/// the running server hands out, or the banner is a second, independent claim.
#[tokio::test]
async fn banner_source_agrees_with_live_server() {
    for config in all_configs() {
        assert_eq!(
            advertised_routes(&config, &AppState::with_cache(10)),
            advertised_over_http(&config).await,
            "openai_api={} metrics={}: the banner list and the 404 list disagree",
            config.openai_api,
            config.metrics,
        );
    }
}

// ---------------------------------------------------------------------------
// Finding 7: every error is a JSON envelope, and leaks nothing
// ---------------------------------------------------------------------------

/// Requests that every body-taking route rejects, one way or another.
const MALFORMED: &[(&str, Option<&str>, &str)] = &[
    // Unparseable JSON -> axum JsonSyntaxError (400)
    ("POST", Some("application/json"), "{not json"),
    // Truncated JSON -> axum JsonSyntaxError (400)
    ("POST", Some("application/json"), "{\"model\":"),
    // No Content-Type -> axum MissingJsonContentType (415)
    ("POST", None, "{\"prompt\":\"hi\",\"max_tokens\":2}"),
    // Wrong field types -> axum JsonDataError (422)
    (
        "POST",
        Some("application/json"),
        "{\"prompt\":[1,2,3],\"max_tokens\":\"lots\"}",
    ),
];

const BODY_ROUTES: &[&str] = &[
    "/generate",
    "/tokenize",
    "/batch/generate",
    "/batch/tokenize",
    "/stream/generate",
    "/realize/embed",
    "/v1/completions",
    "/v1/chat/completions",
    "/v1/predict",
    "/api/generate",
];

/// No error response may reach a client as anything but JSON.
///
/// 0.63.0 answered 400 and 415 with `text/plain; charset=utf-8` on every route
/// here; only 422 was enveloped.
#[tokio::test]
async fn every_error_body_is_json() {
    let config = RouterConfig::default();
    for path in BODY_ROUTES {
        for (method, content_type, body) in MALFORMED {
            let (status, response_type, response_body) =
                probe(&config, method, path, *content_type, body).await;
            if status.is_success() {
                continue;
            }
            let response_type = response_type.unwrap_or_default();
            assert!(
                response_type.starts_with("application/json"),
                "{method} {path} answered {status} as `{response_type}`, not JSON: {response_body}"
            );
            let parsed: serde_json::Value = serde_json::from_str(&response_body)
                .unwrap_or_else(|e| panic!("{method} {path} {status}: body is not JSON ({e}): {response_body}"));
            assert!(
                parsed.get("error").is_some(),
                "{method} {path} {status}: JSON error body must carry an `error` field: {response_body}"
            );
        }
    }
}

/// No error response may hand a client our internals: the serde parser's cursor,
/// a Rust type or constructor, or a source path.
#[tokio::test]
async fn no_error_body_leaks_internals() {
    // Substrings a client must never receive. Each was observed in 0.63.0.
    const LEAKS: &[&str] = &[
        "at line 1 column",   // "key must be a string at line 1 column 2"
        "EOF while parsing",  // serde's own diagnostic
        "AppState",           // a Rust type no HTTP client can construct
        "::demo()",           // ...and the constructor it was told to call
        ".rs:",               // any source location
    ];

    let config = RouterConfig::default();
    let mut cases: Vec<(&str, &str, Option<&str>, &str)> = Vec::new();
    for path in BODY_ROUTES {
        for (method, content_type, body) in MALFORMED {
            cases.push((method, path, *content_type, body));
        }
    }
    // The 503 from an APR-less server, which told clients to "Use AppState::demo()".
    cases.push((
        "POST",
        "/v1/predict",
        Some("application/json"),
        "{\"features\":[1.0,2.0]}",
    ));

    for (method, path, content_type, body) in cases {
        let (status, _, response_body) = probe(&config, method, path, content_type, body).await;
        if status.is_success() {
            continue;
        }
        for leak in LEAKS {
            assert!(
                !response_body.contains(leak),
                "{method} {path} {status} leaked `{leak}` to the client: {response_body}"
            );
        }
    }
}

/// The envelope must not become a shredder: a handler's own diagnostic — which is
/// already JSON and is the whole value of a 400 — has to survive verbatim.
///
/// This is what separates "envelope what axum rejected" from "replace every error
/// with a generic string".
#[tokio::test]
async fn handler_diagnostics_survive_the_envelope() {
    let (status, content_type, body) = probe(
        &RouterConfig::default(),
        "POST",
        "/v1/predict",
        Some("application/json"),
        "{\"features\":[]}",
    )
    .await;

    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(
        content_type
            .unwrap_or_default()
            .starts_with("application/json"),
        "handler errors are JSON too"
    );
    assert!(
        body.contains("features"),
        "the caller must still be told WHICH field they got wrong, got: {body}"
    );

    // A second, differently-worded handler error: two distinct diagnostics must
    // stay distinct. A middleware that flattened both to one generic string would
    // satisfy either assertion alone but not this comparison.
    let (other_status, _, other_body) = probe(
        &RouterConfig::default(),
        "POST",
        "/v1/predict",
        Some("application/json"),
        "{\"features\":[1.0,2.0]}",
    )
    .await;
    assert_ne!(
        (status, body.clone()),
        (other_status, other_body.clone()),
        "two different rejections must not collapse to one message: {body}"
    );
}

/// A 404 is an error status too, and its body carries the route list — the
/// envelope must not eat it.
#[tokio::test]
async fn route_list_survives_the_envelope() {
    let config = RouterConfig::default();
    let (status, content_type, body) = probe(&config, "GET", "/no/such/route", None, "").await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert!(
        content_type.unwrap_or_default().starts_with("application/json"),
        "404 must stay JSON"
    );
    let parsed: serde_json::Value = serde_json::from_str(&body).expect("json 404 body");
    assert!(
        !parsed["routes"]
            .as_array()
            .expect("routes array")
            .is_empty(),
        "the 404 must still list the routes it promises: {body}"
    );
}

/// Every route this router mounts must come from `route_table`.
///
/// `unadvertised_routes_do_not_answer` above builds its candidate universe by
/// unioning the ADVERTISED lists. That was structurally unable to catch the
/// defect it was written for: `/api/tags`, `/api/show` and `/api/version` were
/// mounted, named in no list, and so never entered the universe and were never
/// probed. Its doc comment claims the universe is "every route any configuration
/// mounts"; the code says advertises, and those differed by exactly three routes.
///
/// Folding the index and the mount into one table closed that gap by
/// construction — advertised and mounted are now the same list, because the
/// mount loop consumes the table the index was built from. This test is the
/// REINTRODUCTION guard: a hand-written `.route("/path", ...)` would restore the
/// two-copy pattern and silently reopen the hole, since such a route is once
/// again mounted and advertised to nobody.
///
/// Source-level because axum exposes no way to enumerate a `Router`'s paths.
fn raw_str_end(b: &[u8], i: usize) -> Option<usize> {
    let mut k = i + usize::from(b.get(i..i + 2) == Some(b"br"));
    if b.get(k) != Some(&b'r') { return None; }
    k += 1;
    let h = b[k..].iter().take_while(|&&c| c == b'#').count();
    if b.get(k + h) != Some(&b'"') { return None; }
    let mut j = k + h + 1;
    while j + h < b.len() {
        if b[j] == b'"' && b[j + 1..=j + h].iter().all(|&c| c == b'#') {
            return Some(j + 1 + h);
        }
        j += 1;
    }
    Some(b.len())
}

fn str_or_char_end(b: &[u8], i: usize) -> Option<usize> {
    if b[i] == b'"' || b[i..].starts_with(b"b\"") {
        let mut j = i + 1 + usize::from(b[i] == b'b');
        while j < b.len() && b[j] != b'"' {
            j += 1 + usize::from(b[j] == b'\\');
        }
        return Some((j + 1).min(b.len()));
    }
    if b[i] != b'\'' { return None; }
    if b.get(i + 1) == Some(&b'\\') {
        let off = b.get(i + 3..b.len().min(i + 16))?.iter().position(|&c| c == b'\'')?;
        return Some(i + 4 + off);
    }
    let ch = std::str::from_utf8(b.get(i + 1..)?).ok()?.chars().next()?;
    let end = i + 1 + ch.len_utf8();
    (ch != '\'' && b.get(end) == Some(&b'\'')).then_some(end + 1)
}

fn block_comment_end(b: &[u8], i: usize) -> usize {
    let (mut j, mut d) = (i + 2, 1usize);
    while j + 1 < b.len() && d > 0 {
        if b[j..].starts_with(b"/*") { d += 1; j += 2; } else if b[j..].starts_with(b"*/") { d -= 1; j += 2; } else { j += 1; }
    }
    if d == 0 { j } else { b.len() }
}
fn lex_end(b: &[u8], i: usize) -> Option<(usize, bool)> {
    if b[i..].starts_with(b"//") {
        return Some((i + b[i..].iter().position(|&c| c == b'\n').unwrap_or(b.len() - i), true));
    }
    if b[i..].starts_with(b"/*") {
        return Some((block_comment_end(b, i), true));
    }
    raw_str_end(b, i).or_else(|| str_or_char_end(b, i)).map(|n| (n, false))
}
fn skip_ws(b: &[u8], mut j: usize) -> usize {
    while j < b.len() { if b[j].is_ascii_whitespace() { j += 1; } else if let Some((n, true)) = lex_end(b, j) { j = n; } else { break; } }
    j
}
fn skip_balanced(b: &[u8], mut j: usize, open: u8, close: u8, mut depth: usize) -> usize {
    while j < b.len() {
        if let Some((next, _)) = lex_end(b, j) { j = next; continue; }
        if b[j] == close && depth == 1 { return j + 1; }
        depth = depth + usize::from(b[j] == open) - usize::from(b[j] == close && depth > 0);
        j += 1;
    }
    b.len()
}
fn compact_no_comments(src: &str) -> String {
    let (b, mut out, mut i) = (src.as_bytes(), String::with_capacity(src.len()), 0);
    while i < b.len() {
        if let Some((n, is_c)) = lex_end(b, i) { if !is_c { out.push_str(&src[i..n]); } i = n; }
        else if let Some(ch) = src[i..].chars().next() { if !ch.is_whitespace() { out.push(ch); } i += ch.len_utf8(); }
    }
    out
}
fn cfg_allows_comma(b: &[u8], j: usize) -> bool {
    let mut k = skip_ws(b, j);
    while b.get(k..k + 2) == Some(b"#[") { k = skip_ws(b, skip_balanced(b, k + 2, b'[', b']', 1)); }
    let head = std::str::from_utf8(&b[k..b.len().min(k + 96)]).unwrap_or("").split(&[':', '=', ',', ';', '{'][..]).next().unwrap_or("");
    !head.split(|c: char| !c.is_ascii_alphanumeric() && c != '_').any(|w| matches!(w, "fn" | "mod" | "struct" | "enum" | "trait" | "impl" | "const" | "static" | "type" | "use"))
}
fn cfg_step(ch: u8, comma: bool, brace: &mut usize, other: &mut usize) -> Option<usize> {
    match ch {
        b'(' | b'[' => *other += 1,
        b')' | b']' if *other == 0 => return Some(0),
        b')' | b']' => *other -= 1,
        b'{' => *brace += 1,
        b'}' if *brace == 0 => return Some(0),
        b'}' => { *brace -= 1; if *brace == 0 && *other == 0 { return Some(1); } }
        b';' if *brace == 0 && *other == 0 => return Some(1),
        b',' if comma && *brace == 0 && *other == 0 => return Some(1),
        _ => {}
    }
    None
}
fn skip_cfg_item(b: &[u8], mut j: usize) -> usize {
    let (comma, mut brace, mut other) = (cfg_allows_comma(b, j), 0usize, 0usize);
    while j < b.len() {
        if let Some((n, _)) = lex_end(b, j) { j = n; continue; }
        if let Some(off) = cfg_step(b[j], comma, &mut brace, &mut other) { return j + off; }
        j += 1;
    }
    b.len()
}
fn next_top_comma(b: &[u8], mut i: usize) -> Option<usize> {
    let mut d = 0usize;
    while i < b.len() {
        if let Some((n, _)) = lex_end(b, i) { i = n; continue; }
        if b[i] == b'(' { d += 1; } else if b[i] == b')' { d = d.saturating_sub(1); } else if b[i] == b',' && d == 0 { return Some(i); }
        i += 1;
    }
    None
}
fn is_test_cfg(s: &str) -> bool {
    if s == "test" { return true; }
    let Some(mut rest) = s.strip_prefix("all(").and_then(|r| r.strip_suffix(')')) else { return false; };
    while let Some(c) = next_top_comma(rest.as_bytes(), 0) { if is_test_cfg(&rest[..c]) { return true; } rest = &rest[c + 1..]; }
    is_test_cfg(rest)
}

fn strip_non_prod(src: &str) -> String {
    let (b, mut out, mut i) = (src.as_bytes(), String::with_capacity(src.len()), 0);
    while i < b.len() {
        if let Some((next, is_comment)) = lex_end(b, i) {
            if is_comment { out.push(' '); } else { out.push_str(&src[i..next]); }
            i = next;
        } else if b[i..].starts_with(b"#[") {
            let end = skip_balanced(b, i + 2, b'[', b']', 1);
            let compact = compact_no_comments(&src[i + 2..end.saturating_sub(1)]);
            if compact.strip_prefix("cfg(").and_then(|r| r.strip_suffix(')')).is_some_and(is_test_cfg) {
                out.push(' ');
                i = skip_cfg_item(b, end);
            } else {
                out.push_str(&src[i..end]);
                i = end;
            }
        } else if let Some(ch) = src[i..].chars().next() {
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

fn is_table_at(b: &[u8], j: usize, limit: usize) -> bool {
    let id = |c: &u8| c.is_ascii_alphanumeric() || *c == b'_';
    b[j..limit].starts_with(b"table") && !b.get(j.wrapping_sub(1)).is_some_and(id) && !b.get(j + 5).is_some_and(id)
}
fn let_pat_has_table(prod: &str, mut j: usize, limit: usize) -> bool {
    let (b, mut d) = (prod.as_bytes(), 0usize);
    while j < limit {
        if let Some((n, _)) = lex_end(b, j) { j = n; continue; }
        match b[j] {
            b'(' | b'[' | b'{' | b'<' => d += 1,
            b')' | b']' | b'}' => d = d.saturating_sub(1),
            b'>' if b.get(j.wrapping_sub(1)) != Some(&b'-') => d = d.saturating_sub(1),
            b'=' | b';' if d == 0 => return false,
            b't' if is_table_at(b, j, limit) => return true,
            _ => {}
        }
        j += 1;
    }
    false
}
fn update_table_bind(prod: &str, j: usize, e: usize, limit: usize, d: usize, bind: &mut Option<usize>) -> usize {
    let b = prod.as_bytes();
    let t: String = prod[e..limit].chars().filter(|c| !c.is_whitespace()).take(18).collect();
    match &b[j..e] {
        b"fn" => *bind = None,
        b"let" if t.starts_with("table=") => {
            *bind = t.starts_with("table=route_table(").then_some(d);
            return prod[e..limit].find('=').map_or(e, |p| e + p + 1);
        }
        b"let" if let_pat_has_table(prod, e, limit) => *bind = None,
        b"table" if !matches!(b.get(j.wrapping_sub(1)), Some(b'.' | b':')) && (t.starts_with('.') || (t.starts_with('=') && !t.starts_with("=="))) => *bind = None,
        _ => {}
    }
    e
}

fn has_canonical_table_binding(prod: &str, limit: usize) -> bool {
    let (b, mut d, mut bind, mut j) = (prod.as_bytes(), 0usize, None, 0usize);
    let id = |c: u8| c.is_ascii_alphanumeric() || c == b'_';
    while j < limit {
        if let Some((n, _)) = lex_end(b, j) { j = n; continue; }
        if b[j] == b'{' { d += 1; } else if b[j] == b'}' { d = d.saturating_sub(1); if bind.is_some_and(|bd| d < bd) { bind = None; } }
        else if id(b[j]) && !b.get(j.wrapping_sub(1)).is_some_and(|&p| id(p)) {
            let e = j + b[j..].iter().take_while(|&&x| id(x)).count();
            j = update_table_bind(prod, j, e, limit, d, &mut bind); continue;
        }
        j += 1;
    }
    bind.is_some()
}

fn skip_table_fold(src: &str, i: usize, fold_seen: &mut bool) -> Option<usize> {
    let b = src.as_bytes();
    let ident = |&c: &u8| c.is_ascii_alphanumeric() || c == b'_';
    if *fold_seen || !b[i..].starts_with(b"for") || b.get(i.wrapping_sub(1)).is_some_and(ident) || b.get(i + 3).is_some_and(ident) {
        return None;
    }
    let close = skip_balanced(b, src[i..].find('{')? + i + 1, b'{', b'}', 1);
    let compact: String = src[i..close].chars().filter(|c| !c.is_whitespace()).collect();
    let ok = matches!(compact.as_str(), "for(_,path,handler)intable{router=router.route(path,handler);}" | "for(_,path,handler)intable{router=router.route(path,handler,);}");
    (ok && has_canonical_table_binding(src, i)).then(|| { *fold_seen = true; close })
}

fn first_arg_end(b: &[u8], mut j: usize) -> usize {
    let mut depth = 0usize;
    while j < b.len() {
        if let Some((next, _)) = lex_end(b, j) { j = next; continue; }
        if matches!(b[j], b'(' | b'[' | b'{') { depth += 1; }
        else if depth > 0 && matches!(b[j], b')' | b']' | b'}') { depth -= 1; }
        else if depth == 0 && matches!(b[j], b',' | b')') { return j; }
        j += 1;
    }
    b.len()
}

fn mount_call_parts(prod: &str, i: usize) -> Option<(&str, &str, usize)> {
    let b = prod.as_bytes();
    let sep = if b[i] == b'.' && b.get(i.wrapping_sub(1)) != Some(&b'.') { 1 } else if b[i..].starts_with(b"::") && b.get(i.wrapping_sub(1)) != Some(&b':') { 2 } else { return None; };
    let m = skip_ws(b, i + sep);
    let m_end = m + b[m..].iter().take_while(|&&c| c.is_ascii_alphanumeric() || c == b'_').count();
    let method = &prod[m..m_end];
    if !matches!(method, "route" | "route_service" | "nest" | "nest_service" | "merge") { return None; }
    let mut k = skip_ws(b, m_end);
    let lt = b[k..].starts_with(b"::").then(|| skip_ws(b, k + 2)).filter(|&x| b.get(x) == Some(&b'<'));
    if let Some(lt) = lt { k = skip_ws(b, skip_balanced(b, lt + 1, b'<', b'>', 1)); }
    (b.get(k) == Some(&b'(')).then(|| (&prod[i..i + sep], method, skip_ws(b, k + 1)))
}
fn check_route_call(prod: &str, i: usize, hand_mounted: &[&str]) -> Option<Result<(usize, String), String>> {
    let (sep, method, a) = mount_call_parts(prod, i)?;
    let b = prod.as_bytes();
    let expr = prod[a..first_arg_end(b, a)].trim();
    if sep == "::" || method != "route" { return Some(Err(format!("untracked router mount `{sep}{method}({expr}, ...)` bypasses route_table()"))); }
    if b.get(a) != Some(&b'"') { return Some(Err(format!("non-literal `.route({expr}, ...)` bypasses route_table()"))); }
    let end = lex_end(b, a).map_or(b.len(), |(n, _)| n);
    let path = &prod[a + 1..end.saturating_sub(1)];
    if !hand_mounted.contains(&path) {
        return Some(Err(format!("`{path}` mounted directly outside route_table()")));
    }
    Some(Ok((end, path.to_string())))
}

/// Audit `router.rs` production source so every `.route(...)` comes from
/// `route_table()` or an explicit `hand_mounted` string literal allowlist.
fn audit_router_mounts(src: &str, hand_mounted: &[&str]) -> Result<Vec<String>, String> {
    let prod = strip_non_prod(src);
    let (b, mut literal_mounts, mut fold_seen, mut i) = (prod.as_bytes(), Vec::new(), false, 0);
    while i < b.len() {
        if let Some(next) = lex_end(b, i).map(|(n, _)| n).or_else(|| skip_table_fold(&prod, i, &mut fold_seen)) {
            i = next;
        } else if let Some(res) = check_route_call(&prod, i, hand_mounted) {
            let (next, path) = res?;
            literal_mounts.push(path);
            i = next;
        } else {
            i += 1;
        }
    }
    Ok(literal_mounts)
}
fn api_sources() -> &'static [(&'static str, &'static str)] {
    &[("mod.rs", include_str!("../mod.rs")), ("mod_app_state_gpu.rs", include_str!("../mod_app_state_gpu.rs")), ("mod_app_state_new.rs", include_str!("../mod_app_state_new.rs")), ("mod_app_state_qwen35.rs", include_str!("../mod_app_state_qwen35.rs")), ("mod_app_state_embedding.rs", include_str!("../mod_app_state_embedding.rs")), ("mod_create_demo.rs", include_str!("../mod_create_demo.rs")), ("router.rs", include_str!("../router.rs")), ("dispatch_metrics.rs", include_str!("../dispatch_metrics.rs"))]
}
fn audit_api_sources(sources: &[(&str, &str)], hand_mounted: &[&str]) -> Result<Vec<String>, String> {
    sources.iter().try_fold(Vec::new(), |mut acc, &(f, s)| { acc.extend(audit_router_mounts(s, if f == "router.rs" { hand_mounted } else { &[] }).map_err(|e| format!("{f}: {e}"))?); Ok(acc) })
}

#[test]
fn every_mounted_route_comes_from_the_route_table() {
    let src = include_str!("../router.rs");

    // `GET /` is mounted by hand and advertised by hand: its body IS the index
    // derived from the table, so it cannot be a row of the table it prints.
    const HAND_MOUNTED: &[&str] = &["/"];

    // Vacuity control FIRST: prove we are reading the real router with a real
    // table before concluding anything from an absence. Rows look like
    // `("GET", "/health", get(handler))`.
    let table_rows = ["(\"GET\", \"/", "(\"POST\", \"/"]
        .iter()
        .map(|pat| src.matches(pat).count())
        .sum::<usize>();
    assert!(
        table_rows > 30,
        "found only {table_rows} route-table rows — this test is parsing the wrong \
         thing, or the table was dismantled. Fix the parser, not this number."
    );

    let literal_mounts = audit_api_sources(api_sources(), HAND_MOUNTED).unwrap_or_else(|e| panic!("{e}"));

    // And the hand-mounted allowlist must not rot: `/` really is still mounted.
    assert!(
        literal_mounts.iter().any(|p| p == "/"),
        "`GET /` is no longer mounted directly; the allowlist is stale: {literal_mounts:?}"
    );
}

#[test]
fn non_literal_and_cfg_test_mount_guards() {
    for (src, needle) in [
        ("const MUTANT_PATH: &str = \"/s\"; fn p(r: R) { r.route(MUTANT_PATH, get(h)); }", "MUTANT_PATH"),
        ("fn p(r: R) { r.route (\n    MUTANT_PATH,\n    get(h),\n); }", "MUTANT_PATH"),
        ("fn p(r: R) { r.route(\"/unlisted\", get(h)); }", "/unlisted"),
        ("#[cfg(test)]\nmod t { fn f() { R::new().route(TEST_CONST, post(h)); } }\nfn p(r: R) { r.route(MUTANT_PATH, get(h)); }", "MUTANT_PATH"),
        ("fn p(r: R) { r./*c*/route(\"/x\", get(h)); }", "route"), ("fn p(r: R) { r.\n route(\"/x\", get(h)); }", "route"),
        ("fn p(r: R) { Router::route(r, \"/x\", get(h)); }", "route"), ("fn p(r: R) { Router::/*c*/nest(\"/x\", s); }", "nest"),
        ("fn p(r: R) { r.route_service(\"/x\", s); }", "route_service"), ("fn p(r: R) { r.nest(\"/x\", s); }", "nest"),
        ("fn p(r: R) { r./*c*/nest_service(\"/x\", s); }", "nest_service"), ("fn p(r: R) { r.merge::<R>(other); }", "merge"),
        ("#[cfg(test)] mod t { /* /* */ { */ }\nfn p(r: R) { r.route(\"/x\", get(h)); }", "/x"),
        ("struct S { #[cfg(test)] f: u8 }\nfn p(r: R) { r.route(\"/x\", get(h)); }", "/x"), ("struct S { #[cfg(test)] f: u8, g: u8 }\nfn p(r: R) { r.route(\"/x\", get(h)); }", "/x"),
        ("fn f() { let _ = match x { #[cfg(test)] 1 => 2, _ => 3 }; r.route(\"/x\", get(h)); }", "/x"), ("#[cfg(all(feature = \"x\", test_only))]\nfn p(r: R) { r.route(\"/x\", get(h)); }", "/x"),
        ("fn p(mut router: R) { let table = vec![(\"GET\", \"/x\", get(h))]; for (_, path, handler) in table { router = router.route(path, handler); } }", "route_table"),
        ("fn p(mut router: R) { let table = route_table(&c, caps); let table = vec![]; for (_, path, handler) in table { router = router.route(path, handler); } }", "route_table"),
        ("fn p(mut router: R) { let table = route_table(&c, caps); let table: Vec<_> = vec![]; for (_, path, handler) in table { router = router.route(path, handler); } }", "route_table"), ("fn p(mut router: R) { let table = route_table(&c, caps); let (table,) = (vec![],); for (_, path, handler) in table { router = router.route(path, handler); } }", "route_table"),
        ("fn p(r: R) { r.route:: <R>(\"/x\", get(h)); }", "route"), ("fn p(r: R) { r.merge::/*c*/<R>(other); }", "merge"),
        ("fn p(mut router: R) { let table = route_table(&c, caps); for (_, path, handler) in table { router = router.route(path, handler); } for (_, path, handler) in table { router = router.route(path, handler); } }", "path"),
    ] {
        let err = audit_router_mounts(src, &["/"]).expect_err("mutant mount must fail");
        assert!(err.contains(needle), "missing `{needle}` in `{err}`");
    }
    let ok_src = "fn p(mut router: R) { let table = route_table(&c, caps); router = router.route(\"/\", get(h)).route_layer(m); for (_, path, handler) in table { router = router.route(path, handler); } }\n#[cfg(all(feature = \"x\", test))]\nfn t<A, B>() -> R<X, Y> { R::new().route(TEST_CONST, post(h)) }";
    assert!(audit_router_mounts(ok_src, &["/"]).is_ok());
    for f in ["mod_create_demo.rs", "mod.rs"] { assert!(audit_api_sources(&[("router.rs", ok_src), (f, "fn p(r: R) { r.route(\"/x\", get(h)); }")], &["/"]).unwrap_err().contains(f)); }
    assert!(api_sources().iter().any(|(f, _)| *f == "mod.rs"));
}

/// The Ollama discovery surface must EXIST, not merely be self-consistent.
///
/// The table fold makes the index and the mount agree by construction — but
/// agreement with nothing is still agreement. Deleting `/api/tags`, `/api/show`
/// and `/api/version` from `route_table` removes them from both sides at once
/// and every consistency test above stays green. Verified: that mutation passes
/// all nine of them.
///
/// So this asserts the capability instead of the coherence. An Ollama client
/// calls `/api/tags` before it will chat and `/api/show` to probe capabilities;
/// without them the "drop-in Ollama replacement" claim in `openai_routes` is
/// unreachable in practice, however tidy the routing table is.
#[tokio::test]
async fn ollama_discovery_routes_answer() {
    let config = RouterConfig::default();
    for (method, path) in [
        ("GET", "/api/tags"),
        ("POST", "/api/show"),
        ("GET", "/api/version"),
    ] {
        let (status, _, _) = probe(&config, method, path, Some("application/json"), "{}").await;
        assert_ne!(
            status,
            StatusCode::NOT_FOUND,
            "{method} {path} does not answer — an Ollama client probes this before it \
             will chat, so the drop-in replacement claim is dead without it"
        );
    }
}
