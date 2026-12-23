//! The loopback HTTP and server-sent events server of `apr board` and `apr profile --web`.
mod log;
#[cfg(test)]
mod tests;
use crate::error::CliError;
use axum::extract::{Request, State};
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{Html, IntoResponse, Response};
use axum::{middleware::Next, routing, Router};
use std::io::Write;
use std::net::{Ipv4Addr, SocketAddr};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::{future::Future, time::Duration};
use subtle::ConstantTimeEq;
use tokio::sync::{mpsc::UnboundedReceiver, watch};
const CSP: &str = "default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; connect-src 'self'; \
    frame-src 'none'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'; \
    require-trusted-types-for 'script'";
/// One file of the page, served at `path` (`/` is the page itself).
pub struct PageFile {
    pub path: &'static str,
    pub content_type: &'static str,
    pub body: &'static [u8],
}
/// The title and the files of the page.
pub struct Page {
    pub title: String,
    pub files: Vec<PageFile>,
}
struct Shared {
    port: u16,
    secret: String,
    token: Mutex<Option<String>>,
    log: Mutex<log::EventLog>,
    /// (newest event id, the caller has ended)
    wake: watch::Sender<(u64, bool)>,
}
fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}
fn rand_hex() -> Result<String, CliError> {
    let mut b = [0u8; 32];
    getrandom::getrandom(&mut b).map_err(|e| std::io::Error::other(e.to_string()))?;
    Ok(b.iter().map(|x| format!("{x:02x}")).collect())
}
/// Serves `page` and the live `events` (one JSON object per line) on `127.0.0.1` and prints the
/// address to `out`, until the caller drops its sender or ctrl-c arrives.
pub async fn serve(
    addr: SocketAddr,
    page: Page,
    events: UnboundedReceiver<String>,
    out: &mut (dyn Write + Send),
) -> Result<(), CliError> {
    serve_until(addr, page, events, out, tokio::signal::ctrl_c()).await
}
async fn serve_until<T>(
    addr: SocketAddr,
    page: Page,
    mut events: UnboundedReceiver<String>,
    out: &mut (dyn Write + Send),
    stop: impl Future<Output = T>,
) -> Result<(), CliError> {
    if addr.ip() != Ipv4Addr::LOCALHOST {
        let why = format!("the local page listens on 127.0.0.1 only, not on {addr}");
        return Err(CliError::ValidationFailed(why));
    }
    let listener = tokio::net::TcpListener::bind(addr).await?;
    let (app, st, tok) = build_app(listener.local_addr()?.port(), page)?;
    writeln!(out, "http://127.0.0.1:{}/#{tok}", st.port)?;
    out.flush()?;
    let (feed, mut ended, mut shut) = (st.clone(), st.wake.subscribe(), st.wake.subscribe());
    let ingest = tokio::spawn(async move {
        while let Some(line) = events.recv().await {
            if let Some(id) = lock(&feed.log).push(line) {
                feed.wake.send_modify(|w| w.0 = id);
            }
        }
        feed.wake.send_modify(|w| w.1 = true);
    });
    let shut = async move { _ = shut.wait_for(|w| w.1).await };
    let server = axum::serve(listener, app).with_graceful_shutdown(shut);
    let server = tokio::spawn(std::future::IntoFuture::into_future(server));
    tokio::select! {
        _ = stop => st.wake.send_modify(|w| w.1 = true),
        _ = ended.wait_for(|w| w.1) => {}
    }
    // A client that never reads must not keep the caller waiting.
    let _ = tokio::time::timeout(Duration::from_millis(500), server).await;
    ingest.abort();
    Ok(())
}
fn build_app(port: u16, page: Page) -> Result<(Router, Arc<Shared>, String), CliError> {
    let tok = rand_hex()?;
    let st = Arc::new(Shared {
        port,
        secret: rand_hex()?,
        token: Mutex::new(Some(tok.clone())),
        log: Mutex::default(),
        wake: watch::channel((0, false)).0,
    });
    let mut r = Router::new()
        .route("/api/session", routing::post(post_session))
        .route("/api/state", routing::get(get_state))
        .route("/api/stream", routing::get(get_stream));
    if !page.files.iter().any(|f| f.path == "/") {
        let escapes = [('&', "&amp;"), ('<', "&lt;"), ('>', "&gt;")];
        let t = escapes.iter().fold(page.title, |s, e| s.replace(e.0, e.1));
        let h = format!("<!doctype html><title>{t}</title><p>The page files are not built in.</p>");
        r = r.route("/", routing::get(Html(h)));
    }
    for f in page.files {
        let answer = ([(header::CONTENT_TYPE, f.content_type)], f.body);
        r = r.route(f.path, routing::get(move || std::future::ready(answer)));
    }
    let guard = axum::middleware::from_fn_with_state(st.clone(), guard);
    Ok((r.with_state(st.clone()).layer(guard), st, tok))
}
/// Host and Origin must name this server, `/api/state` and `/api/stream` need the cookie.
async fn guard(State(st): State<Arc<Shared>>, req: Request, next: Next) -> Response {
    let own = [
        format!("127.0.0.1:{}", st.port),
        format!("localhost:{}", st.port),
    ];
    let h = req.headers();
    let is_own = |v: &HeaderValue, scheme| {
        let rest = v.to_str().ok().and_then(|s| s.strip_prefix(scheme));
        rest.is_some_and(|r| own.iter().any(|o| o == r))
    };
    let local = h.get(header::HOST).is_some_and(|v| is_own(v, ""))
        && h.get_all(header::ORIGIN)
            .iter()
            .all(|v| is_own(v, "http://"));
    let want = format!("apr_page_{}={}", st.port, st.secret);
    let same = |c: &str| bool::from(c.trim().as_bytes().ct_eq(want.as_bytes()));
    let mut cookies = h
        .get_all(header::COOKIE)
        .iter()
        .filter_map(|v| v.to_str().ok());
    let private = matches!(req.uri().path(), "/api/state" | "/api/stream");
    let mut res = if !local {
        StatusCode::FORBIDDEN.into_response()
    } else if private && !cookies.any(|v| v.split(';').any(same)) {
        StatusCode::UNAUTHORIZED.into_response()
    } else {
        next.run(req).await
    };
    for (name, value) in [
        (header::CONTENT_SECURITY_POLICY, CSP),
        (header::X_CONTENT_TYPE_OPTIONS, "nosniff"),
        (header::CACHE_CONTROL, "no-store"),
    ] {
        res.headers_mut()
            .insert(name, HeaderValue::from_static(value));
    }
    res
}
/// Exchanges the token behind `#` for the cookie, once.
async fn post_session(State(st): State<Arc<Shared>>, body: String) -> Response {
    let mut token = lock(&st.token);
    let right = |t: &str| bool::from(body.as_bytes().ct_eq(t.as_bytes()));
    if !token.as_deref().is_some_and(right) {
        return StatusCode::UNAUTHORIZED.into_response();
    }
    *token = None;
    let c = format!(
        "apr_page_{}={}; HttpOnly; SameSite=Strict; Path=/",
        st.port, st.secret
    );
    (StatusCode::NO_CONTENT, [(header::SET_COOKIE, c)]).into_response()
}
async fn get_state(State(st): State<Arc<Shared>>) -> impl IntoResponse {
    let json = lock(&st.log).state_json();
    ([(header::CONTENT_TYPE, "application/json")], json)
}
async fn get_stream(State(st): State<Arc<Shared>>, headers: HeaderMap) -> impl IntoResponse {
    let last = headers.get("last-event-id").and_then(|v| v.to_str().ok());
    let mut seen = last.and_then(|v| v.trim().parse().ok()).unwrap_or(0);
    let stream = async_stream::stream! {
        let (mut wake, mut connecting) = (st.wake.subscribe(), true);
        loop {
            let ended = wake.borrow_and_update().1;
            let (frames, newest) = lock(&st.log).after(seen, connecting);
            (seen, connecting) = (newest, false);
            // At most one burst in 100 ms, that is 10 a second.
            let next_burst = tokio::time::Instant::now() + Duration::from_millis(100);
            for (id, line) in frames {
                let event = id.map_or_else(Event::default, |n| Event::default().id(n.to_string()));
                yield Ok::<_, std::convert::Infallible>(event.data(line));
            }
            if ended || wake.changed().await.is_err() {
                break;
            }
            tokio::select! {
                () = tokio::time::sleep_until(next_burst) => {}
                _ = wake.wait_for(|w| w.1) => {}
            }
        }
    };
    let alive = KeepAlive::new()
        .interval(Duration::from_secs(15))
        .text("keepalive");
    Sse::new(stream).keep_alive(alive)
}
