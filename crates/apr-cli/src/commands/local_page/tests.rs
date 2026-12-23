use super::*;
use axum::body::{to_bytes, Body};
use futures_util::StreamExt;
use std::io::{Read, Write};
use std::net::{IpAddr, Ipv6Addr, TcpStream};
use std::time::Instant;
use tokio::sync::mpsc;
use tower::ServiceExt;

const TEST_PORT: u16 = 4321;

struct ChanWriter(mpsc::UnboundedSender<Vec<u8>>);

impl Write for ChanWriter {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let _ = self.0.send(buf.to_vec());
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn empty_page(title: &str) -> Page {
    Page {
        title: title.to_owned(),
        files: Vec::new(),
    }
}

fn assert_sec_headers(resp: &Response) {
    let h = resp.headers();
    assert_eq!(
        h.get(header::CONTENT_SECURITY_POLICY)
            .and_then(|v| v.to_str().ok()),
        Some(CSP)
    );
    assert_eq!(
        h.get(header::X_CONTENT_TYPE_OPTIONS)
            .and_then(|v| v.to_str().ok()),
        Some("nosniff")
    );
    assert_eq!(
        h.get(header::CACHE_CONTROL).and_then(|v| v.to_str().ok()),
        Some("no-store")
    );
}

fn req_with_host(method: &str, uri: &str, host: &str) -> axum::http::request::Builder {
    Request::builder()
        .method(method)
        .uri(uri)
        .header(header::HOST, host)
}

/// A broken rule must fail its test, not hang it.
async fn soon<F: std::future::Future>(f: F) -> F::Output {
    tokio::time::timeout(Duration::from_secs(2), f)
        .await
        .expect("answered within 2 s")
}

async fn exchange_cookie(app: &Router, port: u16, tok: &str) -> String {
    let host = format!("127.0.0.1:{port}");
    let req = req_with_host("POST", "/api/session", &host)
        .body(Body::from(tok.to_owned()))
        .expect("session request");
    let resp = app.clone().oneshot(req).await.expect("session response");
    assert_eq!(resp.status(), StatusCode::NO_CONTENT);
    assert_sec_headers(&resp);
    let set_cookie = resp
        .headers()
        .get(header::SET_COOKIE)
        .and_then(|v| v.to_str().ok())
        .expect("set-cookie header");
    set_cookie
        .split(';')
        .next()
        .expect("cookie pair")
        .to_owned()
}

async fn read_url_line(rx: &mut mpsc::UnboundedReceiver<Vec<u8>>) -> String {
    let mut buf = Vec::new();
    while !buf.contains(&b'\n') {
        let chunk = rx.recv().await.expect("printed url chunk");
        buf.extend_from_slice(&chunk);
    }
    String::from_utf8(buf).expect("utf8 url line")
}

fn parse_printed_url(line: &str) -> (u16, String) {
    let trimmed = line.strip_suffix('\n').expect("trailing newline");
    let rest = trimmed
        .strip_prefix("http://127.0.0.1:")
        .expect("loopback http prefix");
    let (port_s, tok) = rest.split_once("/#").expect("port and fragment token");
    let port: u16 = port_s.parse().expect("valid port");
    assert_ne!(port, 0);
    assert_eq!(tok.len(), 64);
    assert!(tok.bytes().all(|b| b.is_ascii_hexdigit()));
    (port, tok.to_owned())
}

fn push_event(st: &Arc<Shared>, line: &str) {
    if let Some(id) = lock(&st.log).push(line.to_owned()) {
        st.wake.send_modify(|s| s.0 = id);
    }
}

async fn assert_token_absent(resp: Response, tok: &str) -> (StatusCode, String) {
    let status = resp.status();
    for (k, v) in resp.headers() {
        let s = v.to_str().unwrap_or("");
        assert!(!s.contains(tok), "token leaked in header {k}");
    }
    let body = soon(to_bytes(resp.into_body(), 1024 * 1024))
        .await
        .expect("read body");
    let text = String::from_utf8_lossy(&body).into_owned();
    assert!(!text.contains(tok), "token leaked in response body");
    (status, text)
}

#[tokio::test]
async fn rule1_rejects_non_127_0_0_1_addresses() {
    let bad = [
        SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), 0),
        SocketAddr::new(IpAddr::V6(Ipv6Addr::LOCALHOST), 0),
        SocketAddr::new(IpAddr::V4(Ipv4Addr::new(127, 0, 0, 2)), 0),
        SocketAddr::new(IpAddr::V4(Ipv4Addr::new(192, 168, 1, 10)), 8080),
    ];
    for addr in bad {
        let (_tx, rx) = mpsc::unbounded_channel();
        let mut out = Vec::new();
        let err = soon(serve_until(
            addr,
            empty_page("t"),
            rx,
            &mut out,
            std::future::pending::<()>(),
        ))
        .await
        .expect_err("non-127.0.0.1 must fail");
        assert!(
            err.to_string().contains(&addr.to_string()),
            "error must name {addr}: {err}"
        );
        assert!(out.is_empty());
    }
}

#[tokio::test]
async fn rule2_unique_tokens_and_never_leaked_in_responses() {
    let mut tokens = Vec::new();
    for _ in 0..2 {
        let (tx, rx) = mpsc::unbounded_channel();
        drop(tx);
        let mut out = Vec::new();
        serve_until(
            SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0),
            empty_page("t"),
            rx,
            &mut out,
            std::future::pending::<()>(),
        )
        .await
        .expect("serve exits on dropped sender");
        let line = String::from_utf8(out).expect("utf8 output");
        assert_eq!(line.lines().count(), 1);
        let (_, tok) = parse_printed_url(&line);
        tokens.push(tok);
    }
    assert_ne!(tokens[0], tokens[1], "tokens must differ between starts");

    let (app, _st, tok) = build_app(TEST_PORT, empty_page("t")).expect("build app");
    let host = format!("127.0.0.1:{TEST_PORT}");
    let probes = [
        req_with_host("GET", "/", &host)
            .body(Body::empty())
            .expect("r1"),
        req_with_host("GET", "/missing", &host)
            .body(Body::empty())
            .expect("r2"),
        req_with_host("POST", "/api/session", &host)
            .body(Body::from("wrong"))
            .expect("r3"),
        req_with_host("POST", "/api/session", &host)
            .body(Body::from(tok.clone()))
            .expect("r4"),
        req_with_host("GET", "/api/state", &host)
            .body(Body::empty())
            .expect("r5"),
        req_with_host("GET", "/api/stream", &host)
            .body(Body::empty())
            .expect("r6"),
    ];
    for req in probes {
        let resp = app.clone().oneshot(req).await.expect("probe resp");
        let _ = assert_token_absent(resp, &tok).await;
    }
}

#[tokio::test]
async fn rule3_host_origin_and_security_headers_everywhere() {
    let (app, _st, _tok) = build_app(TEST_PORT, empty_page("t")).expect("build app");
    let good_hosts = [
        format!("127.0.0.1:{TEST_PORT}"),
        format!("localhost:{TEST_PORT}"),
    ];
    let bad_hosts = [
        None,
        Some("evil.com"),
        Some("127.0.0.1:9999"),
        Some("127.0.0.1"),
        Some("localhost"),
    ];
    for host in bad_hosts {
        let mut b = Request::builder().uri("/");
        if let Some(h) = host {
            b = b.header(header::HOST, h);
        }
        let resp = app
            .clone()
            .oneshot(b.body(Body::empty()).expect("req"))
            .await
            .expect("resp");
        assert_eq!(resp.status(), StatusCode::FORBIDDEN, "host={host:?}");
        assert_sec_headers(&resp);
    }
    for host in &good_hosts {
        for origin in [
            None,
            Some(format!("http://127.0.0.1:{TEST_PORT}")),
            Some(format!("http://localhost:{TEST_PORT}")),
        ] {
            let mut b = req_with_host("GET", "/", host);
            if let Some(o) = &origin {
                b = b.header(header::ORIGIN, o.as_str());
            }
            let resp = app
                .clone()
                .oneshot(b.body(Body::empty()).expect("req"))
                .await
                .expect("resp");
            assert_eq!(
                resp.status(),
                StatusCode::OK,
                "host={host} origin={origin:?}"
            );
            assert_sec_headers(&resp);
        }
        for bad_origin in [
            format!("https://127.0.0.1:{TEST_PORT}"),
            "http://evil.com".to_owned(),
            "null".to_owned(),
            format!("http://localhost:{}", TEST_PORT + 1),
        ] {
            let req = req_with_host("GET", "/", host)
                .header(header::ORIGIN, bad_origin.as_str())
                .body(Body::empty())
                .expect("req");
            let resp = app.clone().oneshot(req).await.expect("resp");
            assert_eq!(resp.status(), StatusCode::FORBIDDEN);
            assert_sec_headers(&resp);
        }
    }
    let nf = req_with_host("GET", "/does-not-exist", &good_hosts[0])
        .body(Body::empty())
        .expect("404 req");
    let resp = app.clone().oneshot(nf).await.expect("404 resp");
    assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    assert_sec_headers(&resp);
    let nf_bad_host = req_with_host("GET", "/does-not-exist", "evil.com")
        .body(Body::empty())
        .expect("404 bad host");
    let resp = app.clone().oneshot(nf_bad_host).await.expect("resp");
    assert_eq!(resp.status(), StatusCode::FORBIDDEN);
    assert_sec_headers(&resp);
}

#[tokio::test]
async fn rule4_session_token_single_use_and_wrong_guess_preserves_it() {
    let (app, _st, tok) = build_app(TEST_PORT, empty_page("t")).expect("build app");
    let host = format!("127.0.0.1:{TEST_PORT}");

    let wrong = req_with_host("POST", "/api/session", &host)
        .body(Body::from("0".repeat(64)))
        .expect("wrong req");
    let resp = app.clone().oneshot(wrong).await.expect("wrong resp");
    assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
    assert!(resp.headers().get(header::SET_COOKIE).is_none());
    assert_sec_headers(&resp);

    let right = req_with_host("POST", "/api/session", &host)
        .body(Body::from(tok.clone()))
        .expect("right req");
    let resp = app.clone().oneshot(right).await.expect("right resp");
    assert_eq!(resp.status(), StatusCode::NO_CONTENT);
    assert_sec_headers(&resp);
    let sc = resp
        .headers()
        .get(header::SET_COOKIE)
        .and_then(|v| v.to_str().ok())
        .expect("set-cookie");
    let prefix = format!("apr_page_{TEST_PORT}=");
    let rest = sc.strip_prefix(&prefix).expect("cookie name");
    let (secret, attrs) = rest.split_once(';').expect("cookie attrs");
    assert_eq!(secret.len(), 64);
    assert!(secret.bytes().all(|b| b.is_ascii_hexdigit()));
    assert_ne!(secret, tok, "cookie secret must differ from token");
    assert_eq!(attrs, " HttpOnly; SameSite=Strict; Path=/");

    let second = req_with_host("POST", "/api/session", &host)
        .body(Body::from(tok))
        .expect("second req");
    let resp = app.clone().oneshot(second).await.expect("second resp");
    assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
    assert!(resp.headers().get(header::SET_COOKIE).is_none());
}

#[tokio::test]
async fn rule5_state_and_stream_require_cookie_among_multiple() {
    let (app, st, tok) = build_app(TEST_PORT, empty_page("t")).expect("build app");
    st.wake.send_modify(|s| s.1 = true);
    let host = format!("127.0.0.1:{TEST_PORT}");
    let cookie = exchange_cookie(&app, TEST_PORT, &tok).await;

    for path in ["/api/state", "/api/stream"] {
        for bad_cookie in [
            None,
            Some("other=1"),
            Some("apr_page_4321=wrong"),
            Some("apr_page_9999=wrong"),
        ] {
            let mut b = req_with_host("GET", path, &host);
            if let Some(c) = bad_cookie {
                b = b.header(header::COOKIE, c);
            }
            let resp = app
                .clone()
                .oneshot(b.body(Body::empty()).expect("req"))
                .await
                .expect("resp");
            assert_eq!(
                resp.status(),
                StatusCode::UNAUTHORIZED,
                "{path} {bad_cookie:?}"
            );
            assert_sec_headers(&resp);
        }
        let req = req_with_host("GET", path, &host)
            .header(header::COOKIE, format!("a=1; {cookie}; b=2"))
            .body(Body::empty())
            .expect("authed req");
        let resp = app.clone().oneshot(req).await.expect("authed resp");
        assert_eq!(resp.status(), StatusCode::OK, "{path}");
        assert_sec_headers(&resp);
    }
}

#[tokio::test]
async fn rule6_static_files_and_escaped_placeholder() {
    let host = format!("127.0.0.1:{TEST_PORT}");
    let (app, _st, _tok) =
        build_app(TEST_PORT, empty_page("<script>a&\"'b</script>")).expect("placeholder app");
    let resp = app
        .clone()
        .oneshot(
            req_with_host("GET", "/", &host)
                .body(Body::empty())
                .expect("req"),
        )
        .await
        .expect("resp");
    assert_eq!(resp.status(), StatusCode::OK);
    let ct = resp
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .expect("content-type");
    assert!(ct.starts_with("text/html"));
    let body = String::from_utf8(
        to_bytes(resp.into_body(), 4096)
            .await
            .expect("body")
            .to_vec(),
    )
    .expect("utf8");
    assert!(body.starts_with("<!doctype html>"));
    assert!(body.contains("<title>&lt;script&gt;a&amp;\"'b&lt;/script&gt;</title>"));
    assert!(body.contains("The page files are not built in."));
    assert!(!body.contains("<script"));
    assert!(!body.contains("<style"));

    let page = Page {
        title: "ignored".to_owned(),
        files: vec![
            PageFile {
                path: "/",
                content_type: "text/html",
                body: b"<h1>custom</h1>",
            },
            PageFile {
                path: "/app.js",
                content_type: "text/javascript",
                body: b"console.log(1);",
            },
        ],
    };
    let (app, _st, _tok) = build_app(TEST_PORT, page).expect("files app");
    for (path, ct, expected) in [
        ("/", "text/html", b"<h1>custom</h1>".as_slice()),
        ("/app.js", "text/javascript", b"console.log(1);".as_slice()),
    ] {
        let resp = app
            .clone()
            .oneshot(
                req_with_host("GET", path, &host)
                    .body(Body::empty())
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(
            resp.headers()
                .get(header::CONTENT_TYPE)
                .and_then(|v| v.to_str().ok()),
            Some(ct)
        );
        let body = to_bytes(resp.into_body(), 4096).await.expect("body");
        assert_eq!(body.as_ref(), expected);
    }
}

#[test]
fn rule7_log_validation_latest_and_ring_overflow_reset() {
    let mut lg = log::EventLog::default();
    for bad in [
        "not json",
        "[1,2]",
        "\"str\"",
        "123",
        "{\"a\":1}\n",
        "{\"a\":1}\r",
    ] {
        assert_eq!(lg.push(bad.to_owned()), None, "must reject {bad:?}");
    }
    assert_eq!(lg.push(r#"{"kind":"meta","v":1}"#.to_owned()), Some(1));
    assert_eq!(
        lg.push(r#"{"kind":"status","build":"b1","ok":true}"#.to_owned()),
        Some(2)
    );
    assert_eq!(
        lg.push(r#"{"kind":"step","run":"r1","n":1}"#.to_owned()),
        Some(3)
    );

    let (frames, cur) = lg.after(1, true);
    assert_eq!(cur, 3);
    assert_eq!(frames.len(), 3);
    assert_eq!(frames[0].0, None);
    assert_eq!(frames[0].1.as_ref(), r#"{"kind":"meta","v":1}"#);
    assert_eq!(frames[1].0, Some(2));
    assert_eq!(frames[2].0, Some(3));

    let (frames_nc, _) = lg.after(1, false);
    assert_eq!(frames_nc.len(), 2);
    assert_eq!(frames_nc[0].0, Some(2));

    for i in 0..=log::RING_CAP {
        let _ = lg.push(format!(r#"{{"kind":"step","run":"r1","i":{i}}}"#));
    }
    let last_id = (3 + log::RING_CAP + 1) as u64;
    let oldest = last_id - log::RING_CAP as u64 + 1;
    let (gap, cur) = lg.after(0, true);
    assert_eq!(cur, last_id);
    assert_eq!(gap[0].0, None);
    assert_eq!(gap[0].1.as_ref(), r#"{"kind":"reset"}"#);
    assert_eq!(gap[1].0, None);
    assert_eq!(gap[1].1.as_ref(), r#"{"kind":"meta","v":1}"#);
    assert_eq!(gap[2].0, None);
    assert_eq!(
        gap[2].1.as_ref(),
        r#"{"kind":"status","build":"b1","ok":true}"#
    );
    assert_eq!(gap[3].0, Some(oldest));
    assert_eq!(gap.last().expect("last").0, Some(last_id));
    assert_eq!(gap.len(), 3 + log::RING_CAP);

    let (foreign, cur) = lg.after(last_id + 10, true);
    assert_eq!(cur, last_id);
    assert_eq!(foreign[0].1.as_ref(), r#"{"kind":"reset"}"#);

    let (exact_edge, _) = lg.after(oldest - 1, true);
    assert_eq!(exact_edge[0].0, None);
    assert_eq!(exact_edge[0].1.as_ref(), r#"{"kind":"meta","v":1}"#);
    assert_eq!(exact_edge[1].0, Some(oldest));
}

#[tokio::test]
async fn rule8_state_returns_latest_per_key_in_id_order() {
    let (app, st, tok) = build_app(TEST_PORT, empty_page("t")).expect("build app");
    let host = format!("127.0.0.1:{TEST_PORT}");
    let cookie = exchange_cookie(&app, TEST_PORT, &tok).await;

    push_event(&st, r#"{"kind":"meta","v":1}"#);
    push_event(&st, r#"{"kind":"m","run":"r1","v":10}"#);
    push_event(&st, r#"{"kind":"m","build":"b1","v":20}"#);
    push_event(&st, r#"{"kind":"m","run":"r1","v":30}"#);

    let req = req_with_host("GET", "/api/state", &host)
        .header(header::COOKIE, cookie)
        .body(Body::empty())
        .expect("state req");
    let resp = app.clone().oneshot(req).await.expect("state resp");
    assert_eq!(resp.status(), StatusCode::OK);
    let raw = to_bytes(resp.into_body(), 16 * 1024).await.expect("body");
    let val: serde_json::Value = serde_json::from_slice(&raw).expect("valid json");
    assert_eq!(val["last_id"], 4);
    let evs = val["events"].as_array().expect("events array");
    assert_eq!(evs.len(), 3);
    assert_eq!(evs[0]["kind"], "meta");
    assert_eq!(evs[1]["build"], "b1");
    assert_eq!(evs[2]["v"], 30);
}

#[tokio::test]
async fn rule9_stream_resume_with_last_event_id_and_burst() {
    let (app, st, tok) = build_app(TEST_PORT, empty_page("t")).expect("build app");
    let host = format!("127.0.0.1:{TEST_PORT}");
    let cookie = exchange_cookie(&app, TEST_PORT, &tok).await;

    push_event(&st, r#"{"kind":"meta","t":0}"#);
    for n in 1..=5 {
        push_event(&st, &format!(r#"{{"kind":"ev","n":{n}}}"#));
    }
    st.wake.send_modify(|s| s.1 = true);

    let req = req_with_host("GET", "/api/stream", &host)
        .header(header::COOKIE, cookie.as_str())
        .header("last-event-id", "3")
        .body(Body::empty())
        .expect("resume req");
    let resp = app.clone().oneshot(req).await.expect("resume resp");
    let raw = to_bytes(resp.into_body(), 64 * 1024).await.expect("body");
    let text = String::from_utf8(raw.to_vec()).expect("utf8");
    assert!(text.contains(r#"data: {"kind":"meta","t":0}"#));
    assert!(!text.contains(r#""n":1"#));
    assert!(!text.contains(r#""n":2"#));
    assert!(text.contains("id: 4\n") && text.contains(r#""n":3"#));
    assert!(text.contains("id: 5\n") && text.contains(r#""n":4"#));
    assert!(text.contains("id: 6\n") && text.contains(r#""n":5"#));

    let (app2, st2, tok2) = build_app(TEST_PORT, empty_page("t")).expect("build app 2");
    let cookie2 = exchange_cookie(&app2, TEST_PORT, &tok2).await;
    for n in 1..=150 {
        push_event(&st2, &format!(r#"{{"kind":"b","n":{n}}}"#));
    }
    st2.wake.send_modify(|s| s.1 = true);
    let req2 = req_with_host("GET", "/api/stream", &host)
        .header(header::COOKIE, cookie2)
        .body(Body::empty())
        .expect("burst req");
    let resp2 = app2.clone().oneshot(req2).await.expect("burst resp");
    let raw2 = to_bytes(resp2.into_body(), 256 * 1024).await.expect("body");
    let text2 = String::from_utf8(raw2.to_vec()).expect("utf8");
    for n in 1..=150 {
        assert!(
            text2.contains(&format!(r#""n":{n}}}"#)),
            "missing event {n}"
        );
    }
}

#[tokio::test(start_paused = true)]
async fn rule9_stream_pacing_and_keepalive() {
    let (app, st, tok) = build_app(TEST_PORT, empty_page("t")).expect("build app");
    let host = format!("127.0.0.1:{TEST_PORT}");
    let cookie = exchange_cookie(&app, TEST_PORT, &tok).await;

    push_event(&st, r#"{"kind":"p","n":1}"#);
    let req = req_with_host("GET", "/api/stream", &host)
        .header(header::COOKIE, cookie)
        .body(Body::empty())
        .expect("stream req");
    let resp = app.clone().oneshot(req).await.expect("stream resp");
    let mut chunks = resp.into_body().into_data_stream();

    let t0 = tokio::time::Instant::now();
    let c1 = chunks.next().await.expect("chunk 1").expect("bytes 1");
    assert!(String::from_utf8_lossy(&c1).contains(r#""n":1"#));

    for n in [2, 3, 4] {
        push_event(&st, &format!(r#"{{"kind":"p","n":{n}}}"#));
    }
    let c2 = chunks.next().await.expect("chunk 2").expect("bytes 2");
    assert!(String::from_utf8_lossy(&c2).contains(r#""n":2"#));
    // The rest of the burst is sent on with it, not one each 100 ms.
    let first_of_burst = tokio::time::Instant::now();
    for n in [3, 4] {
        let c = chunks.next().await.expect("chunk").expect("bytes");
        assert!(String::from_utf8_lossy(&c).contains(&format!(r#""n":{n}"#)));
    }
    assert_eq!(tokio::time::Instant::now(), first_of_burst);
    let elapsed_burst = tokio::time::Instant::now().duration_since(t0);
    assert!(
        elapsed_burst >= Duration::from_millis(100),
        "bursts must be spaced by >=100ms, got {elapsed_burst:?}"
    );

    let t1 = tokio::time::Instant::now();
    let ka = chunks
        .next()
        .await
        .expect("keepalive chunk")
        .expect("ka bytes");
    let ka_text = String::from_utf8_lossy(&ka);
    assert!(
        ka_text.contains("keepalive"),
        "expected keepalive: {ka_text:?}"
    );
    let elapsed_ka = tokio::time::Instant::now().duration_since(t1);
    assert!(
        (15..16).contains(&elapsed_ka.as_secs()),
        "a keepalive every 15 s, got {elapsed_ka:?}"
    );
    st.wake.send_modify(|s| s.1 = true);
    assert!(chunks.next().await.is_none());
}

fn tcp_exchange_cookie(port: u16, tok: &str) -> String {
    let mut s = TcpStream::connect(("127.0.0.1", port)).expect("connect session");
    s.set_read_timeout(Some(Duration::from_secs(2)))
        .expect("timeout");
    let req = format!(
        "POST /api/session HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{tok}",
        tok.len()
    );
    s.write_all(req.as_bytes()).expect("write session");
    let mut resp = String::new();
    s.read_to_string(&mut resp).expect("read session");
    assert!(resp.starts_with("HTTP/1.1 204 "), "unexpected: {resp}");
    let line = resp
        .lines()
        .find(|l| l.to_ascii_lowercase().starts_with("set-cookie:"))
        .expect("set-cookie line");
    let val = line.split_once(':').expect("colon").1.trim();
    val.split(';').next().expect("cookie").to_owned()
}

#[tokio::test]
async fn rule10_real_socket_e2e_stream_and_graceful_end() {
    let (ev_tx, ev_rx) = mpsc::unbounded_channel();
    let (out_tx, mut out_rx) = mpsc::unbounded_channel();
    let srv = tokio::spawn(async move {
        let mut w = ChanWriter(out_tx);
        serve_until(
            SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0),
            empty_page("board"),
            ev_rx,
            &mut w,
            std::future::pending::<()>(),
        )
        .await
    });

    let (port, tok) = parse_printed_url(&read_url_line(&mut out_rx).await);
    let cookie = tokio::task::spawn_blocking(move || tcp_exchange_cookie(port, &tok))
        .await
        .expect("cookie task");

    let reader = tokio::task::spawn_blocking(move || {
        let mut s = TcpStream::connect(("127.0.0.1", port)).expect("connect stream");
        s.set_read_timeout(Some(Duration::from_secs(2)))
            .expect("timeout");
        let req = format!(
            "GET /api/stream HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nCookie: {cookie}\r\nConnection: close\r\n\r\n"
        );
        s.write_all(req.as_bytes()).expect("write stream");
        let mut resp = String::new();
        s.read_to_string(&mut resp).expect("read stream to eof");
        resp
    });

    tokio::time::sleep(Duration::from_millis(30)).await;
    ev_tx
        .send(r#"{"kind":"meta","run":"r1"}"#.to_owned())
        .expect("send 1");
    ev_tx
        .send(r#"{"kind":"step","run":"r1","step":1}"#.to_owned())
        .expect("send 2");
    let drop_at = Instant::now();
    drop(ev_tx);

    let stream_resp = reader.await.expect("reader join");
    assert!(stream_resp.starts_with("HTTP/1.1 200 "));
    assert!(stream_resp.contains(r#"{"kind":"meta","run":"r1"}"#));
    assert!(stream_resp.contains(r#"{"kind":"step","run":"r1","step":1}"#));
    let ended = tokio::time::timeout(Duration::from_secs(2), srv).await;
    ended
        .expect("ends in time")
        .expect("serve join")
        .expect("serve ok");
    assert!(drop_at.elapsed() < Duration::from_secs(1));
}

#[tokio::test]
async fn rule10_stalled_client_and_ctrl_c_return_within_one_second() {
    let (ev_tx, ev_rx) = mpsc::unbounded_channel();
    let (out_tx, mut out_rx) = mpsc::unbounded_channel();
    let (stop_tx, stop_rx) = tokio::sync::oneshot::channel::<()>();
    let srv = tokio::spawn(async move {
        let mut w = ChanWriter(out_tx);
        serve_until(
            SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0),
            empty_page("board"),
            ev_rx,
            &mut w,
            stop_rx,
        )
        .await
    });

    let (port, tok) = parse_printed_url(&read_url_line(&mut out_rx).await);
    let cookie = tokio::task::spawn_blocking(move || tcp_exchange_cookie(port, &tok))
        .await
        .expect("cookie task");

    let _held = tokio::task::spawn_blocking(move || {
        let mut unread = TcpStream::connect(("127.0.0.1", port)).expect("connect unread");
        let req = format!(
            "GET /api/stream HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nCookie: {cookie}\r\n\r\n"
        );
        unread.write_all(req.as_bytes()).expect("write unread");
        let mut stalled = TcpStream::connect(("127.0.0.1", port)).expect("connect stalled");
        let half = format!(
            "POST /api/session HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Length: 1000\r\n\r\n"
        );
        stalled.write_all(half.as_bytes()).expect("write half");
        (unread, stalled)
    })
    .await
    .expect("clients connected");

    ev_tx
        .send(r#"{"kind":"meta","k":"v"}"#.to_owned())
        .expect("send");
    tokio::time::sleep(Duration::from_millis(30)).await;
    let stop_at = Instant::now();
    stop_tx.send(()).expect("signal ctrl-c");
    let ended = tokio::time::timeout(Duration::from_secs(2), srv).await;
    ended
        .expect("ends in time")
        .expect("serve join")
        .expect("serve ok");
    assert!(
        stop_at.elapsed() < Duration::from_secs(1),
        "serve_until took {:?} with stalled client",
        stop_at.elapsed()
    );
    drop(ev_tx);
}

#[tokio::test]
async fn serve_prints_the_address_and_ends_when_the_caller_drops_its_sender() {
    let (ev_tx, ev_rx) = mpsc::unbounded_channel::<String>();
    drop(ev_tx);
    let mut out = Vec::new();
    let any = SocketAddr::from((Ipv4Addr::LOCALHOST, 0));
    let done = serve(any, empty_page("t"), ev_rx, &mut out);
    tokio::time::timeout(Duration::from_secs(1), done)
        .await
        .expect("ended within a second")
        .expect("serve ok");
    let line = String::from_utf8(out).expect("utf8");
    assert!(line.starts_with("http://127.0.0.1:") && line.contains("/#"));
}
