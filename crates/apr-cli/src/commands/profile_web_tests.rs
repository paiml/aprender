use super::*;
use std::io::Read;
use std::net::TcpStream;
use std::thread;

fn sample_snapshot(path: &Path, compare: bool) -> ProfileWebSnapshot {
    let mut snap = ProfileWebSnapshot::from_model_path(
        path,
        "webgpu",
        compare,
        vec![
            WebHotspot {
                name: "rms_norm".into(),
                time_ms: 0.40,
                percent: 5.7,
                delta_ms: 0.10,
            },
            WebHotspot {
                name: "q4k_matvec<\"attn\">".into(),
                time_ms: 4.20,
                percent: 59.8,
                delta_ms: 1.85,
            },
            WebHotspot {
                name: "ffn_gate".into(),
                time_ms: 1.50,
                percent: 21.4,
                delta_ms: 0.10,
            },
        ],
    )
    .expect("valid snapshot");
    snap.apr_tps = 142.5;
    snap.llama_tps = Some(110.0);
    snap.p50_ms = 7.02;
    snap.p99_ms = 9.45;
    snap
}

#[test]
fn snapshot_rejects_missing_file_and_sorts_hotspots_by_delta_then_time() {
    let missing = Path::new("/nonexistent/apr-profile-web-missing.gguf");
    assert!(matches!(
        ProfileWebSnapshot::from_model_path(missing, "cpu", false, Vec::new()),
        Err(CliError::FileNotFound(_))
    ));

    let tmp = tempfile::NamedTempFile::new().expect("temp file");
    let snap = sample_snapshot(tmp.path(), true);
    let names: Vec<&str> = snap.hotspots.iter().map(|h| h.name.as_str()).collect();
    assert_eq!(names, vec!["q4k_matvec<\"attn\">", "ffn_gate", "rms_norm"]);
}

#[test]
fn route_request_serves_all_five_routes_escapes_html_and_rejects_bad_methods_or_paths() {
    let tmp = tempfile::NamedTempFile::new().expect("temp file");
    let snap = sample_snapshot(tmp.path(), true);

    // GET / -> 200 OK with COOP/COEP headers, compare badge, padding-left >= 12px.
    let root = route_request("GET / HTTP/1.1", &snap).expect("root");
    assert!(root.starts_with("HTTP/1.1 200 OK\r\n"));
    assert!(root.contains("Cross-Origin-Opener-Policy: same-origin\r\n"));
    assert!(root.contains("Cross-Origin-Embedder-Policy: require-corp\r\n"));
    assert!(root.contains("padding-left:12px"));
    assert!(root.contains("tier: webgpu"));
    assert!(root.contains("compare: llamacpp"));
    assert!(root.contains("apr_tps: 142.5"));
    assert!(root.contains("p50: 7.02 ms | p99: 9.45 ms | hotspots: 3"));

    // Single-mode badge when compare_llamacpp == false.
    let single = sample_snapshot(tmp.path(), false);
    let root_single = route_request("GET /?tab=1 HTTP/1.1", &single).expect("root single");
    assert!(root_single.contains("mode: single"));

    // GET /api/trace/stream -> SSE event framing.
    let sse = route_request("GET /api/trace/stream HTTP/1.1", &snap).expect("sse");
    assert!(sse.contains("Content-Type: text/event-stream\r\n"));
    assert!(sse.contains("Cache-Control: no-cache\r\n"));
    assert!(sse.contains("\r\n\r\nevent: trace\ndata: "));
    assert!(sse.ends_with("\n\n"));

    // GET /api/trace/snapshot and /api/export.json -> valid round-trip JSON.
    for path in ["/api/trace/snapshot", "/api/export.json"] {
        let resp = route_request(&format!("GET {path} HTTP/1.1"), &snap).expect("json");
        assert!(resp.contains("Content-Type: application/json\r\n"));
        let (_, body) = resp.split_once("\r\n\r\n").expect("body split");
        let decoded: ProfileWebSnapshot = serde_json::from_str(body).expect("decode json");
        assert_eq!(decoded, snap);
    }

    // GET /static-report -> HTML-escaped hotspot table.
    let report = route_request("GET /static-report HTTP/1.1", &snap).expect("report");
    assert!(report.contains("q4k_matvec&lt;&quot;attn&quot;&gt;"));
    assert!(report.contains("<td>4.20</td><td>59.8%</td><td>+1.85</td>"));

    // Unknown path -> 404; non-GET -> 405.
    let not_found = route_request("GET /../../etc/passwd HTTP/1.1", &snap).expect("404");
    assert!(not_found.starts_with("HTTP/1.1 404 Not Found\r\n"));
    let bad_method = route_request("POST /api/export.json HTTP/1.1", &snap).expect("405");
    assert!(bad_method.starts_with("HTTP/1.1 405 Method Not Allowed\r\n"));
}

#[test]
fn loopback_tcp_server_serves_real_http_and_sse_over_ephemeral_port() {
    let tmp = tempfile::NamedTempFile::new().expect("temp file");
    let snap = sample_snapshot(tmp.path(), true);
    let listener = TcpListener::bind(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0)).expect("bind 0");
    let port = listener.local_addr().expect("addr").port();
    let snap_srv = snap.clone();
    let handle = thread::spawn(move || serve_on_listener(&listener, &snap_srv, Some(2)));

    let mut s1 = TcpStream::connect((Ipv4Addr::LOCALHOST, port)).expect("connect 1");
    s1.write_all(b"GET /api/export.json HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
        .expect("write 1");
    let mut r1 = String::new();
    s1.read_to_string(&mut r1).expect("read 1");
    assert!(r1.starts_with("HTTP/1.1 200 OK\r\n"));
    let (_, b1) = r1.split_once("\r\n\r\n").expect("split 1");
    let decoded: ProfileWebSnapshot = serde_json::from_str(b1).expect("decode 1");
    assert_eq!(decoded, snap);

    let mut s2 = TcpStream::connect((Ipv4Addr::LOCALHOST, port)).expect("connect 2");
    s2.write_all(b"GET /api/trace/stream HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
        .expect("write 2");
    let mut r2 = String::new();
    s2.read_to_string(&mut r2).expect("read 2");
    assert!(r2.contains("Content-Type: text/event-stream\r\n"));
    assert!(r2.contains("event: trace\ndata: "));

    assert_eq!(handle.join().expect("join").expect("serve ok"), 2);
}
