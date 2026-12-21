use super::*;
use std::io::Read;
use std::net::{IpAddr, TcpStream};
use std::thread;

fn sample_snapshot(path: &Path, no_gpu: bool, compare: bool) -> ProfileWebSnapshot {
    let mut snap = ProfileWebSnapshot::from_model_path(
        path,
        no_gpu,
        compare,
        vec![
            WebHotspot {
                name: "rms_norm".into(),
                time_ms: 0.40,
                percent: 5.7,
                delta_ms: 0.10,
            },
            WebHotspot {
                name: "q4k&matvec<\"attn\">".into(),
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
fn snapshot_rejects_missing_file_pins_backend_and_sorts_hotspots() {
    let missing = Path::new("/nonexistent/apr-profile-web-missing.gguf");
    assert!(matches!(
        ProfileWebSnapshot::from_model_path(missing, false, false, Vec::new()),
        Err(CliError::FileNotFound(_))
    ));
    // Also exercise run_web missing-file refusal + dispatch_profile(web: true).
    assert!(matches!(
        run_web(missing, false, 0, false),
        Err(CliError::FileNotFound(_))
    ));

    let tmp = tempfile::NamedTempFile::new().expect("temp file");
    let gpu = sample_snapshot(tmp.path(), false, true);
    assert_eq!(gpu.backend, "webgpu");
    assert_eq!(gpu.model, tmp.path().display().to_string());
    let cpu = sample_snapshot(tmp.path(), true, false);
    assert_eq!(cpu.backend, "cpu");

    let names: Vec<&str> = gpu.hotspots.iter().map(|h| h.name.as_str()).collect();
    assert_eq!(names, vec!["q4k&matvec<\"attn\">", "ffn_gate", "rms_norm"]);
}

#[test]
fn route_request_pins_all_five_routes_headers_html_escaping_and_errors() {
    let tmp = tempfile::NamedTempFile::new().expect("temp file");
    let snap = sample_snapshot(tmp.path(), false, true);
    let model_esc = esc(&snap.model);

    // GET / -> exact HTML & COOP/COEP/Content-Length/Connection headers.
    let root = route_request("GET / HTTP/1.1", &snap).expect("root");
    let expected_root_body = format!(
        "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\"><title>apr profile --web</title><style>body{{margin:0;padding:12px 16px;background:#0b1020;color:#e5eefc;font:13px ui-monospace,monospace}}.bar{{display:flex;gap:12px;padding-left:12px}}</style></head><body><header class=\"bar\"><span>apr profile --web</span><span>tier: webgpu</span><span>compare: llamacpp</span><span>apr_tps: 142.5</span><a href=\"/api/export.json\">Export JSON Log</a><a href=\"/static-report\">Static Report</a></header><main><section id=\"stage\" data-stream=\"/api/trace/stream\">Model: {model_esc}</section><aside>p50: 7.02 ms | p99: 9.45 ms | hotspots: 3</aside></main></body></html>"
    );
    assert_eq!(
        root,
        format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nCross-Origin-Opener-Policy: same-origin\r\nCross-Origin-Embedder-Policy: require-corp\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{expected_root_body}",
            expected_root_body.len()
        )
    );

    // Single-mode badge when compare_llamacpp == false.
    let single = sample_snapshot(tmp.path(), true, false);
    let root_single = route_request("GET /?tab=1 HTTP/1.1", &single).expect("root single");
    assert!(root_single.contains("<span>tier: cpu</span><span>mode: single</span>"));

    // GET /api/trace/stream -> exact SSE headers & body.
    let sse = route_request("GET /api/trace/stream HTTP/1.1", &snap).expect("sse");
    assert!(sse.starts_with("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nContent-Length: "));
    assert!(sse.contains("\r\nConnection: close\r\n\r\nevent: trace\ndata: "));
    assert!(sse.ends_with("\n\n"));

    // GET /api/trace/snapshot and /api/export.json -> Cache-Control + valid JSON.
    for path in ["/api/trace/snapshot", "/api/export.json"] {
        let r = route_request(&format!("GET {path} HTTP/1.1"), &snap).expect("json");
        assert!(r.starts_with("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nCache-Control: no-cache\r\nContent-Length: "));
        let (_, body) = r.split_once("\r\n\r\n").expect("body split");
        let decoded: ProfileWebSnapshot = serde_json::from_str(body).expect("decode json");
        assert_eq!(decoded, snap);
    }

    // GET /static-report -> exact HTML-escaped table, no COOP header.
    let report = route_request("GET /static-report HTTP/1.1", &snap).expect("report");
    assert!(!report.contains("Cross-Origin-Opener-Policy"));
    let expected_report_body = format!(
        "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\"><title>apr profile static report</title></head><body><h1>{model_esc}</h1><table><tbody><tr><td>q4k&amp;matvec&lt;&quot;attn&quot;&gt;</td><td>4.20</td><td>59.8%</td><td>+1.85</td></tr><tr><td>ffn_gate</td><td>1.50</td><td>21.4%</td><td>+0.10</td></tr><tr><td>rms_norm</td><td>0.40</td><td>5.7%</td><td>+0.10</td></tr></tbody></table></body></html>"
    );
    assert_eq!(
        report,
        format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{expected_report_body}",
            expected_report_body.len()
        )
    );

    // Exact 404 and 405 responses (status, Content-Type, Content-Length, Connection, body).
    assert_eq!(
        route_request("GET /../../etc/passwd HTTP/1.1", &snap).expect("404"),
        "HTTP/1.1 404 Not Found\r\nContent-Type: text/plain; charset=utf-8\r\nContent-Length: 10\r\nConnection: close\r\n\r\nNot Found\n"
    );
    assert_eq!(
        route_request("POST /api/export.json HTTP/1.1", &snap).expect("405"),
        "HTTP/1.1 405 Method Not Allowed\r\nContent-Type: text/plain; charset=utf-8\r\nContent-Length: 19\r\nConnection: close\r\n\r\nMethod Not Allowed\n"
    );
}

#[test]
fn bind_loopback_pins_127_0_0_1_and_server_survives_reset_and_serves_http_sse() {
    let tmp = tempfile::NamedTempFile::new().expect("temp file");
    let snap = sample_snapshot(tmp.path(), false, true);
    let listener = bind_loopback(0).expect("bind loopback 0");
    let addr = listener.local_addr().expect("local_addr");
    assert_eq!(addr.ip(), IpAddr::V4(Ipv4Addr::LOCALHOST));

    let snap_srv = snap.clone();
    let handle = thread::spawn(move || serve_on_listener(&listener, &snap_srv, Some(3)));

    // Client 1: connects and drops immediately without sending data — server must NOT exit.
    {
        let _drop_immediately = TcpStream::connect(addr).expect("connect drop");
    }

    // Client 2: GET /api/export.json
    let mut s2 = TcpStream::connect(addr).expect("connect 2");
    s2.write_all(b"GET /api/export.json HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
        .expect("write 2");
    let mut r2 = String::new();
    s2.read_to_string(&mut r2).expect("read 2");
    let (_, b2) = r2.split_once("\r\n\r\n").expect("split 2");
    let decoded: ProfileWebSnapshot = serde_json::from_str(b2).expect("decode 2");
    assert_eq!(decoded, snap);

    // Client 3: GET /api/trace/stream
    let mut s3 = TcpStream::connect(addr).expect("connect 3");
    s3.write_all(b"GET /api/trace/stream HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
        .expect("write 3");
    let mut r3 = String::new();
    s3.read_to_string(&mut r3).expect("read 3");
    assert!(r3.contains("Content-Type: text/event-stream\r\n"));
    assert!(r3.contains("event: trace\ndata: "));

    assert_eq!(handle.join().expect("join").expect("serve ok"), 3);
}

#[test]
fn dispatch_profile_web_true_routes_to_run_web_and_refuses_missing_file() {
    use clap::Parser;
    thread::Builder::new()
        .stack_size(8 * 1024 * 1024)
        .spawn(|| {
            let cli = crate::Cli::try_parse_from([
                "apr",
                "profile",
                "/nonexistent/apr-profile-web-dispatch.gguf",
                "--web",
                "--port",
                "8787",
            ])
            .expect("parse apr profile --web");
            let err = crate::execute_command(&cli).expect_err("missing file must fail");
            assert!(matches!(err, CliError::FileNotFound(_)), "got {err:?}");
        })
        .expect("spawn")
        .join()
        .expect("join");
}
