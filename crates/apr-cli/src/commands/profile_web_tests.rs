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

fn connect_bounded(addr: std::net::SocketAddr) -> TcpStream {
    let s = TcpStream::connect(addr).expect("connect");
    s.set_read_timeout(Some(Duration::from_secs(2)))
        .expect("read timeout");
    s.set_write_timeout(Some(Duration::from_secs(2)))
        .expect("write timeout");
    s
}

#[test]
fn snapshot_rejects_missing_file_pins_backend_run_web_limited_and_sorts_hotspots() {
    assert_eq!(IO_TIMEOUT, Duration::from_secs(2));
    assert_eq!(MAX_REQ_BYTES, 4096);

    let missing = Path::new("/nonexistent/apr-profile-web-missing.gguf");
    assert!(matches!(
        ProfileWebSnapshot::from_model_path(missing, false, false, Vec::new()),
        Err(CliError::FileNotFound(_))
    ));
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

    // Exercise run_web_with_sink end-to-end with limit=2: real bound port != 0, captured banner,
    // 2 real clients verifying served==2 (kills map(|()| n) -> 0/1, ng/cmp swap, port=0, banner/serve deletion).
    let (tx, rx) = std::sync::mpsc::channel();
    let model_path = tmp.path().to_path_buf();
    let srv = thread::spawn(move || {
        let mut out = Vec::new();
        let served = run_web_with_sink(&model_path, true, 0, true, &mut out, Some((2, tx)))
            .expect("run_web_with_sink ok");
        (served, String::from_utf8(out).expect("utf8 banner"))
    });
    let bound_port = rx.recv_timeout(Duration::from_secs(2)).expect("bound port");
    assert_ne!(bound_port, 0);
    for _ in 0..2 {
        let mut cli = connect_bounded(std::net::SocketAddr::from((
            Ipv4Addr::LOCALHOST,
            bound_port,
        )));
        cli.write_all(b"GET /api/export.json HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
            .expect("write");
        let mut raw = String::new();
        cli.read_to_string(&mut raw).expect("read");
        let (_, body) = raw.split_once("\r\n\r\n").expect("split");
        let decoded: ProfileWebSnapshot = serde_json::from_str(body).expect("decode");
        assert_eq!(decoded.backend, "cpu");
        assert!(decoded.compare_llamacpp);
    }
    let (served, banner) = srv.join().expect("join");
    assert_eq!(served, 2);
    assert_eq!(
        banner,
        format!("apr profile --web listening on http://127.0.0.1:{bound_port} (tier=cpu compare=true)\n")
    );

    // Banner write failure and dropped ready-channel receiver must propagate ValidationFailed.
    struct FailWriter;
    impl Write for FailWriter {
        fn write(&mut self, _buf: &[u8]) -> std::io::Result<usize> {
            Err(std::io::Error::new(std::io::ErrorKind::BrokenPipe, "boom"))
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let err_banner = run_web_with_sink(tmp.path(), false, 0, false, &mut FailWriter, None)
        .expect_err("failing sink must error");
    assert!(matches!(err_banner, CliError::ValidationFailed(m) if m.starts_with("banner:")));

    let (tx_drop, rx_drop) = std::sync::mpsc::channel();
    drop(rx_drop);
    let mut sink = Vec::new();
    let err_ready = run_web_with_sink(tmp.path(), false, 0, false, &mut sink, Some((1, tx_drop)))
        .expect_err("dropped receiver must error");
    assert!(matches!(err_ready, CliError::ValidationFailed(m) if m.starts_with("ready:")));
}

#[test]
fn route_request_pins_all_five_routes_headers_html_escaping_sse_json_and_errors() {
    let dir = tempfile::tempdir().expect("tempdir");
    // Multi-byte UTF-8 'é' ensures body.len() != body.chars().count() (kills Content-Length mutant).
    let special_model = dir.path().join("m&a<\"b\">é.gguf");
    std::fs::write(&special_model, b"stub").expect("write special model");

    let mut snap = sample_snapshot(&special_model, false, true);
    snap.backend = "gpu&<\"x\">".to_string();
    let model_esc = esc(&snap.model);
    assert!(model_esc.contains("m&amp;a&lt;&quot;b&quot;&gt;é.gguf"));

    // GET / -> exact HTML & COOP/COEP/Content-Length/Connection headers + escaped model & backend.
    let root = route_request("GET / HTTP/1.1", &snap).expect("root");
    let expected_root_body = format!(
        "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\"><title>apr profile --web</title><style>body{{margin:0;padding:12px 16px;background:#0b1020;color:#e5eefc;font:13px ui-monospace,monospace}}.bar{{display:flex;gap:12px;padding-left:12px}}</style></head><body><header class=\"bar\"><span>apr profile --web</span><span>tier: gpu&amp;&lt;&quot;x&quot;&gt;</span><span>compare: llamacpp</span><span>apr_tps: 142.5</span><a href=\"/api/export.json\">Export JSON Log</a><a href=\"/static-report\">Static Report</a></header><main><section id=\"stage\" data-stream=\"/api/trace/stream\">Model: {model_esc}</section><aside>p50: 7.02 ms | p99: 9.45 ms | hotspots: 3</aside></main></body></html>"
    );
    assert_eq!(
        root,
        format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nCross-Origin-Opener-Policy: same-origin\r\nCross-Origin-Embedder-Policy: require-corp\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{expected_root_body}",
            expected_root_body.len()
        )
    );

    // Single-mode badge when compare_llamacpp == false.
    let single = sample_snapshot(&special_model, true, false);
    let root_single = route_request("GET /?tab=1 HTTP/1.1", &single).expect("root single");
    assert!(root_single.contains("<span>tier: cpu</span><span>mode: single</span>"));

    // GET /api/trace/stream -> exact SSE headers + single-line JSON (kills to_string_pretty).
    let sse = route_request("GET /api/trace/stream HTTP/1.1", &snap).expect("sse");
    assert!(sse.starts_with(
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nContent-Length: "
    ));
    let (_, sse_body) = sse.split_once("\r\n\r\n").expect("sse split");
    let sse_json = sse_body
        .strip_prefix("event: trace\ndata: ")
        .and_then(|s| s.strip_suffix("\n\n"))
        .expect("sse frame");
    assert!(
        !sse_json.contains('\n'),
        "SSE data must be single-line JSON"
    );
    let sse_decoded: ProfileWebSnapshot = serde_json::from_str(sse_json).expect("decode sse json");
    assert_eq!(sse_decoded, snap);

    // GET /api/trace/snapshot and /api/export.json -> Cache-Control + valid JSON.
    for path in ["/api/trace/snapshot", "/api/export.json"] {
        let r = route_request(&format!("GET {path} HTTP/1.1"), &snap).expect("json");
        assert!(r.starts_with(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nCache-Control: no-cache\r\nContent-Length: "
        ));
        let (_, body) = r.split_once("\r\n\r\n").expect("body split");
        let decoded: ProfileWebSnapshot = serde_json::from_str(body).expect("decode json");
        assert_eq!(decoded, snap);
    }

    // GET /static-report -> exact HTML-escaped model & hotspot table, no COOP header.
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

    // Exact 404 and 405 responses.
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
fn server_enforces_idle_timeout_4096_cap_and_serves_http_sse_on_loopback() {
    let tmp = tempfile::NamedTempFile::new().expect("temp file");
    let snap = sample_snapshot(tmp.path(), false, true);
    let listener = bind_loopback(0).expect("bind loopback 0");
    let addr = listener.local_addr().expect("local_addr");
    assert_eq!(addr.ip(), IpAddr::V4(Ipv4Addr::LOCALHOST));

    let snap_srv = snap.clone();
    let handle = thread::spawn(move || {
        let mut errs = Vec::new();
        let n = serve_on_listener(
            &listener,
            &snap_srv,
            Some(6),
            Duration::from_millis(80),
            &mut |m| errs.push(m.to_string()),
        );
        (n, errs)
    });

    // Client 1: stays connected & idle without sending bytes -> server MUST time out after 80ms
    // and continue serving Client 2 (kills deleting set_read_timeout).
    let _idle_holder = connect_bounded(addr);

    // Client 1b: sends partial "GET /api/export.json" WITHOUT CRLF and holds open.
    // read_line times out -> returns Err before route_request -> client receives 0 bytes
    // (kills neutralizing read_line().is_err()).
    let mut partial = connect_bounded(addr);
    partial
        .write_all(b"GET /api/export.json")
        .expect("write partial");
    let mut partial_resp = String::new();
    let _ = partial.read_to_string(&mut partial_resp);
    assert!(
        partial_resp.is_empty(),
        "partial no-CRLF request must not be routed: {partial_resp}"
    );

    // Client 2: sends exactly 4096 'X' bytes without newline while keeping socket open.
    // Kills 4096->4097 and removing take().
    let mut s2 = connect_bounded(addr);
    s2.write_all(&vec![b'X'; MAX_REQ_BYTES as usize])
        .expect("write 4096");
    let mut r2 = String::new();
    s2.read_to_string(&mut r2).expect("read 405");
    assert!(
        r2.starts_with("HTTP/1.1 405 Method Not Allowed\r\n"),
        "got: {r2}"
    );

    // Client 3: sends exact 4096-byte "GET <4077 spaces>/api/export.json" without newline.
    // Returns 200 OK at cap=4096; would truncate to /api/export.jso (404) at cap=4095.
    let mut exact_req = String::with_capacity(4096);
    exact_req.push_str("GET");
    exact_req.extend(std::iter::repeat_n(' ', 4077));
    exact_req.push_str("/api/export.json");
    assert_eq!(exact_req.len(), 4096);
    let mut s3_exact = connect_bounded(addr);
    s3_exact
        .write_all(exact_req.as_bytes())
        .expect("write exact 4096");
    let mut r3_exact = String::new();
    s3_exact
        .read_to_string(&mut r3_exact)
        .expect("read exact 200");
    assert!(
        r3_exact.starts_with("HTTP/1.1 200 OK\r\n"),
        "got: {r3_exact}"
    );
    let (_, b3_exact) = r3_exact.split_once("\r\n\r\n").expect("split exact");
    assert_eq!(
        serde_json::from_str::<ProfileWebSnapshot>(b3_exact).expect("decode exact"),
        snap
    );

    // Client 4: GET /api/export.json
    let mut s3 = connect_bounded(addr);
    s3.write_all(b"GET /api/export.json HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
        .expect("write 3");
    let mut r3 = String::new();
    s3.read_to_string(&mut r3).expect("read 3");
    let (_, b3) = r3.split_once("\r\n\r\n").expect("split 3");
    let decoded: ProfileWebSnapshot = serde_json::from_str(b3).expect("decode 3");
    assert_eq!(decoded, snap);

    // Client 5: GET /api/trace/stream
    let mut s4 = connect_bounded(addr);
    s4.write_all(b"GET /api/trace/stream HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
        .expect("write 4");
    let mut r4 = String::new();
    s4.read_to_string(&mut r4).expect("read 4");
    assert!(r4.contains("Content-Type: text/event-stream\r\n"));
    let (_, b4) = r4.split_once("\r\n\r\n").expect("split 4");
    let sse_json = b4
        .strip_prefix("event: trace\ndata: ")
        .and_then(|s| s.strip_suffix("\n\n"))
        .expect("sse frame 4");
    assert_eq!(
        serde_json::from_str::<ProfileWebSnapshot>(sse_json).expect("decode 4"),
        snap
    );

    let (served_n, srv_errs) = handle.join().expect("join");
    assert_eq!(served_n.expect("serve ok"), 6);
    assert!(
        srv_errs.iter().any(|e| e.starts_with("read error:")),
        "expected read error log, got: {srv_errs:?}"
    );

    // Fail-closed timeout error: Duration::ZERO fails set_read_timeout (InvalidInput) -> server
    // drops connection without serving response and logs timeout error.
    let l_zero = bind_loopback(0).expect("bind zero");
    let addr_zero = l_zero.local_addr().expect("addr zero");
    let snap_zero = snap.clone();
    let h_zero = thread::spawn(move || {
        let mut errs = Vec::new();
        let n = serve_on_listener(&l_zero, &snap_zero, Some(1), Duration::ZERO, &mut |m| {
            errs.push(m.to_string())
        });
        (n, errs)
    });
    let mut sz = connect_bounded(addr_zero);
    let _ = sz.write_all(b"GET /api/export.json HTTP/1.1\r\n\r\n");
    let mut rz = String::new();
    let _ = sz.read_to_string(&mut rz);
    assert!(
        rz.is_empty(),
        "fail-closed zero timeout must not serve: {rz}"
    );
    let (z_n, z_errs) = h_zero.join().expect("join zero");
    assert_eq!(z_n.expect("zero ok"), 1);
    assert!(
        z_errs.iter().any(|e| e.starts_with("timeout error:")),
        "expected timeout error log, got: {z_errs:?}"
    );

    // Real write-timeout killer: 8 MiB response exceeds OS loopback send+recv buffer while client
    // never reads. With set_write_timeout(Some(80ms)), write_all times out, logs write error,
    // and server finishes within 2s (kills deleting set_write_timeout or using None).
    let mut big_snap = snap.clone();
    big_snap.model = "M".repeat(8 * 1024 * 1024);
    let l_big = bind_loopback(0).expect("bind big");
    let addr_big = l_big.local_addr().expect("addr big");
    let (done_tx, done_rx) = std::sync::mpsc::channel();
    let h_big = thread::spawn(move || {
        let mut errs = Vec::new();
        let r = serve_on_listener(
            &l_big,
            &big_snap,
            Some(1),
            Duration::from_millis(80),
            &mut |m| errs.push(m.to_string()),
        );
        let _ = done_tx.send((r, errs));
    });
    let mut non_reader = connect_bounded(addr_big);
    non_reader
        .write_all(b"GET /api/export.json HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
        .expect("write big req");
    let (res, big_errs) = done_rx
        .recv_timeout(Duration::from_secs(2))
        .expect("write_timeout must unblock server within 2s");
    assert_eq!(res.expect("serve big ok"), 1);
    assert!(
        big_errs.iter().any(|e| e.starts_with("write error:")),
        "expected write error log, got: {big_errs:?}"
    );
    drop(non_reader);
    h_big.join().expect("join big");
}

#[test]
fn dispatch_profile_web_true_enters_run_web_and_hits_occupied_port_bind_error() {
    use clap::Parser;
    let tmp = tempfile::NamedTempFile::new().expect("existing file");
    let occupied = bind_loopback(0).expect("hold occupied port");
    let occupied_port = occupied.local_addr().expect("addr").port();
    let path_str = tmp.path().display().to_string();

    thread::Builder::new()
        .stack_size(8 * 1024 * 1024)
        .spawn(move || {
            // Pin --serve alias and default port 8787 (kills alias deletion & default_value_t mutation).
            let alias_cli = crate::Cli::try_parse_from(["apr", "profile", &path_str, "--serve"])
                .expect("parse --serve alias");
            match *alias_cli.command {
                crate::Commands::Extended(crate::ExtendedCommands::Profile {
                    web,
                    port,
                    compare_llamacpp,
                    ..
                }) => {
                    assert!(web);
                    assert_eq!(port, 8787);
                    assert!(!compare_llamacpp);
                }
                other => panic!("expected Extended::Profile, got {other:?}"),
            }

            let cli = crate::Cli::try_parse_from([
                "apr",
                "profile",
                &path_str,
                "--web",
                "--port",
                &occupied_port.to_string(),
            ])
            .expect("parse apr profile --web");
            let err = crate::execute_command(&cli).expect_err("occupied port must fail bind");
            match err {
                CliError::ValidationFailed(msg) => {
                    assert!(msg.starts_with("bind:"), "expected bind error, got: {msg}");
                }
                other => panic!("expected bind ValidationFailed from run_web, got: {other:?}"),
            }
        })
        .expect("spawn")
        .join()
        .expect("join");
    drop(occupied);
}
