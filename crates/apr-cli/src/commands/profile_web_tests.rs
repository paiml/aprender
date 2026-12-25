use super::*;
use std::path::PathBuf;

fn sample_snapshot(path: &Path, no_gpu: bool, compare: bool) -> ProfileWebSnapshot {
    let mut snap = ProfileWebSnapshot::from_model_path_with_gpu(path, no_gpu, compare, true)
        .expect("snapshot");
    snap.model_bytes = 4096;
    snap.hotspots = vec![
        WebHotspot {
            name: "attn_qkv".to_string(),
            bytes: 3072,
            percent: 75.0,
        },
        WebHotspot {
            name: "ffn_swiglu".to_string(),
            bytes: 1024,
            percent: 25.0,
        },
    ];
    snap
}

#[test]
fn snapshot_rejects_missing_file_probes_real_files_and_sorts_hotspots() {
    let missing = PathBuf::from("/nonexistent-apr-profile-web-model.gguf");
    let err = ProfileWebSnapshot::from_model_path(&missing, false, false).unwrap_err();
    assert!(
        matches!(err, CliError::FileNotFound(ref p) if p == &missing),
        "expected FileNotFound, got {err:?}"
    );
    let err_run = run_web(&missing, false, 8787, false).unwrap_err();
    assert!(
        matches!(err_run, CliError::FileNotFound(ref p) if p == &missing),
        "expected FileNotFound from run_web, got {err_run:?}"
    );

    // Directory path must fail closed with ValidationFailed (not a regular file).
    let dir = tempfile::tempdir().expect("temp dir");
    let err_dir = ProfileWebSnapshot::from_model_path(dir.path(), false, false).unwrap_err();
    assert!(
        matches!(&err_dir, CliError::ValidationFailed(m) if m.contains("not a regular file")),
        "expected ValidationFailed for directory, got {err_dir:?}"
    );

    // 1-byte file: header_read == 100.0% (kills bytes.max(1) -> bytes.max(2) giving 50.0%).
    let mut f1 = tempfile::NamedTempFile::new().expect("1b file");
    f1.write_all(&[0x42u8]).expect("write 1b");
    f1.flush().expect("flush");
    let s1 = ProfileWebSnapshot::from_model_path(f1.path(), false, false).expect("1b snap");
    assert_eq!(s1.model_bytes, 1);
    assert_eq!(s1.hotspots[0].name, "header_read");
    assert_eq!(s1.hotspots[0].bytes, 1);
    assert_eq!(s1.hotspots[0].percent, 100.0);
    assert_eq!(s1.hotspots[1].name, "body_remaining");
    assert_eq!(s1.hotspots[1].bytes, 0);
    assert_eq!(s1.hotspots[1].percent, 0.0);

    // 0-byte file: exercises bytes.max(1) floor so percents are finite 0.0 (kills floor removal -> NaN).
    let empty_file = tempfile::NamedTempFile::new().expect("empty file");
    let empty_snap =
        ProfileWebSnapshot::from_model_path(empty_file.path(), true, false).expect("empty snap");
    assert_eq!(empty_snap.model, empty_file.path().display().to_string());
    assert_eq!(empty_snap.backend, "cpu");
    assert!(!empty_snap.compare_llamacpp);
    assert_eq!(empty_snap.model_bytes, 0);
    assert_eq!(empty_snap.hotspots.len(), 2);
    for h in &empty_snap.hotspots {
        assert_eq!(h.bytes, 0);
        assert!(h.percent.is_finite());
        assert_eq!(h.percent, 0.0);
    }

    // 5120-byte file: header_read (4096 B, 80.0%) sorts before body_remaining (1024 B, 20.0%).
    let mut f5k = tempfile::NamedTempFile::new().expect("5k file");
    f5k.write_all(&vec![0xABu8; 5120]).expect("write 5k");
    f5k.flush().expect("flush");
    let s5k = ProfileWebSnapshot::from_model_path_with_gpu(f5k.path(), false, true, true)
        .expect("5k snap");
    assert_eq!(s5k.model, f5k.path().display().to_string());
    assert_eq!(s5k.backend, "webgpu");
    let s5k_nogpu_host =
        ProfileWebSnapshot::from_model_path_with_gpu(f5k.path(), false, true, false)
            .expect("5k snap without host gpu");
    assert_eq!(s5k_nogpu_host.backend, "cpu");
    let s5k_flag_nogpu = ProfileWebSnapshot::from_model_path_with_gpu(f5k.path(), true, true, true)
        .expect("5k snap with --no-gpu");
    assert_eq!(s5k_flag_nogpu.backend, "cpu");
    let s5k_host = ProfileWebSnapshot::from_model_path(f5k.path(), false, true).expect("host snap");
    assert_eq!(
        s5k_host.backend,
        select_web_backend(false, host_has_gpu_adapter())
    );
    assert!(s5k.compare_llamacpp);
    assert_eq!(s5k.model_bytes, 5120);
    assert_eq!(s5k.hotspots[0].name, "header_read");
    assert_eq!(s5k.hotspots[0].bytes, 4096);
    assert_eq!(s5k.hotspots[0].percent, 80.0);
    assert_eq!(s5k.hotspots[1].name, "body_remaining");
    assert_eq!(s5k.hotspots[1].bytes, 1024);
    assert_eq!(s5k.hotspots[1].percent, 20.0);

    // 10240-byte file: body_remaining (6144 B, 60.0%) sorts BEFORE header_read (4096 B, 40.0%)
    // Deterministically kills sort_hotspots removal in from_model_path!
    let mut f10k = tempfile::NamedTempFile::new().expect("10k file");
    f10k.write_all(&vec![0xCDu8; 10240]).expect("write 10k");
    f10k.flush().expect("flush");
    let s10k = ProfileWebSnapshot::from_model_path(f10k.path(), false, false).expect("10k snap");
    assert_eq!(s10k.hotspots[0].name, "body_remaining");
    assert_eq!(s10k.hotspots[0].bytes, 6144);
    assert_eq!(s10k.hotspots[0].percent, 60.0);
    assert_eq!(s10k.hotspots[1].name, "header_read");
    assert_eq!(s10k.hotspots[1].bytes, 4096);
    assert_eq!(s10k.hotspots[1].percent, 40.0);

    // Pin sort_hotspots: primary bytes desc, tie-break name asc.
    let mut hs = vec![
        WebHotspot {
            name: "small".into(),
            bytes: 100,
            percent: 10.0,
        },
        WebHotspot {
            name: "zeta".into(),
            bytes: 500,
            percent: 45.0,
        },
        WebHotspot {
            name: "alpha".into(),
            bytes: 500,
            percent: 45.0,
        },
    ];
    sort_hotspots(&mut hs);
    let names: Vec<&str> = hs.iter().map(|h| h.name.as_str()).collect();
    assert_eq!(names, vec!["alpha", "zeta", "small"]);

    // Pin esc() directly for all 4 HTML meta-characters.
    assert_eq!(esc(r#"a&b<c>d"e"#), "a&amp;b&lt;c&gt;d&quot;e");
}

#[cfg(feature = "inference")]
#[tokio::test]
async fn router_pins_all_five_routes_headers_escaping_sse_json_and_errors() {
    use axum::body::{to_bytes, Body};
    use axum::http::{Method, Request, StatusCode};
    use tower::ServiceExt;

    let tmp = tempfile::NamedTempFile::new().expect("temp file");
    let mut snap = sample_snapshot(tmp.path(), false, true);
    snap.model = r#"m&<>"x.gguf"#.to_string();
    snap.backend = r#"gpu&<>"t"#.to_string();
    snap.hotspots[0].name = r#"k&<>"0"#.to_string();
    let app = build_router(snap.clone());

    // 1. GET / — COOP/COEP + padding-left:12px + links + data-stream + escaped model/backend.
    let r = app
        .clone()
        .oneshot(Request::get("/").body(Body::empty()).expect("req"))
        .await
        .expect("root");
    assert_eq!(r.status(), StatusCode::OK);
    assert_eq!(
        r.headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok()),
        Some("text/html; charset=utf-8")
    );
    assert_eq!(
        r.headers()
            .get("cross-origin-opener-policy")
            .and_then(|v| v.to_str().ok()),
        Some("same-origin")
    );
    assert_eq!(
        r.headers()
            .get("cross-origin-embedder-policy")
            .and_then(|v| v.to_str().ok()),
        Some("require-corp")
    );
    let body = String::from_utf8(to_bytes(r.into_body(), 1 << 20).await.expect("b").to_vec())
        .expect("utf8");
    assert!(body.contains("padding:12px 16px"));
    assert!(body.contains("padding-left:12px"));
    assert!(body.contains("tier: gpu&amp;&lt;&gt;&quot;t"));
    assert!(body.contains("compare: llamacpp"));
    assert!(body.contains("bytes: 4096"));
    assert!(body.contains(r#"<a href="/api/export.json">Export JSON Log</a>"#));
    assert!(body.contains(r#"<a href="/static-report">Static Report</a>"#));
    assert!(body.contains(r#"data-stream="/api/trace/stream""#));
    assert!(body.contains("Model: m&amp;&lt;&gt;&quot;x.gguf"));
    assert!(body.contains("hotspots: 2"));
    assert!(!body.contains(r#"m&<>"x.gguf"#));

    // Single-mode root check (compare_llamacpp = false).
    let single = sample_snapshot(tmp.path(), true, false);
    let rs = build_router(single)
        .oneshot(Request::get("/").body(Body::empty()).expect("req"))
        .await
        .expect("single root");
    let bs = String::from_utf8(to_bytes(rs.into_body(), 1 << 20).await.expect("b").to_vec())
        .expect("utf8");
    assert!(bs.contains("tier: cpu"));
    assert!(bs.contains("mode: single"));

    // 2. GET /api/trace/stream — SSE framing + cache-control: no-cache + JSON payload.
    let r_sse = app
        .clone()
        .oneshot(
            Request::get("/api/trace/stream")
                .body(Body::empty())
                .expect("req"),
        )
        .await
        .expect("sse");
    assert_eq!(r_sse.status(), StatusCode::OK);
    assert_eq!(
        r_sse
            .headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok()),
        Some("text/event-stream")
    );
    assert_eq!(
        r_sse
            .headers()
            .get("cache-control")
            .and_then(|v| v.to_str().ok()),
        Some("no-cache")
    );
    let b_sse = String::from_utf8(
        to_bytes(r_sse.into_body(), 1 << 20)
            .await
            .expect("b")
            .to_vec(),
    )
    .expect("utf8");
    let data = b_sse
        .strip_prefix("event: trace\ndata: ")
        .and_then(|s| s.strip_suffix("\n\n"))
        .expect("exact SSE framing");
    assert!(
        !data.contains('\n'),
        "SSE data payload must be single-line JSON"
    );
    let parsed_sse: ProfileWebSnapshot = serde_json::from_str(data).expect("sse json");
    assert_eq!(parsed_sse, snap);

    // 3. GET /api/trace/snapshot & 4. GET /api/export.json — application/json + no-cache.
    for path in ["/api/trace/snapshot", "/api/export.json"] {
        let rj = app
            .clone()
            .oneshot(Request::get(path).body(Body::empty()).expect("req"))
            .await
            .expect("json");
        assert_eq!(rj.status(), StatusCode::OK);
        assert_eq!(
            rj.headers()
                .get("content-type")
                .and_then(|v| v.to_str().ok()),
            Some("application/json")
        );
        assert_eq!(
            rj.headers()
                .get("cache-control")
                .and_then(|v| v.to_str().ok()),
            Some("no-cache")
        );
        let bj = String::from_utf8(to_bytes(rj.into_body(), 1 << 20).await.expect("b").to_vec())
            .expect("utf8");
        let parsed: ProfileWebSnapshot = serde_json::from_str(&bj).expect("valid json");
        assert_eq!(parsed, snap);
    }

    // 5. GET /static-report — escaped heading + exact hotspot rows IN ORDER (kills .rev()).
    let rr = app
        .clone()
        .oneshot(
            Request::get("/static-report")
                .body(Body::empty())
                .expect("req"),
        )
        .await
        .expect("report");
    assert_eq!(rr.status(), StatusCode::OK);
    assert_eq!(
        rr.headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok()),
        Some("text/html; charset=utf-8")
    );
    let br = String::from_utf8(to_bytes(rr.into_body(), 1 << 20).await.expect("b").to_vec())
        .expect("utf8");
    assert!(br.contains("<h1>m&amp;&lt;&gt;&quot;x.gguf</h1>"));
    let row0 = "<tr><td>k&amp;&lt;&gt;&quot;0</td><td>3072</td><td>75.0%</td></tr>";
    let row1 = "<tr><td>ffn_swiglu</td><td>1024</td><td>25.0%</td></tr>";
    let pos0 = br.find(row0).expect("row0 present");
    let pos1 = br.find(row1).expect("row1 present");
    assert!(pos0 < pos1, "hotspot rows must preserve order");

    // 404 unknown route + 405 POST on ALL 5 GET-only routes (kills get -> any).
    let r404 = app
        .clone()
        .oneshot(Request::get("/nope").body(Body::empty()).expect("req"))
        .await
        .expect("404");
    assert_eq!(r404.status(), StatusCode::NOT_FOUND);
    for path in [
        "/",
        "/api/trace/stream",
        "/api/trace/snapshot",
        "/api/export.json",
        "/static-report",
    ] {
        let r405 = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri(path)
                    .body(Body::empty())
                    .expect("req"),
            )
            .await
            .expect("405");
        assert_eq!(r405.status(), StatusCode::METHOD_NOT_ALLOWED, "path={path}");
    }
}

#[cfg(feature = "inference")]
#[tokio::test]
async fn serve_with_shutdown_serves_live_snapshot_on_loopback_and_rejects_occupied_port() {
    use std::io;
    use std::net::{IpAddr, Ipv4Addr};
    use std::sync::{Arc, Mutex};
    use std::time::Duration;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    struct NotifyWriter {
        buf: Arc<Mutex<Vec<u8>>>,
        ready: Option<tokio::sync::oneshot::Sender<()>>,
    }
    impl io::Write for NotifyWriter {
        fn write(&mut self, data: &[u8]) -> io::Result<usize> {
            self.buf.lock().expect("lock").extend_from_slice(data);
            if let Some(tx) = self.ready.take() {
                let _ = tx.send(());
            }
            Ok(data.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    let tmp = tempfile::NamedTempFile::new().expect("temp file");
    let snap = sample_snapshot(tmp.path(), false, true);

    let buf = Arc::new(Mutex::new(Vec::new()));
    let (ready_tx, ready_rx) = tokio::sync::oneshot::channel::<()>();
    let (shut_tx, shut_rx) = tokio::sync::oneshot::channel::<()>();
    let snap_srv = snap.clone();
    let buf_srv = Arc::clone(&buf);
    let srv_handle = tokio::spawn(async move {
        let mut w = NotifyWriter {
            buf: buf_srv,
            ready: Some(ready_tx),
        };
        serve_with_shutdown(snap_srv, 0, &mut w, async {
            let _ = shut_rx.await;
        })
        .await
    });

    tokio::time::timeout(Duration::from_secs(2), ready_rx)
        .await
        .expect("server must emit banner within 2s")
        .expect("ready channel");

    let banner = String::from_utf8(buf.lock().expect("lock").clone()).expect("utf8 banner");
    let port_str = banner
        .strip_prefix("apr profile --web listening on http://127.0.0.1:")
        .and_then(|s| s.strip_suffix(" (tier=webgpu compare=true)\n"))
        .expect("exact loopback banner format");
    let port: u16 = port_str.parse().expect("valid u16 port");
    assert_ne!(port, 0);

    // Live HTTP GET /api/trace/snapshot on bound loopback port.
    let mut stream = tokio::time::timeout(
        Duration::from_secs(2),
        tokio::net::TcpStream::connect(("127.0.0.1", port)),
    )
    .await
    .expect("connect within 2s")
    .expect("tcp connect");
    stream
        .write_all(
            b"GET /api/trace/snapshot HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
        )
        .await
        .expect("write req");
    let mut resp = Vec::new();
    tokio::time::timeout(Duration::from_secs(2), stream.read_to_end(&mut resp))
        .await
        .expect("read resp within 2s")
        .expect("read resp");
    let resp_str = String::from_utf8(resp).expect("utf8 resp");
    assert!(
        resp_str.starts_with("HTTP/1.1 200 OK\r\n"),
        "got: {resp_str}"
    );
    let json_body = resp_str.split("\r\n\r\n").nth(1).expect("http body");
    let live_snap: ProfileWebSnapshot = serde_json::from_str(json_body).expect("parse live json");
    assert_eq!(live_snap, snap);

    shut_tx.send(()).expect("send shutdown");
    let bound = tokio::time::timeout(Duration::from_secs(2), srv_handle)
        .await
        .expect("serve_with_shutdown must exit within 2s")
        .expect("join")
        .expect("serve ok");
    assert_eq!(bound.ip(), IpAddr::V4(Ipv4Addr::LOCALHOST));
    assert_eq!(bound.port(), port);

    // Occupied loopback port must fail with exact OS bind error within 2s.
    let occupied = std::net::TcpListener::bind("127.0.0.1:0").expect("bind occupied");
    let occupied_port = occupied.local_addr().expect("addr").port();
    let os_err = std::net::TcpListener::bind(("127.0.0.1", occupied_port))
        .expect_err("occupied")
        .to_string();
    let mut out2 = Vec::new();
    let err = tokio::time::timeout(
        Duration::from_secs(2),
        serve_with_shutdown(snap, occupied_port, &mut out2, std::future::pending()),
    )
    .await
    .expect("occupied port bind must fail within 2s")
    .expect_err("occupied port must fail");
    let expected = format!("bind 127.0.0.1:{occupied_port} (tier=webgpu compare=true): {os_err}");
    assert!(
        matches!(&err, CliError::ValidationFailed(m) if m == &expected),
        "expected '{expected}', got {err:?}"
    );
    drop(occupied);
}

#[test]
fn cli_flags_and_dispatch_profile_web_route_to_run_web() {
    use clap::Parser;
    use std::time::Duration;

    let tmp = tempfile::NamedTempFile::new().expect("existing file");
    let occupied = std::net::TcpListener::bind("127.0.0.1:0").expect("hold occupied port");
    let occupied_port = occupied.local_addr().expect("addr").port();
    let path_str = tmp.path().display().to_string();

    let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
    std::thread::Builder::new()
        .stack_size(8 * 1024 * 1024)
        .spawn(move || {
            let alias_cli = crate::Cli::try_parse_from(["apr", "profile", &path_str, "--serve"])
                .expect("parse --serve");
            match *alias_cli.command {
                crate::Commands::Extended(crate::ExtendedCommands::Profile {
                    web,
                    port,
                    compare_llamacpp,
                    no_gpu,
                    ..
                }) => {
                    assert!(web);
                    assert_eq!(port, 8787);
                    assert!(!compare_llamacpp);
                    assert!(!no_gpu);
                }
                other => panic!("expected Extended::Profile, got {other:?}"),
            }

            let cpu_cli = crate::Cli::try_parse_from([
                "apr",
                "profile",
                &path_str,
                "--web",
                "--no-gpu",
                "--port",
                &occupied_port.to_string(),
            ])
            .expect("parse --web --no-gpu");
            let err_cpu = crate::execute_command(&cpu_cli).expect_err("must fail");
            let os_err = std::net::TcpListener::bind(("127.0.0.1", occupied_port))
                .expect_err("occupied")
                .to_string();
            let expected =
                format!("bind 127.0.0.1:{occupied_port} (tier=cpu compare=false): {os_err}");
            assert!(
                matches!(&err_cpu, CliError::ValidationFailed(m) if m == &expected),
                "expected '{expected}', got {err_cpu:?}"
            );

            let cmp_cli = crate::Cli::try_parse_from([
                "apr",
                "profile",
                &path_str,
                "--web",
                "--compare-llamacpp",
                "--port",
                &occupied_port.to_string(),
            ])
            .expect("parse --web --compare-llamacpp");
            let err_cmp = crate::execute_command(&cmp_cli).expect_err("must fail");
            let os_err = std::net::TcpListener::bind(("127.0.0.1", occupied_port))
                .expect_err("occupied")
                .to_string();
            let host_tier = select_web_backend(false, host_has_gpu_adapter());
            let expected =
                format!("bind 127.0.0.1:{occupied_port} (tier={host_tier} compare=true): {os_err}");
            assert!(
                matches!(&err_cmp, CliError::ValidationFailed(m) if m == &expected),
                "expected '{expected}', got {err_cmp:?}"
            );

            // --web must fail closed when combined with incompatible CLI flags.
            let out_str = format!("{path_str}.json");
            let cases: [(&str, Vec<&str>); 8] = [
                ("--ci", vec!["apr", "profile", &path_str, "--web", "--ci"]),
                (
                    "--assert-throughput",
                    vec![
                        "apr",
                        "profile",
                        &path_str,
                        "--web",
                        "--assert-throughput",
                        "1.0",
                    ],
                ),
                (
                    "--assert-p99",
                    vec!["apr", "profile", &path_str, "--web", "--assert-p99", "50.0"],
                ),
                (
                    "--assert-p50",
                    vec!["apr", "profile", &path_str, "--web", "--assert-p50", "25.0"],
                ),
                (
                    "--fail-on-naive",
                    vec!["apr", "profile", &path_str, "--web", "--fail-on-naive"],
                ),
                (
                    "--output",
                    vec!["apr", "profile", &path_str, "--web", "--output", &out_str],
                ),
                (
                    "--compare",
                    vec!["apr", "profile", &path_str, "--web", "--compare", &path_str],
                ),
                (
                    "--ollama",
                    vec!["apr", "profile", &path_str, "--web", "--ollama"],
                ),
            ];
            for (expected_flag, args) in cases {
                let bad_cli = crate::Cli::try_parse_from(args).expect("parse --web + conflict");
                let err = crate::execute_command(&bad_cli).expect_err("must refuse --web conflict");
                assert!(
                    matches!(&err, CliError::ValidationFailed(m) if m.contains("--web cannot be combined") && m.contains(expected_flag)),
                    "expected ValidationFailed naming {expected_flag}, got {err:?}"
                );
            }

            let _ = done_tx.send(());
        })
        .expect("spawn");
    done_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("dispatch test must finish within 5s");
    drop(occupied);
}

#[tokio::test]
async fn drive_serve_propagates_io_error_and_returns_bound_on_ok() {
    use std::io;
    let bound: std::net::SocketAddr = "127.0.0.1:8787".parse().expect("addr");
    let ok = drive_serve(async { Ok(()) }, bound).await.expect("ok");
    assert_eq!(ok, bound);

    let err = drive_serve(async { Err(io::Error::other("serve_boom")) }, bound)
        .await
        .expect_err("serve io error must propagate (kills .await? -> .await.ok())");
    assert!(
        matches!(&err, CliError::Io(e) if e.to_string() == "serve_boom"),
        "expected CliError::Io(serve_boom), got {err:?}"
    );
}

#[tokio::test]
async fn banner_write_failure_surfaces_io_error() {
    use std::io;
    use std::time::Duration;

    struct FailWriter;
    impl io::Write for FailWriter {
        fn write(&mut self, _: &[u8]) -> io::Result<usize> {
            Err(io::Error::other("diskfull"))
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    let tmp = tempfile::NamedTempFile::new().expect("temp file");
    let snap = sample_snapshot(tmp.path(), false, false);
    let err = tokio::time::timeout(
        Duration::from_secs(2),
        serve_with_shutdown(snap, 0, &mut FailWriter, async {}),
    )
    .await
    .expect("banner error must not hang")
    .expect_err("banner write failure must fail");
    assert!(
        matches!(&err, CliError::Io(e) if e.to_string() == "diskfull"),
        "expected CliError::Io(diskfull), got {err:?}"
    );
}

#[cfg(feature = "inference")]
#[test]
fn run_web_with_surfaces_signal_err_exits_on_ok_and_run_web_stays_alive() {
    use std::io;
    use std::sync::mpsc::RecvTimeoutError;
    use std::time::Duration;

    let tmp = tempfile::NamedTempFile::new().expect("temp file");

    // run_web_with: Ok(()) signal exits cleanly with exact banner (bounded 5s thread kills pending() hang).
    let p_ok = tmp.path().to_path_buf();
    let (ok_tx, ok_rx) = std::sync::mpsc::channel::<(Result<(), CliError>, Vec<u8>)>();
    std::thread::Builder::new()
        .stack_size(8 * 1024 * 1024)
        .spawn(move || {
            let mut out = Vec::new();
            let res = run_web_with(&p_ok, false, 0, false, &mut out, async { Ok(()) });
            let _ = ok_tx.send((res, out));
        })
        .expect("spawn ok");
    let (ok_res, ok_out) = ok_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("run_web_with Ok(()) must exit within 5s");
    ok_res.expect("Ok signal must exit cleanly");
    let ok_banner = String::from_utf8(ok_out).expect("utf8 ok banner");
    let host_tier = select_web_backend(false, host_has_gpu_adapter());
    let expected_suffix = format!(" (tier={host_tier} compare=false)\n");
    assert!(
        ok_banner.starts_with("apr profile --web listening on http://127.0.0.1:")
            && ok_banner.ends_with(&expected_suffix),
        "unexpected banner: {ok_banner}"
    );

    // run_web_with: Err signal fails closed returning CliError::Io within 5s (zero swallowed ctrl_c error).
    let p_err = tmp.path().to_path_buf();
    let (err_tx, err_rx) = std::sync::mpsc::channel::<Result<(), CliError>>();
    std::thread::Builder::new()
        .stack_size(8 * 1024 * 1024)
        .spawn(move || {
            let mut out = Vec::new();
            let res = run_web_with(&p_err, false, 0, false, &mut out, async {
                Err(io::Error::other("sigfail"))
            });
            let _ = err_tx.send(res);
        })
        .expect("spawn err");
    let sig_err = err_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("run_web_with Err must exit within 5s")
        .expect_err("signal install failure must fail closed");
    assert!(
        matches!(&sig_err, CliError::Io(e) if e.to_string() == "sigfail"),
        "expected CliError::Io(sigfail), got {sig_err:?}"
    );

    // Stay-alive + clean shutdown via oneshot (no leaked detached thread or process-global SIGINT).
    let model_path = tmp.path().to_path_buf();
    let (stop_tx, stop_rx) = tokio::sync::oneshot::channel::<io::Result<()>>();
    let (exited_tx, exited_rx) = std::sync::mpsc::channel::<Result<(), CliError>>();
    let handle = std::thread::Builder::new()
        .stack_size(8 * 1024 * 1024)
        .spawn(move || {
            let mut out = Vec::new();
            let res = run_web_with(&model_path, false, 0, false, &mut out, async move {
                stop_rx.await.unwrap_or(Ok(()))
            });
            let _ = exited_tx.send(res);
        })
        .expect("spawn run_web_with");
    let early = exited_rx.recv_timeout(Duration::from_millis(120));
    assert!(
        matches!(early, Err(RecvTimeoutError::Timeout)),
        "server must remain alive while signal pending, got: {early:?}"
    );
    let _ = stop_tx.send(Ok(()));
    exited_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("server must shut down within 5s")
        .expect("clean shutdown");
    handle.join().expect("join server thread");
}

#[test]
fn snapshot_rejects_non_regular_files_without_hanging() {
    let dir = tempfile::tempdir().expect("tempdir");
    let err_dir = ProfileWebSnapshot::from_model_path(dir.path(), false, false)
        .expect_err("directory must be rejected");
    assert!(
        matches!(&err_dir, CliError::ValidationFailed(m) if m.contains("not a regular file")),
        "expected regular-file ValidationFailed for dir, got {err_dir:?}"
    );

    #[cfg(unix)]
    {
        let err_zero = ProfileWebSnapshot::from_model_path(Path::new("/dev/zero"), false, false)
            .expect_err("/dev/zero must be rejected");
        assert!(
            matches!(&err_zero, CliError::ValidationFailed(m) if m.contains("not a regular file")),
            "expected regular-file ValidationFailed for /dev/zero, got {err_zero:?}"
        );
    }
}

#[test]
fn probe_gpu_in_dev_and_select_web_backend_matrix() {
    assert_eq!(select_web_backend(false, true), "webgpu");
    assert_eq!(select_web_backend(false, false), "cpu");
    assert_eq!(select_web_backend(true, true), "cpu");
    assert_eq!(select_web_backend(true, false), "cpu");

    // Empty /dev: no GPU card found.
    let dev_empty = tempfile::tempdir().expect("dev_empty");
    assert!(!probe_gpu_in_dev(dev_empty.path()));

    // Control node without numbered GPU card: still no card.
    std::fs::File::create(dev_empty.path().join("nvidiactl")).expect("nvidiactl");
    std::fs::File::create(dev_empty.path().join("nvidia-uvm")).expect("nvidia-uvm");
    assert!(!probe_gpu_in_dev(dev_empty.path()));

    // Dangling symlink named nvidia0 must NOT report a GPU card.
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink("/nonexistent-gpu-node", dev_empty.path().join("nvidia0"))
            .expect("dangling nvidia0 symlink");
        assert!(!probe_gpu_in_dev(dev_empty.path()));
    }

    // Numbered NVIDIA device node: GPU card present.
    std::fs::File::create(dev_empty.path().join("nvidia1")).expect("nvidia1");
    assert!(probe_gpu_in_dev(dev_empty.path()));

    // DRM dir with card0 / non-numeric renderD only: no render GPU node.
    let dev_dri = tempfile::tempdir().expect("dev_dri");
    let dri_dir = dev_dri.path().join("dri");
    std::fs::create_dir(&dri_dir).expect("mkdir dri");
    std::fs::File::create(dri_dir.join("card0")).expect("card0");
    std::fs::File::create(dri_dir.join("renderD")).expect("renderD");
    assert!(!probe_gpu_in_dev(dev_dri.path()));

    // DRM render node renderD128: GPU card present.
    std::fs::File::create(dri_dir.join("renderD128")).expect("renderD128");
    assert!(probe_gpu_in_dev(dev_dri.path()));
}
