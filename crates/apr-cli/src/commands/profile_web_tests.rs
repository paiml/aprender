use super::*;
use std::io::Write;
use std::path::PathBuf;

fn sample_snapshot(path: &Path, no_gpu: bool, compare: bool) -> ProfileWebSnapshot {
    let mut snap = ProfileWebSnapshot::from_model_path(path, no_gpu, compare).expect("snapshot");
    snap.model_bytes = 4096;
    snap.probe_ms = 1.250;
    snap.hotspots = vec![
        WebHotspot {
            name: "attn_qkv".to_string(),
            time_ms: 4.000,
            percent: 60.0,
            bytes: 2048,
        },
        WebHotspot {
            name: "ffn_swiglu".to_string(),
            time_ms: 4.000,
            percent: 40.0,
            bytes: 1024,
        },
    ];
    snap
}

#[test]
fn snapshot_rejects_missing_file_probes_real_file_and_sorts_hotspots() {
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

    // Real file probe populates model_bytes, probe_ms, and 2 real hotspots.
    let mut tmp = tempfile::NamedTempFile::new().expect("temp file");
    let payload = vec![0xABu8; 5120];
    tmp.write_all(&payload).expect("write payload");
    tmp.flush().expect("flush");

    let snap_gpu = ProfileWebSnapshot::from_model_path(tmp.path(), false, true).expect("gpu snap");
    assert_eq!(snap_gpu.model, tmp.path().display().to_string());
    assert_eq!(snap_gpu.backend, "webgpu");
    assert!(snap_gpu.compare_llamacpp);
    assert_eq!(snap_gpu.model_bytes, 5120);
    assert!(snap_gpu.probe_ms >= 0.0 && snap_gpu.probe_ms.is_finite());
    assert_eq!(snap_gpu.hotspots.len(), 2);
    let sum_ms = snap_gpu.hotspots[0].time_ms + snap_gpu.hotspots[1].time_ms;
    assert!((snap_gpu.probe_ms - sum_ms).abs() < 1e-9);
    if sum_ms > 0.0 {
        let sum_pct = snap_gpu.hotspots[0].percent + snap_gpu.hotspots[1].percent;
        assert!((sum_pct - 100.0).abs() < 1e-6);
    }
    let meta = snap_gpu
        .hotspots
        .iter()
        .find(|h| h.name == "file_metadata")
        .expect("file_metadata hotspot");
    let hdr = snap_gpu
        .hotspots
        .iter()
        .find(|h| h.name == "header_read")
        .expect("header_read hotspot");
    assert_eq!(meta.bytes, 5120);
    assert_eq!(hdr.bytes, 4096);
    assert!(snap_gpu.hotspots[0].time_ms >= snap_gpu.hotspots[1].time_ms);

    // Deterministic timing pin: kills S1 (*100.0), S2 (probe_ms sum), S5 (stat/read swap), and sort_hotspots removal.
    let det = ProfileWebSnapshot::from_probe(tmp.path(), (false, true), (5120, 1.0), (4096, 3.0));
    assert_eq!(det.model, tmp.path().display().to_string());
    assert_eq!(det.probe_ms, 4.0);
    assert_eq!(det.hotspots[0].name, "header_read");
    assert_eq!(det.hotspots[0].time_ms, 3.0);
    assert_eq!(det.hotspots[0].percent, 75.0);
    assert_eq!(det.hotspots[0].bytes, 4096);
    assert_eq!(det.hotspots[1].name, "file_metadata");
    assert_eq!(det.hotspots[1].time_ms, 1.0);
    assert_eq!(det.hotspots[1].percent, 25.0);
    assert_eq!(det.hotspots[1].bytes, 5120);

    let snap_cpu = ProfileWebSnapshot::from_model_path(tmp.path(), true, false).expect("cpu snap");
    assert_eq!(snap_cpu.backend, "cpu");
    assert!(!snap_cpu.compare_llamacpp);
    assert_eq!(snap_cpu.model_bytes, 5120);

    // Pin sort_hotspots: primary time_ms desc, tie-break bytes desc.
    let mut hs = vec![
        WebHotspot {
            name: "low_time".to_string(),
            time_ms: 1.0,
            percent: 10.0,
            bytes: 9999,
        },
        WebHotspot {
            name: "tie_small".to_string(),
            time_ms: 3.0,
            percent: 45.0,
            bytes: 512,
        },
        WebHotspot {
            name: "tie_large".to_string(),
            time_ms: 3.0,
            percent: 45.0,
            bytes: 4096,
        },
    ];
    sort_hotspots(&mut hs);
    let names: Vec<&str> = hs.iter().map(|h| h.name.as_str()).collect();
    assert_eq!(names, vec!["tie_large", "tie_small", "low_time"]);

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

    // 1. GET / — COOP/COEP + padding-left:12px + escaped model/backend + compare mode.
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
    assert!(body.contains("padding-left:12px"));
    assert!(body.contains("tier: gpu&amp;&lt;&gt;&quot;t"));
    assert!(body.contains("compare: llamacpp"));
    assert!(body.contains("bytes: 4096"));
    assert!(body.contains("Model: m&amp;&lt;&gt;&quot;x.gguf"));
    assert!(body.contains("probe: 1.250 ms | hotspots: 2"));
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

    // 5. GET /static-report — escaped heading + exact hotspot rows.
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
    assert!(br.contains(
        "<tr><td>k&amp;&lt;&gt;&quot;0</td><td>4.000</td><td>60.0%</td><td>2048</td></tr>"
    ));
    assert!(br.contains("<tr><td>ffn_swiglu</td><td>4.000</td><td>40.0%</td><td>1024</td></tr>"));

    // 404 unknown route + 405 POST on GET-only route.
    let r404 = app
        .clone()
        .oneshot(Request::get("/nope").body(Body::empty()).expect("req"))
        .await
        .expect("404");
    assert_eq!(r404.status(), StatusCode::NOT_FOUND);
    let r405 = app
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/export.json")
                .body(Body::empty())
                .expect("req"),
        )
        .await
        .expect("405");
    assert_eq!(r405.status(), StatusCode::METHOD_NOT_ALLOWED);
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

    // Live HTTP GET /api/trace/snapshot on bound loopback port (kills build_router(default) mutant M1).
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

    // Occupied loopback port must fail with exact OS bind error within 2s (kills port -> 0 hang).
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
            // Pin --serve alias, default port 8787, --compare-llamacpp, and --no-gpu.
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

            // Asymmetric case 1: --no-gpu WITHOUT --compare-llamacpp -> tier=cpu compare=false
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
            #[cfg(feature = "inference")]
            {
                let os_err = std::net::TcpListener::bind(("127.0.0.1", occupied_port))
                    .expect_err("occupied")
                    .to_string();
                let expected =
                    format!("bind 127.0.0.1:{occupied_port} (tier=cpu compare=false): {os_err}");
                assert!(
                    matches!(&err_cpu, CliError::ValidationFailed(m) if m == &expected),
                    "expected '{expected}', got {err_cpu:?}"
                );
            }
            #[cfg(not(feature = "inference"))]
            assert!(
                matches!(&err_cpu, CliError::ValidationFailed(m) if m == "feature: apr profile --web requires `inference`"),
                "got {err_cpu:?}"
            );

            // Asymmetric case 2: --compare-llamacpp WITHOUT --no-gpu -> tier=webgpu compare=true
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
            #[cfg(feature = "inference")]
            {
                let os_err = std::net::TcpListener::bind(("127.0.0.1", occupied_port))
                    .expect_err("occupied")
                    .to_string();
                let expected =
                    format!("bind 127.0.0.1:{occupied_port} (tier=webgpu compare=true): {os_err}");
                assert!(
                    matches!(&err_cmp, CliError::ValidationFailed(m) if m == &expected),
                    "expected '{expected}', got {err_cmp:?}"
                );
            }
            #[cfg(not(feature = "inference"))]
            assert!(
                matches!(&err_cmp, CliError::ValidationFailed(m) if m == "feature: apr profile --web requires `inference`"),
                "got {err_cmp:?}"
            );

            let _ = done_tx.send(());
        })
        .expect("spawn");
    done_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("dispatch test must finish within 5s (kills port->0 hang)");
    drop(occupied);
}

#[test]
fn missing_inference_err_returns_exact_feature_error() {
    let err = missing_inference_err().expect_err("must fail without inference feature");
    assert!(
        matches!(&err, CliError::ValidationFailed(m) if m == "feature: apr profile --web requires `inference`"),
        "unexpected error: {err:?}"
    );
}

#[cfg(feature = "inference")]
#[tokio::test]
async fn banner_write_failure_ctrl_c_fail_closed_and_run_web_stays_alive() {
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

    // wait_signal_or_pend: Ok(()) completes immediately with empty log.
    let mut ok_log = Vec::new();
    tokio::time::timeout(
        Duration::from_millis(50),
        wait_signal_or_pend(async { Ok(()) }, &mut ok_log),
    )
    .await
    .expect("Ok signal must complete");
    assert!(ok_log.is_empty(), "Ok signal must not log error");

    // wait_signal_or_pend: Err logs exact message and pends (kills pending()->() and early return).
    let mut err_log = Vec::new();
    let timed_out = tokio::time::timeout(
        Duration::from_millis(50),
        wait_signal_or_pend(async { Err(io::Error::other("sigfail")) }, &mut err_log),
    )
    .await;
    assert!(timed_out.is_err(), "Err signal must pend forever");
    assert_eq!(
        String::from_utf8(err_log).expect("utf8 err log"),
        "apr profile --web ctrl_c error: sigfail; keeping server alive\n"
    );

    // wait_signal_or_pend with FailWriter must not panic and still pend (kills let _ = -> .expect() S6).
    let timed_out_fail = tokio::time::timeout(
        Duration::from_millis(50),
        wait_signal_or_pend(async { Err(io::Error::other("sigfail")) }, &mut FailWriter),
    )
    .await;
    assert!(
        timed_out_fail.is_err(),
        "Err signal with FailWriter must pend without panicking"
    );

    // run_web success path on ephemeral port 0 stays alive >200ms (kills shutdown -> async {} mutant M2).
    let model_path = tmp.path().to_path_buf();
    let (exited_tx, exited_rx) = std::sync::mpsc::channel::<Result<(), CliError>>();
    std::thread::Builder::new()
        .stack_size(8 * 1024 * 1024)
        .spawn(move || {
            let res = run_web(&model_path, false, 0, false);
            let _ = exited_tx.send(res);
        })
        .expect("spawn run_web");
    let early = exited_rx.recv_timeout(Duration::from_millis(200));
    assert!(
        early.is_err(),
        "run_web must remain alive serving on ephemeral port, exited early with: {early:?}"
    );
}
