use super::*;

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
    assert!(matches!(
        run_web(missing, false, 0, false),
        Err(CliError::FileNotFound(_))
    ));

    let tmp = tempfile::NamedTempFile::new().expect("temp file");
    let gpu = sample_snapshot(tmp.path(), false, true);
    assert_eq!(gpu.backend, "webgpu");
    assert!(gpu.compare_llamacpp);
    assert_eq!(gpu.model, tmp.path().display().to_string());

    let cpu = sample_snapshot(tmp.path(), true, false);
    assert_eq!(cpu.backend, "cpu");
    assert!(!cpu.compare_llamacpp);

    let names: Vec<&str> = gpu.hotspots.iter().map(|h| h.name.as_str()).collect();
    assert_eq!(names, vec!["q4k&matvec<\"attn\">", "ffn_gate", "rms_norm"]);
}

#[cfg(feature = "inference")]
#[tokio::test]
async fn router_pins_all_five_routes_headers_escaping_sse_json_and_errors() {
    use axum::body::Body;
    use axum::http::{Method, Request, StatusCode};
    use tower::ServiceExt;

    let dir = tempfile::tempdir().expect("tempdir");
    let special_model = dir.path().join("m&a<\"b\">é.gguf");
    std::fs::write(&special_model, b"stub").expect("write special model");

    let mut snap = sample_snapshot(&special_model, false, true);
    snap.backend = "gpu&<\"x\">".to_string();
    let model_esc = esc(&snap.model);
    assert!(model_esc.contains("m&amp;a&lt;&quot;b&quot;&gt;é.gguf"));

    let app = build_router(snap.clone());

    // GET / -> exact HTML + COOP/COEP + Content-Type.
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/")
                .body(Body::empty())
                .expect("req"),
        )
        .await
        .expect("oneshot /");
    assert_eq!(res.status(), StatusCode::OK);
    assert_eq!(
        res.headers().get("content-type").expect("ct"),
        "text/html; charset=utf-8"
    );
    assert_eq!(
        res.headers()
            .get("cross-origin-opener-policy")
            .expect("coop"),
        "same-origin"
    );
    assert_eq!(
        res.headers()
            .get("cross-origin-embedder-policy")
            .expect("coep"),
        "require-corp"
    );
    let body = String::from_utf8(
        axum::body::to_bytes(res.into_body(), usize::MAX)
            .await
            .expect("bytes")
            .to_vec(),
    )
    .expect("utf8");
    let expected_root = format!(
        "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\"><title>apr profile --web</title><style>body{{margin:0;padding:12px 16px;background:#0b1020;color:#e5eefc;font:13px ui-monospace,monospace}}.bar{{display:flex;gap:12px;padding-left:12px}}</style></head><body><header class=\"bar\"><span>apr profile --web</span><span>tier: gpu&amp;&lt;&quot;x&quot;&gt;</span><span>compare: llamacpp</span><span>apr_tps: 142.5</span><a href=\"/api/export.json\">Export JSON Log</a><a href=\"/static-report\">Static Report</a></header><main><section id=\"stage\" data-stream=\"/api/trace/stream\">Model: {model_esc}</section><aside>p50: 7.02 ms | p99: 9.45 ms | hotspots: 3</aside></main></body></html>"
    );
    assert_eq!(body, expected_root);

    // Single-mode badge when compare_llamacpp == false.
    let single_app = build_router(sample_snapshot(&special_model, true, false));
    let single_res = single_app
        .oneshot(
            Request::builder()
                .uri("/?tab=1")
                .body(Body::empty())
                .expect("req"),
        )
        .await
        .expect("oneshot single");
    let single_body = String::from_utf8(
        axum::body::to_bytes(single_res.into_body(), usize::MAX)
            .await
            .expect("bytes")
            .to_vec(),
    )
    .expect("utf8");
    assert!(single_body.contains("<span>tier: cpu</span><span>mode: single</span>"));

    // GET /api/trace/stream -> exact SSE headers + single-line JSON.
    let sse_res = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/trace/stream")
                .body(Body::empty())
                .expect("req"),
        )
        .await
        .expect("oneshot sse");
    assert_eq!(sse_res.status(), StatusCode::OK);
    assert_eq!(
        sse_res.headers().get("content-type").expect("ct"),
        "text/event-stream"
    );
    assert_eq!(
        sse_res.headers().get("cache-control").expect("cc"),
        "no-cache"
    );
    let sse_body = String::from_utf8(
        axum::body::to_bytes(sse_res.into_body(), usize::MAX)
            .await
            .expect("bytes")
            .to_vec(),
    )
    .expect("utf8");
    let sse_json = sse_body
        .strip_prefix("event: trace\ndata: ")
        .and_then(|s| s.strip_suffix("\n\n"))
        .expect("sse frame");
    assert!(!sse_json.contains('\n'), "SSE payload must be single-line");
    assert_eq!(
        serde_json::from_str::<ProfileWebSnapshot>(sse_json).expect("decode sse"),
        snap
    );

    // GET /api/trace/snapshot & /api/export.json -> Cache-Control + valid JSON.
    for path in ["/api/trace/snapshot", "/api/export.json"] {
        let r = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri(path)
                    .body(Body::empty())
                    .expect("req"),
            )
            .await
            .expect("oneshot json");
        assert_eq!(r.status(), StatusCode::OK);
        assert_eq!(
            r.headers().get("content-type").expect("ct"),
            "application/json"
        );
        assert_eq!(r.headers().get("cache-control").expect("cc"), "no-cache");
        let b = axum::body::to_bytes(r.into_body(), usize::MAX)
            .await
            .expect("bytes");
        assert_eq!(
            serde_json::from_slice::<ProfileWebSnapshot>(&b).expect("decode json"),
            snap
        );
    }

    // GET /static-report -> exact HTML-escaped table, no COOP header.
    let rep_res = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/static-report")
                .body(Body::empty())
                .expect("req"),
        )
        .await
        .expect("oneshot report");
    assert_eq!(rep_res.status(), StatusCode::OK);
    assert_eq!(
        rep_res.headers().get("content-type").expect("ct"),
        "text/html; charset=utf-8"
    );
    assert!(rep_res
        .headers()
        .get("cross-origin-opener-policy")
        .is_none());
    let rep_body = String::from_utf8(
        axum::body::to_bytes(rep_res.into_body(), usize::MAX)
            .await
            .expect("bytes")
            .to_vec(),
    )
    .expect("utf8");
    let expected_rep = format!(
        "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\"><title>apr profile static report</title></head><body><h1>{model_esc}</h1><table><tbody><tr><td>q4k&amp;matvec&lt;&quot;attn&quot;&gt;</td><td>4.20</td><td>59.8%</td><td>+1.85</td></tr><tr><td>ffn_gate</td><td>1.50</td><td>21.4%</td><td>+0.10</td></tr><tr><td>rms_norm</td><td>0.40</td><td>5.7%</td><td>+0.10</td></tr></tbody></table></body></html>"
    );
    assert_eq!(rep_body, expected_rep);

    // 404 Not Found and 405 Method Not Allowed handled by axum.
    let r404 = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/../../etc/passwd")
                .body(Body::empty())
                .expect("req"),
        )
        .await
        .expect("oneshot 404");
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
        .expect("oneshot 405");
    assert_eq!(r405.status(), StatusCode::METHOD_NOT_ALLOWED);
}

#[cfg(feature = "inference")]
#[tokio::test]
async fn serve_with_shutdown_binds_loopback_and_exits_cleanly() {
    use std::net::{IpAddr, Ipv4Addr};
    use std::time::Duration;

    let tmp = tempfile::NamedTempFile::new().expect("temp file");
    let snap = sample_snapshot(tmp.path(), false, true);

    let (tx, rx) = tokio::sync::oneshot::channel::<()>();
    tx.send(()).expect("send immediate shutdown");
    let mut out = Vec::new();
    let bound = tokio::time::timeout(
        Duration::from_secs(2),
        serve_with_shutdown(snap.clone(), 0, &mut out, async {
            let _ = rx.await;
        }),
    )
    .await
    .expect("serve_with_shutdown must not hang")
    .expect("serve_with_shutdown ok");
    assert_eq!(bound.ip(), IpAddr::V4(Ipv4Addr::LOCALHOST));
    assert_ne!(bound.port(), 0);
    assert_eq!(
        String::from_utf8(out).expect("utf8 banner"),
        format!(
            "apr profile --web listening on http://127.0.0.1:{} (tier=webgpu compare=true)\n",
            bound.port()
        )
    );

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
            // Under inference: matches exact OS AddrInUse error (kills enable_all() deletion, S1/S2/S3).
            // Without inference: asserts clean feature-required ValidationFailed.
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
                let expected = format!("bind 127.0.0.1:{occupied_port} (tier=cpu compare=false): {os_err}");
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
            // Kills dispatch_analysis.rs *compare_llamacpp -> false and validate.rs swap.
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
                let expected = format!("bind 127.0.0.1:{occupied_port} (tier=webgpu compare=true): {os_err}");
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
async fn banner_write_failure_and_ctrl_c_error_fail_closed() {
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
        matches!(&err, CliError::ValidationFailed(m) if m == "profile-web: diskfull"),
        "expected 'profile-web: diskfull', got {err:?}"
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
}
