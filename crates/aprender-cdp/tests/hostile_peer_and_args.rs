//! Hostile-peer wire tests, dialog race tests, and Chrome launch argument hardening tests
//! for `aprender-cdp`.

use aprender_cdp::{
    navigate_racing_dialog, navigate_racing_dialog_with_handler, CdpCommand, CdpMessage,
    CdpTransport, ChromeLaunchConfig, NavigateOutcome, PipeTransport, SessionId, TcpFallbackConfig,
    TransportError, MAX_CONSECUTIVE_EMPTY_FRAMES,
};
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::PathBuf;
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

#[tokio::test]
async fn frame_too_large_poisons_transport_and_blocks_smuggling() {
    let (client_read, mut chrome_write) = tokio::io::duplex(4096);
    let (_chrome_read, client_write) = tokio::io::duplex(4096);
    let mut transport = PipeTransport::with_max_frame_bytes(client_read, client_write, 128);

    // Send an oversized payload (>128 bytes) followed by a smuggled valid JSON frame.
    let mut hostile = vec![b'A'; 256];
    hostile.push(0u8);
    hostile.extend_from_slice(br#"{"id":1,"result":{"smuggled":true}}"#);
    hostile.push(0u8);
    chrome_write.write_all(&hostile).await.expect("write");

    let first = transport.recv().await;
    assert!(
        matches!(first, Err(TransportError::FrameTooLarge { limit: 128 })),
        "expected FrameTooLarge, got {first:?}"
    );

    // Subsequent recv MUST return Poisoned rather than parsing the smuggled tail.
    let second = transport.recv().await;
    assert!(
        matches!(second, Err(TransportError::Poisoned(_))),
        "expected Poisoned after FrameTooLarge, got {second:?}"
    );

    // Subsequent send MUST also fail closed with Poisoned.
    let send_res = transport.send(&CdpCommand::browser_get_version(1)).await;
    assert!(
        matches!(send_res, Err(TransportError::Poisoned(_))),
        "expected Poisoned on send, got {send_res:?}"
    );
}

#[tokio::test]
async fn consecutive_empty_frames_cap_prevents_spin_dos() {
    let (client_read, mut chrome_write) = tokio::io::duplex(4096);
    let (_chrome_read, client_write) = tokio::io::duplex(4096);
    let mut transport = PipeTransport::new(client_read, client_write);

    let zeros = vec![0u8; MAX_CONSECUTIVE_EMPTY_FRAMES + 2];
    chrome_write.write_all(&zeros).await.expect("write zeros");

    let err = transport.recv().await;
    assert!(
        matches!(
            err,
            Err(TransportError::TooManyEmptyFrames {
                limit: MAX_CONSECUTIVE_EMPTY_FRAMES
            })
        ),
        "expected TooManyEmptyFrames, got {err:?}"
    );

    let follow_up = transport.recv().await;
    assert!(
        matches!(follow_up, Err(TransportError::Poisoned(_))),
        "transport must stay poisoned after empty-frame spin"
    );
}

#[tokio::test]
async fn malformed_and_non_object_json_return_error_without_panicking() {
    let (client_read, mut chrome_write) = tokio::io::duplex(4096);
    let (_chrome_read, client_write) = tokio::io::duplex(4096);
    let mut transport = PipeTransport::new(client_read, client_write);

    chrome_write
        .write_all(b"{not valid json\0\"just-a-string\"\0[1,2,3]\0null\0")
        .await
        .expect("write");

    for case in ["broken", "string", "array", "null"] {
        let res = transport.recv().await;
        assert!(
            matches!(res, Err(TransportError::Json(_))),
            "case {case}: expected Json error, got {res:?}"
        );
    }
}

#[tokio::test]
async fn eof_mid_frame_returns_closed() {
    let (client_read, mut chrome_write) = tokio::io::duplex(4096);
    let (_chrome_read, client_write) = tokio::io::duplex(4096);
    let mut transport = PipeTransport::new(client_read, client_write);

    chrome_write
        .write_all(br#"{"id":1,"result":{"partial":true"#)
        .await
        .expect("partial write");
    drop(chrome_write);

    let res = transport.recv().await;
    assert!(
        matches!(res, Err(TransportError::Closed)),
        "expected Closed on EOF mid-frame, got {res:?}"
    );
}

#[tokio::test]
async fn navigate_racing_dialog_times_out_on_stalled_recv_and_stalled_send() {
    // 1. Stalled recv -> TimedOut
    let (client_read, _chrome_write) = tokio::io::duplex(4096);
    let (_chrome_read, client_write) = tokio::io::duplex(4096);
    let mut transport = PipeTransport::new(client_read, client_write);

    let res = navigate_racing_dialog(
        &mut transport,
        1,
        "https://www.coursera.org",
        None,
        Duration::from_millis(30),
    )
    .await
    .expect("timeout should not error");
    assert_eq!(res.outcome, NavigateOutcome::TimedOut);
    assert!(res.interleaved.is_empty());

    // 2. Stalled send (tiny 16-byte duplex buffer with no reader draining it) -> TimedOut
    let (client_read2, _chrome_write2) = tokio::io::duplex(16);
    let (_chrome_read2, client_write2) = tokio::io::duplex(16);
    let mut stalled_transport = PipeTransport::new(client_read2, client_write2);

    let send_timeout = navigate_racing_dialog(
        &mut stalled_transport,
        2,
        "https://www.coursera.org/very-long-url-that-exceeds-16-byte-pipe-buffer",
        None,
        Duration::from_millis(30),
    )
    .await
    .expect("stalled send must respect deadline");
    assert_eq!(send_timeout.outcome, NavigateOutcome::TimedOut);
}

#[tokio::test]
async fn navigate_racing_dialog_preserves_interleaved_and_checks_session_id() {
    let (client_read, mut chrome_write) = tokio::io::duplex(4096);
    let (_chrome_read, client_write) = tokio::io::duplex(4096);
    let mut transport = PipeTransport::new(client_read, client_write);

    let target_session = Some(SessionId("tab-1".to_string()));

    // Interleaved Fetch.requestPaused event
    let mut fetch_ev = br#"{"method":"Fetch.requestPaused","sessionId":"tab-1","params":{"requestId":"r-1","request":{"url":"https://www.coursera.org"}}}"#.to_vec();
    fetch_ev.push(0u8);
    // Response with matching id=10 but WRONG sessionId ("tab-2") -> MUST NOT match!
    let mut wrong_session_resp =
        br#"{"id":10,"sessionId":"tab-2","result":{"frameId":"wrong"}}"#.to_vec();
    wrong_session_resp.push(0u8);
    // Matching response with id=10 AND sessionId="tab-1"
    let mut right_resp = br#"{"id":10,"sessionId":"tab-1","result":{"frameId":"right"}}"#.to_vec();
    right_resp.push(0u8);

    chrome_write.write_all(&fetch_ev).await.expect("write");
    chrome_write
        .write_all(&wrong_session_resp)
        .await
        .expect("write");
    chrome_write.write_all(&right_resp).await.expect("write");

    let res = navigate_racing_dialog(
        &mut transport,
        10,
        "https://www.coursera.org",
        target_session,
        Duration::from_secs(2),
    )
    .await
    .expect("navigated");

    match res.outcome {
        NavigateOutcome::Navigated(resp) => {
            assert_eq!(resp.id, 10);
            assert_eq!(resp.session_id, Some(SessionId("tab-1".to_string())));
            assert_eq!(resp.result.expect("result")["frameId"], "right");
        }
        other => panic!("expected Navigated, got {other:?}"),
    }
    assert_eq!(
        res.interleaved.len(),
        2,
        "Fetch.requestPaused and wrong-session response must both be preserved"
    );
    assert!(matches!(
        &res.interleaved[0],
        CdpMessage::Event(ev) if ev.method == "Fetch.requestPaused"
    ));
    assert!(matches!(
        &res.interleaved[1],
        CdpMessage::Response(r) if r.session_id == Some(SessionId("tab-2".to_string()))
    ));
}

#[tokio::test]
async fn navigate_racing_dialog_with_handler_responds_to_fetch_request_paused() {
    let (client_read, mut chrome_write) = tokio::io::duplex(4096);
    let (mut chrome_read, client_write) = tokio::io::duplex(4096);
    let mut transport = PipeTransport::new(client_read, client_write);

    let session = Some(SessionId("tab-fetch".to_string()));

    // Spawn mock Chrome peer that requires Fetch.continueRequest before replying to Page.navigate.
    let peer = tokio::spawn(async move {
        let mut buf = vec![0u8; 512];
        let n = chrome_read.read(&mut buf).await.expect("read nav");
        assert!(n > 0);

        let mut paused = br#"{"method":"Fetch.requestPaused","sessionId":"tab-fetch","params":{"requestId":"req-99"}}"#.to_vec();
        paused.push(0u8);
        chrome_write.write_all(&paused).await.expect("send paused");

        let n2 = chrome_read.read(&mut buf).await.expect("read continue");
        let reply: serde_json::Value =
            serde_json::from_slice(&buf[..n2 - 1]).expect("parse continue");
        assert_eq!(reply["method"], "Fetch.continueRequest");
        assert_eq!(reply["params"]["requestId"], "req-99");

        let mut nav_ok =
            br#"{"id":77,"sessionId":"tab-fetch","result":{"frameId":"f-ok"}}"#.to_vec();
        nav_ok.push(0u8);
        chrome_write.write_all(&nav_ok).await.expect("send nav_ok");
    });

    let outcome = navigate_racing_dialog_with_handler(
        &mut transport,
        77,
        "https://www.coursera.org",
        session.clone(),
        Duration::from_secs(2),
        |msg| match msg {
            CdpMessage::Event(ev) if ev.method == "Fetch.requestPaused" => {
                let req_id = ev.params["requestId"].as_str().unwrap_or("");
                Some(CdpCommand::fetch_continue(78, req_id, session.clone()))
            }
            _ => None,
        },
    )
    .await
    .expect("no deadlock with Fetch.enable");

    peer.await.expect("peer task");
    assert!(matches!(outcome, NavigateOutcome::Navigated(_)));
}

#[test]
fn chrome_args_and_tcp_fallback_hardening() {
    // Valid TCP fallback builds allowlisted args and exposes getters
    let loopback = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 9222);
    let tcp = TcpFallbackConfig::new(loopback, "token_alpha_0123456789".to_string())
        .expect("valid tcp fallback");
    assert_eq!(tcp.bind_addr(), loopback);
    assert_eq!(tcp.allow_origin_token(), "token_alpha_0123456789");

    let mut cfg =
        ChromeLaunchConfig::pipe_primary(PathBuf::from("/var/lib/apr-browser/profiles/test"), true)
            .expect("valid");
    cfg.tcp_fallback = Some(tcp);
    let args = cfg.build_args().expect("valid tcp args");
    assert!(args.contains(&"--remote-debugging-address=127.0.0.1".to_string()));
    assert!(args.contains(&"--remote-debugging-port=9222".to_string()));
    assert!(args.contains(&"--remote-allow-origins=token_alpha_0123456789".to_string()));

    // Forbidden paths: //tmp, /var/tmp, /dev/shm, relative, ..
    for bad_dir in [
        "//tmp/evil",
        "///tmp/evil",
        "/var/tmp/evil",
        "//var//tmp/evil",
        "/dev/shm/evil",
        "relative/profile",
        "/var/lib/apr/../tmp/evil",
    ] {
        assert!(
            ChromeLaunchConfig::pipe_primary(PathBuf::from(bad_dir), true).is_err(),
            "dir {bad_dir} must be rejected"
        );
    }

    // Two-arg switch bypasses must be rejected
    let bad_arg_lists: &[&[&str]] = &[
        &["--user-data-dir", "/tmp/evil"],
        &["--user-data-dir", "//tmp/evil"],
        &["--user-data-dir", "/var/tmp/evil"],
        &["--user-data-dir", "/dev/shm/evil"],
        &["--user-data-dir=//tmp/evil"],
        &["--user-data-dir=/var/tmp/evil"],
        &["--user-data-dir=/dev/shm/evil"],
        &["--user-data-dir"],
        &["--remote-allow-origins", "*"],
        &["--remote-allow-origins", "https://good.test,*"],
        &["--remote-allow-origins=*"],
        &["--remote-allow-origins"],
    ];
    for list in bad_arg_lists {
        let owned: Vec<String> = list.iter().map(|s| (*s).to_string()).collect();
        assert!(
            ChromeLaunchConfig::reject_forbidden_switches(&owned).is_err(),
            "switch list {owned:?} must be rejected"
        );
    }
}

#[cfg(unix)]
#[test]
fn chrome_args_rejects_non_utf8_user_data_dir() {
    use std::ffi::OsString;
    use std::os::unix::ffi::OsStringExt;

    let bad_os = OsString::from_vec(b"/var/lib/apr/\xff/profile".to_vec());
    let bad_path = PathBuf::from(bad_os);
    assert!(ChromeLaunchConfig::pipe_primary(bad_path, true).is_err());
}

#[test]
fn refuse_stale_devtools_active_port_fails_closed_on_non_notfound_error() {
    let unique = format!(
        "apr-cdp-port-check-{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos())
    );
    let tmp_dir = std::env::temp_dir().join(unique);
    std::fs::create_dir_all(&tmp_dir).expect("mkdir");

    // Clean directory without DevToolsActivePort -> Ok(())
    assert!(TcpFallbackConfig::refuse_stale_devtools_active_port(&tmp_dir).is_ok());

    // Passing a regular file as user_data_dir triggers ENOTDIR (not NotFound) -> MUST fail closed
    let not_a_dir = tmp_dir.join("regular-file");
    std::fs::write(&not_a_dir, "not a dir").expect("write file");
    let err = TcpFallbackConfig::refuse_stale_devtools_active_port(&not_a_dir);
    let _ = std::fs::remove_dir_all(&tmp_dir);
    assert!(
        err.is_err(),
        "non-NotFound symlink_metadata error must fail closed"
    );
}
