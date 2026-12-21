#![cfg(all(unix, feature = "inference"))]
//! Subprocess E2E test for `apr profile --web` pinning real stderr banner + SIGINT graceful exit.

use std::io::{BufRead, BufReader};
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

#[test]
fn apr_profile_web_emits_stderr_banner_and_exits_cleanly_on_sigint() {
    let tmp = tempfile::NamedTempFile::new().expect("temp model file");
    let mut child = Command::new(env!("CARGO_BIN_EXE_apr"))
        .args([
            "profile",
            tmp.path().to_str().expect("utf8 path"),
            "--web",
            "--port",
            "0",
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn apr profile --web");

    let pid = child.id();
    let stderr = child.stderr.take().expect("piped stderr");
    let (line_tx, line_rx) = mpsc::channel::<String>();
    std::thread::spawn(move || {
        let mut reader = BufReader::new(stderr);
        let mut line = String::new();
        if reader.read_line(&mut line).is_ok() {
            let _ = line_tx.send(line);
        }
    });

    // Kills std::io::stderr() -> std::io::sink() in run_web.
    let banner = line_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("apr profile --web must emit listening banner to stderr within 5s");
    let port_str = banner
        .strip_prefix("apr profile --web listening on http://127.0.0.1:")
        .and_then(|s| s.strip_suffix(" (tier=webgpu compare=false)\n"))
        .unwrap_or_else(|| panic!("unexpected stderr banner: {banner:?}"));
    let port: u16 = port_str.parse().expect("valid u16 port");
    assert_ne!(port, 0);

    // Send SIGINT and assert clean exit 0 within 5s (kills tokio::signal::ctrl_c() -> pending()).
    let kill_status = Command::new("kill")
        .args(["-INT", &pid.to_string()])
        .status()
        .expect("send SIGINT");
    assert!(kill_status.success(), "kill -INT failed: {kill_status}");

    let deadline = Instant::now() + Duration::from_secs(5);
    let exit_status = loop {
        if let Some(st) = child.try_wait().expect("try_wait") {
            break st;
        }
        assert!(
            Instant::now() < deadline,
            "apr profile --web did not exit within 5s after SIGINT"
        );
        std::thread::sleep(Duration::from_millis(20));
    };
    assert!(
        exit_status.success(),
        "expected exit 0 on SIGINT, got {exit_status}"
    );
}
