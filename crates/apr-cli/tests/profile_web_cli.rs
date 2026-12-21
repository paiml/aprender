#![cfg(all(unix, feature = "inference"))]
//! Subprocess E2E test for `apr profile --web` pinning real stderr banner + SIGINT graceful exit.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::process::{Child, Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

struct ChildGuard(Child);
impl Drop for ChildGuard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

#[test]
fn apr_profile_web_emits_stderr_banner_and_exits_cleanly_on_sigint() {
    let tmp = tempfile::NamedTempFile::new().expect("temp model file");
    let mut guard = ChildGuard(
        Command::new(env!("CARGO_BIN_EXE_apr"))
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
            .expect("spawn apr profile --web"),
    );

    let pid = guard.0.id();
    let stderr = guard.0.stderr.take().expect("piped stderr");
    let (line_tx, line_rx) = mpsc::channel::<String>();
    // Drain stderr continuously until EOF (skipping any pre-banner warnings, preventing EPIPE).
    std::thread::spawn(move || {
        let mut reader = BufReader::new(stderr);
        let mut line = String::new();
        let mut sent = false;
        while let Ok(n) = reader.read_line(&mut line) {
            if n == 0 {
                break;
            }
            if !sent && line.starts_with("apr profile --web listening on ") {
                let _ = line_tx.send(line.clone());
                sent = true;
            }
            line.clear();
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

    // Probe GET /api/trace/snapshot so axum::serve has actively polled its event loop + ctrl_c registration.
    let mut stream = TcpStream::connect(("127.0.0.1", port)).expect("connect to live server");
    stream
        .set_read_timeout(Some(Duration::from_secs(2)))
        .expect("set timeout");
    stream
        .write_all(
            b"GET /api/trace/snapshot HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
        )
        .expect("write probe");
    let mut resp = Vec::new();
    stream.read_to_end(&mut resp).expect("read probe");
    assert!(
        String::from_utf8_lossy(&resp).starts_with("HTTP/1.1 200 OK\r\n"),
        "live probe failed"
    );

    // Send SIGINT via POSIX /bin/sh builtin `kill` (zero unsafe, zero PATH/procps dependency).
    let sig_status = Command::new("/bin/sh")
        .args(["-c", r#"kill -INT "$1""#, "_", &pid.to_string()])
        .status()
        .expect("invoke /bin/sh builtin kill -INT");
    assert!(sig_status.success(), "kill -INT failed: {sig_status}");

    let deadline = Instant::now() + Duration::from_secs(5);
    let exit_status = loop {
        if let Some(st) = guard.0.try_wait().expect("try_wait") {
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

#[test]
fn apr_profile_web_takes_precedence_over_ci_assertions() {
    let tmp = tempfile::NamedTempFile::new().expect("temp model file");
    let mut guard = ChildGuard(
        Command::new(env!("CARGO_BIN_EXE_apr"))
            .args([
                "profile",
                tmp.path().to_str().expect("utf8 path"),
                "--web",
                "--port",
                "0",
                "--assert-throughput",
                "1",
            ])
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn apr profile --web --assert-throughput 1"),
    );

    let pid = guard.0.id();
    let stderr = guard.0.stderr.take().expect("piped stderr");
    let (line_tx, line_rx) = mpsc::channel::<String>();
    std::thread::spawn(move || {
        let mut reader = BufReader::new(stderr);
        let mut line = String::new();
        let mut sent = false;
        while let Ok(n) = reader.read_line(&mut line) {
            if n == 0 {
                break;
            }
            if !sent && line.starts_with("apr profile --web listening on ") {
                let _ = line_tx.send(line.clone());
                sent = true;
            }
            line.clear();
        }
    });

    let banner = line_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("--web must take precedence over --assert-throughput and emit banner");
    let port_str = banner
        .strip_prefix("apr profile --web listening on http://127.0.0.1:")
        .and_then(|s| s.strip_suffix(" (tier=webgpu compare=false)\n"))
        .unwrap_or_else(|| panic!("unexpected stderr banner: {banner:?}"));
    let port: u16 = port_str.parse().expect("valid u16 port");
    assert_ne!(port, 0);

    let mut stream = TcpStream::connect(("127.0.0.1", port)).expect("connect");
    stream
        .set_read_timeout(Some(Duration::from_secs(2)))
        .expect("timeout");
    stream
        .write_all(
            b"GET /api/trace/snapshot HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
        )
        .expect("write");
    let mut resp = Vec::new();
    stream.read_to_end(&mut resp).expect("read");
    assert!(String::from_utf8_lossy(&resp).starts_with("HTTP/1.1 200 OK\r\n"));

    let sig_status = Command::new("/bin/sh")
        .args(["-c", r#"kill -INT "$1""#, "_", &pid.to_string()])
        .status()
        .expect("kill -INT");
    assert!(sig_status.success());

    let deadline = Instant::now() + Duration::from_secs(5);
    let exit_status = loop {
        if let Some(st) = guard.0.try_wait().expect("try_wait") {
            break st;
        }
        assert!(Instant::now() < deadline, "did not exit after SIGINT");
        std::thread::sleep(Duration::from_millis(20));
    };
    assert!(exit_status.success(), "expected exit 0, got {exit_status}");
}
