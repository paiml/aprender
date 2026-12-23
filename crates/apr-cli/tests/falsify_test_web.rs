use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

fn apr_bin() -> String {
    std::env::var("APR_BIN").unwrap_or_else(|_| env!("CARGO_BIN_EXE_apr").into())
}

struct RunOut {
    code: Option<i32>,
    stdout: String,
    stderr: String,
}

impl RunOut {
    fn combined(&self) -> String {
        format!("{}\n{}", self.stdout, self.stderr)
    }
}

fn run_apr(args: &[&str], timeout: Duration) -> RunOut {
    let mut child = Command::new(apr_bin())
        .args(args)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn apr");
    let mut out_pipe = child.stdout.take().expect("stdout pipe");
    let mut err_pipe = child.stderr.take().expect("stderr pipe");
    let t_out = thread::spawn(move || {
        let mut s = String::new();
        let _ = out_pipe.read_to_string(&mut s);
        s
    });
    let t_err = thread::spawn(move || {
        let mut s = String::new();
        let _ = err_pipe.read_to_string(&mut s);
        s
    });
    let deadline = Instant::now() + timeout;
    let status = loop {
        if let Some(st) = child.try_wait().expect("try_wait") {
            break st;
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            panic!("apr timed out after {timeout:?} for args {args:?}");
        }
        thread::sleep(Duration::from_millis(25));
    };
    RunOut {
        code: status.code(),
        stdout: t_out.join().expect("join stdout"),
        stderr: t_err.join().expect("join stderr"),
    }
}

struct TestServer {
    url: String,
    stop: Arc<AtomicBool>,
    addr: SocketAddr,
}

impl TestServer {
    fn start(body: &str) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind 127.0.0.1:0");
        let addr = listener.local_addr().expect("local_addr");
        let html = format!(
            "<!doctype html><html><head><meta charset=\"utf-8\"><link rel=\"icon\" href=\"data:,\"></head><body>{body}</body></html>"
        );
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        thread::spawn(move || {
            for stream in listener.incoming() {
                if stop_bg.load(Ordering::Relaxed) {
                    break;
                }
                let Ok(mut sock) = stream else { break };
                let _ = sock.set_read_timeout(Some(Duration::from_millis(500)));
                let mut buf = [0u8; 4096];
                let _ = sock.read(&mut buf);
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{html}",
                    html.len()
                );
                let _ = sock.write_all(resp.as_bytes());
                let _ = sock.flush();
            }
        });
        Self {
            url: format!("http://{addr}/"),
            stop,
            addr,
        }
    }
}

impl Drop for TestServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        let _ = TcpStream::connect(self.addr);
    }
}

fn write_list(dir: &tempfile::TempDir, yaml: &str) -> PathBuf {
    let p = dir.path().join("list.yaml");
    std::fs::write(&p, yaml).expect("write list.yaml");
    p
}

#[test]
fn nonexistent_chrome_fails_with_no_browser() {
    let dir = tempfile::tempdir().expect("tempdir");
    let list = write_list(
        &dir,
        "controls:\n  - {name: add, selector: '#add', action: click, expect: {selector: '#c', text: '1'}}\n",
    );
    let list_s = list.to_str().expect("utf8 path");
    let out = run_apr(
        &[
            "test",
            "web",
            "http://127.0.0.1:1/",
            "--list",
            list_s,
            "--chrome",
            "/nonexistent/chrome",
        ],
        Duration::from_secs(20),
    );
    assert_ne!(
        out.code,
        Some(0),
        "must fail without chrome: {}",
        out.combined()
    );
    assert!(
        out.combined().contains("no browser"),
        "expected 'no browser' in output: {}",
        out.combined()
    );
}

#[test]
fn invalid_list_file_fails() {
    let dir = tempfile::tempdir().expect("tempdir");
    let list = write_list(&dir, "controls: []\n");
    let list_s = list.to_str().expect("utf8 path");
    let out = run_apr(
        &["test", "web", "http://127.0.0.1:1/", "--list", list_s],
        Duration::from_secs(15),
    );
    assert_ne!(
        out.code,
        Some(0),
        "invalid list must fail: {}",
        out.combined()
    );
}

#[test]
#[ignore = "NOT RUN: needs a real Chrome; run with --ignored"]
fn two_controls_and_one_value_pass() {
    let srv = TestServer::start(
        r##"<button id="add">+</button><button id="tog" aria-pressed="false">T</button><span id="count">0</span>
        <script>
          let n = 0;
          add.addEventListener('click', () => { count.textContent = String(++n); });
          tog.addEventListener('click', () => { tog.setAttribute('aria-pressed', 'true'); });
        </script>"##,
    );
    let dir = tempfile::tempdir().expect("tempdir");
    let list = write_list(
        &dir,
        r##"
controls:
  - {name: add, selector: "#add", action: click, expect: {selector: "#count", text: "1"}}
  - {name: tog, selector: "#tog", action: click, expect: {selector: "#tog", attribute: aria-pressed, equals: "true"}}
values:
  - {name: count, selector: "#count"}
"##,
    );
    let out = run_apr(
        &[
            "test",
            "web",
            &srv.url,
            "--list",
            list.to_str().expect("utf8"),
        ],
        Duration::from_secs(30),
    );
    assert_eq!(out.code, Some(0), "expected exit 0: {}", out.combined());
    assert!(
        out.stdout.contains("2 of 2 controls"),
        "stdout: {}",
        out.stdout
    );
    assert!(
        out.stdout.contains("1 of 1 values"),
        "stdout: {}",
        out.stdout
    );
}

#[test]
#[ignore = "NOT RUN: needs a real Chrome; run with --ignored"]
fn unlisted_third_button_fails_and_names_id() {
    let srv = TestServer::start(
        r##"<button id="b1">1</button><button id="b2">2</button><button id="rogue_btn">3</button><span id="out">0</span>
        <script>
          b1.onclick = () => out.textContent = '1';
          b2.onclick = () => out.textContent = '2';
        </script>"##,
    );
    let dir = tempfile::tempdir().expect("tempdir");
    let list = write_list(
        &dir,
        r##"
controls:
  - {name: b1, selector: "#b1", action: click, expect: {selector: "#out", text: "1"}}
  - {name: b2, selector: "#b2", action: click, expect: {selector: "#out", text: "2"}}
"##,
    );
    let out = run_apr(
        &[
            "test",
            "web",
            &srv.url,
            "--list",
            list.to_str().expect("utf8"),
        ],
        Duration::from_secs(30),
    );
    assert_ne!(
        out.code,
        Some(0),
        "unlisted button must fail: {}",
        out.combined()
    );
    assert!(
        out.combined().contains("rogue_btn"),
        "must name rogue_btn: {}",
        out.combined()
    );
}

#[test]
#[ignore = "NOT RUN: needs a real Chrome; run with --ignored"]
fn wrong_expect_missing_selector_and_console_error_fail() {
    let srv = TestServer::start(
        r##"<button id="ok">Ok</button><span id="out">0</span>
        <script>ok.onclick = () => out.textContent = '1';</script>"##,
    );
    let dir = tempfile::tempdir().expect("tempdir");
    let wrong = write_list(
        &dir,
        "controls:\n  - {name: wrong_ctl, selector: '#ok', action: click, expect: {selector: '#out', text: '999'}}\n",
    );
    let r1 = run_apr(
        &[
            "test",
            "web",
            &srv.url,
            "--list",
            wrong.to_str().expect("utf8"),
        ],
        Duration::from_secs(30),
    );
    assert_ne!(r1.code, Some(0), "wrong text must fail: {}", r1.combined());
    assert!(r1.combined().contains("saw '1'"), "{}", r1.combined());
    assert!(
        r1.combined().contains("wrong_ctl"),
        "must name wrong_ctl: {}",
        r1.combined()
    );

    let missing = write_list(
        &dir,
        "controls:\n  - {name: ghost_ctl, selector: '#missing', action: click, expect: {selector: '#out', text: '1'}}\n",
    );
    let r2 = run_apr(
        &[
            "test",
            "web",
            &srv.url,
            "--list",
            missing.to_str().expect("utf8"),
        ],
        Duration::from_secs(30),
    );
    assert_ne!(
        r2.code,
        Some(0),
        "missing selector must fail: {}",
        r2.combined()
    );
    assert!(
        r2.combined().contains("ghost_ctl"),
        "must name ghost_ctl: {}",
        r2.combined()
    );

    let srv_err = TestServer::start(
        r##"<button id="ok">Ok</button><span id="out">0</span>
        <script>
          console.error('boom-marker-42');
          ok.onclick = () => out.textContent = '1';
        </script>"##,
    );
    let good = write_list(
        &dir,
        "controls:\n  - {name: ok, selector: '#ok', action: click, expect: {selector: '#out', text: '1'}}\n",
    );
    let r3 = run_apr(
        &[
            "test",
            "web",
            &srv_err.url,
            "--list",
            good.to_str().expect("utf8"),
        ],
        Duration::from_secs(30),
    );
    assert_ne!(
        r3.code,
        Some(0),
        "console.error must fail: {}",
        r3.combined()
    );
    assert!(
        r3.combined().contains("boom-marker-42"),
        "must print console message: {}",
        r3.combined()
    );
}

#[test]
#[ignore = "NOT RUN: needs a real Chrome; run with --ignored"]
fn clickable_div_without_tabindex_fails_tab_check() {
    let srv = TestServer::start(
        r##"<div id="tap">Tap</div><span id="out">0</span>
        <script>tap.addEventListener('click', () => out.textContent = '1');</script>"##,
    );
    let dir = tempfile::tempdir().expect("tempdir");
    let list = write_list(
        &dir,
        "controls:\n  - {name: tap, selector: '#tap', action: click, expect: {selector: '#out', text: '1'}}\n",
    );
    let out = run_apr(
        &[
            "test",
            "web",
            &srv.url,
            "--list",
            list.to_str().expect("utf8"),
        ],
        Duration::from_secs(30),
    );
    assert_ne!(
        out.code,
        Some(0),
        "non-tabbable div must fail: {}",
        out.combined()
    );
    assert!(
        out.combined().contains("Tab"),
        "must mention Tab: {}",
        out.combined()
    );
}

#[test]
#[ignore = "NOT RUN: needs a real Chrome; run with --ignored"]
fn unnamed_div_with_click_listener_fails() {
    let srv = TestServer::start(
        r##"<button id="ok">Ok</button><div id="sneaky">Sneaky</div><span id="out">0</span>
        <script>
          ok.addEventListener('click', () => out.textContent = '1');
          sneaky.addEventListener('click', () => {});
        </script>"##,
    );
    let dir = tempfile::tempdir().expect("tempdir");
    let list = write_list(
        &dir,
        "controls:\n  - {name: ok, selector: '#ok', action: click, expect: {selector: '#out', text: '1'}}\n",
    );
    let out = run_apr(
        &[
            "test",
            "web",
            &srv.url,
            "--list",
            list.to_str().expect("utf8"),
        ],
        Duration::from_secs(30),
    );
    assert_ne!(
        out.code,
        Some(0),
        "unnamed clickable div must fail: {}",
        out.combined()
    );
    assert!(
        out.combined().contains("control not in the list"),
        "must flag unlisted control: {}",
        out.combined()
    );
}

#[test]
#[ignore = "NOT RUN: needs a real Chrome; run with --ignored"]
fn key_and_type_controls_pass() {
    let srv = TestServer::start(
        r##"<input id="box" type="text"><button id="go">Go</button><span id="out"></span>
        <script>
          box.addEventListener('input', () => out.textContent = box.value);
          go.addEventListener('click', () => out.textContent = 'done');
        </script>"##,
    );
    let dir = tempfile::tempdir().expect("tempdir");
    let list = write_list(
        &dir,
        r##"
controls:
  - {name: box, selector: "#box", action: type, value: "hello", expect: {selector: "#out", text: "hello"}}
  - {name: go, selector: "#go", action: key, value: Space, expect: {selector: "#out", text: "done"}}
"##,
    );
    let out = run_apr(
        &[
            "test",
            "web",
            &srv.url,
            "--list",
            list.to_str().expect("utf8"),
        ],
        Duration::from_secs(30),
    );
    assert_eq!(
        out.code,
        Some(0),
        "key + type controls must pass: {}",
        out.combined()
    );
    assert!(
        out.stdout.contains("2 of 2 controls"),
        "stdout: {}",
        out.stdout
    );
}

#[test]
#[ignore = "NOT RUN: needs a real Chrome; run with --ignored"]
fn json_output_agrees_with_exit_code_for_pass_and_fail() {
    let srv = TestServer::start(
        r##"<button id="ok">Ok</button><span id="out">0</span>
        <script>ok.onclick = () => out.textContent = '1';</script>"##,
    );
    let dir = tempfile::tempdir().expect("tempdir");
    let pass_list = write_list(
        &dir,
        "controls:\n  - {name: ok, selector: '#ok', action: click, expect: {selector: '#out', text: '1'}}\n",
    );
    let r_pass = run_apr(
        &[
            "--json",
            "test",
            "web",
            &srv.url,
            "--list",
            pass_list.to_str().expect("utf8"),
        ],
        Duration::from_secs(30),
    );
    assert_eq!(
        r_pass.code,
        Some(0),
        "passing json must exit 0: {}",
        r_pass.combined()
    );
    let j_pass: serde_json::Value =
        serde_json::from_str(&r_pass.stdout).expect("stdout must be JSON");
    assert_eq!(j_pass["passed"], true);
    assert_eq!(j_pass["controls"]["ok"], 1);
    assert_eq!(j_pass["controls"]["total"], 1);
    assert_eq!(j_pass["lines"].as_array().expect("lines array").len(), 1);

    let fail_list = write_list(
        &dir,
        "controls:\n  - {name: ok, selector: '#ok', action: click, expect: {selector: '#out', text: 'wrong'}}\n",
    );
    let r_fail = run_apr(
        &[
            "--json",
            "test",
            "web",
            &srv.url,
            "--list",
            fail_list.to_str().expect("utf8"),
        ],
        Duration::from_secs(30),
    );
    assert_ne!(
        r_fail.code,
        Some(0),
        "failing json must exit non-zero: {}",
        r_fail.combined()
    );
    let j_fail: serde_json::Value =
        serde_json::from_str(&r_fail.stdout).expect("failing stdout must still be JSON only");
    assert_eq!(j_fail["passed"], false);
    assert_eq!(j_fail["controls"]["ok"], 0);
    assert_eq!(j_fail["controls"]["total"], 1);
    assert_eq!(j_fail["lines"].as_array().expect("lines array").len(), 1);
}
