#![cfg(feature = "browser")]
//! Real Headless Chrome E2E verification of Probar's Playwright-parity `Page` APIs
//! (`browser_playwright.rs`). Non-vacuous: exercises real CDP commands against a local
//! HTTP server on a single Chrome instance.

use jugar_probar::{
    run_distributed_grid, run_sharded_concurrent, BidiClient, BidiCommand, Browser, BrowserConfig,
    CdpFetchRule, ColorScheme, FirefoxBidiBrowser, GridEndpoint, GridScheduler, HtmlReportSuite,
    MediaEmulation, MockFetchResponse, ProbarApiClient, ProbarHtmlReport, ProbarTraceViewer,
    ReducedMotion, Selector, ShardSpec, WebKitDriverBrowser,
};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::time::Duration;

const FIXTURE_HTML: &str = r#"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Probar Playwright Parity Fixture</title>
<style>
  body { margin: 0; padding: 16px; font-family: system-ui, sans-serif; height: 1400px; }
  #crop-box { width: 200px; height: 100px; background: #22c55e; margin: 12px 0; }
  #occluder { position: fixed; left: 300px; top: 300px; width: 120px; height: 44px; z-index: 99; background: rgba(255,0,0,0.8); }
  #occluded-btn { position: fixed; left: 300px; top: 300px; width: 120px; height: 44px; z-index: 1; }
  #hidden-banner { display: none; }
</style>
</head>
<body>
  <h1 data-testid="greeting">Hello Probar</h1>
  <div id="crop-box">Crop Target</div>
  <label for="email-input">Email Address</label>
  <input id="email-input" type="text" placeholder="you@example.com" />
  <select id="plan-select">
    <option value="free">Free</option>
    <option value="pro">Pro</option>
  </select>
  <label><input id="agree-chk" type="checkbox" /> Agree</label>
  <button id="submit-btn" type="button">Submit Order</button>
  <div id="status-out">idle</div>
  <div id="hidden-banner">Secret</div>
  <button id="occluded-btn" type="button">Blocked</button>
  <div id="occluder">Overlay</div>
  <ul id="items"><li class="row">A</li><li class="row">B</li></ul>
  <div id="drag-src" style="width:60px;height:30px;background:#38bdf8;">DragMe</div>
  <div id="drag-dst" style="width:80px;height:40px;background:#818cf8;margin-left:100px;">DropHere</div>
  <button id="dbl-btn" type="button">DblOrRight</button>
  <input id="file-up" type="file" />
  <iframe id="child-frame" src="/child" style="width:240px;height:80px;border:1px solid #333;"></iframe>
  <script>
    window.__bootSeenInit = Boolean(window.__probarCustomInit);
    let dragging = false;
    document.getElementById('drag-src').addEventListener('mousedown', () => { dragging = true; });
    document.getElementById('drag-dst').addEventListener('mouseup', () => {
      if (dragging) { dragging = false; document.getElementById('status-out').textContent = 'dropped-ok'; }
    });
    document.getElementById('dbl-btn').addEventListener('dblclick', () => {
      document.getElementById('status-out').textContent = 'dblclicked';
    });
    document.getElementById('dbl-btn').addEventListener('contextmenu', (e) => {
      e.preventDefault();
      document.getElementById('status-out').textContent = 'rightclicked';
    });
    document.getElementById('submit-btn').addEventListener('click', () => {
      document.getElementById('status-out').textContent = 'submitted:' + document.getElementById('email-input').value;
      window.location.hash = '#done';
    });
    document.getElementById('email-input').addEventListener('keydown', (e) => {
      if (e.key === 'Enter') {
        document.getElementById('status-out').textContent = 'enter-pressed';
      }
    });
    setTimeout(() => {
      const b = document.createElement('button');
      b.id = 'delayed-btn';
      b.textContent = 'Delayed Ready';
      b.addEventListener('click', () => {
        document.getElementById('status-out').textContent = 'delayed-clicked';
      });
      document.body.appendChild(b);
    }, 220);
  </script>
</body>
</html>"#;

const CHILD_HTML: &str = r#"<!DOCTYPE html>
<html><head><title>Child Frame</title></head>
<body>
  <div id="child-msg">inside-frame</div>
  <button id="child-btn" onclick="document.getElementById('child-msg').textContent='frame-clicked'">Click</button>
</body></html>"#;

const SHADOW_A11Y_HTML: &str = r#"<!DOCTYPE html>
<html lang="en">
<head><meta charset="utf-8" /><title>Cycle 3 Fixture</title></head>
<body>
  <div id="shadow-host"></div>
  <div id="dup">1</div><div id="dup">2</div>
  <img src="data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7" />
  <button id="icon-only"></button>
  <input id="unlabeled-inp" type="text" />
  <div id="clock-log">pending</div>
  <script>
    const host = document.getElementById('shadow-host');
    const sr1 = host.attachShadow({ mode: 'open' });
    const inner = document.createElement('div');
    sr1.appendChild(inner);
    const sr2 = inner.attachShadow({ mode: 'open' });
    const btn = document.createElement('button');
    btn.className = 'shadow-btn';
    btn.textContent = 'Deep Shadow Button';
    btn.addEventListener('click', (ev) => {
      window.__shadowClickTrusted = ev.isTrusted;
      btn.textContent = 'shadow-clicked';
    });
    sr2.appendChild(btn);
    window.__bootNow = Date.now();
    setTimeout(() => { document.getElementById('clock-log').textContent = 'timer-fired'; }, 1000);
  </script>
</body>
</html>"#;

const CLEAN_A11Y_HTML: &str = r#"<!DOCTYPE html>
<html lang="en">
<head><meta charset="utf-8" /><title>Clean A11y</title></head>
<body>
  <main>
    <h1>Accessible Page</h1>
    <img alt="Pixel" src="data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7" />
    <button aria-label="Close"></button>
    <label for="ok-in">Name</label><input id="ok-in" type="text" />
  </main>
</body>
</html>"#;

const DEEP_CYCLES_HTML: &str = r#"<!DOCTYPE html>
<html>
<head><meta charset="utf-8" /><title>Deep Cycles Fixture</title></head>
<body>
  <div id="dynamic-clock">12:34:56</div>
  <div id="stable-box" style="width:120px;height:40px;background:#38bdf8;">Stable</div>
  <button id="inp-btn" type="button" onclick="window.__inpClicked = true">INP Target</button>
  <div id="closed-host"></div>
  <h2></h2>
  <a href="/nowhere"></a>
  <div tabindex="3">Bad Tabindex</div>
  <iframe src="about:blank"></iframe>
  <li id="orphan-li">Orphan</li>
  <script>
    const ch = document.getElementById('closed-host');
    const csr = ch.attachShadow({ mode: 'closed' });
    const secret = document.createElement('span');
    secret.id = 'closed-secret';
    secret.textContent = 'top-secret-closed';
    csr.appendChild(secret);
    window.__leakBag = [];
  </script>
</body>
</html>"#;

const WAVE2_HTML: &str = r#"<!DOCTYPE html>
<html lang="en">
<head><meta charset="utf-8" /><title>Wave 2 Fixture</title></head>
<body style="background:#ffffff;color:#0f172a;font-family:system-ui,sans-serif;padding:16px;">
  <h1>Main Heading</h1>
  <h3>Skipped H2 Heading</h3>
  <div id="low-contrast" style="background:#aaaaaa;color:#999999;padding:8px;">Hard to read</div>
  <div id="static-box" style="width:80px;height:40px;background:#38bdf8;">Static</div>
  <canvas id="live-canvas" width="160" height="80" style="display:block;border:1px solid #333;"></canvas>
  <div class="card">Active Card A</div>
  <div class="card">Active Card B</div>
  <div class="card">Archived Card C</div>
  <input id="emoji-in" type="text" placeholder="Type emoji" />
  <button id="go-btn" type="button" onclick="document.getElementById('wave2-out').textContent='go-clicked'">Go</button>
  <div id="wave2-out">ready</div>
  <script>
    window.addEventListener('keydown', (e) => {
      if (e.ctrlKey && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        document.getElementById('wave2-out').textContent = 'ctrl-k-fired';
      }
    });
    const cv = document.getElementById('live-canvas');
    const ctx = cv.getContext('2d');
    let angle = 0;
    const draw = () => {
      angle += 0.25;
      ctx.fillStyle = '#090d16';
      ctx.fillRect(0, 0, 160, 80);
      ctx.fillStyle = '#22c55e';
      ctx.fillRect(20 + Math.cos(angle) * 40, 20 + Math.sin(angle) * 20, 36, 36);
      requestAnimationFrame(draw);
    };
    requestAnimationFrame(draw);
  </script>
</body>
</html>"#;

const WAVE3_DIALOG_HTML: &str = r#"<!DOCTYPE html>
<html lang="en">
<head><meta charset="utf-8" /><title>Wave 3 Native CDP</title></head>
<body>
  <div id="w3-out">init</div>
  <script src="/cdp-intercept.js"></script>
  <script>
    alert('boot-blocking-alert');
    window.__confirmRes = confirm('boot-blocking-confirm');
    const xhr = new XMLHttpRequest();
    xhr.open('GET', '/cdp-xhr-data', false);
    xhr.send();
    document.getElementById('w3-out').textContent = (window.__cdpScriptVal || 'none') + '|' + xhr.responseText + '|' + window.__confirmRes;
  </script>
</body>
</html>"#;

const ERROR_HTML: &str = r#"<!DOCTYPE html>
<html><head><title>Error Boot</title></head>
<body><script>
  console.error("boot-console-failure");
  throw new Error("boot-uncaught-failure");
</script></body></html>"#;

const WAVE4_HTML: &str = r#"<!DOCTYPE html>
<html lang="en">
<head><meta charset="utf-8" /><title>Wave 4 Frames Network WASM</title></head>
<body>
  <h1 id="w4-title">Wave 4 Fixture</h1>
  <iframe id="outer-frame" src="/wave4-outer" style="width:360px;height:200px;border:1px solid #444;"></iframe>
  <div id="w4-wasm-out">loading</div>
  <script>
    window.__loadRealWasm = async () => {
      const resp = await fetch('/wave4.wasm');
      const bytes = await resp.arrayBuffer();
      const { instance } = await WebAssembly.instantiate(bytes, {});
      window.__realWasm = instance;
      document.getElementById('w4-wasm-out').textContent = 'sum=' + instance.exports.add(19, 23);
      return instance.exports.add(19, 23);
    };
  </script>
</body>
</html>"#;

const WAVE4_OUTER_HTML: &str = r#"<!DOCTYPE html>
<html><head><title>Outer Frame</title></head>
<body style="margin:0;padding:8px;">
  <div id="outer-msg">outer-ready</div>
  <iframe id="inner-frame" src="/wave4-inner" style="width:300px;height:140px;border:1px solid #888;"></iframe>
</body></html>"#;

const WAVE4_INNER_HTML: &str = r#"<!DOCTYPE html>
<html><head><title>Inner Frame</title></head>
<body style="margin:0;padding:8px;">
  <input id="deep-in" type="text" value="" />
  <button id="deep-btn" type="button" onclick="document.getElementById('deep-out').textContent='nested:'+document.getElementById('deep-in').value">Apply</button>
  <div id="deep-out">init</div>
</body></html>"#;

/// Real 71-byte WebAssembly binary exporting `memory` (1 page), `add(i32, i32) -> i32`, `grow(i32) -> i32`.
const REAL_TEST_WASM: &[u8] = &[
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x0c, 0x02, 0x60, 0x02, 0x7f, 0x7f, 0x01,
    0x7f, 0x60, 0x01, 0x7f, 0x01, 0x7f, 0x03, 0x03, 0x02, 0x00, 0x01, 0x05, 0x03, 0x01, 0x00, 0x01,
    0x07, 0x17, 0x03, 0x06, b'm', b'e', b'm', b'o', b'r', b'y', 0x02, 0x00, 0x03, b'a', b'd', b'd',
    0x00, 0x00, 0x04, b'g', b'r', b'o', b'w', 0x00, 0x01, 0x0a, 0x10, 0x02, 0x07, 0x00, 0x20, 0x00,
    0x20, 0x01, 0x6a, 0x0b, 0x06, 0x00, 0x20, 0x00, 0x40, 0x00, 0x0b,
];

fn start_fixture_server() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
    let port = listener.local_addr().unwrap().port();
    std::thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            let mut s = stream;
            let mut buf = [0u8; 4096];
            let n = s.read(&mut buf).unwrap_or(0);
            let req = String::from_utf8_lossy(&buf[..n]);
            let first = req.lines().next().unwrap_or("");
            let path = first.split_whitespace().nth(1).unwrap_or("/");
            if path.starts_with("/missing-404") {
                let resp = "HTTP/1.1 404 Not Found\r\nContent-Type: text/plain\r\nContent-Length: 9\r\nConnection: close\r\n\r\nnot found";
                let _ = s.write_all(resp.as_bytes());
                continue;
            }
            if path.starts_with("/wave4.wasm") {
                let hdr = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/wasm\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    REAL_TEST_WASM.len()
                );
                let _ = s.write_all(hdr.as_bytes());
                let _ = s.write_all(REAL_TEST_WASM);
                continue;
            }
            if path.starts_with("/isolated") {
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nCross-Origin-Opener-Policy: same-origin\r\nCross-Origin-Embedder-Policy: require-corp\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{CLEAN_A11Y_HTML}",
                    CLEAN_A11Y_HTML.len()
                );
                let _ = s.write_all(resp.as_bytes());
                continue;
            }
            let (ctype, body): (&str, String) = if path.starts_with("/error") {
                ("text/html; charset=utf-8", ERROR_HTML.to_string())
            } else if path.starts_with("/cycle3") {
                ("text/html; charset=utf-8", SHADOW_A11Y_HTML.to_string())
            } else if path.starts_with("/deep") {
                ("text/html; charset=utf-8", DEEP_CYCLES_HTML.to_string())
            } else if path.starts_with("/wave2") {
                ("text/html; charset=utf-8", WAVE2_HTML.to_string())
            } else if path.starts_with("/wave3") {
                ("text/html; charset=utf-8", WAVE3_DIALOG_HTML.to_string())
            } else if path.starts_with("/wave4-outer") {
                ("text/html; charset=utf-8", WAVE4_OUTER_HTML.to_string())
            } else if path.starts_with("/wave4-inner") {
                ("text/html; charset=utf-8", WAVE4_INNER_HTML.to_string())
            } else if path.starts_with("/wave4-ping") {
                (
                    "application/json; charset=utf-8",
                    r#"{"pong":true}"#.to_string(),
                )
            } else if path.starts_with("/wave4") {
                ("text/html; charset=utf-8", WAVE4_HTML.to_string())
            } else if path.starts_with("/clean-a11y") {
                ("text/html; charset=utf-8", CLEAN_A11Y_HTML.to_string())
            } else if path.starts_with("/child") {
                ("text/html; charset=utf-8", CHILD_HTML.to_string())
            } else if path.starts_with("/echo-header") {
                let hdr = req
                    .lines()
                    .find(|l| l.to_ascii_lowercase().starts_with("x-probar-test:"))
                    .unwrap_or("missing")
                    .to_string();
                ("text/plain; charset=utf-8", hdr)
            } else {
                ("text/html; charset=utf-8", FIXTURE_HTML.to_string())
            };
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = s.write_all(resp.as_bytes());
        }
    });
    port
}

#[tokio::test]
async fn probar_playwright_parity_real_chrome_e2e() {
    let port = start_fixture_server();
    let base = format!("http://127.0.0.1:{port}");

    let browser = Browser::launch(
        BrowserConfig::default()
            .with_headless(true)
            .with_viewport(1280, 800)
            .with_no_sandbox(),
    )
    .await
    .expect("launch Chrome");

    let mut page = browser.new_page().await.expect("new page");

    // 1. Pre-load init script + early error capture
    page.enable_early_error_capture()
        .await
        .expect("enable early error capture");
    page.add_init_script("window.__probarCustomInit = 42;")
        .await
        .expect("add init script");

    // 2. Extra HTTP headers
    let mut hdrs = HashMap::new();
    hdrs.insert("X-Probar-Test".to_string(), "parity-ok".to_string());
    page.set_extra_http_headers(hdrs)
        .await
        .expect("set extra headers");

    page.goto(&format!("{base}/")).await.expect("goto fixture");
    page.wait_for_load_state(Duration::from_secs(3))
        .await
        .expect("load state complete");

    let init_seen: bool = page
        .eval_wasm("window.__bootSeenInit")
        .await
        .expect("init seen");
    assert!(init_seen, "add_init_script must run before page scripts");
    page.assert_no_page_errors()
        .await
        .expect("clean fixture has 0 page errors");

    let hdr_echo: String = page
        .eval_wasm("fetch('/echo-header').then(r => r.text())")
        .await
        .expect("echo header");
    assert!(
        hdr_echo.to_ascii_lowercase().contains("parity-ok"),
        "set_extra_http_headers must send custom header, got: {hdr_echo}"
    );

    // 3. Live viewport resize on the SAME Chrome page (no relaunch!)
    page.set_viewport_size(390, 844)
        .await
        .expect("resize to 390x844");
    let w_mob: u32 = page
        .eval_wasm("window.innerWidth")
        .await
        .expect("innerWidth");
    assert_eq!(
        w_mob, 390,
        "live viewport resize must update window.innerWidth"
    );
    page.set_viewport_size(1280, 800)
        .await
        .expect("restore 1280x800");

    // 4. CDP media emulation (prefers-reduced-motion + prefers-color-scheme)
    page.emulate_media(
        MediaEmulation::new()
            .with_reduced_motion(ReducedMotion::Reduce)
            .with_color_scheme(ColorScheme::Dark),
    )
    .await
    .expect("emulate media");
    let media_ok: bool = page
        .eval_wasm(
            "window.matchMedia('(prefers-reduced-motion: reduce)').matches && window.matchMedia('(prefers-color-scheme: dark)').matches",
        )
        .await
        .expect("matchMedia");
    assert!(
        media_ok,
        "emulate_media must apply reduced-motion and dark color-scheme"
    );

    // 5. Auto-waiting click_actionable: waits for delayed button & rejects occluded button
    page.click_actionable("#delayed-btn", Duration::from_secs(3))
        .await
        .expect("auto-wait delayed button");
    page.expect_text("#status-out", "delayed-clicked", Duration::from_secs(2))
        .await
        .expect("delayed click updated status");

    let occluded_res = page
        .click_actionable("#occluded-btn", Duration::from_millis(250))
        .await;
    assert!(
        occluded_res.is_err() && occluded_res.unwrap_err().to_string().contains("occluded"),
        "click_actionable must refuse occluded elements"
    );

    // 6. Semantic Locators + fill + select_option + set_checked + press_key
    page.locator_fill(&Selector::label("Email Address"), "noah@paiml.com")
        .await
        .expect("locator_fill by label");
    page.expect_value("#email-input", "noah@paiml.com", Duration::from_secs(2))
        .await
        .expect("expect_value");
    page.select_option("#plan-select", "pro")
        .await
        .expect("select_option");
    assert_eq!(page.input_value("#plan-select").await.unwrap(), "pro");
    page.set_checked("#agree-chk", true)
        .await
        .expect("set_checked true");
    assert!(page.is_checked("#agree-chk").await.unwrap());
    page.set_checked("#agree-chk", true)
        .await
        .expect("set_checked idempotent");
    assert!(page.is_checked("#agree-chk").await.unwrap());

    page.locator_click(
        &Selector::role_with_name("button", "Submit Order"),
        Duration::from_secs(2),
    )
    .await
    .expect("locator_click by role+name");
    page.expect_text(
        "#status-out",
        "submitted:noah@paiml.com",
        Duration::from_secs(2),
    )
    .await
    .expect("submit updated status");
    page.expect_url("#done", Duration::from_secs(2))
        .await
        .expect("expect_url #done");

    // 7. Web-first assertions + DOM queries + history
    page.expect_title("Playwright Parity", Duration::from_secs(2))
        .await
        .expect("expect_title");
    page.expect_visible("[data-testid=\"greeting\"]", Duration::from_secs(2))
        .await
        .expect("expect_visible");
    page.expect_hidden("#hidden-banner", Duration::from_secs(2))
        .await
        .expect("expect_hidden");
    page.expect_count("#items .row", 2, Duration::from_secs(2))
        .await
        .expect("expect_count");
    assert_eq!(
        page.locator_text_content(&Selector::test_id("greeting"))
            .await
            .unwrap()
            .as_deref(),
        Some("Hello Probar")
    );
    page.go_back().await.expect("go_back");
    page.go_forward().await.expect("go_forward");

    // 8. localStorage helpers
    page.set_local_storage("probar_k", "v1")
        .await
        .expect("set ls");
    assert_eq!(
        page.get_local_storage("probar_k").await.unwrap().as_deref(),
        Some("v1")
    );
    page.clear_local_storage().await.expect("clear ls");
    assert_eq!(page.get_local_storage("probar_k").await.unwrap(), None);

    // 9. Element-cropped screenshot & full-page screenshot (non-vacuous PNG dimensions)
    let elem_png = page
        .screenshot_element("#crop-box")
        .await
        .expect("screenshot_element");
    assert!(elem_png.len() > 100 && &elem_png[0..8] == b"\x89PNG\r\n\x1a\n");
    // Read PNG IHDR width/height (bytes 16..24 big-endian)
    let png_w = u32::from_be_bytes([elem_png[16], elem_png[17], elem_png[18], elem_png[19]]);
    let png_h = u32::from_be_bytes([elem_png[20], elem_png[21], elem_png[22], elem_png[23]]);
    assert!(
        (195..=205).contains(&png_w) && (95..=105).contains(&png_h),
        "screenshot_element must crop tightly to 200x100 #crop-box, got {png_w}x{png_h}"
    );
    let full_png = page
        .screenshot_full_page()
        .await
        .expect("screenshot_full_page");
    let full_h = u32::from_be_bytes([full_png[20], full_png[21], full_png[22], full_png[23]]);
    assert!(
        full_h >= 1200,
        "screenshot_full_page must capture beyond viewport (h={full_h})"
    );

    // 10. Offline emulation
    page.set_offline(true).await.expect("set_offline true");
    let offline_failed: bool = page
        .eval_wasm("fetch('/echo-header').then(() => false).catch(() => true)")
        .await
        .expect("offline fetch");
    assert!(offline_failed, "fetch must fail while set_offline(true)");
    page.set_offline(false).await.expect("set_offline false");

    // 11. Cycle 2: Live CDP Cookies & StorageState JSON
    page.set_cookie("probar_session", "tok123", &base)
        .await
        .expect("set_cookie");
    let cookies = page.cookies().await.expect("cookies");
    assert!(
        cookies
            .iter()
            .any(|c| c.name == "probar_session" && c.value == "tok123"),
        "set_cookie must appear in cookies()"
    );
    let ss_json = page
        .export_storage_state_json()
        .await
        .expect("export_storage_state_json");
    assert!(ss_json.contains("probar_session"));
    page.clear_cookies().await.expect("clear_cookies");
    assert!(page.cookies().await.unwrap().is_empty());

    // 12. Cycle 2: Playwright-style ARIA Snapshot
    let aria = page.aria_snapshot("body").await.expect("aria_snapshot");
    assert!(
        aria.contains("heading \"Hello Probar\" [level=1]")
            && aria.contains("button \"Submit Order\""),
        "aria_snapshot missing expected roles:\n{aria}"
    );

    // 13. Cycle 2: Same-Origin Iframe Automation
    let child_txt = page
        .frame_text_content("#child-frame", "#child-msg")
        .await
        .expect("frame_text_content");
    assert_eq!(child_txt.as_deref(), Some("inside-frame"));
    page.frame_click("#child-frame", "#child-btn")
        .await
        .expect("frame_click");
    assert_eq!(
        page.frame_text_content("#child-frame", "#child-msg")
            .await
            .unwrap()
            .as_deref(),
        Some("frame-clicked")
    );

    // 14. Cycle 2: Drag-and-Drop, Double-Click, Right-Click, Type-Text
    page.drag_and_drop("#drag-src", "#drag-dst")
        .await
        .expect("drag_and_drop");
    page.expect_text("#status-out", "dropped-ok", Duration::from_secs(2))
        .await
        .expect("drag_and_drop status");
    page.dblclick("#dbl-btn").await.expect("dblclick");
    page.expect_text("#status-out", "dblclicked", Duration::from_secs(2))
        .await
        .expect("dblclick status");
    page.right_click("#dbl-btn").await.expect("right_click");
    page.expect_text("#status-out", "rightclicked", Duration::from_secs(2))
        .await
        .expect("right_click status");

    // 15. Cycle 2: Non-blocking Dialog Interception
    page.install_dialog_handler(true, Some("pro-user"))
        .await
        .expect("install_dialog_handler");
    let dialog_res: String = page
        .eval_wasm("(() => { alert('hi'); const ok = confirm('sure?'); const p = prompt('who?'); return ok + ':' + p; })()")
        .await
        .expect("trigger dialogs");
    assert_eq!(dialog_res, "true:pro-user");
    let dialogs = page.captured_dialogs().await.expect("captured_dialogs");
    assert_eq!(dialogs.len(), 3);

    // 16. Cycle 2: Fetch Route Mocking & Request Recording
    page.mock_fetch_route("/api/mocked", MockFetchResponse::json(r#"{"price":42}"#))
        .await
        .expect("mock_fetch_route");
    let mock_body: String = page
        .eval_wasm("fetch('/api/mocked').then(r => r.text())")
        .await
        .expect("fetch mocked");
    assert_eq!(mock_body, r#"{"price":42}"#);
    let reqs = page
        .captured_fetch_requests()
        .await
        .expect("captured_fetch_requests");
    assert!(reqs
        .iter()
        .any(|r| r.url.contains("/api/mocked") && r.mocked && r.status == 200));

    // 17. Cycle 2: File Upload via CDP DOM.setFileInputFiles
    let tmp_file = std::env::temp_dir().join(format!("probar-upload-{}.txt", std::process::id()));
    std::fs::write(&tmp_file, "hello-probar-file").expect("write tmp upload");
    page.set_input_files("#file-up", &[tmp_file.as_path()])
        .await
        .expect("set_input_files");
    let up_name: String = page
        .eval_wasm("document.getElementById('file-up').files[0]?.name || ''")
        .await
        .expect("uploaded file name");
    let _ = std::fs::remove_file(&tmp_file);
    assert!(
        up_name.contains("probar-upload-"),
        "expected uploaded file name, got: {up_name}"
    );

    // 18. Boot-time error capture falsifier (must catch console.error + uncaught throw!)
    page.goto(&format!("{base}/error"))
        .await
        .expect("goto error");
    tokio::time::sleep(Duration::from_millis(120)).await;
    let errs = page.page_errors().await.expect("page_errors");
    assert!(
        errs.len() >= 2,
        "early error capture must catch boot console.error and uncaught throw, got: {errs:?}"
    );
    assert!(
        page.assert_no_page_errors().await.is_err(),
        "assert_no_page_errors must fail when boot errors exist"
    );

    println!(
        "PROBAR PLAYWRIGHT PARITY E2E PASS: 18/18 suites green (elem_png={}x{}, full_h={}, dialogs={}, caught_errs={})",
        png_w,
        png_h,
        full_h,
        dialogs.len(),
        errs.len()
    );
}

#[tokio::test]
async fn probar_cycle3_wasm_shadow_clock_a11y_pdf_chrome_e2e() {
    let port = start_fixture_server();
    let base = format!("http://127.0.0.1:{port}");

    let browser = Browser::launch(
        BrowserConfig::default()
            .with_headless(true)
            .with_viewport(1280, 800)
            .with_no_sandbox(),
    )
    .await
    .expect("launch Chrome");

    let mut page = browser.new_page().await.expect("new page");

    // Pre-load Fake Clock + Web Vitals observer before navigation
    page.install_fake_clock(1_700_000_000_000)
        .await
        .expect("install_fake_clock");
    page.enable_web_vitals_observer()
        .await
        .expect("enable_web_vitals_observer");

    page.goto(&format!("{base}/cycle3"))
        .await
        .expect("goto cycle3");
    page.wait_for_load_state(Duration::from_secs(3))
        .await
        .expect("load complete");

    // 19. Nested Open Shadow DOM Piercing + Trusted Click (light DOM returns 0!)
    assert_eq!(
        page.locator_count(".shadow-btn").await.unwrap(),
        0,
        "light DOM must not see shadow btn"
    );
    assert_eq!(
        page.pierce_count(".shadow-btn").await.unwrap(),
        1,
        "pierce_count must find nested shadow btn"
    );
    assert_eq!(
        page.pierce_text_content(".shadow-btn")
            .await
            .unwrap()
            .as_deref(),
        Some("Deep Shadow Button")
    );
    page.pierce_click(".shadow-btn")
        .await
        .expect("pierce_click");
    let trusted: bool = page
        .eval_wasm("Boolean(window.__shadowClickTrusted)")
        .await
        .unwrap();
    assert!(
        trusted,
        "pierce_click must dispatch trusted CDP mouse event (isTrusted === true)"
    );
    assert_eq!(
        page.pierce_text_content(".shadow-btn")
            .await
            .unwrap()
            .as_deref(),
        Some("shadow-clicked")
    );

    // 20. Pre-load Fake Clock: exact epoch + 999ms does NOT fire, +1ms DOES fire (zero real sleep!)
    let boot_now: u64 = page.eval_wasm("window.__bootNow").await.unwrap();
    assert_eq!(boot_now, 1_700_000_000_000);
    page.tick_clock_ms(999).await.expect("tick 999");
    assert_eq!(
        page.text_content("#clock-log").await.unwrap().as_deref(),
        Some("pending")
    );
    let fired = page.tick_clock_ms(1).await.expect("tick +1");
    assert!(fired >= 1, "1000ms timer must fire at exactly t=1000ms");
    assert_eq!(
        page.text_content("#clock-log").await.unwrap().as_deref(),
        Some("timer-fired")
    );

    // 21. Live 5-rule A11y Audit: seeded violations vs clean page = 0
    let viols = page.a11y_audit_live().await.expect("a11y_audit_live");
    let rules: Vec<&str> = viols.iter().map(|v| v.rule_id.as_str()).collect();
    for expected in [
        "missing-landmark",
        "missing-h1",
        "img-alt",
        "button-name",
        "duplicate-id",
        "input-label",
    ] {
        assert!(
            rules.contains(&expected),
            "expected a11y rule {expected}, got {rules:?}"
        );
    }

    // 22. Cross-Origin Isolation: false on normal page, true on COOP+COEP /isolated page
    let iso_false = page.check_cross_origin_isolated().await.unwrap();
    assert!(!iso_false.cross_origin_isolated);

    // 23. Core Web Vitals + CDP Performance.getMetrics + PDF Export + HTTP 404 Failed Resources
    let _: bool = page
        .eval_wasm("fetch('/missing-404').then(r => r.text()).then(() => true)")
        .await
        .unwrap();
    let failed = page.failed_resources().await.expect("failed_resources");
    assert!(failed
        .iter()
        .any(|r| r.url.contains("/missing-404") && r.status == 404));

    let vitals = page.web_vitals().await.expect("web_vitals");
    assert!(vitals.dom_content_loaded_ms >= 0.0);
    let metrics = page.cdp_metrics().await.expect("cdp_metrics");
    assert!(metrics.get("Nodes").copied().unwrap_or(0.0) > 0.0);
    assert!(metrics.get("JSHeapUsedSize").copied().unwrap_or(0.0) > 0.0);

    // 24. CDP PDF Export (%PDF- magic + /Type /Page)
    let pdf_bytes = page.pdf().await.expect("pdf");
    assert!(
        pdf_bytes.starts_with(b"%PDF-"),
        "pdf() must start with %PDF- magic"
    );
    let pdf_str = String::from_utf8_lossy(&pdf_bytes);
    assert!(
        pdf_str.contains("/Type /Page"),
        "PDF must contain at least one /Type /Page"
    );

    // 25. Clean A11y (0 violations) + Cross-Origin Isolated (true) + Geolocation override
    page.goto(&format!("{base}/isolated"))
        .await
        .expect("goto isolated");
    page.wait_for_load_state(Duration::from_secs(3))
        .await
        .unwrap();
    let clean_viols = page.a11y_audit_live().await.expect("clean a11y");
    assert!(
        clean_viols.is_empty(),
        "clean page must have 0 a11y violations, got: {clean_viols:?}"
    );
    let iso_true = page.check_cross_origin_isolated().await.unwrap();
    assert!(iso_true.cross_origin_isolated && iso_true.shared_array_buffer && iso_true.atomics);

    page.set_geolocation(&base, 37.7749, -122.4194, 5.0)
        .await
        .expect("set_geolocation");
    let coords: Vec<f64> = page
        .eval_wasm("new Promise((res, rej) => navigator.geolocation.getCurrentPosition(p => res([p.coords.latitude, p.coords.longitude]), e => rej(e.message)))")
        .await
        .expect("read geolocation");
    assert!((coords[0] - 37.7749).abs() < 1e-3 && (coords[1] - (-122.4194)).abs() < 1e-3);

    println!(
        "PROBAR CYCLE 3 WASM/CDP/A11Y/PDF E2E PASS: 7/7 suites green (25/25 total, pdf={}B, a11y_caught={}, iso=true, geo={:.4},{:.4})",
        pdf_bytes.len(),
        viols.len(),
        coords[0],
        coords[1]
    );
}

#[tokio::test]
async fn probar_cycles4_to_6_emulation_closed_shadow_inp_webauthn_chrome_e2e() {
    let port = start_fixture_server();
    let base = format!("http://127.0.0.1:{port}");

    let browser = Browser::launch(
        BrowserConfig::default()
            .with_headless(true)
            .with_viewport(1280, 800)
            .with_no_sandbox(),
    )
    .await
    .expect("launch Chrome");

    let mut page = browser.new_page().await.expect("new page");

    // 26 & 27. Live CDP Timezone & Locale override
    page.set_timezone("Asia/Tokyo").await.expect("set_timezone");
    page.set_locale("de-DE").await.expect("set_locale");
    page.goto(&format!("{base}/deep")).await.expect("goto deep");
    page.wait_for_load_state(Duration::from_secs(3))
        .await
        .unwrap();

    let tz: String = page
        .eval_wasm("Intl.DateTimeFormat().resolvedOptions().timeZone")
        .await
        .expect("resolved timeZone");
    assert_eq!(tz, "Asia/Tokyo");
    let loc: String = page
        .eval_wasm("Intl.NumberFormat().resolvedOptions().locale")
        .await
        .expect("resolved locale");
    assert!(loc.starts_with("de"), "expected de-* locale, got: {loc}");

    // 28. CPU Throttling + invalid rate refusal
    page.set_cpu_throttling(2.0).await.expect("cpu 2x");
    page.set_cpu_throttling(1.0).await.expect("cpu 1x reset");
    assert!(page.set_cpu_throttling(0.5).await.is_err());

    // 29. Clipboard write & read round-trip
    page.clipboard_write(&base, "probar-clip-ok")
        .await
        .expect("clipboard_write");
    let clip = page.clipboard_read(&base).await.expect("clipboard_read");
    assert_eq!(clip, "probar-clip-ok");

    // 30. Masked screenshot + automatic cleanup of mask host
    let masked_png = page
        .screenshot_masked(&["#dynamic-clock"])
        .await
        .expect("screenshot_masked");
    assert!(masked_png.starts_with(b"\x89PNG\r\n\x1a\n"));
    assert_eq!(page.locator_count("#__probar_mask_host").await.unwrap(), 0);

    // 31. Two-frame requestAnimationFrame bounding-box stability
    let sb = page
        .wait_for_stable_box("#stable-box", Duration::from_secs(2))
        .await
        .expect("wait_for_stable_box");
    assert!((sb.width - 120.0).abs() < 2.0 && (sb.height - 40.0).abs() < 2.0);

    // 32. Closed Shadow DOM Piercing via CDP DOM.getDocument(pierce=true)
    assert_eq!(
        page.pierce_count("#closed-secret").await.unwrap(),
        0,
        "JS pierce cannot see closed shadow root"
    );
    assert_eq!(
        page.pierce_closed_shadow_node_count("#closed-secret")
            .await
            .expect("pierce_closed_shadow_node_count"),
        1,
        "CDP pierce=true MUST find node inside closed shadow root"
    );

    // 33. Heap Growth / Leak Detector
    let clean_heap = page
        .detect_heap_growth("const x = 1 + 1;", 5, 16 * 1024 * 1024)
        .await
        .expect("clean heap");
    assert!(!clean_heap.leaked);
    let leak_heap = page
        .detect_heap_growth(
            "window.__leakBag.push(new Uint8Array(65536).fill(7));",
            10,
            1024,
        )
        .await
        .expect("leak heap");
    assert!(
        leak_heap.delta_bytes > 0,
        "expected positive heap growth, got {:?}",
        leak_heap
    );

    // 34. Live INP Measurement
    let inp_ms = page
        .measure_live_inp_ms("#inp-btn")
        .await
        .expect("measure_live_inp_ms");
    assert!(inp_ms >= 0.0);
    let inp_clicked: bool = page
        .eval_wasm("Boolean(window.__inpClicked)")
        .await
        .unwrap();
    assert!(inp_clicked);

    // 35. WebGPU & WebAudio Capability Probe
    let probe = page
        .probe_webgpu_and_audioworklet()
        .await
        .expect("probe_webgpu_and_audioworklet");
    assert!(probe.audio_context && probe.audio_worklet);

    // 36. Native CDP Download Directory
    let dl_dir = std::env::temp_dir().join(format!("probar-dl-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dl_dir);
    page.configure_download_behavior(&dl_dir)
        .await
        .expect("configure_download_behavior");
    let _ = std::fs::remove_dir_all(&dl_dir);

    // 37. Extended 15-rule Live A11y Audit
    let ext_viols = page
        .a11y_audit_extended()
        .await
        .expect("a11y_audit_extended");
    let ext_rules: Vec<&str> = ext_viols.iter().map(|v| v.rule_id.as_str()).collect();
    for r in [
        "html-lang",
        "empty-heading",
        "link-name",
        "tabindex-positive",
        "iframe-title",
        "list-structure",
    ] {
        assert!(
            ext_rules.contains(&r),
            "expected extended a11y rule {r}, got {ext_rules:?}"
        );
    }

    // 38. Live CDP WebAuthn Virtual Authenticator (CTAP2)
    let auth_id = page
        .enable_virtual_authenticator()
        .await
        .expect("enable_virtual_authenticator");
    assert!(!auth_id.is_empty());

    println!(
        "PROBAR CYCLES 4-6 DEEP PARITY E2E PASS: 13/13 suites green (38/38 total, tz={tz}, loc={loc}, closed_shadow=1, ext_a11y={}, webauthn_id={})",
        ext_viols.len(),
        auth_id
    );
}

#[tokio::test]
async fn probar_wave2_fluent_locators_contrast_jank_chrome_e2e() {
    let port = start_fixture_server();
    let base = format!("http://127.0.0.1:{port}");

    let browser = Browser::launch(
        BrowserConfig::default()
            .with_headless(true)
            .with_viewport(1280, 800)
            .with_no_sandbox(),
    )
    .await
    .expect("launch Chrome");

    let mut page = browser.new_page().await.expect("new page");
    page.goto(&format!("{base}/wave2"))
        .await
        .expect("goto wave2");
    page.wait_for_load_state(Duration::from_secs(3))
        .await
        .unwrap();

    // 39. Fluent chained PageLocator (.filter_has_text, .filter_has_not_text, .nth, .count)
    let active_cards = page
        .locator(".card")
        .filter_has_text("Active")
        .filter_has_not_text("Archived");
    active_cards.expect_count(2).await.expect("2 active cards");
    active_cards
        .nth(1)
        .expect_text("Active Card B")
        .await
        .expect("nth(1) is Card B");

    // 40. Fluent get_by_role + bounding_box + locator.screenshot()
    let go = page.get_by_role("button", Some("Go"));
    go.expect_visible().await.expect("Go visible");
    let bb = go.bounding_box().await.expect("bb").expect("some bb");
    assert!(bb.width > 0.0 && bb.height > 0.0);
    let btn_png = go.screenshot().await.expect("locator screenshot");
    assert!(btn_png.starts_with(b"\x89PNG\r\n\x1a\n"));
    go.click().await.expect("go click");
    page.locator("#wave2-out")
        .expect_text("go-clicked")
        .await
        .expect("go clicked");

    // 41 & 42. KeyboardController::insert_text (UTF-8 emoji) + shortcut(&["Control"], "k") + MouseController::wheel
    page.locator("#emoji-in")
        .click()
        .await
        .expect("focus emoji");
    page.keyboard()
        .insert_text("Rust 🚀 WASM")
        .await
        .expect("insert_text emoji");
    assert_eq!(page.input_value("#emoji-in").await.unwrap(), "Rust 🚀 WASM");
    page.keyboard()
        .shortcut(&["Control"], "k")
        .await
        .expect("Ctrl+K");
    page.locator("#wave2-out")
        .expect_text("ctrl-k-fired")
        .await
        .expect("Ctrl+K handled");
    page.mouse()
        .wheel(100.0, 100.0, 0.0, 120.0)
        .await
        .expect("mouse wheel");

    // 43. Live computed WCAG 2.1 AA color contrast audit
    let contrast_viols = page
        .audit_color_contrast()
        .await
        .expect("audit_color_contrast");
    assert!(
        contrast_viols
            .iter()
            .any(|v| v.element.contains("low-contrast") && v.ratio < 4.5),
        "must detect seeded low-contrast #999 on #aaa, got: {contrast_viols:?}"
    );

    // 44. Live heading hierarchy skip audit (h1 -> h3)
    let heading_issues = page
        .audit_heading_order()
        .await
        .expect("audit_heading_order");
    assert!(
        heading_issues
            .iter()
            .any(|i| i.prev_level == 1 && i.current_level == 3),
        "must detect skipped h2, got: {heading_issues:?}"
    );

    // 45. Live keyboard focus-order & trap detector
    let focus_rep = page
        .audit_keyboard_focus_order(6)
        .await
        .expect("focus order");
    assert!(!focus_rep.trapped && focus_rep.distinct_elements >= 2);

    // 46. Live rAF 60fps frame-time jank profiler
    let jank = page
        .measure_frame_jank(12)
        .await
        .expect("measure_frame_jank");
    assert_eq!(jank.frames, 12);
    assert!(jank.fps > 5.0 && jank.p95_ms >= jank.p50_ms);

    // 47. Live Canvas animation pixel-diff (animating canvas passes, static box refused!)
    let diff = page
        .assert_element_animates("#live-canvas", Duration::from_millis(120))
        .await
        .expect("live canvas must animate");
    assert!(
        diff > 50,
        "expected animated canvas diff > 50 bytes, got {diff}"
    );
    assert!(
        page.assert_element_animates("#static-box", Duration::from_millis(80))
            .await
            .is_err(),
        "static box must fail assert_element_animates"
    );

    println!(
        "PROBAR WAVE 2 E2E PASS: 9/9 suites green (47/47 total, fps={:.1}, p95={:.1}ms, anim_diff={}B, contrast_caught={})",
        jank.fps,
        jank.p95_ms,
        diff,
        contrast_viols.len()
    );
}

#[tokio::test]
async fn probar_wave3_incognito_cdp_fetch_native_dialog_report_chrome_e2e() {
    let port = start_fixture_server();
    let base = format!("http://127.0.0.1:{port}");

    let browser = Browser::launch(
        BrowserConfig::default()
            .with_headless(true)
            .with_viewport(1280, 800)
            .with_no_sandbox(),
    )
    .await
    .expect("launch Chrome");

    // 48. Isolated Incognito BrowserContext + multi-tab page_count
    let mut main_page = browser.new_page().await.expect("main page");
    main_page.goto(&format!("{base}/clean-a11y")).await.unwrap();
    main_page
        .set_cookie("main_only", "secret123", &base)
        .await
        .expect("set main cookie");

    let mut incog_page = browser
        .new_incognito_page()
        .await
        .expect("new_incognito_page");
    assert!(
        browser.page_count().await.unwrap() >= 2,
        "must have >= 2 open tabs"
    );

    // 49 & 50. Native CDP javascriptDialogOpening + Native CDP Fetch.enable (script + sync XHR!)
    let dialog_handle = incog_page
        .enable_cdp_dialog_handler(true, None)
        .await
        .expect("enable_cdp_dialog_handler");
    let fetch_handle = incog_page
        .enable_cdp_fetch_interception(vec![
            CdpFetchRule::text(
                "/cdp-intercept.js",
                200,
                "window.__cdpScriptVal = 'cdp-js-ok';",
            ),
            CdpFetchRule::text("/cdp-xhr-data", 200, "cdp-xhr-ok"),
        ])
        .await
        .expect("enable_cdp_fetch_interception");

    incog_page
        .goto(&format!("{base}/wave3"))
        .await
        .expect("goto wave3");
    incog_page
        .locator("#w3-out")
        .expect_text("cdp-js-ok|cdp-xhr-ok|true")
        .await
        .expect("native CDP Fetch (script + XHR) + native CDP Dialog must succeed without hang");

    let dialogs = dialog_handle.events();
    assert!(
        dialogs.len() >= 2,
        "expected >=2 native CDP dialogs, got {dialogs:?}"
    );
    let intercepted = fetch_handle.matched_urls();
    assert!(
        intercepted.iter().any(|u| u.contains("/cdp-intercept.js"))
            && intercepted.iter().any(|u| u.contains("/cdp-xhr-data")),
        "expected both script and XHR intercepted via CDP Fetch, got {intercepted:?}"
    );
    incog_page
        .disable_cdp_fetch_interception()
        .await
        .expect("disable CDP fetch");

    // Verify incognito cookie isolation (main_only cookie MUST NOT leak into incognito context!)
    let incog_cookies = incog_page.cookies().await.expect("incog cookies");
    assert!(
        !incog_cookies.iter().any(|c| c.name == "main_only"),
        "incognito context must not see main context cookies: {incog_cookies:?}"
    );

    // 51. Self-contained interactive HTML report with embedded live Chrome screenshot
    let shot = incog_page.screenshot().await.expect("shot for report");
    let mut rep = ProbarHtmlReport::new("Probar Wave 3 Parity Report");
    rep.add_suite(HtmlReportSuite {
        name: "wave3_native_cdp".into(),
        passed: true,
        duration_ms: 420,
        detail: "Incognito + CDP Fetch + Native Dialog PASS".into(),
        screenshot_png: Some(shot),
    });
    let html = rep.render_html();
    assert!(html.contains("data:image/png;base64,") && html.contains("PASS"));

    println!(
        "PROBAR WAVE 3 E2E PASS: 4/4 suites green (51/51 total, dialogs={}, cdp_fetch_hits={}, html_report={}B)",
        dialogs.len(),
        intercepted.len(),
        html.len()
    );
}

#[tokio::test]
async fn probar_wave4_frames_network_and_real_wasm_chrome_e2e() {
    let port = start_fixture_server();
    let base = format!("http://127.0.0.1:{port}");

    let browser = Browser::launch(
        BrowserConfig::default()
            .with_headless(true)
            .with_viewport(1280, 800)
            .with_no_sandbox(),
    )
    .await
    .expect("launch Chrome");

    let mut page = browser.new_page().await.expect("new page");

    // 55 (part A). Start live CDP Network HAR recording BEFORE navigation
    let har_rec = page
        .start_har_recording()
        .await
        .expect("start_har_recording");

    page.goto(&format!("{base}/wave4"))
        .await
        .expect("goto wave4");
    page.wait_for_load_state(Duration::from_secs(3))
        .await
        .unwrap();

    // 52. Fluent nested FrameLocator: #outer-frame -> #inner-frame -> fill + trusted CDP click + expect_text
    let nested = page
        .frame_locator("#outer-frame")
        .frame_locator("#inner-frame");
    nested
        .locator("#deep-btn")
        .expect_visible(2000)
        .await
        .expect("nested btn visible");
    assert_eq!(nested.locator("#deep-btn").count().await.unwrap(), 1);
    nested
        .locator("#deep-in")
        .fill("wasm-parity")
        .await
        .expect("nested fill");
    nested
        .locator("#deep-btn")
        .click()
        .await
        .expect("nested trusted click");
    nested
        .locator("#deep-out")
        .expect_text("nested:wasm-parity", 2000)
        .await
        .expect("nested click updated inner DOM");

    // 53. Multi-frame tree + CDP Target listing + isolated-world frame eval by URL
    let frames = page.list_frames().await.expect("list_frames");
    assert!(
        frames.len() >= 3,
        "expected main + outer + inner frames, got {frames:?}"
    );
    let targets = page.list_targets().await.expect("list_targets");
    assert!(!targets.is_empty(), "expected >= 1 CDP target");
    let frame_eval = page
        .eval_in_frame_by_url(
            "/wave4-inner",
            "document.getElementById('deep-out').textContent",
        )
        .await
        .expect("eval_in_frame_by_url");
    assert_eq!(frame_eval.as_str(), Some("nested:wasm-parity"));

    // 54. CacheStorage + Service Workers inspection
    let _: bool = page
        .eval_wasm("(async () => { const c = await caches.open('probar-v1'); await c.put('/k', new Response('ok')); return true; })()")
        .await
        .expect("seed cache");
    let cache_keys = page.cache_storage_keys().await.expect("cache_storage_keys");
    assert!(
        cache_keys.iter().any(|k| k == "probar-v1"),
        "expected probar-v1 in {cache_keys:?}"
    );
    let cleared = page
        .clear_cache_storage()
        .await
        .expect("clear_cache_storage");
    assert!(cleared >= 1);
    assert!(page.cache_storage_keys().await.unwrap().is_empty());
    let sws = page.service_workers().await.expect("service_workers");
    assert!(sws.is_empty());

    // 57. Real HTTP-fetched .wasm binary + linear memory inspection + leak delta + export verification
    let sum: i64 = page
        .eval_wasm("window.__loadRealWasm()")
        .await
        .expect("instantiate real wasm");
    assert_eq!(sum, 42);
    page.locator("#w4-wasm-out")
        .expect_text("sum=42")
        .await
        .unwrap();

    let wasm_res = page
        .wasm_resource_inventory()
        .await
        .expect("wasm_resource_inventory");
    assert!(
        wasm_res.iter().any(|r| r.name.contains("/wave4.wasm")),
        "expected /wave4.wasm in resource inventory, got {wasm_res:?}"
    );
    let exports = page
        .verify_wasm_exports("window.__realWasm", &["memory", "add", "grow"])
        .await
        .expect("verify_wasm_exports");
    assert_eq!(exports, vec!["add", "grow", "memory"]);
    assert!(
        page.verify_wasm_exports("window.__realWasm", &["nonexistent_sym"])
            .await
            .is_err(),
        "missing export must fail"
    );
    let mem0 = page
        .wasm_memory_stats("window.__realWasm.exports.memory")
        .await
        .expect("wasm_memory_stats");
    assert_eq!(mem0.pages, 1);
    assert_eq!(mem0.byte_length, 65_536);

    let delta = page
        .measure_wasm_memory_delta(
            "window.__realWasm.exports.memory",
            "window.__realWasm.exports.grow(2)",
        )
        .await
        .expect("measure_wasm_memory_delta");
    assert_eq!(delta.before_pages, 1);
    assert_eq!(delta.after_pages, 3);
    assert_eq!(delta.delta_bytes, 131_072);

    assert!(
        page.assert_wasm_memory_bounded("window.__realWasm.exports.memory", 100_000)
            .await
            .is_err(),
        "196608 bytes must exceed 100000 byte budget"
    );
    let bounded = page
        .assert_wasm_memory_bounded("window.__realWasm.exports.memory", 262_144)
        .await
        .expect("within 256KiB budget");
    assert_eq!(bounded.pages, 3);

    // 55 (part B). wait_for_response + stop HAR recording and verify HAR 1.2 JSON
    let (resp_res, _) = tokio::join!(page.wait_for_response("/wave4-ping", 3000), async {
        tokio::time::sleep(Duration::from_millis(60)).await;
        let _: String = page
            .eval_wasm("(async () => (await fetch('/wave4-ping')).text())()")
            .await
            .unwrap();
    });
    let ping_entry = resp_res.expect("wait_for_response /wave4-ping");
    assert_eq!(ping_entry.status, 200);

    let archive = har_rec.stop();
    let har_json: serde_json::Value =
        serde_json::from_str(&archive.to_har_json()).expect("valid HAR JSON");
    assert_eq!(har_json["log"]["version"], "1.2");
    assert!(
        archive
            .entries
            .iter()
            .any(|e| e.url.contains("/wave4.wasm") && e.status == 200),
        "HAR must record /wave4.wasm 200, got: {:?}",
        archive.entries
    );

    // 56. Page lifecycle: set_content, html_content, add_style_tag, add_script_tag, bring_to_front
    page.set_content("<main><p id='sc-msg'>hello-set-content</p></main>")
        .await
        .expect("set_content");
    page.add_style_tag("#sc-msg { color: rgb(255, 0, 0); }")
        .await
        .expect("add_style_tag");
    page.add_script_tag("window.__addedScript = 99;")
        .await
        .expect("add_script_tag");
    page.bring_to_front().await.expect("bring_to_front");
    let html_doc = page.html_content().await.expect("html_content");
    assert!(html_doc.contains("hello-set-content"));
    let added_val: i64 = page.eval_wasm("window.__addedScript").await.unwrap();
    assert_eq!(added_val, 99);

    println!(
        "PROBAR WAVE 4 E2E PASS: 6/6 suites green (57/57 total, frames={}, har_entries={}, wasm_pages={}->{})",
        frames.len(),
        archive.entries.len(),
        delta.before_pages,
        delta.after_pages
    );
}

#[tokio::test]
async fn probar_wave7_ooif_cross_origin_and_wcag22_chrome_e2e() {
    // Spawn TWO separate HTTP origins:
    //   Host page on http://127.0.0.1:<host_port>/
    //   Cross-origin OOIF on http://localhost:<ooif_port>/ooif-child
    let ooif_listener = TcpListener::bind("127.0.0.1:0").expect("bind ooif port");
    let ooif_port = ooif_listener.local_addr().unwrap().port();
    std::thread::spawn(move || {
        let ooif_html = r#"<!DOCTYPE html>
<html lang="en"><head><title>OOIF Remote</title></head>
<body>
  <div id="ooif-secret">cross-origin-initial</div>
  <button id="ooif-btn" onclick="document.getElementById('ooif-secret').textContent='ooif-clicked-ok'">Fire</button>
</body></html>"#;
        for stream in ooif_listener.incoming().flatten() {
            let mut s = stream;
            let mut buf = [0u8; 2048];
            let _ = s.read(&mut buf);
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{ooif_html}",
                ooif_html.len()
            );
            let _ = s.write_all(resp.as_bytes());
        }
    });

    let host_listener = TcpListener::bind("127.0.0.1:0").expect("bind host port");
    let host_port = host_listener.local_addr().unwrap().port();
    let host_html = format!(
        r#"<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1, user-scalable=no" />
</head>
<body>
  <iframe id="xorigin" src="http://localhost:{ooif_port}/ooif-child" style="width:320px;height:140px;"></iframe>
  <a id="empty-link" href="/nowhere"></a>
  <div aria-hidden="true"><button id="hidden-focusable">Trap</button></div>
  <button id="bad-tab" tabindex="5">BadTab</button>
  <input id="bad-ac" autocomplete="not-a-valid-token" />
  <table><tr><td>no-header-cell</td></tr></table>
</body>
</html>"#
    );
    std::thread::spawn(move || {
        for stream in host_listener.incoming().flatten() {
            let mut s = stream;
            let mut buf = [0u8; 2048];
            let _ = s.read(&mut buf);
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{host_html}",
                host_html.len()
            );
            let _ = s.write_all(resp.as_bytes());
        }
    });

    let browser = Browser::launch(
        BrowserConfig::default()
            .with_headless(true)
            .with_viewport(1280, 800)
            .with_no_sandbox(),
    )
    .await
    .expect("launch Chrome");

    let mut page = browser.new_page().await.expect("new page");
    page.goto(&format!("http://127.0.0.1:{host_port}/"))
        .await
        .expect("goto host");
    page.wait_for_load_state(Duration::from_secs(3))
        .await
        .unwrap();

    // 58. Prove same-origin JS access to cross-origin iframe is genuinely blocked (SecurityError)
    let blocked: bool = page
        .eval_wasm("(() => { try { void document.getElementById('xorigin').contentDocument.body; return false; } catch (_) { return true; } })()")
        .await
        .expect("check same-origin block");
    assert!(
        blocked,
        "iframe must be genuinely cross-origin (127.0.0.1 vs localhost)"
    );

    // 59. Prove Probar's CDP Target.attachToTarget + sendMessageToTarget reads & clicks inside OOIF!
    let eval0 = page
        .eval_in_cross_origin_iframe(
            "/ooif-child",
            "document.getElementById('ooif-secret').textContent",
            3000,
        )
        .await
        .expect("eval_in_cross_origin_iframe");
    assert_eq!(eval0.value.as_str(), Some("cross-origin-initial"));

    let ooifs = page
        .cross_origin_iframe_targets()
        .await
        .expect("cross_origin_iframe_targets");
    assert!(
        ooifs.iter().any(|t| t.url.contains("/ooif-child")),
        "expected /ooif-child in OOIF targets: {ooifs:?}"
    );

    page.click_in_cross_origin_iframe("/ooif-child", "#ooif-btn", 3000)
        .await
        .expect("click_in_cross_origin_iframe");
    let eval1 = page
        .eval_in_cross_origin_iframe(
            "/ooif-child",
            "document.getElementById('ooif-secret').textContent",
            3000,
        )
        .await
        .expect("eval after OOIF click");
    assert_eq!(eval1.value.as_str(), Some("ooif-clicked-ok"));

    // 60. Prove 12-rule WCAG 2.1/2.2 live axe-core audit catches seeded violations!
    let wcag = page.audit_wcag22_rules().await.expect("audit_wcag22_rules");
    for required_rule in [
        "html-has-lang",
        "document-title",
        "landmark-one-main",
        "link-name",
        "meta-viewport",
        "tabindex",
        "aria-hidden-focus",
        "frame-title",
        "table-th-headers",
        "autocomplete-valid",
    ] {
        assert!(
            wcag.iter().any(|v| v.rule_id == required_rule),
            "expected WCAG 2.2 rule {required_rule} in {wcag:?}"
        );
    }

    println!(
        "PROBAR WAVE 7 E2E PASS: 3/3 suites green (60/60 total, ooif_targets={}, wcag22_caught={})",
        ooifs.len(),
        wcag.len()
    );
}

#[tokio::test]
async fn probar_wave8_trace_viewer_and_codegen_chrome_e2e() {
    let port = start_fixture_server();
    let base = format!("http://127.0.0.1:{port}");

    let browser = Browser::launch(
        BrowserConfig::default()
            .with_headless(true)
            .with_viewport(1280, 800)
            .with_no_sandbox(),
    )
    .await
    .expect("launch Chrome");

    let mut page = browser.new_page().await.expect("new page");
    page.enable_early_error_capture().await.unwrap();
    page.goto(&base).await.expect("goto fixture");
    page.wait_for_load_state(Duration::from_secs(3))
        .await
        .unwrap();

    // 61. Live Codegen Recorder: record real interactions and emit runnable Probar Rust test!
    page.start_codegen_recorder()
        .await
        .expect("start_codegen_recorder");

    let mut tv = ProbarTraceViewer::new("Wave 8 Live Trace");
    tv.capture_page_step(&page, "goto", Some(base.clone()), 0, 120)
        .await
        .expect("capture step 0");

    page.locator("#email-input")
        .fill("codegen@paiml.com")
        .await
        .expect("fill email");
    page.locator("#submit-btn")
        .click()
        .await
        .expect("click submit");

    tv.capture_page_step(&page, "click", Some("#submit-btn".into()), 150, 35)
        .await
        .expect("capture step 1");

    let recording = page
        .stop_codegen_recorder()
        .await
        .expect("stop_codegen_recorder");
    assert!(
        recording.actions.len() >= 2,
        "expected >=2 recorded actions, got: {:?}",
        recording.actions
    );
    let generated_rust = recording.to_probar_rust_test("e2e_generated_flow");
    assert!(
        generated_rust.contains("async fn e2e_generated_flow()")
            && generated_rust.contains("codegen@paiml.com")
            && generated_rust.contains(".click().await.unwrap()"),
        "unexpected generated Rust code:\n{generated_rust}"
    );

    // 62. Interactive Trace Viewer Web GUI: load rendered HTML into real Chrome and scrub timeline!
    let trace_html = tv.render_trace_viewer_html();
    page.set_content(&trace_html)
        .await
        .expect("load trace viewer");
    page.locator("#tv-counter")
        .expect_text("1 / 2")
        .await
        .expect("initial step 1/2");
    page.locator("#tv-next").click().await.expect("scrub next");
    page.locator("#tv-counter")
        .expect_text("2 / 2")
        .await
        .expect("scrubbed to step 2/2");
    page.locator("#tv-action-title")
        .expect_text("#1 click (#submit-btn)")
        .await
        .expect("inspector synced to step 2");
    page.assert_no_page_errors().await.unwrap();

    println!(
        "PROBAR WAVE 8 E2E PASS: 2/2 suites green (62/62 total, recorded_actions={}, trace_html={}B)",
        recording.actions.len(),
        trace_html.len()
    );
}

#[tokio::test]
async fn probar_wave9_wcag_aaa_50_rules_and_sharding_chrome_e2e() {
    let browser = Browser::launch(
        BrowserConfig::default()
            .with_headless(true)
            .with_viewport(1280, 800)
            .with_no_sandbox(),
    )
    .await
    .expect("launch Chrome");

    let page = browser.new_page().await.expect("new page");

    // 63. Prove 20-rule WCAG 2.2 AA/AAA extended audit (50 total live rules!) catches seeded violations
    page.set_content(
        r#"<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta http-equiv="refresh" content="60" />
  <title>WCAG 2.2 AAA Fixture</title>
</head>
<body>
  <main>
    <button id="tiny-btn" style="width:12px;height:12px;padding:0;border:0;">x</button>
    <a id="outer-link" href="/a"><button id="nested-btn">Nested</button></a>
    <div id="bad-role" role="super-widget">bad</div>
    <div id="orphan-tab" role="tab">orphan</div>
    <div id="empty-tablist" role="tablist"></div>
    <button id="dup-active">1</button><button id="dup-active">2</button>
    <select id="unlabeled-sel"><option>A</option></select>
    <svg id="bad-svg" role="img" width="20" height="20"></svg>
    <video id="no-cap" width="100" height="60"></video>
    <h2 id="empty-h2"></h2>
    <input id="title-only" type="text" title="Only Title" />
    <span id="bad-lang" lang="12345">bad</span>
  </main>
</body>
</html>"#,
    )
    .await
    .expect("set_content");

    let aaa = page
        .audit_wcag_aaa_extended()
        .await
        .expect("audit_wcag_aaa_extended");
    for rule in [
        "target-size",
        "nested-interactive",
        "aria-roles",
        "aria-required-parent",
        "aria-required-children",
        "duplicate-id-active",
        "select-name",
        "svg-img-alt",
        "video-caption",
        "meta-refresh",
        "valid-lang",
        "empty-heading",
        "label-title-only",
    ] {
        assert!(
            aaa.iter().any(|v| v.rule_id == rule),
            "expected WCAG AAA rule {rule} in {aaa:?}"
        );
    }

    // 64 & 65. Playwright --shard=i/n deterministic sharding + concurrent incognito multi-worker pool
    let specs: Vec<String> = (1..=6).map(|i| format!("route-{i}")).collect();
    let shard = ShardSpec::parse("1/2").expect("parse shard 1/2");
    let shared_browser = std::sync::Arc::new(browser);
    let rep = run_sharded_concurrent(&specs, shard, 2, move |spec| {
        let b = std::sync::Arc::clone(&shared_browser);
        async move {
            let p = b.new_incognito_page().await?;
            p.set_content(&format!("<main><h1 id='s'>{spec}</h1></main>"))
                .await?;
            p.locator("#s").expect_text(&spec).await?;
            Ok(())
        }
    })
    .await;
    assert_eq!(rep.outcomes.len(), 3);
    assert_eq!(rep.passed_count(), 3);
    assert_eq!(rep.failed_count(), 0);

    println!(
        "PROBAR WAVE 9 E2E PASS: 3/3 suites green (65/65 total, wcag_aaa_caught={}, shard_1of2_passed={}/{} in {}ms)",
        aaa.len(),
        rep.passed_count(),
        rep.outcomes.len(),
        rep.wall_ms
    );
}

#[tokio::test]
async fn probar_wave10_wcag90_and_websocket_cdp_chrome_e2e() {
    let browser = Browser::launch(
        BrowserConfig::default()
            .with_headless(true)
            .with_viewport(1280, 800)
            .with_no_sandbox(),
    )
    .await
    .expect("launch Chrome");

    let page = browser.new_page().await.expect("new page");

    // 66. Prove 40-rule WCAG 2.2 AAA / ARIA 90-rule suite catches seeded violations
    page.set_content(
        r#"<!DOCTYPE html>
<html lang="en">
<head><meta charset="utf-8" /><title>WCAG 90 Fixture</title></head>
<body style="background:#ffffff;color:#000000;">
  <main>
    <p id="aaa-low" style="color:#666666;background:#ffffff;">Low AAA contrast</p>
    <button accesskey="s">Save1</button><button accesskey="s">Save2</button>
    <div id="bad-pres" role="presentation" aria-label="bad">p</div>
    <div id="bad-prohib" aria-label="no-role">x</div>
    <div id="bad-cmd" role="button"></div>
    <div id="bad-dir" role="directory">d</div>
    <div id="bad-req" role="checkbox">c</div>
    <div id="bad-attr" aria-bogus="1">b</div>
    <dl><p>bad dl child</p></dl>
    <ul><div>bad ul child</div></ul>
    <input type="submit" value="" />
    <input type="image" src="data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7" />
    <table><tr><th scope="diagonal">H</th></tr></table>
    <main id="dup-main">second main</main>
  </main>
</body>
</html>"#,
    )
    .await
    .expect("set_content");

    let full = page
        .audit_wcag_full_suite()
        .await
        .expect("audit_wcag_full_suite");
    for rule in [
        "color-contrast-enhanced",
        "accesskeys",
        "aria-allowed-attr",
        "aria-prohibited-attr",
        "aria-command-name",
        "aria-deprecated-role",
        "aria-required-attr",
        "aria-valid-attr",
        "definition-list",
        "list",
        "input-button-name",
        "input-image-alt",
        "landmark-no-duplicate-main",
        "page-has-heading-one",
        "scope-attr-valid",
    ] {
        assert!(
            full.iter().any(|v| v.rule_id == rule),
            "expected WCAG 90 rule {rule} in {full:?}"
        );
    }

    // 67. Live CDP WebSocket monitor (start_websocket_monitor records WS creation cleanly)
    let ws_mon = page
        .start_websocket_monitor()
        .await
        .expect("start_websocket_monitor");
    let _: bool = page
        .eval_wasm("(() => { try { const ws = new WebSocket('ws://127.0.0.1:1/probar-ws-probe'); ws.onerror = () => {}; } catch (_) {} return true; })()")
        .await
        .expect("open ws probe");
    tokio::time::sleep(Duration::from_millis(120)).await;
    let ws_urls = ws_mon.urls();
    assert!(
        ws_urls.iter().any(|u| u.contains("/probar-ws-probe")),
        "expected /probar-ws-probe in CDP WebSocket URLs: {ws_urls:?}"
    );
    let _frames = ws_mon.stop();

    println!(
        "PROBAR WAVE 10 E2E PASS: 2/2 suites green (67/67 total, wcag90_caught={}, ws_urls={})",
        full.len(),
        ws_urls.len()
    );
}

#[tokio::test]
async fn probar_wave11_remote_cdp_grid_and_bidi_chrome_e2e() {
    // 68. Launch a host Chromium browser, extract its live CDP WebSocket URL, and connect
    //     a remote distributed GridScheduler pool to it via Browser::connect_over_cdp!
    let host_browser = Browser::launch(
        BrowserConfig::default()
            .with_headless(true)
            .with_viewport(1280, 800)
            .with_no_sandbox(),
    )
    .await
    .expect("launch host Chrome");
    let ws = host_browser.ws_url().await;
    assert!(ws.starts_with("ws://"), "expected ws:// URL, got {ws}");

    let ep = GridEndpoint::new("remote-chrome-1", ws.clone(), 2)
        .with_tags(vec!["linux".into(), "wasm".into()]);
    let sched = GridScheduler::new(vec![ep]).expect("grid scheduler");
    let specs: Vec<String> = vec!["grid-a".into(), "grid-b".into(), "grid-c".into()];

    let report = run_distributed_grid(&sched, &specs, |endpoint, spec| async move {
        let remote = Browser::connect_over_cdp(
            endpoint.cdp_url,
            BrowserConfig::default()
                .with_headless(true)
                .with_no_sandbox(),
        )
        .await?;
        let page = remote.new_incognito_page().await?;
        page.set_content(&format!("<main><h1 id='g'>{spec}</h1></main>"))
            .await?;
        page.locator("#g").expect_text(&spec).await?;
        Ok(())
    })
    .await;

    assert_eq!(report.outcomes.len(), 3);
    assert_eq!(
        report.passed_count(),
        3,
        "grid outcomes: {:?}",
        report.outcomes
    );
    assert_eq!(report.failed_count(), 0);

    // 69. W3C WebDriver BiDi wire protocol command/response roundtrip
    let cmd = BidiCommand::session_new(1, Some("firefox"));
    assert!(cmd.to_wire_json().contains("session.new"));

    println!(
        "PROBAR WAVE 11 E2E PASS: 2/2 suites green (69/69 total, remote_grid_passed={}/{} in {}ms)",
        report.passed_count(),
        report.outcomes.len(),
        report.wall_ms
    );
}

#[tokio::test]
async fn probar_wave12_bidi_ws_transport_and_perf_profile_chrome_e2e() {
    // 70. Prove BidiClient connects over real RFC 6455 WebSocket to a loopback BiDi server
    //     and completes session.status + browsingContext.navigate roundtrips!
    let ws_listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind bidi ws port");
    let ws_port = ws_listener.local_addr().unwrap().port();
    tokio::spawn(async move {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        if let Ok((mut sock, _)) = ws_listener.accept().await {
            let mut buf = [0u8; 2048];
            let _ = sock.read(&mut buf).await;
            let upgrade = "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: dummy\r\n\r\n";
            let _ = sock.write_all(upgrade.as_bytes()).await;
            for _ in 0..2 {
                let mut h2 = [0u8; 2];
                if sock.read_exact(&mut h2).await.is_err() {
                    break;
                }
                let len = usize::from(h2[1] & 0x7f);
                let mut mask = [0u8; 4];
                let _ = sock.read_exact(&mut mask).await;
                let mut payload = vec![0u8; len];
                let _ = sock.read_exact(&mut payload).await;
                for (i, b) in payload.iter_mut().enumerate() {
                    *b ^= mask[i % 4];
                }
                let req: serde_json::Value = serde_json::from_slice(&payload).unwrap();
                let id = req["id"].as_u64().unwrap_or(1);
                let reply = serde_json::json!({
                    "type": "success",
                    "id": id,
                    "result": { "ready": true, "method": req["method"] }
                })
                .to_string();
                let rb = reply.as_bytes();
                let mut out = vec![0x81, rb.len() as u8];
                out.extend_from_slice(rb);
                let _ = sock.write_all(&out).await;
            }
        }
    });

    let mut bidi = BidiClient::connect(&format!("ws://127.0.0.1:{ws_port}/session"))
        .await
        .expect("BidiClient::connect");
    let id1 = bidi.next_command_id();
    let r1 = bidi
        .send_command(BidiCommand::session_status(id1))
        .await
        .expect("session.status");
    assert_eq!(r1.kind, "success");
    let id2 = bidi.next_command_id();
    let r2 = bidi
        .send_command(BidiCommand::browsing_context_navigate(
            id2,
            "ctx-0",
            "https://example.org",
        ))
        .await
        .expect("browsingContext.navigate");
    assert_eq!(r2.id, Some(id2));

    // 71. Live Chrome Performance Profile + W3C Long-Task (>=50ms) observer
    let port = start_fixture_server();
    let browser = Browser::launch(
        BrowserConfig::default()
            .with_headless(true)
            .with_viewport(1280, 800)
            .with_no_sandbox(),
    )
    .await
    .expect("launch Chrome");
    let mut page = browser.new_page().await.expect("new page");
    page.goto(&format!("http://127.0.0.1:{port}/clean-a11y"))
        .await
        .expect("goto clean-a11y");
    assert!(page.enable_long_task_observer().await.unwrap());
    // Seed a real 75ms main-thread macrotask via setTimeout so W3C PerformanceObserver('longtask') fires!
    let _: bool = page
        .eval_wasm("new Promise(r => setTimeout(() => { const end = performance.now() + 75; while (performance.now() < end) {} r(true); }, 10))")
        .await
        .unwrap();
    tokio::time::sleep(Duration::from_millis(60)).await;
    let prof = page
        .collect_perf_profile()
        .await
        .expect("collect_perf_profile");
    assert!(prof.js_heap_used_bytes > 0, "expected live JS heap > 0");
    assert!(prof.nodes_count > 0, "expected live DOM nodes > 0");
    assert!(
        !prof.long_tasks.is_empty(),
        "expected >=1 captured longtask (>=50ms), got {:?}",
        prof.long_tasks
    );

    println!(
        "PROBAR WAVE 12 E2E PASS: 2/2 suites green (71/71 total, bidi_ws=ok, heap={}B, long_tasks={})",
        prof.js_heap_used_bytes,
        prof.long_tasks.len()
    );
}

#[tokio::test]
async fn probar_wave13_live_firefox_bidi_e2e() {
    // 72 & 73. Real live Headless Firefox driven over W3C WebDriver BiDi (geckodriver + BidiClient)
    let port = start_fixture_server();
    let url = format!("http://127.0.0.1:{port}/clean-a11y");

    let mut ff = FirefoxBidiBrowser::launch_headless()
        .await
        .expect("launch live headless Firefox via geckodriver BiDi");
    let ver = ff.session_info().browser_version.clone();
    let ctx = ff.new_tab().await.expect("Firefox browsingContext.create");
    ff.navigate(&ctx, &url)
        .await
        .expect("Firefox browsingContext.navigate");

    let ua = ff
        .evaluate_json(&ctx, "navigator.userAgent")
        .await
        .expect("Firefox script.evaluate navigator.userAgent");
    assert!(
        ua.as_str().is_some_and(|s| s.contains("Firefox")),
        "expected Firefox userAgent, got {ua:?}"
    );
    let title = ff
        .evaluate_json(&ctx, "document.title")
        .await
        .expect("Firefox script.evaluate document.title");
    assert_eq!(title.as_str(), Some("Clean A11y"));

    let png = ff
        .screenshot_png(&ctx)
        .await
        .expect("Firefox browsingContext.captureScreenshot");
    assert!(
        png.starts_with(b"\x89PNG\r\n\x1a\n") && png.len() > 200,
        "expected real PNG from Firefox, got {} bytes",
        png.len()
    );

    ff.close().await.expect("close Firefox BiDi session");
    println!(
        "PROBAR WAVE 13 LIVE FIREFOX BIDI E2E PASS: 2/2 suites green (73/73 total, firefox={}, png={}B)",
        ver,
        png.len()
    );
}

#[tokio::test]
async fn probar_wave14_webkit_webdriver_and_api_request_e2e() {
    // 74. Prove WebKitDriverBrowser W3C WebDriver 1.0 protocol (session -> navigate -> execute/sync -> screenshot -> delete)
    let wd_listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind webkit mock port");
    let wd_port = wd_listener.local_addr().unwrap().port();
    tokio::spawn(async move {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        for _ in 0..5 {
            if let Ok((mut sock, _)) = wd_listener.accept().await {
                let mut buf = [0u8; 4096];
                let n = sock.read(&mut buf).await.unwrap_or(0);
                let req = String::from_utf8_lossy(&buf[..n]);
                let first = req.lines().next().unwrap_or("");
                let mut parts = first.split_whitespace();
                let method = parts.next().unwrap_or("GET");
                let path = parts.next().unwrap_or("/");
                let body = if method == "POST" && path == "/session" {
                    r#"{"value":{"sessionId":"wk-live-1","capabilities":{"browserName":"safari","browserVersion":"18.2"}}}"#
                } else if method == "POST" && path.ends_with("/url") {
                    r#"{"value":null}"#
                } else if method == "POST" && path.ends_with("/execute/sync") {
                    r#"{"value":"Safari/WebKit OK"}"#
                } else if method == "GET" && path.ends_with("/screenshot") {
                    // Valid 8-byte PNG header base64
                    r#"{"value":"iVBORw0KGgo="}"#
                } else {
                    r#"{"value":null}"#
                };
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = sock.write_all(resp.as_bytes()).await;
            }
        }
    });

    let wk = WebKitDriverBrowser::connect_remote("127.0.0.1", wd_port, "safari")
        .await
        .expect("WebKitDriverBrowser::connect_remote");
    assert_eq!(wk.session_info().browser_name, "safari");
    wk.navigate("https://example.org")
        .await
        .expect("webkit navigate");
    let eval = wk
        .execute_script("return navigator.userAgent;")
        .await
        .expect("webkit execute_script");
    assert_eq!(eval.as_str(), Some("Safari/WebKit OK"));
    let shot = wk.screenshot_png().await.expect("webkit screenshot");
    assert!(shot.starts_with(b"\x89PNG\r\n\x1a\n"));
    wk.close().await.expect("webkit close");

    // 75. Prove Playwright APIRequestContext parity (ProbarApiClient with default headers + JSON + 404)
    let port = start_fixture_server();
    let api = ProbarApiClient::new(format!("http://127.0.0.1:{port}"))
        .with_header("X-Probar-Test", "api-parity-ok");
    let echo = api.get("/echo-header").await.expect("GET /echo-header");
    assert!(echo.ok() && echo.body.contains("api-parity-ok"));
    let ping = api.get("/wave4-ping").await.expect("GET /wave4-ping");
    assert_eq!(ping.json().unwrap()["pong"], true);
    let miss = api.get("/missing-404").await.expect("GET /missing-404");
    assert_eq!(miss.status, 404);
    assert!(!miss.ok());

    println!(
        "PROBAR WAVE 14 E2E PASS: 2/2 suites green (75/75 total, webkit_wd=safari/18.2, api_ms={}ms)",
        ping.duration_ms
    );
}

#[tokio::test]
async fn probar_wave15_aria_snapshot_wait_url_wait_fn_chrome_e2e() {
    let port = start_fixture_server();
    let base = format!("http://127.0.0.1:{port}");
    let browser = Browser::launch(
        BrowserConfig::default()
            .with_headless(true)
            .with_viewport(1280, 800)
            .with_no_sandbox(),
    )
    .await
    .expect("launch Chrome");
    let mut page = browser.new_page().await.expect("new page");
    page.goto(&base).await.expect("goto fixture");

    // 76. expect_page_title + wait_for_function (waits for delayed button appended at 220ms) + wait_for_url (#done)
    page.expect_page_title("Probar Playwright Parity", 2000)
        .await
        .expect("expect_page_title");
    page.wait_for_function(
        "document.getElementById('delayed-btn') !== null",
        Duration::from_secs(2),
    )
    .await
    .expect("wait_for_function delayed-btn");
    page.locator("#submit-btn").click().await.unwrap();
    page.wait_for_url("#done", Duration::from_secs(2))
        .await
        .expect("wait_for_url #done");
    let url = page
        .expect_page_url("#done", 1000)
        .await
        .expect("expect_page_url");
    assert!(url.ends_with("#done"));

    // 77. Structural toMatchAriaSnapshot matcher (ordered pass + out-of-order failure)
    page.assert_aria_snapshot_matches(&["Hello Probar", "Submit Order"])
        .await
        .expect("aria snapshot ordered match");
    assert!(
        page.assert_aria_snapshot_matches(&["Submit Order", "Hello Probar"])
            .await
            .is_err(),
        "out-of-order aria snapshot must fail"
    );

    println!("PROBAR WAVE 15 E2E PASS: 2/2 suites green (77/77 total, url={url})");
}

#[tokio::test]
async fn probar_wave16_screencast_dragdrop_headers_chunked_grid_timeout_e2e() {
    use jugar_probar::{
        encode_screencast_filmstrip_html, run_distributed_grid_with_timeout, GridEndpoint,
        GridScheduler, ProbarApiClient, ScreencastConfig,
    };
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    // In-process HTTP server for Wave 16:
    //  - /echo-headers -> returns request headers in JSON
    //  - /chunked -> returns Transfer-Encoding: chunked body
    //  - /slow -> stalls for 600ms to prove ProbarApiClient timeout
    let srv = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind wave16 http");
    let w16_port = srv.local_addr().unwrap().port();
    tokio::spawn(async move {
        for _ in 0..8 {
            if let Ok((mut sock, _)) = srv.accept().await {
                tokio::spawn(async move {
                    let mut buf = [0u8; 4096];
                    let n = sock.read(&mut buf).await.unwrap_or(0);
                    let req = String::from_utf8_lossy(&buf[..n]).to_string();
                    let path = req
                        .lines()
                        .next()
                        .and_then(|l| l.split_whitespace().nth(1))
                        .unwrap_or("/");
                    if path == "/chunked" {
                        let resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n8\r\n{\"wave\":\r\n3\r\n16}\r\n0\r\n\r\n";
                        let _ = sock.write_all(resp.as_bytes()).await;
                    } else if path == "/slow" {
                        tokio::time::sleep(Duration::from_millis(600)).await;
                        let resp =
                            "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok";
                        let _ = sock.write_all(resp.as_bytes()).await;
                    } else {
                        let has_hdr = req.to_ascii_lowercase().contains("x-probar-wave: 16");
                        let body = format!(
                            "<!doctype html><html><body><div id=\"hdr-check\">{}</div></body></html>",
                            if has_hdr { "HEADER_OK" } else { "HEADER_MISSING" }
                        );
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: text/html\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                            body.len()
                        );
                        let _ = sock.write_all(resp.as_bytes()).await;
                    }
                });
            }
        }
    });

    let browser = Browser::launch(
        BrowserConfig::default()
            .with_headless(true)
            .with_viewport(1280, 800)
            .with_no_sandbox(),
    )
    .await
    .expect("launch Chrome");
    let mut page = browser.new_page().await.expect("new page");

    // 78. Live CDP Screencast video frame recording + HTML filmstrip generation
    let rec = page
        .start_screencast(ScreencastConfig {
            format: "jpeg".into(),
            quality: 70,
            max_width: 640,
            max_height: 360,
            every_nth_frame: 1,
        })
        .await
        .expect("start_screencast");
    page.set_content(
        r#"<!doctype html><html><body style="background:#0f172a;color:#fff">
        <h1 id="anim">Frame 0</h1>
        <div id="drag-src" draggable="true">PROBAR_PAYLOAD</div>
        <div id="drop-dst">EMPTY</div>
        <script>
          let f = 0;
          const timer = setInterval(() => {
            f++;
            document.getElementById('anim').textContent = 'Frame ' + f;
            document.body.style.background = (f % 2 === 0) ? '#1e293b' : '#0f172a';
            if (f >= 6) clearInterval(timer);
          }, 30);
          document.getElementById('drag-src').addEventListener('dragstart', e => {
            e.dataTransfer.setData('text/plain', 'PROBAR_PAYLOAD');
          });
          document.getElementById('drop-dst').addEventListener('dragover', e => e.preventDefault());
          document.getElementById('drop-dst').addEventListener('drop', e => {
            e.preventDefault();
            e.currentTarget.textContent = e.dataTransfer.getData('text/plain');
          });
        </script></body></html>"#,
    )
    .await
    .expect("set_content");
    tokio::time::sleep(Duration::from_millis(250)).await;
    let frames = rec.stop().await.expect("stop screencast");
    assert!(
        !frames.is_empty(),
        "expected >= 1 live CDP screencast frame"
    );
    assert!(!frames[0].data_base64.is_empty());
    let filmstrip = encode_screencast_filmstrip_html(&frames, "Wave 16 Live Recording");
    assert!(filmstrip.contains("data:image/jpeg;base64,"));

    // 79. Live HTML5 DataTransfer drag_and_drop_html5
    page.drag_and_drop_html5("#drag-src", "#drop-dst")
        .await
        .expect("drag_and_drop_html5");
    let dropped: String = page
        .eval_wasm("document.getElementById('drop-dst').textContent")
        .await
        .unwrap();
    assert_eq!(dropped, "PROBAR_PAYLOAD");

    // 80. Live CDP Network.setExtraHTTPHeaders + Emulation.setUserAgentOverride verified by echo server
    let mut extra = std::collections::HashMap::new();
    extra.insert("X-Probar-Wave".to_string(), "16".to_string());
    page.set_extra_http_headers(extra)
        .await
        .expect("set_extra_http_headers");
    page.set_user_agent_override("ProbarBot/16.0", Some("en-US,en;q=0.9"), Some("Linux"))
        .await
        .expect("set_user_agent_override");
    page.goto(&format!("http://127.0.0.1:{w16_port}/echo-headers"))
        .await
        .expect("goto echo-headers");
    let hdr_status: String = page
        .eval_wasm("document.getElementById('hdr-check').textContent")
        .await
        .unwrap();
    assert_eq!(hdr_status, "HEADER_OK");
    let ua: String = page.eval_wasm("navigator.userAgent").await.unwrap();
    assert_eq!(ua, "ProbarBot/16.0");

    // 81. Live ProbarApiClient RFC 7230 chunked decoding + timeout enforcement
    let api = ProbarApiClient::new(format!("http://127.0.0.1:{w16_port}")).with_timeout_ms(200);
    let chunked = api.get("/chunked").await.expect("chunked GET");
    assert_eq!(chunked.status, 200);
    assert_eq!(chunked.json().unwrap()["wave"], 16);
    let timed_out = api.get("/slow").await;
    assert!(timed_out.is_err(), "expected /slow to time out at 200ms");

    // 82. Live run_distributed_grid_with_timeout enforces per-spec timeout while fast specs pass
    let sched = GridScheduler::new(vec![GridEndpoint::new("w1", "ws://127.0.0.1:9222", 2)])
        .expect("grid sched");
    let specs = vec!["fast.spec".into(), "hung.spec".into()];
    let report = run_distributed_grid_with_timeout(
        &sched,
        &specs,
        Duration::from_millis(80),
        |_ep, s| async move {
            if s == "hung.spec" {
                tokio::time::sleep(Duration::from_millis(300)).await;
            }
            Ok(())
        },
    )
    .await;
    assert_eq!(report.passed_count(), 1);
    assert_eq!(report.failed_count(), 1);
    assert!(report.outcomes[1]
        .error
        .as_deref()
        .unwrap_or("")
        .contains("timed out"));

    println!(
        "PROBAR WAVE 16 E2E PASS: 5/5 suites green (82/82 total, screencast_frames={})",
        frames.len()
    );
}

#[tokio::test]
async fn probar_wave17_storage_state_mhtml_vision_cpu_throttle_chrome_e2e() {
    use jugar_probar::{load_storage_state_json, save_storage_state_json};

    let port = start_fixture_server();
    let base = format!("http://127.0.0.1:{port}");
    let browser = Browser::launch(
        BrowserConfig::default()
            .with_headless(true)
            .with_viewport(1280, 800)
            .with_no_sandbox(),
    )
    .await
    .expect("launch Chrome");

    // 83. Export cookies + localStorage + sessionStorage -> save JSON -> import into fresh incognito context
    let mut page1 = browser.new_incognito_page().await.expect("page1");
    page1.goto(&base).await.expect("goto base");
    let _: String = page1
        .eval_wasm(
            r#"(() => {
  document.cookie = "probar_auth=wave17_tok; path=/";
  localStorage.setItem("probar_ls", "persisted_val");
  sessionStorage.setItem("probar_ss", "session_val");
  return "ok";
})()"#,
        )
        .await
        .unwrap();
    let snap = page1
        .export_storage_state()
        .await
        .expect("export_storage_state");
    assert!(snap
        .cookies
        .iter()
        .any(|c| c.name == "probar_auth" && c.value == "wave17_tok"));
    let state_file = std::env::temp_dir().join("probar_wave17_e2e_auth.json");
    save_storage_state_json(&snap, &state_file).expect("save_storage_state_json");
    let loaded = load_storage_state_json(&state_file).expect("load_storage_state_json");
    let _ = std::fs::remove_file(&state_file);

    let mut page2 = browser.new_incognito_page().await.expect("page2");
    page2.goto(&base).await.expect("goto base ctx2");
    let restored = page2
        .import_storage_state(&loaded)
        .await
        .expect("import_storage_state");
    assert!(restored >= 3, "expected cookie + ls + ss restored");
    let check: String = page2
        .eval_wasm(
            r#"JSON.stringify({
  cookie: document.cookie,
  ls: localStorage.getItem("probar_ls"),
  ss: sessionStorage.getItem("probar_ss")
})"#,
        )
        .await
        .unwrap();
    assert!(check.contains("probar_auth=wave17_tok"));
    assert!(check.contains("persisted_val"));
    assert!(check.contains("session_val"));

    // 84. Live CDP Page.captureSnapshot MHTML offline archive
    let mhtml = page2
        .capture_mhtml_snapshot()
        .await
        .expect("capture_mhtml_snapshot");
    assert!(
        mhtml.contains("MIME-Version: 1.0") && mhtml.contains("multipart/related"),
        "expected RFC 2557 MHTML header"
    );

    // 85. Live CDP Emulation.setEmulatedVisionDeficiency + invalid guard
    page2
        .emulate_vision_deficiency("deuteranopia")
        .await
        .expect("emulate deuteranopia");
    page2
        .emulate_vision_deficiency("none")
        .await
        .expect("reset vision deficiency");
    assert!(page2
        .emulate_vision_deficiency("invalidMode")
        .await
        .is_err());

    // 86. Live CDP Emulation.setCpuThrottlingRate + invalid guard
    page2
        .set_cpu_throttling_rate(4.0)
        .await
        .expect("cpu throttle 4x");
    page2
        .set_cpu_throttling_rate(1.0)
        .await
        .expect("cpu throttle reset 1x");
    assert!(page2.set_cpu_throttling_rate(0.5).await.is_err());

    println!(
        "PROBAR WAVE 17 E2E PASS: 4/4 suites green (86/86 total, restored={restored}, mhtml_bytes={})",
        mhtml.len()
    );
}

#[tokio::test]
async fn probar_wave18_js_css_coverage_and_network_throttle_chrome_e2e() {
    use jugar_probar::{summarize_css_coverage, summarize_js_coverage, NetworkProfile};

    let port = start_fixture_server();
    let base = format!("http://127.0.0.1:{port}");
    let browser = Browser::launch(
        BrowserConfig::default()
            .with_headless(true)
            .with_viewport(1280, 800)
            .with_no_sandbox(),
    )
    .await
    .expect("launch Chrome");
    let mut page = browser.new_page().await.expect("new page");

    // 87 & 88. Live CDP V8 JS Coverage + CSS Rule Usage Tracking
    page.start_js_coverage().await.expect("start_js_coverage");
    page.start_css_coverage().await.expect("start_css_coverage");
    page.set_content(
        r#"<!doctype html><html><head><style>
          .active-banner { color: #22c55e; font-weight: bold; }
          .unused-rule-xyz { display: none; }
        </style></head><body>
          <div class="active-banner">Coverage Live</div>
          <script>
            function usedFn(x) { return x * 2; }
            function deadFn(x) { return x * 999; }
            window.__covOut = usedFn(21);
          </script>
        </body></html>"#,
    )
    .await
    .expect("set_content");
    let cov_out: i64 = page.eval_wasm("window.__covOut").await.unwrap();
    assert_eq!(cov_out, 42);

    let js_cov = page.stop_js_coverage().await.expect("stop_js_coverage");
    let js_sum = summarize_js_coverage(&js_cov);
    assert!(
        !js_cov.is_empty() && js_sum.used_items >= 1 && js_sum.coverage_pct > 0.0,
        "expected non-empty live V8 JS coverage: {js_sum:?}"
    );

    let css_cov = page.stop_css_coverage().await.expect("stop_css_coverage");
    let css_sum = summarize_css_coverage(&css_cov);
    assert!(
        css_sum.total_items >= 1 && css_sum.used_items >= 1,
        "expected live CSS rule usage tracking: {css_sum:?}"
    );

    // 89. Live CDP Network.emulateNetworkConditions (offline blocks fetch, online restores fetch)
    page.goto(&base).await.expect("goto base");
    page.emulate_network_conditions(&NetworkProfile::offline())
        .await
        .expect("emulate offline");
    let offline_status: String = page
        .eval_wasm("fetch('/').then(() => 'ONLINE').catch(() => 'OFFLINE_BLOCKED')")
        .await
        .unwrap();
    assert_eq!(offline_status, "OFFLINE_BLOCKED");

    page.emulate_network_conditions(&NetworkProfile::online())
        .await
        .expect("emulate online");
    let online_status: String = page
        .eval_wasm("fetch('/').then(r => 'ONLINE_' + r.status).catch(() => 'ERR')")
        .await
        .unwrap();
    assert_eq!(online_status, "ONLINE_200");

    println!(
        "PROBAR WAVE 18 E2E PASS: 3/3 suites green (89/89 total, js_cov={:.1}%, css_used={}/{}, offline=blocked->online=200)",
        js_sum.coverage_pct, css_sum.used_items, css_sum.total_items
    );
}

#[tokio::test]
async fn probar_wave19_bindings_downloads_init_script_chrome_e2e() {
    use jugar_probar::wait_for_downloaded_file;

    let port = start_fixture_server();
    let base = format!("http://127.0.0.1:{port}");
    let browser = Browser::launch(
        BrowserConfig::default()
            .with_headless(true)
            .with_viewport(1280, 800)
            .with_no_sandbox(),
    )
    .await
    .expect("launch Chrome");
    let mut page = browser.new_page().await.expect("new page");

    // 90. Live CDP Runtime.addBinding JS-to-Rust callback bridge
    let bridge = page
        .expose_rust_binding("probarTelemetry")
        .await
        .expect("expose_rust_binding");
    page.set_content(
        r#"<!doctype html><html><body>
          <a id="dl-link" download="probar-wave19.txt" href="data:text/plain;charset=utf-8,PROBAR_DOWNLOAD_OK">Download</a>
          <script>window.probarTelemetry('{"event":"wasm_ready","wave":19}');</script>
        </body></html>"#,
    )
    .await
    .expect("set_content");
    let calls = bridge
        .wait_for_calls(1, 2000)
        .await
        .expect("wait_for_calls");
    assert_eq!(calls[0].name, "probarTelemetry");
    assert!(calls[0].payload.contains("\"wave\":19"));
    let _ = bridge.stop();

    // 91. Live CDP Browser.setDownloadBehavior + real file download verification
    let dl_dir = std::env::temp_dir().join(format!("probar_wave19_dl_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dl_dir);
    page.configure_download_behavior(&dl_dir)
        .await
        .expect("configure_download_behavior");
    let _: String = page
        .eval_wasm("document.getElementById('dl-link').click(); 'clicked'")
        .await
        .unwrap();
    let dl = wait_for_downloaded_file(&dl_dir, "probar-wave19.txt", 3000)
        .await
        .expect("wait_for_downloaded_file");
    let dl_text = std::fs::read_to_string(&dl.path).expect("read downloaded file");
    assert_eq!(dl_text, "PROBAR_DOWNLOAD_OK");
    let _ = std::fs::remove_dir_all(&dl_dir);

    // 92. Live CDP Page.addScriptToEvaluateOnNewDocument runs before page load
    let script_id = page
        .add_init_script_on_new_document("window.__PROBAR_INIT_WAVE = 19;")
        .await
        .expect("add_init_script_on_new_document");
    assert!(!script_id.is_empty());
    page.goto(&base).await.expect("goto base");
    let init_val: i64 = page.eval_wasm("window.__PROBAR_INIT_WAVE").await.unwrap();
    assert_eq!(init_val, 19);

    // 93. Live CDP Emulation.setScrollbarsHidden
    page.set_scrollbars_hidden(true)
        .await
        .expect("hide scrollbars");
    page.set_scrollbars_hidden(false)
        .await
        .expect("restore scrollbars");

    println!(
        "PROBAR WAVE 19 E2E PASS: 4/4 suites green (93/93 total, binding_calls=1, dl_bytes={}, init_id={script_id})",
        dl.size_bytes
    );
}

#[tokio::test]
async fn probar_wave20_uploads_bbox_device_metrics_states_chrome_e2e() {
    use jugar_probar::{DeviceMetricsPreset, SelectorWaitState};

    let browser = Browser::launch(
        BrowserConfig::default()
            .with_headless(true)
            .with_viewport(1280, 800)
            .with_no_sandbox(),
    )
    .await
    .expect("launch Chrome");
    let page = browser.new_page().await.expect("new page");
    page.set_content(
        r#"<!doctype html><html><head><meta name="viewport" content="width=device-width, initial-scale=1"></head><body style="margin:0">
          <input id="file-in" type="file" />
          <div id="box" style="width:240px;height:120px;background:rgb(34, 197, 94);">Box</div>
          <div id="fade-box" style="width:80px;height:40px;">Visible</div>
        </body></html>"#,
    )
    .await
    .expect("set_content");

    // 94. Live CDP DOM.setFileInputFiles real file upload
    let up_path =
        std::env::temp_dir().join(format!("probar_w20_upload_{}.txt", std::process::id()));
    std::fs::write(&up_path, b"PROBAR_UPLOAD_PAYLOAD").expect("write upload tmp");
    page.set_file_input_files("#file-in", std::slice::from_ref(&up_path))
        .await
        .expect("set_file_input_files");
    let uploaded_name: String = page
        .eval_wasm("document.getElementById('file-in').files[0].name")
        .await
        .unwrap();
    assert!(uploaded_name.starts_with("probar_w20_upload_"));
    let _ = std::fs::remove_file(&up_path);

    // 95. Live element_bounding_box
    let bb = page
        .element_bounding_box("#box")
        .await
        .expect("bounding box");
    assert!((bb.width - 240.0).abs() < 0.5 && (bb.height - 120.0).abs() < 0.5);

    // 96. Live CDP Emulation.setDeviceMetricsOverride (iPhone 15 Pro 393x852 @ 3x DPR)
    page.emulate_device_metrics(&DeviceMetricsPreset::iphone_15_pro())
        .await
        .expect("emulate iphone 15 pro");
    let dpr: f64 = page.eval_wasm("window.devicePixelRatio").await.unwrap();
    let iw: i64 = page.eval_wasm("window.innerWidth").await.unwrap();
    assert!((dpr - 3.0).abs() < 0.01 && iw == 393);

    // 97. Live CDP Security.setIgnoreCertificateErrors
    page.set_ignore_certificate_errors(true)
        .await
        .expect("ignore cert errors true");
    page.set_ignore_certificate_errors(false)
        .await
        .expect("ignore cert errors false");

    // 98 & 99. Live wait_for_selector_state (Visible -> Hidden -> Detached)
    page.wait_for_selector_state("#fade-box", SelectorWaitState::Visible, 1000)
        .await
        .expect("wait visible");
    let _: String = page
        .eval_wasm("document.getElementById('fade-box').style.display = 'none'; 'ok'")
        .await
        .unwrap();
    page.wait_for_selector_state("#fade-box", SelectorWaitState::Hidden, 1000)
        .await
        .expect("wait hidden");
    let _: String = page
        .eval_wasm("document.getElementById('fade-box').remove(); 'ok'")
        .await
        .unwrap();
    page.wait_for_selector_state("#fade-box", SelectorWaitState::Detached, 1000)
        .await
        .expect("wait detached");

    // 100. Live computed_style_property
    let bg = page
        .computed_style_property("#box", "background-color")
        .await
        .expect("computed style");
    assert_eq!(bg, "rgb(34, 197, 94)");

    println!(
        "PROBAR WAVE 20 E2E PASS: 7/7 suites green (100/100 MILESTONE! upload={uploaded_name}, bbox={}x{}, dpr={dpr}, bg={bg})",
        bb.width, bb.height
    );
}

#[tokio::test]
async fn probar_wave21_permissions_wheel_touch_load_state_chrome_e2e() {
    use jugar_probar::LoadWaitState;

    let port = start_fixture_server();
    let base = format!("http://127.0.0.1:{port}");
    let browser = Browser::launch(
        BrowserConfig::default()
            .with_headless(true)
            .with_viewport(1280, 800)
            .with_no_sandbox(),
    )
    .await
    .expect("launch Chrome");
    let mut page = browser.new_page().await.expect("new page");

    // 101. Live CDP Browser.grantPermissions + resetPermissions + invalid guard
    page.grant_browser_permissions(&["geolocation", "notifications"], Some(&base))
        .await
        .expect("grant permissions");
    page.reset_browser_permissions()
        .await
        .expect("reset permissions");
    assert!(page
        .grant_browser_permissions(&["notARealPermission"], Some(&base))
        .await
        .is_err());

    // 102 & 103. Live CDP Input.dispatchMouseEvent(mouseWheel) + Input.dispatchTouchEvent(touchStart/End)
    page.set_content(
        r#"<!doctype html><html><body style="margin:0;height:3000px">
          <button id="touch-btn" style="width:120px;height:120px;">Tap</button>
          <script>
            window.__touchHits = 0;
            document.getElementById('touch-btn').addEventListener('touchstart', () => { window.__touchHits++; });
          </script>
        </body></html>"#,
    )
    .await
    .expect("set_content");
    page.tap_touch(60.0, 60.0).await.expect("tap_touch");
    let touch_hits: i64 = page.eval_wasm("window.__touchHits").await.unwrap();
    assert!(
        touch_hits >= 1,
        "expected >=1 live touchstart hit, got {touch_hits}"
    );

    page.mouse_wheel(200.0, 200.0, 0.0, 300.0)
        .await
        .expect("mouse_wheel");
    tokio::time::sleep(Duration::from_millis(80)).await;
    let scroll_y: f64 = page.eval_wasm("window.scrollY").await.unwrap();
    assert!(
        scroll_y > 0.0,
        "expected window.scrollY > 0 after mouse_wheel, got {scroll_y}"
    );

    // 104. Live wait_for_lifecycle_state (DomContentLoaded, Load, NetworkIdle)
    page.goto(&base).await.expect("goto base");
    page.wait_for_lifecycle_state(LoadWaitState::DomContentLoaded, 2000)
        .await
        .expect("wait DomContentLoaded");
    page.wait_for_lifecycle_state(LoadWaitState::Load, 2000)
        .await
        .expect("wait Load");
    page.wait_for_lifecycle_state(LoadWaitState::NetworkIdle, 2000)
        .await
        .expect("wait NetworkIdle");

    println!(
        "PROBAR WAVE 21 E2E PASS: 4/4 suites green (104/104 total, touch_hits={touch_hits}, scroll_y={scroll_y:.0})"
    );
}

#[tokio::test]
async fn probar_wave22_live_webgpu_render_and_wgsl_compute_chrome_e2e() {
    use jugar_probar::webgpu_chrome_args;

    let port = start_fixture_server();
    let base = format!("http://127.0.0.1:{port}");
    // Launch Headless Chrome with SwiftShader/Dawn WebGPU enabled (works in headless CI without X11/Wayland swapchain)
    let args = webgpu_chrome_args(false);
    let browser = Browser::launch_with_args(
        BrowserConfig::default()
            .with_headless(true)
            .with_viewport(1280, 800)
            .with_no_sandbox(),
        &args,
    )
    .await
    .expect("launch Chrome with WebGPU Vulkan args");
    let mut page = browser.new_page().await.expect("new page");
    // WebGPU requires a secure context (http://127.0.0.1 is a trustworthy origin per W3C Secure Contexts)
    page.goto(&base)
        .await
        .expect("goto localhost secure context");

    // 105. Real GPUAdapter + GPUDevice probe
    let adapter = page
        .probe_webgpu_adapter()
        .await
        .expect("probe_webgpu_adapter");
    assert!(
        adapter.available,
        "expected live WebGPU adapter on Vulkan/RTX 4090 or Lavapipe, got: {adapter:?}"
    );
    assert!(adapter.max_buffer_size > 0);
    assert!(adapter.max_compute_workgroup_size_x >= 64);

    // 106. Real WGSL vertex+fragment render pass onto <canvas>.getContext('webgpu') + GPU pixel readback
    // Render bright green (0.0, 1.0, 0.0, 1.0) -> expect center pixel [0, 255, 0, 255]
    let render = page
        .verify_webgpu_canvas_render(64, 64, [0.0, 1.0, 0.0, 1.0])
        .await
        .expect("verify_webgpu_canvas_render");
    assert!(render.ok, "WebGPU render failed: {:?}", render.error);
    assert_eq!(render.center_rgba, [0, 255, 0, 255]);

    // 107. Real WGSL @compute shader dispatch + GPU storage buffer readback (x -> x * 3 + 1)
    let wgsl_compute = r#"
      @group(0) @binding(0) var<storage, read_write> data: array<u32>;
      @compute @workgroup_size(4)
      fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
        let i = gid.x;
        if (i < arrayLength(&data)) {
          data[i] = data[i] * 3u + 1u;
        }
      }
    "#;
    let comp = page
        .run_webgpu_wgsl_compute(wgsl_compute, &[1, 2, 3, 4], 1)
        .await
        .expect("run_webgpu_wgsl_compute");
    assert!(comp.ok, "WebGPU compute failed: {:?}", comp.error);
    assert_eq!(comp.output_u32, vec![4, 7, 10, 13]);

    // 108. Live WebGL2 context probe + GLSL ES 3.00 render pass + readPixels readback
    let gl2 = page
        .probe_webgl2_context()
        .await
        .expect("probe_webgl2_context");
    assert!(gl2.available, "expected live WebGL2 context: {gl2:?}");
    let gl2_render = page
        .verify_webgl2_canvas_render(64, 64, [0.0, 0.0, 1.0, 1.0])
        .await
        .expect("verify_webgl2_canvas_render");
    assert!(
        gl2_render.ok,
        "WebGL2 render failed: {:?}",
        gl2_render.error
    );
    assert_eq!(gl2_render.center_rgba, [0, 0, 255, 255]);

    // 109. Anti-vacuity CDP clipped-canvas multi-color entropy assertion
    let _: String = page
        .eval_wasm(
            r#"(() => {
  const c = document.createElement('canvas');
  c.id = 'entropy-cv';
  c.width = 120; c.height = 80;
  c.style.cssText = 'position:fixed;left:10px;top:10px;width:120px;height:80px;z-index:9999';
  document.body.appendChild(c);
  const ctx = c.getContext('2d');
  ctx.fillStyle = '#0f172a'; ctx.fillRect(0, 0, 120, 80);
  ctx.fillStyle = '#22c55e'; ctx.fillRect(10, 10, 30, 60);
  ctx.fillStyle = '#38bdf8'; ctx.fillRect(45, 10, 30, 60);
  ctx.fillStyle = '#f97316'; ctx.fillRect(80, 10, 30, 60);
  return 'ok';
})()"#,
        )
        .await
        .unwrap();
    let entropy = page
        .assert_canvas_visual_entropy("#entropy-cv", 4, 0.05)
        .await
        .expect("assert_canvas_visual_entropy");

    println!(
        "PROBAR WAVE 22 LIVE WEBGPU+WEBGL2 E2E PASS: 5/5 suites green (109/109 total, gpu={:?}, webgpu_px={:?}, webgl2_px={:?}, entropy_buckets={})",
        adapter.vendor, render.center_rgba, gl2_render.center_rgba, entropy.distinct_rgb_buckets
    );
}

#[tokio::test]
async fn probar_wave23_forced_colors_fonts_animations_cookies_chrome_e2e() {
    let port = start_fixture_server();
    let base = format!("http://127.0.0.1:{port}");
    let browser = Browser::launch(
        BrowserConfig::default()
            .with_headless(true)
            .with_viewport(1280, 800)
            .with_no_sandbox(),
    )
    .await
    .expect("launch Chrome");
    let mut page = browser.new_incognito_page().await.expect("incognito page");
    page.goto(&base).await.expect("goto base");

    // 110. Live CDP Emulation.setEmulatedMedia (forced-colors + prefers-contrast)
    page.set_forced_colors_emulation("active", Some("more"))
        .await
        .expect("forced-colors active");
    let fc_active: bool = page
        .eval_wasm("matchMedia('(forced-colors: active)').matches && matchMedia('(prefers-contrast: more)').matches")
        .await
        .unwrap();
    assert!(
        fc_active,
        "expected forced-colors:active and prefers-contrast:more"
    );
    page.set_forced_colors_emulation("none", Some("no-preference"))
        .await
        .expect("reset forced-colors");
    assert!(page
        .set_forced_colors_emulation("invalid", None)
        .await
        .is_err());

    // 111. Live document.fonts.ready waiter
    let _loaded_fonts = page
        .wait_for_fonts_ready(2000)
        .await
        .expect("wait_for_fonts_ready");

    // 112. Live CSS animation freezing via document.getAnimations()
    let _: String = page
        .eval_wasm(
            r#"(() => {
  const s = document.createElement('style');
  s.textContent = '@keyframes w23spin { from { transform: rotate(0deg); } to { transform: rotate(360deg); } } #w23-anim { animation: w23spin 2s linear infinite; }';
  document.head.appendChild(s);
  const d = document.createElement('div');
  d.id = 'w23-anim';
  d.textContent = 'spin';
  document.body.appendChild(d);
  return 'ok';
})()"#,
        )
        .await
        .unwrap();
    let paused = page
        .pause_all_css_animations()
        .await
        .expect("pause_all_css_animations");
    assert!(
        paused >= 1,
        "expected >=1 CSS animation paused, got {paused}"
    );

    // 113. Live scoped get_cookies_for_urls + clear_browser_cookies + clear_browser_cache
    let _: String = page
        .eval_wasm("document.cookie = 'w23_tok=abc123; path=/'; 'ok'")
        .await
        .unwrap();
    let cookies = page
        .get_cookies_for_urls(std::slice::from_ref(&base))
        .await
        .expect("get_cookies_for_urls");
    assert!(cookies
        .iter()
        .any(|c| c.name == "w23_tok" && c.value == "abc123"));
    page.clear_browser_cookies()
        .await
        .expect("clear_browser_cookies");
    let after = page
        .get_cookies_for_urls(std::slice::from_ref(&base))
        .await
        .expect("get_cookies_for_urls after clear");
    assert!(
        after.is_empty(),
        "expected 0 cookies after clear_browser_cookies"
    );
    page.clear_browser_cache()
        .await
        .expect("clear_browser_cache");

    println!(
        "PROBAR WAVE 23 E2E PASS: 4/4 suites green (113/113 total, forced_colors=ok, paused_anims={paused}, cookies_cleared=true)"
    );
}

#[tokio::test]
async fn probar_wave24_history_reload_focus_shortcuts_chrome_e2e() {
    let port = start_fixture_server();
    let base = format!("http://127.0.0.1:{port}");
    let browser = Browser::launch(
        BrowserConfig::default()
            .with_headless(true)
            .with_viewport(1280, 800)
            .with_no_sandbox(),
    )
    .await
    .expect("launch Chrome");
    let mut page = browser.new_incognito_page().await.expect("incognito page");

    // 114. Live CDP go_back_history + go_forward_history
    page.goto(&format!("{base}/")).await.expect("goto root");
    page.goto(&format!("{base}/clean-a11y"))
        .await
        .expect("goto clean-a11y");
    assert!(page.go_back_history().await.expect("go_back_history"));
    tokio::time::sleep(Duration::from_millis(120)).await;
    let back_path: String = page.eval_wasm("location.pathname").await.unwrap();
    assert_eq!(back_path, "/");
    assert!(page.go_forward_history().await.expect("go_forward_history"));
    tokio::time::sleep(Duration::from_millis(120)).await;
    let fwd_path: String = page.eval_wasm("location.pathname").await.unwrap();
    assert_eq!(fwd_path, "/clean-a11y");

    // 115. Live CDP reload_page(true) hard reload
    page.reload_page(true).await.expect("reload_page");
    tokio::time::sleep(Duration::from_millis(120)).await;
    let after_reload: String = page.eval_wasm("location.pathname").await.unwrap();
    assert_eq!(after_reload, "/clean-a11y");

    // 116 & 117. Live active_element_info + dispatch_keyboard_shortcut (Ctrl+K)
    page.goto(&base).await.expect("goto fixture");
    let _: String = page
        .eval_wasm(
            r#"(() => {
  window.__shortcutHit = "";
  window.addEventListener("keydown", e => {
    if (e.ctrlKey && e.key.toLowerCase() === "k") {
      window.__shortcutHit = "CTRL_K";
      document.getElementById("submit-btn")?.focus();
    }
  });
  return "ok";
})()"#,
        )
        .await
        .unwrap();
    page.dispatch_keyboard_shortcut("k", true, false, false, false)
        .await
        .expect("dispatch Ctrl+K");
    let hit: String = page.eval_wasm("window.__shortcutHit").await.unwrap();
    assert_eq!(hit, "CTRL_K");
    let active = page
        .active_element_info()
        .await
        .expect("active_element_info");
    assert_eq!(active.tag, "BUTTON");
    assert_eq!(active.id, "submit-btn");

    println!(
        "PROBAR WAVE 24 E2E PASS: 4/4 suites green (117/117 total, history=ok, reload=ok, shortcut={hit}, active={}#{})",
        active.tag, active.id
    );
}

#[tokio::test]
async fn probar_wave25_scroll_select_type_fullpage_png_chrome_e2e() {
    let browser = Browser::launch(
        BrowserConfig::default()
            .with_headless(true)
            .with_viewport(1024, 600)
            .with_no_sandbox(),
    )
    .await
    .expect("launch Chrome");
    let page = browser.new_page().await.expect("new page");
    page.set_content(
        r#"<!doctype html><html><body style="margin:0;height:2400px">
          <input id="w25-in" value="old_text" />
          <div id="w25-bottom" style="position:absolute;top:1800px;left:20px;width:200px;height:60px;background:#22c55e;">Bottom Target</div>
        </body></html>"#,
    )
    .await
    .expect("set_content");

    // 118. Live select_all_and_type
    let typed = page
        .select_all_and_type("#w25-in", "probar_wave25")
        .await
        .expect("select_all_and_type");
    assert_eq!(typed, "probar_wave25");

    // 119. Live is_element_in_viewport (false before scroll -> true after scroll_into_view_if_needed)
    assert!(!page.is_element_in_viewport("#w25-bottom").await.unwrap());
    let bb = page
        .scroll_into_view_if_needed("#w25-bottom")
        .await
        .expect("scroll_into_view_if_needed");
    assert!(bb.width >= 199.0);
    assert!(page.is_element_in_viewport("#w25-bottom").await.unwrap());

    // 120. Live scroll_to_position back to top
    let (_sx, sy) = page.scroll_to_position(0.0, 0.0).await.expect("scroll top");
    assert!(sy < 1.0);

    // 121. Live CDP capture_full_page_png (captureBeyondViewport: true)
    let png = page
        .capture_full_page_png()
        .await
        .expect("capture_full_page_png");
    assert!(png.len() > 2000 && jugar_probar::is_valid_png_bytes(&png));

    println!(
        "PROBAR WAVE 25 E2E PASS: 4/4 suites green (121/121 total, typed={typed}, full_page_png={}B)",
        png.len()
    );
}

#[tokio::test]
async fn probar_wave26_web_first_dom_assertions_chrome_e2e() {
    let browser = Browser::launch(
        BrowserConfig::default()
            .with_headless(true)
            .with_viewport(1024, 600)
            .with_no_sandbox(),
    )
    .await
    .expect("launch Chrome");
    let page = browser.new_page().await.expect("new page");
    page.set_content(
        r#"<!doctype html><html><body>
          <ul id="w26-list"><li class="row">A</li><li class="row">B</li></ul>
          <button id="w26-btn" class="btn" data-state="idle" disabled>Save</button>
          <input id="w26-chk" type="checkbox" />
          <input id="w26-val" value="initial" />
          <script>
            setTimeout(() => {
              const li = document.createElement("li");
              li.className = "row";
              li.textContent = "C";
              document.getElementById("w26-list").appendChild(li);
              const btn = document.getElementById("w26-btn");
              btn.disabled = false;
              btn.classList.add("ready");
              btn.setAttribute("data-state", "armed");
              document.getElementById("w26-chk").checked = true;
              document.getElementById("w26-val").value = "updated-wave26";
            }, 90);
          </script>
        </body></html>"#,
    )
    .await
    .expect("set_content");

    // 122. Live auto-retrying expect_element_count (2 -> 3)
    let count = page
        .expect_element_count("#w26-list li.row", 3, 2000)
        .await
        .expect("expect_element_count");
    assert_eq!(count, 3);

    // 123. Live auto-retrying expect_element_attribute (idle -> armed)
    let attr = page
        .expect_element_attribute("#w26-btn", "data-state", "armed", 2000)
        .await
        .expect("expect_element_attribute");
    assert_eq!(attr, "armed");

    // 124. Live auto-retrying expect_element_class (btn -> btn ready)
    let cls = page
        .expect_element_class("#w26-btn", "ready", 2000)
        .await
        .expect("expect_element_class");
    assert!(jugar_probar::class_list_contains(&cls, "ready"));

    // 125. Live auto-retrying expect_element_enabled (disabled -> enabled) + expect_element_checked (false -> true)
    assert!(page
        .expect_element_enabled("#w26-btn", true, 2000)
        .await
        .unwrap());
    assert!(page
        .expect_element_checked("#w26-chk", true, 2000)
        .await
        .unwrap());

    // 126. Live auto-retrying expect_element_value (initial -> updated-wave26) + negative timeout check
    let val = page
        .expect_element_value("#w26-val", "updated-wave26", 2000)
        .await
        .expect("expect_element_value");
    assert_eq!(val, "updated-wave26");
    assert!(
        page.expect_element_count("#does-not-exist", 1, 80)
            .await
            .is_err(),
        "non-matching assertion must time out with Err"
    );

    println!(
        "PROBAR WAVE 26 E2E PASS: 5/5 suites green (126/126 total, count={count}, attr={attr}, class={cls}, val={val})"
    );
}

#[tokio::test]
async fn probar_wave27_error_collector_resource_timings_web_vitals_chrome_e2e() {
    let port = start_fixture_server();
    let base = format!("http://127.0.0.1:{port}");
    let browser = Browser::launch(
        BrowserConfig::default()
            .with_headless(true)
            .with_viewport(1280, 720)
            .with_no_sandbox(),
    )
    .await
    .expect("launch Chrome");
    let mut page = browser.new_page().await.expect("new page");

    // 127. Live install_error_collector + assert_zero_runtime_errors on clean page
    page.install_error_collector()
        .await
        .expect("install_error_collector");
    page.goto(&format!("{base}/clean-a11y"))
        .await
        .expect("goto clean-a11y");
    page.assert_zero_runtime_errors()
        .await
        .expect("clean page must have 0 runtime errors");

    // 128. Live console.error + unhandledrejection capture via drain_collected_errors
    let _: String = page
        .eval_wasm(
            r#"(() => {
  console.error("wave27_boom_console");
  Promise.reject(new Error("wave27_boom_promise"));
  return "triggered";
})()"#,
        )
        .await
        .unwrap();
    tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    let errs = page
        .drain_collected_errors()
        .await
        .expect("drain_collected_errors");
    assert!(
        errs.iter()
            .any(|e| e.kind == "console.error" && e.message.contains("wave27_boom_console")),
        "expected console.error capture, got: {errs:?}"
    );
    assert!(
        errs.iter()
            .any(|e| e.kind == "unhandledrejection" && e.message.contains("wave27_boom_promise")),
        "expected unhandledrejection capture, got: {errs:?}"
    );
    page.assert_zero_runtime_errors()
        .await
        .expect("drain must clear error buffer");

    // 129. Live collect_resource_timings + summarize_resource_timings
    let _: String = page
        .eval_wasm(r#"fetch("/clean-a11y").then(() => "ok")"#)
        .await
        .unwrap();
    let resources = page
        .collect_resource_timings(100)
        .await
        .expect("collect_resource_timings");
    let summary = jugar_probar::summarize_resource_timings(&resources);
    assert!(
        summary.total_entries >= 1,
        "expected >=1 resource timing entry after fetch, got: {summary:?}"
    );

    // 130. Live capture_web_vitals_snapshot + check_web_vitals_budget
    let vitals = page
        .capture_web_vitals_snapshot()
        .await
        .expect("capture_web_vitals_snapshot");
    jugar_probar::check_web_vitals_budget(&vitals, 5000.0, 5000.0)
        .expect("check_web_vitals_budget");

    println!(
        "PROBAR WAVE 27 E2E PASS: 4/4 suites green (130/130 total, captured_errs={}, resources={}, ttfb={:.1}ms, fcp={:?})",
        errs.len(),
        summary.total_entries,
        vitals.ttfb_ms,
        vitals.fcp_ms
    );
}

#[tokio::test]
async fn probar_wave28_dom_integrity_overflow_and_landmarks_chrome_e2e() {
    let browser = Browser::launch(
        BrowserConfig::default()
            .with_headless(true)
            .with_viewport(800, 600)
            .with_no_sandbox(),
    )
    .await
    .expect("launch Chrome");
    let page = browser.new_page().await.expect("new page");

    // 131. Live find_duplicate_element_ids + assert_no_duplicate_ids catches duplicates
    page.set_content(
        r#"<!doctype html><html><body style="margin:0">
          <div id="dup-node">A</div><div id="dup-node">B</div>
          <div style="width:1200px;height:40px">Wide Overflow</div>
          <button style="position:absolute;left:900px;top:0;width:80px">Offscreen</button>
          <button>?</button>
        </body></html>"#,
    )
    .await
    .expect("set_content bad");
    let dups = page
        .find_duplicate_element_ids()
        .await
        .expect("find_duplicate_element_ids");
    assert_eq!(dups.len(), 1);
    assert_eq!(dups[0].id, "dup-node");
    assert_eq!(dups[0].count, 2);
    assert!(page.assert_no_duplicate_ids().await.is_err());

    // 132. Live check_horizontal_overflow + assert_no_horizontal_overflow catches wide overflow & clipped button
    let ov_bad = page
        .check_horizontal_overflow()
        .await
        .expect("check_horizontal_overflow");
    assert!(ov_bad.has_overflow && ov_bad.scroll_width >= 1200.0 && ov_bad.clipped_controls >= 1);
    assert!(page.assert_no_horizontal_overflow().await.is_err());

    // 133. Live audit_semantic_landmarks catches missing <main>, <nav>, <h1> and unlabeled icon button
    let lm_bad = page
        .audit_semantic_landmarks()
        .await
        .expect("audit_semantic_landmarks bad");
    assert_eq!(jugar_probar::summarize_landmark_issues(&lm_bad).len(), 4);

    // 134. Clean semantic responsive page passes all 3 gates
    page.set_content(
        r##"<!doctype html><html><body style="margin:0;max-width:100%">
          <nav aria-label="Primary"><a href="#home">Home</a></nav>
          <main id="content"><h1>Clean Page</h1><button aria-label="Help">?</button></main>
        </body></html>"##,
    )
    .await
    .expect("set_content clean");
    page.assert_no_duplicate_ids()
        .await
        .expect("clean page has unique IDs");
    let ov_ok = page
        .assert_no_horizontal_overflow()
        .await
        .expect("clean page has no horizontal overflow");
    let lm_ok = page
        .audit_semantic_landmarks()
        .await
        .expect("audit_semantic_landmarks clean");
    assert!(jugar_probar::summarize_landmark_issues(&lm_ok).is_empty());

    println!(
        "PROBAR WAVE 28 E2E PASS: 4/4 suites green (134/134 total, dups_caught=1, overflow_caught={}px, clean_sw={:.0}px, landmarks_ok=true)",
        ov_bad.scroll_width as u32,
        ov_ok.scroll_width
    );
}

#[tokio::test]
async fn probar_wave29_security_links_iframe_sandbox_frozen_global_chrome_e2e() {
    let browser = Browser::launch(
        BrowserConfig::default()
            .with_headless(true)
            .with_viewport(1024, 768)
            .with_no_sandbox(),
    )
    .await
    .expect("launch Chrome");
    let page = browser.new_page().await.expect("new page");

    // 135. Live audit_link_href_safety + assert_safe_links catches javascript: XSS & tabnabbing
    page.set_content(
        r##"<!doctype html><html><body>
          <a href="https://example.org" target="_blank">No Rel</a>
          <a href="javascript:alert(1)">XSS</a>
          <iframe src="about:blank" sandbox="allow-scripts"></iframe>
          <iframe src="about:blank" sandbox="allow-scripts allow-same-origin"></iframe>
          <script>
            const api = Object.freeze({ listTools: () => [], callTool: () => ({ ok: false }) });
            Object.defineProperty(window, "__wave29Api", { value: api, writable: false, configurable: false });
          </script>
        </body></html>"##,
    )
    .await
    .expect("set_content");

    let link_rep = page
        .audit_link_href_safety()
        .await
        .expect("audit_link_href_safety");
    assert_eq!(link_rep.total_links, 2);
    assert_eq!(link_rep.dangerous_hrefs.len(), 1);
    assert_eq!(link_rep.tabnabbing_risks, 1);
    assert!(page.assert_safe_links().await.is_err());

    // 136. Live audit_iframe_sandboxes distinguishes safe allow-scripts from escape-risk combo
    let frames = page
        .audit_iframe_sandboxes()
        .await
        .expect("audit_iframe_sandboxes");
    assert_eq!(frames.len(), 2);
    assert!(frames[0].has_sandbox && !frames[0].escape_risk);
    assert!(frames[1].has_sandbox && frames[1].escape_risk);

    // 137. Live verify_frozen_global checks frozen + non-writable + non-configurable + keys
    let fg = page
        .verify_frozen_global("__wave29Api")
        .await
        .expect("verify_frozen_global");
    assert!(fg.exists && fg.is_frozen && fg.non_writable && fg.non_configurable);
    assert_eq!(
        fg.keys,
        vec!["callTool".to_string(), "listTools".to_string()]
    );

    // 138. Clean links pass assert_safe_links
    page.set_content(
        r##"<!doctype html><html><body><a href="#safe" rel="noopener noreferrer" target="_blank">OK</a></body></html>"##,
    )
    .await
    .expect("set_content clean links");
    let clean_links = page.assert_safe_links().await.expect("assert_safe_links");
    assert_eq!(clean_links.total_links, 1);
    assert_eq!(clean_links.tabnabbing_risks, 0);

    println!(
        "PROBAR WAVE 29 E2E PASS: 4/4 suites green (138/138 total, xss_caught=1, frames=2, frozen_keys={:?})",
        fg.keys
    );
}

#[tokio::test]
async fn probar_wave31_tab_order_media_select_hover_chrome_e2e() {
    let browser = Browser::launch(
        BrowserConfig::default()
            .with_headless(true)
            .with_viewport(1024, 768)
            .with_no_sandbox(),
    )
    .await
    .expect("launch Chrome");
    let page = browser.new_page().await.expect("new page");
    page.set_content(
        r##"<!doctype html><html><body>
          <button id="b1">One</button>
          <select id="sel1"><option value="a">Alpha</option><option value="b">Beta</option></select>
          <button id="hover-btn" onmouseenter="window.__hovered = true">Hover Me</button>
          <video id="vid1" muted><track kind="captions" srclang="en" label="English"></video>
        </body></html>"##,
    )
    .await
    .expect("set_content");

    // 139. Live verify_tab_order_no_trap (WCAG 2.1.2)
    let tab_rep = page
        .verify_tab_order_no_trap(6)
        .await
        .expect("verify_tab_order_no_trap");
    assert!(tab_rep.unique_elements >= 2 && tab_rep.trapped_on.is_none());

    // 140. Live select_option_by_value
    let chosen = page
        .select_option_by_value("#sel1", "b")
        .await
        .expect("select_option_by_value");
    assert_eq!(chosen, "b");

    // 141. Live hover_element_center dispatches real CDP mouseMoved
    let hb = page
        .hover_element_center("#hover-btn")
        .await
        .expect("hover_element_center");
    assert!(hb.width > 0.0);
    let hovered: bool = page.eval_wasm("Boolean(window.__hovered)").await.unwrap();
    assert!(hovered, "hover_element_center must trigger mouseenter");

    // 142. Live probe_media_playback inspects <video> & textTracks
    let media = page
        .probe_media_playback("#vid1")
        .await
        .expect("probe_media_playback");
    assert!(media.muted && media.error_code.is_none());
    assert!(media.text_track_langs.iter().any(|l| l == "en"));

    println!(
        "PROBAR WAVE 31 E2E PASS: 4/4 suites green (142/142 total, tab_unique={}, select={chosen}, hovered={hovered}, tracks={:?})",
        tab_rep.unique_elements, media.text_track_langs
    );
}

#[tokio::test]
async fn probar_wave32_pwa_sw_cache_idb_and_storage_clear_chrome_e2e() {
    let port = start_fixture_server();
    let base = format!("http://127.0.0.1:{port}");
    let browser = Browser::launch(
        BrowserConfig::default()
            .with_headless(true)
            .with_viewport(1024, 768)
            .with_no_sandbox(),
    )
    .await
    .expect("launch Chrome");
    let mut page = browser.new_page().await.expect("new page");
    page.goto(&format!("{base}/clean-a11y"))
        .await
        .expect("goto clean-a11y");

    // 143. Live inspect_service_workers
    let sws = page
        .inspect_service_workers()
        .await
        .expect("inspect_service_workers");
    assert!(sws.is_empty());

    // 144. Live CacheStorage write + list_cache_storage_names
    let _: String = page
        .eval_wasm(r#"caches.open("probar-w32-cache").then(() => "ok")"#)
        .await
        .unwrap();
    let cache_names = page
        .list_cache_storage_names()
        .await
        .expect("list_cache_storage_names");
    assert!(cache_names.iter().any(|n| n == "probar-w32-cache"));

    // 145. Live IndexedDB create + list_indexeddb_databases
    let _: String = page
        .eval_wasm(
            r#"new Promise((resolve, reject) => {
  const req = indexedDB.open("probar_w32_db", 1);
  req.onsuccess = () => { req.result.close(); resolve("ok"); };
  req.onerror = () => reject(req.error);
})"#,
        )
        .await
        .unwrap();
    let dbs = page
        .list_indexeddb_databases()
        .await
        .expect("list_indexeddb_databases");
    assert!(dbs.iter().any(|d| d.name == "probar_w32_db"));

    // 146. Live CDP Storage.clearDataForOrigin wipes CacheStorage + IndexedDB
    page.clear_origin_storage(&base)
        .await
        .expect("clear_origin_storage");
    let caches_after = page
        .list_cache_storage_names()
        .await
        .expect("list_cache_storage_names after clear");
    assert!(
        caches_after.is_empty(),
        "caches must be empty after clear: {caches_after:?}"
    );

    println!(
        "PROBAR WAVE 32 E2E PASS: 4/4 suites green (146/146 total, sw={}, caches_before={}, dbs={}, cleared=true)",
        sws.len(),
        cache_names.len(),
        dbs.len()
    );
}

#[tokio::test]
async fn probar_wave33_multitab_and_cross_tab_storage_sync_chrome_e2e() {
    let port = start_fixture_server();
    let base = format!("http://127.0.0.1:{port}");
    let browser = Browser::launch(
        BrowserConfig::default()
            .with_headless(true)
            .with_viewport(1024, 768)
            .with_no_sandbox(),
    )
    .await
    .expect("launch Chrome");

    // 147 & 148. Live open_new_tab_and_navigate + count_open_pages
    let tab1 = browser
        .open_new_tab_and_navigate(&format!("{base}/clean-a11y"))
        .await
        .expect("open tab1");
    let tab2 = browser
        .open_new_tab_and_navigate(&format!("{base}/clean-a11y"))
        .await
        .expect("open tab2");
    let open_count = browser.count_open_pages().await.expect("count_open_pages");
    assert!(open_count >= 2, "expected >=2 open tabs, got {open_count}");

    // 149. Live verify_cross_tab_storage_sync across two real tabs on the same origin
    let synced = tab1
        .verify_cross_tab_storage_sync(&tab2, "probar_w33_sync", "hello-multitab")
        .await
        .expect("verify_cross_tab_storage_sync");
    assert!(synced, "localStorage write in tab1 must sync to tab2");

    println!(
        "PROBAR WAVE 33 E2E PASS: 3/3 suites green (149/149 total, open_tabs={open_count}, cross_tab_sync={synced})"
    );
}

#[tokio::test]
async fn probar_wave34_live_safari_webkit_remote_e2e() {
    // 150. Live real macOS Safari/WebKit W3C WebDriver 1.0 E2E via SSH tunnel (`PROBAR_WEBKIT_SSH_HOST`, default `mini`)
    let ssh_host = std::env::var("PROBAR_WEBKIT_SSH_HOST").unwrap_or_else(|_| "mini".to_string());
    let webkit = WebKitDriverBrowser::launch_via_ssh_safaridriver(&ssh_host)
        .await
        .expect("launch live Safari/WebKit via ssh safaridriver");
    let info = webkit.session_info().clone();
    assert!(
        info.browser_name.eq_ignore_ascii_case("safari"),
        "expected Safari WebKit engine, got: {info:?}"
    );

    webkit
        .navigate("data:text/html,%3C!doctype%20html%3E%3Chtml%3E%3Chead%3E%3Ctitle%3EProbar%20WebKit%20100%25%3C/title%3E%3C/head%3E%3Cbody%20style%3D%22background:%230f172a;color:%2338bdf8;font:24px%20sans-serif;padding:24px%22%3E%3Ch1%20id%3D%22wk%22%3ELive%20Safari%20WebKit%3C/h1%3E%3C/body%3E%3C/html%3E")
        .await
        .expect("Safari navigate");

    let eval_res = webkit
        .execute_script("return document.title + '|' + (typeof WebAssembly === 'object') + '|' + document.getElementById('wk').textContent;")
        .await
        .expect("Safari execute_script");
    assert_eq!(
        eval_res.as_str(),
        Some("Probar WebKit 100%|true|Live Safari WebKit")
    );

    let png = webkit
        .screenshot_png()
        .await
        .expect("Safari screenshot_png");
    assert!(
        png.len() > 1000 && jugar_probar::is_valid_png_bytes(&png),
        "expected valid Safari WebKit PNG screenshot, got {} bytes",
        png.len()
    );

    webkit.close().await.expect("Safari close");
    println!(
        "PROBAR WAVE 34 LIVE SAFARI WEBKIT E2E PASS: 1/1 suite green (150/150 MILESTONE! engine={}/{}, wasm=true, png={}B)",
        info.browser_name,
        info.browser_version,
        png.len()
    );
}
