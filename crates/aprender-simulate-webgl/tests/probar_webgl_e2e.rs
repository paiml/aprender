//! Browser E2E tests for `aprender-simulate-webgl` using `jugar-probar` under
//! headless Chrome + SwiftShader.
//!
//! Run with:
//! ```sh
//! SIM_WASM_DIST=crates/aprender-simulate-webgl/dist \
//!   cargo test -p aprender-simulate-webgl --features browser-e2e --test probar_webgl_e2e -- --ignored
//! ```
//!
//! All tests are marked `#[ignore]` so `cargo test --features browser-e2e` does
//! not vacuously pass without a built bundle + Chromium; when explicitly run
//! with `--ignored`, any missing `SIM_WASM_DIST`, missing artifact, Chrome
//! launch failure, uncaught page error, blank canvas, failed context-restore,
//! or missing no-WebGL poster fallback fails loudly.

#![cfg(all(not(target_arch = "wasm32"), feature = "browser-e2e"))]

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use aprender_simulate_webgl::e2e::{
    analyze_rgba_pixels, build_e2e_html, has_non_blank_pixels, NO_WEBGL_CHROME_ARGS,
    REQUIRED_BUNDLE_FILES, SWIFTSHADER_CHROME_ARGS,
};
use aprender_simulate_webgl::Preset;
use jugar_probar::{Browser, BrowserConfig, Page};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio::sync::oneshot;

const MAX_HTTP_REQ_BYTES: usize = 16_384;
const READY_TIMEOUT: Duration = Duration::from_secs(10);

const ERROR_TRAP_SCRIPT: &str = r#"(() => {
    window.__simE2eErrors = [];
    window.addEventListener('error', (e) => {
        window.__simE2eErrors.push(String((e && e.message) || e));
    }, true);
    window.addEventListener('unhandledrejection', (e) => {
        window.__simE2eErrors.push(String((e && e.reason) || e));
    });
})()"#;

/// Resolve `SIM_WASM_DIST`, failing loudly if unset or missing any required
/// bundle artifact.
fn require_dist_dir() -> PathBuf {
    let raw = std::env::var("SIM_WASM_DIST")
        .expect("SIM_WASM_DIST must be set to the built WASM dist directory");
    let dir = PathBuf::from(&raw);
    assert!(
        dir.is_dir(),
        "SIM_WASM_DIST={raw:?} is not an existing directory"
    );
    for file in REQUIRED_BUNDLE_FILES {
        let p = dir.join(file);
        assert!(
            p.is_file(),
            "SIM_WASM_DIST={raw:?} is missing required bundle artifact {file:?}"
        );
    }
    dir
}

struct StaticServer {
    base_url: String,
    shutdown: Option<oneshot::Sender<()>>,
    handle: tokio::task::JoinHandle<()>,
}

impl StaticServer {
    async fn start(dist_dir: PathBuf, index_html: String) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind local ephemeral TCP port");
        let port = listener.local_addr().expect("local addr").port();
        let base_url = format!("http://127.0.0.1:{port}");
        let (tx, mut rx) = oneshot::channel::<()>();

        let dist = Arc::new(dist_dir);
        let html = Arc::new(index_html);

        let handle = tokio::spawn(async move {
            let mut active = tokio::task::JoinSet::new();
            loop {
                tokio::select! {
                    _ = &mut rx => break,
                    accepted = listener.accept() => {
                        let Ok((stream, _)) = accepted else {
                            break;
                        };
                        let dist = Arc::clone(&dist);
                        let html = Arc::clone(&html);
                        active.spawn(handle_http_connection(stream, dist, html));
                    }
                }
            }
            active.abort_all();
        });

        Self {
            base_url,
            shutdown: Some(tx),
            handle,
        }
    }

    async fn stop(mut self) {
        if let Some(tx) = self.shutdown.take() {
            let _ = tx.send(());
        }
        let _ = self.handle.await;
    }
}

async fn handle_http_connection(
    mut stream: tokio::net::TcpStream,
    dist: Arc<PathBuf>,
    html: Arc<String>,
) {
    let mut buf = Vec::with_capacity(1024);
    let mut chunk = [0_u8; 1024];
    while buf.len() < MAX_HTTP_REQ_BYTES {
        let Ok(n) = stream.read(&mut chunk).await else {
            return;
        };
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&chunk[..n]);
        if buf.windows(4).any(|w| w == b"\r\n\r\n") {
            break;
        }
    }

    let req = String::from_utf8_lossy(&buf);
    let path = req
        .lines()
        .next()
        .and_then(|line| line.split_whitespace().nth(1))
        .unwrap_or("/");

    let (status, content_type, body) = serve_route(path, &dist, &html);
    let header = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    let _ = stream.write_all(header.as_bytes()).await;
    let _ = stream.write_all(&body).await;
}

fn serve_route(path: &str, dist: &Path, index_html: &str) -> (&'static str, &'static str, Vec<u8>) {
    let clean = path.split('?').next().unwrap_or("/");
    if clean == "/" || clean == "/index.html" {
        return (
            "200 OK",
            "text/html; charset=utf-8",
            index_html.as_bytes().to_vec(),
        );
    }

    let filename = clean.trim_start_matches('/');
    if filename.contains("..") || filename.contains('/') || filename.contains('\\') {
        return ("403 Forbidden", "text/plain", b"forbidden".to_vec());
    }

    let full = dist.join(filename);
    let Ok(bytes) = std::fs::read(&full) else {
        return ("404 Not Found", "text/plain", b"not found".to_vec());
    };

    let ext = Path::new(filename)
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("");
    let mime = if ext.eq_ignore_ascii_case("wasm") {
        "application/wasm"
    } else if ext.eq_ignore_ascii_case("js") || ext.eq_ignore_ascii_case("mjs") {
        "application/javascript; charset=utf-8"
    } else {
        "application/octet-stream"
    };
    ("200 OK", mime, bytes)
}

async fn launch_chrome_with_args(args: &[&str]) -> Browser {
    let config = BrowserConfig::default()
        .with_headless(true)
        .with_viewport(640, 480)
        .with_no_sandbox();
    Browser::launch_with_args(config, args)
        .await
        .expect("headless Chrome launch failed under SIM_WASM_DIST")
}

/// Register the page error trap via CDP `Page.addScriptToEvaluateOnNewDocument`
/// BEFORE `page.goto` so boot-time JS errors, 404s, MIME mismatches, and WASM
/// panics are captured from the very first tick.
async fn install_pre_navigation_error_trap(page: &Page) {
    let cdp = page
        .cdp_page()
        .await
        .expect("real CDP page required for pre-navigation error trap");
    cdp.evaluate_on_new_document(ERROR_TRAP_SCRIPT)
        .await
        .expect("Page.addScriptToEvaluateOnNewDocument failed");
}

async fn poll_until(page: &Page, js_predicate: &str, timeout: Duration, label: &str) {
    let deadline = Instant::now() + timeout;
    loop {
        let ok = page
            .evaluate(js_predicate)
            .await
            .ok()
            .and_then(|res| res.into_value::<bool>().ok())
            .unwrap_or(false);
        if ok {
            return;
        }
        assert!(
            Instant::now() < deadline,
            "timed out after {timeout:?} waiting for: {label}"
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

async fn wait_for_webgl_ready(page: &Page) {
    poll_until(
        page,
        r#"(() => {
            const canvas = document.querySelector('[data-sim-canvas]');
            const poster = document.querySelector('[data-sim-poster]');
            if (!canvas || !poster) return false;
            const roleOk = canvas.getAttribute('role') === 'img';
            const posterHidden = getComputedStyle(poster).display === 'none';
            const canvasVisible = getComputedStyle(canvas).visibility !== 'hidden';
            return roleOk && posterHidden && canvasVisible && canvas.width > 0 && canvas.height > 0;
        })()"#,
        READY_TIMEOUT,
        "WASM WebGL2 canvas ready and poster hidden",
    )
    .await;
}

/// Sample the full WebGL2 drawing buffer `(0, 0, canvas.width, canvas.height)`
/// after a double-`requestAnimationFrame` cycle so the sim's rAF render pass
/// has populated the framebuffer before compositing.
async fn read_webgl_canvas_rgba(page: &Page) -> Vec<u8> {
    let expr = r#"(async () => {
        const canvas = document.querySelector('[data-sim-canvas]');
        if (!canvas) throw new Error('missing [data-sim-canvas]');
        const gl = canvas.getContext('webgl2');
        if (!gl) throw new Error('webgl2 context unavailable');
        return await new Promise((resolve) => {
            requestAnimationFrame(() => {
                requestAnimationFrame(() => {
                    const w = canvas.width;
                    const h = canvas.height;
                    const buf = new Uint8Array(w * h * 4);
                    gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, buf);
                    resolve(Array.from(buf));
                });
            });
        });
    })()"#;

    let res = page
        .evaluate(expr)
        .await
        .expect("readPixels evaluate failed");
    res.into_value::<Vec<u8>>()
        .expect("readPixels did not return RGBA byte array")
}

async fn assert_zero_page_errors(page: &Page) {
    let res = page
        .evaluate("window.__simE2eErrors || []")
        .await
        .expect("read __simE2eErrors");
    let errors = res
        .into_value::<Vec<String>>()
        .expect("__simE2eErrors must be Vec<String>");
    assert!(
        errors.is_empty(),
        "unexpected uncaught page errors: {errors:?}"
    );
}

#[tokio::test]
#[ignore = "requires SIM_WASM_DIST and Chromium"]
async fn webgl2_renders_non_blank_pixels() {
    let dist = require_dist_dir();
    let html = build_e2e_html("sim_boot.js", Preset::EarthSun).expect("valid e2e HTML");
    let server = StaticServer::start(dist, html).await;

    let browser = launch_chrome_with_args(&SWIFTSHADER_CHROME_ARGS).await;
    let mut page = browser.new_page().await.expect("new_page");
    install_pre_navigation_error_trap(&page).await;
    page.goto(&server.base_url).await.expect("goto index");
    wait_for_webgl_ready(&page).await;

    let rgba = read_webgl_canvas_rgba(&page).await;
    let stats = analyze_rgba_pixels(&rgba).expect("valid RGBA8 buffer");
    assert!(
        has_non_blank_pixels(&rgba),
        "expected non-blank full-canvas WebGL2 output under SwiftShader, got {stats:?}"
    );
    assert_zero_page_errors(&page).await;

    let _ = browser.close().await;
    server.stop().await;
}

#[tokio::test]
#[ignore = "requires SIM_WASM_DIST and Chromium"]
async fn webgl_context_loss_and_restore_recovers() {
    let dist = require_dist_dir();
    let html = build_e2e_html("sim_boot.js", Preset::EarthSun).expect("valid e2e HTML");
    let server = StaticServer::start(dist, html).await;

    let browser = launch_chrome_with_args(&SWIFTSHADER_CHROME_ARGS).await;
    let mut page = browser.new_page().await.expect("new_page");
    install_pre_navigation_error_trap(&page).await;
    page.goto(&server.base_url).await.expect("goto index");
    wait_for_webgl_ready(&page).await;

    // Trigger WEBGL_lose_context -> loseContext().
    let lost_ok = page
        .evaluate(
            r#"(() => {
                const gl = document.querySelector('[data-sim-canvas]').getContext('webgl2');
                const ext = gl && gl.getExtension('WEBGL_lose_context');
                if (!ext) return false;
                window.__simLoseExt = ext;
                ext.loseContext();
                return true;
            })()"#,
        )
        .await
        .expect("loseContext evaluate")
        .into_value::<bool>()
        .expect("loseContext bool");
    assert!(lost_ok, "WEBGL_lose_context extension unavailable");

    // Context loss must hide canvas and show poster fallback with zero errors.
    poll_until(
        &page,
        r#"(() => {
            const canvas = document.querySelector('[data-sim-canvas]');
            const poster = document.querySelector('[data-sim-poster]');
            return canvas !== null
                && poster !== null
                && getComputedStyle(canvas).visibility === 'hidden'
                && getComputedStyle(poster).display !== 'none';
        })()"#,
        READY_TIMEOUT,
        "canvas hidden and poster visible after webglcontextlost",
    )
    .await;
    assert_zero_page_errors(&page).await;

    // Restore context, wait for active state, and verify non-blank full-canvas render.
    let _ = page
        .evaluate("window.__simLoseExt.restoreContext(); true")
        .await
        .expect("restoreContext evaluate");
    wait_for_webgl_ready(&page).await;

    let rgba = read_webgl_canvas_rgba(&page).await;
    let stats = analyze_rgba_pixels(&rgba).expect("valid RGBA8 after restore");
    assert!(
        has_non_blank_pixels(&rgba),
        "expected non-blank pixels after context restore, got {stats:?}"
    );
    assert_zero_page_errors(&page).await;

    let _ = browser.close().await;
    server.stop().await;
}

#[tokio::test]
#[ignore = "requires SIM_WASM_DIST and Chromium"]
async fn no_webgl_fallback_shows_accessible_poster() {
    let dist = require_dist_dir();
    let html = build_e2e_html("sim_boot.js", Preset::Lagrange).expect("valid e2e HTML");
    let server = StaticServer::start(dist, html).await;

    let browser = launch_chrome_with_args(&NO_WEBGL_CHROME_ARGS).await;
    let mut page = browser.new_page().await.expect("new_page");
    install_pre_navigation_error_trap(&page).await;
    page.goto(&server.base_url).await.expect("goto index");

    // Wait until on_gl_unavailable() runs: canvas becomes visibility:hidden,
    // role="img" is set, and poster remains visible with accessible aria-label.
    poll_until(
        &page,
        r#"(() => {
            const canvas = document.querySelector('[data-sim-canvas]');
            const poster = document.querySelector('[data-sim-poster]');
            if (!canvas || !poster) return false;
            const posterVisible = getComputedStyle(poster).display !== 'none';
            const canvasHidden = getComputedStyle(canvas).visibility === 'hidden';
            const canvasRole = canvas.getAttribute('role') === 'img';
            const hasAria = Boolean(
                (canvas.getAttribute('aria-label') || '').trim() &&
                (poster.getAttribute('aria-label') || '').trim()
            );
            return posterVisible && canvasHidden && canvasRole && hasAria;
        })()"#,
        READY_TIMEOUT,
        "accessible poster fallback with hidden canvas when WebGL2 is disabled",
    )
    .await;
    assert_zero_page_errors(&page).await;

    let _ = browser.close().await;
    server.stop().await;
}

#[tokio::test]
#[ignore = "requires SIM_WASM_DIST and Chromium"]
async fn canvas_preset_syncs_dropdown_and_ignores_canvas_click() {
    let dist = require_dist_dir();
    let html = build_e2e_html("sim_boot.js", Preset::InnerPlanets).expect("valid e2e HTML");
    let server = StaticServer::start(dist, html).await;

    let browser = launch_chrome_with_args(&SWIFTSHADER_CHROME_ARGS).await;
    let mut page = browser.new_page().await.expect("new_page");
    install_pre_navigation_error_trap(&page).await;
    page.goto(&server.base_url).await.expect("goto index");
    wait_for_webgl_ready(&page).await;

    // On mount, <select data-sim-action="preset"> and <select data-sim-action="speed">
    // must reflect the <canvas data-sim-preset="inner_planets"> initial preset.
    let initial_sync_ok = page
        .evaluate(
            r#"(() => {
                const presetSel = document.querySelector('[data-sim-action="preset"]');
                const speedSel = document.querySelector('[data-sim-action="speed"]');
                const emc = document.querySelector('[data-sim-readout="emc-id"]');
                return presetSel !== null
                    && speedSel !== null
                    && emc !== null
                    && presetSel.value === 'inner_planets'
                    && speedSel.value === '24'
                    && emc.textContent.trim() === 'physics/n_body_gravitational';
            })()"#,
        )
        .await
        .expect("initial preset sync evaluate")
        .into_value::<bool>()
        .expect("initial preset sync bool");
    assert!(
        initial_sync_ok,
        "expected dropdowns and emc-id to sync with inner_planets preset on mount"
    );

    // Wait for sim-days readout to advance past 0.0 (2 Hz readout cadence).
    poll_until(
        &page,
        r#"(() => {
            const el = document.querySelector('[data-sim-readout="sim-days"]');
            return el !== null && Number.parseFloat(el.textContent || '0') > 0.0;
        })()"#,
        READY_TIMEOUT,
        "sim-days readout to advance > 0.0",
    )
    .await;

    let before_days = page
        .evaluate(
            "Number.parseFloat((document.querySelector('[data-sim-readout=\"sim-days\"]') || {}).textContent || '0')",
        )
        .await
        .expect("read sim-days before click")
        .into_value::<f64>()
        .expect("sim-days f64");

    // Clicking <canvas data-sim-preset="inner_planets"> must NOT trigger a preset reset (#8061).
    let _ = page
        .evaluate("document.querySelector('[data-sim-canvas]').click(); true")
        .await
        .expect("canvas click evaluate");
    tokio::time::sleep(Duration::from_millis(600)).await;

    let after_days = page
        .evaluate(
            "Number.parseFloat((document.querySelector('[data-sim-readout=\"sim-days\"]') || {}).textContent || '0')",
        )
        .await
        .expect("read sim-days after click")
        .into_value::<f64>()
        .expect("sim-days f64");
    assert!(
        after_days >= before_days,
        "clicking <canvas data-sim-preset> reset simulation: before={before_days}, after={after_days}"
    );
    assert_zero_page_errors(&page).await;

    let _ = browser.close().await;
    server.stop().await;
}
