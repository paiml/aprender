//! Browser E2E tests for `aprender-simulate-webgl` using `jugar-probar` under
//! headless Chrome + SwiftShader.
//!
//! Run with:
//! ```sh
//! SIM_WASM_DIST=crates/aprender-simulate-webgl/dist \
//!   cargo test -p aprender-simulate-webgl --features browser-e2e --test probar_webgl_e2e
//! ```
//!
//! Behavior:
//! - When `SIM_WASM_DIST` is unset, tests skip cleanly with a stderr note.
//! - When `SIM_WASM_DIST` IS set, any missing bundle artifact, Chrome launch
//!   failure, uncaught page error, blank canvas, failed context-restore, or
//!   missing no-WebGL poster fallback fails loudly.

#![cfg(all(not(target_arch = "wasm32"), feature = "browser-e2e"))]

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use aprender_simulate_webgl::e2e::{
    analyze_rgba_pixels, build_e2e_html, has_non_blank_pixels, NO_WEBGL_CHROME_ARGS,
    REQUIRED_BUNDLE_FILES, SWIFTSHADER_CHROME_ARGS,
};
use aprender_simulate_webgl::Preset;
use jugar_probar::{Browser, BrowserConfig};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

/// Resolve `SIM_WASM_DIST`, returning `None` if unset, or failing loudly if
/// set to a directory missing any required bundle artifact.
fn resolve_dist_dir() -> Option<PathBuf> {
    let raw = std::env::var("SIM_WASM_DIST").ok()?;
    let dir = PathBuf::from(&raw);
    assert!(
        dir.is_dir(),
        "SIM_WASM_DIST={raw:?} is set but is not an existing directory"
    );
    for file in REQUIRED_BUNDLE_FILES {
        let p = dir.join(file);
        assert!(
            p.is_file(),
            "SIM_WASM_DIST={raw:?} is missing required bundle artifact {file:?}"
        );
    }
    Some(dir)
}

/// Minimal async HTTP/1.1 static file server serving `index.html` + `dist_dir`.
async fn start_static_server(
    dist_dir: PathBuf,
    index_html: String,
) -> (String, tokio::task::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind local ephemeral TCP port");
    let port = listener.local_addr().expect("local addr").port();
    let base_url = format!("http://127.0.0.1:{port}");

    let dist = Arc::new(dist_dir);
    let html = Arc::new(index_html);

    let handle = tokio::spawn(async move {
        loop {
            let Ok((mut stream, _)) = listener.accept().await else {
                break;
            };
            let dist = Arc::clone(&dist);
            let html = Arc::clone(&html);
            tokio::spawn(async move {
                let mut buf = [0_u8; 4096];
                let Ok(n) = stream.read(&mut buf).await else {
                    return;
                };
                let req = String::from_utf8_lossy(&buf[..n]);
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
            });
        }
    });

    (base_url, handle)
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

    let mime = if filename.ends_with(".wasm") {
        "application/wasm"
    } else if filename.ends_with(".js") || filename.ends_with(".mjs") {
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

/// Sample RGBA8 pixels from the `[data-sim-canvas]` WebGL2 framebuffer inside
/// `requestAnimationFrame` (before the compositor clears the drawing buffer).
async fn read_webgl_canvas_rgba(page: &jugar_probar::Page) -> Vec<u8> {
    let expr = r#"(async () => {
        const canvas = document.querySelector('[data-sim-canvas]');
        if (!canvas) throw new Error('missing [data-sim-canvas]');
        const gl = canvas.getContext('webgl2');
        if (!gl) throw new Error('webgl2 context unavailable');
        return await new Promise((resolve) => {
            requestAnimationFrame(() => {
                const w = Math.min(canvas.width || 64, 64);
                const h = Math.min(canvas.height || 64, 64);
                const buf = new Uint8Array(w * h * 4);
                gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, buf);
                resolve(Array.from(buf));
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

async fn install_error_trap(page: &jugar_probar::Page) {
    let _ = page
        .evaluate(
            r#"(() => {
                window.__simE2eErrors = [];
                window.addEventListener('error', (e) => window.__simE2eErrors.push(String(e.message || e)));
                window.addEventListener('unhandledrejection', (e) => window.__simE2eErrors.push(String(e.reason || e)));
            })()"#,
        )
        .await;
}

async fn assert_zero_page_errors(page: &jugar_probar::Page) {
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
async fn webgl2_renders_non_blank_pixels() {
    let Some(dist) = resolve_dist_dir() else {
        eprintln!("[probar_webgl_e2e] SIM_WASM_DIST unset; skipping SwiftShader render test");
        return;
    };

    let html = build_e2e_html("sim_boot.js", Preset::EarthSun).expect("valid e2e HTML");
    let (base_url, server) = start_static_server(dist, html).await;

    let browser = launch_chrome_with_args(&SWIFTSHADER_CHROME_ARGS).await;
    let mut page = browser.new_page().await.expect("new_page");
    page.goto(&base_url).await.expect("goto index");
    install_error_trap(&page).await;

    // Allow WASM init + IntersectionObserver + initial WebGL2 frames.
    tokio::time::sleep(Duration::from_millis(800)).await;

    let rgba = read_webgl_canvas_rgba(&page).await;
    let stats = analyze_rgba_pixels(&rgba).expect("valid RGBA8 buffer");
    assert!(
        has_non_blank_pixels(&rgba),
        "expected non-blank WebGL2 canvas under SwiftShader, got {stats:?}"
    );
    assert_zero_page_errors(&page).await;

    let _ = browser.close().await;
    server.abort();
}

#[tokio::test]
async fn webgl_context_loss_and_restore_recovers() {
    let Some(dist) = resolve_dist_dir() else {
        eprintln!("[probar_webgl_e2e] SIM_WASM_DIST unset; skipping context loss/restore test");
        return;
    };

    let html = build_e2e_html("sim_boot.js", Preset::EarthSun).expect("valid e2e HTML");
    let (base_url, server) = start_static_server(dist, html).await;

    let browser = launch_chrome_with_args(&SWIFTSHADER_CHROME_ARGS).await;
    let mut page = browser.new_page().await.expect("new_page");
    page.goto(&base_url).await.expect("goto index");
    install_error_trap(&page).await;
    tokio::time::sleep(Duration::from_millis(800)).await;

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

    tokio::time::sleep(Duration::from_millis(250)).await;

    // Poster fallback must be visible while context is lost.
    let poster_shown = page
        .evaluate(
            r#"(() => {
                const p = document.querySelector('[data-sim-poster]');
                return p !== null && getComputedStyle(p).display !== 'none';
            })()"#,
        )
        .await
        .expect("poster check")
        .into_value::<bool>()
        .expect("poster bool");
    assert!(poster_shown, "poster should be visible during context loss");
    assert_zero_page_errors(&page).await;

    // Restore context and verify non-blank rendering resumes.
    let _ = page
        .evaluate("window.__simLoseExt.restoreContext(); true")
        .await
        .expect("restoreContext evaluate");
    tokio::time::sleep(Duration::from_millis(600)).await;

    let rgba = read_webgl_canvas_rgba(&page).await;
    let stats = analyze_rgba_pixels(&rgba).expect("valid RGBA8 after restore");
    assert!(
        has_non_blank_pixels(&rgba),
        "expected non-blank pixels after context restore, got {stats:?}"
    );
    assert_zero_page_errors(&page).await;

    let _ = browser.close().await;
    server.abort();
}

#[tokio::test]
async fn no_webgl_fallback_shows_accessible_poster() {
    let Some(dist) = resolve_dist_dir() else {
        eprintln!("[probar_webgl_e2e] SIM_WASM_DIST unset; skipping no-WebGL fallback test");
        return;
    };

    let html = build_e2e_html("sim_boot.js", Preset::Lagrange).expect("valid e2e HTML");
    let (base_url, server) = start_static_server(dist, html).await;

    let browser = launch_chrome_with_args(&NO_WEBGL_CHROME_ARGS).await;
    let mut page = browser.new_page().await.expect("new_page");
    page.goto(&base_url).await.expect("goto index");
    install_error_trap(&page).await;
    tokio::time::sleep(Duration::from_millis(700)).await;

    let fallback_ok = page
        .evaluate(
            r#"(() => {
                const canvas = document.querySelector('[data-sim-canvas]');
                const poster = document.querySelector('[data-sim-poster]');
                if (!canvas || !poster) return false;
                const posterVisible = getComputedStyle(poster).display !== 'none';
                const canvasRole = canvas.getAttribute('role') === 'img';
                const hasAria = Boolean(
                    (canvas.getAttribute('aria-label') || '').trim() &&
                    (poster.getAttribute('aria-label') || '').trim()
                );
                return posterVisible && canvasRole && hasAria;
            })()"#,
        )
        .await
        .expect("fallback evaluate")
        .into_value::<bool>()
        .expect("fallback bool");

    assert!(
        fallback_ok,
        "expected visible accessible poster fallback when WebGL2 is disabled"
    );
    assert_zero_page_errors(&page).await;

    let _ = browser.close().await;
    server.abort();
}
