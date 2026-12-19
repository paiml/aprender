#![cfg(feature = "browser")]
//! Side-by-side Probar benchmark test mirroring `paiml/probar-playwright/bench/playwright/parity.spec.ts`.
//! Serves `bench/fixture/index.html` over loopback HTTP and measures real end-to-end wall time.

use jugar_probar::{Browser, BrowserConfig, ColorScheme, MediaEmulation, ReducedMotion};
use std::io::{Read, Write};
use std::net::TcpListener;
use std::time::{Duration, Instant};

const BENCH_FIXTURE_HTML: &str = r#"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Probar vs Playwright Parity Benchmark</title>
<style>
  body { margin: 0; padding: 24px; font-family: system-ui, sans-serif; background: #0f172a; color: #f8fafc; min-height: 1200px; }
  .card { padding: 12px; margin: 8px 0; border: 1px solid #334155; border-radius: 6px; background: #1e293b; }
  button { background: #1d4ed8; color: #ffffff; border: 0; padding: 8px 14px; border-radius: 4px; cursor: pointer; }
  input, select { background: #0f172a; color: #f8fafc; border: 1px solid #475569; padding: 6px; }
  #live-canvas { border: 1px solid #38bdf8; display: block; margin-top: 12px; }
</style>
</head>
<body>
  <h1 data-testid="app-title">Probar vs Playwright Parity Benchmark</h1>
  <div class="card">Active Alpha</div>
  <div class="card">Active Beta</div>
  <div class="card">Active Archived Gamma</div>
  <label for="email">Work Email</label>
  <input id="email" type="email" placeholder="you@paiml.com" />
  <select id="tier">
    <option value="free">Free</option>
    <option value="pro">Pro</option>
  </select>
  <label><input id="opt-in" type="checkbox" /> Subscribe</label>
  <button id="save-btn" type="button">Save Profile</button>
  <div id="result">idle</div>
  <div id="shadow-host"></div>
  <canvas id="live-canvas" width="160" height="80"></canvas>
  <script>
    document.getElementById('save-btn').addEventListener('click', () => {
      const email = document.getElementById('email').value;
      const tier = document.getElementById('tier').value;
      document.getElementById('result').textContent = 'saved:' + email + ':' + tier;
    });
    const host = document.getElementById('shadow-host');
    const sr = host.attachShadow({ mode: 'open' });
    const sbtn = document.createElement('button');
    sbtn.className = 'shadow-action';
    sbtn.textContent = 'Shadow Action';
    sbtn.addEventListener('click', () => { sbtn.textContent = 'shadow-ok'; });
    sr.appendChild(sbtn);
    const cv = document.getElementById('live-canvas');
    const ctx = cv.getContext('2d');
    let frame = 0;
    function tick() {
      frame++;
      ctx.fillStyle = '#0f172a';
      ctx.fillRect(0, 0, 160, 80);
      ctx.fillStyle = '#38bdf8';
      ctx.fillRect((frame * 5) % 140, 20, 20, 40);
      requestAnimationFrame(tick);
    }
    requestAnimationFrame(tick);
  </script>
</body>
</html>"#;

fn start_bench_server() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind bench port");
    let port = listener.local_addr().unwrap().port();
    std::thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            let mut s = stream;
            let mut buf = [0u8; 2048];
            let _ = s.read(&mut buf);
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{BENCH_FIXTURE_HTML}",
                BENCH_FIXTURE_HTML.len()
            );
            let _ = s.write_all(resp.as_bytes());
        }
    });
    port
}

#[tokio::test]
async fn probar_side_by_side_benchmark() {
    let port = start_bench_server();
    let url = format!("http://127.0.0.1:{port}/");
    let t0 = Instant::now();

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
    page.goto(&url).await.unwrap();
    page.get_by_test_id("app-title")
        .expect_visible()
        .await
        .unwrap();

    // 1. Live viewport resize (1280 -> 390 -> 1280)
    page.set_viewport_size(390, 844).await.unwrap();
    let w: u32 = page.eval_wasm("window.innerWidth").await.unwrap();
    assert_eq!(w, 390);
    page.set_viewport_size(1280, 800).await.unwrap();

    // 2. Media emulation (reduced-motion + dark)
    page.emulate_media(
        MediaEmulation::new()
            .with_reduced_motion(ReducedMotion::Reduce)
            .with_color_scheme(ColorScheme::Dark),
    )
    .await
    .unwrap();

    // 3. Fluent chained locator + filter + nth
    let active = page
        .locator(".card")
        .filter_has_text("Active")
        .filter_has_not_text("Archived");
    active.expect_count(2).await.unwrap();
    active.nth(1).expect_text("Beta").await.unwrap();

    // 4. Semantic label fill + select + check + role click
    page.get_by_label("Work Email")
        .fill("noah@paiml.com")
        .await
        .unwrap();
    page.select_option("#tier", "pro").await.unwrap();
    page.set_checked("#opt-in", true).await.unwrap();
    page.get_by_role("button", Some("Save Profile"))
        .click()
        .await
        .unwrap();
    page.locator("#result")
        .expect_text("saved:noah@paiml.com:pro")
        .await
        .unwrap();

    // 5. Shadow DOM piercing (trusted CDP click)
    page.pierce_click(".shadow-action").await.unwrap();
    assert_eq!(
        page.pierce_text_content(".shadow-action")
            .await
            .unwrap()
            .as_deref(),
        Some("shadow-ok")
    );

    // 6. Element-cropped + full-page screenshots + live animation proof
    let elem_png = page.locator("#live-canvas").screenshot().await.unwrap();
    assert!(elem_png.len() > 200);
    let full_png = page.screenshot_full_page().await.unwrap();
    assert!(full_png.len() > 500);
    let diff = page
        .assert_element_animates("#live-canvas", Duration::from_millis(80))
        .await
        .unwrap();
    assert!(diff > 50);

    // 7. localStorage + built-in WCAG 2.1 AA contrast & 60fps jank (beyond stock Playwright!)
    page.set_local_storage("bench_k", "ok").await.unwrap();
    assert_eq!(
        page.get_local_storage("bench_k").await.unwrap().as_deref(),
        Some("ok")
    );
    assert!(page.audit_color_contrast().await.unwrap().is_empty());
    let jank = page.measure_frame_jank(10).await.unwrap();
    assert!(jank.fps > 5.0);
    page.assert_no_page_errors().await.unwrap();

    let ms = t0.elapsed().as_millis();
    println!(
        "PROBAR_BENCH_MS={ms} fps={:.1} p50={:.1}ms p95={:.1}ms jank={} anim_diff={}B",
        jank.fps, jank.p50_ms, jank.p95_ms, jank.jank_frames_over_16ms, diff
    );
}
