//! Playwright-parity browser automation APIs for [`crate::browser::Page`].
//!
//! Closes the core gaps between Probar and Playwright:
//! - Live CDP viewport resizing (`set_viewport_size`, `set_viewport_with_dpr`) without relaunching Chrome
//! - CDP media emulation (`emulate_media`: `prefers-reduced-motion`, `prefers-color-scheme`, `screen`/`print`)
//! - Pre-load init scripts (`add_init_script`) & boot-time error capture (`enable_early_error_capture`, `assert_no_page_errors`)
//! - Playwright 5-point auto-waiting actionability (`click_actionable`, `fill`, `select_option`, `set_checked`, `hover`, `press_key`)
//! - Semantic [`crate::locator::Selector`] execution (`locator_click`, `locator_fill`, `locator_text_content`, `locator_count`, `locator_is_visible`, `locator_wait_for`)
//! - Auto-waiting `wait_for_*` (`wait_for_selector`, `wait_for_selector_hidden`, `wait_for_function`, `wait_for_url`, `wait_for_load_state`)
//! - Web-first auto-retrying assertions (`expect_visible`, `expect_hidden`, `expect_text`, `expect_value`, `expect_count`, `expect_url`, `expect_title`)
//! - Element-cropped (`screenshot_element`) & full-page (`screenshot_full_page`) CDP screenshots
//! - Navigation (`reload`, `go_back`, `go_forward`, `title`, `content`), `localStorage`, extra HTTP headers, and offline mode.

use crate::browser::Page;
use crate::locator::Selector;
#[cfg(feature = "browser")]
use crate::result::ProbarError;
use crate::result::ProbarResult;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::time::Duration;

/// Default auto-wait timeout matching Playwright ergonomics (5 seconds).
pub const DEFAULT_ACTION_TIMEOUT: Duration = Duration::from_secs(5);

/// Polling interval for auto-waiting actionability and web-first assertions.
pub const DEFAULT_POLL_INTERVAL: Duration = Duration::from_millis(50);

/// Emulated `prefers-color-scheme` media feature.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ColorScheme {
    /// `prefers-color-scheme: light`
    Light,
    /// `prefers-color-scheme: dark`
    Dark,
    /// `prefers-color-scheme: no-preference`
    NoPreference,
}

impl ColorScheme {
    /// CSS media feature value string.
    #[must_use]
    pub const fn as_css_value(self) -> &'static str {
        match self {
            Self::Light => "light",
            Self::Dark => "dark",
            Self::NoPreference => "no-preference",
        }
    }
}

/// Emulated `prefers-reduced-motion` media feature.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ReducedMotion {
    /// `prefers-reduced-motion: reduce`
    Reduce,
    /// `prefers-reduced-motion: no-preference`
    NoPreference,
}

impl ReducedMotion {
    /// CSS media feature value string.
    #[must_use]
    pub const fn as_css_value(self) -> &'static str {
        match self {
            Self::Reduce => "reduce",
            Self::NoPreference => "no-preference",
        }
    }
}

/// Playwright-style `page.emulateMedia(...)` configuration.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MediaEmulation {
    /// Optional CSS media type (`"screen"`, `"print"`, or `""` to reset).
    pub media: Option<String>,
    /// Optional `prefers-color-scheme` override.
    pub color_scheme: Option<ColorScheme>,
    /// Optional `prefers-reduced-motion` override.
    pub reduced_motion: Option<ReducedMotion>,
}

impl MediaEmulation {
    /// Create an empty media emulation config.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Set CSS media type (e.g. `"print"` or `"screen"`).
    #[must_use]
    pub fn with_media(mut self, media: impl Into<String>) -> Self {
        self.media = Some(media.into());
        self
    }

    /// Set `prefers-color-scheme`.
    #[must_use]
    pub const fn with_color_scheme(mut self, scheme: ColorScheme) -> Self {
        self.color_scheme = Some(scheme);
        self
    }

    /// Set `prefers-reduced-motion`.
    #[must_use]
    pub const fn with_reduced_motion(mut self, motion: ReducedMotion) -> Self {
        self.reduced_motion = Some(motion);
        self
    }

    /// Convert to `(name, value)` CDP media feature pairs.
    #[must_use]
    pub fn to_feature_pairs(&self) -> Vec<(&'static str, &'static str)> {
        let mut pairs = Vec::with_capacity(2);
        if let Some(cs) = self.color_scheme {
            pairs.push(("prefers-color-scheme", cs.as_css_value()));
        }
        if let Some(rm) = self.reduced_motion {
            pairs.push(("prefers-reduced-motion", rm.as_css_value()));
        }
        pairs
    }
}

/// Captured boot-time or runtime page error (`console.error`, `window.onerror`, `unhandledrejection`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PageErrorEntry {
    /// Error source kind: `"console.error"`, `"pageerror"`, or `"unhandledrejection"`.
    pub kind: String,
    /// Human-readable error message.
    pub message: String,
    /// Timestamp in milliseconds since epoch.
    pub timestamp_ms: u64,
}

/// Pre-load JavaScript injected via `Page.addScriptToEvaluateOnNewDocument` so boot-time
/// errors are captured before the first `<script>` or WASM module executes.
pub const EARLY_ERROR_CAPTURE_SCRIPT: &str = r#"(() => {
  if (window.__probarEarlyErrorsInstalled) return;
  window.__probarEarlyErrorsInstalled = true;
  window.__probarPageErrors = [];
  const push = (kind, msg) => {
    window.__probarPageErrors.push({ kind, message: String(msg), timestamp_ms: Date.now() });
  };
  const origErr = console.error.bind(console);
  console.error = (...args) => {
    push('console.error', args.map(a => {
      if (a instanceof Error) return a.stack || a.message;
      try { return typeof a === 'object' ? JSON.stringify(a) : String(a); } catch { return String(a); }
    }).join(' '));
    origErr(...args);
  };
  window.addEventListener('error', (ev) => {
    push('pageerror', ev.message || (ev.error && ev.error.stack) || 'Uncaught error');
  });
  window.addEventListener('unhandledrejection', (ev) => {
    const r = ev.reason;
    push('unhandledrejection', (r && r.stack) ? r.stack : String(r));
  });
})();"#;

/// Safely JSON-encode a string for embedding inside a JavaScript expression.
#[must_use]
pub fn js_string_literal(s: &str) -> String {
    serde_json::to_string(s).unwrap_or_else(|_| "\"\"".to_string())
}

/// Build a JS expression that resolves a Probar [`Selector`] to a single `Element | null`.
#[must_use]
pub fn js_resolve_selector(selector: &Selector) -> String {
    match selector {
        Selector::Css(css) => format!("document.querySelector({})", js_string_literal(css)),
        Selector::TestId(id) => {
            let q = format!("[data-testid={}]", js_string_literal(id));
            format!("document.querySelector({})", js_string_literal(&q))
        }
        Selector::Text(text) => format!(
            "(() => {{ const t = {}; const root = document.body || document.documentElement; if (!root) return null; const skip = new Set(['SCRIPT','STYLE','NOSCRIPT','TEMPLATE']); const all = Array.from(root.querySelectorAll('*')).filter(el => !skip.has(el.tagName)); return all.find(el => el.children.length === 0 && (el.textContent || '').trim().includes(t)) || all.find(el => (el.textContent || '').trim().includes(t)) || null; }})()",
            js_string_literal(text)
        ),
        Selector::Role { role, name } => {
            let role_lit = js_string_literal(role);
            let name_lit = name.as_deref().map(js_string_literal);
            let name_check = match name_lit {
                Some(nl) => format!(
                    "const n = {nl}; const lbl = (el.getAttribute('aria-label') || el.textContent || '').trim(); if (!lbl.includes(n)) return false;"
                ),
                None => String::new(),
            };
            format!(
                "(() => {{ const r = {role_lit}; const tagMap = {{ button: 'button', link: 'a[href]', textbox: 'input:not([type=checkbox]):not([type=radio]),textarea', checkbox: 'input[type=checkbox]', heading: 'h1,h2,h3,h4,h5,h6', navigation: 'nav', main: 'main', dialog: 'dialog' }}; const q = tagMap[r] ? `[role=\"${{r}}\"],${{tagMap[r]}}` : `[role=\"${{r}}\"]`; return Array.from(document.querySelectorAll(q)).find(el => {{ {name_check} return true; }}) || null; }})()"
            )
        }
        Selector::Label(text) => format!(
            "(() => {{ const t = {}; const lbl = Array.from(document.querySelectorAll('label')).find(l => (l.textContent || '').trim().includes(t)); if (lbl) {{ if (lbl.htmlFor) return document.getElementById(lbl.htmlFor); const nested = lbl.querySelector('input,textarea,select'); if (nested) return nested; }} return Array.from(document.querySelectorAll('input,textarea,select')).find(el => (el.getAttribute('aria-label') || '').includes(t)) || null; }})()",
            js_string_literal(text)
        ),
        Selector::Placeholder(text) => {
            let q = format!("[placeholder={}]", js_string_literal(text));
            format!("document.querySelector({})", js_string_literal(&q))
        }
        Selector::AltText(text) => {
            let q = format!("[alt={}]", js_string_literal(text));
            format!("document.querySelector({})", js_string_literal(&q))
        }
        Selector::Entity(name) => {
            let q = format!("[data-entity={}]", js_string_literal(name));
            format!("document.querySelector({})", js_string_literal(&q))
        }
        Selector::XPath(xpath) => format!(
            "document.evaluate({}, document, null, XPathResult.FIRST_ORDERED_NODE_TYPE, null).singleNodeValue",
            js_string_literal(xpath)
        ),
        Selector::CssWithText { css, text } => format!(
            "Array.from(document.querySelectorAll({})).find(el => (el.textContent || '').trim().includes({})) || null",
            js_string_literal(css),
            js_string_literal(text)
        ),
        Selector::CanvasEntity { entity } => format!(
            "document.querySelector({}) || document.querySelector('canvas')",
            js_string_literal(&format!("[data-entity={}]", js_string_literal(entity)))
        ),
    }
}

/// Build a JS expression returning the 5-point Playwright actionability verdict + center coords.
#[must_use]
pub fn js_actionability_probe(elem_expr: &str) -> String {
    format!(
        r#"(() => {{
  const el = {elem_expr};
  if (!el) return {{ ok: false, reason: 'not_found' }};
  const st = getComputedStyle(el);
  if (st.display === 'none' || st.visibility === 'hidden' || parseFloat(st.opacity) === 0)
    return {{ ok: false, reason: 'hidden' }};
  if (el.disabled || el.getAttribute('aria-disabled') === 'true')
    return {{ ok: false, reason: 'disabled' }};
  el.scrollIntoView({{ block: 'center', inline: 'center', behavior: 'instant' }});
  const r = el.getBoundingClientRect();
  if (r.width <= 0 || r.height <= 0) return {{ ok: false, reason: 'zero_box' }};
  const cx = r.left + r.width / 2;
  const cy = r.top + r.height / 2;
  const hit = document.elementFromPoint(cx, cy);
  if (!hit) return {{ ok: false, reason: 'outside_viewport' }};
  if (hit !== el && !el.contains(hit))
    return {{ ok: false, reason: 'occluded', blocker: hit.tagName + (hit.id ? '#' + hit.id : '') }};
  return {{ ok: true, cx, cy, x: r.left, y: r.top, w: r.width, h: r.height }};
}})()"#
    )
}

/// Build a JS expression that fills an input/textarea and fires native `input` + `change` events.
#[must_use]
pub fn js_fill_element(elem_expr: &str, value: &str) -> String {
    format!(
        r#"(() => {{
  const el = {elem_expr};
  if (!el) return false;
  el.focus();
  const val = {val_lit};
  const proto = el.tagName === 'TEXTAREA' ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
  const desc = Object.getOwnPropertyDescriptor(proto, 'value');
  if (desc && desc.set) desc.set.call(el, val); else el.value = val;
  el.dispatchEvent(new Event('input', {{ bubbles: true }}));
  el.dispatchEvent(new Event('change', {{ bubbles: true }}));
  return true;
}})()"#,
        val_lit = js_string_literal(value)
    )
}

/// Build a JS expression that selects an `<option>` by value or visible label.
#[must_use]
pub fn js_select_option(elem_expr: &str, value: &str) -> String {
    format!(
        r#"(() => {{
  const el = {elem_expr};
  if (!el || el.tagName !== 'SELECT') return false;
  const target = {val_lit};
  const opt = Array.from(el.options).find(o => o.value === target || o.text.trim() === target);
  if (!opt) return false;
  el.value = opt.value;
  el.dispatchEvent(new Event('input', {{ bubbles: true }}));
  el.dispatchEvent(new Event('change', {{ bubbles: true }}));
  return true;
}})()"#,
        val_lit = js_string_literal(value)
    )
}

#[cfg(feature = "browser")]
#[derive(Debug, Deserialize)]
struct OptStringBox {
    v: Option<String>,
}

#[cfg(feature = "browser")]
#[derive(Debug, Deserialize)]
struct ActionabilityProbe {
    ok: bool,
    reason: Option<String>,
    blocker: Option<String>,
    cx: Option<f64>,
    cy: Option<f64>,
}

#[cfg(feature = "browser")]
#[derive(Debug, Deserialize)]
struct RectProbe {
    x: f64,
    y: f64,
    w: f64,
    h: f64,
}

#[cfg(feature = "browser")]
mod cdp_impl {
    use super::*;
    use base64::Engine;
    use chromiumoxide::cdp::browser_protocol::emulation::{
        MediaFeature, SetDeviceMetricsOverrideParams, SetEmulatedMediaParams,
    };
    use chromiumoxide::cdp::browser_protocol::input::{
        DispatchKeyEventParams, DispatchKeyEventType, DispatchMouseEventParams,
        DispatchMouseEventType, MouseButton,
    };
    #[allow(deprecated)]
    use chromiumoxide::cdp::browser_protocol::network::{
        EmulateNetworkConditionsParams, Headers, SetExtraHttpHeadersParams,
    };
    use chromiumoxide::cdp::browser_protocol::page::{
        AddScriptToEvaluateOnNewDocumentParams, CaptureScreenshotFormat, CaptureScreenshotParams,
        Viewport as CdpViewport,
    };
    use std::time::Instant;

    impl Page {
        /// Resize the page viewport live via CDP `Emulation.setDeviceMetricsOverride`
        /// without launching a new Chrome instance (Playwright `page.setViewportSize` parity).
        ///
        /// # Errors
        /// Returns an error if the CDP command fails.
        pub async fn set_viewport_size(&mut self, width: u32, height: u32) -> ProbarResult<()> {
            // Playwright `page.setViewportSize` keeps `mobile: false` so pages without
            // a `<meta name="viewport">` tag do not fall back to Chrome's 980px mobile layout width.
            self.set_viewport_with_dpr(width, height, 1.0, false).await
        }

        /// Resize the page viewport with custom device scale factor and mobile flag.
        ///
        /// # Errors
        /// Returns an error if the CDP command fails.
        pub async fn set_viewport_with_dpr(
            &mut self,
            width: u32,
            height: u32,
            device_scale_factor: f64,
            mobile: bool,
        ) -> ProbarResult<()> {
            if let Some(cdp) = self.cdp_page().await {
                let params = SetDeviceMetricsOverrideParams::builder()
                    .width(i64::from(width))
                    .height(i64::from(height))
                    .device_scale_factor(device_scale_factor)
                    .mobile(mobile)
                    .build()
                    .map_err(|e| ProbarError::PageError {
                        message: format!("Invalid viewport params: {e}"),
                    })?;
                cdp.execute(params)
                    .await
                    .map_err(|e| ProbarError::PageError {
                        message: format!("set_viewport_size failed: {e}"),
                    })?;
            }
            self.width = width;
            self.height = height;
            Ok(())
        }

        /// Emulate CSS media type & features (`prefers-reduced-motion`, `prefers-color-scheme`,
        /// `print`/`screen`) via CDP `Emulation.setEmulatedMedia` (Playwright `page.emulateMedia`).
        ///
        /// # Errors
        /// Returns an error if the CDP command fails.
        pub async fn emulate_media(&self, emulation: MediaEmulation) -> ProbarResult<()> {
            if let Some(cdp) = self.cdp_page().await {
                let mut builder = SetEmulatedMediaParams::builder();
                if let Some(ref m) = emulation.media {
                    builder = builder.media(m.clone());
                }
                let features: Vec<MediaFeature> = emulation
                    .to_feature_pairs()
                    .into_iter()
                    .map(|(n, v)| MediaFeature::new(n.to_string(), v.to_string()))
                    .collect();
                if !features.is_empty() {
                    builder = builder.features(features);
                }
                cdp.execute(builder.build())
                    .await
                    .map_err(|e| ProbarError::PageError {
                        message: format!("emulate_media failed: {e}"),
                    })?;
            }
            Ok(())
        }

        /// Register a JavaScript snippet that runs on every new document BEFORE any page
        /// scripts execute (Playwright `page.addInitScript` parity).
        ///
        /// # Errors
        /// Returns an error if the CDP command fails.
        pub async fn add_init_script(&self, script: &str) -> ProbarResult<()> {
            if let Some(cdp) = self.cdp_page().await {
                let params = AddScriptToEvaluateOnNewDocumentParams::new(script.to_string());
                cdp.execute(params)
                    .await
                    .map_err(|e| ProbarError::PageError {
                        message: format!("add_init_script failed: {e}"),
                    })?;
            }
            Ok(())
        }

        /// Install boot-time `console.error`, `window.onerror`, and `unhandledrejection`
        /// capture before `goto()` so early startup errors are never missed.
        ///
        /// # Errors
        /// Returns an error if registering the init script fails.
        pub async fn enable_early_error_capture(&self) -> ProbarResult<()> {
            self.add_init_script(EARLY_ERROR_CAPTURE_SCRIPT).await
        }

        /// Return all boot-time and runtime page errors captured since `enable_early_error_capture`.
        ///
        /// # Errors
        /// Returns an error if `enable_early_error_capture` was never installed on this document
        /// (anti-vacuity: refuses silent empty pass) or if evaluation fails.
        pub async fn page_errors(&self) -> ProbarResult<Vec<PageErrorEntry>> {
            if self.cdp_page().await.is_none() {
                return Ok(Vec::new());
            }
            #[derive(Deserialize)]
            struct ErrBuf {
                installed: bool,
                errors: Vec<PageErrorEntry>,
            }
            let buf: ErrBuf = self
                .eval_wasm("({ installed: Boolean(window.__probarEarlyErrorsInstalled), errors: window.__probarPageErrors || [] })")
                .await?;
            if !buf.installed {
                return Err(ProbarError::AssertionFailed {
                    message: "enable_early_error_capture() was not installed before navigation; refusing vacuous 0-error result".to_string(),
                });
            }
            Ok(buf.errors)
        }

        /// Assert zero boot-time or runtime `console.error` / `pageerror` / `unhandledrejection`.
        ///
        /// # Errors
        /// Returns [`ProbarError::AssertionFailed`] listing all captured errors if non-empty.
        pub async fn assert_no_page_errors(&self) -> ProbarResult<()> {
            let errs = self.page_errors().await?;
            if errs.is_empty() {
                return Ok(());
            }
            let summary = errs
                .iter()
                .map(|e| format!("[{}] {}", e.kind, e.message))
                .collect::<Vec<_>>()
                .join("; ");
            Err(ProbarError::AssertionFailed {
                message: format!("Expected 0 page errors, found {}: {summary}", errs.len()),
            })
        }

        /// Set extra HTTP headers sent on every request from this page
        /// (Playwright `page.setExtraHTTPHeaders` parity).
        ///
        /// # Errors
        /// Returns an error if the CDP command fails.
        pub async fn set_extra_http_headers(
            &self,
            headers: HashMap<String, String>,
        ) -> ProbarResult<()> {
            if let Some(cdp) = self.cdp_page().await {
                let map = serde_json::Value::Object(
                    headers
                        .into_iter()
                        .map(|(k, v)| (k, serde_json::Value::String(v)))
                        .collect(),
                );
                let params = SetExtraHttpHeadersParams::new(Headers::new(map));
                cdp.execute(params)
                    .await
                    .map_err(|e| ProbarError::PageError {
                        message: format!("set_extra_http_headers failed: {e}"),
                    })?;
            }
            Ok(())
        }

        /// Toggle offline network emulation via CDP `Network.emulateNetworkConditions`
        /// (Playwright `context.setOffline` parity).
        ///
        /// # Errors
        /// Returns an error if the CDP command fails.
        #[allow(deprecated)]
        pub async fn set_offline(&self, offline: bool) -> ProbarResult<()> {
            if let Some(cdp) = self.cdp_page().await {
                let params = EmulateNetworkConditionsParams::builder()
                    .offline(offline)
                    .latency(0.0)
                    .download_throughput(-1.0)
                    .upload_throughput(-1.0)
                    .build()
                    .map_err(|e| ProbarError::PageError {
                        message: format!("Invalid network params: {e}"),
                    })?;
                cdp.execute(params)
                    .await
                    .map_err(|e| ProbarError::PageError {
                        message: format!("set_offline failed: {e}"),
                    })?;
            }
            Ok(())
        }

        // ====================================================================
        // Auto-Waiting Actionability & Interaction (Playwright Core)
        // ====================================================================

        async fn wait_actionable_expr(
            &self,
            label: &str,
            elem_expr: &str,
            timeout: Duration,
        ) -> ProbarResult<(f64, f64)> {
            if self.cdp_page().await.is_none() {
                return Ok((0.0, 0.0));
            }
            let probe_js = js_actionability_probe(elem_expr);
            let deadline = Instant::now() + timeout;
            let mut last_reason = String::from("timeout");
            loop {
                if let Ok(p) = self.eval_wasm::<ActionabilityProbe>(&probe_js).await {
                    if p.ok {
                        return Ok((p.cx.unwrap_or(0.0), p.cy.unwrap_or(0.0)));
                    }
                    last_reason = match (p.reason, p.blocker) {
                        (Some(r), Some(b)) => format!("{r} (blocked by {b})"),
                        (Some(r), None) => r,
                        _ => "not_actionable".to_string(),
                    };
                }
                if Instant::now() >= deadline {
                    return Err(ProbarError::ElementNotFound {
                        selector: label.to_string(),
                        message: format!(
                            "Element not actionable within {}ms: {last_reason}",
                            timeout.as_millis()
                        ),
                    });
                }
                tokio::time::sleep(DEFAULT_POLL_INTERVAL).await;
            }
        }

        async fn dispatch_mouse_click(&self, x: f64, y: f64) -> ProbarResult<()> {
            if let Some(cdp) = self.cdp_page().await {
                let mv = DispatchMouseEventParams::builder()
                    .r#type(DispatchMouseEventType::MouseMoved)
                    .x(x)
                    .y(y)
                    .build()
                    .map_err(|e| ProbarError::PageError { message: e })?;
                cdp.execute(mv).await.map_err(|e| ProbarError::PageError {
                    message: format!("mouse move failed: {e}"),
                })?;

                let down = DispatchMouseEventParams::builder()
                    .r#type(DispatchMouseEventType::MousePressed)
                    .x(x)
                    .y(y)
                    .button(MouseButton::Left)
                    .click_count(1)
                    .build()
                    .map_err(|e| ProbarError::PageError { message: e })?;
                cdp.execute(down)
                    .await
                    .map_err(|e| ProbarError::PageError {
                        message: format!("mouse down failed: {e}"),
                    })?;

                let up = DispatchMouseEventParams::builder()
                    .r#type(DispatchMouseEventType::MouseReleased)
                    .x(x)
                    .y(y)
                    .button(MouseButton::Left)
                    .click_count(1)
                    .build()
                    .map_err(|e| ProbarError::PageError { message: e })?;
                cdp.execute(up).await.map_err(|e| ProbarError::PageError {
                    message: format!("mouse up failed: {e}"),
                })?;
            }
            Ok(())
        }

        /// Auto-wait until `selector` is attached, visible, enabled, non-zero size, and
        /// unoccluded (`elementFromPoint`), then dispatch a real CDP left mouse click.
        ///
        /// # Errors
        /// Returns [`ProbarError::ElementNotFound`] if the element is not actionable before `timeout`.
        pub async fn click_actionable(
            &self,
            selector: &str,
            timeout: Duration,
        ) -> ProbarResult<()> {
            let expr = js_resolve_selector(&Selector::css(selector));
            let (cx, cy) = self.wait_actionable_expr(selector, &expr, timeout).await?;
            self.dispatch_mouse_click(cx, cy).await
        }

        /// Hover over `selector` after auto-waiting for actionability.
        ///
        /// # Errors
        /// Returns an error if the element is not actionable or CDP mouse move fails.
        pub async fn hover(&self, selector: &str) -> ProbarResult<()> {
            let expr = js_resolve_selector(&Selector::css(selector));
            let (cx, cy) = self
                .wait_actionable_expr(selector, &expr, DEFAULT_ACTION_TIMEOUT)
                .await?;
            if let Some(cdp) = self.cdp_page().await {
                let mv = DispatchMouseEventParams::builder()
                    .r#type(DispatchMouseEventType::MouseMoved)
                    .x(cx)
                    .y(cy)
                    .build()
                    .map_err(|e| ProbarError::PageError { message: e })?;
                cdp.execute(mv).await.map_err(|e| ProbarError::PageError {
                    message: format!("hover failed: {e}"),
                })?;
            }
            Ok(())
        }

        /// Auto-wait for `selector`, focus, set value, and fire `input` + `change` events
        /// (Playwright `page.fill` parity).
        ///
        /// # Errors
        /// Returns an error if the element is not actionable or fill fails.
        pub async fn fill(&self, selector: &str, value: &str) -> ProbarResult<()> {
            let expr = js_resolve_selector(&Selector::css(selector));
            self.wait_actionable_expr(selector, &expr, DEFAULT_ACTION_TIMEOUT)
                .await?;
            if self.cdp_page().await.is_none() {
                return Ok(());
            }
            let ok: bool = self.eval_wasm(&js_fill_element(&expr, value)).await?;
            if !ok {
                return Err(ProbarError::ElementNotFound {
                    selector: selector.to_string(),
                    message: "fill target disappeared".to_string(),
                });
            }
            Ok(())
        }

        /// Select an `<option>` by value or visible text on a `<select>` element.
        ///
        /// # Errors
        /// Returns an error if the select or option is not found.
        pub async fn select_option(&self, selector: &str, value: &str) -> ProbarResult<()> {
            let expr = js_resolve_selector(&Selector::css(selector));
            self.wait_actionable_expr(selector, &expr, DEFAULT_ACTION_TIMEOUT)
                .await?;
            if self.cdp_page().await.is_none() {
                return Ok(());
            }
            let ok: bool = self.eval_wasm(&js_select_option(&expr, value)).await?;
            if !ok {
                return Err(ProbarError::ElementNotFound {
                    selector: selector.to_string(),
                    message: format!("Option {value:?} not found"),
                });
            }
            Ok(())
        }

        /// Idempotently set a checkbox/radio to `checked` via real click (Playwright `setChecked`).
        ///
        /// # Errors
        /// Returns an error if the element is not actionable.
        pub async fn set_checked(&self, selector: &str, checked: bool) -> ProbarResult<()> {
            let expr = js_resolve_selector(&Selector::css(selector));
            let (cx, cy) = self
                .wait_actionable_expr(selector, &expr, DEFAULT_ACTION_TIMEOUT)
                .await?;
            if self.cdp_page().await.is_none() {
                return Ok(());
            }
            let current = self.is_checked(selector).await?;
            if current != checked {
                self.dispatch_mouse_click(cx, cy).await?;
            }
            Ok(())
        }

        /// Press a keyboard key via real CDP `Input.dispatchKeyEvent` (e.g. `"Enter"`, `"Escape"`, `"ArrowRight"`).
        ///
        /// # Errors
        /// Returns an error if CDP key dispatch fails.
        pub async fn press_key(&self, key: &str) -> ProbarResult<()> {
            if let Some(cdp) = self.cdp_page().await {
                let mut down_b = DispatchKeyEventParams::builder()
                    .r#type(DispatchKeyEventType::KeyDown)
                    .key(key.to_string());
                if key == "Enter" {
                    down_b = down_b
                        .text("\r".to_string())
                        .code("Enter".to_string())
                        .windows_virtual_key_code(13);
                } else if key == "Tab" {
                    down_b = down_b.code("Tab".to_string()).windows_virtual_key_code(9);
                } else if key == "Escape" {
                    down_b = down_b
                        .code("Escape".to_string())
                        .windows_virtual_key_code(27);
                } else if key == "Backspace" {
                    down_b = down_b
                        .code("Backspace".to_string())
                        .windows_virtual_key_code(8);
                } else if key.chars().count() == 1 {
                    down_b = down_b.text(key.to_string());
                }
                let down = down_b
                    .build()
                    .map_err(|e| ProbarError::PageError { message: e })?;
                cdp.execute(down)
                    .await
                    .map_err(|e| ProbarError::PageError {
                        message: format!("press_key down failed: {e}"),
                    })?;

                let up = DispatchKeyEventParams::builder()
                    .r#type(DispatchKeyEventType::KeyUp)
                    .key(key.to_string())
                    .build()
                    .map_err(|e| ProbarError::PageError { message: e })?;
                cdp.execute(up).await.map_err(|e| ProbarError::PageError {
                    message: format!("press_key up failed: {e}"),
                })?;
            }
            Ok(())
        }

        // ====================================================================
        // Semantic Locator Execution (Bridging locator::Selector to live Page)
        // ====================================================================

        /// Auto-wait and click any semantic [`Selector`] (`Role`, `Text`, `Label`, `TestId`, `Placeholder`, `Css`).
        ///
        /// # Errors
        /// Returns an error if the located element is not actionable within `timeout`.
        pub async fn locator_click(
            &self,
            selector: &Selector,
            timeout: Duration,
        ) -> ProbarResult<()> {
            let expr = js_resolve_selector(selector);
            let label = format!("{selector:?}");
            let (cx, cy) = self.wait_actionable_expr(&label, &expr, timeout).await?;
            self.dispatch_mouse_click(cx, cy).await
        }

        /// Auto-wait and fill any semantic [`Selector`].
        ///
        /// # Errors
        /// Returns an error if the located element is not actionable.
        pub async fn locator_fill(&self, selector: &Selector, value: &str) -> ProbarResult<()> {
            let expr = js_resolve_selector(selector);
            let label = format!("{selector:?}");
            self.wait_actionable_expr(&label, &expr, DEFAULT_ACTION_TIMEOUT)
                .await?;
            if self.cdp_page().await.is_none() {
                return Ok(());
            }
            let ok: bool = self.eval_wasm(&js_fill_element(&expr, value)).await?;
            if !ok {
                return Err(ProbarError::ElementNotFound {
                    selector: label,
                    message: "locator_fill failed".to_string(),
                });
            }
            Ok(())
        }

        /// Read `textContent` of a semantic [`Selector`].
        ///
        /// # Errors
        /// Returns an error if evaluation fails.
        pub async fn locator_text_content(
            &self,
            selector: &Selector,
        ) -> ProbarResult<Option<String>> {
            if self.cdp_page().await.is_none() {
                return Ok(None);
            }
            let expr = js_resolve_selector(selector);
            let boxed: OptStringBox = self
                .eval_wasm(&format!(
                    "(() => {{ const el = {expr}; return {{ v: el ? el.textContent : null }}; }})()"
                ))
                .await?;
            Ok(boxed.v)
        }

        /// Check whether a semantic [`Selector`] is currently visible.
        ///
        /// # Errors
        /// Returns an error if evaluation fails.
        pub async fn locator_is_visible(&self, selector: &Selector) -> ProbarResult<bool> {
            if self.cdp_page().await.is_none() {
                return Ok(false);
            }
            let expr = js_resolve_selector(selector);
            self.eval_wasm(&format!(
                "(() => {{ const el = {expr}; if (!el) return false; const st = getComputedStyle(el); const r = el.getBoundingClientRect(); return st.display !== 'none' && st.visibility !== 'hidden' && parseFloat(st.opacity) > 0 && r.width > 0 && r.height > 0; }})()"
            ))
            .await
        }

        // ====================================================================
        // DOM Queries & History Navigation
        // ====================================================================

        /// Read `textContent` of `selector`.
        ///
        /// # Errors
        /// Returns an error if evaluation fails.
        pub async fn text_content(&self, selector: &str) -> ProbarResult<Option<String>> {
            self.locator_text_content(&Selector::css(selector)).await
        }

        /// Read `innerText` of `selector` (returns empty string if not found).
        ///
        /// # Errors
        /// Returns an error if evaluation fails.
        pub async fn inner_text(&self, selector: &str) -> ProbarResult<String> {
            if self.cdp_page().await.is_none() {
                return Ok(String::new());
            }
            let expr = js_resolve_selector(&Selector::css(selector));
            self.eval_wasm(&format!(
                "(() => {{ const el = {expr}; return el ? (el.innerText || '') : ''; }})()"
            ))
            .await
        }

        /// Read an attribute of `selector`.
        ///
        /// # Errors
        /// Returns an error if evaluation fails.
        pub async fn get_attribute(
            &self,
            selector: &str,
            name: &str,
        ) -> ProbarResult<Option<String>> {
            if self.cdp_page().await.is_none() {
                return Ok(None);
            }
            let expr = js_resolve_selector(&Selector::css(selector));
            let attr = js_string_literal(name);
            let boxed: OptStringBox = self
                .eval_wasm(&format!(
                    "(() => {{ const el = {expr}; return {{ v: el ? el.getAttribute({attr}) : null }}; }})()"
                ))
                .await?;
            Ok(boxed.v)
        }

        /// Read `.value` of an input/textarea/select element.
        ///
        /// # Errors
        /// Returns an error if evaluation fails.
        pub async fn input_value(&self, selector: &str) -> ProbarResult<String> {
            if self.cdp_page().await.is_none() {
                return Ok(String::new());
            }
            let expr = js_resolve_selector(&Selector::css(selector));
            self.eval_wasm(&format!(
                "(() => {{ const el = {expr}; return el && el.value !== undefined ? String(el.value) : ''; }})()"
            ))
            .await
        }

        /// Return `true` if `selector` matches a visible element with non-zero bounding box.
        ///
        /// # Errors
        /// Returns an error if evaluation fails.
        pub async fn is_visible(&self, selector: &str) -> ProbarResult<bool> {
            self.locator_is_visible(&Selector::css(selector)).await
        }

        /// Return `true` if `selector` matches an enabled element.
        ///
        /// # Errors
        /// Returns an error if evaluation fails.
        pub async fn is_enabled(&self, selector: &str) -> ProbarResult<bool> {
            if self.cdp_page().await.is_none() {
                return Ok(false);
            }
            let expr = js_resolve_selector(&Selector::css(selector));
            self.eval_wasm(&format!(
                "(() => {{ const el = {expr}; return !!el && !el.disabled && el.getAttribute('aria-disabled') !== 'true'; }})()"
            ))
            .await
        }

        /// Return `true` if `selector` matches a checked checkbox/radio.
        ///
        /// # Errors
        /// Returns an error if evaluation fails.
        pub async fn is_checked(&self, selector: &str) -> ProbarResult<bool> {
            if self.cdp_page().await.is_none() {
                return Ok(false);
            }
            let expr = js_resolve_selector(&Selector::css(selector));
            self.eval_wasm(&format!(
                "(() => {{ const el = {expr}; return !!(el && el.checked); }})()"
            ))
            .await
        }

        /// Count elements matching CSS `selector`.
        ///
        /// # Errors
        /// Returns an error if evaluation fails.
        pub async fn locator_count(&self, selector: &str) -> ProbarResult<usize> {
            if self.cdp_page().await.is_none() {
                return Ok(0);
            }
            let lit = js_string_literal(selector);
            self.eval_wasm(&format!("document.querySelectorAll({lit}).length"))
                .await
        }

        /// Return `document.title`.
        ///
        /// # Errors
        /// Returns an error if evaluation fails.
        pub async fn title(&self) -> ProbarResult<String> {
            if self.cdp_page().await.is_none() {
                return Ok(String::new());
            }
            self.eval_wasm("document.title || ''").await
        }

        /// Return the full serialized HTML of the document (`document.documentElement.outerHTML`).
        ///
        /// # Errors
        /// Returns an error if evaluation fails.
        pub async fn content(&self) -> ProbarResult<String> {
            if self.cdp_page().await.is_none() {
                return Ok(String::new());
            }
            self.eval_wasm("document.documentElement ? document.documentElement.outerHTML : ''")
                .await
        }

        /// Reload the current page and wait for `document.readyState === 'complete'`.
        ///
        /// # Errors
        /// Returns an error if reload fails.
        pub async fn reload(&mut self) -> ProbarResult<()> {
            if let Some(cdp) = self.cdp_page().await {
                cdp.reload()
                    .await
                    .map_err(|e| ProbarError::NavigationError {
                        url: self.url.clone(),
                        message: format!("reload failed: {e}"),
                    })?;
            }
            self.wait_for_load_state(DEFAULT_ACTION_TIMEOUT).await
        }

        /// Navigate back in session history (`history.back()`) and refresh `self.url`.
        ///
        /// # Errors
        /// Returns an error if navigation fails.
        pub async fn go_back(&mut self) -> ProbarResult<()> {
            if self.cdp_page().await.is_some() {
                let _: serde_json::Value = self.eval_wasm("history.back(); true").await?;
                tokio::time::sleep(Duration::from_millis(80)).await;
                if let Ok(href) = self.eval_wasm::<String>("window.location.href").await {
                    self.url = href;
                }
            }
            Ok(())
        }

        /// Navigate forward in session history (`history.forward()`) and refresh `self.url`.
        ///
        /// # Errors
        /// Returns an error if navigation fails.
        pub async fn go_forward(&mut self) -> ProbarResult<()> {
            if self.cdp_page().await.is_some() {
                let _: serde_json::Value = self.eval_wasm("history.forward(); true").await?;
                tokio::time::sleep(Duration::from_millis(80)).await;
                if let Ok(href) = self.eval_wasm::<String>("window.location.href").await {
                    self.url = href;
                }
            }
            Ok(())
        }

        // ====================================================================
        // localStorage Helpers
        // ====================================================================

        /// Read a key from `window.localStorage`.
        ///
        /// # Errors
        /// Returns an error if evaluation fails.
        pub async fn get_local_storage(&self, key: &str) -> ProbarResult<Option<String>> {
            if self.cdp_page().await.is_none() {
                return Ok(None);
            }
            let boxed: OptStringBox = self
                .eval_wasm(&format!(
                    "({{ v: window.localStorage.getItem({}) }})",
                    js_string_literal(key)
                ))
                .await?;
            Ok(boxed.v)
        }

        /// Write a key/value pair into `window.localStorage`.
        ///
        /// # Errors
        /// Returns an error if evaluation fails.
        pub async fn set_local_storage(&self, key: &str, value: &str) -> ProbarResult<()> {
            if self.cdp_page().await.is_some() {
                let _: serde_json::Value = self
                    .eval_wasm(&format!(
                        "window.localStorage.setItem({}, {}); true",
                        js_string_literal(key),
                        js_string_literal(value)
                    ))
                    .await?;
            }
            Ok(())
        }

        /// Clear all entries in `window.localStorage`.
        ///
        /// # Errors
        /// Returns an error if evaluation fails.
        pub async fn clear_local_storage(&self) -> ProbarResult<()> {
            if self.cdp_page().await.is_some() {
                let _: serde_json::Value =
                    self.eval_wasm("window.localStorage.clear(); true").await?;
            }
            Ok(())
        }

        // ====================================================================
        // Auto-Waiting `wait_for_*` Family
        // ====================================================================

        /// Wait until `selector` is attached and visible (Playwright `page.waitForSelector`).
        ///
        /// # Errors
        /// Returns [`ProbarError::Timeout`] if not visible before `timeout`.
        pub async fn wait_for_selector(
            &self,
            selector: &str,
            timeout: Duration,
        ) -> ProbarResult<()> {
            let deadline = Instant::now() + timeout;
            loop {
                if self.is_visible(selector).await.unwrap_or(false) {
                    return Ok(());
                }
                if Instant::now() >= deadline {
                    return Err(ProbarError::Timeout {
                        ms: timeout.as_millis() as u64,
                    });
                }
                tokio::time::sleep(DEFAULT_POLL_INTERVAL).await;
            }
        }

        /// Wait until `selector` is hidden or detached from DOM.
        ///
        /// # Errors
        /// Returns [`ProbarError::Timeout`] if still visible at `timeout`.
        pub async fn wait_for_selector_hidden(
            &self,
            selector: &str,
            timeout: Duration,
        ) -> ProbarResult<()> {
            let deadline = Instant::now() + timeout;
            let mut last_err;
            loop {
                match self.is_visible(selector).await {
                    Ok(false) => return Ok(()),
                    Ok(true) => last_err = None,
                    Err(e) => last_err = Some(e),
                }
                if Instant::now() >= deadline {
                    return Err(last_err.unwrap_or(ProbarError::Timeout {
                        ms: timeout.as_millis() as u64,
                    }));
                }
                tokio::time::sleep(DEFAULT_POLL_INTERVAL).await;
            }
        }

        /// Poll a JS predicate expression or zero-arg function until it evaluates to `true`
        /// (Playwright `page.waitForFunction`).
        ///
        /// # Errors
        /// Returns [`ProbarError::Timeout`] if the predicate never becomes truthy.
        pub async fn wait_for_function(
            &self,
            js_predicate: &str,
            timeout: Duration,
        ) -> ProbarResult<()> {
            if self.cdp_page().await.is_none() {
                return Ok(());
            }
            let expr = format!(
                "(async () => {{ const p = ({js_predicate}); const v = typeof p === 'function' ? await p() : await p; return Boolean(v); }})()"
            );
            let deadline = Instant::now() + timeout;
            let mut last_err;
            loop {
                match self.eval_wasm::<bool>(&expr).await {
                    Ok(true) => return Ok(()),
                    Ok(false) => last_err = None,
                    Err(e) => last_err = Some(e),
                }
                if Instant::now() >= deadline {
                    return Err(last_err.unwrap_or(ProbarError::Timeout {
                        ms: timeout.as_millis() as u64,
                    }));
                }
                tokio::time::sleep(DEFAULT_POLL_INTERVAL).await;
            }
        }

        /// Wait until `window.location.href` contains `expected_substr` (Playwright `page.waitForURL`).
        ///
        /// # Errors
        /// Returns [`ProbarError::Timeout`] if the URL does not match before `timeout`.
        pub async fn wait_for_url(
            &mut self,
            expected_substr: &str,
            timeout: Duration,
        ) -> ProbarResult<()> {
            if self.cdp_page().await.is_none() {
                return Ok(());
            }
            let deadline = Instant::now() + timeout;
            loop {
                if let Ok(href) = self.eval_wasm::<String>("window.location.href").await {
                    if href.contains(expected_substr) {
                        self.url = href;
                        return Ok(());
                    }
                }
                if Instant::now() >= deadline {
                    return Err(ProbarError::Timeout {
                        ms: timeout.as_millis() as u64,
                    });
                }
                tokio::time::sleep(DEFAULT_POLL_INTERVAL).await;
            }
        }

        /// Wait until `document.readyState === 'complete'` (Playwright `page.waitForLoadState('load')`).
        ///
        /// # Errors
        /// Returns [`ProbarError::Timeout`] if the page does not finish loading.
        pub async fn wait_for_load_state(&self, timeout: Duration) -> ProbarResult<()> {
            self.wait_for_function("document.readyState === 'complete'", timeout)
                .await
        }

        // ====================================================================
        // Web-First Auto-Retrying Assertions (Playwright `expect(...)` Parity)
        // ====================================================================

        /// Web-first assertion: retry until `selector` is visible.
        ///
        /// # Errors
        /// Returns [`ProbarError::AssertionFailed`] if still not visible after `timeout`.
        pub async fn expect_visible(&self, selector: &str, timeout: Duration) -> ProbarResult<()> {
            self.wait_for_selector(selector, timeout)
                .await
                .map_err(|_| ProbarError::AssertionFailed {
                    message: format!("Expected selector `{selector}` to be visible"),
                })
        }

        /// Web-first assertion: retry until `selector` is hidden or detached.
        ///
        /// # Errors
        /// Returns [`ProbarError::AssertionFailed`] if still visible after `timeout`.
        pub async fn expect_hidden(&self, selector: &str, timeout: Duration) -> ProbarResult<()> {
            self.wait_for_selector_hidden(selector, timeout)
                .await
                .map_err(|_| ProbarError::AssertionFailed {
                    message: format!("Expected selector `{selector}` to be hidden"),
                })
        }

        /// Web-first assertion: retry until `selector` text contains `expected_substr`.
        ///
        /// # Errors
        /// Returns [`ProbarError::AssertionFailed`] with last observed text if timeout expires.
        pub async fn expect_text(
            &self,
            selector: &str,
            expected_substr: &str,
            timeout: Duration,
        ) -> ProbarResult<()> {
            let deadline = Instant::now() + timeout;
            let mut last = String::new();
            loop {
                if let Ok(Some(txt)) = self.text_content(selector).await {
                    if txt.contains(expected_substr) {
                        return Ok(());
                    }
                    last = txt;
                }
                if Instant::now() >= deadline {
                    return Err(ProbarError::AssertionFailed {
                        message: format!(
                            "Expected `{selector}` to contain {expected_substr:?}, got {last:?}"
                        ),
                    });
                }
                tokio::time::sleep(DEFAULT_POLL_INTERVAL).await;
            }
        }

        /// Web-first assertion: retry until input `selector` has `.value == expected`.
        ///
        /// # Errors
        /// Returns [`ProbarError::AssertionFailed`] if value never matches.
        pub async fn expect_value(
            &self,
            selector: &str,
            expected: &str,
            timeout: Duration,
        ) -> ProbarResult<()> {
            let deadline = Instant::now() + timeout;
            let mut last = String::new();
            loop {
                if let Ok(val) = self.input_value(selector).await {
                    if val == expected {
                        return Ok(());
                    }
                    last = val;
                }
                if Instant::now() >= deadline {
                    return Err(ProbarError::AssertionFailed {
                        message: format!("Expected `{selector}` value {expected:?}, got {last:?}"),
                    });
                }
                tokio::time::sleep(DEFAULT_POLL_INTERVAL).await;
            }
        }

        /// Web-first assertion: retry until `querySelectorAll(selector).length == expected`.
        ///
        /// # Errors
        /// Returns [`ProbarError::AssertionFailed`] if count never matches.
        pub async fn expect_count(
            &self,
            selector: &str,
            expected: usize,
            timeout: Duration,
        ) -> ProbarResult<()> {
            let deadline = Instant::now() + timeout;
            let mut last = 0usize;
            loop {
                if let Ok(n) = self.locator_count(selector).await {
                    if n == expected {
                        return Ok(());
                    }
                    last = n;
                }
                if Instant::now() >= deadline {
                    return Err(ProbarError::AssertionFailed {
                        message: format!("Expected `{selector}` count {expected}, got {last}"),
                    });
                }
                tokio::time::sleep(DEFAULT_POLL_INTERVAL).await;
            }
        }

        /// Web-first assertion: retry until `window.location.href` contains `expected_substr`.
        ///
        /// # Errors
        /// Returns [`ProbarError::AssertionFailed`] if URL never matches.
        pub async fn expect_url(
            &mut self,
            expected_substr: &str,
            timeout: Duration,
        ) -> ProbarResult<()> {
            self.wait_for_url(expected_substr, timeout)
                .await
                .map_err(|_| ProbarError::AssertionFailed {
                    message: format!("Expected URL to contain {expected_substr:?}"),
                })
        }

        /// Web-first assertion: retry until `document.title` contains `expected_substr`.
        ///
        /// # Errors
        /// Returns [`ProbarError::AssertionFailed`] if title never matches.
        pub async fn expect_title(
            &self,
            expected_substr: &str,
            timeout: Duration,
        ) -> ProbarResult<()> {
            let deadline = Instant::now() + timeout;
            let mut last = String::new();
            loop {
                if let Ok(t) = self.title().await {
                    if t.contains(expected_substr) {
                        return Ok(());
                    }
                    last = t;
                }
                if Instant::now() >= deadline {
                    return Err(ProbarError::AssertionFailed {
                        message: format!(
                            "Expected title to contain {expected_substr:?}, got {last:?}"
                        ),
                    });
                }
                tokio::time::sleep(DEFAULT_POLL_INTERVAL).await;
            }
        }

        // ====================================================================
        // Element-Cropped & Full-Page Screenshots (Playwright Parity)
        // ====================================================================

        /// Capture a PNG screenshot cropped tightly to `selector`'s bounding box
        /// via CDP `Page.captureScreenshot` clip (Playwright `locator.screenshot()`).
        ///
        /// # Errors
        /// Returns an error if the element is not visible or CDP screenshot fails.
        pub async fn screenshot_element(&self, selector: &str) -> ProbarResult<Vec<u8>> {
            if self.cdp_page().await.is_none() {
                return Ok(Vec::new());
            }
            #[derive(Deserialize)]
            struct OptRectBox {
                r: Option<RectProbe>,
            }
            let expr = js_resolve_selector(&Selector::css(selector));
            let rect_js = format!(
                r#"(() => {{
  const el = {expr};
  if (!el) return {{ r: null }};
  el.scrollIntoView({{ block: 'center', inline: 'center', behavior: 'instant' }});
  const r = el.getBoundingClientRect();
  if (r.width <= 0 || r.height <= 0) return {{ r: null }};
  return {{ r: {{ x: r.left + window.scrollX, y: r.top + window.scrollY, w: r.width, h: r.height }} }};
}})()"#
            );
            let rect: OptRectBox = self.eval_wasm(&rect_js).await?;
            let r = rect.r.ok_or_else(|| ProbarError::ElementNotFound {
                selector: selector.to_string(),
                message: "Cannot screenshot missing or zero-sized element".to_string(),
            })?;
            let clip = CdpViewport {
                x: r.x,
                y: r.y,
                width: r.w,
                height: r.h,
                scale: 1.0,
            };
            let params = CaptureScreenshotParams::builder()
                .format(CaptureScreenshotFormat::Png)
                .clip(clip)
                .capture_beyond_viewport(true)
                .build();
            let cdp = self
                .cdp_page()
                .await
                .ok_or_else(|| ProbarError::ScreenshotError {
                    message: "CDP page disconnected".to_string(),
                })?;
            let shot = cdp
                .execute(params)
                .await
                .map_err(|e| ProbarError::ScreenshotError {
                    message: format!("screenshot_element failed: {e}"),
                })?;
            base64::engine::general_purpose::STANDARD
                .decode(&shot.data)
                .map_err(|e| ProbarError::ScreenshotError {
                    message: e.to_string(),
                })
        }

        /// Capture a full-page PNG screenshot extending beyond the current viewport
        /// (Playwright `page.screenshot({ fullPage: true })`).
        ///
        /// # Errors
        /// Returns an error if the CDP screenshot fails.
        pub async fn screenshot_full_page(&self) -> ProbarResult<Vec<u8>> {
            if self.cdp_page().await.is_none() {
                return Ok(Vec::new());
            }
            #[derive(Deserialize)]
            struct DocSize {
                w: f64,
                h: f64,
            }
            let sz: DocSize = self
                .eval_wasm("({ w: Math.max(document.documentElement.scrollWidth, window.innerWidth), h: Math.max(document.documentElement.scrollHeight, window.innerHeight) })")
                .await?;
            let clip = CdpViewport {
                x: 0.0,
                y: 0.0,
                width: sz.w.max(1.0),
                height: sz.h.max(1.0),
                scale: 1.0,
            };
            let params = CaptureScreenshotParams::builder()
                .format(CaptureScreenshotFormat::Png)
                .clip(clip)
                .capture_beyond_viewport(true)
                .build();
            let cdp = self
                .cdp_page()
                .await
                .ok_or_else(|| ProbarError::ScreenshotError {
                    message: "CDP page disconnected".to_string(),
                })?;
            let shot = cdp
                .execute(params)
                .await
                .map_err(|e| ProbarError::ScreenshotError {
                    message: format!("screenshot_full_page failed: {e}"),
                })?;
            base64::engine::general_purpose::STANDARD
                .decode(&shot.data)
                .map_err(|e| ProbarError::ScreenshotError {
                    message: e.to_string(),
                })
        }
    }
}

#[cfg(not(feature = "browser"))]
mod mock_impl {
    use super::*;

    impl Page {
        /// Mock viewport resize (updates `width` and `height`).
        ///
        /// # Errors
        /// Never errors in mock mode.
        pub fn set_viewport_size(&mut self, width: u32, height: u32) -> ProbarResult<()> {
            self.width = width;
            self.height = height;
            Ok(())
        }

        /// Mock media emulation (no-op).
        ///
        /// # Errors
        /// Never errors in mock mode.
        pub fn emulate_media(&self, _emulation: MediaEmulation) -> ProbarResult<()> {
            Ok(())
        }

        /// Mock init script registration (no-op).
        ///
        /// # Errors
        /// Never errors in mock mode.
        pub fn add_init_script(&self, _script: &str) -> ProbarResult<()> {
            Ok(())
        }

        /// Mock early error capture (no-op).
        ///
        /// # Errors
        /// Never errors in mock mode.
        pub fn enable_early_error_capture(&self) -> ProbarResult<()> {
            Ok(())
        }

        /// Mock page errors (empty).
        ///
        /// # Errors
        /// Never errors in mock mode.
        pub fn page_errors(&self) -> ProbarResult<Vec<PageErrorEntry>> {
            Ok(Vec::new())
        }

        /// Mock assert zero page errors.
        ///
        /// # Errors
        /// Never errors in mock mode.
        pub fn assert_no_page_errors(&self) -> ProbarResult<()> {
            Ok(())
        }

        /// Mock extra HTTP headers (no-op).
        ///
        /// # Errors
        /// Never errors in mock mode.
        pub fn set_extra_http_headers(
            &self,
            _headers: HashMap<String, String>,
        ) -> ProbarResult<()> {
            Ok(())
        }

        /// Mock offline toggle (no-op).
        ///
        /// # Errors
        /// Never errors in mock mode.
        pub fn set_offline(&self, _offline: bool) -> ProbarResult<()> {
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn media_emulation_builders_produce_exact_css_feature_pairs() {
        let em = MediaEmulation::new()
            .with_media("print")
            .with_color_scheme(ColorScheme::Dark)
            .with_reduced_motion(ReducedMotion::Reduce);
        assert_eq!(em.media.as_deref(), Some("print"));
        assert_eq!(
            em.to_feature_pairs(),
            vec![
                ("prefers-color-scheme", "dark"),
                ("prefers-reduced-motion", "reduce"),
            ]
        );
        assert_eq!(ColorScheme::Light.as_css_value(), "light");
        assert_eq!(ColorScheme::NoPreference.as_css_value(), "no-preference");
        assert_eq!(ReducedMotion::NoPreference.as_css_value(), "no-preference");
    }

    #[test]
    fn js_string_literal_safely_escapes_quotes_and_injection_payloads() {
        let escaped = js_string_literal("a\"b'c\\d\n</script>");
        assert!(escaped.starts_with('"') && escaped.ends_with('"'));
        assert!(escaped.contains("\\\""));
        assert!(escaped.contains("\\\\"));
        assert!(escaped.contains("\\n"));
    }

    #[test]
    fn js_resolve_selector_supports_all_semantic_locator_variants() {
        let css = js_resolve_selector(&Selector::css("#btn-flip"));
        assert!(css.contains("document.querySelector(\"#btn-flip\")"));

        let tid = js_resolve_selector(&Selector::test_id("submit-btn"));
        assert!(tid.contains("data-testid"));
        assert!(tid.contains("submit-btn"));

        let role = js_resolve_selector(&Selector::role_with_name("button", "Flip Card"));
        assert!(role.contains("Flip Card"));
        assert!(role.contains("aria-label"));

        let lbl = js_resolve_selector(&Selector::label("Email"));
        assert!(lbl.contains("htmlFor"));
        assert!(lbl.contains("Email"));

        let txt = js_resolve_selector(&Selector::text("Save"));
        assert!(txt.contains("textContent"));

        let ph = js_resolve_selector(&Selector::placeholder("Search..."));
        assert!(ph.contains("placeholder"));

        let alt = js_resolve_selector(&Selector::alt_text("Logo"));
        assert!(alt.contains("alt"));

        let ent = js_resolve_selector(&Selector::entity("player"));
        assert!(ent.contains("data-entity"));
    }

    #[test]
    fn actionability_fill_and_select_builders_include_required_checks() {
        let probe = js_actionability_probe("document.querySelector('#ok')");
        assert!(probe.contains("getComputedStyle"));
        assert!(probe.contains("elementFromPoint"));
        assert!(probe.contains("scrollIntoView"));
        assert!(probe.contains("aria-disabled"));

        let fill = js_fill_element("document.querySelector('#name')", "Ada \"Lovelace\"");
        assert!(fill.contains("HTMLInputElement.prototype"));
        assert!(fill.contains("new Event('input'"));
        assert!(fill.contains("new Event('change'"));
        assert!(fill.contains("\\\"Lovelace\\\""));

        let sel = js_select_option("document.querySelector('#mode')", "fast");
        assert!(sel.contains("el.options"));
        assert!(sel.contains("new Event('change'"));
    }

    #[test]
    fn early_error_capture_script_hooks_all_three_error_channels() {
        assert!(EARLY_ERROR_CAPTURE_SCRIPT.contains("console.error"));
        assert!(EARLY_ERROR_CAPTURE_SCRIPT.contains("addEventListener('error'"));
        assert!(EARLY_ERROR_CAPTURE_SCRIPT.contains("unhandledrejection"));
        assert!(EARLY_ERROR_CAPTURE_SCRIPT.contains("__probarPageErrors"));
    }

    #[cfg(not(feature = "browser"))]
    #[test]
    fn mock_page_supports_playwright_parity_methods() {
        let mut page = Page::new(1280, 720);
        page.set_viewport_size(390, 844).unwrap();
        assert_eq!((page.width, page.height), (390, 844));
        page.emulate_media(MediaEmulation::new().with_reduced_motion(ReducedMotion::Reduce))
            .unwrap();
        page.enable_early_error_capture().unwrap();
        page.assert_no_page_errors().unwrap();
        page.set_extra_http_headers(HashMap::new()).unwrap();
        page.set_offline(true).unwrap();
    }
}
