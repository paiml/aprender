//! Cycle 3 Playwright / Puppeteer / Cypress / Lighthouse / axe-core / WASM parity APIs
//! for [`crate::browser::Page`]:
//! - Recursive open Shadow DOM piercing with trusted CDP clicks (`pierce_count`, `pierce_text_content`, `pierce_click`)
//! - Pre-load deterministic Fake Clock (`install_fake_clock`, `tick_clock_ms`) overriding `Date`, `performance.now`, `setTimeout`, `setInterval`, `requestAnimationFrame`
//! - Live Core Web Vitals & WASM resource/isolation inspection (`web_vitals`, `wasm_resource_inventory`, `check_cross_origin_isolated`, `cdp_metrics`)
//! - Live 5-rule DOM Accessibility Audit (`a11y_audit_live`)
//! - Live CDP PDF Export (`pdf`), Geolocation Emulation (`set_geolocation`), and HTTP 4xx/5xx `failed_resources`.

use crate::browser_playwright::js_string_literal;
use serde::{Deserialize, Serialize};

#[cfg(feature = "browser")]
use std::collections::HashMap;

#[cfg(feature = "browser")]
use crate::browser::Page;
#[cfg(feature = "browser")]
use crate::result::{ProbarError, ProbarResult};

/// Live Core Web Vitals & timing snapshot collected from Chrome `Performance` APIs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WebVitalsSnapshot {
    /// First Contentful Paint in ms (if observed).
    pub fcp_ms: Option<f64>,
    /// Largest Contentful Paint in ms (if observed).
    pub lcp_ms: Option<f64>,
    /// Cumulative Layout Shift score.
    pub cls: f64,
    /// `DOMContentLoaded` duration in ms.
    pub dom_content_loaded_ms: f64,
    /// Full `loadEventEnd` duration in ms.
    pub load_event_ms: f64,
}

/// Cross-origin isolation & multi-threaded WASM capability status.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CrossOriginIsolationStatus {
    /// `window.crossOriginIsolated` (requires `COOP: same-origin` + `COEP: require-corp`).
    pub cross_origin_isolated: bool,
    /// `typeof SharedArrayBuffer !== 'undefined'`.
    pub shared_array_buffer: bool,
    /// `typeof Atomics !== 'undefined'`.
    pub atomics: bool,
}

/// Loaded `.wasm` resource timing entry from `performance.getEntriesByType('resource')`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WasmResourceEntry {
    /// Resource URL.
    pub name: String,
    /// Compressed wire transfer size in bytes.
    pub transfer_size: u64,
    /// Decoded body size in bytes.
    pub decoded_body_size: u64,
    /// Fetch + decode duration in milliseconds.
    pub duration_ms: f64,
}

/// Structured live DOM accessibility violation (5 core WCAG rules).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LiveA11yViolation {
    /// Rule ID (`missing-landmark`, `missing-h1`, `img-alt`, `button-name`, `duplicate-id`, `input-label`).
    pub rule_id: String,
    /// Brief element descriptor (tag + id/class).
    pub element: String,
    /// Human-readable remediation hint.
    pub message: String,
}

/// Failed HTTP resource entry (`status >= 400`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FailedResourceEntry {
    /// Resource URL.
    pub url: String,
    /// HTTP response status code (`404`, `500`, etc.).
    pub status: u16,
    /// Initiator type (`img`, `script`, `fetch`, `xmlhttprequest`, etc.).
    pub initiator: String,
}

/// Build JS for recursive open Shadow DOM query (note: closed shadow roots are inaccessible to JS DOM).
#[must_use]
pub fn js_pierce_query_all(selector: &str) -> String {
    let sel_lit = js_string_literal(selector);
    format!(
        r#"(() => {{
  const sel = {sel_lit};
  const found = [];
  const walk = (root) => {{
    if (!root || !root.querySelectorAll) return;
    for (const el of root.querySelectorAll(sel)) found.push(el);
    for (const el of root.querySelectorAll('*')) {{
      if (el.shadowRoot) walk(el.shadowRoot);
    }}
  }};
  walk(document);
  return found;
}})()"#
    )
}

/// Build pre-load init script for deterministic Fake Clock (overrides `Date`, `performance.now`,
/// `setTimeout`, `clearTimeout`, `setInterval`, `clearInterval`, `requestAnimationFrame`).
#[must_use]
pub fn js_fake_clock_init_script(initial_epoch_ms: u64) -> String {
    format!(
        r#"(() => {{
  if (window.__probarClockInstalled) return;
  window.__probarClockInstalled = true;
  const OrigDate = window.Date;
  let nowMs = {initial_epoch_ms};
  let perfMs = 0;
  let nextId = 1;
  const timers = new Map();
  class FakeDate extends OrigDate {{
    constructor(...args) {{
      if (args.length === 0) super(nowMs);
      else super(...args);
    }}
    static now() {{ return nowMs; }}
  }}
  window.Date = FakeDate;
  const origPerfNow = performance.now.bind(performance);
  performance.now = () => perfMs;
  window.setTimeout = (fn, delay = 0, ...args) => {{
    const id = nextId++;
    const due = nowMs + Math.max(0, Number(delay) || 0);
    timers.set(id, {{ id, fn, args, due, interval: null }});
    return id;
  }};
  window.clearTimeout = (id) => {{ timers.delete(id); }};
  window.setInterval = (fn, delay = 0, ...args) => {{
    const id = nextId++;
    const iv = Math.max(1, Number(delay) || 1);
    timers.set(id, {{ id, fn, args, due: nowMs + iv, interval: iv }});
    return id;
  }};
  window.clearInterval = (id) => {{ timers.delete(id); }};
  window.requestAnimationFrame = (cb) => window.setTimeout(() => cb(perfMs), 16);
  window.cancelAnimationFrame = (id) => window.clearTimeout(id);
  window.__probarTickClock = (deltaMs) => {{
    const target = nowMs + Math.max(0, Number(deltaMs) || 0);
    let fired = 0;
    while (true) {{
      let soonest = null;
      for (const t of timers.values()) {{
        if (t.due <= target && (!soonest || t.due < soonest.due || (t.due === soonest.due && t.id < soonest.id))) {{
          soonest = t;
        }}
      }}
      if (!soonest) break;
      const step = soonest.due - nowMs;
      nowMs = soonest.due;
      perfMs += step;
      if (soonest.interval !== null) {{
        soonest.due = nowMs + soonest.interval;
      }} else {{
        timers.delete(soonest.id);
      }}
      if (typeof soonest.fn === 'function') soonest.fn(...soonest.args);
      fired++;
    }}
    const rem = target - nowMs;
    nowMs = target;
    perfMs += rem;
    return {{ nowMs, perfMs, fired, realNow: origPerfNow() }};
  }};
}})();"#
    )
}

/// Build JS for the live 5-rule DOM Accessibility Audit (skips hidden elements, honors
/// `aria-label`, `aria-labelledby`, wrapping `<label>`, `for`, and `title`).
#[must_use]
pub fn js_live_a11y_audit() -> &'static str {
    r#"(() => {
  const violations = [];
  const isVisible = (el) => {
    const st = getComputedStyle(el);
    return st.display !== 'none' && st.visibility !== 'hidden' && el.getAttribute('aria-hidden') !== 'true';
  };
  const desc = (el) => el.tagName.toLowerCase() + (el.id ? '#' + el.id : '');
  const hasAriaName = (el) => {
    if ((el.getAttribute('aria-label') || '').trim()) return true;
    const lb = (el.getAttribute('aria-labelledby') || '').trim();
    if (lb && lb.split(/\s+/).some(id => { const r = document.getElementById(id); return r && (r.textContent || '').trim(); })) return true;
    if ((el.getAttribute('title') || '').trim()) return true;
    return false;
  };
  if (!document.querySelector('main,[role="main"]')) {
    violations.push({ rule_id: 'missing-landmark', element: 'document', message: 'Page lacks a <main> or role="main" landmark' });
  }
  if (!document.querySelector('h1,[role="heading"][aria-level="1"]')) {
    violations.push({ rule_id: 'missing-h1', element: 'document', message: 'Page lacks a level-1 heading (<h1>)' });
  }
  for (const img of document.querySelectorAll('img')) {
    if (!isVisible(img)) continue;
    if (!img.hasAttribute('alt')) {
      violations.push({ rule_id: 'img-alt', element: desc(img), message: 'Visible <img> missing alt attribute' });
    }
  }
  for (const btn of document.querySelectorAll('button')) {
    if (!isVisible(btn)) continue;
    const txt = (btn.textContent || '').trim();
    if (!txt && !hasAriaName(btn)) {
      violations.push({ rule_id: 'button-name', element: desc(btn), message: 'Visible <button> has no accessible name' });
    }
  }
  const seenIds = new Map();
  for (const el of document.querySelectorAll('[id]')) {
    const id = el.id;
    if (!id) continue;
    seenIds.set(id, (seenIds.get(id) || 0) + 1);
  }
  for (const [id, count] of seenIds.entries()) {
    if (count > 1) {
      violations.push({ rule_id: 'duplicate-id', element: '#' + id, message: 'Duplicate id appears ' + count + ' times' });
    }
  }
  for (const inp of document.querySelectorAll('input:not([type="hidden"]):not([type="submit"]):not([type="button"]),textarea,select')) {
    if (!isVisible(inp)) continue;
    const hasFor = inp.id && !!document.querySelector('label[for="' + CSS.escape(inp.id) + '"]');
    const wrapped = !!inp.closest('label');
    if (!hasFor && !wrapped && !hasAriaName(inp)) {
      violations.push({ rule_id: 'input-label', element: desc(inp), message: 'Form control lacks an associated <label> or ARIA name' });
    }
  }
  return violations;
})()"#
}

/// Init script installed before navigation to buffer LCP & CLS PerformanceObserver entries.
pub const WEB_VITALS_OBSERVER_SCRIPT: &str = r#"(() => {
  if (window.__probarVitalsInstalled) return;
  window.__probarVitalsInstalled = true;
  window.__probarLcp = null;
  window.__probarCls = 0;
  try {
    new PerformanceObserver((list) => {
      for (const e of list.getEntries()) window.__probarLcp = e.startTime;
    }).observe({ type: 'largest-contentful-paint', buffered: true });
  } catch {}
  try {
    new PerformanceObserver((list) => {
      for (const e of list.getEntries()) {
        if (!e.hadRecentInput) window.__probarCls += e.value;
      }
    }).observe({ type: 'layout-shift', buffered: true });
  } catch {}
})();"#;

#[cfg(feature = "browser")]
mod cdp_wasm_impl {
    use super::*;
    use base64::Engine;
    use chromiumoxide::cdp::browser_protocol::browser::{GrantPermissionsParams, PermissionType};
    use chromiumoxide::cdp::browser_protocol::emulation::SetGeolocationOverrideParams;
    use chromiumoxide::cdp::browser_protocol::input::{
        DispatchMouseEventParams, DispatchMouseEventType, MouseButton,
    };
    use chromiumoxide::cdp::browser_protocol::page::PrintToPdfParams;
    use chromiumoxide::cdp::browser_protocol::performance::{
        EnableParams as PerfEnableParams, GetMetricsParams,
    };

    impl Page {
        // ====================================================================
        // Recursive Open Shadow DOM Piercing (Trusted CDP Clicks)
        // ====================================================================

        /// Count elements matching `selector` across light DOM and all nested open shadow roots.
        ///
        /// # Errors
        /// Returns an error if evaluation fails.
        pub async fn pierce_count(&self, selector: &str) -> ProbarResult<usize> {
            if self.cdp_page().await.is_none() {
                return Ok(0);
            }
            self.eval_wasm(&format!("({}).length", js_pierce_query_all(selector)))
                .await
        }

        /// Read `textContent` of the first element matching `selector` across open shadow roots.
        ///
        /// # Errors
        /// Returns an error if evaluation fails.
        pub async fn pierce_text_content(&self, selector: &str) -> ProbarResult<Option<String>> {
            if self.cdp_page().await.is_none() {
                return Ok(None);
            }
            #[derive(Deserialize)]
            struct OptBox {
                v: Option<String>,
            }
            let all = js_pierce_query_all(selector);
            let boxed: OptBox = self
                .eval_wasm(&format!(
                    "(() => {{ const a = {all}; return {{ v: a.length ? a[0].textContent : null }}; }})()"
                ))
                .await?;
            Ok(boxed.v)
        }

        /// Click the first element matching `selector` across open shadow roots via a
        /// **trusted** CDP `Input.dispatchMouseEvent` at its bounding-box center (`isTrusted === true`).
        ///
        /// # Errors
        /// Returns [`ProbarError::ElementNotFound`] if not found or zero-sized.
        pub async fn pierce_click(&self, selector: &str) -> ProbarResult<()> {
            if self.cdp_page().await.is_none() {
                return Ok(());
            }
            #[derive(Deserialize)]
            struct Pt {
                ok: bool,
                cx: Option<f64>,
                cy: Option<f64>,
            }
            let all = js_pierce_query_all(selector);
            let pt: Pt = self
                .eval_wasm(&format!(
                    r#"(() => {{
  const a = {all};
  if (!a.length) return {{ ok: false }};
  const el = a[0];
  el.scrollIntoView({{ block: 'center', inline: 'center', behavior: 'instant' }});
  const r = el.getBoundingClientRect();
  if (r.width <= 0 || r.height <= 0) return {{ ok: false }};
  return {{ ok: true, cx: r.left + r.width / 2, cy: r.top + r.height / 2 }};
}})()"#
                ))
                .await?;
            if !pt.ok {
                return Err(ProbarError::ElementNotFound {
                    selector: selector.to_string(),
                    message: "Shadow DOM element not found or zero-sized".to_string(),
                });
            }
            let (cx, cy) = (pt.cx.unwrap_or(0.0), pt.cy.unwrap_or(0.0));
            if let Some(cdp) = self.cdp_page().await {
                let down = DispatchMouseEventParams::builder()
                    .r#type(DispatchMouseEventType::MousePressed)
                    .x(cx)
                    .y(cy)
                    .button(MouseButton::Left)
                    .click_count(1)
                    .build()
                    .map_err(|e| ProbarError::PageError { message: e })?;
                cdp.execute(down)
                    .await
                    .map_err(|e| ProbarError::PageError {
                        message: e.to_string(),
                    })?;
                let up = DispatchMouseEventParams::builder()
                    .r#type(DispatchMouseEventType::MouseReleased)
                    .x(cx)
                    .y(cy)
                    .button(MouseButton::Left)
                    .click_count(1)
                    .build()
                    .map_err(|e| ProbarError::PageError { message: e })?;
                cdp.execute(up).await.map_err(|e| ProbarError::PageError {
                    message: e.to_string(),
                })?;
            }
            Ok(())
        }

        // ====================================================================
        // Deterministic Pre-Load Fake Clock (Playwright `clock` / Cypress `cy.clock`)
        // ====================================================================

        /// Install a deterministic fake clock via `Page.addScriptToEvaluateOnNewDocument`
        /// BEFORE navigation so WASM and page scripts see frozen `Date.now() == initial_epoch_ms`.
        ///
        /// # Errors
        /// Returns an error if installing the init script fails.
        pub async fn install_fake_clock(&self, initial_epoch_ms: u64) -> ProbarResult<()> {
            self.add_init_script(&js_fake_clock_init_script(initial_epoch_ms))
                .await
        }

        /// Advance the fake clock by `delta_ms`, firing all due timers in exact chronological order.
        /// Returns the number of timer callbacks fired.
        ///
        /// # Errors
        /// Returns an error if `install_fake_clock` was not installed before navigation.
        pub async fn tick_clock_ms(&self, delta_ms: u64) -> ProbarResult<usize> {
            if self.cdp_page().await.is_none() {
                return Ok(0);
            }
            #[derive(Deserialize)]
            struct TickOut {
                fired: usize,
            }
            let out: TickOut = self
                .eval_wasm(&format!(
                    "(() => {{ if (!window.__probarTickClock) throw new Error('fake clock not installed'); return window.__probarTickClock({delta_ms}); }})()"
                ))
                .await?;
            Ok(out.fired)
        }

        // ====================================================================
        // Lighthouse Core Web Vitals, WASM Isolation, CDP Metrics & PDF
        // ====================================================================

        /// Install pre-load `PerformanceObserver` for LCP & CLS before `goto()`.
        ///
        /// # Errors
        /// Returns an error if registering the init script fails.
        pub async fn enable_web_vitals_observer(&self) -> ProbarResult<()> {
            self.add_init_script(WEB_VITALS_OBSERVER_SCRIPT).await
        }

        /// Capture live Core Web Vitals (`FCP`, `LCP`, `CLS`, `DOMContentLoaded`, `loadEventEnd`).
        ///
        /// # Errors
        /// Returns an error if evaluation fails.
        pub async fn web_vitals(&self) -> ProbarResult<WebVitalsSnapshot> {
            if self.cdp_page().await.is_none() {
                return Ok(WebVitalsSnapshot {
                    fcp_ms: None,
                    lcp_ms: None,
                    cls: 0.0,
                    dom_content_loaded_ms: 0.0,
                    load_event_ms: 0.0,
                });
            }
            self.eval_wasm(
                r#"(() => {
  const fcpEntry = performance.getEntriesByName('first-contentful-paint')[0];
  const nav = performance.getEntriesByType('navigation')[0];
  return {
    fcp_ms: fcpEntry ? fcpEntry.startTime : null,
    lcp_ms: typeof window.__probarLcp === 'number' ? window.__probarLcp : null,
    cls: typeof window.__probarCls === 'number' ? window.__probarCls : 0,
    dom_content_loaded_ms: nav ? nav.domContentLoadedEventEnd : 0,
    load_event_ms: nav ? nav.loadEventEnd : 0
  };
})()"#,
            )
            .await
        }

        /// Inspect `window.crossOriginIsolated`, `SharedArrayBuffer`, and `Atomics` for WASM threads.
        ///
        /// # Errors
        /// Returns an error if evaluation fails.
        pub async fn check_cross_origin_isolated(
            &self,
        ) -> ProbarResult<CrossOriginIsolationStatus> {
            if self.cdp_page().await.is_none() {
                return Ok(CrossOriginIsolationStatus {
                    cross_origin_isolated: false,
                    shared_array_buffer: false,
                    atomics: false,
                });
            }
            self.eval_wasm(
                "({ cross_origin_isolated: Boolean(window.crossOriginIsolated), shared_array_buffer: typeof SharedArrayBuffer !== 'undefined', atomics: typeof Atomics !== 'undefined' })",
            )
            .await
        }

        /// List all loaded `.wasm` resources from `PerformanceResourceTiming` for bundle budget checks.
        ///
        /// # Errors
        /// Returns an error if evaluation fails.
        pub async fn wasm_resource_inventory(&self) -> ProbarResult<Vec<WasmResourceEntry>> {
            if self.cdp_page().await.is_none() {
                return Ok(Vec::new());
            }
            self.eval_wasm(
                r#"performance.getEntriesByType('resource')
  .filter(e => (e.name || '').toLowerCase().includes('.wasm'))
  .map(e => ({ name: e.name, transfer_size: Math.round(e.transferSize || 0), decoded_body_size: Math.round(e.decodedBodySize || 0), duration_ms: e.duration || 0 }))"#,
            )
            .await
        }

        /// Query live Chrome CDP `Performance.getMetrics` (`Nodes`, `JSHeapUsedSize`, `LayoutCount`, etc.).
        ///
        /// # Errors
        /// Returns an error if CDP fails.
        pub async fn cdp_metrics(&self) -> ProbarResult<HashMap<String, f64>> {
            if let Some(cdp) = self.cdp_page().await {
                let _ = cdp.execute(PerfEnableParams::default()).await;
                let res = cdp
                    .execute(GetMetricsParams::default())
                    .await
                    .map_err(|e| ProbarError::PageError {
                        message: format!("Performance.getMetrics failed: {e}"),
                    })?;
                Ok(res
                    .result
                    .metrics
                    .into_iter()
                    .map(|m| (m.name, m.value))
                    .collect())
            } else {
                Ok(HashMap::new())
            }
        }

        /// Export the current page to PDF bytes via CDP `Page.printToPDF` (Puppeteer/Playwright `page.pdf()`).
        ///
        /// # Errors
        /// Returns an error if CDP fails.
        pub async fn pdf(&self) -> ProbarResult<Vec<u8>> {
            if let Some(cdp) = self.cdp_page().await {
                let params = PrintToPdfParams::builder().print_background(true).build();
                let res = cdp
                    .execute(params)
                    .await
                    .map_err(|e| ProbarError::PageError {
                        message: format!("Page.printToPDF failed: {e}"),
                    })?;
                base64::engine::general_purpose::STANDARD
                    .decode(&res.result.data)
                    .map_err(|e| ProbarError::PageError {
                        message: format!("PDF base64 decode failed: {e}"),
                    })
            } else {
                Ok(Vec::new())
            }
        }

        /// Run the live 5-rule DOM Accessibility Audit (`missing-landmark`, `missing-h1`,
        /// `img-alt`, `button-name`, `duplicate-id`, `input-label`).
        ///
        /// # Errors
        /// Returns an error if evaluation fails.
        pub async fn a11y_audit_live(&self) -> ProbarResult<Vec<LiveA11yViolation>> {
            if self.cdp_page().await.is_none() {
                return Ok(Vec::new());
            }
            self.eval_wasm(js_live_a11y_audit()).await
        }

        /// Grant geolocation permission for `origin` and override coordinates via CDP
        /// `Emulation.setGeolocationOverride` (Playwright `setGeolocation` + `grantPermissions`).
        ///
        /// # Errors
        /// Returns an error if CDP fails.
        pub async fn set_geolocation(
            &self,
            origin: &str,
            latitude: f64,
            longitude: f64,
            accuracy: f64,
        ) -> ProbarResult<()> {
            if let Some(cdp) = self.cdp_page().await {
                let grant = GrantPermissionsParams::builder()
                    .permissions(vec![PermissionType::Geolocation])
                    .origin(origin.to_string())
                    .build()
                    .map_err(|e| ProbarError::PageError { message: e })?;
                let _ = cdp.execute(grant).await;

                let geo = SetGeolocationOverrideParams::builder()
                    .latitude(latitude)
                    .longitude(longitude)
                    .accuracy(accuracy)
                    .build();
                cdp.execute(geo).await.map_err(|e| ProbarError::PageError {
                    message: format!("set_geolocation failed: {e}"),
                })?;
            }
            Ok(())
        }

        /// Return all HTTP resources with `responseStatus >= 400` from `PerformanceResourceTiming`.
        ///
        /// # Errors
        /// Returns an error if evaluation fails.
        pub async fn failed_resources(&self) -> ProbarResult<Vec<FailedResourceEntry>> {
            if self.cdp_page().await.is_none() {
                return Ok(Vec::new());
            }
            self.eval_wasm(
                r#"performance.getEntriesByType('resource')
  .filter(e => typeof e.responseStatus === 'number' && e.responseStatus >= 400)
  .map(e => ({ url: e.name, status: e.responseStatus, initiator: e.initiatorType || '' }))"#,
            )
            .await
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pierce_and_clock_and_a11y_builders_are_well_formed() {
        let p = js_pierce_query_all(".inner-btn");
        assert!(p.contains("el.shadowRoot"));
        assert!(p.contains(".inner-btn"));

        let clk = js_fake_clock_init_script(1_700_000_000_000);
        assert!(clk.contains("1700000000000"));
        assert!(clk.contains("__probarTickClock"));
        assert!(clk.contains("requestAnimationFrame"));

        let a11y = js_live_a11y_audit();
        assert!(a11y.contains("missing-landmark"));
        assert!(a11y.contains("aria-labelledby"));
        assert!(a11y.contains("duplicate-id"));
        assert!(WEB_VITALS_OBSERVER_SCRIPT.contains("largest-contentful-paint"));
        assert!(WEB_VITALS_OBSERVER_SCRIPT.contains("layout-shift"));
    }
}
