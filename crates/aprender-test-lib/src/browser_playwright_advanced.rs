//! Cycle 2 Playwright-parity APIs for [`crate::browser::Page`]:
//! - Live CDP Cookies & `StorageState` export (`cookies`, `set_cookie`, `clear_cookies`, `export_storage_state_json`)
//! - Live Same-Origin Iframe Automation (`frame_eval`, `frame_text_content`, `frame_click`)
//! - Playwright-style ARIA / Accessibility Tree Snapshot (`aria_snapshot`)
//! - Live CDP Drag-and-Drop (`drag_and_drop`), Double Click (`dblclick`), Right Click (`right_click`), and `type_text`
//! - Live Native Dialog Interception (`install_dialog_handler`, `captured_dialogs`)
//! - Live `fetch` Route Mocking & Network Request Recording (`mock_fetch_route`, `captured_fetch_requests`, `clear_fetch_mocks`)
//! - Live CDP File Upload (`set_input_files`).

use crate::browser_playwright::js_string_literal;
use serde::{Deserialize, Serialize};

#[cfg(feature = "browser")]
use crate::browser::Page;
#[cfg(feature = "browser")]
use crate::browser_playwright::{
    js_actionability_probe, js_resolve_selector, DEFAULT_ACTION_TIMEOUT,
};
#[cfg(feature = "browser")]
use crate::locator::Selector;
#[cfg(feature = "browser")]
use crate::result::{ProbarError, ProbarResult};
#[cfg(feature = "browser")]
use std::collections::HashMap;
#[cfg(feature = "browser")]
use std::path::Path;
#[cfg(feature = "browser")]
use std::time::Duration;

/// Live browser cookie returned by CDP `Network.getCookies` (Playwright `storageState` schema).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LiveCookie {
    /// Cookie name.
    pub name: String,
    /// Cookie value.
    pub value: String,
    /// Cookie domain.
    pub domain: String,
    /// Cookie path.
    pub path: String,
    /// Whether `HttpOnly` is set.
    pub http_only: bool,
    /// Whether `Secure` is set.
    pub secure: bool,
}

/// Captured native browser dialog (`alert`, `confirm`, `prompt`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CapturedDialog {
    /// Dialog type: `"alert"`, `"confirm"`, or `"prompt"`.
    pub kind: String,
    /// Message displayed by the dialog.
    pub message: String,
    /// Timestamp in milliseconds since epoch.
    pub timestamp_ms: u64,
}

/// Captured `fetch()` request record for Playwright-style network verification.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CapturedFetchRequest {
    /// Target URL.
    pub url: String,
    /// HTTP method (e.g. `"GET"`, `"POST"`).
    pub method: String,
    /// HTTP status code (`0` if network failed).
    pub status: u16,
    /// Whether the response was served by a registered mock route.
    pub mocked: bool,
}

/// Mocked HTTP response for `Page::mock_fetch_route`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MockFetchResponse {
    /// HTTP status code (e.g. `200`, `404`, `500`).
    pub status: u16,
    /// `Content-Type` header value.
    pub content_type: String,
    /// Response body text.
    pub body: String,
}

impl MockFetchResponse {
    /// Create a `200 OK` JSON mock response.
    #[must_use]
    pub fn json(body: impl Into<String>) -> Self {
        Self {
            status: 200,
            content_type: "application/json".to_string(),
            body: body.into(),
        }
    }

    /// Create a mock response with custom status and plain-text body.
    #[must_use]
    pub fn text(status: u16, body: impl Into<String>) -> Self {
        Self {
            status,
            content_type: "text/plain; charset=utf-8".to_string(),
            body: body.into(),
        }
    }
}

/// Build JS for deterministic Playwright-style ARIA tree YAML snapshot under `root_selector`.
#[must_use]
pub fn js_aria_snapshot(root_selector: &str) -> String {
    let root_lit = js_string_literal(root_selector);
    format!(
        r#"(() => {{
  const root = document.querySelector({root_lit});
  if (!root) return '';
  const implicitRole = (el) => {{
    const explicit = el.getAttribute('role');
    if (explicit) return explicit;
    const t = el.tagName.toLowerCase();
    if (t === 'button') return 'button';
    if (t === 'a' && el.hasAttribute('href')) return 'link';
    if (t === 'nav') return 'navigation';
    if (t === 'main') return 'main';
    if (t === 'dialog') return 'dialog';
    if (t === 'select') return 'combobox';
    if (t === 'textarea') return 'textbox';
    if (t === 'input') {{
      const ty = (el.type || 'text').toLowerCase();
      if (ty === 'checkbox') return 'checkbox';
      if (ty === 'radio') return 'radio';
      return 'textbox';
    }}
    if (/^h[1-6]$/.test(t)) return 'heading';
    return null;
  }};
  const lines = [];
  const walk = (el, depth) => {{
    const st = getComputedStyle(el);
    if (st.display === 'none' || st.visibility === 'hidden' || el.getAttribute('aria-hidden') === 'true') return;
    const role = implicitRole(el);
    let nextDepth = depth;
    if (role) {{
      const name = (el.getAttribute('aria-label') || (el.tagName === 'INPUT' ? el.placeholder : el.textContent) || '').trim().replace(/\s+/g, ' ').slice(0, 80);
      const flags = [];
      if (/^H[1-6]$/.test(el.tagName)) flags.push('level=' + el.tagName[1]);
      if (el.disabled || el.getAttribute('aria-disabled') === 'true') flags.push('disabled');
      if (el.getAttribute('aria-pressed') === 'true') flags.push('pressed');
      if (el.getAttribute('aria-expanded') === 'true') flags.push('expanded');
      if (el.checked) flags.push('checked');
      const pad = '  '.repeat(depth);
      const namePart = name ? ' "' + name.replace(/"/g, '\\"') + '"' : '';
      const flagPart = flags.length ? ' [' + flags.join(', ') + ']' : '';
      lines.push(pad + '- ' + role + namePart + flagPart);
      nextDepth = depth + 1;
    }}
    for (const child of el.children) walk(child, nextDepth);
  }};
  walk(root, 0);
  return lines.join('\n');
}})()"#
    )
}

/// Build JS that installs deterministic non-blocking `alert`/`confirm`/`prompt` handlers.
#[must_use]
pub fn js_install_dialog_handler(accept_confirm: bool, prompt_reply: Option<&str>) -> String {
    let prompt_lit = match prompt_reply {
        Some(s) => js_string_literal(s),
        None => "null".to_string(),
    };
    format!(
        r#"(() => {{
  window.__probarDialogs = window.__probarDialogs || [];
  const rec = (kind, msg) => window.__probarDialogs.push({{ kind, message: String(msg ?? ''), timestamp_ms: Date.now() }});
  window.alert = (m) => {{ rec('alert', m); }};
  window.confirm = (m) => {{ rec('confirm', m); return {accept_confirm}; }};
  window.prompt = (m) => {{ rec('prompt', m); return {prompt_lit}; }};
  return true;
}})()"#
    )
}

/// Build JS that registers a `window.fetch` route mock & request recorder.
#[must_use]
pub fn js_register_fetch_mock(url_substr: &str, response: &MockFetchResponse) -> String {
    let pat = js_string_literal(url_substr);
    let ctype = js_string_literal(&response.content_type);
    let body = js_string_literal(&response.body);
    let status = response.status;
    format!(
        r#"(() => {{
  window.__probarFetchMocks = window.__probarFetchMocks || [];
  window.__probarFetchLog = window.__probarFetchLog || [];
  window.__probarFetchMocks.push({{ pattern: {pat}, status: {status}, contentType: {ctype}, body: {body} }});
  if (!window.__probarOrigFetch) {{
    window.__probarOrigFetch = window.fetch.bind(window);
    window.fetch = async (input, init) => {{
      const url = typeof input === 'string' ? input : (input && input.url) ? input.url : String(input);
      const method = (init && init.method) ? String(init.method).toUpperCase() : (input && input.method ? String(input.method).toUpperCase() : 'GET');
      const mocks = window.__probarFetchMocks || [];
      let hit = null;
      for (let i = mocks.length - 1; i >= 0; i--) {{
        if (url.includes(mocks[i].pattern)) {{ hit = mocks[i]; break; }}
      }}
      if (hit) {{
        window.__probarFetchLog.push({{ url, method, status: hit.status, mocked: true }});
        const respBody = (hit.status === 204 || hit.status === 304) ? null : hit.body;
        return new Response(respBody, {{ status: hit.status, headers: {{ 'Content-Type': hit.contentType }} }});
      }}
      try {{
        const resp = await window.__probarOrigFetch(input, init);
        window.__probarFetchLog.push({{ url, method, status: resp.status, mocked: false }});
        return resp;
      }} catch (e) {{
        window.__probarFetchLog.push({{ url, method, status: 0, mocked: false }});
        throw e;
      }}
    }};
  }}
  return true;
}})()"#
    )
}

/// Build JS to evaluate an expression inside a same-origin `<iframe>`.
#[must_use]
pub fn js_frame_eval(iframe_selector: &str, inner_expr: &str) -> String {
    let sel_lit = js_string_literal(iframe_selector);
    format!(
        r#"(() => {{
  const fr = document.querySelector({sel_lit});
  if (!fr || !fr.contentWindow || !fr.contentDocument) return {{ ok: false, error: 'iframe_unavailable' }};
  try {{
    const doc = fr.contentDocument;
    const win = fr.contentWindow;
    const val = (function(document, window) {{ return ({inner_expr}); }})(doc, win);
    return {{ ok: true, value: val }};
  }} catch (e) {{
    return {{ ok: false, error: String(e) }};
  }}
}})()"#
    )
}

#[cfg(feature = "browser")]
#[derive(Debug, Deserialize)]
struct FrameEvalResult<T> {
    ok: bool,
    value: Option<T>,
    error: Option<String>,
}

#[cfg(feature = "browser")]
#[derive(Debug, Deserialize)]
struct PointProbe {
    ok: bool,
    cx: Option<f64>,
    cy: Option<f64>,
    reason: Option<String>,
}

#[cfg(feature = "browser")]
mod cdp_advanced {
    use super::*;
    use chromiumoxide::cdp::browser_protocol::dom::{
        GetDocumentParams, QuerySelectorParams, SetFileInputFilesParams,
    };
    use chromiumoxide::cdp::browser_protocol::input::{
        DispatchMouseEventParams, DispatchMouseEventType, MouseButton,
    };
    use chromiumoxide::cdp::browser_protocol::network::{
        ClearBrowserCookiesParams, GetCookiesParams, SetCookieParams,
    };

    impl Page {
        // ====================================================================
        // Live CDP Cookies & StorageState
        // ====================================================================

        /// Return all browser cookies via CDP `Network.getCookies`.
        ///
        /// # Errors
        /// Returns an error if CDP fails.
        pub async fn cookies(&self) -> ProbarResult<Vec<LiveCookie>> {
            if let Some(cdp) = self.cdp_page().await {
                let res = cdp
                    .execute(GetCookiesParams::builder().build())
                    .await
                    .map_err(|e| ProbarError::PageError {
                        message: format!("cookies failed: {e}"),
                    })?;
                Ok(res
                    .result
                    .cookies
                    .into_iter()
                    .map(|c| LiveCookie {
                        name: c.name,
                        value: c.value,
                        domain: c.domain,
                        path: c.path,
                        http_only: c.http_only,
                        secure: c.secure,
                    })
                    .collect())
            } else {
                Ok(Vec::new())
            }
        }

        /// Set a browser cookie via CDP `Network.setCookie`.
        ///
        /// # Errors
        /// Returns an error if CDP fails.
        pub async fn set_cookie(&self, name: &str, value: &str, url: &str) -> ProbarResult<()> {
            if let Some(cdp) = self.cdp_page().await {
                let params = SetCookieParams::builder()
                    .name(name.to_string())
                    .value(value.to_string())
                    .url(url.to_string())
                    .build()
                    .map_err(|e| ProbarError::PageError { message: e })?;
                cdp.execute(params)
                    .await
                    .map_err(|e| ProbarError::PageError {
                        message: format!("set_cookie failed: {e}"),
                    })?;
            }
            Ok(())
        }

        /// Clear all browser cookies via CDP `Network.clearBrowserCookies`.
        ///
        /// # Errors
        /// Returns an error if CDP fails.
        pub async fn clear_cookies(&self) -> ProbarResult<()> {
            if let Some(cdp) = self.cdp_page().await {
                cdp.execute(ClearBrowserCookiesParams::default())
                    .await
                    .map_err(|e| ProbarError::PageError {
                        message: format!("clear_cookies failed: {e}"),
                    })?;
            }
            Ok(())
        }

        /// Export Playwright-compatible `storageState` JSON (`cookies` + `origins[].localStorage`).
        ///
        /// # Errors
        /// Returns an error if reading cookies or `localStorage` fails.
        pub async fn export_storage_state_json(&self) -> ProbarResult<String> {
            let cookies = self.cookies().await?;
            let origins: Vec<serde_json::Value> = if self.cdp_page().await.is_some() {
                let (origin, ls): (String, HashMap<String, String>) = self
                    .eval_wasm(
                        "(() => { const o = {}; for (let i = 0; i < localStorage.length; i++) { const k = localStorage.key(i); o[k] = localStorage.getItem(k); } return [window.location.origin, o]; })()",
                    )
                    .await?;
                let entries: Vec<serde_json::Value> = ls
                    .into_iter()
                    .map(|(name, value)| serde_json::json!({ "name": name, "value": value }))
                    .collect();
                vec![serde_json::json!({ "origin": origin, "localStorage": entries })]
            } else {
                Vec::new()
            };
            serde_json::to_string_pretty(&serde_json::json!({
                "cookies": cookies,
                "origins": origins,
            }))
            .map_err(|e| ProbarError::PageError {
                message: format!("storageState serialize failed: {e}"),
            })
        }

        // ====================================================================
        // ARIA / Accessibility Snapshot (Playwright `toMatchAriaSnapshot`)
        // ====================================================================

        /// Capture a deterministic Playwright-style YAML ARIA tree snapshot under `root_selector`.
        ///
        /// # Errors
        /// Returns [`ProbarError::ElementNotFound`] if `root_selector` does not exist.
        pub async fn aria_snapshot(&self, root_selector: &str) -> ProbarResult<String> {
            if self.cdp_page().await.is_none() {
                return Ok(String::new());
            }
            if self.locator_count(root_selector).await? == 0 {
                return Err(ProbarError::ElementNotFound {
                    selector: root_selector.to_string(),
                    message: "aria_snapshot root selector not found".to_string(),
                });
            }
            self.eval_wasm(&js_aria_snapshot(root_selector)).await
        }

        // ====================================================================
        // Same-Origin Iframe Automation (`frame_eval`, `frame_text_content`, `frame_click`)
        // ====================================================================

        /// Evaluate a JS expression inside a same-origin `<iframe>` matching `iframe_selector`.
        ///
        /// # Errors
        /// Returns an error if the iframe is missing, cross-origin, or evaluation throws.
        pub async fn frame_eval<T: serde::de::DeserializeOwned>(
            &self,
            iframe_selector: &str,
            inner_expr: &str,
        ) -> ProbarResult<T> {
            let res: FrameEvalResult<T> = self
                .eval_wasm(&js_frame_eval(iframe_selector, inner_expr))
                .await?;
            if res.ok {
                if let Some(v) = res.value {
                    return Ok(v);
                }
            }
            Err(ProbarError::PageError {
                message: format!(
                    "frame_eval({iframe_selector}) failed: {}",
                    res.error.unwrap_or_else(|| "null result".to_string())
                ),
            })
        }

        /// Read `textContent` of `inner_selector` inside a same-origin `<iframe>`.
        ///
        /// # Errors
        /// Returns an error if the iframe is unavailable.
        pub async fn frame_text_content(
            &self,
            iframe_selector: &str,
            inner_selector: &str,
        ) -> ProbarResult<Option<String>> {
            #[derive(Deserialize)]
            struct OptBox {
                v: Option<String>,
            }
            let sel = js_string_literal(inner_selector);
            let boxed: OptBox = self
                .frame_eval(
                    iframe_selector,
                    &format!("(() => {{ const el = document.querySelector({sel}); return {{ v: el ? el.textContent : null }}; }})()"),
                )
                .await?;
            Ok(boxed.v)
        }

        /// Click `inner_selector` inside a same-origin `<iframe>`.
        ///
        /// # Errors
        /// Returns an error if the iframe or inner element is unavailable.
        pub async fn frame_click(
            &self,
            iframe_selector: &str,
            inner_selector: &str,
        ) -> ProbarResult<()> {
            let sel = js_string_literal(inner_selector);
            let ok: bool = self
                .frame_eval(
                    iframe_selector,
                    &format!("(() => {{ const el = document.querySelector({sel}); if (!el) return false; el.click(); return true; }})()"),
                )
                .await?;
            if !ok {
                return Err(ProbarError::ElementNotFound {
                    selector: format!("{iframe_selector} >> {inner_selector}"),
                    message: "Inner iframe element not found".to_string(),
                });
            }
            Ok(())
        }

        // ====================================================================
        // Drag-and-Drop, Double-Click, Right-Click, Type-Text
        // ====================================================================

        async fn element_center(&self, selector: &str) -> ProbarResult<(f64, f64)> {
            let expr = js_resolve_selector(&Selector::css(selector));
            let probe: PointProbe = self.eval_wasm(&js_actionability_probe(&expr)).await?;
            if probe.ok {
                Ok((probe.cx.unwrap_or(0.0), probe.cy.unwrap_or(0.0)))
            } else {
                Err(ProbarError::ElementNotFound {
                    selector: selector.to_string(),
                    message: probe.reason.unwrap_or_else(|| "not_actionable".to_string()),
                })
            }
        }

        /// Perform a real CDP pointer drag from `source_selector` to `target_selector`
        /// (Playwright `page.dragAndDrop` parity).
        ///
        /// # Errors
        /// Returns an error if either element is not actionable or CDP fails.
        pub async fn drag_and_drop(
            &self,
            source_selector: &str,
            target_selector: &str,
        ) -> ProbarResult<()> {
            self.wait_for_selector(source_selector, DEFAULT_ACTION_TIMEOUT)
                .await?;
            let (sx, sy) = self.element_center(source_selector).await?;
            if let Some(cdp) = self.cdp_page().await {
                let mv0 = DispatchMouseEventParams::builder()
                    .r#type(DispatchMouseEventType::MouseMoved)
                    .x(sx)
                    .y(sy)
                    .build()
                    .map_err(|e| ProbarError::PageError { message: e })?;
                cdp.execute(mv0).await.map_err(|e| ProbarError::PageError {
                    message: e.to_string(),
                })?;

                let down = DispatchMouseEventParams::builder()
                    .r#type(DispatchMouseEventType::MousePressed)
                    .x(sx)
                    .y(sy)
                    .button(MouseButton::Left)
                    .click_count(1)
                    .build()
                    .map_err(|e| ProbarError::PageError { message: e })?;
                cdp.execute(down)
                    .await
                    .map_err(|e| ProbarError::PageError {
                        message: e.to_string(),
                    })?;
            }
            // Probe target AFTER mousedown so target's scrollIntoView never invalidates source coords
            self.wait_for_selector(target_selector, DEFAULT_ACTION_TIMEOUT)
                .await?;
            let (tx, ty) = self.element_center(target_selector).await?;
            if let Some(cdp) = self.cdp_page().await {
                let steps = 5;
                for i in 1..=steps {
                    let f = f64::from(i) / f64::from(steps);
                    let mv = DispatchMouseEventParams::builder()
                        .r#type(DispatchMouseEventType::MouseMoved)
                        .x(sx + (tx - sx) * f)
                        .y(sy + (ty - sy) * f)
                        .button(MouseButton::Left)
                        .build()
                        .map_err(|e| ProbarError::PageError { message: e })?;
                    cdp.execute(mv).await.map_err(|e| ProbarError::PageError {
                        message: e.to_string(),
                    })?;
                }

                let up = DispatchMouseEventParams::builder()
                    .r#type(DispatchMouseEventType::MouseReleased)
                    .x(tx)
                    .y(ty)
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

        /// Double-click `selector` via real CDP mouse events (`click_count: 2`).
        ///
        /// # Errors
        /// Returns an error if the element is not actionable.
        pub async fn dblclick(&self, selector: &str) -> ProbarResult<()> {
            self.wait_for_selector(selector, DEFAULT_ACTION_TIMEOUT)
                .await?;
            let (cx, cy) = self.element_center(selector).await?;
            if let Some(cdp) = self.cdp_page().await {
                for count in [1, 2] {
                    let down = DispatchMouseEventParams::builder()
                        .r#type(DispatchMouseEventType::MousePressed)
                        .x(cx)
                        .y(cy)
                        .button(MouseButton::Left)
                        .click_count(count)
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
                        .click_count(count)
                        .build()
                        .map_err(|e| ProbarError::PageError { message: e })?;
                    cdp.execute(up).await.map_err(|e| ProbarError::PageError {
                        message: e.to_string(),
                    })?;
                }
            }
            Ok(())
        }

        /// Right-click (`contextmenu`) on `selector` via real CDP mouse events.
        ///
        /// # Errors
        /// Returns an error if the element is not actionable.
        pub async fn right_click(&self, selector: &str) -> ProbarResult<()> {
            self.wait_for_selector(selector, DEFAULT_ACTION_TIMEOUT)
                .await?;
            let (cx, cy) = self.element_center(selector).await?;
            if let Some(cdp) = self.cdp_page().await {
                let down = DispatchMouseEventParams::builder()
                    .r#type(DispatchMouseEventType::MousePressed)
                    .x(cx)
                    .y(cy)
                    .button(MouseButton::Right)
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
                    .button(MouseButton::Right)
                    .click_count(1)
                    .build()
                    .map_err(|e| ProbarError::PageError { message: e })?;
                cdp.execute(up).await.map_err(|e| ProbarError::PageError {
                    message: e.to_string(),
                })?;
            }
            Ok(())
        }

        /// Focus `selector` and type `text` character-by-character via real CDP keyboard events.
        ///
        /// # Errors
        /// Returns an error if the element is not actionable or key dispatch fails.
        pub async fn type_text(&self, selector: &str, text: &str) -> ProbarResult<()> {
            self.click_actionable(selector, DEFAULT_ACTION_TIMEOUT)
                .await?;
            for ch in text.chars() {
                let mut buf = [0u8; 4];
                let s = ch.encode_utf8(&mut buf);
                self.press_key(s).await?;
            }
            Ok(())
        }

        // ====================================================================
        // Dialog Interception, Fetch Route Mocking, and File Upload
        // ====================================================================

        /// Install non-blocking handlers for `alert`, `confirm`, and `prompt` so tests never hang.
        ///
        /// # Errors
        /// Returns an error if evaluation fails.
        pub async fn install_dialog_handler(
            &self,
            accept_confirm: bool,
            prompt_reply: Option<&str>,
        ) -> ProbarResult<()> {
            if self.cdp_page().await.is_some() {
                let _: bool = self
                    .eval_wasm(&js_install_dialog_handler(accept_confirm, prompt_reply))
                    .await?;
            }
            Ok(())
        }

        /// Return all dialogs captured since `install_dialog_handler`.
        ///
        /// # Errors
        /// Returns an error if evaluation fails.
        pub async fn captured_dialogs(&self) -> ProbarResult<Vec<CapturedDialog>> {
            if self.cdp_page().await.is_none() {
                return Ok(Vec::new());
            }
            self.eval_wasm("window.__probarDialogs || []").await
        }

        /// Intercept `window.fetch` calls whose URL contains `url_substr` and return `response`
        /// (Playwright `page.route` parity for fetch).
        ///
        /// # Errors
        /// Returns an error if evaluation fails.
        pub async fn mock_fetch_route(
            &self,
            url_substr: &str,
            response: MockFetchResponse,
        ) -> ProbarResult<()> {
            if self.cdp_page().await.is_some() {
                let script = js_register_fetch_mock(url_substr, &response);
                self.add_init_script(&script).await?;
                let _: bool = self.eval_wasm(&script).await?;
            }
            Ok(())
        }

        /// Return all `fetch` requests recorded since `mock_fetch_route` was installed.
        ///
        /// # Errors
        /// Returns an error if evaluation fails.
        pub async fn captured_fetch_requests(&self) -> ProbarResult<Vec<CapturedFetchRequest>> {
            if self.cdp_page().await.is_none() {
                return Ok(Vec::new());
            }
            self.eval_wasm("window.__probarFetchLog || []").await
        }

        /// Clear all registered `fetch` route mocks.
        ///
        /// # Errors
        /// Returns an error if evaluation fails.
        pub async fn clear_fetch_mocks(&self) -> ProbarResult<()> {
            if self.cdp_page().await.is_some() {
                let _: serde_json::Value = self
                    .eval_wasm("window.__probarFetchMocks = []; true")
                    .await?;
            }
            Ok(())
        }

        /// Attach local files to an `<input type="file">` via CDP `DOM.setFileInputFiles`
        /// (Playwright `page.setInputFiles` parity).
        ///
        /// # Errors
        /// Returns an error if the file input is missing or CDP fails.
        pub async fn set_input_files(&self, selector: &str, files: &[&Path]) -> ProbarResult<()> {
            let paths: Vec<String> = files
                .iter()
                .map(|p| {
                    std::fs::canonicalize(p)
                        .unwrap_or_else(|_| p.to_path_buf())
                        .to_string_lossy()
                        .into_owned()
                })
                .collect();
            if let Some(cdp) = self.cdp_page().await {
                let doc = cdp
                    .execute(GetDocumentParams::builder().depth(1).build())
                    .await
                    .map_err(|e| ProbarError::PageError {
                        message: format!("DOM.getDocument failed: {e}"),
                    })?;
                let q = cdp
                    .execute(QuerySelectorParams::new(
                        doc.result.root.node_id,
                        selector.to_string(),
                    ))
                    .await
                    .map_err(|e| ProbarError::ElementNotFound {
                        selector: selector.to_string(),
                        message: format!("DOM.querySelector failed: {e}"),
                    })?;
                if *q.result.node_id.inner() == 0 {
                    return Err(ProbarError::ElementNotFound {
                        selector: selector.to_string(),
                        message: "File input selector matched no DOM node".to_string(),
                    });
                }
                let params = SetFileInputFilesParams::builder()
                    .files(paths)
                    .node_id(q.result.node_id)
                    .build()
                    .map_err(|e| ProbarError::PageError { message: e })?;
                cdp.execute(params)
                    .await
                    .map_err(|e| ProbarError::PageError {
                        message: format!("DOM.setFileInputFiles failed: {e}"),
                    })?;
            }
            // Wait briefly for change event listeners to flush
            tokio::time::sleep(Duration::from_millis(30)).await;
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aria_snapshot_js_includes_roles_and_flags() {
        let js = js_aria_snapshot("body");
        assert!(js.contains("aria-label"));
        assert!(js.contains("aria-pressed"));
        assert!(js.contains("aria-expanded"));
        assert!(js.contains("heading"));
        assert!(js.contains("button"));
    }

    #[test]
    fn dialog_handler_js_embeds_confirm_and_prompt_reply_safely() {
        let js = js_install_dialog_handler(true, Some("yes \"confirmed\""));
        assert!(js.contains("return true"));
        assert!(js.contains("\\\"confirmed\\\""));
        let js_null = js_install_dialog_handler(false, None);
        assert!(js_null.contains("return false"));
        assert!(js_null.contains("return null"));
    }

    #[test]
    fn fetch_mock_js_and_frame_eval_builders_are_safe() {
        let resp = MockFetchResponse::json(r#"{"ok":true}"#);
        assert_eq!(resp.status, 200);
        assert_eq!(resp.content_type, "application/json");
        let js = js_register_fetch_mock("/api/demo", &resp);
        assert!(js.contains("__probarFetchMocks"));
        assert!(js.contains("/api/demo"));

        let txt = MockFetchResponse::text(404, "missing");
        assert_eq!(txt.status, 404);

        let fe = js_frame_eval("#child-frame", "document.title");
        assert!(fe.contains("contentDocument"));
        assert!(fe.contains("#child-frame"));
    }
}
