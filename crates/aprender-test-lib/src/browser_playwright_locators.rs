//! Cycle 7: Playwright-style fluent chainable [`PageLocator`], [`MouseController`], and
//! [`KeyboardController`] bound directly to [`crate::browser::Page`].
//!
//! Enables idiomatic Playwright code in pure Rust:
//! ```ignore
//! page.get_by_role("button", Some("Submit")).first().click().await?;
//! page.locator(".row").filter_has_text("Active").nth(1).expect_visible().await?;
//! page.mouse().move_to(100.0, 200.0).await?;
//! page.keyboard().shortcut(&["Control"], "k").await?;
//! ```

use crate::browser_playwright::js_string_literal;
#[cfg(any(test, feature = "browser"))]
use crate::browser_playwright::DEFAULT_ACTION_TIMEOUT;
use crate::locator::Selector;
use serde::{Deserialize, Serialize};
use std::time::Duration;

#[cfg(feature = "browser")]
use crate::browser::Page;
#[cfg(feature = "browser")]
use crate::browser_playwright::{
    js_actionability_probe, js_fill_element, js_select_option, DEFAULT_POLL_INTERVAL,
};
#[cfg(feature = "browser")]
use crate::result::{ProbarError, ProbarResult};
#[cfg(feature = "browser")]
use std::time::Instant;

/// Index selection mode for chained locators (`.first()`, `.last()`, `.nth(i)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LocatorNth {
    /// First matching element (`.first()`).
    First,
    /// Last matching element (`.last()`).
    Last,
    /// Zero-based index (`.nth(i)`).
    Index(usize),
}

/// Element bounding box returned by `PageLocator::bounding_box()`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LocatorBox {
    /// Left coordinate in CSS pixels.
    pub x: f64,
    /// Top coordinate in CSS pixels.
    pub y: f64,
    /// Width in CSS pixels.
    pub width: f64,
    /// Height in CSS pixels.
    pub height: f64,
}

/// Pure-data specification of a chained locator query (100% host-testable).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocatorSpec {
    /// Base selector.
    pub selector: Selector,
    /// Optional `has_text` filter substring.
    pub has_text: Option<String>,
    /// Optional `has_not_text` exclusion substring.
    pub has_not_text: Option<String>,
    /// Optional descendant CSS selector (`locator.locator(child)`).
    pub child_css: Option<String>,
    /// Optional index selector (`.first()`, `.last()`, `.nth(i)`).
    pub nth: Option<LocatorNth>,
    /// Auto-wait timeout.
    pub timeout: Duration,
}

impl LocatorSpec {
    /// Build a JS expression returning an array of all matching DOM `Element`s.
    #[must_use]
    pub fn to_js_array_expr(&self) -> String {
        let base_arr = match &self.selector {
            Selector::Css(c) => {
                format!("Array.from(document.querySelectorAll({}))", js_string_literal(c))
            }
            Selector::TestId(id) => format!(
                "Array.from(document.querySelectorAll('[data-testid=\"' + CSS.escape({}) + '\"]'))",
                js_string_literal(id)
            ),
            Selector::Placeholder(ph) => format!(
                "Array.from(document.querySelectorAll('[placeholder=\"' + CSS.escape({}) + '\"]'))",
                js_string_literal(ph)
            ),
            Selector::AltText(alt) => format!(
                "Array.from(document.querySelectorAll('[alt=\"' + CSS.escape({}) + '\"]'))",
                js_string_literal(alt)
            ),
            Selector::Entity(ent) => format!(
                "Array.from(document.querySelectorAll('[data-entity=\"' + CSS.escape({}) + '\"]'))",
                js_string_literal(ent)
            ),
            Selector::CssWithText { css, text } => format!(
                "Array.from(document.querySelectorAll({})).filter(el => (el.textContent || '').trim().includes({}))",
                js_string_literal(css),
                js_string_literal(text)
            ),
            Selector::Text(t) => format!(
                "(() => {{ const t = {}; const root = document.body || document.documentElement; if (!root) return []; const skip = new Set(['SCRIPT','STYLE','NOSCRIPT','TEMPLATE']); return Array.from(root.querySelectorAll('*')).filter(el => !skip.has(el.tagName) && el.children.length === 0 && (el.textContent || '').trim().includes(t)); }})()",
                js_string_literal(t)
            ),
            Selector::Role { role, name } => {
                let rl = js_string_literal(role);
                let name_filter = match name.as_deref() {
                    Some(n) => format!(
                        ".filter(el => (el.getAttribute('aria-label') || el.textContent || '').trim().includes({}))",
                        js_string_literal(n)
                    ),
                    None => String::new(),
                };
                format!(
                    "(() => {{ const r = {rl}; const er = CSS.escape(r); const m = {{ button:'button', link:'a[href]', textbox:'input:not([type=checkbox]):not([type=radio]):not([type=hidden]),textarea', checkbox:'input[type=checkbox]', heading:'h1,h2,h3,h4,h5,h6', navigation:'nav', main:'main', dialog:'dialog' }}; const q = m[r] ? `[role=\"${{er}}\"],${{m[r]}}` : `[role=\"${{er}}\"]`; return Array.from(document.querySelectorAll(q)){name_filter}; }})()"
                )
            }
            Selector::Label(lbl) => format!(
                "(() => {{ const t = {}; const out = []; for (const l of document.querySelectorAll('label')) {{ if ((l.textContent || '').trim().includes(t)) {{ const target = l.htmlFor ? document.getElementById(l.htmlFor) : l.querySelector('input,textarea,select'); if (target) out.push(target); }} }} for (const el of document.querySelectorAll('input,textarea,select')) {{ if ((el.getAttribute('aria-label') || '').includes(t) && !out.includes(el)) out.push(el); }} return out; }})()",
                js_string_literal(lbl)
            ),
            Selector::XPath(xp) => format!(
                "(() => {{ const snap = document.evaluate({}, document, null, XPathResult.ORDERED_NODE_SNAPSHOT_TYPE, null); const out = []; for (let i = 0; i < snap.snapshotLength; i++) out.push(snap.snapshotItem(i)); return out; }})()",
                js_string_literal(xp)
            ),
            Selector::CanvasEntity { entity } => format!(
                "Array.from(document.querySelectorAll('[data-entity=\"' + CSS.escape({}) + '\"]'))",
                js_string_literal(entity)
            ),
        };

        let mut expr = format!("(() => {{ let list = {base_arr};");
        if let Some(ref child) = self.child_css {
            expr.push_str(&format!(
                " list = Array.from(new Set(list.flatMap(el => Array.from(el.querySelectorAll({})))));",
                js_string_literal(child)
            ));
        }
        if let Some(ref ht) = self.has_text {
            expr.push_str(&format!(
                " list = list.filter(el => (el.textContent || '').includes({}));",
                js_string_literal(ht)
            ));
        }
        if let Some(ref hnt) = self.has_not_text {
            expr.push_str(&format!(
                " list = list.filter(el => !(el.textContent || '').includes({}));",
                js_string_literal(hnt)
            ));
        }
        expr.push_str(" return list; })()");
        expr
    }

    /// Build a JS expression resolving to the single selected `Element | null`.
    #[must_use]
    pub fn to_js_single_expr(&self) -> String {
        let arr = self.to_js_array_expr();
        match self.nth {
            None | Some(LocatorNth::First) => format!("(({arr})[0] || null)"),
            Some(LocatorNth::Last) => {
                format!(
                    "(() => {{ const a = {arr}; return a.length ? a[a.length - 1] : null; }})()"
                )
            }
            Some(LocatorNth::Index(i)) => format!("(({arr})[{i}] || null)"),
        }
    }
}

/// Map modifier key names (`"Control"`, `"Shift"`, `"Alt"`, `"Meta"`) to CDP modifier bitmask.
#[must_use]
pub fn cdp_modifier_bitmask(modifiers: &[&str]) -> i64 {
    let mut mask = 0i64;
    for m in modifiers {
        match m.to_ascii_lowercase().as_str() {
            "alt" => mask |= 1,
            "control" | "ctrl" => mask |= 2,
            "meta" | "command" | "cmd" => mask |= 4,
            "shift" => mask |= 8,
            _ => {}
        }
    }
    mask
}

#[cfg(feature = "browser")]
mod live_locators {
    use super::*;
    use base64::Engine;
    use chromiumoxide::cdp::browser_protocol::input::{
        DispatchKeyEventParams, DispatchKeyEventType, DispatchMouseEventParams,
        DispatchMouseEventType, InsertTextParams, MouseButton,
    };
    use chromiumoxide::cdp::browser_protocol::page::{
        CaptureScreenshotFormat, CaptureScreenshotParams, Viewport as CdpViewport,
    };

    /// Live fluent Playwright-style locator bound to a [`Page`].
    pub struct PageLocator<'a> {
        page: &'a Page,
        spec: LocatorSpec,
    }

    /// Live Playwright-style `page.mouse()` controller.
    pub struct MouseController<'a> {
        page: &'a Page,
    }

    /// Live Playwright-style `page.keyboard()` controller.
    pub struct KeyboardController<'a> {
        page: &'a Page,
    }

    impl Page {
        /// Create a fluent CSS [`PageLocator`] (Playwright `page.locator(css)`).
        #[must_use]
        pub fn locator(&self, css: impl Into<String>) -> PageLocator<'_> {
            self.locator_from(Selector::css(css))
        }

        /// Create a fluent [`PageLocator`] from any semantic [`Selector`].
        #[must_use]
        pub fn locator_from(&self, selector: Selector) -> PageLocator<'_> {
            PageLocator {
                page: self,
                spec: LocatorSpec {
                    selector,
                    has_text: None,
                    has_not_text: None,
                    child_css: None,
                    nth: None,
                    timeout: DEFAULT_ACTION_TIMEOUT,
                },
            }
        }

        /// Playwright `page.getByRole(role, { name })`.
        #[must_use]
        pub fn get_by_role(&self, role: impl Into<String>, name: Option<&str>) -> PageLocator<'_> {
            let sel = match name {
                Some(n) => Selector::role_with_name(role, n),
                None => Selector::role(role),
            };
            self.locator_from(sel)
        }

        /// Playwright `page.getByText(text)`.
        #[must_use]
        pub fn get_by_text(&self, text: impl Into<String>) -> PageLocator<'_> {
            self.locator_from(Selector::text(text))
        }

        /// Playwright `page.getByLabel(label)`.
        #[must_use]
        pub fn get_by_label(&self, label: impl Into<String>) -> PageLocator<'_> {
            self.locator_from(Selector::label(label))
        }

        /// Playwright `page.getByTestId(id)`.
        #[must_use]
        pub fn get_by_test_id(&self, id: impl Into<String>) -> PageLocator<'_> {
            self.locator_from(Selector::test_id(id))
        }

        /// Playwright `page.getByPlaceholder(placeholder)`.
        #[must_use]
        pub fn get_by_placeholder(&self, placeholder: impl Into<String>) -> PageLocator<'_> {
            self.locator_from(Selector::placeholder(placeholder))
        }

        /// Playwright `page.getByAltText(alt)`.
        #[must_use]
        pub fn get_by_alt_text(&self, alt: impl Into<String>) -> PageLocator<'_> {
            self.locator_from(Selector::alt_text(alt))
        }

        /// Access low-level CDP [`MouseController`] (`page.mouse()`).
        #[must_use]
        pub const fn mouse(&self) -> MouseController<'_> {
            MouseController { page: self }
        }

        /// Access low-level CDP [`KeyboardController`] (`page.keyboard()`).
        #[must_use]
        pub const fn keyboard(&self) -> KeyboardController<'_> {
            KeyboardController { page: self }
        }
    }

    impl PageLocator<'_> {
        /// Chain a descendant CSS selector (`locator.locator(child)`).
        #[must_use]
        pub fn locator(mut self, child_css: impl Into<String>) -> Self {
            self.spec.child_css = Some(child_css.into());
            self
        }

        /// Filter matches to elements containing `text`.
        #[must_use]
        pub fn filter_has_text(mut self, text: impl Into<String>) -> Self {
            self.spec.has_text = Some(text.into());
            self
        }

        /// Filter matches to elements NOT containing `text`.
        #[must_use]
        pub fn filter_has_not_text(mut self, text: impl Into<String>) -> Self {
            self.spec.has_not_text = Some(text.into());
            self
        }

        /// Select the first matching element.
        #[must_use]
        pub const fn first(mut self) -> Self {
            self.spec.nth = Some(LocatorNth::First);
            self
        }

        /// Select the last matching element.
        #[must_use]
        pub const fn last(mut self) -> Self {
            self.spec.nth = Some(LocatorNth::Last);
            self
        }

        /// Select the `index`-th matching element (0-based).
        #[must_use]
        pub const fn nth(mut self, index: usize) -> Self {
            self.spec.nth = Some(LocatorNth::Index(index));
            self
        }

        /// Override the auto-wait timeout for this locator.
        #[must_use]
        pub const fn with_timeout(mut self, timeout: Duration) -> Self {
            self.spec.timeout = timeout;
            self
        }

        async fn wait_actionable_center(&self) -> ProbarResult<(f64, f64)> {
            #[derive(Deserialize)]
            struct Probe {
                ok: bool,
                reason: Option<String>,
                blocker: Option<String>,
                cx: Option<f64>,
                cy: Option<f64>,
            }
            let single = self.spec.to_js_single_expr();
            let probe_js = js_actionability_probe(&single);
            let deadline = Instant::now() + self.spec.timeout;
            let mut last = String::from("timeout");
            loop {
                if let Ok(p) = self.page.eval_wasm::<Probe>(&probe_js).await {
                    if p.ok {
                        return Ok((p.cx.unwrap_or(0.0), p.cy.unwrap_or(0.0)));
                    }
                    last = match (p.reason, p.blocker) {
                        (Some(r), Some(b)) => format!("{r} (blocked by {b})"),
                        (Some(r), None) => r,
                        _ => "not_actionable".to_string(),
                    };
                }
                if Instant::now() >= deadline {
                    return Err(ProbarError::ElementNotFound {
                        selector: format!("{:?}", self.spec.selector),
                        message: format!("Locator not actionable: {last}"),
                    });
                }
                tokio::time::sleep(DEFAULT_POLL_INTERVAL).await;
            }
        }

        /// Auto-wait for actionability and dispatch a trusted CDP left click.
        ///
        /// # Errors
        /// Returns an error if the element is not actionable before timeout.
        pub async fn click(&self) -> ProbarResult<()> {
            let (cx, cy) = self.wait_actionable_center().await?;
            self.page.mouse().click_at(cx, cy).await
        }

        /// Auto-wait for actionability and move the CDP mouse over the element.
        ///
        /// # Errors
        /// Returns an error if the element is not actionable.
        pub async fn hover(&self) -> ProbarResult<()> {
            let (cx, cy) = self.wait_actionable_center().await?;
            self.page.mouse().move_to(cx, cy).await
        }

        /// Auto-wait for actionability and fill an input/textarea.
        ///
        /// # Errors
        /// Returns an error if the element is not actionable or fill fails.
        pub async fn fill(&self, value: &str) -> ProbarResult<()> {
            self.wait_actionable_center().await?;
            let ok: bool = self
                .page
                .eval_wasm(&js_fill_element(&self.spec.to_js_single_expr(), value))
                .await?;
            if !ok {
                return Err(ProbarError::ElementNotFound {
                    selector: format!("{:?}", self.spec.selector),
                    message: "Locator fill failed".to_string(),
                });
            }
            Ok(())
        }

        /// Auto-wait for actionability and select an `<option>`.
        ///
        /// # Errors
        /// Returns an error if the option is not found.
        pub async fn select_option(&self, value: &str) -> ProbarResult<()> {
            self.wait_actionable_center().await?;
            let ok: bool = self
                .page
                .eval_wasm(&js_select_option(&self.spec.to_js_single_expr(), value))
                .await?;
            if !ok {
                return Err(ProbarError::ElementNotFound {
                    selector: format!("{:?}", self.spec.selector),
                    message: format!("Option {value:?} not found"),
                });
            }
            Ok(())
        }

        /// Count matching elements for this chained locator.
        ///
        /// # Errors
        /// Returns an error if evaluation fails.
        pub async fn count(&self) -> ProbarResult<usize> {
            self.page
                .eval_wasm(&format!("({}).length", self.spec.to_js_array_expr()))
                .await
        }

        /// Read `textContent` of the selected element.
        ///
        /// # Errors
        /// Returns an error if evaluation fails.
        pub async fn text_content(&self) -> ProbarResult<Option<String>> {
            #[derive(Deserialize)]
            struct OptBox {
                v: Option<String>,
            }
            let single = self.spec.to_js_single_expr();
            let b: OptBox = self
                .page
                .eval_wasm(&format!(
                    "(() => {{ const el = {single}; return {{ v: el ? el.textContent : null }}; }})()"
                ))
                .await?;
            Ok(b.v)
        }

        /// Check if the selected element is visible.
        ///
        /// # Errors
        /// Returns an error if evaluation fails.
        pub async fn is_visible(&self) -> ProbarResult<bool> {
            let single = self.spec.to_js_single_expr();
            self.page
                .eval_wasm(&format!(
                    "(() => {{ const el = {single}; if (!el) return false; const st = getComputedStyle(el); const r = el.getBoundingClientRect(); return st.display !== 'none' && st.visibility !== 'hidden' && r.width > 0 && r.height > 0; }})()"
                ))
                .await
        }

        /// Return the element's bounding box in CSS pixels.
        ///
        /// # Errors
        /// Returns an error if evaluation fails.
        pub async fn bounding_box(&self) -> ProbarResult<Option<LocatorBox>> {
            #[derive(Deserialize)]
            struct OptBox {
                b: Option<LocatorBox>,
            }
            let single = self.spec.to_js_single_expr();
            let res: OptBox = self
                .page
                .eval_wasm(&format!(
                    "(() => {{ const el = {single}; if (!el) return {{ b: null }}; const r = el.getBoundingClientRect(); return {{ b: {{ x: r.left, y: r.top, width: r.width, height: r.height }} }}; }})()"
                ))
                .await?;
            Ok(res.b)
        }

        /// Capture a PNG screenshot tightly cropped to this locator's element.
        ///
        /// # Errors
        /// Returns an error if the element is missing or CDP fails.
        pub async fn screenshot(&self) -> ProbarResult<Vec<u8>> {
            let b = self
                .bounding_box()
                .await?
                .ok_or_else(|| ProbarError::ElementNotFound {
                    selector: format!("{:?}", self.spec.selector),
                    message: "Cannot screenshot missing locator".to_string(),
                })?;
            let clip = {
                #[derive(Deserialize)]
                struct ScrollOff {
                    sx: f64,
                    sy: f64,
                }
                let off: ScrollOff = self
                    .page
                    .eval_wasm("({ sx: window.scrollX || 0, sy: window.scrollY || 0 })")
                    .await
                    .unwrap_or(ScrollOff { sx: 0.0, sy: 0.0 });
                CdpViewport {
                    x: b.x + off.sx,
                    y: b.y + off.sy,
                    width: b.width.max(1.0),
                    height: b.height.max(1.0),
                    scale: 1.0,
                }
            };
            let params = CaptureScreenshotParams::builder()
                .format(CaptureScreenshotFormat::Png)
                .clip(clip)
                .capture_beyond_viewport(true)
                .build();
            let cdp = self
                .page
                .cdp_page()
                .await
                .ok_or_else(|| ProbarError::ScreenshotError {
                    message: "CDP page disconnected".to_string(),
                })?;
            let shot = cdp
                .execute(params)
                .await
                .map_err(|e| ProbarError::ScreenshotError {
                    message: format!("locator.screenshot failed: {e}"),
                })?;
            base64::engine::general_purpose::STANDARD
                .decode(&shot.data)
                .map_err(|e| ProbarError::ScreenshotError {
                    message: e.to_string(),
                })
        }

        /// Web-first auto-retrying assertion: expect this locator to be visible.
        ///
        /// # Errors
        /// Returns [`ProbarError::AssertionFailed`] if still not visible after timeout.
        pub async fn expect_visible(&self) -> ProbarResult<()> {
            let deadline = Instant::now() + self.spec.timeout;
            loop {
                if self.is_visible().await.unwrap_or(false) {
                    return Ok(());
                }
                if Instant::now() >= deadline {
                    return Err(ProbarError::AssertionFailed {
                        message: format!("Expected locator {:?} to be visible", self.spec.selector),
                    });
                }
                tokio::time::sleep(DEFAULT_POLL_INTERVAL).await;
            }
        }

        /// Web-first auto-retrying assertion: expect text to contain `expected_substr`.
        ///
        /// # Errors
        /// Returns [`ProbarError::AssertionFailed`] if text never matches.
        pub async fn expect_text(&self, expected_substr: &str) -> ProbarResult<()> {
            let deadline = Instant::now() + self.spec.timeout;
            let mut last = String::new();
            loop {
                if let Ok(Some(t)) = self.text_content().await {
                    if t.contains(expected_substr) {
                        return Ok(());
                    }
                    last = t;
                }
                if Instant::now() >= deadline {
                    return Err(ProbarError::AssertionFailed {
                        message: format!(
                            "Expected locator {:?} to contain {expected_substr:?}, got {last:?}",
                            self.spec.selector
                        ),
                    });
                }
                tokio::time::sleep(DEFAULT_POLL_INTERVAL).await;
            }
        }

        /// Web-first auto-retrying assertion: expect match count == `expected`.
        ///
        /// # Errors
        /// Returns [`ProbarError::AssertionFailed`] if count never matches.
        pub async fn expect_count(&self, expected: usize) -> ProbarResult<()> {
            let deadline = Instant::now() + self.spec.timeout;
            let mut last = 0usize;
            loop {
                if let Ok(n) = self.count().await {
                    if n == expected {
                        return Ok(());
                    }
                    last = n;
                }
                if Instant::now() >= deadline {
                    return Err(ProbarError::AssertionFailed {
                        message: format!(
                            "Expected locator {:?} count {expected}, got {last}",
                            self.spec.selector
                        ),
                    });
                }
                tokio::time::sleep(DEFAULT_POLL_INTERVAL).await;
            }
        }
    }

    impl MouseController<'_> {
        /// Move the mouse cursor to `(x, y)` via CDP `Input.dispatchMouseEvent`.
        ///
        /// # Errors
        /// Returns an error if CDP fails.
        pub async fn move_to(&self, x: f64, y: f64) -> ProbarResult<()> {
            let cdp = self
                .page
                .cdp_page()
                .await
                .ok_or_else(|| ProbarError::PageError {
                    message: "No CDP page connected for mouse.move_to".to_string(),
                })?;
            let mv = DispatchMouseEventParams::builder()
                .r#type(DispatchMouseEventType::MouseMoved)
                .x(x)
                .y(y)
                .build()
                .map_err(|e| ProbarError::PageError { message: e })?;
            cdp.execute(mv).await.map_err(|e| ProbarError::PageError {
                message: e.to_string(),
            })?;
            Ok(())
        }

        /// Dispatch a full left click (move -> down -> up) at `(x, y)`.
        ///
        /// # Errors
        /// Returns an error if CDP fails.
        pub async fn click_at(&self, x: f64, y: f64) -> ProbarResult<()> {
            self.move_to(x, y).await?;
            let cdp = self
                .page
                .cdp_page()
                .await
                .ok_or_else(|| ProbarError::PageError {
                    message: "No CDP page connected for mouse.click_at".to_string(),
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
                    message: e.to_string(),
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
                message: e.to_string(),
            })?;
            Ok(())
        }

        /// Dispatch a mouse wheel scroll `(delta_x, delta_y)` at `(x, y)`.
        ///
        /// # Errors
        /// Returns an error if CDP fails.
        pub async fn wheel(&self, x: f64, y: f64, delta_x: f64, delta_y: f64) -> ProbarResult<()> {
            let cdp = self
                .page
                .cdp_page()
                .await
                .ok_or_else(|| ProbarError::PageError {
                    message: "No CDP page connected for mouse.wheel".to_string(),
                })?;
            let wh = DispatchMouseEventParams::builder()
                .r#type(DispatchMouseEventType::MouseWheel)
                .x(x)
                .y(y)
                .delta_x(delta_x)
                .delta_y(delta_y)
                .build()
                .map_err(|e| ProbarError::PageError { message: e })?;
            cdp.execute(wh).await.map_err(|e| ProbarError::PageError {
                message: e.to_string(),
            })?;
            Ok(())
        }
    }

    impl KeyboardController<'_> {
        /// Insert arbitrary UTF-8 text (including emojis & CJK) via CDP `Input.insertText`.
        ///
        /// # Errors
        /// Returns an error if CDP fails.
        pub async fn insert_text(&self, text: &str) -> ProbarResult<()> {
            let cdp = self
                .page
                .cdp_page()
                .await
                .ok_or_else(|| ProbarError::PageError {
                    message: "No CDP page connected for keyboard.insert_text".to_string(),
                })?;
            let params = InsertTextParams::new(text.to_string());
            cdp.execute(params)
                .await
                .map_err(|e| ProbarError::PageError {
                    message: e.to_string(),
                })?;
            Ok(())
        }

        /// Press a key combination with modifiers (e.g. `shortcut(&["Control"], "k")`).
        ///
        /// # Errors
        /// Returns an error if CDP fails.
        pub async fn shortcut(&self, modifiers: &[&str], key: &str) -> ProbarResult<()> {
            let mask = cdp_modifier_bitmask(modifiers);
            let cdp = self
                .page
                .cdp_page()
                .await
                .ok_or_else(|| ProbarError::PageError {
                    message: "No CDP page connected for keyboard.shortcut".to_string(),
                })?;
            let down = DispatchKeyEventParams::builder()
                .r#type(DispatchKeyEventType::KeyDown)
                .key(key.to_string())
                .modifiers(mask)
                .build()
                .map_err(|e| ProbarError::PageError { message: e })?;
            cdp.execute(down)
                .await
                .map_err(|e| ProbarError::PageError {
                    message: e.to_string(),
                })?;
            let up = DispatchKeyEventParams::builder()
                .r#type(DispatchKeyEventType::KeyUp)
                .key(key.to_string())
                .modifiers(mask)
                .build()
                .map_err(|e| ProbarError::PageError { message: e })?;
            cdp.execute(up).await.map_err(|e| ProbarError::PageError {
                message: e.to_string(),
            })?;
            Ok(())
        }
    }
}

#[cfg(feature = "browser")]
pub use live_locators::{KeyboardController, MouseController, PageLocator};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn locator_spec_builds_chained_filter_and_nth_expressions() {
        let spec = LocatorSpec {
            selector: Selector::css(".card"),
            has_text: Some("Active".into()),
            has_not_text: Some("Archived".into()),
            child_css: Some("button".into()),
            nth: Some(LocatorNth::Index(2)),
            timeout: DEFAULT_ACTION_TIMEOUT,
        };
        let single = spec.to_js_single_expr();
        assert!(single.contains(".card"));
        assert!(single.contains("Active"));
        assert!(single.contains("Archived"));
        assert!(single.contains("button"));
        assert!(single.ends_with("[2] || null)"));

        let last_spec = LocatorSpec {
            nth: Some(LocatorNth::Last),
            ..spec
        };
        assert!(last_spec.to_js_single_expr().contains("a.length - 1"));
    }

    #[test]
    fn cdp_modifier_bitmask_maps_all_four_modifiers() {
        assert_eq!(cdp_modifier_bitmask(&["Alt"]), 1);
        assert_eq!(cdp_modifier_bitmask(&["Control"]), 2);
        assert_eq!(cdp_modifier_bitmask(&["Meta"]), 4);
        assert_eq!(cdp_modifier_bitmask(&["Shift"]), 8);
        assert_eq!(cdp_modifier_bitmask(&["Ctrl", "Shift"]), 10);
    }
}
