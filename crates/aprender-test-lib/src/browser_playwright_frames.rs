//! Wave 4A: Fluent [`FrameLocator`] (Playwright `page.frameLocator()` parity) +
//! Multi-Frame & Cross-Origin Iframe (`OOIF`) CDP Target Inspection for [`crate::browser::Page`].

use serde::{Deserialize, Serialize};

#[cfg(feature = "browser")]
use crate::browser::Page;
#[cfg(feature = "browser")]
use crate::result::{ProbarError, ProbarResult};

/// Metadata for a frame in the page's frame tree.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FrameInfo {
    /// CDP `FrameId` string.
    pub frame_id: String,
    /// Optional frame `name` attribute.
    pub name: Option<String>,
    /// Current frame URL.
    pub url: Option<String>,
    /// Parent `FrameId` if this is a child frame.
    pub parent_id: Option<String>,
    /// True if this is the top-level main frame.
    pub is_main: bool,
}

/// Summary of a Chromium CDP target (page, cross-origin iframe `OOIF`, service_worker, worker).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TargetSummary {
    /// CDP `TargetId` string.
    pub target_id: String,
    /// Target type (`"page"`, `"iframe"`, `"service_worker"`, `"worker"`, `"browser"`).
    pub target_type: String,
    /// Target title.
    pub title: String,
    /// Target URL.
    pub url: String,
    /// Whether a debugger/CDP session is currently attached.
    pub attached: bool,
}

/// Build the JS snippet that traverses a chain of iframe CSS selectors and returns `{ doc, ox, oy }`
/// or `null` if any frame is missing or cross-origin inaccessible from JS.
#[must_use]
pub fn build_frame_chain_js(frame_selectors: &[String]) -> String {
    let selectors_json = serde_json::to_string(frame_selectors).unwrap_or_else(|_| "[]".into());
    format!(
        r#"(() => {{
            const chain = {selectors_json};
            let doc = document;
            let ox = 0, oy = 0;
            for (const sel of chain) {{
                const fr = doc.querySelector(sel);
                if (!fr) return null;
                const r = fr.getBoundingClientRect();
                ox += r.left;
                oy += r.top;
                let inner = null;
                try {{ inner = fr.contentDocument; }} catch (_) {{ return null; }}
                if (!inner) return null;
                doc = inner;
            }}
            return {{ doc, ox, oy }};
        }})()"#
    )
}

#[cfg(feature = "browser")]
mod frames_impl {
    use super::*;
    use chromiumoxide::cdp::browser_protocol::input::{
        DispatchMouseEventParams, DispatchMouseEventType, MouseButton,
    };
    use chromiumoxide::cdp::browser_protocol::page::CreateIsolatedWorldParams;
    use chromiumoxide::cdp::browser_protocol::target::GetTargetsParams;
    use chromiumoxide::cdp::js_protocol::runtime::EvaluateParams;
    use std::time::{Duration, Instant};

    fn page_err(message: impl Into<String>) -> ProbarError {
        ProbarError::PageError {
            message: message.into(),
        }
    }

    /// Fluent Playwright-style frame locator (`page.frame_locator("#f").locator("button").click()`).
    pub struct FrameLocator<'a> {
        page: &'a Page,
        frame_chain: Vec<String>,
    }

    /// Element locator scoped inside a [`FrameLocator`] chain.
    pub struct FrameElementLocator<'a> {
        page: &'a Page,
        frame_chain: Vec<String>,
        selector: String,
    }

    impl<'a> FrameLocator<'a> {
        /// Chain into a nested iframe inside this frame.
        #[must_use]
        pub fn frame_locator(&self, nested_iframe_css: impl Into<String>) -> Self {
            let mut next = self.frame_chain.clone();
            next.push(nested_iframe_css.into());
            Self {
                page: self.page,
                frame_chain: next,
            }
        }

        /// Locate an element by CSS selector inside this frame.
        #[must_use]
        pub fn locator(&self, css: impl Into<String>) -> FrameElementLocator<'a> {
            FrameElementLocator {
                page: self.page,
                frame_chain: self.frame_chain.clone(),
                selector: css.into(),
            }
        }
    }

    impl FrameElementLocator<'_> {
        /// Count matching elements inside the target frame.
        pub async fn count(&self) -> ProbarResult<usize> {
            let chain_js = build_frame_chain_js(&self.frame_chain);
            let sel_json = serde_json::to_string(&self.selector)
                .map_err(|e| page_err(format!("serialize selector: {e}")))?;
            let script = format!(
                r#"(() => {{
                    const ctx = {chain_js};
                    if (!ctx) return 0;
                    return ctx.doc.querySelectorAll({sel_json}).length;
                }})()"#
            );
            let v: u64 = self.page.eval_wasm(&script).await?;
            usize::try_from(v).map_err(|e| page_err(format!("count overflow: {e}")))
        }

        /// Return `textContent` of the first matching element inside the target frame.
        pub async fn text_content(&self) -> ProbarResult<Option<String>> {
            #[derive(Deserialize)]
            struct Boxed {
                v: Option<String>,
            }
            let chain_js = build_frame_chain_js(&self.frame_chain);
            let sel_json = serde_json::to_string(&self.selector)
                .map_err(|e| page_err(format!("serialize selector: {e}")))?;
            let script = format!(
                r#"(() => {{
                    const ctx = {chain_js};
                    if (!ctx) return {{ v: null }};
                    const el = ctx.doc.querySelector({sel_json});
                    return {{ v: el ? (el.textContent ?? '') : null }};
                }})()"#
            );
            let b: Boxed = self.page.eval_wasm(&script).await?;
            Ok(b.v)
        }

        /// Return true if the first matching element inside the frame is visible.
        pub async fn is_visible(&self) -> ProbarResult<bool> {
            let chain_js = build_frame_chain_js(&self.frame_chain);
            let sel_json = serde_json::to_string(&self.selector)
                .map_err(|e| page_err(format!("serialize selector: {e}")))?;
            let script = format!(
                r#"(() => {{
                    const ctx = {chain_js};
                    if (!ctx) return false;
                    const el = ctx.doc.querySelector({sel_json});
                    if (!el) return false;
                    const cs = ctx.doc.defaultView.getComputedStyle(el);
                    if (cs.display === 'none' || cs.visibility === 'hidden' || parseFloat(cs.opacity) === 0) return false;
                    const r = el.getBoundingClientRect();
                    return r.width > 0 && r.height > 0;
                }})()"#
            );
            self.page.eval_wasm(&script).await
        }

        /// Scroll the element into view inside its frame and dispatch a trusted CDP mouse click
        /// at its accumulated top-level viewport coordinates.
        pub async fn click(&self) -> ProbarResult<()> {
            #[derive(Deserialize)]
            struct Pt {
                ok: bool,
                x: f64,
                y: f64,
                reason: String,
            }
            let chain_js = build_frame_chain_js(&self.frame_chain);
            let sel_json = serde_json::to_string(&self.selector)
                .map_err(|e| page_err(format!("serialize selector: {e}")))?;
            let script = format!(
                r#"(() => {{
                    const ctx = {chain_js};
                    if (!ctx) return {{ ok: false, x: 0, y: 0, reason: 'frame not found' }};
                    const el = ctx.doc.querySelector({sel_json});
                    if (!el) return {{ ok: false, x: 0, y: 0, reason: 'element not found in frame' }};
                    el.scrollIntoView({{ block: 'center', inline: 'center' }});
                    const r = el.getBoundingClientRect();
                    if (r.width === 0 || r.height === 0) {{
                        return {{ ok: false, x: 0, y: 0, reason: 'element has zero size' }};
                    }}
                    return {{
                        ok: true,
                        x: ctx.ox + r.left + r.width / 2,
                        y: ctx.oy + r.top + r.height / 2,
                        reason: ''
                    }};
                }})()"#
            );
            let pt: Pt = self.page.eval_wasm(&script).await?;
            if !pt.ok {
                return Err(page_err(format!(
                    "frame_locator({:?}).locator({:?}).click failed: {}",
                    self.frame_chain, self.selector, pt.reason
                )));
            }
            let inner = self
                .page
                .cdp_page()
                .await
                .ok_or_else(|| page_err("No CDP page connected for frame click"))?;
            let moved = DispatchMouseEventParams::builder()
                .r#type(DispatchMouseEventType::MouseMoved)
                .x(pt.x)
                .y(pt.y)
                .build()
                .map_err(|e| page_err(format!("mouse move build: {e}")))?;
            inner
                .execute(moved)
                .await
                .map_err(|e| page_err(format!("mouse move: {e}")))?;
            let pressed = DispatchMouseEventParams::builder()
                .r#type(DispatchMouseEventType::MousePressed)
                .x(pt.x)
                .y(pt.y)
                .button(MouseButton::Left)
                .click_count(1)
                .build()
                .map_err(|e| page_err(format!("mouse down build: {e}")))?;
            inner
                .execute(pressed)
                .await
                .map_err(|e| page_err(format!("mouse down: {e}")))?;
            let released = DispatchMouseEventParams::builder()
                .r#type(DispatchMouseEventType::MouseReleased)
                .x(pt.x)
                .y(pt.y)
                .button(MouseButton::Left)
                .click_count(1)
                .build()
                .map_err(|e| page_err(format!("mouse up build: {e}")))?;
            inner
                .execute(released)
                .await
                .map_err(|e| page_err(format!("mouse up: {e}")))?;
            Ok(())
        }

        /// Fill an input or textarea inside the target frame and dispatch `input` + `change`.
        pub async fn fill(&self, value: &str) -> ProbarResult<()> {
            let chain_js = build_frame_chain_js(&self.frame_chain);
            let sel_json = serde_json::to_string(&self.selector)
                .map_err(|e| page_err(format!("serialize selector: {e}")))?;
            let val_json = serde_json::to_string(value)
                .map_err(|e| page_err(format!("serialize value: {e}")))?;
            let script = format!(
                r#"(() => {{
                    const ctx = {chain_js};
                    if (!ctx) return false;
                    const el = ctx.doc.querySelector({sel_json});
                    if (!el) return false;
                    el.focus();
                    const win = ctx.doc.defaultView;
                    const proto = el.tagName === 'TEXTAREA'
                        ? win.HTMLTextAreaElement.prototype
                        : win.HTMLInputElement.prototype;
                    const desc = Object.getOwnPropertyDescriptor(proto, 'value');
                    if (desc && desc.set) desc.set.call(el, {val_json});
                    else el.value = {val_json};
                    el.dispatchEvent(new win.Event('input', {{ bubbles: true }}));
                    el.dispatchEvent(new win.Event('change', {{ bubbles: true }}));
                    return true;
                }})()"#
            );
            let ok: bool = self.page.eval_wasm(&script).await?;
            if !ok {
                return Err(page_err(format!(
                    "frame_locator({:?}).locator({:?}).fill failed: target not found",
                    self.frame_chain, self.selector
                )));
            }
            Ok(())
        }

        /// Web-first polling assertion: wait until the frame element's text contains `expected`.
        pub async fn expect_text(&self, expected: &str, timeout_ms: u64) -> ProbarResult<()> {
            let deadline = Instant::now() + Duration::from_millis(timeout_ms);
            let mut last_err: Option<String> = None;
            loop {
                match self.text_content().await {
                    Ok(Some(txt)) if txt.contains(expected) => return Ok(()),
                    Ok(_) => {}
                    Err(e) => last_err = Some(e.to_string()),
                }
                if Instant::now() >= deadline {
                    let last = self.text_content().await.ok().flatten();
                    return Err(ProbarError::AssertionError {
                        message: format!(
                            "frame_locator({:?}).locator({:?}) expected text containing {expected:?}, got {last:?} (last_err={last_err:?})",
                            self.frame_chain, self.selector
                        ),
                    });
                }
                tokio::time::sleep(Duration::from_millis(25)).await;
            }
        }

        /// Web-first polling assertion: wait until the frame element is visible.
        pub async fn expect_visible(&self, timeout_ms: u64) -> ProbarResult<()> {
            let deadline = Instant::now() + Duration::from_millis(timeout_ms);
            let mut last_err: Option<String> = None;
            loop {
                match self.is_visible().await {
                    Ok(true) => return Ok(()),
                    Ok(false) => {}
                    Err(e) => last_err = Some(e.to_string()),
                }
                if Instant::now() >= deadline {
                    return Err(ProbarError::AssertionError {
                        message: format!(
                            "frame_locator({:?}).locator({:?}) was not visible within {timeout_ms}ms (last_err={last_err:?})",
                            self.frame_chain, self.selector
                        ),
                    });
                }
                tokio::time::sleep(Duration::from_millis(25)).await;
            }
        }
    }

    impl Page {
        /// Create a fluent Playwright-style [`FrameLocator`] targeting an `<iframe>` CSS selector.
        #[must_use]
        pub fn frame_locator(&self, iframe_selector: impl Into<String>) -> FrameLocator<'_> {
            FrameLocator {
                page: self,
                frame_chain: vec![iframe_selector.into()],
            }
        }

        /// List all frames in the page's CDP frame tree (main frame + same-origin & child frames).
        pub async fn list_frames(&self) -> ProbarResult<Vec<FrameInfo>> {
            let inner = self
                .cdp_page()
                .await
                .ok_or_else(|| page_err("No CDP page connected for list_frames"))?;
            let main_id = inner.mainframe().await.ok().flatten();
            let ids = inner
                .frames()
                .await
                .map_err(|e| page_err(format!("frames(): {e}")))?;
            let mut out = Vec::with_capacity(ids.len());
            for fid in ids {
                let name = inner.frame_name(fid.clone()).await.ok().flatten();
                let url = inner.frame_url(fid.clone()).await.ok().flatten();
                let parent = inner.frame_parent(fid.clone()).await.ok().flatten();
                let is_main = main_id.as_ref().is_some_and(|m| m.as_ref() == fid.as_ref());
                out.push(FrameInfo {
                    frame_id: fid.as_ref().to_string(),
                    name,
                    url,
                    parent_id: parent.map(|p| p.as_ref().to_string()),
                    is_main,
                });
            }
            Ok(out)
        }

        /// List all Chromium CDP targets via `Target.getTargets`, including Out-Of-Process
        /// Cross-Origin Iframes (`target_type == "iframe"`), pages, and service workers.
        pub async fn list_targets(&self) -> ProbarResult<Vec<TargetSummary>> {
            let inner = self
                .cdp_page()
                .await
                .ok_or_else(|| page_err("No CDP page connected for list_targets"))?;
            let res = inner
                .execute(GetTargetsParams::default())
                .await
                .map_err(|e| page_err(format!("Target.getTargets: {e}")))?;
            Ok(res
                .result
                .target_infos
                .into_iter()
                .map(|t| TargetSummary {
                    target_id: t.target_id.as_ref().to_string(),
                    target_type: t.r#type,
                    title: t.title,
                    url: t.url,
                    attached: t.attached,
                })
                .collect())
        }

        /// Evaluate JavaScript inside a frame matched by URL substring using CDP
        /// `Page.createIsolatedWorld` + `Runtime.evaluate`, bypassing same-origin JS restrictions
        /// for frames attached to this page session.
        pub async fn eval_in_frame_by_url(
            &self,
            url_substring: &str,
            expression: &str,
        ) -> ProbarResult<serde_json::Value> {
            let inner = self
                .cdp_page()
                .await
                .ok_or_else(|| page_err("No CDP page connected for eval_in_frame_by_url"))?;
            let ids = inner
                .frames()
                .await
                .map_err(|e| page_err(format!("frames(): {e}")))?;
            let mut target_frame = None;
            for fid in ids {
                if let Some(u) = inner.frame_url(fid.clone()).await.ok().flatten() {
                    if u.contains(url_substring) {
                        target_frame = Some(fid);
                        break;
                    }
                }
            }
            let fid = target_frame
                .ok_or_else(|| page_err(format!("no frame matching url {url_substring:?}")))?;
            let world = inner
                .execute(
                    CreateIsolatedWorldParams::builder()
                        .frame_id(fid)
                        .world_name("probar_frame_eval")
                        .grant_univeral_access(true)
                        .build()
                        .map_err(|e| page_err(format!("CreateIsolatedWorld build: {e}")))?,
                )
                .await
                .map_err(|e| page_err(format!("CreateIsolatedWorld: {e}")))?;
            let eval = inner
                .execute(
                    EvaluateParams::builder()
                        .expression(expression)
                        .context_id(world.result.execution_context_id)
                        .return_by_value(true)
                        .await_promise(true)
                        .build()
                        .map_err(|e| page_err(format!("Evaluate build: {e}")))?,
                )
                .await
                .map_err(|e| page_err(format!("Runtime.evaluate in frame: {e}")))?;
            if let Some(exc) = eval.result.exception_details {
                return Err(page_err(format!("frame eval exception: {}", exc.text)));
            }
            Ok(eval.result.result.value.unwrap_or(serde_json::Value::Null))
        }
    }
}

#[cfg(feature = "browser")]
pub use frames_impl::{FrameElementLocator, FrameLocator};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_chain_js_serializes_nested_selectors() {
        let js = build_frame_chain_js(&["#outer".into(), "iframe.inner".into()]);
        assert!(js.contains("\"#outer\""));
        assert!(js.contains("\"iframe.inner\""));
        assert!(js.contains("contentDocument"));
    }

    #[test]
    fn frame_and_target_types_roundtrip_json() {
        let f = FrameInfo {
            frame_id: "F1".into(),
            name: Some("child".into()),
            url: Some("http://127.0.0.1/child".into()),
            parent_id: Some("F0".into()),
            is_main: false,
        };
        let t = TargetSummary {
            target_id: "T1".into(),
            target_type: "iframe".into(),
            title: "OOIF".into(),
            url: "http://localhost/ooif".into(),
            attached: false,
        };
        assert_eq!(
            serde_json::from_str::<FrameInfo>(&serde_json::to_string(&f).unwrap()).unwrap(),
            f
        );
        assert_eq!(
            serde_json::from_str::<TargetSummary>(&serde_json::to_string(&t).unwrap()).unwrap(),
            t
        );
    }
}
