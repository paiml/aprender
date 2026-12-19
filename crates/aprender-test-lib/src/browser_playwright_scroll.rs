//! Wave 25 (Fable52 Wave 30 hardened): Scroll-Into-View (`scroll_into_view_if_needed`),
//! Viewport Visibility (`is_element_in_viewport`), Deterministic Scroll (`scroll_to_position`),
//! Clear-and-Type Input (`select_all_and_type`), and Full-Page Screenshot (`capture_full_page_png`).

#[cfg(feature = "browser")]
use crate::browser::Page;
#[cfg(feature = "browser")]
use crate::browser_playwright_dom::DomBoundingBox;
#[cfg(feature = "browser")]
use crate::result::{ProbarError, ProbarResult};

/// Validate that a PNG byte buffer starts with the 8-byte PNG magic signature.
#[must_use]
pub fn is_valid_png_bytes(bytes: &[u8]) -> bool {
    bytes.len() >= 8 && &bytes[..8] == b"\x89PNG\r\n\x1a\n"
}

#[cfg(feature = "browser")]
mod scroll_impl {
    use super::*;
    use base64::Engine;
    use chromiumoxide::cdp::browser_protocol::page::{
        CaptureScreenshotFormat, CaptureScreenshotParams,
    };
    use serde::Deserialize;
    use std::time::Duration;

    #[derive(Deserialize)]
    struct RawSelectTypeResult {
        found: bool,
        value: String,
    }

    fn page_err(message: impl Into<String>) -> ProbarError {
        ProbarError::PageError {
            message: message.into(),
        }
    }

    impl Page {
        /// Scroll the visible element matching `selector` into the viewport if not already
        /// visible, and return its post-scroll [`DomBoundingBox`].
        pub async fn scroll_into_view_if_needed(
            &self,
            selector: &str,
        ) -> ProbarResult<DomBoundingBox> {
            let sel_json = serde_json::to_string(selector)
                .map_err(|e| page_err(format!("scroll_into_view_if_needed encode: {e}")))?;
            let js = format!(
                r#"(() => {{
  const el = document.querySelector({sel_json});
  if (!el) return "";
  const st = window.getComputedStyle(el);
  if (st.display === "none" || st.visibility === "hidden") return "__HIDDEN__";
  const r0 = el.getBoundingClientRect();
  const inView = r0.width > 0 && r0.height > 0 && r0.top >= 0 && r0.left >= 0
    && r0.bottom <= window.innerHeight && r0.right <= window.innerWidth;
  if (!inView) el.scrollIntoView({{ block: "center", inline: "nearest", behavior: "instant" }});
  const r = el.getBoundingClientRect();
  return JSON.stringify({{ x: r.x, y: r.y, width: r.width, height: r.height }});
}})()"#
            );
            let raw: String = self.eval_wasm(&js).await?;
            if raw.is_empty() {
                return Err(page_err(format!(
                    "scroll_into_view_if_needed: selector {selector:?} not found"
                )));
            }
            if raw == "__HIDDEN__" {
                return Err(page_err(format!(
                    "scroll_into_view_if_needed: selector {selector:?} is hidden"
                )));
            }
            serde_json::from_str(&raw)
                .map_err(|e| page_err(format!("scroll_into_view_if_needed parse: {e}")))
        }

        /// Check whether the visible element matching `selector` currently intersects the viewport.
        pub async fn is_element_in_viewport(&self, selector: &str) -> ProbarResult<bool> {
            let sel_json = serde_json::to_string(selector)
                .map_err(|e| page_err(format!("is_element_in_viewport encode: {e}")))?;
            let js = format!(
                r#"(() => {{
  const el = document.querySelector({sel_json});
  if (!el) return false;
  const st = window.getComputedStyle(el);
  if (st.display === "none" || st.visibility === "hidden") return false;
  const r = el.getBoundingClientRect();
  return r.width > 0 && r.height > 0 && r.bottom > 0 && r.right > 0
    && r.top < window.innerHeight && r.left < window.innerWidth;
}})()"#
            );
            self.eval_wasm(&js).await
        }

        /// Scroll the window instantly to `(x, y)` CSS pixels and return the actual `(scrollX, scrollY)`.
        pub async fn scroll_to_position(&self, x: f64, y: f64) -> ProbarResult<(f64, f64)> {
            if !x.is_finite() || !y.is_finite() {
                return Err(page_err("scroll_to_position coordinates must be finite"));
            }
            let js = format!(
                r#"(() => {{ window.scrollTo({{ left: {x}, top: {y}, behavior: "instant" }}); return JSON.stringify([window.scrollX, window.scrollY]); }})()"#
            );
            let raw: String = self.eval_wasm(&js).await?;
            let pair: [f64; 2] = serde_json::from_str(&raw)
                .map_err(|e| page_err(format!("scroll_to_position parse: {e}")))?;
            Ok((pair[0], pair[1]))
        }

        /// Focus an `<input>` or `<textarea>`, replace its entire value with `text` (using the
        /// native prototype setter when available for controlled frameworks), dispatch
        /// `input` + `change` events, and return the resulting `.value`.
        pub async fn select_all_and_type(
            &self,
            selector: &str,
            text: &str,
        ) -> ProbarResult<String> {
            let sel_json = serde_json::to_string(selector)
                .map_err(|e| page_err(format!("select_all_and_type selector encode: {e}")))?;
            let text_json = serde_json::to_string(text)
                .map_err(|e| page_err(format!("select_all_and_type text encode: {e}")))?;
            let js = format!(
                r#"(() => {{
  const el = document.querySelector({sel_json});
  if (!el) return JSON.stringify({{ found: false, value: "" }});
  el.focus();
  if (typeof el.select === "function") el.select();
  const proto = el instanceof HTMLTextAreaElement
    ? HTMLTextAreaElement.prototype
    : (el instanceof HTMLInputElement ? HTMLInputElement.prototype : null);
  const desc = proto ? Object.getOwnPropertyDescriptor(proto, "value") : null;
  if (desc && typeof desc.set === "function") {{ desc.set.call(el, {text_json}); }}
  else {{ el.value = {text_json}; }}
  el.dispatchEvent(new Event("input", {{ bubbles: true }}));
  el.dispatchEvent(new Event("change", {{ bubbles: true }}));
  return JSON.stringify({{ found: true, value: String(el.value ?? "") }});
}})()"#
            );
            let raw: String = self.eval_wasm(&js).await?;
            let parsed: RawSelectTypeResult = serde_json::from_str(&raw)
                .map_err(|e| page_err(format!("select_all_and_type parse: {e}")))?;
            if !parsed.found {
                return Err(page_err(format!(
                    "select_all_and_type: selector {selector:?} not found"
                )));
            }
            Ok(parsed.value)
        }

        /// Capture a full-page PNG screenshot beyond the current viewport (`captureBeyondViewport: true`)
        /// with a 30-second timeout guard.
        pub async fn capture_full_page_png(&self) -> ProbarResult<Vec<u8>> {
            let cdp = self
                .cdp_page()
                .await
                .ok_or_else(|| page_err("capture_full_page_png: no CDP page connected"))?;
            let params = CaptureScreenshotParams::builder()
                .format(CaptureScreenshotFormat::Png)
                .capture_beyond_viewport(true)
                .build();
            let resp = tokio::time::timeout(Duration::from_secs(30), cdp.execute(params))
                .await
                .map_err(|_| page_err("capture_full_page_png: timed out after 30s"))?
                .map_err(|e| page_err(format!("capture_full_page_png CDP failed: {e}")))?;
            let bytes = base64::engine::general_purpose::STANDARD
                .decode::<&str>(resp.result.data.as_ref())
                .map_err(|e| page_err(format!("capture_full_page_png base64 decode: {e}")))?;
            if !is_valid_png_bytes(&bytes) {
                return Err(page_err(
                    "capture_full_page_png returned non-PNG payload".to_string(),
                ));
            }
            Ok(bytes)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_is_valid_png_bytes_magic_check() {
        assert!(is_valid_png_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"));
        assert!(!is_valid_png_bytes(b"GIF89a"));
        assert!(!is_valid_png_bytes(b""));
    }
}
