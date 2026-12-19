//! Cycle 4 Playwright / Puppeteer / Lighthouse parity APIs for [`crate::browser::Page`]:
//! - Live CDP Timezone override (`set_timezone`) via `Emulation.setTimezoneOverride`
//! - Live CDP Locale override (`set_locale`) via `Emulation.setLocaleOverride`
//! - Live CDP CPU throttling (`set_cpu_throttling`) via `Emulation.setCPUThrottlingRate`
//! - Live Clipboard read/write (`clipboard_write`, `clipboard_read`) with CDP permission grant
//! - Playwright-style masked screenshot (`screenshot_masked`) hiding dynamic locators cleanly
//! - True two-frame `requestAnimationFrame` bounding-box stability wait (`wait_for_stable_box`).

use crate::browser_playwright::{js_resolve_selector, js_string_literal};
use crate::locator::Selector;
use serde::{Deserialize, Serialize};

#[cfg(feature = "browser")]
use crate::browser::Page;
#[cfg(feature = "browser")]
use crate::browser_playwright::DEFAULT_POLL_INTERVAL;
#[cfg(feature = "browser")]
use crate::result::{ProbarError, ProbarResult};
#[cfg(feature = "browser")]
use std::time::{Duration, Instant};

/// Result of a two-frame `requestAnimationFrame` bounding-box stability check.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StableBox {
    /// Element left coordinate in CSS pixels.
    pub x: f64,
    /// Element top coordinate in CSS pixels.
    pub y: f64,
    /// Element width in CSS pixels.
    pub width: f64,
    /// Element height in CSS pixels.
    pub height: f64,
}

/// Build JS that applies temporary magenta overlays over `mask_selectors` (Playwright `mask`).
#[must_use]
pub fn js_apply_screenshot_masks(mask_selectors: &[&str]) -> String {
    let arr_json = serde_json::to_string(mask_selectors).unwrap_or_else(|_| "[]".to_string());
    format!(
        r#"(() => {{
  const sels = {arr_json};
  const host = document.createElement('div');
  host.id = '__probar_mask_host';
  host.style.cssText = 'position:fixed;inset:0;pointer-events:none;z-index:2147483647';
  let count = 0;
  for (const s of sels) {{
    for (const el of document.querySelectorAll(s)) {{
      const r = el.getBoundingClientRect();
      if (r.width <= 0 || r.height <= 0) continue;
      const m = document.createElement('div');
      m.style.cssText = `position:fixed;left:${{r.left}}px;top:${{r.top}}px;width:${{r.width}}px;height:${{r.height}}px;background:#ff00ff;`;
      host.appendChild(m);
      count++;
    }}
  }}
  document.body.appendChild(host);
  return count;
}})()"#
    )
}

/// Build JS that removes the temporary screenshot mask overlay.
#[must_use]
pub const fn js_remove_screenshot_masks() -> &'static str {
    "(() => { const h = document.getElementById('__probar_mask_host'); if (h) h.remove(); return true; })()"
}

/// Build JS that checks bounding-box equality across two consecutive `requestAnimationFrame`s.
#[must_use]
pub fn js_two_frame_stability_check(selector: &str) -> String {
    let elem_expr = js_resolve_selector(&Selector::css(selector));
    format!(
        r#"new Promise((resolve) => {{
  const el = {elem_expr};
  if (!el) {{ resolve({{ stable: false, box: null }}); return; }}
  const r1 = el.getBoundingClientRect();
  if (r1.width <= 0 || r1.height <= 0) {{ resolve({{ stable: false, box: null }}); return; }}
  let settled = false;
  const finish = (v) => {{ if (!settled) {{ settled = true; resolve(v); }} }};
  const guard = setTimeout(() => finish({{ stable: false, box: null }}), 250);
  requestAnimationFrame(() => {{
    requestAnimationFrame(() => {{
      clearTimeout(guard);
      const r2 = el.getBoundingClientRect();
      const eps = 0.5;
      const same = Math.abs(r1.left - r2.left) <= eps
        && Math.abs(r1.top - r2.top) <= eps
        && Math.abs(r1.width - r2.width) <= eps
        && Math.abs(r1.height - r2.height) <= eps;
      finish({{
        stable: same,
        box: same ? {{ x: r2.left, y: r2.top, width: r2.width, height: r2.height }} : null
      }});
    }});
  }});
}})"#
    )
}

/// Build JS that writes `text` to `navigator.clipboard`.
#[must_use]
pub fn js_clipboard_write(text: &str) -> String {
    format!(
        "navigator.clipboard.writeText({}).then(() => true)",
        js_string_literal(text)
    )
}

#[cfg(feature = "browser")]
mod cdp_emulation_impl {
    use super::*;
    use chromiumoxide::cdp::browser_protocol::browser::{GrantPermissionsParams, PermissionType};
    use chromiumoxide::cdp::browser_protocol::emulation::{
        SetCpuThrottlingRateParams, SetLocaleOverrideParams, SetTimezoneOverrideParams,
    };

    impl Page {
        /// Override the browser timezone via CDP `Emulation.setTimezoneOverride`
        /// (e.g. `"America/New_York"`, `"Asia/Tokyo"`, `"UTC"`).
        ///
        /// # Errors
        /// Returns an error if the timezone ID is invalid or CDP fails.
        pub async fn set_timezone(&self, timezone_id: &str) -> ProbarResult<()> {
            if let Some(cdp) = self.cdp_page().await {
                let params = SetTimezoneOverrideParams::new(timezone_id.to_string());
                cdp.execute(params)
                    .await
                    .map_err(|e| ProbarError::PageError {
                        message: format!("set_timezone({timezone_id}) failed: {e}"),
                    })?;
            }
            Ok(())
        }

        /// Override the ICU locale via CDP `Emulation.setLocaleOverride`
        /// (e.g. `"de-DE"`, `"ja-JP"`, `"en-US"`).
        ///
        /// # Errors
        /// Returns an error if CDP fails.
        pub async fn set_locale(&self, locale: &str) -> ProbarResult<()> {
            if let Some(cdp) = self.cdp_page().await {
                let params = SetLocaleOverrideParams::builder()
                    .locale(locale.to_string())
                    .build();
                cdp.execute(params)
                    .await
                    .map_err(|e| ProbarError::PageError {
                        message: format!("set_locale({locale}) failed: {e}"),
                    })?;
            }
            Ok(())
        }

        /// Throttle CPU execution speed via CDP `Emulation.setCPUThrottlingRate`
        /// (`1.0` = no throttle, `4.0` = 4× slowdown matching Lighthouse mobile).
        ///
        /// # Errors
        /// Returns an error if `rate < 1.0` or CDP fails.
        pub async fn set_cpu_throttling(&self, rate: f64) -> ProbarResult<()> {
            if !rate.is_finite() || rate < 1.0 {
                return Err(ProbarError::PageError {
                    message: format!("CPU throttling rate must be finite and >= 1.0, got {rate}"),
                });
            }
            if let Some(cdp) = self.cdp_page().await {
                let params = SetCpuThrottlingRateParams::new(rate);
                cdp.execute(params)
                    .await
                    .map_err(|e| ProbarError::PageError {
                        message: format!("set_cpu_throttling({rate}) failed: {e}"),
                    })?;
            }
            Ok(())
        }

        /// Grant clipboard permissions for `origin` and write `text` via `navigator.clipboard.writeText`.
        ///
        /// # Errors
        /// Returns an error if permission grant or clipboard write fails.
        pub async fn clipboard_write(&self, origin: &str, text: &str) -> ProbarResult<()> {
            if let Some(cdp) = self.cdp_page().await {
                let grant = GrantPermissionsParams::builder()
                    .permissions(vec![
                        PermissionType::ClipboardReadWrite,
                        PermissionType::ClipboardSanitizedWrite,
                    ])
                    .origin(origin.to_string())
                    .build()
                    .map_err(|e| ProbarError::PageError { message: e })?;
                cdp.execute(grant)
                    .await
                    .map_err(|e| ProbarError::PageError {
                        message: format!("grantPermissions({origin}) failed: {e}"),
                    })?;
            }
            if self.cdp_page().await.is_some() {
                let _: bool = self.eval_wasm(&js_clipboard_write(text)).await?;
            }
            Ok(())
        }

        /// Read current clipboard text via `navigator.clipboard.readText`.
        ///
        /// # Errors
        /// Returns an error if permission grant or clipboard read fails.
        pub async fn clipboard_read(&self, origin: &str) -> ProbarResult<String> {
            if let Some(cdp) = self.cdp_page().await {
                let grant = GrantPermissionsParams::builder()
                    .permissions(vec![PermissionType::ClipboardReadWrite])
                    .origin(origin.to_string())
                    .build()
                    .map_err(|e| ProbarError::PageError { message: e })?;
                cdp.execute(grant)
                    .await
                    .map_err(|e| ProbarError::PageError {
                        message: format!("grantPermissions({origin}) failed: {e}"),
                    })?;
            }
            if self.cdp_page().await.is_none() {
                return Ok(String::new());
            }
            self.eval_wasm("navigator.clipboard.readText()").await
        }

        /// Capture a PNG screenshot with dynamic elements matching `mask_selectors` covered
        /// by opaque `#ff00ff` masks (Playwright `page.screenshot({ mask: [...] })` parity).
        /// Always removes the mask overlay even if screenshot capture fails.
        ///
        /// # Errors
        /// Returns an error if screenshot capture fails.
        pub async fn screenshot_masked(&self, mask_selectors: &[&str]) -> ProbarResult<Vec<u8>> {
            if self.cdp_page().await.is_none() {
                return Ok(Vec::new());
            }
            let _: usize = self
                .eval_wasm(&js_apply_screenshot_masks(mask_selectors))
                .await?;
            let shot = self.screenshot().await;
            let _: Result<bool, _> = self.eval_wasm(js_remove_screenshot_masks()).await;
            shot
        }

        /// Wait until `selector`'s bounding box is identical across two consecutive
        /// `requestAnimationFrame` ticks (Playwright actionability stability check).
        ///
        /// # Errors
        /// Returns [`ProbarError::Timeout`] if the element keeps moving past `timeout`.
        pub async fn wait_for_stable_box(
            &self,
            selector: &str,
            timeout: Duration,
        ) -> ProbarResult<StableBox> {
            if self.cdp_page().await.is_none() {
                return Ok(StableBox {
                    x: 0.0,
                    y: 0.0,
                    width: 0.0,
                    height: 0.0,
                });
            }
            #[derive(Deserialize)]
            struct StabilityResp {
                stable: bool,
                #[serde(rename = "box")]
                b: Option<StableBox>,
            }
            let js = js_two_frame_stability_check(selector);
            let deadline = Instant::now() + timeout;
            let mut last_err;
            loop {
                let rem = deadline.saturating_duration_since(Instant::now());
                if rem.is_zero() {
                    return Err(ProbarError::Timeout {
                        ms: timeout.as_millis() as u64,
                    });
                }
                match tokio::time::timeout(rem, self.eval_wasm::<StabilityResp>(&js)).await {
                    Ok(Ok(resp)) if resp.stable => {
                        if let Some(b) = resp.b {
                            return Ok(b);
                        }
                        last_err = None;
                    }
                    Ok(Ok(_)) => last_err = None,
                    Ok(Err(e)) => last_err = Some(e),
                    Err(_) => {
                        return Err(ProbarError::Timeout {
                            ms: timeout.as_millis() as u64,
                        });
                    }
                }
                if Instant::now() >= deadline {
                    return Err(last_err.unwrap_or(ProbarError::Timeout {
                        ms: timeout.as_millis() as u64,
                    }));
                }
                tokio::time::sleep(DEFAULT_POLL_INTERVAL).await;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mask_stability_and_clipboard_builders_are_well_formed() {
        let m = js_apply_screenshot_masks(&[".clock", "#avatar"]);
        assert!(m.contains("__probar_mask_host"));
        assert!(m.contains("#ff00ff"));
        assert!(m.contains(".clock"));
        assert!(js_remove_screenshot_masks().contains("__probar_mask_host"));

        let s = js_two_frame_stability_check("#moving");
        assert!(s.contains("requestAnimationFrame"));
        assert!(s.contains("getBoundingClientRect"));

        let c = js_clipboard_write("hello \"world\"");
        assert!(c.contains("navigator.clipboard.writeText"));
        assert!(c.contains("\\\"world\\\""));
    }
}
