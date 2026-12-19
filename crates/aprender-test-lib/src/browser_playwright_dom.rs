//! Wave 20: Live CDP File Input Uploads (`set_file_input_files`),
//! Element Bounding Box (`element_bounding_box`), Mobile/High-DPR Device
//! Metrics Emulation (`emulate_device_metrics`, `DeviceMetricsPreset`),
//! TLS Ignore Errors (`set_ignore_certificate_errors`), Selector State
//! Waiting (`wait_for_selector_state`), and Computed CSS Inspection
//! (`computed_style_property`) — crossing 100/100 live E2E suites.

use crate::result::{ProbarError, ProbarResult};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::time::{Duration, Instant};

#[cfg(feature = "browser")]
use crate::browser::Page;

/// Element bounding box in CSS pixels (Playwright `locator.boundingBox()` parity).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DomBoundingBox {
    /// Left offset relative to viewport in CSS pixels.
    pub x: f64,
    /// Top offset relative to viewport in CSS pixels.
    pub y: f64,
    /// Element width in CSS pixels.
    pub width: f64,
    /// Element height in CSS pixels.
    pub height: f64,
}

/// Mobile / high-DPR device metrics preset for CDP `Emulation.setDeviceMetricsOverride`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeviceMetricsPreset {
    /// Viewport width in CSS pixels.
    pub width: i64,
    /// Viewport height in CSS pixels.
    pub height: i64,
    /// Device pixel ratio (`1.0`, `2.0`, `3.0`).
    pub device_scale_factor: f64,
    /// Whether to emulate a mobile device (`meta viewport`, touch layout).
    pub mobile: bool,
}

impl DeviceMetricsPreset {
    /// iPhone 15 Pro (`393x852`, `3x` DPR, mobile).
    #[must_use]
    pub const fn iphone_15_pro() -> Self {
        Self {
            width: 393,
            height: 852,
            device_scale_factor: 3.0,
            mobile: true,
        }
    }

    /// Google Pixel 8 (`412x915`, `2.625x` DPR, mobile).
    #[must_use]
    pub const fn pixel_8() -> Self {
        Self {
            width: 412,
            height: 915,
            device_scale_factor: 2.625,
            mobile: true,
        }
    }

    /// Desktop 4K display (`1920x1080`, `2x` DPR, desktop).
    #[must_use]
    pub const fn desktop_4k() -> Self {
        Self {
            width: 1920,
            height: 1080,
            device_scale_factor: 2.0,
            mobile: false,
        }
    }
}

/// Target DOM state for [`Page::wait_for_selector_state`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SelectorWaitState {
    /// Element exists in DOM.
    Attached,
    /// Element is absent from DOM.
    Detached,
    /// Element exists and has non-zero layout box and visible styles.
    Visible,
    /// Element is absent or hidden (`display:none`, `visibility:hidden`, zero box).
    Hidden,
}

#[cfg(feature = "browser")]
mod dom_impl {
    use super::*;
    use chromiumoxide::cdp::browser_protocol::dom::{
        GetDocumentParams, QuerySelectorParams, SetFileInputFilesParams,
    };
    use chromiumoxide::cdp::browser_protocol::emulation::SetDeviceMetricsOverrideParams;
    use chromiumoxide::cdp::browser_protocol::security::SetIgnoreCertificateErrorsParams;

    fn page_err(message: impl Into<String>) -> ProbarError {
        ProbarError::PageError {
            message: message.into(),
        }
    }

    impl Page {
        /// Attach one or more local files to an `<input type="file">` element via CDP
        /// `DOM.setFileInputFiles` (Playwright `locator.setInputFiles()` parity).
        pub async fn set_file_input_files(
            &self,
            selector: &str,
            files: &[PathBuf],
        ) -> ProbarResult<()> {
            let mut canonical = Vec::with_capacity(files.len());
            for p in files {
                if !p.is_file() {
                    return Err(page_err(format!(
                        "set_file_input_files: file does not exist: {:?}",
                        p
                    )));
                }
                let abs = std::fs::canonicalize(p).map_err(|e| {
                    page_err(format!("set_file_input_files canonicalize {:?}: {e}", p))
                })?;
                let abs_str = abs
                    .to_str()
                    .ok_or_else(|| {
                        page_err(format!("set_file_input_files non-UTF-8 path: {:?}", abs))
                    })?
                    .to_owned();
                canonical.push(abs_str);
            }
            let inner = self
                .cdp_page()
                .await
                .ok_or_else(|| page_err("set_file_input_files requires live CDP page"))?;
            let doc = inner
                .execute(GetDocumentParams::builder().depth(0).build())
                .await
                .map_err(|e| page_err(format!("DOM.getDocument failed: {e}")))?;
            let q = inner
                .execute(QuerySelectorParams::new(doc.root.node_id, selector))
                .await
                .map_err(|e| page_err(format!("DOM.querySelector({selector:?}) failed: {e}")))?;
            if *q.node_id.inner() == 0 {
                return Err(page_err(format!(
                    "set_file_input_files: selector {selector:?} not found"
                )));
            }
            let params = SetFileInputFilesParams::builder()
                .files(canonical)
                .node_id(q.node_id)
                .build()
                .map_err(|e| page_err(format!("SetFileInputFilesParams build: {e}")))?;
            inner
                .execute(params)
                .await
                .map_err(|e| page_err(format!("DOM.setFileInputFiles failed: {e}")))?;
            Ok(())
        }

        /// Measure an element's layout bounding box in CSS pixels (`getBoundingClientRect`).
        pub async fn element_bounding_box(&self, selector: &str) -> ProbarResult<DomBoundingBox> {
            let sel_json = serde_json::to_string(selector)
                .map_err(|e| page_err(format!("element_bounding_box selector encode: {e}")))?;
            let js = format!(
                r#"(() => {{
  const el = document.querySelector({sel_json});
  if (!el) return "";
  const r = el.getBoundingClientRect();
  return JSON.stringify({{ x: r.x, y: r.y, width: r.width, height: r.height }});
}})()"#
            );
            let raw: String = self.eval_wasm(&js).await?;
            if raw.is_empty() {
                return Err(page_err(format!(
                    "element_bounding_box: selector {selector:?} not found"
                )));
            }
            serde_json::from_str(&raw)
                .map_err(|e| page_err(format!("element_bounding_box parse: {e}")))
        }

        /// Override viewport dimensions, device pixel ratio, and mobile layout via CDP
        /// `Emulation.setDeviceMetricsOverride`.
        pub async fn emulate_device_metrics(
            &self,
            preset: &DeviceMetricsPreset,
        ) -> ProbarResult<()> {
            if preset.width <= 0
                || preset.height <= 0
                || !preset.device_scale_factor.is_finite()
                || preset.device_scale_factor <= 0.0
            {
                return Err(page_err(
                    "DeviceMetricsPreset width/height/device_scale_factor must be positive finite values",
                ));
            }
            let inner = self
                .cdp_page()
                .await
                .ok_or_else(|| page_err("emulate_device_metrics requires live CDP page"))?;
            let params = SetDeviceMetricsOverrideParams::new(
                preset.width,
                preset.height,
                preset.device_scale_factor,
                preset.mobile,
            );
            inner
                .execute(params)
                .await
                .map_err(|e| page_err(format!("Emulation.setDeviceMetricsOverride failed: {e}")))?;
            Ok(())
        }

        /// Ignore or enforce TLS certificate errors via CDP `Security.setIgnoreCertificateErrors`
        /// (Playwright `ignoreHTTPSErrors` parity).
        pub async fn set_ignore_certificate_errors(&self, ignore: bool) -> ProbarResult<()> {
            let inner = self
                .cdp_page()
                .await
                .ok_or_else(|| page_err("set_ignore_certificate_errors requires live CDP page"))?;
            inner
                .execute(SetIgnoreCertificateErrorsParams::new(ignore))
                .await
                .map_err(|e| {
                    page_err(format!("Security.setIgnoreCertificateErrors failed: {e}"))
                })?;
            Ok(())
        }

        /// Wait until `selector` reaches `state` (`Attached`, `Detached`, `Visible`, `Hidden`)
        /// within `timeout_ms` (Playwright `page.waitForSelector(sel, { state })` parity).
        pub async fn wait_for_selector_state(
            &self,
            selector: &str,
            state: SelectorWaitState,
            timeout_ms: u64,
        ) -> ProbarResult<()> {
            let sel_json = serde_json::to_string(selector)
                .map_err(|e| page_err(format!("wait_for_selector_state selector encode: {e}")))?;
            let state_code = match state {
                SelectorWaitState::Attached => "attached",
                SelectorWaitState::Detached => "detached",
                SelectorWaitState::Visible => "visible",
                SelectorWaitState::Hidden => "hidden",
            };
            let js = format!(
                r#"(() => {{
  const el = document.querySelector({sel_json});
  if ("{state_code}" === "attached") return el !== null;
  if ("{state_code}" === "detached") return el === null;
  const visible = (() => {{
    if (!el) return false;
    const cs = getComputedStyle(el);
    if (cs.display === "none" || cs.visibility === "hidden" || parseFloat(cs.opacity) === 0) return false;
    const r = el.getBoundingClientRect();
    return r.width > 0 && r.height > 0;
  }})();
  return "{state_code}" === "visible" ? visible : !visible;
}})()"#
            );
            let deadline = Instant::now() + Duration::from_millis(timeout_ms.max(20));
            let mut last_err: Option<String>;
            loop {
                match self.eval_wasm::<bool>(&js).await {
                    Ok(true) => return Ok(()),
                    Ok(false) => {
                        last_err = None;
                    }
                    Err(e) => {
                        last_err = Some(e.to_string());
                    }
                }
                if Instant::now() >= deadline {
                    let detail = last_err
                        .map(|e| format!(" (last eval error: {e})"))
                        .unwrap_or_default();
                    return Err(page_err(format!(
                        "Timed out after {timeout_ms}ms waiting for {selector:?} to become {state:?}{detail}"
                    )));
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        }

        /// Read a computed CSS property value on the first element matching `selector`
        /// (`window.getComputedStyle(el).getPropertyValue(property)`).
        pub async fn computed_style_property(
            &self,
            selector: &str,
            property: &str,
        ) -> ProbarResult<String> {
            let sel_json = serde_json::to_string(selector)
                .map_err(|e| page_err(format!("computed_style_property selector encode: {e}")))?;
            let prop_json = serde_json::to_string(property)
                .map_err(|e| page_err(format!("computed_style_property property encode: {e}")))?;
            let js = format!(
                r#"(() => {{
  const el = document.querySelector({sel_json});
  if (!el) return "__PROBAR_NOT_FOUND__";
  return getComputedStyle(el).getPropertyValue({prop_json}).trim();
}})()"#
            );
            let val: String = self.eval_wasm(&js).await?;
            if val == "__PROBAR_NOT_FOUND__" {
                return Err(page_err(format!(
                    "computed_style_property: selector {selector:?} not found"
                )));
            }
            Ok(val)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn device_metrics_presets_and_bbox_roundtrip() {
        let iphone = DeviceMetricsPreset::iphone_15_pro();
        assert_eq!(
            (iphone.width, iphone.height, iphone.mobile),
            (393, 852, true)
        );
        assert!((iphone.device_scale_factor - 3.0).abs() < 0.01);
        let pixel = DeviceMetricsPreset::pixel_8();
        assert!(pixel.mobile);
        let desk = DeviceMetricsPreset::desktop_4k();
        assert!(!desk.mobile);
        let bb = DomBoundingBox {
            x: 10.0,
            y: 20.0,
            width: 240.0,
            height: 120.0,
        };
        let raw = serde_json::to_string(&bb).unwrap();
        let parsed: DomBoundingBox = serde_json::from_str(&raw).unwrap();
        assert_eq!(parsed, bb);
    }
}
