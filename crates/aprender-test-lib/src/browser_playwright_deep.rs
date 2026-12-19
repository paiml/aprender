//! Cycles 5–6 Deep CDP, WASM, A11y & Security Parity for [`crate::browser::Page`]:
//! - Closed + Open Shadow DOM tree piercing via CDP `DOM.getDocument { depth: -1, pierce: true }`
//! - WASM / JS Heap Leak Detector (`detect_heap_growth`)
//! - Live Interaction-to-Next-Paint measurement (`measure_live_inp_ms`)
//! - WebGPU & WebAudio (`AudioWorklet`) capability probe (`probe_webgpu_and_audioworklet`)
//! - Native CDP download directory configuration (`set_download_directory`)
//! - Extended 15-rule live WCAG 2.1 AA DOM audit (`a11y_audit_extended`)
//! - Live CDP WebAuthn Virtual Authenticator (`enable_virtual_authenticator`).

#[cfg(feature = "browser")]
use crate::browser_playwright_wasm::{js_live_a11y_audit, LiveA11yViolation};
use serde::{Deserialize, Serialize};

#[cfg(feature = "browser")]
use crate::browser::Page;
#[cfg(feature = "browser")]
use crate::browser_playwright::DEFAULT_ACTION_TIMEOUT;
#[cfg(feature = "browser")]
use crate::result::{ProbarError, ProbarResult};
#[cfg(feature = "browser")]
use std::path::Path;
#[cfg(feature = "browser")]
use std::time::Duration;

/// Heap growth report produced by [`Page::detect_heap_growth`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HeapLeakReport {
    /// `JSHeapUsedSize` in bytes before running the action loop.
    pub start_bytes: u64,
    /// `JSHeapUsedSize` in bytes after running the action loop.
    pub end_bytes: u64,
    /// Signed growth (`end_bytes - start_bytes`).
    pub delta_bytes: i64,
    /// Whether growth exceeded `max_growth_bytes`.
    pub leaked: bool,
}

/// WebGPU & WebAudio capability probe result.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WebGpuAudioProbe {
    /// Whether `navigator.gpu` is exposed.
    pub webgpu_api: bool,
    /// Whether `AudioContext` (or `webkitAudioContext`) is available.
    pub audio_context: bool,
    /// Whether `AudioWorkletNode` is supported.
    pub audio_worklet: bool,
}

/// Build JS for the 10 additional WCAG 2.1 AA rules (combined with the 5 core rules = 15 rules).
#[must_use]
pub const fn js_extended_a11y_rules() -> &'static str {
    r#"(() => {
  const v = [];
  const desc = (el) => el.tagName.toLowerCase() + (el.id ? '#' + el.id : '');
  const vis = (el) => {
    if (el.closest('[aria-hidden="true"]')) return false;
    if (typeof el.checkVisibility === 'function') return el.checkVisibility({ visibilityProperty: true });
    const s = getComputedStyle(el);
    return s.display !== 'none' && s.visibility !== 'hidden';
  };
  if (!(document.documentElement.getAttribute('lang') || '').trim()) {
    v.push({ rule_id: 'html-lang', element: 'html', message: '<html> missing non-empty lang attribute' });
  }
  if (!(document.title || '').trim()) {
    v.push({ rule_id: 'document-title', element: 'document', message: 'Document missing non-empty <title>' });
  }
  for (const a of document.querySelectorAll('a[href]')) {
    if (!vis(a)) continue;
    const lb = (a.getAttribute('aria-labelledby') || '').trim();
    const lbTxt = lb ? lb.split(/\s+/).map(id => (document.getElementById(id)?.textContent || '').trim()).join(' ').trim() : '';
    const imgAlt = (a.querySelector('img[alt]')?.getAttribute('alt') || '').trim();
    const n = (a.getAttribute('aria-label') || lbTxt || a.textContent || a.getAttribute('title') || imgAlt || '').trim();
    if (!n) v.push({ rule_id: 'link-name', element: desc(a), message: 'Visible link has no accessible name' });
  }
  for (const h of document.querySelectorAll('h1,h2,h3,h4,h5,h6')) {
    if (vis(h) && !(h.textContent || '').trim()) {
      v.push({ rule_id: 'empty-heading', element: desc(h), message: 'Visible heading is empty' });
    }
  }
  for (const el of document.querySelectorAll('[tabindex]')) {
    const ti = parseInt(el.getAttribute('tabindex') || '0', 10);
    if (vis(el) && ti > 0) {
      v.push({ rule_id: 'tabindex-positive', element: desc(el), message: 'Positive tabindex=' + ti + ' breaks natural focus order' });
    }
  }
  for (const fr of document.querySelectorAll('iframe')) {
    if (vis(fr) && !(fr.getAttribute('title') || fr.getAttribute('aria-label') || '').trim()) {
      v.push({ rule_id: 'iframe-title', element: desc(fr), message: 'Visible <iframe> missing title or aria-label' });
    }
  }
  const mv = document.querySelector('meta[name="viewport"]');
  if (mv) {
    const c = (mv.getAttribute('content') || '').toLowerCase();
    if (c.includes('user-scalable=no') || c.includes('user-scalable=0')) {
      v.push({ rule_id: 'meta-viewport-zoom', element: 'meta[name=viewport]', message: 'Viewport disables pinch-to-zoom' });
    }
  }
  for (const m of document.querySelectorAll('audio[autoplay]:not([muted]),video[autoplay]:not([muted])')) {
    v.push({ rule_id: 'autoplay-audio', element: desc(m), message: 'Unmuted autoplay media violates WCAG 1.4.2' });
  }
  for (const b of document.querySelectorAll('button a[href], a[href] button, button button')) {
    if (vis(b)) v.push({ rule_id: 'nested-interactive', element: desc(b), message: 'Nested interactive control inside button/link' });
  }
  for (const li of document.querySelectorAll('li')) {
    const p = li.parentElement;
    if (vis(li) && (!p || (p.tagName !== 'UL' && p.tagName !== 'OL' && p.tagName !== 'MENU'))) {
      v.push({ rule_id: 'list-structure', element: desc(li), message: '<li> must be a direct child of <ul>/<ol>/<menu>' });
    }
  }
  return v;
})()"#
}

/// Build JS that probes `navigator.gpu`, `AudioContext`, and `AudioWorkletNode`.
#[must_use]
pub const fn js_probe_webgpu_and_audioworklet() -> &'static str {
    "({ webgpu_api: typeof navigator.gpu !== 'undefined', audio_context: typeof AudioContext !== 'undefined' || typeof webkitAudioContext !== 'undefined', audio_worklet: typeof AudioWorkletNode !== 'undefined' })"
}

#[cfg(feature = "browser")]
mod cdp_deep_impl {
    use super::*;
    use chromiumoxide::cdp::browser_protocol::browser::{
        SetDownloadBehaviorBehavior, SetDownloadBehaviorParams,
    };
    use chromiumoxide::cdp::browser_protocol::dom::{GetDocumentParams, Node as CdpDomNode};
    use chromiumoxide::cdp::browser_protocol::web_authn::{
        AddVirtualAuthenticatorParams, AuthenticatorProtocol, AuthenticatorTransport,
        EnableParams as WebAuthnEnableParams, VirtualAuthenticatorOptions,
    };

    fn count_matching_cdp_nodes(node: &CdpDomNode, needle_id_or_tag: &str) -> usize {
        let mut count = 0usize;
        let is_id = needle_id_or_tag.starts_with('#');
        let target = needle_id_or_tag.trim_start_matches('#');
        if is_id {
            if let Some(ref attrs) = node.attributes {
                for pair in attrs.chunks_exact(2) {
                    if pair[0] == "id" && pair[1] == target {
                        count += 1;
                    }
                }
            }
        } else if node.local_name.eq_ignore_ascii_case(target) {
            count += 1;
        }
        if let Some(ref children) = node.children {
            for ch in children {
                count += count_matching_cdp_nodes(ch, needle_id_or_tag);
            }
        }
        if let Some(ref shadows) = node.shadow_roots {
            for sr in shadows {
                count += count_matching_cdp_nodes(sr, needle_id_or_tag);
            }
        }
        if let Some(ref cd) = node.content_document {
            count += count_matching_cdp_nodes(cd, needle_id_or_tag);
        }
        count
    }

    impl Page {
        /// Count nodes matching `#id` or `tagname` across **BOTH open AND closed** Shadow DOM
        /// roots and child documents via CDP `DOM.getDocument { depth: -1, pierce: true }`.
        ///
        /// # Errors
        /// Returns an error if CDP `DOM.getDocument` fails.
        pub async fn pierce_closed_shadow_node_count(
            &self,
            id_or_tag: &str,
        ) -> ProbarResult<usize> {
            if let Some(cdp) = self.cdp_page().await {
                let params = GetDocumentParams::builder().depth(-1).pierce(true).build();
                let res = cdp
                    .execute(params)
                    .await
                    .map_err(|e| ProbarError::PageError {
                        message: format!("DOM.getDocument(pierce=true) failed: {e}"),
                    })?;
                Ok(count_matching_cdp_nodes(&res.result.root, id_or_tag))
            } else {
                Ok(0)
            }
        }

        /// Execute `js_action` `iterations` times and measure `JSHeapUsedSize` growth via CDP
        /// `Performance.getMetrics` to catch memory/WASM leaks.
        ///
        /// # Errors
        /// Returns an error if evaluation or CDP metrics fail.
        pub async fn detect_heap_growth(
            &self,
            js_action: &str,
            iterations: usize,
            max_growth_bytes: u64,
        ) -> ProbarResult<HeapLeakReport> {
            if self.cdp_page().await.is_none() {
                return Ok(HeapLeakReport {
                    start_bytes: 0,
                    end_bytes: 0,
                    delta_bytes: 0,
                    leaked: false,
                });
            }
            let m0 = self.cdp_metrics().await?;
            let start_bytes = m0
                .get("JSHeapUsedSize")
                .copied()
                .ok_or_else(|| ProbarError::PageError {
                    message: "CDP Performance.getMetrics did not return JSHeapUsedSize".to_string(),
                })?
                .max(0.0) as u64;
            for _ in 0..iterations {
                let _: serde_json::Value = self
                    .eval_wasm(&format!(
                        "(async () => {{ await (async () => {{ {js_action} }})(); return true; }})()"
                    ))
                    .await?;
            }
            let m1 = self.cdp_metrics().await?;
            let end_bytes = m1
                .get("JSHeapUsedSize")
                .copied()
                .ok_or_else(|| ProbarError::PageError {
                    message: "CDP Performance.getMetrics did not return JSHeapUsedSize".to_string(),
                })?
                .max(0.0) as u64;
            let delta_bytes = (end_bytes as i64) - (start_bytes as i64);
            let leaked = delta_bytes > (max_growth_bytes as i64);
            Ok(HeapLeakReport {
                start_bytes,
                end_bytes,
                delta_bytes,
                leaked,
            })
        }

        /// Measure live Interaction-to-Next-Paint (INP) latency in milliseconds by observing
        /// `event` entries and dispatching a real trusted CDP click on `click_selector`.
        ///
        /// # Errors
        /// Returns an error if clicking or reading the observer fails.
        pub async fn measure_live_inp_ms(&self, click_selector: &str) -> ProbarResult<f64> {
            if self.cdp_page().await.is_none() {
                return Ok(0.0);
            }
            let _: bool = self
                .eval_wasm(
                    r#"(() => {
  window.__probarInpMax = 0;
  if (window.__probarInpObs) { try { window.__probarInpObs.disconnect(); } catch {} }
  try {
    window.__probarInpObs = new PerformanceObserver((list) => {
      for (const e of list.getEntries()) {
        if (e.duration > window.__probarInpMax) window.__probarInpMax = e.duration;
      }
    });
    window.__probarInpObs.observe({ type: 'event', durationThreshold: 0, buffered: false });
  } catch {}
  return true;
})()"#,
                )
                .await?;
            self.click_actionable(click_selector, DEFAULT_ACTION_TIMEOUT)
                .await?;
            tokio::time::sleep(Duration::from_millis(60)).await;
            self.eval_wasm("(() => { const v = Number(window.__probarInpMax || 0); if (window.__probarInpObs) { window.__probarInpObs.disconnect(); window.__probarInpObs = null; } return v; })()").await
        }

        /// Probe WebGPU (`navigator.gpu`) and WebAudio (`AudioContext`, `AudioWorkletNode`) support.
        ///
        /// # Errors
        /// Returns an error if evaluation fails.
        pub async fn probe_webgpu_and_audioworklet(&self) -> ProbarResult<WebGpuAudioProbe> {
            if self.cdp_page().await.is_none() {
                return Ok(WebGpuAudioProbe {
                    webgpu_api: false,
                    audio_context: false,
                    audio_worklet: false,
                });
            }
            self.eval_wasm(js_probe_webgpu_and_audioworklet()).await
        }

        /// Configure Chromium download destination directory via CDP `Browser.setDownloadBehavior`.
        ///
        /// # Errors
        /// Returns an error if CDP fails.
        pub async fn set_download_directory(&self, dir: &Path) -> ProbarResult<()> {
            if let Some(cdp) = self.cdp_page().await {
                let canon = std::fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
                let params = SetDownloadBehaviorParams::builder()
                    .behavior(SetDownloadBehaviorBehavior::Allow)
                    .download_path(canon.to_string_lossy().into_owned())
                    .events_enabled(true)
                    .build()
                    .map_err(|e| ProbarError::PageError { message: e })?;
                cdp.execute(params)
                    .await
                    .map_err(|e| ProbarError::PageError {
                        message: format!("set_download_directory failed: {e}"),
                    })?;
            }
            Ok(())
        }

        /// Run the extended 15-rule live WCAG 2.1 AA DOM Accessibility Audit (5 core rules +
        /// 10 extended rules: `html-lang`, `document-title`, `link-name`, `empty-heading`,
        /// `tabindex-positive`, `iframe-title`, `meta-viewport-zoom`, `autoplay-audio`,
        /// `nested-interactive`, `list-structure`).
        ///
        /// # Errors
        /// Returns an error if evaluation fails.
        pub async fn a11y_audit_extended(&self) -> ProbarResult<Vec<LiveA11yViolation>> {
            if self.cdp_page().await.is_none() {
                return Ok(Vec::new());
            }
            let mut all: Vec<LiveA11yViolation> = self.eval_wasm(js_live_a11y_audit()).await?;
            let ext: Vec<LiveA11yViolation> = self.eval_wasm(js_extended_a11y_rules()).await?;
            all.extend(ext);
            Ok(all)
        }

        /// Enable a CTAP2 internal WebAuthn virtual authenticator via CDP
        /// `WebAuthn.enable` + `WebAuthn.addVirtualAuthenticator`, returning its `authenticator_id`.
        ///
        /// # Errors
        /// Returns an error if CDP fails.
        pub async fn enable_virtual_authenticator(&self) -> ProbarResult<String> {
            if let Some(cdp) = self.cdp_page().await {
                cdp.execute(WebAuthnEnableParams::builder().build())
                    .await
                    .map_err(|e| ProbarError::PageError {
                        message: format!("WebAuthn.enable failed: {e}"),
                    })?;
                let opts = VirtualAuthenticatorOptions::builder()
                    .protocol(AuthenticatorProtocol::Ctap2)
                    .transport(AuthenticatorTransport::Internal)
                    .has_resident_key(true)
                    .has_user_verification(true)
                    .is_user_verified(true)
                    .automatic_presence_simulation(true)
                    .build()
                    .map_err(|e| ProbarError::PageError { message: e })?;
                let res = cdp
                    .execute(AddVirtualAuthenticatorParams::new(opts))
                    .await
                    .map_err(|e| ProbarError::PageError {
                        message: format!("WebAuthn.addVirtualAuthenticator failed: {e}"),
                    })?;
                Ok(res.result.authenticator_id.inner().clone())
            } else {
                Ok("mock-authenticator".to_string())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extended_a11y_and_webgpu_builders_include_all_rules() {
        let js = js_extended_a11y_rules();
        for rule in [
            "html-lang",
            "document-title",
            "link-name",
            "empty-heading",
            "tabindex-positive",
            "iframe-title",
            "meta-viewport-zoom",
            "autoplay-audio",
            "nested-interactive",
            "list-structure",
        ] {
            assert!(js.contains(rule), "missing rule {rule}");
        }
        let p = js_probe_webgpu_and_audioworklet();
        assert!(p.contains("navigator.gpu"));
        assert!(p.contains("AudioWorkletNode"));
    }
}
