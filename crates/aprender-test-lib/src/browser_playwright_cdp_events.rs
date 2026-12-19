//! Wave 3 Cycle 9: Real Native CDP Event-Driven Interception for [`crate::browser::Page`]:
//! - Native CDP `Page.javascriptDialogOpening` + `Page.handleJavaScriptDialog` (catches
//!   real blocking boot-time `alert()` / `confirm()` / `prompt()` without renderer hang!)
//! - Native CDP `Fetch.enable` + `Fetch.requestPaused` + `Fetch.fulfillRequest` / `Fetch.continueRequest`
//!   (intercepts XHR, scripts, CSS, WASM, images, and navigations at the browser network layer!).

use serde::{Deserialize, Serialize};

#[cfg(feature = "browser")]
use crate::browser::Page;
#[cfg(feature = "browser")]
use crate::result::{ProbarError, ProbarResult};
#[cfg(feature = "browser")]
use std::sync::{Arc, Mutex};

/// A native CDP JavaScript dialog event captured via `Page.javascriptDialogOpening`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CdpDialogEvent {
    /// Dialog type (`"alert"`, `"confirm"`, `"prompt"`, `"beforeunload"`).
    pub dialog_type: String,
    /// Dialog message text.
    pub message: String,
}

/// Static route fulfillment rule for native CDP `Fetch.enable` interception.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CdpFetchRule {
    /// URL substring to intercept.
    pub url_pattern: String,
    /// HTTP status code (e.g. `200`, `404`, `500`).
    pub status: i64,
    /// `Content-Type` header value.
    pub content_type: String,
    /// Response body bytes.
    pub body: Vec<u8>,
}

impl CdpFetchRule {
    /// Create a `200 OK` JSON CDP fulfillment rule.
    #[must_use]
    pub fn json(url_pattern: impl Into<String>, body: impl Into<String>) -> Self {
        Self {
            url_pattern: url_pattern.into(),
            status: 200,
            content_type: "application/json; charset=utf-8".to_string(),
            body: body.into().into_bytes(),
        }
    }

    /// Create a plain-text CDP fulfillment rule with custom HTTP status.
    #[must_use]
    pub fn text(url_pattern: impl Into<String>, status: i64, body: impl Into<String>) -> Self {
        Self {
            url_pattern: url_pattern.into(),
            status,
            content_type: "text/plain; charset=utf-8".to_string(),
            body: body.into().into_bytes(),
        }
    }
}

#[cfg(feature = "browser")]
mod cdp_events_impl {
    use super::*;
    use base64::Engine;
    use chromiumoxide::cdp::browser_protocol::fetch::{
        ContinueRequestParams, DisableParams as FetchDisableParams,
        EnableParams as FetchEnableParams, EventRequestPaused, FulfillRequestParams, HeaderEntry,
        RequestPattern,
    };
    use chromiumoxide::cdp::browser_protocol::page::{
        EnableParams as PageEnableParams, EventJavascriptDialogOpening,
        HandleJavaScriptDialogParams,
    };
    use futures::StreamExt;

    /// Guard handle for an active native CDP dialog listener (aborts task on drop).
    pub struct CdpDialogHandle {
        events: Arc<Mutex<Vec<CdpDialogEvent>>>,
        task: tokio::task::JoinHandle<()>,
    }

    impl CdpDialogHandle {
        /// Snapshot all native CDP dialogs intercepted so far.
        #[must_use]
        pub fn events(&self) -> Vec<CdpDialogEvent> {
            self.events.lock().map(|g| g.clone()).unwrap_or_default()
        }
    }

    impl Drop for CdpDialogHandle {
        fn drop(&mut self) {
            self.task.abort();
        }
    }

    /// Guard handle for an active native CDP `Fetch.enable` interceptor (disables Fetch and aborts task on drop).
    pub struct CdpFetchHandle {
        matched_urls: Arc<Mutex<Vec<String>>>,
        cdp: chromiumoxide::Page,
        task: tokio::task::JoinHandle<()>,
    }

    impl CdpFetchHandle {
        /// Snapshot all intercepted URLs fulfilled by this CDP `Fetch` handler.
        #[must_use]
        pub fn matched_urls(&self) -> Vec<String> {
            self.matched_urls
                .lock()
                .map(|g| g.clone())
                .unwrap_or_default()
        }
    }

    impl Drop for CdpFetchHandle {
        fn drop(&mut self) {
            self.task.abort();
            let cdp = self.cdp.clone();
            tokio::spawn(async move {
                let _ = cdp.execute(FetchDisableParams::default()).await;
            });
        }
    }

    impl Page {
        /// Attach a real native CDP `Page.javascriptDialogOpening` listener that
        /// automatically responds with `HandleJavaScriptDialogParams`, preventing
        /// boot-time `alert()`/`confirm()`/`prompt()` calls from blocking the renderer.
        ///
        /// # Errors
        /// Returns an error if the CDP page is disconnected or event subscription fails.
        pub async fn enable_cdp_dialog_handler(
            &self,
            accept: bool,
            prompt_text: Option<String>,
        ) -> ProbarResult<CdpDialogHandle> {
            let cdp_guard = self
                .cdp_page()
                .await
                .ok_or_else(|| ProbarError::PageError {
                    message: "No CDP page connected for dialog handler".to_string(),
                })?;
            let mut stream = cdp_guard
                .event_listener::<EventJavascriptDialogOpening>()
                .await
                .map_err(|e| ProbarError::PageError {
                    message: format!("EventJavascriptDialogOpening subscribe failed: {e}"),
                })?;
            cdp_guard
                .execute(PageEnableParams::default())
                .await
                .map_err(|e| ProbarError::PageError {
                    message: format!("Page.enable for dialog handler failed: {e}"),
                })?;
            let cdp_clone = cdp_guard.clone();
            drop(cdp_guard);

            let events = Arc::new(Mutex::new(Vec::new()));
            let events_bg = Arc::clone(&events);
            let task = tokio::spawn(async move {
                while let Some(ev) = stream.next().await {
                    if let Ok(mut g) = events_bg.lock() {
                        g.push(CdpDialogEvent {
                            dialog_type: ev.r#type.as_ref().to_string(),
                            message: ev.message.clone(),
                        });
                    }
                    let mut b = HandleJavaScriptDialogParams::builder().accept(accept);
                    if let Some(ref pt) = prompt_text {
                        b = b.prompt_text(pt.clone());
                    }
                    if let Ok(params) = b.build() {
                        let _ = cdp_clone.execute(params).await;
                    }
                }
            });
            Ok(CdpDialogHandle { events, task })
        }

        /// Enable real native CDP `Fetch.enable` network interception for all requests
        /// matching `rules` (works across XHR, `<script>`, CSS, WASM, images, and navigations).
        ///
        /// # Errors
        /// Returns an error if CDP `Fetch.enable` fails.
        pub async fn enable_cdp_fetch_interception(
            &self,
            rules: Vec<CdpFetchRule>,
        ) -> ProbarResult<CdpFetchHandle> {
            let cdp_guard = self
                .cdp_page()
                .await
                .ok_or_else(|| ProbarError::PageError {
                    message: "No CDP page connected for CDP Fetch interception".to_string(),
                })?;
            let patterns: Vec<RequestPattern> = rules
                .iter()
                .map(|r| {
                    RequestPattern::builder()
                        .url_pattern(format!("*{}*", r.url_pattern))
                        .build()
                })
                .collect();
            // Subscribe BEFORE Fetch.enable so no early paused request is missed.
            let mut stream = cdp_guard
                .event_listener::<EventRequestPaused>()
                .await
                .map_err(|e| ProbarError::PageError {
                    message: format!("EventRequestPaused subscribe failed: {e}"),
                })?;
            let enable = FetchEnableParams::builder().patterns(patterns).build();
            cdp_guard
                .execute(enable)
                .await
                .map_err(|e| ProbarError::PageError {
                    message: format!("Fetch.enable failed: {e}"),
                })?;
            let cdp_clone = cdp_guard.clone();
            let cdp_for_drop = cdp_guard.clone();
            drop(cdp_guard);

            let matched_urls = Arc::new(Mutex::new(Vec::new()));
            let urls_bg = Arc::clone(&matched_urls);
            let task = tokio::spawn(async move {
                while let Some(ev) = stream.next().await {
                    let url = ev.request.url.clone();
                    if let Some(rule) = rules.iter().rev().find(|r| url.contains(&r.url_pattern)) {
                        let b64 = base64::engine::general_purpose::STANDARD.encode(&rule.body);
                        let hdr = HeaderEntry::new("Content-Type", rule.content_type.clone());
                        if let Ok(fulfill) = FulfillRequestParams::builder()
                            .request_id(ev.request_id.clone())
                            .response_code(rule.status)
                            .response_header(hdr)
                            .body(b64)
                            .build()
                        {
                            if cdp_clone.execute(fulfill).await.is_ok() {
                                if let Ok(mut g) = urls_bg.lock() {
                                    g.push(url);
                                }
                                continue;
                            }
                        }
                    }
                    let cont = ContinueRequestParams::new(ev.request_id.clone());
                    let _ = cdp_clone.execute(cont).await;
                }
            });
            Ok(CdpFetchHandle {
                matched_urls,
                cdp: cdp_for_drop,
                task,
            })
        }

        /// Disable CDP `Fetch` interception (`Fetch.disable`).
        ///
        /// # Errors
        /// Returns an error if CDP fails.
        pub async fn disable_cdp_fetch_interception(&self) -> ProbarResult<()> {
            if let Some(cdp) = self.cdp_page().await {
                cdp.execute(FetchDisableParams::default())
                    .await
                    .map_err(|e| ProbarError::PageError {
                        message: format!("Fetch.disable failed: {e}"),
                    })?;
            }
            Ok(())
        }
    }
}

#[cfg(feature = "browser")]
pub use cdp_events_impl::{CdpDialogHandle, CdpFetchHandle};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cdp_fetch_rule_builders_set_expected_status_and_content_type() {
        let j = CdpFetchRule::json("/api/data", r#"{"ok":true}"#);
        assert_eq!(j.status, 200);
        assert!(j.content_type.contains("application/json"));
        assert_eq!(j.body, br#"{"ok":true}"#);

        let t = CdpFetchRule::text("/api/err", 503, "busy");
        assert_eq!(t.status, 503);
        assert_eq!(t.body, b"busy");
    }
}
