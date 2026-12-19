//! Wave 4B: Service Worker & CacheStorage Inspection, Live CDP HAR Recording,
//! `wait_for_response()`, and Page Lifecycle (`set_content`, `html_content`, `bring_to_front`,
//! `add_style_tag`, `add_script_tag`) for [`crate::browser::Page`].

use serde::{Deserialize, Serialize};

#[cfg(feature = "browser")]
use crate::browser::Page;
#[cfg(feature = "browser")]
use crate::result::{ProbarError, ProbarResult};

/// Registered Service Worker metadata.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ServiceWorkerInfo {
    /// Registration scope URL.
    pub scope: String,
    /// Active/installing/waiting worker script URL.
    pub script_url: String,
    /// Lifecycle state (`"activated"`, `"installing"`, `"waiting"`, `"redundant"`, `"none"`).
    pub state: String,
}

/// A single live HTTP transaction captured via CDP `Network` events.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HarLiveEntry {
    /// Request URL.
    pub url: String,
    /// HTTP method (`GET`, `POST`, etc.).
    pub method: String,
    /// HTTP status code (`200`, `404`, etc.).
    pub status: i64,
    /// Response MIME type.
    pub mime_type: String,
    /// CDP resource type (`Document`, `Script`, `Fetch`, `XHR`, `Other`, etc.).
    pub resource_type: String,
}

/// Live-recorded HAR 1.2 archive snapshot.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HarLiveArchive {
    /// HAR version (`"1.2"`).
    pub version: String,
    /// Creator tool name (`"probar"`).
    pub creator: String,
    /// Recorded network entries in chronological order.
    pub entries: Vec<HarLiveEntry>,
}

impl HarLiveArchive {
    /// Build a HAR 1.2 archive from captured entries.
    #[must_use]
    pub fn from_entries(entries: Vec<HarLiveEntry>) -> Self {
        Self {
            version: "1.2".to_string(),
            creator: "probar".to_string(),
            entries,
        }
    }

    /// Serialize to standard HAR 1.2 JSON (`{ "log": { "version": "1.2", ... } }`).
    #[must_use]
    pub fn to_har_json(&self) -> String {
        let entries: Vec<serde_json::Value> = self
            .entries
            .iter()
            .map(|e| {
                serde_json::json!({
                    "startedDateTime": "1970-01-01T00:00:00.000Z",
                    "time": 0,
                    "request": {
                        "method": e.method,
                        "url": e.url,
                        "httpVersion": "HTTP/1.1",
                        "cookies": [],
                        "headers": [],
                        "queryString": [],
                        "headersSize": -1,
                        "bodySize": -1
                    },
                    "response": {
                        "status": e.status,
                        "statusText": "",
                        "httpVersion": "HTTP/1.1",
                        "cookies": [],
                        "headers": [],
                        "content": { "size": 0, "mimeType": e.mime_type },
                        "redirectURL": "",
                        "headersSize": -1,
                        "bodySize": -1
                    },
                    "cache": {},
                    "timings": { "send": 0, "wait": 0, "receive": 0 },
                    "_resourceType": e.resource_type
                })
            })
            .collect();
        serde_json::json!({
            "log": {
                "version": self.version,
                "creator": { "name": self.creator, "version": env!("CARGO_PKG_VERSION") },
                "entries": entries
            }
        })
        .to_string()
    }
}

#[cfg(feature = "browser")]
mod network_impl {
    use super::*;
    use chromiumoxide::cdp::browser_protocol::network::{
        EnableParams as NetworkEnableParams, EventRequestWillBeSent, EventResponseReceived,
    };
    use futures::StreamExt;
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex};
    use std::time::{Duration, Instant};

    fn page_err(message: impl Into<String>) -> ProbarError {
        ProbarError::PageError {
            message: message.into(),
        }
    }

    /// Active CDP `Network` HAR recorder handle (aborts background task on drop).
    pub struct CdpHarRecorder {
        entries: Arc<Mutex<Vec<HarLiveEntry>>>,
        task: tokio::task::JoinHandle<()>,
    }

    impl CdpHarRecorder {
        /// Snapshot all recorded HTTP entries so far.
        #[must_use]
        pub fn entries(&self) -> Vec<HarLiveEntry> {
            self.entries.lock().map(|g| g.clone()).unwrap_or_default()
        }

        /// Stop recording and return a [`HarLiveArchive`].
        #[must_use]
        pub fn stop(self) -> HarLiveArchive {
            let entries = self.entries();
            self.task.abort();
            HarLiveArchive::from_entries(entries)
        }
    }

    impl Drop for CdpHarRecorder {
        fn drop(&mut self) {
            self.task.abort();
        }
    }

    impl Page {
        /// List all Service Worker registrations in the current origin.
        pub async fn service_workers(&self) -> ProbarResult<Vec<ServiceWorkerInfo>> {
            let script = r#"(async () => {
                if (!('serviceWorker' in navigator)) return [];
                const regs = await navigator.serviceWorker.getRegistrations();
                return regs.map(r => {
                    const w = r.active || r.waiting || r.installing;
                    return {
                        scope: r.scope || '',
                        script_url: w ? (w.scriptURL || '') : '',
                        state: w ? (w.state || 'unknown') : 'none'
                    };
                });
            })()"#;
            self.eval_wasm(script).await
        }

        /// List all `CacheStorage` bucket names for the current origin.
        pub async fn cache_storage_keys(&self) -> ProbarResult<Vec<String>> {
            let script = r#"(async () => {
                if (!('caches' in window)) return [];
                return await window.caches.keys();
            })()"#;
            self.eval_wasm(script).await
        }

        /// Delete all `CacheStorage` buckets for the current origin and return how many were deleted.
        pub async fn clear_cache_storage(&self) -> ProbarResult<usize> {
            let script = r#"(async () => {
                if (!('caches' in window)) return 0;
                const keys = await window.caches.keys();
                let removed = 0;
                for (const k of keys) {
                    if (await window.caches.delete(k)) removed += 1;
                }
                return removed;
            })()"#;
            let n: u64 = self.eval_wasm(script).await?;
            usize::try_from(n).map_err(|e| page_err(format!("count overflow: {e}")))
        }

        /// Start live CDP `Network` HAR recording on this page.
        pub async fn start_har_recording(&self) -> ProbarResult<CdpHarRecorder> {
            let inner = self
                .cdp_page()
                .await
                .ok_or_else(|| page_err("No CDP page connected for start_har_recording"))?;
            // Subscribe BEFORE Network.enable so early requests are never missed.
            let mut req_stream = inner
                .event_listener::<EventRequestWillBeSent>()
                .await
                .map_err(|e| page_err(format!("listen requestWillBeSent: {e}")))?;
            let mut res_stream = inner
                .event_listener::<EventResponseReceived>()
                .await
                .map_err(|e| page_err(format!("listen responseReceived: {e}")))?;
            inner
                .execute(NetworkEnableParams::default())
                .await
                .map_err(|e| page_err(format!("Network.enable: {e}")))?;
            drop(inner);

            let entries: Arc<Mutex<Vec<HarLiveEntry>>> = Arc::new(Mutex::new(Vec::new()));
            let entries_bg = Arc::clone(&entries);

            let task = tokio::spawn(async move {
                let mut methods: HashMap<String, String> = HashMap::new();
                loop {
                    tokio::select! {
                        biased;
                        Some(req) = req_stream.next() => {
                            methods.insert(
                                req.request_id.as_ref().to_string(),
                                req.request.method.clone(),
                            );
                        }
                        Some(res) = res_stream.next() => {
                            let req_id = res.request_id.as_ref().to_string();
                            let method = methods
                                .remove(&req_id)
                                .unwrap_or_else(|| "GET".to_string());
                            let entry = HarLiveEntry {
                                url: res.response.url.clone(),
                                method,
                                status: res.response.status,
                                mime_type: res.response.mime_type.clone(),
                                resource_type: res.r#type.as_ref().to_string(),
                            };
                            if let Ok(mut guard) = entries_bg.lock() {
                                guard.push(entry);
                            }
                        }
                        else => break,
                    }
                }
            });

            Ok(CdpHarRecorder { entries, task })
        }

        /// Wait for a live HTTP response whose URL contains `url_substring` (Playwright `page.waitForResponse`).
        pub async fn wait_for_response(
            &self,
            url_substring: &str,
            timeout_ms: u64,
        ) -> ProbarResult<HarLiveEntry> {
            let inner = self
                .cdp_page()
                .await
                .ok_or_else(|| page_err("No CDP page connected for wait_for_response"))?;
            let mut stream = inner
                .event_listener::<EventResponseReceived>()
                .await
                .map_err(|e| page_err(format!("listen responseReceived: {e}")))?;
            inner
                .execute(NetworkEnableParams::default())
                .await
                .map_err(|e| page_err(format!("Network.enable: {e}")))?;
            drop(inner);
            let deadline = Instant::now() + Duration::from_millis(timeout_ms);
            loop {
                let now = Instant::now();
                if now >= deadline {
                    return Err(page_err(format!(
                        "wait_for_response({url_substring:?}) timed out after {timeout_ms}ms"
                    )));
                }
                let remaining = deadline.saturating_duration_since(now);
                match tokio::time::timeout(remaining, stream.next()).await {
                    Ok(Some(ev)) if ev.response.url.contains(url_substring) => {
                        return Ok(HarLiveEntry {
                            url: ev.response.url.clone(),
                            method: "GET".to_string(),
                            status: ev.response.status,
                            mime_type: ev.response.mime_type.clone(),
                            resource_type: ev.r#type.as_ref().to_string(),
                        });
                    }
                    Ok(Some(_)) => continue,
                    Ok(None) => return Err(page_err("wait_for_response stream closed")),
                    Err(_) => {
                        return Err(page_err(format!(
                            "wait_for_response({url_substring:?}) timed out after {timeout_ms}ms"
                        )));
                    }
                }
            }
        }

        /// Set the page's HTML content directly (Playwright `page.setContent()`).
        pub async fn set_content(&self, html: &str) -> ProbarResult<()> {
            let inner = self
                .cdp_page()
                .await
                .ok_or_else(|| page_err("No CDP page connected for set_content"))?;
            inner
                .set_content(html)
                .await
                .map_err(|e| page_err(format!("set_content: {e}")))?;
            Ok(())
        }

        /// Return the full serialized HTML of the document (Playwright `page.content()`).
        pub async fn html_content(&self) -> ProbarResult<String> {
            let inner = self
                .cdp_page()
                .await
                .ok_or_else(|| page_err("No CDP page connected for html_content"))?;
            inner
                .content()
                .await
                .map_err(|e| page_err(format!("content: {e}")))
        }

        /// Bring this page/tab to the front (Playwright `page.bringToFront()`).
        pub async fn bring_to_front(&self) -> ProbarResult<()> {
            let inner = self
                .cdp_page()
                .await
                .ok_or_else(|| page_err("No CDP page connected for bring_to_front"))?;
            inner
                .bring_to_front()
                .await
                .map_err(|e| page_err(format!("bring_to_front: {e}")))?;
            Ok(())
        }

        /// Inject a `<style>` tag into `<head>` (Playwright `page.addStyleTag()`).
        pub async fn add_style_tag(&self, css: &str) -> ProbarResult<()> {
            let css_json =
                serde_json::to_string(css).map_err(|e| page_err(format!("serialize css: {e}")))?;
            let script = format!(
                r#"(() => {{
                    const s = document.createElement('style');
                    s.textContent = {css_json};
                    (document.head || document.documentElement).appendChild(s);
                    return true;
                }})()"#
            );
            let _: bool = self.eval_wasm(&script).await?;
            Ok(())
        }

        /// Inject an inline `<script>` tag into `<head>` (Playwright `page.addScriptTag()`).
        pub async fn add_script_tag(&self, js: &str) -> ProbarResult<()> {
            let js_json =
                serde_json::to_string(js).map_err(|e| page_err(format!("serialize js: {e}")))?;
            let script = format!(
                r#"(() => {{
                    const s = document.createElement('script');
                    s.textContent = {js_json};
                    (document.head || document.documentElement).appendChild(s);
                    return true;
                }})()"#
            );
            let _: bool = self.eval_wasm(&script).await?;
            Ok(())
        }
    }
}

#[cfg(feature = "browser")]
pub use network_impl::CdpHarRecorder;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn har_live_archive_serializes_valid_har_1_2() {
        let archive = HarLiveArchive::from_entries(vec![HarLiveEntry {
            url: "http://127.0.0.1/app.wasm".into(),
            method: "GET".into(),
            status: 200,
            mime_type: "application/wasm".into(),
            resource_type: "Fetch".into(),
        }]);
        let parsed: serde_json::Value = serde_json::from_str(&archive.to_har_json()).unwrap();
        assert_eq!(parsed["log"]["version"], "1.2");
        assert_eq!(parsed["log"]["creator"]["name"], "probar");
        assert_eq!(parsed["log"]["entries"][0]["response"]["status"], 200);
        assert_eq!(
            parsed["log"]["entries"][0]["response"]["content"]["mimeType"],
            "application/wasm"
        );
    }

    #[test]
    fn service_worker_info_roundtrips_json() {
        let sw = ServiceWorkerInfo {
            scope: "http://127.0.0.1/".into(),
            script_url: "http://127.0.0.1/sw.js".into(),
            state: "activated".into(),
        };
        assert_eq!(
            serde_json::from_str::<ServiceWorkerInfo>(&serde_json::to_string(&sw).unwrap())
                .unwrap(),
            sw
        );
    }
}
