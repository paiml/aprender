//! Wave 19: Live CDP JS-to-Rust Binding Bridge (`expose_rust_binding`),
//! File Download Behavior & Verification (`set_download_directory`,
//! `wait_for_downloaded_file`), Pre-Load Init Scripts (`add_init_script_on_new_document`),
//! and Deterministic Visual Scrollbar Hiding (`set_scrollbars_hidden`) —
//! Playwright `exposeBinding`, `waitForEvent("download")`, and `addInitScript` parity.

use crate::result::{ProbarError, ProbarResult};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

#[cfg(feature = "browser")]
use crate::browser::Page;

/// A single JS-to-Rust callback invocation captured via CDP `Runtime.bindingCalled`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BindingCallEvent {
    /// Registered binding function name on `window`.
    pub name: String,
    /// String payload passed from JavaScript / WASM.
    pub payload: String,
}

/// Verified downloaded file record produced by [`wait_for_downloaded_file`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DownloadRecord {
    /// Expected filename matched in the download directory.
    pub filename: String,
    /// Full path to the completed file on disk.
    pub path: PathBuf,
    /// Completed file size in bytes.
    pub size_bytes: u64,
}

/// Wait until a downloaded file matching `expected_filename` finishes writing
/// (no `.crdownload` suffix and non-zero stable size) inside `download_dir`.
pub async fn wait_for_downloaded_file(
    download_dir: &Path,
    expected_filename: &str,
    timeout_ms: u64,
) -> ProbarResult<DownloadRecord> {
    if expected_filename.is_empty()
        || expected_filename.contains('/')
        || expected_filename.contains('\\')
        || expected_filename.contains("..")
        || expected_filename.ends_with(".crdownload")
    {
        return Err(ProbarError::PageError {
            message: format!("Invalid download filename {expected_filename:?}"),
        });
    }
    let target = download_dir.join(expected_filename);
    let partial = download_dir.join(format!("{expected_filename}.crdownload"));
    let deadline = Instant::now() + Duration::from_millis(timeout_ms.max(50));
    let mut prev_len: Option<u64> = None;
    loop {
        if let Ok(meta) = tokio::fs::symlink_metadata(&target).await {
            if meta.file_type().is_symlink() {
                return Err(ProbarError::PageError {
                    message: format!("Refusing symlink download target {:?}", target),
                });
            }
            let partial_exists = tokio::fs::symlink_metadata(&partial).await.is_ok();
            if meta.is_file() && meta.len() > 0 && !partial_exists {
                if prev_len == Some(meta.len()) {
                    return Ok(DownloadRecord {
                        filename: expected_filename.to_string(),
                        path: target,
                        size_bytes: meta.len(),
                    });
                }
                prev_len = Some(meta.len());
            } else {
                prev_len = None;
            }
        } else {
            prev_len = None;
        }
        if Instant::now() >= deadline {
            return Err(ProbarError::PageError {
                message: format!(
                    "Timed out after {timeout_ms}ms waiting for download {:?}",
                    target
                ),
            });
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
}

#[cfg(feature = "browser")]
mod bindings_impl {
    use super::*;
    use chromiumoxide::cdp::browser_protocol::browser::{
        SetDownloadBehaviorBehavior, SetDownloadBehaviorParams,
    };
    use chromiumoxide::cdp::browser_protocol::emulation::SetScrollbarsHiddenParams;
    use chromiumoxide::cdp::browser_protocol::page::AddScriptToEvaluateOnNewDocumentParams;
    use chromiumoxide::cdp::js_protocol::runtime::{
        AddBindingParams, EnableParams as RuntimeEnableParams, EventBindingCalled,
        RemoveBindingParams,
    };
    use futures::StreamExt;
    use std::sync::{Arc, Mutex};

    fn page_err(message: impl Into<String>) -> ProbarError {
        ProbarError::PageError {
            message: message.into(),
        }
    }

    /// Guard handle for a live CDP `Runtime.addBinding` JS-to-Rust callback bridge.
    pub struct CdpBindingBridge {
        binding_name: String,
        inner: chromiumoxide::Page,
        calls: Arc<Mutex<Vec<BindingCallEvent>>>,
        task: tokio::task::JoinHandle<()>,
    }

    impl CdpBindingBridge {
        /// Snapshot all JS-to-Rust calls captured so far.
        #[must_use]
        pub fn calls(&self) -> Vec<BindingCallEvent> {
            self.calls.lock().map(|g| g.clone()).unwrap_or_default()
        }

        /// Number of JS-to-Rust calls captured so far.
        #[must_use]
        pub fn call_count(&self) -> usize {
            self.calls.lock().map(|g| g.len()).unwrap_or(0)
        }

        /// Poll until at least `min_calls` invocations arrive or `timeout_ms` elapses.
        pub async fn wait_for_calls(
            &self,
            min_calls: usize,
            timeout_ms: u64,
        ) -> ProbarResult<Vec<BindingCallEvent>> {
            let deadline = Instant::now() + Duration::from_millis(timeout_ms.max(20));
            loop {
                let current = self.calls();
                if current.len() >= min_calls {
                    return Ok(current);
                }
                if Instant::now() >= deadline {
                    return Err(page_err(format!(
                        "Timed out waiting for {min_calls} call(s) to binding {:?} (got {})",
                        self.binding_name,
                        current.len()
                    )));
                }
                tokio::time::sleep(Duration::from_millis(15)).await;
            }
        }

        /// Stop listening and return all captured calls.
        #[must_use]
        pub fn stop(self) -> Vec<BindingCallEvent> {
            let out = self.calls();
            self.task.abort();
            out
        }
    }

    impl Drop for CdpBindingBridge {
        fn drop(&mut self) {
            self.task.abort();
            let page = self.inner.clone();
            let name = self.binding_name.clone();
            if let Ok(handle) = tokio::runtime::Handle::try_current() {
                handle.spawn(async move {
                    let _ = page.execute(RemoveBindingParams::new(name)).await;
                });
            }
        }
    }

    impl Page {
        /// Expose a named JavaScript-to-Rust binding on `window.<name>(payload)` via
        /// CDP `Runtime.addBinding` + `EventBindingCalled` (Playwright `exposeBinding` parity).
        pub async fn expose_rust_binding(&self, name: &str) -> ProbarResult<CdpBindingBridge> {
            if name.is_empty()
                || !name
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '$')
            {
                return Err(page_err(format!("Invalid JS binding identifier {name:?}")));
            }
            let inner_guard = self
                .cdp_page()
                .await
                .ok_or_else(|| page_err("expose_rust_binding requires live CDP page"))?;
            let inner = inner_guard.clone();
            drop(inner_guard);
            inner
                .execute(RuntimeEnableParams::default())
                .await
                .map_err(|e| page_err(format!("Runtime.enable failed: {e}")))?;

            let mut events = inner
                .event_listener::<EventBindingCalled>()
                .await
                .map_err(|e| page_err(format!("EventBindingCalled listener failed: {e}")))?;
            inner
                .execute(AddBindingParams::new(name))
                .await
                .map_err(|e| page_err(format!("Runtime.addBinding({name:?}) failed: {e}")))?;

            const MAX_CAPTURED_CALLS: usize = 4096;
            let calls = Arc::new(Mutex::new(Vec::<BindingCallEvent>::new()));
            let calls_bg = Arc::clone(&calls);
            let target_name = name.to_string();
            let task = tokio::spawn(async move {
                while let Some(ev) = events.next().await {
                    if ev.name == target_name {
                        if let Ok(mut g) = calls_bg.lock() {
                            if g.len() < MAX_CAPTURED_CALLS {
                                g.push(BindingCallEvent {
                                    name: ev.name.clone(),
                                    payload: ev.payload.clone(),
                                });
                            }
                        }
                    }
                }
            });

            Ok(CdpBindingBridge {
                binding_name: name.to_string(),
                inner,
                calls,
                task,
            })
        }

        /// Configure Chromium to save browser downloads into `download_dir` with CDP
        /// download events enabled (`Browser.setDownloadBehavior`).
        pub async fn configure_download_behavior(&self, download_dir: &Path) -> ProbarResult<()> {
            tokio::fs::create_dir_all(download_dir).await.map_err(|e| {
                page_err(format!(
                    "configure_download_behavior create_dir_all {:?} failed: {e}",
                    download_dir
                ))
            })?;
            let abs = tokio::fs::canonicalize(download_dir).await.map_err(|e| {
                page_err(format!(
                    "configure_download_behavior canonicalize {:?} failed: {e}",
                    download_dir
                ))
            })?;
            let path_str = abs
                .to_str()
                .ok_or_else(|| {
                    page_err(format!(
                        "configure_download_behavior non-UTF-8 path: {:?}",
                        abs
                    ))
                })?
                .to_owned();
            let inner = self
                .cdp_page()
                .await
                .ok_or_else(|| page_err("set_download_directory requires live CDP page"))?;
            let params = SetDownloadBehaviorParams::builder()
                .behavior(SetDownloadBehaviorBehavior::Allow)
                .download_path(path_str)
                .events_enabled(true)
                .build()
                .map_err(|e| page_err(format!("SetDownloadBehaviorParams build: {e}")))?;
            inner
                .execute(params)
                .await
                .map_err(|e| page_err(format!("Browser.setDownloadBehavior failed: {e}")))?;
            Ok(())
        }

        /// Register JavaScript that executes on every new document BEFORE any page or WASM
        /// script runs via CDP `Page.addScriptToEvaluateOnNewDocument` (Playwright `addInitScript` parity).
        pub async fn add_init_script_on_new_document(&self, source: &str) -> ProbarResult<String> {
            let inner = self.cdp_page().await.ok_or_else(|| {
                page_err("add_init_script_on_new_document requires live CDP page")
            })?;
            let resp = inner
                .execute(AddScriptToEvaluateOnNewDocumentParams::new(source))
                .await
                .map_err(|e| {
                    page_err(format!("Page.addScriptToEvaluateOnNewDocument failed: {e}"))
                })?;
            Ok(resp.identifier.as_ref().to_string())
        }

        /// Hide or restore browser scrollbars via CDP `Emulation.setScrollbarsHidden`
        /// for pixel-deterministic visual regression screenshots.
        pub async fn set_scrollbars_hidden(&self, hidden: bool) -> ProbarResult<()> {
            let inner = self
                .cdp_page()
                .await
                .ok_or_else(|| page_err("set_scrollbars_hidden requires live CDP page"))?;
            inner
                .execute(SetScrollbarsHiddenParams::new(hidden))
                .await
                .map_err(|e| page_err(format!("Emulation.setScrollbarsHidden failed: {e}")))?;
            Ok(())
        }
    }
}

#[cfg(feature = "browser")]
pub use bindings_impl::CdpBindingBridge;

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn download_waiter_rejects_traversal_and_detects_ready_file() {
        let dir = std::env::temp_dir().join("probar_wave19_dl_unit");
        let _ = std::fs::create_dir_all(&dir);
        assert!(wait_for_downloaded_file(&dir, "../etc/passwd", 50)
            .await
            .is_err());
        let file = dir.join("ok.txt");
        std::fs::write(&file, b"hello").unwrap();
        let rec = wait_for_downloaded_file(&dir, "ok.txt", 200).await.unwrap();
        assert_eq!(rec.filename, "ok.txt");
        assert_eq!(rec.size_bytes, 5);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
