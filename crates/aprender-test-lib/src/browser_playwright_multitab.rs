//! Wave 33: Multi-Tab / Popup Lifecycle & Cross-Tab Storage Sync Verification
//! (`open_new_tab_and_navigate`, `count_open_pages`, `verify_cross_tab_storage_sync`,
//! `validate_storage_sync_key`) — Playwright `context.newPage()` / `waitForEvent('page')`
//! & multi-tab state synchronization parity.

use crate::result::{ProbarError, ProbarResult};

#[cfg(feature = "browser")]
use crate::browser::{Browser, Page};

/// Maximum allowed key length for cross-tab storage sync probes.
const MAX_SYNC_KEY_LEN: usize = 256;

/// Validate that a `localStorage` sync probe key is non-empty and `<= 256` bytes.
///
/// # Errors
/// Returns `ProbarError::PageError` when `key` is empty or exceeds 256 bytes.
pub fn validate_storage_sync_key(key: &str) -> ProbarResult<()> {
    if key.is_empty() || key.len() > MAX_SYNC_KEY_LEN {
        return Err(ProbarError::PageError {
            message: format!(
                "validate_storage_sync_key: key length {} out of bounds [1, {MAX_SYNC_KEY_LEN}]",
                key.len()
            ),
        });
    }
    Ok(())
}

#[cfg(feature = "browser")]
mod multitab_impl {
    use super::*;

    fn page_err(message: impl Into<String>) -> ProbarError {
        ProbarError::PageError {
            message: message.into(),
        }
    }

    impl Browser {
        /// Open a new tab in the browser, navigate it to `url`, and return the live [`Page`].
        pub async fn open_new_tab_and_navigate(&self, url: &str) -> ProbarResult<Page> {
            let mut tab = self.new_page().await?;
            tab.goto(url).await?;
            Ok(tab)
        }

        /// Return the current number of open pages/tabs in this browser instance.
        pub async fn count_open_pages(&self) -> ProbarResult<usize> {
            self.page_count().await
        }
    }

    impl Page {
        /// Write `localStorage[key] = value` on `self` and verify that `peer` (another tab
        /// on the same origin) immediately observes the exact synced value, then clean up `key`.
        pub async fn verify_cross_tab_storage_sync(
            &self,
            peer: &Page,
            key: &str,
            value: &str,
        ) -> ProbarResult<bool> {
            validate_storage_sync_key(key)?;
            let key_json = serde_json::to_string(key)
                .map_err(|e| page_err(format!("verify_cross_tab_storage_sync key encode: {e}")))?;
            let val_json = serde_json::to_string(value)
                .map_err(|e| page_err(format!("verify_cross_tab_storage_sync val encode: {e}")))?;

            let set_js = format!(
                "(() => {{ localStorage.setItem({key_json}, {val_json}); return 'ok'; }})()"
            );
            let _: String = self.eval_wasm(&set_js).await?;

            let get_js = format!(
                "(() => {{ const v = localStorage.getItem({key_json}); return JSON.stringify({{ present: v !== null, value: v ?? '' }}); }})()"
            );
            let peer_res: ProbarResult<String> = peer.eval_wasm(&get_js).await;

            let cleanup_js =
                format!("(() => {{ localStorage.removeItem({key_json}); return 'ok'; }})()");
            let _ = self.eval_wasm::<String>(&cleanup_js).await;

            #[derive(serde::Deserialize)]
            struct RawSyncProbe {
                present: bool,
                value: String,
            }
            let raw = peer_res?;
            let parsed: RawSyncProbe = serde_json::from_str(&raw)
                .map_err(|e| page_err(format!("verify_cross_tab_storage_sync parse: {e}")))?;
            Ok(parsed.present && parsed.value == value)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_validate_storage_sync_key_bounds() {
        assert!(validate_storage_sync_key("probar_sync_key").is_ok());
        assert!(validate_storage_sync_key("").is_err());
        assert!(validate_storage_sync_key(&"x".repeat(300)).is_err());
    }
}
