//! Wave 32: PWA Service Worker, CacheStorage, IndexedDB Inspector & Origin Storage
//! Reset (`inspect_service_workers`, `list_cache_storage_names`, `list_indexeddb_databases`,
//! `clear_origin_storage`, `validate_origin_for_storage_clear`) — Playwright + Lighthouse PWA
//! & CDP Storage domain parity.

use crate::result::{ProbarError, ProbarResult};
use serde::{Deserialize, Serialize};

#[cfg(feature = "browser")]
use crate::browser::Page;

/// Summary of an active or waiting Service Worker registration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ServiceWorkerSummary {
    /// Registration scope URL.
    pub scope: String,
    /// Active worker script URL (empty if not active).
    pub active_script_url: String,
    /// Active worker state (`"activated"`, `"installing"`, `"waiting"`, or `"none"`).
    pub state: String,
}

/// Summary of an IndexedDB database reported by `indexedDB.databases()`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IndexedDbInfo {
    /// Database name.
    pub name: String,
    /// Database schema version.
    pub version: u64,
}

/// Validate that `origin` is a well-formed `http://host[:port]` or `https://host[:port]` origin
/// with no path, query, fragment, credentials, or control characters.
///
/// # Errors
/// Returns `ProbarError::PageError` when `origin` is malformed.
pub fn validate_origin_for_storage_clear(origin: &str) -> ProbarResult<()> {
    let trimmed = origin.trim();
    let authority = trimmed
        .strip_prefix("http://")
        .or_else(|| trimmed.strip_prefix("https://"))
        .ok_or_else(|| ProbarError::PageError {
            message: format!("validate_origin_for_storage_clear: invalid scheme in {origin:?}"),
        })?;
    if authority.is_empty()
        || authority
            .chars()
            .any(|c| c.is_whitespace() || c.is_control() || matches!(c, '/' | '?' | '#' | '@'))
    {
        return Err(ProbarError::PageError {
            message: format!("validate_origin_for_storage_clear: invalid authority in {origin:?}"),
        });
    }
    if let Some((host, port_str)) = authority.rsplit_once(':') {
        if host.is_empty() || port_str.parse::<u16>().is_err() {
            return Err(ProbarError::PageError {
                message: format!(
                    "validate_origin_for_storage_clear: invalid host/port in {origin:?}"
                ),
            });
        }
    }
    Ok(())
}

#[cfg(feature = "browser")]
mod pwa_impl {
    use super::*;
    use chromiumoxide::cdp::browser_protocol::storage::ClearDataForOriginParams;

    fn page_err(message: impl Into<String>) -> ProbarError {
        ProbarError::PageError {
            message: message.into(),
        }
    }

    impl Page {
        /// Inspect registered Service Workers on the current origin via `navigator.serviceWorker.getRegistrations()`.
        pub async fn inspect_service_workers(&self) -> ProbarResult<Vec<ServiceWorkerSummary>> {
            let raw: String = self
                .eval_wasm(
                    r#"(() => {
  if (!navigator.serviceWorker || typeof navigator.serviceWorker.getRegistrations !== "function") {
    return "[]";
  }
  return navigator.serviceWorker.getRegistrations().then((regs) => JSON.stringify(regs.map((r) => ({
    scope: String(r.scope || ""),
    active_script_url: r.active ? String(r.active.scriptURL || "") : "",
    state: r.active ? String(r.active.state || "unknown") : (r.waiting ? "waiting" : (r.installing ? "installing" : "none"))
  }))));
})()"#,
                )
                .await?;
            serde_json::from_str(&raw)
                .map_err(|e| page_err(format!("inspect_service_workers parse: {e}")))
        }

        /// List CacheStorage bucket names on the current origin via `window.caches.keys()`.
        pub async fn list_cache_storage_names(&self) -> ProbarResult<Vec<String>> {
            let raw: String = self
                .eval_wasm(
                    r#"(() => {
  if (typeof caches === "undefined" || typeof caches.keys !== "function") return "[]";
  return caches.keys().then((ks) => JSON.stringify(ks.slice().sort()));
})()"#,
                )
                .await?;
            serde_json::from_str(&raw)
                .map_err(|e| page_err(format!("list_cache_storage_names parse: {e}")))
        }

        /// List IndexedDB databases on the current origin via `indexedDB.databases()`.
        pub async fn list_indexeddb_databases(&self) -> ProbarResult<Vec<IndexedDbInfo>> {
            let raw: String = self
                .eval_wasm(
                    r#"(() => {
  if (typeof indexedDB === "undefined" || typeof indexedDB.databases !== "function") return "[]";
  return indexedDB.databases().then((dbs) => JSON.stringify(dbs.map((d) => ({
    name: String(d.name || ""),
    version: Number(d.version || 0)
  }))));
})()"#,
                )
                .await?;
            serde_json::from_str(&raw)
                .map_err(|e| page_err(format!("list_indexeddb_databases parse: {e}")))
        }

        /// Clear all browser storage (cookies, localStorage, IndexedDB, CacheStorage, service workers)
        /// for `origin` via CDP `Storage.clearDataForOrigin`.
        pub async fn clear_origin_storage(&self, origin: &str) -> ProbarResult<()> {
            validate_origin_for_storage_clear(origin)?;
            let cdp = self
                .cdp_page()
                .await
                .ok_or_else(|| page_err("clear_origin_storage: no CDP page connected"))?;
            tokio::time::timeout(
                std::time::Duration::from_secs(10),
                cdp.execute(ClearDataForOriginParams::new(origin.trim(), "all")),
            )
            .await
            .map_err(|_| page_err("Storage.clearDataForOrigin timed out after 10s"))?
            .map_err(|e| page_err(format!("Storage.clearDataForOrigin failed: {e}")))?;
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_validate_origin_for_storage_clear() {
        assert!(validate_origin_for_storage_clear("http://127.0.0.1:18780").is_ok());
        assert!(validate_origin_for_storage_clear("https://example.org").is_ok());
        assert!(validate_origin_for_storage_clear("").is_err());
        assert!(validate_origin_for_storage_clear("file:///etc/passwd").is_err());
        assert!(validate_origin_for_storage_clear("http://a b").is_err());
    }
}
