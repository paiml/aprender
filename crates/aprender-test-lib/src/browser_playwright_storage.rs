//! Wave 17: Playwright `storageState` Save/Restore (`export_storage_state`,
//! `import_storage_state`, `save_storage_state_json`, `load_storage_state_json`),
//! CDP MHTML Snapshot Archiver (`capture_mhtml_snapshot`), Vision Deficiency
//! Emulation (`emulate_vision_deficiency`), and CPU Throttling
//! (`set_cpu_throttling_rate`).

use crate::result::{ProbarError, ProbarResult};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

#[cfg(feature = "browser")]
use crate::browser::Page;

/// Serializable browser cookie record matching Playwright `storageState.cookies`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CookieRecord {
    /// Cookie name.
    pub name: String,
    /// Cookie value.
    pub value: String,
    /// Cookie domain.
    pub domain: String,
    /// Cookie path.
    pub path: String,
    /// Whether the cookie requires HTTPS.
    pub secure: bool,
    /// Whether the cookie is inaccessible to `document.cookie`.
    pub http_only: bool,
}

/// Serializable per-origin Web Storage snapshot (`localStorage` + `sessionStorage`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OriginStorageEntry {
    /// Security origin (e.g. `"http://127.0.0.1:8080"`).
    pub origin: String,
    /// Deterministic sorted `localStorage` entries.
    pub local_storage: BTreeMap<String, String>,
    /// Deterministic sorted `sessionStorage` entries.
    pub session_storage: BTreeMap<String, String>,
}

/// Complete browser authentication & storage snapshot (Playwright `storageState` parity).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StorageStateSnapshot {
    /// Captured browser cookies.
    pub cookies: Vec<CookieRecord>,
    /// Captured per-origin Web Storage entries.
    pub origins: Vec<OriginStorageEntry>,
}

/// Persist a [`StorageStateSnapshot`] as formatted JSON on disk (0600 on Unix).
pub fn save_storage_state_json(state: &StorageStateSnapshot, path: &Path) -> ProbarResult<()> {
    let json = serde_json::to_string_pretty(state).map_err(|e| ProbarError::PageError {
        message: format!("save_storage_state_json serialize failed: {e}"),
    })?;
    std::fs::write(path, json).map_err(|e| ProbarError::PageError {
        message: format!("save_storage_state_json write {:?} failed: {e}", path),
    })?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600));
    }
    Ok(())
}

/// Load a previously saved [`StorageStateSnapshot`] JSON file from disk.
pub fn load_storage_state_json(path: &Path) -> ProbarResult<StorageStateSnapshot> {
    let raw = std::fs::read_to_string(path).map_err(|e| ProbarError::PageError {
        message: format!("load_storage_state_json read {:?} failed: {e}", path),
    })?;
    serde_json::from_str(&raw).map_err(|e| ProbarError::PageError {
        message: format!("load_storage_state_json parse failed: {e}"),
    })
}

#[cfg(feature = "browser")]
mod storage_impl {
    use super::*;
    use chromiumoxide::cdp::browser_protocol::emulation::{
        SetCpuThrottlingRateParams, SetEmulatedVisionDeficiencyParams,
        SetEmulatedVisionDeficiencyType,
    };
    use chromiumoxide::cdp::browser_protocol::network::{
        CookieParam, GetCookiesParams, SetCookiesParams,
    };
    use chromiumoxide::cdp::browser_protocol::page::{
        CaptureSnapshotFormat, CaptureSnapshotParams,
    };

    fn page_err(message: impl Into<String>) -> ProbarError {
        ProbarError::PageError {
            message: message.into(),
        }
    }

    fn parse_vision_deficiency(name: &str) -> ProbarResult<SetEmulatedVisionDeficiencyType> {
        match name {
            "none" => Ok(SetEmulatedVisionDeficiencyType::None),
            "blurredVision" => Ok(SetEmulatedVisionDeficiencyType::BlurredVision),
            "reducedContrast" => Ok(SetEmulatedVisionDeficiencyType::ReducedContrast),
            "achromatopsia" => Ok(SetEmulatedVisionDeficiencyType::Achromatopsia),
            "deuteranopia" => Ok(SetEmulatedVisionDeficiencyType::Deuteranopia),
            "protanopia" => Ok(SetEmulatedVisionDeficiencyType::Protanopia),
            "tritanopia" => Ok(SetEmulatedVisionDeficiencyType::Tritanopia),
            other => Err(page_err(format!(
                "Unsupported vision deficiency {other:?}; expected none|blurredVision|reducedContrast|achromatopsia|deuteranopia|protanopia|tritanopia"
            ))),
        }
    }

    impl Page {
        /// Export cookies (`Network.getCookies`) + active origin `localStorage` and
        /// `sessionStorage` into a Playwright-compatible [`StorageStateSnapshot`].
        pub async fn export_storage_state(&self) -> ProbarResult<StorageStateSnapshot> {
            let inner = self
                .cdp_page()
                .await
                .ok_or_else(|| page_err("export_storage_state requires live CDP page"))?;
            let resp = inner
                .execute(GetCookiesParams::default())
                .await
                .map_err(|e| page_err(format!("Network.getCookies failed: {e}")))?;
            let cookies: Vec<CookieRecord> = resp
                .cookies
                .iter()
                .map(|c| CookieRecord {
                    name: c.name.clone(),
                    value: c.value.clone(),
                    domain: c.domain.clone(),
                    path: c.path.clone(),
                    secure: c.secure,
                    http_only: c.http_only,
                })
                .collect();
            drop(inner);

            let storage_json: String = self
                .eval_wasm(
                    r#"(() => {
  const ls = {};
  for (let i = 0; i < localStorage.length; i++) {
    const k = localStorage.key(i);
    if (k !== null) ls[k] = localStorage.getItem(k) ?? "";
  }
  const ss = {};
  for (let i = 0; i < sessionStorage.length; i++) {
    const k = sessionStorage.key(i);
    if (k !== null) ss[k] = sessionStorage.getItem(k) ?? "";
  }
  return JSON.stringify({ origin: location.origin, local_storage: ls, session_storage: ss });
})()"#,
                )
                .await?;
            let entry: OriginStorageEntry = serde_json::from_str(&storage_json).map_err(|e| {
                page_err(format!(
                    "export_storage_state parse web storage failed: {e}"
                ))
            })?;

            Ok(StorageStateSnapshot {
                cookies,
                origins: vec![entry],
            })
        }

        /// Restore cookies (`Network.setCookies`) and active origin `localStorage`/`sessionStorage`
        /// from a [`StorageStateSnapshot`], returning the total number of restored items.
        pub async fn import_storage_state(
            &self,
            state: &StorageStateSnapshot,
        ) -> ProbarResult<usize> {
            let inner = self
                .cdp_page()
                .await
                .ok_or_else(|| page_err("import_storage_state requires live CDP page"))?;
            let mut restored = 0usize;
            if !state.cookies.is_empty() {
                let mut params = Vec::with_capacity(state.cookies.len());
                for c in &state.cookies {
                    let cp = CookieParam::builder()
                        .name(c.name.clone())
                        .value(c.value.clone())
                        .domain(c.domain.clone())
                        .path(c.path.clone())
                        .secure(c.secure)
                        .http_only(c.http_only)
                        .build()
                        .map_err(|e| page_err(format!("CookieParam build failed: {e}")))?;
                    params.push(cp);
                }
                inner
                    .execute(SetCookiesParams::new(params))
                    .await
                    .map_err(|e| page_err(format!("Network.setCookies failed: {e}")))?;
                restored += state.cookies.len();
            }
            drop(inner);

            for origin_entry in &state.origins {
                let origin_json = serde_json::to_string(&origin_entry.origin)
                    .map_err(|e| page_err(format!("serialize origin: {e}")))?;
                let ls_json = serde_json::to_string(&origin_entry.local_storage)
                    .map_err(|e| page_err(format!("serialize localStorage: {e}")))?;
                let ss_json = serde_json::to_string(&origin_entry.session_storage)
                    .map_err(|e| page_err(format!("serialize sessionStorage: {e}")))?;
                let js = format!(
                    r#"(() => {{
  if (location.origin !== {origin_json}) return 0;
  const ls = {ls_json};
  for (const [k, v] of Object.entries(ls)) localStorage.setItem(k, v);
  const ss = {ss_json};
  for (const [k, v] of Object.entries(ss)) sessionStorage.setItem(k, v);
  return Object.keys(ls).length + Object.keys(ss).length;
}})()"#
                );
                let count: u64 = self.eval_wasm(&js).await?;
                restored += usize::try_from(count).unwrap_or(0);
            }
            Ok(restored)
        }

        /// Capture a complete self-contained RFC 2557 MHTML archive of the current page
        /// via CDP `Page.captureSnapshot`.
        pub async fn capture_mhtml_snapshot(&self) -> ProbarResult<String> {
            let inner = self
                .cdp_page()
                .await
                .ok_or_else(|| page_err("capture_mhtml_snapshot requires live CDP page"))?;
            let params = CaptureSnapshotParams::builder()
                .format(CaptureSnapshotFormat::Mhtml)
                .build();
            let resp = inner
                .execute(params)
                .await
                .map_err(|e| page_err(format!("Page.captureSnapshot failed: {e}")))?;
            Ok(resp.data.clone())
        }

        /// Emulate color vision deficiencies via CDP `Emulation.setEmulatedVisionDeficiency`
        /// (`"none"`, `"blurredVision"`, `"reducedContrast"`, `"achromatopsia"`,
        /// `"deuteranopia"`, `"protanopia"`, `"tritanopia"`).
        pub async fn emulate_vision_deficiency(&self, deficiency: &str) -> ProbarResult<()> {
            let kind = parse_vision_deficiency(deficiency)?;
            let inner = self
                .cdp_page()
                .await
                .ok_or_else(|| page_err("emulate_vision_deficiency requires live CDP page"))?;
            inner
                .execute(SetEmulatedVisionDeficiencyParams::new(kind))
                .await
                .map_err(|e| {
                    page_err(format!("Emulation.setEmulatedVisionDeficiency failed: {e}"))
                })?;
            Ok(())
        }

        /// Throttle main-thread CPU execution via CDP `Emulation.setCpuThrottlingRate`
        /// (`1.0` = no throttle, `4.0` = 4x slowdown for Lighthouse / WASM stress tests).
        pub async fn set_cpu_throttling_rate(&self, rate: f64) -> ProbarResult<()> {
            if !rate.is_finite() || rate < 1.0 {
                return Err(page_err(format!(
                    "CPU throttling rate must be finite and >= 1.0, got {rate}"
                )));
            }
            let inner = self
                .cdp_page()
                .await
                .ok_or_else(|| page_err("set_cpu_throttling_rate requires live CDP page"))?;
            inner
                .execute(SetCpuThrottlingRateParams::new(rate))
                .await
                .map_err(|e| page_err(format!("Emulation.setCpuThrottlingRate failed: {e}")))?;
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn storage_state_roundtrips_json_file() {
        let mut ls = BTreeMap::new();
        ls.insert("token".into(), "jwt-123".into());
        let mut ss = BTreeMap::new();
        ss.insert("tab".into(), "overview".into());
        let snap = StorageStateSnapshot {
            cookies: vec![CookieRecord {
                name: "sid".into(),
                value: "abc".into(),
                domain: "127.0.0.1".into(),
                path: "/".into(),
                secure: false,
                http_only: true,
            }],
            origins: vec![OriginStorageEntry {
                origin: "http://127.0.0.1:8080".into(),
                local_storage: ls,
                session_storage: ss,
            }],
        };
        let tmp = std::env::temp_dir().join("probar_wave17_storage_test.json");
        save_storage_state_json(&snap, &tmp).unwrap();
        let loaded = load_storage_state_json(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);
        assert_eq!(loaded, snap);
    }
}
