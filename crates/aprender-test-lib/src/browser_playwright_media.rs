//! Wave 23: Forced-Colors / High-Contrast Emulation (`set_forced_colors_emulation`),
//! WebFont Readiness Waiter (`wait_for_fonts_ready`), Deterministic CSS Animation
//! Freezing (`pause_all_css_animations`), Scoped Cookie Retrieval (`get_cookies_for_urls`),
//! and Browser Cookie/Cache Clearing (`clear_browser_cookies`, `clear_browser_cache`) —
//! Playwright `emulateMedia(forcedColors)`, `clearCookies`, and deterministic visual
//! regression parity.

use crate::browser_playwright_storage::CookieRecord;
use crate::result::{ProbarError, ProbarResult};
use std::time::{Duration, Instant};

#[cfg(feature = "browser")]
use crate::browser::Page;

/// Validate `forced-colors` (`"active"` | `"none"`) and `prefers-contrast`
/// (`"more"` | `"less"` | `"no-preference"` | `"custom"`) media feature values.
pub fn validate_contrast_media_values(
    forced_colors: &str,
    prefers_contrast: Option<&str>,
) -> ProbarResult<()> {
    if !matches!(forced_colors, "active" | "none") {
        return Err(ProbarError::PageError {
            message: format!(
                "Invalid forced-colors value {forced_colors:?}; expected \"active\" or \"none\""
            ),
        });
    }
    if let Some(pc) = prefers_contrast {
        if !matches!(pc, "more" | "less" | "no-preference" | "custom") {
            return Err(ProbarError::PageError {
                message: format!(
                    "Invalid prefers-contrast value {pc:?}; expected more|less|no-preference|custom"
                ),
            });
        }
    }
    Ok(())
}

#[cfg(feature = "browser")]
mod media_impl {
    use super::*;
    use chromiumoxide::cdp::browser_protocol::emulation::{MediaFeature, SetEmulatedMediaParams};
    use chromiumoxide::cdp::browser_protocol::network::{
        ClearBrowserCacheParams, ClearBrowserCookiesParams, GetCookiesParams,
    };

    fn page_err(message: impl Into<String>) -> ProbarError {
        ProbarError::PageError {
            message: message.into(),
        }
    }

    impl Page {
        /// Emulate `forced-colors` (`"active"` | `"none"`) and optional `prefers-contrast`
        /// via CDP `Emulation.setEmulatedMedia` (WCAG High Contrast testing).
        pub async fn set_forced_colors_emulation(
            &self,
            forced_colors: &str,
            prefers_contrast: Option<&str>,
        ) -> ProbarResult<()> {
            validate_contrast_media_values(forced_colors, prefers_contrast)?;
            let inner = self
                .cdp_page()
                .await
                .ok_or_else(|| page_err("set_forced_colors_emulation requires live CDP page"))?;
            let mut features = vec![MediaFeature::new("forced-colors", forced_colors)];
            if let Some(pc) = prefers_contrast {
                features.push(MediaFeature::new("prefers-contrast", pc));
            }
            let params = SetEmulatedMediaParams::builder().features(features).build();
            inner
                .execute(params)
                .await
                .map_err(|e| page_err(format!("Emulation.setEmulatedMedia failed: {e}")))?;
            Ok(())
        }

        /// Wait until `document.fonts.ready` resolves and return the count of loaded web fonts
        /// (eliminates FOUT flake before visual regression screenshots).
        pub async fn wait_for_fonts_ready(&self, timeout_ms: u64) -> ProbarResult<usize> {
            let budget = Duration::from_millis(timeout_ms.max(50));
            let js = r#"(async () => {
  if (!document.fonts || !document.fonts.ready) return 0;
  await document.fonts.ready;
  let loaded = 0;
  document.fonts.forEach(f => { if (f.status === "loaded") loaded++; });
  return loaded;
})()"#;
            let count = tokio::time::timeout(budget, self.eval_wasm::<u64>(js))
                .await
                .map_err(|_| {
                    page_err(format!(
                        "wait_for_fonts_ready timed out after {timeout_ms}ms"
                    ))
                })??;
            Ok(usize::try_from(count).unwrap_or(0))
        }

        /// Pause all active CSS/Web Animations (`document.getAnimations()`) for deterministic
        /// pixel-perfect visual regression captures, returning how many animations were paused.
        pub async fn pause_all_css_animations(&self) -> ProbarResult<usize> {
            let js = r#"(() => {
  if (typeof document.getAnimations !== "function") return 0;
  const anims = document.getAnimations();
  for (const a of anims) { try { a.pause(); } catch (_) {} }
  return anims.length;
})()"#;
            let count: u64 = self.eval_wasm(js).await?;
            Ok(usize::try_from(count).unwrap_or(0))
        }

        /// Retrieve cookies scoped to specific `urls` via CDP `Network.getCookies`
        /// (Playwright `context.cookies(urls)` parity).
        pub async fn get_cookies_for_urls(
            &self,
            urls: &[String],
        ) -> ProbarResult<Vec<CookieRecord>> {
            let inner = self
                .cdp_page()
                .await
                .ok_or_else(|| page_err("get_cookies_for_urls requires live CDP page"))?;
            let params = if urls.is_empty() {
                GetCookiesParams::default()
            } else {
                GetCookiesParams::builder().urls(urls.to_vec()).build()
            };
            let resp = inner
                .execute(params)
                .await
                .map_err(|e| page_err(format!("Network.getCookies(urls) failed: {e}")))?;
            Ok(resp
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
                .collect())
        }

        /// Clear all browser cookies via CDP `Network.clearBrowserCookies`
        /// (Playwright `context.clearCookies()` parity).
        pub async fn clear_browser_cookies(&self) -> ProbarResult<()> {
            let _t0 = Instant::now();
            let inner = self
                .cdp_page()
                .await
                .ok_or_else(|| page_err("clear_browser_cookies requires live CDP page"))?;
            inner
                .execute(ClearBrowserCookiesParams::default())
                .await
                .map_err(|e| page_err(format!("Network.clearBrowserCookies failed: {e}")))?;
            Ok(())
        }

        /// Clear the HTTP disk/memory cache via CDP `Network.clearBrowserCache`
        /// for deterministic cold-load performance testing.
        pub async fn clear_browser_cache(&self) -> ProbarResult<()> {
            let inner = self
                .cdp_page()
                .await
                .ok_or_else(|| page_err("clear_browser_cache requires live CDP page"))?;
            inner
                .execute(ClearBrowserCacheParams::default())
                .await
                .map_err(|e| page_err(format!("Network.clearBrowserCache failed: {e}")))?;
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contrast_media_validator_enforces_strict_allowlist() {
        assert!(validate_contrast_media_values("active", Some("more")).is_ok());
        assert!(validate_contrast_media_values("none", None).is_ok());
        assert!(validate_contrast_media_values("bogus", None).is_err());
        assert!(validate_contrast_media_values("active", Some("ultra")).is_err());
    }
}
