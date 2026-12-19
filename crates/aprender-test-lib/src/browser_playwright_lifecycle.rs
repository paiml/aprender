//! Wave 24: Real CDP Navigation History (`go_back_history`, `go_forward_history`),
//! Hard/Soft Page Reload (`reload_page`), Focused Active-Element Inspection
//! (`active_element_info`, `ActiveElementInfo`), and Modifier Keyboard Shortcuts
//! (`dispatch_keyboard_shortcut`) — Playwright `page.goBack()`, `page.goForward()`,
//! `page.reload()`, `toBeFocused()`, and `keyboard.press("Control+k")` parity.

use crate::result::{ProbarError, ProbarResult};
use serde::{Deserialize, Serialize};

#[cfg(feature = "browser")]
use crate::browser::Page;

/// Snapshot of `document.activeElement` for WCAG focus & roving-tabindex assertions.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActiveElementInfo {
    /// Uppercase HTML tag name (e.g. `"INPUT"`, `"BUTTON"`, `"BODY"`).
    pub tag: String,
    /// DOM `id` attribute (empty if unset).
    pub id: String,
    /// ARIA `role` attribute (empty if unset).
    pub role: String,
    /// `aria-label` attribute (empty if unset).
    pub aria_label: String,
    /// Effective `tabIndex`.
    pub tab_index: i32,
}

/// Compute CDP `Input.dispatchKeyEvent` modifier bitmask (`Alt=1, Ctrl=2, Meta=4, Shift=8`).
#[must_use]
pub const fn keyboard_modifier_mask(ctrl: bool, shift: bool, alt: bool, meta: bool) -> i64 {
    (if alt { 1 } else { 0 })
        | (if ctrl { 2 } else { 0 })
        | (if meta { 4 } else { 0 })
        | (if shift { 8 } else { 0 })
}

#[cfg(feature = "browser")]
mod lifecycle_impl {
    use super::*;
    use chromiumoxide::cdp::browser_protocol::input::{
        DispatchKeyEventParams, DispatchKeyEventType,
    };
    use chromiumoxide::cdp::browser_protocol::page::{
        GetNavigationHistoryParams, NavigateToHistoryEntryParams, ReloadParams,
    };

    fn page_err(message: impl Into<String>) -> ProbarError {
        ProbarError::PageError {
            message: message.into(),
        }
    }

    impl Page {
        /// Navigate one step backward in browser session history via CDP
        /// `Page.getNavigationHistory` + `Page.navigateToHistoryEntry` (`page.goBack()`).
        /// Returns `Ok(true)` if a previous entry existed and navigation succeeded.
        pub async fn go_back_history(&self) -> ProbarResult<bool> {
            let inner = self
                .cdp_page()
                .await
                .ok_or_else(|| page_err("go_back_history requires live CDP page"))?;
            let hist = inner
                .execute(GetNavigationHistoryParams::default())
                .await
                .map_err(|e| page_err(format!("Page.getNavigationHistory failed: {e}")))?;
            if hist.current_index <= 0 {
                return Ok(false);
            }
            let prev_idx = usize::try_from(hist.current_index - 1).unwrap_or(0);
            let Some(entry) = hist.entries.get(prev_idx) else {
                return Ok(false);
            };
            inner
                .execute(NavigateToHistoryEntryParams::new(entry.id))
                .await
                .map_err(|e| page_err(format!("Page.navigateToHistoryEntry(back) failed: {e}")))?;
            Ok(true)
        }

        /// Navigate one step forward in browser session history via CDP
        /// `Page.getNavigationHistory` + `Page.navigateToHistoryEntry` (`page.goForward()`).
        /// Returns `Ok(true)` if a next entry existed and navigation succeeded.
        pub async fn go_forward_history(&self) -> ProbarResult<bool> {
            let inner = self
                .cdp_page()
                .await
                .ok_or_else(|| page_err("go_forward_history requires live CDP page"))?;
            let hist = inner
                .execute(GetNavigationHistoryParams::default())
                .await
                .map_err(|e| page_err(format!("Page.getNavigationHistory failed: {e}")))?;
            let next_i64 = hist.current_index + 1;
            let Ok(next_idx) = usize::try_from(next_i64) else {
                return Ok(false);
            };
            let Some(entry) = hist.entries.get(next_idx) else {
                return Ok(false);
            };
            inner
                .execute(NavigateToHistoryEntryParams::new(entry.id))
                .await
                .map_err(|e| page_err(format!("Page.navigateToHistoryEntry(fwd) failed: {e}")))?;
            Ok(true)
        }

        /// Reload the current page via CDP `Page.reload` (`ignore_cache = true` forces a hard reload).
        pub async fn reload_page(&self, ignore_cache: bool) -> ProbarResult<()> {
            let inner = self
                .cdp_page()
                .await
                .ok_or_else(|| page_err("reload_page requires live CDP page"))?;
            let params = ReloadParams::builder().ignore_cache(ignore_cache).build();
            inner
                .execute(params)
                .await
                .map_err(|e| page_err(format!("Page.reload failed: {e}")))?;
            Ok(())
        }

        /// Inspect `document.activeElement` (tag, id, role, aria-label, tabIndex).
        pub async fn active_element_info(&self) -> ProbarResult<ActiveElementInfo> {
            let js = r#"(() => {
  const el = document.activeElement;
  if (!el) return JSON.stringify({ tag: "", id: "", role: "", aria_label: "", tab_index: -1 });
  return JSON.stringify({
    tag: String(el.tagName || ""),
    id: String(el.id || ""),
    role: String(el.getAttribute("role") || ""),
    aria_label: String(el.getAttribute("aria-label") || ""),
    tab_index: Number(el.tabIndex ?? -1)
  });
})()"#;
            let raw: String = self.eval_wasm(js).await?;
            serde_json::from_str(&raw)
                .map_err(|e| page_err(format!("active_element_info parse failed: {e}")))
        }

        /// Dispatch a real keyboard shortcut (`keyDown` + `keyUp`) with Ctrl/Shift/Alt/Meta
        /// modifiers via CDP `Input.dispatchKeyEvent` (e.g. `Ctrl+K`, `Escape`, `ArrowRight`).
        pub async fn dispatch_keyboard_shortcut(
            &self,
            key: &str,
            ctrl: bool,
            shift: bool,
            alt: bool,
            meta: bool,
        ) -> ProbarResult<()> {
            if key.is_empty() {
                return Err(page_err(
                    "dispatch_keyboard_shortcut requires non-empty key",
                ));
            }
            let mods = keyboard_modifier_mask(ctrl, shift, alt, meta);
            let (code, vk): (String, i64) = match key {
                "Escape" => ("Escape".into(), 27),
                "Enter" => ("Enter".into(), 13),
                "Tab" => ("Tab".into(), 9),
                "Backspace" => ("Backspace".into(), 8),
                "ArrowLeft" => ("ArrowLeft".into(), 37),
                "ArrowUp" => ("ArrowUp".into(), 38),
                "ArrowRight" => ("ArrowRight".into(), 39),
                "ArrowDown" => ("ArrowDown".into(), 40),
                k if k.len() == 1 => {
                    let b = k.as_bytes()[0].to_ascii_uppercase();
                    let c = if b.is_ascii_alphabetic() {
                        format!("Key{}", char::from(b))
                    } else if b.is_ascii_digit() {
                        format!("Digit{}", char::from(b))
                    } else {
                        k.to_string()
                    };
                    (c, i64::from(b))
                }
                other => (other.to_string(), 0),
            };
            let inner = self
                .cdp_page()
                .await
                .ok_or_else(|| page_err("dispatch_keyboard_shortcut requires live CDP page"))?;
            let mut down_b = DispatchKeyEventParams::builder()
                .r#type(DispatchKeyEventType::KeyDown)
                .key(key)
                .code(code.clone())
                .windows_virtual_key_code(vk)
                .modifiers(mods);
            if !ctrl && !alt && !meta && key.chars().count() == 1 {
                down_b = down_b.text(key);
            }
            let down = down_b
                .build()
                .map_err(|e| page_err(format!("DispatchKeyEventParams(down) build: {e}")))?;
            inner
                .execute(down)
                .await
                .map_err(|e| page_err(format!("Input.dispatchKeyEvent(keyDown) failed: {e}")))?;
            let up = DispatchKeyEventParams::builder()
                .r#type(DispatchKeyEventType::KeyUp)
                .key(key)
                .code(code)
                .windows_virtual_key_code(vk)
                .modifiers(mods)
                .build()
                .map_err(|e| page_err(format!("DispatchKeyEventParams(up) build: {e}")))?;
            inner
                .execute(up)
                .await
                .map_err(|e| page_err(format!("Input.dispatchKeyEvent(keyUp) failed: {e}")))?;
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn modifier_mask_and_active_element_roundtrip() {
        assert_eq!(keyboard_modifier_mask(false, false, false, false), 0);
        assert_eq!(keyboard_modifier_mask(true, false, false, false), 2);
        assert_eq!(keyboard_modifier_mask(true, true, true, true), 15);
        let info = ActiveElementInfo {
            tag: "INPUT".into(),
            id: "cmd-palette-input".into(),
            role: "combobox".into(),
            aria_label: "Search".into(),
            tab_index: 0,
        };
        let s = serde_json::to_string(&info).unwrap();
        let parsed: ActiveElementInfo = serde_json::from_str(&s).unwrap();
        assert_eq!(parsed, info);
    }
}
