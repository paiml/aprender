//! Wave 21: Live CDP Browser Permissions (`grant_browser_permissions`,
//! `reset_browser_permissions`), Mouse Wheel Scrolling (`mouse_wheel`),
//! Mobile Touch Tap (`tap_touch`), and Page Load-State Waiter
//! (`wait_for_load_state`, `LoadWaitState`) — Playwright `grantPermissions`,
//! `mouse.wheel`, `touchscreen.tap`, and `waitForLoadState` parity.

use crate::result::{ProbarError, ProbarResult};
use serde::{Deserialize, Serialize};
use std::time::{Duration, Instant};

#[cfg(feature = "browser")]
use crate::browser::Page;

/// Target lifecycle load state for [`Page::wait_for_load_state`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LoadWaitState {
    /// `document.readyState` is `"interactive"` or `"complete"`.
    DomContentLoaded,
    /// `document.readyState` is `"complete"`.
    Load,
    /// Document is `"complete"` and no new resource requests finished in the last 150ms.
    NetworkIdle,
}

/// Supported browser permission names for [`Page::grant_browser_permissions`].
pub const SUPPORTED_PERMISSIONS: &[&str] = &[
    "geolocation",
    "notifications",
    "clipboardReadWrite",
    "clipboardSanitizedWrite",
    "midi",
    "audioCapture",
    "videoCapture",
];

#[cfg(feature = "browser")]
mod input_impl {
    use super::*;
    use chromiumoxide::cdp::browser_protocol::browser::{
        GrantPermissionsParams, PermissionType, ResetPermissionsParams,
    };
    use chromiumoxide::cdp::browser_protocol::input::{
        DispatchMouseEventParams, DispatchMouseEventType, SynthesizeTapGestureParams,
    };

    fn page_err(message: impl Into<String>) -> ProbarError {
        ProbarError::PageError {
            message: message.into(),
        }
    }

    fn parse_permission(name: &str) -> ProbarResult<PermissionType> {
        match name {
            "geolocation" => Ok(PermissionType::Geolocation),
            "notifications" => Ok(PermissionType::Notifications),
            "clipboardReadWrite" => Ok(PermissionType::ClipboardReadWrite),
            "clipboardSanitizedWrite" => Ok(PermissionType::ClipboardSanitizedWrite),
            "midi" => Ok(PermissionType::Midi),
            "audioCapture" => Ok(PermissionType::AudioCapture),
            "videoCapture" => Ok(PermissionType::VideoCapture),
            other => Err(page_err(format!(
                "Unsupported browser permission {other:?}; expected one of {:?}",
                SUPPORTED_PERMISSIONS
            ))),
        }
    }

    impl Page {
        /// Grant one or more browser permissions via CDP `Browser.grantPermissions`
        /// (Playwright `context.grantPermissions()` parity).
        pub async fn grant_browser_permissions(
            &self,
            permissions: &[&str],
            origin: Option<&str>,
        ) -> ProbarResult<()> {
            if permissions.is_empty() {
                return Err(page_err(
                    "grant_browser_permissions requires >= 1 permission",
                ));
            }
            let mut parsed = Vec::with_capacity(permissions.len());
            for p in permissions {
                parsed.push(parse_permission(p)?);
            }
            let inner = self
                .cdp_page()
                .await
                .ok_or_else(|| page_err("grant_browser_permissions requires live CDP page"))?;
            let mut builder = GrantPermissionsParams::builder().permissions(parsed);
            if let Some(orig) = origin {
                builder = builder.origin(orig);
            }
            let params = builder
                .build()
                .map_err(|e| page_err(format!("GrantPermissionsParams build: {e}")))?;
            inner
                .execute(params)
                .await
                .map_err(|e| page_err(format!("Browser.grantPermissions failed: {e}")))?;
            Ok(())
        }

        /// Reset all granted browser permissions via CDP `Browser.resetPermissions`
        /// (Playwright `context.clearPermissions()` parity).
        pub async fn reset_browser_permissions(&self) -> ProbarResult<()> {
            let inner = self
                .cdp_page()
                .await
                .ok_or_else(|| page_err("reset_browser_permissions requires live CDP page"))?;
            inner
                .execute(ResetPermissionsParams::default())
                .await
                .map_err(|e| page_err(format!("Browser.resetPermissions failed: {e}")))?;
            Ok(())
        }

        /// Dispatch a real mouse wheel scroll event at `(x, y)` with `(delta_x, delta_y)`
        /// via CDP `Input.dispatchMouseEvent` (`mouseWheel`).
        pub async fn mouse_wheel(
            &self,
            x: f64,
            y: f64,
            delta_x: f64,
            delta_y: f64,
        ) -> ProbarResult<()> {
            if !x.is_finite() || !y.is_finite() || !delta_x.is_finite() || !delta_y.is_finite() {
                return Err(page_err(
                    "mouse_wheel coordinates and deltas must be finite",
                ));
            }
            let inner = self
                .cdp_page()
                .await
                .ok_or_else(|| page_err("mouse_wheel requires live CDP page"))?;
            let params = DispatchMouseEventParams::builder()
                .r#type(DispatchMouseEventType::MouseWheel)
                .x(x)
                .y(y)
                .delta_x(delta_x)
                .delta_y(delta_y)
                .build()
                .map_err(|e| page_err(format!("DispatchMouseEventParams build: {e}")))?;
            inner
                .execute(params)
                .await
                .map_err(|e| page_err(format!("Input.dispatchMouseEvent(wheel) failed: {e}")))?;
            Ok(())
        }

        /// Dispatch a mobile touchscreen tap (`touchStart` → `touchEnd`) at `(x, y)`
        /// via CDP `Input.synthesizeTapGesture` (Playwright `touchscreen.tap()` parity).
        pub async fn tap_touch(&self, x: f64, y: f64) -> ProbarResult<()> {
            if !x.is_finite() || !y.is_finite() {
                return Err(page_err("tap_touch coordinates must be finite"));
            }
            let inner = self
                .cdp_page()
                .await
                .ok_or_else(|| page_err("tap_touch requires live CDP page"))?;
            let params = SynthesizeTapGestureParams::builder()
                .x(x)
                .y(y)
                .duration(20)
                .tap_count(1)
                .build()
                .map_err(|e| page_err(format!("SynthesizeTapGestureParams build: {e}")))?;
            inner
                .execute(params)
                .await
                .map_err(|e| page_err(format!("Input.synthesizeTapGesture failed: {e}")))?;
            Ok(())
        }

        /// Wait until the page reaches `state` (`DomContentLoaded`, `Load`, `NetworkIdle`)
        /// within `timeout_ms` (Playwright `page.waitForLoadState()` parity).
        pub async fn wait_for_lifecycle_state(
            &self,
            state: LoadWaitState,
            timeout_ms: u64,
        ) -> ProbarResult<()> {
            let clamped = timeout_ms.clamp(50, 300_000);
            let deadline = Instant::now() + Duration::from_millis(clamped);
            let mut last_res_count: Option<u64> = None;
            let mut stable_since: Option<Instant> = None;
            let mut last_ready = String::new();

            loop {
                let remaining = deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    return Err(page_err(format!(
                        "Timed out after {clamped}ms waiting for load state {state:?} (readyState={last_ready:?})"
                    )));
                }
                let ready = match tokio::time::timeout(
                    remaining,
                    self.eval_wasm::<String>("document.readyState"),
                )
                .await
                {
                    Ok(Ok(r)) => {
                        last_ready = r.clone();
                        r
                    }
                    Ok(Err(_)) => {
                        tokio::time::sleep(Duration::from_millis(25)).await;
                        continue;
                    }
                    Err(_) => {
                        return Err(page_err(format!(
                            "Timed out after {clamped}ms waiting for load state {state:?}"
                        )));
                    }
                };
                let ready_ok = match state {
                    LoadWaitState::DomContentLoaded => {
                        ready == "interactive" || ready == "complete"
                    }
                    LoadWaitState::Load | LoadWaitState::NetworkIdle => ready == "complete",
                };
                if ready_ok {
                    if state != LoadWaitState::NetworkIdle {
                        return Ok(());
                    }
                    let count = match tokio::time::timeout(
                        deadline.saturating_duration_since(Instant::now()),
                        self.eval_wasm::<u64>("performance.getEntriesByType('resource').length"),
                    )
                    .await
                    {
                        Ok(Ok(c)) => c,
                        _ => {
                            tokio::time::sleep(Duration::from_millis(25)).await;
                            continue;
                        }
                    };
                    if last_res_count == Some(count) {
                        if let Some(since) = stable_since {
                            if since.elapsed() >= Duration::from_millis(150) {
                                return Ok(());
                            }
                        }
                    } else {
                        last_res_count = Some(count);
                        stable_since = Some(Instant::now());
                    }
                }
                tokio::time::sleep(Duration::from_millis(25)).await;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn load_wait_state_and_supported_permissions_are_valid() {
        assert!(SUPPORTED_PERMISSIONS.contains(&"geolocation"));
        assert!(SUPPORTED_PERMISSIONS.contains(&"notifications"));
        let raw = serde_json::to_string(&LoadWaitState::NetworkIdle).unwrap();
        let parsed: LoadWaitState = serde_json::from_str(&raw).unwrap();
        assert_eq!(parsed, LoadWaitState::NetworkIdle);
    }
}
