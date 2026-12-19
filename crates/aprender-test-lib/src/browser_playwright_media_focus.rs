//! Wave 31: Keyboard Tab-Order & Focus-Trap Verifier (`verify_tab_order_no_trap`),
//! Media Playback & Caption Track Probe (`probe_media_playback`), Select-Option
//! (`select_option_by_value`), and Real CDP Hover (`hover_element_center`) —
//! Playwright `selectOption`, `hover`, WCAG 2.1.2 No Keyboard Trap, and `<video>`/`<audio>` parity.

use serde::{Deserialize, Serialize};

#[cfg(feature = "browser")]
use crate::browser::Page;
#[cfg(feature = "browser")]
use crate::browser_playwright_dom::DomBoundingBox;
#[cfg(feature = "browser")]
use crate::result::{ProbarError, ProbarResult};

/// Report returned by [`Page::verify_tab_order_no_trap`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TabOrderReport {
    /// Total `Tab` presses executed.
    pub steps_executed: usize,
    /// Sequence of focused element identifiers (`TAG#id` or `TAG.class`).
    pub visited_sequence: Vec<String>,
    /// Number of distinct focusable elements reached.
    pub unique_elements: usize,
    /// Non-`None` if focus was trapped on a single element for `>= 3` consecutive `Tab` presses.
    pub trapped_on: Option<String>,
}

/// Live `<video>` / `<audio>` readiness, geometry, and text-track caption probe.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MediaPlaybackReport {
    /// `HTMLMediaElement.readyState` (`0`..=`4`).
    pub ready_state: u8,
    /// Duration in seconds (`0.0` if NaN/Infinity/unloaded).
    pub duration_secs: f64,
    /// Current playback time in seconds.
    pub current_time_secs: f64,
    /// Whether playback is paused.
    pub paused: bool,
    /// Whether audio is muted.
    pub muted: bool,
    /// Intrinsic video width (`0` for `<audio>`).
    pub video_width: u32,
    /// Intrinsic video height (`0` for `<audio>`).
    pub video_height: u32,
    /// `HTMLMediaElement.error.code` if an error occurred (`None` when healthy).
    pub error_code: Option<u16>,
    /// Languages of attached `<track>` / `textTracks` entries.
    pub text_track_langs: Vec<String>,
}

/// Detect whether `sequence` is stuck on the same non-empty element for `repeat_threshold`
/// (minimum 2) consecutive steps.
#[must_use]
pub fn detect_focus_trap(sequence: &[String], repeat_threshold: usize) -> Option<String> {
    let thresh = repeat_threshold.max(2);
    let mut run_len = 0usize;
    let mut prev: Option<&str> = None;
    for item in sequence {
        if item.is_empty() || item == "BODY" {
            run_len = 0;
            prev = None;
            continue;
        }
        if prev == Some(item.as_str()) {
            run_len += 1;
            if run_len >= thresh {
                return Some(item.clone());
            }
        } else {
            prev = Some(item.as_str());
            run_len = 1;
        }
    }
    None
}

/// Return `true` when a [`MediaPlaybackReport`] has no error, `ready_state >= 2`, and `duration_secs > 0`.
#[must_use]
pub fn is_media_playable(report: &MediaPlaybackReport) -> bool {
    report.error_code.is_none()
        && report.ready_state >= 2
        && report.duration_secs.is_finite()
        && report.duration_secs > 0.0
}

#[cfg(feature = "browser")]
mod media_focus_impl {
    use super::*;
    use chromiumoxide::cdp::browser_protocol::input::{
        DispatchMouseEventParams, DispatchMouseEventType,
    };
    use std::collections::HashSet;

    fn page_err(message: impl Into<String>) -> ProbarError {
        ProbarError::PageError {
            message: message.into(),
        }
    }

    impl Page {
        /// Press real CDP `Tab` `max_steps` times (clamped `[4, 128]`), record focused elements,
        /// and fail loudly if a keyboard focus trap (WCAG 2.1.2) is detected.
        pub async fn verify_tab_order_no_trap(
            &self,
            max_steps: usize,
        ) -> ProbarResult<TabOrderReport> {
            let steps = max_steps.clamp(4, 128);
            let mut visited = Vec::with_capacity(steps);
            let mut unique = HashSet::new();

            for _ in 0..steps {
                self.dispatch_keyboard_shortcut("Tab", false, false, false, false)
                    .await?;
                let key: String = self
                    .eval_wasm(
                        r##"(() => {
  const el = document.activeElement;
  if (!el || el === document.body || el === document.documentElement) return "BODY";
  if (el.id) return el.tagName + "#" + el.id;
  if (!window.__probarFocusIds) {
    window.__probarFocusIds = new WeakMap();
    window.__probarFocusSeq = 0;
  }
  let fid = window.__probarFocusIds.get(el);
  if (!fid) {
    window.__probarFocusSeq += 1;
    fid = window.__probarFocusSeq;
    window.__probarFocusIds.set(el, fid);
  }
  return el.tagName + "#__fid_" + fid;
})()"##,
                    )
                    .await?;
                if !key.is_empty() && key != "BODY" {
                    unique.insert(key.clone());
                }
                visited.push(key);
            }

            let trapped_on = detect_focus_trap(&visited, 3);
            let report = TabOrderReport {
                steps_executed: steps,
                visited_sequence: visited,
                unique_elements: unique.len(),
                trapped_on: trapped_on.clone(),
            };
            if let Some(el) = trapped_on {
                return Err(page_err(format!(
                    "verify_tab_order_no_trap: WCAG 2.1.2 focus trap detected on {el}"
                )));
            }
            Ok(report)
        }

        /// Probe a `<video>` or `<audio>` element's readiness, dimensions, error state, and caption tracks.
        pub async fn probe_media_playback(
            &self,
            selector: &str,
        ) -> ProbarResult<MediaPlaybackReport> {
            let sel_json = serde_json::to_string(selector)
                .map_err(|e| page_err(format!("probe_media_playback encode: {e}")))?;
            let js = format!(
                r#"(() => {{
  const el = document.querySelector({sel_json});
  if (!el) return "";
  const tracks = [];
  if (el.textTracks) {{
    for (let i = 0; i < el.textTracks.length; i++) {{
      tracks.push(String(el.textTracks[i].language || el.textTracks[i].label || ""));
    }}
  }}
  return JSON.stringify({{
    ready_state: Number(el.readyState || 0),
    duration_secs: Number.isFinite(el.duration) ? el.duration : 0,
    current_time_secs: Number.isFinite(el.currentTime) ? el.currentTime : 0,
    paused: Boolean(el.paused),
    muted: Boolean(el.muted),
    video_width: Number(el.videoWidth || 0),
    video_height: Number(el.videoHeight || 0),
    error_code: el.error ? Number(el.error.code || 0) : null,
    text_track_langs: tracks
  }});
}})()"#
            );
            let raw: String = self.eval_wasm(&js).await?;
            if raw.is_empty() {
                return Err(page_err(format!(
                    "probe_media_playback: selector {selector:?} not found"
                )));
            }
            serde_json::from_str(&raw)
                .map_err(|e| page_err(format!("probe_media_playback parse: {e}")))
        }

        /// Select an `<option>` on `<select>` matching `selector` by option `value`,
        /// dispatching `input` and `change` events, and returning the resulting `.value`.
        pub async fn select_option_by_value(
            &self,
            selector: &str,
            value: &str,
        ) -> ProbarResult<String> {
            let sel_json = serde_json::to_string(selector)
                .map_err(|e| page_err(format!("select_option_by_value selector encode: {e}")))?;
            let val_json = serde_json::to_string(value)
                .map_err(|e| page_err(format!("select_option_by_value value encode: {e}")))?;
            let js = format!(
                r#"(() => {{
  const el = document.querySelector({sel_json});
  if (!el || el.tagName !== "SELECT") return JSON.stringify({{ status: "no_select", value: "" }});
  const opt = Array.from(el.options).find((o) => o.value === {val_json});
  if (!opt) return JSON.stringify({{ status: "no_option", value: "" }});
  el.value = opt.value;
  el.dispatchEvent(new Event("input", {{ bubbles: true }}));
  el.dispatchEvent(new Event("change", {{ bubbles: true }}));
  return JSON.stringify({{ status: "ok", value: String(el.value) }});
}})()"#
            );
            #[derive(Deserialize)]
            struct RawSelectRes {
                status: String,
                value: String,
            }
            let raw: String = self.eval_wasm(&js).await?;
            let parsed: RawSelectRes = serde_json::from_str(&raw)
                .map_err(|e| page_err(format!("select_option_by_value parse: {e}")))?;
            match parsed.status.as_str() {
                "ok" => Ok(parsed.value),
                "no_select" => Err(page_err(format!(
                    "select_option_by_value: <select> {selector:?} not found"
                ))),
                _ => Err(page_err(format!(
                    "select_option_by_value: option value {value:?} not found in {selector:?}"
                ))),
            }
        }

        /// Scroll `selector` into view and move the real CDP pointer to its center to trigger
        /// CSS `:hover` and `mouseenter`/`mouseover` listeners.
        pub async fn hover_element_center(&self, selector: &str) -> ProbarResult<DomBoundingBox> {
            let bbox = self.scroll_into_view_if_needed(selector).await?;
            if bbox.width <= 0.0 || bbox.height <= 0.0 {
                return Err(page_err(format!(
                    "hover_element_center: element {selector:?} has zero area ({}x{})",
                    bbox.width, bbox.height
                )));
            }
            let cx = bbox.x + bbox.width / 2.0;
            let cy = bbox.y + bbox.height / 2.0;
            let cdp = self
                .cdp_page()
                .await
                .ok_or_else(|| page_err("hover_element_center: no CDP page connected"))?;
            let mv = DispatchMouseEventParams::builder()
                .r#type(DispatchMouseEventType::MouseMoved)
                .x(cx)
                .y(cy)
                .build()
                .map_err(|e| page_err(format!("hover_element_center params: {e}")))?;
            cdp.execute(mv)
                .await
                .map_err(|e| page_err(format!("hover_element_center CDP: {e}")))?;
            Ok(bbox)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_detect_focus_trap_catches_three_repeats() {
        let ok = vec!["A#1".into(), "A#2".into(), "A#1".into(), "A#2".into()];
        assert_eq!(detect_focus_trap(&ok, 3), None);

        let trapped = vec![
            "A#1".into(),
            "BUTTON#modal".into(),
            "BUTTON#modal".into(),
            "BUTTON#modal".into(),
        ];
        assert_eq!(
            detect_focus_trap(&trapped, 3),
            Some("BUTTON#modal".to_string())
        );
    }

    #[test]
    fn test_is_media_playable_checks_state_and_error() {
        let good = MediaPlaybackReport {
            ready_state: 4,
            duration_secs: 12.5,
            current_time_secs: 0.0,
            paused: true,
            muted: false,
            video_width: 1280,
            video_height: 720,
            error_code: None,
            text_track_langs: vec!["en".to_string()],
        };
        assert!(is_media_playable(&good));

        let mut broken = good.clone();
        broken.error_code = Some(4);
        assert!(!is_media_playable(&broken));
    }
}
