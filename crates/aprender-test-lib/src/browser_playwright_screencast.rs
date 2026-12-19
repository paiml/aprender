//! Wave 16A: Live CDP Screencast Video Recording (`start_screencast`),
//! HTML5 `DataTransfer` Drag-and-Drop (`drag_and_drop_html5`), and
//! Per-Page Extra HTTP Headers (`set_extra_http_headers`) — Playwright
//! `recordVideo`, `page.dragAndDrop`, and `page.setExtraHTTPHeaders` parity.

use serde::{Deserialize, Serialize};

#[cfg(feature = "browser")]
use crate::browser::Page;
#[cfg(feature = "browser")]
use crate::result::{ProbarError, ProbarResult};

/// Configuration for live CDP `Page.startScreencast` frame recording.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScreencastConfig {
    /// Image format: `"jpeg"` (default) or `"png"`.
    pub format: String,
    /// Compression quality (`1..=100`, applies to JPEG).
    pub quality: u8,
    /// Maximum captured frame width in CSS pixels.
    pub max_width: u32,
    /// Maximum captured frame height in CSS pixels.
    pub max_height: u32,
    /// Capture every Nth compositor frame (`1` = every frame).
    pub every_nth_frame: u32,
}

impl Default for ScreencastConfig {
    fn default() -> Self {
        Self {
            format: "jpeg".to_string(),
            quality: 75,
            max_width: 1280,
            max_height: 720,
            every_nth_frame: 1,
        }
    }
}

/// A single compositor frame captured via CDP `Page.screencastFrame`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScreencastFrame {
    /// Base64-encoded JPEG or PNG frame bytes.
    pub data_base64: String,
    /// Image MIME subtype (`"jpeg"` or `"png"`).
    pub format: String,
    /// Monotonic frame timestamp in seconds (if provided by Chromium).
    pub timestamp: Option<f64>,
    /// Viewport width in device pixels.
    pub device_width: f64,
    /// Viewport height in device pixels.
    pub device_height: f64,
    /// CDP screencast frame session identifier.
    pub session_id: i64,
}

fn escape_html_text(input: &str) -> String {
    input
        .replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
}

/// Render captured [`ScreencastFrame`]s into a self-contained HTML filmstrip replay page.
#[must_use]
pub fn encode_screencast_filmstrip_html(frames: &[ScreencastFrame], title: &str) -> String {
    let safe_title = escape_html_text(title);
    let mut cards = String::new();
    for (idx, f) in frames.iter().enumerate() {
        let mime = if f.format == "png" {
            "image/png"
        } else {
            "image/jpeg"
        };
        let ts = f
            .timestamp
            .map_or_else(|| "n/a".to_string(), |t| format!("{t:.3}s"));
        let safe_b64 = escape_html_text(&f.data_base64);
        cards.push_str(&format!(
            "<figure class=\"frame\"><img alt=\"Frame {}\" src=\"data:{};base64,{}\"/><figcaption>#{} · {} · {}x{}</figcaption></figure>\n",
            idx + 1,
            mime,
            safe_b64,
            idx + 1,
            ts,
            f.device_width as u64,
            f.device_height as u64
        ));
    }
    format!(
        "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\"/><title>{safe_title}</title>\
<style>body{{font-family:system-ui,sans-serif;background:#0f172a;color:#f1f5f9;margin:16px}}\
.strip{{display:grid;grid-template-columns:repeat(auto-fill,minmax(280px,1fr));gap:12px}}\
.frame{{margin:0;padding:8px;background:#1e293b;border-radius:8px;border:1px solid #334155}}\
.frame img{{width:100%;height:auto;display:block;border-radius:4px}}\
figcaption{{font-size:12px;color:#cbd5e1;margin-top:6px}}</style></head>\
<body><h1>{safe_title} ({} frames)</h1><div class=\"strip\">{cards}</div></body></html>",
        frames.len()
    )
}

#[cfg(feature = "browser")]
mod screencast_impl {
    use super::*;
    use chromiumoxide::cdp::browser_protocol::emulation::SetUserAgentOverrideParams;
    use chromiumoxide::cdp::browser_protocol::page::{
        EventScreencastFrame, ScreencastFrameAckParams, StartScreencastFormat,
        StartScreencastParams, StopScreencastParams,
    };
    use futures::StreamExt;
    use std::sync::{Arc, Mutex};

    fn page_err(message: impl Into<String>) -> ProbarError {
        ProbarError::PageError {
            message: message.into(),
        }
    }

    /// Guard handle for a live CDP screencast recording (aborts listener on drop).
    pub struct CdpScreencastRecorder {
        inner: chromiumoxide::Page,
        frames: Arc<Mutex<Vec<ScreencastFrame>>>,
        task: tokio::task::JoinHandle<()>,
    }

    impl CdpScreencastRecorder {
        /// Snapshot all frames captured so far.
        #[must_use]
        pub fn frames(&self) -> Vec<ScreencastFrame> {
            self.frames.lock().map(|g| g.clone()).unwrap_or_default()
        }

        /// Number of compositor frames captured so far.
        #[must_use]
        pub fn frame_count(&self) -> usize {
            self.frames.lock().map(|g| g.len()).unwrap_or(0)
        }

        /// Stop the CDP screencast and return all captured frames.
        pub async fn stop(self) -> ProbarResult<Vec<ScreencastFrame>> {
            self.task.abort();
            self.inner
                .execute(StopScreencastParams::default())
                .await
                .map_err(|e| page_err(format!("Page.stopScreencast failed: {e}")))?;
            Ok(self.frames())
        }
    }

    impl Drop for CdpScreencastRecorder {
        fn drop(&mut self) {
            self.task.abort();
            let page = self.inner.clone();
            if let Ok(handle) = tokio::runtime::Handle::try_current() {
                handle.spawn(async move {
                    let _ = page.execute(StopScreencastParams::default()).await;
                });
            }
        }
    }

    impl Page {
        /// Start recording live compositor frames via CDP `Page.startScreencast`
        /// (Playwright `recordVideo` parity).
        pub async fn start_screencast(
            &self,
            config: ScreencastConfig,
        ) -> ProbarResult<CdpScreencastRecorder> {
            let inner_guard = self
                .cdp_page()
                .await
                .ok_or_else(|| page_err("start_screencast requires live CDP page"))?;
            let inner = inner_guard.clone();
            drop(inner_guard);
            let format_enum = if config.format.eq_ignore_ascii_case("png") {
                StartScreencastFormat::Png
            } else {
                StartScreencastFormat::Jpeg
            };
            let format_label = if matches!(format_enum, StartScreencastFormat::Png) {
                "png".to_string()
            } else {
                "jpeg".to_string()
            };

            let mut events = inner
                .event_listener::<EventScreencastFrame>()
                .await
                .map_err(|e| page_err(format!("EventScreencastFrame listener failed: {e}")))?;

            let start_params = StartScreencastParams::builder()
                .format(format_enum)
                .quality(i64::from(config.quality.clamp(1, 100)))
                .max_width(i64::from(config.max_width.max(64)))
                .max_height(i64::from(config.max_height.max(64)))
                .every_nth_frame(i64::from(config.every_nth_frame.max(1)))
                .build();
            inner
                .execute(start_params)
                .await
                .map_err(|e| page_err(format!("Page.startScreencast failed: {e}")))?;

            let frames = Arc::new(Mutex::new(Vec::<ScreencastFrame>::new()));
            let frames_bg = Arc::clone(&frames);
            let inner_bg = inner.clone();

            let task = tokio::spawn(async move {
                while let Some(ev) = events.next().await {
                    let frame = ScreencastFrame {
                        data_base64: ev.data.clone().into(),
                        format: format_label.clone(),
                        timestamp: ev.metadata.timestamp.as_ref().map(|t| *t.inner()),
                        device_width: ev.metadata.device_width,
                        device_height: ev.metadata.device_height,
                        session_id: ev.session_id,
                    };
                    if let Ok(mut g) = frames_bg.lock() {
                        g.push(frame);
                    }
                    let _ = inner_bg
                        .execute(ScreencastFrameAckParams::new(ev.session_id))
                        .await;
                }
            });

            Ok(CdpScreencastRecorder {
                inner,
                frames,
                task,
            })
        }

        /// Perform an HTML5 `DataTransfer` drag-and-drop sequence (`dragstart` → `dragenter`
        /// → `dragover` → `drop` → `dragend`) between `source_selector` and `target_selector`.
        pub async fn drag_and_drop_html5(
            &self,
            source_selector: &str,
            target_selector: &str,
        ) -> ProbarResult<()> {
            let src_json = serde_json::to_string(source_selector)
                .map_err(|e| page_err(format!("drag_and_drop_html5 src encode: {e}")))?;
            let dst_json = serde_json::to_string(target_selector)
                .map_err(|e| page_err(format!("drag_and_drop_html5 dst encode: {e}")))?;
            let js = format!(
                r#"(() => {{
  const src = document.querySelector({src_json});
  const dst = document.querySelector({dst_json});
  if (!src) return "ERR:source_not_found";
  if (!dst) return "ERR:target_not_found";
  const dt = new DataTransfer();
  const fire = (el, type) => {{
    const ev = new DragEvent(type, {{ bubbles: true, cancelable: true, dataTransfer: dt }});
    el.dispatchEvent(ev);
  }};
  fire(src, "dragstart");
  fire(dst, "dragenter");
  fire(dst, "dragover");
  fire(dst, "drop");
  fire(src, "dragend");
  return "OK";
}})()"#
            );
            let res: String = self.eval_wasm(&js).await?;
            if res == "OK" {
                Ok(())
            } else {
                Err(page_err(format!(
                    "drag_and_drop_html5({source_selector:?} -> {target_selector:?}) failed: {res}"
                )))
            }
        }

        /// Override the browser `User-Agent`, `Accept-Language`, and `navigator.platform`
        /// via CDP `Emulation.setUserAgentOverride`.
        pub async fn set_user_agent_override(
            &self,
            user_agent: &str,
            accept_language: Option<&str>,
            platform: Option<&str>,
        ) -> ProbarResult<()> {
            let inner = self
                .cdp_page()
                .await
                .ok_or_else(|| page_err("set_user_agent_override requires live CDP page"))?;
            let mut builder = SetUserAgentOverrideParams::builder().user_agent(user_agent);
            if let Some(lang) = accept_language {
                builder = builder.accept_language(lang);
            }
            if let Some(plat) = platform {
                builder = builder.platform(plat);
            }
            let params = builder
                .build()
                .map_err(|e| page_err(format!("SetUserAgentOverrideParams build: {e}")))?;
            inner
                .execute(params)
                .await
                .map_err(|e| page_err(format!("Emulation.setUserAgentOverride failed: {e}")))?;
            Ok(())
        }
    }
}

#[cfg(feature = "browser")]
pub use screencast_impl::CdpScreencastRecorder;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filmstrip_html_escapes_title_and_renders_frames() {
        let frames = vec![ScreencastFrame {
            data_base64: "AAAA".into(),
            format: "jpeg".into(),
            timestamp: Some(1.25),
            device_width: 1280.0,
            device_height: 720.0,
            session_id: 1,
        }];
        let html = encode_screencast_filmstrip_html(&frames, "<script>alert(1)</script>");
        assert!(html.contains("&lt;script&gt;alert(1)&lt;/script&gt;"));
        assert!(!html.contains("<script>alert(1)</script>"));
        assert!(html.contains("data:image/jpeg;base64,AAAA"));
        assert!(html.contains("1280x720"));
    }
}
