//! Wave 10B: Live CDP WebSocket Frame Monitor (`start_websocket_monitor`),
//! delivering Playwright `page.on("websocket")` / `framereceived` / `framesent` parity
//! via CDP `Network.webSocketCreated`, `webSocketFrameSent`, and `webSocketFrameReceived`.

use serde::{Deserialize, Serialize};

#[cfg(feature = "browser")]
use crate::browser::Page;
#[cfg(feature = "browser")]
use crate::result::{ProbarError, ProbarResult};

/// A single live WebSocket frame captured via CDP `Network`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WsFrameEvent {
    /// Direction (`"sent"` or `"received"`).
    pub direction: String,
    /// WebSocket URL associated with this connection.
    pub url: String,
    /// Frame payload text (UTF-8 or base64 for binary frames).
    pub payload: String,
    /// WebSocket opcode (`1.0` = text, `2.0` = binary).
    pub opcode: f64,
}

#[cfg(feature = "browser")]
mod ws_impl {
    use super::*;
    use chromiumoxide::cdp::browser_protocol::network::{
        EnableParams as NetworkEnableParams, EventWebSocketCreated, EventWebSocketFrameReceived,
        EventWebSocketFrameSent,
    };
    use futures::StreamExt;
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex};

    fn page_err(message: impl Into<String>) -> ProbarError {
        ProbarError::PageError {
            message: message.into(),
        }
    }

    /// Guard handle for a live CDP WebSocket frame monitor (aborts listener task on drop).
    pub struct CdpWsMonitor {
        urls: Arc<Mutex<Vec<String>>>,
        frames: Arc<Mutex<Vec<WsFrameEvent>>>,
        task: tokio::task::JoinHandle<()>,
    }

    impl CdpWsMonitor {
        /// Snapshot all WebSocket URLs opened while monitoring.
        #[must_use]
        pub fn urls(&self) -> Vec<String> {
            self.urls.lock().map(|g| g.clone()).unwrap_or_default()
        }

        /// Snapshot all sent & received WebSocket frames captured so far.
        #[must_use]
        pub fn frames(&self) -> Vec<WsFrameEvent> {
            self.frames.lock().map(|g| g.clone()).unwrap_or_default()
        }

        /// Stop monitoring and return all captured frames.
        #[must_use]
        pub fn stop(self) -> Vec<WsFrameEvent> {
            let out = self.frames();
            self.task.abort();
            out
        }
    }

    impl Drop for CdpWsMonitor {
        fn drop(&mut self) {
            self.task.abort();
        }
    }

    impl Page {
        /// Start capturing live WebSocket connections and sent/received frames via CDP `Network`.
        pub async fn start_websocket_monitor(&self) -> ProbarResult<CdpWsMonitor> {
            let inner = self
                .cdp_page()
                .await
                .ok_or_else(|| page_err("No CDP page connected for start_websocket_monitor"))?;

            // Subscribe BEFORE Network.enable so early frames are never missed.
            let mut created = inner
                .event_listener::<EventWebSocketCreated>()
                .await
                .map_err(|e| page_err(format!("listen webSocketCreated: {e}")))?;
            let mut sent = inner
                .event_listener::<EventWebSocketFrameSent>()
                .await
                .map_err(|e| page_err(format!("listen webSocketFrameSent: {e}")))?;
            let mut recv = inner
                .event_listener::<EventWebSocketFrameReceived>()
                .await
                .map_err(|e| page_err(format!("listen webSocketFrameReceived: {e}")))?;
            inner
                .execute(NetworkEnableParams::default())
                .await
                .map_err(|e| page_err(format!("Network.enable: {e}")))?;
            drop(inner);

            let urls: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
            let frames: Arc<Mutex<Vec<WsFrameEvent>>> = Arc::new(Mutex::new(Vec::new()));
            let urls_bg = Arc::clone(&urls);
            let frames_bg = Arc::clone(&frames);

            let task = tokio::spawn(async move {
                let mut by_id: HashMap<String, String> = HashMap::new();
                loop {
                    tokio::select! {
                        biased;
                        Some(ev) = created.next() => {
                            let id = ev.request_id.as_ref().to_string();
                            by_id.insert(id, ev.url.clone());
                            if let Ok(mut g) = urls_bg.lock() {
                                g.push(ev.url.clone());
                            }
                        }
                        Some(ev) = sent.next() => {
                            let url = by_id
                                .get(ev.request_id.as_ref())
                                .cloned()
                                .unwrap_or_default();
                            if let Ok(mut g) = frames_bg.lock() {
                                g.push(WsFrameEvent {
                                    direction: "sent".to_string(),
                                    url,
                                    payload: ev.response.payload_data.clone(),
                                    opcode: ev.response.opcode,
                                });
                            }
                        }
                        Some(ev) = recv.next() => {
                            let url = by_id
                                .get(ev.request_id.as_ref())
                                .cloned()
                                .unwrap_or_default();
                            if let Ok(mut g) = frames_bg.lock() {
                                g.push(WsFrameEvent {
                                    direction: "received".to_string(),
                                    url,
                                    payload: ev.response.payload_data.clone(),
                                    opcode: ev.response.opcode,
                                });
                            }
                        }
                        else => break,
                    }
                }
            });

            Ok(CdpWsMonitor { urls, frames, task })
        }
    }
}

#[cfg(feature = "browser")]
pub use ws_impl::CdpWsMonitor;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ws_frame_event_roundtrips_json() {
        let ev = WsFrameEvent {
            direction: "received".into(),
            url: "ws://127.0.0.1:9000/ws".into(),
            payload: r#"{"ping":1}"#.into(),
            opcode: 1.0,
        };
        assert_eq!(
            serde_json::from_str::<WsFrameEvent>(&serde_json::to_string(&ev).unwrap()).unwrap(),
            ev
        );
    }
}
