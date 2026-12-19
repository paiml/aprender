//! Wave 11B + 12A: W3C WebDriver BiDi v1 Wire Protocol & Zero-Dependency Async RFC 6455
//! WebSocket Transport Client (`BidiClient::connect`, `send_command`, `navigate`, `evaluate`,
//! `capture_screenshot`) for Firefox BiDi (`geckodriver`) & cross-engine W3C BiDi sessions.

use crate::result::{ProbarError, ProbarResult};
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicU64, Ordering};

/// W3C WebDriver BiDi JSON-RPC v1 command envelope.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BidiCommand {
    /// Monotonic command ID echoed in the BiDi response.
    pub id: u64,
    /// BiDi module.command name (e.g. `"browsingContext.navigate"`).
    pub method: String,
    /// Command parameters object.
    pub params: serde_json::Value,
}

/// Parsed W3C WebDriver BiDi v1 response envelope.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BidiResponse {
    /// Response type (`"success"`, `"error"`, or `"event"`).
    #[serde(rename = "type")]
    pub kind: String,
    /// Matching command ID for `"success"` / `"error"` responses.
    pub id: Option<u64>,
    /// Result payload on `"success"`.
    pub result: Option<serde_json::Value>,
    /// Error code on `"error"`.
    pub error: Option<String>,
    /// Error message on `"error"`.
    pub message: Option<String>,
}

impl BidiCommand {
    /// Build a `session.status` BiDi command.
    #[must_use]
    pub fn session_status(id: u64) -> Self {
        Self {
            id,
            method: "session.status".to_string(),
            params: serde_json::json!({}),
        }
    }

    /// Build a `session.new` BiDi command with optional capabilities.
    #[must_use]
    pub fn session_new(id: u64, browser_name: Option<&str>) -> Self {
        let caps = match browser_name {
            Some(b) => serde_json::json!({ "alwaysMatch": { "browserName": b } }),
            None => serde_json::json!({}),
        };
        Self {
            id,
            method: "session.new".to_string(),
            params: serde_json::json!({ "capabilities": caps }),
        }
    }

    /// Build a `browsingContext.create` BiDi command (`"tab"` or `"window"`).
    #[must_use]
    pub fn browsing_context_create(id: u64, context_type: &str) -> Self {
        Self {
            id,
            method: "browsingContext.create".to_string(),
            params: serde_json::json!({ "type": context_type }),
        }
    }

    /// Build a `browsingContext.navigate` BiDi command.
    #[must_use]
    pub fn browsing_context_navigate(id: u64, context: &str, url: &str) -> Self {
        Self {
            id,
            method: "browsingContext.navigate".to_string(),
            params: serde_json::json!({
                "context": context,
                "url": url,
                "wait": "complete"
            }),
        }
    }

    /// Build a `script.evaluate` BiDi command.
    #[must_use]
    pub fn script_evaluate(id: u64, context: &str, expression: &str) -> Self {
        Self {
            id,
            method: "script.evaluate".to_string(),
            params: serde_json::json!({
                "expression": expression,
                "target": { "context": context },
                "awaitPromise": true
            }),
        }
    }

    /// Build a `browsingContext.captureScreenshot` BiDi command.
    #[must_use]
    pub fn capture_screenshot(id: u64, context: &str) -> Self {
        Self {
            id,
            method: "browsingContext.captureScreenshot".to_string(),
            params: serde_json::json!({ "context": context }),
        }
    }

    /// Serialize this command to a W3C BiDi JSON frame string.
    #[must_use]
    pub fn to_wire_json(&self) -> String {
        serde_json::to_string(self).unwrap_or_else(|_| "{}".to_string())
    }
}

/// Parse a raw W3C WebDriver BiDi JSON response frame and map `"error"` frames to [`ProbarError`].
pub fn parse_bidi_response(raw: &str) -> ProbarResult<BidiResponse> {
    let resp: BidiResponse = serde_json::from_str(raw).map_err(|e| ProbarError::PageError {
        message: format!("Invalid WebDriver BiDi JSON: {e}"),
    })?;
    if resp.kind == "error" {
        return Err(ProbarError::PageError {
            message: format!(
                "WebDriver BiDi error {}: {}",
                resp.error.as_deref().unwrap_or("unknown"),
                resp.message.as_deref().unwrap_or("")
            ),
        });
    }
    Ok(resp)
}

/// Parse a `ws://host:port/path` WebSocket URL into `(host, port, path)`.
pub fn parse_bidi_ws_url(ws_url: &str) -> ProbarResult<(String, u16, String)> {
    let rest = ws_url
        .strip_prefix("ws://")
        .ok_or_else(|| ProbarError::PageError {
            message: format!("Expected ws:// URL for BiDi transport, got {ws_url:?}"),
        })?;
    let (host_port, path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, "/"),
    };
    let (host, port_str) = host_port
        .rsplit_once(':')
        .ok_or_else(|| ProbarError::PageError {
            message: format!("Missing port in BiDi ws:// URL {ws_url:?}"),
        })?;
    let port: u16 = port_str.parse().map_err(|e| ProbarError::PageError {
        message: format!("Invalid port in BiDi ws:// URL {ws_url:?}: {e}"),
    })?;
    Ok((host.to_string(), port, path.to_string()))
}

/// Encode a client-to-server masked RFC 6455 text frame.
#[must_use]
pub fn encode_ws_client_text_frame(payload: &[u8], mask: [u8; 4]) -> Vec<u8> {
    let mut out = Vec::with_capacity(payload.len() + 14);
    out.push(0x81); // FIN + Text opcode
    let len = payload.len();
    if len <= 125 {
        out.push(0x80 | (len as u8));
    } else if len <= 65_535 {
        out.push(0x80 | 126);
        out.extend_from_slice(&(len as u16).to_be_bytes());
    } else {
        out.push(0x80 | 127);
        out.extend_from_slice(&(len as u64).to_be_bytes());
    }
    out.extend_from_slice(&mask);
    for (i, b) in payload.iter().enumerate() {
        out.push(b ^ mask[i % 4]);
    }
    out
}

/// Live async W3C WebDriver BiDi WebSocket client (zero extra crate dependencies).
pub struct BidiClient {
    stream: tokio::net::TcpStream,
    next_id: AtomicU64,
}

impl BidiClient {
    /// Connect to a W3C WebDriver BiDi WebSocket endpoint (`ws://host:port/session/...`).
    pub async fn connect(ws_url: &str) -> ProbarResult<Self> {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let (host, port, path) = parse_bidi_ws_url(ws_url)?;
        let mut stream = tokio::net::TcpStream::connect((host.as_str(), port))
            .await
            .map_err(|e| ProbarError::PageError {
                message: format!("BiDi TCP connect to {host}:{port} failed: {e}"),
            })?;
        let req = format!(
            "GET {path} HTTP/1.1\r\nHost: {host}:{port}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: cHJvYmFyLWJpZGkta2V5MQ==\r\nSec-WebSocket-Version: 13\r\n\r\n"
        );
        stream
            .write_all(req.as_bytes())
            .await
            .map_err(|e| ProbarError::PageError {
                message: format!("BiDi WS handshake write failed: {e}"),
            })?;

        let mut hdr_buf = Vec::with_capacity(512);
        let mut byte = [0u8; 1];
        loop {
            let n = stream
                .read(&mut byte)
                .await
                .map_err(|e| ProbarError::PageError {
                    message: format!("BiDi WS handshake read failed: {e}"),
                })?;
            if n == 0 {
                return Err(ProbarError::PageError {
                    message: "BiDi WS server closed connection during handshake".to_string(),
                });
            }
            hdr_buf.push(byte[0]);
            if hdr_buf.ends_with(b"\r\n\r\n") {
                break;
            }
            if hdr_buf.len() > 8192 {
                return Err(ProbarError::PageError {
                    message: "BiDi WS handshake headers exceeded 8 KiB".to_string(),
                });
            }
        }
        let hdr_str = String::from_utf8_lossy(&hdr_buf);
        let first_line = hdr_str.lines().next().unwrap_or("");
        if !first_line.starts_with("HTTP/1.1 101") {
            return Err(ProbarError::PageError {
                message: format!("BiDi WS upgrade refused: {first_line}"),
            });
        }
        Ok(Self {
            stream,
            next_id: AtomicU64::new(1),
        })
    }

    /// Allocate the next monotonic BiDi command ID.
    pub fn next_command_id(&self) -> u64 {
        self.next_id.fetch_add(1, Ordering::Relaxed)
    }

    /// Send a [`BidiCommand`] over WebSocket and await its matching [`BidiResponse`].
    pub async fn send_command(&mut self, cmd: BidiCommand) -> ProbarResult<BidiResponse> {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let target_id = cmd.id;
        let frame =
            encode_ws_client_text_frame(cmd.to_wire_json().as_bytes(), [0x37, 0xfa, 0x21, 0x3d]);
        self.stream
            .write_all(&frame)
            .await
            .map_err(|e| ProbarError::PageError {
                message: format!("BiDi WS send failed: {e}"),
            })?;

        let mut msg_buf: Vec<u8> = Vec::new();
        loop {
            let mut h2 = [0u8; 2];
            self.stream
                .read_exact(&mut h2)
                .await
                .map_err(|e| ProbarError::PageError {
                    message: format!("BiDi WS frame header read failed: {e}"),
                })?;
            let fin = (h2[0] & 0x80) != 0;
            let opcode = h2[0] & 0x0f;
            let masked = (h2[1] & 0x80) != 0;
            let len7 = h2[1] & 0x7f;
            let payload_len: usize = match len7 {
                0..=125 => usize::from(len7),
                126 => {
                    let mut b2 = [0u8; 2];
                    self.stream
                        .read_exact(&mut b2)
                        .await
                        .map_err(|e| ProbarError::PageError {
                            message: format!("BiDi WS len16 read failed: {e}"),
                        })?;
                    usize::from(u16::from_be_bytes(b2))
                }
                _ => {
                    let mut b8 = [0u8; 8];
                    self.stream
                        .read_exact(&mut b8)
                        .await
                        .map_err(|e| ProbarError::PageError {
                            message: format!("BiDi WS len64 read failed: {e}"),
                        })?;
                    usize::try_from(u64::from_be_bytes(b8)).map_err(|e| ProbarError::PageError {
                        message: format!("BiDi WS frame too large: {e}"),
                    })?
                }
            };
            let mut mask_key = [0u8; 4];
            if masked {
                self.stream.read_exact(&mut mask_key).await.map_err(|e| {
                    ProbarError::PageError {
                        message: format!("BiDi WS mask read failed: {e}"),
                    }
                })?;
            }
            let mut payload = vec![0u8; payload_len];
            self.stream
                .read_exact(&mut payload)
                .await
                .map_err(|e| ProbarError::PageError {
                    message: format!("BiDi WS payload read failed: {e}"),
                })?;
            if masked {
                for (i, b) in payload.iter_mut().enumerate() {
                    *b ^= mask_key[i % 4];
                }
            }
            match opcode {
                0x8 => {
                    return Err(ProbarError::PageError {
                        message: "BiDi WS server sent Close frame".to_string(),
                    });
                }
                0x9 => {
                    // Reply to Ping with masked Pong (0x8A)
                    let mut pong = encode_ws_client_text_frame(&payload, [0x11, 0x22, 0x33, 0x44]);
                    pong[0] = 0x8a;
                    let _ = self.stream.write_all(&pong).await;
                    continue;
                }
                0xA => continue, // Ignore Pong
                0x1 => {
                    msg_buf.clear();
                    msg_buf.extend_from_slice(&payload);
                }
                0x0 => msg_buf.extend_from_slice(&payload),
                _ => continue,
            }
            if !fin {
                continue;
            }
            let text = String::from_utf8_lossy(&msg_buf);
            let resp = parse_bidi_response(&text)?;
            msg_buf.clear();
            if resp.id == Some(target_id) {
                return Ok(resp);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bidi_commands_serialize_per_w3c_spec_and_parse_errors() {
        let nav = BidiCommand::browsing_context_navigate(7, "ctx-1", "https://example.com");
        let wire = nav.to_wire_json();
        let v: serde_json::Value = serde_json::from_str(&wire).unwrap();
        assert_eq!(v["id"], 7);
        assert_eq!(v["method"], "browsingContext.navigate");
        assert_eq!(v["params"]["context"], "ctx-1");

        let ok = parse_bidi_response(r#"{"type":"success","id":7,"result":{"navigation":"n1"}}"#)
            .unwrap();
        assert_eq!(ok.id, Some(7));
        assert!(parse_bidi_response(
            r#"{"type":"error","id":7,"error":"no such frame","message":"missing"}"#
        )
        .is_err());

        let (h, p, path) = parse_bidi_ws_url("ws://127.0.0.1:4444/session").unwrap();
        assert_eq!(
            (h.as_str(), p, path.as_str()),
            ("127.0.0.1", 4444, "/session")
        );
        let frame = encode_ws_client_text_frame(b"hi", [1, 2, 3, 4]);
        assert_eq!(frame[0], 0x81);
        assert_eq!(frame[1], 0x82);
    }
}
