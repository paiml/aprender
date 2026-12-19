//! Wave 13: Live Headless Firefox W3C WebDriver BiDi Driver (`FirefoxBidiBrowser`),
//! closing `CRUX-2717` (`roadmap-firefox`) using `geckodriver` + Probar's zero-dependency
//! RFC 6455 [`crate::browser_playwright_bidi::BidiClient`].

use crate::browser_playwright_bidi::{BidiClient, BidiCommand};
use crate::result::{ProbarError, ProbarResult};
use base64::Engine;
use serde::{Deserialize, Serialize};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

/// Metadata for an active live Firefox W3C WebDriver BiDi session.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FirefoxSessionInfo {
    /// W3C WebDriver session ID.
    pub session_id: String,
    /// Reported Firefox browser version (e.g. `"161.0"`).
    pub browser_version: String,
    /// W3C WebDriver BiDi WebSocket URL (`ws://127.0.0.1:<port>/session/<id>`).
    pub websocket_url: String,
}

/// Build the W3C WebDriver `POST /session` JSON body requesting headless Firefox with BiDi enabled.
#[must_use]
pub fn build_firefox_bidi_session_request() -> String {
    serde_json::json!({
        "capabilities": {
            "alwaysMatch": {
                "browserName": "firefox",
                "webSocketUrl": true,
                "moz:firefoxOptions": {
                    "args": ["-headless"]
                }
            }
        }
    })
    .to_string()
}

/// Parse the W3C WebDriver `POST /session` JSON response into [`FirefoxSessionInfo`].
pub fn parse_firefox_session_response(body: &str) -> ProbarResult<FirefoxSessionInfo> {
    let v: serde_json::Value = serde_json::from_str(body).map_err(|e| ProbarError::PageError {
        message: format!("Invalid geckodriver /session JSON: {e}"),
    })?;
    let val = v.get("value").ok_or_else(|| ProbarError::PageError {
        message: format!("Missing value in geckodriver response: {body}"),
    })?;
    let session_id = val
        .get("sessionId")
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| ProbarError::PageError {
            message: format!("Missing sessionId in geckodriver response: {body}"),
        })?
        .to_string();
    let caps = val.get("capabilities").unwrap_or(val);
    let browser_version = caps
        .get("browserVersion")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("unknown")
        .to_string();
    let websocket_url = caps
        .get("webSocketUrl")
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| ProbarError::PageError {
            message: format!("Firefox did not expose webSocketUrl in capabilities: {body}"),
        })?
        .to_string();
    Ok(FirefoxSessionInfo {
        session_id,
        browser_version,
        websocket_url,
    })
}

async fn http_json_request(
    port: u16,
    method: &str,
    path: &str,
    body: Option<&str>,
) -> ProbarResult<(u16, String)> {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let mut stream = tokio::net::TcpStream::connect(("127.0.0.1", port))
        .await
        .map_err(|e| ProbarError::PageError {
            message: format!("geckodriver TCP connect failed on port {port}: {e}"),
        })?;
    let payload = body.unwrap_or("");
    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
        payload.len()
    );
    stream
        .write_all(req.as_bytes())
        .await
        .map_err(|e| ProbarError::PageError {
            message: format!("geckodriver HTTP write failed: {e}"),
        })?;
    let mut raw = Vec::new();
    stream
        .read_to_end(&mut raw)
        .await
        .map_err(|e| ProbarError::PageError {
            message: format!("geckodriver HTTP read failed: {e}"),
        })?;
    let text = String::from_utf8_lossy(&raw);
    let (hdr, resp_body) = text
        .split_once("\r\n\r\n")
        .ok_or_else(|| ProbarError::PageError {
            message: "Malformed HTTP response from geckodriver".to_string(),
        })?;
    let status: u16 = hdr
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse().ok())
        .unwrap_or(500);
    Ok((status, resp_body.to_string()))
}

/// Live Headless Firefox browser driven natively via W3C WebDriver BiDi (`geckodriver`).
pub struct FirefoxBidiBrowser {
    child: Child,
    port: u16,
    info: FirefoxSessionInfo,
    bidi: BidiClient,
}

impl Drop for FirefoxBidiBrowser {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl FirefoxBidiBrowser {
    /// Launch headless Firefox via `geckodriver` and attach a live W3C WebDriver BiDi WebSocket session.
    pub async fn launch_headless() -> ProbarResult<Self> {
        let listener =
            std::net::TcpListener::bind("127.0.0.1:0").map_err(|e| ProbarError::PageError {
                message: format!("bind ephemeral geckodriver port: {e}"),
            })?;
        let port = listener
            .local_addr()
            .map_err(|e| ProbarError::PageError {
                message: format!("local_addr: {e}"),
            })?
            .port();
        drop(listener);

        let mut child = Command::new("geckodriver")
            .args([
                "--host",
                "127.0.0.1",
                "--port",
                &port.to_string(),
                "--websocket-port",
                "0",
                "--allow-hosts",
                "127.0.0.1",
                "localhost",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| ProbarError::BrowserLaunchError {
                message: format!("failed to spawn geckodriver: {e}"),
            })?;

        let deadline = Instant::now() + Duration::from_secs(8);
        loop {
            if let Ok((200, _)) = http_json_request(port, "GET", "/status", None).await {
                break;
            }
            if Instant::now() >= deadline {
                let _ = child.kill();
                let _ = child.wait();
                return Err(ProbarError::BrowserLaunchError {
                    message: format!("geckodriver did not become ready on port {port} within 8s"),
                });
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }

        let req_body = build_firefox_bidi_session_request();
        let (status, resp_body) =
            match http_json_request(port, "POST", "/session", Some(&req_body)).await {
                Ok(pair) => pair,
                Err(e) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(e);
                }
            };
        if status != 200 {
            let _ = child.kill();
            let _ = child.wait();
            return Err(ProbarError::BrowserLaunchError {
                message: format!("geckodriver /session failed ({status}): {resp_body}"),
            });
        }
        let info = match parse_firefox_session_response(&resp_body) {
            Ok(i) => i,
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(e);
            }
        };
        let bidi = match BidiClient::connect(&info.websocket_url).await {
            Ok(b) => b,
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(e);
            }
        };

        Ok(Self {
            child,
            port,
            info,
            bidi,
        })
    }

    /// Return session metadata (session ID, Firefox version, BiDi WebSocket URL).
    #[must_use]
    pub fn session_info(&self) -> &FirefoxSessionInfo {
        &self.info
    }

    /// Open a new Firefox tab via W3C BiDi `browsingContext.create` and return its context ID.
    pub async fn new_tab(&mut self) -> ProbarResult<String> {
        let id = self.bidi.next_command_id();
        let resp = self
            .bidi
            .send_command(BidiCommand::browsing_context_create(id, "tab"))
            .await?;
        resp.result
            .as_ref()
            .and_then(|r| r.get("context"))
            .and_then(serde_json::Value::as_str)
            .map(ToString::to_string)
            .ok_or_else(|| ProbarError::PageError {
                message: format!("Firefox BiDi browsingContext.create missing context: {resp:?}"),
            })
    }

    /// Navigate a Firefox browsing context to `url` (`browsingContext.navigate`).
    pub async fn navigate(&mut self, context: &str, url: &str) -> ProbarResult<()> {
        let id = self.bidi.next_command_id();
        let _ = self
            .bidi
            .send_command(BidiCommand::browsing_context_navigate(id, context, url))
            .await?;
        Ok(())
    }

    /// Evaluate a JavaScript expression in a Firefox browsing context (`script.evaluate`)
    /// and return its unwrapped remote value.
    pub async fn evaluate_json(
        &mut self,
        context: &str,
        expression: &str,
    ) -> ProbarResult<serde_json::Value> {
        let id = self.bidi.next_command_id();
        let resp = self
            .bidi
            .send_command(BidiCommand::script_evaluate(id, context, expression))
            .await?;
        let res_obj = resp.result.as_ref().ok_or_else(|| ProbarError::PageError {
            message: format!("Firefox BiDi script.evaluate missing result: {resp:?}"),
        })?;
        if res_obj.get("type").and_then(serde_json::Value::as_str) == Some("exception") {
            let msg = res_obj
                .get("exceptionDetails")
                .and_then(|d| d.get("text"))
                .and_then(serde_json::Value::as_str)
                .unwrap_or("JS exception");
            return Err(ProbarError::PageError {
                message: format!("Firefox BiDi JS exception: {msg}"),
            });
        }
        let val = res_obj
            .get("result")
            .and_then(|r| r.get("value"))
            .cloned()
            .unwrap_or(serde_json::Value::Null);
        Ok(val)
    }

    /// Capture a PNG screenshot of a Firefox browsing context (`browsingContext.captureScreenshot`).
    pub async fn screenshot_png(&mut self, context: &str) -> ProbarResult<Vec<u8>> {
        let id = self.bidi.next_command_id();
        let resp = self
            .bidi
            .send_command(BidiCommand::capture_screenshot(id, context))
            .await?;
        let b64 = resp
            .result
            .as_ref()
            .and_then(|r| r.get("data"))
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| ProbarError::PageError {
                message: format!("Firefox BiDi captureScreenshot missing data: {resp:?}"),
            })?;
        base64::engine::general_purpose::STANDARD
            .decode(b64)
            .map_err(|e| ProbarError::PageError {
                message: format!("Firefox BiDi screenshot base64 decode failed: {e}"),
            })
    }

    /// Gracefully close the Firefox WebDriver session and terminate `geckodriver`.
    pub async fn close(mut self) -> ProbarResult<()> {
        let path = format!("/session/{}", self.info.session_id);
        let _ = http_json_request(self.port, "DELETE", &path, None).await;
        let _ = self.child.kill();
        let _ = self.child.wait();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn firefox_bidi_session_request_and_parser_roundtrip() {
        let req = build_firefox_bidi_session_request();
        let v: serde_json::Value = serde_json::from_str(&req).unwrap();
        assert_eq!(v["capabilities"]["alwaysMatch"]["browserName"], "firefox");
        assert_eq!(v["capabilities"]["alwaysMatch"]["webSocketUrl"], true);

        let sample = r#"{"value":{"sessionId":"abc-123","capabilities":{"browserVersion":"161.0","webSocketUrl":"ws://127.0.0.1:4444/session/abc-123"}}}"#;
        let parsed = parse_firefox_session_response(sample).unwrap();
        assert_eq!(parsed.session_id, "abc-123");
        assert_eq!(parsed.browser_version, "161.0");
        assert_eq!(parsed.websocket_url, "ws://127.0.0.1:4444/session/abc-123");
    }
}
