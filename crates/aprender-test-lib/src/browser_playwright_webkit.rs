//! Wave 14A + Wave 34 (Fable52 hardened): W3C WebDriver 1.0 WebKit / Safari Engine Driver
//! (`WebKitDriverBrowser`) supporting Linux `WebKitWebDriver` (WebKitGTK), macOS `safaridriver`
//! (Safari), and SSH-tunneled remote macOS `safaridriver` (`launch_via_ssh_safaridriver`).

use crate::result::{ProbarError, ProbarResult};
use serde::{Deserialize, Serialize};

/// Metadata for a W3C WebDriver WebKit / Safari session.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WebKitSessionInfo {
    /// W3C WebDriver session ID.
    pub session_id: String,
    /// Reported browser name (`"safari"`, `"MiniBrowser"`, `"epiphany"`, etc.).
    pub browser_name: String,
    /// Reported browser version.
    pub browser_version: String,
}

/// Build a W3C WebDriver `POST /session` request body for Safari or WebKitGTK.
#[must_use]
pub fn build_webkit_session_request(browser_name: &str) -> String {
    serde_json::json!({
        "capabilities": {
            "alwaysMatch": {
                "browserName": browser_name
            }
        }
    })
    .to_string()
}

/// Parse a W3C WebDriver `POST /session` JSON response into [`WebKitSessionInfo`].
pub fn parse_webkit_session_response(body: &str) -> ProbarResult<WebKitSessionInfo> {
    let v: serde_json::Value = serde_json::from_str(body).map_err(|e| ProbarError::PageError {
        message: format!("Invalid WebKit WebDriver /session JSON: {e}"),
    })?;
    let val = v.get("value").ok_or_else(|| ProbarError::PageError {
        message: format!("Missing value in WebKit WebDriver response: {body}"),
    })?;
    let session_id = val
        .get("sessionId")
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| ProbarError::PageError {
            message: format!("Missing sessionId in WebKit WebDriver response: {body}"),
        })?
        .to_string();
    let caps = val.get("capabilities").unwrap_or(val);
    let browser_name = caps
        .get("browserName")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("webkit")
        .to_string();
    let browser_version = caps
        .get("browserVersion")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("unknown")
        .to_string();
    Ok(WebKitSessionInfo {
        session_id,
        browser_name,
        browser_version,
    })
}

/// Validate an SSH host specifier before passing it to `ssh -- <host>`.
#[cfg(feature = "browser")]
fn is_valid_ssh_host(ssh_host: &str) -> bool {
    !ssh_host.is_empty()
        && !ssh_host.starts_with('-')
        && ssh_host
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b':' | b'@' | b'-'))
}

#[cfg(feature = "browser")]
mod webkit_driver_impl {
    use super::*;
    use base64::Engine;
    use std::process::{Child, Command, Stdio};
    use std::time::{Duration, Instant};

    const MAX_WEBDRIVER_RESPONSE_BYTES: u64 = 64 * 1024 * 1024;
    const WEBDRIVER_IO_TIMEOUT: Duration = Duration::from_secs(10);

    /// RAII guard ensuring spawned driver/SSH child processes are killed & reaped on cancellation/error.
    struct ChildGuard(Option<Child>);

    impl ChildGuard {
        fn new(child: Child) -> Self {
            Self(Some(child))
        }

        fn try_exited(&mut self) -> Option<String> {
            if let Some(ref mut c) = self.0 {
                if let Ok(Some(status)) = c.try_wait() {
                    return Some(status.to_string());
                }
            }
            None
        }

        fn take(mut self) -> Option<Child> {
            self.0.take()
        }
    }

    impl Drop for ChildGuard {
        fn drop(&mut self) {
            if let Some(ref mut c) = self.0 {
                let _ = c.kill();
                let _ = c.wait();
            }
        }
    }

    async fn webdriver_http(
        host: &str,
        port: u16,
        method: &str,
        path: &str,
        body: Option<&str>,
    ) -> ProbarResult<(u16, String)> {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let fut = async {
            let mut stream = tokio::net::TcpStream::connect((host, port))
                .await
                .map_err(|e| ProbarError::PageError {
                    message: format!("WebKit WebDriver TCP connect {host}:{port} failed: {e}"),
                })?;
            let payload = body.unwrap_or("");
            let req = format!(
                "{method} {path} HTTP/1.1\r\nHost: {host}:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
                payload.len()
            );
            stream
                .write_all(req.as_bytes())
                .await
                .map_err(|e| ProbarError::PageError {
                    message: format!("WebKit WebDriver write failed: {e}"),
                })?;
            let mut raw = Vec::new();
            stream
                .take(MAX_WEBDRIVER_RESPONSE_BYTES)
                .read_to_end(&mut raw)
                .await
                .map_err(|e| ProbarError::PageError {
                    message: format!("WebKit WebDriver read failed: {e}"),
                })?;
            let text = String::from_utf8_lossy(&raw);
            let (hdr, resp_body) =
                text.split_once("\r\n\r\n")
                    .ok_or_else(|| ProbarError::PageError {
                        message: "Malformed HTTP response from WebKit WebDriver".to_string(),
                    })?;
            let status: u16 = hdr
                .lines()
                .next()
                .and_then(|l| l.split_whitespace().nth(1))
                .and_then(|s| s.parse().ok())
                .unwrap_or(500);
            Ok((status, resp_body.to_string()))
        };

        tokio::time::timeout(WEBDRIVER_IO_TIMEOUT, fut)
            .await
            .map_err(|_| ProbarError::PageError {
                message: format!("WebKit WebDriver HTTP {method} {path} timed out after 10s"),
            })?
    }

    async fn wait_for_driver_ready(
        guard: &mut ChildGuard,
        port: u16,
        timeout: Duration,
        label: &str,
    ) -> ProbarResult<()> {
        let deadline = Instant::now() + timeout;
        loop {
            if let Some(status) = guard.try_exited() {
                return Err(ProbarError::BrowserLaunchError {
                    message: format!("{label} exited prematurely with {status}"),
                });
            }
            if let Ok((200, _)) = webdriver_http("127.0.0.1", port, "GET", "/status", None).await {
                return Ok(());
            }
            if Instant::now() >= deadline {
                return Err(ProbarError::BrowserLaunchError {
                    message: format!(
                        "{label} did not listen on port {port} within {}s",
                        timeout.as_secs()
                    ),
                });
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    }

    fn bind_ephemeral_port(label: &str) -> ProbarResult<u16> {
        let listener =
            std::net::TcpListener::bind("127.0.0.1:0").map_err(|e| ProbarError::PageError {
                message: format!("bind ephemeral {label} port: {e}"),
            })?;
        let port = listener
            .local_addr()
            .map_err(|e| ProbarError::PageError {
                message: format!("local_addr: {e}"),
            })?
            .port();
        drop(listener);
        Ok(port)
    }

    /// W3C WebDriver 1.0 client for Safari (`safaridriver`) and WebKitGTK (`WebKitWebDriver`).
    pub struct WebKitDriverBrowser {
        child: Option<Child>,
        host: String,
        port: u16,
        info: WebKitSessionInfo,
    }

    impl Drop for WebKitDriverBrowser {
        fn drop(&mut self) {
            if let Some(ref mut c) = self.child {
                let _ = c.kill();
                let _ = c.wait();
            }
        }
    }

    impl WebKitDriverBrowser {
        /// Connect to an already-running remote `safaridriver` or `WebKitWebDriver` endpoint.
        pub async fn connect_remote(
            host: impl Into<String>,
            port: u16,
            browser_name: &str,
        ) -> ProbarResult<Self> {
            let host = host.into();
            let req_body = build_webkit_session_request(browser_name);
            let (status, resp_body) =
                webdriver_http(&host, port, "POST", "/session", Some(&req_body)).await?;
            if status != 200 {
                return Err(ProbarError::BrowserLaunchError {
                    message: format!("WebKit WebDriver /session failed ({status}): {resp_body}"),
                });
            }
            let info = parse_webkit_session_response(&resp_body)?;
            Ok(Self {
                child: None,
                host,
                port,
                info,
            })
        }

        /// Spawn a local `WebKitWebDriver` (Linux) or `safaridriver` (macOS) binary and open a session.
        pub async fn launch_local(driver_binary: &str, browser_name: &str) -> ProbarResult<Self> {
            let port = bind_ephemeral_port("WebKit driver")?;
            let child = Command::new(driver_binary)
                .args(["-p", &port.to_string()])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .map_err(|e| ProbarError::BrowserLaunchError {
                    message: format!("failed to spawn {driver_binary}: {e}"),
                })?;
            let mut guard = ChildGuard::new(child);
            wait_for_driver_ready(&mut guard, port, Duration::from_secs(6), driver_binary).await?;
            let mut drv = Self::connect_remote("127.0.0.1", port, browser_name).await?;
            drv.child = guard.take();
            Ok(drv)
        }

        /// Launch `safaridriver` on a remote macOS host over an SSH local port-forward tunnel
        /// with PTY allocation (`-tt`) and keepalive so remote `safaridriver` terminates cleanly.
        pub async fn launch_via_ssh_safaridriver(ssh_host: &str) -> ProbarResult<Self> {
            if !is_valid_ssh_host(ssh_host) {
                return Err(ProbarError::BrowserLaunchError {
                    message: format!("invalid ssh_host for safaridriver: {ssh_host:?}"),
                });
            }
            let port = bind_ephemeral_port("SSH safaridriver")?;
            let forward = format!("{port}:127.0.0.1:{port}");
            let remote_cmd = format!("exec safaridriver -p {port}");
            let child = Command::new("ssh")
                .args([
                    "-tt",
                    "-o",
                    "BatchMode=yes",
                    "-o",
                    "ExitOnForwardFailure=yes",
                    "-o",
                    "ConnectTimeout=5",
                    "-o",
                    "ServerAliveInterval=5",
                    "-o",
                    "ServerAliveCountMax=2",
                    "-L",
                    &forward,
                    "--",
                    ssh_host,
                    &remote_cmd,
                ])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .map_err(|e| ProbarError::BrowserLaunchError {
                    message: format!("failed to spawn ssh safaridriver tunnel to {ssh_host}: {e}"),
                })?;

            let mut guard = ChildGuard::new(child);
            let label = format!("remote safaridriver on {ssh_host}");
            wait_for_driver_ready(&mut guard, port, Duration::from_secs(8), &label).await?;
            let mut drv = Self::connect_remote("127.0.0.1", port, "safari").await?;
            drv.child = guard.take();
            Ok(drv)
        }

        /// Return session metadata.
        #[must_use]
        pub fn session_info(&self) -> &WebKitSessionInfo {
            &self.info
        }

        /// Navigate to `url` (`POST /session/{id}/url`).
        pub async fn navigate(&self, url: &str) -> ProbarResult<()> {
            let path = format!("/session/{}/url", self.info.session_id);
            let body = serde_json::json!({ "url": url }).to_string();
            let (status, resp) =
                webdriver_http(&self.host, self.port, "POST", &path, Some(&body)).await?;
            if status != 200 {
                return Err(ProbarError::PageError {
                    message: format!("WebKit navigate failed ({status}): {resp}"),
                });
            }
            Ok(())
        }

        /// Execute synchronous JavaScript (`POST /session/{id}/execute/sync`) and return `value`.
        pub async fn execute_script(&self, script: &str) -> ProbarResult<serde_json::Value> {
            let path = format!("/session/{}/execute/sync", self.info.session_id);
            let body = serde_json::json!({ "script": script, "args": [] }).to_string();
            let (status, resp) =
                webdriver_http(&self.host, self.port, "POST", &path, Some(&body)).await?;
            if status != 200 {
                return Err(ProbarError::PageError {
                    message: format!("WebKit execute_script failed ({status}): {resp}"),
                });
            }
            let v: serde_json::Value =
                serde_json::from_str(&resp).map_err(|e| ProbarError::PageError {
                    message: format!("Invalid WebKit execute_script JSON: {e}"),
                })?;
            Ok(v.get("value").cloned().unwrap_or(serde_json::Value::Null))
        }

        /// Capture a PNG screenshot (`GET /session/{id}/screenshot`).
        pub async fn screenshot_png(&self) -> ProbarResult<Vec<u8>> {
            let path = format!("/session/{}/screenshot", self.info.session_id);
            let (status, resp) = webdriver_http(&self.host, self.port, "GET", &path, None).await?;
            if status != 200 {
                return Err(ProbarError::PageError {
                    message: format!("WebKit screenshot failed ({status}): {resp}"),
                });
            }
            let v: serde_json::Value =
                serde_json::from_str(&resp).map_err(|e| ProbarError::PageError {
                    message: format!("Invalid WebKit screenshot JSON: {e}"),
                })?;
            let b64 = v
                .get("value")
                .and_then(serde_json::Value::as_str)
                .ok_or_else(|| ProbarError::PageError {
                    message: format!("WebKit screenshot missing base64 value: {resp}"),
                })?;
            base64::engine::general_purpose::STANDARD
                .decode(b64)
                .map_err(|e| ProbarError::PageError {
                    message: format!("WebKit screenshot base64 decode failed: {e}"),
                })
        }

        /// Close the W3C WebDriver session (`DELETE /session/{id}`).
        pub async fn close(mut self) -> ProbarResult<()> {
            let path = format!("/session/{}", self.info.session_id);
            let _ = webdriver_http(&self.host, self.port, "DELETE", &path, None).await;
            if let Some(ref mut c) = self.child {
                let _ = c.kill();
                let _ = c.wait();
            }
            Ok(())
        }
    }
}

#[cfg(feature = "browser")]
pub use webkit_driver_impl::WebKitDriverBrowser;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn webkit_session_request_and_response_roundtrip() {
        let req = build_webkit_session_request("safari");
        let v: serde_json::Value = serde_json::from_str(&req).unwrap();
        assert_eq!(v["capabilities"]["alwaysMatch"]["browserName"], "safari");

        let sample = r#"{"value":{"sessionId":"wk-99","capabilities":{"browserName":"safari","browserVersion":"18.2"}}}"#;
        let info = parse_webkit_session_response(sample).unwrap();
        assert_eq!(info.session_id, "wk-99");
        assert_eq!(info.browser_name, "safari");
        assert_eq!(info.browser_version, "18.2");
    }
}
