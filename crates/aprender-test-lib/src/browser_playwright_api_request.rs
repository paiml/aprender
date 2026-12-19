//! Wave 14B: Playwright `APIRequestContext` Parity (`ProbarApiClient`)
//! — zero-dependency async HTTP/1.1 client for hybrid API + Browser E2E tests
//! (`get`, `post_json`, `delete`, custom headers, JSON assertions, latency timing).

use crate::result::{ProbarError, ProbarResult};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::time::Instant;

/// Response returned by [`ProbarApiClient`] requests (Playwright `APIResponse` parity).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ApiTestResponse {
    /// HTTP status code (`200`, `201`, `404`, etc.).
    pub status: u16,
    /// Lowercased response header map.
    pub headers: HashMap<String, String>,
    /// Raw UTF-8 response body text.
    pub body: String,
    /// End-to-end request duration in milliseconds.
    pub duration_ms: u64,
}

impl ApiTestResponse {
    /// Return true if status is 2xx (`200..=299`).
    #[must_use]
    pub const fn ok(&self) -> bool {
        self.status >= 200 && self.status < 300
    }

    /// Parse the response body as JSON.
    pub fn json(&self) -> ProbarResult<serde_json::Value> {
        serde_json::from_str(&self.body).map_err(|e| ProbarError::PageError {
            message: format!("ApiTestResponse::json parse failed: {e}"),
        })
    }
}

/// Parse an `http://host:port/path` URL into `(host, port, path)`.
pub fn parse_http_base_url(url: &str) -> ProbarResult<(String, u16, String)> {
    let rest = url
        .strip_prefix("http://")
        .ok_or_else(|| ProbarError::PageError {
            message: format!("ProbarApiClient expects http:// URL, got {url:?}"),
        })?;
    let (host_port, path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, "/"),
    };
    let (host, port) = match host_port.rsplit_once(':') {
        Some((h, p)) => (
            h.to_string(),
            p.parse::<u16>().map_err(|e| ProbarError::PageError {
                message: format!("Invalid port in {url:?}: {e}"),
            })?,
        ),
        None => (host_port.to_string(), 80),
    };
    Ok((host, port, path.to_string()))
}

fn reject_crlf(label: &str, value: &str) -> ProbarResult<()> {
    if value.contains('\r') || value.contains('\n') {
        return Err(ProbarError::PageError {
            message: format!("ProbarApiClient rejected CRLF injection in {label}"),
        });
    }
    Ok(())
}

fn decode_chunked_bytes(raw: &[u8]) -> ProbarResult<Vec<u8>> {
    let mut out = Vec::new();
    let mut rest = raw;
    loop {
        let Some(pos) = rest.windows(2).position(|w| w == b"\r\n") else {
            return Err(ProbarError::PageError {
                message: "Malformed chunked body: missing CRLF after chunk size".to_string(),
            });
        };
        let size_line = std::str::from_utf8(&rest[..pos]).map_err(|e| ProbarError::PageError {
            message: format!("Invalid UTF-8 in chunk size line: {e}"),
        })?;
        let hex = size_line.split(';').next().unwrap_or("").trim();
        let len = usize::from_str_radix(hex, 16).map_err(|e| ProbarError::PageError {
            message: format!("Invalid chunked size {hex:?}: {e}"),
        })?;
        let after_size = &rest[pos + 2..];
        if len == 0 {
            break;
        }
        let need = len.checked_add(2).ok_or_else(|| ProbarError::PageError {
            message: "Chunked HTTP size overflow".to_string(),
        })?;
        if after_size.len() < need || &after_size[len..need] != b"\r\n" {
            return Err(ProbarError::PageError {
                message: "Truncated or malformed chunked HTTP body".to_string(),
            });
        }
        out.extend_from_slice(&after_size[..len]);
        rest = &after_size[need..];
    }
    Ok(out)
}

/// Decode an RFC 7230 HTTP/1.1 `Transfer-Encoding: chunked` body payload.
pub fn decode_chunked_body(raw: &str) -> ProbarResult<String> {
    let bytes = decode_chunked_bytes(raw.as_bytes())?;
    String::from_utf8(bytes).map_err(|e| ProbarError::PageError {
        message: format!("Decoded chunked body is not valid UTF-8: {e}"),
    })
}

/// Playwright `APIRequestContext`-compatible HTTP test client with default headers and base URL.
#[derive(Debug, Clone)]
pub struct ProbarApiClient {
    base_url: String,
    default_headers: Vec<(String, String)>,
    timeout_ms: u64,
}

impl ProbarApiClient {
    /// Create a new API request context rooted at `base_url` (e.g. `"http://127.0.0.1:8080"`).
    #[must_use]
    pub fn new(base_url: impl Into<String>) -> Self {
        Self {
            base_url: base_url.into().trim_end_matches('/').to_string(),
            default_headers: Vec::new(),
            timeout_ms: 30_000,
        }
    }

    /// Set the per-request connect + read/write timeout in milliseconds.
    #[must_use]
    pub const fn with_timeout_ms(mut self, timeout_ms: u64) -> Self {
        self.timeout_ms = timeout_ms;
        self
    }

    /// Attach a default header sent with every request (e.g. `Authorization`).
    #[must_use]
    pub fn with_header(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.default_headers.push((name.into(), value.into()));
        self
    }

    /// Execute an HTTP request (`GET`, `POST`, `PUT`, `DELETE`) against `path`.
    pub async fn request(
        &self,
        method: &str,
        path: &str,
        body: Option<&str>,
        content_type: Option<&str>,
    ) -> ProbarResult<ApiTestResponse> {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let full = if path.starts_with("http://") {
            path.to_string()
        } else if path.contains("://") {
            return Err(ProbarError::PageError {
                message: format!("ProbarApiClient supports http:// only, got {path:?}"),
            });
        } else {
            format!("{}/{}", self.base_url, path.trim_start_matches('/'))
        };
        let (host, port, req_path) = parse_http_base_url(&full)?;
        reject_crlf("method", method)?;
        reject_crlf("path", &req_path)?;
        if let Some(ct) = content_type {
            reject_crlf("Content-Type", ct)?;
        }
        for (k, v) in &self.default_headers {
            reject_crlf("header name", k)?;
            reject_crlf("header value", v)?;
        }
        let t0 = Instant::now();
        let budget = std::time::Duration::from_millis(self.timeout_ms.max(1));
        let payload = body.unwrap_or("").to_string();
        let mut raw_req = format!(
            "{method} {req_path} HTTP/1.1\r\nHost: {host}:{port}\r\nConnection: close\r\nContent-Length: {}\r\n",
            payload.len()
        );
        if let Some(ct) = content_type {
            raw_req.push_str(&format!("Content-Type: {ct}\r\n"));
        }
        for (k, v) in &self.default_headers {
            raw_req.push_str(&format!("{k}: {v}\r\n"));
        }
        raw_req.push_str("\r\n");
        raw_req.push_str(&payload);

        const MAX_RESPONSE_BYTES: u64 = 16 * 1024 * 1024;
        let raw_resp = tokio::time::timeout(budget, async {
            let mut stream = tokio::net::TcpStream::connect((host.as_str(), port))
                .await
                .map_err(|e| ProbarError::PageError {
                    message: format!("ProbarApiClient connect {host}:{port} failed: {e}"),
                })?;
            stream
                .write_all(raw_req.as_bytes())
                .await
                .map_err(|e| ProbarError::PageError {
                    message: format!("ProbarApiClient write failed: {e}"),
                })?;
            let mut buf = Vec::new();
            stream
                .take(MAX_RESPONSE_BYTES)
                .read_to_end(&mut buf)
                .await
                .map_err(|e| ProbarError::PageError {
                    message: format!("ProbarApiClient read failed: {e}"),
                })?;
            Ok::<Vec<u8>, ProbarError>(buf)
        })
        .await
        .map_err(|_| ProbarError::PageError {
            message: format!(
                "ProbarApiClient {method} {full} timed out after {}ms",
                self.timeout_ms
            ),
        })??;
        let split_idx = raw_resp
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .ok_or_else(|| ProbarError::PageError {
                message: "Malformed HTTP response: missing header terminator".to_string(),
            })?;
        let hdr_part = String::from_utf8_lossy(&raw_resp[..split_idx]);
        let body_bytes = &raw_resp[split_idx + 4..];
        let mut lines = hdr_part.lines();
        let status_line = lines.next().ok_or_else(|| ProbarError::PageError {
            message: "Malformed HTTP response: missing status line".to_string(),
        })?;
        let status: u16 = status_line
            .split_whitespace()
            .nth(1)
            .and_then(|s| s.parse().ok())
            .ok_or_else(|| ProbarError::PageError {
                message: format!("Malformed HTTP status line: {status_line:?}"),
            })?;
        let mut headers = HashMap::new();
        for line in lines {
            if let Some((k, v)) = line.split_once(':') {
                headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
            }
        }
        let is_chunked = headers
            .get("transfer-encoding")
            .is_some_and(|v| v.to_ascii_lowercase().contains("chunked"));
        let decoded_body = if is_chunked {
            String::from_utf8_lossy(&decode_chunked_bytes(body_bytes)?).into_owned()
        } else {
            String::from_utf8_lossy(body_bytes).into_owned()
        };
        Ok(ApiTestResponse {
            status,
            headers,
            body: decoded_body,
            duration_ms: u64::try_from(t0.elapsed().as_millis()).unwrap_or(u64::MAX),
        })
    }

    /// Issue an HTTP `GET` request.
    pub async fn get(&self, path: &str) -> ProbarResult<ApiTestResponse> {
        self.request("GET", path, None, None).await
    }

    /// Issue an HTTP `POST` request with a JSON payload.
    pub async fn post_json(
        &self,
        path: &str,
        body: &serde_json::Value,
    ) -> ProbarResult<ApiTestResponse> {
        self.request(
            "POST",
            path,
            Some(&body.to_string()),
            Some("application/json"),
        )
        .await
    }

    /// Issue an HTTP `DELETE` request.
    pub async fn delete(&self, path: &str) -> ProbarResult<ApiTestResponse> {
        self.request("DELETE", path, None, None).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn api_url_parser_and_response_helpers_work() {
        let (h, p, path) = parse_http_base_url("http://127.0.0.1:18780/api/health").unwrap();
        assert_eq!(
            (h.as_str(), p, path.as_str()),
            ("127.0.0.1", 18780, "/api/health")
        );
        let r = ApiTestResponse {
            status: 201,
            headers: HashMap::new(),
            body: r#"{"ok":true}"#.into(),
            duration_ms: 4,
        };
        assert!(r.ok());
        assert_eq!(r.json().unwrap()["ok"], true);
        let decoded = decode_chunked_body("5\r\nhello\r\n7\r\n probar\r\n0\r\n\r\n").unwrap();
        assert_eq!(decoded, "hello probar");
    }
}
