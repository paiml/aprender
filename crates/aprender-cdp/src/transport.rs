//! CDP transport abstraction with `--remote-debugging-pipe` (NUL-framed) as primary
//! and strictly loopback-verified opt-in TCP fallback configuration.

use crate::protocol::{CdpCommand, CdpMessage};
use std::future::Future;
use std::net::SocketAddr;
use std::path::Path;
use thiserror::Error;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

/// Maximum single CDP frame size (16 MiB) to prevent unbounded memory growth.
pub const MAX_CDP_FRAME_BYTES: usize = 16 * 1024 * 1024;

/// Transport-level failures for CDP I/O and fallback validation.
#[derive(Debug, Error)]
pub enum TransportError {
    /// Underlying I/O failure.
    #[error("CDP transport I/O error: {0}")]
    Io(#[from] std::io::Error),
    /// JSON serialization/deserialization failure.
    #[error("CDP JSON codec error: {0}")]
    Json(#[from] serde_json::Error),
    /// Pipe closed cleanly before a complete message arrived.
    #[error("CDP transport closed (EOF)")]
    Closed,
    /// Frame exceeded `MAX_CDP_FRAME_BYTES`.
    #[error("CDP frame exceeded max size ({limit} bytes)")]
    FrameTooLarge {
        /// Configured byte limit.
        limit: usize,
    },
    /// Rejected non-loopback, malformed, or forged fallback endpoint.
    #[error("CDP fallback validation rejected: {0}")]
    InvalidFallback(String),
    /// CDP JSON-RPC command returned a protocol error object.
    #[error("CDP protocol error {code}: {message}")]
    CdpError {
        /// JSON-RPC error code.
        code: i64,
        /// JSON-RPC error message.
        message: String,
    },
}

/// Abstract bidirectional CDP message transport.
pub trait CdpTransport {
    /// Send a single JSON-RPC 2.0 command.
    fn send(&mut self, cmd: &CdpCommand)
        -> impl Future<Output = Result<(), TransportError>> + Send;

    /// Receive the next inbound response or event message.
    fn recv(&mut self) -> impl Future<Output = Result<CdpMessage, TransportError>> + Send;
}

/// Primary `--remote-debugging-pipe` transport speaking NUL-delimited (`0x00`) JSON-RPC 2.0
/// over separate read (fd 4) and write (fd 3) streams.
#[derive(Debug)]
pub struct PipeTransport<R, W> {
    reader: BufReader<R>,
    writer: W,
    max_frame_bytes: usize,
    partial_frame: Vec<u8>,
}

impl<R, W> PipeTransport<R, W>
where
    R: tokio::io::AsyncRead + Unpin + Send,
    W: tokio::io::AsyncWrite + Unpin + Send,
{
    /// Create a new NUL-delimited pipe transport with default 16 MiB frame cap.
    #[must_use]
    pub fn new(reader: R, writer: W) -> Self {
        Self::with_max_frame_bytes(reader, writer, MAX_CDP_FRAME_BYTES)
    }

    /// Create a pipe transport with an explicit frame byte cap.
    #[must_use]
    pub fn with_max_frame_bytes(reader: R, writer: W, max_frame_bytes: usize) -> Self {
        Self {
            reader: BufReader::new(reader),
            writer,
            max_frame_bytes: max_frame_bytes.max(128),
            partial_frame: Vec::new(),
        }
    }

    async fn read_frame_bytes(&mut self) -> Result<Vec<u8>, TransportError> {
        let limit = self.max_frame_bytes;
        loop {
            let available = self.reader.fill_buf().await?;
            if available.is_empty() {
                self.partial_frame.clear();
                return Err(TransportError::Closed);
            }
            let (consumed, result) = scan_chunk(&mut self.partial_frame, available, limit);
            self.reader.consume(consumed);
            match result {
                Ok(Some(done)) => return Ok(done),
                Ok(None) => {}
                Err(err) => {
                    self.partial_frame.clear();
                    return Err(err);
                }
            }
        }
    }
}

fn scan_chunk(
    buf: &mut Vec<u8>,
    available: &[u8],
    limit: usize,
) -> (usize, Result<Option<Vec<u8>>, TransportError>) {
    if let Some(pos) = available.iter().position(|&b| b == 0u8) {
        let too_large = buf.len().saturating_add(pos) > limit;
        if !too_large {
            buf.extend_from_slice(&available[..pos]);
        }
        let outcome = if too_large {
            Err(TransportError::FrameTooLarge { limit })
        } else {
            Ok(Some(std::mem::take(buf)))
        };
        return (pos + 1, outcome);
    }
    let len = available.len();
    let too_large = buf.len().saturating_add(len) > limit;
    if !too_large {
        buf.extend_from_slice(available);
    }
    let outcome = if too_large {
        Err(TransportError::FrameTooLarge { limit })
    } else {
        Ok(None)
    };
    (len, outcome)
}

impl<R, W> CdpTransport for PipeTransport<R, W>
where
    R: tokio::io::AsyncRead + Unpin + Send,
    W: tokio::io::AsyncWrite + Unpin + Send,
{
    async fn send(&mut self, cmd: &CdpCommand) -> Result<(), TransportError> {
        let mut encoded = serde_json::to_vec(cmd)?;
        if encoded.len() > self.max_frame_bytes {
            return Err(TransportError::FrameTooLarge {
                limit: self.max_frame_bytes,
            });
        }
        encoded.push(0u8);
        self.writer.write_all(&encoded).await?;
        self.writer.flush().await?;
        Ok(())
    }

    async fn recv(&mut self) -> Result<CdpMessage, TransportError> {
        loop {
            let frame = self.read_frame_bytes().await?;
            if !frame.is_empty() {
                return Ok(CdpMessage::from_json_slice(&frame)?);
            }
        }
    }
}

/// Strictly validated opt-in TCP loopback fallback configuration.
///
/// Primary mode (`--remote-debugging-pipe`) never reads `DevToolsActivePort` at all.
#[derive(Clone, PartialEq, Eq)]
pub struct TcpFallbackConfig {
    /// Bound loopback socket address (must satisfy `addr.ip().is_loopback()`).
    pub bind_addr: SocketAddr,
    /// Per-launch random origin token passed via `--remote-allow-origins=<token>`.
    pub allow_origin_token: String,
}

impl std::fmt::Debug for TcpFallbackConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TcpFallbackConfig")
            .field("bind_addr", &self.bind_addr)
            .field("allow_origin_token", &"[REDACTED]")
            .finish()
    }
}

impl TcpFallbackConfig {
    /// Construct and validate an opt-in loopback fallback config.
    pub fn new(bind_addr: SocketAddr, allow_origin_token: String) -> Result<Self, TransportError> {
        if !bind_addr.ip().is_loopback() {
            return Err(TransportError::InvalidFallback(format!(
                "non-loopback bind address forbidden: {}",
                bind_addr.ip()
            )));
        }
        if bind_addr.port() == 0 {
            return Err(TransportError::InvalidFallback(
                "ephemeral port 0 forbidden without explicit pre-bound socket".to_string(),
            ));
        }
        if allow_origin_token.len() < 16
            || !allow_origin_token
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
        {
            return Err(TransportError::InvalidFallback(
                "allow_origin_token must be >=16 ASCII alphanumeric/-/_ chars".to_string(),
            ));
        }
        Ok(Self {
            bind_addr,
            allow_origin_token,
        })
    }

    /// Reject any pre-existing `DevToolsActivePort` file in `user_data_dir` (BR-001b).
    ///
    /// Primary pipe transport ignores `DevToolsActivePort`; TCP fallback refuses a
    /// pre-populated/forged file unless it was freshly unlinked prior to spawn.
    pub fn refuse_stale_devtools_active_port(user_data_dir: &Path) -> Result<(), TransportError> {
        let port_file = user_data_dir.join("DevToolsActivePort");
        if port_file.exists() || port_file.symlink_metadata().is_ok() {
            return Err(TransportError::InvalidFallback(format!(
                "refusing pre-existing or forged DevToolsActivePort at {}",
                port_file.display()
            )));
        }
        Ok(())
    }
}
