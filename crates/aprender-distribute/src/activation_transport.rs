//! MHW-DIST-02: Zero-polling framed `TCP_NODELAY` activation transport (`#![deny(unsafe_code)]`).
//!
//! Moves `bf16`/`f16` hidden-state activations between Pipeline Parallelism stages using
//! blocking `read_exact`/`write_all` with a 16-byte framed header and `MAX_FRAME_BYTES`
//! fail-closed cap (zero spin-polling, zero unsafe code).

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::time::Duration;

/// 4-byte wire magic for `aprender-distribute` framed activation transport.
pub const TRANSPORT_MAGIC: [u8; 4] = *b"APRT";

/// Protocol version byte.
pub const TRANSPORT_VERSION: u8 = 1;

/// Maximum single-frame payload bytes (`64 MiB`) to prevent OOM `DoS` from corrupted headers.
pub const MAX_FRAME_BYTES: usize = 64 * 1024 * 1024;

/// A single received pipeline-stage activation frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TransportFrame {
    /// Pipeline stage index that produced this frame.
    pub stage_id: u16,
    /// Sequence / KV position.
    pub seq_pos: u32,
    /// Raw activation payload bytes (`bf16` or `f16`).
    pub payload: Vec<u8>,
}

/// Zero-polling framed `TCP_NODELAY` transport for Pipeline Parallelism stages.
#[derive(Debug)]
pub struct ActivationTransport {
    stream: TcpStream,
}

impl ActivationTransport {
    /// Bind a listener on `bind_addr` and return the listener plus its resolved local address.
    ///
    /// # Errors
    /// Fails closed on bind or `local_addr` query errors.
    pub fn bind(bind_addr: SocketAddr) -> Result<(TcpListener, SocketAddr), String> {
        let listener =
            TcpListener::bind(bind_addr).map_err(|e| format!("transport bind failed: {e}"))?;
        let local =
            listener.local_addr().map_err(|e| format!("transport local_addr failed: {e}"))?;
        Ok((listener, local))
    }

    /// Accept a single peer connection on a bound listener with `TCP_NODELAY` enabled.
    ///
    /// # Errors
    /// Fails closed on accept or socket configuration errors.
    pub fn accept(listener: &TcpListener) -> Result<Self, String> {
        let (stream, _peer) =
            listener.accept().map_err(|e| format!("transport accept failed: {e}"))?;
        Self::from_stream(stream)
    }

    /// Configure the underlying socket read timeout (used to bound blocking receives).
    ///
    /// # Errors
    /// Fails closed if `set_read_timeout` fails.
    pub fn set_read_timeout(&self, timeout: Option<Duration>) -> Result<(), String> {
        self.stream
            .set_read_timeout(timeout)
            .map_err(|e| format!("transport set_read_timeout failed: {e}"))
    }

    /// Connect to a remote pipeline stage at `peer_addr` with `TCP_NODELAY` and timeout.
    ///
    /// # Errors
    /// Fails closed on connection timeout or socket configuration errors.
    pub fn connect(peer_addr: SocketAddr, timeout: Duration) -> Result<Self, String> {
        let stream = TcpStream::connect_timeout(&peer_addr, timeout)
            .map_err(|e| format!("transport connect failed: {e}"))?;
        Self::from_stream(stream)
    }

    /// Wrap an existing `TcpStream` with `TCP_NODELAY` enabled.
    ///
    /// # Errors
    /// Fails closed if `set_nodelay(true)` fails.
    pub fn from_stream(stream: TcpStream) -> Result<Self, String> {
        stream.set_nodelay(true).map_err(|e| format!("transport set_nodelay failed: {e}"))?;
        Ok(Self { stream })
    }

    /// Return whether `TCP_NODELAY` is enabled on the underlying socket.
    ///
    /// # Errors
    /// Fails closed if the socket option cannot be queried.
    pub fn nodelay(&self) -> Result<bool, String> {
        self.stream.nodelay().map_err(|e| format!("transport nodelay query failed: {e}"))
    }

    /// Send one activation frame (`16`-byte header + payload) and flush immediately.
    ///
    /// # Errors
    /// Fails closed if `payload.len() > MAX_FRAME_BYTES` or on I/O failure.
    pub fn send_frame(&mut self, frame: &TransportFrame) -> Result<(), String> {
        if frame.payload.len() > MAX_FRAME_BYTES {
            return Err(format!(
                "transport send: payload {} exceeds MAX_FRAME_BYTES {}",
                frame.payload.len(),
                MAX_FRAME_BYTES
            ));
        }
        let len_u32 = u32::try_from(frame.payload.len())
            .map_err(|_| "transport send: payload length overflows u32".to_string())?;
        let mut hdr = [0u8; 16];
        hdr[0..4].copy_from_slice(&TRANSPORT_MAGIC);
        hdr[4] = TRANSPORT_VERSION;
        hdr[5] = 0;
        hdr[6..8].copy_from_slice(&frame.stage_id.to_le_bytes());
        hdr[8..12].copy_from_slice(&frame.seq_pos.to_le_bytes());
        hdr[12..16].copy_from_slice(&len_u32.to_le_bytes());
        self.stream
            .write_all(&hdr)
            .and_then(|()| self.stream.write_all(&frame.payload))
            .and_then(|()| self.stream.flush())
            .map_err(|e| format!("transport send failed: {e}"))
    }

    /// Blocking zero-polling receive of one activation frame.
    ///
    /// # Errors
    /// Fails closed on bad magic/version, payload exceeding `MAX_FRAME_BYTES`, or truncated read.
    pub fn recv_frame(&mut self) -> Result<TransportFrame, String> {
        let mut hdr = [0u8; 16];
        self.stream
            .read_exact(&mut hdr)
            .map_err(|e| format!("transport recv header failed: {e}"))?;
        if hdr[0..4] != TRANSPORT_MAGIC {
            return Err("transport recv: bad frame magic".into());
        }
        if hdr[4] != TRANSPORT_VERSION {
            return Err(format!("transport recv: unsupported version {}", hdr[4]));
        }
        let stage_id = u16::from_le_bytes([hdr[6], hdr[7]]);
        let seq_pos = u32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]);
        let payload_len = u32::from_le_bytes([hdr[12], hdr[13], hdr[14], hdr[15]]) as usize;
        if payload_len > MAX_FRAME_BYTES {
            return Err(format!(
                "transport recv: payload {payload_len} exceeds MAX_FRAME_BYTES {MAX_FRAME_BYTES}"
            ));
        }
        let mut payload = vec![0u8; payload_len];
        self.stream
            .read_exact(&mut payload)
            .map_err(|e| format!("transport recv payload failed: {e}"))?;
        Ok(TransportFrame { stage_id, seq_pos, payload })
    }
}

#[cfg(test)]
#[path = "activation_transport_tests.rs"]
mod activation_transport_tests;
