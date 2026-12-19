//! MHW-DIST-01: Pure-CPU Asymmetric PP Cluster Planner & Activation Wire Framing v1 (`bf16`/`f16` + CRC32C).

use crate::error::{RepartirError, Result};

/// Wire frame magic bytes (`"APRF"`), version (`1`), and fixed 20-byte header size.
pub const FRAME_MAGIC: [u8; 4] = *b"APRF";
/// Activation wire framing protocol version.
pub const FRAME_VERSION_V1: u8 = 1;
/// Fixed header byte size (`magic[4]+ver[1]+dtype[1]+stage[2]+pos[4]+len[4]+crc[4]`).
pub const FRAME_HEADER_BYTES: usize = 20;

/// Parallelism strategy across cluster nodes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParallelStrategy {
    /// Asymmetric Pipeline Parallelism (2 stage-boundary transfers per token).
    Pipeline,
    /// Tensor Parallelism (requires high-bandwidth `NVLink`/`PCIe` `AllReduce`).
    Tensor,
}
/// Interconnect fabric between cluster nodes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Interconnect {
    /// Standard Ethernet / TCP LAN.
    TcpLan,
    /// Homogeneous `NVLink` / `NVSwitch` fabric.
    NvLink,
    /// Single-host `PCIe` peer-to-peer fabric.
    Pcie,
}
/// A compute node participating in a distributed inference cluster.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClusterNode {
    /// Hostname or IP address of the node.
    pub host: String,
    /// Usable GPU VRAM budget in bytes.
    pub usable_vram_bytes: u64,
}
/// Contiguous layer range `[layer_start, layer_end)` assigned to one pipeline stage.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PipelineStage {
    /// Host executing this stage.
    pub host: String,
    /// Inclusive starting layer index.
    pub layer_start: usize,
    /// Exclusive ending layer index.
    pub layer_end: usize,
}
/// Validated distributed execution plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DistributedClusterPlan {
    /// Chosen parallelism strategy.
    pub strategy: ParallelStrategy,
    /// Interconnect fabric.
    pub interconnect: Interconnect,
    /// Ordered pipeline stages covering `0..total_layers`.
    pub stages: Vec<PipelineStage>,
}

fn invalid(reason: impl Into<String>) -> RepartirError {
    RepartirError::InvalidTask { reason: reason.into() }
}

impl DistributedClusterPlan {
    /// Build and validate a distributed cluster plan.
    ///
    /// # Errors
    /// Fails closed on empty nodes, zero layers/VRAM, or TCP-TP without `allow_slow_tcp_tp`.
    pub fn build(
        nodes: &[ClusterNode],
        total_layers: usize,
        strategy: ParallelStrategy,
        interconnect: Interconnect,
        allow_slow_tcp_tp: bool,
    ) -> Result<Self> {
        if nodes.is_empty() || total_layers < nodes.len() {
            return Err(invalid("distributed plan: need nodes > 0 and total_layers >= nodes"));
        }
        if strategy == ParallelStrategy::Tensor
            && interconnect == Interconnect::TcpLan
            && !allow_slow_tcp_tp
        {
            return Err(invalid("refusing --parallel tp over TCP LAN; use --parallel pp"));
        }
        let total_vram: u128 = nodes.iter().map(|n| u128::from(n.usable_vram_bytes)).sum();
        if total_vram == 0 || nodes.iter().any(|n| n.usable_vram_bytes == 0) {
            return Err(invalid("distributed plan: every node must have VRAM > 0"));
        }
        let mut stages = Vec::with_capacity(nodes.len());
        let mut cursor = 0usize;
        for (idx, node) in nodes.iter().enumerate() {
            let rem_nodes = nodes.len() - idx - 1;
            let rem_layers = total_layers - cursor;
            let count = if rem_nodes == 0 {
                rem_layers
            } else {
                let num =
                    u128::from(node.usable_vram_bytes) * total_layers as u128 + total_vram / 2;
                usize::try_from(num / total_vram)
                    .unwrap_or(1)
                    .clamp(1, rem_layers.saturating_sub(rem_nodes).max(1))
            };
            let end = (cursor + count).min(total_layers);
            stages.push(PipelineStage {
                host: node.host.clone(),
                layer_start: cursor,
                layer_end: end,
            });
            cursor = end;
        }
        Ok(Self { strategy, interconnect, stages })
    }
}

/// Wire payload element type for stage-boundary activation transfers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ActivationDtype {
    /// IEEE bfloat16 (2 bytes/element).
    Bf16 = 1,
    /// IEEE float16 (2 bytes/element).
    F16 = 2,
}
/// Fixed 20-byte header for activation wire framing v1.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ActivationFrameHeader {
    /// Wire element dtype (`bf16` or `f16`).
    pub dtype: ActivationDtype,
    /// Pipeline stage index sending this frame.
    pub stage_id: u16,
    /// Sequence position of the activation token.
    pub seq_pos: u32,
    /// Byte length of the activation payload following this header.
    pub payload_len: u32,
    /// Castagnoli CRC32C checksum over the payload bytes.
    pub crc32c: u32,
}

/// Pure-Rust Castagnoli CRC32C checksum (polynomial `0x82F63B78`).
#[must_use]
pub fn crc32c_checksum(data: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &byte in data {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0x82F6_3B78 & (crc & 1).wrapping_neg());
        }
    }
    !crc
}

impl ActivationFrameHeader {
    /// Encode this header into a fixed 20-byte big-endian wire buffer.
    #[must_use]
    pub fn encode(self) -> [u8; FRAME_HEADER_BYTES] {
        let mut buf = [0u8; FRAME_HEADER_BYTES];
        buf[0..4].copy_from_slice(&FRAME_MAGIC);
        buf[4] = FRAME_VERSION_V1;
        buf[5] = self.dtype as u8;
        buf[6..8].copy_from_slice(&self.stage_id.to_be_bytes());
        buf[8..12].copy_from_slice(&self.seq_pos.to_be_bytes());
        buf[12..16].copy_from_slice(&self.payload_len.to_be_bytes());
        buf[16..20].copy_from_slice(&self.crc32c.to_be_bytes());
        buf
    }

    /// Decode and validate a 20-byte wire header against `payload`.
    ///
    /// # Errors
    /// Fails closed on bad magic, version, dtype, length, or CRC32C mismatch.
    pub fn decode_and_verify(buf: &[u8; FRAME_HEADER_BYTES], payload: &[u8]) -> Result<Self> {
        if buf[0..4] != FRAME_MAGIC || buf[4] != FRAME_VERSION_V1 {
            return Err(invalid("activation frame: invalid magic or version"));
        }
        let dtype = match buf[5] {
            1 => ActivationDtype::Bf16,
            2 => ActivationDtype::F16,
            other => return Err(invalid(format!("activation frame: bad dtype {other}"))),
        };
        let stage_id = u16::from_be_bytes([buf[6], buf[7]]);
        let seq_pos = u32::from_be_bytes([buf[8], buf[9], buf[10], buf[11]]);
        let payload_len = u32::from_be_bytes([buf[12], buf[13], buf[14], buf[15]]);
        let crc32c = u32::from_be_bytes([buf[16], buf[17], buf[18], buf[19]]);
        if payload.len() != payload_len as usize {
            return Err(invalid("activation frame: payload length mismatch"));
        }
        if crc32c_checksum(payload) != crc32c {
            return Err(invalid("activation frame: CRC32C checksum mismatch"));
        }
        Ok(Self { dtype, stage_id, seq_pos, payload_len, crc32c })
    }
}

#[cfg(test)]
#[path = "cluster_plan_tests.rs"]
mod cluster_plan_tests;
