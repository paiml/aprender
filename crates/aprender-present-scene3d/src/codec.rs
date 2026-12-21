//! Single shared bounds-checked `PMATGR3D` v1 binary codec (`contracts/present-scene3d-v1.yaml`).

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::f32::consts::{PI, TAU};
use core::fmt;

use crate::math::{cos_f32, sin_f32, sqrt_f32};

/// 8-byte magic header for `graph.pmat-graph.bin`.
pub const GRAPH_BIN_MAGIC: [u8; 8] = *b"PMATGR3D";

/// Binary schema version.
pub const GRAPH_BIN_VERSION: u32 = 1;

/// Fixed byte size of the binary header (60 bytes).
pub const GRAPH_BIN_HEADER_LEN: usize = 60;

/// Errors returned by [`encode_pmatgr3d`] and [`decode_pmatgr3d`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CodecError {
    TruncatedHeader,
    BadMagic,
    UnsupportedVersion(u32),
    LengthOverflow,
    SectionBoundsMismatch,
    NonFiniteFloat,
    InvalidUtf8,
    EdgeOutOfRange,
    NodesLabelsMismatch,
}

impl fmt::Display for CodecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TruncatedHeader => f.write_str("truncated PMATGR3D header"),
            Self::BadMagic => f.write_str("invalid PMATGR3D magic bytes"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported PMATGR3D version {v}"),
            Self::LengthOverflow => f.write_str("PMATGR3D section size overflow"),
            Self::SectionBoundsMismatch => f.write_str("PMATGR3D section bounds mismatch"),
            Self::NonFiniteFloat => f.write_str("non-finite float in PMATGR3D node"),
            Self::InvalidUtf8 => f.write_str("invalid UTF-8 in PMATGR3D string table"),
            Self::EdgeOutOfRange => f.write_str("PMATGR3D edge index out of range"),
            Self::NodesLabelsMismatch => f.write_str("nodes and labels length mismatch"),
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for CodecError {}

/// 32-byte stride, 4-byte WGSL-aligned GPU node record (zero `f16`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NodeGpu {
    pub pos: [f32; 3],
    pub pagerank: f32,
    pub packed_meta: u32,
    pub churn_u16_complexity_u16: u32,
    pub label_off: u32,
    pub label_len: u32,
}

/// 8-byte GPU edge record (`src -> dst`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EdgeGpu {
    pub src: u32,
    pub dst: u32,
}

/// Decoded or encodable 3D graph binary bundle.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct Graph3dBin {
    pub receipt_sha256: [u8; 32],
    pub nodes: Vec<NodeGpu>,
    pub edges: Vec<EdgeGpu>,
    pub labels: Vec<String>,
}

impl Graph3dBin {
    /// Construct a [`Graph3dBin`].
    #[must_use]
    pub fn new(
        receipt_sha256: [u8; 32],
        nodes: Vec<NodeGpu>,
        edges: Vec<EdgeGpu>,
        labels: Vec<String>,
    ) -> Self {
        Self {
            receipt_sha256,
            nodes,
            edges,
            labels,
        }
    }
}

/// Pack `(tdg_grade, community_id, flags)` into `NodeGpu::packed_meta`.
#[must_use]
pub const fn pack_node_meta(tdg_grade: u8, community_id: u16, flags: u8) -> u32 {
    (tdg_grade as u32) | ((community_id as u32) << 8) | ((flags as u32) << 24)
}

/// Pack normalized `(churn_u16, complexity_u16)` into a single `u32`.
#[must_use]
pub const fn pack_churn_complexity(churn_u16: u16, complexity_u16: u16) -> u32 {
    (churn_u16 as u32) | ((complexity_u16 as u32) << 16)
}

/// Compute deterministic 3D Fibonacci-sphere + spring-relaxed coordinates for `n` nodes.
#[must_use]
pub fn compute_deterministic_3d_layout(communities: &[u16], edges: &[(u32, u32)]) -> Vec<[f32; 3]> {
    if communities.is_empty() {
        return Vec::new();
    }
    let n = communities.len();
    let golden_angle = PI * (3.0 - sqrt_f32(5.0));
    let mut pos: Vec<[f32; 3]> = communities
        .iter()
        .enumerate()
        .map(|(i, &cid)| {
            let t = (i as f32 + 0.5) / (n as f32);
            let y = 1.0 - 2.0 * t;
            let r_xy = sqrt_f32((1.0 - y * y).max(0.0));
            let theta = golden_angle * (i as f32) + (cid as f32) * (TAU / 13.0);
            let radius = 1.0 + 0.15 * ((cid % 5) as f32);
            [
                radius * r_xy * cos_f32(theta),
                radius * y,
                radius * r_xy * sin_f32(theta),
            ]
        })
        .collect();

    for _ in 0..8 {
        let mut delta = vec![[0.0_f32; 3]; pos.len()];
        for &(u, v) in edges {
            let (ui, vi) = (u as usize, v as usize);
            if ui == vi {
                continue;
            }
            if let (Some(&pu), Some(&pv)) = (pos.get(ui), pos.get(vi)) {
                let d0 = (pv[0] - pu[0]) * 0.04;
                let d1 = (pv[1] - pu[1]) * 0.04;
                let d2 = (pv[2] - pu[2]) * 0.04;
                if let Some(du) = delta.get_mut(ui) {
                    du[0] += d0;
                    du[1] += d1;
                    du[2] += d2;
                }
                if let Some(dv) = delta.get_mut(vi) {
                    dv[0] -= d0;
                    dv[1] -= d1;
                    dv[2] -= d2;
                }
            }
        }
        for (p, d) in pos.iter_mut().zip(delta.iter()) {
            for (pc, &dc) in p.iter_mut().zip(d.iter()) {
                let next = (*pc + dc).clamp(-4.0, 4.0);
                *pc = if next.is_finite() { next } else { 0.0 };
            }
        }
    }
    pos
}

/// Encode [`Graph3dBin`] into canonical little-endian `PMATGR3D` v1 bytes.
pub fn encode_pmatgr3d(graph: &Graph3dBin) -> Result<Vec<u8>, CodecError> {
    if graph.nodes.len() != graph.labels.len() {
        return Err(CodecError::NodesLabelsMismatch);
    }
    let mut string_table = Vec::new();
    let mut patched = Vec::with_capacity(graph.nodes.len());
    for (node, label) in graph.nodes.iter().zip(graph.labels.iter()) {
        if !node.pos.iter().all(|c| c.is_finite()) || !node.pagerank.is_finite() {
            return Err(CodecError::NonFiniteFloat);
        }
        let off = u32::try_from(string_table.len()).map_err(|_| CodecError::LengthOverflow)?;
        let bytes = label.as_bytes();
        let len = u32::try_from(bytes.len()).map_err(|_| CodecError::LengthOverflow)?;
        string_table.extend_from_slice(bytes);
        patched.push(NodeGpu {
            label_off: off,
            label_len: len,
            ..*node
        });
    }
    let n_count = patched.len();
    for e in &graph.edges {
        if (e.src as usize) >= n_count || (e.dst as usize) >= n_count {
            return Err(CodecError::EdgeOutOfRange);
        }
    }
    let nodes_bytes = n_count.checked_mul(32).ok_or(CodecError::LengthOverflow)?;
    let edges_bytes = graph
        .edges
        .len()
        .checked_mul(8)
        .ok_or(CodecError::LengthOverflow)?;
    let strings_off_usize = GRAPH_BIN_HEADER_LEN
        .checked_add(nodes_bytes)
        .and_then(|v| v.checked_add(edges_bytes))
        .ok_or(CodecError::LengthOverflow)?;
    let total_len = strings_off_usize
        .checked_add(string_table.len())
        .ok_or(CodecError::LengthOverflow)?;

    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(&GRAPH_BIN_MAGIC);
    out.extend_from_slice(&GRAPH_BIN_VERSION.to_le_bytes());
    out.extend_from_slice(&graph.receipt_sha256);
    out.extend_from_slice(
        &u32::try_from(n_count)
            .map_err(|_| CodecError::LengthOverflow)?
            .to_le_bytes(),
    );
    out.extend_from_slice(
        &u32::try_from(graph.edges.len())
            .map_err(|_| CodecError::LengthOverflow)?
            .to_le_bytes(),
    );
    out.extend_from_slice(
        &u32::try_from(strings_off_usize)
            .map_err(|_| CodecError::LengthOverflow)?
            .to_le_bytes(),
    );
    out.extend_from_slice(
        &u32::try_from(string_table.len())
            .map_err(|_| CodecError::LengthOverflow)?
            .to_le_bytes(),
    );
    for n in &patched {
        for c in n.pos {
            out.extend_from_slice(&c.to_le_bytes());
        }
        out.extend_from_slice(&n.pagerank.to_le_bytes());
        out.extend_from_slice(&n.packed_meta.to_le_bytes());
        out.extend_from_slice(&n.churn_u16_complexity_u16.to_le_bytes());
        out.extend_from_slice(&n.label_off.to_le_bytes());
        out.extend_from_slice(&n.label_len.to_le_bytes());
    }
    for e in &graph.edges {
        out.extend_from_slice(&e.src.to_le_bytes());
        out.extend_from_slice(&e.dst.to_le_bytes());
    }
    out.extend_from_slice(&string_table);
    Ok(out)
}

fn read_u32_le(buf: &[u8], off: usize) -> Result<u32, CodecError> {
    let end = off.checked_add(4).ok_or(CodecError::LengthOverflow)?;
    let slice = buf.get(off..end).ok_or(CodecError::SectionBoundsMismatch)?;
    let arr: [u8; 4] = slice
        .try_into()
        .map_err(|_| CodecError::SectionBoundsMismatch)?;
    Ok(u32::from_le_bytes(arr))
}

fn read_f32_le(buf: &[u8], off: usize) -> Result<f32, CodecError> {
    let v = f32::from_bits(read_u32_le(buf, off)?);
    if !v.is_finite() {
        return Err(CodecError::NonFiniteFloat);
    }
    Ok(v)
}

/// Bounds-checked decoder for `PMATGR3D` v1 buffers.
///
/// Validates section lengths against `buf.len()` before allocating any `Vec`,
/// rejects non-finite floats, invalid UTF-8, out-of-range edges, and trailing bytes.
pub fn decode_pmatgr3d(buf: &[u8]) -> Result<Graph3dBin, CodecError> {
    let magic = buf.get(0..8).ok_or(CodecError::TruncatedHeader)?;
    if magic != GRAPH_BIN_MAGIC {
        return Err(CodecError::BadMagic);
    }
    if buf.len() < GRAPH_BIN_HEADER_LEN {
        return Err(CodecError::TruncatedHeader);
    }
    let version = read_u32_le(buf, 8)?;
    if version != GRAPH_BIN_VERSION {
        return Err(CodecError::UnsupportedVersion(version));
    }
    let sha_slice = buf.get(12..44).ok_or(CodecError::TruncatedHeader)?;
    let mut receipt_sha256 = [0u8; 32];
    receipt_sha256.copy_from_slice(sha_slice);

    let node_count = read_u32_le(buf, 44)? as usize;
    let edge_count = read_u32_le(buf, 48)? as usize;
    let strings_off = read_u32_le(buf, 52)? as usize;
    let strings_len = read_u32_le(buf, 56)? as usize;

    let nodes_bytes = node_count
        .checked_mul(32)
        .ok_or(CodecError::LengthOverflow)?;
    let nodes_end = GRAPH_BIN_HEADER_LEN
        .checked_add(nodes_bytes)
        .ok_or(CodecError::LengthOverflow)?;
    let edges_bytes = edge_count
        .checked_mul(8)
        .ok_or(CodecError::LengthOverflow)?;
    let edges_end = nodes_end
        .checked_add(edges_bytes)
        .ok_or(CodecError::LengthOverflow)?;
    let strings_end = strings_off
        .checked_add(strings_len)
        .ok_or(CodecError::LengthOverflow)?;

    if edges_end > buf.len() || strings_off != edges_end || strings_end != buf.len() {
        return Err(CodecError::SectionBoundsMismatch);
    }

    let str_slice = buf
        .get(strings_off..strings_end)
        .ok_or(CodecError::SectionBoundsMismatch)?;

    let mut nodes = Vec::with_capacity(node_count);
    let mut labels = Vec::with_capacity(node_count);
    for i in 0..node_count {
        let base = GRAPH_BIN_HEADER_LEN + i * 32;
        let pos = [
            read_f32_le(buf, base)?,
            read_f32_le(buf, base + 4)?,
            read_f32_le(buf, base + 8)?,
        ];
        let pagerank = read_f32_le(buf, base + 12)?;
        let packed_meta = read_u32_le(buf, base + 16)?;
        let churn_u16_complexity_u16 = read_u32_le(buf, base + 20)?;
        let label_off = read_u32_le(buf, base + 24)?;
        let label_len = read_u32_le(buf, base + 28)?;
        let lo = label_off as usize;
        let le = lo
            .checked_add(label_len as usize)
            .ok_or(CodecError::LengthOverflow)?;
        let raw_lbl = str_slice
            .get(lo..le)
            .ok_or(CodecError::SectionBoundsMismatch)?;
        let lbl = core::str::from_utf8(raw_lbl).map_err(|_| CodecError::InvalidUtf8)?;
        nodes.push(NodeGpu {
            pos,
            pagerank,
            packed_meta,
            churn_u16_complexity_u16,
            label_off,
            label_len,
        });
        labels.push(String::from(lbl));
    }

    let mut edges = Vec::with_capacity(edge_count);
    for i in 0..edge_count {
        let base = nodes_end + i * 8;
        let src = read_u32_le(buf, base)?;
        let dst = read_u32_le(buf, base + 4)?;
        if (src as usize) >= node_count || (dst as usize) >= node_count {
            return Err(CodecError::EdgeOutOfRange);
        }
        edges.push(EdgeGpu { src, dst });
    }

    Ok(Graph3dBin {
        receipt_sha256,
        nodes,
        edges,
        labels,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    fn sample_graph() -> Graph3dBin {
        Graph3dBin::new(
            [0xAB; 32],
            vec![
                NodeGpu {
                    pos: [0.25, -0.5, 1.0],
                    pagerank: 0.42,
                    packed_meta: pack_node_meta(b'A', 1, 0),
                    churn_u16_complexity_u16: pack_churn_complexity(3, 12),
                    label_off: 0,
                    label_len: 4,
                },
                NodeGpu {
                    pos: [-1.0, 0.75, 0.1],
                    pagerank: 0.18,
                    packed_meta: pack_node_meta(b'F', 2, 1),
                    churn_u16_complexity_u16: pack_churn_complexity(9, 45),
                    label_off: 4,
                    label_len: 4,
                },
            ],
            vec![EdgeGpu { src: 0, dst: 1 }],
            vec![String::from("a.rs"), String::from("b.rs")],
        )
    }

    #[test]
    fn pmatgr3d_roundtrip_exact() {
        let g = sample_graph();
        let bytes = encode_pmatgr3d(&g);
        assert!(bytes.is_ok());
        if let Ok(b) = bytes {
            let decoded = decode_pmatgr3d(&b);
            assert_eq!(decoded, Ok(g));
        }
        // Empty graph round-trips cleanly
        let empty = Graph3dBin::new([0u8; 32], vec![], vec![], vec![]);
        if let Ok(b) = encode_pmatgr3d(&empty) {
            assert_eq!(decode_pmatgr3d(&b), Ok(empty));
        }
    }

    #[test]
    fn pmatgr3d_bounds_safe_prefixes_and_mutations() {
        let g = sample_graph();
        let Ok(valid) = encode_pmatgr3d(&g) else {
            return;
        };
        // Every proper prefix must fail without panicking
        for len in 0..valid.len() {
            if let Some(prefix) = valid.get(..len) {
                assert!(
                    decode_pmatgr3d(prefix).is_err(),
                    "prefix len {len} must fail"
                );
            }
        }
        // Trailing byte must fail
        let mut with_extra = valid.clone();
        with_extra.push(0xFF);
        assert_eq!(
            decode_pmatgr3d(&with_extra),
            Err(CodecError::SectionBoundsMismatch)
        );

        // Huge node_count in header must fail before allocation
        let mut huge = valid.clone();
        if let Some(slot) = huge.get_mut(44..48) {
            slot.copy_from_slice(&u32::MAX.to_le_bytes());
        }
        assert!(decode_pmatgr3d(&huge).is_err());

        // NaN float in node position must fail
        let mut nan_pos = valid;
        if let Some(slot) = nan_pos.get_mut(60..64) {
            slot.copy_from_slice(&f32::NAN.to_bits().to_le_bytes());
        }
        assert_eq!(decode_pmatgr3d(&nan_pos), Err(CodecError::NonFiniteFloat));
    }
}
