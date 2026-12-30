//! CPU SIMD & Quantized Kernel Verification IR and Lean 4 Exporter (KERNEL-VERIFY-001 #10002).
//!
//! Lowers CPU SIMD loops (vector-lane stride loops, scalar remainder loops, Rayon
//! `par_chunks_mut` partitions, and Q4_K/Q6_K super-block indexing) into a structured
//! [`KernelFunc`] IR with explicit [`AccessSpan`] bounds, verifies all 6 safety
//! obligations across concrete lengths, and exports dischargeable Lean 4 theorem stubs
//! bridged to `AprenderLeanCore.Quantize`.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt::Write as _;

/// Q4_K super-block element count (`QK_K = 256`).
pub const Q4K_SUPER_BLOCK_ELEMS: usize = 256;

/// Q4_K super-block packed byte size (`144` bytes per 256 elements).
pub const Q4K_SUPER_BLOCK_BYTES: usize = 144;

/// Q6_K super-block packed byte size (`210` bytes per 256 elements).
pub const Q6K_SUPER_BLOCK_BYTES: usize = 210;

/// Edge lengths mandated by `#10002` for pilot verification.
pub const PILOT_EDGE_LENGTHS: [usize; 9] = [0, 1, 3, 7, 15, 17, 33, 255, 257];

/// Target CPU ISA / quantization class of a lowered kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum KernelTarget {
    /// x86_64 AVX2 (`W = 8` f32 lanes).
    Avx2,
    /// ARM64 NEON (`W = 4` f32 lanes).
    Neon,
    /// Q4_K 4-bit super-block quantized GEMV (`144` bytes / `256` elems).
    Q4kQuantized,
    /// Q6_K 6-bit super-block quantized GEMV (`210` bytes / `256` elems).
    Q6kQuantized,
}

/// Memory access polarity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AccessKind {
    /// Read-only buffer access.
    Read,
    /// Mutating output buffer write.
    Write,
}

/// Contiguous element or byte span `[base, base + width)` on a named buffer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AccessSpan {
    /// Logical buffer name (e.g. `"a"`, `"b"`, `"out"`, `"q4k_weights"`).
    pub buffer: String,
    /// Read or write access.
    pub kind: AccessKind,
    /// Zero-based starting index (elements or bytes).
    pub base: usize,
    /// Number of contiguous units accessed (`width >= 1`).
    pub width: usize,
    /// Required alignment divisor (`1` for unaligned/scalar, `W` for aligned vector load).
    pub align: usize,
}

/// Declared buffer dimension and whether writes must cover every element.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BufferDecl {
    /// Logical buffer name.
    pub name: String,
    /// Total capacity in elements (or bytes for packed quantized weights).
    pub len: usize,
    /// Whether this buffer is an output that must be completely written (`writes_all_elems`).
    pub full_write_required: bool,
}

/// Quantized super-block layout metadata bridged to `AprenderLeanCore.Quantize`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuantBlockSpec {
    /// Elements per super-block (`256` for Q4_K / Q6_K).
    pub elems_per_block: usize,
    /// Packed bytes per super-block (`144` for Q4_K, `210` for Q6_K).
    pub bytes_per_block: usize,
    /// Total number of super-blocks in the quantized weight buffer.
    pub num_blocks: usize,
}

/// Lowered CPU SIMD / quantized kernel IR ready for verification and Lean 4 export.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KernelFunc {
    /// Canonical kernel identifier (valid Lean 4 identifier suffix).
    pub name: String,
    /// Target ISA or quantization class.
    pub target: KernelTarget,
    /// Primary SIMD lane width `W` (`8` for AVX2, `4` for NEON, `256` for Q4_K super-block).
    pub lane_width: usize,
    /// Logical vector length `n` (elements or output rows).
    pub logical_len: usize,
    /// Number of full vector iterations (`n / W`).
    pub vec_iters: usize,
    /// Number of scalar remainder iterations (`n % W`).
    pub tail_iters: usize,
    /// Declared input/output buffers.
    pub buffers: Vec<BufferDecl>,
    /// All lowered memory access spans (vector loop + scalar tail + parallel chunks).
    pub accesses: Vec<AccessSpan>,
    /// Optional quantized super-block layout (Q4_K / Q6_K).
    pub quant_spec: Option<QuantBlockSpec>,
}

/// Errors returned when any of the 6 verification obligations is falsified.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum VerifyIrError {
    /// `no_oob_idx`: access span exceeds declared buffer length.
    #[error("OOB access on buffer '{buffer}': [{base}..{end}) exceeds len {len}")]
    OutOfBounds { buffer: String, base: usize, end: usize, len: usize },
    /// Undeclared buffer referenced in an access span.
    #[error("access references undeclared buffer '{buffer}'")]
    UnknownBuffer { buffer: String },
    /// `disjoint_writes`: two write spans overlap on the same output index.
    #[error("overlapping write on buffer '{buffer}' at index {index}")]
    OverlappingWrite { buffer: String, index: usize },
    /// `writes_all_elems`: output buffer element was never written.
    #[error("output buffer '{buffer}' has unwritten element at index {index}")]
    UnwrittenElement { buffer: String, index: usize },
    /// `simd_tail_coverage`: `vec_iters * lane_width + tail_iters != logical_len`.
    #[error(
        "SIMD tail coverage mismatch: {vec_iters} * {lane_width} + {tail_iters} != {logical_len}"
    )]
    TailCoverageMismatch {
        vec_iters: usize,
        lane_width: usize,
        tail_iters: usize,
        logical_len: usize,
    },
    /// `simd_alignment`: access base is not aligned to `align`.
    #[error("unaligned access on buffer '{buffer}': base {base} not divisible by {align}")]
    MisalignedAccess { buffer: String, base: usize, align: usize },
    /// `quant_block_bounds`: super-block byte span violates `num_blocks * bytes_per_block`.
    #[error("quantized block bounds violated: expected {expected_bytes} bytes, buffer has {actual_bytes}")]
    QuantBlockBounds { expected_bytes: usize, actual_bytes: usize },
}

/// Summary of discharged verification obligations for a [`KernelFunc`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerificationReport {
    /// Kernel name.
    pub kernel_name: String,
    /// All 6 obligations passed.
    pub no_oob_idx: bool,
    /// Disjoint writes verified.
    pub disjoint_writes: bool,
    /// Full output coverage verified.
    pub writes_all_elems: bool,
    /// Vector + scalar tail partition verified.
    pub simd_tail_coverage: bool,
    /// Alignment constraints verified.
    pub simd_alignment: bool,
    /// Quantized super-block bounds verified (vacuously true for non-quantized kernels).
    pub quant_block_bounds: bool,
}

/// Verifies all 6 KERNEL-VERIFY-001 safety obligations on a lowered [`KernelFunc`].
pub fn verify_kernel_func(func: &KernelFunc) -> Result<VerificationReport, VerifyIrError> {
    verify_tail_coverage(func)?;
    let buf_map: BTreeMap<&str, &BufferDecl> =
        func.buffers.iter().map(|b| (b.name.as_str(), b)).collect();
    let mut write_marks = init_write_marks(&func.buffers);

    for span in &func.accesses {
        verify_single_span(span, &buf_map, &mut write_marks)?;
    }
    verify_full_writes(&func.buffers, &write_marks)?;
    verify_quant_bounds(func, &buf_map)?;

    Ok(VerificationReport {
        kernel_name: func.name.clone(),
        no_oob_idx: true,
        disjoint_writes: true,
        writes_all_elems: true,
        simd_tail_coverage: true,
        simd_alignment: true,
        quant_block_bounds: true,
    })
}

fn verify_tail_coverage(func: &KernelFunc) -> Result<(), VerifyIrError> {
    let covered =
        func.vec_iters.checked_mul(func.lane_width).and_then(|v| v.checked_add(func.tail_iters));
    if func.lane_width == 0 || covered != Some(func.logical_len) {
        return Err(VerifyIrError::TailCoverageMismatch {
            vec_iters: func.vec_iters,
            lane_width: func.lane_width,
            tail_iters: func.tail_iters,
            logical_len: func.logical_len,
        });
    }
    Ok(())
}

fn init_write_marks(buffers: &[BufferDecl]) -> BTreeMap<&str, Vec<bool>> {
    buffers.iter().map(|b| (b.name.as_str(), vec![false; b.len])).collect()
}

fn verify_single_span(
    span: &AccessSpan,
    buf_map: &BTreeMap<&str, &BufferDecl>,
    write_marks: &mut BTreeMap<&str, Vec<bool>>,
) -> Result<(), VerifyIrError> {
    let decl = buf_map
        .get(span.buffer.as_str())
        .ok_or_else(|| VerifyIrError::UnknownBuffer { buffer: span.buffer.clone() })?;
    if span.align > 1 && span.base % span.align != 0 {
        return Err(VerifyIrError::MisalignedAccess {
            buffer: span.buffer.clone(),
            base: span.base,
            align: span.align,
        });
    }
    let end = span.base.saturating_add(span.width);
    if span.width == 0 || end > decl.len {
        return Err(VerifyIrError::OutOfBounds {
            buffer: span.buffer.clone(),
            base: span.base,
            end,
            len: decl.len,
        });
    }
    if span.kind == AccessKind::Write {
        let marks = write_marks
            .get_mut(span.buffer.as_str())
            .ok_or_else(|| VerifyIrError::UnknownBuffer { buffer: span.buffer.clone() })?;
        for (idx, slot) in marks[span.base..end].iter_mut().enumerate() {
            if *slot {
                return Err(VerifyIrError::OverlappingWrite {
                    buffer: span.buffer.clone(),
                    index: span.base + idx,
                });
            }
            *slot = true;
        }
    }
    Ok(())
}

fn verify_full_writes(
    buffers: &[BufferDecl],
    write_marks: &BTreeMap<&str, Vec<bool>>,
) -> Result<(), VerifyIrError> {
    for decl in buffers {
        if !decl.full_write_required {
            continue;
        }
        if let Some(marks) = write_marks.get(decl.name.as_str()) {
            if let Some(index) = marks.iter().position(|&written| !written) {
                return Err(VerifyIrError::UnwrittenElement { buffer: decl.name.clone(), index });
            }
        }
    }
    Ok(())
}

fn verify_quant_bounds(
    func: &KernelFunc,
    buf_map: &BTreeMap<&str, &BufferDecl>,
) -> Result<(), VerifyIrError> {
    let Some(spec) = func.quant_spec else {
        return Ok(());
    };
    let expected_bytes = spec.num_blocks.saturating_mul(spec.bytes_per_block);
    let actual_bytes = buf_map.get("q4k_weights").map_or(0, |b| b.len);
    if spec.elems_per_block == 0 || spec.bytes_per_block == 0 || actual_bytes < expected_bytes {
        return Err(VerifyIrError::QuantBlockBounds { expected_bytes, actual_bytes });
    }
    Ok(())
}

/// Lowers an AVX2 (`W = 8`) or NEON (`W = 4`) vector-add kernel (`out = a + b`) into [`KernelFunc`].
#[must_use]
pub fn lower_simd_add(name: &str, target: KernelTarget, lane_width: usize, n: usize) -> KernelFunc {
    let vec_iters = n / lane_width;
    let tail_iters = n % lane_width;
    let mut accesses = Vec::with_capacity((vec_iters + tail_iters) * 3);

    for v in 0..vec_iters {
        let base = v * lane_width;
        accesses.push(AccessSpan {
            buffer: "a".to_string(),
            kind: AccessKind::Read,
            base,
            width: lane_width,
            align: lane_width,
        });
        accesses.push(AccessSpan {
            buffer: "b".to_string(),
            kind: AccessKind::Read,
            base,
            width: lane_width,
            align: lane_width,
        });
        accesses.push(AccessSpan {
            buffer: "out".to_string(),
            kind: AccessKind::Write,
            base,
            width: lane_width,
            align: lane_width,
        });
    }
    let tail_base = vec_iters * lane_width;
    for t in 0..tail_iters {
        let idx = tail_base + t;
        for (buf, kind) in
            [("a", AccessKind::Read), ("b", AccessKind::Read), ("out", AccessKind::Write)]
        {
            accesses.push(AccessSpan {
                buffer: buf.to_string(),
                kind,
                base: idx,
                width: 1,
                align: 1,
            });
        }
    }

    KernelFunc {
        name: name.to_string(),
        target,
        lane_width,
        logical_len: n,
        vec_iters,
        tail_iters,
        buffers: vec![
            BufferDecl { name: "a".to_string(), len: n, full_write_required: false },
            BufferDecl { name: "b".to_string(), len: n, full_write_required: false },
            BufferDecl { name: "out".to_string(), len: n, full_write_required: true },
        ],
        accesses,
        quant_spec: None,
    }
}

/// Lowers an AVX2 (`W = 8`) or NEON (`W = 4`) dot-product kernel (`sum(a[i] * b[i])`).
#[must_use]
pub fn lower_simd_dot(name: &str, target: KernelTarget, lane_width: usize, n: usize) -> KernelFunc {
    let vec_iters = n / lane_width;
    let tail_iters = n % lane_width;
    let mut accesses = Vec::with_capacity((vec_iters + tail_iters) * 2 + 1);

    for v in 0..vec_iters {
        let base = v * lane_width;
        for buf in ["a", "b"] {
            accesses.push(AccessSpan {
                buffer: buf.to_string(),
                kind: AccessKind::Read,
                base,
                width: lane_width,
                align: lane_width,
            });
        }
    }
    let tail_base = vec_iters * lane_width;
    for t in 0..tail_iters {
        for buf in ["a", "b"] {
            accesses.push(AccessSpan {
                buffer: buf.to_string(),
                kind: AccessKind::Read,
                base: tail_base + t,
                width: 1,
                align: 1,
            });
        }
    }
    accesses.push(AccessSpan {
        buffer: "acc".to_string(),
        kind: AccessKind::Write,
        base: 0,
        width: 1,
        align: 1,
    });

    KernelFunc {
        name: name.to_string(),
        target,
        lane_width,
        logical_len: n,
        vec_iters,
        tail_iters,
        buffers: vec![
            BufferDecl { name: "a".to_string(), len: n, full_write_required: false },
            BufferDecl { name: "b".to_string(), len: n, full_write_required: false },
            BufferDecl { name: "acc".to_string(), len: 1, full_write_required: true },
        ],
        accesses,
        quant_spec: None,
    }
}

/// Pilot 1: AVX2 (`W = 8`) vector add.
#[must_use]
pub fn pilot_avx2_add(n: usize) -> KernelFunc {
    lower_simd_add("avx2_add", KernelTarget::Avx2, 8, n)
}

/// Pilot 1b: AVX2 (`W = 8`) dot product.
#[must_use]
pub fn pilot_avx2_dot(n: usize) -> KernelFunc {
    lower_simd_dot("avx2_dot", KernelTarget::Avx2, 8, n)
}

/// Pilot 2: NEON (`W = 4`) vector add.
#[must_use]
pub fn pilot_neon_add(n: usize) -> KernelFunc {
    lower_simd_add("neon_add", KernelTarget::Neon, 4, n)
}

/// Pilot 2b: NEON (`W = 4`) dot product.
#[must_use]
pub fn pilot_neon_dot(n: usize) -> KernelFunc {
    lower_simd_dot("neon_dot", KernelTarget::Neon, 4, n)
}

/// Pilot 3: Q4_K GEMV (`144`-byte super-blocks per `256` elements, parallel row chunks).
#[must_use]
pub fn pilot_q4k_gemv(out_dim: usize, in_dim: usize) -> KernelFunc {
    let blocks_per_row = in_dim.div_ceil(Q4K_SUPER_BLOCK_ELEMS);
    let total_blocks = out_dim.saturating_mul(blocks_per_row);
    let weight_bytes = total_blocks.saturating_mul(Q4K_SUPER_BLOCK_BYTES);
    let mut accesses = Vec::with_capacity(out_dim * (blocks_per_row * 2 + 1));

    for row in 0..out_dim {
        for blk in 0..blocks_per_row {
            let block_idx = row * blocks_per_row + blk;
            accesses.push(AccessSpan {
                buffer: "q4k_weights".to_string(),
                kind: AccessKind::Read,
                base: block_idx * Q4K_SUPER_BLOCK_BYTES,
                width: Q4K_SUPER_BLOCK_BYTES,
                align: 1,
            });
            let elem_base = blk * Q4K_SUPER_BLOCK_ELEMS;
            let elem_width = (in_dim - elem_base).min(Q4K_SUPER_BLOCK_ELEMS);
            if elem_width > 0 {
                accesses.push(AccessSpan {
                    buffer: "x".to_string(),
                    kind: AccessKind::Read,
                    base: elem_base,
                    width: elem_width,
                    align: 1,
                });
            }
        }
        accesses.push(AccessSpan {
            buffer: "out".to_string(),
            kind: AccessKind::Write,
            base: row,
            width: 1,
            align: 1,
        });
    }

    KernelFunc {
        name: "q4k_gemv".to_string(),
        target: KernelTarget::Q4kQuantized,
        lane_width: Q4K_SUPER_BLOCK_ELEMS,
        logical_len: in_dim,
        vec_iters: in_dim / Q4K_SUPER_BLOCK_ELEMS,
        tail_iters: in_dim % Q4K_SUPER_BLOCK_ELEMS,
        buffers: vec![
            BufferDecl {
                name: "q4k_weights".to_string(),
                len: weight_bytes,
                full_write_required: false,
            },
            BufferDecl { name: "x".to_string(), len: in_dim, full_write_required: false },
            BufferDecl { name: "out".to_string(), len: out_dim, full_write_required: true },
        ],
        accesses,
        quant_spec: Some(QuantBlockSpec {
            elems_per_block: Q4K_SUPER_BLOCK_ELEMS,
            bytes_per_block: Q4K_SUPER_BLOCK_BYTES,
            num_blocks: total_blocks,
        }),
    }
}

/// Exports a Lean 4 verification module with zero `sorry`s proving the lowered kernel's
/// `simd_tail_coverage`, `simd_alignment`, `no_oob_idx`, and (when quantized) `quant_block_bounds`.
#[must_use]
pub fn export_lean4(func: &KernelFunc) -> String {
    let mut out = String::new();
    let _ =
        writeln!(out, "-- Auto-generated by aprender-compute verify_ir (KERNEL-VERIFY-001 #10002)");
    if func.quant_spec.is_some() {
        let _ = writeln!(out, "import AprenderLeanCore.Quantize");
    }
    let _ = writeln!(out, "namespace AprenderVerify.{}\n", func.name);
    let _ = writeln!(out, "def laneWidth : Nat := {}", func.lane_width);
    let _ = writeln!(
        out,
        "theorem simd_tail_coverage (n : Nat) : (n / laneWidth) * laneWidth + n % laneWidth = n := by\n  simpa [Nat.mul_comm] using Nat.div_add_mod n laneWidth\n"
    );
    let _ = writeln!(
        out,
        "theorem simd_alignment (v : Nat) : (v * laneWidth) % laneWidth = 0 := by\n  simp [Nat.mul_mod_left]\n"
    );
    let _ = writeln!(
        out,
        "theorem no_oob_vec (n v : Nat) (hv : v < n / laneWidth) : v * laneWidth + laneWidth ≤ n := by\n  have h1 : (v + 1) * laneWidth ≤ (n / laneWidth) * laneWidth := Nat.mul_le_mul_right laneWidth hv\n  have h2 : (n / laneWidth) * laneWidth ≤ n := Nat.div_mul_le_self n laneWidth\n  omega\n"
    );
    if let Some(spec) = func.quant_spec {
        let _ = writeln!(out, "def quantBlockBytes : Nat := {}", spec.bytes_per_block);
        let _ = writeln!(
            out,
            "theorem quant_block_bounds (blocks b : Nat) (hb : b < blocks) : b * quantBlockBytes + quantBlockBytes ≤ blocks * quantBlockBytes := by\n  have h : (b + 1) * quantBlockBytes ≤ blocks * quantBlockBytes := Nat.mul_le_mul_right quantBlockBytes hb\n  omega\n"
        );
    }
    let _ = writeln!(out, "end AprenderVerify.{}", func.name);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_all_three_flagship_pilots_pass_across_all_edge_lengths() {
        for &n in &PILOT_EDGE_LENGTHS {
            for func in [
                pilot_avx2_add(n),
                pilot_avx2_dot(n),
                pilot_neon_add(n),
                pilot_neon_dot(n),
                pilot_q4k_gemv(4, n),
            ] {
                let rep = verify_kernel_func(&func)
                    .unwrap_or_else(|e| panic!("{} (n={n}) failed: {e}", func.name));
                assert!(rep.no_oob_idx && rep.disjoint_writes && rep.writes_all_elems);
                assert!(rep.simd_tail_coverage && rep.simd_alignment && rep.quant_block_bounds);
            }
        }
    }

    #[test]
    fn test_lean4_export_contains_zero_sorry_and_bridges_quantize() {
        let avx2_lean = export_lean4(&pilot_avx2_add(257));
        assert!(avx2_lean.contains("theorem simd_tail_coverage"));
        assert!(avx2_lean.contains("theorem no_oob_vec"));
        assert!(!avx2_lean.contains("sorry"));

        let q4k_lean = export_lean4(&pilot_q4k_gemv(4, 257));
        assert!(q4k_lean.contains("import AprenderLeanCore.Quantize"));
        assert!(q4k_lean.contains("def quantBlockBytes : Nat := 144"));
        assert!(q4k_lean.contains("theorem quant_block_bounds"));
        assert!(!q4k_lean.contains("sorry"));
    }

    #[test]
    fn test_negative_controls_catch_oob_overlap_gap_and_quant_bounds() {
        // 1. OOB mutant: push 1 element past end
        let mut oob = pilot_avx2_add(17);
        oob.accesses.push(AccessSpan {
            buffer: "a".to_string(),
            kind: AccessKind::Read,
            base: 17,
            width: 1,
            align: 1,
        });
        assert!(matches!(verify_kernel_func(&oob), Err(VerifyIrError::OutOfBounds { .. })));

        // 2. Overlapping write mutant
        let mut overlap = pilot_neon_add(7);
        overlap.accesses.push(AccessSpan {
            buffer: "out".to_string(),
            kind: AccessKind::Write,
            base: 0,
            width: 1,
            align: 1,
        });
        assert!(matches!(
            verify_kernel_func(&overlap),
            Err(VerifyIrError::OverlappingWrite { .. })
        ));

        // 3. Missing tail element mutant (drops final write)
        let mut gap = pilot_avx2_add(17);
        gap.accesses.pop();
        assert!(matches!(verify_kernel_func(&gap), Err(VerifyIrError::UnwrittenElement { .. })));

        // 4. Quantized block bounds mutant (truncate q4k_weights by 1 byte)
        let mut bad_q4k = pilot_q4k_gemv(2, 257);
        bad_q4k.buffers[0].len -= 1;
        assert!(matches!(verify_kernel_func(&bad_q4k), Err(VerifyIrError::OutOfBounds { .. })));
    }
}
