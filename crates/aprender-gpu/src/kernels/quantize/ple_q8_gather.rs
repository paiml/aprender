//! #8285 (#8079 P2): indexed Q8_0 row gather + dequantization for the PLE engram table.
//!
//! The per-layer embedding (PLE) table is a Q8_0 matrix `[vocab_rows × ceil(K/32) × 34 B]`
//! that is far too large to dequantize whole. This kernel gathers `num_rows` rows named by
//! `row_ids` and dequantizes only those, in one launch:
//! `out[r, c] = d(src, c/32) * q(src, c) * scale`, with `src = row_ids[r]`.
//!
//! Grid `(num_rows, ceil(K/32))`, block `(32, 1, 1)`: `CtaIdX` is the output row, `CtaIdY`
//! the Q8_0 block within the row, `TidX` the lane inside the block. A `row_ids` entry
//! `>= vocab_rows` writes `0.0` and never reads the table (fail-safe, no OOB load).
//!
//! Block addresses are computed in 64-bit arithmetic, so an engram table larger than
//! 4 GB never overflows a 32-bit byte offset. With `scale = 1.0` the result is bit-for-bit
//! the `dequantize_q8_0` reader (`d * q` then `* 1.0`).

use crate::kernels::quantize::{Kernel, Q8_0_BLOCK_BYTES, Q8_0_BLOCK_SIZE};
use crate::ptx::builder::{PtxArithmetic, PtxComparison, PtxControl};
use crate::ptx::{PtxKernel, PtxReg, PtxType};

/// Indexed Q8_0 row gather with dequantization and a scalar multiplier.
#[derive(Debug, Clone, Copy)]
pub struct PleQ8GatherDequantKernel {
    /// Row width K in elements (a multiple of 32).
    pub k: u32,
    /// Number of indexed rows to gather (the output row count).
    pub num_rows: u32,
}

impl PleQ8GatherDequantKernel {
    /// Create the kernel for `num_rows` gathered rows of width `k`.
    ///
    /// # Panics
    /// If `k` is zero.
    #[must_use]
    pub const fn new(k: u32, num_rows: u32) -> Self {
        assert!(k >= 1, "k must be >= 1");
        Self { k, num_rows }
    }

    /// Launch grid: one CTA row per gathered row, one CTA column per Q8_0 block.
    #[must_use]
    pub const fn grid(&self) -> (u32, u32, u32) {
        let gx = if self.num_rows == 0 { 1 } else { self.num_rows };
        let gy = self.k.div_ceil(Q8_0_BLOCK_SIZE);
        (gx, if gy == 0 { 1 } else { gy }, 1)
    }

    /// Launch block: one warp per Q8_0 block.
    #[must_use]
    pub const fn block(&self) -> (u32, u32, u32) {
        (32, 1, 1)
    }
}

impl Kernel for PleQ8GatherDequantKernel {
    fn name(&self) -> &str {
        "ple_q8_0_gather_dequant_f32"
    }

    fn build_ptx(&self) -> PtxKernel {
        PtxKernel::new("ple_q8_0_gather_dequant_f32")
            .param(PtxType::U64, "out_ptr") // F32 [num_rows × K]
            .param(PtxType::U64, "w_ptr") // Q8_0 [vocab_rows × ceil(K/32) × 34 B]
            .param(PtxType::U64, "row_ids_ptr") // U32 [num_rows]
            .param(PtxType::U32, "k_dim")
            .param(PtxType::U32, "num_rows")
            .param(PtxType::U32, "vocab_rows")
            .param(PtxType::F32, "scale")
            .build(|ctx| {
                let out_row = ctx.special_reg(PtxReg::CtaIdX);
                let blk = ctx.special_reg(PtxReg::CtaIdY);
                let l = ctx.special_reg(PtxReg::TidX);

                let num_rows = ctx.load_param_u32("num_rows");
                let row_oob = ctx.setp_ge_u32(out_row, num_rows);
                ctx.branch_if(row_oob, "exit");
                let k_dim = ctx.load_param_u32("k_dim");
                let blk_k = ctx.mul_u32(blk, Q8_0_BLOCK_SIZE);
                let col = ctx.add_u32_reg(blk_k, l);
                let past_k = ctx.setp_ge_u32(col, k_dim);
                ctx.branch_if(past_k, "exit");

                let out_ptr = ctx.load_param_u64("out_ptr");
                let w_ptr = ctx.load_param_u64("w_ptr");
                let row_ids_ptr = ctx.load_param_u64("row_ids_ptr");
                let vocab_rows = ctx.load_param_u32("vocab_rows");
                let scale = ctx.load_param_f32("scale");

                // Destination element address: out + (out_row * K + col) * 4 in 64-bit arithmetic.
                let out_row_k = ctx.mul_wide_u32_reg(out_row, k_dim);
                let col64 = ctx.cvt_u64_u32(col);
                let out_idx = ctx.add_u64(out_row_k, col64);
                let out_off = ctx.mul_u64(out_idx, 4);
                let out_addr = ctx.add_u64(out_ptr, out_off);

                // src_row = row_ids[out_row].
                let id_off = ctx.mul_wide_u32(out_row, 4);
                let id_addr = ctx.add_u64(row_ids_ptr, id_off);
                let src_row = ctx.ld_global_u32(id_addr);

                // Fail-safe bounds guard: an out-of-range source row stores 0.0, never loads.
                let in_range = ctx.setp_lt_u32(src_row, vocab_rows);
                ctx.branch_if_not(in_range, "oob");

                // Block index = src_row * blocks_per_row + blk, in 64-bit arithmetic.
                // `past_k` guarantees `k_dim >= 1`, so `(k_dim - 1) / 32 + 1` never wraps u32.
                let one = ctx.mov_u32_imm(1);
                let k_minus_1 = ctx.sub_u32_reg(k_dim, one);
                let blocks_minus_1 = ctx.div_u32(k_minus_1, Q8_0_BLOCK_SIZE);
                let blocks_per_row = ctx.add_u32(blocks_minus_1, 1);
                let row_blocks = ctx.mul_wide_u32_reg(src_row, blocks_per_row);
                let blk64 = ctx.cvt_u64_u32(blk);
                let blk_index = ctx.add_u64(row_blocks, blk64);
                let blk_off = ctx.mul_u64(blk_index, u64::from(Q8_0_BLOCK_BYTES));
                let blk_addr = ctx.add_u64(w_ptr, blk_off);

                let d_f16 = ctx.ld_global_f16(blk_addr);
                let d = ctx.cvt_f32_f16(d_f16);
                let two = ctx.mov_u64_imm(2);
                let qs = ctx.add_u64(blk_addr, two);
                let l64 = ctx.cvt_u64_u32(l);
                let q_addr = ctx.add_u64(qs, l64);
                let q_u8 = ctx.ld_global_u8(q_addr);
                let q_s32 = ctx.cvt_s32_s8(q_u8);
                let q_f = ctx.cvt_f32_s32(q_s32);
                let dq = ctx.mul_f32(d, q_f);
                let val = ctx.mul_f32(dq, scale);
                ctx.st_global_f32(out_addr, val);
                ctx.branch("exit");

                ctx.label("oob");
                let zero = ctx.mov_f32_imm(0.0);
                ctx.st_global_f32(out_addr, zero);

                ctx.label("exit");
                ctx.ret();
            })
    }
}

#[cfg(test)]
mod ptx_tests {
    use super::*;

    #[test]
    fn ple_q8_gather_ptx_shape() {
        let k = PleQ8GatherDequantKernel::new(128, 16);
        assert_eq!(k.name(), "ple_q8_0_gather_dequant_f32");
        let ptx = k.emit_ptx();
        assert!(ptx.contains(".entry ple_q8_0_gather_dequant_f32"), "{ptx}");
        for param in [
            "out_ptr",
            "w_ptr",
            "row_ids_ptr",
            "k_dim",
            "num_rows",
            "vocab_rows",
            "scale",
        ] {
            assert!(ptx.contains(param), "missing param {param}: {ptx}");
        }
        // The table byte offset is 64-bit: the row*blocks product is `mul.wide.u32` and the
        // block-to-byte scaling is `mul.lo.u64`.
        assert!(ptx.contains("mul.wide.u32"), "{ptx}");
        assert!(ptx.contains("mul.lo.u64"), "{ptx}");
    }

    #[test]
    fn ple_q8_gather_grid_and_block() {
        assert_eq!(PleQ8GatherDequantKernel::new(128, 16).grid(), (16, 4, 1));
        assert_eq!(PleQ8GatherDequantKernel::new(2048, 32).grid(), (32, 64, 1));
        assert_eq!(PleQ8GatherDequantKernel::new(2048, 32).block(), (32, 1, 1));
    }

    #[test]
    #[should_panic(expected = "k must be >= 1")]
    fn ple_q8_gather_zero_k_is_refused() {
        let _ = PleQ8GatherDequantKernel::new(0, 16);
    }

    #[test]
    fn ple_q8_gather_zero_num_rows_grid_is_nonzero() {
        let g = PleQ8GatherDequantKernel::new(128, 0).grid();
        assert!(g.0 >= 1 && g.1 >= 1 && g.2 >= 1, "zero grid: {g:?}");
    }

    #[test]
    fn ple_q8_gather_ptx_uses_wide_out_addr_and_nonwrapping_k_round() {
        let ptx = PleQ8GatherDequantKernel::new(128, 16).emit_ptx();
        assert_eq!(ptx.matches("mul.lo.u64").count(), 2, "{ptx}");
        assert_eq!(ptx.matches("mul.lo.u32").count(), 1, "{ptx}");
        assert!(ptx.contains("sub.u32"), "{ptx}");
    }
}

/// Device parity for the PLE gather, against a CPU reference of `dequantize_q8_0`.
#[cfg(test)]
#[cfg(feature = "cuda")]
mod ple_q8_gather_device_tests {
    use super::PleQ8GatherDequantKernel;
    use crate::driver::{CudaContext, CudaModule, CudaStream, GpuBuffer, LaunchConfig};
    use crate::kernels::Kernel;

    const VOCAB: usize = 64;
    const K: usize = 128;

    /// IEEE binary16 → f32 for normal numbers (the fixture only writes normal scales).
    fn half_to_f32(h: u16) -> f32 {
        let sign = u32::from(h >> 15) << 31;
        let exp = u32::from((h >> 10) & 0x1F);
        let mant = u32::from(h & 0x3FF);
        assert!(exp != 0 && exp != 31, "test scales are normal f16s");
        f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
    }

    /// Deterministic Q8_0 table of `VOCAB` rows × `K` columns with positive normal scales.
    fn make_table() -> Vec<u8> {
        let blocks = VOCAB * (K / 32);
        let mut seed = 0x8285_0001u32;
        let mut bytes = vec![0u8; blocks * 34];
        for b in &mut bytes {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *b = (seed >> 24) as u8;
        }
        for i in 0..blocks {
            let scale = 0x2000u16 + (i as u16 % 0x0C00);
            bytes[i * 34..i * 34 + 2].copy_from_slice(&scale.to_le_bytes());
        }
        bytes
    }

    /// CPU reference: `d * q * scale` per element, `0.0` for an out-of-range source row.
    fn cpu_gather(table: &[u8], row_ids: &[u32], scale: f32) -> Vec<f32> {
        let blocks_per_row = K / 32;
        let mut out = Vec::with_capacity(row_ids.len() * K);
        for &src in row_ids {
            for col in 0..K {
                let v = if (src as usize) >= VOCAB {
                    0.0
                } else {
                    let blk = (src as usize) * blocks_per_row + col / 32;
                    let b = &table[blk * 34..blk * 34 + 34];
                    let d = half_to_f32(u16::from_le_bytes([b[0], b[1]]));
                    d * f32::from(i8::from_le_bytes([b[2 + col % 32]])) * scale
                };
                out.push(v);
            }
        }
        out
    }

    /// Launch the gather on the device and return the `row_ids.len() × K` output.
    fn gpu_gather(ctx: &CudaContext, table: &[u8], row_ids: &[u32], scale: f32) -> Vec<f32> {
        let stream = CudaStream::new(ctx).expect("stream");
        let kernel = PleQ8GatherDequantKernel::new(K as u32, row_ids.len() as u32);
        let w = GpuBuffer::from_host(ctx, table).expect("w");
        let ids = GpuBuffer::from_host(ctx, row_ids).expect("row_ids");
        let out = GpuBuffer::<f32>::new(ctx, row_ids.len() * K).expect("out");
        let mut module = CudaModule::from_ptx(ctx, &kernel.emit_ptx()).expect("module");
        let config = LaunchConfig {
            grid: kernel.grid(),
            block: kernel.block(),
            shared_mem: 0,
        };
        // Scalars occupy the low half of their 8-byte slot (little-endian), as in q8_0_dequant.
        let mut args = [
            out.as_ptr(),
            w.as_ptr(),
            ids.as_ptr(),
            K as u64,
            row_ids.len() as u64,
            VOCAB as u64,
            u64::from(scale.to_bits()),
        ];
        let mut raw: Vec<*mut std::ffi::c_void> = args
            .iter_mut()
            .map(|a| std::ptr::from_mut(a).cast())
            .collect();
        // SAFETY: `w` holds VOCAB × K/32 whole blocks, `ids` holds `row_ids.len()` u32s, and
        // `out` holds `row_ids.len() × K` floats; scalar params are u32/f32 in low halves.
        unsafe {
            stream
                .launch_kernel(&mut module, kernel.name(), &config, &mut raw)
                .expect("launch");
        }
        stream.synchronize().expect("sync");
        let mut got = vec![0.0f32; row_ids.len() * K];
        out.copy_to_host(&mut got).expect("out");
        got
    }

    #[test]
    fn ple_q8_gather_matches_cpu_bitwise_at_scale_one() {
        let Ok(ctx) = CudaContext::new(0) else {
            println!("ple q8 gather: no CUDA device — SKIPPED");
            return;
        };
        let table = make_table();
        // 16 non-monotonic rows with duplicates and a reverse run.
        let row_ids: [u32; 16] = [3, 17, 63, 0, 3, 42, 9, 58, 63, 1, 30, 22, 5, 3, 47, 12];
        let want = cpu_gather(&table, &row_ids, 1.0);
        assert!(
            want.iter().any(|v| *v < 0.0),
            "the fixture never exercises a negative quant"
        );
        let got = gpu_gather(&ctx, &table, &row_ids, 1.0);
        let first = got
            .iter()
            .zip(&want)
            .position(|(g, w)| g.to_bits() != w.to_bits());
        assert!(
            first.is_none(),
            "ple gather index {i}: gpu {g:e} vs cpu {w:e}",
            i = first.unwrap_or(0),
            g = got[first.unwrap_or(0)],
            w = want[first.unwrap_or(0)]
        );
    }

    #[test]
    fn ple_q8_gather_applies_scale_and_guards_oob_rows() {
        let Ok(ctx) = CudaContext::new(0) else {
            println!("ple q8 gather: no CUDA device — SKIPPED");
            return;
        };
        let table = make_table();
        // Includes two out-of-range rows (64 == VOCAB, and u32::MAX), which must read as 0.0.
        let row_ids: [u32; 6] = [5, 64, 63, u32::MAX, 0, 7];
        let want = cpu_gather(&table, &row_ids, 0.25);
        let got = gpu_gather(&ctx, &table, &row_ids, 0.25);
        for (idx, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!(
                (g - w).abs() <= 1e-5,
                "ple gather index {idx}: gpu {g:e} vs cpu {w:e}"
            );
        }
        for (r, &src) in row_ids.iter().enumerate() {
            if (src as usize) >= VOCAB {
                for c in 0..K {
                    assert_eq!(
                        got[r * K + c].to_bits(),
                        0.0f32.to_bits(),
                        "OOB row {src} col {c} must be exactly 0.0"
                    );
                }
            }
        }
    }
}
