//! Q4-QLORA-07a (#8079): High-throughput streaming NF4->FP16 dequant, F32->FP16 cast, and
//! fused device-side MSE gradient (F32 + FP16) PTX kernels for GB10 Tensor Core QLoRA.
use crate::kernels::quantize::{nf4_register_lut_lookup, NF4_BLOCK_SIZE, NF4_LUT};
use crate::kernels::Kernel;
use crate::ptx::builder::{PtxArithmetic, PtxComparison, PtxControl};
use crate::ptx::{PtxKernel, PtxReg, PtxType};

const BLOCK_THREADS: u32 = 256;

#[rustfmt::skip]
fn emit_1d_idx(ctx: &mut crate::ptx::builder::KernelBuilder<'_>, limit: u32) -> crate::ptx::VirtualReg {
    let cta = ctx.special_reg(PtxReg::CtaIdX);
    let tid = ctx.special_reg(PtxReg::TidX);
    let base = ctx.mul_u32(cta, BLOCK_THREADS);
    let idx = ctx.add_u32_reg(base, tid);
    let lim = ctx.mov_u32_imm(limit);
    let oob = ctx.setp_ge_u32(idx, lim);
    ctx.branch_if(oob, "done");
    idx
}

/// Streaming NF4 -> FP16 dequant kernel: 1 thread per packed NF4 byte (2 output FP16 elements).
/// Layout: `w_nf4[num_bytes]` (packed nibbles), `scales[num_bytes / 32]` (1 F32 scale per 64 weights),
/// `out_f16[2 * num_bytes]` (row-major FP16 scratch for cuBLAS Tensor Core GEMM).
#[rustfmt::skip]
#[derive(Debug, Clone, Copy)]
pub struct Qwen4Nf4DequantF16Kernel { num_bytes: u32 }

#[rustfmt::skip]
impl Qwen4Nf4DequantF16Kernel {
    /// Create a streaming NF4->FP16 dequant kernel for `n * k` weights (`k` multiple of 64).
    #[must_use] pub const fn new(n: u32, k: u32) -> Self {
        assert!(n > 0 && k > 0 && (k as usize).is_multiple_of(NF4_BLOCK_SIZE), "k must be a positive multiple of 64");
        let elems = (n as u64) * (k as u64);
        assert!(elems / 2 <= u32::MAX as u64, "packed byte count overflows u32");
        Self { num_bytes: (elems / 2) as u32 }
    }
    /// Number of packed NF4 input bytes (`n * k / 2`).
    #[must_use] pub const fn num_bytes(&self) -> u32 { self.num_bytes }
    /// Launch grid `(ceil(num_bytes / 256), 1, 1)`.
    #[must_use] pub const fn grid(&self) -> (u32, u32, u32) { (self.num_bytes.div_ceil(BLOCK_THREADS), 1, 1) }
    /// Launch block `(256, 1, 1)`.
    #[must_use] pub const fn block(&self) -> (u32, u32, u32) { (BLOCK_THREADS, 1, 1) }
}

impl Kernel for Qwen4Nf4DequantF16Kernel {
    fn name(&self) -> &str {
        "qwen4_nf4_dequant_f16"
    }

    #[rustfmt::skip]
    fn build_ptx(&self) -> PtxKernel {
        let num_bytes = self.num_bytes;
        PtxKernel::new(self.name())
            .param(PtxType::U64, "w_nf4_ptr")
            .param(PtxType::U64, "scales_ptr")
            .param(PtxType::U64, "out_f16_ptr")
            .build(move |ctx| {
                let idx = emit_1d_idx(ctx, num_bytes);
                let w_ptr = ctx.load_param_u64("w_nf4_ptr");
                let s_ptr = ctx.load_param_u64("scales_ptr");
                let o_ptr = ctx.load_param_u64("out_f16_ptr");

                let idx64 = ctx.cvt_u64_u32(idx);
                let w_addr = ctx.add_u64(w_ptr, idx64);
                let packed_u8 = ctx.ld_global_u8(w_addr);
                let packed = ctx.cvt_u32_u8(packed_u8);
                let q0 = ctx.and_u32_imm(packed, 0xF);
                let q1 = ctx.shr_u32_imm(packed, 4);

                // 32 packed bytes = 64 NF4 elements = 1 absmax scale block.
                let blk = ctx.shr_u32_imm(idx, 5);
                let s_off = ctx.mul_wide_u32(blk, 4);
                let s_addr = ctx.add_u64(s_ptr, s_off);
                let scale = ctx.ld_global_f32(s_addr);

                let lut = std::array::from_fn(|i| ctx.mov_f32_imm(NF4_LUT[i]));
                let l0 = nf4_register_lut_lookup(ctx, q0, &lut);
                let l1 = nf4_register_lut_lookup(ctx, q1, &lut);
                let v0 = ctx.mul_f32(l0, scale);
                let v1 = ctx.mul_f32(l1, scale);
                let h0 = ctx.cvt_f16_f32(v0);
                let h1 = ctx.cvt_f16_f32(v1);

                // 2 output f16 elements per packed byte = 4 bytes per thread.
                let o_off0 = ctx.mul_wide_u32(idx, 4);
                let o_addr0 = ctx.add_u64(o_ptr, o_off0);
                let two64 = ctx.mov_u64_imm(2);
                let o_addr1 = ctx.add_u64(o_addr0, two64);
                ctx.st_global_f16(o_addr0, h0);
                ctx.st_global_f16(o_addr1, h1);
                ctx.label("done");
                ctx.ret();
            })
    }
}

/// Device-side MSE gradient kernel: `dy_f32[i] = scale * (y[i] - target[i])` AND `dy_f16[i] = f16(dy_f32[i])`.
#[rustfmt::skip]
#[derive(Debug, Clone, Copy)]
pub struct Qwen4MseGradF16Kernel { len: u32 }

#[rustfmt::skip]
impl Qwen4MseGradF16Kernel {
    /// Create a fused MSE gradient (F32 + FP16) kernel for `len` output elements (`len > 0`).
    #[must_use] pub const fn new(len: u32) -> Self { assert!(len > 0, "len must be positive"); Self { len } }
    /// Element count.
    #[must_use] pub const fn len(&self) -> u32 { self.len }
    /// Always false (`len > 0`).
    #[must_use] pub const fn is_empty(&self) -> bool { false }
    /// Launch grid `(ceil(len / 256), 1, 1)`.
    #[must_use] pub const fn grid(&self) -> (u32, u32, u32) { (self.len.div_ceil(BLOCK_THREADS), 1, 1) }
    /// Launch block `(256, 1, 1)`.
    #[must_use] pub const fn block(&self) -> (u32, u32, u32) { (BLOCK_THREADS, 1, 1) }
}

impl Kernel for Qwen4MseGradF16Kernel {
    fn name(&self) -> &str {
        "qwen4_mse_grad_f16"
    }

    #[rustfmt::skip]
    fn build_ptx(&self) -> PtxKernel {
        let len = self.len;
        PtxKernel::new(self.name())
            .param(PtxType::U64, "y_ptr")
            .param(PtxType::U64, "target_ptr")
            .param(PtxType::U64, "dy_f32_ptr")
            .param(PtxType::U64, "dy_f16_ptr")
            .param(PtxType::F32, "scale")
            .build(move |ctx| {
                let idx = emit_1d_idx(ctx, len);
                let off4 = ctx.mul_wide_u32(idx, 4);
                let off2 = ctx.mul_wide_u32(idx, 2);
                let yp = ctx.load_param_u64("y_ptr"); let tp = ctx.load_param_u64("target_ptr");
                let dy32p = ctx.load_param_u64("dy_f32_ptr"); let dy16p = ctx.load_param_u64("dy_f16_ptr");
                let y_addr = ctx.add_u64(yp, off4); let t_addr = ctx.add_u64(tp, off4);
                let dy32_addr = ctx.add_u64(dy32p, off4); let dy16_addr = ctx.add_u64(dy16p, off2);
                let y = ctx.ld_global_f32(y_addr);
                let t = ctx.ld_global_f32(t_addr);
                let scale = ctx.load_param_f32("scale");
                let diff = ctx.sub_f32(y, t);
                let dy = ctx.mul_f32(diff, scale);
                let dy16 = ctx.cvt_f16_f32(dy);
                ctx.st_global_f32(dy32_addr, dy);
                ctx.st_global_f16(dy16_addr, dy16);
                ctx.label("done");
                ctx.ret();
            })
    }
}

/// Elementwise F32 -> FP16 conversion kernel for staging activations into Tensor Core GEMM.
#[rustfmt::skip]
#[derive(Debug, Clone, Copy)]
pub struct Qwen4F32ToF16Kernel { len: u32 }

#[rustfmt::skip]
impl Qwen4F32ToF16Kernel {
    /// Create an F32 -> FP16 conversion kernel (`len > 0`).
    #[must_use] pub const fn new(len: u32) -> Self { assert!(len > 0, "len must be positive"); Self { len } }
    /// Launch grid `(ceil(len / 256), 1, 1)`.
    #[must_use] pub const fn grid(&self) -> (u32, u32, u32) { (self.len.div_ceil(BLOCK_THREADS), 1, 1) }
    /// Launch block `(256, 1, 1)`.
    #[must_use] pub const fn block(&self) -> (u32, u32, u32) { (BLOCK_THREADS, 1, 1) }
}

impl Kernel for Qwen4F32ToF16Kernel {
    fn name(&self) -> &str {
        "qwen4_f32_to_f16"
    }

    #[rustfmt::skip]
    fn build_ptx(&self) -> PtxKernel {
        let len = self.len;
        PtxKernel::new(self.name())
            .param(PtxType::U64, "src_f32_ptr")
            .param(PtxType::U64, "dst_f16_ptr")
            .build(move |ctx| {
                let idx = emit_1d_idx(ctx, len);
                let off4 = ctx.mul_wide_u32(idx, 4);
                let off2 = ctx.mul_wide_u32(idx, 2);
                let sp = ctx.load_param_u64("src_f32_ptr"); let dp = ctx.load_param_u64("dst_f16_ptr");
                let s_addr = ctx.add_u64(sp, off4); let d_addr = ctx.add_u64(dp, off2);
                let v = ctx.ld_global_f32(s_addr);
                let h = ctx.cvt_f16_f32(v);
                ctx.st_global_f16(d_addr, h);
                ctx.label("done");
                ctx.ret();
            })
    }
}

#[cfg(test)]
#[path = "qwen4_qlora_fast_kernels_tests.rs"]
mod tests;
