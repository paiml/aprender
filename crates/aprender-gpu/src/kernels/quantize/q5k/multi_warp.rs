//! Multi-warp Q5_K GEMV kernel with hoisted scale/qh/qs loads.

use super::super::{Kernel, Q5K_SUPER_BLOCK_BYTES, Q5K_SUPER_BLOCK_SIZE};
use crate::ptx::builder::{PtxArithmetic, PtxComparison, PtxControl, PtxMemory};
use crate::ptx::{KernelBuilder, PtxKernel, PtxReg, PtxType, VirtualReg};

/// Multi-warp Q5_K GEMV kernel (`mwv_q5k_gemv`), PARITY-114 barrier-safe.
#[derive(Debug, Clone)]
pub struct MultiWarpQ5KGemvKernel {
    pub k: u32,
    pub n: u32,
    pub num_warps: u32,
}

impl MultiWarpQ5KGemvKernel {
    #[must_use]
    pub fn with_warps(k: u32, n: u32, num_warps: u32) -> Self {
        Self {
            k,
            n,
            num_warps: num_warps.clamp(1, 32),
        }
    }
}

fn ld_u8_lane(
    ctx: &mut KernelBuilder<'_>,
    base: VirtualReg,
    off: u64,
    lane: Option<VirtualReg>,
) -> VirtualReg {
    let o = ctx.mov_u64_imm(off);
    let b0 = ctx.add_u64(base, o);
    let addr = match lane {
        Some(l) => ctx.add_u64(b0, l),
        None => b0,
    };
    let b = ctx.ld_global_u8(addr);
    ctx.cvt_u32_u8(b)
}

fn decode_scale_min(
    ctx: &mut KernelBuilder<'_>,
    s: usize,
    sc: &[VirtualReg],
    m: [VirtualReg; 5],
) -> (VirtualReg, VirtualReg) {
    let [m6, m4, _, c4, c6] = m;
    if s < 4 {
        return (ctx.and_u32(sc[s], m6), ctx.and_u32(sc[s + 4], m6));
    }
    let (s_lo, s_shr) = (ctx.and_u32(sc[s + 4], m4), ctx.shr_u32(sc[s - 4], c6));
    let s_hi = ctx.shl_u32(s_shr, c4);
    let (m_lo, m_shr) = (ctx.shr_u32(sc[s + 4], c4), ctx.shr_u32(sc[s], c6));
    let m_hi = ctx.shl_u32(m_shr, c4);
    (ctx.or_u32(s_lo, s_hi), ctx.or_u32(m_lo, m_hi))
}

impl Kernel for MultiWarpQ5KGemvKernel {
    fn name(&self) -> &str {
        "mwv_q5k_gemv"
    }

    fn build_ptx(&self) -> PtxKernel {
        let num_warps = self.num_warps.clamp(1, 32);
        PtxKernel::new("mwv_q5k_gemv")
            .param(PtxType::U64, "y_ptr")
            .param(PtxType::U64, "w_ptr")
            .param(PtxType::U64, "x_ptr")
            .param(PtxType::U32, "k_dim")
            .param(PtxType::U32, "n_dim")
            .shared_memory((num_warps * 4) as usize)
            .build(move |ctx| {
                let (block_id, thread_id) = (
                    ctx.special_reg(PtxReg::CtaIdX),
                    ctx.special_reg(PtxReg::TidX),
                );
                let (lane_id, warp_id) = (ctx.rem_u32(thread_id, 32), ctx.div_u32(thread_id, 32));
                let n_dim = ctx.load_param_u32("n_dim");
                let oob = ctx.setp_ge_u32(block_id, n_dim);
                ctx.branch_if(oob, "mwv_q5k_exit");
                let (k_dim, y_ptr) = (ctx.load_param_u32("k_dim"), ctx.load_param_u64("y_ptr"));
                let (w_ptr, x_ptr) = (ctx.load_param_u64("w_ptr"), ctx.load_param_u64("x_ptr"));
                let acc = ctx.mov_f32_imm(0.0);
                let k_rounded = ctx.add_u32(k_dim, Q5K_SUPER_BLOCK_SIZE - 1);
                let num_sb = ctx.div_u32(k_rounded, Q5K_SUPER_BLOCK_SIZE);
                let row_bytes = ctx.mul_u32(num_sb, Q5K_SUPER_BLOCK_BYTES);
                let row_off = ctx.mul_wide_u32_reg(block_id, row_bytes);
                let row_base = ctx.add_u64(w_ptr, row_off);
                let lane_64 = ctx.cvt_u64_u32(lane_id);
                let m = [
                    ctx.mov_u32_imm(0x3F),
                    ctx.mov_u32_imm(0x0F),
                    ctx.mov_u32_imm(1),
                    ctx.mov_u32_imm(4),
                    ctx.mov_u32_imm(6),
                ];
                let sb_idx = ctx.mov_u32_imm(0);
                ctx.add_u32_reg_inplace(sb_idx, warp_id);
                ctx.label("mwv_q5k_sb_loop");
                let sb_done = ctx.setp_ge_u32(sb_idx, num_sb);
                ctx.branch_if(sb_done, "mwv_q5k_sb_end");
                let sb_off = ctx.mul_wide_u32(sb_idx, Q5K_SUPER_BLOCK_BYTES);
                let sb_addr = ctx.add_u64(row_base, sb_off);
                let d_f16 = ctx.ld_global_f16(sb_addr);
                let d = ctx.cvt_f32_f16(d_f16);
                let two = ctx.mov_u64_imm(2);
                let dmin_addr = ctx.add_u64(sb_addr, two);
                let dmin_f16 = ctx.ld_global_f16(dmin_addr);
                let dmin = ctx.cvt_f32_f16(dmin_f16);
                let sc: Vec<_> = (0u64..12)
                    .map(|i| ld_u8_lane(ctx, sb_addr, 4 + i, None))
                    .collect();
                let qh_byte = ld_u8_lane(ctx, sb_addr, 16, Some(lane_64));
                let sb_k_base = ctx.mul_u32(sb_idx, Q5K_SUPER_BLOCK_SIZE);
                for chunk in 0u32..4 {
                    let packed =
                        ld_u8_lane(ctx, sb_addr, 48 + u64::from(chunk * 32), Some(lane_64));
                    for half in 0u32..2 {
                        let s = (chunk * 2 + half) as usize;
                        let (scale_u, min_u) = decode_scale_min(ctx, s, &sc, m);
                        let ql = if half == 0 {
                            ctx.and_u32(packed, m[1])
                        } else {
                            let hi = ctx.shr_u32(packed, m[3]);
                            ctx.and_u32(hi, m[1])
                        };
                        let qh = if s == 0 {
                            ctx.and_u32(qh_byte, m[2])
                        } else {
                            let sh = ctx.mov_u32_imm(s as u32);
                            let qh_s = ctx.shr_u32(qh_byte, sh);
                            ctx.and_u32(qh_s, m[2])
                        };
                        let qh_hi = ctx.shl_u32(qh, m[3]);
                        let quant = ctx.or_u32(ql, qh_hi);
                        let (sf, qf, mf) = (
                            ctx.cvt_f32_u32(scale_u),
                            ctx.cvt_f32_u32(quant),
                            ctx.cvt_f32_u32(min_u),
                        );
                        let d_scale = ctx.mul_f32(d, sf);
                        let scaled = ctx.mul_f32(d_scale, qf);
                        let dmin_min = ctx.mul_f32(dmin, mf);
                        let dequant = ctx.sub_f32(scaled, dmin_min);
                        let val_idx = ctx.add_u32(lane_id, (s as u32) * 32);
                        let x_idx = ctx.add_u32_reg(sb_k_base, val_idx);
                        let x_idx_64 = ctx.cvt_u64_u32(x_idx);
                        let x_bytes = ctx.mul_u64(x_idx_64, 4);
                        let x_addr = ctx.add_u64(x_ptr, x_bytes);
                        let in_bounds = ctx.setp_lt_u32(x_idx, k_dim);
                        let x_val = ctx.ld_global_f32_predicated(x_addr, in_bounds, 0.0);
                        ctx.fma_f32_inplace(acc, x_val, dequant);
                    }
                }
                ctx.add_u32_inplace(sb_idx, num_warps);
                ctx.branch("mwv_q5k_sb_loop");
                ctx.label("mwv_q5k_sb_end");
                for stride in [16u32, 8, 4, 2, 1] {
                    let tmp = ctx.shfl_down_f32(acc, stride, 0xFFFF_FFFF);
                    ctx.add_f32_inplace(acc, tmp);
                }
                let zero = ctx.mov_u32_imm(0);
                let is_l0 = ctx.setp_eq_u32(lane_id, zero);
                ctx.branch_if_not(is_l0, "mwv_q5k_skip_sm");
                let sm_off_u32 = ctx.mul_u32(warp_id, 4);
                let sm_off = ctx.cvt_u64_u32(sm_off_u32);
                ctx.st_shared_f32(sm_off, acc);
                ctx.label("mwv_q5k_skip_sm");
                ctx.bar_sync(0);
                let is_t0 = ctx.setp_eq_u32(thread_id, zero);
                ctx.branch_if_not(is_t0, "mwv_q5k_exit");
                let fs = ctx.mov_f32_imm(0.0);
                for w in 0..num_warps {
                    let wo = ctx.mov_u64_imm(u64::from(w * 4));
                    let pv = ctx.ld_shared_f32(wo);
                    ctx.add_f32_inplace(fs, pv);
                }
                let y_off = ctx.mul_wide_u32(block_id, 4);
                let y_addr = ctx.add_u64(y_ptr, y_off);
                ctx.st_global_f32(y_addr, fs);
                ctx.label("mwv_q5k_exit");
                ctx.ret();
            })
    }
}
