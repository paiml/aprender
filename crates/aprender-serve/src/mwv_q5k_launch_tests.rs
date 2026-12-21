use super::plan_mwv_q5k_launch;

/// Verifies `block` appears as exact whole lines in `src`, not commented out
/// (neither `//` nor enclosing `/* ... */`) and not preceded by a `#[cfg` attribute.
fn assert_active_block(label: &str, src: &str, block: &str) {
    let needle = format!("\n{block}\n");
    let pos = src
        .find(&needle)
        .unwrap_or_else(|| panic!("{label}: missing exact whole-line block:\n{block}"));
    let before = &src[..pos];
    let open_bc = before.matches("/*").count();
    let close_bc = before.matches("*/").count();
    assert_eq!(
        open_bc, close_bc,
        "{label}: block appears inside an unclosed /* */ comment"
    );
    if let Some(prev) = before.lines().rev().find(|l| !l.trim().is_empty()) {
        assert!(
            !prev.trim_start().starts_with("#[cfg"),
            "{label}: unexpected #[cfg...] attribute `{prev}` immediately before block"
        );
    }
}

#[test]
fn plan_mwv_q5k_launch_clamps_warps_and_separates_cache_keys_and_block_dims() {
    // Zero warps clamps to 1 warp / 32 threads; >32 warps clamps to 32 warps / 1024 threads (CUDA max).
    assert_eq!(plan_mwv_q5k_launch(256, 64, 0), (1, [256, 64, 1], 32));
    assert_eq!(plan_mwv_q5k_launch(256, 64, 32), (32, [256, 64, 32], 1024));
    assert_eq!(plan_mwv_q5k_launch(256, 64, 33), (32, [256, 64, 32], 1024));
    // Default GPU profile (3 warps = 96 threads).
    assert_eq!(plan_mwv_q5k_launch(256, 64, 3), (3, [256, 64, 3], 96));
    // Distinct warp counts for identical (k, n) must produce distinct cache keys and block widths.
    let p4 = plan_mwv_q5k_launch(256, 64, 4);
    let p1 = plan_mwv_q5k_launch(256, 64, 1);
    assert_eq!(p4, (4, [256, 64, 4], 128));
    assert_eq!(p1, (1, [256, 64, 1], 32));
    assert_ne!(p4.1, p1.1);
    assert_ne!(p4.2, p1.2);
    // Distinct k, n, warps pin argument order (kills k/n swap).
    assert_eq!(plan_mwv_q5k_launch(1024, 128, 6), (6, [1024, 128, 6], 192));

    // Default-CI active whole-line pin on lib.rs module declaration.
    assert_active_block(
        "lib.rs",
        include_str!("lib.rs"),
        "pub(crate) mod mwv_q5k_launch;",
    );

    // Default-CI active whole-line pin on cuda/executor/device.rs::q5k_gemv_into setup & launch args.
    let dev_src = include_str!("cuda/executor/device.rs");
    assert_active_block(
        "device.rs setup",
        dev_src,
        concat!(
            "        // Multi-warp Q5_K GEMV with hoisted scale/qh/qs loads (Stage 2a)\n",
            "        let (num_warps, key_dims, block_x) =\n",
            "            crate::mwv_q5k_launch::plan_mwv_q5k_launch(k, n, self.gpu_profile.mwv_warps);\n",
            "        let kernel_type = KernelType::MwvQ5KGemv { k, n, num_warps };\n",
            "        let kernel_name = self.kernels.kernel_name(&kernel_type);\n",
            "        let cache_key = module_key!(\n",
            "            self, \"mwv_q5k_gemv_{}_{}_{}\", key_dims[0], key_dims[1], key_dims[2]\n",
            "        );\n",
            "        let config = LaunchConfig::grid_2d(n, 1, block_x, 1);",
        ),
    );
    let q5k_fn_start = dev_src
        .find("pub fn q5k_gemv_into(")
        .expect("q5k_gemv_into");
    assert_active_block(
        "device.rs launch args",
        &dev_src[q5k_fn_start..],
        concat!(
            "                    std::ptr::from_mut(&mut ptr_output) as *mut std::ffi::c_void,\n",
            "                    std::ptr::from_mut(&mut ptr_weights) as *mut std::ffi::c_void,\n",
            "                    std::ptr::from_mut(&mut ptr_input) as *mut std::ffi::c_void,\n",
            "                    std::ptr::from_mut(&mut k_val) as *mut std::ffi::c_void,\n",
            "                    std::ptr::from_mut(&mut n_val) as *mut std::ffi::c_void,",
        ),
    );

    // Default-CI full-file verbatim pin on aprender-gpu multi_warp.rs (141 lines).
    let mw_src = include_str!("../../aprender-gpu/src/kernels/quantize/q5k/multi_warp.rs");
    assert_eq!(mw_src.trim_end(), EXPECTED_MULTI_WARP_RS.trim_end());

    // Default-CI active whole-line pins on all 7 cuda-gated dispatch arms and re-exports.
    assert_active_block(
        "cuda/kernel.rs",
        include_str!("cuda/kernel.rs"),
        "            KernelType::MwvQ5KGemv { .. } => \"mwv_q5k_gemv\",",
    );
    assert_active_block(
        "cuda/kernel_type.rs",
        include_str!("cuda/kernel_type.rs"),
        concat!(
            "    /// Multi-warp Q5_K GEMV with hoisted scale/qh/qs loads (Stage 2a)\n",
            "    MwvQ5KGemv {\n",
            "        k: u32,\n",
            "        n: u32,\n",
            "        num_warps: u32,\n",
            "    },",
        ),
    );
    assert_active_block(
        "cuda/kernels_generate_gemm_cuda.rs",
        include_str!("cuda/kernels_generate_gemm_cuda.rs"),
        concat!(
            "            KernelType::MwvQ5KGemv { k, n, num_warps } => {\n",
            "                MultiWarpQ5KGemvKernel::with_warps(*k, *n, *num_warps).emit_ptx_for_target(target)\n",
            "            },",
        ),
    );
    assert_active_block(
        "cuda/kernels.rs",
        include_str!("cuda/kernels.rs"),
        "    MultiWarpIncrementalAttentionKernel, MultiWarpQ5KGemvKernel, MultiWarpQ6KGemvKernel,",
    );
    assert_active_block(
        "aprender-gpu/src/kernels/mod.rs",
        include_str!("../../aprender-gpu/src/kernels/mod.rs"),
        "    InterleavedWmmaQ4KGemmKernel, Iq4XsDequantKernel, MultiWarpQ5KGemvKernel,",
    );
    assert_active_block(
        "aprender-gpu/src/kernels/quantize/mod.rs",
        include_str!("../../aprender-gpu/src/kernels/quantize/mod.rs"),
        concat!(
            "pub use q5k::{\n",
            "    BatchedQ5KGemvKernel, MultiWarpQ5KGemvKernel, Q5KDequantKernel, Q5KGemvKernel, Q5KKernel,\n",
            "};",
        ),
    );
    let q5k_mod = include_str!("../../aprender-gpu/src/kernels/quantize/q5k/mod.rs");
    assert_active_block("q5k/mod.rs mod", q5k_mod, "mod multi_warp;");
    assert_active_block(
        "q5k/mod.rs pub use",
        q5k_mod,
        "pub use multi_warp::MultiWarpQ5KGemvKernel;",
    );
}

const EXPECTED_MULTI_WARP_RS: &str = r##"//! Multi-warp Q5_K GEMV kernel with hoisted scale/qh/qs loads.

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

#[rustfmt::skip]
fn ld_u8_lane(ctx: &mut KernelBuilder<'_>, base: VirtualReg, off: u64, lane: Option<VirtualReg>) -> VirtualReg {
    let o = ctx.mov_u64_imm(off);
    let b0 = ctx.add_u64(base, o);
    let addr = match lane { Some(l) => ctx.add_u64(b0, l), None => b0 };
    let b = ctx.ld_global_u8(addr);
    ctx.cvt_u32_u8(b)
}

#[rustfmt::skip]
fn decode_scale_min(ctx: &mut KernelBuilder<'_>, s: usize, sc: &[VirtualReg], m: [VirtualReg; 5]) -> (VirtualReg, VirtualReg) {
    let [m6, m4, _, c4, c6] = m;
    if s < 4 { return (ctx.and_u32(sc[s], m6), ctx.and_u32(sc[s + 4], m6)); }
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

    #[rustfmt::skip]
    fn build_ptx(&self) -> PtxKernel {
        let num_warps = self.num_warps.clamp(1, 32);
        PtxKernel::new("mwv_q5k_gemv")
            .param(PtxType::U64, "y_ptr").param(PtxType::U64, "w_ptr").param(PtxType::U64, "x_ptr")
            .param(PtxType::U32, "k_dim").param(PtxType::U32, "n_dim")
            .shared_memory((num_warps * 4) as usize)
            .build(move |ctx| {
                let (block_id, thread_id) = (ctx.special_reg(PtxReg::CtaIdX), ctx.special_reg(PtxReg::TidX));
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
                let m = [ctx.mov_u32_imm(0x3F), ctx.mov_u32_imm(0x0F), ctx.mov_u32_imm(1), ctx.mov_u32_imm(4), ctx.mov_u32_imm(6)];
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
                let sc: Vec<_> = (0u64..12).map(|i| ld_u8_lane(ctx, sb_addr, 4 + i, None)).collect();
                let qh_byte = ld_u8_lane(ctx, sb_addr, 16, Some(lane_64));
                let sb_k_base = ctx.mul_u32(sb_idx, Q5K_SUPER_BLOCK_SIZE);
                for chunk in 0u32..4 {
                    let packed = ld_u8_lane(ctx, sb_addr, 48 + u64::from(chunk * 32), Some(lane_64));
                    for half in 0u32..2 {
                        let s = (chunk * 2 + half) as usize;
                        let (scale_u, min_u) = decode_scale_min(ctx, s, &sc, m);
                        let ql = if half == 0 { ctx.and_u32(packed, m[1]) } else { let hi = ctx.shr_u32(packed, m[3]); ctx.and_u32(hi, m[1]) };
                        let qh = if s == 0 { ctx.and_u32(qh_byte, m[2]) } else { let sh = ctx.mov_u32_imm(s as u32); let qh_s = ctx.shr_u32(qh_byte, sh); ctx.and_u32(qh_s, m[2]) };
                        let qh_hi = ctx.shl_u32(qh, m[3]);
                        let quant = ctx.or_u32(ql, qh_hi);
                        let (sf, qf, mf) = (ctx.cvt_f32_u32(scale_u), ctx.cvt_f32_u32(quant), ctx.cvt_f32_u32(min_u));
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
                for stride in [16u32, 8, 4, 2, 1] { let tmp = ctx.shfl_down_f32(acc, stride, 0xFFFF_FFFF); ctx.add_f32_inplace(acc, tmp); }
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
                for w in 0..num_warps { let wo = ctx.mov_u64_imm(u64::from(w * 4)); let pv = ctx.ld_shared_f32(wo); ctx.add_f32_inplace(fs, pv); }
                let y_off = ctx.mul_wide_u32(block_id, 4);
                let y_addr = ctx.add_u64(y_ptr, y_off);
                ctx.st_global_f32(y_addr, fs);
                ctx.label("mwv_q5k_exit");
                ctx.ret();
            })
    }
}
"##;
