//! Pure-CPU PTX emitter and type-safe launch-plan builder for 4-warp `IQ3_XXS` CUDA GEMV.
//! Unconditional (non-`cuda`) so default PR gates verify validation, launch plan, and PTX.

use std::fmt::Write as _;

/// Threads per block (4 warps) for `iq3_xxs_gemv_warp_reduce`.
pub const IQ3_XXS_GEMV_BLOCK_THREADS: u32 = 128;

/// Distinct newtype for CUDA grid dimensions `(n, 1, 1)`.
#[rustfmt::skip]
#[derive(Debug, Clone, Copy, PartialEq, Eq)] pub struct Iq3Grid(pub (u32, u32, u32));
/// Distinct newtype for CUDA block dimensions `(128, 1, 1)`.
#[rustfmt::skip]
#[derive(Debug, Clone, Copy, PartialEq, Eq)] pub struct Iq3Block(pub (u32, u32, u32));

/// Named launch request for `iq3_xxs_gemv_warp_reduce`.
#[rustfmt::skip]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Iq3XxsLaunchRequest {
    #[doc = "Weight device pointer (`w_ptr`, 2B aligned)."] pub weight_ptr: u64,
    #[doc = "Input `f32` device pointer (`x_ptr`, 16B aligned)."] pub input_ptr: u64,
    #[doc = "Output `f32` device pointer (`y_ptr`, 4B aligned)."] pub output_ptr: u64,
    #[doc = "Output dimension `N` (grid X)."] pub n: u32,
    #[doc = "Input dimension `K`."] pub k: u32,
}

#[rustfmt::skip]
fn check_ptr(name: &str, ptr: u64, align: u64) -> Result<(), String> {
    if ptr == 0 || !ptr.is_multiple_of(align) {
        return Err(format!("iq3_xxs_gemv_into: {name} 0x{ptr:x} null or not {align}B aligned"));
    }
    Ok(())
}

/// Validated launch plan for `iq3_xxs_gemv_warp_reduce` (`y_ptr, w_ptr, x_ptr, k_dim, n_dim`).
#[rustfmt::skip]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Iq3XxsLaunchPlan {
    #[doc = "Module cache key."] pub cache_key: String,
    #[doc = "Typed CUDA grid `(n, 1, 1)`."] pub grid: Iq3Grid,
    #[doc = "Typed CUDA 4-warp block `(128, 1, 1)`."] pub block: Iq3Block,
    #[doc = "Dynamic shared memory bytes (`0`)."] pub shared_mem: u32,
    #[doc = "Ordered args `[y, w, x, k, n]`."] pub args: [u64; 5],
}

impl Iq3XxsLaunchPlan {
    /// Map packed `[y_ptr, w_ptr, x_ptr, k, n]` storage to `launch_kernel` parameter pointers.
    #[rustfmt::skip]
    pub fn arg_ptrs(&mut self) -> [*mut std::ffi::c_void; 5] {
        let [y, w, x, k, n] = &mut self.args;
        [y, w, x, k, n].map(|v| std::ptr::from_mut(v).cast())
    }
    /// Build `LaunchConfig` from distinct `Iq3Grid` / `Iq3Block` newtypes and `shared_mem`.
    #[cfg(feature = "cuda")]
    #[rustfmt::skip]
    pub fn launch_config(&self) -> trueno_gpu::driver::LaunchConfig {
        trueno_gpu::driver::LaunchConfig { grid: self.grid.0, block: self.block.0, shared_mem: self.shared_mem }
    }
}

/// Validate named launch inputs and build the complete `Iq3XxsLaunchPlan`.
#[rustfmt::skip]
pub fn build_iq3_xxs_launch(req: Iq3XxsLaunchRequest) -> Result<Iq3XxsLaunchPlan, String> {
    check_ptr("w_ptr", req.weight_ptr, 2)?;
    check_ptr("x_ptr", req.input_ptr, 16)?;
    check_ptr("y_ptr", req.output_ptr, 4)?;
    let (grid, block, shared_mem) = (Iq3Grid((req.n, 1, 1)), Iq3Block((IQ3_XXS_GEMV_BLOCK_THREADS, 1, 1)), 0);
    let args = [req.output_ptr, req.weight_ptr, req.input_ptr, u64::from(req.k), u64::from(req.n)];
    Ok(Iq3XxsLaunchPlan { cache_key: format!("iq3_xxs_gemv_{}_{}", req.k, req.n), grid, block, shared_mem, args })
}

/// #3963: IQ3_XXS (GGML type 18) GEMV, row-major (4-warp coalesced shared-LUT PTX).
pub fn generate_iq3_xxs_gemv_ptx() -> String {
    use crate::quantize::iq_grids::{IQ3XXS_GRID, KSIGNS_IQ2XS};
    let grid = IQ3XXS_GRID.map(|v| v.to_string()).join(", ");
    let signs = KSIGNS_IQ2XS.map(|v| v.to_string()).join(", ");

    let mut ptx = format!(
        "\n.version 7.5\n.target sm_70\n.address_size 64\n\n\
         // IQ3XXS_GRID: 256 packed 4-magnitude entries \
         (GENERATED from quantize::iq_grids::IQ3XXS_GRID).\n\
         .global .align 4 .u32 iq3xxs_grid_g[256] = {{{grid}}};\n\
         // KSIGNS_IQ2XS: 128 sign bytes (GENERATED from quantize::iq_grids::KSIGNS_IQ2XS).\n\
         .global .align 1 .u8 iq3xxs_ksigns_g[128] = {{{signs}}};\n\n\
         .visible .entry iq3_xxs_gemv_warp_reduce(\n    .param .u64 y_ptr,\n\
         \x20   .param .u64 w_ptr,\n    .param .u64 x_ptr,\n    .param .u32 k_dim,\n\
         \x20   .param .u32 n_dim\n)\n{{\n    .shared .align 4 .u32 s_grid[256];\n\
         \x20   .shared .align 4 .u8 s_ksigns[128];\n    .shared .align 4 .f32 s_warp[4];\n\
         \x20   .reg .u32 %r<34>;\n    .reg .u64 %rd<18>;\n    .reg .f32 %f<20>;\n\
         \x20   .reg .b16 %h<2>;\n    .reg .pred %p<12>;\n\n    mov.u32 %r0, %tid.x;\n\
         \x20   mov.u32 %r1, %ctaid.x;\n    ld.param.u32 %r2, [n_dim];\n\
         \x20   ld.param.u32 %r3, [k_dim];\n    ld.param.u64 %rd0, [y_ptr];\n\
         \x20   ld.param.u64 %rd1, [w_ptr];\n    ld.param.u64 %rd2, [x_ptr];\n\n\
         \x20   setp.ge.u32 %p0, %r1, %r2;\n    @%p0 bra $L_x3_exit;\n\n\
         \x20   mov.u64 %rd10, s_grid;\n    mov.u64 %rd15, s_ksigns;\n\
         \x20   mov.u64 %rd11, iq3xxs_grid_g;\n    mul.wide.u32 %rd12, %r0, 4;\n\
         \x20   add.u64 %rd11, %rd11, %rd12;\n    add.u64 %rd13, %rd10, %rd12;\n\
         \x20   ld.global.u32 %r4, [%rd11];\n    st.shared.u32 [%rd13], %r4;\n\
         \x20   ld.global.u32 %r4, [%rd11+512];\n    st.shared.u32 [%rd13+512], %r4;\n\
         \x20   mov.u64 %rd11, iq3xxs_ksigns_g;\n    cvt.u64.u32 %rd12, %r0;\n\
         \x20   add.u64 %rd11, %rd11, %rd12;\n    add.u64 %rd13, %rd15, %rd12;\n\
         \x20   ld.global.u8 %r4, [%rd11];\n    st.shared.u8 [%rd13], %r4;\n    bar.sync 0;\n\n\
         \x20   add.u32 %r4, %r3, 255;\n    shr.u32 %r4, %r4, 8;\n    shr.u32 %r28, %r3, 8;\n\
         \x20   mul.lo.u32 %r5, %r4, 98;\n    mul.wide.u32 %rd3, %r1, %r5;\n\
         \x20   add.u64 %rd3, %rd1, %rd3;\n\n    shr.u32 %r29, %r0, 5;\n\
         \x20   and.b32 %r30, %r0, 31;\n    shr.u32 %r6, %r30, 2;\n    and.b32 %r7, %r30, 3;\n\
         \x20   shl.b32 %r9, %r6, 2;\n    add.u32 %r9, %r9, 66;\n    shl.b32 %r16, %r6, 3;\n\
         \x20   shl.b32 %r19, %r7, 1;\n    add.u32 %r16, %r16, %r19;\n    add.u32 %r16, %r16, 2;\n\
         \x20   mul.lo.u32 %r10, %r7, 7;\n    shl.b32 %r27, %r6, 5;\n    shl.b32 %r31, %r7, 3;\n\
         \x20   add.u32 %r27, %r27, %r31;\n\n    mov.f32 %f0, 0f00000000;\n\
         \x20   mov.u32 %r8, %r29;\n\n$L_x3_blk:\n    setp.ge.u32 %p1, %r8, %r4;\n\
         \x20   @%p1 bra $L_x3_blk_end;\n\n    mul.wide.u32 %rd4, %r8, 98;\n\
         \x20   add.u64 %rd4, %rd3, %rd4;\n    ld.global.b16 %h0, [%rd4];\n\
         \x20   cvt.f32.f16 %f1, %h0;\n\n    cvt.u64.u32 %rd5, %r9;\n\
         \x20   add.u64 %rd5, %rd4, %rd5;\n    ld.global.u16 %r12, [%rd5];\n\
         \x20   ld.global.u16 %r13, [%rd5+2];\n    shl.b32 %r13, %r13, 16;\n\
         \x20   or.b32 %r12, %r12, %r13;\n\n    shr.u32 %r14, %r12, 28;\n\
         \x20   cvt.rn.f32.u32 %f2, %r14;\n    add.f32 %f2, %f2, 0f3F000000;\n\
         \x20   mul.f32 %f2, %f2, 0f3F000000;\n    mul.f32 %f3, %f1, %f2;\n\n\
         \x20   shr.u32 %r15, %r12, %r10;\n    and.b32 %r15, %r15, 127;\n\
         \x20   cvt.u64.u32 %rd7, %r15;\n    add.u64 %rd7, %rd15, %rd7;\n\
         \x20   ld.shared.u8 %r25, [%rd7];\n\n    cvt.u64.u32 %rd6, %r16;\n\
         \x20   add.u64 %rd6, %rd4, %rd6;\n    ld.global.u16 %r17, [%rd6];\n\
         \x20   shr.u32 %r18, %r17, 8;\n    and.b32 %r17, %r17, 255;\n\n\
         \x20   mul.wide.u32 %rd8, %r17, 4;\n    add.u64 %rd8, %rd10, %rd8;\n\
         \x20   ld.shared.u32 %r22, [%rd8];\n    mul.wide.u32 %rd9, %r18, 4;\n\
         \x20   add.u64 %rd9, %rd10, %rd9;\n    ld.shared.u32 %r23, [%rd9];\n\n\
         \x20   shl.b32 %r26, %r8, 8;\n    add.u32 %r26, %r26, %r27;\n\
         \x20   setp.lt.u32 %p2, %r8, %r28;\n    @!%p2 bra $L_x3_tail_x;\n\
         \x20   mul.wide.u32 %rd12, %r26, 4;\n    add.u64 %rd12, %rd2, %rd12;\n\
         \x20   ld.global.v4.f32 {{%f4, %f5, %f6, %f7}}, [%rd12];\n\
         \x20   ld.global.v4.f32 {{%f8, %f9, %f10, %f11}}, [%rd12+16];\n    bra $L_x3_dot;\n\n\
         $L_x3_tail_x:\n"
    );
    for off in 0..8u32 {
        let f = 4 + off;
        #[rustfmt::skip]
        let _ = write!(ptx, "    mov.f32 %f{f}, 0f00000000;\n    add.u32 %r32, %r26, {off};\n\
            \x20   setp.lt.u32 %p3, %r32, %r3;\n    @!%p3 bra $L_x3_tx_{off};\n\
            \x20   mul.wide.u32 %rd12, %r32, 4;\n    add.u64 %rd12, %rd2, %rd12;\n\
            \x20   ld.global.f32 %f{f}, [%rd12];\n$L_x3_tx_{off}:\n");
    }
    ptx.push_str("$L_x3_dot:\n    mov.f32 %f2, 0f00000000;\n");
    for j in 0..4u32 {
        let (sh, fl, fh, sj2) = (j * 8, 4 + j, 8 + j, j + 4);
        #[rustfmt::skip]
        let _ = write!(ptx, "    shr.u32 %r32, %r22, {sh};\n    and.b32 %r32, %r32, 255;\n\
            \x20   cvt.rn.f32.u32 %f12, %r32;\n    shr.u32 %r33, %r25, {j};\n\
            \x20   and.b32 %r33, %r33, 1;\n    setp.ne.u32 %p4, %r33, 0;\n\
            \x20   @%p4 neg.f32 %f12, %f12;\n    fma.rn.f32 %f2, %f12, %f{fl}, %f2;\n\
            \x20   shr.u32 %r32, %r23, {sh};\n    and.b32 %r32, %r32, 255;\n\
            \x20   cvt.rn.f32.u32 %f13, %r32;\n    shr.u32 %r33, %r25, {sj2};\n\
            \x20   and.b32 %r33, %r33, 1;\n    setp.ne.u32 %p5, %r33, 0;\n\
            \x20   @%p5 neg.f32 %f13, %f13;\n    fma.rn.f32 %f2, %f13, %f{fh}, %f2;\n");
    }
    #[rustfmt::skip]
    ptx.push_str("    fma.rn.f32 %f0, %f3, %f2, %f0;\n    add.u32 %r8, %r8, 4;\n    bra $L_x3_blk;\n\n$L_x3_blk_end:\n");
    for s in [16u32, 8, 4, 2, 1] {
        #[rustfmt::skip]
        let _ = write!(ptx, "    shfl.sync.down.b32 %f14, %f0, {s}, 31, 0xffffffff;\n    add.f32 %f0, %f0, %f14;\n");
    }
    ptx.push_str(
        "\n    setp.eq.u32 %p6, %r30, 0;\n    @!%p6 bra $L_x3_wr_done;\n\
         \x20   mov.u64 %rd11, s_warp;\n    mul.wide.u32 %rd12, %r29, 4;\n\
         \x20   add.u64 %rd11, %rd11, %rd12;\n    st.shared.f32 [%rd11], %f0;\n\
         $L_x3_wr_done:\n    bar.sync 0;\n\n    setp.ne.u32 %p7, %r0, 0;\n\
         \x20   @%p7 bra $L_x3_exit;\n    mov.u64 %rd11, s_warp;\n\
         \x20   ld.shared.f32 %f14, [%rd11];\n    ld.shared.f32 %f15, [%rd11+4];\n\
         \x20   ld.shared.f32 %f16, [%rd11+8];\n    ld.shared.f32 %f17, [%rd11+12];\n\
         \x20   add.f32 %f14, %f14, %f15;\n    add.f32 %f16, %f16, %f17;\n\
         \x20   add.f32 %f0, %f14, %f16;\n\n    mul.wide.u32 %rd14, %r1, 4;\n\
         \x20   add.u64 %rd14, %rd0, %rd14;\n    st.global.f32 [%rd14], %f0;\n\n\
         $L_x3_exit:\n    ret;\n}\n",
    );
    ptx
}

#[cfg(test)]
#[path = "iq3_xxs_ptx_tests.rs"]
mod iq3_xxs_ptx_tests;
