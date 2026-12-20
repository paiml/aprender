//! Pure-CPU PTX emitter and launch-plan builder for 4-warp coalesced `IQ3_XXS` CUDA GEMV.
//!
//! Unconditional (non-`cuda`-gated) so default PR gates (`cargo test -p aprender-serve --lib`)
//! verify pointer validation, launch grid/arg packing, emitted PTX, and 4-warp stride math.

use std::fmt::Write as _;

/// Threads per block (4 warps) for `iq3_xxs_gemv_warp_reduce`.
pub const IQ3_XXS_GEMV_BLOCK_THREADS: u32 = 128;

fn check_ptr(name: &str, ptr: u64, align: u64) -> Result<(), String> {
    if ptr == 0 || !ptr.is_multiple_of(align) {
        return Err(format!(
            "iq3_xxs_gemv_into: {name} 0x{ptr:x} null or not {align}B aligned"
        ));
    }
    Ok(())
}

/// Named launch arguments for `iq3_xxs_gemv_warp_reduce` in PTX `.param` order
/// (`y_ptr`, `w_ptr`, `x_ptr`, `k_dim`, `n_dim`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Iq3XxsGemvLaunchParams {
    /// Device pointer to output `f32` vector `y` (4B aligned, non-null).
    pub y_ptr: u64,
    /// Device pointer to row-major `IQ3_XXS` weights (2B aligned, non-null).
    pub w_ptr: u64,
    /// Device pointer to input `f32` vector `x` (16B aligned, non-null).
    pub x_ptr: u64,
    /// Input dimension `K`.
    pub k: u32,
    /// Output dimension `N`.
    pub n: u32,
}

impl Iq3XxsGemvLaunchParams {
    /// Validate pointers and build `(cache_key, (grid_x, block_x), [y, w, x, k, n])`.
    pub fn build_launch(&self) -> Result<(String, (u32, u32), [u64; 5]), String> {
        check_ptr("w_ptr", self.w_ptr, 2)?;
        check_ptr("x_ptr", self.x_ptr, 16)?;
        check_ptr("y_ptr", self.y_ptr, 4)?;
        let args = [
            self.y_ptr,
            self.w_ptr,
            self.x_ptr,
            u64::from(self.k),
            u64::from(self.n),
        ];
        let key = format!("iq3_xxs_gemv_{}_{}", self.k, self.n);
        Ok((key, (self.n, IQ3_XXS_GEMV_BLOCK_THREADS), args))
    }

    /// Map packed `[y_ptr, w_ptr, x_ptr, k, n]` storage to `launch_kernel` parameter pointers.
    pub fn arg_ptrs(args: &mut [u64; 5]) -> [*mut std::ffi::c_void; 5] {
        let [y, w, x, k, n] = args;
        [y, w, x, k, n].map(|v| std::ptr::from_mut(v).cast())
    }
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
         .visible .entry iq3_xxs_gemv_warp_reduce(\n\
         \x20   .param .u64 y_ptr,\n    .param .u64 w_ptr,\n    .param .u64 x_ptr,\n\
         \x20   .param .u32 k_dim,\n    .param .u32 n_dim\n)\n{{\n\
         \x20   .shared .align 4 .u32 s_grid[256];\n    .shared .align 4 .u8 s_ksigns[128];\n\
         \x20   .shared .align 4 .f32 s_warp[4];\n    .reg .u32 %r<34>;\n    .reg .u64 %rd<18>;\n\
         \x20   .reg .f32 %f<20>;\n    .reg .b16 %h<2>;\n    .reg .pred %p<12>;\n\n\
         \x20   mov.u32 %r0, %tid.x;\n    mov.u32 %r1, %ctaid.x;\n\
         \x20   ld.param.u32 %r2, [n_dim];\n    ld.param.u32 %r3, [k_dim];\n\
         \x20   ld.param.u64 %rd0, [y_ptr];\n    ld.param.u64 %rd1, [w_ptr];\n\
         \x20   ld.param.u64 %rd2, [x_ptr];\n\n    setp.ge.u32 %p0, %r1, %r2;\n\
         \x20   @%p0 bra $L_x3_exit;\n\n    mov.u64 %rd10, s_grid;\n    mov.u64 %rd15, s_ksigns;\n\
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
        let _ = write!(
            ptx,
            "    mov.f32 %f{f}, 0f00000000;\n    add.u32 %r32, %r26, {off};\n\
             \x20   setp.lt.u32 %p3, %r32, %r3;\n    @!%p3 bra $L_x3_tx_{off};\n\
             \x20   mul.wide.u32 %rd12, %r32, 4;\n    add.u64 %rd12, %rd2, %rd12;\n\
             \x20   ld.global.f32 %f{f}, [%rd12];\n$L_x3_tx_{off}:\n"
        );
    }
    ptx.push_str("$L_x3_dot:\n    mov.f32 %f2, 0f00000000;\n");
    for j in 0..4u32 {
        let (sh, fl, fh, sj2) = (j * 8, 4 + j, 8 + j, j + 4);
        let _ = write!(
            ptx,
            "    shr.u32 %r32, %r22, {sh};\n    and.b32 %r32, %r32, 255;\n\
             \x20   cvt.rn.f32.u32 %f12, %r32;\n    shr.u32 %r33, %r25, {j};\n\
             \x20   and.b32 %r33, %r33, 1;\n    setp.ne.u32 %p4, %r33, 0;\n\
             \x20   @%p4 neg.f32 %f12, %f12;\n    fma.rn.f32 %f2, %f12, %f{fl}, %f2;\n\
             \x20   shr.u32 %r32, %r23, {sh};\n    and.b32 %r32, %r32, 255;\n\
             \x20   cvt.rn.f32.u32 %f13, %r32;\n    shr.u32 %r33, %r25, {sj2};\n\
             \x20   and.b32 %r33, %r33, 1;\n    setp.ne.u32 %p5, %r33, 0;\n\
             \x20   @%p5 neg.f32 %f13, %f13;\n    fma.rn.f32 %f2, %f13, %f{fh}, %f2;\n"
        );
    }
    ptx.push_str(
        "    fma.rn.f32 %f0, %f3, %f2, %f0;\n    add.u32 %r8, %r8, 4;\n\
         \x20   bra $L_x3_blk;\n\n$L_x3_blk_end:\n",
    );
    for s in [16u32, 8, 4, 2, 1] {
        let _ = write!(
            ptx,
            "    shfl.sync.down.b32 %f14, %f0, {s}, 31, 0xffffffff;\n    add.f32 %f0, %f0, %f14;\n"
        );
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
