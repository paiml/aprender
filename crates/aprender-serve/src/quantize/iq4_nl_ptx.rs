//! Pure-CPU PTX emitter and type-safe launch-plan builder for 4-warp `IQ4_NL` CUDA GEMV.
//! Unconditional (non-`cuda`) so default PR gates verify validation, launch plan, and PTX.

/// Threads per block (4 warps) for `iq4_nl_gemv_warp_reduce`.
pub const IQ4_NL_GEMV_BLOCK_THREADS: u32 = 128;

/// Distinct newtype for CUDA grid dimensions `(n, 1, 1)`.
#[rustfmt::skip]
#[derive(Debug, Clone, Copy, PartialEq, Eq)] pub struct Iq4NlGrid(pub (u32, u32, u32));
/// Distinct newtype for CUDA block dimensions `(128, 1, 1)`.
#[rustfmt::skip]
#[derive(Debug, Clone, Copy, PartialEq, Eq)] pub struct Iq4NlBlock(pub (u32, u32, u32));

/// Named launch request for `iq4_nl_gemv_warp_reduce`.
#[rustfmt::skip]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Iq4NlLaunchRequest {
    #[doc = "Weight device pointer (`w_ptr`, 2B aligned)."] pub weight_ptr: u64,
    #[doc = "Input `f32` device pointer (`x_ptr`, 4B aligned)."] pub input_ptr: u64,
    #[doc = "Output `f32` device pointer (`y_ptr`, 4B aligned)."] pub output_ptr: u64,
    #[doc = "Output dimension `N` (grid X)."] pub n: u32,
    #[doc = "Input dimension `K`."] pub k: u32,
}

#[rustfmt::skip]
fn check_ptr(name: &str, ptr: u64, align: u64) -> Result<(), String> {
    if ptr == 0 || !ptr.is_multiple_of(align) {
        return Err(format!("iq4_nl_gemv_into: {name} 0x{ptr:x} null or not {align}B aligned"));
    }
    Ok(())
}

/// Validated launch plan for `iq4_nl_gemv_warp_reduce` (`y_ptr, w_ptr, x_ptr, k_dim, n_dim`).
#[rustfmt::skip]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Iq4NlLaunchPlan {
    #[doc = "Module cache key."] pub cache_key: String,
    #[doc = "Typed CUDA grid `(n, 1, 1)`."] pub grid: Iq4NlGrid,
    #[doc = "Typed CUDA 4-warp block `(128, 1, 1)`."] pub block: Iq4NlBlock,
    #[doc = "Dynamic shared memory bytes (`0`)."] pub shared_mem: u32,
    #[doc = "Ordered args `[y, w, x, k, n]`."] pub args: [u64; 5],
}

impl Iq4NlLaunchPlan {
    /// Map packed `[y_ptr, w_ptr, x_ptr, k, n]` storage to `launch_kernel` parameter pointers.
    #[rustfmt::skip]
    pub fn arg_ptrs(&mut self) -> [*mut std::ffi::c_void; 5] {
        let [y, w, x, k, n] = &mut self.args;
        [y, w, x, k, n].map(|v| std::ptr::from_mut(v).cast())
    }
    /// Build `LaunchConfig` from distinct `Iq4NlGrid` / `Iq4NlBlock` newtypes and `shared_mem`.
    #[cfg(feature = "cuda")]
    #[rustfmt::skip]
    pub fn launch_config(&self) -> trueno_gpu::driver::LaunchConfig {
        trueno_gpu::driver::LaunchConfig { grid: self.grid.0, block: self.block.0, shared_mem: self.shared_mem }
    }
}

/// Validate named launch inputs and build the complete `Iq4NlLaunchPlan`.
#[rustfmt::skip]
pub fn build_iq4_nl_launch(req: Iq4NlLaunchRequest) -> Result<Iq4NlLaunchPlan, String> {
    check_ptr("w_ptr", req.weight_ptr, 2)?;
    check_ptr("x_ptr", req.input_ptr, 4)?;
    check_ptr("y_ptr", req.output_ptr, 4)?;
    let (grid, block, shared_mem) = (Iq4NlGrid((req.n, 1, 1)), Iq4NlBlock((IQ4_NL_GEMV_BLOCK_THREADS, 1, 1)), 0);
    let args = [req.output_ptr, req.weight_ptr, req.input_ptr, u64::from(req.k), u64::from(req.n)];
    Ok(Iq4NlLaunchPlan { cache_key: format!("iq4_nl_gemv_{}_{}", req.k, req.n), grid, block, shared_mem, args })
}

/// #3869: IQ4_NL (GGML type 20) GEMV, row-major (4-warp shared-LUT `s_lut[16]` PTX).
pub fn generate_iq4_nl_gemv_ptx() -> String {
    String::from(
        "\n.version 7.5\n.target sm_70\n.address_size 64\n\n\
         // The 16 non-linear IQ4_NL levels: quantize::iq_grids::KVALUES_IQ4NL.\n\
         .global .align 4 .s32 kvalues_iq4nl_b[16] = {-127, -104, -83, -65, -49, -35, -22, -10, \
         1, 13, 25, 38, 53, 69, 89, 113};\n\n\
         .visible .entry iq4_nl_gemv_warp_reduce(\n    .param .u64 y_ptr,\n    .param .u64 w_ptr,\n\
         \x20   .param .u64 x_ptr,\n    .param .u32 k_dim,\n    .param .u32 n_dim\n)\n{\n\
         \x20   .shared .align 4 .f32 s_lut[16];\n    .shared .align 4 .f32 s_warp[4];\n\
         \x20   .reg .u32 %r<32>;\n    .reg .u64 %rd<16>;\n    .reg .f32 %f<18>;\n\
         \x20   .reg .b16 %h<2>;\n    .reg .pred %p<8>;\n\n    mov.u32 %r0, %tid.x;\n\
         \x20   mov.u32 %r1, %ctaid.x;\n    ld.param.u32 %r2, [n_dim];\n\
         \x20   ld.param.u32 %r3, [k_dim];\n    ld.param.u64 %rd0, [y_ptr];\n\
         \x20   ld.param.u64 %rd1, [w_ptr];\n    ld.param.u64 %rd2, [x_ptr];\n\n\
         \x20   setp.ge.u32 %p0, %r1, %r2;\n    @%p0 bra $L_nl_exit;\n\n\
         \x20   mov.u64 %rd10, s_lut;\n    setp.lt.u32 %p1, %r0, 16;\n\
         \x20   @!%p1 bra $L_nl_lut_done;\n    mov.u64 %rd11, kvalues_iq4nl_b;\n\
         \x20   mul.wide.u32 %rd12, %r0, 4;\n    add.u64 %rd11, %rd11, %rd12;\n\
         \x20   add.u64 %rd13, %rd10, %rd12;\n    ld.global.s32 %r21, [%rd11];\n\
         \x20   cvt.rn.f32.s32 %f4, %r21;\n    st.shared.f32 [%rd13], %f4;\n\
         $L_nl_lut_done:\n    bar.sync 0;\n\n    mov.f32 %f0, 0f00000000;\n\
         \x20   add.u32 %r4, %r3, 31;\n    shr.u32 %r4, %r4, 5;\n    mul.lo.u32 %r5, %r4, 18;\n\
         \x20   mul.wide.u32 %rd3, %r1, %r5;\n    add.u64 %rd3, %rd1, %rd3;\n\n\
         \x20   shr.u32 %r29, %r0, 5;\n    and.b32 %r30, %r0, 31;\n    and.b32 %r7, %r30, 15;\n\
         \x20   shr.u32 %r6, %r30, 4;\n    shl.b32 %r19, %r6, 2;\n    mov.u32 %r8, %r29;\n\n\
         $L_nl_blk:\n    setp.ge.u32 %p2, %r8, %r4;\n    @%p2 bra $L_nl_blk_end;\n\n\
         \x20   mul.wide.u32 %rd4, %r8, 18;\n    add.u64 %rd4, %rd3, %rd4;\n\
         \x20   ld.global.b16 %h0, [%rd4];\n    cvt.f32.f16 %f1, %h0;\n\
         \x20   cvt.u64.u32 %rd7, %r7;\n    add.u64 %rd7, %rd4, %rd7;\n\
         \x20   add.u64 %rd7, %rd7, 2;\n    ld.global.u8 %r18, [%rd7];\n\
         \x20   shr.u32 %r20, %r18, %r19;\n    and.b32 %r20, %r20, 15;\n\
         \x20   mul.wide.u32 %rd8, %r20, 4;\n    add.u64 %rd8, %rd10, %rd8;\n\
         \x20   ld.shared.f32 %f4, [%rd8];\n    mul.f32 %f5, %f1, %f4;\n\
         \x20   shl.b32 %r22, %r8, 5;\n    add.u32 %r22, %r22, %r30;\n\
         \x20   setp.ge.u32 %p3, %r22, %r3;\n    @%p3 bra $L_nl_skip;\n\
         \x20   mul.wide.u32 %rd9, %r22, 4;\n    add.u64 %rd9, %rd2, %rd9;\n\
         \x20   ld.global.f32 %f6, [%rd9];\n    fma.rn.f32 %f0, %f5, %f6, %f0;\n\
         $L_nl_skip:\n    add.u32 %r8, %r8, 4;\n    bra $L_nl_blk;\n\n\
         $L_nl_blk_end:\n    shfl.sync.down.b32 %f10, %f0, 16, 31, 0xffffffff;\n\
         \x20   add.f32 %f0, %f0, %f10;\n    shfl.sync.down.b32 %f11, %f0, 8, 31, 0xffffffff;\n\
         \x20   add.f32 %f0, %f0, %f11;\n    shfl.sync.down.b32 %f12, %f0, 4, 31, 0xffffffff;\n\
         \x20   add.f32 %f0, %f0, %f12;\n    shfl.sync.down.b32 %f13, %f0, 2, 31, 0xffffffff;\n\
         \x20   add.f32 %f0, %f0, %f13;\n    shfl.sync.down.b32 %f14, %f0, 1, 31, 0xffffffff;\n\
         \x20   add.f32 %f0, %f0, %f14;\n\n    setp.eq.u32 %p4, %r30, 0;\n\
         \x20   @!%p4 bra $L_nl_wr_done;\n    mov.u64 %rd11, s_warp;\n\
         \x20   mul.wide.u32 %rd12, %r29, 4;\n    add.u64 %rd11, %rd11, %rd12;\n\
         \x20   st.shared.f32 [%rd11], %f0;\n$L_nl_wr_done:\n    bar.sync 0;\n\n\
         \x20   setp.ne.u32 %p5, %r0, 0;\n    @%p5 bra $L_nl_exit;\n\
         \x20   mov.u64 %rd11, s_warp;\n    ld.shared.f32 %f14, [%rd11];\n\
         \x20   ld.shared.f32 %f15, [%rd11+4];\n    ld.shared.f32 %f16, [%rd11+8];\n\
         \x20   ld.shared.f32 %f17, [%rd11+12];\n    add.f32 %f14, %f14, %f15;\n\
         \x20   add.f32 %f16, %f16, %f17;\n    add.f32 %f0, %f14, %f16;\n\n\
         \x20   mul.wide.u32 %rd14, %r1, 4;\n    add.u64 %rd14, %rd0, %rd14;\n\
         \x20   st.global.f32 [%rd14], %f0;\n\n$L_nl_exit:\n    ret;\n}\n",
    )
}

#[cfg(test)]
#[path = "iq4_nl_ptx_tests.rs"]
mod iq4_nl_ptx_tests;
