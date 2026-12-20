//! #9389 (Slice 3a-2): 1x128 activation group-absmax PTX kernel & launch plan.

/// Device pointer to row-major `[rows, cols]` f32 activations (4-byte aligned, non-null).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fp8ActSrcPtr(pub u64);

/// Device pointer to row-major `[rows, ceil(cols/128)]` f32 group-absmax output (4-byte aligned).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fp8ScaleOutPtr(pub u64);

/// CUDA grid dimensions `(k_blocks, rows, 1)` for `fp8_absmax_group128`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fp8Grid3(pub (u32, u32, u32));

/// CUDA thread-block dimensions `(128, 1, 1)` for `fp8_absmax_group128`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fp8Block3(pub (u32, u32, u32));

/// Validated launch plan for `fp8_absmax_group128`: `(src, out, cols, grid, block)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fp8AbsmaxGroup128Plan(
    pub Fp8ActSrcPtr,
    pub Fp8ScaleOutPtr,
    pub u32,
    pub Fp8Grid3,
    pub Fp8Block3,
);

impl Fp8AbsmaxGroup128Plan {
    /// Ordered kernel parameter pointers `[&mut out, &mut in, &mut cols]` matching PTX entry order.
    pub fn arg_ptrs(&mut self) -> [*mut std::ffi::c_void; 3] {
        [
            std::ptr::from_mut(&mut self.1 .0).cast(),
            std::ptr::from_mut(&mut self.0 .0).cast(),
            std::ptr::from_mut(&mut self.2).cast(),
        ]
    }
}

/// Validate device pointers & dimensions and build the `fp8_absmax_group128` launch plan.
pub fn build_fp8_absmax_group128_plan(
    s: Fp8ActSrcPtr,
    o: Fp8ScaleOutPtr,
    [rows, cols]: [u32; 2],
) -> Result<Fp8AbsmaxGroup128Plan, String> {
    if s.0 == 0
        || s.0 % 4 != 0
        || o.0 == 0
        || o.0 % 4 != 0
        || rows == 0
        || rows > 65_535
        || cols == 0
    {
        return Err(format!("fp8_absmax_group128: bad args {rows}x{cols}"));
    }
    let (grid, block) = (
        Fp8Grid3((cols.div_ceil(128), rows, 1)),
        Fp8Block3((128, 1, 1)),
    );
    Ok(Fp8AbsmaxGroup128Plan(s, o, cols, grid, block))
}

/// PTX 7.5 kernel computing NaN-propagating per-`(row, k_block)` absmax over 128-wide K groups.
pub const FP8_ABSMAX_GROUP128_PTX: &str = ".version 7.5\n.target sm_75\n.address_size 64\n\
.visible .entry fp8_absmax_group128(.param .u64 param_out, .param .u64 param_in, .param .u32 param_cols) {\n\
.reg .u64 %rd<5>; .reg .u32 %r<10>; .reg .f32 %f<2>; .reg .pred %p<2>; .shared .align 4 .b32 sdata[128];\n\
ld.param.u64 %rd0, [param_out]; ld.param.u64 %rd1, [param_in]; ld.param.u32 %r0, [param_cols];\n\
mov.u32 %r1, %tid.x; mov.u32 %r2, %ctaid.x; mov.u32 %r3, %ctaid.y; mov.u32 %r4, %nctaid.x;\n\
mad.lo.u32 %r5, %r2, 128, %r1; mov.f32 %f0, 0f00000000; setp.ge.u32 %p0, %r5, %r0; @%p0 bra L_S;\n\
mul.wide.u32 %rd2, %r3, %r0; cvt.u64.u32 %rd3, %r5; add.u64 %rd2, %rd2, %rd3; shl.b64 %rd2, %rd2, 2; add.u64 %rd2, %rd1, %rd2; ld.global.f32 %f0, [%rd2]; abs.f32 %f0, %f0;\n\
L_S: mov.u32 %r6, sdata; shl.b32 %r7, %r1, 2; add.u32 %r7, %r6, %r7; st.shared.f32 [%r7], %f0; bar.sync 0; mov.u32 %r8, 64;\n\
L_T: setp.ge.u32 %p1, %r1, %r8; @%p1 bra L_K; add.u32 %r9, %r1, %r8; shl.b32 %r9, %r9, 2; add.u32 %r9, %r6, %r9; ld.shared.f32 %f1, [%r9]; setp.nan.f32 %p1, %f0, %f1; max.f32 %f0, %f0, %f1; @%p1 mov.f32 %f0, 0f7FC00000; st.shared.f32 [%r7], %f0;\n\
L_K: bar.sync 0; shr.u32 %r8, %r8, 1; setp.ne.u32 %p1, %r8, 0; @%p1 bra L_T; setp.ne.u32 %p0, %r1, 0; @%p0 bra L_E;\n\
mul.wide.u32 %rd4, %r3, %r4; cvt.u64.u32 %rd3, %r2; add.u64 %rd4, %rd4, %rd3; shl.b64 %rd4, %rd4, 2; add.u64 %rd4, %rd0, %rd4; st.global.f32 [%rd4], %f0;\n\
L_E: ret;\n}";

#[cfg(test)]
#[path = "fp8_absmax_group128_tests.rs"]
mod tests;
