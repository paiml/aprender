use super::*;
use crate::kernels::{
    Qwen4Q8_0Gemv2Ksplit4Kernel as ReExportKsplit4, Qwen4Q8_0Gemv4Kernel as ReExportGemv4,
};

#[test]
fn qwen4_q8_gemv_ksplit_and_gemv4_ptx_and_grid_contract() {
    let ks = ReExportKsplit4::new(8192, 260);
    assert_eq!(ks.name(), "qwen4_q8_0_gemv2_ksplit4");
    assert_eq!(ks.grid(), (260, 1, 1));
    assert_eq!(ks.block(), (128, 1, 1));
    assert_eq!(ks.shared_mem_bytes(), 32);
    let ps = ks.emit_ptx();
    assert_eq!(
        ps,
        EXPECTED_KSPLIT4_PTX.trim_start_matches('\n'),
        "Ksplit4 exact PTX mismatch"
    );

    let k4 = ReExportGemv4::new(2048, 257);
    assert_eq!(k4.name(), "qwen4_q8_0_gemv4_4warp");
    assert_eq!(k4.grid(), (65, 1, 1));
    assert_eq!(k4.block(), (128, 1, 1));
    let p4 = k4.emit_ptx();
    assert_eq!(
        p4,
        EXPECTED_GEMV4_PTX.trim_start_matches('\n'),
        "Gemv4 exact PTX mismatch"
    );
}

#[test]
fn qwen4_q8_gemv_ksplit_and_gemv4_exact_boundaries() {
    let ks_max = Qwen4Q8_0Gemv2Ksplit4Kernel::new(4_042_322_144, 1);
    assert_eq!(ks_max.grid(), (1, 1, 1));
    assert_eq!(ks_max.block(), (128, 1, 1));
    assert_eq!(ks_max.shared_mem_bytes(), 32);
    assert_eq!(
        Qwen4Q8_0Gemv2Ksplit4Kernel::new(32, 65536).grid(),
        (65536, 1, 1)
    );
    assert_eq!(
        Qwen4Q8_0Gemv2Ksplit4Kernel::new(32, 1_048_577).grid(),
        (1_048_577, 1, 1)
    );
    assert_eq!(
        Qwen4Q8_0Gemv2Ksplit4Kernel::new(32, u32::MAX).grid(),
        (u32::MAX, 1, 1)
    );

    let k4_max = Qwen4Q8_0Gemv4Kernel::new(4_042_322_144, 1);
    assert_eq!(k4_max.grid(), (1, 1, 1));
    assert_eq!(k4_max.block(), (128, 1, 1));
    assert_eq!(Qwen4Q8_0Gemv4Kernel::new(32, 4).grid(), (1, 1, 1));
    assert_eq!(Qwen4Q8_0Gemv4Kernel::new(32, 5).grid(), (2, 1, 1));
    assert_eq!(Qwen4Q8_0Gemv4Kernel::new(32, 262_145).grid(), (65537, 1, 1));
    assert_eq!(
        Qwen4Q8_0Gemv4Kernel::new(32, 4_194_308).grid(),
        (1_048_577, 1, 1)
    );
    assert_eq!(
        Qwen4Q8_0Gemv4Kernel::new(32, u32::MAX).grid(),
        (1_073_741_824, 1, 1)
    );
}

#[test]
#[should_panic(expected = "k must be a positive multiple of 32")]
fn ksplit4_rejects_zero_k() {
    let _ = Qwen4Q8_0Gemv2Ksplit4Kernel::new(0, 1);
}

#[test]
#[should_panic(expected = "k must be a positive multiple of 32")]
fn ksplit4_rejects_unaligned_k() {
    let _ = Qwen4Q8_0Gemv2Ksplit4Kernel::new(31, 1);
}

#[test]
#[should_panic(expected = "k row_bytes overflows u32")]
fn ksplit4_rejects_k_overflow() {
    let _ = Qwen4Q8_0Gemv2Ksplit4Kernel::new(4_042_322_176, 1);
}

#[test]
#[should_panic(expected = "n must be positive")]
fn ksplit4_rejects_zero_n() {
    let _ = Qwen4Q8_0Gemv2Ksplit4Kernel::new(32, 0);
}

#[test]
#[should_panic(expected = "k must be a positive multiple of 32")]
fn gemv4_rejects_zero_k() {
    let _ = Qwen4Q8_0Gemv4Kernel::new(0, 1);
}

#[test]
#[should_panic(expected = "k row_bytes overflows u32")]
fn gemv4_rejects_k_overflow() {
    let _ = Qwen4Q8_0Gemv4Kernel::new(4_042_322_176, 1);
}

#[test]
#[should_panic(expected = "n must be positive")]
fn gemv4_rejects_zero_n() {
    let _ = Qwen4Q8_0Gemv4Kernel::new(32, 0);
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA GPU"]
fn qwen4_q8_gemv_ksplit4_and_gemv4_gpu_parity() {
    use crate::driver::{CudaContext, CudaModule, CudaStream, GpuBuffer, LaunchConfig};
    use std::ffi::c_void;

    let ctx = CudaContext::new(0).expect("CUDA GPU required");
    let stream = CudaStream::new(&ctx).expect("stream");
    let (k, n) = (256usize, 65usize);
    let row_b = (k / 32) * 34;
    let mut w = vec![0u8; n * row_b];
    for r in 0..n {
        for b in 0..(k / 32) {
            let o = r * row_b + b * 34;
            w[o] = 0x00;
            w[o + 1] = 0x3C; // f16 1.0
            for i in 0..32 {
                w[o + 2 + i] = (((r + b + i) % 7) as i8 - 3) as u8;
            }
        }
    }
    let xs_h: [Vec<f32>; 4] = std::array::from_fn(|s| {
        (0..k)
            .map(|i| (((i + s * 3) % 11) as f32 - 5.0) * 0.05)
            .collect()
    });
    let mut cpu_ys = vec![vec![0.0f32; n]; 4];
    for s in 0..4 {
        for r in 0..n {
            let mut sum = 0.0f32;
            for b in 0..(k / 32) {
                let o = r * row_b + b * 34;
                for i in 0..32 {
                    sum += (w[o + 2 + i] as i8) as f32 * xs_h[s][b * 32 + i];
                }
            }
            cpu_ys[s][r] = sum;
        }
    }
    let dw = GpuBuffer::from_host(&ctx, &w).expect("w");
    let dxs: [GpuBuffer<f32>; 4] =
        std::array::from_fn(|s| GpuBuffer::from_host(&ctx, &xs_h[s]).expect("x"));
    let dys: [GpuBuffer<f32>; 4] =
        std::array::from_fn(|_| GpuBuffer::from_host(&ctx, &vec![0.0f32; n]).expect("y"));

    // Verify Ksplit4
    let ks = Qwen4Q8_0Gemv2Ksplit4Kernel::new(k as u32, n as u32);
    let mut mks = CudaModule::from_ptx(&ctx, &ks.emit_ptx()).expect("mks");
    let (mut pw, mut px0, mut px1, mut py0, mut py1, mut kd, mut nd) = (
        dw.as_ptr(),
        dxs[0].as_ptr(),
        dxs[1].as_ptr(),
        dys[0].as_ptr(),
        dys[1].as_ptr(),
        k as u32,
        n as u32,
    );
    let mut aks: [*mut c_void; 7] = [
        (&raw mut pw).cast(),
        (&raw mut px0).cast(),
        (&raw mut px1).cast(),
        (&raw mut py0).cast(),
        (&raw mut py1).cast(),
        (&raw mut kd).cast(),
        (&raw mut nd).cast(),
    ];
    unsafe {
        stream
            .launch_kernel(
                &mut mks,
                ks.name(),
                &LaunchConfig {
                    grid: ks.grid(),
                    block: ks.block(),
                    shared_mem: ks.shared_mem_bytes(),
                },
                &mut aks,
            )
            .expect("launch ks");
    }
    stream.synchronize().expect("sync ks");
    for s in 0..2 {
        let mut got = vec![0.0f32; n];
        dys[s].copy_to_host(&mut got).expect("d2h ks");
        let max_d = got
            .iter()
            .zip(&cpu_ys[s])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_d < 1e-3, "ksplit4 slot {s} drift {max_d}");
    }

    // Verify Gemv4
    let k4 = Qwen4Q8_0Gemv4Kernel::new(k as u32, n as u32);
    let mut mk4 = CudaModule::from_ptx(&ctx, &k4.emit_ptx()).expect("mk4");
    let (mut px2, mut px3, mut py2, mut py3) = (
        dxs[2].as_ptr(),
        dxs[3].as_ptr(),
        dys[2].as_ptr(),
        dys[3].as_ptr(),
    );
    let mut ak4: [*mut c_void; 11] = [
        (&raw mut pw).cast(),
        (&raw mut px0).cast(),
        (&raw mut px1).cast(),
        (&raw mut px2).cast(),
        (&raw mut px3).cast(),
        (&raw mut py0).cast(),
        (&raw mut py1).cast(),
        (&raw mut py2).cast(),
        (&raw mut py3).cast(),
        (&raw mut kd).cast(),
        (&raw mut nd).cast(),
    ];
    unsafe {
        stream
            .launch_kernel(
                &mut mk4,
                k4.name(),
                &LaunchConfig {
                    grid: k4.grid(),
                    block: k4.block(),
                    shared_mem: 0,
                },
                &mut ak4,
            )
            .expect("launch k4");
    }
    stream.synchronize().expect("sync k4");
    for s in 0..4 {
        let mut got = vec![0.0f32; n];
        dys[s].copy_to_host(&mut got).expect("d2h k4");
        let max_d = got
            .iter()
            .zip(&cpu_ys[s])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_d < 1e-3, "gemv4 slot {s} drift {max_d}");
    }
}
const EXPECTED_KSPLIT4_PTX: &str = r#"
// Generated by trueno-gpu
// Pure Rust PTX generation - no external dependencies

.version 8.0
.target sm_70
.address_size 64

.visible .entry qwen4_q8_0_gemv2_ksplit4(
    .param .u64 w_ptr,
    .param .u64 x0_ptr,
    .param .u64 x1_ptr,
    .param .u64 y0_ptr,
    .param .u64 y1_ptr,
    .param .u32 k_dim,
    .param .u32 n_dim
) {
    .reg .f32  %f<46>;
    .reg .f16  %h<1>;
    .reg .pred  %p<4>;
    .reg .u32  %r<45>;
    .reg .u64  %rd<19>;
    .reg .u16  %rh<2>;
    .shared .align 16 .b8 smem[32];

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %tid.x;
    shr.b32 %r2, %r1, 5;
    mov.u32 %r3, 31;
    and.b32 %r4, %r1, %r3;
    ld.param.u32 %r5, [n_dim];
    setp.ge.u32 %p0, %r0, %r5;
    @%p0 bra exit;
    ld.param.u32 %r6, [k_dim];
    ld.param.u64 %rd0, [w_ptr];
    ld.param.u64 %rd1, [x0_ptr];
    ld.param.u64 %rd2, [x1_ptr];
    ld.param.u64 %rd3, [y0_ptr];
    ld.param.u64 %rd4, [y1_ptr];
    shr.b32 %r7, %r6, 5;
    mov.u32 %r8, 34;
    mul.lo.u32 %r9, %r7, %r8;
    mul.wide.u32 %rd5, %r0, %r9;
    add.u64 %rd6, %rd0, %rd5;
    shr.b32 %r10, %r1, 3;
    mov.u32 %r11, 7;
    and.b32 %r12, %r1, %r11;
    shl.b32 %r13, %r12, 2;
    add.u32 %r14, %r13, 2;
    cvt.u64.u32 %rd7, %r14;
    mov.u64 %rd8, 2;
    mov.f32 %f0, 0F43000000;
    mov.f32 %f1, 0F00000000;
    mov.f32 %f2, 0F00000000;
    add.u32 %r15, %r10, 0;
blk_loop:
    setp.ge.u32 %p1, %r15, %r7;
    @%p1 bra blk_end;
    mul.wide.u32 %rd9, %r15, 34;
    add.u64 %rd10, %rd6, %rd9;
    ld.global.b16 %h0, [%rd10];
    cvt.f32.f16 %f3, %h0;
    add.u64 %rd11, %rd10, %rd7;
    add.u64 %rd12, %rd11, %rd8;
    ld.global.u16 %rh0, [%rd11];
    ld.global.u16 %rh1, [%rd12];
    cvt.u32.u16 %r16, %rh0;
    cvt.u32.u16 %r17, %rh1;
    add.u32 %r18, %r16, 128;
    mov.u32 %r19, 255;
    and.b32 %r20, %r18, %r19;
    shr.b32 %r21, %r16, 8;
    add.u32 %r22, %r21, 128;
    mov.u32 %r23, 255;
    and.b32 %r24, %r22, %r23;
    add.u32 %r25, %r17, 128;
    mov.u32 %r26, 255;
    and.b32 %r27, %r25, %r26;
    shr.b32 %r28, %r17, 8;
    add.u32 %r29, %r28, 128;
    mov.u32 %r30, 255;
    and.b32 %r31, %r29, %r30;
    cvt.rn.f32.u32 %f4, %r20;
    cvt.rn.f32.u32 %f5, %r24;
    cvt.rn.f32.u32 %f6, %r27;
    cvt.rn.f32.u32 %f7, %r31;
    sub.f32 %f8, %f4, %f0;
    sub.f32 %f9, %f5, %f0;
    sub.f32 %f10, %f6, %f0;
    sub.f32 %f11, %f7, %f0;
    shl.b32 %r32, %r15, 5;
    add.u32 %r33, %r32, %r13;
    mul.wide.u32 %rd13, %r33, 4;
    add.u64 %rd14, %rd1, %rd13;
    ld.global.v4.f32 {%f12, %f13, %f14, %f15}, [%rd14];
    mul.f32 %f16, %f8, %f12;
    fma.rn.f32 %f16, %f9, %f13, %f16;
    fma.rn.f32 %f16, %f10, %f14, %f16;
    fma.rn.f32 %f16, %f11, %f15, %f16;
    fma.rn.f32 %f1, %f16, %f3, %f1;
    add.u64 %rd15, %rd2, %rd13;
    ld.global.v4.f32 {%f17, %f18, %f19, %f20}, [%rd15];
    mul.f32 %f21, %f8, %f17;
    fma.rn.f32 %f21, %f9, %f18, %f21;
    fma.rn.f32 %f21, %f10, %f19, %f21;
    fma.rn.f32 %f21, %f11, %f20, %f21;
    fma.rn.f32 %f2, %f21, %f3, %f2;
    add.u32 %r15, %r15, 16;
    bra blk_loop;
blk_end:
    shfl.sync.down.b32 %f22, %f1, 16, 31, 4294967295;
    add.f32 %f1, %f1, %f22;
    shfl.sync.down.b32 %f23, %f2, 16, 31, 4294967295;
    add.f32 %f2, %f2, %f23;
    shfl.sync.down.b32 %f24, %f1, 8, 31, 4294967295;
    add.f32 %f1, %f1, %f24;
    shfl.sync.down.b32 %f25, %f2, 8, 31, 4294967295;
    add.f32 %f2, %f2, %f25;
    shfl.sync.down.b32 %f26, %f1, 4, 31, 4294967295;
    add.f32 %f1, %f1, %f26;
    shfl.sync.down.b32 %f27, %f2, 4, 31, 4294967295;
    add.f32 %f2, %f2, %f27;
    shfl.sync.down.b32 %f28, %f1, 2, 31, 4294967295;
    add.f32 %f1, %f1, %f28;
    shfl.sync.down.b32 %f29, %f2, 2, 31, 4294967295;
    add.f32 %f2, %f2, %f29;
    shfl.sync.down.b32 %f30, %f1, 1, 31, 4294967295;
    add.f32 %f1, %f1, %f30;
    shfl.sync.down.b32 %f31, %f2, 1, 31, 4294967295;
    add.f32 %f2, %f2, %f31;
    mov.u32 %r34, 1;
    setp.lt.u32 %p2, %r4, %r34;
    @!%p2 bra after_smem_st;
    shl.b32 %r35, %r2, 2;
    add.u32 %r36, %r35, 16;
    st.shared.f32 [%r35], %f1;
    st.shared.f32 [%r36], %f2;
after_smem_st:
    bar.sync 0;
    setp.lt.u32 %p3, %r1, %r34;
    @!%p3 bra exit;
    mov.u32 %r37, 0;
    ld.shared.f32 %f32, [%r37];
    mov.u32 %r38, 16;
    ld.shared.f32 %f33, [%r38];
    mov.u32 %r39, 4;
    ld.shared.f32 %f34, [%r39];
    mov.u32 %r40, 20;
    ld.shared.f32 %f35, [%r40];
    add.f32 %f36, %f32, %f34;
    add.f32 %f37, %f33, %f35;
    mov.u32 %r41, 8;
    ld.shared.f32 %f38, [%r41];
    mov.u32 %r42, 24;
    ld.shared.f32 %f39, [%r42];
    add.f32 %f40, %f36, %f38;
    add.f32 %f41, %f37, %f39;
    mov.u32 %r43, 12;
    ld.shared.f32 %f42, [%r43];
    mov.u32 %r44, 28;
    ld.shared.f32 %f43, [%r44];
    add.f32 %f44, %f40, %f42;
    add.f32 %f45, %f41, %f43;
    mul.wide.u32 %rd16, %r0, 4;
    add.u64 %rd17, %rd3, %rd16;
    st.global.f32 [%rd17], %f44;
    add.u64 %rd18, %rd4, %rd16;
    st.global.f32 [%rd18], %f45;
exit:
    ret;
}

"#;
const EXPECTED_GEMV4_PTX: &str = r#"
// Generated by trueno-gpu
// Pure Rust PTX generation - no external dependencies

.version 8.0
.target sm_70
.address_size 64

.visible .entry qwen4_q8_0_gemv4_4warp(
    .param .u64 w_ptr,
    .param .u64 x0_ptr,
    .param .u64 x1_ptr,
    .param .u64 x2_ptr,
    .param .u64 x3_ptr,
    .param .u64 y0_ptr,
    .param .u64 y1_ptr,
    .param .u64 y2_ptr,
    .param .u64 y3_ptr,
    .param .u32 k_dim,
    .param .u32 n_dim
) {
    .reg .f32  %f<54>;
    .reg .f16  %h<1>;
    .reg .pred  %p<3>;
    .reg .u32  %r<37>;
    .reg .u64  %rd<27>;
    .reg .u16  %rh<2>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %tid.x;
    shr.b32 %r2, %r1, 5;
    mov.u32 %r3, 31;
    and.b32 %r4, %r1, %r3;
    shl.b32 %r5, %r0, 2;
    add.u32 %r6, %r5, %r2;
    ld.param.u32 %r7, [n_dim];
    setp.ge.u32 %p0, %r6, %r7;
    @%p0 bra exit;
    ld.param.u32 %r8, [k_dim];
    ld.param.u64 %rd0, [w_ptr];
    ld.param.u64 %rd1, [x0_ptr];
    ld.param.u64 %rd2, [x1_ptr];
    ld.param.u64 %rd3, [x2_ptr];
    ld.param.u64 %rd4, [x3_ptr];
    ld.param.u64 %rd5, [y0_ptr];
    ld.param.u64 %rd6, [y1_ptr];
    ld.param.u64 %rd7, [y2_ptr];
    ld.param.u64 %rd8, [y3_ptr];
    shr.b32 %r9, %r8, 5;
    mov.u32 %r10, 34;
    mul.lo.u32 %r11, %r9, %r10;
    mul.wide.u32 %rd9, %r6, %r11;
    add.u64 %rd10, %rd0, %rd9;
    shr.b32 %r12, %r4, 3;
    mov.u32 %r13, 7;
    and.b32 %r14, %r4, %r13;
    shl.b32 %r15, %r14, 2;
    add.u32 %r16, %r15, 2;
    cvt.u64.u32 %rd11, %r16;
    mov.u64 %rd12, 2;
    mov.f32 %f0, 0F43000000;
    mov.f32 %f1, 0F00000000;
    mov.f32 %f2, 0F00000000;
    mov.f32 %f3, 0F00000000;
    mov.f32 %f4, 0F00000000;
    add.u32 %r17, %r12, 0;
blk_loop:
    setp.ge.u32 %p1, %r17, %r9;
    @%p1 bra blk_end;
    mul.wide.u32 %rd13, %r17, 34;
    add.u64 %rd14, %rd10, %rd13;
    ld.global.b16 %h0, [%rd14];
    cvt.f32.f16 %f5, %h0;
    add.u64 %rd15, %rd14, %rd11;
    add.u64 %rd16, %rd15, %rd12;
    ld.global.u16 %rh0, [%rd15];
    ld.global.u16 %rh1, [%rd16];
    cvt.u32.u16 %r18, %rh0;
    cvt.u32.u16 %r19, %rh1;
    add.u32 %r20, %r18, 128;
    mov.u32 %r21, 255;
    and.b32 %r22, %r20, %r21;
    shr.b32 %r23, %r18, 8;
    add.u32 %r24, %r23, 128;
    mov.u32 %r25, 255;
    and.b32 %r26, %r24, %r25;
    add.u32 %r27, %r19, 128;
    mov.u32 %r28, 255;
    and.b32 %r29, %r27, %r28;
    shr.b32 %r30, %r19, 8;
    add.u32 %r31, %r30, 128;
    mov.u32 %r32, 255;
    and.b32 %r33, %r31, %r32;
    cvt.rn.f32.u32 %f6, %r22;
    cvt.rn.f32.u32 %f7, %r26;
    cvt.rn.f32.u32 %f8, %r29;
    cvt.rn.f32.u32 %f9, %r33;
    sub.f32 %f10, %f6, %f0;
    sub.f32 %f11, %f7, %f0;
    sub.f32 %f12, %f8, %f0;
    sub.f32 %f13, %f9, %f0;
    shl.b32 %r34, %r17, 5;
    add.u32 %r35, %r34, %r15;
    mul.wide.u32 %rd17, %r35, 4;
    add.u64 %rd18, %rd1, %rd17;
    ld.global.v4.f32 {%f14, %f15, %f16, %f17}, [%rd18];
    mul.f32 %f18, %f10, %f14;
    fma.rn.f32 %f18, %f11, %f15, %f18;
    fma.rn.f32 %f18, %f12, %f16, %f18;
    fma.rn.f32 %f18, %f13, %f17, %f18;
    fma.rn.f32 %f1, %f18, %f5, %f1;
    add.u64 %rd19, %rd2, %rd17;
    ld.global.v4.f32 {%f19, %f20, %f21, %f22}, [%rd19];
    mul.f32 %f23, %f10, %f19;
    fma.rn.f32 %f23, %f11, %f20, %f23;
    fma.rn.f32 %f23, %f12, %f21, %f23;
    fma.rn.f32 %f23, %f13, %f22, %f23;
    fma.rn.f32 %f2, %f23, %f5, %f2;
    add.u64 %rd20, %rd3, %rd17;
    ld.global.v4.f32 {%f24, %f25, %f26, %f27}, [%rd20];
    mul.f32 %f28, %f10, %f24;
    fma.rn.f32 %f28, %f11, %f25, %f28;
    fma.rn.f32 %f28, %f12, %f26, %f28;
    fma.rn.f32 %f28, %f13, %f27, %f28;
    fma.rn.f32 %f3, %f28, %f5, %f3;
    add.u64 %rd21, %rd4, %rd17;
    ld.global.v4.f32 {%f29, %f30, %f31, %f32}, [%rd21];
    mul.f32 %f33, %f10, %f29;
    fma.rn.f32 %f33, %f11, %f30, %f33;
    fma.rn.f32 %f33, %f12, %f31, %f33;
    fma.rn.f32 %f33, %f13, %f32, %f33;
    fma.rn.f32 %f4, %f33, %f5, %f4;
    add.u32 %r17, %r17, 4;
    bra blk_loop;
blk_end:
    shfl.sync.down.b32 %f34, %f1, 16, 31, 4294967295;
    add.f32 %f1, %f1, %f34;
    shfl.sync.down.b32 %f35, %f2, 16, 31, 4294967295;
    add.f32 %f2, %f2, %f35;
    shfl.sync.down.b32 %f36, %f3, 16, 31, 4294967295;
    add.f32 %f3, %f3, %f36;
    shfl.sync.down.b32 %f37, %f4, 16, 31, 4294967295;
    add.f32 %f4, %f4, %f37;
    shfl.sync.down.b32 %f38, %f1, 8, 31, 4294967295;
    add.f32 %f1, %f1, %f38;
    shfl.sync.down.b32 %f39, %f2, 8, 31, 4294967295;
    add.f32 %f2, %f2, %f39;
    shfl.sync.down.b32 %f40, %f3, 8, 31, 4294967295;
    add.f32 %f3, %f3, %f40;
    shfl.sync.down.b32 %f41, %f4, 8, 31, 4294967295;
    add.f32 %f4, %f4, %f41;
    shfl.sync.down.b32 %f42, %f1, 4, 31, 4294967295;
    add.f32 %f1, %f1, %f42;
    shfl.sync.down.b32 %f43, %f2, 4, 31, 4294967295;
    add.f32 %f2, %f2, %f43;
    shfl.sync.down.b32 %f44, %f3, 4, 31, 4294967295;
    add.f32 %f3, %f3, %f44;
    shfl.sync.down.b32 %f45, %f4, 4, 31, 4294967295;
    add.f32 %f4, %f4, %f45;
    shfl.sync.down.b32 %f46, %f1, 2, 31, 4294967295;
    add.f32 %f1, %f1, %f46;
    shfl.sync.down.b32 %f47, %f2, 2, 31, 4294967295;
    add.f32 %f2, %f2, %f47;
    shfl.sync.down.b32 %f48, %f3, 2, 31, 4294967295;
    add.f32 %f3, %f3, %f48;
    shfl.sync.down.b32 %f49, %f4, 2, 31, 4294967295;
    add.f32 %f4, %f4, %f49;
    shfl.sync.down.b32 %f50, %f1, 1, 31, 4294967295;
    add.f32 %f1, %f1, %f50;
    shfl.sync.down.b32 %f51, %f2, 1, 31, 4294967295;
    add.f32 %f2, %f2, %f51;
    shfl.sync.down.b32 %f52, %f3, 1, 31, 4294967295;
    add.f32 %f3, %f3, %f52;
    shfl.sync.down.b32 %f53, %f4, 1, 31, 4294967295;
    add.f32 %f4, %f4, %f53;
    mov.u32 %r36, 1;
    setp.lt.u32 %p2, %r4, %r36;
    @!%p2 bra exit;
    mul.wide.u32 %rd22, %r6, 4;
    add.u64 %rd23, %rd5, %rd22;
    st.global.f32 [%rd23], %f1;
    add.u64 %rd24, %rd6, %rd22;
    st.global.f32 [%rd24], %f2;
    add.u64 %rd25, %rd7, %rd22;
    st.global.f32 [%rd25], %f3;
    add.u64 %rd26, %rd8, %rd22;
    st.global.f32 [%rd26], %f4;
exit:
    ret;
}

"#;
