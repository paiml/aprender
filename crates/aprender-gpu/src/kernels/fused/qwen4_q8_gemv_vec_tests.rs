use super::*;
use crate::kernels::{
    Qwen4Q8_0Gemv1Kernel as ReExportGemv1, Qwen4Q8_0Gemv2Kernel as ReExportGemv2,
    Qwen4Q8_0Gemv2SmallNKernel as ReExportSmallN,
};

#[test]
fn qwen4_q8_gemv_vec_ptx_and_grid_contract() {
    let k1 = ReExportGemv1::new(2048, 257);
    assert_eq!(k1.name(), "qwen4_q8_0_gemv1_4warp");
    assert_eq!(k1.grid(), (65, 1, 1));
    assert_eq!(k1.block(), (128, 1, 1));
    let p1 = k1.emit_ptx();
    assert!(p1.contains(".entry qwen4_q8_0_gemv1_4warp"));
    // Pin 4-warp row indexing (shr 5, shl 2), OOB guard, unpack 0xFF/128, stride-4 block loop, 5 warp shuffles, lane-0 store
    assert!(
        p1.contains("shr.b32") && p1.contains(", 5;"),
        "Gemv1 must use 4-warp shr 5"
    );
    assert!(
        p1.contains("shl.b32") && p1.contains(", 2;"),
        "Gemv1 must use 4-warp shl 2"
    );
    assert!(
        p1.contains("setp.ge.u32") && p1.contains("bra exit;"),
        "OOB guard missing"
    );
    assert!(
        p1.contains("and.b32") && p1.contains("255;"),
        "0xFF byte mask missing"
    );
    assert!(
        p1.contains("add.u32") && p1.contains(", 2;"),
        "qs_off +2 missing"
    );
    assert!(
        p1.contains("add.u32") && p1.contains(", 4;"),
        "block stride +4 missing"
    );
    for off in [16, 8, 4, 2, 1] {
        assert!(
            p1.contains(&format!("shfl.sync.down.b32")) && p1.contains(&format!(", {off},")),
            "shuffle {off} missing"
        );
    }
    assert!(
        p1.contains("setp.lt.u32") && p1.contains("st.global.f32"),
        "lane-0 store missing"
    );

    let k2 = ReExportGemv2::new(2048, 257);
    assert_eq!(k2.name(), "qwen4_q8_0_gemv2_4warp");
    assert_eq!(k2.grid(), (65, 1, 1));
    assert_eq!(k2.block(), (128, 1, 1));
    let p2 = k2.emit_ptx();
    assert!(p2.contains(".entry qwen4_q8_0_gemv2_4warp"));
    assert!(p2.contains("y0_ptr") && p2.contains("y1_ptr"));
    assert!(
        p2.contains("shr.b32") && p2.contains(", 5;"),
        "Gemv2 must use 4-warp"
    );
    assert_eq!(
        p2.matches("st.global.f32").count(),
        2,
        "Gemv2 must emit exactly 2 stores (y0, y1)"
    );
    assert_eq!(
        p2.matches("shfl.sync.down.b32").count(),
        10,
        "Gemv2 must emit 10 shuffles (5 per acc)"
    );

    let ks = ReExportSmallN::new(8192, 260);
    assert_eq!(ks.name(), "qwen4_q8_0_gemv2_1warp");
    assert_eq!(ks.grid(), (260, 1, 1));
    assert_eq!(ks.block(), (32, 1, 1));
    let ps = ks.emit_ptx();
    assert!(ps.contains(".entry qwen4_q8_0_gemv2_1warp"));
    assert_eq!(
        p1.matches(", 5;").count(),
        3,
        "Gemv1 4-warp needs tid>>5 + k_dim>>5 + blk<<5"
    );
    assert_eq!(
        p2.matches(", 5;").count(),
        3,
        "Gemv2 4-warp needs tid>>5 + k_dim>>5 + blk<<5"
    );
    assert_eq!(
        ps.matches(", 5;").count(),
        2,
        "SmallN 1-warp has k_dim>>5 + blk<<5 (no tid>>5)"
    );
    assert_eq!(
        ps.matches("st.global.f32").count(),
        2,
        "SmallN must emit 2 stores (y0, y1)"
    );
    assert_eq!(p1, EXPECTED_GEMV1_PTX, "Gemv1 exact PTX mismatch");
    assert_eq!(p2, EXPECTED_GEMV2_PTX, "Gemv2 exact PTX mismatch");
    assert_eq!(ps, EXPECTED_SMALLN_PTX, "SmallN exact PTX mismatch");
}

#[test]
fn q8_gemv_accepts_exact_max_k_boundary() {
    let k = Qwen4Q8_0Gemv1Kernel::new(4_042_322_144, 1);
    assert_eq!(k.grid(), (1, 1, 1));
    assert_eq!(k.block(), (128, 1, 1));
    assert_eq!(Qwen4Q8_0Gemv1Kernel::new(32, 1).grid(), (1, 1, 1));
    assert_eq!(Qwen4Q8_0Gemv2Kernel::new(32, 1).grid(), (1, 1, 1));
    assert_eq!(Qwen4Q8_0Gemv2SmallNKernel::new(32, 1).grid(), (1, 1, 1));
    // Kill .min(C) grid cap and (n+3)/4 wrap mutants on all 3 kernels
    assert_eq!(
        Qwen4Q8_0Gemv2SmallNKernel::new(32, 65536).grid(),
        (65536, 1, 1)
    );
    assert_eq!(
        Qwen4Q8_0Gemv2SmallNKernel::new(32, 1_048_577).grid(),
        (1_048_577, 1, 1)
    );
    assert_eq!(
        Qwen4Q8_0Gemv2SmallNKernel::new(32, u32::MAX).grid(),
        (u32::MAX, 1, 1)
    );
    assert_eq!(Qwen4Q8_0Gemv1Kernel::new(32, 262_145).grid(), (65537, 1, 1));
    assert_eq!(
        Qwen4Q8_0Gemv1Kernel::new(32, 4_194_308).grid(),
        (1_048_577, 1, 1)
    );
    assert_eq!(
        Qwen4Q8_0Gemv1Kernel::new(32, u32::MAX).grid(),
        (1_073_741_824, 1, 1)
    );
    assert_eq!(Qwen4Q8_0Gemv2Kernel::new(32, 262_145).grid(), (65537, 1, 1));
    assert_eq!(
        Qwen4Q8_0Gemv2Kernel::new(32, 4_194_308).grid(),
        (1_048_577, 1, 1)
    );
    assert_eq!(
        Qwen4Q8_0Gemv2Kernel::new(32, u32::MAX).grid(),
        (1_073_741_824, 1, 1)
    );
}

#[test]
#[should_panic(expected = "k must be a positive multiple of 32")]
fn q8_gemv1_refuses_zero_k() {
    let _ = Qwen4Q8_0Gemv1Kernel::new(0, 16);
}

#[test]
#[should_panic(expected = "k must be a positive multiple of 32")]
fn q8_gemv1_refuses_non_multiple_of_32() {
    let _ = Qwen4Q8_0Gemv1Kernel::new(48, 16);
}

#[test]
#[should_panic(expected = "n must be positive")]
fn q8_gemv2_refuses_zero_n() {
    let _ = Qwen4Q8_0Gemv2Kernel::new(64, 0);
}

#[test]
#[should_panic(expected = "k row_bytes overflows u32")]
fn q8_gemv_small_n_refuses_row_bytes_overflow() {
    let _ = Qwen4Q8_0Gemv2SmallNKernel::new(4_042_322_176, 1);
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA GPU"]
fn qwen4_q8_gemv_vec_matches_cpu_reference() {
    use crate::driver::{CudaContext, CudaModule, CudaStream, GpuBuffer, LaunchConfig};
    use std::ffi::c_void;

    let ctx = CudaContext::new(0).expect("CUDA GPU required");
    let stream = CudaStream::new(&ctx).expect("stream");
    let (k, n) = (160usize, 17usize);
    let n_blk = (n * k) / 32;
    let mut w_b = Vec::with_capacity(n_blk * 34);
    let mut w_f = Vec::with_capacity(n * k);
    for b in 0..n_blk {
        w_b.extend_from_slice(&0x3800u16.to_le_bytes()); // f16 0.5
        for i in 0..32 {
            let q = match (b + i) % 4 {
                0 => -128i8,
                1 => -1i8,
                2 => 0i8,
                _ => 127i8,
            };
            w_b.push(q as u8);
            w_f.push(f32::from(q) * 0.5);
        }
    }
    let x0: Vec<f32> = (0..k).map(|i| ((i % 11) as f32 - 5.0) * 0.1).collect();
    let x1: Vec<f32> = (0..k).map(|i| ((i % 7) as f32 - 3.0) * 0.15).collect();
    let ref0: Vec<f32> = (0..n)
        .map(|r| (0..k).map(|c| w_f[r * k + c] * x0[c]).sum())
        .collect();
    let ref1: Vec<f32> = (0..n)
        .map(|r| (0..k).map(|c| w_f[r * k + c] * x1[c]).sum())
        .collect();

    let dw = GpuBuffer::from_host_device(&ctx, &w_b).unwrap();
    let dx0 = GpuBuffer::from_host_device(&ctx, &x0).unwrap();
    let dx1 = GpuBuffer::from_host_device(&ctx, &x1).unwrap();
    let dy1_b1 = GpuBuffer::<f32>::new_device(&ctx, n).unwrap();
    let dy0_b2 = GpuBuffer::<f32>::new_device(&ctx, n).unwrap();
    let dy1_b2 = GpuBuffer::<f32>::new_device(&ctx, n).unwrap();
    let dy0_s = GpuBuffer::<f32>::new_device(&ctx, n).unwrap();
    let dy1_s = GpuBuffer::<f32>::new_device(&ctx, n).unwrap();
    let (mut pw, mut px0, mut px1, mut kd, mut nd) =
        (dw.as_ptr(), dx0.as_ptr(), dx1.as_ptr(), k as u32, n as u32);

    // 1. B=1 4-warp
    let k1 = Qwen4Q8_0Gemv1Kernel::new(k as u32, n as u32);
    let mut m1 = CudaModule::from_ptx(&ctx, &k1.emit_ptx()).unwrap();
    let mut py_b1 = dy1_b1.as_ptr();
    let mut a1: [*mut c_void; 5] = [
        (&mut pw as *mut u64).cast(),
        (&mut px0 as *mut u64).cast(),
        (&mut py_b1 as *mut u64).cast(),
        (&mut kd as *mut u32).cast(),
        (&mut nd as *mut u32).cast(),
    ];
    unsafe {
        stream
            .launch_kernel(
                &mut m1,
                k1.name(),
                &LaunchConfig {
                    grid: k1.grid(),
                    block: k1.block(),
                    shared_mem: 0,
                },
                &mut a1,
            )
            .unwrap();
    }
    stream.synchronize().unwrap();
    let mut g_b1 = vec![0.0f32; n];
    dy1_b1.copy_to_host(&mut g_b1).unwrap();
    assert!(g_b1.iter().zip(&ref0).all(|(a, b)| (a - b).abs() < 1e-4));

    // 2. B=2 4-warp (fresh dy0_b2, dy1_b2!)
    let k2 = Qwen4Q8_0Gemv2Kernel::new(k as u32, n as u32);
    let mut m2 = CudaModule::from_ptx(&ctx, &k2.emit_ptx()).unwrap();
    let (mut py0, mut py1) = (dy0_b2.as_ptr(), dy1_b2.as_ptr());
    let mut a2: [*mut c_void; 7] = [
        (&mut pw as *mut u64).cast(),
        (&mut px0 as *mut u64).cast(),
        (&mut px1 as *mut u64).cast(),
        (&mut py0 as *mut u64).cast(),
        (&mut py1 as *mut u64).cast(),
        (&mut kd as *mut u32).cast(),
        (&mut nd as *mut u32).cast(),
    ];
    unsafe {
        stream
            .launch_kernel(
                &mut m2,
                k2.name(),
                &LaunchConfig {
                    grid: k2.grid(),
                    block: k2.block(),
                    shared_mem: 0,
                },
                &mut a2,
            )
            .unwrap();
    }
    stream.synchronize().unwrap();
    let (mut g0, mut g1) = (vec![0.0f32; n], vec![0.0f32; n]);
    dy0_b2.copy_to_host(&mut g0).unwrap();
    dy1_b2.copy_to_host(&mut g1).unwrap();
    assert!(g0.iter().zip(&ref0).all(|(a, b)| (a - b).abs() < 1e-4));
    assert!(g1.iter().zip(&ref1).all(|(a, b)| (a - b).abs() < 1e-4));

    // 3. B=2 SmallN 1-warp (fresh dy0_s, dy1_s!)
    let ks = Qwen4Q8_0Gemv2SmallNKernel::new(k as u32, n as u32);
    let mut ms = CudaModule::from_ptx(&ctx, &ks.emit_ptx()).unwrap();
    let (mut pys0, mut pys1) = (dy0_s.as_ptr(), dy1_s.as_ptr());
    let mut a_s: [*mut c_void; 7] = [
        (&mut pw as *mut u64).cast(),
        (&mut px0 as *mut u64).cast(),
        (&mut px1 as *mut u64).cast(),
        (&mut pys0 as *mut u64).cast(),
        (&mut pys1 as *mut u64).cast(),
        (&mut kd as *mut u32).cast(),
        (&mut nd as *mut u32).cast(),
    ];
    unsafe {
        stream
            .launch_kernel(
                &mut ms,
                ks.name(),
                &LaunchConfig {
                    grid: ks.grid(),
                    block: ks.block(),
                    shared_mem: 0,
                },
                &mut a_s,
            )
            .unwrap();
    }
    stream.synchronize().unwrap();
    let (mut gs0, mut gs1) = (vec![0.0f32; n], vec![0.0f32; n]);
    dy0_s.copy_to_host(&mut gs0).unwrap();
    dy1_s.copy_to_host(&mut gs1).unwrap();
    assert!(gs0.iter().zip(&ref0).all(|(a, b)| (a - b).abs() < 1e-4));
    assert!(gs1.iter().zip(&ref1).all(|(a, b)| (a - b).abs() < 1e-4));
}

#[rustfmt::skip]
const EXPECTED_GEMV1_PTX: &str = r##"// Generated by trueno-gpu
// Pure Rust PTX generation - no external dependencies

.version 8.0
.target sm_70
.address_size 64

.visible .entry qwen4_q8_0_gemv1_4warp(
    .param .u64 w_ptr,
    .param .u64 x0_ptr,
    .param .u64 y0_ptr,
    .param .u32 k_dim,
    .param .u32 n_dim
) {
    .reg .f32  %f<21>;
    .reg .f16  %h<1>;
    .reg .pred  %p<3>;
    .reg .u32  %r<37>;
    .reg .u64  %rd<15>;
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
    ld.param.u64 %rd2, [y0_ptr];
    shr.b32 %r9, %r8, 5;
    mov.u32 %r10, 34;
    mul.lo.u32 %r11, %r9, %r10;
    mul.wide.u32 %rd3, %r6, %r11;
    add.u64 %rd4, %rd0, %rd3;
    shr.b32 %r12, %r4, 3;
    mov.u32 %r13, 7;
    and.b32 %r14, %r4, %r13;
    shl.b32 %r15, %r14, 2;
    add.u32 %r16, %r15, 2;
    cvt.u64.u32 %rd5, %r16;
    mov.u64 %rd6, 2;
    mov.f32 %f0, 0F43000000;
    mov.f32 %f1, 0F00000000;
    add.u32 %r17, %r12, 0;
blk_loop:
    setp.ge.u32 %p1, %r17, %r9;
    @%p1 bra blk_end;
    mul.wide.u32 %rd7, %r17, 34;
    add.u64 %rd8, %rd4, %rd7;
    ld.global.b16 %h0, [%rd8];
    cvt.f32.f16 %f2, %h0;
    add.u64 %rd9, %rd8, %rd5;
    add.u64 %rd10, %rd9, %rd6;
    ld.global.u16 %rh0, [%rd9];
    ld.global.u16 %rh1, [%rd10];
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
    cvt.rn.f32.u32 %f3, %r22;
    cvt.rn.f32.u32 %f4, %r26;
    cvt.rn.f32.u32 %f5, %r29;
    cvt.rn.f32.u32 %f6, %r33;
    sub.f32 %f7, %f3, %f0;
    sub.f32 %f8, %f4, %f0;
    sub.f32 %f9, %f5, %f0;
    sub.f32 %f10, %f6, %f0;
    shl.b32 %r34, %r17, 5;
    add.u32 %r35, %r34, %r15;
    mul.wide.u32 %rd11, %r35, 4;
    add.u64 %rd12, %rd1, %rd11;
    ld.global.v4.f32 {%f11, %f12, %f13, %f14}, [%rd12];
    mul.f32 %f15, %f7, %f11;
    fma.rn.f32 %f15, %f8, %f12, %f15;
    fma.rn.f32 %f15, %f9, %f13, %f15;
    fma.rn.f32 %f15, %f10, %f14, %f15;
    fma.rn.f32 %f1, %f15, %f2, %f1;
    add.u32 %r17, %r17, 4;
    bra blk_loop;
blk_end:
    shfl.sync.down.b32 %f16, %f1, 16, 31, 4294967295;
    add.f32 %f1, %f1, %f16;
    shfl.sync.down.b32 %f17, %f1, 8, 31, 4294967295;
    add.f32 %f1, %f1, %f17;
    shfl.sync.down.b32 %f18, %f1, 4, 31, 4294967295;
    add.f32 %f1, %f1, %f18;
    shfl.sync.down.b32 %f19, %f1, 2, 31, 4294967295;
    add.f32 %f1, %f1, %f19;
    shfl.sync.down.b32 %f20, %f1, 1, 31, 4294967295;
    add.f32 %f1, %f1, %f20;
    mov.u32 %r36, 1;
    setp.lt.u32 %p2, %r4, %r36;
    @!%p2 bra exit;
    mul.wide.u32 %rd13, %r6, 4;
    add.u64 %rd14, %rd2, %rd13;
    st.global.f32 [%rd14], %f1;
exit:
    ret;
}

"##;

#[rustfmt::skip]
const EXPECTED_GEMV2_PTX: &str = r##"// Generated by trueno-gpu
// Pure Rust PTX generation - no external dependencies

.version 8.0
.target sm_70
.address_size 64

.visible .entry qwen4_q8_0_gemv2_4warp(
    .param .u64 w_ptr,
    .param .u64 x0_ptr,
    .param .u64 x1_ptr,
    .param .u64 y0_ptr,
    .param .u64 y1_ptr,
    .param .u32 k_dim,
    .param .u32 n_dim
) {
    .reg .f32  %f<32>;
    .reg .f16  %h<1>;
    .reg .pred  %p<3>;
    .reg .u32  %r<37>;
    .reg .u64  %rd<19>;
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
    ld.param.u64 %rd2, [y0_ptr];
    ld.param.u64 %rd3, [x1_ptr];
    ld.param.u64 %rd4, [y1_ptr];
    shr.b32 %r9, %r8, 5;
    mov.u32 %r10, 34;
    mul.lo.u32 %r11, %r9, %r10;
    mul.wide.u32 %rd5, %r6, %r11;
    add.u64 %rd6, %rd0, %rd5;
    shr.b32 %r12, %r4, 3;
    mov.u32 %r13, 7;
    and.b32 %r14, %r4, %r13;
    shl.b32 %r15, %r14, 2;
    add.u32 %r16, %r15, 2;
    cvt.u64.u32 %rd7, %r16;
    mov.u64 %rd8, 2;
    mov.f32 %f0, 0F43000000;
    mov.f32 %f1, 0F00000000;
    mov.f32 %f2, 0F00000000;
    add.u32 %r17, %r12, 0;
blk_loop:
    setp.ge.u32 %p1, %r17, %r9;
    @%p1 bra blk_end;
    mul.wide.u32 %rd9, %r17, 34;
    add.u64 %rd10, %rd6, %rd9;
    ld.global.b16 %h0, [%rd10];
    cvt.f32.f16 %f3, %h0;
    add.u64 %rd11, %rd10, %rd7;
    add.u64 %rd12, %rd11, %rd8;
    ld.global.u16 %rh0, [%rd11];
    ld.global.u16 %rh1, [%rd12];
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
    cvt.rn.f32.u32 %f4, %r22;
    cvt.rn.f32.u32 %f5, %r26;
    cvt.rn.f32.u32 %f6, %r29;
    cvt.rn.f32.u32 %f7, %r33;
    sub.f32 %f8, %f4, %f0;
    sub.f32 %f9, %f5, %f0;
    sub.f32 %f10, %f6, %f0;
    sub.f32 %f11, %f7, %f0;
    shl.b32 %r34, %r17, 5;
    add.u32 %r35, %r34, %r15;
    mul.wide.u32 %rd13, %r35, 4;
    add.u64 %rd14, %rd1, %rd13;
    ld.global.v4.f32 {%f12, %f13, %f14, %f15}, [%rd14];
    mul.f32 %f16, %f8, %f12;
    fma.rn.f32 %f16, %f9, %f13, %f16;
    fma.rn.f32 %f16, %f10, %f14, %f16;
    fma.rn.f32 %f16, %f11, %f15, %f16;
    fma.rn.f32 %f1, %f16, %f3, %f1;
    add.u64 %rd15, %rd3, %rd13;
    ld.global.v4.f32 {%f17, %f18, %f19, %f20}, [%rd15];
    mul.f32 %f21, %f8, %f17;
    fma.rn.f32 %f21, %f9, %f18, %f21;
    fma.rn.f32 %f21, %f10, %f19, %f21;
    fma.rn.f32 %f21, %f11, %f20, %f21;
    fma.rn.f32 %f2, %f21, %f3, %f2;
    add.u32 %r17, %r17, 4;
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
    mov.u32 %r36, 1;
    setp.lt.u32 %p2, %r4, %r36;
    @!%p2 bra exit;
    mul.wide.u32 %rd16, %r6, 4;
    add.u64 %rd17, %rd2, %rd16;
    st.global.f32 [%rd17], %f1;
    add.u64 %rd18, %rd4, %rd16;
    st.global.f32 [%rd18], %f2;
exit:
    ret;
}

"##;

#[rustfmt::skip]
const EXPECTED_SMALLN_PTX: &str = r##"// Generated by trueno-gpu
// Pure Rust PTX generation - no external dependencies

.version 8.0
.target sm_70
.address_size 64

.visible .entry qwen4_q8_0_gemv2_1warp(
    .param .u64 w_ptr,
    .param .u64 x0_ptr,
    .param .u64 x1_ptr,
    .param .u64 y0_ptr,
    .param .u64 y1_ptr,
    .param .u32 k_dim,
    .param .u32 n_dim
) {
    .reg .f32  %f<32>;
    .reg .f16  %h<1>;
    .reg .pred  %p<3>;
    .reg .u32  %r<32>;
    .reg .u64  %rd<19>;
    .reg .u16  %rh<2>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %tid.x;
    ld.param.u32 %r2, [n_dim];
    setp.ge.u32 %p0, %r0, %r2;
    @%p0 bra exit;
    ld.param.u32 %r3, [k_dim];
    ld.param.u64 %rd0, [w_ptr];
    ld.param.u64 %rd1, [x0_ptr];
    ld.param.u64 %rd2, [y0_ptr];
    ld.param.u64 %rd3, [x1_ptr];
    ld.param.u64 %rd4, [y1_ptr];
    shr.b32 %r4, %r3, 5;
    mov.u32 %r5, 34;
    mul.lo.u32 %r6, %r4, %r5;
    mul.wide.u32 %rd5, %r0, %r6;
    add.u64 %rd6, %rd0, %rd5;
    shr.b32 %r7, %r1, 3;
    mov.u32 %r8, 7;
    and.b32 %r9, %r1, %r8;
    shl.b32 %r10, %r9, 2;
    add.u32 %r11, %r10, 2;
    cvt.u64.u32 %rd7, %r11;
    mov.u64 %rd8, 2;
    mov.f32 %f0, 0F43000000;
    mov.f32 %f1, 0F00000000;
    mov.f32 %f2, 0F00000000;
    add.u32 %r12, %r7, 0;
blk_loop:
    setp.ge.u32 %p1, %r12, %r4;
    @%p1 bra blk_end;
    mul.wide.u32 %rd9, %r12, 34;
    add.u64 %rd10, %rd6, %rd9;
    ld.global.b16 %h0, [%rd10];
    cvt.f32.f16 %f3, %h0;
    add.u64 %rd11, %rd10, %rd7;
    add.u64 %rd12, %rd11, %rd8;
    ld.global.u16 %rh0, [%rd11];
    ld.global.u16 %rh1, [%rd12];
    cvt.u32.u16 %r13, %rh0;
    cvt.u32.u16 %r14, %rh1;
    add.u32 %r15, %r13, 128;
    mov.u32 %r16, 255;
    and.b32 %r17, %r15, %r16;
    shr.b32 %r18, %r13, 8;
    add.u32 %r19, %r18, 128;
    mov.u32 %r20, 255;
    and.b32 %r21, %r19, %r20;
    add.u32 %r22, %r14, 128;
    mov.u32 %r23, 255;
    and.b32 %r24, %r22, %r23;
    shr.b32 %r25, %r14, 8;
    add.u32 %r26, %r25, 128;
    mov.u32 %r27, 255;
    and.b32 %r28, %r26, %r27;
    cvt.rn.f32.u32 %f4, %r17;
    cvt.rn.f32.u32 %f5, %r21;
    cvt.rn.f32.u32 %f6, %r24;
    cvt.rn.f32.u32 %f7, %r28;
    sub.f32 %f8, %f4, %f0;
    sub.f32 %f9, %f5, %f0;
    sub.f32 %f10, %f6, %f0;
    sub.f32 %f11, %f7, %f0;
    shl.b32 %r29, %r12, 5;
    add.u32 %r30, %r29, %r10;
    mul.wide.u32 %rd13, %r30, 4;
    add.u64 %rd14, %rd1, %rd13;
    ld.global.v4.f32 {%f12, %f13, %f14, %f15}, [%rd14];
    mul.f32 %f16, %f8, %f12;
    fma.rn.f32 %f16, %f9, %f13, %f16;
    fma.rn.f32 %f16, %f10, %f14, %f16;
    fma.rn.f32 %f16, %f11, %f15, %f16;
    fma.rn.f32 %f1, %f16, %f3, %f1;
    add.u64 %rd15, %rd3, %rd13;
    ld.global.v4.f32 {%f17, %f18, %f19, %f20}, [%rd15];
    mul.f32 %f21, %f8, %f17;
    fma.rn.f32 %f21, %f9, %f18, %f21;
    fma.rn.f32 %f21, %f10, %f19, %f21;
    fma.rn.f32 %f21, %f11, %f20, %f21;
    fma.rn.f32 %f2, %f21, %f3, %f2;
    add.u32 %r12, %r12, 4;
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
    mov.u32 %r31, 1;
    setp.lt.u32 %p2, %r1, %r31;
    @!%p2 bra exit;
    mul.wide.u32 %rd16, %r0, 4;
    add.u64 %rd17, %rd2, %rd16;
    st.global.f32 [%rd17], %f1;
    add.u64 %rd18, %rd4, %rd16;
    st.global.f32 [%rd18], %f2;
exit:
    ret;
}

"##;
