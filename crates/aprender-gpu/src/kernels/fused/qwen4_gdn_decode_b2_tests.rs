use super::*;
use crate::kernels::{
    Qwen4F32GemvV4Kernel as ReExportF32V4, Qwen4FusedGdnDecode2Kernel as ReExportGdn2,
};

#[test]
fn qwen4_gdn_b2_and_f32_v4_ptx_contract() {
    let f = ReExportF32V4::new(2048, 256);
    assert_eq!(f.name(), "qwen4_f32_gemv_v4");
    assert_eq!(f.grid(), (256, 1, 1));
    assert_eq!(f.block(), (32, 1, 1));
    let pf = f.emit_ptx();
    assert!(pf.contains(".entry qwen4_f32_gemv_v4"));
    assert!(
        pf.contains("setp.ge.u32") && pf.contains("bra exit;"),
        "row OOB guard missing"
    );
    assert!(pf.contains("ld.global.v4.f32"), "v4.f32 load missing");
    assert!(
        pf.contains("add.u32") && pf.contains(", 128;"),
        "k_loop stride 128 missing"
    );
    assert_eq!(
        pf.matches("shfl.sync.down.b32").count(),
        5,
        "5 warp shuffles required"
    );
    assert!(
        pf.contains("setp.lt.u32") && pf.contains("st.global.f32"),
        "lane-0 store missing"
    );

    let g = ReExportGdn2::new(16, 64, 32, 128);
    assert_eq!(g.name(), "qwen4_fused_gdn_decode2_tiled");
    assert_eq!(g.grid(), (32, 4, 1));
    assert_eq!(g.block(), (32, 1, 1));
    let pg = g.emit_ptx();
    assert!(pg.contains(".entry qwen4_fused_gdn_decode2_tiled"));
    // Pin tile shift 5, branchless stable softplus (2x abs.f32 + max.f32 + lg2.approx.f32), beta negation, 2-pass loops, v2.f32 stores +8B offset, output scale
    assert!(
        pg.contains("shl.b32") && pg.contains(", 5;"),
        "tile shift 5 missing"
    );
    assert_eq!(
        pg.matches("abs.f32").count(),
        2,
        "2 stable softplus abs.f32 ops required"
    );
    assert_eq!(
        pg.matches("max.f32").count(),
        2,
        "2 stable softplus max.f32 ops required"
    );
    assert_eq!(
        pg.matches("lg2.approx.f32").count(),
        2,
        "2 softplus lg2 ops required"
    );
    assert_eq!(
        pg.matches("st.global.v2.f32").count(),
        2,
        "2 v2.f32 state stores required"
    );
    assert!(
        pg.contains("mov.u64") && pg.contains(", 8;"),
        "second v2.f32 store +8B offset missing"
    );
    assert_eq!(
        pg.matches("st.global.f32").count(),
        2,
        "2 output stores (o0, o1) required"
    );
    assert!(pg.contains("p1_loop:") && pg.contains("p2_loop:"));

    // Exact boundary & accept-at-1 pairs (n=70000, n=1, k=4, nv=65535/65536, max valid dk & nv*dv, dv/32==65535)
    assert_eq!(Qwen4F32GemvV4Kernel::new(16, 70000).grid(), (70000, 1, 1));
    assert_eq!(Qwen4F32GemvV4Kernel::new(4, 1).grid(), (1, 1, 1));
    assert_eq!(
        Qwen4FusedGdnDecode2Kernel::new(4, 16, 65535, 32).grid(),
        (65535, 1, 1)
    );
    assert_eq!(
        Qwen4FusedGdnDecode2Kernel::new(4, 16, 65536, 32).grid(),
        (65536, 1, 1)
    );
    let _ = Qwen4FusedGdnDecode2Kernel::new(1, 1 << 29, 1, 32);
    let _ = Qwen4FusedGdnDecode2Kernel::new(4, (1 << 30) - 4, 8, 32);
    let _ = Qwen4FusedGdnDecode2Kernel::new(4, 16, (1 << 27) - 1, 32);
    let g_max = Qwen4FusedGdnDecode2Kernel::new(1, 4, 1, 65535 * 32);
    assert_eq!(g_max.grid(), (1, 65535, 1));
    assert_eq!(pf, EXPECTED_F32_V4_PTX, "F32GemvV4 exact PTX mismatch");
    assert_eq!(pg, EXPECTED_GDN2_PTX, "FusedGdnDecode2 exact PTX mismatch");
}

#[test]
#[should_panic(expected = "k must be positive multiple of 4")]
fn f32_gemv_v4_refuses_bad_k() {
    let _ = Qwen4F32GemvV4Kernel::new(6, 16);
}

#[test]
#[should_panic(expected = "k must be positive multiple of 4")]
fn f32_gemv_v4_refuses_zero_k() {
    let _ = Qwen4F32GemvV4Kernel::new(0, 16);
}

#[test]
#[should_panic(expected = "n must be positive")]
fn f32_gemv_v4_refuses_zero_n() {
    let _ = Qwen4F32GemvV4Kernel::new(16, 0);
}

#[test]
#[should_panic(expected = "nk > 0 and dk positive multiple of 4 required")]
fn gdn_b2_refuses_bad_dk() {
    let _ = Qwen4FusedGdnDecode2Kernel::new(4, 6, 8, 32);
}

#[test]
#[should_panic(expected = "nk > 0 and dk positive multiple of 4 required")]
fn gdn_b2_refuses_zero_dk() {
    let _ = Qwen4FusedGdnDecode2Kernel::new(4, 0, 8, 32);
}

#[test]
#[should_panic(expected = "nk > 0 and dk positive multiple of 4 required")]
fn gdn_b2_refuses_zero_nk() {
    let _ = Qwen4FusedGdnDecode2Kernel::new(0, 16, 8, 32);
}

#[test]
#[should_panic(expected = "nv > 0 and dv positive multiple of 32 required")]
fn gdn_b2_refuses_bad_dv() {
    let _ = Qwen4FusedGdnDecode2Kernel::new(4, 16, 8, 16);
}

#[test]
#[should_panic(expected = "nv > 0 and dv positive multiple of 32 required")]
fn gdn_b2_refuses_zero_dv() {
    let _ = Qwen4FusedGdnDecode2Kernel::new(4, 16, 8, 0);
}

#[test]
#[should_panic(expected = "nv > 0 and dv positive multiple of 32 required")]
fn gdn_b2_refuses_zero_nv() {
    let _ = Qwen4FusedGdnDecode2Kernel::new(4, 16, 0, 32);
}

#[test]
#[should_panic(expected = "dk * 4 overflow")]
fn gdn_b2_refuses_dk_overflow_first() {
    let _ = Qwen4FusedGdnDecode2Kernel::new(4, 1 << 30, 8, 32);
}

#[test]
#[should_panic(expected = "dk * 4 overflow")]
fn gdn_b2_refuses_dk_overflow() {
    let _ = Qwen4FusedGdnDecode2Kernel::new(4, (1 << 30) + 4, 8, 32);
}

#[test]
#[should_panic(expected = "nv * dv overflow")]
fn gdn_b2_refuses_nv_dv_overflow() {
    let _ = Qwen4FusedGdnDecode2Kernel::new(4, 16, (1 << 27) + 1, 32);
}

#[test]
#[should_panic(expected = "nv * dv overflow")]
fn gdn_b2_refuses_nv_dv_overflow_small_nv() {
    let _ = Qwen4FusedGdnDecode2Kernel::new(4, 16, 2, 1 << 31);
}

#[test]
#[should_panic(expected = "dv/32 exceeds gridDim.y")]
fn gdn_b2_refuses_dv_over_grid_y() {
    let _ = Qwen4FusedGdnDecode2Kernel::new(1, 4, 1, 65536 * 32);
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA GPU"]
fn qwen4_gdn_b2_and_f32_v4_match_cpu_reference() {
    use crate::driver::{CudaContext, CudaModule, CudaStream, GpuBuffer, LaunchConfig};
    use std::ffi::c_void;

    let ctx = CudaContext::new(0).expect("CUDA GPU required");
    let stream = CudaStream::new(&ctx).expect("stream");

    let (k, n) = (132usize, 17usize);
    let a: Vec<f32> = (0..n * k).map(|i| ((i % 19) as f32 - 9.0) * 0.05).collect();
    let x: Vec<f32> = (0..k).map(|i| ((i % 11) as f32 - 5.0) * 0.1).collect();
    let y_ref: Vec<f32> = (0..n)
        .map(|r| (0..k).map(|c| a[r * k + c] * x[c]).sum())
        .collect();
    let (da, dx, dy) = (
        GpuBuffer::from_host_device(&ctx, &a).unwrap(),
        GpuBuffer::from_host_device(&ctx, &x).unwrap(),
        GpuBuffer::<f32>::new_device(&ctx, n).unwrap(),
    );
    let fk = Qwen4F32GemvV4Kernel::new(k as u32, n as u32);
    let mut fm = CudaModule::from_ptx(&ctx, &fk.emit_ptx()).unwrap();
    let (mut py, mut pa, mut px, mut kd, mut nd) =
        (dy.as_ptr(), da.as_ptr(), dx.as_ptr(), k as u32, n as u32);
    let mut fa: [*mut c_void; 5] = [
        (&mut py as *mut u64).cast(),
        (&mut pa as *mut u64).cast(),
        (&mut px as *mut u64).cast(),
        (&mut kd as *mut u32).cast(),
        (&mut nd as *mut u32).cast(),
    ];
    unsafe {
        stream
            .launch_kernel(
                &mut fm,
                fk.name(),
                &LaunchConfig {
                    grid: fk.grid(),
                    block: fk.block(),
                    shared_mem: 0,
                },
                &mut fa,
            )
            .unwrap();
    }
    stream.synchronize().unwrap();
    let mut y_gpu = vec![0.0f32; n];
    dy.copy_to_host(&mut y_gpu).unwrap();
    let err_f = y_gpu
        .iter()
        .zip(&y_ref)
        .map(|(u, v)| (u - v).abs())
        .fold(0.0f32, f32::max);
    assert!(err_f < 1e-4, "f32 gemv v4 err={err_f}");

    let (nk, dk, nv, dv) = (2usize, 16usize, 4usize, 64usize);
    let q0: Vec<f32> = (0..nk * dk).map(|i| ((i % 7) as f32 - 3.0) * 0.1).collect();
    let k0: Vec<f32> = (0..nk * dk)
        .map(|i| ((i % 5) as f32 - 2.0) * 0.12)
        .collect();
    let v0: Vec<f32> = (0..nv * dv)
        .map(|i| ((i % 9) as f32 - 4.0) * 0.08)
        .collect();
    let q1: Vec<f32> = (0..nk * dk)
        .map(|i| ((i % 11) as f32 - 5.0) * 0.07)
        .collect();
    let k1: Vec<f32> = (0..nk * dk)
        .map(|i| ((i % 13) as f32 - 6.0) * 0.05)
        .collect();
    let v1: Vec<f32> = (0..nv * dv)
        .map(|i| ((i % 7) as f32 - 3.0) * 0.09)
        .collect();
    let al0 = vec![0.2f32, -0.3, 120.0, -50.0];
    let br0 = vec![0.5f32, -0.4, 0.2, 0.1];
    let al1 = vec![-0.1f32, 0.4, 0.3, 100.0];
    let br1 = vec![-0.2f32, 0.6, -0.1, 0.3];
    let dt = vec![0.1f32; nv];
    let ssm_a = vec![-0.5f32; nv];
    let st_init: Vec<f32> = (0..nv * dv * dk)
        .map(|i| ((i % 17) as f32 - 8.0) * 0.02)
        .collect();

    let mut st_cpu = st_init.clone();
    let scale = 1.0f32 / (dk as f32).sqrt();
    let mut cpu_step = |q: &[f32], k: &[f32], v: &[f32], al: &[f32], br: &[f32]| -> Vec<f32> {
        let mut out = vec![0.0f32; nv * dv];
        for h in 0..nv {
            let kh = h % nk;
            let x = al[h] + dt[h];
            let sp = x.max(0.0) + (1.0 + (-x.abs()).exp()).ln();
            let dec = (sp * ssm_a[h]).exp();
            let beta = 1.0 / (1.0 + (-br[h]).exp());
            for j in 0..dv {
                let row = (h * dv + j) * dk;
                let kv: f32 = (0..dk).map(|i| st_cpu[row + i] * k[kh * dk + i]).sum();
                let delta = beta * (v[h * dv + j] - dec * kv);
                let mut o = 0.0f32;
                for i in 0..dk {
                    st_cpu[row + i] = dec * st_cpu[row + i] + delta * k[kh * dk + i];
                    o += st_cpu[row + i] * q[kh * dk + i];
                }
                out[h * dv + j] = o * scale;
            }
        }
        out
    };
    let o0_ref = cpu_step(&q0, &k0, &v0, &al0, &br0);
    let o1_ref = cpu_step(&q1, &k1, &v1, &al1, &br1);

    let (dq0, dk0, dv0, dal0, dbr0) = (
        GpuBuffer::from_host_device(&ctx, &q0).unwrap(),
        GpuBuffer::from_host_device(&ctx, &k0).unwrap(),
        GpuBuffer::from_host_device(&ctx, &v0).unwrap(),
        GpuBuffer::from_host_device(&ctx, &al0).unwrap(),
        GpuBuffer::from_host_device(&ctx, &br0).unwrap(),
    );
    let (dq1, dk1, dv1, dal1, dbr1) = (
        GpuBuffer::from_host_device(&ctx, &q1).unwrap(),
        GpuBuffer::from_host_device(&ctx, &k1).unwrap(),
        GpuBuffer::from_host_device(&ctx, &v1).unwrap(),
        GpuBuffer::from_host_device(&ctx, &al1).unwrap(),
        GpuBuffer::from_host_device(&ctx, &br1).unwrap(),
    );
    let (ddt, da_s, dst, do0, do1) = (
        GpuBuffer::from_host_device(&ctx, &dt).unwrap(),
        GpuBuffer::from_host_device(&ctx, &ssm_a).unwrap(),
        GpuBuffer::from_host_device(&ctx, &st_init).unwrap(),
        GpuBuffer::<f32>::new_device(&ctx, nv * dv).unwrap(),
        GpuBuffer::<f32>::new_device(&ctx, nv * dv).unwrap(),
    );
    let gk = Qwen4FusedGdnDecode2Kernel::new(nk as u32, dk as u32, nv as u32, dv as u32);
    let mut gm = CudaModule::from_ptx(&ctx, &gk.emit_ptx()).unwrap();
    let (mut p0, mut p1, mut p2, mut p3, mut p4) = (
        dq0.as_ptr(),
        dk0.as_ptr(),
        dv0.as_ptr(),
        dal0.as_ptr(),
        dbr0.as_ptr(),
    );
    let (mut p5, mut p6, mut p7, mut p8, mut p9) = (
        dq1.as_ptr(),
        dk1.as_ptr(),
        dv1.as_ptr(),
        dal1.as_ptr(),
        dbr1.as_ptr(),
    );
    let (mut p10, mut p11, mut p12, mut p13, mut p14) = (
        ddt.as_ptr(),
        da_s.as_ptr(),
        dst.as_ptr(),
        do0.as_ptr(),
        do1.as_ptr(),
    );
    let mut ga: [*mut c_void; 15] = [
        (&mut p0 as *mut u64).cast(),
        (&mut p1 as *mut u64).cast(),
        (&mut p2 as *mut u64).cast(),
        (&mut p3 as *mut u64).cast(),
        (&mut p4 as *mut u64).cast(),
        (&mut p5 as *mut u64).cast(),
        (&mut p6 as *mut u64).cast(),
        (&mut p7 as *mut u64).cast(),
        (&mut p8 as *mut u64).cast(),
        (&mut p9 as *mut u64).cast(),
        (&mut p10 as *mut u64).cast(),
        (&mut p11 as *mut u64).cast(),
        (&mut p12 as *mut u64).cast(),
        (&mut p13 as *mut u64).cast(),
        (&mut p14 as *mut u64).cast(),
    ];
    unsafe {
        stream
            .launch_kernel(
                &mut gm,
                gk.name(),
                &LaunchConfig {
                    grid: gk.grid(),
                    block: gk.block(),
                    shared_mem: 0,
                },
                &mut ga,
            )
            .unwrap();
    }
    stream.synchronize().unwrap();
    let (mut o0_g, mut o1_g, mut st_g) = (
        vec![0.0f32; nv * dv],
        vec![0.0f32; nv * dv],
        vec![0.0f32; nv * dv * dk],
    );
    do0.copy_to_host(&mut o0_g).unwrap();
    do1.copy_to_host(&mut o1_g).unwrap();
    dst.copy_to_host(&mut st_g).unwrap();
    assert!(
        o0_g.iter().all(|v| v.is_finite()) && o1_g.iter().all(|v| v.is_finite()),
        "non-finite GDN output!"
    );
    let eo0 = o0_g
        .iter()
        .zip(&o0_ref)
        .map(|(u, v)| (u - v).abs())
        .fold(0.0f32, f32::max);
    let eo1 = o1_g
        .iter()
        .zip(&o1_ref)
        .map(|(u, v)| (u - v).abs())
        .fold(0.0f32, f32::max);
    let est = st_g
        .iter()
        .zip(&st_cpu)
        .map(|(u, v)| (u - v).abs())
        .fold(0.0f32, f32::max);
    assert!(
        eo0 < 1e-4 && eo1 < 1e-4 && est < 1e-4,
        "gdn b2 err: o0={eo0} o1={eo1} st={est}"
    );
}

#[rustfmt::skip]
const EXPECTED_F32_V4_PTX: &str = r##"// Generated by trueno-gpu
// Pure Rust PTX generation - no external dependencies

.version 8.0
.target sm_70
.address_size 64

.visible .entry qwen4_f32_gemv_v4(
    .param .u64 y_ptr,
    .param .u64 a_ptr,
    .param .u64 x_ptr,
    .param .u32 k_dim,
    .param .u32 n_dim
) {
    .reg .f32  %f<14>;
    .reg .pred  %p<3>;
    .reg .u32  %r<6>;
    .reg .u64  %rd<11>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %tid.x;
    ld.param.u32 %r2, [n_dim];
    setp.ge.u32 %p0, %r0, %r2;
    @%p0 bra exit;
    ld.param.u32 %r3, [k_dim];
    ld.param.u64 %rd0, [y_ptr];
    ld.param.u64 %rd1, [a_ptr];
    ld.param.u64 %rd2, [x_ptr];
    mul.wide.u32 %rd3, %r0, %r3;
    mul.lo.u64 %rd4, %rd3, 4;
    add.u64 %rd5, %rd1, %rd4;
    mov.f32 %f0, 0F00000000;
    shl.b32 %r4, %r1, 2;
k_loop:
    setp.ge.u32 %p1, %r4, %r3;
    @%p1 bra k_end;
    mul.wide.u32 %rd6, %r4, 4;
    add.u64 %rd7, %rd5, %rd6;
    add.u64 %rd8, %rd2, %rd6;
    ld.global.v4.f32 {%f1, %f2, %f3, %f4}, [%rd7];
    ld.global.v4.f32 {%f5, %f6, %f7, %f8}, [%rd8];
    fma.rn.f32 %f0, %f1, %f5, %f0;
    fma.rn.f32 %f0, %f2, %f6, %f0;
    fma.rn.f32 %f0, %f3, %f7, %f0;
    fma.rn.f32 %f0, %f4, %f8, %f0;
    add.u32 %r4, %r4, 128;
    bra k_loop;
k_end:
    shfl.sync.down.b32 %f9, %f0, 16, 31, 4294967295;
    add.f32 %f0, %f0, %f9;
    shfl.sync.down.b32 %f10, %f0, 8, 31, 4294967295;
    add.f32 %f0, %f0, %f10;
    shfl.sync.down.b32 %f11, %f0, 4, 31, 4294967295;
    add.f32 %f0, %f0, %f11;
    shfl.sync.down.b32 %f12, %f0, 2, 31, 4294967295;
    add.f32 %f0, %f0, %f12;
    shfl.sync.down.b32 %f13, %f0, 1, 31, 4294967295;
    add.f32 %f0, %f0, %f13;
    mov.u32 %r5, 1;
    setp.lt.u32 %p2, %r1, %r5;
    @!%p2 bra exit;
    mul.wide.u32 %rd9, %r0, 4;
    add.u64 %rd10, %rd0, %rd9;
    st.global.f32 [%rd10], %f0;
exit:
    ret;
}

"##;

#[rustfmt::skip]
const EXPECTED_GDN2_PTX: &str = r##"// Generated by trueno-gpu
// Pure Rust PTX generation - no external dependencies

.version 8.0
.target sm_70
.address_size 64

.visible .entry qwen4_fused_gdn_decode2_tiled(
    .param .u64 q0_ptr,
    .param .u64 k0_ptr,
    .param .u64 v0_ptr,
    .param .u64 al0_ptr,
    .param .u64 br0_ptr,
    .param .u64 q1_ptr,
    .param .u64 k1_ptr,
    .param .u64 v1_ptr,
    .param .u64 al1_ptr,
    .param .u64 br1_ptr,
    .param .u64 dt_ptr,
    .param .u64 a_ptr,
    .param .u64 state_ptr,
    .param .u64 o0_ptr,
    .param .u64 o1_ptr
) {
    .reg .f32  %f<112>;
    .reg .pred  %p<2>;
    .reg .u32  %r<12>;
    .reg .u64  %rd<46>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ctaid.y;
    mov.u32 %r2, %tid.x;
    shl.b32 %r3, %r1, 5;
    add.u32 %r4, %r3, %r2;
    mov.u32 %r5, 16;
    rem.u32 %r6, %r0, %r5;
    mul.wide.u32 %rd0, %r6, 256;
    mul.wide.u32 %rd1, %r0, 4;
    mul.lo.u32 %r7, %r0, 128;
    add.u32 %r8, %r7, %r4;
    mul.wide.u32 %rd2, %r8, 4;
    mul.wide.u32 %rd3, %r8, 256;
    ld.param.u64 %rd4, [state_ptr];
    add.u64 %rd5, %rd4, %rd3;
    ld.param.u64 %rd6, [dt_ptr];
    ld.param.u64 %rd7, [a_ptr];
    add.u64 %rd8, %rd6, %rd1;
    add.u64 %rd9, %rd7, %rd1;
    ld.global.f32 %f0, [%rd8];
    ld.global.f32 %f1, [%rd9];
    mov.f32 %f2, 0F3FB8AA3B;
    mov.f32 %f3, 0F3F317218;
    mov.f32 %f4, 0F00000000;
    mov.f32 %f5, 0F3F800000;
    mov.f32 %f6, 0F3E000000;
    ld.param.u64 %rd10, [al0_ptr];
    ld.param.u64 %rd11, [br0_ptr];
    add.u64 %rd12, %rd10, %rd1;
    add.u64 %rd13, %rd11, %rd1;
    ld.global.f32 %f7, [%rd12];
    ld.global.f32 %f8, [%rd13];
    add.f32 %f9, %f7, %f0;
    abs.f32 %f10, %f9;
    sub.f32 %f11, %f4, %f10;
    mul.f32 %f12, %f11, %f2;
    ex2.approx.f32 %f13, %f12;
    add.f32 %f14, %f13, %f5;
    lg2.approx.f32 %f15, %f14;
    mul.f32 %f16, %f15, %f3;
    max.f32 %f17, %f9, %f4;
    add.f32 %f18, %f17, %f16;
    mul.f32 %f19, %f18, %f1;
    mul.f32 %f20, %f19, %f2;
    ex2.approx.f32 %f21, %f20;
    sub.f32 %f22, %f4, %f8;
    mul.f32 %f23, %f22, %f2;
    ex2.approx.f32 %f24, %f23;
    add.f32 %f25, %f5, %f24;
    rcp.approx.f32 %f26, %f25;
    ld.param.u64 %rd14, [al1_ptr];
    ld.param.u64 %rd15, [br1_ptr];
    add.u64 %rd16, %rd14, %rd1;
    add.u64 %rd17, %rd15, %rd1;
    ld.global.f32 %f27, [%rd16];
    ld.global.f32 %f28, [%rd17];
    add.f32 %f29, %f27, %f0;
    abs.f32 %f30, %f29;
    sub.f32 %f31, %f4, %f30;
    mul.f32 %f32, %f31, %f2;
    ex2.approx.f32 %f33, %f32;
    add.f32 %f34, %f33, %f5;
    lg2.approx.f32 %f35, %f34;
    mul.f32 %f36, %f35, %f3;
    max.f32 %f37, %f29, %f4;
    add.f32 %f38, %f37, %f36;
    mul.f32 %f39, %f38, %f1;
    mul.f32 %f40, %f39, %f2;
    ex2.approx.f32 %f41, %f40;
    sub.f32 %f42, %f4, %f28;
    mul.f32 %f43, %f42, %f2;
    ex2.approx.f32 %f44, %f43;
    add.f32 %f45, %f5, %f44;
    rcp.approx.f32 %f46, %f45;
    ld.param.u64 %rd18, [q0_ptr];
    ld.param.u64 %rd19, [k0_ptr];
    ld.param.u64 %rd20, [q1_ptr];
    ld.param.u64 %rd21, [k1_ptr];
    ld.param.u64 %rd22, [v0_ptr];
    ld.param.u64 %rd23, [v1_ptr];
    add.u64 %rd24, %rd18, %rd0;
    add.u64 %rd25, %rd19, %rd0;
    add.u64 %rd26, %rd20, %rd0;
    add.u64 %rd27, %rd21, %rd0;
    add.u64 %rd28, %rd22, %rd2;
    add.u64 %rd29, %rd23, %rd2;
    ld.global.f32 %f47, [%rd28];
    ld.global.f32 %f48, [%rd29];
    mov.u32 %r9, 64;
    mov.f32 %f49, 0F00000000;
    mov.f32 %f50, 0F00000000;
    mov.f32 %f51, 0F00000000;
    mov.u32 %r10, 0;
p1_loop:
    setp.ge.u32 %p0, %r10, %r9;
    @%p0 bra p1_end;
    mul.wide.u32 %rd30, %r10, 4;
    add.u64 %rd31, %rd5, %rd30;
    add.u64 %rd32, %rd25, %rd30;
    add.u64 %rd33, %rd27, %rd30;
    ld.global.v4.f32 {%f52, %f53, %f54, %f55}, [%rd31];
    ld.global.v4.f32 {%f56, %f57, %f58, %f59}, [%rd32];
    ld.global.v4.f32 {%f60, %f61, %f62, %f63}, [%rd33];
    fma.rn.f32 %f49, %f52, %f56, %f49;
    fma.rn.f32 %f49, %f53, %f57, %f49;
    fma.rn.f32 %f49, %f54, %f58, %f49;
    fma.rn.f32 %f49, %f55, %f59, %f49;
    fma.rn.f32 %f50, %f52, %f60, %f50;
    fma.rn.f32 %f50, %f53, %f61, %f50;
    fma.rn.f32 %f50, %f54, %f62, %f50;
    fma.rn.f32 %f50, %f55, %f63, %f50;
    fma.rn.f32 %f51, %f56, %f60, %f51;
    fma.rn.f32 %f51, %f57, %f61, %f51;
    fma.rn.f32 %f51, %f58, %f62, %f51;
    fma.rn.f32 %f51, %f59, %f63, %f51;
    add.u32 %r10, %r10, 4;
    bra p1_loop;
p1_end:
    mul.f32 %f64, %f21, %f49;
    sub.f32 %f65, %f47, %f64;
    mul.f32 %f66, %f26, %f65;
    mul.f32 %f67, %f21, %f50;
    fma.rn.f32 %f68, %f66, %f51, %f67;
    mul.f32 %f69, %f41, %f68;
    sub.f32 %f70, %f48, %f69;
    mul.f32 %f71, %f46, %f70;
    mov.f32 %f72, 0F00000000;
    mov.f32 %f73, 0F00000000;
    mov.u32 %r11, 0;
    mov.u64 %rd34, 8;
p2_loop:
    setp.ge.u32 %p1, %r11, %r9;
    @%p1 bra p2_end;
    mul.wide.u32 %rd35, %r11, 4;
    add.u64 %rd36, %rd5, %rd35;
    add.u64 %rd37, %rd25, %rd35;
    add.u64 %rd38, %rd27, %rd35;
    add.u64 %rd39, %rd24, %rd35;
    add.u64 %rd40, %rd26, %rd35;
    ld.global.v4.f32 {%f74, %f75, %f76, %f77}, [%rd36];
    ld.global.v4.f32 {%f78, %f79, %f80, %f81}, [%rd37];
    ld.global.v4.f32 {%f82, %f83, %f84, %f85}, [%rd38];
    ld.global.v4.f32 {%f86, %f87, %f88, %f89}, [%rd39];
    ld.global.v4.f32 {%f90, %f91, %f92, %f93}, [%rd40];
    mul.f32 %f94, %f66, %f78;
    mul.f32 %f95, %f66, %f79;
    mul.f32 %f96, %f66, %f80;
    mul.f32 %f97, %f66, %f81;
    fma.rn.f32 %f98, %f21, %f74, %f94;
    fma.rn.f32 %f99, %f21, %f75, %f95;
    fma.rn.f32 %f100, %f21, %f76, %f96;
    fma.rn.f32 %f101, %f21, %f77, %f97;
    fma.rn.f32 %f72, %f98, %f86, %f72;
    fma.rn.f32 %f72, %f99, %f87, %f72;
    fma.rn.f32 %f72, %f100, %f88, %f72;
    fma.rn.f32 %f72, %f101, %f89, %f72;
    mul.f32 %f102, %f71, %f82;
    mul.f32 %f103, %f71, %f83;
    mul.f32 %f104, %f71, %f84;
    mul.f32 %f105, %f71, %f85;
    fma.rn.f32 %f106, %f41, %f98, %f102;
    fma.rn.f32 %f107, %f41, %f99, %f103;
    fma.rn.f32 %f108, %f41, %f100, %f104;
    fma.rn.f32 %f109, %f41, %f101, %f105;
    fma.rn.f32 %f73, %f106, %f90, %f73;
    fma.rn.f32 %f73, %f107, %f91, %f73;
    fma.rn.f32 %f73, %f108, %f92, %f73;
    fma.rn.f32 %f73, %f109, %f93, %f73;
    add.u64 %rd41, %rd36, %rd34;
    st.global.v2.f32 [%rd36], {%f106, %f107};
    st.global.v2.f32 [%rd41], {%f108, %f109};
    add.u32 %r11, %r11, 4;
    bra p2_loop;
p2_end:
    mul.f32 %f110, %f72, %f6;
    mul.f32 %f111, %f73, %f6;
    ld.param.u64 %rd42, [o0_ptr];
    ld.param.u64 %rd43, [o1_ptr];
    add.u64 %rd44, %rd42, %rd2;
    add.u64 %rd45, %rd43, %rd2;
    st.global.f32 [%rd44], %f110;
    st.global.f32 [%rd45], %f111;
    ret;
}

"##;
