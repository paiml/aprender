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

    let g = ReExportGdn2::new(16, 128, 32, 128);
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

    // Exact boundary acceptance (dv/32 == 65535 ok!)
    let g_max = Qwen4FusedGdnDecode2Kernel::new(1, 4, 1, 65535 * 32);
    assert_eq!(g_max.grid(), (1, 65535, 1));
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
fn gdn_b2_refuses_zero_nv() {
    let _ = Qwen4FusedGdnDecode2Kernel::new(4, 16, 0, 32);
}

#[test]
#[should_panic(expected = "dk * 4 overflow")]
fn gdn_b2_refuses_dk_overflow() {
    let _ = Qwen4FusedGdnDecode2Kernel::new(4, 1 << 30, 8, 32);
}

#[test]
#[should_panic(expected = "nv * dv overflow")]
fn gdn_b2_refuses_nv_dv_overflow() {
    let _ = Qwen4FusedGdnDecode2Kernel::new(4, 16, 1 << 28, 32);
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
