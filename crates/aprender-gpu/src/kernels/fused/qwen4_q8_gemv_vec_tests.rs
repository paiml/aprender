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
}

#[test]
fn q8_gemv_accepts_exact_max_k_boundary() {
    let k = Qwen4Q8_0Gemv1Kernel::new(MAX_K_FOR_U32_ROW_BYTES, 1);
    assert_eq!(k.grid(), (1, 1, 1));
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
    let _ = Qwen4Q8_0Gemv2SmallNKernel::new(MAX_K_FOR_U32_ROW_BYTES + 32, 1);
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
