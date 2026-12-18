use super::{Qwen4Q8_0Gemv1Kernel, Qwen4Q8_0Gemv2Kernel, Qwen4Q8_0Gemv2SmallNKernel};
use crate::kernels::Kernel;

#[test]
fn q8_gemv_vec_grids_blocks_and_ptx_headers() {
    let k1 = Qwen4Q8_0Gemv1Kernel::new(2048, 17);
    assert_eq!(k1.grid(), (5, 1, 1));
    assert_eq!(k1.block(), (128, 1, 1));
    let p1 = k1.emit_ptx();
    assert!(p1.contains(".entry qwen4_q8_0_gemv1_4warp") && p1.contains("ld.global.v4.f32"));

    let k2 = Qwen4Q8_0Gemv2Kernel::new(2048, 248_320);
    assert_eq!(k2.grid(), (62_080, 1, 1));
    assert_eq!(k2.block(), (128, 1, 1));
    let p2 = k2.emit_ptx();
    assert!(p2.contains(".entry qwen4_q8_0_gemv2_4warp") && p2.contains("x1_ptr"));

    let ks = Qwen4Q8_0Gemv2SmallNKernel::new(8192, 260);
    assert_eq!(ks.grid(), (260, 1, 1));
    assert_eq!(ks.block(), (32, 1, 1));
    let ps = ks.emit_ptx();
    assert!(ps.contains(".entry qwen4_q8_0_gemv2_1warp") && ps.contains("y1_ptr"));
}

#[test]
#[should_panic(expected = "positive multiple of 32")]
fn q8_gemv_vec_rejects_unaligned_k() {
    let _ = Qwen4Q8_0Gemv1Kernel::new(48, 16);
}

#[test]
#[should_panic(expected = "positive multiple of 32")]
fn q8_gemv_vec_rejects_zero_k() {
    let _ = Qwen4Q8_0Gemv2Kernel::new(0, 16);
}

#[test]
#[should_panic(expected = "n must be positive")]
fn q8_gemv_vec_rejects_zero_n() {
    let _ = Qwen4Q8_0Gemv2SmallNKernel::new(64, 0);
}

#[test]
#[should_panic(expected = "row_bytes overflows u32")]
fn q8_gemv_vec_rejects_row_bytes_overflow() {
    let _ = Qwen4Q8_0Gemv2Kernel::new(u32::MAX - 31, 4);
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA GPU"]
fn q8_gemv_vec_all_three_kernels_match_cpu_including_i8_extrema_and_tail_n() {
    use crate::driver::{CudaContext, CudaModule, CudaStream, GpuBuffer, LaunchConfig};
    use std::ffi::c_void;

    let ctx = CudaContext::new(0).expect("CUDA GPU required");
    let stream = CudaStream::new(&ctx).expect("stream");
    // Non-multiple-of-4 n=17 tests tail warp bounds; k=160 (5 blocks, not multiple of 4) tests loop tail!
    let (k, n) = (160usize, 17usize);
    let n_blk = (n * k) / 32;
    let mut w_b = Vec::with_capacity(n_blk * 34);
    let mut w_f = Vec::with_capacity(n * k);
    let extrema: [i8; 4] = [-128, -1, 0, 127];
    for b in 0..n_blk {
        w_b.extend_from_slice(&0x3400u16.to_le_bytes()); // f16 0.25
        for i in 0..32 {
            let q = if b == 0 && i < 4 {
                extrema[i]
            } else {
                (((b * 11 + i * 7) % 19) as i8) - 9
            };
            w_b.push(q as u8);
            w_f.push(f32::from(q) * 0.25);
        }
    }
    let x0: Vec<f32> = (0..k).map(|i| ((i % 13) as f32 - 6.0) * 0.05).collect();
    let x1: Vec<f32> = (0..k).map(|i| ((i % 7) as f32 - 3.0) * 0.08).collect();
    let ref0: Vec<f32> = (0..n)
        .map(|r| (0..k).map(|c| w_f[r * k + c] * x0[c]).sum())
        .collect();
    let ref1: Vec<f32> = (0..n)
        .map(|r| (0..k).map(|c| w_f[r * k + c] * x1[c]).sum())
        .collect();

    let dw = GpuBuffer::from_host_device(&ctx, &w_b).expect("w");
    let dx0 = GpuBuffer::from_host_device(&ctx, &x0).expect("x0");
    let dx1 = GpuBuffer::from_host_device(&ctx, &x1).expect("x1");
    let dy0 = GpuBuffer::<f32>::new_device(&ctx, n).expect("y0");
    let dy1 = GpuBuffer::<f32>::new_device(&ctx, n).expect("y1");
    let (mut pw, mut px0, mut px1, mut py0, mut py1, mut kd, mut nd) = (
        dw.as_ptr(),
        dx0.as_ptr(),
        dx1.as_ptr(),
        dy0.as_ptr(),
        dy1.as_ptr(),
        k as u32,
        n as u32,
    );

    // 1. B=1 4-warp
    let k1 = Qwen4Q8_0Gemv1Kernel::new(k as u32, n as u32);
    let mut m1 = CudaModule::from_ptx(&ctx, &k1.emit_ptx()).expect("m1");
    let mut a1: [*mut c_void; 5] = [
        (&mut pw as *mut u64).cast(),
        (&mut px0 as *mut u64).cast(),
        (&mut py0 as *mut u64).cast(),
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
            .expect("l1");
    }
    stream.synchronize().expect("sync1");
    let mut g0 = vec![0.0f32; n];
    dy0.copy_to_host(&mut g0).expect("d2h1");
    let e1 = g0
        .iter()
        .zip(&ref0)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(e1 < 1e-4, "gemv1 max err {e1}");

    // 2. B=2 4-warp and B=2 1-warp
    for (name, ptx, grid, block) in [
        {
            let kk = Qwen4Q8_0Gemv2Kernel::new(k as u32, n as u32);
            (kk.name().to_string(), kk.emit_ptx(), kk.grid(), kk.block())
        },
        {
            let kk = Qwen4Q8_0Gemv2SmallNKernel::new(k as u32, n as u32);
            (kk.name().to_string(), kk.emit_ptx(), kk.grid(), kk.block())
        },
    ] {
        let mut mm = CudaModule::from_ptx(&ctx, &ptx).expect("mm");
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
                    &mut mm,
                    &name,
                    &LaunchConfig {
                        grid,
                        block,
                        shared_mem: 0,
                    },
                    &mut a2,
                )
                .expect("l2");
        }
        stream.synchronize().expect("sync2");
        let mut g1 = vec![0.0f32; n];
        dy0.copy_to_host(&mut g0).expect("d2h0");
        dy1.copy_to_host(&mut g1).expect("d2h1");
        let ea = g0
            .iter()
            .zip(&ref0)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let eb = g1
            .iter()
            .zip(&ref1)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(ea < 1e-4 && eb < 1e-4, "{name} max err ea={ea} eb={eb}");
    }
}
