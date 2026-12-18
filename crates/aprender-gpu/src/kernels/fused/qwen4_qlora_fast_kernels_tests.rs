use super::*;

#[test]
fn fast_qlora_kernels_emit_valid_ptx_and_grid_geometry() {
    let dq = Qwen4Nf4DequantF16Kernel::new(2048, 2048);
    assert_eq!(dq.num_bytes(), 2048 * 1024);
    assert_eq!(dq.grid(), (8192, 1, 1));
    assert_eq!(dq.block(), (256, 1, 1));
    let ptx_dq = dq.emit_ptx();
    assert!(ptx_dq.contains("qwen4_nf4_dequant_f16"));
    assert!(ptx_dq.contains("cvt.rn.f16.f32"));

    let mse = Qwen4MseGradF16Kernel::new(1000);
    assert_eq!(mse.len(), 1000);
    assert!(!mse.is_empty());
    assert_eq!(mse.grid(), (4, 1, 1));
    assert!(mse.emit_ptx().contains("qwen4_mse_grad_f16"));

    let cast = Qwen4F32ToF16Kernel::new(513);
    assert_eq!(cast.grid(), (3, 1, 1));
    assert!(cast.emit_ptx().contains("qwen4_f32_to_f16"));
}

#[test]
#[should_panic(expected = "positive multiple of 64")]
fn nf4_dequant_rejects_unaligned_k() {
    let _ = Qwen4Nf4DequantF16Kernel::new(16, 60);
}

#[test]
#[should_panic(expected = "len must be positive")]
fn mse_grad_rejects_zero_len() {
    let _ = Qwen4MseGradF16Kernel::new(0);
}

#[test]
#[should_panic(expected = "len must be positive")]
fn f32_to_f16_rejects_zero_len() {
    let _ = Qwen4F32ToF16Kernel::new(0);
}

#[cfg(feature = "cuda")]
fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x3FF) as u32;
    let f32_bits = if exp == 0 {
        if mant == 0 {
            sign << 31
        } else {
            let mut m = mant;
            let mut e = 127 - 14;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            (sign << 31) | (e << 23) | ((m & 0x3FF) << 13)
        }
    } else if exp == 31 {
        (sign << 31) | (0xFF << 23) | (mant << 13)
    } else {
        (sign << 31) | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(f32_bits)
}

#[cfg(feature = "cuda")]
#[ignore = "requires CUDA GPU"]
#[test]
fn fast_qlora_kernels_match_cpu_reference_on_cuda() {
    use crate::driver::{CudaContext, CudaModule, CudaStream, GpuBuffer, LaunchConfig};
    let ctx = CudaContext::new(0).expect("cuda");
    let stream = CudaStream::new(&ctx).expect("stream");

    // 1. NF4 -> FP16 dequant parity
    let (n, k) = (8u32, 128u32);
    let num_bytes = (n * k / 2) as usize;
    let w_nf4: Vec<u8> = (0..num_bytes)
        .map(|i| (((i * 7) & 0xF) | (((i * 11 + 3) & 0xF) << 4)) as u8)
        .collect();
    let scales: Vec<f32> = (0..(n * k / 64) as usize)
        .map(|i| 0.25 + (i as f32) * 0.05)
        .collect();
    let d_w = GpuBuffer::from_host(&ctx, &w_nf4).expect("w");
    let d_s = GpuBuffer::from_host(&ctx, &scales).expect("s");
    let d_out = GpuBuffer::from_host(&ctx, &vec![0u16; (n * k) as usize]).expect("out");
    let kd = Qwen4Nf4DequantF16Kernel::new(n, k);
    let mut md = CudaModule::from_ptx(&ctx, &kd.emit_ptx()).expect("ptx");
    let cfg = LaunchConfig {
        grid: kd.grid(),
        block: kd.block(),
        shared_mem: 0,
    };
    let (mut pw, mut ps, mut po) = (d_w.as_ptr(), d_s.as_ptr(), d_out.as_ptr());
    let mut args: [*mut std::ffi::c_void; 3] = [
        (&raw mut pw).cast(),
        (&raw mut ps).cast(),
        (&raw mut po).cast(),
    ];
    unsafe {
        stream
            .launch_kernel(&mut md, kd.name(), &cfg, &mut args)
            .expect("launch");
    }
    stream.synchronize().expect("sync");
    let mut got_f16 = vec![0u16; (n * k) as usize];
    d_out.copy_to_host(&mut got_f16).expect("copy");
    for idx in 0..num_bytes {
        let sc = scales[idx >> 5];
        let e0 = NF4_LUT[(w_nf4[idx] & 0xF) as usize] * sc;
        let e1 = NF4_LUT[(w_nf4[idx] >> 4) as usize] * sc;
        assert!((f16_bits_to_f32(got_f16[2 * idx]) - e0).abs() < 2e-3);
        assert!((f16_bits_to_f32(got_f16[2 * idx + 1]) - e1).abs() < 2e-3);
    }

    // 2. MSE grad F32 + F16 parity
    let len = 300u32;
    let y: Vec<f32> = (0..len).map(|i| (i as f32) * 0.01 - 1.5).collect();
    let t: Vec<f32> = (0..len).map(|i| -(i as f32) * 0.005 + 0.5).collect();
    let scale = 2.0f32 / len as f32;
    let d_y = GpuBuffer::from_host(&ctx, &y).expect("y");
    let d_t = GpuBuffer::from_host(&ctx, &t).expect("t");
    let d_dy32 = GpuBuffer::from_host(&ctx, &vec![0.0f32; len as usize]).expect("dy32");
    let d_dy16 = GpuBuffer::from_host(&ctx, &vec![0u16; len as usize]).expect("dy16");
    let km = Qwen4MseGradF16Kernel::new(len);
    let mut mm = CudaModule::from_ptx(&ctx, &km.emit_ptx()).expect("ptx");
    let cfg_m = LaunchConfig {
        grid: km.grid(),
        block: km.block(),
        shared_mem: 0,
    };
    let (mut py, mut pt, mut p32, mut p16, mut psc) = (
        d_y.as_ptr(),
        d_t.as_ptr(),
        d_dy32.as_ptr(),
        d_dy16.as_ptr(),
        scale,
    );
    let mut m_args: [*mut std::ffi::c_void; 5] = [
        (&raw mut py).cast(),
        (&raw mut pt).cast(),
        (&raw mut p32).cast(),
        (&raw mut p16).cast(),
        (&raw mut psc).cast(),
    ];
    unsafe {
        stream
            .launch_kernel(&mut mm, km.name(), &cfg_m, &mut m_args)
            .expect("launch");
    }
    stream.synchronize().expect("sync");
    let (mut g32, mut g16) = (vec![0.0f32; len as usize], vec![0u16; len as usize]);
    d_dy32.copy_to_host(&mut g32).expect("g32");
    d_dy16.copy_to_host(&mut g16).expect("g16");
    for i in 0..len as usize {
        let exp = (y[i] - t[i]) * scale;
        assert!((g32[i] - exp).abs() < 1e-6);
        assert!((f16_bits_to_f32(g16[i]) - exp).abs() < 1e-3);
    }
}
