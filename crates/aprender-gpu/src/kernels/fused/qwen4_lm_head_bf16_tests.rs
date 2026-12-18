use super::{Qwen4Bf16GemvKernel, Qwen4DeviceArgmaxKernel, QWEN4_ARGMAX_NAN_SENTINEL};
use crate::driver::{CudaContext, CudaModule, CudaStream, GpuBuffer, LaunchConfig};
use crate::kernels::Kernel;

#[test]
fn bf16_gemv_and_argmax_emit_valid_ptx_and_fixed_grids() {
    let k1 = Qwen4Bf16GemvKernel::new(248_320, 2048);
    assert_eq!(k1.grid(), (248_320, 1, 1));
    assert_eq!(k1.block(), (32, 1, 1));
    assert_eq!(k1.shared_mem_bytes(), 128);
    assert!(k1.emit_ptx().contains(".entry qwen4_bf16_gemv"));

    let k2 = Qwen4DeviceArgmaxKernel::new(248_320);
    assert_eq!(k2.grid(), (1, 1, 1));
    assert_eq!(k2.block(), (256, 1, 1));
    assert_eq!(k2.shared_mem_bytes(), 3072);
    assert!(k2.emit_ptx().contains(".entry qwen4_device_argmax"));
}

#[test]
#[should_panic(expected = "BF16 matrix overflow")]
fn bf16_gemv_refuses_byte_overflow() {
    let _ = Qwen4Bf16GemvKernel::new(1 << 20, 1 << 12);
}

#[test]
#[should_panic(expected = "vocab_size must be in 1..u32::MAX")]
fn argmax_refuses_zero_vocab() {
    let _ = Qwen4DeviceArgmaxKernel::new(0);
}

#[test]
#[should_panic(expected = "vocab_size must be in 1..u32::MAX")]
fn argmax_refuses_sentinel_vocab() {
    let _ = Qwen4DeviceArgmaxKernel::new(QWEN4_ARGMAX_NAN_SENTINEL);
}

fn f32_to_bf16(v: f32) -> u16 {
    (v.to_bits() >> 16) as u16
}

fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits(u32::from(b) << 16)
}

#[test]
fn bf16_gemv_and_device_argmax_match_cpu_including_ties_and_nan_on_cuda() {
    let Ok(ctx) = CudaContext::new(0) else {
        return;
    };
    let stream = CudaStream::new(&ctx).expect("stream");

    // 1. BF16 GEMV parity (rows=128, cols=512).
    let (rows, cols) = (128usize, 512usize);
    let w_bf16: Vec<u16> = (0..rows * cols)
        .map(|i| f32_to_bf16((((i * 11) % 23) as f32 - 11.0) * 0.05))
        .collect();
    let x: Vec<f32> = (0..cols).map(|i| ((i % 19) as f32 - 9.0) * 0.04).collect();
    let cpu_out: Vec<f32> = (0..rows)
        .map(|r| {
            (0..cols)
                .map(|c| bf16_to_f32(w_bf16[r * cols + c]) * x[c])
                .sum()
        })
        .collect();

    let d_w = GpuBuffer::from_host_device(&ctx, &w_bf16).expect("w");
    let d_x = GpuBuffer::from_host_device(&ctx, &x).expect("x");
    let d_out = GpuBuffer::<f32>::new_device(&ctx, rows).expect("out");
    let k1 = Qwen4Bf16GemvKernel::new(rows as u32, cols as u32);
    let mut m1 = CudaModule::from_ptx(&ctx, &k1.emit_ptx()).expect("m1");
    let mut a1: [*mut std::ffi::c_void; 3] = [
        &mut d_w.as_ptr() as *mut _ as *mut _,
        &mut d_x.as_ptr() as *mut _ as *mut _,
        &mut d_out.as_ptr() as *mut _ as *mut _,
    ];
    let c1 = LaunchConfig {
        grid: k1.grid(),
        block: k1.block(),
        shared_mem: k1.shared_mem_bytes(),
    };
    unsafe {
        stream
            .launch_kernel(&mut m1, k1.name(), &c1, &mut a1)
            .expect("k1");
    }
    stream.synchronize().expect("sync1");
    let mut gpu_out = vec![0.0f32; rows];
    d_out.copy_to_host(&mut gpu_out).expect("d2h");
    let max_err = gpu_out
        .iter()
        .zip(&cpu_out)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_err < 1e-4, "bf16 gemv max_err={max_err}");

    // 2. Device Argmax: exact lowest-index tie-breaking + NaN fail-closed over 4096 logits.
    let vocab = 4096usize;
    let k2 = Qwen4DeviceArgmaxKernel::new(vocab as u32);
    let mut m2 = CudaModule::from_ptx(&ctx, &k2.emit_ptx()).expect("m2");
    let c2 = LaunchConfig {
        grid: k2.grid(),
        block: k2.block(),
        shared_mem: k2.shared_mem_bytes(),
    };
    let d_tok = GpuBuffer::<u32>::new_device(&ctx, 1).expect("tok");

    // Case A: tie at indices 777 and 3111 (both 9.5) -> must pick lowest index 777.
    let mut logits = vec![-2.0f32; vocab];
    logits[777] = 9.5;
    logits[3111] = 9.5;
    logits[123] = 4.0;
    let d_log = GpuBuffer::from_host_device(&ctx, &logits).expect("log");
    let mut a2: [*mut std::ffi::c_void; 2] = [
        &mut d_log.as_ptr() as *mut _ as *mut _,
        &mut d_tok.as_ptr() as *mut _ as *mut _,
    ];
    unsafe {
        stream
            .launch_kernel(&mut m2, k2.name(), &c2, &mut a2)
            .expect("k2a");
    }
    stream.synchronize().expect("sync2a");
    let mut tok = [0u32; 1];
    d_tok.copy_to_host(&mut tok).expect("d2h tok a");
    assert_eq!(tok[0], 777, "lowest-index tie-breaking failed");

    // Case B: single NaN at index 2049 -> must fail closed with u32::MAX sentinel.
    logits[2049] = f32::NAN;
    let d_log_nan = GpuBuffer::from_host_device(&ctx, &logits).expect("log nan");
    let mut a2b: [*mut std::ffi::c_void; 2] = [
        &mut d_log_nan.as_ptr() as *mut _ as *mut _,
        &mut d_tok.as_ptr() as *mut _ as *mut _,
    ];
    unsafe {
        stream
            .launch_kernel(&mut m2, k2.name(), &c2, &mut a2b)
            .expect("k2b");
    }
    stream.synchronize().expect("sync2b");
    d_tok.copy_to_host(&mut tok).expect("d2h tok b");
    assert_eq!(
        tok[0], QWEN4_ARGMAX_NAN_SENTINEL,
        "NaN must return u32::MAX sentinel"
    );
}
