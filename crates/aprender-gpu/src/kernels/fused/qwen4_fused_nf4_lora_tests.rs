use super::*;
use crate::kernels::quantize::{NF4_BLOCK_SIZE, NF4_LUT};
use crate::kernels::Kernel;

#[test]
fn qwen4_fused_nf4_lora_emits_valid_ptx_with_lora() {
    let k = Qwen4FusedNf4LoraKernel::new(512, 2048, 2048, 16);
    assert_eq!(k.name(), "qwen4_fused_nf4_lora_fwd");
    assert_eq!(k.grid(), (2048, 512, 1));
    assert_eq!(k.block(), (32, 1, 1));
    let ptx = k.emit_ptx();
    assert!(ptx.contains(".visible .entry qwen4_fused_nf4_lora_fwd"));
    assert!(ptx.contains("w_nf4_ptr"));
    assert!(ptx.contains("scales_ptr"));
    assert!(ptx.contains("lora_a_ptr"));
    assert!(ptx.contains("lora_b_ptr"));
    assert!(ptx.contains("lora_scale"));
    assert!(ptx.contains("shfl.sync.down.b32"));
    assert!(ptx.contains("nf4_loop:"));
    assert!(ptx.contains("lora_r_loop:"));
}

#[test]
fn qwen4_fused_nf4_lora_rank_zero_skips_lora_loop() {
    let k = Qwen4FusedNf4LoraKernel::new(4, 32, 128, 0);
    let ptx = k.emit_ptx();
    assert!(ptx.contains("nf4_loop:"));
    assert!(!ptx.contains("lora_r_loop:"));
}

#[test]
#[should_panic(expected = "multiple of 64")]
fn qwen4_fused_nf4_lora_refuses_unaligned_k() {
    let _ = Qwen4FusedNf4LoraKernel::new(1, 32, 96, 16);
}

#[test]
#[should_panic(expected = "m and n must be positive")]
fn qwen4_fused_nf4_lora_refuses_zero_m() {
    let _ = Qwen4FusedNf4LoraKernel::new(0, 32, 64, 16);
}

#[test]
#[should_panic(expected = "byte stride overflows u32")]
fn qwen4_fused_nf4_lora_refuses_stride_overflow() {
    let _ = Qwen4FusedNf4LoraKernel::new(1, u32::MAX, 64, 16);
}

#[cfg(feature = "cuda")]
fn quantize_nf4_ref(weights: &[f32], n: usize, k: usize) -> (Vec<u8>, Vec<f32>, Vec<f32>) {
    let num_blocks = k / NF4_BLOCK_SIZE;
    let mut packed = vec![0u8; n * (k / 2)];
    let mut scales = vec![0.0f32; n * num_blocks];
    let mut dequant = vec![0.0f32; n * k];
    for row in 0..n {
        for blk in 0..num_blocks {
            let base = row * k + blk * NF4_BLOCK_SIZE;
            let absmax = weights[base..base + NF4_BLOCK_SIZE]
                .iter()
                .fold(0.0f32, |a, &v| a.max(v.abs()))
                .max(1e-8);
            scales[row * num_blocks + blk] = absmax;
            for j in 0..(NF4_BLOCK_SIZE / 2) {
                let mut q_pair = [0u8; 2];
                for p in 0..2 {
                    let v = weights[base + 2 * j + p] / absmax;
                    let (best_idx, _) = NF4_LUT
                        .iter()
                        .enumerate()
                        .min_by(|(_, a), (_, b)| ((*a - v).abs()).total_cmp(&((*b - v).abs())))
                        .expect("non-empty LUT");
                    q_pair[p] = best_idx as u8;
                    dequant[base + 2 * j + p] = NF4_LUT[best_idx] * absmax;
                }
                packed[row * (k / 2) + blk * (NF4_BLOCK_SIZE / 2) + j] =
                    (q_pair[0] & 0xF) | ((q_pair[1] & 0xF) << 4);
            }
        }
    }
    (packed, scales, dequant)
}

#[cfg(feature = "cuda")]
fn cpu_nf4_lora_ref(
    x: &[f32],
    w_deq: &[f32],
    lora_a: &[f32],
    lora_b: &[f32],
    lora_scale: f32,
    m: usize,
    n: usize,
    k: usize,
    rank: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    let mut h = vec![0.0f32; m * rank];
    for mi in 0..m {
        for r in 0..rank {
            let mut s = 0.0f32;
            for ki in 0..k {
                s += x[mi * k + ki] * lora_a[r * k + ki];
            }
            h[mi * rank + r] = s;
        }
        for ni in 0..n {
            let mut acc = 0.0f32;
            for ki in 0..k {
                acc += x[mi * k + ki] * w_deq[ni * k + ki];
            }
            for r in 0..rank {
                acc += (lora_scale * h[mi * rank + r]) * lora_b[ni * rank + r];
            }
            out[mi * n + ni] = acc;
        }
    }
    out
}

#[cfg(feature = "cuda")]
#[test]
fn qwen4_fused_nf4_lora_matches_cpu_reference_on_cuda() {
    use crate::driver::{CudaContext, CudaModule, CudaStream, GpuBuffer, LaunchConfig};
    let Ok(ctx) = CudaContext::new(0) else {
        return;
    };
    let stream = CudaStream::new(&ctx).expect("stream");
    for &(m, n, k, rank, lora_scale) in &[
        (4usize, 32usize, 128usize, 16usize, 2.0f32),
        (2, 16, 64, 0, 0.0),
    ] {
        let x: Vec<f32> = (0..m * k)
            .map(|i| (((i * 7 + 3) % 19) as f32 - 9.0) * 0.1)
            .collect();
        let w_raw: Vec<f32> = (0..n * k)
            .map(|i| (((i * 13 + 5) % 23) as f32 - 11.0) * 0.08)
            .collect();
        let (w_nf4, scales, w_deq) = quantize_nf4_ref(&w_raw, n, k);
        let lora_a: Vec<f32> = (0..rank.max(1) * k)
            .map(|i| (((i * 5 + 1) % 17) as f32 - 8.0) * 0.05)
            .collect();
        let lora_b: Vec<f32> = (0..n * rank.max(1))
            .map(|i| (((i * 11 + 2) % 13) as f32 - 6.0) * 0.05)
            .collect();

        let expected = cpu_nf4_lora_ref(&x, &w_deq, &lora_a, &lora_b, lora_scale, m, n, k, rank);

        let d_x = GpuBuffer::from_host(&ctx, &x).expect("d_x");
        let d_w = GpuBuffer::from_host(&ctx, &w_nf4).expect("d_w");
        let d_s = GpuBuffer::from_host(&ctx, &scales).expect("d_s");
        let d_a = GpuBuffer::from_host(&ctx, &lora_a).expect("d_a");
        let d_b = GpuBuffer::from_host(&ctx, &lora_b).expect("d_b");
        let mut d_out = GpuBuffer::from_host(&ctx, &vec![0.0f32; m * n]).expect("d_out");

        let kernel = Qwen4FusedNf4LoraKernel::new(m as u32, n as u32, k as u32, rank as u32);
        let ptx = kernel.emit_ptx();
        let mut module = CudaModule::from_ptx(&ctx, &ptx).expect("compile ptx");
        let cfg = LaunchConfig {
            grid: kernel.grid(),
            block: kernel.block(),
            shared_mem: 0,
        };
        let mut p_x = d_x.as_ptr();
        let mut p_w = d_w.as_ptr();
        let mut p_s = d_s.as_ptr();
        let mut p_a = d_a.as_ptr();
        let mut p_b = d_b.as_ptr();
        let mut p_scale = lora_scale;
        let mut p_out = d_out.as_ptr();
        let mut args: [*mut std::ffi::c_void; 7] = [
            std::ptr::addr_of_mut!(p_x).cast(),
            std::ptr::addr_of_mut!(p_w).cast(),
            std::ptr::addr_of_mut!(p_s).cast(),
            std::ptr::addr_of_mut!(p_a).cast(),
            std::ptr::addr_of_mut!(p_b).cast(),
            std::ptr::addr_of_mut!(p_scale).cast(),
            std::ptr::addr_of_mut!(p_out).cast(),
        ];
        unsafe {
            stream
                .launch_kernel(&mut module, kernel.name(), &cfg, &mut args)
                .expect("launch");
        }
        stream.synchronize().expect("sync");
        let mut got = vec![0.0f32; m * n];
        d_out.copy_to_host(&mut got).expect("copy_to_host");

        let max_err = got
            .iter()
            .zip(expected.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err < 1e-4,
            "m={m} n={n} k={k} rank={rank}: max_err={max_err} >= 1e-4"
        );
    }
}
