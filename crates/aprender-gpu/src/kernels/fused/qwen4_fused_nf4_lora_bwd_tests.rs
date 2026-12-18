use super::*;
use crate::kernels::quantize::{NF4_BLOCK_SIZE, NF4_LUT};
use crate::kernels::Kernel;

#[test]
fn qwen4_fused_nf4_lora_bwd_emits_valid_ptx() {
    let k_dx = Qwen4FusedNf4LoraBackwardKernel::new(4, 32, 128, 16);
    assert_eq!(k_dx.name(), "qwen4_fused_nf4_lora_bwd_dx");
    assert_eq!(k_dx.grid(), (128, 4, 1));
    assert_eq!(k_dx.block(), (32, 1, 1));
    let ptx_dx = k_dx.emit_ptx();
    assert!(ptx_dx.contains(".visible .entry qwen4_fused_nf4_lora_bwd_dx"));
    assert!(ptx_dx.contains("dx_nf4_loop:"));
    assert!(ptx_dx.contains("bwd_r_loop:"));

    let k_ab = Qwen4FusedLoraGradAbKernel::new(4, 32, 128, 16);
    assert_eq!(k_ab.name(), "qwen4_fused_lora_grad_ab");
    assert_eq!(k_ab.grid(), (128, 16, 1));
    let ptx_ab = k_ab.emit_ptx();
    assert!(ptx_ab.contains(".visible .entry qwen4_fused_lora_grad_ab"));
    assert!(ptx_ab.contains("db_m_loop:"));
    assert!(ptx_ab.contains("da_m_loop:"));
}

#[test]
fn qwen4_fused_nf4_lora_bwd_rank_zero_skips_lora_loop() {
    let ptx = Qwen4FusedNf4LoraBackwardKernel::new(2, 16, 64, 0).emit_ptx();
    assert!(ptx.contains("dx_nf4_loop:"));
    assert!(!ptx.contains("bwd_r_loop:"));
}

#[test]
#[should_panic(expected = "multiple of 64")]
fn qwen4_fused_nf4_lora_bwd_refuses_unaligned_k() {
    let _ = Qwen4FusedNf4LoraBackwardKernel::new(1, 32, 96, 16);
}

#[test]
#[should_panic(expected = "dims must be positive and rank <= 65535")]
fn qwen4_fused_lora_grad_ab_refuses_rank_zero() {
    let _ = Qwen4FusedLoraGradAbKernel::new(4, 32, 128, 0);
}

#[test]
#[should_panic(expected = "m must be in 1..=65535")]
fn qwen4_fused_nf4_lora_bwd_refuses_m_over_grid_y_limit() {
    let _ = Qwen4FusedNf4LoraBackwardKernel::new(65_536, 32, 64, 16);
}

#[test]
#[should_panic(expected = "rank <= 65535")]
fn qwen4_fused_lora_grad_ab_refuses_rank_over_grid_y_limit() {
    let _ = Qwen4FusedLoraGradAbKernel::new(4, 32, 64, 65_536);
}

#[test]
#[should_panic(expected = "byte stride overflows u32")]
fn qwen4_fused_nf4_lora_bwd_refuses_stride_overflow() {
    let _ = Qwen4FusedNf4LoraBackwardKernel::new(1, u32::MAX, 64, 16);
}

#[test]
fn qwen4_fused_nf4_lora_bwd_handles_n_gt_k_and_non_warp_n_and_minimal() {
    let k_ab = Qwen4FusedLoraGradAbKernel::new(4, 256, 128, 16);
    assert_eq!(k_ab.grid(), (256, 16, 1));
    assert!(k_ab.emit_ptx().contains("qwen4_fused_lora_grad_ab"));

    let k_odd = Qwen4FusedNf4LoraBackwardKernel::new(1, 37, 64, 1);
    assert_eq!(k_odd.grid(), (64, 1, 1));
    assert!(k_odd.emit_ptx().contains("bwd_r_loop:"));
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
fn cpu_dx_ref(
    dy: &[f32],
    w_deq: &[f32],
    lora_a: &[f32],
    g: &[f32],
    scale: f32,
    m: usize,
    n: usize,
    k: usize,
    rank: usize,
) -> Vec<f32> {
    let mut dx = vec![0.0f32; m * k];
    for mi in 0..m {
        for ki in 0..k {
            let base: f32 = (0..n).map(|ni| dy[mi * n + ni] * w_deq[ni * k + ki]).sum();
            let lora: f32 = (0..rank)
                .map(|r| scale * g[mi * rank + r] * lora_a[r * k + ki])
                .sum();
            dx[mi * k + ki] = base + lora;
        }
    }
    dx
}

#[cfg(feature = "cuda")]
fn cpu_bwd_ref(
    x: &[f32],
    dy: &[f32],
    w_deq: &[f32],
    lora_a: &[f32],
    lora_b: &[f32],
    scale: f32,
    m: usize,
    n: usize,
    k: usize,
    rank: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut h = vec![0.0f32; m * rank];
    let mut g = vec![0.0f32; m * rank];
    for mi in 0..m {
        for r in 0..rank {
            h[mi * rank + r] = (0..k).map(|ki| x[mi * k + ki] * lora_a[r * k + ki]).sum();
            g[mi * rank + r] = (0..n)
                .map(|ni| dy[mi * n + ni] * lora_b[ni * rank + r])
                .sum();
        }
    }
    let dx = cpu_dx_ref(dy, w_deq, lora_a, &g, scale, m, n, k, rank);
    let mut da = vec![0.0f32; rank * k];
    let mut db = vec![0.0f32; n * rank];
    for r in 0..rank {
        for ni in 0..n {
            let s: f32 = (0..m).map(|mi| dy[mi * n + ni] * h[mi * rank + r]).sum();
            db[ni * rank + r] = scale * s;
        }
        for ki in 0..k {
            let s: f32 = (0..m).map(|mi| g[mi * rank + r] * x[mi * k + ki]).sum();
            da[r * k + ki] = scale * s;
        }
    }
    (dx, da, db)
}

#[cfg(feature = "cuda")]
#[ignore = "requires CUDA GPU"]
#[test]
fn qwen4_fused_nf4_lora_bwd_matches_cpu_reference_on_cuda() {
    use crate::driver::{CudaContext, CudaModule, CudaStream, GpuBuffer, LaunchConfig};
    let ctx = CudaContext::new(0).expect("CUDA device 0 required");
    let stream = CudaStream::new(&ctx).expect("stream");
    for &(m, n, k, rank, scale) in &[
        (4usize, 32usize, 128usize, 16usize, 2.0f32),
        (2, 16, 64, 0, 0.0),
    ] {
        let x: Vec<f32> = (0..m * k)
            .map(|i| (((i * 7 + 3) % 19) as f32 - 9.0) * 0.1)
            .collect();
        let dy: Vec<f32> = (0..m * n)
            .map(|i| (((i * 5 + 2) % 17) as f32 - 8.0) * 0.1)
            .collect();
        let w_raw: Vec<f32> = (0..n * k)
            .map(|i| (((i * 13 + 5) % 23) as f32 - 11.0) * 0.08)
            .collect();
        let (w_nf4, scales, w_deq) = quantize_nf4_ref(&w_raw, n, k);
        let lora_a: Vec<f32> = (0..rank.max(1) * k)
            .map(|i| (((i * 3 + 1) % 15) as f32 - 7.0) * 0.05)
            .collect();
        let lora_b: Vec<f32> = (0..n * rank.max(1))
            .map(|i| (((i * 11 + 4) % 13) as f32 - 6.0) * 0.05)
            .collect();

        let (exp_dx, exp_da, exp_db) =
            cpu_bwd_ref(&x, &dy, &w_deq, &lora_a, &lora_b, scale, m, n, k, rank);

        let d_x = GpuBuffer::from_host(&ctx, &x).expect("d_x");
        let d_dy = GpuBuffer::from_host(&ctx, &dy).expect("d_dy");
        let d_w = GpuBuffer::from_host(&ctx, &w_nf4).expect("d_w");
        let d_s = GpuBuffer::from_host(&ctx, &scales).expect("d_s");
        let d_a = GpuBuffer::from_host(&ctx, &lora_a).expect("d_a");
        let d_b = GpuBuffer::from_host(&ctx, &lora_b).expect("d_b");
        let d_dx = GpuBuffer::from_host(&ctx, &vec![0.0f32; m * k]).expect("d_dx");

        let k_dx = Qwen4FusedNf4LoraBackwardKernel::new(m as u32, n as u32, k as u32, rank as u32);
        let mut mod_dx = CudaModule::from_ptx(&ctx, &k_dx.emit_ptx()).expect("ptx dx");
        let cfg_dx = LaunchConfig {
            grid: k_dx.grid(),
            block: k_dx.block(),
            shared_mem: 0,
        };
        let (mut p_dy, mut p_w, mut p_s, mut p_a, mut p_b, mut p_sc, mut p_dx) = (
            d_dy.as_ptr(),
            d_w.as_ptr(),
            d_s.as_ptr(),
            d_a.as_ptr(),
            d_b.as_ptr(),
            scale,
            d_dx.as_ptr(),
        );
        let mut args_dx: [*mut std::ffi::c_void; 7] = [
            std::ptr::addr_of_mut!(p_dy).cast(),
            std::ptr::addr_of_mut!(p_w).cast(),
            std::ptr::addr_of_mut!(p_s).cast(),
            std::ptr::addr_of_mut!(p_a).cast(),
            std::ptr::addr_of_mut!(p_b).cast(),
            std::ptr::addr_of_mut!(p_sc).cast(),
            std::ptr::addr_of_mut!(p_dx).cast(),
        ];
        unsafe {
            stream
                .launch_kernel(&mut mod_dx, k_dx.name(), &cfg_dx, &mut args_dx)
                .expect("launch dx");
        }
        stream.synchronize().expect("sync dx");

        let mut got_dx = vec![0.0f32; m * k];
        d_dx.copy_to_host(&mut got_dx).expect("copy dx");
        let err_dx = got_dx
            .iter()
            .zip(&exp_dx)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(err_dx < 1e-4, "rank={rank} dX max_err={err_dx} >= 1e-4");

        if rank > 0 {
            let d_da = GpuBuffer::from_host(&ctx, &vec![0.0f32; rank * k]).expect("d_da");
            let d_db = GpuBuffer::from_host(&ctx, &vec![0.0f32; n * rank]).expect("d_db");
            let k_ab = Qwen4FusedLoraGradAbKernel::new(m as u32, n as u32, k as u32, rank as u32);
            let mut mod_ab = CudaModule::from_ptx(&ctx, &k_ab.emit_ptx()).expect("ptx ab");
            let cfg_ab = LaunchConfig {
                grid: k_ab.grid(),
                block: k_ab.block(),
                shared_mem: 0,
            };
            let (mut p_x, mut p_da, mut p_db) = (d_x.as_ptr(), d_da.as_ptr(), d_db.as_ptr());
            let mut args_ab: [*mut std::ffi::c_void; 7] = [
                std::ptr::addr_of_mut!(p_x).cast(),
                std::ptr::addr_of_mut!(p_dy).cast(),
                std::ptr::addr_of_mut!(p_a).cast(),
                std::ptr::addr_of_mut!(p_b).cast(),
                std::ptr::addr_of_mut!(p_sc).cast(),
                std::ptr::addr_of_mut!(p_da).cast(),
                std::ptr::addr_of_mut!(p_db).cast(),
            ];
            unsafe {
                stream
                    .launch_kernel(&mut mod_ab, k_ab.name(), &cfg_ab, &mut args_ab)
                    .expect("launch ab");
            }
            stream.synchronize().expect("sync ab");

            let mut got_da = vec![0.0f32; rank * k];
            let mut got_db = vec![0.0f32; n * rank];
            d_da.copy_to_host(&mut got_da).expect("copy da");
            d_db.copy_to_host(&mut got_db).expect("copy db");
            let err_da = got_da
                .iter()
                .zip(&exp_da)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let err_db = got_db
                .iter()
                .zip(&exp_db)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(err_da < 1e-4, "dA max_err={err_da} >= 1e-4");
            assert!(err_db < 1e-4, "dB max_err={err_db} >= 1e-4");
        }
    }
}
