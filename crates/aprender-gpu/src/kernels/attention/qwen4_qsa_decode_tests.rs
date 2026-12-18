use super::{Qwen4QsaGqaDecodeGateKernel, Qwen4QsaPrepKvAppendKernel};
use crate::driver::{CudaContext, CudaModule, CudaStream, GpuBuffer, LaunchConfig};
use crate::kernels::Kernel;

#[test]
fn qsa_decode_kernels_emit_valid_ptx_and_fixed_grids() {
    let k1 = Qwen4QsaPrepKvAppendKernel::new(16, 2, 256, 64, 4096, 1e-6);
    assert_eq!(k1.grid(), (18, 1, 1));
    assert_eq!(k1.block(), (256, 1, 1));
    assert_eq!(k1.shared_mem_bytes(), 2048);
    assert!(k1.emit_ptx().contains(".entry qwen4_qsa_prep_kv_append"));

    let k2 = Qwen4QsaGqaDecodeGateKernel::new(16, 2, 256, 4096);
    assert_eq!(k2.grid(), (16, 1, 1));
    assert_eq!(k2.block(), (256, 1, 1));
    assert_eq!(k2.shared_mem_bytes(), 1024);
    assert!(k2.emit_ptx().contains(".entry qwen4_qsa_gqa_decode_gate"));
}

#[test]
#[should_panic(expected = "invalid GQA head counts")]
fn qsa_prep_refuses_non_divisible_gqa_heads() {
    let _ = Qwen4QsaPrepKvAppendKernel::new(15, 2, 256, 64, 128, 1e-6);
}

#[test]
#[should_panic(expected = "head_dim must be pow2 in 32..=512")]
fn qsa_gqa_refuses_non_pow2_head_dim() {
    let _ = Qwen4QsaGqaDecodeGateKernel::new(16, 2, 192, 128);
}

#[test]
#[should_panic(expected = "head dims overflow")]
fn qsa_prep_refuses_n_heads_plus_n_kv_overflow() {
    let _ = Qwen4QsaPrepKvAppendKernel::new(u32::MAX, 1, 32, 0, 1, 1e-6);
}

#[test]
#[should_panic(expected = "head dims overflow")]
fn qsa_prep_refuses_n_heads_mul_head_dim_overflow() {
    let _ = Qwen4QsaPrepKvAppendKernel::new(1 << 25, 1, 256, 0, 1, 1e-6);
}

#[test]
#[should_panic(expected = "kv cache overflow")]
fn qsa_prep_refuses_kv_cache_overflow() {
    let _ = Qwen4QsaPrepKvAppendKernel::new(16, 2, 256, 64, u32::MAX, 1e-6);
}

#[test]
#[should_panic(expected = "invalid GQA head counts")]
fn qsa_gqa_refuses_n_heads_mul_head_dim_overflow() {
    let _ = Qwen4QsaGqaDecodeGateKernel::new(1 << 25, 1, 256, 1);
}

#[test]
#[should_panic(expected = "kv cache overflow")]
fn qsa_gqa_refuses_kv_cache_overflow() {
    let _ = Qwen4QsaGqaDecodeGateKernel::new(16, 2, 256, u32::MAX);
}

fn cpu_rms_norm_rope(
    raw: &[f32],
    w: &[f32],
    cos: &[f32],
    sin: &[f32],
    rot: usize,
    eps: f32,
) -> Vec<f32> {
    let hd = raw.len();
    let ms: f32 = raw.iter().map(|v| v * v).sum::<f32>() / hd as f32;
    let inv = 1.0 / (ms + eps).sqrt();
    let normed: Vec<f32> = raw.iter().zip(w).map(|(x, g)| x * inv * g).collect();
    let half = rot / 2;
    let mut out = normed.clone();
    for d in 0..half {
        out[d] = normed[d] * cos[d] - normed[d + half] * sin[d];
        out[d + half] = normed[d + half] * cos[d + half] + normed[d] * sin[d + half];
    }
    out
}

fn cpu_qsa_step(
    n_heads: usize,
    n_kv: usize,
    hd: usize,
    rot: usize,
    eps: f32,
    pos: usize,
    q_raw: &[f32],
    k_raw: &[f32],
    v_raw: &[f32],
    q_norm: &[f32],
    k_norm: &[f32],
    cos_t: &[f32],
    sin_t: &[f32],
    gate: &[f32],
    k_cache: &mut [f32],
    v_cache: &mut [f32],
) -> Vec<f32> {
    let mut q_out = vec![0.0f32; n_heads * hd];
    for h in 0..n_heads {
        let r = cpu_rms_norm_rope(&q_raw[h * hd..(h + 1) * hd], q_norm, cos_t, sin_t, rot, eps);
        q_out[h * hd..(h + 1) * hd].copy_from_slice(&r);
    }
    for kh in 0..n_kv {
        let r = cpu_rms_norm_rope(
            &k_raw[kh * hd..(kh + 1) * hd],
            k_norm,
            cos_t,
            sin_t,
            rot,
            eps,
        );
        let dst = (pos * n_kv + kh) * hd;
        k_cache[dst..dst + hd].copy_from_slice(&r);
        v_cache[dst..dst + hd].copy_from_slice(&v_raw[kh * hd..(kh + 1) * hd]);
    }
    let scale = 1.0 / (hd as f32).sqrt();
    let group = n_heads / n_kv;
    let mut out = vec![0.0f32; n_heads * hd];
    for h in 0..n_heads {
        let kh = h / group;
        let qh = &q_out[h * hd..(h + 1) * hd];
        let scores: Vec<f32> = (0..=pos)
            .map(|t| {
                let base = (t * n_kv + kh) * hd;
                qh.iter()
                    .zip(&k_cache[base..base + hd])
                    .map(|(a, b)| a * b)
                    .sum::<f32>()
                    * scale
            })
            .collect();
        let max_s = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = scores.iter().map(|&s| (s - max_s).exp()).collect();
        let sum_e: f32 = exps.iter().sum();
        for d in 0..hd {
            let mut acc = 0.0f32;
            for (t, &w) in exps.iter().enumerate() {
                acc += (w / sum_e) * v_cache[(t * n_kv + kh) * hd + d];
            }
            let sig = 1.0 / (1.0 + (-gate[h * hd + d]).exp());
            out[h * hd + d] = acc * sig;
        }
    }
    out
}

#[test]
fn qsa_prep_kv_append_and_gqa_decode_gate_match_cpu_over_5_tokens_on_cuda() {
    let Ok(ctx) = CudaContext::new(0) else {
        return;
    };
    let stream = CudaStream::new(&ctx).expect("stream");
    let (nh, nkv, hd, rot, max_seq, eps) = (16usize, 2usize, 256usize, 64usize, 16usize, 1e-6f32);
    let q_norm: Vec<f32> = (0..hd).map(|i| 0.9 + (i % 7) as f32 * 0.03).collect();
    let k_norm: Vec<f32> = (0..hd).map(|i| 0.85 + (i % 5) as f32 * 0.04).collect();
    let mut cos_all = vec![0.0f32; max_seq * rot];
    let mut sin_all = vec![0.0f32; max_seq * rot];
    for t in 0..max_seq {
        for d in 0..rot / 2 {
            let ang = (t as f32) * 0.17 / ((d + 1) as f32);
            cos_all[t * rot + d] = ang.cos();
            cos_all[t * rot + d + rot / 2] = ang.cos();
            sin_all[t * rot + d] = ang.sin();
            sin_all[t * rot + d + rot / 2] = ang.sin();
        }
    }

    let k1 = Qwen4QsaPrepKvAppendKernel::new(
        nh as u32,
        nkv as u32,
        hd as u32,
        rot as u32,
        max_seq as u32,
        eps,
    );
    let k2 = Qwen4QsaGqaDecodeGateKernel::new(nh as u32, nkv as u32, hd as u32, max_seq as u32);
    let mut m1 = CudaModule::from_ptx(&ctx, &k1.emit_ptx()).expect("m1");
    let mut m2 = CudaModule::from_ptx(&ctx, &k2.emit_ptx()).expect("m2");

    let d_qn = GpuBuffer::from_host(&ctx, &q_norm).expect("qn");
    let d_kn = GpuBuffer::from_host(&ctx, &k_norm).expect("kn");
    let d_cos = GpuBuffer::from_host(&ctx, &cos_all).expect("cos");
    let d_sin = GpuBuffer::from_host(&ctx, &sin_all).expect("sin");
    let d_kc = GpuBuffer::<f32>::new(&ctx, max_seq * nkv * hd).expect("kc");
    let d_vc = GpuBuffer::<f32>::new(&ctx, max_seq * nkv * hd).expect("vc");
    let d_qo = GpuBuffer::<f32>::new(&ctx, nh * hd).expect("qo");
    let d_out = GpuBuffer::<f32>::new(&ctx, nh * hd).expect("out");
    let mut d_pos = GpuBuffer::from_host(&ctx, &[0u32]).expect("pos");

    let mut cpu_kc = vec![0.0f32; max_seq * nkv * hd];
    let mut cpu_vc = vec![0.0f32; max_seq * nkv * hd];

    for pos in 0..5usize {
        let q_raw: Vec<f32> = (0..nh * hd)
            .map(|i| (((i + pos * 19) % 23) as f32 - 11.0) * 0.04)
            .collect();
        let k_raw: Vec<f32> = (0..nkv * hd)
            .map(|i| (((i + pos * 13) % 19) as f32 - 9.0) * 0.05)
            .collect();
        let v_raw: Vec<f32> = (0..nkv * hd)
            .map(|i| (((i + pos * 7) % 17) as f32 - 8.0) * 0.06)
            .collect();
        let gate: Vec<f32> = (0..nh * hd)
            .map(|i| (((i + pos * 11) % 15) as f32 - 7.0) * 0.1)
            .collect();
        let cpu_out = cpu_qsa_step(
            nh,
            nkv,
            hd,
            rot,
            eps,
            pos,
            &q_raw,
            &k_raw,
            &v_raw,
            &q_norm,
            &k_norm,
            &cos_all[pos * rot..(pos + 1) * rot],
            &sin_all[pos * rot..(pos + 1) * rot],
            &gate,
            &mut cpu_kc,
            &mut cpu_vc,
        );

        let d_qr = GpuBuffer::from_host(&ctx, &q_raw).expect("qr");
        let d_kr = GpuBuffer::from_host(&ctx, &k_raw).expect("kr");
        let d_vr = GpuBuffer::from_host(&ctx, &v_raw).expect("vr");
        let d_gt = GpuBuffer::from_host(&ctx, &gate).expect("gt");
        d_pos.copy_from_host(&[pos as u32]).expect("pos upd");

        let mut a1: [*mut std::ffi::c_void; 11] = [
            &mut d_qr.as_ptr() as *mut _ as *mut _,
            &mut d_kr.as_ptr() as *mut _ as *mut _,
            &mut d_vr.as_ptr() as *mut _ as *mut _,
            &mut d_qn.as_ptr() as *mut _ as *mut _,
            &mut d_kn.as_ptr() as *mut _ as *mut _,
            &mut d_cos.as_ptr() as *mut _ as *mut _,
            &mut d_sin.as_ptr() as *mut _ as *mut _,
            &mut d_pos.as_ptr() as *mut _ as *mut _,
            &mut d_qo.as_ptr() as *mut _ as *mut _,
            &mut d_kc.as_ptr() as *mut _ as *mut _,
            &mut d_vc.as_ptr() as *mut _ as *mut _,
        ];
        let mut a2: [*mut std::ffi::c_void; 6] = [
            &mut d_qo.as_ptr() as *mut _ as *mut _,
            &mut d_kc.as_ptr() as *mut _ as *mut _,
            &mut d_vc.as_ptr() as *mut _ as *mut _,
            &mut d_gt.as_ptr() as *mut _ as *mut _,
            &mut d_pos.as_ptr() as *mut _ as *mut _,
            &mut d_out.as_ptr() as *mut _ as *mut _,
        ];
        let c1 = LaunchConfig {
            grid: k1.grid(),
            block: k1.block(),
            shared_mem: k1.shared_mem_bytes(),
        };
        let c2 = LaunchConfig {
            grid: k2.grid(),
            block: k2.block(),
            shared_mem: k2.shared_mem_bytes(),
        };
        unsafe {
            stream
                .launch_kernel(&mut m1, k1.name(), &c1, &mut a1)
                .expect("k1");
            stream
                .launch_kernel(&mut m2, k2.name(), &c2, &mut a2)
                .expect("k2");
        }
        stream.synchronize().expect("sync");

        let mut gpu_out = vec![0.0f32; nh * hd];
        d_out.copy_to_host(&mut gpu_out).expect("d2h");
        let max_err = gpu_out
            .iter()
            .zip(&cpu_out)
            .map(|(g, c)| (g - c).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-4, "pos={pos} max_err={max_err}");
    }
}
