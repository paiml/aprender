use super::*;
use crate::qwen4_b2_plan::Qwen4B2Config;
use trueno_gpu::driver::{CudaContext, CudaStream, GpuBuffer};

fn quantize_q8_0_mat(rows: usize, cols: usize, seed: usize) -> (Vec<u8>, Vec<f32>) {
    let mut raw = Vec::with_capacity(rows * (cols / 32) * 34);
    let mut deq = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        let vals: Vec<f32> = (0..cols)
            .map(|c| (((r * 11 + c * 5 + seed) % 29) as f32 - 14.0) * 0.03)
            .collect();
        for blk in vals.chunks_exact(32) {
            let amax = blk.iter().fold(0.0f32, |a, &x| a.max(x.abs()));
            let d = if amax == 0.0 { 0.0 } else { amax / 127.0 };
            let db = half::f16::from_f32(d).to_bits();
            let df = half::f16::from_bits(db).to_f32();
            raw.extend_from_slice(&db.to_le_bytes());
            for &x in blk {
                let q = if df == 0.0 {
                    0i8
                } else {
                    (x / df).round().clamp(-127.0, 127.0) as i8
                };
                raw.push(q as u8);
                deq.push(f32::from(q) * df);
            }
        }
    }
    (raw, deq)
}

#[test]
#[ignore = "requires CUDA GPU"]
fn test_qwen4_b2_hc_and_q8_gemv2_all_5_kernels_gpu_parity() {
    let ctx = CudaContext::new(0).expect("CUDA GPU required");
    let stream = CudaStream::new(&ctx).expect("stream");
    let (h, c, lr, eps) = (64usize, 4usize, 32usize, 1e-6f32);
    let cfg = Qwen4B2Config::new(
        h as u32, 32, 4, 2, c as u32, lr as u32, 2, 8, 4, 32, 128, eps,
    )
    .expect("cfg");
    let mut k = Qwen4B2FastKernels::compile(&ctx, cfg).expect("compile");

    // 1. run_per_stream_rms (per-stream weight [c * h])
    let x_rms: Vec<f32> = (0..c * h)
        .map(|i| ((i as f32) * 0.13).sin() * 1.5)
        .collect();
    let w_rms: Vec<f32> = (0..c * h)
        .map(|i| 0.8 + ((i as f32) * 0.05).cos() * 0.2)
        .collect();
    let mut cpu_rms = vec![0.0f32; c * h];
    for s in 0..c {
        let ss: f32 = (0..h).map(|j| x_rms[s * h + j] * x_rms[s * h + j]).sum();
        let inv = 1.0 / (ss / h as f32 + eps).sqrt();
        for j in 0..h {
            cpu_rms[s * h + j] = x_rms[s * h + j] * inv * w_rms[s * h + j];
        }
    }
    let dx_rms = GpuBuffer::from_host(&ctx, &x_rms).expect("x_rms");
    let dw_rms = GpuBuffer::from_host(&ctx, &w_rms).expect("w_rms");
    let mut do_rms = GpuBuffer::from_host(&ctx, &vec![0.0f32; c * h]).expect("o_rms");
    run_per_stream_rms(&mut k, &stream, &dx_rms, &dw_rms, &mut do_rms).expect("per_stream_rms");
    let mut go_rms = vec![0.0f32; c * h];
    do_rms.copy_to_host(&mut go_rms).expect("copy rms");
    for i in 0..c * h {
        assert!(
            (go_rms[i] - cpu_rms[i]).abs() < 1e-4,
            "rms[{i}] gpu={} cpu={}",
            go_rms[i],
            cpu_rms[i]
        );
    }

    // 2. run_hc_post_down
    let di: Vec<f32> = (0..lr + c).map(|i| (i as f32 - 18.0) * 0.15).collect();
    let d_di = GpuBuffer::from_host(&ctx, &di).expect("di");
    let mut d_low = GpuBuffer::from_host(&ctx, &vec![0.0f32; lr]).expect("low");
    let mut d_inj = GpuBuffer::from_host(&ctx, &vec![0.0f32; c]).expect("inj");
    run_hc_post_down(&mut k, &stream, &d_di, &mut d_low, &mut d_inj).expect("hc_post_down");
    let (mut g_low, mut g_inj) = (vec![0.0f32; lr], vec![0.0f32; c]);
    d_low.copy_to_host(&mut g_low).expect("copy low");
    d_inj.copy_to_host(&mut g_inj).expect("copy inj");
    for i in 0..lr {
        let s = di[i] / c as f32;
        let exp = s / (1.0 + (-s).exp());
        assert!(
            (g_low[i] - exp).abs() < 1e-4,
            "low[{i}] gpu={} cpu={exp}",
            g_low[i]
        );
    }
    for i in 0..c {
        let s = di[lr + i] / c as f32;
        let exp = 2.0 / (1.0 + (-s).exp());
        assert!(
            (g_inj[i] - exp).abs() < 1e-4,
            "inj[{i}] gpu={} cpu={exp}",
            g_inj[i]
        );
    }

    // 3. run_hc_stream_mix_sum (per-stream-per-elem mix [c * h], out[j] = (1/c) * sum_s sigmoid(mix[s*h+j]) * xn[s*h+j])
    let mix: Vec<f32> = (0..c * h)
        .map(|i| ((i as f32) * 0.11).cos() * 1.2)
        .collect();
    let d_mix = GpuBuffer::from_host(&ctx, &mix).expect("mix");
    let mut d_mo = GpuBuffer::from_host(&ctx, &vec![0.0f32; h]).expect("mo");
    run_hc_stream_mix_sum(&mut k, &stream, &d_mix, &dx_rms, &mut d_mo).expect("hc_stream_mix");
    let mut g_mo = vec![0.0f32; h];
    d_mo.copy_to_host(&mut g_mo).expect("copy mo");
    for j in 0..h {
        let sum: f32 = (0..c)
            .map(|s| {
                let m = mix[s * h + j];
                (1.0 / (1.0 + (-m).exp())) * x_rms[s * h + j]
            })
            .sum();
        let exp = sum / c as f32;
        assert!(
            (g_mo[j] - exp).abs() < 1e-4,
            "mix[{j}] gpu={} cpu={exp}",
            g_mo[j]
        );
    }

    // 4 & 5. run_q8_gemv2 for BOTH small-N (n=32 <= 128 -> 1warp) AND large-N (n=160 > 128 -> 4warp)
    let x0: Vec<f32> = (0..h).map(|i| ((i as f32) * 0.17).sin() * 0.5).collect();
    let x1: Vec<f32> = (0..h).map(|i| ((i as f32) * 0.23).cos() * 0.5).collect();
    let dx0 = GpuBuffer::from_host(&ctx, &x0).expect("x0");
    let dx1 = GpuBuffer::from_host(&ctx, &x1).expect("x1");
    for (n_out, seed) in [(32usize, 7usize), (160usize, 19usize)] {
        let (w_raw, w_deq) = quantize_q8_0_mat(n_out, h, seed);
        let d_w = GpuBuffer::from_host(&ctx, &w_raw).expect("w");
        let mut dy0 = GpuBuffer::from_host(&ctx, &vec![0.0f32; n_out]).expect("y0");
        let mut dy1 = GpuBuffer::from_host(&ctx, &vec![0.0f32; n_out]).expect("y1");
        run_q8_gemv2(
            &mut k,
            &stream,
            h as u32,
            n_out as u32,
            &d_w,
            &dx0,
            &dx1,
            &mut dy0,
            &mut dy1,
        )
        .expect("run_q8_gemv2");
        let (mut gy0, mut gy1) = (vec![0.0f32; n_out], vec![0.0f32; n_out]);
        dy0.copy_to_host(&mut gy0).expect("copy y0");
        dy1.copy_to_host(&mut gy1).expect("copy y1");
        for r in 0..n_out {
            let e0: f32 = (0..h).map(|j| w_deq[r * h + j] * x0[j]).sum();
            let e1: f32 = (0..h).map(|j| w_deq[r * h + j] * x1[j]).sum();
            assert!(
                (gy0[r] - e0).abs() < 1e-3,
                "n={n_out} y0[{r}] gpu={} cpu={e0}",
                gy0[r]
            );
            assert!(
                (gy1[r] - e1).abs() < 1e-3,
                "n={n_out} y1[{r}] gpu={} cpu={e1}",
                gy1[r]
            );
        }
    }
}
