use super::*;
use trueno_gpu::driver::{CudaContext, CudaStream, GpuBuffer};
use trueno_gpu::kernels::QWEN4_ARGMAX_NAN_SENTINEL;

fn f32_to_bf16(v: f32) -> u16 {
    (v.to_bits() >> 16) as u16
}

fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits(u32::from(b) << 16)
}

#[test]
#[ignore = "requires CUDA GPU"]
fn test_qwen4_b2_fast_kernels_compile_and_gpu_parity() {
    let ctx = CudaContext::new(0).expect("CUDA GPU required");
    let stream = CudaStream::new(&ctx).expect("stream");
    let cfg = Qwen4B2Config::new(64, 32, 8, 2, 4, 32, 2, 16, 4, 32, 300, 1e-6).expect("cfg");
    let mut k = Qwen4B2FastKernels::compile(&ctx, cfg).expect("compile all 12 B=2 PTX kernels");
    assert_eq!(k.config(), cfg);
    assert_eq!(k.plan(), plan_b2_layer_kernels(&cfg));

    // 1. Real GPU parity for run_init_streams
    let x_host: Vec<f32> = (0..64).map(|i| (i as f32 - 31.5) * 0.125).collect();
    let d_x = GpuBuffer::from_host(&ctx, &x_host).expect("d_x");
    let mut d_streams = GpuBuffer::from_host(&ctx, &vec![-99.0f32; 4 * 64]).expect("d_streams");
    k.run_init_streams(&stream, &d_x, &mut d_streams)
        .expect("run_init_streams");
    let mut out_streams = vec![0.0f32; 4 * 64];
    d_streams
        .copy_to_host(&mut out_streams)
        .expect("copy streams");
    for s in 0..4 {
        for j in 0..64 {
            assert!(
                (out_streams[s * 64 + j] - x_host[j]).abs() < 1e-6,
                "stream {s} idx {j} mismatch"
            );
        }
    }

    // 2. Real GPU parity for run_lm_head_argmax (BF16 GEMV + 4B device argmax + lowest-index tie)
    let (v, h) = (300usize, 64usize);
    let mut w_bf16 = vec![0u16; v * h];
    for r in 0..v {
        for c in 0..h {
            let val = if r == 77 || r == 211 {
                // Force an exact tie at max value between row 77 and row 211 -> must return 77
                if c == 0 {
                    2.0
                } else {
                    0.0
                }
            } else {
                (((r * 13 + c * 7) % 19) as f32 - 9.0) * 0.01
            };
            w_bf16[r * h + c] = f32_to_bf16(val);
        }
    }
    let mut x_lm = vec![0.0f32; h];
    x_lm[0] = 1.5;
    for (i, slot) in x_lm.iter_mut().enumerate().skip(1) {
        *slot = (i as f32) * 0.005;
    }
    let cpu_logits: Vec<f32> = (0..v)
        .map(|r| {
            (0..h)
                .map(|c| bf16_to_f32(w_bf16[r * h + c]) * x_lm[c])
                .sum::<f32>()
        })
        .collect();
    let d_xlm = GpuBuffer::from_host(&ctx, &x_lm).expect("d_xlm");
    let d_w = GpuBuffer::from_host(&ctx, &w_bf16).expect("d_w");
    let mut d_logits = GpuBuffer::from_host(&ctx, &vec![0.0f32; v]).expect("d_logits");
    let mut d_id = GpuBuffer::from_host(&ctx, &[0u32]).expect("d_id");
    let tok = k
        .run_lm_head_argmax(&stream, &d_xlm, &d_w, &mut d_logits, &mut d_id)
        .expect("run_lm_head_argmax");
    assert_eq!(
        tok, 77,
        "lowest-index tie breaker must pick row 77 over 211"
    );
    let mut gpu_logits = vec![0.0f32; v];
    d_logits.copy_to_host(&mut gpu_logits).expect("copy logits");
    for r in 0..v {
        assert!(
            (gpu_logits[r] - cpu_logits[r]).abs() < 1e-4,
            "logit[{r}] gpu={} cpu={}",
            gpu_logits[r],
            cpu_logits[r]
        );
    }

    // 3. NaN fail-closed -> QWEN4_ARGMAX_NAN_SENTINEL
    x_lm[0] = f32::NAN;
    let d_xnan = GpuBuffer::from_host(&ctx, &x_lm).expect("d_xnan");
    let nan_tok = k
        .run_lm_head_argmax(&stream, &d_xnan, &d_w, &mut d_logits, &mut d_id)
        .expect("run_lm_head_argmax nan");
    assert_eq!(nan_tok, QWEN4_ARGMAX_NAN_SENTINEL);
}
