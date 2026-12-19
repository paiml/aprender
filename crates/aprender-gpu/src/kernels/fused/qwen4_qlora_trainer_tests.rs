use super::*;

#[test]
fn qlora_hyperparams_default_matches_qwen4_contract() {
    let hp = QloraHyperparams::qwen4_default();
    assert_eq!(hp.lora_rank(), 16);
    assert!((hp.lora_scale() - 2.0).abs() < 1e-6);
    let rebuilt = QloraHyperparams::new(2e-4, 0.9, 0.999, 1e-8, 0.01, 32.0, 16)
        .expect("default params must validate");
    assert_eq!(rebuilt, hp);
}

#[test]
fn qlora_hyperparams_rejects_invalid_domains() {
    // Inclusive boundary accepts: beta1=0.0, beta2=0.0, weight_decay=0.0, lora_rank=1 and 65_535.
    assert!(QloraHyperparams::new(1e-3, 0.0, 0.0, 1e-8, 0.0, 32.0, 1).is_ok());
    assert!(QloraHyperparams::new(1e-3, 0.0, 0.0, 1e-8, 0.0, 32.0, 65_535).is_ok());
    // Negative lr/eps/lora_alpha rejected (kills `v > 0.0 -> v != 0.0`).
    assert!(QloraHyperparams::new(-1e-3, 0.9, 0.999, 1e-8, 0.0, 32.0, 16).is_err());
    assert!(QloraHyperparams::new(1e-3, 0.9, 0.999, -1e-8, 0.0, 32.0, 16).is_err());
    assert!(QloraHyperparams::new(1e-3, 0.9, 0.999, 1e-8, 0.0, -32.0, 16).is_err());
    assert!(QloraHyperparams::new(1e-3, 0.9, 1.0, 1e-8, 0.0, 32.0, 16).is_err());
    assert!(QloraHyperparams::new(0.0, 0.9, 0.999, 1e-8, 0.0, 32.0, 16).is_err());
    assert!(QloraHyperparams::new(f32::NAN, 0.9, 0.999, 1e-8, 0.0, 32.0, 16).is_err());
    assert!(QloraHyperparams::new(f32::INFINITY, 0.9, 0.999, 1e-8, 0.0, 32.0, 16).is_err());
    assert!(QloraHyperparams::new(1e-3, 1.0, 0.999, 1e-8, 0.0, 32.0, 16).is_err());
    assert!(QloraHyperparams::new(1e-3, f32::INFINITY, 0.999, 1e-8, 0.0, 32.0, 16).is_err());
    assert!(QloraHyperparams::new(1e-3, 0.9, -0.1, 1e-8, 0.0, 32.0, 16).is_err());
    assert!(QloraHyperparams::new(1e-3, 0.9, f32::INFINITY, 1e-8, 0.0, 32.0, 16).is_err());
    assert!(QloraHyperparams::new(1e-3, 0.9, 0.999, 0.0, 0.0, 32.0, 16).is_err());
    assert!(QloraHyperparams::new(1e-3, 0.9, 0.999, f32::INFINITY, 0.0, 32.0, 16).is_err());
    assert!(QloraHyperparams::new(1e-3, 0.9, 0.999, 1e-8, -0.01, 32.0, 16).is_err());
    assert!(QloraHyperparams::new(1e-3, 0.9, 0.999, 1e-8, f32::INFINITY, 32.0, 16).is_err());
    assert!(QloraHyperparams::new(1e-3, 0.9, 0.999, 1e-8, 0.0, 0.0, 16).is_err());
    assert!(QloraHyperparams::new(1e-3, 0.9, 0.999, 1e-8, 0.0, f32::INFINITY, 16).is_err());
    assert!(QloraHyperparams::new(1e-3, 0.9, 0.999, 1e-8, 0.0, 32.0, 0).is_err());
    assert!(QloraHyperparams::new(1e-3, 0.9, 0.999, 1e-8, 0.0, 32.0, 65_536).is_err());
}

#[test]
fn mse_loss_and_grad_matches_hand_computed_values() {
    let (loss, grad) = mse_loss_and_grad(&[3.0, -1.0], &[1.0, 1.0]).expect("mse");
    // ((3-1)^2 + (-1-1)^2) / 2 = (4 + 4) / 2 = 4.0
    assert!((loss - 4.0).abs() < 1e-6, "loss={loss}");
    // (2/2) * (pred - target) = [2.0, -2.0]
    assert!((grad[0] - 2.0).abs() < 1e-6);
    assert!((grad[1] + 2.0).abs() < 1e-6);
    // n=1 has scale = 2.0 != 1.0 (kills `grad.push(scale * d) -> grad.push(d)`).
    let (loss1, grad1) = mse_loss_and_grad(&[3.0], &[1.0]).expect("mse n=1");
    assert!((loss1 - 4.0).abs() < 1e-6, "loss1={loss1}");
    assert!((grad1[0] - 4.0).abs() < 1e-6, "grad1={grad1:?}");
    assert!(mse_loss_and_grad(&[], &[]).is_err());
    assert!(mse_loss_and_grad(&[1.0], &[1.0, 2.0]).is_err());
    // pred.len() > target.len() kills `!= -> <` at :50.
    assert!(mse_loss_and_grad(&[1.0, 2.0], &[1.0]).is_err());
}

#[test]
fn validate_qlora_layer_dims_checks_every_boundary() {
    // Valid: m=4, n=32, k=64, r=8 -> w=1024, s=32, a=512, b=256
    assert!(validate_qlora_layer_dims(4, 32, 64, 8, 1024, 32, 512, 256).is_ok());
    // Exact inclusive bounds: r=1, m=65_535, r=65_535 accepted.
    assert!(validate_qlora_layer_dims(1, 1, 64, 1, 32, 1, 64, 1).is_ok());
    assert!(validate_qlora_layer_dims(65_535, 32, 64, 8, 1024, 32, 512, 256).is_ok());
    assert!(validate_qlora_layer_dims(1, 1, 64, 65_535, 32, 1, 65_535 * 64, 65_535).is_ok());
    assert!(validate_qlora_layer_dims(0, 32, 64, 8, 1024, 32, 512, 256).is_err());
    assert!(validate_qlora_layer_dims(65_536, 32, 64, 8, 1024, 32, 512, 256).is_err());
    assert!(validate_qlora_layer_dims(4, 0, 64, 8, 0, 0, 512, 0).is_err());
    assert!(validate_qlora_layer_dims(4, 32, 0, 8, 0, 0, 0, 256).is_err());
    // k=32 is a multiple of 32 but NOT 64 (kills is_multiple_of(64) -> is_multiple_of(32)).
    assert!(validate_qlora_layer_dims(4, 32, 32, 8, 512, 0, 256, 256).is_err());
    assert!(validate_qlora_layer_dims(4, 32, 60, 8, 960, 0, 480, 256).is_err());
    assert!(validate_qlora_layer_dims(4, 32, 64, 0, 1024, 32, 0, 0).is_err());
    assert!(
        validate_qlora_layer_dims(4, 32, 64, 65_536, 1024, 32, 65_536 * 64, 32 * 65_536).is_err()
    );
    // Checked u32 adapter element overflow: r*k > u32::MAX and n*r > u32::MAX.
    assert_eq!(
        validate_qlora_layer_dims(1, 1, 131_072, 65_535, 65_536, 2048, 0, 65_535),
        Err("QLoRA adapter size overflows u32")
    );
    assert_eq!(
        validate_qlora_layer_dims(
            1,
            131_072,
            64,
            65_535,
            131_072 * 32,
            131_072,
            65_535 * 64,
            0
        ),
        Err("QLoRA adapter size overflows u32")
    );
    // Buffer length mismatches
    assert!(validate_qlora_layer_dims(4, 32, 64, 8, 1023, 32, 512, 256).is_err());
    assert!(validate_qlora_layer_dims(4, 32, 64, 8, 1024, 31, 512, 256).is_err());
    assert!(validate_qlora_layer_dims(4, 32, 64, 8, 1024, 32, 511, 256).is_err());
    assert!(validate_qlora_layer_dims(4, 32, 64, 8, 1024, 32, 512, 255).is_err());
}

#[cfg(feature = "cuda")]
fn quantize_nf4_fixture(weights: &[f32], n: usize, k: usize) -> (Vec<u8>, Vec<f32>) {
    use crate::kernels::quantize::{NF4_BLOCK_SIZE, NF4_LUT};
    let num_blocks = k / NF4_BLOCK_SIZE;
    let mut packed = vec![0u8; n * (k / 2)];
    let mut scales = vec![0.0f32; n * num_blocks];
    for row in 0..n {
        for blk in 0..num_blocks {
            let base = row * k + blk * NF4_BLOCK_SIZE;
            let absmax = weights[base..base + NF4_BLOCK_SIZE]
                .iter()
                .fold(0.0f32, |a, &v| a.max(v.abs()))
                .max(1e-8);
            scales[row * num_blocks + blk] = absmax;
            for j in 0..(NF4_BLOCK_SIZE / 2) {
                let mut q = [0u8; 2];
                for p in 0..2 {
                    let v = weights[base + 2 * j + p] / absmax;
                    let (idx, _) = NF4_LUT
                        .iter()
                        .enumerate()
                        .min_by(|(_, a), (_, b)| ((*a - v).abs()).total_cmp(&((*b - v).abs())))
                        .expect("non-empty LUT");
                    q[p] = idx as u8;
                }
                packed[row * (k / 2) + blk * (NF4_BLOCK_SIZE / 2) + j] =
                    (q[0] & 0xF) | ((q[1] & 0xF) << 4);
            }
        }
    }
    (packed, scales)
}

#[cfg(feature = "cuda")]
#[ignore = "requires CUDA GPU"]
#[test]
fn qwen4_qlora_layer_converges_over_50_steps_on_cuda_with_frozen_nf4_base() {
    use crate::driver::CudaContext;
    let ctx = CudaContext::new(0).expect("CUDA device 0 required");
    let (m, n, k, r) = (4u32, 32u32, 64u32, 8u32);
    let (mu, nu, ku, ru) = (m as usize, n as usize, k as usize, r as usize);

    let w_raw: Vec<f32> = (0..nu * ku)
        .map(|i| (((i * 13 + 5) % 23) as f32 - 11.0) * 0.05)
        .collect();
    let (w_nf4, scales) = quantize_nf4_fixture(&w_raw, nu, ku);
    let init_a: Vec<f32> = (0..ru * ku)
        .map(|i| (((i * 7 + 1) % 17) as f32 - 8.0) * 0.02)
        .collect();
    let init_b = vec![0.0f32; nu * ru];
    let x: Vec<f32> = (0..mu * ku)
        .map(|i| (((i * 5 + 3) % 19) as f32 - 9.0) * 0.1)
        .collect();
    let target: Vec<f32> = (0..mu * nu)
        .map(|i| (((i * 11 + 2) % 13) as f32 - 6.0) * 0.15)
        .collect();

    let hp = QloraHyperparams::new(1e-2, 0.9, 0.999, 1e-8, 0.0, 16.0, r).expect("hp");
    let mut layer =
        Qwen4QloraLayer::new(&ctx, m, n, k, &w_nf4, &scales, &init_a, &init_b, hp).expect("layer");

    let first = layer.step_mse(&x, &target).expect("step 1");
    assert_eq!(first.step, 1);
    let mut last = first;
    for _ in 2..=50 {
        last = layer.step_mse(&x, &target).expect("step");
    }
    assert_eq!(last.step, 50);
    assert!(
        last.mse_loss < first.mse_loss * 0.25,
        "QLoRA 50-step convergence failed: step1={} step50={}",
        first.mse_loss,
        last.mse_loss
    );
    assert_eq!(
        layer.base_nf4_host().expect("read base"),
        w_nf4,
        "frozen NF4 base weights must remain bit-exact after 50 QLoRA steps"
    );
}
