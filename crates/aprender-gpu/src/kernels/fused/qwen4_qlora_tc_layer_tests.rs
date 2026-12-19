use super::*;

#[test]
fn estimate_tc_qlora_vram_bytes_matches_hand_computed_qwen4_layer() {
    // M=512, N=2048, K=2048, R=16:
    // nf4 = 2048*1024 + 2048*32*4 = 2,097,152 + 262,144 = 2,359,296
    // w_f16_scratch = 2048*2048*2 = 8,388,608
    // act = (2*(512*2048 + 512*2048) + 512*2048)*4 + (512*2048 + 512*2048)*2
    //     = 5*1,048,576*4 + 2*1,048,576*2 = 20,971,520 + 4,194,304 = 25,165,824
    // lora_opt = 4*(16*2048 + 2048*16)*4 + 2*512*16*4 = 1,048,576 + 65,536 = 1,114,112
    // total = 37,027,840 (~35.3 MiB vs bitsandbytes 109.7 MB!)
    let vram = estimate_tc_qlora_vram_bytes(512, 2048, 2048, 16);
    assert_eq!(vram, 37_027_840);
    // Distinct (m, n, k, r) = (32, 128, 256, 8) kills dimension swaps in VRAM formula.
    let vram2 = estimate_tc_qlora_vram_bytes(32, 128, 256, 8);
    let expected2 = (128 * 128 + 128 * 4 * 4)
        + (128 * 256 * 2)
        + ((2 * (32 * 256 + 32 * 128) + 32 * 128) * 4 + (32 * 256 + 32 * 128) * 2)
        + (4 * (8 * 256 + 128 * 8) * 4 + 2 * 32 * 8 * 4);
    assert_eq!(vram2, expected2);
    // Large u32 inputs must saturate cleanly without u64 debug-overflow panic.
    assert_eq!(
        estimate_tc_qlora_vram_bytes(1, u32::MAX, u32::MAX, 1),
        u64::MAX
    );
}

#[test]
fn validate_tc_qlora_dims_rejects_i32_and_u32_overflows() {
    assert_eq!(
        validate_tc_qlora_dims(64, 128, 256, 16),
        Ok((64, 128, 256, 16, 64 * 256, 64 * 128, 16 * 256, 128 * 16))
    );
    // Exact nf4 packed byte boundary: 1_431_655_765 * 6 / 2 == u32::MAX (kills > -> >=).
    assert_eq!(
        validate_tc_qlora_dims(1, 1_431_655_765, 6, 1),
        Ok((1, 1_431_655_765, 6, 1, 6, 1_431_655_765, 6, 1_431_655_765))
    );
    // m, n, k, r >= 2^31 exceed i32::MAX (kills unchecked `as i32`).
    assert_eq!(
        validate_tc_qlora_dims(1 << 31, 1, 64, 1),
        Err("dim exceeds i32::MAX")
    );
    assert_eq!(
        validate_tc_qlora_dims(1, 64, 64, 1 << 31),
        Err("dim exceeds i32::MAX")
    );
    // k = 2^31 exceeds i32::MAX (would wrap to negative cuBLAS dim & overflow m*k).
    assert_eq!(
        validate_tc_qlora_dims(2, 1, 1 << 31, 1),
        Err("dim exceeds i32::MAX")
    );
    assert_eq!(
        validate_tc_qlora_dims(1, 1 << 31, 64, 1),
        Err("dim exceeds i32::MAX")
    );
    // m=65536, k=65536 both fit i32::MAX, but m*k = 2^32 overflows u32.
    assert_eq!(
        validate_tc_qlora_dims(65_536, 64, 65_536, 1),
        Err("element count overflows u32")
    );
    // m=65536, n=65536 both fit i32::MAX, but m*n = 2^32 overflows u32.
    assert_eq!(
        validate_tc_qlora_dims(65_536, 65_536, 64, 1),
        Err("element count overflows u32")
    );
    // r*k and n*r overflows (kills checked_mul -> wrapping_mul on r*k and n*r).
    assert_eq!(
        validate_tc_qlora_dims(1, 64, 65_536, 65_536),
        Err("element count overflows u32")
    );
    assert_eq!(
        validate_tc_qlora_dims(1, 65_536, 64, 65_536),
        Err("element count overflows u32")
    );
    // n=134_217_728, k=64 fit i32::MAX & m*k/m*n fit u32, but n*k/2 = 2^32 overflows u32.
    assert_eq!(
        validate_tc_qlora_dims(1, 134_217_728, 64, 1),
        Err("nf4 packed bytes overflow u32")
    );
    // Verify non-default AdamW hyperparams are preserved via opt_params().
    let hp = crate::kernels::fused::QloraHyperparams::new(3e-3, 0.85, 0.99, 1e-6, 0.05, 32.0, 16)
        .expect("custom hp");
    assert_eq!(hp.opt_params(), (3e-3, 0.85, 0.99, 1e-6, 0.05));
}

#[cfg(feature = "cuda")]
#[ignore = "requires CUDA GPU"]
#[test]
fn qwen4_qlora_tc_layer_converges_50_steps_on_cuda_with_frozen_nf4() {
    use crate::driver::CudaContext;
    use crate::kernels::fused::QloraHyperparams;
    let ctx = CudaContext::new(0).expect("cuda");
    let (m, n, k, r) = (64u32, 128u32, 128u32, 16u32);
    let (mu, nu, ku, ru) = (m as usize, n as usize, k as usize, r as usize);
    let w_nf4: Vec<u8> = (0..nu * (ku / 2))
        .map(|i| ((i * 37 + 11) & 0xFF) as u8)
        .collect();
    let scales = vec![0.25f32; nu * (ku / 64)];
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

    let hp = QloraHyperparams::new(1e-2, 0.85, 0.99, 1e-6, 0.0, 32.0, r).expect("hp");
    let mut layer =
        Qwen4QloraTensorCoreLayer::new(&ctx, m, n, k, &w_nf4, &scales, &init_a, &init_b, hp)
            .expect("tc layer");
    assert_eq!(
        layer.opt_params(),
        (1e-2, 0.85, 0.99, 1e-6, 0.0),
        "new() must initialize lr/beta1/beta2/eps/weight_decay from caller hp"
    );
    // 1-step check proves loss_final is evaluated AFTER the AdamW update (not before).
    let s1 = layer.run_steps_mse(&x, &target, 1).expect("run 1 step");
    assert_eq!(s1.steps, 1);
    assert!(
        s1.loss_final < s1.loss_initial,
        "1-step QLoRA must reduce loss_final below loss_initial: {s1:?}"
    );
    let summary = layer.run_steps_mse(&x, &target, 50).expect("run 50 steps");
    assert_eq!(summary.steps, 50);
    assert!(
        summary.loss_final < summary.loss_initial * 0.5,
        "Tensor Core QLoRA 50-step convergence failed: {summary:?}"
    );
    assert_eq!(
        layer.base_nf4_host().expect("read base"),
        w_nf4,
        "frozen NF4 base weights must remain bit-exact"
    );
}
