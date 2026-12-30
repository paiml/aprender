#[cfg(test)]
mod tests {
    use super::*;

    // ============================================================================
    // FFN UP+GATE FUSED TESTS
    // ============================================================================

    #[test]
    fn test_fused_q4k_q8k_ffn_up_gate_into_basic() {
        let in_dim: usize = 256;
        let out_dim: usize = 64;

        let up_weights = create_q4k_weights(out_dim, in_dim);
        let gate_weights = create_q4k_weights(out_dim, in_dim);

        let num_super_blocks = in_dim.div_ceil(QK_K);
        let q8k_scales = vec![0.1f32; num_super_blocks];
        let q8k_quants = vec![10i8; in_dim];

        let mut up_output = vec![0.0f32; out_dim];
        let mut gate_output = vec![0.0f32; out_dim];

        let result = fused_q4k_q8k_ffn_up_gate_into(
            &up_weights,
            &gate_weights,
            &q8k_scales,
            &q8k_quants,
            in_dim,
            out_dim,
            &mut up_output,
            &mut gate_output,
        );
        assert!(result.is_ok());
    }

    #[test]
    fn test_fused_q4k_q8k_ffn_up_gate_into_weight_too_small() {
        let in_dim: usize = 256;
        let out_dim: usize = 64;

        let up_weights = vec![0u8; 100]; // Too small
        let gate_weights = create_q4k_weights(out_dim, in_dim);

        let q8k_scales = vec![0.1f32; 1];
        let q8k_quants = vec![10i8; in_dim];

        let mut up_output = vec![0.0f32; out_dim];
        let mut gate_output = vec![0.0f32; out_dim];

        let result = fused_q4k_q8k_ffn_up_gate_into(
            &up_weights,
            &gate_weights,
            &q8k_scales,
            &q8k_quants,
            in_dim,
            out_dim,
            &mut up_output,
            &mut gate_output,
        );
        assert!(result.is_err());
    }

    #[test]
    fn test_fused_q4k_q8k_ffn_up_gate_into_output_too_small() {
        let in_dim: usize = 256;
        let out_dim: usize = 64;

        let up_weights = create_q4k_weights(out_dim, in_dim);
        let gate_weights = create_q4k_weights(out_dim, in_dim);

        let q8k_scales = vec![0.1f32; 1];
        let q8k_quants = vec![10i8; in_dim];

        let mut up_output = vec![0.0f32; 32]; // Too small
        let mut gate_output = vec![0.0f32; out_dim];

        let result = fused_q4k_q8k_ffn_up_gate_into(
            &up_weights,
            &gate_weights,
            &q8k_scales,
            &q8k_quants,
            in_dim,
            out_dim,
            &mut up_output,
            &mut gate_output,
        );
        assert!(result.is_err());
    }

    // ============================================================================
    // EDGE CASE TESTS
    // ============================================================================

    #[test]
    fn test_parallel_matvec_multiple_super_blocks_per_row() {
        // in_dim = 512 means 2 super-blocks per row
        let in_dim: usize = 512;
        let out_dim: usize = 32;

        let weights = create_q4k_weights(out_dim, in_dim);
        let activations = vec![0.1f32; in_dim];

        let result = fused_q4k_parallel_matvec(&weights, &activations, in_dim, out_dim);
        assert!(result.is_ok());
        assert_eq!(result.expect("result").len(), out_dim);
    }

    #[test]
    fn test_parallel_matvec_large_output_dimension() {
        // Test with larger output dimension (uses parallel path)
        let in_dim: usize = 256;
        let out_dim: usize = 1024;

        let weights = create_q4k_weights(out_dim, in_dim);
        let activations = vec![0.1f32; in_dim];

        let result = fused_q4k_parallel_matvec(&weights, &activations, in_dim, out_dim);
        assert!(result.is_ok());
        assert_eq!(result.expect("result").len(), out_dim);
    }

    #[test]
    fn test_parallel_matvec_at_parallel_threshold() {
        // Exactly at the threshold (256)
        let in_dim: usize = 256;
        let out_dim: usize = 256;

        let weights = create_q4k_weights(out_dim, in_dim);
        let activations = vec![0.1f32; in_dim];

        let result = fused_q4k_parallel_matvec(&weights, &activations, in_dim, out_dim);
        assert!(result.is_ok());
        assert_eq!(result.expect("result").len(), out_dim);
    }

    #[test]
    fn test_parallel_matvec_just_below_parallel_threshold() {
        // Just below threshold (255) - uses sequential path
        let in_dim: usize = 256;
        let out_dim: usize = 255;

        let weights = create_q4k_weights(out_dim, in_dim);
        let activations = vec![0.1f32; in_dim];

        let result = fused_q4k_parallel_matvec(&weights, &activations, in_dim, out_dim);
        assert!(result.is_ok());
        assert_eq!(result.expect("result").len(), out_dim);
    }

    // ============================================================================
    // PMAT-737: 2-ROW GGML-STYLE AVX2+FMA BIT-EXACTNESS & SCALAR EQUIVALENCE TESTS
    // ============================================================================

    fn synth_varied_q4k_weights(rows: usize, nsb: usize, seed: u64) -> Vec<u8> {
        let mut w = vec![0u8; rows * nsb * 144];
        let mut s = seed ^ 0x9e37_79b9_7f4a_7c15;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        for r in 0..rows {
            for sb in 0..nsb {
                let off = (r * nsb + sb) * 144;
                let d = half::f16::from_f32(((next() % 40) as f32 + 1.0) * 0.01).to_le_bytes();
                let dmin = half::f16::from_f32(((next() % 30) as f32 + 1.0) * 0.005).to_le_bytes();
                w[off..off + 2].copy_from_slice(&d);
                w[off + 2..off + 4].copy_from_slice(&dmin);
                for b in &mut w[off + 4..off + 144] {
                    *b = (next() & 0xFF) as u8;
                }
            }
        }
        w
    }

    fn synth_varied_q8k(nsb: usize, seed: u64) -> (Vec<f32>, Vec<i8>) {
        let mut s = seed ^ 0xd1b5_4a32_d192_ed03;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let scales = (0..nsb)
            .map(|_| ((next() % 50) as f32 + 1.0) * 0.008)
            .collect();
        let quants = (0..nsb * QK_K)
            .map(|_| ((next() % 251) as i32 - 125) as i8)
            .collect();
        (scales, quants)
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn test_pmat737_2row_avx2_bit_identical_to_single_row() {
        if !(crate::isa::cpu_feature!("avx2") && crate::isa::cpu_feature!("fma")) {
            return;
        }
        for &nsb in &[1usize, 2, 6, 14] {
            let w = synth_varied_q4k_weights(4, nsb, 100 + nsb as u64);
            let (scales, quants) = synth_varied_q8k(nsb, 200 + nsb as u64);
            let bpr = nsb * 144;

            // SAFETY: AVX2+FMA verified above; buffers match `nsb`.
            unsafe {
                let old_bsums = crate::quantize::fused_k::precompute_q8k_bsums_i16(&quants, nsb);
                let mut q8s = vec![0i16; nsb * 8];
                crate::quantize::fused_k::precompute_q8k_subblock_sums_i16_into(
                    &quants, nsb, &mut q8s,
                );

                for pair in 0..2 {
                    let r0 = pair * 2;
                    let r1 = r0 + 1;
                    let exp0 = crate::quantize::fused_k::ggml_style_q4k_q8k_dot_avx2_raw(
                        w.as_ptr().add(r0 * bpr),
                        scales.as_ptr(),
                        quants.as_ptr(),
                        old_bsums.as_ptr(),
                        nsb,
                    );
                    let exp1 = crate::quantize::fused_k::ggml_style_q4k_q8k_dot_avx2_raw(
                        w.as_ptr().add(r1 * bpr),
                        scales.as_ptr(),
                        quants.as_ptr(),
                        old_bsums.as_ptr(),
                        nsb,
                    );
                    let (got0, got1) =
                        crate::quantize::fused_k::ggml_style_q4k_q8k_dot_2rows_avx2_raw(
                            w.as_ptr().add(r0 * bpr),
                            w.as_ptr().add(r1 * bpr),
                            scales.as_ptr(),
                            quants.as_ptr(),
                            q8s.as_ptr(),
                            nsb,
                        );
                    let got_single0 =
                        crate::quantize::fused_k::ggml_style_q4k_q8k_dot_1row_q8s_avx2_raw(
                            w.as_ptr().add(r0 * bpr),
                            scales.as_ptr(),
                            quants.as_ptr(),
                            q8s.as_ptr(),
                            nsb,
                        );
                    assert_eq!(got0.to_bits(), exp0.to_bits(), "nsb={nsb} row {r0}");
                    assert_eq!(got1.to_bits(), exp1.to_bits(), "nsb={nsb} row {r1}");
                    assert_eq!(got_single0.to_bits(), exp0.to_bits(), "nsb={nsb} 1row {r0}");
                }
            }
        }
    }

    #[test]
    fn test_pmat737_matvec_and_ffn_up_gate_match_scalar_exact() {
        for &(in_dim, out_dim) in &[
            (256usize, 1usize),
            (256, 3),
            (512, 63),
            (512, 64),
            (512, 65),
            (1536, 131),
        ] {
            let nsb = in_dim / QK_K;
            let bpr = nsb * 144;
            let up_w = synth_varied_q4k_weights(out_dim, nsb, 300 + out_dim as u64);
            let gate_w = synth_varied_q4k_weights(out_dim, nsb, 400 + out_dim as u64);
            let (scales, quants) = synth_varied_q8k(nsb, 500 + in_dim as u64);

            let mut matvec_out = vec![0.0f32; out_dim];
            fused_q4k_q8k_parallel_matvec_into(
                &up_w,
                &scales,
                &quants,
                in_dim,
                out_dim,
                &mut matvec_out,
            )
            .expect("matvec");

            let mut up_out = vec![0.0f32; out_dim];
            let mut gate_out = vec![0.0f32; out_dim];
            fused_q4k_q8k_ffn_up_gate_into(
                &up_w,
                &gate_w,
                &scales,
                &quants,
                in_dim,
                out_dim,
                &mut up_out,
                &mut gate_out,
            )
            .expect("ffn_up_gate");

            for r in 0..out_dim {
                let ref_up = crate::quantize::fused_k::fused_q4k_q8k_dot(
                    &up_w[r * bpr..(r + 1) * bpr],
                    &scales,
                    &quants,
                )
                .expect("scalar up");
                let ref_gate = crate::quantize::fused_k::fused_q4k_q8k_dot(
                    &gate_w[r * bpr..(r + 1) * bpr],
                    &scales,
                    &quants,
                )
                .expect("scalar gate");
                let tol_u = 1e-4 * ref_up.abs().max(1.0);
                let tol_g = 1e-4 * ref_gate.abs().max(1.0);
                assert!(
                    (matvec_out[r] - ref_up).abs() <= tol_u,
                    "matvec ({in_dim}x{out_dim}) row {r}: got={} ref={ref_up}",
                    matvec_out[r]
                );
                assert!(
                    (up_out[r] - ref_up).abs() <= tol_u,
                    "up ({in_dim}x{out_dim}) row {r}: got={} ref={ref_up}",
                    up_out[r]
                );
                assert!(
                    (gate_out[r] - ref_gate).abs() <= tol_g,
                    "gate ({in_dim}x{out_dim}) row {r}: got={} ref={ref_gate}",
                    gate_out[r]
                );
            }
        }
    }

    /// PMAT-737 release-mode before/after microbenchmark on Qwen2.5-1.5B shapes.
    #[cfg(target_arch = "x86_64")]
    #[test]
    #[ignore = "microbenchmark: run with --release -- --ignored --nocapture"]
    fn bench_pmat737_q4k_decode_before_vs_after() {
        use rayon::prelude::*;
        use std::time::Instant;

        if !(crate::isa::cpu_feature!("avx2") && crate::isa::cpu_feature!("fma")) {
            return;
        }

        // Shape 1: Qwen2.5-1.5B FFN up+gate (in_dim=1536, out_dim=8960)
        let in_dim = 1536usize;
        let out_dim = 8960usize;
        let nsb = in_dim / QK_K;
        let bpr = nsb * 144;
        let up_w = synth_varied_q4k_weights(out_dim, nsb, 7371);
        let gate_w = synth_varied_q4k_weights(out_dim, nsb, 7372);
        let (scales, quants) = synth_varied_q8k(nsb, 7373);
        let mut up_old = vec![0.0f32; out_dim];
        let mut gate_old = vec![0.0f32; out_dim];
        let mut up_new = vec![0.0f32; out_dim];
        let mut gate_new = vec![0.0f32; out_dim];

        let iters = 80usize;
        // Warmup
        for _ in 0..5 {
            fused_q4k_q8k_ffn_up_gate_into(
                &up_w,
                &gate_w,
                &scales,
                &quants,
                in_dim,
                out_dim,
                &mut up_new,
                &mut gate_new,
            )
            .unwrap();
        }

        // Baseline FFN up+gate: previous `fused_q4k_q8k_dot_with_bsums_simd` path
        let t0 = Instant::now();
        for _ in 0..iters {
            let bsums = precompute_q8k_bsums(&quants, nsb).unwrap();
            up_old
                .par_chunks_mut(64)
                .zip(gate_old.par_chunks_mut(64))
                .enumerate()
                .for_each(|(mi, (uc, gc))| {
                    let base = mi * 64;
                    for (i, (uo, go)) in uc.iter_mut().zip(gc.iter_mut()).enumerate() {
                        let off = (base + i) * bpr;
                        *uo = fused_q4k_q8k_dot_with_bsums_simd(
                            &up_w[off..off + bpr],
                            &scales,
                            &quants,
                            &bsums,
                        )
                        .unwrap();
                        *go = fused_q4k_q8k_dot_with_bsums_simd(
                            &gate_w[off..off + bpr],
                            &scales,
                            &quants,
                            &bsums,
                        )
                        .unwrap();
                    }
                });
        }
        let old_ffn_us = t0.elapsed().as_micros() as f64 / iters as f64;

        let t1 = Instant::now();
        for _ in 0..iters {
            fused_q4k_q8k_ffn_up_gate_into(
                &up_w,
                &gate_w,
                &scales,
                &quants,
                in_dim,
                out_dim,
                &mut up_new,
                &mut gate_new,
            )
            .unwrap();
        }
        let new_ffn_us = t1.elapsed().as_micros() as f64 / iters as f64;

        // Baseline single-row matvec: previous `ggml_style_q4k_q8k_dot_avx2_raw` path
        let mut mv_old = vec![0.0f32; out_dim];
        let mut mv_new = vec![0.0f32; out_dim];
        let t2 = Instant::now();
        for _ in 0..iters {
            let bsums_i16 =
                unsafe { crate::quantize::fused_k::precompute_q8k_bsums_i16(&quants, nsb) };
            let w_addr = up_w.as_ptr() as usize;
            let sc_addr = scales.as_ptr() as usize;
            let qq_addr = quants.as_ptr() as usize;
            let bs_addr = bsums_i16.as_ptr() as usize;
            mv_old
                .par_chunks_mut(64)
                .enumerate()
                .for_each(|(ci, chunk)| {
                    let row_start = ci * 64;
                    unsafe {
                        let w = w_addr as *const u8;
                        let sc = sc_addr as *const f32;
                        let qq = qq_addr as *const i8;
                        let bs = bs_addr as *const i16;
                        for (i, out) in chunk.iter_mut().enumerate() {
                            *out = crate::quantize::fused_k::ggml_style_q4k_q8k_dot_avx2_raw(
                                w.add((row_start + i) * bpr),
                                sc,
                                qq,
                                bs,
                                nsb,
                            );
                        }
                    }
                });
        }
        let old_mv_us = t2.elapsed().as_micros() as f64 / iters as f64;

        let t3 = Instant::now();
        for _ in 0..iters {
            fused_q4k_q8k_parallel_matvec_into(
                &up_w,
                &scales,
                &quants,
                in_dim,
                out_dim,
                &mut mv_new,
            )
            .unwrap();
        }
        let new_mv_us = t3.elapsed().as_micros() as f64 / iters as f64;

        eprintln!(
            "PMAT-737 FFN up+gate (1536->8960 x2): old={old_ffn_us:.1}us new={new_ffn_us:.1}us speedup={:.2}x",
            old_ffn_us / new_ffn_us
        );
        eprintln!(
            "PMAT-737 Q4K matvec  (1536->8960):    old={old_mv_us:.1}us new={new_mv_us:.1}us speedup={:.2}x",
            old_mv_us / new_mv_us
        );
        // Verify bit-exactness on matvec
        for r in 0..out_dim {
            assert_eq!(
                mv_new[r].to_bits(),
                mv_old[r].to_bits(),
                "matvec bit mismatch row {r}"
            );
        }
    }
    include!("parallel_k_test_helpers.rs");
}
