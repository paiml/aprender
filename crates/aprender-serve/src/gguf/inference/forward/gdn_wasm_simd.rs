//! WebAssembly SIMD128 (`+simd128`) row-fused, zero-allocation Qwen4 Gated DeltaNet
//! (GDN) recurrent head step (`S = exp(g) * S + beta * (v - S^T k) * k^T`, `o = S^T q * scale`).
//!
//! Replaces the 4-pass scalar implementation + per-head `Vec<f32>` allocation with a
//! 2-pass per-row L1-resident kernel (no heap allocation, 1/3 the state memory traffic).

/// Pure-CPU row-fused, zero-allocation scalar reference for [`delta_rule_head`].
///
/// Compiled unconditionally so default CPU test suites verify exact numerical equivalence
/// against the 4-pass reference across Qwen4 head geometries and non-multiple-of-4 `dk`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn delta_rule_head_fused_scalar(
    q_h: &[f32],
    k_h: &[f32],
    v_h: &[f32],
    beta_val: f32,
    gate_val: f32,
    s_h: &mut [f32],
    out_h: &mut [f32],
    head_k_dim: usize,
    scale: f32,
) {
    let head_v_dim = out_h.len();
    let exp_gate = gate_val.exp();
    for j in 0..head_v_dim {
        let row = &mut s_h[j * head_k_dim..(j + 1) * head_k_dim];
        let mut sum_k = 0.0f32;
        for i in 0..head_k_dim {
            sum_k += row[i] * k_h[i];
        }
        let d_j = (v_h[j] - exp_gate * sum_k) * beta_val;
        let mut sum_q = 0.0f32;
        for i in 0..head_k_dim {
            let s_new = row[i] * exp_gate + k_h[i] * d_j;
            row[i] = s_new;
            sum_q += s_new * q_h[i];
        }
        out_h[j] = sum_q * scale;
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn delta_rule_head_wasm_simd128(
    q_h: &[f32],
    k_h: &[f32],
    v_h: &[f32],
    beta_val: f32,
    gate_val: f32,
    s_h: &mut [f32],
    out_h: &mut [f32],
    head_k_dim: usize,
    scale: f32,
) {
    use core::arch::wasm32 as w;

    let head_v_dim = out_h.len();
    let exp_gate = gate_val.exp();
    let v_exp = w::f32x4_splat(exp_gate);
    let simd8 = head_k_dim & !7;
    let simd4 = head_k_dim & !3;

    let hsum = |v: w::v128| {
        w::f32x4_extract_lane::<0>(v)
            + w::f32x4_extract_lane::<1>(v)
            + w::f32x4_extract_lane::<2>(v)
            + w::f32x4_extract_lane::<3>(v)
    };

    let k_ptr = k_h.as_ptr();
    let q_ptr = q_h.as_ptr();

    for j in 0..head_v_dim {
        let row = &mut s_h[j * head_k_dim..(j + 1) * head_k_dim];
        let r_ptr = row.as_mut_ptr();

        // SAFETY: `row.len() == head_k_dim`, `k_h.len() >= head_k_dim`, `q_h.len() >= head_k_dim`;
        // `simd8 <= simd4 <= head_k_dim`, so all 4-float loads/stores are in-bounds.
        let sum_q = unsafe {
            let mut ak0 = w::f32x4_splat(0.0);
            let mut ak1 = w::f32x4_splat(0.0);
            let mut i = 0;
            while i < simd8 {
                ak0 = w::f32x4_add(
                    ak0,
                    w::f32x4_mul(
                        w::v128_load(r_ptr.add(i).cast()),
                        w::v128_load(k_ptr.add(i).cast()),
                    ),
                );
                ak1 = w::f32x4_add(
                    ak1,
                    w::f32x4_mul(
                        w::v128_load(r_ptr.add(i + 4).cast()),
                        w::v128_load(k_ptr.add(i + 4).cast()),
                    ),
                );
                i += 8;
            }
            if i < simd4 {
                ak0 = w::f32x4_add(
                    ak0,
                    w::f32x4_mul(
                        w::v128_load(r_ptr.add(i).cast()),
                        w::v128_load(k_ptr.add(i).cast()),
                    ),
                );
                i += 4;
            }
            let mut sum_k = hsum(w::f32x4_add(ak0, ak1));
            while i < head_k_dim {
                sum_k += *r_ptr.add(i) * *k_ptr.add(i);
                i += 1;
            }

            let d_j = (v_h[j] - exp_gate * sum_k) * beta_val;
            let v_dj = w::f32x4_splat(d_j);

            let mut aq0 = w::f32x4_splat(0.0);
            let mut aq1 = w::f32x4_splat(0.0);
            let mut i = 0;
            while i < simd8 {
                let s0 = w::f32x4_add(
                    w::f32x4_mul(w::v128_load(r_ptr.add(i).cast()), v_exp),
                    w::f32x4_mul(w::v128_load(k_ptr.add(i).cast()), v_dj),
                );
                w::v128_store(r_ptr.add(i).cast(), s0);
                aq0 = w::f32x4_add(aq0, w::f32x4_mul(s0, w::v128_load(q_ptr.add(i).cast())));

                let s1 = w::f32x4_add(
                    w::f32x4_mul(w::v128_load(r_ptr.add(i + 4).cast()), v_exp),
                    w::f32x4_mul(w::v128_load(k_ptr.add(i + 4).cast()), v_dj),
                );
                w::v128_store(r_ptr.add(i + 4).cast(), s1);
                aq1 = w::f32x4_add(aq1, w::f32x4_mul(s1, w::v128_load(q_ptr.add(i + 4).cast())));
                i += 8;
            }
            if i < simd4 {
                let s0 = w::f32x4_add(
                    w::f32x4_mul(w::v128_load(r_ptr.add(i).cast()), v_exp),
                    w::f32x4_mul(w::v128_load(k_ptr.add(i).cast()), v_dj),
                );
                w::v128_store(r_ptr.add(i).cast(), s0);
                aq0 = w::f32x4_add(aq0, w::f32x4_mul(s0, w::v128_load(q_ptr.add(i).cast())));
                i += 4;
            }
            let mut sum_q = hsum(w::f32x4_add(aq0, aq1));
            while i < head_k_dim {
                let s_new = *r_ptr.add(i) * exp_gate + *k_ptr.add(i) * d_j;
                *r_ptr.add(i) = s_new;
                sum_q += s_new * *q_ptr.add(i);
                i += 1;
            }
            sum_q
        };
        out_h[j] = sum_q * scale;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::forward_qwen35::delta_rule_head;

    fn assert_fused_matches_reference(dk: usize, dv: usize, steps: usize) {
        let q: Vec<f32> = (0..dk)
            .map(|i| ((i * 17 + 3) % 53) as f32 * 0.02 - 0.5)
            .collect();
        let k: Vec<f32> = (0..dk)
            .map(|i| ((i * 23 + 7) % 47) as f32 * 0.02 - 0.45)
            .collect();
        let v: Vec<f32> = (0..dv)
            .map(|i| ((i * 31 + 11) % 41) as f32 * 0.02 - 0.4)
            .collect();
        let mut s_ref = vec![0.0f32; dv * dk];
        let mut s_fused = vec![0.0f32; dv * dk];
        let mut o_ref = vec![0.0f32; dv];
        let mut o_fused = vec![0.0f32; dv];
        let scale = 1.0 / (dk as f32).sqrt();

        for step in 0..steps {
            let beta = 0.15 + 0.05 * (step % 3) as f32;
            let gate = -0.08 - 0.03 * (step % 4) as f32;
            delta_rule_head(&q, &k, &v, beta, gate, &mut s_ref, &mut o_ref, dk, scale);
            delta_rule_head_fused_scalar(
                &q,
                &k,
                &v,
                beta,
                gate,
                &mut s_fused,
                &mut o_fused,
                dk,
                scale,
            );
            for (a, b) in o_ref.iter().zip(&o_fused) {
                assert!(
                    (a - b).abs() < 1e-5,
                    "output mismatch dk={dk} dv={dv}: {a} vs {b}"
                );
            }
            for (a, b) in s_ref.iter().zip(&s_fused) {
                assert!(
                    (a - b).abs() < 1e-5,
                    "state mismatch dk={dk} dv={dv}: {a} vs {b}"
                );
            }
        }
    }

    #[test]
    fn test_fused_gdn_matches_reference_qwen4_geometry() {
        assert_fused_matches_reference(128, 128, 5);
    }

    #[test]
    fn test_fused_gdn_matches_reference_non_multiple_of_4() {
        assert_fused_matches_reference(1, 3, 3);
        assert_fused_matches_reference(5, 7, 4);
        assert_fused_matches_reference(13, 11, 4);
    }

    #[test]
    fn test_fused_gdn_zero_beta_pure_decay() {
        let q = [1.0f32; 8];
        let k = [0.5f32; 8];
        let v = [2.0f32; 4];
        let mut s = vec![1.0f32; 32];
        let mut o = vec![0.0f32; 4];
        delta_rule_head_fused_scalar(&q, &k, &v, 0.0, -1.0, &mut s, &mut o, 8, 1.0);
        let expected_s = (-1.0f32).exp();
        assert!(s.iter().all(|&x| (x - expected_s).abs() < 1e-6));
        assert!(o.iter().all(|&x| (x - 8.0 * expected_s).abs() < 1e-5));
    }
}
