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
