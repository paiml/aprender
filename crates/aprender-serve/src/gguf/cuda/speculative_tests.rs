#[test]
fn test_ccg_20a_validate_spec_temp_boundaries() {
    for ok_t in [0.0f32, 1e-6, 0.7, 1.0, 100.0] {
        assert!(validate_spec_temp(ok_t).is_ok(), "ok_t={ok_t}");
    }
    for bad_t in [
        -0.1f32,
        9e-7,
        1e-38,
        100.1,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ] {
        assert!(validate_spec_temp(bad_t).is_err(), "bad_t={bad_t}");
    }
}

#[test]
fn test_ccg_20a_softmax_temp_masked_neg_inf_and_refusals() {
    let masked = softmax_temp(&[1.0, f32::NEG_INFINITY], 1.0).expect("-Inf mask allowed");
    assert!((masked[0] - 1.0).abs() < 1e-6 && masked[1] == 0.0);
    assert!(softmax_temp(&[], 1.0).is_err());
    assert!(softmax_temp(&[f32::NAN, 1.0], 1.0).is_err());
    assert!(softmax_temp(&[1.0, f32::INFINITY], 1.0).is_err());
    assert!(softmax_temp(&[f32::NEG_INFINITY, f32::NEG_INFINITY], 1.0).is_err());
}

#[test]
fn test_ccg_20a_sample_cdf_strict_lt_and_rounding_tail() {
    // Strict `<`: at exact cumulative boundary 0.5, must select token 1 (kills `<=` mutant).
    assert_eq!(sample_cdf(&[0.5, 0.5], 0.5), 1);
    assert_eq!(sample_cdf(&[0.5, 0.5], 0.4999), 0);
    // Rounding tail: never pick trailing 0-mass token when u is near 1.0.
    assert_eq!(sample_cdf(&[0.999_999_9, 0.0], 0.999_999_94), 0);
}

#[test]
fn test_ccg_20a_verify_rejection_full_vocab_strict_lt_and_fallback() {
    // Target vocab (4) > draft vocab (2): p=[0.9,0.1], q=[0.05,0.05,0.45,0.45].
    // Residual r = normalize([0,0,0.45,0.45]) = [0,0,0.5,0.5].
    // u_res=0.07 kills draft-vocab-truncated mutant (fallback to q -> token 1);
    // u_res=0.47 kills unnormalized residual mutant (raw cum [0,0,0.45,0.90] -> token 3).
    let dp = [0.9f32, 0.1];
    let q_logits = [0.05f32.ln(), 0.05f32.ln(), 0.45f32.ln(), 0.45f32.ln()];
    for (u_res, expected) in [(0.07f32, 2u32), (0.25, 2), (0.47, 2), (0.75, 3)] {
        let (ok, tok) = verify_rejection_pos(0, &q_logits, &dp, 1.0, 0.9, u_res).expect("ok");
        assert!(!ok, "u_res={u_res}");
        assert_eq!(tok, expected, "u_res={u_res}");
    }
    // Strict `<` acceptance boundary: q[0]/p[0] = 0.2/0.4 = 0.5 -> u_acc=0.5 rejects, 0.4999 accepts.
    let q_half = [0.2f32.ln(), 0.8f32.ln()];
    let dp_half = [0.4f32, 0.6];
    assert!(
        !verify_rejection_pos(0, &q_half, &dp_half, 1.0, 0.5, 0.1)
            .expect("eq")
            .0
    );
    assert!(
        verify_rejection_pos(0, &q_half, &dp_half, 1.0, 0.4999, 0.1)
            .expect("lt")
            .0
    );
    // px <= 0.0 always accepts (acc = 1.0).
    assert!(
        verify_rejection_pos(2, &q_logits, &dp, 1.0, 0.99, 0.1)
            .expect("px0")
            .0
    );
    // Zero-mass residual falls back to q cleanly.
    let (ok_fb, tok_fb) =
        verify_rejection_pos(0, &q_half, &[1.0, 1.0], 1.0, 0.9, 0.5).expect("fallback");
    assert!(!ok_fb);
    assert_eq!(tok_fb, 1);
}

#[test]
fn test_ccg_20a_rejection_sampling_kl_under_0_01_and_rng_advances() {
    let q_probs = [0.10f32, 0.20, 0.30, 0.40];
    let p_probs = [0.40f32, 0.30, 0.20, 0.10];
    let q_logits: Vec<f32> = q_probs.iter().map(|x| x.ln()).collect();
    let mut state = SpecState::from_prompt(&[1]).with_seed(42);
    let (u0, u1) = (state.next_u(), state.next_u());
    assert!(u0 >= 0.0 && u0 < 1.0 && u1 >= 0.0 && u1 < 1.0 && (u0 - u1).abs() > 1e-6);

    let mut counts = [0u64; 4];
    let n = 10_000usize;
    for _ in 0..n {
        let draft = sample_cdf(&p_probs, state.next_u());
        let (u_acc, u_res) = (state.next_u(), state.next_u());
        let (_, tok) =
            verify_rejection_pos(draft, &q_logits, &p_probs, 1.0, u_acc, u_res).expect("ok");
        counts[tok as usize] += 1;
    }
    let kl: f64 = (0..4)
        .map(|i| {
            let emp = counts[i] as f64 / n as f64;
            let q = f64::from(q_probs[i]);
            if emp > 0.0 {
                emp * (emp / q).ln()
            } else {
                0.0
            }
        })
        .sum();
    assert!(kl < 0.01, "FALSIFY-SD-001 KL {kl:.5} >= 0.01");
}
