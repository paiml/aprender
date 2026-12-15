use realizar::qwen4_mtp_cpu::{verify_mtp_draft_sampling, MtpError};

#[test]
fn deterministic_all_accept_and_early_rejection() {
    let q0 = [0.5, 0.3, 0.2];
    let q1 = [0.2, 0.6, 0.2];
    let p0 = [0.4, 0.4, 0.2];
    let p1 = [0.1, 0.3, 0.6];
    let p_bonus = [0.25, 0.5, 0.25];

    // All accept:
    // i=0, x=0: p0[0]/q0[0] = 0.8. u[0]=0.5 < 0.8 -> accept 0.
    // i=1, x=2: p1[2]/q1[2] = 3.0 -> min(1, 3) = 1.0. u[1]=0.9 < 1.0 -> accept 2.
    // bonus: u[2]=0.3 in [0.25, 0.75) -> token 1.
    let out = verify_mtp_draft_sampling(
        &[0, 2],
        &[&q0, &q1],
        &[&p0, &p1, &p_bonus],
        &[0.5, 0.9, 0.3],
    )
    .expect("all accept");
    assert_eq!(out.accepted_draft_count, 2);
    assert_eq!(out.first_mismatch, None);
    assert_eq!(out.emitted_tokens, vec![0, 2, 1]);

    // Early rejection at i=1:
    // i=0, x=0: u[0]=0.5 < 0.8 -> accept 0.
    // i=1, x=1: p1[1]/q1[1] = 0.5. u[1]=0.6 >= 0.5 -> reject!
    // residual at i=1: max(0, p1 - q1) = [0.0, 0.0, 0.4], normalized = [0.0, 0.0, 1.0].
    // u[2]=0.1 -> samples token 2.
    let miss = verify_mtp_draft_sampling(
        &[0, 1],
        &[&q0, &q1],
        &[&p0, &p1, &p_bonus],
        &[0.5, 0.6, 0.1],
    )
    .expect("early reject");
    assert_eq!(miss.accepted_draft_count, 1);
    assert_eq!(miss.first_mismatch, Some(1));
    assert_eq!(miss.emitted_tokens, vec![0, 2]);
}

#[test]
fn q_zero_handling() {
    let q0 = [0.0, 1.0];
    let p0 = [0.4, 0.6];
    let p_bonus = [0.5, 0.5];
    // q[0] == 0.0 and p[0] > 0.0 -> accept with prob 1.0
    let acc = verify_mtp_draft_sampling(&[0], &[&q0], &[&p0, &p_bonus], &[0.99, 0.1])
        .expect("q=0, p>0 accepts");
    assert_eq!(acc.accepted_draft_count, 1);
    assert_eq!(acc.emitted_tokens, vec![0, 0]);

    let p0_zero = [0.0, 1.0];
    // q[0] == 0.0 and p[0] == 0.0 -> reject with prob 1.0, residual = [0.0, 1.0] -> token 1
    let rej = verify_mtp_draft_sampling(&[0], &[&q0], &[&p0_zero, &p_bonus], &[0.0, 0.5])
        .expect("q=0, p=0 rejects");
    assert_eq!(rej.accepted_draft_count, 0);
    assert_eq!(rej.first_mismatch, Some(0));
    assert_eq!(rej.emitted_tokens, vec![1]);
}

fn check_marginal_matches_target(q_rows: &[&[f64]], p_rows: &[&[f64]]) {
    let k = q_rows.len();
    let v = p_rows[0].len();
    let mut marginal_pos0 = vec![0.0_f64; v];
    let draft_tail: Vec<u32> = vec![0; k - 1];
    let dummy_u_tail: Vec<f64> = vec![0.0; k - 1];

    for x0 in 0..v {
        let q_x0 = q_rows[0][x0];
        if q_x0 == 0.0 {
            continue;
        }
        let accept_prob = (p_rows[0][x0] / q_x0).min(1.0);
        let mut draft = Vec::with_capacity(k);
        draft.push(x0 as u32);
        draft.extend_from_slice(&draft_tail);

        if accept_prob > 0.0 {
            let mut u = Vec::with_capacity(k + 1);
            u.push(0.5 * accept_prob);
            u.extend_from_slice(&dummy_u_tail);
            u.push(0.5);
            let out = verify_mtp_draft_sampling(&draft, q_rows, p_rows, &u).expect("accept");
            assert_eq!(out.emitted_tokens[0], x0);
            marginal_pos0[out.emitted_tokens[0]] += q_x0 * accept_prob;
        }

        let reject_prob = 1.0 - accept_prob;
        if reject_prob > 0.0 {
            let mut res: Vec<f64> = p_rows[0]
                .iter()
                .zip(q_rows[0])
                .map(|(&p, &q)| (p - q).max(0.0))
                .collect();
            let r_sum: f64 = res.iter().sum();
            for r in &mut res {
                *r /= r_sum;
            }
            let mut cdf = 0.0_f64;
            for &r in &res {
                if r > 0.0 {
                    let mut u = Vec::with_capacity(k + 1);
                    u.push(accept_prob + 0.5 * reject_prob);
                    u.extend_from_slice(&dummy_u_tail);
                    u.push(cdf + 0.5 * r);
                    let out =
                        verify_mtp_draft_sampling(&draft, q_rows, p_rows, &u).expect("reject");
                    marginal_pos0[out.emitted_tokens[0]] += q_x0 * reject_prob * r;
                }
                cdf += r;
            }
        }
    }

    for (tok, (&got, &want)) in marginal_pos0.iter().zip(p_rows[0]).enumerate() {
        assert!(
            (got - want).abs() < 1e-6,
            "k={k}, token={tok}: marginal={got}, target={want}"
        );
    }
}

#[test]
fn exact_target_distribution_falsifier_2_and_3_tokens() {
    let q0 = [0.5, 0.3, 0.2];
    let q1 = [0.1, 0.7, 0.2];
    let q2 = [0.3, 0.3, 0.4];
    let p0 = [0.2, 0.5, 0.3];
    let p1 = [0.4, 0.2, 0.4];
    let p2 = [0.1, 0.6, 0.3];
    let p3 = [0.3, 0.4, 0.3];

    check_marginal_matches_target(&[&q0, &q1], &[&p0, &p1, &p2]);
    check_marginal_matches_target(&[&q0, &q1, &q2], &[&p0, &p1, &p2, &p3]);
}

#[test]
fn refuses_all_invalid_inputs() {
    let p = [0.5, 0.5];
    let q = [0.4, 0.6];
    let u = [0.2, 0.3];

    // Empty draft
    assert_eq!(
        verify_mtp_draft_sampling(&[], &[], &[&p], &[0.1]),
        Err(MtpError::InvalidConfig(
            "draft must contain at least one token"
        ))
    );
    // Mismatched lengths
    assert_eq!(
        verify_mtp_draft_sampling(&[0], &[], &[&p, &p], &u),
        Err(MtpError::ShapeMismatch("q_probs rows"))
    );
    assert_eq!(
        verify_mtp_draft_sampling(&[0], &[&q], &[&p], &u),
        Err(MtpError::ShapeMismatch("p_probs rows"))
    );
    assert_eq!(
        verify_mtp_draft_sampling(&[0], &[&q], &[&p, &p], &[0.1]),
        Err(MtpError::ShapeMismatch("uniforms"))
    );
    // Vocab out of range
    assert_eq!(
        verify_mtp_draft_sampling(&[2], &[&q], &[&p, &p], &u),
        Err(MtpError::TokenOutOfRange {
            token: 2,
            vocab_size: 2
        })
    );
    // Non-finite / negative / unnormalized probabilities
    assert_eq!(
        verify_mtp_draft_sampling(&[0], &[&[f64::NAN, 1.0]], &[&p, &p], &u),
        Err(MtpError::NonFinite("q_probs"))
    );
    assert_eq!(
        verify_mtp_draft_sampling(&[0], &[&[-0.1, 1.1]], &[&p, &p], &u),
        Err(MtpError::InvalidConfig(
            "probabilities must be non-negative"
        ))
    );
    assert_eq!(
        verify_mtp_draft_sampling(&[0], &[&[0.3, 0.3]], &[&p, &p], &u),
        Err(MtpError::InvalidConfig("probabilities must sum to 1.0"))
    );
    // Out-of-range / NaN uniforms
    assert_eq!(
        verify_mtp_draft_sampling(&[0], &[&q], &[&p, &p], &[f64::NAN, 0.1]),
        Err(MtpError::NonFinite("uniforms"))
    );
    assert_eq!(
        verify_mtp_draft_sampling(&[0], &[&q], &[&p, &p], &[1.0, 0.1]),
        Err(MtpError::InvalidConfig("uniforms must be in [0.0, 1.0)"))
    );
    assert_eq!(
        verify_mtp_draft_sampling(&[0], &[&q], &[&p, &p], &[-0.01, 0.1]),
        Err(MtpError::InvalidConfig("uniforms must be in [0.0, 1.0)"))
    );
}
