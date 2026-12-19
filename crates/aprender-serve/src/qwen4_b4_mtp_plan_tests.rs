use super::*;

#[test]
fn test_validate_b4_moe_dtypes_all_legal_and_refused() {
    assert_eq!(
        validate_b4_moe_dtypes(Qwen4B4MoeDtype::Q8_0, Qwen4B4MoeDtype::Q8_0),
        Ok("q8_0")
    );
    assert_eq!(
        validate_b4_moe_dtypes(Qwen4B4MoeDtype::Iq4Xs, Qwen4B4MoeDtype::Q5K),
        Ok("ud_q4_k_m")
    );
    assert_eq!(
        validate_b4_moe_dtypes(Qwen4B4MoeDtype::Q4K, Qwen4B4MoeDtype::Q5K),
        Ok("ud_q4_k_m")
    );
    assert_eq!(
        validate_b4_moe_dtypes(Qwen4B4MoeDtype::Q5K, Qwen4B4MoeDtype::Q6K),
        Ok("ud_q4_k_m")
    );
    // One Q8_0 operand + one non-Q8_0 operand must return ud_q4_k_m (kills && -> ||)
    assert_eq!(
        validate_b4_moe_dtypes(Qwen4B4MoeDtype::Q8_0, Qwen4B4MoeDtype::Q5K),
        Ok("ud_q4_k_m")
    );
    assert_eq!(
        validate_b4_moe_dtypes(Qwen4B4MoeDtype::Q4K, Qwen4B4MoeDtype::Q8_0),
        Ok("ud_q4_k_m")
    );
    assert_eq!(
        validate_b4_moe_dtypes(Qwen4B4MoeDtype::Q6K, Qwen4B4MoeDtype::Q5K),
        Err("unsupported B=4 MoE gate/up dtype: Q6K".into())
    );
    assert_eq!(
        validate_b4_moe_dtypes(Qwen4B4MoeDtype::Q4K, Qwen4B4MoeDtype::Iq4Xs),
        Err("unsupported B=4 MoE down dtype: Iq4Xs".into())
    );
    assert_eq!(
        validate_b4_moe_dtypes(Qwen4B4MoeDtype::Q4K, Qwen4B4MoeDtype::Q4K),
        Err("unsupported B=4 MoE down dtype: Q4K".into())
    );
}

#[test]
fn test_verify_k3_greedy_accept_0_1_2_3_and_max_seq_cap() {
    // 0 accepted (first draft mismatches -> commit target_argmax[0] only, rollback)
    let r0 = verify_k3_greedy_step(5, 64, 100, [10, 20, 30], [11, 20, 30, 40]).unwrap();
    assert_eq!(r0.accepted_count, 0);
    assert_eq!(r0.committed_len, 1);
    assert_eq!(r0.committed_tokens[0], 11);
    assert!(r0.rolled_back);
    assert_eq!(r0.next_pos, 6);

    // 1 accepted
    let r1 = verify_k3_greedy_step(5, 64, 100, [10, 20, 30], [10, 21, 30, 40]).unwrap();
    assert_eq!(r1.accepted_count, 1);
    assert_eq!(r1.committed_len, 2);
    assert_eq!(&r1.committed_tokens[..2], &[10, 21]);
    assert!(r1.rolled_back);
    assert_eq!(r1.next_pos, 7);

    // 2 accepted
    let r2 = verify_k3_greedy_step(5, 64, 100, [10, 20, 30], [10, 20, 31, 40]).unwrap();
    assert_eq!(r2.accepted_count, 2);
    assert_eq!(r2.committed_len, 3);
    assert_eq!(&r2.committed_tokens[..3], &[10, 20, 31]);
    assert!(r2.rolled_back);
    assert_eq!(r2.next_pos, 8);

    // All 3 accepted (4 committed tokens, no rollback!)
    let r3 = verify_k3_greedy_step(5, 64, 100, [10, 20, 30], [10, 20, 30, 40]).unwrap();
    assert_eq!(r3.accepted_count, 3);
    assert_eq!(r3.committed_len, 4);
    assert_eq!(r3.committed_tokens, [10, 20, 30, 40]);
    assert!(!r3.rolled_back);
    assert_eq!(r3.next_pos, 9);

    // Bounded by max_seq with all drafts matching: cur_pos=62, max_seq=64 -> no draft rejected
    let rcap = verify_k3_greedy_step(62, 64, 100, [10, 20, 30], [10, 20, 30, 40]).unwrap();
    assert_eq!(rcap.accepted_count, 1);
    assert_eq!(rcap.committed_len, 2);
    assert_eq!(rcap.next_pos, 64);
    assert!(!rcap.rolled_back);

    // Bounded by max_seq with draft 0 mismatch BEFORE hitting max_seq -> rolled_back=true
    let rcap_rej = verify_k3_greedy_step(62, 64, 100, [10, 20, 30], [11, 20, 30, 40]).unwrap();
    assert_eq!(rcap_rej.accepted_count, 0);
    assert_eq!(rcap_rej.committed_len, 1);
    assert_eq!(rcap_rej.next_pos, 63);
    assert!(rcap_rej.rolled_back);

    // Exact cur_pos=63, max_seq=64 boundary -> commits 1 token, no draft slot verified/rejected
    let rlast = verify_k3_greedy_step(63, 64, 100, [10, 20, 30], [10, 20, 30, 40]).unwrap();
    assert_eq!(rlast.accepted_count, 0);
    assert_eq!(rlast.committed_len, 1);
    assert_eq!(rlast.next_pos, 64);
    assert!(!rlast.rolled_back);

    // Even if target_argmax[0] != draft_toks[0] at cur_pos=63, max_seq=64, no draft is rejected
    let rlast_mis = verify_k3_greedy_step(63, 64, 100, [10, 20, 30], [11, 20, 30, 40]).unwrap();
    assert_eq!(rlast_mis.accepted_count, 0);
    assert_eq!(rlast_mis.committed_len, 1);
    assert_eq!(rlast_mis.next_pos, 64);
    assert!(!rlast_mis.rolled_back);

    // Exact upper valid token ID (99 with vocab=100) & minimum valid vocab=1
    let rmax_id = verify_k3_greedy_step(0, 64, 100, [99, 99, 99], [99, 99, 99, 99]).unwrap();
    assert_eq!(rmax_id.accepted_count, 3);
    assert_eq!(rmax_id.committed_tokens, [99, 99, 99, 99]);
    let rv1 = verify_k3_greedy_step(0, 64, 1, [0, 0, 0], [0, 0, 0, 0]).unwrap();
    assert_eq!(rv1.accepted_count, 3);
    assert_eq!(rv1.committed_len, 4);
}

#[test]
fn test_verify_k3_greedy_refusals() {
    assert_eq!(
        verify_k3_greedy_step(0, 64, 0, [0, 0, 0], [0, 0, 0, 0]),
        Err("vocab must be positive".into())
    );
    assert_eq!(
        verify_k3_greedy_step(64, 64, 100, [0, 0, 0], [0, 0, 0, 0]),
        Err("cur_pos 64 >= max_seq 64".into())
    );
    // NaN sentinel and >= vocab refused at EVERY target_argmax[0..4] index
    for i in 0..4usize {
        let mut t_nan = [10, 20, 30, 40];
        t_nan[i] = QWEN4_B4_NAN_SENTINEL;
        assert_eq!(
            verify_k3_greedy_step(0, 64, 100, [10, 20, 30], t_nan),
            Err(format!("target_argmax[{i}] is NaN sentinel"))
        );
        let mut t_oob = [10, 20, 30, 40];
        t_oob[i] = 100;
        assert_eq!(
            verify_k3_greedy_step(0, 64, 100, [10, 20, 30], t_oob),
            Err(format!("target_argmax[{i}]=100 >= vocab 100"))
        );
    }
    // >= vocab refused at EVERY draft_toks[0..3] index
    for i in 0..3usize {
        let mut d_oob = [10, 20, 30];
        d_oob[i] = 100;
        assert_eq!(
            verify_k3_greedy_step(0, 64, 100, d_oob, [0, 0, 0, 0]),
            Err(format!("draft_toks[{i}]=100 >= vocab 100"))
        );
    }
}

#[test]
fn test_build_b4_graph_report_metrics_and_zero_guards() {
    let r = build_b4_graph_report(true, 10, 30, 24, 4, 34, 500.0);
    assert!(r.graph_captured);
    assert_eq!(r.replay_count, 10);
    assert_eq!(r.drafted, 30);
    assert_eq!(r.accepted, 24);
    assert_eq!(r.rollbacks, 4);
    assert_eq!(r.committed_tokens, 34);
    assert!((r.acceptance_rate - 0.8).abs() < 1e-12);
    assert!((r.elapsed_ms - 500.0).abs() < 1e-12);
    assert!((r.effective_tok_s - 68.0).abs() < 1e-12);

    let rz = build_b4_graph_report(false, 0, 0, 0, 0, 0, 0.0);
    assert!(!rz.graph_captured);
    assert_eq!(rz.acceptance_rate, 0.0);
    assert_eq!(rz.effective_tok_s, 0.0);

    let rnan = build_b4_graph_report(true, 1, 3, 2, 1, 3, f64::NAN);
    assert_eq!(rnan.effective_tok_s, 0.0);
    let rneg = build_b4_graph_report(true, 1, 3, 2, 1, 3, -5.0);
    assert_eq!(rneg.effective_tok_s, 0.0);

    // drafted == 1 and elapsed_ms in (0, 1] boundaries
    let rsub = build_b4_graph_report(true, 1, 1, 1, 0, 2, 0.5);
    assert!((rsub.acceptance_rate - 1.0).abs() < 1e-12);
    assert!((rsub.effective_tok_s - 4000.0).abs() < 1e-12);
}
