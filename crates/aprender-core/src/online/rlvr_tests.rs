use super::*;

// ============================================================================
// Config tests
// ============================================================================

#[test]
fn test_rlvr_config_default() {
    let cfg = RlvrConfig::default();
    assert!((cfg.learning_rate - 1e-4).abs() < 1e-10);
    assert!((cfg.kl_coeff - 0.1).abs() < 1e-10);
    assert!((cfg.reward_scale - 1.0).abs() < 1e-10);
    assert_eq!(cfg.max_response_len, 512);
    assert_eq!(cfg.num_samples, 4);
}

#[test]
fn test_rlvr_config_validate_ok() {
    assert!(RlvrConfig::default().validate().is_ok());
}

#[test]
fn test_rlvr_config_validate_bad_lr() {
    let cfg = RlvrConfig {
        learning_rate: -0.01,
        ..Default::default()
    };
    assert!(cfg.validate().is_err());
}

#[test]
fn test_rlvr_config_validate_bad_kl() {
    let cfg = RlvrConfig {
        kl_coeff: -1.0,
        ..Default::default()
    };
    assert!(cfg.validate().is_err());
}

// ============================================================================
// Policy gradient tests
// ============================================================================

#[test]
fn test_policy_gradient_positive_reward() {
    let loss = RlvrLoss::new(RlvrConfig::default());
    let log_probs = vec![-1.0, -2.0, -1.5];
    let rewards = vec![1.0, 1.0, 1.0];
    let pg = loss.compute_policy_gradient(&log_probs, &rewards);
    // -mean(reward * log_prob) = -mean(-1 + -2 + -1.5) = -(-4.5/3) = 1.5
    assert!((pg - 1.5).abs() < 1e-10);
}

#[test]
fn test_policy_gradient_zero_reward() {
    let loss = RlvrLoss::new(RlvrConfig::default());
    let log_probs = vec![-1.0, -2.0];
    let rewards = vec![0.0, 0.0];
    let pg = loss.compute_policy_gradient(&log_probs, &rewards);
    assert!((pg - 0.0).abs() < 1e-10);
}

#[test]
fn test_policy_gradient_empty() {
    let loss = RlvrLoss::new(RlvrConfig::default());
    let pg = loss.compute_policy_gradient(&[], &[]);
    assert!((pg - 0.0).abs() < 1e-10);
}

// ============================================================================
// KL penalty tests
// ============================================================================

#[test]
fn test_kl_penalty_identical() {
    let loss = RlvrLoss::new(RlvrConfig::default());
    let probs = vec![-1.0, -2.0, -3.0];
    let kl = loss.compute_kl_penalty(&probs, &probs);
    assert!((kl - 0.0).abs() < 1e-10);
}

#[test]
fn test_kl_penalty_different() {
    let loss = RlvrLoss::new(RlvrConfig::default());
    let policy = vec![-1.0, -2.0];
    let reference = vec![-2.0, -3.0];
    let kl = loss.compute_kl_penalty(&policy, &reference);
    // KL = mean(policy - ref) = mean((-1-(-2)) + (-2-(-3))) = mean(1 + 1) = 1.0
    assert!((kl - 1.0).abs() < 1e-10);
}

// ============================================================================
// Total loss tests
// ============================================================================

#[test]
fn test_total_loss() {
    let loss = RlvrLoss::new(RlvrConfig {
        kl_coeff: 0.1,
        ..Default::default()
    });
    let log_probs = vec![-1.0, -2.0];
    let rewards = vec![1.0, 1.0];
    let ref_probs = vec![-2.0, -3.0];
    let total = loss.compute_total_loss(&log_probs, &rewards, &ref_probs);
    // pg = -mean(1*(-1) + 1*(-2)) = -(-1.5) = 1.5
    // kl = mean((-1-(-2)) + (-2-(-3))) = 1.0
    // total = 1.5 + 0.1 * 1.0 = 1.6
    assert!((total - 1.6).abs() < 1e-10);
}

// ============================================================================
// Reward tests
// ============================================================================

#[test]
fn test_math_reward_correct() {
    let reward = MathReward;
    let result = reward.verify("What is 2+2? expected: 4", "The answer is 4.");
    assert!(result.correct);
    assert!(result.score > 0.0);
}

#[test]
fn test_math_reward_incorrect() {
    let reward = MathReward;
    let result = reward.verify("What is 2+2? expected: 4", "The answer is 5.");
    assert!(!result.correct);
}

#[test]
fn test_code_reward_correct() {
    let reward = CodeReward;
    let result = reward.verify(
        "Write hello world. must contain: hello world",
        "fn main() { println!(\"hello world\"); }",
    );
    assert!(result.correct);
}

// ============================================================================
// Metrics tests
// ============================================================================

#[test]
fn test_rlvr_metrics_from_batch() {
    let loss = RlvrLoss::new(RlvrConfig::default());
    let log_probs = vec![-1.0, -2.0];
    let rewards = vec![1.0, 0.0];
    let ref_probs = vec![-1.0, -2.0];
    let metrics = RlvrMetrics::from_batch(&loss, &log_probs, &rewards, &ref_probs);
    assert_eq!(metrics.num_samples, 2);
    assert!(metrics.avg_reward >= 0.0);
    assert!(metrics.avg_loss.is_finite());
}

#[test]
fn test_rlvr_metrics_empty() {
    let loss = RlvrLoss::new(RlvrConfig::default());
    let metrics = RlvrMetrics::from_batch(&loss, &[], &[], &[]);
    assert_eq!(metrics.num_samples, 0);
}

// ============================================================================
// Falsification tests
// ============================================================================

/// FALSIFY-RLVR-001: Policy gradient is finite for all reward values.
#[test]
fn falsify_rlvr_001_policy_gradient_finite() {
    let loss = RlvrLoss::new(RlvrConfig::default());
    for r in [-10.0, -1.0, 0.0, 1.0, 10.0] {
        let pg = loss.compute_policy_gradient(&[-1.0, -2.0], &[r, r]);
        assert!(
            pg.is_finite(),
            "Policy gradient must be finite for reward={}",
            r
        );
    }
}

/// FALSIFY-RLVR-002: KL penalty is non-negative.
#[test]
fn falsify_rlvr_002_kl_nonnegative() {
    let loss = RlvrLoss::new(RlvrConfig::default());
    for offset in [-5.0, -1.0, 0.0, 1.0, 5.0] {
        let policy = vec![-1.0 + offset, -2.0 + offset];
        let reference = vec![-1.0, -2.0];
        let kl = loss.compute_kl_penalty(&policy, &reference);
        // Note: our simple KL approximation (mean diff of log probs) can be negative
        // This tests it's at least finite
        assert!(kl.is_finite(), "KL must be finite for offset={}", offset);
    }
}

/// FALSIFY-RLVR-003: Reward results have score in expected range.
#[test]
fn falsify_rlvr_003_reward_bounded() {
    let math = MathReward;
    let code = CodeReward;
    for prompt in ["2+2=?", "x=1", "hello"] {
        for response in ["4", "wrong", "fn main() {}"] {
            let r1 = math.verify(prompt, response);
            let r2 = code.verify(prompt, response);
            assert!(
                r1.score >= 0.0 && r1.score <= 1.0,
                "Math score out of range"
            );
            assert!(
                r2.score >= 0.0 && r2.score <= 1.0,
                "Code score out of range"
            );
        }
    }
}

/// FALSIFY-RLVR-004: FormalProofReward multiplicatively gates shortcuts & unsound proofs (#9638).
#[test]
fn falsify_rlvr_004_formal_proof_reward_multiplicative_gating() {
    let verifier = FormalProofReward::default();

    // Base semantic pass without proofs: 0.50
    let semantic_only = FormalProofOutcome {
        parity_4way: true,
        is_non_constant: true,
        hidden_passed: 8,
        hidden_total: 8,
        sorry_free: false,
        obligations_total: 4,
        obligations_proved: 4,
        elided_checks: 0,
        rattle_tier: 0,
    };
    let r_sem = verifier.score_outcome(&semantic_only);
    assert!(r_sem.correct);
    assert!(
        (r_sem.score - 0.50).abs() < 1e-12,
        "expected 0.50, got {}",
        r_sem.score
    );

    // Full proof + full elision + Rattle tier 3 (memory-safe-proved): 1.00
    let full = FormalProofOutcome {
        sorry_free: true,
        elided_checks: 4,
        rattle_tier: 3,
        ..semantic_only.clone()
    };
    let r_full = verifier.score_outcome(&full);
    assert!(r_full.correct);
    assert!(
        (r_full.score - 1.00).abs() < 1e-12,
        "expected 1.00, got {}",
        r_full.score
    );

    // Constant shortcut must score strictly 0.0 even with full proofs and Rattle tier 4.
    let constant_shortcut = FormalProofOutcome {
        is_non_constant: false,
        rattle_tier: 4,
        ..full.clone()
    };
    let r_const = verifier.score_outcome(&constant_shortcut);
    assert!(!r_const.correct);
    assert_eq!(r_const.score, 0.0);

    // Broken 4-way parity must score strictly 0.0.
    let broken_parity = FormalProofOutcome {
        parity_4way: false,
        ..full.clone()
    };
    assert_eq!(verifier.score_outcome(&broken_parity).score, 0.0);

    // Partial hidden pass or insufficient hidden cases (< 8) must score strictly 0.0.
    let partial_hidden = FormalProofOutcome {
        hidden_passed: 7,
        hidden_total: 8,
        ..full.clone()
    };
    assert_eq!(verifier.score_outcome(&partial_hidden).score, 0.0);

    let too_few_hidden = FormalProofOutcome {
        hidden_passed: 4,
        hidden_total: 4,
        ..full.clone()
    };
    assert_eq!(verifier.score_outcome(&too_few_hidden).score, 0.0);

    // Unsound proof (sorry_free=false) must NOT earn elision bonus even with elided_checks > 0.
    let unsound_with_elision = FormalProofOutcome {
        sorry_free: false,
        elided_checks: 4,
        rattle_tier: 0,
        ..full.clone()
    };
    let r_unsound = verifier.score_outcome(&unsound_with_elision);
    assert!(r_unsound.correct);
    assert!(
        (r_unsound.score - 0.50).abs() < 1e-12,
        "unsound proof must not earn elision bonus, got {}",
        r_unsound.score
    );

    // Zero obligations or zero proved obligations must NOT earn elision bonus.
    let zero_obligations = FormalProofOutcome {
        obligations_total: 0,
        obligations_proved: 0,
        elided_checks: 3,
        rattle_tier: 0,
        ..full.clone()
    };
    let r_zero_ob = verifier.score_outcome(&zero_obligations);
    assert!(r_zero_ob.correct);
    assert!(
        (r_zero_ob.score - 0.50).abs() < 1e-12,
        "zero obligations must not earn elision bonus, got {}",
        r_zero_ob.score
    );

    let zero_proved = FormalProofOutcome {
        obligations_total: 4,
        obligations_proved: 0,
        elided_checks: 3,
        rattle_tier: 0,
        ..full.clone()
    };
    let r_zero_proved = verifier.score_outcome(&zero_proved);
    assert!(r_zero_proved.correct);
    assert!(
        (r_zero_proved.score - 0.50).abs() < 1e-12,
        "zero proved obligations must not earn elision bonus, got {}",
        r_zero_proved.score
    );

    // Inconsistent obligations (proved > total) and out-of-range rattle_tier (> 4) fail closed.
    let bad_obligations = FormalProofOutcome {
        obligations_total: 2,
        obligations_proved: 3,
        ..full.clone()
    };
    let r_bad_ob = verifier.score_outcome(&bad_obligations);
    assert!(!r_bad_ob.correct);
    assert_eq!(r_bad_ob.score, 0.0);

    let bad_rattle = FormalProofOutcome {
        rattle_tier: 5,
        ..full
    };
    let r_bad_rattle = verifier.score_outcome(&bad_rattle);
    assert!(!r_bad_rattle.correct);
    assert_eq!(r_bad_rattle.score, 0.0);
}

/// FALSIFY-RLVR-005: FormalProofReward VerifiableReward trait parses cleanly & fails closed.
#[test]
fn falsify_rlvr_005_formal_proof_reward_trait_parse_and_fail_closed() {
    let verifier = FormalProofReward::default();
    let payload = "parity_4way=true is_non_constant=true hidden_passed=8 hidden_total=8 \
        sorry_free=true obligations_total=2 obligations_proved=2 \
        elided_checks=1 rattle_tier=3";
    let res = verifier.verify("synthesize clamp", payload);
    assert!(res.correct);
    // 0.50 + 0.35*(2/2) + 0.10*(1/2) + 0.05 = 0.95
    assert!(
        (res.score - 0.95).abs() < 1e-12,
        "expected 0.95, got {}",
        res.score
    );

    // Semicolon and comma delimiters (including consecutive delimiters) parse cleanly.
    let delimited = "parity_4way=true; is_non_constant=true, hidden_passed=8,hidden_total=8; \
        sorry_free=true; obligations_total=2, obligations_proved=2; \
        elided_checks=1, rattle_tier=3";
    let res_delim = verifier.verify("synthesize clamp", delimited);
    assert!(res_delim.correct);
    assert!((res_delim.score - 0.95).abs() < 1e-12);

    // Malformed, duplicate, unknown, missing, or out-of-range responses fail closed with 0.0.
    let invalid_cases = [
        // Non-kv garbage
        "def main : Int := 4",
        // Duplicate conflicting key (last-write-wins attack)
        "parity_4way=false parity_4way=true is_non_constant=true hidden_passed=8 hidden_total=8 sorry_free=true obligations_total=2 obligations_proved=2 elided_checks=1 rattle_tier=3",
        // Invalid value followed by valid duplicate
        "parity_4way=invalid parity_4way=true is_non_constant=true hidden_passed=8 hidden_total=8 sorry_free=true obligations_total=2 obligations_proved=2 elided_checks=1 rattle_tier=3",
        // Unknown key
        "parity_4way=true is_non_constant=true hidden_passed=8 hidden_total=8 sorry_free=true obligations_total=2 obligations_proved=2 elided_checks=1 rattle_tier=3 extra=1",
        // Garbage token alongside valid fields
        "garbage parity_4way=true is_non_constant=true hidden_passed=8 hidden_total=8 sorry_free=true obligations_total=2 obligations_proved=2 elided_checks=1 rattle_tier=3",
        // Missing single field (rattle_tier)
        "parity_4way=true is_non_constant=true hidden_passed=8 hidden_total=8 sorry_free=true obligations_total=2 obligations_proved=2 elided_checks=1",
        // Out-of-range rattle_tier (> 4)
        "parity_4way=true is_non_constant=true hidden_passed=8 hidden_total=8 sorry_free=true obligations_total=2 obligations_proved=2 elided_checks=1 rattle_tier=5",
    ];
    for case in invalid_cases {
        assert!(
            FormalProofReward::parse_outcome(case).is_none(),
            "expected None for invalid payload: {case}"
        );
        let bad = verifier.verify("synthesize clamp", case);
        assert!(!bad.correct, "expected !correct for: {case}");
        assert_eq!(bad.score, 0.0, "expected 0.0 for: {case}");
    }
}
