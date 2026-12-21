use super::*;

struct FixedEnv {
    ctx: KernelContext,
    reward: f32,
    seen: Option<KernelAction>,
}

impl LearnEnvironment for FixedEnv {
    fn context(&self) -> KernelContext {
        self.ctx
    }
    fn evaluate(&mut self, action: KernelAction) -> f32 {
        self.seen = Some(action);
        self.reward
    }
}

fn sample_ctx() -> KernelContext {
    KernelContext([4096, 4096, 1], QuantFormat::Q4K, 1, 89)
}

#[test]
fn for_arm_pins_all_16_action_literals_and_clamps_oob() {
    assert_eq!(
        KernelAction::for_arm(0),
        KernelAction {
            num_warps: 4,
            tile_size: 64,
            prefetch_dist: 1,
            dispatch_path: 0
        }
    );
    assert_eq!(
        KernelAction::for_arm(1),
        KernelAction {
            num_warps: 8,
            tile_size: 128,
            prefetch_dist: 2,
            dispatch_path: 1
        }
    );
    assert_eq!(
        KernelAction::for_arm(2),
        KernelAction {
            num_warps: 8,
            tile_size: 256,
            prefetch_dist: 3,
            dispatch_path: 2
        }
    );
    assert_eq!(
        KernelAction::for_arm(3),
        KernelAction {
            num_warps: 4,
            tile_size: 128,
            prefetch_dist: 2,
            dispatch_path: 3
        }
    );
    assert_eq!(
        KernelAction::for_arm(4),
        KernelAction {
            num_warps: 4,
            tile_size: 128,
            prefetch_dist: 2,
            dispatch_path: 3
        }
    );
    assert_eq!(KernelAction::for_arm(99), KernelAction::for_arm(3));
}

#[test]
fn quant_format_parse_and_codes_are_case_sensitive() {
    let cases = [
        ("q4k", QuantFormat::Q4K, 0.2_f32),
        ("q5k", QuantFormat::Q5K, 0.4),
        ("q6k", QuantFormat::Q6K, 0.6),
        ("iq4nl", QuantFormat::Iq4Nl, 0.8),
        ("q8_0", QuantFormat::Q8_0, 1.0),
    ];
    for (s, q, code) in cases {
        assert_eq!(QuantFormat::parse(s).expect("parse"), q);
        let c = KernelContext([0, 0, 0], q, 0, 0);
        assert!((c.features()[3] - code).abs() < 1e-6);
    }
    let e = QuantFormat::parse("unknown").expect_err("unknown must fail");
    assert!(e.to_string().contains("unknown quant"));
    assert!(QuantFormat::parse("Q4K").is_err());
    assert!(QuantFormat::parse("Q8_0").is_err());
}

#[test]
fn kernel_context_features_exact_and_finite_at_zero() {
    let zero = KernelContext([0, 0, 0], QuantFormat::Q4K, 0, 0);
    assert_eq!(zero.features(), [0.0, 0.0, 0.0, 0.2, 0.0, 0.0]);

    let c = KernelContext([10, 20, 30], QuantFormat::Iq4Nl, 4, 121);
    let f = c.features();
    assert!((f[0] - 11.0_f32.ln()).abs() < 1e-6);
    assert!((f[1] - 21.0_f32.ln()).abs() < 1e-6);
    assert!((f[2] - 31.0_f32.ln()).abs() < 1e-6);
    assert!((f[3] - 0.8).abs() < 1e-6);
    assert!((f[4] - 5.0_f32.ln()).abs() < 1e-6);
    assert!((f[5] - 1.21).abs() < 1e-6);
}

#[test]
fn policy_new_validates_lambda_and_initializes_diagonal() {
    for bad in [0.0, -1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let e = MacroKernelPolicy::new(bad).expect_err("bad lambda");
        assert!(e.to_string().contains("lambda must be > 0"));
    }
    let pol = MacroKernelPolicy::new(2.5).expect("valid lambda");
    for idx in 0..NUM_ARMS {
        assert_eq!(pol.updates[idx], 0);
        assert_eq!(pol.b_vec[idx], [0.0; 6]);
        assert_eq!(pol.theta[idx], [0.0; 6]);
        for i in 0..6 {
            for j in 0..6 {
                assert_eq!(pol.a_mat[idx][i * 6 + j], if i == j { 2.5 } else { 0.0 });
            }
        }
    }
}

#[test]
fn observe_accumulates_all_6_dims_and_solves_ridge() {
    let mut pol = MacroKernelPolicy::new(1.0).expect("new");
    let ctx1 = sample_ctx();
    let ctx2 = KernelContext([128, 256, 4], QuantFormat::Q8_0, 2, 121);
    let (x1, x2) = (ctx1.features(), ctx2.features());
    pol.observe(&ctx1, 2, 1.5).expect("obs1");
    pol.observe(&ctx2, 2, 0.5).expect("obs2");
    assert_eq!(pol.updates[2], 2);

    let a = &pol.a_mat[2];
    let b = &pol.b_vec[2];
    let t = &pol.theta[2];
    for i in 0..6 {
        let exp_b = x1[i] * 1.5 + x2[i] * 0.5;
        assert!((b[i] - exp_b).abs() < 1e-5, "b[{i}]: {} != {exp_b}", b[i]);
        for j in 0..6 {
            let exp_a = (if i == j { 1.0 } else { 0.0 }) + x1[i] * x1[j] + x2[i] * x2[j];
            assert!((a[i * 6 + j] - exp_a).abs() < 1e-4, "a[{i},{j}]");
        }
        let lhs: f32 = (0..6).map(|j| a[i * 6 + j] * t[j]).sum();
        assert!((lhs - b[i]).abs() < 1e-4, "row {i}: {lhs} != {}", b[i]);
    }
    // Kills `score()` `(0..6)` -> `(0..5)` via closed-form ridge identity + isolated dim-5 weight.
    let mut pol_s = MacroKernelPolicy::new(1.0).expect("new");
    pol_s.observe(&ctx1, 0, 1.5).expect("obs");
    let norm2: f32 = x1.iter().map(|v| v * v).sum();
    let expected_sc = 1.5 * norm2 / (1.0 + norm2);
    assert!((pol_s.score(&ctx1, 0) - expected_sc).abs() < 1e-4);
    pol_s.theta[0] = [0.0, 0.0, 0.0, 0.0, 0.0, 2.0];
    assert!((pol_s.score(&ctx1, 0) - 2.0 * x1[5]).abs() < 1e-5);
}

#[test]
fn select_handles_all_negative_scores_dot_vs_sum_and_tiebreak() {
    let mut pol = MacroKernelPolicy::new(1.0).expect("new");
    let ctx = sample_ctx();
    assert_eq!(pol.select(&ctx).0, 0);

    pol.theta = [[-5.0; 6], [-1.0; 6], [-3.0; 6], [-4.0; 6]];
    assert_eq!(pol.select(&ctx).0, 1);

    pol.theta = [[0.0; 6]; 4];
    pol.theta[1] = [10.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    pol.theta[2] = [0.0, 0.0, 20.0, 0.0, 0.0, 0.0];
    let (arm, act) = pol.select(&ctx);
    assert_eq!(arm, 1);
    assert_eq!(act, KernelAction::for_arm(1));

    // Kills `0..NUM_ARMS` -> `0..NUM_ARMS-1` (arm 3 winning).
    pol.theta = [[0.0; 6]; 4];
    pol.theta[3] = [1.0; 6];
    assert_eq!(pol.select(&ctx), (3, KernelAction::for_arm(3)));
}

#[test]
fn observe_rejects_invalid_and_saturates_updates_and_catches_overflow() {
    let mut pol = MacroKernelPolicy::new(1.0).expect("new");
    let ctx = sample_ctx();
    for bad_r in [-0.01, f32::NAN, f32::INFINITY] {
        let e = pol.observe(&ctx, 0, bad_r).expect_err("bad reward");
        assert!(e.to_string().contains("invalid arm or reward"));
    }
    let e_arm = pol.observe(&ctx, NUM_ARMS, 1.0).expect_err("bad arm");
    assert!(e_arm.to_string().contains("invalid arm or reward"));
    let e_ovf = pol.observe(&ctx, 0, f32::MAX).expect_err("overflow");
    assert!(e_ovf.to_string().contains("non-finite theta"));

    // Mixed finite/non-finite theta (5 finite + 1 +inf): A is diagonal with lambda=1e-30 on dims
    // 0,1,2,4,5 (L_ii=1e-15) and 0.04 on dim 3 (L_33=0.2); b=[1e20, 0, 0, 0.2, 0, 0]. Forward sub
    // gives finite y=[1e35, 0, 0, 1, 0, 0]; backward sub gives theta=[+inf, 0, 0, 5, 0, 0].
    // Kills `theta.iter().any(|v| !v.is_finite())` -> `.all(...)`.
    let mut pol_mix = MacroKernelPolicy::new(1e-30).expect("small lambda");
    let zero_q4 = KernelContext([0, 0, 0], QuantFormat::Q4K, 0, 0);
    pol_mix.b_vec[0][0] = 1e20;
    let mut a_chk = pol_mix.a_mat[0];
    let mut b_chk = pol_mix.b_vec[0];
    let x_chk = zero_q4.features();
    for i in 0..6 {
        b_chk[i] += x_chk[i] * 1.0;
        (0..6).for_each(|j| a_chk[i * 6 + j] += x_chk[i] * x_chk[j]);
    }
    let sol_chk = Matrix::from_vec(6, 6, a_chk.to_vec())
        .and_then(|m| m.cholesky_solve(&Vector::from_slice(&b_chk)))
        .expect("cholesky succeeds");
    assert_eq!(
        sol_chk.as_slice().iter().filter(|v| v.is_finite()).count(),
        5
    );
    assert!(!sol_chk.as_slice()[0].is_finite());
    let e_mix = pol_mix
        .observe(&zero_q4, 0, 1.0)
        .expect_err("mixed non-finite theta");
    assert!(e_mix.to_string().contains("non-finite theta"));

    assert!(pol.observe(&ctx, 0, 0.0).is_ok());
    assert_eq!(pol.updates[0], 1);

    pol.updates[3] = u64::MAX;
    pol.observe(&ctx, 3, 1.0).expect("saturate");
    assert_eq!(pol.updates[3], u64::MAX);
}

#[test]
fn step_env_drives_winning_arm_and_fails_closed() {
    let mut pol = MacroKernelPolicy::new(1.0).expect("new");
    let ctx = sample_ctx();
    pol.theta[2] = [1.0; 6];
    let mut env = FixedEnv {
        ctx,
        reward: 2.0,
        seen: None,
    };
    let (arm, act, r) = pol.step_env(&mut env).expect("step");
    assert_eq!(arm, 2);
    assert_eq!(act, KernelAction::for_arm(2));
    assert_eq!(env.seen, Some(KernelAction::for_arm(2)));
    assert_eq!(r, 2.0);
    assert_eq!(pol.updates[2], 1);
    assert_eq!(pol.updates[0], 0);

    let mut bad_env = FixedEnv {
        ctx,
        reward: -1.0,
        seen: None,
    };
    assert!(pol.step_env(&mut bad_env).is_err());
}

#[test]
fn apr_v2_roundtrip_preserves_gram_matrix_exact_u64_updates_and_shape() {
    let mut pol = MacroKernelPolicy::new(1.5).expect("new");
    let ctx1 = sample_ctx();
    let ctx2 = KernelContext([128, 8192, 4], QuantFormat::Q6K, 2, 121);
    pol.observe(&ctx1, 1, 1.25).expect("obs1");
    pol.observe(&ctx2, 3, 0.75).expect("obs2");
    // Exact u64::MAX proves zero 2^24 float rounding loss.
    pol.updates[2] = u64::MAX;

    let bytes1 = pol.save_apr_bytes().expect("save1");
    // Pin .apr v2 container layout, model_type, tensor shape [4, 48], and metadata updates.
    let reader = crate::format::v2::AprV2Reader::from_bytes(&bytes1).expect("read");
    assert_eq!(reader.metadata().model_type, "apr-learn-policy-v1");
    let entry = reader.get_tensor("bandit.state").expect("tensor entry");
    assert_eq!(entry.shape, vec![NUM_ARMS, 48]);
    assert_eq!(
        reader.metadata().custom.get("updates"),
        Some(&serde_json::json!([0u64, 1u64, u64::MAX, 1u64]))
    );

    let loaded = MacroKernelPolicy::load_apr_bytes(&bytes1).expect("load");
    assert_eq!(loaded, pol);
    assert_eq!(loaded.save_apr_bytes().expect("save2"), bytes1);
}

#[test]
fn load_apr_bytes_fails_closed_on_malformed_checkpoints() {
    use crate::format::v2::{AprV2Metadata, AprV2Writer};

    assert!(MacroKernelPolicy::load_apr_bytes(b"not-apr")
        .expect_err("garbage")
        .to_string()
        .contains("apr read"));

    // Wrong model_type WITH a valid 192-f32 bandit.state tensor + valid updates (kills model_type guard bypass).
    let valid_pol = MacroKernelPolicy::new(1.0).expect("new");
    let mut valid_flat = Vec::with_capacity(NUM_ARMS * 48);
    for i in 0..NUM_ARMS {
        valid_flat.extend_from_slice(&valid_pol.a_mat[i]);
        valid_flat.extend_from_slice(&valid_pol.b_vec[i]);
        valid_flat.extend_from_slice(&valid_pol.theta[i]);
    }
    let mut bad_meta = AprV2Metadata::new("wrong-type");
    bad_meta
        .custom
        .insert("updates".into(), serde_json::json!([0, 0, 0, 0]));
    let mut w = AprV2Writer::new(bad_meta);
    w.add_f32_tensor("bandit.state", vec![NUM_ARMS, 48], &valid_flat);
    assert!(MacroKernelPolicy::load_apr_bytes(&w.write().expect("w"))
        .expect_err("wrong type with valid tensor")
        .to_string()
        .contains("invalid policy checkpoint"));

    let mut w = AprV2Writer::new(AprV2Metadata::new("apr-learn-policy-v1"));
    assert!(MacroKernelPolicy::load_apr_bytes(&w.write().expect("w")).is_err());

    // Both 191 (< 192) and 193 (> 192, kills == -> >=) must fail closed.
    for bad_len in [191usize, 193usize] {
        let mut meta = AprV2Metadata::new("apr-learn-policy-v1");
        meta.custom
            .insert("updates".into(), serde_json::json!([0, 0, 0, 0]));
        let mut w = AprV2Writer::new(meta);
        w.add_f32_tensor("bandit.state", vec![bad_len], &vec![1.0f32; bad_len]);
        assert!(MacroKernelPolicy::load_apr_bytes(&w.write().expect("w"))
            .expect_err("bad len")
            .to_string()
            .contains("invalid policy checkpoint"));
    }

    let make = |mut_vals: &dyn Fn(&mut [f32]), upd: Option<serde_json::Value>| -> Vec<u8> {
        let pol = MacroKernelPolicy::new(1.0).expect("new");
        let mut flat = Vec::with_capacity(NUM_ARMS * 48);
        for i in 0..NUM_ARMS {
            flat.extend_from_slice(&pol.a_mat[i]);
            flat.extend_from_slice(&pol.b_vec[i]);
            flat.extend_from_slice(&pol.theta[i]);
        }
        mut_vals(&mut flat);
        let mut meta = AprV2Metadata::new("apr-learn-policy-v1");
        if let Some(u) = upd {
            meta.custom.insert("updates".into(), u);
        }
        let mut w = AprV2Writer::new(meta);
        w.add_f32_tensor("bandit.state", vec![NUM_ARMS, 48], &flat);
        w.write().expect("w")
    };

    // NaN, +INF, and -INF in tensor (kills is_finite -> !is_nan / != +INF).
    for (idx, bad_f) in [
        (0usize, f32::NAN),
        (1usize, f32::INFINITY),
        (1usize, f32::NEG_INFINITY),
    ] {
        let e = MacroKernelPolicy::load_apr_bytes(&make(
            &|v| v[idx] = bad_f,
            Some(serde_json::json!([0, 0, 0, 0])),
        ))
        .expect_err("non-finite tensor");
        assert!(e.to_string().contains("invalid policy checkpoint"));
    }
    // Non-positive diagonal at arm 0 dim 0/5 AND arm 1 dim 0 (48) + arm 3 dim 5 (179) (kills arm-0-only check).
    for idx in [0usize, 35usize, 48usize, 179usize] {
        let e = MacroKernelPolicy::load_apr_bytes(&make(
            &|v| v[idx] = 0.0,
            Some(serde_json::json!([0, 0, 0, 0])),
        ))
        .expect_err("zero diag");
        assert!(e.to_string().contains("non-positive diagonal in A"));
    }
    // Missing / wrong-len / negative updates.
    for bad_u in [
        None,
        Some(serde_json::json!([0, 0, 0])),
        Some(serde_json::json!([0, 0, 0, 0, 0])),
        Some(serde_json::json!([-1, 0, 0, 0])),
    ] {
        let e = MacroKernelPolicy::load_apr_bytes(&make(&|_| {}, bad_u)).expect_err("bad upd");
        assert!(e.to_string().contains("invalid policy updates"));
    }
}
