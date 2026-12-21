use super::*;
use crate::format::v2::{AprV2Metadata, AprV2Writer};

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
    KernelContext {
        m: 4096,
        k: 4096,
        n: 1,
        quant: QuantFormat::Q4K,
        batch: 1,
        sm_tier: 89,
    }
}

#[test]
fn quant_format_codes_are_distinct_and_ordered() {
    let cases = [
        (QuantFormat::Q4K, 0.2_f32),
        (QuantFormat::Q5K, 0.4),
        (QuantFormat::Q6K, 0.6),
        (QuantFormat::Iq4Nl, 0.8),
        (QuantFormat::Q8_0, 1.0),
    ];
    for (quant, code) in cases {
        let c = KernelContext {
            quant,
            ..Default::default()
        };
        assert!((c.features()[3] - code).abs() < 1e-6);
    }
}

#[test]
fn kernel_context_features_exact_and_finite_at_zero() {
    let zero = KernelContext {
        m: 0,
        k: 0,
        n: 0,
        quant: QuantFormat::Q4K,
        batch: 0,
        sm_tier: 0,
    };
    assert_eq!(zero.features(), [0.0, 0.0, 0.0, 0.2, 0.0, 0.0]);

    let c = KernelContext {
        m: 10,
        k: 20,
        n: 30,
        quant: QuantFormat::Iq4Nl,
        batch: 4,
        sm_tier: 121,
    };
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
        assert!(MacroKernelPolicy::new(bad).is_err());
    }
    let pol = MacroKernelPolicy::new(2.5).expect("valid lambda");
    for arm in &pol.arms {
        assert_eq!(arm.updates, 0);
        assert_eq!(arm.b_vec, [0.0; 6]);
        assert_eq!(arm.theta, [0.0; 6]);
        for i in 0..6 {
            for j in 0..6 {
                let exp = if i == j { 2.5 } else { 0.0 };
                assert_eq!(arm.a_mat[i * 6 + j], exp);
            }
        }
    }
}

#[test]
fn select_tiebreaks_to_zero_and_prefers_rewarded_arm() {
    let mut pol = MacroKernelPolicy::new(1.0).expect("new");
    let ctx = sample_ctx();
    let (arm0, act0) = pol.select(&ctx);
    assert_eq!(arm0, 0);
    assert_eq!(act0, KernelAction::for_arm(0));

    pol.observe(&ctx, 2, 1.5).expect("observe arm 2");
    let (arm, act) = pol.select(&ctx);
    assert_eq!(arm, 2);
    assert_eq!(act, KernelAction::for_arm(2));
    assert_eq!(pol.arms[2].updates, 1);

    // Verify exact Cholesky solution A * theta == b.
    let a = &pol.arms[2].a_mat;
    let b = &pol.arms[2].b_vec;
    let t = &pol.arms[2].theta;
    for i in 0..6 {
        let lhs: f32 = (0..6).map(|j| a[i * 6 + j] * t[j]).sum();
        assert!((lhs - b[i]).abs() < 1e-4, "row {i}: {lhs} != {}", b[i]);
    }
    assert!(a[1] > 0.0);
}

#[test]
fn observe_rejects_invalid_arm_or_reward() {
    let mut pol = MacroKernelPolicy::new(1.0).expect("new");
    let ctx = sample_ctx();
    assert!(pol.observe(&ctx, NUM_ARMS, 1.0).is_err());
    assert!(pol.observe(&ctx, 0, -0.01).is_err());
    assert!(pol.observe(&ctx, 0, f32::NAN).is_err());
    assert!(pol.observe(&ctx, 0, f32::INFINITY).is_err());
    assert!(pol.observe(&ctx, 0, 0.0).is_ok());
    assert_eq!(pol.arms[0].updates, 1);
}

#[test]
fn step_env_drives_learn_environment_and_fails_closed() {
    let mut pol = MacroKernelPolicy::new(1.0).expect("new");
    let ctx = sample_ctx();
    let mut env = FixedEnv {
        ctx,
        reward: 2.0,
        seen: None,
    };
    let (arm, act, r) = pol.step_env(&mut env).expect("step");
    assert_eq!(arm, 0);
    assert_eq!(act, KernelAction::for_arm(0));
    assert_eq!(env.seen, Some(KernelAction::for_arm(0)));
    assert_eq!(r, 2.0);
    assert_eq!(pol.arms[0].updates, 1);

    let mut bad_env = FixedEnv {
        ctx,
        reward: -1.0,
        seen: None,
    };
    assert!(pol.step_env(&mut bad_env).is_err());
}

#[test]
fn apr_v2_roundtrip_is_bit_exact_including_gram_matrix() {
    let mut pol = MacroKernelPolicy::new(1.5).expect("new");
    let ctx1 = sample_ctx();
    let ctx2 = KernelContext {
        m: 128,
        k: 8192,
        n: 4,
        quant: QuantFormat::Q6K,
        batch: 2,
        sm_tier: 121,
    };
    pol.observe(&ctx1, 1, 1.25).expect("obs1");
    pol.observe(&ctx2, 3, 0.75).expect("obs2");

    let bytes1 = pol.save_apr_bytes().expect("save1");
    let loaded = MacroKernelPolicy::load_apr_bytes(&bytes1).expect("load");
    assert_eq!(loaded, pol);
    let bytes2 = loaded.save_apr_bytes().expect("save2");
    assert_eq!(bytes1, bytes2);
}

#[test]
fn load_apr_bytes_fails_closed_on_malformed_inputs() {
    assert!(MacroKernelPolicy::load_apr_bytes(b"not-apr").is_err());

    let mut w = AprV2Writer::new(AprV2Metadata::new("wrong-type"));
    assert!(MacroKernelPolicy::load_apr_bytes(&w.write().expect("w")).is_err());

    let mut w = AprV2Writer::new(AprV2Metadata::new("apr-learn-policy-v1"));
    assert!(MacroKernelPolicy::load_apr_bytes(&w.write().expect("w")).is_err());

    let mut w = AprV2Writer::new(AprV2Metadata::new("apr-learn-policy-v1"));
    w.add_f32_tensor("bandit.state", vec![1], &[0.0]);
    assert!(MacroKernelPolicy::load_apr_bytes(&w.write().expect("w")).is_err());

    let make_mutated = |mutate: &dyn Fn(&mut [f32])| -> Vec<u8> {
        let pol = MacroKernelPolicy::new(1.0).expect("new");
        let mut vals = Vec::with_capacity(NUM_ARMS * 49);
        for arm in &pol.arms {
            vals.extend_from_slice(&arm.a_mat);
            vals.extend_from_slice(&arm.b_vec);
            vals.extend_from_slice(&arm.theta);
            vals.push(arm.updates as f32);
        }
        mutate(&mut vals);
        let mut w = AprV2Writer::new(AprV2Metadata::new("apr-learn-policy-v1"));
        w.add_f32_tensor("bandit.state", vec![NUM_ARMS, 49], &vals);
        w.write().expect("write")
    };

    assert!(MacroKernelPolicy::load_apr_bytes(&make_mutated(&|v| v[0] = f32::NAN)).is_err());
    assert!(MacroKernelPolicy::load_apr_bytes(&make_mutated(&|v| v[0] = 0.0)).is_err());
    assert!(MacroKernelPolicy::load_apr_bytes(&make_mutated(&|v| v[48] = -1.0)).is_err());
    assert!(MacroKernelPolicy::load_apr_bytes(&make_mutated(&|v| v[48] = 1.5)).is_err());
}
