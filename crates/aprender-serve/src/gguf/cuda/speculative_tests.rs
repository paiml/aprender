#[test]
fn test_ccg_20a_validate_spec_config_boundaries_and_truncation_refusal() {
    for ok_t in [0.0f32, 1e-6, 0.7, 1.0, 100.0] {
        let cfg = QuantizedGenerateConfig {
            temperature: ok_t,
            top_k: usize::from(ok_t == 0.0),
            top_p: 1.0,
            ..Default::default()
        };
        assert!(validate_spec_config(&cfg).is_ok(), "ok_t={ok_t}");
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
        let cfg = QuantizedGenerateConfig {
            temperature: bad_t,
            top_k: 0,
            top_p: 1.0,
            ..Default::default()
        };
        assert!(validate_spec_config(&cfg).is_err(), "bad_t={bad_t}");
    }
    // Silent top_p/top_k drop prevention: temp>0 MUST refuse top_k>0 or top_p!=1.0.
    for (top_k, top_p) in [
        (1, 1.0),
        (40, 1.0),
        (0, 0.9),
        (0, 0.5),
        (0, 1.5),
        (0, f32::NAN),
        (0, f32::INFINITY),
    ] {
        let cfg = QuantizedGenerateConfig {
            temperature: 0.7,
            top_k,
            top_p,
            ..Default::default()
        };
        assert!(
            validate_spec_config(&cfg).is_err(),
            "top_k={top_k}, top_p={top_p}"
        );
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
        let (ok, tok) = verify_pos(0, &q_logits, &dp, 1.0, (0.9, u_res)).expect("ok");
        assert!(!ok, "u_res={u_res}");
        assert_eq!(tok, expected, "u_res={u_res}");
    }
    // Strict `<` acceptance boundary: q[0]/p[0] = 0.2/0.4 = 0.5 -> u_acc=0.5 rejects, 0.4999 accepts.
    let q_half = [0.2f32.ln(), 0.8f32.ln()];
    let dp_half = [0.4f32, 0.6];
    assert!(
        !verify_pos(0, &q_half, &dp_half, 1.0, (0.5, 0.1))
            .expect("eq")
            .0
    );
    assert!(
        verify_pos(0, &q_half, &dp_half, 1.0, (0.4999, 0.1))
            .expect("lt")
            .0
    );
    // px <= 0.0 always accepts (acc = 1.0).
    assert!(
        verify_pos(2, &q_logits, &dp, 1.0, (0.99, 0.1))
            .expect("px0")
            .0
    );
    // Zero-mass residual falls back to q cleanly.
    let (ok_fb, tok_fb) = verify_pos(0, &q_half, &[1.0, 1.0], 1.0, (0.9, 0.5)).expect("fallback");
    assert!(!ok_fb);
    assert_eq!(tok_fb, 1);
}

#[test]
fn test_ccg_20a_rejection_sampling_kl_under_0_01_and_rng_advances() {
    let q_probs = [0.10f32, 0.20, 0.30, 0.40];
    let p_probs = [0.40f32, 0.30, 0.20, 0.10];
    let q_logits: Vec<f32> = q_probs.iter().map(|x| x.ln()).collect();
    let mut state = SpecState::from_prompt(&[1], 42);
    let (u0, u1) = (state.next_u(), state.next_u());
    assert!(u0 >= 0.0 && u0 < 1.0 && u1 >= 0.0 && u1 < 1.0 && (u0 - u1).abs() > 1e-6);

    let mut counts = [0u64; 4];
    let n = 10_000usize;
    for _ in 0..n {
        let draft = sample_cdf(&p_probs, state.next_u());
        let u = (state.next_u(), state.next_u());
        let (_, tok) = verify_pos(draft, &q_logits, &p_probs, 1.0, u).expect("ok");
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

struct MockSpec {
    snap: usize,
    ids: std::collections::VecDeque<u32>,
    logits: std::collections::VecDeque<Vec<f32>>,
    rollbacks: Vec<usize>,
    logit_calls: usize,
}

impl MockSpec {
    fn from_ids(snap: usize, ids: &[u32]) -> Self {
        Self {
            snap,
            ids: ids.iter().copied().collect(),
            logits: Default::default(),
            rollbacks: Vec::new(),
            logit_calls: 0,
        }
    }
    fn from_logits(snap: usize, logits: Vec<Vec<f32>>) -> Self {
        Self {
            snap,
            ids: Default::default(),
            logits: logits.into(),
            rollbacks: Vec::new(),
            logit_calls: 0,
        }
    }
}

impl SpecBackend for MockSpec {
    fn snapshot(&self) -> usize {
        self.snap
    }
    fn fwd_id(&mut self, _tok: u32, _pos: usize) -> Result<u32> {
        Ok(self.ids.pop_front().expect("mock id"))
    }
    fn fwd_logits(&mut self, _tok: u32, _pos: usize) -> Result<Vec<f32>> {
        self.logit_calls += 1;
        Ok(self.logits.pop_front().expect("mock logits"))
    }
    fn rollback(&mut self, len: usize) {
        self.rollbacks.push(len);
        self.snap = len;
    }
}

#[test]
fn test_ccg_20a_run_spec_step_self_greedy_eos_and_stop_token_no_bias() {
    let cfg_g = QuantizedGenerateConfig {
        temperature: 0.0,
        top_k: 1,
        top_p: 1.0,
        stop_tokens: vec![9],
        ..Default::default()
    };
    // 1. Greedy partial accept + exact rollback sequence [snapshot=2, snapshot+num_accepted=4].
    let mut st = SpecState::from_prompt(&[1, 2, 3], 0);
    let mut be = MockSpec::from_ids(2, &[4, 5, 6, 4, 7]);
    assert!(st.run_step(&mut be, None, &cfg_g, 3).expect("greedy"));
    assert_eq!(st.tokens, vec![1, 2, 3, 4, 7]);
    assert_eq!(be.rollbacks, vec![2, 4]);

    // 1b. Greedy [a, b] -> target verifies a then EOS at pos 1: emits [a, EOS] and halts.
    let mut st_ge = SpecState::from_prompt(&[1, 2], 0);
    let mut be_ge = MockSpec::from_ids(1, &[4, 5, 4, 9]);
    assert!(!st_ge.run_step(&mut be_ge, None, &cfg_g, 2).expect("ge"));
    assert_eq!(st_ge.tokens, vec![1, 2, 4, 9]);
    assert_eq!(be_ge.rollbacks, vec![1, 2]);

    // 2. Draft EOS break at i == 1 (only 1 draft proposed) and i == 0 (immediate stop + rollback).
    let mut st_eos = SpecState::from_prompt(&[1, 2], 0);
    let mut be_eos = MockSpec::from_ids(1, &[4, 9, 4]);
    assert!(st_eos.run_step(&mut be_eos, None, &cfg_g, 4).expect("eos1"));
    assert_eq!(st_eos.stats.drafts, 1);
    assert_eq!(be_eos.rollbacks, vec![1, 2]);

    let mut st_eos0 = SpecState::from_prompt(&[1, 2], 0);
    let mut be_eos0 = MockSpec::from_ids(1, &[9]);
    assert!(!st_eos0
        .run_step(&mut be_eos0, None, &cfg_g, 4)
        .expect("eos0"));
    assert_eq!(st_eos0.tokens, vec![1, 2, 9]);
    assert_eq!(be_eos0.rollbacks, vec![1]);

    // 3. temp > 0 stop-token on residual rejection at draft #0 MUST emit stop token and halt
    //    immediately (returns Ok(false), num_accepted==0, rollback [1, 1], zero fallback redraws).
    let cfg_s = QuantizedGenerateConfig {
        temperature: 1.0,
        top_k: 0,
        top_p: 1.0,
        stop_tokens: vec![1],
        ..Default::default()
    };
    let mut st_stop = SpecState::from_prompt(&[0, 0], 7);
    let mut be_stop = MockSpec::from_logits(1, vec![vec![20.0, -20.0], vec![-20.0, 20.0]]);
    assert!(!st_stop
        .run_step(&mut be_stop, None, &cfg_s, 1)
        .expect("stop"));
    assert_eq!(be_stop.logit_calls, 2, "must not run a 3rd fallback pass");
    assert_eq!(st_stop.tokens, vec![0, 0, 1]);
    assert_eq!(be_stop.rollbacks, vec![1, 1]);
}

#[test]
fn test_ccg_20a_run_spec_step_draft_model_temp_gt_0_determinism_and_rollbacks() {
    let cfg = QuantizedGenerateConfig {
        temperature: 0.7,
        top_k: 0,
        top_p: 1.0,
        stop_tokens: vec![3],
        ..Default::default()
    };
    let run_once = |seed: u64| {
        let mut st = SpecState::from_prompt(&[0, 0], seed);
        // Draft proposes 2 tokens from [0,1,2], then syncs during verify (1 accepted + 1 residual).
        let mut draft = MockSpec::from_logits(
            1,
            vec![
                vec![20.0, -20.0, -20.0, -20.0], // draft 0 -> token 0
                vec![-20.0, 20.0, -20.0, -20.0], // draft 1 -> token 1
                vec![0.0; 4],                    // sync call for accepted pos 0
                vec![0.0; 4],                    // sync call for residual pos 1
            ],
        );
        // Target accepts token 0, rejects token 1 and emits residual token 2.
        let mut target = MockSpec::from_logits(
            1,
            vec![
                vec![20.0, -20.0, -20.0, -20.0], // verify 0 -> accepts 0
                vec![-20.0, -20.0, 20.0, -20.0], // verify 1 -> rejects 1, residual 2
            ],
        );
        let more = st
            .run_step(&mut target, Some(&mut draft), &cfg, 2)
            .expect("ok");
        (
            more,
            st.tokens,
            st.rng_state,
            target.rollbacks,
            draft.rollbacks,
        )
    };
    let r1 = run_once(12345);
    let r2 = run_once(12345);
    assert_eq!(
        r1, r2,
        "seeded temp>0 draft-model step must be deterministic"
    );
    assert!(r1.0);
    assert_eq!(r1.1, vec![0, 0, 0, 2]);
    assert_eq!(
        r1.3,
        vec![3],
        "target rolls back to snap(1) + accepted(2) = 3"
    );
    assert_eq!(
        r1.4,
        vec![1, 3],
        "draft rolls back to snap(1), then snap(1)+2 = 3"
    );
}
