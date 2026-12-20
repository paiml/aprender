// === CCG-2.0a: K+1 verified rejection-sampling core & exact KV rollback ===

use std::cell::{Cell, RefCell};

/// Independent test-only first-max argmax (does not reuse production `argmax_tok`).
fn ref_argmax(logits: &[f32]) -> u32 {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i as u32
}

struct StatefulBatchModel {
    vocab: usize,
    eos: u32,
    logit_fn: Box<dyn Fn(&[u32]) -> Vec<f32>>,
    single_calls: Cell<usize>,
    batch_calls: Cell<usize>,
    kv_tokens: RefCell<Vec<u32>>,
    rollback_history: RefCell<Vec<usize>>,
    short_batch: bool,
}

impl StatefulBatchModel {
    fn new(vocab: usize, eos: u32, logit_fn: impl Fn(&[u32]) -> Vec<f32> + 'static) -> Self {
        Self {
            vocab,
            eos,
            logit_fn: Box::new(logit_fn),
            single_calls: Cell::new(0),
            batch_calls: Cell::new(0),
            kv_tokens: RefCell::new(Vec::new()),
            rollback_history: RefCell::new(Vec::new()),
            short_batch: false,
        }
    }
    fn kv_len(&self) -> usize {
        self.kv_tokens.borrow().len()
    }
}

impl SpeculativeModel for StatefulBatchModel {
    fn forward(&self, input_ids: &[u32]) -> Result<Vec<f32>, SpeculativeError> {
        self.single_calls.set(self.single_calls.get() + 1);
        *self.kv_tokens.borrow_mut() = input_ids.to_vec();
        Ok((self.logit_fn)(input_ids))
    }

    fn forward_batch(
        &self,
        context: &[u32],
        draft_tokens: &[u32],
    ) -> Result<Vec<Vec<f32>>, SpeculativeError> {
        self.batch_calls.set(self.batch_calls.get() + 1);
        let mut prefix = context.to_vec();
        let mut out = vec![(self.logit_fn)(&prefix)];
        for &tok in draft_tokens {
            prefix.push(tok);
            out.push((self.logit_fn)(&prefix));
        }
        *self.kv_tokens.borrow_mut() = prefix;
        if self.short_batch {
            out.pop();
        }
        Ok(out)
    }

    fn rollback_kv_cache(&self, len: usize) {
        self.kv_tokens.borrow_mut().truncate(len);
        self.rollback_history.borrow_mut().push(len);
    }

    fn sample(&self, logits: &[f32]) -> Result<TokenProb, SpeculativeError> {
        Ok(TokenProb::new(ref_argmax(logits), 0.0))
    }

    fn vocab_size(&self) -> usize {
        self.vocab
    }

    fn eos_token(&self) -> u32 {
        self.eos
    }
}

#[test]
fn f_ccg_201_single_pass_batch_call_count_and_exact_kv_rollback() {
    let target = StatefulBatchModel::new(8, 0, |prefix| {
        let mut v = vec![-10.0f32; 8];
        v[((prefix.len() % 5) + 1) as usize] = 10.0;
        v
    });
    let draft = StatefulBatchModel::new(8, 0, |prefix| {
        let mut v = vec![-10.0f32; 8];
        let next = if prefix.len() < 4 {
            ((prefix.len() % 5) + 1) as usize
        } else {
            7
        };
        v[next] = 10.0;
        v
    });
    let mut dec = SpeculativeDecoder::new(draft, target, 4)
        .expect("create")
        .with_temperature(0.0)
        .expect("temp");
    let ctx = vec![1, 2];
    let res = dec.decode_iteration(&ctx).expect("verify");

    assert_eq!(dec.target.batch_calls.get(), 1);
    assert_eq!(dec.target.single_calls.get(), 0);
    assert_eq!(res.accepted_tokens, vec![3, 4, 5]);
    assert_eq!(res.resampled_token, Some(5));
    assert_eq!(dec.target.kv_len(), 4);
    assert_eq!(dec.draft.kv_len(), 4);
    assert_eq!(dec.target.kv_tokens.borrow().as_slice(), &[1, 2, 3, 4]);
    assert_eq!(dec.target.rollback_history.borrow().as_slice(), &[4]);
}

#[test]
fn f_ccg_201_bonus_token_and_mid_run_eos_truncation() {
    let pos_logits = |prefix: &[u32]| {
        let mut v = vec![-20.0f32; 8];
        let tok = match prefix.len() {
            1 => 2,
            2 => 3,
            _ => 5,
        };
        v[tok] = 20.0;
        v
    };
    // Greedy bonus with spec_length=2 -> [2, 3, 5], rollback to ctx(1)+K(2)=3.
    let mut dec_g = SpeculativeDecoder::new(
        StatefulBatchModel::new(8, 0, pos_logits),
        StatefulBatchModel::new(8, 0, pos_logits),
        2,
    )
    .expect("create")
    .with_temperature(0.0)
    .expect("temp");
    let res_g = dec_g.decode_iteration(&[1]).expect("greedy");
    assert_eq!(res_g.accepted_tokens, vec![2, 3, 5]);
    assert_eq!(res_g.resampled_token, None);
    assert_eq!(dec_g.target.kv_len(), 3);
    assert_eq!(dec_g.target.rollback_history.borrow().as_slice(), &[3]);

    // Temp=1.0 bonus with exact 2K+1 = 5 uniforms -> [2, 3, 5], rollback to 3.
    let mut dec_s = SpeculativeDecoder::new(
        StatefulBatchModel::new(8, 0, pos_logits),
        StatefulBatchModel::new(8, 0, pos_logits),
        2,
    )
    .expect("create");
    let res_s = dec_s
        .decode_iteration_verified(&[1], 1.0, &[0.5, 0.5, 0.1, 0.1, 0.5])
        .expect("temp>0");
    assert_eq!(res_s.accepted_tokens, vec![2, 3, 5]);
    assert_eq!(dec_s.target.kv_len(), 3);
    assert_eq!(dec_s.target.rollback_history.borrow().as_slice(), &[3]);

    // Mid-run target EOS truncation (draft.eos=99 != target.eos=3):
    // Draft proposes [2, 3, 5], target agrees on all; must truncate at target EOS `3` (no `5`, no bonus)!
    let mut dec_eos = SpeculativeDecoder::new(
        StatefulBatchModel::new(8, 99, pos_logits),
        StatefulBatchModel::new(8, 3, pos_logits),
        3,
    )
    .expect("create")
    .with_temperature(0.0)
    .expect("temp");
    let res_eos = dec_eos.decode_iteration(&[1]).expect("mid-run eos");
    assert_eq!(
        res_eos.accepted_tokens,
        vec![2, 3],
        "must truncate at target EOS mid-run with no trailing tokens or bonus"
    );
    assert_eq!(dec_eos.target.kv_len(), 3);
}

#[test]
fn f_ccg_201_full_target_vocab_residual_not_truncated_to_draft_vocab() {
    // Draft vocab = 2 (p = [0.9, 0.1]), Target vocab = 4 (q = [0.05, 0.05, 0.45, 0.45]).
    // Draft proposes token 0 (u_draft=0.1); target rejects (u_acc=0.9 > 0.05/0.9);
    // residual r = normalize([0, 0, 0.45, 0.45]) = [0, 0, 0.5, 0.5] -> MUST sample token 2 or 3!
    let p_logits = vec![0.9f32.ln(), 0.1f32.ln()];
    let q_logits = vec![0.05f32.ln(), 0.05f32.ln(), 0.45f32.ln(), 0.45f32.ln()];
    let mut dec = SpeculativeDecoder::new(
        StatefulBatchModel::new(2, 99, move |_| p_logits.clone()),
        StatefulBatchModel::new(4, 99, move |_| q_logits.clone()),
        1,
    )
    .expect("create");
    for (u_res, expected) in [(0.07f32, 2u32), (0.25, 2), (0.47, 2), (0.75, 3)] {
        // u=0.07 kills draft-vocab-truncated mutant (which falls back to q -> token 1);
        // u=0.47 kills unnormalized residual mutant (raw r cum=[0,0,0.45,0.90] -> token 3).
        let res = dec
            .decode_iteration_verified(&[0], 1.0, &[0.1, 0.9, u_res])
            .expect("full-vocab residual");
        assert_eq!(res.resampled_token, Some(expected), "u_res={u_res}");
        assert_eq!(res.accepted_tokens, vec![expected], "u_res={u_res}");
    }
}

#[test]
fn f_ccg_201_greedy_bit_exact_parity_over_20_tokens() {
    let target_logits = |prefix: &[u32]| {
        let mut v = vec![0.0f32; 16];
        let hash = prefix
            .iter()
            .fold(7usize, |acc, &t| (acc * 31 + t as usize) % 15);
        v[hash + 1] = 12.0;
        v
    };
    let draft_logits = |prefix: &[u32]| {
        let mut v = vec![0.0f32; 16];
        let hash = prefix
            .iter()
            .fold(7usize, |acc, &t| (acc * 31 + t as usize) % 15);
        let tok = if prefix.len() % 5 == 0 {
            ((hash + 2) % 15) + 1
        } else {
            hash + 1
        };
        v[tok] = 12.0;
        v
    };

    let mut ref_seq = vec![3u32, 5];
    while ref_seq.len() < 22 {
        ref_seq.push(ref_argmax(&target_logits(&ref_seq)));
    }

    let mut dec = SpeculativeDecoder::new(
        StatefulBatchModel::new(16, 0, draft_logits),
        StatefulBatchModel::new(16, 0, target_logits),
        4,
    )
    .expect("create")
    .with_temperature(0.0)
    .expect("temp");
    let mut spec_seq = vec![3u32, 5];
    let mut saw_bonus = false;
    while spec_seq.len() < 22 {
        let res = dec.decode_iteration(&spec_seq).expect("spec");
        assert!(res.num_accepted >= 1 && res.num_accepted <= 5);
        if res.num_accepted == 5 {
            saw_bonus = true;
        }
        spec_seq.extend(res.accepted_tokens);
    }
    assert!(saw_bonus);
    assert_eq!(&spec_seq[..22], &ref_seq[..22]);
    assert_eq!(dec.target.single_calls.get(), 0);
}

#[test]
fn f_ccg_201_temp_gt_0_rejection_sampling_kl_under_0_01() {
    let q_probs = [0.10f32, 0.20, 0.30, 0.40];
    let p_probs = [0.40f32, 0.30, 0.20, 0.10];
    let q_logits: Vec<f32> = q_probs.iter().map(|x| x.ln()).collect();
    let p_logits: Vec<f32> = p_probs.iter().map(|x| x.ln()).collect();

    let mut dec = SpeculativeDecoder::new(
        StatefulBatchModel::new(4, 99, move |_| p_logits.clone()),
        StatefulBatchModel::new(4, 99, move |_| q_logits.clone()),
        1,
    )
    .expect("create");

    let mut counts = [0u64; 4];
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next_u = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 40) as f32) / 16_777_216.0
    };

    let n = 10_000usize;
    for _ in 0..n {
        let u = [next_u(), next_u(), next_u()]; // exact 2K+1 = 3 uniforms
        let res = dec
            .decode_iteration_verified(&[1], 1.0, &u)
            .expect("sample");
        counts[res.accepted_tokens[0] as usize] += 1;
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

#[test]
fn f_ccg_201_refusals_boundaries_live_temp_and_ties() {
    let draft = StatefulBatchModel::new(4, 0, |_| vec![0.0, 5.0, 0.0, 0.0]);
    let mut target = StatefulBatchModel::new(4, 0, |_| vec![0.0, 5.0, 0.0, 0.0]);
    target.short_batch = true;
    let mut dec = SpeculativeDecoder::new(draft, target, 3).expect("create");
    assert!(matches!(
        dec.decode_iteration_verified(&[1], 0.0, &[]),
        Err(SpeculativeError::VerificationFailed { position: 3 })
    ));
    for bad_t in [-0.1f32, 9e-7, 1e-38, 100.1, f32::NAN, f32::INFINITY] {
        assert!(dec
            .decode_iteration_verified(&[1], bad_t, &[0.5; 7])
            .is_err());
    }
    let mut dec2 = SpeculativeDecoder::new(
        StatefulBatchModel::new(4, 0, |_| vec![0.0, 5.0, 0.0, 0.0]),
        StatefulBatchModel::new(4, 0, |_| vec![0.0, 5.0, 0.0, 0.0]),
        1,
    )
    .expect("create");
    assert!(matches!(
        dec2.decode_iteration_verified(&[1], 1.0, &[]),
        Err(SpeculativeError::VerificationFailed { position: 0 })
    ));
    for bad_u in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(matches!(
            dec2.decode_iteration_verified(&[1], 1.0, &[bad_u, 0.5, 0.5]),
            Err(SpeculativeError::VerificationFailed { position: 0 })
        ));
    }
    for ok_t in [1e-6f32, 100.0] {
        let mut dec_b = SpeculativeDecoder::new(
            StatefulBatchModel::new(4, 99, |_| vec![0.0, 1e-7, 0.0, 0.0]),
            StatefulBatchModel::new(4, 99, |_| vec![0.0, 1e-7, 0.0, 0.0]),
            1,
        )
        .expect("create")
        .with_temperature(ok_t)
        .expect("boundary");
        assert!(!dec_b
            .decode_iteration(&[1])
            .expect("iter")
            .accepted_tokens
            .is_empty());
    }
    // Identical draft & target with K=3 forces all K drafts accepted (q/p == 1.0) + bonus draw,
    // consuming all 2*K + 1 = 7 uniforms from decode_iteration (kills a 2*K mutant).
    let mut dec_live = SpeculativeDecoder::new(
        StatefulBatchModel::new(4, 99, |_| vec![0.1, 0.2, 0.3, 0.4]),
        StatefulBatchModel::new(4, 99, |_| vec![0.1, 0.2, 0.3, 0.4]),
        3,
    )
    .expect("create")
    .with_temperature(0.7)
    .expect("temp");
    let live1 = dec_live
        .decode_iteration(&[1])
        .expect("iter1 all-accept + bonus");
    assert_eq!(live1.num_accepted, 4);
    assert_eq!(live1.resampled_token, None);
    let live2 = dec_live
        .decode_iteration(&[1])
        .expect("iter2 all-accept + bonus");
    assert_eq!(live2.num_accepted, 4);
    assert_eq!(live2.resampled_token, None);

    // Greedy argmax_tok must reject non-finite logits (matching softmax_t).
    assert!(argmax_tok(&[f32::NAN, 1.0]).is_err());
    assert!(argmax_tok(&[1.0, f32::INFINITY]).is_err());
    assert!(argmax_tok(&[1.0, f32::NEG_INFINITY]).is_err());
    let mut dec_nan = SpeculativeDecoder::new(
        StatefulBatchModel::new(2, 99, |_| vec![1.0, 0.0]),
        StatefulBatchModel::new(2, 99, |_| vec![f32::NAN, 1.0]),
        1,
    )
    .expect("create")
    .with_temperature(0.0)
    .expect("temp");
    assert!(dec_nan.decode_iteration(&[0]).is_err());

    let tied = vec![5.0f32, 5.0, 1.0, 0.0];
    assert_eq!(argmax_tok(&tied).expect("tied"), 0);
    assert_eq!(argmax_tok(&tied).expect("tied"), ref_argmax(&tied));
    assert_eq!(sample_cdf(&[0.999_999_9, 0.0], 0.999_999_94), 0);
}
