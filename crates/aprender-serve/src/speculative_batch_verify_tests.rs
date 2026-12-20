// === CCG-2.0a: Batched K+1 single-pass verification + KV rollback + greedy/temp>0 parity ===

use std::cell::{Cell, RefCell};

/// Independent test-only argmax (does not reuse production `argmax_tok`).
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

/// Stateful deterministic model with explicit KV-cache content + single-pass `forward_batch`.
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
    // Target emits (len % 5) + 1; draft agrees on first 2 positions then diverges.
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
            7 // disagrees at prefix.len() == 4
        };
        v[next] = 10.0;
        v
    });
    // Route through live `decode_iteration` via `with_temperature(0.0)`.
    let mut dec = SpeculativeDecoder::new(draft, target, 4)
        .expect("create")
        .with_temperature(0.0)
        .expect("temp");
    let ctx = vec![1, 2]; // len=2 -> agrees on drafts [3,4], rejects draft 7 -> emits 5
    let res = dec.decode_iteration(&ctx).expect("verify");

    assert_eq!(
        dec.target.batch_calls.get(),
        1,
        "must verify K+1 in 1 batch call"
    );
    assert_eq!(
        dec.target.single_calls.get(),
        0,
        "must not verify sequentially"
    );
    assert_eq!(res.accepted_tokens, vec![3, 4, 5]);
    assert_eq!(res.resampled_token, Some(5));
    // Exact KV rollback: rejected draft `7` at slot 4 MUST be evicted -> kv_len == 2 + 2 == 4!
    assert_eq!(dec.target.kv_len(), 4);
    assert_eq!(dec.draft.kv_len(), 4);
    assert_eq!(dec.target.kv_tokens.borrow().as_slice(), &[1, 2, 3, 4]);
    assert_eq!(dec.target.rollback_history.borrow().as_slice(), &[4]);
}

#[test]
fn f_ccg_201_bonus_token_and_rollback_for_greedy_and_temp_gt_0() {
    // Position-dependent logits so batch[0], batch[1], batch[2] predict DISTINCT tokens 2, 3, 5!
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
    // 1. Greedy (temp == 0.0) with spec_length = 2: accepts [2, 3] + bonus 5 (from batch[2])!
    let mut dec_g = SpeculativeDecoder::new(
        StatefulBatchModel::new(8, 0, pos_logits),
        StatefulBatchModel::new(8, 0, pos_logits),
        2,
    )
    .expect("create")
    .with_temperature(0.0)
    .expect("temp");
    let res_g = dec_g.decode_iteration(&[1]).expect("greedy");
    assert_eq!(
        res_g.accepted_tokens,
        vec![2, 3, 5],
        "must emit K accepted + bonus from batch[K]"
    );
    assert_eq!(res_g.resampled_token, None);
    // Bonus token `5` was never forwarded -> KV rolls back to ctx(1) + K(2) = 3 (not 4)!
    assert_eq!(dec_g.target.kv_len(), 3);
    assert_eq!(dec_g.target.kv_tokens.borrow().as_slice(), &[1, 2, 3]);

    // 2. Sampling (temp = 1.0) with spec_length = 2: accepts [2, 3] + bonus 5 from batch[2]!
    let mut dec_s = SpeculativeDecoder::new(
        StatefulBatchModel::new(8, 0, pos_logits),
        StatefulBatchModel::new(8, 0, pos_logits),
        2,
    )
    .expect("create");
    let res_s = dec_s
        .decode_iteration_verified(&[1], 1.0, &[0.5, 0.5, 0.1, 0.1, 0.5])
        .expect("temp>0");
    assert_eq!(
        res_s.accepted_tokens,
        vec![2, 3, 5],
        "temp>0 must emit bonus from batch[K]"
    );
    assert_eq!(dec_s.target.kv_len(), 3);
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
    assert!(
        saw_bonus,
        "parity run must exercise all-accepted+bonus path"
    );
    assert_eq!(
        &spec_seq[..22],
        &ref_seq[..22],
        "greedy parity must be bit-exact"
    );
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
        ((state >> 40) as f32) / ((1u64 << 24) as f32)
    };

    let n = 10_000usize;
    for _ in 0..n {
        let u = [next_u(), next_u(), next_u(), next_u()];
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
    assert!(
        kl < 0.01,
        "FALSIFY-SD-001 KL divergence {kl:.5} >= 0.01 (counts={counts:?})"
    );
}

#[test]
fn f_ccg_201_refuses_short_batch_short_uniforms_and_bad_temps() {
    let draft = StatefulBatchModel::new(4, 0, |_| vec![0.0, 5.0, 0.0, 0.0]);
    let mut target = StatefulBatchModel::new(4, 0, |_| vec![0.0, 5.0, 0.0, 0.0]);
    target.short_batch = true;
    let mut dec = SpeculativeDecoder::new(draft, target, 3).expect("create");
    assert!(matches!(
        dec.decode_iteration_verified(&[1], 0.0, &[]),
        Err(SpeculativeError::VerificationFailed { position: 3 })
    ));
    for bad_t in [-0.1f32, 9e-7, 1e-38, 100.1, f32::NAN, f32::INFINITY] {
        assert!(
            dec.decode_iteration_verified(&[1], bad_t, &[0.5; 8])
                .is_err(),
            "must refuse temp={bad_t}"
        );
    }
    // Short uniforms and non-finite (NaN / Inf) uniforms at temp > 0 must error.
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
        assert!(
            matches!(
                dec2.decode_iteration_verified(&[1], 1.0, &[bad_u, 0.5, 0.5]),
                Err(SpeculativeError::VerificationFailed { position: 0 })
            ),
            "must refuse non-finite uniform {bad_u}"
        );
    }
    // Exact inclusive temperature boundaries 1e-6 and 100.0 must be accepted.
    for ok_t in [1e-6f32, 100.0] {
        let mut dec_b = SpeculativeDecoder::new(
            StatefulBatchModel::new(4, 99, |_| vec![0.0, 1e-7, 0.0, 0.0]),
            StatefulBatchModel::new(4, 99, |_| vec![0.0, 1e-7, 0.0, 0.0]),
            1,
        )
        .expect("create")
        .with_temperature(ok_t)
        .expect("boundary temp must be accepted");
        let res = dec_b
            .decode_iteration(&[1])
            .expect("boundary decode_iteration");
        assert!(!res.accepted_tokens.is_empty());
    }
    // End-to-end live decode_iteration at temp=1.0 must succeed without empty-uniforms error.
    let mut dec_live = SpeculativeDecoder::new(
        StatefulBatchModel::new(4, 99, |_| vec![0.1, 0.2, 0.3, 0.4]),
        StatefulBatchModel::new(4, 99, |_| vec![0.4, 0.3, 0.2, 0.1]),
        2,
    )
    .expect("create")
    .with_temperature(1.0)
    .expect("temp 1.0");
    let r1 = dec_live.decode_iteration(&[1]).expect("live temp>0 iter 1");
    let r2 = dec_live.decode_iteration(&[1]).expect("live temp>0 iter 2");
    assert!(r1.num_accepted >= 1 && r2.num_accepted >= 1);
    // Tied logits must break ties to FIRST-max (index 0), matching ref_argmax.
    let tied = vec![5.0f32, 5.0, 1.0, 0.0];
    assert_eq!(argmax_tok(&tied).expect("tied"), 0);
    assert_eq!(argmax_tok(&tied).expect("tied"), ref_argmax(&tied));
    // Rounding tail in sample_cdf must never pick a 0-mass trailing token.
    assert_eq!(sample_cdf(&[0.999_999_9, 0.0], 0.999_999_94), 0);
}
