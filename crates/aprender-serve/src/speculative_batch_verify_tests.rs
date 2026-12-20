// === CCG-2.0a: Batched K+1 single-pass verification + KV rollback + greedy/temp>0 parity ===

use std::cell::{Cell, RefCell};

/// Stateful deterministic model with explicit KV-cache tracking and single-pass `forward_batch`.
struct StatefulBatchModel {
    vocab: usize,
    eos: u32,
    /// Per-position logit generator: given full prefix, returns logits over `vocab`.
    logit_fn: Box<dyn Fn(&[u32]) -> Vec<f32>>,
    single_calls: Cell<usize>,
    batch_calls: Cell<usize>,
    kv_len: Cell<usize>,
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
            kv_len: Cell::new(0),
            rollback_history: RefCell::new(Vec::new()),
            short_batch: false,
        }
    }
}

impl SpeculativeModel for StatefulBatchModel {
    fn forward(&self, input_ids: &[u32]) -> Result<Vec<f32>, SpeculativeError> {
        self.single_calls.set(self.single_calls.get() + 1);
        self.kv_len.set(input_ids.len());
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
        self.kv_len.set(context.len() + draft_tokens.len());
        if self.short_batch {
            out.pop();
        }
        Ok(out)
    }

    fn rollback_kv_cache(&self, len: usize) {
        self.kv_len.set(len);
        self.rollback_history.borrow_mut().push(len);
    }

    fn sample(&self, logits: &[f32]) -> Result<TokenProb, SpeculativeError> {
        let tok = argmax_tok(logits)?;
        Ok(TokenProb::new(tok, 0.0))
    }

    fn vocab_size(&self) -> usize {
        self.vocab
    }

    fn eos_token(&self) -> u32 {
        self.eos
    }
}

#[test]
fn f_ccg_201_single_pass_batch_call_count_and_kv_rollback() {
    // Target emits (len % 5) + 1; draft agrees on first 2 positions then diverges.
    let target = StatefulBatchModel::new(8, 0, |prefix| {
        let mut v = vec![-10.0f32; 8];
        let next = ((prefix.len() % 5) + 1) as usize;
        v[next] = 10.0;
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
    let mut dec = SpeculativeDecoder::new(draft, target, 4).expect("create");
    let ctx = vec![1, 2]; // len = 2 -> agrees at len 2,3; disagrees at len 4
    let res = dec
        .decode_iteration_verified(&ctx, 0.0, &[])
        .expect("verify");

    // Exactly ONE batched target call and ZERO sequential single-token target calls!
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
    // Accepted 2 drafts + 1 target correction = 3 tokens; KV rolled back to 2 + 3 = 5.
    assert_eq!(res.accepted_tokens, vec![3, 4, 5]);
    assert_eq!(res.resampled_token, Some(5));
    assert_eq!(dec.target.kv_len.get(), ctx.len() + 3);
    assert_eq!(dec.draft.kv_len.get(), ctx.len() + 3);
    assert_eq!(dec.target.rollback_history.borrow().as_slice(), &[5]);
}

#[test]
fn f_ccg_201_greedy_bit_exact_parity_over_20_tokens() {
    let target_logits = |prefix: &[u32]| {
        let mut v = vec![0.0f32; 16];
        let hash = prefix
            .iter()
            .fold(7usize, |acc, &t| (acc * 31 + t as usize) % 15);
        v[hash + 1] = 12.0; // avoid EOS=0
        v
    };
    let draft_logits = |prefix: &[u32]| {
        let mut v = vec![0.0f32; 16];
        let hash = prefix
            .iter()
            .fold(7usize, |acc, &t| (acc * 31 + t as usize) % 15);
        // Disagree every 3rd position so both accept-all+bonus and partial-reject paths run.
        let tok = if prefix.len() % 3 == 0 {
            ((hash + 2) % 15) + 1
        } else {
            hash + 1
        };
        v[tok] = 12.0;
        v
    };

    // Reference autoregressive greedy decode
    let mut ref_seq = vec![3u32, 5];
    while ref_seq.len() < 22 {
        let tok = argmax_tok(&target_logits(&ref_seq)).expect("argmax");
        ref_seq.push(tok);
    }

    // Speculative batched K+1 greedy decode
    let draft = StatefulBatchModel::new(16, 0, draft_logits);
    let target = StatefulBatchModel::new(16, 0, target_logits);
    let mut dec = SpeculativeDecoder::new(draft, target, 4).expect("create");
    let mut spec_seq = vec![3u32, 5];
    while spec_seq.len() < 22 {
        let res = dec
            .decode_iteration_verified(&spec_seq, 0.0, &[])
            .expect("spec");
        assert!(res.num_accepted >= 1 && res.num_accepted <= 5);
        spec_seq.extend(res.accepted_tokens);
    }
    assert_eq!(
        &spec_seq[..22],
        &ref_seq[..22],
        "greedy parity must be bit-exact"
    );
    assert_eq!(dec.target.single_calls.get(), 0);
    assert!(dec.target.batch_calls.get() < 20);
}

#[test]
fn f_ccg_201_temp_gt_0_rejection_sampling_kl_under_0_01() {
    // Target q = [0.10, 0.20, 0.30, 0.40], Draft p = [0.40, 0.30, 0.20, 0.10]
    // (intentionally inverted so rejection + residual resampling fire frequently).
    let q_probs = [0.10f32, 0.20, 0.30, 0.40];
    let p_probs = [0.40f32, 0.30, 0.20, 0.10];
    let q_logits: Vec<f32> = q_probs.iter().map(|x| x.ln()).collect();
    let p_logits: Vec<f32> = p_probs.iter().map(|x| x.ln()).collect();

    let draft = StatefulBatchModel::new(4, 99, move |_| p_logits.clone());
    let target = StatefulBatchModel::new(4, 99, move |_| q_logits.clone());
    let mut dec = SpeculativeDecoder::new(draft, target, 1).expect("create");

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
        let first = res.accepted_tokens[0] as usize;
        counts[first] += 1;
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
fn f_ccg_201_refuses_short_batch_and_invalid_temperature() {
    let draft = StatefulBatchModel::new(4, 0, |_| vec![0.0, 5.0, 0.0, 0.0]);
    let mut target = StatefulBatchModel::new(4, 0, |_| vec![0.0, 5.0, 0.0, 0.0]);
    target.short_batch = true;
    let mut dec = SpeculativeDecoder::new(draft, target, 3).expect("create");
    assert!(matches!(
        dec.decode_iteration_verified(&[1], 0.0, &[]),
        Err(SpeculativeError::VerificationFailed { position: 3 })
    ));
    for bad_t in [-0.1f32, f32::NAN, f32::INFINITY] {
        assert!(dec.decode_iteration_verified(&[1], bad_t, &[]).is_err());
    }
}
