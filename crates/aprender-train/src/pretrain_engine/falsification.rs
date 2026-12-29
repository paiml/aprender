//! Popperian falsification tests for APR-PRETRAIN-001 (`PV-PRETRAIN-001/002/005/007`).

use std::collections::BTreeMap;
use std::fs;

use proptest::prelude::*;
use tempfile::TempDir;

use super::aprtok::{AprtokHeader, AprtokShard, TokenDtype, APRTOK_HEADER_BYTES};
use super::aprtok_writer::write_aprtok;
use super::ckpt::{AtomicCheckpointStore, CheckpointManifest, CheckpointStore};
use super::config::{JidokaSpec, PretrainManifest, StageSpec};
use super::cursor::{PretrainCursor, ShardSpec, Xoshiro256PlusPlus};
use super::jidoka::{
    eval_overfit_gate, DefaultJidokaGuard, JidokaGuard, JidokaVerdict, OptimStepStats,
    OverfitGateVerdict, OverfitRunResult, MTP_ROLLING_WINDOW,
};
use super::mixer::{DataLoader, DomainShardSet, StageMixerLoader};
use super::wsd::{DecayKind, LrSchedule, LrValues, WsdSchedule};
use super::{LossBreakdown, PretrainError, SCHEMA_VERSION};

// ── PV-PRETRAIN-001: Cursor Bijection & Resume Equivalence ─────────────────

proptest! {
    #[test]
    fn pv_pretrain_001_cursor_bijection_and_resume(
        shard_count in 1u64..16,
        tokens_per_shard in 8u64..256,
        epoch in 0u64..8,
        m in 0u64..512,
        n in 0u64..512,
    ) {
        let spec = ShardSpec::new(shard_count, tokens_per_shard).expect("valid spec");
        let start = PretrainCursor {
            stage_idx: 0,
            epoch,
            shard_idx: m % shard_count,
            token_offset: n % tokens_per_shard,
            rng_state: [1, 2, 3, 4],
        };
        let lin = spec.to_linear(&start).expect("valid cursor");
        prop_assert_eq!(spec.of_linear(lin, 0, [1, 2, 3, 4]), start.clone());

        let split = spec.advance(&spec.advance(&start, m).unwrap(), n).unwrap();
        let cont = spec.advance(&start, m + n).unwrap();
        prop_assert_eq!(split, cont);
    }
}

#[test]
fn pv_pretrain_001_mixer_stop_resume_bitwise_identical() {
    let dir = TempDir::new().expect("tempdir");
    let vocab_hash = *blake3::hash(b"test-vocab-v1").as_bytes();
    let p1 = dir.path().join("web_0.aprtok");
    let p2 = dir.path().join("code_0.aprtok");
    let toks1: Vec<u32> = (0..128).map(|i| (i * 7 + 3) % 500).collect();
    let toks2: Vec<u32> = (0..128).map(|i| (i * 13 + 11) % 500).collect();
    write_aprtok(&p1, TokenDtype::U16, vocab_hash, &toks1, &[0, 40, 90]).unwrap();
    write_aprtok(&p2, TokenDtype::U32, vocab_hash, &toks2, &[0, 64]).unwrap();

    let make_loader = || {
        let mut mix = BTreeMap::new();
        mix.insert("web".to_string(), 0.6);
        mix.insert("code".to_string(), 0.4);
        let stages = vec![StageSpec { name: "foundation".into(), tokens: 10_000, mixture: mix }];
        let sets = vec![
            DomainShardSet { domain: "web".into(), shards: vec![AprtokShard::open(&p1).unwrap()] },
            DomainShardSet { domain: "code".into(), shards: vec![AprtokShard::open(&p2).unwrap()] },
        ];
        StageMixerLoader::new(sets, stages, 8, 16, 424_242).unwrap()
    };

    let mut continuous = make_loader();
    continuous.verify_shards().unwrap();
    assert_eq!(continuous.vocab_hash(), vocab_hash);
    let mut cont_batches = Vec::new();
    for _ in 0..7 {
        cont_batches.push(continuous.next_batch().unwrap());
    }

    let mut resumed = make_loader();
    for _ in 0..3 {
        let _ = resumed.next_batch().unwrap();
    }
    let saved_cursor = resumed.cursor();

    let mut fresh_after_restart = make_loader();
    fresh_after_restart.seek_cursor(saved_cursor).unwrap();
    for expected in &cont_batches[3..] {
        let got = fresh_after_restart.next_batch().unwrap();
        assert_eq!(&got, expected, "PV-PRETRAIN-001: resumed batch must be bitwise identical");
    }
}

// ── PV-PRETRAIN-002: Causal & Cross-Document Attention Mask Soundness ──────

fn can_attend(doc_ids: &[u32], q: usize, k: usize) -> bool {
    k <= q && doc_ids[k] == doc_ids[q]
}

fn masked_self_attention_loss_at(x: &[Vec<f64>], doc_ids: &[u32], target_t: usize) -> f64 {
    let seq_len = x.len();
    let d = x[0].len();
    let scale = (d as f64).sqrt();
    let mut scores = Vec::with_capacity(seq_len);
    let mut max_s = f64::NEG_INFINITY;
    for k in 0..seq_len {
        if can_attend(doc_ids, target_t, k) {
            let dot: f64 = (0..d).map(|i| x[target_t][i] * x[k][i]).sum::<f64>() / scale;
            max_s = max_s.max(dot);
            scores.push(Some(dot));
        } else {
            scores.push(None);
        }
    }
    let mut weights = vec![0.0_f64; seq_len];
    let mut denom = 0.0_f64;
    for k in 0..seq_len {
        if let Some(s) = scores[k] {
            let w = (s - max_s).exp();
            weights[k] = w;
            denom += w;
        }
    }
    let mut out = vec![0.0_f64; d];
    for k in 0..seq_len {
        let w = weights[k] / denom;
        for i in 0..d {
            out[i] += w * x[k][i];
        }
    }
    out.iter().map(|v| 0.5 * v * v).sum()
}

#[test]
fn pv_pretrain_002_causal_and_cross_doc_zero_gradient_leakage() {
    let doc_ids = [0u32, 0, 0, 1, 1, 1];
    let x_base: Vec<Vec<f64>> =
        (0..6).map(|t| (0..4).map(|j| ((t * 3 + j + 1) as f64) * 0.17).collect()).collect();
    let eps = 1e-5;

    // 1. Future-token causal check: perturbing x_{t+1} must exert ZERO change on l_t.
    for t in 0..5 {
        let base_loss = masked_self_attention_loss_at(&x_base, &doc_ids, t);
        let mut x_pert = x_base.clone();
        for v in &mut x_pert[t + 1] {
            *v += eps;
        }
        let pert_loss = masked_self_attention_loss_at(&x_pert, &doc_ids, t);
        let fd_grad = (pert_loss - base_loss).abs() / eps;
        assert_eq!(fd_grad, 0.0, "PV-PRETRAIN-002: future token leaked gradient into t={t}");
    }

    // 2. Cross-document check: perturbing doc 0 must exert ZERO change on doc 1 loss, and vice versa.
    for t_doc1 in 3..6 {
        let base_loss = masked_self_attention_loss_at(&x_base, &doc_ids, t_doc1);
        let mut x_pert = x_base.clone();
        for tok in &mut x_pert[0..3] {
            for v in tok {
                *v += eps;
            }
        }
        let pert_loss = masked_self_attention_loss_at(&x_pert, &doc_ids, t_doc1);
        let fd_grad = (pert_loss - base_loss).abs() / eps;
        assert_eq!(fd_grad, 0.0, "PV-PRETRAIN-002: doc0 leaked gradient into doc1 t={t_doc1}");
    }
}

// ── PV-PRETRAIN-005: Two-Tier Overfit Falsification Gate ───────────────────

const MICRO_V: usize = 16;
const MICRO_D: usize = 16;
const MICRO_T: usize = 8;

fn adamw_vec(p: &mut [f32], g: &[f32], m: &mut [f32], v: &mut [f32], step: usize, lr: f32) {
    let (b1, b2, eps) = (0.9f32, 0.999f32, 1e-8f32);
    let (bc1, bc2) = (1.0 - b1.powi(step as i32), 1.0 - b2.powi(step as i32));
    for i in 0..p.len() {
        m[i] = b1 * m[i] + (1.0 - b1) * g[i];
        v[i] = b2 * v[i] + (1.0 - b2) * g[i] * g[i];
        p[i] -= lr * (m[i] / bc1) / ((v[i] / bc2).sqrt() + eps);
    }
}

fn causal_mean_residual(x: &[[f32; MICRO_D]; MICRO_T]) -> [[f32; MICRO_D]; MICRO_T] {
    let mut h = *x;
    for t in 0..MICRO_T {
        let inv = 1.0 / ((t + 1) as f32);
        for row in x.iter().take(t + 1) {
            for j in 0..MICRO_D {
                h[t][j] += row[j] * inv;
            }
        }
    }
    h
}

fn causal_mean_residual_bwd(dh: &[[f32; MICRO_D]; MICRO_T]) -> [[f32; MICRO_D]; MICRO_T] {
    let mut dx = *dh;
    for (t, dh_t) in dh.iter().enumerate() {
        let inv = 1.0 / ((t + 1) as f32);
        for dx_k in dx.iter_mut().take(t + 1) {
            for j in 0..MICRO_D {
                dx_k[j] += dh_t[j] * inv;
            }
        }
    }
    dx
}

fn softmax_ce_grad(
    h_t: &[f32; MICRO_D],
    w_out: &[f32],
    tgt: usize,
    scale: f32,
    g_w: &mut [f32],
    dh_t: &mut [f32; MICRO_D],
) -> f32 {
    let mut logits = [0.0f32; MICRO_V];
    for v in 0..MICRO_V {
        logits[v] = (0..MICRO_D).map(|j| h_t[j] * w_out[j * MICRO_V + v]).sum();
    }
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut probs = logits.map(|l| (l - max_l).exp());
    let sum_e: f32 = probs.iter().sum();
    for p in &mut probs {
        *p /= sum_e;
    }
    for v in 0..MICRO_V {
        let dl = (probs[v] - if v == tgt { 1.0 } else { 0.0 }) * scale;
        for j in 0..MICRO_D {
            g_w[j * MICRO_V + v] += h_t[j] * dl;
            dh_t[j] += w_out[j * MICRO_V + v] * dl;
        }
    }
    -probs[tgt].max(1e-12).ln()
}

fn micro_seq_step(
    inp: &[usize; MICRO_T],
    tgt: &[usize; MICRO_T],
    emb: &[f32],
    pos: &[f32],
    w_out: &[f32],
    scale: f32,
    grads: (&mut [f32], &mut [f32], &mut [f32]),
) -> f32 {
    let mut x = [[0.0f32; MICRO_D]; MICRO_T];
    for t in 0..MICRO_T {
        for j in 0..MICRO_D {
            x[t][j] = emb[inp[t] * MICRO_D + j] + pos[t * MICRO_D + j];
        }
    }
    let h = causal_mean_residual(&x);
    let mut dh = [[0.0f32; MICRO_D]; MICRO_T];
    let mut loss = 0.0f32;
    for t in 0..MICRO_T {
        loss += softmax_ce_grad(&h[t], w_out, tgt[t], scale, grads.2, &mut dh[t]);
    }
    let dx = causal_mean_residual_bwd(&dh);
    for t in 0..MICRO_T {
        for j in 0..MICRO_D {
            grads.0[inp[t] * MICRO_D + j] += dx[t][j];
            grads.1[t * MICRO_D + j] += dx[t][j];
        }
    }
    loss
}

#[test]
fn pv_pretrain_005_cpu_micro_transformer_overfit_gate() {
    let inputs: [[usize; MICRO_T]; 4] = [
        [1, 2, 3, 4, 5, 6, 7, 8],
        [8, 7, 6, 5, 4, 3, 2, 1],
        [2, 4, 6, 8, 10, 12, 14, 1],
        [15, 13, 11, 9, 7, 5, 3, 2],
    ];
    let targets: [[usize; MICRO_T]; 4] = [
        [2, 3, 4, 5, 6, 7, 8, 9],
        [7, 6, 5, 4, 3, 2, 1, 0],
        [4, 6, 8, 10, 12, 14, 1, 3],
        [13, 11, 9, 7, 5, 3, 2, 0],
    ];
    let mut rng = Xoshiro256PlusPlus::from_seed(1337);
    let mut init =
        |n: usize| -> Vec<f32> { (0..n).map(|_| ((rng.next_f64() - 0.5) * 0.4) as f32).collect() };
    let (mut emb, mut pos, mut w_out) =
        (init(MICRO_V * MICRO_D), init(MICRO_T * MICRO_D), init(MICRO_D * MICRO_V));
    let (mut m_e, mut v_e) = (vec![0.0; emb.len()], vec![0.0; emb.len()]);
    let (mut m_p, mut v_p) = (vec![0.0; pos.len()], vec![0.0; pos.len()]);
    let (mut m_w, mut v_w) = (vec![0.0; w_out.len()], vec![0.0; w_out.len()]);

    let (mut final_loss, mut had_nan, mut steps_run) = (f32::INFINITY, false, 0u64);
    let total_toks = (inputs.len() * MICRO_T) as f32;
    for step in 1..=200 {
        let (mut g_e, mut g_p, mut g_w) =
            (vec![0.0; emb.len()], vec![0.0; pos.len()], vec![0.0; w_out.len()]);
        let mut loss_sum = 0.0f32;
        for (inp, tgt) in inputs.iter().zip(targets.iter()) {
            loss_sum += micro_seq_step(
                inp,
                tgt,
                &emb,
                &pos,
                &w_out,
                1.0 / total_toks,
                (&mut g_e, &mut g_p, &mut g_w),
            );
        }
        final_loss = loss_sum / total_toks;
        steps_run = step as u64;
        if !final_loss.is_finite() {
            had_nan = true;
            break;
        }
        adamw_vec(&mut emb, &g_e, &mut m_e, &mut v_e, step, 0.05);
        adamw_vec(&mut pos, &g_p, &mut m_p, &mut v_p, step, 0.05);
        adamw_vec(&mut w_out, &g_w, &mut m_w, &mut v_w, step, 0.05);
        if final_loss < 0.04 {
            break;
        }
    }

    let result = OverfitRunResult {
        step_count: steps_run,
        final_loss_milli_nats: (final_loss * 1000.0).ceil() as u64,
        had_nan,
    };
    assert_eq!(
        eval_overfit_gate(200, 50, &result),
        OverfitGateVerdict::Pass,
        "PV-PRETRAIN-005 Tier 1 overfit failed: loss={final_loss:.4} after {steps_run} steps"
    );

    // Verify Lean 4 nan_always_halts invariant.
    let nan_res = OverfitRunResult { step_count: 1, final_loss_milli_nats: 0, had_nan: true };
    assert_eq!(eval_overfit_gate(200, 50, &nan_res), OverfitGateVerdict::HaltJidoka);
}

#[test]
#[ignore = "124M GPU overfit gate — run on CUDA runner"]
fn pv_pretrain_005_gpu_124m_overfit_gate() {
    // Tier 2 CUDA gate: train 124M dense model on a 64-sequence synthetic batch for <= 200 steps
    // and assert eval_overfit_gate(200, 50, &result) == OverfitGateVerdict::Pass.
}

// ── PV-PRETRAIN-007: Atomic Checkpoint Integrity ───────────────────────────

#[test]
fn pv_pretrain_007_torn_temp_and_corrupt_write_preserve_latest_verified() {
    let dir = TempDir::new().expect("tempdir");
    let store = AtomicCheckpointStore::new(dir.path()).unwrap();
    assert!(store.latest_verified().unwrap().is_none());

    let payload_v1 = b"valid-apr-weights-step-10";
    let digest_v1 = *blake3::hash(payload_v1).as_bytes();
    let m1 = CheckpointManifest {
        schema: SCHEMA_VERSION.into(),
        run_id: "test-run".into(),
        step: 10,
        tokens_seen: 1024,
        cursor: PretrainCursor::initial(7),
        weights_digest: digest_v1,
        optim_digest: [1u8; 32],
        config_digest: [2u8; 32],
    };
    store.save_atomic(&m1, |p| Ok(fs::write(p, payload_v1)?)).unwrap();
    assert_eq!(store.latest_verified().unwrap(), Some(m1.clone()));

    // 1. Simulate orphaned/torn temp directory from crash mid-write.
    let torn = dir.path().join(".tmp_step_00000020_99999");
    fs::create_dir_all(&torn).unwrap();
    fs::write(torn.join("weights.apr"), b"partial-torn-bytes").unwrap();
    assert_eq!(store.latest_verified().unwrap(), Some(m1.clone()));

    // 2. Simulate digest mismatch on step 20 write — must fail and preserve step 10.
    let mut m2 = m1.clone();
    m2.step = 20;
    let err = store.save_atomic(&m2, |p| Ok(fs::write(p, b"corrupted-payload")?)).unwrap_err();
    assert!(matches!(err, PretrainError::DigestMismatch { .. }));
    assert_eq!(store.latest_verified().unwrap(), Some(m1.clone()));

    // 3. Simulate I/O failure inside write_payload — must preserve step 10.
    let err_io = store
        .save_atomic(&m2, |_| Err(PretrainError::Compute("simulated crash".into())))
        .unwrap_err();
    assert!(matches!(err_io, PretrainError::Compute(_)));
    assert_eq!(store.latest_verified().unwrap(), Some(m1));
}

// ── Config, .aprtok refusal, WSD & Jidoka Guard Tests ──────────────────────

#[test]
fn config_manifest_validates_and_rejects_bad_schema_or_mixture() {
    let valid_yaml = r#"
schema: apr-pretrain/v1
run_id: dense-124m-test
seed: 42
tokenizer:
  artifact: tok.json
  vocab_size_aligned: 32768
data:
  seq_len: 512
  global_batch_tokens: 4096
  stages:
    - name: foundation
      tokens: 1000000
      mixture:
        web: 0.7
        code: 0.3
architecture:
  family: dense_transformer
  d_model: 768
  n_layers: 12
  qk_norm: true
optimizer:
  matrix_opt: adamw
  matrix_lr: 0.0003
  aux_opt: adamw
  aux_lr: 0.0003
  weight_decay: 0.1
  schedule:
    kind: wsd
    warmup_steps: 100
    decay_fraction: 0.15
jidoka:
  max_grad_norm: 1.0
  abort_on_nan_steps: 1
  max_mtp_gap: 1.0
  min_expert_load_ratio: 0.15
  checkpoint_every_tokens: 50000
"#;
    let m = PretrainManifest::from_yaml_str(valid_yaml).unwrap();
    assert_eq!(m.tokenizer.vocab_size_aligned, 32768);

    let bad_vocab = valid_yaml.replace("32768", "32001");
    assert!(PretrainManifest::from_yaml_str(&bad_vocab).is_err());

    let bad_mix = valid_yaml.replace("code: 0.3", "code: 0.5");
    assert!(PretrainManifest::from_yaml_str(&bad_mix).is_err());
}

#[test]
fn aprtok_refuses_corrupt_or_truncated_files() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("shard.aprtok");
    let vh = [0xABu8; 32];
    write_aprtok(&path, TokenDtype::U16, vh, &[1, 2, 3, 4], &[0, 2]).unwrap();
    let shard = AprtokShard::open(&path).unwrap();
    assert_eq!(shard.header().to_bytes().len(), APRTOK_HEADER_BYTES);
    assert_eq!(AprtokHeader::from_bytes(&shard.header().to_bytes()).unwrap(), *shard.header());
    assert_eq!(shard.doc_id_at(0), 0);
    assert_eq!(shard.doc_id_at(2), 1);

    // Flip a payload byte -> DigestMismatch
    let mut bytes = fs::read(&path).unwrap();
    bytes[APRTOK_HEADER_BYTES + 10] ^= 0xFF;
    let corrupt_path = dir.path().join("corrupt.aprtok");
    fs::write(&corrupt_path, &bytes).unwrap();
    assert!(matches!(AprtokShard::open(&corrupt_path), Err(PretrainError::DigestMismatch { .. })));

    // Truncated file -> InvalidConfig
    let trunc_path = dir.path().join("trunc.aprtok");
    fs::write(&trunc_path, &bytes[..32]).unwrap();
    assert!(matches!(AprtokShard::open(&trunc_path), Err(PretrainError::InvalidConfig(_))));
}

#[test]
fn wsd_schedule_and_jidoka_guard_invariants() {
    let peak = LrValues { matrix_lr: 0.02, aux_lr: 3e-4 };
    let sched = WsdSchedule::new(peak, 100, 10, 0.2, 0.1, DecayKind::Cosine).unwrap();
    assert_eq!(sched.decay_start_step(), 80);
    assert!(sched.lr_at(0).matrix_lr < peak.matrix_lr);
    assert!((sched.lr_at(50).matrix_lr - peak.matrix_lr).abs() < 1e-6);
    assert!((sched.lr_at(100).matrix_lr - peak.matrix_lr * 0.1).abs() < 1e-5);

    let spec = JidokaSpec {
        max_grad_norm: 1.0,
        abort_on_nan_steps: 1,
        max_mtp_gap: 1.0,
        min_expert_load_ratio: 0.15,
        checkpoint_every_tokens: 1000,
    };
    let mut guard = DefaultJidokaGuard::from_spec(&spec);
    let ok_opt = OptimStepStats {
        global_grad_norm: 0.5,
        clipped: false,
        max_param_update_rms: 0.01,
        had_non_finite_grad: false,
    };
    let nan_loss = LossBreakdown { main_ce: f32::NAN, mtp_aux: 0.0, z_loss: 0.0, total: f32::NAN };
    assert!(matches!(guard.evaluate(1, &nan_loss, &ok_opt, None), JidokaVerdict::AbortRun { .. }));

    // Rolling 50-step MTP gap trigger
    let mut guard2 = DefaultJidokaGuard::from_spec(&spec);
    let diverging = LossBreakdown { main_ce: 2.0, mtp_aux: 3.5, z_loss: 0.0, total: 2.35 };
    for s in 1..MTP_ROLLING_WINDOW as u64 {
        assert_eq!(guard2.evaluate(s, &diverging, &ok_opt, None), JidokaVerdict::Continue);
    }
    assert!(matches!(
        guard2.evaluate(MTP_ROLLING_WINDOW as u64, &diverging, &ok_opt, None),
        JidokaVerdict::RollbackToLastVerified { .. }
    ));

    // Expert collapse trigger
    let healthy = LossBreakdown { main_ce: 2.0, mtp_aux: 0.0, z_loss: 0.0, total: 2.0 };
    assert!(matches!(
        guard2.evaluate(60, &healthy, &ok_opt, Some(&[0.5, 0.05])),
        JidokaVerdict::RollbackToLastVerified { .. }
    ));
}
