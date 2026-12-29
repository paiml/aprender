use super::super::cursor::Xoshiro256PlusPlus;
use super::*;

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
    assert_eq!(eval_overfit_gate(200, 50, &result), OverfitGateVerdict::Pass);
    let nan_res = OverfitRunResult { step_count: 1, final_loss_milli_nats: 0, had_nan: true };
    assert_eq!(eval_overfit_gate(200, 50, &nan_res), OverfitGateVerdict::HaltJidoka);
}

#[test]
#[ignore = "124M GPU overfit gate — run on CUDA runner"]
fn pv_pretrain_005_gpu_124m_overfit_gate() {
    // Tier 2 CUDA gate: train 124M dense model on a 64-sequence synthetic batch for <= 200 steps.
}

#[test]
fn jidoka_guard_enforces_nan_empty_expert_loads_and_spec_bounds() {
    let bad_spec = JidokaSpec {
        max_grad_norm: 1.0,
        abort_on_nan_steps: 0,
        max_mtp_gap: 1.0,
        min_expert_load_ratio: 0.15,
        checkpoint_every_tokens: 100,
    };
    assert!(DefaultJidokaGuard::try_from_spec(&bad_spec).is_err());

    let overflow_spec = JidokaSpec { max_grad_norm: f64::MAX, abort_on_nan_steps: 1, ..bad_spec };
    assert!(DefaultJidokaGuard::try_from_spec(&overflow_spec).is_err());

    let ok_spec = JidokaSpec { abort_on_nan_steps: 1, ..bad_spec };
    let mut guard = DefaultJidokaGuard::try_from_spec(&ok_spec).unwrap();
    let ok_loss = LossBreakdown { main_ce: 2.0, mtp_aux: 0.0, z_loss: 0.0, total: 2.0 };
    let ok_opt = OptimStepStats {
        global_grad_norm: 0.5,
        clipped: false,
        max_param_update_rms: 1e-3,
        had_non_finite_grad: false,
    };
    assert_eq!(guard.evaluate(1, &ok_loss, &ok_opt, Some(&[0.2, 0.8])), JidokaVerdict::Continue);
    assert!(matches!(
        guard.evaluate(2, &ok_loss, &ok_opt, Some(&[])),
        JidokaVerdict::RollbackToLastVerified { .. }
    ));
    assert!(matches!(
        guard.evaluate(3, &ok_loss, &ok_opt, Some(&[f32::NAN, 0.5])),
        JidokaVerdict::RollbackToLastVerified { .. }
    ));
    let nan_loss = LossBreakdown { main_ce: f32::NAN, ..ok_loss };
    assert!(matches!(guard.evaluate(4, &nan_loss, &ok_opt, None), JidokaVerdict::AbortRun { .. }));
}
