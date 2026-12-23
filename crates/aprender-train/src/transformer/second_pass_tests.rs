//! Two passes over one forward must add up like one pass over both gradients.

use super::norm::RMSNorm;
use super::ple::{FrozenNgramTable, PleLayer};
use super::qwen4_gated_residual::{sigmoid_tensor, Qwen4GatedResidual};
use super::qwen4_hybrid::{Qwen4HybridBlock, Qwen4HybridMixer};
use super::{MultiHeadAttention, Transformer, TransformerConfig};
use crate::autograd::{add, backward, checkpoint::checkpoint, matmul_nt, scale};
use crate::lora::LoRALayer;
use crate::Tensor;

fn wave(n: usize, phase: f32) -> Vec<f32> {
    (0..n).map(|i| (i as f32 * 0.43 + phase).sin()).collect()
}

fn t(n: usize, phase: f32) -> Tensor {
    Tensor::from_vec(wave(n, phase), true)
}

/// Every parameter must get a gradient, and the same one both ways.
fn check(name: &str, params: &[Tensor], forward: &dyn Fn() -> Tensor) {
    let run = |passes: &[Vec<f32>]| -> Vec<Vec<f32>> {
        params.iter().for_each(Tensor::zero_grad);
        let mut out = forward();
        for g in passes {
            backward(&mut out, Some(g.clone().into()));
        }
        let gradient = |(k, p): (usize, &Tensor)| {
            p.grad().unwrap_or_else(|| panic!("{name}: parameter {k} got no gradient")).to_vec()
        };
        params.iter().enumerate().map(gradient).collect()
    };
    let n = forward().len();
    let (a, b) = (wave(n, 0.3), wave(n, 1.9));
    let both = a.iter().zip(&b).map(|(a, b)| a + b).collect();
    let (two, one) = (run(&[a, b]), run(&[both]));
    for (k, (two, one)) in two.iter().zip(&one).enumerate() {
        let largest = one.iter().fold(0.0_f32, |m, g| m.max(g.abs()));
        assert!(largest > 0.0, "{name}: parameter {k} has a zero gradient");
        for (two, one) in two.iter().zip(one) {
            let off = (two - one).abs();
            assert!(
                off <= 1e-3 * largest,
                "{name}, parameter {k}: {two} in two passes, {one} in one"
            );
        }
    }
}

#[test]
fn transformer_takes_a_second_pass() {
    let model = Transformer::new(&TransformerConfig::tiny());
    let all: Vec<Tensor> = model.parameters().into_iter().cloned().collect();
    check("transformer", &all, &|| model.forward(&[1, 5, 3]));
    check("transformer with residual bridge", &all, &|| model.forward_with_lora(&[1, 5, 3], &[]));
}

#[test]
fn attention_lora_bridge_takes_a_second_pass_and_double_use() {
    let cfg = TransformerConfig {
        hidden_size: 8,
        num_attention_heads: 2,
        num_kv_heads: 2,
        intermediate_size: 16,
        ..TransformerConfig::tiny()
    };
    let attn = MultiHeadAttention::new(&cfg);
    let make_lora = |phase: f32| {
        let mut l = LoRALayer::new(Tensor::zeros(64, false), 8, 8, 2, 4.0);
        *l.lora_b_mut() = t(16, phase);
        l
    };
    let (lq, lv, lo) = (make_lora(0.7), make_lora(1.1), make_lora(1.5));
    let x = t(24, 0.3);
    let params = [
        x.clone(),
        attn.w_q.clone(),
        attn.w_k.clone(),
        attn.w_v.clone(),
        attn.w_o.clone(),
        lq.lora_a().clone(),
        lq.lora_b().clone(),
        lv.lora_a().clone(),
        lv.lora_b().clone(),
        lo.lora_a().clone(),
        lo.lora_b().clone(),
    ];
    let f = || {
        attn.forward_with_lora_adapters(&scale(&x, 1.5), 3, [Some(&lq), None, Some(&lv), Some(&lo)])
    };
    check("attention lora bridge", &params, &f);
    check_double_use("attention lora bridge", &params, f());
}

#[test]
fn gated_residual_takes_a_second_pass() {
    let (h, c, lr) = (4, 4, 3);
    let w: Vec<Tensor> =
        [16, 48, 48, 64].iter().zip([0.7, 1.1, 1.5, 1.9]).map(|(n, p)| t(*n, p)).collect();
    let (x, inner) = (t(h * c, 0.3), t(h * h, 2.3));
    let block = Qwen4GatedResidual::new(h, c, lr, 1e-6, &w);
    let all: Vec<Tensor> = w.iter().chain([&x, &inner]).cloned().collect();
    let sub = |m: &Tensor| sigmoid_tensor(&matmul_nt(m, &inner, 1, h, h));
    check("gated residual", &all, &|| block.forward_step(&x, sub));
}

fn hybrid(name: &str, h: usize, seq: usize, mixer: Qwen4HybridMixer) {
    let mut block = Qwen4HybridBlock::new(h, 2 * h, mixer);
    let x = t(seq * h, 0.3);
    let mut all: Vec<Tensor> = block.params_mut().into_iter().map(|p| p.clone()).collect();
    all.push(x.clone());
    let sel: Vec<Vec<usize>> = (0..seq).map(|i| (0..=i).collect()).collect();
    check(name, &all, &|| block.forward(&x, seq, &sel).expect("forward"));
}

#[test]
fn deltanet_block_takes_a_second_pass() {
    let (h, kh, vh, d) = (8, 2, 4, 3);
    let (st, vd) = (2 * kh * d + vh * d, vh * d);
    let w = [(st, 0.1), (vd, 0.5), (vh, 0.9), (vh, 1.3), (vd, 1.7)].map(|(n, p)| t(n * h, p));
    hybrid("deltanet", h, 3, Qwen4HybridMixer::DeltaNet { dims: [h, kh, vh, d], w });
}

#[test]
fn sparse_attention_block_takes_a_second_pass() {
    let (h, nh, kv, d) = (8, 4, 2, 2);
    let (q, k) = (nh * d * h, kv * d * h);
    let w = [(2 * q, 0.1), (k, 0.5), (k, 0.9), (q, 1.3), (d, 1.7), (d, 2.1)].map(|(n, p)| t(n, p));
    let dims = [h, nh, kv, d, 1];
    hybrid("sparse attention", h, 3, Qwen4HybridMixer::SparseAttn { dims, rope_theta: 10000.0, w });
}

fn check_double_use(name: &str, params: &[Tensor], mut out: Tensor) {
    let g = wave(out.len(), 0.7);
    params.iter().for_each(Tensor::zero_grad);
    backward(&mut out, Some(g.clone().into()));
    let once: Vec<Vec<f32>> =
        params.iter().map(|p| p.grad().expect("single-use grad").to_vec()).collect();
    params.iter().for_each(Tensor::zero_grad);
    let mut doubled = add(&out, &out);
    backward(&mut doubled, Some(g.into()));
    for (k, (p, one)) in params.iter().zip(&once).enumerate() {
        let two = p.grad().expect("double-use grad").to_vec();
        let largest = one.iter().fold(0.0_f32, |m, v| m.max(v.abs())).max(1e-6);
        for (a, b) in two.iter().zip(one) {
            assert!((a - 2.0 * b).abs() <= 1e-3 * largest, "{name} param {k}: {a} vs 2*{b}");
        }
    }
}

#[test]
fn checkpoint_second_pass_and_double_use() {
    let x = t(4, 0.2);
    let w = t(16, 0.9);
    let f = || checkpoint(|inp| matmul_nt(&scale(inp, 1.5), &w, 1, 4, 4), &x);
    check("checkpoint", &[x.clone(), w.clone()], &f);
    let twice = f();
    check_double_use("checkpoint", &[x, w], twice);
}

#[test]
fn lora_second_pass_and_double_use() {
    let (d_out, d_in, rank) = (4, 8, 2);
    let mut lora =
        LoRALayer::new(Tensor::from_vec(wave(d_out * d_in, 0.1), false), d_out, d_in, rank, 4.0)
            .with_dropout(0.25)
            .with_dropout_seed(42);
    *lora.lora_b_mut() = t(d_out * rank, 1.3);
    let x = t(d_in, 0.5);
    let params = [x.clone(), lora.lora_a().clone(), lora.lora_b().clone()];
    // Eval mode: second pass and double use
    check("lora eval", &params, &|| lora.forward(&scale(&x, 1.5)));
    check_double_use("lora eval", &params, lora.forward(&scale(&x, 1.5)));
    // Train mode with dropout: second pass and double use over the same graph/mask
    lora.train();
    let mut out = lora.forward(&scale(&x, 1.5));
    let (a, b) = (wave(d_out, 0.3), wave(d_out, 1.9));
    let both: Vec<f32> = a.iter().zip(&b).map(|(u, v)| u + v).collect();
    params.iter().for_each(Tensor::zero_grad);
    backward(&mut out, Some(a.into()));
    backward(&mut out, Some(b.into()));
    let two: Vec<Vec<f32>> = params.iter().map(|p| p.grad().expect("grad").to_vec()).collect();
    params.iter().for_each(Tensor::zero_grad);
    backward(&mut out, Some(both.into()));
    for (k, (p, g2)) in params.iter().zip(&two).enumerate() {
        let g1 = p.grad().expect("grad").to_vec();
        let largest = g1.iter().fold(0.0_f32, |m, v| m.max(v.abs())).max(1e-6);
        for (u, v) in g2.iter().zip(&g1) {
            assert!((u - v).abs() <= 1e-3 * largest, "lora dropout param {k}: {u} vs {v}");
        }
    }
    check_double_use("lora dropout", &params, out);
}

#[test]
fn ple_second_pass_double_use_and_frozen_input() {
    let tbl = FrozenNgramTable::new(wave(8, 0.2), 4, 2, 2).expect("table");
    let ple = PleLayer::new(tbl, 3, 2).expect("ple");
    let ids = [0, 2, 1, 3];
    let x = t(12, 0.4);
    let params = [x.clone(), ple.key_proj.clone(), ple.value_proj.clone()];
    let f = || ple.forward(&scale(&x, 1.5), &ids, 2).expect("ple fwd");
    check("ple", &params, &f);
    check_double_use("ple", &params, f());

    // Frozen non-leaf hidden with a prior gradient must not leak into `x`.
    let mut h = scale(&x, 1.5);
    backward(&mut h, None);
    params.iter().for_each(Tensor::zero_grad);
    h.set_requires_grad(false);
    let mut out = ple.forward(&h, &ids, 2).expect("ple frozen fwd");
    backward(&mut out, None);
    assert!(x.grad().is_none(), "PleLayer must not propagate through frozen non-leaf hidden");
    assert!(ple.key_proj.grad().is_some());
}

#[test]
fn rmsnorm_batched_second_pass_double_use_and_frozen_input() {
    let norm = RMSNorm::new(4, 1e-6);
    let x = t(8, 0.3);
    let params = [x.clone(), norm.weight.clone()];
    let f = || norm.forward_batched(&scale(&x, 1.5), 2, 4);
    check("rmsnorm batched", &params, &f);
    check_double_use("rmsnorm batched", &params, f());

    // Frozen non-leaf input with a prior gradient must not leak into `x`.
    let mut h = scale(&x, 1.5);
    backward(&mut h, None);
    params.iter().for_each(Tensor::zero_grad);
    h.set_requires_grad(false);
    let mut out = norm.forward_batched(&h, 2, 4);
    backward(&mut out, None);
    assert!(x.grad().is_none(), "RMSNorm must not propagate through frozen non-leaf input");
    assert!(norm.weight.grad().is_some());
}

#[cfg(feature = "realizar")]
#[test]
fn split_qkv_partial_second_pass_double_use_and_frozen() {
    use super::qwen4_real_gdn_block::split_qkv;
    // seq=2, nk=1, nv=2, hk=hv=2 => k_row=2, v_row=4, qkv_rows=8, total=16
    let (seq, nk, nv, hk, hv) = (2, 1, 2, 2, 2);
    let qkv_base = t(16, 0.2);
    let qkv = scale(&qkv_base, 1.5);
    let [mut q, k, v] = split_qkv(&qkv, seq, nk, nv, hk, hv).expect("split_qkv");

    // 1. Pass reaching ONLY q (1 of 3 parts) must not lose the gradient.
    let gq = wave(8, 0.5);
    backward(&mut q, Some(gq.clone().into()));
    let got_q = qkv_base.grad().expect("q-only grad").to_vec();
    let mut want_q = vec![0.0; 16];
    for (i, &gv) in gq.iter().enumerate() {
        let (ti, r) = (i / 4, i % 4);
        want_q[ti * 8 + (r % 2)] += gv * 1.5;
    }
    for (a, b) in got_q.iter().zip(&want_q) {
        assert!((a - b).abs() < 1e-5, "q-only mismatch: {a} vs {b}");
    }

    // 2. Second pass reaching q + v (2 of 3 parts) after the partial pass.
    qkv_base.zero_grad();
    let gv = wave(8, 1.1);
    let mut qv_sum = add(&q, &v);
    let gqv = wave(8, 1.7);
    backward(&mut qv_sum, Some(gqv.clone().into()));
    let got_qv = qkv_base.grad().expect("qv grad").to_vec();
    let mut want_qv = vec![0.0; 16];
    for (i, &g) in gqv.iter().enumerate() {
        let (ti, r) = (i / 4, i % 4);
        want_qv[ti * 8 + (r % 2)] += g * 1.5;
        want_qv[ti * 8 + 4 + r] += g * 1.5;
    }
    for (a, b) in got_qv.iter().zip(&want_qv) {
        assert!((a - b).abs() < 1e-5, "qv mismatch: {a} vs {b}");
    }

    // 3. Double use of k alone on a third pass.
    qkv_base.zero_grad();
    let mut kk = add(&k, &k);
    backward(&mut kk, Some(gv.clone().into()));
    let got_kk = qkv_base.grad().expect("kk grad").to_vec();
    let mut want_kk = vec![0.0; 16];
    for (i, &g) in gv.iter().enumerate() {
        let (ti, r) = (i / 4, i % 4);
        want_kk[ti * 8 + 2 + (r % 2)] += 2.0 * g * 1.5;
    }
    for (a, b) in got_kk.iter().zip(&want_kk) {
        assert!((a - b).abs() < 1e-5, "kk mismatch: {a} vs {b}");
    }

    // 4. Frozen input produces no-grad outputs and leaves no gradient behind.
    let frozen = Tensor::from_vec(wave(16, 0.3), false);
    let parts = split_qkv(&frozen, seq, nk, nv, hk, hv).expect("frozen split_qkv");
    assert!(parts.iter().all(|p| !p.requires_grad() && p.backward_op().is_none()));
    assert!(frozen.grad().is_none());
}
