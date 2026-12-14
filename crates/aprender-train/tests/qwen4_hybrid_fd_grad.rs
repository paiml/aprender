//! Finite-difference gradient verification for the `qwen4_exp` hybrid block (#8638 G1).
//!
//! Verifies analytical backward gradients match central finite differences
//! `(L(w + eps) - L(w - eps)) / (2 * eps)` (`cos_sim >= 0.99`) across BOTH
//! gated DeltaNet (`linear_attn`) layers and the sparse attention (`QSA`) layer.

use entrenar::autograd::backward;
use entrenar::lora::Qwen4ModelSpec;
use entrenar::transformer::init::{lock_init_seed, rand_normal_seeded};
use entrenar::transformer::qwen4_fixture::qwen4_fixture_spec;
use entrenar::transformer::qwen4_hybrid::{Qwen4HybridBlock, Qwen4HybridMixer};
use entrenar::Tensor;

fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    let (mut dot, mut na, mut nb) = (0.0_f64, 0.0_f64, 0.0_f64);
    for (&x, &y) in a.iter().zip(b) {
        let (xf, yf) = (f64::from(x), f64::from(y));
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    if na == 0.0 || nb == 0.0 {
        return 0.0;
    }
    dot / (na.sqrt() * nb.sqrt())
}

fn forward_stack(
    layers: &[Qwen4HybridBlock],
    x: &Tensor,
    seq: usize,
    sel: &[Vec<usize>],
) -> entrenar::Result<Tensor> {
    layers.iter().try_fold(x.clone(), |h, l| l.forward(&h, seq, sel))
}

fn scalar_loss(
    layers: &[Qwen4HybridBlock],
    x: &Tensor,
    seq: usize,
    sel: &[Vec<usize>],
    c: &[f32],
) -> f32 {
    let out = forward_stack(layers, x, seq, sel).expect("hybrid forward");
    out.data().iter().zip(c).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum::<f64>() as f32
}

fn wi(r: usize, c: usize, seed: u64, tag: &str) -> Tensor {
    let scale = 45.0 / (c as f32).sqrt();
    Tensor::from_vec(
        rand_normal_seeded(r * c, seed, tag).into_iter().map(|v| v * scale).collect(),
        true,
    )
}

fn build_stack(s: &Qwen4ModelSpec, lw: usize, rope: f32, seed: u64) -> Vec<Qwen4HybridBlock> {
    let _guard = lock_init_seed(seed);
    let (h, kh, vh, d) =
        (s.hidden_size, s.linear_num_key_heads, s.linear_num_value_heads, s.linear_key_head_dim);
    let (nh, nkv, hd) = (s.num_attention_heads, s.num_key_value_heads, s.head_dim);
    let (kd, vd, qd, kvd) = (kh * d, vh * d, nh * hd, nkv * hd);
    (0..s.num_hidden_layers)
        .map(|i| {
            let mixer = if (i + 1).is_multiple_of(s.full_attention_interval) {
                Qwen4HybridMixer::SparseAttn {
                    dims: [h, nh, nkv, hd, lw],
                    rope_theta: rope,
                    w: [
                        wi(2 * qd, h, seed, &format!("l{i}.q")),
                        wi(kvd, h, seed, &format!("l{i}.k")),
                        wi(kvd, h, seed, &format!("l{i}.v")),
                        wi(h, qd, seed, &format!("l{i}.o")),
                        Tensor::ones(hd, true),
                        Tensor::ones(hd, true),
                    ],
                }
            } else {
                Qwen4HybridMixer::DeltaNet {
                    dims: [h, kh, vh, d],
                    w: [
                        wi(2 * kd + vd, h, seed, &format!("l{i}.qkv")),
                        wi(vd, h, seed, &format!("l{i}.z")),
                        wi(vh, h, seed, &format!("l{i}.a")),
                        wi(vh, h, seed, &format!("l{i}.b")),
                        wi(h, vd, seed, &format!("l{i}.o")),
                    ],
                }
            };
            let mut blk = Qwen4HybridBlock::new(h, s.shared_expert_intermediate_size, mixer);
            let f_scale = 35.0 / (h as f32).sqrt();
            for w in [&mut blk.ffn.w_gate, &mut blk.ffn.w_up, &mut blk.ffn.w_down] {
                w.data_mut().mapv_inplace(|v| v * f_scale);
            }
            blk
        })
        .collect()
}

fn collect_params(layers: &mut [Qwen4HybridBlock]) -> Vec<(String, &mut Tensor)> {
    let mut out = Vec::new();
    for (i, l) in layers.iter_mut().enumerate() {
        let p = format!("model.layers.{i}");
        let mut names = vec![format!("{p}.input_layernorm.weight")];
        let (sub, spec) = match &l.mixer {
            Qwen4HybridMixer::DeltaNet { .. } => {
                ("linear_attn", "in_proj_qkv in_proj_z in_proj_a in_proj_b out_proj")
            }
            Qwen4HybridMixer::SparseAttn { .. } => {
                ("self_attn", "q_proj k_proj v_proj o_proj q_norm k_norm")
            }
        };
        names.extend(spec.split(' ').map(|n| format!("{p}.{sub}.{n}.weight")));
        names.extend([
            format!("{p}.post_attention_layernorm.weight"),
            format!("{p}.mlp.shared_expert.gate_proj.weight"),
            format!("{p}.mlp.shared_expert.up_proj.weight"),
            format!("{p}.mlp.shared_expert.down_proj.weight"),
        ]);
        out.extend(names.into_iter().zip(l.params_mut()));
    }
    out
}

#[test]
fn qwen4_hybrid_cycle_all_params_exact_fd_gradient_parity() {
    let spec = Qwen4ModelSpec {
        num_hidden_layers: 2,
        hidden_size: 8,
        num_attention_heads: 2,
        num_key_value_heads: 1,
        head_dim: 4,
        full_attention_interval: 2,
        q_gate_mult: 2,
        linear_num_key_heads: 1,
        linear_num_value_heads: 2,
        linear_key_head_dim: 4,
        linear_value_head_dim: 4,
        num_experts: 2,
        moe_intermediate_size: 8,
        shared_expert_intermediate_size: 8,
    };
    let (seq, eps) = (4usize, 1e-3_f32);
    let sel = [vec![], vec![], vec![0], vec![0, 1]];
    let mut layers = build_stack(&spec, 2, 10_000.0, 0x8638_0101);
    assert!(matches!(layers[0].mixer, Qwen4HybridMixer::DeltaNet { .. }));
    assert!(matches!(layers[1].mixer, Qwen4HybridMixer::SparseAttn { .. }));

    // Use non-uniform norm weights too so d(norm)/dx and d(norm)/dw exercise non-trivial scales.
    for (_, p) in collect_params(&mut layers) {
        if p.data().iter().all(|&v| (v - 1.0).abs() < 1e-6) {
            for (k, v) in p.data_mut().iter_mut().enumerate() {
                *v = 0.8 + ((k as f32) * 0.37).sin() * 0.25;
            }
        }
    }

    let mut x = Tensor::from_vec(
        (0..seq * spec.hidden_size).map(|i| ((i as f32) * 0.29 - 0.4).sin() * 0.7).collect(),
        true,
    );
    let c: Vec<f32> =
        (0..seq * spec.hidden_size).map(|i| ((i as f32) * 0.41 + 0.3).cos() * 0.8).collect();

    let mut out = forward_stack(&layers, &x, seq, &sel).expect("hybrid forward");
    backward(&mut out, Some(ndarray::Array1::from(c.clone())));

    let gx = x.grad().expect("x must receive gradient").to_vec();
    let mut fd_x = Vec::with_capacity(gx.len());
    for i in 0..x.len() {
        let orig = x.data()[i];
        x.data_mut()[i] = orig + eps;
        let lp = scalar_loss(&layers, &x, seq, &sel, &c);
        x.data_mut()[i] = orig - eps;
        let lm = scalar_loss(&layers, &x, seq, &sel, &c);
        x.data_mut()[i] = orig;
        fd_x.push((lp - lm) / (2.0 * eps));
    }
    let x_cos = cosine_sim(&gx, &fd_x);
    let x_rel = gx.iter().zip(&fd_x).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max)
        / gx.iter().fold(0.0_f32, |m, v| m.max(v.abs())).max(1e-6);
    eprintln!("[hybrid-fd] input_x: cos_sim={x_cos:.6}, max_rel_err={x_rel:.3e}");
    assert!(x_cos >= 0.99, "input_x cos_sim={x_cos}");
    assert!(x_rel < 2e-2, "input_x max_rel_err={x_rel}");

    let mut worst_cos = 1.0_f64;
    let mut worst_rel = 0.0_f32;
    let n_params = collect_params(&mut layers).len();
    for idx in 0..n_params {
        let name = collect_params(&mut layers)[idx].0.clone();
        let ga =
            collect_params(&mut layers)[idx].1.grad().expect("param must receive grad").to_vec();
        let scale = ga.iter().fold(0.0_f32, |m, v| m.max(v.abs())).max(1e-6);
        assert!(scale > 1e-6, "{name} has vanishing gradient (max={scale})");
        let mut fd = Vec::with_capacity(ga.len());
        for i in 0..ga.len() {
            let orig = collect_params(&mut layers)[idx].1.data()[i];
            collect_params(&mut layers)[idx].1.data_mut()[i] = orig + eps;
            let lp = scalar_loss(&layers, &x, seq, &sel, &c);
            collect_params(&mut layers)[idx].1.data_mut()[i] = orig - eps;
            let lm = scalar_loss(&layers, &x, seq, &sel, &c);
            collect_params(&mut layers)[idx].1.data_mut()[i] = orig;
            fd.push((lp - lm) / (2.0 * eps));
        }
        let cos = cosine_sim(&ga, &fd);
        let rel = ga.iter().zip(&fd).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max) / scale;
        worst_cos = worst_cos.min(cos);
        worst_rel = worst_rel.max(rel);
        eprintln!("[hybrid-fd] {name}: n={}, cos_sim={cos:.6}, max_rel_err={rel:.3e}", ga.len());
        assert!(cos >= 0.99, "{name}: cos_sim={cos:.6} < 0.99");
        assert!(rel < 2e-2, "{name}: max_rel_err={rel:.3e} >= 2e-2");
    }
    eprintln!(
        "[hybrid-fd] ALL {n_params} params PASSED: worst_cos={worst_cos:.6}, worst_rel={worst_rel:.3e}"
    );
}

#[test]
fn qwen4_fixture_4layer_hybrid_stack_fd_gradient_parity() {
    let spec = qwen4_fixture_spec();
    let (seq, eps) = (4usize, 2e-3_f32);
    let sel = [vec![], vec![], vec![0], vec![0, 1]];
    let mut layers = build_stack(&spec, 2, 10_000_000.0, 0x8638_0202);
    assert_eq!(layers.len(), 4);
    for l in 0..3 {
        assert!(matches!(layers[l].mixer, Qwen4HybridMixer::DeltaNet { .. }));
    }
    assert!(matches!(layers[3].mixer, Qwen4HybridMixer::SparseAttn { .. }));

    let x = Tensor::from_vec(
        (0..seq * spec.hidden_size).map(|i| ((i as f32) * 0.19 - 0.3).sin() * 0.5).collect(),
        true,
    );
    let c: Vec<f32> =
        (0..seq * spec.hidden_size).map(|i| ((i as f32) * 0.31 + 0.2).cos() * 0.7).collect();

    let mut out = forward_stack(&layers, &x, seq, &sel).expect("4L forward");
    backward(&mut out, Some(ndarray::Array1::from(c.clone())));

    let n_params = collect_params(&mut layers).len();
    let mut worst_cos = 1.0_f64;
    let mut worst_rel = 0.0_f32;
    for idx in 0..n_params {
        let name = collect_params(&mut layers)[idx].0.clone();
        let ga =
            collect_params(&mut layers)[idx].1.grad().expect("4L param must receive grad").to_vec();
        let scale = ga.iter().fold(0.0_f32, |m, v| m.max(v.abs())).max(1e-6);
        assert!(ga.iter().all(|v| v.is_finite()), "{name} has non-finite grad");
        let step = (ga.len() / 8).max(1);
        let (mut sub_a, mut sub_fd) = (Vec::new(), Vec::new());
        for i in (0..ga.len()).step_by(step) {
            let orig = collect_params(&mut layers)[idx].1.data()[i];
            collect_params(&mut layers)[idx].1.data_mut()[i] = orig + eps;
            let lp = scalar_loss(&layers, &x, seq, &sel, &c);
            collect_params(&mut layers)[idx].1.data_mut()[i] = orig - eps;
            let lm = scalar_loss(&layers, &x, seq, &sel, &c);
            collect_params(&mut layers)[idx].1.data_mut()[i] = orig;
            sub_a.push(ga[i]);
            sub_fd.push((lp - lm) / (2.0 * eps));
        }
        let cos = cosine_sim(&sub_a, &sub_fd);
        let rel =
            sub_a.iter().zip(&sub_fd).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max) / scale;
        worst_cos = worst_cos.min(cos);
        worst_rel = worst_rel.max(rel);
        assert!(cos >= 0.99, "4L {name}: cos_sim={cos:.6} < 0.99");
        assert!(rel < 5e-2, "4L {name}: max_rel_err={rel:.3e} >= 5e-2");
    }
    eprintln!(
        "[hybrid-4L-fd] ALL {n_params} params PASSED: worst_cos={worst_cos:.6}, worst_rel={worst_rel:.3e}"
    );
}

#[test]
fn qwen4_hybrid_fail_closed_guards() {
    let mut layers = build_stack(&qwen4_fixture_spec(), 2, 10_000.0, 1);
    let x = Tensor::from_vec(vec![0.1; 2 * 64], false);
    assert!(
        forward_stack(&layers, &x, 2, &[vec![1], vec![]]).is_err(),
        "non-causal QSA index must error"
    );
    let nan_x = Tensor::from_vec(vec![f32::NAN; 2 * 64], false);
    assert!(forward_stack(&layers, &nan_x, 2, &[vec![], vec![]]).is_err(), "NaN input must error");
    if let Qwen4HybridMixer::DeltaNet { ref mut dims, .. } = layers[0].mixer {
        dims[1] = 3; // vh=4 not divisible by kh=3
    }
    assert!(layers[0].forward(&x, 2, &[vec![], vec![]]).is_err());
}
