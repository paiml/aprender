#![cfg(feature = "realizar")]

use entrenar::autograd::backward;
use entrenar::transformer::qwen4_moe::Qwen4FrozenMoe;
use entrenar::transformer::qwen4_real_load::QuantTensor;
use entrenar::Tensor;

fn f32_quant(name: &str, dims: Vec<u64>, vals: &[f32]) -> QuantTensor {
    let bytes = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    QuantTensor { name: name.into(), qtype: 0, dims, bytes }
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    dot / (na * nb + 1e-12)
}

fn make_moe(
    num_experts: usize,
    top_k: usize,
    hidden: usize,
    ei: usize,
    si: usize,
) -> Qwen4FrozenMoe {
    let mut r = vec![0.0f32; num_experts * hidden];
    for e in 0..num_experts {
        r[e * hidden] = (num_experts - e) as f32 * 0.5;
    }
    let ge = vec![0.25f32; num_experts * ei * hidden];
    let ue = vec![0.35f32; num_experts * ei * hidden];
    let de = vec![0.45f32; num_experts * hidden * ei];
    Qwen4FrozenMoe {
        hidden,
        expert_inter: ei,
        shared_inter: si,
        num_experts,
        top_k,
        router: f32_quant("router", vec![num_experts as u64, hidden as u64], &r),
        gate_exps: f32_quant("gate_exps", vec![num_experts as u64, ei as u64, hidden as u64], &ge),
        up_exps: f32_quant("up_exps", vec![num_experts as u64, ei as u64, hidden as u64], &ue),
        down_exps: f32_quant("down_exps", vec![num_experts as u64, hidden as u64, ei as u64], &de),
        shexp_gate: Tensor::from_vec(
            (0..si * hidden).map(|i| 0.1 + 0.03 * i as f32).collect(),
            true,
        ),
        shexp_up: Tensor::from_vec(
            (0..si * hidden).map(|i| -0.2 + 0.04 * i as f32).collect(),
            true,
        ),
        shexp_down: Tensor::from_vec(
            (0..hidden * si).map(|i| 0.15 - 0.02 * i as f32).collect(),
            true,
        ),
        ffn_gate_inp_shexp: Tensor::from_vec(
            (0..hidden).map(|i| 0.2 - 0.05 * i as f32).collect(),
            true,
        ),
    }
}

fn scalar_loss(moe: &Qwen4FrozenMoe, x: &Tensor, w: &[f32]) -> f32 {
    let out = moe.forward(x).expect("forward");
    out.data().iter().zip(w).map(|(o, wi)| o * wi).sum()
}

#[test]
fn finite_difference_gradients_x_shexp_and_shared_gate() {
    let hidden = 4;
    let mut moe = make_moe(4, 2, hidden, 3, 3);
    // Zero frozen down_exps so finite-difference w.r.t. x isolates the differentiable shared path.
    moe.down_exps = f32_quant("down_exps", vec![4, hidden as u64, 3], &vec![0.0; 4 * hidden * 3]);

    let x = Tensor::from_vec(vec![0.5, -0.3, 0.8, -0.1], true);
    let loss_w = vec![1.0, -0.5, 0.25, 0.75];
    let out = moe.forward(&x).expect("forward");
    let mut loss =
        Tensor::from_vec(vec![out.data().iter().zip(&loss_w).map(|(o, w)| o * w).sum()], true);
    // Backprop through weighted sum of output.
    out.set_grad(ndarray::Array1::from(loss_w.clone()));
    if let Some(op) = out.backward_op() {
        op.backward();
    }
    let _ = &mut loss;

    let eps = 1e-3f32;
    // Check x gradient
    let gx = x.grad().expect("x grad").to_vec();
    let mut fd_x = vec![0.0f32; hidden];
    for i in 0..hidden {
        let mut xp = x.data().to_vec();
        let mut xm = xp.clone();
        xp[i] += eps;
        xm[i] -= eps;
        let lp = scalar_loss(&moe, &Tensor::from_vec(xp, false), &loss_w);
        let lm = scalar_loss(&moe, &Tensor::from_vec(xm, false), &loss_w);
        fd_x[i] = (lp - lm) / (2.0 * eps);
    }
    assert!(cosine(&gx, &fd_x) >= 0.99, "x grad cos: {}", cosine(&gx, &fd_x));
    let neg_gx: Vec<f32> = gx.iter().map(|v| -v).collect();
    assert!(cosine(&neg_gx, &fd_x) < 0.5);

    // Check trainable_mut() gradients (shexp_gate, shexp_up, shexp_down, ffn_gate_inp_shexp)
    let x_const = Tensor::from_vec(x.data().to_vec(), false);
    for idx in 0..4 {
        let analytical = moe.trainable_mut()[idx].grad().expect("param grad").to_vec();
        let n = analytical.len();
        let mut fd = vec![0.0f32; n];
        for i in 0..n {
            let orig = moe.trainable_mut()[idx].data()[i];
            moe.trainable_mut()[idx].data_mut()[i] = orig + eps;
            let lp = scalar_loss(&moe, &x_const, &loss_w);
            moe.trainable_mut()[idx].data_mut()[i] = orig - eps;
            let lm = scalar_loss(&moe, &x_const, &loss_w);
            moe.trainable_mut()[idx].data_mut()[i] = orig;
            fd[i] = (lp - lm) / (2.0 * eps);
        }
        let cos = cosine(&analytical, &fd);
        assert!(cos >= 0.99, "param[{idx}] grad cos={cos}");
        let neg: Vec<f32> = analytical.iter().map(|v| -v).collect();
        assert!(cosine(&neg, &fd) < 0.5, "param[{idx}] flipped-sign control failed");
    }
    let _ = backward;
}

#[test]
fn routing_parity_normalize_and_top_k() {
    let hidden = 2;
    let mut moe = make_moe(4, 2, hidden, 2, 2);
    // Zero shared expert so output is purely routed_out.
    moe.shexp_down = Tensor::from_vec(vec![0.0; hidden * 2], false);
    // Router logits for x = [1.0, 0.0]: [1.0, 1.0, 0.0, -10.0]
    let r = [1.0, 0.0, 1.0, 0.0, 0.0, 0.0, -10.0, 0.0];
    moe.router = f32_quant("router", vec![4, 2], &r);
    // All gate/up = 1.0 so silu(1)*1 = silu(1) = c > 0.
    let c = 1.0f32 / (1.0 + (-1.0f32).exp());
    let ones = vec![1.0f32; 4 * 2 * 2];
    moe.gate_exps = f32_quant("gate_exps", vec![4, 2, 2], &ones);
    moe.up_exps = f32_quant("up_exps", vec![4, 2, 2], &ones);
    // Expert 0 down = 1.0, Expert 1 down = 3.0, Expert 2 down = 100.0, Expert 3 down = 1000.0
    let mut down = vec![0.0f32; 4 * 2 * 2];
    for i in 0..4 {
        down[i] = 1.0;
        down[4 + i] = 3.0;
        down[8 + i] = 100.0;
        down[12 + i] = 1000.0;
    }
    moe.down_exps = f32_quant("down_exps", vec![4, 2, 2], &down);

    let x = Tensor::from_vec(vec![1.0, 0.0], false);
    let out = moe.forward(&x).expect("forward");
    // With normalize=true and top_k=2, experts 0 and 1 tie at weight 0.5 each:
    // expected = 2 * c * (0.5 * 1.0 + 0.5 * 3.0) = 4.0 * c.
    // If normalize=false, weights would be ~0.422 each (< 0.5).
    // If top_k=1, output would be 2*c*1.0; if top_k=3, expert 2 (100.0) would pollute output.
    let expected = 4.0 * c;
    assert!((out.data()[0] - expected).abs() < 1e-4, "got {}, expected {expected}", out.data()[0]);
}

#[test]
fn non_routed_experts_do_not_affect_output() {
    let hidden = 2;
    let mut moe_clean = make_moe(4, 2, hidden, 2, 2);
    let mut moe_poison = moe_clean.clone();
    // Router selects experts 0 and 1 for x = [1.0, 0.0].
    let r = [5.0, 0.0, 4.0, 0.0, -5.0, 0.0, -6.0, 0.0];
    moe_clean.router = f32_quant("router", vec![4, 2], &r);
    moe_poison.router = f32_quant("router", vec![4, 2], &r);

    // Poison experts 2 and 3 in down_exps.
    let mut down = vec![0.45f32; 4 * 2 * 2];
    for v in &mut down[8..16] {
        *v = 9999.0;
    }
    moe_poison.down_exps = f32_quant("down_exps", vec![4, 2, 2], &down);

    let x = Tensor::from_vec(vec![1.0, 0.0], false);
    let out_clean = moe_clean.forward(&x).expect("clean");
    let out_poison = moe_poison.forward(&x).expect("poison");
    assert_eq!(out_clean.data().to_vec(), out_poison.data().to_vec());
}
