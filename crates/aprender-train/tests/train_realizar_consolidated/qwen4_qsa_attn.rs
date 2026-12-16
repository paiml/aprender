#![cfg(feature = "realizar")]
//! Integration tests for Qwen4 QSA selected-key attention autograd op (#8892, G9 S8b).

use entrenar::transformer::qwen4_qsa_attn::qsa_selected_attn_tensor;
use entrenar::Tensor;
use ndarray::Array1;

fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for (&x, &y) in a.iter().zip(b) {
        let (xf, yf) = (f64::from(x), f64::from(y));
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    (dot / (na.sqrt() * nb.sqrt())) as f32
}

fn loss_dot(out: &Tensor, w: &[f32]) -> f32 {
    out.data().iter().zip(w).map(|(&y, &wi)| y * wi).sum()
}

fn backward_with_weights(out: &Tensor, w: &[f32]) {
    out.accumulate_grad(Array1::from(w.to_vec()));
    if let Some(op) = out.backward_op() {
        op.backward();
    }
}

fn fd_grad(data: &[f32], w: &[f32], eps: f32, f: impl Fn(&[f32]) -> Tensor) -> Vec<f32> {
    let mut g = Vec::with_capacity(data.len());
    let mut buf = data.to_vec();
    for i in 0..data.len() {
        let orig = buf[i];
        buf[i] = orig + eps;
        let lp = loss_dot(&f(&buf), w);
        buf[i] = orig - eps;
        let lm = loss_dot(&f(&buf), w);
        buf[i] = orig;
        g.push((lp - lm) / (2.0 * eps));
    }
    g
}

#[test]
fn qsa_selected_attn_fd_value_dim_ne_head_dim() {
    let (seq, n_heads, n_kv_heads, qk_dim, v_dim) = (4, 4, 2, 8, 6);
    let sel = vec![vec![0], vec![0, 1], vec![0, 2], vec![1, 2, 3]];

    let q_data: Vec<f32> =
        (0..seq * n_heads * qk_dim).map(|i| ((i as f32) * 0.17 - 0.5).sin() * 0.7).collect();
    let k_data: Vec<f32> =
        (0..seq * n_kv_heads * qk_dim).map(|i| ((i as f32) * 0.23 + 0.3).cos() * 0.7).collect();
    let v_data: Vec<f32> =
        (0..seq * n_kv_heads * v_dim).map(|i| ((i as f32) * 0.31 - 0.8).sin() * 0.9).collect();
    let w: Vec<f32> = (0..seq * n_heads * v_dim).map(|i| ((i as f32) * 0.19 + 0.2).cos()).collect();

    let q = Tensor::from_vec(q_data.clone(), true);
    let k = Tensor::from_vec(k_data.clone(), true);
    let v = Tensor::from_vec(v_data.clone(), true);
    let out = qsa_selected_attn_tensor(&q, &k, &v, seq, n_heads, n_kv_heads, qk_dim, v_dim, &sel)
        .unwrap();
    assert_eq!(out.len(), seq * n_heads * v_dim);

    backward_with_weights(&out, &w);
    let gq = q.grad().unwrap().to_vec();
    let gk = k.grad().unwrap().to_vec();
    let gv = v.grad().unwrap().to_vec();

    let num_q = fd_grad(&q_data, &w, 1e-3, |buf| {
        let qt = Tensor::from_vec(buf.to_vec(), false);
        qsa_selected_attn_tensor(&qt, &k, &v, seq, n_heads, n_kv_heads, qk_dim, v_dim, &sel)
            .unwrap()
    });
    let num_k = fd_grad(&k_data, &w, 1e-3, |buf| {
        let kt = Tensor::from_vec(buf.to_vec(), false);
        qsa_selected_attn_tensor(&q, &kt, &v, seq, n_heads, n_kv_heads, qk_dim, v_dim, &sel)
            .unwrap()
    });
    let num_v = fd_grad(&v_data, &w, 1e-3, |buf| {
        let vt = Tensor::from_vec(buf.to_vec(), false);
        qsa_selected_attn_tensor(&q, &k, &vt, seq, n_heads, n_kv_heads, qk_dim, v_dim, &sel)
            .unwrap()
    });

    for (name, ana, num) in [("q", &gq, &num_q), ("k", &gk, &num_k), ("v", &gv, &num_v)] {
        let cos = cosine_sim(ana, num);
        assert!(cos >= 0.99, "{name} cos={cos}");
        let neg: Vec<f32> = ana.iter().map(|x| -x).collect();
        assert!(cosine_sim(&neg, num) < 0.5, "{name} flipped-sign control");
    }
}

#[test]
fn qsa_selected_attn_refusal_checks() {
    let q = Tensor::from_vec(vec![0.0; 2 * 2 * 4], false);
    let k = Tensor::from_vec(vec![0.0; 2 * 1 * 4], false);
    let v = Tensor::from_vec(vec![0.0; 2 * 1 * 3], false);

    // Non-causal / out-of-bounds selection.
    assert!(qsa_selected_attn_tensor(&q, &k, &v, 2, 2, 1, 4, 3, &[vec![1], vec![0]]).is_err());
    assert!(qsa_selected_attn_tensor(&q, &k, &v, 2, 2, 1, 4, 3, &[vec![0], vec![2]]).is_err());

    // Zero dimensions.
    let empty = Tensor::from_vec(vec![], false);
    assert!(qsa_selected_attn_tensor(&empty, &empty, &empty, 0, 2, 1, 4, 3, &[]).is_err());
    assert!(qsa_selected_attn_tensor(&empty, &empty, &empty, 2, 2, 1, 0, 3, &[vec![0], vec![1]])
        .is_err());
    assert!(qsa_selected_attn_tensor(&empty, &empty, &empty, 2, 2, 1, 4, 0, &[vec![0], vec![1]])
        .is_err());

    // Non-finite input.
    let q_inf = Tensor::from_vec(vec![f32::INFINITY; 2 * 2 * 4], false);
    assert!(qsa_selected_attn_tensor(&q_inf, &k, &v, 2, 2, 1, 4, 3, &[vec![0], vec![1]]).is_err());
}
