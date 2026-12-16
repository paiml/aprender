//! Integration tests for DeltaNet ungated + gated_rms_norm_tensor (#8892).

use entrenar::autograd::backward;
use entrenar::transformer::deltanet::{dn_tensor_ungated, gated_rms_norm_tensor};
use entrenar::Tensor;

fn det_vec(n: usize, seed: f32, amp: f32) -> Vec<f32> {
    (0..n).map(|i| ((i as f32) * 0.37 + seed).sin() * amp).collect()
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let (mut dot, mut na, mut nb) = (0.0_f64, 0.0_f64, 0.0_f64);
    for (&x, &y) in a.iter().zip(b) {
        let (xf, yf) = (f64::from(x), f64::from(y));
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    dot / (na.sqrt() * nb.sqrt()).max(1e-12)
}

fn weighted_sum(t: &Tensor, w: &[f32]) -> f32 {
    t.data().iter().zip(w).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum::<f64>() as f32
}

#[test]
fn dn_tensor_ungated_fd_grad_and_control() {
    let (seq_len, num_heads, head_dim) = (3, 2, 4);
    let (nv, ng) = (seq_len * num_heads * head_dim, seq_len * num_heads);
    let qv = det_vec(nv, 0.1, 0.8);
    let kv = det_vec(nv, 0.5, 0.8);
    let vv = det_vec(nv, 1.1, 0.9);
    let av = det_vec(ng, 1.7, 1.2);
    let bv = det_vec(ng, 2.3, 1.0);
    let zv = det_vec(nv, 2.9, 0.9);
    let wt = det_vec(nv, 3.3, 1.0);

    let q = Tensor::from_vec(qv.clone(), true);
    let k = Tensor::from_vec(kv.clone(), true);
    let v = Tensor::from_vec(vv.clone(), true);
    let a = Tensor::from_vec(av.clone(), true);
    let b = Tensor::from_vec(bv.clone(), true);
    let z = Tensor::from_vec(zv.clone(), true);

    let out = dn_tensor_ungated([seq_len, num_heads, head_dim], [&q, &k, &v, &a, &b, &z])
        .expect("dn_tensor_ungated");
    let loss = Tensor::from_vec(vec![weighted_sum(&out, &wt)], true);
    let _ = out;
    // Re-run with graph-connected weighted sum:
    let q = Tensor::from_vec(qv.clone(), true);
    let k = Tensor::from_vec(kv.clone(), true);
    let v = Tensor::from_vec(vv.clone(), true);
    let a = Tensor::from_vec(av.clone(), true);
    let b = Tensor::from_vec(bv.clone(), true);
    let z = Tensor::from_vec(zv.clone(), true);
    let out = dn_tensor_ungated([seq_len, num_heads, head_dim], [&q, &k, &v, &a, &b, &z])
        .expect("dn_tensor_ungated");
    let wt_t = Tensor::from_vec(wt.clone(), false);
    let mut prod = entrenar::autograd::mul(&out, &wt_t);
    backward(&mut prod, None);
    let _ = loss;

    let grads = [
        q.grad().expect("q grad").to_vec(),
        k.grad().expect("k grad").to_vec(),
        v.grad().expect("v grad").to_vec(),
        a.grad().expect("a grad").to_vec(),
        b.grad().expect("b grad").to_vec(),
    ];
    assert!(z.grad().expect("z grad").iter().all(|&g| g == 0.0), "ungated gate grad must be 0");

    let eps = 1e-3_f32;
    let base = [qv, kv, vv, av, bv];
    for idx in 0..5 {
        let mut fd = Vec::with_capacity(base[idx].len());
        for i in 0..base[idx].len() {
            let mut eval = |delta: f32| {
                let mut cur = base.clone();
                cur[idx][i] += delta;
                let ts: [Tensor; 6] = [
                    Tensor::from_vec(cur[0].clone(), false),
                    Tensor::from_vec(cur[1].clone(), false),
                    Tensor::from_vec(cur[2].clone(), false),
                    Tensor::from_vec(cur[3].clone(), false),
                    Tensor::from_vec(cur[4].clone(), false),
                    Tensor::from_vec(zv.clone(), false),
                ];
                let o = dn_tensor_ungated(
                    [seq_len, num_heads, head_dim],
                    [&ts[0], &ts[1], &ts[2], &ts[3], &ts[4], &ts[5]],
                )
                .expect("fd fwd");
                weighted_sum(&o, &wt)
            };
            fd.push((eval(eps) - eval(-eps)) / (2.0 * eps));
        }
        let cos = cosine(&grads[idx], &fd);
        assert!(cos >= 0.99, "dn_tensor_ungated input {idx} cosine={cos:.4}");
        let neg: Vec<f32> = grads[idx].iter().map(|&g| -g).collect();
        let neg_cos = cosine(&neg, &fd);
        assert!(neg_cos < 0.5, "flipped-sign control failed: {neg_cos:.4}");
    }
}

#[test]
fn gated_rms_norm_tensor_fd_grad_and_control() {
    let (rows, dv, eps_norm) = (3, 4, 1e-6);
    let n = rows * dv;
    let ov = det_vec(n, 0.2, 0.9);
    let zv = det_vec(n, 1.4, 0.8);
    let wv = det_vec(dv, 2.1, 0.7);
    let wt = det_vec(n, 3.0, 1.0);

    let o = Tensor::from_vec(ov.clone(), true);
    let z = Tensor::from_vec(zv.clone(), true);
    let w = Tensor::from_vec(wv.clone(), true);
    let out = gated_rms_norm_tensor(&o, &z, &w, eps_norm, dv).expect("gated_rms_norm_tensor");
    let wt_t = Tensor::from_vec(wt.clone(), false);
    let mut total = entrenar::autograd::mul(&out, &wt_t);
    backward(&mut total, None);

    let grads = [
        o.grad().expect("o grad").to_vec(),
        z.grad().expect("z grad").to_vec(),
        w.grad().expect("w grad").to_vec(),
    ];

    let eps = 1e-3_f32;
    let base = [ov, zv, wv];
    for idx in 0..3 {
        let mut fd = Vec::with_capacity(base[idx].len());
        for i in 0..base[idx].len() {
            let mut eval = |delta: f32| {
                let mut cur = base.clone();
                cur[idx][i] += delta;
                let ot = Tensor::from_vec(cur[0].clone(), false);
                let zt = Tensor::from_vec(cur[1].clone(), false);
                let wt_p = Tensor::from_vec(cur[2].clone(), false);
                let out_p = gated_rms_norm_tensor(&ot, &zt, &wt_p, eps_norm, dv).expect("fd fwd");
                weighted_sum(&out_p, &wt)
            };
            fd.push((eval(eps) - eval(-eps)) / (2.0 * eps));
        }
        let cos = cosine(&grads[idx], &fd);
        assert!(cos >= 0.99, "gated_rms_norm_tensor input {idx} cosine={cos:.4}");
        let neg: Vec<f32> = grads[idx].iter().map(|&g| -g).collect();
        let neg_cos = cosine(&neg, &fd);
        assert!(neg_cos < 0.5, "flipped-sign control failed: {neg_cos:.4}");
    }
}

#[cfg(feature = "realizar")]
#[test]
fn gated_rms_norm_tensor_matches_realizar() {
    use realizar::qwen4_exp_embed::{gated_rms_norm, GateAct};

    let (rows, dv, eps) = (4, 8, 1e-6);
    let n = rows * dv;
    let ov = det_vec(n, 0.3, 1.1);
    let zv = det_vec(n, 1.2, 0.9);
    let wv = det_vec(dv, 2.4, 0.6);

    let o = Tensor::from_vec(ov.clone(), false);
    let z = Tensor::from_vec(zv.clone(), false);
    let w = Tensor::from_vec(wv.clone(), false);
    let actual = gated_rms_norm_tensor(&o, &z, &w, eps, dv).expect("gated_rms_norm_tensor");
    let mut expected = Vec::with_capacity(n);
    for r in 0..rows {
        let s = r * dv;
        expected.extend(gated_rms_norm(&ov[s..s + dv], &zv[s..s + dv], &wv, eps, GateAct::Sigmoid));
    }

    assert_eq!(actual.data().len(), expected.len());
    for (i, (&a, &e)) in actual.data().iter().zip(&expected).enumerate() {
        assert!((a - e).abs() < 1e-5, "parity mismatch at {i}: actual={a} expected={e}");
    }
}

#[test]
fn refusal_checks() {
    let o = Tensor::from_vec(vec![1.0; 8], false);
    let z = Tensor::from_vec(vec![1.0; 8], false);
    let w = Tensor::from_vec(vec![1.0; 4], false);

    assert!(gated_rms_norm_tensor(&o, &z, &w, 1e-6, 0).is_err());
    assert!(gated_rms_norm_tensor(&o, &z, &w, 0.0, 4).is_err());
    assert!(gated_rms_norm_tensor(&o, &z, &w, f32::NAN, 4).is_err());
    assert!(gated_rms_norm_tensor(&o, &z, &Tensor::from_vec(vec![1.0; 3], false), 1e-6, 4).is_err());
    assert!(gated_rms_norm_tensor(&o, &Tensor::from_vec(vec![1.0; 7], false), &w, 1e-6, 4).is_err());
    assert!(gated_rms_norm_tensor(&Tensor::from_vec(vec![f32::NAN; 8], false), &z, &w, 1e-6, 4)
        .is_err());

    let t = Tensor::from_vec(vec![1.0; 4], false);
    let bad = Tensor::from_vec(vec![f32::INFINITY; 4], false);
    assert!(dn_tensor_ungated([0, 1, 4], [&t, &t, &t, &t, &t, &t]).is_err());
    assert!(dn_tensor_ungated([1, 1, 4], [&bad, &t, &t, &t, &t, &t]).is_err());
}
