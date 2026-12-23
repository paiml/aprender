//! Fresh adapters (`B = 0`) match the base output, zero-grad `A`, non-zero-grad `B`,
//! and merged QLoRA/DoRA weights match their forward pass.

use crate::autograd::{backward, matmul};
use crate::lora::{DoRALayer, LoRALayer, LoRAScaling, QLoRALayer};
use crate::optim::{Optimizer, SGD};
use crate::quant::dequantize_4bit;
use crate::Tensor;
use ndarray::Array1;

const D_OUT: usize = 3;
const D_IN: usize = 4;
const RANK: usize = 2;

fn pseudo(n: usize, seed: f32) -> Vec<f32> {
    (0..n).map(|i| (i as f32 * 0.91 + seed).sin()).collect()
}

fn matvec(w: &[f32], x: &Tensor) -> Vec<f32> {
    matmul(&Tensor::from_vec(w.to_vec(), false), x, D_OUT, D_IN, 1).data().to_vec()
}

fn assert_close(label: &str, a: &[f32], b: &[f32], tol: f32) {
    assert_eq!(a.len(), b.len(), "{label}: length mismatch");
    for (i, (&u, &v)) in a.iter().zip(b).enumerate() {
        assert!((u - v).abs() <= tol, "{label}[{i}]: {u} vs {v}");
    }
}

fn run_backward(y: &mut Tensor) {
    backward(y, Some(Array1::from(pseudo(y.len(), 2.0))));
}

macro_rules! check_fresh {
    ($name:expr, $layer:ident, $base_w:expr, $idx_a:expr, $idx_b:expr) => {{
        let x = Tensor::from_vec(pseudo(D_IN, 5.0), false);
        let expected = matvec($base_w, &x);
        let mut y = $layer.forward(&x);
        let before = y.data().to_vec();
        assert_close($name, &before, &expected, 1e-5);

        run_backward(&mut y);
        {
            let params = $layer.trainable_params();
            assert!(
                params[$idx_a].grad().is_none_or(|g| g.iter().all(|&v| v == 0.0)),
                "{}: fresh A gradient must be zero",
                $name
            );
            let b_grad = params[$idx_b]
                .grad()
                .unwrap_or_else(|| panic!("{}: fresh B has no gradient", $name));
            let b_max = b_grad.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            assert!(b_max > 1e-6, "{}: fresh B gradient is zero ({b_max})", $name);
        }

        let mut sgd = SGD::new(1.0, 0.0);
        sgd.step_refs(&mut $layer.trainable_params());
        let after = $layer.forward(&x).data().to_vec();
        let diff = before.iter().zip(&after).map(|(u, v)| (u - v).abs()).fold(0.0f32, f32::max);
        assert!(diff > 1e-6, "{}: one SGD step did not change the output ({diff})", $name);
    }};
}

#[test]
fn a_fresh_adapter_is_the_base_and_b_learns_first() {
    let w = pseudo(D_OUT * D_IN, 0.3);

    let mut lora = LoRALayer::new(Tensor::from_vec(w.clone(), false), D_OUT, D_IN, RANK, 4.0);
    check_fresh!("lora", lora, &w, 0, 1);

    let mut qlora = QLoRALayer::new(Tensor::from_vec(w.clone(), false), D_OUT, D_IN, RANK, 4.0);
    let deq = dequantize_4bit(qlora.base_weight_quantized());
    check_fresh!("qlora", qlora, &deq, 0, 1);

    let mut dora = DoRALayer::new(
        Tensor::from_vec(w.clone(), false),
        D_OUT,
        D_IN,
        RANK,
        4.0,
        LoRAScaling::Standard,
    );
    check_fresh!("dora", dora, &w, 1, 2);
}

#[test]
fn merged_qlora_and_dora_match_the_forward() {
    let w = pseudo(D_OUT * D_IN, 0.3);
    let x = Tensor::from_vec(pseudo(D_IN, 5.0), false);
    let b_vals = Array1::from(pseudo(D_OUT * RANK, 1.1));

    let mut qlora = QLoRALayer::new(Tensor::from_vec(w.clone(), false), D_OUT, D_IN, RANK, 4.0);
    *qlora.lora_b_mut().data_mut() = b_vals.clone();
    let q_merged = matvec(&qlora.merge_to_f32(), &x);
    let q_fwd = qlora.forward(&x).data().to_vec();
    assert_close("qlora merge_to_f32", &q_merged, &q_fwd, 1e-5);
    assert_ne!(q_fwd, matvec(&dequantize_4bit(qlora.base_weight_quantized()), &x));

    let mut dora = DoRALayer::new(
        Tensor::from_vec(w.clone(), false),
        D_OUT,
        D_IN,
        RANK,
        4.0,
        LoRAScaling::Standard,
    );
    *dora.trainable_params()[2].data_mut() = b_vals;
    let d_merged = matvec(&dora.merge_to_f32(), &x);
    let d_fwd = dora.forward(&x).data().to_vec();
    assert_close("dora merge_to_f32", &d_merged, &d_fwd, 1e-5);
    assert_ne!(d_fwd, matvec(&w, &x));
}
