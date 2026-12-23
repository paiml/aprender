//! Characterisation of `BatchedMatmul4dBackward`: dA = G B^T, dB = A^T G.

use crate::autograd::grad_fn::{BatchedMatmul4dBackward, GradFn};
use crate::autograd::{self, Tensor};
use crate::nn::transformer::positional_encoding::softmax_last_dim;
use crate::nn::transformer::{matmul_batched, transpose_last_two};

type Dims = [usize; 5]; // batch, heads, m, k, n

fn fill(len: usize, seed: f32) -> Vec<f32> {
    (0..len).map(|i| (i as f32 * 0.7 + seed).sin()).collect()
}

/// The three plain loops the backward used before, kept as the reference.
fn reference(a: &[f32], b: &[f32], g: &[f32], [bs, h, m, k, n]: Dims) -> [Vec<f32>; 2] {
    let (mut da, mut db) = (vec![0.0f32; bs * h * m * k], vec![0.0f32; bs * h * k * n]);
    for bh in 0..bs * h {
        let (a_off, b_off, g_off) = (bh * m * k, bh * k * n, bh * m * n);
        for i in 0..m {
            for kk in 0..k {
                da[a_off + i * k + kk] = (0..n)
                    .map(|j| g[g_off + i * n + j] * b[b_off + kk * n + j])
                    .sum();
            }
        }
        for kk in 0..k {
            for j in 0..n {
                db[b_off + kk * n + j] = (0..m)
                    .map(|i| a[a_off + i * k + kk] * g[g_off + i * n + j])
                    .sum();
            }
        }
    }
    [da, db]
}

fn node([bs, h, m, k, n]: Dims) -> (BatchedMatmul4dBackward, Tensor) {
    let mut a = Tensor::new(&fill(bs * h * m * k, 0.1), &[bs, h, m, k]);
    let mut b = Tensor::new(&fill(bs * h * k * n, 1.3), &[bs, h, k, n]);
    a.requires_grad_(true);
    b.requires_grad_(true);
    let g = Tensor::new(&fill(bs * h * m * n, 2.9), &[bs, h, m, n]);
    (BatchedMatmul4dBackward { a, b }, g)
}

#[test]
fn backward_matches_the_reference_loops() {
    let shapes: [Dims; 9] = [
        [1, 1, 1, 64, 200],
        [1, 1, 200, 64, 1],
        [1, 1, 3, 4, 5],
        [2, 3, 5, 2, 7],
        [1, 4, 1, 8, 6],
        [1, 4, 6, 8, 1],
        [2, 2, 4, 300, 3],
        [1, 2, 37, 33, 41],
        [2, 2, 200, 64, 200],
    ];
    for dims in shapes {
        let (f, g) = node(dims);
        let want = reference(f.a.data(), f.b.data(), g.data(), dims);
        let got = f.backward(&g);
        for ((got, want), input) in got.iter().zip(&want).zip([&f.a, &f.b]) {
            assert_eq!(got.shape(), input.shape(), "{dims:?}");
            for (x, y) in got.data().iter().zip(want) {
                let tol = 1e-3 * (1.0 + y.abs());
                assert!((x - y).abs() <= tol, "{dims:?}: {x} != {y}");
            }
        }
    }
}

/// Central differences of `sum(c * forward(inputs))` for every element of every input.
fn check_fd(inputs: &[[usize; 4]], forward: impl Fn(&[Tensor]) -> Tensor) {
    let data: Vec<Vec<f32>> = (0..inputs.len())
        .map(|i| fill(inputs[i].iter().product(), i as f32))
        .collect();
    let tensors = |data: &[Vec<f32>]| -> Vec<Tensor> {
        let new = |(d, s): (&Vec<f32>, &[usize; 4])| Tensor::new(d, s).requires_grad();
        data.iter().zip(inputs).map(new).collect()
    };
    autograd::clear_graph();
    let leaves = tensors(&data);
    let out = forward(&leaves);
    let c = fill(out.numel(), 0.4);
    out.mul(&Tensor::new(&c, out.shape())).sum().backward();
    let grads: Vec<Tensor> = leaves
        .iter()
        .map(|t| autograd::get_grad(t.id()).expect("leaf has a gradient"))
        .collect();
    let loss = |data: &[Vec<f32>]| -> f64 {
        let out = forward(&tensors(data));
        let terms = out.data().iter().zip(&c);
        terms.map(|(&o, &c)| f64::from(o) * f64::from(c)).sum()
    };
    const EPS: f32 = 1e-2;
    for (i, grad) in grads.iter().enumerate() {
        for j in 0..data[i].len() {
            let mut moved = data.clone();
            moved[i][j] += EPS;
            let up = loss(&moved);
            moved[i][j] -= 2.0 * EPS;
            let numeric = ((up - loss(&moved)) / f64::from(2.0 * EPS)) as f32;
            let got = grad.data()[j];
            let close = (got - numeric).abs() < 2e-3;
            assert!(close, "input {i}[{j}]: {got} != {numeric}");
        }
    }
    autograd::clear_graph();
}

#[test]
fn matmul4d_gradients_match_finite_differences() {
    let product = |x: &[Tensor]| matmul_batched(&x[0], &x[1]);
    check_fd(&[[2, 2, 3, 4], [2, 2, 4, 2]], product);
}

#[test]
fn softmax_attention_gradients_match_finite_differences() {
    check_fd(&[[1, 2, 3, 4]; 3], |x| {
        let scores = matmul_batched(&x[0], &transpose_last_two(&x[1]));
        matmul_batched(&softmax_last_dim(&scores), &x[2])
    });
}

#[test]
#[ignore = "timing; run with --release --ignored --nocapture"]
fn time_matmul4d_backward() {
    // The old loops run on 1 head only: their cost is linear in heads, so x20.
    let (one, g) = node([1, 1, 1500, 64, 1500]);
    let start = std::time::Instant::now();
    let dims = [1, 1, 1500, 64, 1500];
    std::hint::black_box(reference(one.a.data(), one.b.data(), g.data(), dims));
    let old_secs = start.elapsed().as_secs_f64() * 20.0;
    let (all, g) = node([1, 20, 1500, 64, 1500]);
    let start = std::time::Instant::now();
    std::hint::black_box(all.backward(&g));
    let new_secs = start.elapsed().as_secs_f64();
    println!("1x20x1500x64: old (1 head x20) {old_secs:.3}s, new {new_secs:.3}s");
}
