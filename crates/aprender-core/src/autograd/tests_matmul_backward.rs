
#[test]
fn test_maybe_reduce_grad_fallback_clone() {
    // When shapes don't match and no special case applies
    let grad = Tensor::new(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
    let result = maybe_reduce_grad(&grad, &[3, 3]); // Different numel
    assert_eq!(result.data(), grad.data());
    assert_eq!(result.shape(), grad.shape());
}

#[test]
fn test_matmul_backward() {
    // Test the actual MatmulBackward struct
    let x = Tensor::new(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
    let y = Tensor::new(&[5.0, 6.0, 7.0, 8.0], &[2, 2]);
    let grad_fn = MatmulBackward {
        x: x.clone(),
        y: y.clone(),
    };
    let grad_out = Tensor::new(&[1.0, 0.0, 0.0, 1.0], &[2, 2]);
    let grads = grad_fn.backward(&grad_out);

    assert_eq!(grads.len(), 2);
    assert_eq!(grads[0].shape(), &[2, 2]); // grad_x
    assert_eq!(grads[1].shape(), &[2, 2]); // grad_y
    assert_eq!(grad_fn.name(), "MatmulBackward");
}

#[test]
fn test_matmul_backward_non_square() {
    // Test with non-square matrices
    let x = Tensor::new(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
    let y = Tensor::new(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[3, 2]);
    let grad_fn = MatmulBackward {
        x: x.clone(),
        y: y.clone(),
    };
    // grad_out has shape of result [2, 2]
    let grad_out = Tensor::new(&[1.0, 1.0, 1.0, 1.0], &[2, 2]);
    let grads = grad_fn.backward(&grad_out);

    assert_eq!(grads.len(), 2);
    assert_eq!(grads[0].shape(), &[2, 3]); // Same as x
    assert_eq!(grads[1].shape(), &[3, 2]); // Same as y
}

#[test]
fn test_pow_backward_fractional_exponent() {
    // Test pow with fractional exponent (sqrt case)
    let x = Tensor::from_slice(&[4.0, 9.0, 16.0]);
    let grad_fn = PowBackward { x, n: 0.5 };
    let grad_out = Tensor::from_slice(&[1.0, 1.0, 1.0]);
    let grads = grad_fn.backward(&grad_out);

    // grad = 0.5 * x^(-0.5) = 0.5 / sqrt(x)
    assert!((grads[0].data()[0] - 0.25).abs() < 1e-5); // 0.5/sqrt(4) = 0.25
    assert!((grads[0].data()[1] - (1.0 / 6.0)).abs() < 1e-5); // 0.5/sqrt(9) = 1/6
    assert!((grads[0].data()[2] - 0.125).abs() < 1e-5); // 0.5/sqrt(16) = 0.125
}

#[test]
fn test_pow_backward_name() {
    let grad_fn = PowBackward {
        x: Tensor::from_slice(&[1.0]),
        n: 2.0,
    };
    assert_eq!(grad_fn.name(), "PowBackward");
}

#[test]
fn test_softmax_backward_multi_batch() {
    // Test with multiple batches
    let output = Tensor::new(&[0.3, 0.7, 0.6, 0.4], &[2, 2]);
    let grad_fn = SoftmaxBackward { output };
    let grad_out = Tensor::new(&[1.0, 0.0, 0.0, 1.0], &[2, 2]);
    let grads = grad_fn.backward(&grad_out);

    assert_eq!(grads.len(), 1);
    assert_eq!(grads[0].shape(), &[2, 2]);
}

#[test]
fn test_cross_entropy_backward_multi_batch() {
    // Test with multiple batches
    let softmax_output = Tensor::new(&[0.7, 0.2, 0.1, 0.1, 0.3, 0.6], &[2, 3]);
    let targets = vec![0_usize, 2_usize];
    let grad_fn = CrossEntropyBackward {
        softmax_output,
        targets,
        reduction: crate::nn::loss::Reduction::Mean,
    };
    let grad_out = Tensor::from_slice(&[1.0]);
    let grads = grad_fn.backward(&grad_out);

    assert_eq!(grads.len(), 1);
    assert_eq!(grads[0].shape(), &[2, 3]);
    // Check that target positions have (softmax - 1) applied
}

#[test]
fn test_all_backward_names() {
    // Ensure all backward functions have unique, descriptive names
    let names = vec![
        NegBackward.name(),
        ExpBackward {
            output: Tensor::from_slice(&[1.0]),
        }
        .name(),
        LogBackward {
            x: Tensor::from_slice(&[1.0]),
        }
        .name(),
        SqrtBackward {
            output: Tensor::from_slice(&[1.0]),
        }
        .name(),
        SumBackward {
            input_shape: vec![1],
        }
        .name(),
        MeanBackward {
            input_shape: vec![1],
        }
        .name(),
        ReluBackward {
            x: Tensor::from_slice(&[1.0]),
        }
        .name(),
        LeakyReluBackward {
            x: Tensor::from_slice(&[1.0]),
            negative_slope: 0.01,
        }
        .name(),
        GeluBackward {
            x: Tensor::from_slice(&[1.0]),
        }
        .name(),
        crate::autograd::grad_fn::GeluExactBackward {
            local_grad: vec![1.0],
        }
        .name(),
        SoftmaxBackward {
            output: Tensor::from_slice(&[1.0]),
        }
        .name(),
        CrossEntropyBackward {
            softmax_output: Tensor::from_slice(&[1.0]),
            targets: vec![0],
            reduction: crate::nn::loss::Reduction::Mean,
        }
        .name(),
        SigmoidBackward {
            output: Tensor::from_slice(&[1.0]),
        }
        .name(),
        TanhBackward {
            output: Tensor::from_slice(&[1.0]),
        }
        .name(),
        TransposeBackward.name(),
        ViewBackward {
            input_shape: vec![1],
        }
        .name(),
        BroadcastAddBackward {
            x_shape: vec![1],
            y_shape: vec![1],
        }
        .name(),
        // Phase 01 SetFit primitives — a backward struct that is not
        // registered here is one nobody notices going missing.
        MaskedMeanPoolBackward {
            mask: vec![1],
            batch: 1,
            seq: 1,
            hidden: 1,
        }
        .name(),
        crate::autograd::grad_fn::L2NormalizeRowsBackward {
            output: Tensor::new(&[1.0], &[1, 1]),
            norms: vec![1.0],
            eps: 1e-12,
            batch: 1,
            hidden: 1,
        }
        .name(),
        crate::autograd::grad_fn::CosineSimilarityBackward {
            a: Tensor::new(&[1.0], &[1, 1]),
            b: Tensor::new(&[1.0], &[1, 1]),
            similarity: Tensor::new(&[1.0], &[1]),
            norms_a: vec![1.0],
            norms_b: vec![1.0],
            eps: 1e-12,
            batch: 1,
            hidden: 1,
        }
        .name(),
        crate::autograd::grad_fn::MseBackward {
            pred: Tensor::new(&[1.0], &[1]),
            target: vec![0.0],
        }
        .name(),
    ];

    assert!(
        names.contains(&"MaskedMeanPoolBackward"),
        "MaskedMeanPoolBackward must be registered in test_all_backward_names"
    );
    assert!(
        names.contains(&"L2NormalizeRowsBackward"),
        "L2NormalizeRowsBackward must be registered in test_all_backward_names"
    );
    assert!(
        names.contains(&"CosineSimilarityBackward"),
        "CosineSimilarityBackward must be registered in test_all_backward_names"
    );
    assert!(
        names.contains(&"MseBackward"),
        "MseBackward must be registered in test_all_backward_names"
    );

    // All names should be unique
    let unique: std::collections::HashSet<_> = names.iter().collect();
    assert_eq!(
        unique.len(),
        names.len(),
        "All backward names should be unique"
    );

    // All names should end with "Backward"
    for name in &names {
        assert!(
            name.ends_with("Backward"),
            "Name {} should end with 'Backward'",
            name
        );
    }
}

#[test]
fn test_matmul_t_backward_matches_transpose_plus_matmul_and_mlp_speedup() {
    use crate::autograd::{clear_graph, get_grad};
    use crate::nn::{Linear, Module};
    use std::time::Instant;

    fn make_tensor(shape: &[usize], seed: u64) -> Tensor {
        let n: usize = shape.iter().product();
        let mut s = seed | 1;
        let data: Vec<f32> = (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                ((s >> 40) as f32 / ((1u32 << 24) as f32)) * 0.4 - 0.2
            })
            .collect();
        Tensor::from_vec(data, shape)
    }

    // 1. Exact numerical equivalence: 2-layer MLP via fused Linear (matmul_t) vs unfused transpose+matmul
    let (batch, d_in, d_hid, d_out) = (64usize, 32usize, 64usize, 16usize);
    let x_data = make_tensor(&[batch, d_in], 11);
    let y_data = make_tensor(&[batch, d_out], 22);
    let w1_data = make_tensor(&[d_hid, d_in], 33);
    let b1_data = make_tensor(&[d_hid], 44);
    let w2_data = make_tensor(&[d_out, d_hid], 55);
    let b2_data = make_tensor(&[d_out], 66);

    // Reference unfused path (explicit transpose + matmul)
    clear_graph();
    let rx = x_data.clone().requires_grad();
    let rw1 = w1_data.clone().requires_grad();
    let rb1 = b1_data.clone().requires_grad();
    let rw2 = w2_data.clone().requires_grad();
    let rb2 = b2_data.clone().requires_grad();
    let rh = rx.matmul(&rw1.transpose()).broadcast_add(&rb1).relu();
    let rpred = rh.matmul(&rw2.transpose()).broadcast_add(&rb2);
    let rdiff = rpred.sub(&y_data);
    let rloss = rdiff.mul(&rdiff).mean();
    rloss.backward();
    let ref_loss = rloss.data()[0];
    let ref_gw1 = get_grad(rw1.id()).expect("ref gw1").data().to_vec();
    let ref_gb1 = get_grad(rb1.id()).expect("ref gb1").data().to_vec();
    let ref_gw2 = get_grad(rw2.id()).expect("ref gw2").data().to_vec();
    let ref_gb2 = get_grad(rb2.id()).expect("ref gb2").data().to_vec();

    // Fused Linear path (uses matmul_t + MatmulTBackward)
    let mut l1 = Linear::new(d_in, d_hid);
    l1.set_weight(w1_data.clone().requires_grad());
    l1.set_bias(b1_data.clone().requires_grad());
    let mut l2 = Linear::new(d_hid, d_out);
    l2.set_weight(w2_data.clone().requires_grad());
    l2.set_bias(b2_data.clone().requires_grad());

    clear_graph();
    let fx = x_data.clone().requires_grad();
    let fh = l1.forward(&fx).relu();
    let fpred = l2.forward(&fh);
    let fdiff = fpred.sub(&y_data);
    let floss = fdiff.mul(&fdiff).mean();
    floss.backward();
    let fused_loss = floss.data()[0];
    let fused_gw1 = get_grad(l1.weight().id())
        .expect("fused gw1")
        .data()
        .to_vec();
    let fused_gb1 = get_grad(l1.bias().expect("b1").id())
        .expect("fused gb1")
        .data()
        .to_vec();
    let fused_gw2 = get_grad(l2.weight().id())
        .expect("fused gw2")
        .data()
        .to_vec();
    let fused_gb2 = get_grad(l2.bias().expect("b2").id())
        .expect("fused gb2")
        .data()
        .to_vec();

    let max_diff = |a: &[f32], b: &[f32]| -> f32 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    };
    assert!(
        (fused_loss - ref_loss).abs() < 1e-5,
        "loss mismatch: {fused_loss} vs {ref_loss}"
    );
    let d_gw1 = max_diff(&fused_gw1, &ref_gw1);
    let d_gb1 = max_diff(&fused_gb1, &ref_gb1);
    let d_gw2 = max_diff(&fused_gw2, &ref_gw2);
    let d_gb2 = max_diff(&fused_gb2, &ref_gb2);
    assert!(d_gw1 < 1e-5, "gw1 max diff {d_gw1}");
    assert!(d_gb1 < 1e-5, "gb1 max diff {d_gb1}");
    assert!(d_gw2 < 1e-5, "gw2 max diff {d_gw2}");
    assert!(d_gb2 < 1e-5, "gb2 max diff {d_gb2}");

    // 2. Release-mode timing comparison over 50 forward+backward steps (64x32->64->16 MLP)
    let steps = 50usize;
    let t0 = Instant::now();
    for _ in 0..steps {
        clear_graph();
        let h = rx.matmul(&rw1.transpose()).broadcast_add(&rb1).relu();
        let pred = h.matmul(&rw2.transpose()).broadcast_add(&rb2);
        let diff = pred.sub(&y_data);
        diff.mul(&diff).mean().backward();
    }
    let unfused_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let t1 = Instant::now();
    for _ in 0..steps {
        clear_graph();
        let h = l1.forward(&fx).relu();
        let pred = l2.forward(&h);
        let diff = pred.sub(&y_data);
        diff.mul(&diff).mean().backward();
    }
    let fused_ms = t1.elapsed().as_secs_f64() * 1000.0;

    eprintln!(
            "[MLP 64x32->64->16 x50 steps] unfused={unfused_ms:.3}ms fused_blis={fused_ms:.3}ms speedup={:.2}x max_grad_diff={:.2e}",
            unfused_ms / fused_ms.max(1e-9),
            d_gw1.max(d_gb1).max(d_gw2).max(d_gb2)
        );
}
