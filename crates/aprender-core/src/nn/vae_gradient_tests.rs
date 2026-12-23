use super::vae_conditional::*;
use super::*;

/// Training mode must pass the gradient through the sampling step to the encoder.
#[test]
fn reparameterize_gradient_matches_central_difference_and_reaches_encoder() {
    use crate::autograd::{clear_graph, get_grad};
    use crate::nn::Module;

    clear_graph();
    let mu = Tensor::from_slice(&[0.3, -0.5]).requires_grad();
    let log_var = Tensor::from_slice(&[0.2, -0.4]).requires_grad();
    let eps = Tensor::from_slice(&[1.5, -0.7]);
    let value = |m: &[f32], l: &[f32]| -> f32 {
        let z = add_mul(
            &Tensor::from_slice(m),
            &exp_half(&Tensor::from_slice(l)),
            &eps,
        );
        z.data().iter().map(|v| v * v).sum()
    };
    let z = add_mul(&mu, &exp_half(&log_var), &eps);
    z.mul(&z).sum().backward();
    for (param, is_mu) in [(&mu, true), (&log_var, false)] {
        let grad = get_grad(param.id()).expect("gradient through sampling");
        for i in 0..2 {
            let mut up = param.data().to_vec();
            let mut down = up.clone();
            up[i] += 1e-2;
            down[i] -= 1e-2;
            let diff = if is_mu {
                value(&up, log_var.data()) - value(&down, log_var.data())
            } else {
                value(mu.data(), &up) - value(mu.data(), &down)
            };
            let want = diff / 2e-2;
            assert!(
                (grad.data()[i] - want).abs() < 1e-2,
                "{} vs {want}",
                grad.data()[i]
            );
        }
    }

    let x = Tensor::from_slice(&[0.5, -1.0, 2.0, 1.0]).view(&[1, 4]);
    let mut vae = VAE::new(4, vec![8], 2);
    clear_graph();
    vae.forward_vae(&x).reconstruction.sum().backward();
    for (i, p) in vae.parameters_mut().into_iter().enumerate() {
        let grad = get_grad(p.id()).unwrap_or_else(|| panic!("VAE parameter {i} has no gradient"));
        assert!(grad.data().iter().all(|g| g.is_finite()), "VAE {i}");
    }
}

/// The class column is appended by a recorded step, so the conditional VAE
/// passes the gradient through `z` to its encoder, as the plain VAE does.
#[test]
fn cvae_decoder_gradient_matches_central_difference_and_reaches_encoder() {
    use crate::autograd::{clear_graph, get_grad};
    use crate::nn::{Linear, Module};

    let mut cvae = ConditionalVAE::new(3, 2, vec![8], 2);
    cvae.decoder_layers = vec![Linear::with_seed(4, 8, Some(1))];
    cvae.output_layer = Linear::with_seed(8, 3, Some(2));
    let start = [0.3_f32, -0.5, 0.8, 0.1];
    let value = |d: &[f32]| -> f32 { cvae.decode(&Tensor::new(d, &[2, 2]), 1).data().iter().sum() };
    clear_graph();
    let z = Tensor::new(&start, &[2, 2]).requires_grad();
    cvae.decode(&z, 1).sum().backward();
    let grad = get_grad(z.id()).expect("gradient on z");
    for i in 0..4 {
        let (mut up, mut down) = (start, start);
        up[i] += 1e-3;
        down[i] -= 1e-3;
        let want = (value(&up) - value(&down)) / 2e-3;
        assert!(
            (grad.data()[i] - want).abs() < 1e-2,
            "{} vs {want}",
            grad.data()[i]
        );
    }

    clear_graph();
    let x = Tensor::from_slice(&[0.5, -1.0, 2.0]).view(&[1, 3]);
    cvae.forward_cvae(&x, 0).reconstruction.sum().backward();
    for (name, layer) in [("mu", &mut cvae.fc_mu), ("log_var", &mut cvae.fc_log_var)] {
        for p in layer.parameters_mut() {
            assert!(get_grad(p.id()).is_some(), "fc_{name} has no gradient");
        }
    }
}

fn assert_refuses_class_label(label: usize, num_classes: usize, f: impl FnOnce()) {
    crate::autograd::clear_graph();
    let err = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f))
        .expect_err("out-of-range class_label must panic");
    let msg = err
        .downcast_ref::<String>()
        .map(String::as_str)
        .or_else(|| err.downcast_ref::<&str>().copied())
        .expect("panic payload must be a string");
    assert!(
        msg.contains(&label.to_string()) && msg.contains(&num_classes.to_string()),
        "panic message must name label {label} and num_classes {num_classes}, got: {msg}"
    );
    assert_eq!(
        crate::autograd::graph_tape_len(),
        0,
        "refusal must happen before recording any computation"
    );
}

/// Out-of-range class labels must be refused with a message naming the label
/// and `num_classes` before any computation, for 0, 1, and multi-row batches,
/// across every `ConditionalVAE` entry point (in both debug and release).
#[test]
fn cvae_refuses_out_of_range_class_label_before_compute() {
    let cvae = ConditionalVAE::new(4, 3, vec![6], 2);

    for bad_label in [3_usize, 5] {
        for batch in [0_usize, 1, 2] {
            let x = Tensor::new(&vec![0.5; batch * 4], &[batch, 4]);
            let z = Tensor::new(&vec![0.5; batch * 2], &[batch, 2]);
            assert_refuses_class_label(bad_label, 3, || {
                let _ = concat_one_hot(&x, bad_label, 3);
            });
            assert_refuses_class_label(bad_label, 3, || {
                let _ = cvae.encode(&x, bad_label);
            });
            assert_refuses_class_label(bad_label, 3, || {
                let _ = cvae.decode(&z, bad_label);
            });
            assert_refuses_class_label(bad_label, 3, || {
                let _ = cvae.forward_cvae(&x, bad_label);
            });
            assert_refuses_class_label(bad_label, 3, || {
                let _ = cvae.sample(batch, bad_label);
            });
        }
    }

    // Zero classes: even label 0 must be refused on 0-row and 1-row inputs.
    let zero_cls = ConditionalVAE::new(4, 0, vec![], 2);
    for batch in [0_usize, 1] {
        let x = Tensor::new(&vec![0.5; batch * 4], &[batch, 4]);
        let z = Tensor::new(&vec![0.5; batch * 2], &[batch, 2]);
        assert_refuses_class_label(0, 0, || {
            let _ = zero_cls.encode(&x, 0);
        });
        assert_refuses_class_label(0, 0, || {
            let _ = zero_cls.decode(&z, 0);
        });
        assert_refuses_class_label(0, 0, || {
            let _ = zero_cls.forward_cvae(&x, 0);
        });
        assert_refuses_class_label(0, 0, || {
            let _ = zero_cls.sample(batch, 0);
        });
    }
}

/// Zero-row batches must not panic in debug or release builds for either `VAE`
/// or `ConditionalVAE` (both with and without hidden layers).
#[test]
fn vae_and_cvae_accept_zero_row_batches() {
    let empty_x = Tensor::new(&[], &[0, 4]);
    let empty_z = Tensor::new(&[], &[0, 2]);

    for hidden in [vec![], vec![8]] {
        let vae = VAE::new(4, hidden.clone(), 2);
        let z = vae.reparameterize(&empty_z, &empty_z);
        assert_eq!(z.shape(), &[0, 2]);
        assert!(z.data().is_empty());

        let vae_out = vae.forward_vae(&empty_x);
        assert_eq!(vae_out.reconstruction.shape(), &[0, 4]);
        assert_eq!(vae_out.mu.shape(), &[0, 2]);
        assert_eq!(vae_out.log_var.shape(), &[0, 2]);
        assert_eq!(vae_out.z.shape(), &[0, 2]);

        let cvae = ConditionalVAE::new(4, 2, hidden, 2);
        let cvae_out = cvae.forward_cvae(&empty_x, 0);
        assert_eq!(cvae_out.reconstruction.shape(), &[0, 4]);
        assert_eq!(cvae_out.mu.shape(), &[0, 2]);
        assert_eq!(cvae_out.log_var.shape(), &[0, 2]);
        assert_eq!(cvae_out.z.shape(), &[0, 2]);

        let samples = cvae.sample(0, 1);
        assert_eq!(samples.shape(), &[0, 4]);
        assert!(samples.data().is_empty());
    }
}
