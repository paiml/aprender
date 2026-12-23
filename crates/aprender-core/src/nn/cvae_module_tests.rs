use crate::autograd::{clear_graph, get_grad, Tensor};
use crate::nn::loss::MSELoss;
use crate::nn::optim::SGD;
use crate::nn::vae::ConditionalVAE;
use crate::nn::Module;

fn eval_cvae_mse(cvae: &ConditionalVAE, x: &Tensor, target: &Tensor, class_label: usize) -> f32 {
    clear_graph();
    let out = cvae.forward_cvae(x, class_label);
    MSELoss::new().forward(&out.reconstruction, target).item()
}

/// Train `ConditionalVAE` strictly from outside `nn::vae` using only public
/// paths and the `Module` trait, verifying central-difference gradients and
/// that an optimizer step updates both an encoder weight and a decoder weight.
#[test]
fn conditional_vae_trains_encoder_and_decoder_through_public_module_api() {
    // Hidden-layer parameter count check via Module::parameters.
    let with_hidden = ConditionalVAE::new(3, 2, vec![5], 2);
    assert_eq!(with_hidden.parameters().len(), 10);

    // No-hidden CVAE: params are [fc_mu.w (2x5), fc_mu.b (2), fc_log_var.w (2x5),
    // fc_log_var.b (2), output_layer.w (3x4), output_layer.b (3)].
    let mut cvae = ConditionalVAE::new(3, 2, vec![], 2);
    assert!(cvae.training());
    assert_eq!(cvae.parameters().len(), 6);
    assert_eq!(cvae.parameters()[0].shape(), &[2, 5]);
    assert_eq!(cvae.parameters()[4].shape(), &[3, 4]);

    let x = Tensor::new(&[0.5, -1.0, 0.8, -0.3, 0.7, 0.4], &[2, 3]);
    let target = Tensor::new(&[1.0, -0.5, 0.2, -0.8, 0.3, -0.4], &[2, 3]);

    // eval() switches training off so reparameterize is deterministic (z == mu),
    // allowing exact central-difference verification on encoder & decoder weights.
    cvae.eval();
    assert!(!cvae.training());
    let eval_out = cvae.forward_cvae(&x, 1);
    assert_eq!(eval_out.z.data(), eval_out.mu.data());

    let enc_id = cvae.parameters()[0].id();
    let dec_id = cvae.parameters()[4].id();

    clear_graph();
    let out = cvae.forward_cvae(&x, 1);
    let loss = MSELoss::new().forward(&out.reconstruction, &target);
    loss.backward();
    let enc_grad = get_grad(enc_id).expect("encoder weight gradient in eval mode");
    let dec_grad = get_grad(dec_id).expect("decoder weight gradient in eval mode");

    let eps = 1e-3_f32;
    for (param_idx, grad_val, name) in [
        (0_usize, enc_grad.data()[0], "encoder weight"),
        (4_usize, dec_grad.data()[0], "decoder weight"),
    ] {
        let orig = cvae.parameters()[param_idx].data()[0];
        cvae.parameters_mut()[param_idx].data_mut()[0] = orig + eps;
        let plus = eval_cvae_mse(&cvae, &x, &target, 1);
        cvae.parameters_mut()[param_idx].data_mut()[0] = orig - eps;
        let minus = eval_cvae_mse(&cvae, &x, &target, 1);
        cvae.parameters_mut()[param_idx].data_mut()[0] = orig;

        let fd = (plus - minus) / (2.0 * eps);
        assert!(
            (grad_val - fd).abs() < 1e-2,
            "{name} analytic={grad_val} vs central_diff={fd}"
        );
    }

    // Switch back to training mode and run an optimizer step through public APIs.
    cvae.train();
    assert!(cvae.training());
    let enc_before = cvae.parameters()[0].data().to_vec();
    let dec_before = cvae.parameters()[4].data().to_vec();

    let mut sgd = SGD::new(cvae.parameters_mut(), 0.1);
    clear_graph();
    let out = cvae.forward_cvae(&x, 1);
    let loss = MSELoss::new().forward(&out.reconstruction, &target);
    loss.backward();
    let mut params = cvae.parameters_mut();
    sgd.step_with_params(&mut params);

    assert_ne!(
        cvae.parameters()[0].data(),
        enc_before.as_slice(),
        "encoder weight must change after training step"
    );
    assert_ne!(
        cvae.parameters()[4].data(),
        dec_before.as_slice(),
        "decoder weight must change after training step"
    );

    cvae.zero_grad();
    for p in cvae.parameters() {
        assert!(get_grad(p.id()).is_none(), "zero_grad must clear all grads");
    }
}

#[test]
#[should_panic(expected = "forward_cvae")]
fn conditional_vae_module_forward_panics_honestly() {
    let cvae = ConditionalVAE::new(3, 2, vec![4], 2);
    let x = Tensor::ones(&[1, 3]);
    let _ = cvae.forward(&x);
}
