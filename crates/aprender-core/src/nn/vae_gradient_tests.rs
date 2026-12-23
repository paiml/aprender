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
