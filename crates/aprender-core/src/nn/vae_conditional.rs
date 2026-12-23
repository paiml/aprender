use std::sync::Arc;

#[allow(clippy::wildcard_imports)]
use super::*;
use crate::autograd::{is_grad_enabled, with_graph, GradFn};

impl ConditionalVAE {
    /// Create a new CVAE.
    ///
    /// # Arguments
    ///
    /// * `input_dim` - Dimension of input data
    /// * `num_classes` - Number of classes for conditioning
    /// * `hidden_dims` - Dimensions of hidden layers
    /// * `latent_dim` - Dimension of latent space
    #[must_use]
    pub fn new(
        input_dim: usize,
        num_classes: usize,
        hidden_dims: Vec<usize>,
        latent_dim: usize,
    ) -> Self {
        // Build encoder (input + class -> hidden)
        let mut encoder_layers = Vec::new();
        let mut prev_dim = input_dim + num_classes;

        for &hidden_dim in &hidden_dims {
            encoder_layers.push(Linear::new(prev_dim, hidden_dim));
            prev_dim = hidden_dim;
        }

        let last_hidden = *hidden_dims.last().unwrap_or(&(input_dim + num_classes));
        let fc_mu = Linear::new(last_hidden, latent_dim);
        let fc_log_var = Linear::new(last_hidden, latent_dim);

        // Build decoder (latent + class -> hidden -> output)
        let mut decoder_layers = Vec::new();
        prev_dim = latent_dim + num_classes;

        for &hidden_dim in hidden_dims.iter().rev() {
            decoder_layers.push(Linear::new(prev_dim, hidden_dim));
            prev_dim = hidden_dim;
        }

        let output_layer = Linear::new(prev_dim, input_dim);

        Self {
            encoder_layers,
            encoder_activation: ReLU::new(),
            fc_mu,
            fc_log_var,
            decoder_layers,
            decoder_activation: ReLU::new(),
            output_layer,
            input_dim,
            latent_dim,
            num_classes,
            hidden_dims,
            training: true,
        }
    }

    /// Encode with class label.
    #[must_use]
    pub fn encode(&self, x: &Tensor, class_label: usize) -> (Tensor, Tensor) {
        let x_cond = concat_one_hot(x, class_label, self.num_classes);

        let mut h = x_cond;
        for layer in &self.encoder_layers {
            h = layer.forward(&h);
            h = self.encoder_activation.forward(&h);
        }

        let mu = self.fc_mu.forward(&h);
        let log_var = self.fc_log_var.forward(&h);

        (mu, log_var)
    }

    /// Decode with class label.
    #[must_use]
    pub fn decode(&self, z: &Tensor, class_label: usize) -> Tensor {
        let z_cond = concat_one_hot(z, class_label, self.num_classes);

        let mut h = z_cond;
        for layer in &self.decoder_layers {
            h = layer.forward(&h);
            h = self.decoder_activation.forward(&h);
        }

        self.output_layer.forward(&h)
    }

    /// Reparameterization trick.
    fn reparameterize(&self, mu: &Tensor, log_var: &Tensor) -> Tensor {
        if !self.training {
            return mu.clone();
        }
        let epsilon = sample_standard_normal(mu.shape());
        let std = exp_half(log_var);
        add_mul(mu, &std, &epsilon)
    }

    /// Full forward pass.
    #[must_use]
    pub fn forward_cvae(&self, x: &Tensor, class_label: usize) -> VAEOutput {
        let (mu, log_var) = self.encode(x, class_label);
        let z = self.reparameterize(&mu, &log_var);
        let reconstruction = self.decode(&z, class_label);

        VAEOutput {
            reconstruction,
            mu,
            log_var,
            z,
        }
    }

    /// Sample with class label.
    #[must_use]
    pub fn sample(&self, num_samples: usize, class_label: usize) -> Tensor {
        check_class_label(class_label, self.num_classes);
        let z = sample_standard_normal(&[num_samples, self.latent_dim]);
        self.decode(&z, class_label)
    }

    /// Get number of classes.
    #[must_use]
    pub fn num_classes(&self) -> usize {
        self.num_classes
    }

    /// Get latent dimension.
    #[must_use]
    pub fn latent_dim(&self) -> usize {
        self.latent_dim
    }

    /// Get input dimension.
    #[must_use]
    pub fn input_dim(&self) -> usize {
        self.input_dim
    }
}

impl Module for ConditionalVAE {
    /// Always panics because a conditional VAE requires a class label.
    ///
    /// Call [`ConditionalVAE::forward_cvae`] (or [`ConditionalVAE::encode`] and
    /// [`ConditionalVAE::decode`]) with an explicit `class_label` instead. This
    /// implementation exists so callers can access parameters, zero gradients,
    /// and switch `train()` / `eval()` mode through [`Module`].
    fn forward(&self, _input: &Tensor) -> Tensor {
        panic!(
            "ConditionalVAE::forward requires a class label; \
             use ConditionalVAE::forward_cvae(input, class_label) instead"
        );
    }

    fn parameters(&self) -> Vec<&Tensor> {
        let mut params = Vec::new();

        for layer in &self.encoder_layers {
            params.extend(layer.parameters());
        }
        params.extend(self.fc_mu.parameters());
        params.extend(self.fc_log_var.parameters());

        for layer in &self.decoder_layers {
            params.extend(layer.parameters());
        }
        params.extend(self.output_layer.parameters());

        params
    }

    fn parameters_mut(&mut self) -> Vec<&mut Tensor> {
        let mut params = Vec::new();

        for layer in &mut self.encoder_layers {
            params.extend(layer.parameters_mut());
        }
        params.extend(self.fc_mu.parameters_mut());
        params.extend(self.fc_log_var.parameters_mut());

        for layer in &mut self.decoder_layers {
            params.extend(layer.parameters_mut());
        }
        params.extend(self.output_layer.parameters_mut());

        params
    }

    fn train(&mut self) {
        self.training = true;
    }

    fn eval(&mut self) {
        self.training = false;
    }

    fn training(&self) -> bool {
        self.training
    }
}

impl std::fmt::Debug for ConditionalVAE {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ConditionalVAE")
            .field("input_dim", &self.input_dim)
            .field("latent_dim", &self.latent_dim)
            .field("num_classes", &self.num_classes)
            .field("hidden_dims", &self.hidden_dims)
            .finish_non_exhaustive()
    }
}

// ============================================================================
// Helper Functions
// ============================================================================

/// Sample from standard normal distribution N(0, I).
pub(super) fn sample_standard_normal(shape: &[usize]) -> Tensor {
    use rand::Rng;
    let mut rng = rand::rng();

    let size: usize = shape.iter().product();
    let data: Vec<f32> = (0..size)
        .map(|_| {
            // Box-Muller transform for normal distribution
            let u1: f32 = rng.random::<f32>().max(1e-10);
            let u2: f32 = rng.random();
            (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
        })
        .collect();

    Tensor::from_vec(data, shape)
}

/// Compute exp(0.5 * x) for standard deviation from log variance.
pub(super) fn exp_half(log_var: &Tensor) -> Tensor {
    log_var.mul_scalar(0.5).exp()
}

/// Compute a + b * c element-wise.
pub(super) fn add_mul(a: &Tensor, b: &Tensor, c: &Tensor) -> Tensor {
    // Recorded operations, so the gradient reaches the encoder.
    a.add(&b.mul(c))
}

/// MSE loss between reconstruction and target.
pub(super) fn mse_loss(pred: &Tensor, target: &Tensor) -> f32 {
    let sum_sq: f32 = pred
        .data()
        .iter()
        .zip(target.data().iter())
        .map(|(&p, &t)| (p - t).powi(2))
        .sum();
    sum_sq / pred.data().len() as f32
}

/// KL divergence loss for VAE: -0.5 * sum(1 + `log_var` - mu^2 - `exp(log_var)`).
pub(super) fn kl_divergence_loss(mu: &Tensor, log_var: &Tensor) -> f32 {
    let kl: f32 = mu
        .data()
        .iter()
        .zip(log_var.data().iter())
        .map(|(&m, &lv)| -0.5 * (1.0 + lv - m * m - lv.exp()))
        .sum();
    kl / mu.shape()[0] as f32 // Average over batch
}

/// Linear interpolation between two tensors.
pub(super) fn lerp(a: &Tensor, b: &Tensor, alpha: f32) -> Tensor {
    let data: Vec<f32> = a
        .data()
        .iter()
        .zip(b.data().iter())
        .map(|(&ai, &bi)| (1.0 - alpha) * ai + alpha * bi)
        .collect();
    Tensor::from_vec(data, a.shape())
}

/// Backward pass for `concat_one_hot`: drop the constant one-hot class columns.
struct ConcatOneHotBackward {
    batch_size: usize,
    input_dim: usize,
    num_classes: usize,
}

impl GradFn for ConcatOneHotBackward {
    fn backward(&self, grad_output: &Tensor) -> Vec<Tensor> {
        let out_dim = self.input_dim + self.num_classes;
        let grad_out = grad_output.data();
        let mut grad_x = vec![0.0; self.batch_size * self.input_dim];

        for b in 0..self.batch_size {
            let src = b * out_dim;
            let dst = b * self.input_dim;
            grad_x[dst..dst + self.input_dim].copy_from_slice(&grad_out[src..src + self.input_dim]);
        }

        vec![Tensor::from_vec(grad_x, &[self.batch_size, self.input_dim])]
    }

    fn name(&self) -> &'static str {
        "ConcatOneHotBackward"
    }
}

fn check_class_label(class_label: usize, num_classes: usize) {
    assert!(
        class_label < num_classes,
        "class_label {class_label} out of range for num_classes {num_classes}"
    );
}

/// Concatenate one-hot encoding of class label to tensor.
pub(super) fn concat_one_hot(x: &Tensor, class_label: usize, num_classes: usize) -> Tensor {
    check_class_label(class_label, num_classes);
    let batch_size = x.shape()[0];
    let input_dim = x.shape()[1];

    let mut data = vec![0.0; batch_size * (input_dim + num_classes)];

    for b in 0..batch_size {
        // Copy original data
        for i in 0..input_dim {
            data[b * (input_dim + num_classes) + i] = x.data()[b * input_dim + i];
        }
        // Add one-hot encoding
        data[b * (input_dim + num_classes) + input_dim + class_label] = 1.0;
    }

    let mut result = Tensor::from_vec(data, &[batch_size, input_dim + num_classes]);

    if is_grad_enabled() && x.requires_grad_enabled() {
        result.requires_grad_(true);
        let grad_fn = Arc::new(ConcatOneHotBackward {
            batch_size,
            input_dim,
            num_classes,
        });
        result.set_grad_fn(grad_fn.clone());

        with_graph(|graph| {
            graph.register_tensor(x.clone());
            graph.record(result.id(), grad_fn, vec![x.id()]);
        });
    }

    result
}
