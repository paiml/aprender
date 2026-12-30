//! Fully connected (linear) layer.
//!
//! Implements the transformation y = xW^T + b.
//!
//! # References
//!
//! - Glorot, X., & Bengio, Y. (2010). Understanding the difficulty of training
//!   deep feedforward neural networks. AISTATS.

use super::init::{uniform, xavier_uniform, zeros};
use super::module::Module;
use crate::autograd::Tensor;

/// Fully connected layer: y = xW^T + b
///
/// Applies a linear transformation to the incoming data.
/// Weight initialization follows Xavier/Glorot (Glorot & Bengio, 2010).
///
/// # Shape
///
/// - Input: `(*, in_features)` where `*` means any number of batch dimensions
/// - Output: `(*, out_features)`
///
/// # Example
///
/// ```ignore
/// use aprender::nn::{Module, Linear};
/// use aprender::autograd::Tensor;
///
/// let layer = Linear::new(20, 30);  // 20 inputs, 30 outputs
/// let x = Tensor::randn(&[128, 20]);  // batch of 128
/// let output = layer.forward(&x);     // [128, 30]
///
/// assert_eq!(output.shape(), &[128, 30]);
/// ```
pub struct Linear {
    /// Weight matrix, shape: [`out_features`, `in_features`]
    weight: Tensor,

    /// Cached transposed weight [`in_features`, `out_features`] for fast forward
    /// Computed once when weight is set, avoids transpose overhead every forward.
    weight_t: Option<Tensor>,

    /// Bias vector, shape: [`out_features`], or None if bias=false
    bias: Option<Tensor>,

    /// Number of input features
    in_features: usize,

    /// Number of output features
    out_features: usize,
}

impl Linear {
    /// Create a new Linear layer with Xavier initialization.
    ///
    /// # Arguments
    ///
    /// * `in_features` - Number of input features
    /// * `out_features` - Number of output features
    ///
    /// # Example
    ///
    /// ```ignore
    /// let layer = Linear::new(784, 256);
    /// ```
    #[must_use]
    pub fn new(in_features: usize, out_features: usize) -> Self {
        Self::with_seed(in_features, out_features, None)
    }

    /// Create a Linear layer with a specific random seed.
    #[must_use]
    pub fn with_seed(in_features: usize, out_features: usize, seed: Option<u64>) -> Self {
        let weight = xavier_uniform(
            &[out_features, in_features],
            in_features,
            out_features,
            seed,
        )
        .requires_grad();
        let weight_t = Some(weight.transpose());

        // Bias init matches PyTorch `torch.nn.Linear.reset_parameters`:
        // bias ~ U(-bound, +bound) where bound = 1/sqrt(fan_in), fan_in = in_features.
        // (PMAT-878: was previously `zeros()`, which diverges from PyTorch.)
        // A distinct-but-deterministic seed (`seed + 1`) keeps the bias stream
        // reproducible while decorrelated from the weight stream.
        let bias = if in_features == 0 {
            // Degenerate fan_in: bound = 1/sqrt(0) is undefined; fall back to zeros
            // (avoids an empty `U(0, 0)` range, which would panic).
            zeros(&[out_features]).requires_grad()
        } else {
            let bound = 1.0 / (in_features as f32).sqrt();
            uniform(
                &[out_features],
                -bound,
                bound,
                seed.map(|s| s.wrapping_add(1)),
            )
            .requires_grad()
        };

        Self {
            weight,
            weight_t,
            bias: Some(bias),
            in_features,
            out_features,
        }
    }

    /// Create a Linear layer without bias.
    ///
    /// Useful when followed by `BatchNorm` which has its own bias.
    #[must_use]
    pub fn without_bias(in_features: usize, out_features: usize) -> Self {
        Self::without_bias_with_seed(in_features, out_features, None)
    }

    /// Create a Linear layer without bias with a specific random seed.
    #[must_use]
    pub fn without_bias_with_seed(
        in_features: usize,
        out_features: usize,
        seed: Option<u64>,
    ) -> Self {
        let weight = xavier_uniform(
            &[out_features, in_features],
            in_features,
            out_features,
            seed,
        )
        .requires_grad();
        let weight_t = Some(weight.transpose());

        Self {
            weight,
            weight_t,
            bias: None,
            in_features,
            out_features,
        }
    }

    /// Get the input feature dimension.
    #[must_use]
    pub fn in_features(&self) -> usize {
        self.in_features
    }

    /// Get the output feature dimension.
    #[must_use]
    pub fn out_features(&self) -> usize {
        self.out_features
    }

    /// Check if this layer has a bias term.
    #[must_use]
    pub fn has_bias(&self) -> bool {
        self.bias.is_some()
    }

    /// Set weight tensor from external data.
    ///
    /// Used for loading pre-trained weights from `SafeTensors` or other formats.
    /// Automatically computes and caches the transposed weight for fast forward.
    pub fn set_weight(&mut self, weight: Tensor) {
        // Pre-compute transpose once during loading (not every forward pass)
        self.weight_t = Some(weight.transpose());
        self.weight = weight;
    }

    /// Set bias tensor from external data.
    ///
    /// Used for loading pre-trained weights.
    pub fn set_bias(&mut self, bias: Tensor) {
        self.bias = Some(bias);
    }

    /// Create a placeholder Linear layer with minimal memory allocation.
    ///
    /// Used for lazy initialization when loading pre-trained weights.
    /// The placeholder uses 1-element tensors instead of full matrices,
    /// reducing memory from O(in*out) to O(1).
    ///
    /// **IMPORTANT**: This layer will NOT work for inference until
    /// `set_weight()` is called with real weights.
    #[must_use]
    pub fn placeholder(in_features: usize, out_features: usize) -> Self {
        // Use 1-element placeholder tensors to save memory
        Self {
            weight: Tensor::new(&[0.0], &[1]),
            weight_t: None, // Will be set when set_weight() is called
            bias: None,
            in_features,
            out_features,
        }
    }

    /// Create a Linear layer whose weight and bias are zero and track no gradient.
    ///
    /// For models that overwrite every parameter from a checkpoint right after
    /// construction, where random values would be drawn only to be dropped. The
    /// result is the state that `set_weight` and `set_bias` leave for zero
    /// tensors: `weight_t` is cached and `forward` takes the inference path.
    /// Unlike [`Linear::placeholder`], the layer can run `forward` as it is.
    ///
    /// Do not train a layer built this way; use [`Linear::new`] for that.
    #[must_use]
    pub(crate) fn zeroed(in_features: usize, out_features: usize) -> Self {
        // `vec![0.0; n]` asks for zeroed pages, so an unread weight costs no work,
        // and the transpose of a zero matrix is a zero matrix of the swapped shape.
        let numel = in_features * out_features;
        Self {
            weight: Tensor::from_vec(vec![0.0; numel], &[out_features, in_features]),
            weight_t: Some(Tensor::from_vec(
                vec![0.0; numel],
                &[in_features, out_features],
            )),
            bias: Some(Tensor::from_vec(vec![0.0; out_features], &[out_features])),
            in_features,
            out_features,
        }
    }

    /// Get reference to weight tensor.
    #[must_use]
    pub fn weight(&self) -> &Tensor {
        &self.weight
    }

    /// Get reference to bias tensor if present.
    #[must_use]
    pub fn bias(&self) -> Option<&Tensor> {
        self.bias.as_ref()
    }

    /// Check if this layer is ready for inference (`weight_t` is cached).
    ///
    /// Returns false for placeholder layers that haven't had `set_weight()` called.
    /// This is useful for verifying all layers are properly initialized before forward.
    #[must_use]
    pub fn is_ready(&self) -> bool {
        self.weight_t.is_some()
    }
}

impl Module for Linear {
    fn forward(&self, input: &Tensor) -> Tensor {
        // y = x @ W^T + b
        // Input: [*, in_features] where * is any number of batch dimensions
        // Weight: [out_features, in_features]
        // Output: [*, out_features]

        let input_shape = input.shape();
        let ndim = input_shape.len();

        // Handle N-dimensional input by flattening batch dimensions
        let (reshaped, batch_shape) = if ndim > 2 {
            // Flatten all but last dimension
            let batch_size: usize = input_shape[..ndim - 1].iter().product();
            let in_features = input_shape[ndim - 1];
            let batch_shape: Vec<usize> = input_shape[..ndim - 1].to_vec();

            (input.view(&[batch_size, in_features]), Some(batch_shape))
        } else {
            (input.clone(), None)
        };

        // Weight transpose, gradient-aware.
        //
        // TRAINING (weight tracks grad): transpose the LIVE weight every forward so
        // the transpose op (weight_t <- weight edge) is recorded on the CURRENT
        // autograd tape. The cached `weight_t` is built once at construction; a
        // training loop's per-step `clear_graph()` wipes that construction-time
        // edge, so a cached transpose would leave `weight` with no path to receive
        // gradient — get_grad(weight.id()) returns None and the optimizer silently
        // updates nothing (frozen loss). Re-deriving here keeps the edge live.
        //
        // INFERENCE (no grad tracking): reuse the cached transpose to avoid
        // re-transposing large weight matrices on every forward.
        let output = if self.weight.requires_grad_enabled() {
            let weight_t = self.weight.transpose();
            reshaped.matmul(&weight_t)
        } else {
            let weight_t = self.weight_t.as_ref().unwrap_or_else(|| {
                panic!(
                    "Linear layer has no cached weight_t. Call set_weight() first or use new()."
                );
            });
            reshaped.matmul(weight_t)
        };

        // Add bias with autograd
        let output = match &self.bias {
            Some(b) => output.broadcast_add(b),
            None => output,
        };

        // Reshape back to original batch dimensions
        match batch_shape {
            Some(mut shape) => {
                shape.push(self.out_features);
                output.view(&shape)
            }
            None => output,
        }
    }

    fn parameters(&self) -> Vec<&Tensor> {
        match &self.bias {
            Some(b) => vec![&self.weight, b],
            None => vec![&self.weight],
        }
    }

    fn parameters_mut(&mut self) -> Vec<&mut Tensor> {
        match &mut self.bias {
            Some(b) => vec![&mut self.weight, b],
            None => vec![&mut self.weight],
        }
    }

    /// Leaf names `weight` / `bias`, mirroring the `Some`/`None` bias branch of
    /// [`Module::parameters`] exactly — same arity, same order.
    fn named_parameters(&self) -> Vec<(String, &Tensor)> {
        match &self.bias {
            Some(b) => vec![
                ("weight".to_string(), &self.weight),
                ("bias".to_string(), b),
            ],
            None => vec![("weight".to_string(), &self.weight)],
        }
    }

    fn named_parameters_mut(&mut self) -> Vec<(String, &mut Tensor)> {
        match &mut self.bias {
            Some(b) => vec![
                ("weight".to_string(), &mut self.weight),
                ("bias".to_string(), b),
            ],
            None => vec![("weight".to_string(), &mut self.weight)],
        }
    }

    fn refresh_caches(&mut self) {
        // Recompute cached transposed weight after parameters were modified
        self.weight_t = Some(self.weight.transpose());
    }
}

impl std::fmt::Debug for Linear {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Linear")
            .field("in_features", &self.in_features)
            .field("out_features", &self.out_features)
            .field("bias", &self.bias.is_some())
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
#[path = "linear_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "tests_linear_contract.rs"]
mod tests_linear_contract;
