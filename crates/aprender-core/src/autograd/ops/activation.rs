
// ============================================================================
// Activation Functions
// ============================================================================

impl Tensor {
    /// `ReLU` activation: z = max(0, self)
    #[must_use]
    pub fn relu(&self) -> Tensor {
        // Delegate to trueno's AVX2 SIMD relu with zero-copy allocation.
        // Contract: provable-contracts/contracts/activation-kernel-v1.yaml
        let data = trueno::blis::elementwise::relu_alloc(self.data());
        let mut result = Tensor::from_vec(data, self.shape());

        if is_grad_enabled() && self.requires_grad_enabled() {
            result.requires_grad_(true);
            let grad_fn = Arc::new(ReluBackward { x: self.clone() });
            result.set_grad_fn(grad_fn.clone());

            with_graph(|graph| {
                graph.register_tensor(self.clone());
                graph.record(result.id(), grad_fn, vec![self.id()]);
            });
        }

        result
    }

    /// Sigmoid activation: z = 1 / (1 + exp(-self))
    #[must_use]
    pub fn sigmoid(&self) -> Tensor {
        let src = self.data();
        let n = src.len();
        let mut data = vec![0.0f32; n];
        for i in 0..n {
            data[i] = 1.0 / (1.0 + (-src[i]).exp());
        }
        let mut result = Tensor::from_vec(data, self.shape());

        if is_grad_enabled() && self.requires_grad_enabled() {
            result.requires_grad_(true);
            let grad_fn = Arc::new(SigmoidBackward {
                output: result.clone(),
            });
            result.set_grad_fn(grad_fn.clone());

            with_graph(|graph| {
                graph.register_tensor(self.clone());
                graph.record(result.id(), grad_fn, vec![self.id()]);
            });
        }

        result
    }

    /// Tanh activation
    #[must_use]
    pub fn tanh_(&self) -> Tensor {
        let data: Vec<f32> = self.data().iter().map(|&a| a.tanh()).collect();
        let mut result = Tensor::from_vec(data, self.shape());

        if is_grad_enabled() && self.requires_grad_enabled() {
            result.requires_grad_(true);
            let grad_fn = Arc::new(TanhBackward {
                output: result.clone(),
            });
            result.set_grad_fn(grad_fn.clone());

            with_graph(|graph| {
                graph.register_tensor(self.clone());
                graph.record(result.id(), grad_fn, vec![self.id()]);
            });
        }

        result
    }

    /// Leaky `ReLU` activation: z = `max(negative_slope` * x, x)
    ///
    /// # Arguments
    ///
    /// * `negative_slope` - Controls the angle of the negative slope (default: 0.01)
    #[must_use]
    pub fn leaky_relu(&self, negative_slope: f32) -> Tensor {
        let src = self.data();
        let n = src.len();
        let mut data = vec![0.0f32; n];
        for i in 0..n {
            data[i] = if src[i] > 0.0 { src[i] } else { negative_slope * src[i] };
        }
        let mut result = Tensor::from_vec(data, self.shape());

        if is_grad_enabled() && self.requires_grad_enabled() {
            result.requires_grad_(true);
            let grad_fn = Arc::new(LeakyReluBackward {
                x: self.clone(),
                negative_slope,
            });
            result.set_grad_fn(grad_fn.clone());

            with_graph(|graph| {
                graph.register_tensor(self.clone());
                graph.record(result.id(), grad_fn, vec![self.id()]);
            });
        }

        result
    }

    /// GELU (Gaussian Error Linear Unit) activation.
    ///
    /// Uses the tanh approximation:
    /// GELU(x) ≈ 0.5 * x * (1 + tanh(sqrt(2/π) * (x + 0.044715 * x³)))
    ///
    /// This corresponds to HuggingFace `hidden_act` values `gelu_new` and
    /// `gelu_pytorch_tanh`. For `hidden_act == "gelu"` — which is what the pinned
    /// MiniLM config uses — you want the exact erf form, [`Tensor::gelu_exact`].
    /// The two are DIFFERENT functions, diverging by up to 4.7e-4 near x = -2.7;
    /// picking the wrong one is a parity defect, not a rounding difference.
    #[must_use]
    pub fn gelu(&self) -> Tensor {
        let sqrt_2_over_pi = (2.0_f32 / std::f32::consts::PI).sqrt();

        let src = self.data();
        let n = src.len();
        let mut data = vec![0.0f32; n];
        for i in 0..n {
            let x = src[i];
            let inner = sqrt_2_over_pi * (x + 0.044715 * x.powi(3));
            data[i] = 0.5 * x * (1.0 + inner.tanh());
        }
        let mut result = Tensor::from_vec(data, self.shape());

        if is_grad_enabled() && self.requires_grad_enabled() {
            result.requires_grad_(true);
            let grad_fn = Arc::new(GeluBackward { x: self.clone() });
            result.set_grad_fn(grad_fn.clone());

            with_graph(|graph| {
                graph.register_tensor(self.clone());
                graph.record(result.id(), grad_fn, vec![self.id()]);
            });
        }

        result
    }

    /// Exact GELU: `0.5 * x * (1 + erf(x / sqrt(2)))`.
    ///
    /// This is what HuggingFace BERT computes when `hidden_act == "gelu"`, and it is
    /// the activation on the ENC-03 FFN parity path.
    ///
    /// Contract: `setfit-encoder-conformance-v1`, equation `gelu_exact` (amendment A-03).
    ///
    /// # Which GELU do I want?
    ///
    /// | HF `hidden_act` | Use |
    /// |---|---|
    /// | `gelu` | [`Tensor::gelu_exact`] (this function) |
    /// | `gelu_new`, `gelu_pytorch_tanh` | [`Tensor::gelu`] (tanh approximation) |
    ///
    /// [`Tensor::gelu`] is the tanh APPROXIMATION and is a genuinely DIFFERENT
    /// function — the two differ by up to 4.7e-4 near x = -2.7, which is orders of
    /// magnitude above f32 round-trip noise. Substituting one for the other is a parity
    /// defect, not a rounding difference. The differential test in
    /// `tests_gelu_exact_backward.rs` exists to stop exactly that substitution.
    ///
    /// # Numerics
    ///
    /// Evaluated as `0.5 * x * erfc(-x / sqrt(2))`, which is algebraically identical to
    /// the contract formula because `1 + erf(t) == erfc(-t)`, but numerically far
    /// better: in the negative tail `1 + erf(x/sqrt(2))` is the sum of two nearly equal
    /// magnitudes and cancels catastrophically (at x = -2.67 it leaves ~0.0077 out of
    /// ~1.0). Computing `erfc` directly keeps full relative accuracy there.
    ///
    /// Uses `erfc_precise` (Cody rational Chebyshev, ~1e-15) rather than the older
    /// `batuta_common::math::erf` (Abramowitz & Stegun, 1.5e-7 absolute). A&S was
    /// measured against an independent oracle and found to induce a 129-ulp systematic
    /// bias in that same negative tail — a bias that would compound across six FFN
    /// layers rather than average out.
    #[provable_contracts_macros::contract("setfit-encoder-conformance-v1", equation = "gelu_exact")]
    #[must_use]
    pub fn gelu_exact(&self) -> Tensor {
        contract_pre_gelu_exact!(self.data());

        // 1 / sqrt(2*pi)
        const INV_SQRT_2PI: f64 = 0.398_942_280_401_432_7;

        let src = self.data();
        let needs_grad = is_grad_enabled() && self.requires_grad_enabled();
        let mut data = vec![0.0f32; src.len()];
        // The local derivative d/dx [x*Phi(x)] = Phi(x) + x*phi(x) shares the erfc
        // evaluation with the forward value and does not depend on grad_output, so it
        // is computed here once rather than re-evaluating Cody's rational Chebyshev
        // (plus two exp calls) per element in the backward pass.
        let mut local_grad = if needs_grad {
            Vec::with_capacity(src.len())
        } else {
            Vec::new()
        };
        for (out, &x) in data.iter_mut().zip(src.iter()) {
            let xd = f64::from(x);
            // 1 + erf(t) == erfc(-t); the erfc form avoids the negative-tail cancellation.
            let erfc = batuta_common::math::erfc_precise(-xd / std::f64::consts::SQRT_2);
            *out = (0.5 * xd * erfc) as f32;
            if needs_grad {
                let phi = (-xd * xd / 2.0).exp() * INV_SQRT_2PI;
                // Plain (not mul_add) arithmetic: the backward previously evaluated
                // `phi_cap + xd * phi` with two roundings. An FMA here would fuse them
                // and perturb the stored derivative, so this stays bit-identical.
                #[allow(clippy::suboptimal_flops, reason = "preserves bit-identical rounding")]
                local_grad.push(0.5 * erfc + xd * phi);
            }
        }
        let mut result = Tensor::from_vec(data, self.shape());

        if needs_grad {
            result.requires_grad_(true);
            let grad_fn = Arc::new(crate::autograd::grad_fn::GeluExactBackward { local_grad });
            result.set_grad_fn(grad_fn.clone());

            with_graph(|graph| {
                graph.register_tensor(self.clone());
                graph.record(result.id(), grad_fn, vec![self.id()]);
            });
        }

        contract_post_gelu_exact!(result.data());
        result
    }

    /// Softmax activation over the last dimension of a 2D tensor.
    ///
    /// softmax(x)_i = `exp(x_i)` / `Σ_j` `exp(x_j)`
    ///
    /// Uses numerically stable computation with max subtraction.
    #[must_use]
    pub fn softmax(&self) -> Tensor {
        // ONE PATH: Computation delegates to nn::functional::softmax (UCBD §4).
        // Gradient tracking is handled here (autograd layer).
        // Values only: the functional op would record a second, unused step.
        let computed = crate::autograd::no_grad(|| crate::nn::functional::softmax(self, -1));
        let mut result = Tensor::from_vec(computed.data().to_vec(), self.shape());

        if is_grad_enabled() && self.requires_grad_enabled() {
            result.requires_grad_(true);
            let grad_fn = Arc::new(SoftmaxBackward {
                output: result.clone(),
            });
            result.set_grad_fn(grad_fn.clone());

            with_graph(|graph| {
                graph.register_tensor(self.clone());
                graph.record(result.id(), grad_fn, vec![self.id()]);
            });
        }

        result
    }
}

// ============================================================================
// Linear Algebra
// ============================================================================

/// `[m, k] @ [k, n]` for `m > 1`, as `trueno::Matrix::matmul` computes it.
///
/// Where `Matrix::matmul` would run the BLIS GEMM on its own copies of both operands,
/// this runs the same call on the borrowed slices and writes into the one output
/// buffer. Shapes on which `Matrix::matmul` may choose another kernel (its naive loop
/// below 64 in every dimension, its GPU path from 500 in every dimension) still go
/// through `Matrix::matmul`, so every shape keeps the kernel, and the bits, it had.
fn matmul_rows(m: usize, k: usize, n: usize, a: &[f32], b: &[f32]) -> Vec<f32> {
    const SIMD_THRESHOLD: usize = 64;
    const GPU_THRESHOLD: usize = 500;
    let blis = m >= SIMD_THRESHOLD || k >= SIMD_THRESHOLD || n >= SIMD_THRESHOLD;
    let gpu_eligible = m >= GPU_THRESHOLD && k >= GPU_THRESHOLD && n >= GPU_THRESHOLD;
    if cfg!(not(target_arch = "wasm32")) && blis && !gpu_eligible {
        // Zeros are required: the GEMM accumulates into C.
        let mut c = vec![0.0f32; m * n];
        trueno::blis::gemm_blis_parallel(m, n, k, a, b, &mut c).expect("matmul should succeed");
        return c;
    }
    let a_matrix = trueno::Matrix::from_vec(m, k, a.to_vec()).expect("valid matrix dimensions");
    let b_matrix = trueno::Matrix::from_vec(k, n, b.to_vec()).expect("valid matrix dimensions");
    let result_matrix = a_matrix.matmul(&b_matrix).expect("matmul should succeed");
    result_matrix.as_slice().to_vec()
}

impl Tensor {
    /// Matrix multiplication: z = self @ other
    ///
    /// Currently supports 2D tensors only. Batched matmul (3D+ tensors) can be
    /// added by iterating over batch dimensions and calling 2D matmul.
    ///
    /// Contract: matmul-kernel-v1, equation "matmul"
    #[provable_contracts_macros::contract("matmul-kernel-v1", equation = "matmul")]
    #[must_use]
    pub fn matmul(&self, other: &Tensor) -> Tensor {
        assert_eq!(self.ndim(), 2, "matmul requires 2D tensors");
        assert_eq!(other.ndim(), 2, "matmul requires 2D tensors");

        let (m, k1) = (self.shape()[0], self.shape()[1]);
        let (k2, n) = (other.shape()[0], other.shape()[1]);
        assert_eq!(k1, k2, "matmul dimension mismatch: {k1} vs {k2}");

        let data = if m == 1 {
            // GEMV fast path: call trueno's SIMD gemv directly on borrowed slices.
            // Avoids copying the K×N weight matrix (172MB at LLM scale).
            let mut c = vec![0.0f32; n];
            trueno::blis::gemv::gemv(k1, n, self.data(), other.data(), &mut c);
            c
        } else {
            matmul_rows(m, k1, n, self.data(), other.data())
        };

        let mut result = Tensor::from_vec(data, &[m, n]);

        if is_grad_enabled() && (self.requires_grad_enabled() || other.requires_grad_enabled()) {
            result.requires_grad_(true);
            let grad_fn = Arc::new(MatmulBackward {
                x: self.clone(),
                y: other.clone(),
            });
            result.set_grad_fn(grad_fn.clone());

            with_graph(|graph| {
                graph.register_tensor(self.clone());
                graph.register_tensor(other.clone());
                graph.record(result.id(), grad_fn, vec![self.id(), other.id()]);
            });
        }

        result
    }

    /// Transpose a 2D tensor.
    ///
    /// # Example
    ///
    /// ```ignore
    /// let a = Tensor::new(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
    /// let a_t = a.transpose();
    /// // a_t = [[1, 3], [2, 4]]
    /// ```
    #[must_use]
    pub fn transpose(&self) -> Tensor {
        assert_eq!(self.ndim(), 2, "transpose requires 2D tensor");

        let (rows, cols) = (self.shape()[0], self.shape()[1]);
        let src = self.data();
        let mut data = vec![0.0; rows * cols];

        // Delegate to trueno's AVX2 8×8 in-register transpose.
        // Contract: provable-contracts/contracts/transpose-kernel-v1.yaml
        trueno::blis::transpose::transpose(rows, cols, src, &mut data)
            .expect("transpose: dimension mismatch (should be impossible)");

        let mut result = Tensor::from_vec(data, &[cols, rows]);

        if is_grad_enabled() && self.requires_grad_enabled() {
            result.requires_grad_(true);
            let grad_fn = Arc::new(TransposeBackward);
            result.set_grad_fn(grad_fn.clone());

            with_graph(|graph| {
                graph.register_tensor(self.clone());
                graph.record(result.id(), grad_fn, vec![self.id()]);
            });
        }

        result
    }

    /// Broadcast addition: z = matrix + vector (broadcasts over rows).
    ///
    /// The vector is broadcast to match the matrix's second dimension.
    /// This is useful for adding biases in neural networks.
    ///
    /// # Shape
    ///
    /// - self: `[N, M]` (2D matrix)
    /// - other: `[M]` (1D vector)
    /// - output: `[N, M]`
    ///
    /// # Example
    ///
    /// ```ignore
    /// let matrix = Tensor::new(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
    /// let bias = Tensor::new(&[10.0, 20.0], &[2]);
    /// let result = matrix.broadcast_add(&bias);
    /// // result = [[11, 22], [13, 24]]
    /// ```
    #[must_use]
    pub fn broadcast_add(&self, other: &Tensor) -> Tensor {
        assert_eq!(self.ndim(), 2, "broadcast_add requires 2D matrix");
        assert_eq!(other.ndim(), 1, "broadcast_add requires 1D vector");
        assert_eq!(
            self.shape()[1],
            other.shape()[0],
            "Matrix columns {} must match vector length {}",
            self.shape()[1],
            other.shape()[0]
        );

        let (rows, cols) = (self.shape()[0], self.shape()[1]);
        let mut data = vec![0.0; rows * cols];

        for i in 0..rows {
            for j in 0..cols {
                data[i * cols + j] = self.data()[i * cols + j] + other.data()[j];
            }
        }

        let mut result = Tensor::from_vec(data, self.shape());

        if is_grad_enabled() && (self.requires_grad_enabled() || other.requires_grad_enabled()) {
            result.requires_grad_(true);
            let grad_fn = Arc::new(BroadcastAddBackward {
                x_shape: self.shape().to_vec(),
                y_shape: other.shape().to_vec(),
            });
            result.set_grad_fn(grad_fn.clone());

            with_graph(|graph| {
                graph.register_tensor(self.clone());
                graph.register_tensor(other.clone());
                graph.record(result.id(), grad_fn, vec![self.id(), other.id()]);
            });
        }

        result
    }

    /// Reshape tensor to a new shape (view).
    ///
    /// The total number of elements must remain the same.
    ///
    /// # Example
    ///
    /// ```ignore
    /// let a = Tensor::new(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
    /// let b = a.view(&[3, 2]);
    /// // b = [[1, 2], [3, 4], [5, 6]]
    /// ```
    #[must_use]
    pub fn view(&self, new_shape: &[usize]) -> Tensor {
        let old_numel: usize = self.shape().iter().product();
        let new_numel: usize = new_shape.iter().product();
        assert_eq!(
            old_numel, new_numel,
            "view: number of elements must match ({old_numel} vs {new_numel})"
        );

        let mut result = Tensor::new(self.data(), new_shape);

        if is_grad_enabled() && self.requires_grad_enabled() {
            result.requires_grad_(true);
            let grad_fn = Arc::new(ViewBackward {
                input_shape: self.shape().to_vec(),
            });
            result.set_grad_fn(grad_fn.clone());

            with_graph(|graph| {
                graph.register_tensor(self.clone());
                graph.record(result.id(), grad_fn, vec![self.id()]);
            });
        }

        result
    }
}

#[cfg(test)]
mod tests;

// Wired from activation.rs rather than ops/mod.rs on purpose: plans 01-01 (wave 1) and
// 01-03 (wave 3) both edit ops/mod.rs, and this is a wave-2 plan — touching that shared
// module file would create a merge conflict across waves.
#[cfg(test)]
#[path = "tests_gelu_exact_backward.rs"]
mod tests_gelu_exact_backward;
