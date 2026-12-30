impl GradFn for CrossEntropyBackward {
    fn backward(&self, grad_output: &Tensor) -> Vec<Tensor> {
        use crate::nn::loss::Reduction;

        let (batch, num_classes) = (
            self.softmax_output.shape()[0],
            self.softmax_output.shape()[1],
        );

        // Base per-sample gradient: grad = softmax - one_hot(targets).
        // This is the EXACT closed-form gradient of softmax+NLL (Bishop 2006),
        // BEFORE any reduction scaling.
        let mut grad_input = self.softmax_output.data().to_vec();
        for b in 0..batch {
            let target = self.targets[b];
            let idx = b * num_classes + target;
            grad_input[idx] -= 1.0;
        }

        // Apply reduction-aware upstream scaling (PyTorch parity,
        // F-AUTOGRAD-CE-REDUCTION-001). For Mean/Sum the loss is a scalar and
        // `grad_output` is `[1]`; for None it is the per-sample upstream `[batch]`.
        let upstream = grad_output.data();
        match self.reduction {
            // Mean: divide by batch (loss = sum(per_sample) / batch).
            Reduction::Mean => {
                let scale = upstream[0] / batch as f32;
                for g in &mut grad_input {
                    *g *= scale;
                }
            }
            // Sum: NO division by batch (loss = sum(per_sample)).
            Reduction::Sum => {
                let scale = upstream[0];
                for g in &mut grad_input {
                    *g *= scale;
                }
            }
            // None: scale each sample's row by its OWN per-sample upstream
            // gradient — broadcast `upstream[b]` across that sample's classes,
            // NOT `upstream[0]`.
            Reduction::None => {
                for b in 0..batch {
                    let scale = upstream[b];
                    for i in 0..num_classes {
                        grad_input[b * num_classes + i] *= scale;
                    }
                }
            }
        }

        vec![Tensor::new(&grad_input, self.softmax_output.shape())]
    }

    fn name(&self) -> &'static str {
        "CrossEntropyBackward"
    }
}

/// Gradient function for sigmoid: z = 1 / (1 + exp(-x))
pub(crate) struct SigmoidBackward {
    pub(crate) output: Tensor, // sigmoid(x)
}

impl GradFn for SigmoidBackward {
    fn backward(&self, grad_output: &Tensor) -> Vec<Tensor> {
        // ∂sigmoid(x)/∂x = sigmoid(x) * (1 - sigmoid(x))
        let grad_data: Vec<f32> = grad_output
            .data()
            .iter()
            .zip(self.output.data().iter())
            .map(|(&g, &s)| g * s * (1.0 - s))
            .collect();
        vec![Tensor::new(&grad_data, grad_output.shape())]
    }

    fn name(&self) -> &'static str {
        "SigmoidBackward"
    }
}

/// Gradient function for tanh
pub(crate) struct TanhBackward {
    pub(crate) output: Tensor, // tanh(x)
}

impl GradFn for TanhBackward {
    fn backward(&self, grad_output: &Tensor) -> Vec<Tensor> {
        // ∂tanh(x)/∂x = 1 - tanh²(x)
        let grad_data: Vec<f32> = grad_output
            .data()
            .iter()
            .zip(self.output.data().iter())
            .map(|(&g, &t)| g * (1.0 - t * t))
            .collect();
        vec![Tensor::new(&grad_data, grad_output.shape())]
    }

    fn name(&self) -> &'static str {
        "TanhBackward"
    }
}

// ============================================================================
// Linear Algebra
// ============================================================================

/// Gradient function for matrix multiplication: z = x @ y
pub(crate) struct MatmulBackward {
    pub(crate) x: Tensor,
    pub(crate) y: Tensor,
}

/// Fused gradient function for transposed-weight matrix multiplication: `z = x @ w^T`.
///
/// Used by `Linear::forward` during training to avoid a separate `TransposeBackward`
/// graph node and eliminate 3 of 4 matrix transposes per linear layer per step:
/// - `dL/dx = dL/dz @ w` (zero transpose of `w`, which is already `[out, in]`)
/// - `dL/dw = (dL/dz)^T @ x` (directly produces `[out, in]` with zero post-transpose)
pub(crate) struct MatmulTBackward {
    pub(crate) x: Tensor,
    pub(crate) w: Tensor,
}

/// Gradient function for transpose: z = x^T
pub(crate) struct TransposeBackward;

impl GradFn for TransposeBackward {
    fn backward(&self, grad_output: &Tensor) -> Vec<Tensor> {
        // ∂(x^T)/∂x is also transpose: grad_x = grad_output^T
        vec![transpose_2d(grad_output)]
    }

    fn name(&self) -> &'static str {
        "TransposeBackward"
    }
}

/// Gradient function for broadcast add: z = x + y (with broadcasting)
pub(crate) struct BroadcastAddBackward {
    pub(crate) x_shape: Vec<usize>,
    pub(crate) y_shape: Vec<usize>,
}

impl GradFn for BroadcastAddBackward {
    fn backward(&self, grad_output: &Tensor) -> Vec<Tensor> {
        // For broadcast add, we need to sum over broadcast dimensions
        let grad_x = maybe_reduce_grad(grad_output, &self.x_shape);
        let grad_y = maybe_reduce_grad(grad_output, &self.y_shape);
        vec![grad_x, grad_y]
    }

    fn name(&self) -> &'static str {
        "BroadcastAddBackward"
    }
}

/// Gradient function for view/reshape: z = `x.view(new_shape)`
pub(crate) struct ViewBackward {
    pub(crate) input_shape: Vec<usize>,
}

impl GradFn for ViewBackward {
    fn backward(&self, grad_output: &Tensor) -> Vec<Tensor> {
        // Gradient of reshape is just reshaping back to original shape
        vec![Tensor::new(grad_output.data(), &self.input_shape)]
    }

    fn name(&self) -> &'static str {
        "ViewBackward"
    }
}

impl GradFn for MatmulBackward {
    fn backward(&self, grad_output: &Tensor) -> Vec<Tensor> {
        // For z = x @ y:
        // ∂L/∂x = ∂L/∂z @ y^T
        // ∂L/∂y = x^T @ ∂L/∂z
        //
        // This implementation handles 2D matrices. For batched matmul (3D+),
        // compute gradients per-batch by iterating over the batch dimension.

        let grad_x = matmul_2d(grad_output, &transpose_2d(&self.y));
        let grad_y = matmul_2d(&transpose_2d(&self.x), grad_output);

        vec![grad_x, grad_y]
    }

    fn name(&self) -> &'static str {
        "MatmulBackward"
    }
}

impl GradFn for MatmulTBackward {
    fn backward(&self, grad_output: &Tensor) -> Vec<Tensor> {
        // For z = x @ w^T (x: [m, k], w: [n, k], grad_output: [m, n]):
        // ∂L/∂x = grad_output @ w           -> [m, n] @ [n, k] = [m, k]
        // ∂L/∂w = grad_output^T @ x         -> [n, m] @ [m, k] = [n, k]
        let grad_x = matmul_2d(grad_output, &self.w);
        let grad_w = matmul_2d(&transpose_2d(grad_output), &self.x);
        vec![grad_x, grad_w]
    }

    fn name(&self) -> &'static str {
        "MatmulTBackward"
    }
}

// ============================================================================
// Helper Functions
// ============================================================================

/// Reduce gradient to scalar by summing all elements.
fn reduce_to_scalar(grad: &Tensor, target_shape: &[usize]) -> Tensor {
    let sum: f32 = grad.data().iter().sum();
    Tensor::new(&[sum], target_shape)
}

/// Reduce 2D gradient to 1D by summing over batch dimension.
fn reduce_batch_to_features(grad: &Tensor, target_shape: &[usize]) -> Tensor {
    let cols = grad.shape()[1];
    let mut reduced = vec![0.0f32; cols];
    if cols > 0 {
        for row in grad.data().chunks_exact(cols) {
            for (r, &v) in reduced.iter_mut().zip(row) {
                *r += v;
            }
        }
    }
    Tensor::from_vec(reduced, target_shape)
}

/// Check if gradient needs 2D -> 1D reduction.
fn needs_batch_reduction(grad: &Tensor, target_shape: &[usize]) -> bool {
    grad.ndim() == 2 && target_shape.len() == 1 && grad.shape()[1] == target_shape[0]
}

/// Reduce gradient if shapes don't match (for broadcasting).
fn maybe_reduce_grad(grad: &Tensor, target_shape: &[usize]) -> Tensor {
    if grad.shape() == target_shape {
        return grad.clone();
    }

    // Simple case: target is scalar
    if target_shape.is_empty() || target_shape == [1] {
        return reduce_to_scalar(grad, target_shape);
    }

    // Handle 2D -> 1D case: sum over batch dimension (for bias gradients)
    if needs_batch_reduction(grad, target_shape) {
        return reduce_batch_to_features(grad, target_shape);
    }

    // If shapes match in size, just reshape
    if grad.numel() == target_shape.iter().product::<usize>() {
        return Tensor::new(grad.data(), target_shape);
    }

    grad.clone()
}

/// Zero-copy-input SIMD 2D matrix transpose using `trueno::blis::transpose`.
fn transpose_2d(t: &Tensor) -> Tensor {
    assert_eq!(t.ndim(), 2, "transpose_2d requires 2D tensor");
    let (rows, cols) = (t.shape()[0], t.shape()[1]);
    let mut data = vec![0.0f32; rows * cols];
    if rows > 0 && cols > 0 {
        trueno::blis::transpose::transpose(rows, cols, t.data(), &mut data)
            .expect("valid matrix dimensions");
    }
    Tensor::from_vec(data, &[cols, rows])
}

/// Zero-copy-input BLIS/SIMD 2D matrix multiplication for backward passes.
///
/// Operates directly on borrowed `Tensor` slices and writes into a single
/// output buffer (`Tensor::from_vec`), avoiding the 3 operand/result copies of
/// `trueno::Matrix::from_vec(... .to_vec())`.
fn matmul_2d(a: &Tensor, b: &Tensor) -> Tensor {
    assert_eq!(a.ndim(), 2, "matmul_2d requires 2D tensors");
    assert_eq!(b.ndim(), 2, "matmul_2d requires 2D tensors");

    let (m, k1) = (a.shape()[0], a.shape()[1]);
    let (k2, n) = (b.shape()[0], b.shape()[1]);
    assert_eq!(k1, k2, "matmul dimension mismatch: {k1} vs {k2}");

    let mut c = vec![0.0f32; m * n];
    if m == 0 || n == 0 || k1 == 0 {
        return Tensor::from_vec(c, &[m, n]);
    }
    if m == 1 {
        trueno::blis::gemv::gemv(k1, n, a.data(), b.data(), &mut c);
    } else if cfg!(not(target_arch = "wasm32"))
        && m.saturating_mul(n).saturating_mul(k1) >= 64 * 64 * 64
    {
        trueno::blis::gemm_blis_parallel(m, n, k1, a.data(), b.data(), &mut c)
            .expect("matmul_2d parallel GEMM should succeed");
    } else {
        trueno::blis::gemm_blis(m, n, k1, a.data(), b.data(), &mut c, None)
            .expect("matmul_2d GEMM should succeed");
    }

    Tensor::from_vec(c, &[m, n])
}

impl Tensor {
    /// Fused transposed-weight matrix multiplication: `z = self @ weight^T`.
    ///
    /// Computes `[m, k] @ [n, k]^T -> [m, n]` using `trueno::blis` directly on
    /// borrowed slices and records a single `MatmulTBackward` node on the tape
    /// (avoiding a separate `TransposeBackward` node and 3 redundant transposes
    /// per linear layer during training).
    #[must_use]
    pub(crate) fn matmul_t(&self, weight: &Tensor) -> Tensor {
        assert_eq!(self.ndim(), 2, "matmul_t requires 2D input tensor");
        assert_eq!(weight.ndim(), 2, "matmul_t requires 2D weight tensor");

        let (m, k1) = (self.shape()[0], self.shape()[1]);
        let (n, k2) = (weight.shape()[0], weight.shape()[1]);
        assert_eq!(k1, k2, "matmul_t dimension mismatch: {k1} vs {k2}");

        let mut data = vec![0.0f32; m * n];
        if m > 0 && n > 0 && k1 > 0 {
            let mut w_t = vec![0.0f32; k1 * n];
            trueno::blis::transpose::transpose(n, k1, weight.data(), &mut w_t)
                .expect("matmul_t transpose dimensions match");
            if m == 1 {
                trueno::blis::gemv::gemv(k1, n, self.data(), &w_t, &mut data);
            } else if cfg!(not(target_arch = "wasm32"))
                && m.saturating_mul(n).saturating_mul(k1) >= 64 * 64 * 64
            {
                trueno::blis::gemm_blis_parallel(m, n, k1, self.data(), &w_t, &mut data)
                    .expect("matmul_t parallel GEMM should succeed");
            } else {
                trueno::blis::gemm_blis(m, n, k1, self.data(), &w_t, &mut data, None)
                    .expect("matmul_t GEMM should succeed");
            }
        }

        let mut result = Tensor::from_vec(data, &[m, n]);
        if crate::autograd::is_grad_enabled()
            && (self.requires_grad_enabled() || weight.requires_grad_enabled())
        {
            result.requires_grad_(true);
            let grad_fn = std::sync::Arc::new(MatmulTBackward {
                x: self.clone(),
                w: weight.clone(),
            });
            result.set_grad_fn(grad_fn.clone());

            crate::autograd::with_graph(|graph| {
                graph.register_tensor(self.clone());
                graph.register_tensor(weight.clone());
                graph.record(result.id(), grad_fn, vec![self.id(), weight.id()]);
            });
        }

        result
    }
}
