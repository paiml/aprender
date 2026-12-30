
impl Lasso {
    /// Creates a new `Lasso` regression with the given regularization strength.
    ///
    /// # Arguments
    ///
    /// * `alpha` - Regularization strength. Larger values = more sparsity.
    ///   Must be non-negative.
    #[must_use]
    pub fn new(alpha: f32) -> Self {
        Self {
            alpha,
            coefficients: None,
            intercept: 0.0,
            fit_intercept: true,
            max_iter: 1000,
            tol: 1e-4,
        }
    }

    /// Sets whether to fit an intercept term.
    #[must_use]
    pub fn with_intercept(mut self, fit_intercept: bool) -> Self {
        self.fit_intercept = fit_intercept;
        self
    }

    /// Sets the maximum number of iterations.
    #[must_use]
    pub fn with_max_iter(mut self, max_iter: usize) -> Self {
        self.max_iter = max_iter;
        self
    }

    /// Sets the convergence tolerance.
    #[must_use]
    pub fn with_tol(mut self, tol: f32) -> Self {
        self.tol = tol;
        self
    }

    /// Returns the regularization strength (alpha).
    #[must_use]
    pub fn alpha(&self) -> f32 {
        self.alpha
    }

    /// Returns the coefficients (excluding intercept).
    ///
    /// # Panics
    ///
    /// Panics if model is not fitted.
    #[must_use]
    pub fn coefficients(&self) -> &Vector<f32> {
        self.coefficients
            .as_ref()
            .expect("Model not fitted. Call fit() first.")
    }

    /// Returns the intercept term.
    #[must_use]
    pub fn intercept(&self) -> f32 {
        self.intercept
    }

    /// Returns true if the model has been fitted.
    #[must_use]
    pub fn is_fitted(&self) -> bool {
        self.coefficients.is_some()
    }

    /// Soft-thresholding operator for L1 regularization.
    fn soft_threshold(x: f32, lambda: f32) -> f32 {
        if x > lambda {
            x - lambda
        } else if x < -lambda {
            x + lambda
        } else {
            0.0
        }
    }

    /// Saves the model to a binary file using bincode.
    ///
    /// # Errors
    ///
    /// Returns an error if serialization or file writing fails.
    pub fn save<P: AsRef<Path>>(&self, path: P) -> std::result::Result<(), String> {
        let bytes = aprender_legacy_codec::serialize(self).map_err(|e| format!("Serialization failed: {e}"))?;
        fs::write(path, bytes).map_err(|e| format!("File write failed: {e}"))?;
        Ok(())
    }

    /// Loads a model from a binary file.
    ///
    /// # Errors
    ///
    /// Returns an error if file reading or deserialization fails.
    pub fn load<P: AsRef<Path>>(path: P) -> std::result::Result<Self, String> {
        let bytes = fs::read(path).map_err(|e| format!("File read failed: {e}"))?;
        let model =
            aprender_legacy_codec::deserialize(&bytes).map_err(|e| format!("Deserialization failed: {e}"))?;
        Ok(model)
    }

    /// Saves the model to `SafeTensors` format.
    ///
    /// `SafeTensors` format is compatible with:
    /// - `HuggingFace` ecosystem
    /// - Ollama (can convert to GGUF)
    /// - `PyTorch`, TensorFlow
    /// - realizar inference engine
    ///
    /// # Errors
    ///
    /// Returns an error if:
    /// - Model is not fitted
    /// - Serialization fails
    /// - File writing fails
    pub fn save_safetensors<P: AsRef<Path>>(&self, path: P) -> std::result::Result<(), String> {
        use crate::serialization::safetensors;
        use std::collections::BTreeMap;

        // Verify model is fitted
        let coefficients = self
            .coefficients
            .as_ref()
            .ok_or("Cannot save unfitted model. Call fit() first.")?;

        // Prepare tensors (BTreeMap ensures deterministic ordering)
        let mut tensors = BTreeMap::new();

        // Coefficients tensor
        let coef_data: Vec<f32> = (0..coefficients.len()).map(|i| coefficients[i]).collect();
        let coef_shape = vec![coefficients.len()];
        tensors.insert("coefficients".to_string(), (coef_data, coef_shape));

        // Intercept tensor
        let intercept_data = vec![self.intercept];
        let intercept_shape = vec![1];
        tensors.insert("intercept".to_string(), (intercept_data, intercept_shape));

        // Alpha (regularization strength) as tensor
        let alpha_data = vec![self.alpha];
        let alpha_shape = vec![1];
        tensors.insert("alpha".to_string(), (alpha_data, alpha_shape));

        // Max iterations as tensor (stored as f32 for consistency)
        let max_iter_data = vec![self.max_iter as f32];
        let max_iter_shape = vec![1];
        tensors.insert("max_iter".to_string(), (max_iter_data, max_iter_shape));

        // Tolerance as tensor
        let tol_data = vec![self.tol];
        let tol_shape = vec![1];
        tensors.insert("tol".to_string(), (tol_data, tol_shape));

        // Save to SafeTensors format
        safetensors::save_safetensors(path, &tensors)?;
        Ok(())
    }

    /// Loads a model from `SafeTensors` format.
    ///
    /// # Errors
    ///
    /// Returns an error if:
    /// - File reading fails
    /// - `SafeTensors` format is invalid
    /// - Required tensors are missing
    pub fn load_safetensors<P: AsRef<Path>>(path: P) -> std::result::Result<Self, String> {
        use crate::serialization::safetensors;

        // Load SafeTensors file
        let (metadata, raw_data) = safetensors::load_safetensors(path)?;

        // Extract coefficients tensor
        let coef_meta = metadata
            .get("coefficients")
            .ok_or("Missing 'coefficients' tensor in SafeTensors file")?;
        let coef_data = safetensors::extract_tensor(&raw_data, coef_meta)?;

        // Extract intercept tensor
        let intercept_meta = metadata
            .get("intercept")
            .ok_or("Missing 'intercept' tensor in SafeTensors file")?;
        let intercept_data = safetensors::extract_tensor(&raw_data, intercept_meta)?;

        // Extract alpha tensor
        let alpha_meta = metadata
            .get("alpha")
            .ok_or("Missing 'alpha' tensor in SafeTensors file")?;
        let alpha_data = safetensors::extract_tensor(&raw_data, alpha_meta)?;

        // Extract max_iter tensor
        let max_iter_meta = metadata
            .get("max_iter")
            .ok_or("Missing 'max_iter' tensor in SafeTensors file")?;
        let max_iter_data = safetensors::extract_tensor(&raw_data, max_iter_meta)?;

        // Extract tol tensor
        let tol_meta = metadata
            .get("tol")
            .ok_or("Missing 'tol' tensor in SafeTensors file")?;
        let tol_data = safetensors::extract_tensor(&raw_data, tol_meta)?;

        // Validate tensor sizes
        if intercept_data.len() != 1 {
            return Err(format!(
                "Expected intercept tensor to have 1 element, got {}",
                intercept_data.len()
            ));
        }

        if alpha_data.len() != 1 {
            return Err(format!(
                "Expected alpha tensor to have 1 element, got {}",
                alpha_data.len()
            ));
        }

        if max_iter_data.len() != 1 {
            return Err(format!(
                "Expected max_iter tensor to have 1 element, got {}",
                max_iter_data.len()
            ));
        }

        if tol_data.len() != 1 {
            return Err(format!(
                "Expected tol tensor to have 1 element, got {}",
                tol_data.len()
            ));
        }

        // Reconstruct model
        Ok(Self {
            alpha: alpha_data[0],
            coefficients: Some(Vector::from_vec(coef_data)),
            intercept: intercept_data[0],
            fit_intercept: true, // Default to true for loaded models
            max_iter: max_iter_data[0] as usize,
            tol: tol_data[0],
        })
    }
}

// ---------------------------------------------------------------------------
// SIMD-friendly coordinate-descent helpers shared by `Lasso::fit` (here) and
// `ElasticNet::fit` (input.rs).
//
// Algorithmic improvements over the naive O(max_iter * n * p^2) loop:
//   1. Centering and transposition into column-major layout once (via
//      `trueno::blis::transpose`), eliminating strided row-major column reads
//      and computing `x_mean` once (reused for `fitted_intercept`).
//   2. Precomputed symmetric Gram matrix `G = X^T X` with incremental gradient
//      updates `grad = X^T r` when `p <= n && p <= GRAM_MAX_FEATURES`, reducing
//      each coordinate update to O(1) when inactive and O(p) SIMD AXPY when
//      active.
//   3. Column-major incremental residual updates `r = y - X beta` with 8-lane
//      unrolled SIMD dot + AXPY when `p > n` or `p > GRAM_MAX_FEATURES`,
//      reducing each sweep from O(n * p^2) to O(n * p).
//   4. Periodic exact refresh of `grad`/`residual` every 64 sweeps to prevent
//      f32 floating-point drift on ill-conditioned designs.
// ---------------------------------------------------------------------------

/// Maximum feature count for precomputing the dense `p x p` Gram matrix
/// (512 x 512 f32 = 1 MiB, fits in L2 cache).
const GRAM_MAX_FEATURES: usize = 512;

/// Refresh incremental `grad` / `residual` every N sweeps to bound f32 drift.
const CD_REFRESH_INTERVAL: usize = 64;

/// Contiguous f32 dot product with 8-lane accumulator unrolling so LLVM emits
/// AVX2/AVX-512/NEON FMA without sequential reduction stalls.
#[inline]
fn cd_dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = [0.0f32; 8];
    let a_chunks = a.chunks_exact(8);
    let b_chunks = b.chunks_exact(8);
    let a_rem = a_chunks.remainder();
    let b_rem = b_chunks.remainder();
    for (ac, bc) in a_chunks.zip(b_chunks) {
        for lane in 0..8 {
            acc[lane] += ac[lane] * bc[lane];
        }
    }
    let mut sum = (acc[0] + acc[1]) + (acc[2] + acc[3]) + (acc[4] + acc[5]) + (acc[6] + acc[7]);
    for (&x, &y) in a_rem.iter().zip(b_rem) {
        sum += x * y;
    }
    sum
}

/// Contiguous f32 AXPY: `y[i] += alpha * x[i]` with 8-lane unrolling for SIMD FMA.
#[inline]
fn cd_axpy_f32(y: &mut [f32], alpha: f32, x: &[f32]) {
    debug_assert_eq!(y.len(), x.len());
    let mut y_chunks = y.chunks_exact_mut(8);
    let x_chunks = x.chunks_exact(8);
    let x_rem = x_chunks.remainder();
    for (yc, xc) in (&mut y_chunks).zip(x_chunks) {
        for lane in 0..8 {
            yc[lane] += alpha * xc[lane];
        }
    }
    let y_rem = y_chunks.into_remainder();
    for (yi, &xi) in y_rem.iter_mut().zip(x_rem) {
        *yi += alpha * xi;
    }
}

/// Checks `x`/`y` agree and are non-empty; returns `(n_samples, n_features)`.
fn validate_fit_inputs(x: &Matrix<f32>, y: &Vector<f32>) -> Result<(usize, usize)> {
    let (n_samples, n_features) = x.shape();
    if n_samples != y.len() {
        return Err("Number of samples must match target length".into());
    }
    if n_samples == 0 {
        return Err("Cannot fit with zero samples".into());
    }
    Ok((n_samples, n_features))
}

/// Prepared column-major centered data for coordinate descent.
struct CenteredColumns {
    /// Column-major `[n_features, n_samples]` centered feature matrix.
    x_cols: Vec<f32>,
    /// Centered target vector of length `n_samples`.
    y_centered: Vec<f32>,
    /// Squared L2 norm of each centered column (diagonal of `X^T X`).
    col_norms_sq: Vec<f32>,
    /// Original feature means (empty when `fit_intercept == false`).
    x_mean: Vec<f32>,
    /// Original target mean (`0.0` when `fit_intercept == false`).
    y_mean: f32,
}

/// Centers `x` and `y` (when `fit_intercept` is true), transposes `x` into
/// column-major layout for contiguous SIMD access, and computes per-column
/// squared L2 norms in a single cache-hot pass.
fn prepare_centered_columns(
    x: &Matrix<f32>,
    y: &Vector<f32>,
    fit_intercept: bool,
) -> CenteredColumns {
    let (n_samples, n_features) = x.shape();
    let x_slice = x.as_slice();
    let y_slice = y.as_slice();

    let (x_mean, y_mean, y_centered) = if fit_intercept {
        let mut x_mean = vec![0.0f32; n_features];
        if n_features > 0 {
            for row in x_slice.chunks_exact(n_features) {
                for (m, &v) in x_mean.iter_mut().zip(row) {
                    *m += v;
                }
            }
            let inv_n = 1.0 / n_samples as f32;
            for m in &mut x_mean {
                *m *= inv_n;
            }
        }
        let y_sum: f32 = y_slice.iter().copied().sum();
        let y_mean = y_sum / n_samples as f32;
        let y_centered: Vec<f32> = y_slice.iter().map(|&v| v - y_mean).collect();
        (x_mean, y_mean, y_centered)
    } else {
        (Vec::new(), 0.0, y_slice.to_vec())
    };

    if n_features == 0 {
        return CenteredColumns {
            x_cols: Vec::new(),
            y_centered,
            col_norms_sq: Vec::new(),
            x_mean,
            y_mean,
        };
    }

    let mut x_cols = vec![0.0f32; n_features * n_samples];
    trueno::blis::transpose::transpose(n_samples, n_features, x_slice, &mut x_cols)
        .expect("Transpose dimensions match x_cols buffer");

    let mut col_norms_sq = vec![0.0f32; n_features];
    for j in 0..n_features {
        let col = &mut x_cols[j * n_samples..(j + 1) * n_samples];
        if fit_intercept {
            let mean_j = x_mean[j];
            for v in col.iter_mut() {
                *v -= mean_j;
            }
        }
        col_norms_sq[j] = cd_dot_f32(col, col);
    }

    CenteredColumns {
        x_cols,
        y_centered,
        col_norms_sq,
        x_mean,
        y_mean,
    }
}

/// Computes symmetric Gram matrix `G = X^T X` (`p x p`) and `X^T y` (`p`)
/// from column-major `x_cols` (`[p, n]`).
fn build_gram_and_xty(
    x_cols: &[f32],
    y_centered: &[f32],
    col_norms_sq: &[f32],
    p: usize,
) -> (Vec<f32>, Vec<f32>) {
    let n = y_centered.len();
    let mut gram = vec![0.0f32; p * p];
    let mut xty = vec![0.0f32; p];
    for j in 0..p {
        let col_j = &x_cols[j * n..(j + 1) * n];
        xty[j] = cd_dot_f32(col_j, y_centered);
        gram[j * p + j] = col_norms_sq[j];
        for k in (j + 1)..p {
            let col_k = &x_cols[k * n..(k + 1) * n];
            let g_jk = cd_dot_f32(col_j, col_k);
            gram[j * p + k] = g_jk;
            gram[k * p + j] = g_jk;
        }
    }
    (gram, xty)
}

/// One cyclic coordinate-descent sweep using the precomputed Gram matrix.
fn gram_sweep(
    gram: &[f32],
    col_norms_sq: &[f32],
    beta: &mut [f32],
    grad: &mut [f32],
    (l1, l2): (f32, f32),
) -> f32 {
    let p = beta.len();
    let mut max_change = 0.0f32;
    for j in 0..p {
        let norm_sq = col_norms_sq[j];
        if norm_sq < 1e-10 {
            continue;
        }
        let old_beta = beta[j];
        let rho = grad[j] + norm_sq * old_beta;
        let new_beta = Lasso::soft_threshold(rho, l1) / (norm_sq + l2);
        let delta = new_beta - old_beta;
        if delta != 0.0 {
            beta[j] = new_beta;
            cd_axpy_f32(grad, -delta, &gram[j * p..(j + 1) * p]);
            max_change = max_change.max(delta.abs());
        }
    }
    max_change
}

/// Exact refresh `grad = xty - G * beta` over non-zero coefficients.
fn refresh_gram_grad(grad: &mut [f32], xty: &[f32], gram: &[f32], beta: &[f32]) {
    let p = beta.len();
    grad.copy_from_slice(xty);
    for (k, &bk) in beta.iter().enumerate() {
        if bk != 0.0 {
            cd_axpy_f32(grad, -bk, &gram[k * p..(k + 1) * p]);
        }
    }
}

/// Precomputed-Gram coordinate descent (`p <= n && p <= GRAM_MAX_FEATURES`).
fn coordinate_descent_gram(
    x_cols: &[f32],
    y_centered: &[f32],
    col_norms_sq: &[f32],
    beta: &mut [f32],
    penalties: (f32, f32),
    (max_iter, tol): (usize, f32),
) {
    let p = beta.len();
    let (gram, xty) = build_gram_and_xty(x_cols, y_centered, col_norms_sq, p);
    let mut grad = xty.clone();
    for iter in 0..max_iter {
        let max_change = gram_sweep(&gram, col_norms_sq, beta, &mut grad, penalties);
        if max_change < tol {
            break;
        }
        if (iter + 1) % CD_REFRESH_INTERVAL == 0 {
            refresh_gram_grad(&mut grad, &xty, &gram, beta);
        }
    }
}

/// One cyclic coordinate-descent sweep using the incremental residual vector.
fn residual_sweep(
    x_cols: &[f32],
    col_norms_sq: &[f32],
    beta: &mut [f32],
    residual: &mut [f32],
    (l1, l2): (f32, f32),
) -> f32 {
    let n = residual.len();
    let p = beta.len();
    let mut max_change = 0.0f32;
    for j in 0..p {
        let norm_sq = col_norms_sq[j];
        if norm_sq < 1e-10 {
            continue;
        }
        let col_j = &x_cols[j * n..(j + 1) * n];
        let old_beta = beta[j];
        let rho = cd_dot_f32(col_j, residual) + norm_sq * old_beta;
        let new_beta = Lasso::soft_threshold(rho, l1) / (norm_sq + l2);
        let delta = new_beta - old_beta;
        if delta != 0.0 {
            beta[j] = new_beta;
            cd_axpy_f32(residual, -delta, col_j);
            max_change = max_change.max(delta.abs());
        }
    }
    max_change
}

/// Exact refresh `residual = y_centered - X * beta` over non-zero coefficients.
fn refresh_residual(residual: &mut [f32], y_centered: &[f32], x_cols: &[f32], beta: &[f32]) {
    let n = y_centered.len();
    residual.copy_from_slice(y_centered);
    for (k, &bk) in beta.iter().enumerate() {
        if bk != 0.0 {
            cd_axpy_f32(residual, -bk, &x_cols[k * n..(k + 1) * n]);
        }
    }
}

/// Column-major incremental-residual coordinate descent (`p > n` or large `p`).
fn coordinate_descent_residual(
    x_cols: &[f32],
    y_centered: &[f32],
    col_norms_sq: &[f32],
    beta: &mut [f32],
    penalties: (f32, f32),
    (max_iter, tol): (usize, f32),
) {
    let mut residual = y_centered.to_vec();
    for iter in 0..max_iter {
        let max_change = residual_sweep(x_cols, col_norms_sq, beta, &mut residual, penalties);
        if max_change < tol {
            break;
        }
        if (iter + 1) % CD_REFRESH_INTERVAL == 0 {
            refresh_residual(&mut residual, y_centered, x_cols, beta);
        }
    }
}

/// Cyclic coordinate descent on centered column-major data. `(l1, l2)` are the
/// already sample-scaled penalties (Lasso passes `l2 = 0`); `(max_iter, tol)`
/// bound the sweeps. Updates `beta` in place.
fn coordinate_descent(
    prep: &CenteredColumns,
    beta: &mut [f32],
    penalties: (f32, f32),
    controls: (usize, f32),
) {
    let n = prep.y_centered.len();
    let p = beta.len();
    if p == 0 {
        return;
    }
    if p <= n && p <= GRAM_MAX_FEATURES {
        coordinate_descent_gram(
            &prep.x_cols,
            &prep.y_centered,
            &prep.col_norms_sq,
            beta,
            penalties,
            controls,
        );
    } else {
        coordinate_descent_residual(
            &prep.x_cols,
            &prep.y_centered,
            &prep.col_norms_sq,
            beta,
            penalties,
            controls,
        );
    }
}

/// Intercept implied by `beta` and cached feature/target means (`0.0` without intercept).
fn fitted_intercept(x_mean: &[f32], y_mean: f32, beta: &[f32], fit_intercept: bool) -> f32 {
    if !fit_intercept {
        return 0.0;
    }
    let mut intercept = y_mean;
    for (b, m) in beta.iter().zip(x_mean) {
        intercept -= b * m;
    }
    intercept
}

impl Estimator for Lasso {
    /// Fits the Lasso regression model using coordinate descent.
    ///
    /// # Errors
    ///
    /// Returns an error if input dimensions don't match.
    fn fit(&mut self, x: &Matrix<f32>, y: &Vector<f32>) -> Result<()> {
        let (n_samples, n_features) = validate_fit_inputs(x, y)?;
        let prep = prepare_centered_columns(x, y, self.fit_intercept);

        // scikit-learn minimizes (1/(2*n_samples))*||y - Xb||^2 + alpha*||b||_1,
        // whose coordinate update thresholds rho at n_samples*alpha (PMAT-848).
        // Without the n_samples factor the effective penalty is ~n times too
        // weak, so `alpha` would not match the scikit-learn convention.
        let l1_penalty = n_samples as f32 * self.alpha;

        let mut beta = vec![0.0; n_features];
        coordinate_descent(
            &prep,
            &mut beta,
            (l1_penalty, 0.0),
            (self.max_iter, self.tol),
        );

        self.intercept = fitted_intercept(&prep.x_mean, prep.y_mean, &beta, self.fit_intercept);
        self.coefficients = Some(Vector::from_vec(beta));
        Ok(())
    }

    /// Predicts target values for input data.
    ///
    /// # Panics
    ///
    /// Panics if model is not fitted.
    fn predict(&self, x: &Matrix<f32>) -> Vector<f32> {
        let coefficients = self
            .coefficients
            .as_ref()
            .expect("Model not fitted. Call fit() first.");

        let result = x
            .matvec(coefficients)
            .expect("Matrix dimensions don't match coefficients");

        result.add_scalar(self.intercept)
    }

    /// Computes the R² score.
    fn score(&self, x: &Matrix<f32>, y: &Vector<f32>) -> f32 {
        let y_pred = self.predict(x);
        r_squared(&y_pred, y)
    }
}
