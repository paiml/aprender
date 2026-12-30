
impl Ridge {
    /// Creates a new `Ridge` regression with the given regularization strength.
    ///
    /// # Arguments
    ///
    /// * `alpha` - Regularization strength. Larger values = more regularization.
    ///   Must be non-negative. Use 0.0 for no regularization (equivalent to OLS).
    #[must_use]
    pub fn new(alpha: f32) -> Self {
        Self {
            alpha,
            coefficients: None,
            intercept: 0.0,
            fit_intercept: true,
        }
    }

    /// Sets whether to fit an intercept term.
    #[must_use]
    pub fn with_intercept(mut self, fit_intercept: bool) -> Self {
        self.fit_intercept = fit_intercept;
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

        // Reconstruct model
        Ok(Self {
            alpha: alpha_data[0],
            coefficients: Some(Vector::from_vec(coef_data)),
            intercept: intercept_data[0],
            fit_intercept: true, // Default to true for loaded models
        })
    }
}

/// 8-lane unrolled f32 dot product for Ridge normal equations.
#[inline]
fn ridge_dot_f32(a: &[f32], b: &[f32]) -> f32 {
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

/// Computes `X^T X` (`p x p`) from `xt` (`[p, n]`) and `x_row` (`[n, p]`),
/// dispatching larger matrices to `trueno::blis::gemm_blis` and small `p` to
/// upper-triangle 8-lane SIMD dots.
fn ridge_gram_matrix(xt: &[f32], x_row: &[f32], n: usize, p: usize) -> Result<Vec<f32>> {
    let mut gram = vec![0.0f32; p * p];
    if p >= 16 && n >= 16 {
        trueno::blis::gemm_blis(p, p, n, xt, x_row, &mut gram, None)
            .map_err(|e| format!("Ridge Gram GEMM failed: {e}"))?;
    } else {
        for i in 0..p {
            let col_i = &xt[i * n..(i + 1) * n];
            gram[i * p + i] = ridge_dot_f32(col_i, col_i);
            for j in (i + 1)..p {
                let col_j = &xt[j * n..(j + 1) * n];
                let val = ridge_dot_f32(col_i, col_j);
                gram[i * p + j] = val;
                gram[j * p + i] = val;
            }
        }
    }
    Ok(gram)
}

/// Computes row-major column means and centered `(x_c, y_c, x_mean, y_mean)`.
fn ridge_center(x: &[f32], y: &[f32], n: usize, p: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>, f32) {
    let mut x_mean = vec![0.0f32; p];
    for row in x.chunks_exact(p) {
        for (m, &v) in x_mean.iter_mut().zip(row) {
            *m += v;
        }
    }
    let inv_n = 1.0 / n as f32;
    for m in &mut x_mean {
        *m *= inv_n;
    }
    let y_mean = y.iter().copied().sum::<f32>() * inv_n;

    let mut x_c = vec![0.0f32; n * p];
    for (dst_row, src_row) in x_c.chunks_exact_mut(p).zip(x.chunks_exact(p)) {
        for ((dst, &src), &m) in dst_row.iter_mut().zip(src_row).zip(&x_mean) {
            *dst = src - m;
        }
    }
    let y_c: Vec<f32> = y.iter().map(|&v| v - y_mean).collect();
    (x_c, y_c, x_mean, y_mean)
}

impl Estimator for Ridge {
    /// Fits the Ridge regression model using regularized normal equations.
    ///
    /// Solves: β = (X^T X + αI)^-1 X^T y (centered when `fit_intercept` is true,
    /// avoiding an explicit intercept column in the Gram matrix and Cholesky solve).
    ///
    /// # Errors
    ///
    /// Returns an error if input dimensions don't match or matrix is singular.
    fn fit(&mut self, x: &Matrix<f32>, y: &Vector<f32>) -> Result<()> {
        let (n_samples, n_features) = x.shape();

        if n_samples != y.len() {
            return Err("Number of samples must match target length".into());
        }

        if n_samples == 0 {
            return Err("Cannot fit with zero samples".into());
        }

        if n_features == 0 {
            self.intercept = if self.fit_intercept {
                y.as_slice().iter().copied().sum::<f32>() / n_samples as f32
            } else {
                0.0
            };
            self.coefficients = Some(Vector::from_vec(Vec::new()));
            return Ok(());
        }

        let (x_buf, y_buf, x_mean, y_mean) = if self.fit_intercept {
            let (xc, yc, xm, ym) = ridge_center(x.as_slice(), y.as_slice(), n_samples, n_features);
            (Some(xc), Some(yc), xm, ym)
        } else {
            (None, None, Vec::new(), 0.0)
        };
        let x_work = x_buf.as_deref().unwrap_or(x.as_slice());
        let y_work = y_buf.as_deref().unwrap_or(y.as_slice());

        // Transpose X to [n_features, n_samples] via BLIS transpose and form X^T X + alpha*I.
        let mut xt = vec![0.0f32; n_features * n_samples];
        trueno::blis::transpose::transpose(n_samples, n_features, x_work, &mut xt)
            .map_err(|e| format!("Ridge transpose failed: {e}"))?;
        let mut gram = ridge_gram_matrix(&xt, x_work, n_samples, n_features)?;
        for i in 0..n_features {
            gram[i * n_features + i] += self.alpha;
        }

        // Compute X^T y using contiguous 8-lane SIMD dots over rows of X^T.
        let xty_vec: Vec<f32> = (0..n_features)
            .map(|j| ridge_dot_f32(&xt[j * n_samples..(j + 1) * n_samples], y_work))
            .collect();

        let xtx = Matrix::from_vec(n_features, n_features, gram)?;
        let xty = Vector::from_vec(xty_vec);
        let beta = xtx.cholesky_solve(&xty)?;

        if self.fit_intercept {
            let mut intercept = y_mean;
            for (b, m) in beta.as_slice().iter().zip(&x_mean) {
                intercept -= b * m;
            }
            self.intercept = intercept;
        } else {
            self.intercept = 0.0;
        }
        self.coefficients = Some(beta);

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

/// Lasso regression with L1 regularization.
///
/// Fits a linear model with L1 penalty on coefficient magnitudes.
/// The optimization objective matches the scikit-learn convention:
///
/// ```text
/// minimize (1/(2*n_samples))*||y - Xβ||² + α*||β||₁
/// ```
///
/// where `α` (alpha) controls the regularization strength. The
/// `1/(2*n_samples)` data-fit normalization makes `α` scale-invariant in the
/// number of samples and identical to scikit-learn's `Lasso(alpha=α)`.
///
/// # Solver
///
/// Uses coordinate descent with soft-thresholding.
///
/// # When to use Lasso
///
/// - For automatic feature selection (produces sparse models)
/// - When you expect only a few features to be relevant
/// - When interpretability through sparsity is desired
///
/// # Examples
///
/// ```
/// use aprender::prelude::*;
/// use aprender::linear_model::Lasso;
///
/// // Data with some features
/// let x = Matrix::from_vec(5, 2, vec![
///     1.0, 2.0,
///     2.0, 3.0,
///     3.0, 4.0,
///     4.0, 5.0,
///     5.0, 6.0,
/// ]).expect("Valid matrix dimensions");
/// let y = Vector::from_slice(&[5.0, 8.0, 11.0, 14.0, 17.0]);
///
/// let mut model = Lasso::new(0.1);  // alpha = 0.1
/// model.fit(&x, &y).expect("Fit should succeed with valid data");
///
/// let predictions = model.predict(&x);
/// let r2 = model.score(&x, &y);
/// assert!(r2 > 0.9);
/// ```
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Lasso {
    /// Regularization strength (lambda/alpha).
    alpha: f32,
    /// Coefficients for features (excluding intercept).
    coefficients: Option<Vector<f32>>,
    /// Intercept (bias) term.
    intercept: f32,
    /// Whether to fit an intercept.
    fit_intercept: bool,
    /// Maximum number of iterations for coordinate descent.
    max_iter: usize,
    /// Tolerance for convergence.
    tol: f32,
}
