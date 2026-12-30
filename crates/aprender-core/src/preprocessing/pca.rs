
impl MinMaxScaler {
    /// Creates a new `MinMaxScaler` with default range [0, 1].
    #[must_use]
    pub fn new() -> Self {
        Self {
            data_min: None,
            data_max: None,
            feature_min: 0.0,
            feature_max: 1.0,
        }
    }

    /// Sets the target range for scaling.
    ///
    /// # Example
    ///
    /// ```
    /// use aprender::preprocessing::MinMaxScaler;
    ///
    /// let scaler = MinMaxScaler::new().with_range(-1.0, 1.0);
    /// ```
    #[must_use]
    pub fn with_range(mut self, min: f32, max: f32) -> Self {
        self.feature_min = min;
        self.feature_max = max;
        self
    }

    /// Returns the minimum value of each feature.
    ///
    /// # Panics
    ///
    /// Panics if the scaler is not fitted.
    #[must_use]
    pub fn data_min(&self) -> &[f32] {
        self.data_min
            .as_ref()
            .expect("Scaler not fitted. Call fit() first.")
    }

    /// Returns the maximum value of each feature.
    ///
    /// # Panics
    ///
    /// Panics if the scaler is not fitted.
    #[must_use]
    pub fn data_max(&self) -> &[f32] {
        self.data_max
            .as_ref()
            .expect("Scaler not fitted. Call fit() first.")
    }

    /// Returns true if the scaler has been fitted.
    #[must_use]
    pub fn is_fitted(&self) -> bool {
        self.data_min.is_some()
    }

    /// Transforms data back to original scale.
    ///
    /// # Errors
    ///
    /// Returns an error if the scaler is not fitted or dimensions mismatch.
    pub fn inverse_transform(&self, x: &Matrix<f32>) -> Result<Matrix<f32>> {
        let data_min = self
            .data_min
            .as_ref()
            .ok_or_else(|| AprenderError::from("Scaler not fitted"))?;
        let data_max = self
            .data_max
            .as_ref()
            .ok_or_else(|| AprenderError::from("Scaler not fitted"))?;

        let (n_samples, n_features) = x.shape();
        if n_features != data_min.len() {
            return Err("Feature dimension mismatch".into());
        }

        let feature_range = self.feature_max - self.feature_min;
        let mut result = vec![0.0; n_samples * n_features];

        for i in 0..n_samples {
            for j in 0..n_features {
                let val = x.get(i, j);
                let data_range = data_max[j] - data_min[j];

                let original = if data_range.abs() > 1e-10 {
                    (val - self.feature_min) / feature_range * data_range + data_min[j]
                } else {
                    data_min[j]
                };

                result[i * n_features + j] = original;
            }
        }

        Matrix::from_vec(n_samples, n_features, result).map_err(Into::into)
    }
}

// Contract: preprocessing-normalization-v1, equation = "minmax_scaler"
impl Transformer for MinMaxScaler {
    /// Computes the min and max of each feature.
    fn fit(&mut self, x: &Matrix<f32>) -> Result<()> {
        let (n_samples, n_features) = x.shape();

        if n_samples == 0 {
            return Err("Cannot fit with zero samples".into());
        }

        let mut data_min = vec![f32::INFINITY; n_features];
        let mut data_max = vec![f32::NEG_INFINITY; n_features];

        for i in 0..n_samples {
            for j in 0..n_features {
                let val = x.get(i, j);
                if val < data_min[j] {
                    data_min[j] = val;
                }
                if val > data_max[j] {
                    data_max[j] = val;
                }
            }
        }

        self.data_min = Some(data_min);
        self.data_max = Some(data_max);

        Ok(())
    }

    /// Scales the data to the target range.
    fn transform(&self, x: &Matrix<f32>) -> Result<Matrix<f32>> {
        let data_min = self
            .data_min
            .as_ref()
            .ok_or_else(|| AprenderError::from("Scaler not fitted"))?;
        let data_max = self
            .data_max
            .as_ref()
            .ok_or_else(|| AprenderError::from("Scaler not fitted"))?;

        let (n_samples, n_features) = x.shape();
        if n_features != data_min.len() {
            return Err("Feature dimension mismatch".into());
        }

        let feature_range = self.feature_max - self.feature_min;
        let mut result = vec![0.0; n_samples * n_features];

        for i in 0..n_samples {
            for j in 0..n_features {
                let val = x.get(i, j);
                let data_range = data_max[j] - data_min[j];

                let scaled = if data_range.abs() > 1e-10 {
                    (val - data_min[j]) / data_range * feature_range + self.feature_min
                } else {
                    self.feature_min
                };

                result[i * n_features + j] = scaled;
            }
        }

        Matrix::from_vec(n_samples, n_features, result).map_err(Into::into)
    }
}

/// Principal Component Analysis (PCA) for dimensionality reduction.
///
/// PCA reduces dimensionality by projecting data onto principal components
/// (directions of maximum variance).
///
/// # Example
///
/// ```
/// use aprender::preprocessing::PCA;
/// use aprender::traits::Transformer;
/// use aprender::primitives::Matrix;
///
/// let data = Matrix::from_vec(4, 3, vec![
///     1.0, 2.0, 3.0,
///     4.0, 5.0, 6.0,
///     7.0, 8.0, 9.0,
///     10.0, 11.0, 12.0,
/// ]).expect("valid matrix dimensions");
///
/// let mut pca = PCA::new(2); // Reduce to 2 components
/// let transformed = pca.fit_transform(&data).expect("fit_transform should succeed");
/// assert_eq!(transformed.shape(), (4, 2));
/// ```
#[derive(Debug, Clone)]
pub struct PCA {
    /// Number of components to keep.
    n_components: usize,
    /// Mean of each feature (computed during fit).
    mean: Option<Vec<f32>>,
    /// Principal components (eigenvectors).
    components: Option<Matrix<f32>>,
    /// Variance explained by each component.
    explained_variance: Option<Vec<f32>>,
    /// Ratio of variance explained by each component.
    explained_variance_ratio: Option<Vec<f32>>,
}

impl PCA {
    /// Creates a new PCA transformer.
    ///
    /// # Arguments
    ///
    /// * `n_components` - Number of principal components to keep
    #[must_use]
    pub fn new(n_components: usize) -> Self {
        Self {
            n_components,
            mean: None,
            components: None,
            explained_variance: None,
            explained_variance_ratio: None,
        }
    }

    /// Returns the variance explained by each component.
    #[must_use]
    pub fn explained_variance(&self) -> Option<&[f32]> {
        self.explained_variance.as_deref()
    }

    /// Returns the ratio of variance explained by each component.
    #[must_use]
    pub fn explained_variance_ratio(&self) -> Option<&[f32]> {
        self.explained_variance_ratio.as_deref()
    }

    /// Returns the principal components.
    #[must_use]
    pub fn components(&self) -> Option<&Matrix<f32>> {
        self.components.as_ref()
    }

    /// Reconstructs data from principal component space.
    ///
    /// # Errors
    ///
    /// Returns error if PCA is not fitted.
    pub fn inverse_transform(&self, x: &Matrix<f32>) -> Result<Matrix<f32>> {
        let components = self
            .components
            .as_ref()
            .ok_or_else(|| AprenderError::from("PCA not fitted"))?;
        let mean = self
            .mean
            .as_ref()
            .ok_or_else(|| AprenderError::from("PCA not fitted"))?;

        let (n_samples, n_components) = x.shape();
        let n_features = mean.len();

        if n_components != self.n_components {
            return Err("Input has wrong number of components".into());
        }

        // X_reconstructed = X_pca @ components + mean
        let mut result = vec![0.0; n_samples * n_features];
        if n_samples == 0 || n_features == 0 {
            return Matrix::from_vec(n_samples, n_features, result).map_err(Into::into);
        }

        let x_slice = x.as_slice();
        let comp_slice = components.as_slice();
        if n_samples >= 16 && n_components >= 4 && n_features >= 16 {
            pca_inverse_blis(
                x_slice,
                comp_slice,
                mean,
                &mut result,
                (n_samples, n_components, n_features),
            )?;
        } else {
            pca_inverse_axpy(
                x_slice,
                comp_slice,
                mean,
                &mut result,
                (n_components, n_features),
            );
        }

        Matrix::from_vec(n_samples, n_features, result).map_err(Into::into)
    }
}

/// Contiguous 8-lane unrolled f32 dot product for small PCA projections.
#[inline]
fn pca_dot_f32(a: &[f32], b: &[f32]) -> f32 {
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

/// BLIS GEMM path for `PCA::transform`: `result = (X - mean) @ components^T`.
fn pca_transform_blis(
    x_slice: &[f32],
    comp_slice: &[f32],
    mean: &[f32],
    result: &mut [f32],
    (n_samples, n_components, n_features): (usize, usize, usize),
) -> Result<()> {
    let mut x_centered = vec![0.0f32; n_samples * n_features];
    for (dst_row, src_row) in x_centered
        .chunks_exact_mut(n_features)
        .zip(x_slice.chunks_exact(n_features))
    {
        for ((dst, &src), &m) in dst_row.iter_mut().zip(src_row).zip(mean) {
            *dst = src - m;
        }
    }
    let mut comp_t = vec![0.0f32; n_features * n_components];
    trueno::blis::transpose::transpose(n_components, n_features, comp_slice, &mut comp_t)
        .map_err(|e| AprenderError::from(format!("PCA transform transpose failed: {e}")))?;
    trueno::blis::gemm_blis(
        n_samples,
        n_components,
        n_features,
        &x_centered,
        &comp_t,
        result,
        None,
    )
    .map_err(|e| AprenderError::from(format!("PCA transform GEMM failed: {e}")))
}

/// Row-buffered 8-lane dot path for small `PCA::transform` inputs.
fn pca_transform_small(
    x_slice: &[f32],
    comp_slice: &[f32],
    mean: &[f32],
    result: &mut [f32],
    (n_components, n_features): (usize, usize),
) {
    let mut centered_row = vec![0.0f32; n_features];
    for (out_row, src_row) in result
        .chunks_exact_mut(n_components)
        .zip(x_slice.chunks_exact(n_features))
    {
        for ((dst, &src), &m) in centered_row.iter_mut().zip(src_row).zip(mean) {
            *dst = src - m;
        }
        for (out_val, comp_row) in out_row.iter_mut().zip(comp_slice.chunks_exact(n_features)) {
            *out_val = pca_dot_f32(&centered_row, comp_row);
        }
    }
}

/// BLIS GEMM path for `PCA::inverse_transform`: `result = X_pca @ components + mean`.
fn pca_inverse_blis(
    x_slice: &[f32],
    comp_slice: &[f32],
    mean: &[f32],
    result: &mut [f32],
    (n_samples, n_components, n_features): (usize, usize, usize),
) -> Result<()> {
    trueno::blis::gemm_blis(
        n_samples,
        n_features,
        n_components,
        x_slice,
        comp_slice,
        result,
        None,
    )
    .map_err(|e| AprenderError::from(format!("PCA inverse_transform GEMM failed: {e}")))?;
    for row in result.chunks_exact_mut(n_features) {
        for (dst, &m) in row.iter_mut().zip(mean) {
            *dst += m;
        }
    }
    Ok(())
}

/// Cache-friendly i-k-j AXPY path for small `PCA::inverse_transform` inputs.
fn pca_inverse_axpy(
    x_slice: &[f32],
    comp_slice: &[f32],
    mean: &[f32],
    result: &mut [f32],
    (n_components, n_features): (usize, usize),
) {
    for (out_row, x_row) in result
        .chunks_exact_mut(n_features)
        .zip(x_slice.chunks_exact(n_components))
    {
        out_row.copy_from_slice(mean);
        for (k, &x_ik) in x_row.iter().enumerate() {
            let comp_row = &comp_slice[k * n_features..(k + 1) * n_features];
            for (dst, &c_kj) in out_row.iter_mut().zip(comp_row) {
                *dst += x_ik * c_kj;
            }
        }
    }
}

/// Values of `centered` read per pass over the covariance: 256 KiB, so the
/// samples of one pass stay in L2 while every output row is updated.
const COVARIANCE_BLOCK_VALUES: usize = 32 * 1024;

/// Columns summed together, so that their sums stay in registers for a pass.
const COVARIANCE_LANES: usize = 8;

/// Multiply-adds in one pass below which it stays on the calling thread.
#[cfg(feature = "parallel")]
const COVARIANCE_PARALLEL_MIN_OPS: usize = 256 * 1024;

/// Adds `sample[i] * sample[j]` to `sums_row[j]` for all samples and `j >= i`.
fn add_cross_products(sums_row: &mut [f64], i: usize, samples: &[f64], n_features: usize) {
    let mut j = i;
    let mut groups = sums_row[i..].chunks_exact_mut(COVARIANCE_LANES);
    for group in &mut groups {
        let mut sums = [0.0_f64; COVARIANCE_LANES];
        sums.copy_from_slice(group);
        for sample in samples.chunks_exact(n_features) {
            let x_i = sample[i];
            // An array, because the known length is what lets the loop use SIMD
            let values: &[f64; COVARIANCE_LANES] = sample[j..j + COVARIANCE_LANES]
                .try_into()
                .expect("the slice has COVARIANCE_LANES values");
            for (sum, &x_j) in sums.iter_mut().zip(values) {
                *sum += x_i * x_j;
            }
        }
        group.copy_from_slice(&sums);
        j += COVARIANCE_LANES;
    }
    for sum in groups.into_remainder() {
        for sample in samples.chunks_exact(n_features) {
            *sum += sample[i] * sample[j];
        }
        j += 1;
    }
}

/// Covariance `centered^T * centered / (n_samples - 1)` of row-major data.
///
/// Reads the samples row by row and forms the upper triangle only. Each f64
/// accumulator belongs to one output row and receives its products in sample
/// order, so neither the blocking nor the thread count changes the sums.
fn covariance(centered: &[f64], n_samples: usize, n_features: usize) -> Vec<f32> {
    if n_features == 0 {
        return Vec::new();
    }

    let mut sums = vec![0.0_f64; n_features * n_features];
    let block_rows = (COVARIANCE_BLOCK_VALUES / n_features).max(1);
    for block in centered.chunks(block_rows * n_features) {
        let add_block = |(i, sums_row): (usize, &mut [f64])| {
            add_cross_products(sums_row, i, block, n_features);
        };

        #[cfg(feature = "parallel")]
        if block.len() * n_features / 2 >= COVARIANCE_PARALLEL_MIN_OPS {
            use rayon::prelude::*;
            sums.par_chunks_mut(n_features)
                .enumerate()
                .for_each(add_block);
            continue;
        }

        sums.chunks_mut(n_features).enumerate().for_each(add_block);
    }

    let mut cov = vec![0.0_f32; n_features * n_features];
    for i in 0..n_features {
        for j in i..n_features {
            let value = (sums[i * n_features + j] / (n_samples - 1) as f64) as f32;
            cov[i * n_features + j] = value;
            cov[j * n_features + i] = value;
        }
    }
    cov
}

// Contract: pca-v1, equation = "pca_transform"
impl Transformer for PCA {
    fn fit(&mut self, x: &Matrix<f32>) -> Result<()> {
        use trueno::SymmetricEigen;

        let (n_samples, n_features) = x.shape();

        if self.n_components > n_features {
            return Err("n_components cannot exceed number of features".into());
        }

        // Compute mean in row-major order (cache-friendly, auto-vectorized).
        // OBLIG-PCA-F64-ACCUM: accumulate the per-feature sum in f64 (numpy/sklearn use a
        // float64 accumulator even for float32 input) so the mean of large-magnitude data
        // does not lose precision. The stored mean stays f32 (public API unchanged).
        let x_slice = x.as_slice();
        let mut mean_sums = vec![0.0_f64; n_features];
        if n_features > 0 {
            for row in x_slice.chunks_exact(n_features) {
                for (sum, &val) in mean_sums.iter_mut().zip(row) {
                    *sum += f64::from(val);
                }
            }
        }
        let mean: Vec<f32> = mean_sums
            .iter()
            .map(|&sum| (sum / n_samples as f64) as f32)
            .collect();

        // Center the data in f64 against the f64-derived mean so the centered residuals
        // (which can be tiny relative to the raw values) keep full precision before the
        // covariance cross-products are formed.
        let mut centered = vec![0.0_f64; n_samples * n_features];
        if n_features > 0 {
            let mean_f64: Vec<f64> = mean.iter().map(|&m| f64::from(m)).collect();
            for (dst_row, src_row) in centered
                .chunks_exact_mut(n_features)
                .zip(x_slice.chunks_exact(n_features))
            {
                for ((dst, &src), &m) in dst_row.iter_mut().zip(src_row).zip(&mean_f64) {
                    *dst = f64::from(src) - m;
                }
            }
        }

        // Compute covariance matrix: Σ = (X^T X) / (n-1).
        // OBLIG-PCA-F64-ACCUM: accumulate the cross-products in f64; without this the
        // covariance of ill-conditioned data collapses to noise (or goes negative) in f32.
        let cov = covariance(&centered, n_samples, n_features);

        // Convert to trueno Matrix for eigendecomposition
        let cov_matrix = trueno::Matrix::from_vec(n_features, n_features, cov)
            .map_err(|e| format!("Failed to create covariance matrix: {e}"))?;
        let eigen = SymmetricEigen::new(&cov_matrix)
            .map_err(|e| format!("Eigendecomposition failed: {e}"))?;

        // trueno returns eigenvalues in descending order (largest first) - perfect for PCA
        let eigenvalues = eigen.eigenvalues();
        let eigenvectors = eigen.eigenvectors();

        // Select top n_components (already sorted descending)
        let mut components_data = vec![0.0; self.n_components * n_features];
        let mut explained_variance = vec![0.0; self.n_components];

        for i in 0..self.n_components {
            explained_variance[i] = eigenvalues[i];
            for j in 0..n_features {
                // trueno eigenvectors: columns are eigenvectors, access with get(row, col)
                components_data[i * n_features + j] = *eigenvectors
                    .get(j, i)
                    .ok_or_else(|| format!("Invalid eigenvector index ({j}, {i})"))?;
            }
        }

        // Compute explained variance ratio
        let total_variance: f32 = eigenvalues.iter().copied().sum();
        let explained_variance_ratio: Vec<f32> = explained_variance
            .iter()
            .map(|&v| v / total_variance)
            .collect();

        self.mean = Some(mean);
        self.components = Some(Matrix::from_vec(
            self.n_components,
            n_features,
            components_data,
        )?);
        self.explained_variance = Some(explained_variance);
        self.explained_variance_ratio = Some(explained_variance_ratio);

        Ok(())
    }

    fn transform(&self, x: &Matrix<f32>) -> Result<Matrix<f32>> {
        let components = self
            .components
            .as_ref()
            .ok_or_else(|| AprenderError::from("PCA not fitted"))?;
        let mean = self
            .mean
            .as_ref()
            .ok_or_else(|| AprenderError::from("PCA not fitted"))?;

        let (n_samples, n_features) = x.shape();

        if n_features != mean.len() {
            return Err("Input has wrong number of features".into());
        }

        // Project onto principal components: X_pca = (X - mean) @ components^T
        let mut result = vec![0.0; n_samples * self.n_components];
        if n_samples == 0 || self.n_components == 0 || n_features == 0 {
            return Matrix::from_vec(n_samples, self.n_components, result).map_err(Into::into);
        }

        let x_slice = x.as_slice();
        let comp_slice = components.as_slice();
        if n_samples >= 16 && self.n_components >= 4 && n_features >= 16 {
            pca_transform_blis(
                x_slice,
                comp_slice,
                mean,
                &mut result,
                (n_samples, self.n_components, n_features),
            )?;
        } else {
            pca_transform_small(
                x_slice,
                comp_slice,
                mean,
                &mut result,
                (self.n_components, n_features),
            );
        }

        Matrix::from_vec(n_samples, self.n_components, result).map_err(Into::into)
    }
}

#[cfg(test)]
#[path = "tests_pca_contract.rs"]
mod tests_pca_contract;

#[cfg(test)]
#[path = "tests_pca_covariance.rs"]
mod tests_pca_covariance;
