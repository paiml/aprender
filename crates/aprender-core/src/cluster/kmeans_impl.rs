
impl KMeans {
    /// Creates a new K-Means with the specified number of clusters.
    #[must_use]
    pub fn new(n_clusters: usize) -> Self {
        Self {
            n_clusters,
            max_iter: 300,
            tol: 1e-4,
            random_state: None,
            centroids: None,
            labels: None,
            inertia: 0.0,
            n_iter: 0,
        }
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

    /// Sets the random seed for reproducibility.
    #[must_use]
    pub fn with_random_state(mut self, seed: u64) -> Self {
        self.random_state = Some(seed);
        self
    }

    /// Returns the cluster centroids.
    ///
    /// # Panics
    ///
    /// Panics if model is not fitted.
    #[must_use]
    pub fn centroids(&self) -> &Matrix<f32> {
        self.centroids
            .as_ref()
            .expect("Model not fitted. Call fit() first.")
    }

    /// Returns the inertia (within-cluster sum of squares).
    #[must_use]
    pub fn inertia(&self) -> f32 {
        self.inertia
    }

    /// Returns the number of iterations run.
    #[must_use]
    pub fn n_iter(&self) -> usize {
        self.n_iter
    }

    /// Returns true if the model has been fitted.
    #[must_use]
    pub fn is_fitted(&self) -> bool {
        self.centroids.is_some()
    }

    /// Returns the number of clusters.
    #[must_use]
    pub fn n_clusters(&self) -> usize {
        self.n_clusters
    }

    /// Returns the maximum number of iterations.
    #[must_use]
    pub fn max_iter(&self) -> usize {
        self.max_iter
    }

    /// Returns the convergence tolerance.
    #[must_use]
    pub fn tol(&self) -> f32 {
        self.tol
    }

    /// Returns the random state.
    #[must_use]
    pub fn random_state(&self) -> Option<u64> {
        self.random_state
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

    /// Saves the K-Means model to a `SafeTensors` file.
    ///
    /// # Arguments
    ///
    /// * `path` - Path where the `SafeTensors` file will be saved
    ///
    /// # Errors
    ///
    /// Returns an error if the model is unfitted or if saving fails.
    pub fn save_safetensors<P: AsRef<Path>>(&self, path: P) -> std::result::Result<(), String> {
        use crate::serialization::safetensors;
        use std::collections::BTreeMap;

        // Check if model is fitted
        let centroids = self
            .centroids
            .as_ref()
            .ok_or("Cannot save unfitted model. Call fit() first.")?;

        let mut tensors = BTreeMap::new();

        // Save centroids matrix as flat array
        let (n_clusters, n_features) = centroids.shape();
        let mut centroids_data = Vec::with_capacity(n_clusters * n_features);
        for i in 0..n_clusters {
            for j in 0..n_features {
                centroids_data.push(centroids.get(i, j));
            }
        }
        tensors.insert(
            "centroids".to_string(),
            (centroids_data, vec![n_clusters, n_features]),
        );

        // Save hyperparameters
        tensors.insert(
            "n_clusters".to_string(),
            (vec![self.n_clusters as f32], vec![1]),
        );
        tensors.insert(
            "max_iter".to_string(),
            (vec![self.max_iter as f32], vec![1]),
        );
        tensors.insert("tol".to_string(), (vec![self.tol], vec![1]));

        let random_state_val = if let Some(state) = self.random_state {
            state as f32
        } else {
            -1.0
        };
        tensors.insert(
            "random_state".to_string(),
            (vec![random_state_val], vec![1]),
        );

        // Save metadata
        tensors.insert("inertia".to_string(), (vec![self.inertia], vec![1]));
        tensors.insert("n_iter".to_string(), (vec![self.n_iter as f32], vec![1]));

        safetensors::save_safetensors(path, &tensors)?;
        Ok(())
    }

    /// Loads a K-Means model from a `SafeTensors` file.
    ///
    /// # Arguments
    ///
    /// * `path` - Path to the `SafeTensors` file
    ///
    /// # Errors
    ///
    /// Returns an error if loading fails or if the file format is invalid.
    pub fn load_safetensors<P: AsRef<Path>>(path: P) -> std::result::Result<Self, String> {
        use crate::serialization::safetensors;

        // Load SafeTensors file
        let (metadata, raw_data) = safetensors::load_safetensors(path)?;

        // Extract centroids tensor
        let centroids_meta = metadata
            .get("centroids")
            .ok_or("Missing 'centroids' tensor in SafeTensors file")?;
        let centroids_data = safetensors::extract_tensor(&raw_data, centroids_meta)?;

        // Get shape from metadata
        let shape = &centroids_meta.shape;
        if shape.len() != 2 {
            return Err("Invalid centroids tensor shape".to_string());
        }
        let n_clusters_from_shape = shape[0];
        let n_features = shape[1];

        // Reconstruct centroids matrix
        let centroids = Matrix::from_vec(n_clusters_from_shape, n_features, centroids_data)
            .map_err(|e| format!("Failed to reconstruct centroids matrix: {e}"))?;

        // Load hyperparameters
        let n_clusters_meta = metadata
            .get("n_clusters")
            .ok_or("Missing 'n_clusters' tensor")?;
        let n_clusters_data = safetensors::extract_tensor(&raw_data, n_clusters_meta)?;
        let n_clusters = n_clusters_data[0] as usize;

        let max_iter_meta = metadata
            .get("max_iter")
            .ok_or("Missing 'max_iter' tensor")?;
        let max_iter_data = safetensors::extract_tensor(&raw_data, max_iter_meta)?;
        let max_iter = max_iter_data[0] as usize;

        let tol_meta = metadata.get("tol").ok_or("Missing 'tol' tensor")?;
        let tol_data = safetensors::extract_tensor(&raw_data, tol_meta)?;
        let tol = tol_data[0];

        let random_state_meta = metadata
            .get("random_state")
            .ok_or("Missing 'random_state' tensor")?;
        let random_state_data = safetensors::extract_tensor(&raw_data, random_state_meta)?;
        let random_state = if random_state_data[0] < 0.0 {
            None
        } else {
            Some(random_state_data[0] as u64)
        };

        // Load metadata
        let inertia_meta = metadata.get("inertia").ok_or("Missing 'inertia' tensor")?;
        let inertia_data = safetensors::extract_tensor(&raw_data, inertia_meta)?;
        let inertia = inertia_data[0];

        let n_iter_meta = metadata.get("n_iter").ok_or("Missing 'n_iter' tensor")?;
        let n_iter_data = safetensors::extract_tensor(&raw_data, n_iter_meta)?;
        let n_iter = n_iter_data[0] as usize;

        Ok(Self {
            n_clusters,
            max_iter,
            tol,
            random_state,
            centroids: Some(centroids),
            labels: None, // Training labels not serialized
            inertia,
            n_iter,
        })
    }

    /// Initializes centroids using k-means++ algorithm.
    fn kmeans_plusplus_init(&self, x: &Matrix<f32>) -> Matrix<f32> {
        let (n_samples, n_features) = x.shape();
        let mut centroids_data = Vec::with_capacity(self.n_clusters * n_features);

        let seed = self.random_state.unwrap_or(42);
        let first_idx = (seed as usize) % n_samples;
        append_row(&mut centroids_data, x, first_idx, n_features);

        // Distance from each sample to the nearest centroid chosen so far
        let mut min_distances = vec![f32::INFINITY; n_samples];
        for _ in 1..self.n_clusters {
            let newest = &centroids_data[centroids_data.len() - n_features..];
            lower_min_distances_sq(&mut min_distances, x, newest);
            let max_idx = argmax(&min_distances);
            append_row(&mut centroids_data, x, max_idx, n_features);
        }

        Matrix::from_vec(self.n_clusters, n_features, centroids_data)
            .expect("Centroid matrix dimensions match allocated data length")
    }

    /// Assigns each sample to the nearest centroid.
    fn assign_labels(&self, x: &Matrix<f32>, centroids: &Matrix<f32>) -> Vec<usize> {
        let (n_samples, n_features) = x.shape();
        let mut labels = vec![0; n_samples];
        if n_samples == 0 || self.n_clusters == 0 {
            return labels;
        }
        assert_eq!(
            n_features,
            centroids.n_cols(),
            "Vector lengths must match for subtraction"
        );
        let rows = &centroids.as_slice()[..self.n_clusters * n_features];
        let by_feature = compares_by_feature(self.n_clusters, n_features, n_samples)
            .then(|| centroids_by_feature(rows, self.n_clusters));
        // Labels the samples from row `first` on
        let assign = |first: usize, labels: &mut [usize]| match &by_feature {
            Some(by_feature) => assign_by_feature(x, by_feature, self.n_clusters, first, labels),
            None => assign_by_row(x, rows, self.n_clusters, first, labels),
        };

        #[cfg(feature = "parallel")]
        {
            use rayon::prelude::*;
            let chunk_ops = assign_chunk_ops(by_feature.is_some());
            if n_samples * rows.len() >= ASSIGN_MIN_PARALLEL_OPS {
                let chunk_samples = (chunk_ops / rows.len()).max(1);
                labels
                    .par_chunks_mut(chunk_samples)
                    .enumerate()
                    .for_each(|(chunk, labels)| assign(chunk * chunk_samples, labels));
                return labels;
            }
        }

        assign(0, &mut labels);
        labels
    }

    /// Updates centroids as the mean of assigned samples.
    fn update_centroids(&self, x: &Matrix<f32>, labels: &[usize]) -> Matrix<f32> {
        let (_, n_features) = x.shape();
        let mut new_centroids = vec![0.0; self.n_clusters * n_features];
        let mut counts = vec![0usize; self.n_clusters];

        // Sum points in each cluster using contiguous row slices (exact sample order).
        if n_features > 0 {
            let x_slice = x.as_slice();
            for (x_row, &label) in x_slice.chunks_exact(n_features).zip(labels) {
                counts[label] += 1;
                let dst_row = &mut new_centroids[label * n_features..(label + 1) * n_features];
                for (dst, &val) in dst_row.iter_mut().zip(x_row) {
                    *dst += val;
                }
            }
            for (dst_row, &count) in new_centroids
                .chunks_exact_mut(n_features)
                .zip(&counts)
            {
                if count > 0 {
                    let denom = count as f32;
                    for dst in dst_row {
                        *dst /= denom;
                    }
                }
            }
        }

        Matrix::from_vec(self.n_clusters, n_features, new_centroids)
            .expect("Updated centroid matrix dimensions match preallocated vector length")
    }

    /// Checks if centroids have converged.
    pub(crate) fn centroids_converged(&self, old: &Matrix<f32>, new: &Matrix<f32>) -> bool {
        let (_, n_features) = old.shape();
        if n_features == 0 {
            return true;
        }
        let tol_sq = self.tol * self.tol;
        for (old_row, new_row) in old
            .as_slice()
            .chunks_exact(n_features)
            .zip(new.as_slice().chunks_exact(n_features))
        {
            let mut dist_sq = 0.0f32;
            for (&o, &n) in old_row.iter().zip(new_row) {
                let diff = o - n;
                dist_sq += diff * diff;
            }
            if dist_sq > tol_sq {
                return false;
            }
        }

        true
    }
}

impl UnsupervisedEstimator for KMeans {
    type Labels = Vec<usize>;

    /// Fits the K-Means model to data.
    ///
    /// # Errors
    ///
    /// Returns an error if:
    /// - Data has fewer samples than clusters
    /// - Data is empty
    #[provable_contracts_macros::contract("kmeans-kernel-v1", equation = "update")]
    fn fit(&mut self, x: &Matrix<f32>) -> Result<()> {
        let n_samples = x.n_rows();

        if n_samples == 0 {
            return Err("Cannot fit with zero samples".into());
        }

        if n_samples < self.n_clusters {
            return Err("Number of samples must be >= number of clusters".into());
        }

        // Initialize centroids using k-means++
        let mut centroids = self.kmeans_plusplus_init(x);

        let mut labels = vec![0; n_samples];

        for iter in 0..self.max_iter {
            // Assign samples to nearest centroid
            labels = self.assign_labels(x, &centroids);

            // Update centroids
            let new_centroids = self.update_centroids(x, &labels);

            // Check convergence
            if self.centroids_converged(&centroids, &new_centroids) {
                self.n_iter = iter + 1;
                centroids = new_centroids;
                break;
            }

            centroids = new_centroids;
            self.n_iter = iter + 1;
        }

        // Compute final inertia
        self.inertia = inertia(x, &centroids, &labels);
        self.labels = Some(labels);
        self.centroids = Some(centroids);

        Ok(())
    }

    /// Predicts cluster labels for new data.
    #[provable_contracts_macros::contract("kmeans-kernel-v1", equation = "assignment")]
    fn predict(&self, x: &Matrix<f32>) -> Vec<usize> {
        let centroids = self
            .centroids
            .as_ref()
            .expect("Model not fitted. Call fit() first.");

        self.assign_labels(x, centroids)
    }
}

/// Samples x clusters x features below which assignment stays on one thread. By
/// row that is about half a millisecond; waking idle threads costs a good part of it.
#[cfg(feature = "parallel")]
const ASSIGN_MIN_PARALLEL_OPS: usize = 512 * 1024;

/// Samples x clusters x features for one parallel task. Four of them take about
/// as long by feature as one does by row.
#[cfg(feature = "parallel")]
fn assign_chunk_ops(by_feature: bool) -> usize {
    if by_feature {
        128 * 1024
    } else {
        32 * 1024
    }
}

/// Whether to advance the distances to all clusters together, one feature at a
/// time, rather than to compare whole rows. Both ways give the same distances.
///
/// The register-tiled 4-sample x 8-cluster kernel pays off as soon as there are
/// at least 4 clusters and 16 samples.
fn compares_by_feature(n_clusters: usize, _n_features: usize, n_samples: usize) -> bool {
    n_samples >= 16 && n_clusters >= 4
}

/// Centroid rows in feature-major order: feature `j` of all clusters is
/// `[j * n_clusters..(j + 1) * n_clusters]`.
fn centroids_by_feature(rows: &[f32], n_clusters: usize) -> Vec<f32> {
    // Small blocks: both strides can be a large power of two, and whole columns
    // would then compete for a few cache sets.
    const BLOCK: usize = 16;
    let n_features = rows.len() / n_clusters;
    let mut by_feature = vec![0.0; rows.len()];
    for k0 in (0..n_clusters).step_by(BLOCK) {
        for j0 in (0..n_features).step_by(BLOCK) {
            for k in k0..(k0 + BLOCK).min(n_clusters) {
                for j in j0..(j0 + BLOCK).min(n_features) {
                    by_feature[j * n_clusters + k] = rows[k * n_features + j];
                }
            }
        }
    }
    by_feature
}

/// Labels the samples from row `first` on, comparing each with one centroid
/// after the other.
fn assign_by_row(
    x: &Matrix<f32>,
    rows: &[f32],
    n_clusters: usize,
    first: usize,
    labels: &mut [usize],
) {
    let n_features = x.n_cols();
    for (i, label) in labels.iter_mut().enumerate() {
        let point = &x.as_slice()[(first + i) * n_features..][..n_features];
        *label = nearest(n_clusters, |k| {
            squared_distance(point, &rows[k * n_features..][..n_features])
        });
    }
}

/// Updates `min_dist`/`min_cluster` for 4 samples from a register block of `len` clusters.
#[inline]
fn reduce_block_4(
    d: &[[f32; 8]; 4],
    k0: usize,
    len: usize,
    min_dist: &mut [f32; 4],
    min_cluster: &mut [usize; 4],
) {
    for s in 0..4 {
        let mut md = min_dist[s];
        let mut mc = min_cluster[s];
        for lane in 0..len {
            let dist = d[s][lane];
            if dist < md {
                md = dist;
                mc = k0 + lane;
            }
        }
        min_dist[s] = md;
        min_cluster[s] = mc;
    }
}

/// Computes squared distances for 4 samples against 8 contiguous clusters in
/// exact feature order `j = 0..n_features`, keeping all 32 accumulators in
/// SIMD registers and reusing each centroid load 4x.
#[inline]
fn dist_tile_4x8(
    pts: [&[f32]; 4],
    by_feature: &[f32],
    n_clusters: usize,
    k0: usize,
) -> [[f32; 8]; 4] {
    let mut d = [[0.0f32; 8]; 4];
    for j in 0..pts[0].len() {
        let c: &[f32; 8] = by_feature[j * n_clusters + k0..j * n_clusters + k0 + 8]
            .try_into()
            .expect("8-cluster tile slice");
        let v = [pts[0][j], pts[1][j], pts[2][j], pts[3][j]];
        for s in 0..4 {
            for lane in 0..8 {
                let diff = v[s] - c[lane];
                d[s][lane] += diff * diff;
            }
        }
    }
    d
}

/// Tail helper for 4 samples against `rem < 8` remaining clusters.
#[inline]
fn dist_tile_4x_rem(
    pts: [&[f32]; 4],
    by_feature: &[f32],
    n_clusters: usize,
    k0: usize,
    rem: usize,
) -> [[f32; 8]; 4] {
    let mut d = [[0.0f32; 8]; 4];
    for j in 0..pts[0].len() {
        let c = &by_feature[j * n_clusters + k0..j * n_clusters + k0 + rem];
        let v = [pts[0][j], pts[1][j], pts[2][j], pts[3][j]];
        for s in 0..4 {
            for lane in 0..rem {
                let diff = v[s] - c[lane];
                d[s][lane] += diff * diff;
            }
        }
    }
    d
}

/// Assigns 4 samples simultaneously using 4x8 register tiling over `by_feature`.
#[inline]
fn assign_four_samples(
    pts: [&[f32]; 4],
    by_feature: &[f32],
    n_clusters: usize,
    out_labels: &mut [usize],
) {
    let mut min_dist = [f32::INFINITY; 4];
    let mut min_cluster = [0usize; 4];
    let mut k0 = 0;
    while k0 + 8 <= n_clusters {
        let d = dist_tile_4x8(pts, by_feature, n_clusters, k0);
        reduce_block_4(&d, k0, 8, &mut min_dist, &mut min_cluster);
        k0 += 8;
    }
    let rem = n_clusters - k0;
    if rem > 0 {
        let d = dist_tile_4x_rem(pts, by_feature, n_clusters, k0, rem);
        reduce_block_4(&d, k0, rem, &mut min_dist, &mut min_cluster);
    }
    out_labels[..4].copy_from_slice(&min_cluster);
}

/// Labels the samples from row `first` on, comparing each with all centroids
/// together using 4-sample x 8-cluster register tiling.
fn assign_by_feature(
    x: &Matrix<f32>,
    by_feature: &[f32],
    n_clusters: usize,
    first: usize,
    labels: &mut [usize],
) {
    let n_features = x.n_cols();
    let x_slice = x.as_slice();
    let mut i = 0;
    while i + 4 <= labels.len() {
        let base = (first + i) * n_features;
        let pts = [
            &x_slice[base..base + n_features],
            &x_slice[base + n_features..base + 2 * n_features],
            &x_slice[base + 2 * n_features..base + 3 * n_features],
            &x_slice[base + 3 * n_features..base + 4 * n_features],
        ];
        assign_four_samples(pts, by_feature, n_clusters, &mut labels[i..i + 4]);
        i += 4;
    }
    if i < labels.len() {
        let mut distances = vec![0.0; n_clusters];
        for (offset, label) in labels[i..].iter_mut().enumerate() {
            let point = &x_slice[(first + i + offset) * n_features..][..n_features];
            squared_distances(point, by_feature, &mut distances);
            *label = nearest(n_clusters, |k| distances[k]);
        }
    }
}

/// Squared distances from `point` to all clusters.
///
/// Each one adds its terms in feature order, so it has the same bits as
/// [`squared_distance`], but the inner loop over clusters can use SIMD.
#[allow(clippy::needless_range_loop)] // zip is a call per feature without LTO
fn squared_distances(point: &[f32], by_feature: &[f32], distances: &mut [f32]) {
    let n_clusters = distances.len();
    distances.fill(0.0);
    for (j, &value) in point.iter().enumerate() {
        let centers = &by_feature[j * n_clusters..][..n_clusters];
        for k in 0..n_clusters {
            let diff = value - centers[k];
            distances[k] += diff * diff;
        }
    }
}

/// Cluster with the smallest distance. Ties resolve to the first one, and NaN
/// is never the smallest.
fn nearest(n_clusters: usize, distance: impl Fn(usize) -> f32) -> usize {
    let mut min_dist = f32::INFINITY;
    let mut min_cluster = 0;
    for k in 0..n_clusters {
        let dist = distance(k);
        if dist < min_dist {
            min_dist = dist;
            min_cluster = k;
        }
    }
    min_cluster
}

/// Append the `row`-th row of `x` to the flat centroid buffer.
fn append_row(centroids_data: &mut Vec<f32>, x: &Matrix<f32>, row: usize, n_features: usize) {
    let start = row * n_features;
    centroids_data.extend_from_slice(&x.as_slice()[start..start + n_features]);
}

/// Squared Euclidean distance between two rows, summed in feature order.
fn squared_distance(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(a, b)| {
            let diff = a - b;
            diff * diff
        })
        .sum()
}

/// Lowers each sample's squared distance to its nearest centroid by `centroid`.
fn lower_min_distances_sq(min_distances: &mut [f32], x: &Matrix<f32>, centroid: &[f32]) {
    let n_features = centroid.len();
    for (i, min_dist) in min_distances.iter_mut().enumerate() {
        let dist_sq = squared_distance(&x.as_slice()[i * n_features..][..n_features], centroid);
        if dist_sq < *min_dist {
            *min_dist = dist_sq;
        }
    }
}

/// Index of the maximum element. Ties resolve to the first occurrence.
fn argmax(values: &[f32]) -> usize {
    let mut max_val = 0.0;
    let mut max_idx = 0;
    for (i, &v) in values.iter().enumerate() {
        if v > max_val {
            max_val = v;
            max_idx = i;
        }
    }
    max_idx
}
