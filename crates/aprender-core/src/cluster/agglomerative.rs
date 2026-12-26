//! Agglomerative (bottom-up) hierarchical clustering.
//!
//! Builds a tree of clusters (dendrogram) by iteratively merging
//! closest clusters using various linkage methods.

use crate::error::Result;
use crate::primitives::Matrix;
use crate::traits::UnsupervisedEstimator;
use serde::{Deserialize, Serialize};

/// Linkage methods for hierarchical clustering.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Linkage {
    /// Minimum distance between clusters (single linkage).
    Single,
    /// Maximum distance between clusters (complete linkage).
    Complete,
    /// Average distance between all pairs (average linkage).
    Average,
    /// Minimize within-cluster variance (Ward's method).
    Ward,
}

/// Dendrogram merge record.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Merge {
    /// Clusters being merged.
    pub clusters: (usize, usize),
    /// Distance at which merge occurs.
    pub distance: f32,
    /// New cluster size after merge.
    pub size: usize,
}

/// A linkage together with what it needs to update distances after a merge.
enum LinkageState {
    Single,
    Complete,
    /// Distances between single points.
    Average(Vec<Vec<f32>>),
    /// Centroid of each cluster.
    Ward(Vec<Vec<f32>>),
}

impl LinkageState {
    /// Distance between the freshly merged cluster `i` (which absorbed `j`)
    /// and another cluster `k`.
    fn merged_distance(
        &self,
        distances: &[Vec<f32>],
        clusters: &[Vec<usize>],
        (i, j): (usize, usize),
        k: usize,
    ) -> f32 {
        match self {
            // The extreme over all point pairs is the extreme of the two
            // previous distances. `min` and `max` ignore NaN, so the starting
            // value matters when a point distance is NaN.
            Self::Single => f32::INFINITY.min(distances[i][k]).min(distances[j][k]),
            Self::Complete => 0.0_f32.max(distances[i][k]).max(distances[j][k]),
            Self::Average(points) => {
                // Summed in member order: f32 addition is order-sensitive.
                let sum: f32 = clusters[i]
                    .iter()
                    .flat_map(|&a| clusters[k].iter().map(move |&b| points[a][b]))
                    .sum();
                sum / (clusters[i].len() * clusters[k].len()) as f32
            }
            Self::Ward(centroids) => {
                let centroid_dist =
                    crate::nn::functional::euclidean_distance(&centroids[i], &centroids[k]);
                let n1 = clusters[i].len() as f32;
                let n2 = clusters[k].len() as f32;
                // Lance-Williams Ward inter-cluster distance (scipy/sklearn):
                //   d(A, B) = sqrt(2 * |A| * |B| / (|A| + |B|)) * ||c_A - c_B||_2
                // Reduces to plain Euclidean for singleton merges (sqrt(2*1*1/2) = 1),
                // consistent with the raw initial distance matrix. PMAT-849.
                (2.0 * n1 * n2 / (n1 + n2)).sqrt() * centroid_dist
            }
        }
    }
}

/// For each cluster, the closest active cluster with a larger index.
///
/// Finding the next pair to merge then costs O(n) instead of a scan of the
/// whole distance matrix. The pair is the first one in (row, column) order
/// that has the smallest distance, as in a full scan with `<`.
struct NearestLater {
    /// `(distance, column)` per row; the distance is infinite when the row is
    /// inactive or has no finite distance.
    rows: Vec<(f32, usize)>,
}

impl NearestLater {
    fn new(distances: &[Vec<f32>], active: &[bool]) -> Self {
        let rows = (0..distances.len())
            .map(|row| Self::scan_row(distances, active, row))
            .collect();
        Self { rows }
    }

    fn scan_row(distances: &[Vec<f32>], active: &[bool], row: usize) -> (f32, usize) {
        let mut best = (f32::INFINITY, usize::MAX);
        if active[row] {
            for (column, &dist) in distances[row].iter().enumerate().skip(row + 1) {
                if active[column] && dist < best.0 {
                    best = (dist, column);
                }
            }
        }
        best
    }

    /// The two closest active clusters and their distance, or `None` when no
    /// two active clusters are a finite distance apart.
    fn closest_pair(&self) -> Option<(usize, usize, f32)> {
        let mut closest = None;
        let mut best = f32::INFINITY;
        for (row, &(dist, column)) in self.rows.iter().enumerate() {
            if dist < best {
                best = dist;
                closest = Some((row, column, dist));
            }
        }
        closest
    }

    /// Repair the table after cluster `j` was merged into cluster `i < j`.
    ///
    /// Only distances to `i` changed and only `j` left, so a row needs a
    /// rescan only when one of the two was its nearest.
    fn after_merge(&mut self, distances: &[Vec<f32>], active: &[bool], i: usize, j: usize) {
        self.rows[j] = Self::scan_row(distances, active, j);
        self.rows[i] = Self::scan_row(distances, active, i);
        for row in (0..j).filter(|&row| row != i && active[row]) {
            let (best_dist, best_column) = self.rows[row];
            if best_column == i || best_column == j {
                self.rows[row] = Self::scan_row(distances, active, row);
            } else if row < i {
                let dist = distances[row][i];
                if dist < best_dist || (dist == best_dist && i < best_column) {
                    self.rows[row] = (dist, i);
                }
            }
        }
    }
}

/// Agglomerative (bottom-up) hierarchical clustering.
///
/// Builds a tree of clusters (dendrogram) by iteratively merging
/// closest clusters using various linkage methods.
///
/// # Algorithm
///
/// 1. Start with each point as its own cluster
/// 2. Repeat until reaching `n_clusters`:
///    - Find two closest clusters using linkage method
///    - Merge them
///    - Update distance matrix
/// 3. Return cluster labels
///
/// # Examples
///
/// ```
/// use aprender::prelude::*;
///
/// let data = Matrix::from_vec(6, 2, vec![
///     1.0, 1.0, 1.1, 1.0, 1.0, 1.1,
///     5.0, 5.0, 5.1, 5.0, 5.0, 5.1,
/// ]).expect("Valid matrix dimensions and data length");
///
/// let mut hc = AgglomerativeClustering::new(2, Linkage::Average);
/// hc.fit(&data).expect("Fit succeeds with valid data");
///
/// let labels = hc.predict(&data);
/// assert_eq!(labels.len(), 6);
/// ```
///
/// # Performance
///
/// - Time complexity: O(n²) distances, then per merge typically O(n) distance
///   updates (single, complete, Ward) or a sum over point pairs (average)
/// - Space complexity: O(n²) for distance matrix (two of them for average)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgglomerativeClustering {
    /// Target number of clusters.
    n_clusters: usize,
    /// Linkage method for distance calculation.
    linkage: Linkage,
    /// Cluster labels after fitting.
    labels: Option<Vec<usize>>,
    /// Dendrogram merge history.
    dendrogram: Option<Vec<Merge>>,
}

impl AgglomerativeClustering {
    /// Create new `AgglomerativeClustering` with target number of clusters and linkage method.
    #[must_use]
    pub fn new(n_clusters: usize, linkage: Linkage) -> Self {
        Self {
            n_clusters,
            linkage,
            labels: None,
            dendrogram: None,
        }
    }

    /// Get target number of clusters.
    #[must_use]
    pub fn n_clusters(&self) -> usize {
        self.n_clusters
    }

    /// Get linkage method.
    #[must_use]
    pub fn linkage(&self) -> Linkage {
        self.linkage
    }

    /// Check if model has been fitted.
    #[must_use]
    pub fn is_fitted(&self) -> bool {
        self.labels.is_some()
    }

    /// Get cluster labels (panic if not fitted).
    #[must_use]
    pub fn labels(&self) -> &Vec<usize> {
        self.labels
            .as_ref()
            .expect("Model not fitted. Call fit() first.")
    }

    /// Get dendrogram merge history (panic if not fitted).
    #[must_use]
    pub fn dendrogram(&self) -> &Vec<Merge> {
        self.dendrogram
            .as_ref()
            .expect("Model not fitted. Call fit() first.")
    }

    /// ONE PATH: Core computation delegates to `nn::functional::euclidean_distance` (UCBD §4).
    #[allow(clippy::unused_self)]
    fn euclidean_distance(&self, x: &Matrix<f32>, i: usize, j: usize) -> f32 {
        let n_features = x.shape().1;
        let row = |r: usize| &x.as_slice()[r * n_features..(r + 1) * n_features];
        crate::nn::functional::euclidean_distance(row(i), row(j))
    }

    /// Calculate pairwise distance matrix.
    #[allow(clippy::needless_range_loop)]
    fn pairwise_distances(&self, x: &Matrix<f32>) -> Vec<Vec<f32>> {
        let n_samples = x.shape().0;
        let mut distances = vec![vec![0.0; n_samples]; n_samples];
        for i in 0..n_samples {
            for j in (i + 1)..n_samples {
                let dist = self.euclidean_distance(x, i, j);
                distances[i][j] = dist;
                distances[j][i] = dist;
            }
        }
        distances
    }

    /// Set up the linkage for clusters of one point each.
    fn linkage_state(&self, x: &Matrix<f32>, distances: &[Vec<f32>]) -> LinkageState {
        match self.linkage {
            Linkage::Single => LinkageState::Single,
            Linkage::Complete => LinkageState::Complete,
            Linkage::Average => LinkageState::Average(distances.to_vec()),
            Linkage::Ward => LinkageState::Ward(
                (0..distances.len())
                    .map(|i| self.compute_centroid(x, &[i]))
                    .collect(),
            ),
        }
    }

    /// Compute centroid of a cluster.
    #[allow(clippy::needless_range_loop)]
    #[allow(clippy::unused_self)]
    fn compute_centroid(&self, x: &Matrix<f32>, cluster: &[usize]) -> Vec<f32> {
        let n_features = x.shape().1;
        let mut centroid = vec![0.0; n_features];

        for &idx in cluster {
            for k in 0..n_features {
                centroid[k] += x.get(idx, k);
            }
        }

        let size = cluster.len() as f32;
        for val in &mut centroid {
            *val /= size;
        }

        centroid
    }
}

impl UnsupervisedEstimator for AgglomerativeClustering {
    type Labels = Vec<usize>;

    /// # Errors
    ///
    /// Returns an error if `n_clusters` is 0 but there are samples, or if the
    /// clusters left are not a finite distance apart (NaN, infinite or very
    /// large values), so that `n_clusters` cannot be reached.
    fn fit(&mut self, x: &Matrix<f32>) -> Result<()> {
        let n_samples = x.shape().0;
        if self.n_clusters == 0 && n_samples > 0 {
            return Err("n_clusters must be at least 1".into());
        }

        // Initialize: each point is its own cluster
        let mut clusters: Vec<Vec<usize>> = (0..n_samples).map(|i| vec![i]).collect();
        let mut active = vec![true; n_samples];
        let mut cluster_labels = vec![0; n_samples];
        let mut dendrogram = Vec::new();

        // Calculate initial pairwise distances
        let mut distances = self.pairwise_distances(x);
        let mut state = self.linkage_state(x, &distances);
        let mut nearest = NearestLater::new(&distances, &active);

        // Merge until reaching target number of clusters
        while clusters.iter().filter(|c| !c.is_empty()).count() > self.n_clusters {
            // Find closest pair
            let Some((i, j, dist)) = nearest.closest_pair() else {
                return Err(
                    "Cannot reach n_clusters: no finite distance between the clusters left".into(),
                );
            };

            // Merge cluster j into cluster i
            let merged_cluster = clusters[j].clone();
            clusters[i].extend(&merged_cluster);
            clusters[j].clear();
            active[j] = false;

            // Record merge in dendrogram
            dendrogram.push(Merge {
                clusters: (i, j),
                distance: dist,
                size: clusters[i].len(),
            });

            // Update distances for merged cluster
            if let LinkageState::Ward(centroids) = &mut state {
                centroids[i] = self.compute_centroid(x, &clusters[i]);
            }
            for k in 0..n_samples {
                if k == i || !active[k] {
                    continue;
                }
                let dist = state.merged_distance(&distances, &clusters, (i, j), k);
                distances[i][k] = dist;
                distances[k][i] = dist;
            }
            nearest.after_merge(&distances, &active, i, j);
        }

        // Assign labels
        let mut cluster_id = 0;
        for cluster in &clusters {
            if !cluster.is_empty() {
                for &point_idx in cluster {
                    cluster_labels[point_idx] = cluster_id;
                }
                cluster_id += 1;
            }
        }

        self.labels = Some(cluster_labels);
        self.dendrogram = Some(dendrogram);
        Ok(())
    }

    fn predict(&self, _x: &Matrix<f32>) -> Self::Labels {
        // For hierarchical clustering, predict returns fitted labels
        // (new points would require a different strategy)
        self.labels().clone()
    }
}

#[cfg(test)]
#[path = "tests_agglomerative_contract.rs"]
mod tests_agglomerative_contract;

#[cfg(test)]
#[path = "tests_agglomerative_reference.rs"]
mod tests_agglomerative_reference;
