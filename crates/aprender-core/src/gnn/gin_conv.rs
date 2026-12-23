use crate::autograd::{gather_rows, scatter_add_rows, take, Tensor};
use crate::nn::{Linear, Module};

use super::message::{concat_cols, max_rows, mean_rows, sum_rows, unit_rows};
use super::{EdgeIndex, GNNModule};

/// Graph Isomorphism Network layer (Xu et al., 2019).
///
/// Uses sum aggregation with learnable epsilon for injective aggregation:
///
/// ```text
/// h_i' = MLP((1 + ε) * h_i + Σ_j h_j)
/// ```
///
/// This makes the aggregation injective, preserving structural information.
#[derive(Debug)]
pub struct GINConv {
    /// MLP for transformation
    linear1: Linear,
    linear2: Linear,
    /// Learnable epsilon, shape `[1]`
    eps: Tensor,
    /// Input/hidden/output dimensions
    in_features: usize,
    hidden_features: usize,
    out_features: usize,
}

impl GINConv {
    /// Create a new GIN convolutional layer.
    ///
    /// # Arguments
    ///
    /// * `in_features` - Input feature dimension
    /// * `hidden_features` - Hidden layer dimension
    /// * `out_features` - Output feature dimension
    #[must_use]
    pub fn new(in_features: usize, hidden_features: usize, out_features: usize) -> Self {
        Self {
            linear1: Linear::new(in_features, hidden_features),
            linear2: Linear::new(hidden_features, out_features),
            eps: Tensor::zeros(&[1]).requires_grad(),
            in_features,
            hidden_features,
            out_features,
        }
    }

    /// Get epsilon value.
    #[must_use]
    pub fn eps(&self) -> f32 {
        self.eps.data()[0]
    }

    /// Set epsilon value.
    pub fn set_eps(&mut self, eps: f32) {
        self.eps.data_mut()[0] = eps;
    }

    /// Check if epsilon is trainable.
    #[must_use]
    pub fn train_eps(&self) -> bool {
        self.eps.requires_grad_enabled()
    }

    /// Get input feature dimension.
    #[must_use]
    pub fn in_features(&self) -> usize {
        self.in_features
    }

    /// Get hidden feature dimension.
    #[must_use]
    pub fn hidden_features(&self) -> usize {
        self.hidden_features
    }

    /// Get output feature dimension.
    #[must_use]
    pub fn out_features(&self) -> usize {
        self.out_features
    }
}

impl Module for GINConv {
    fn forward(&self, _input: &Tensor) -> Tensor {
        panic!("GINConv requires graph structure. Use forward_gnn() instead.");
    }

    fn parameters(&self) -> Vec<&Tensor> {
        let mut params = self.linear1.parameters();
        params.extend(self.linear2.parameters());
        params.push(&self.eps);
        params
    }

    fn parameters_mut(&mut self) -> Vec<&mut Tensor> {
        let mut params = self.linear1.parameters_mut();
        params.extend(self.linear2.parameters_mut());
        params.push(&mut self.eps);
        params
    }
}

impl GNNModule for GINConv {
    fn forward_gnn(&self, x: &Tensor, edge_index: &[EdgeIndex]) -> Tensor {
        let num_nodes = x.shape()[0];
        let in_features = x.shape()[1];

        assert_eq!(
            in_features, self.in_features,
            "Expected {} input features, got {}",
            self.in_features, in_features
        );

        // Sum aggregation: h' = (1 + eps) * h_i + Σ_j h_j, self edges first.
        let (mut srcs, mut dsts): (Vec<_>, Vec<_>) = (0..num_nodes).map(|i| (i, i)).unzip();
        for &(src, tgt) in edge_index {
            srcs.extend([src, tgt]);
            dsts.extend([tgt, src]);
        }
        // Weight 1 on every edge, plus eps on a self edge: recorded, so eps gets a gradient.
        let shape = [srcs.len(), in_features];
        let picks = (0..srcs.len() * in_features)
            .map(|k| (k < num_nodes * in_features).then_some(0))
            .collect();
        let weights = take(&self.eps, picks, &shape).add(&Tensor::ones(&shape));
        let messages = gather_rows(x, &srcs).mul(&weights);

        // Apply MLP: ReLU(Linear1(x)) -> Linear2
        let h1 = self
            .linear1
            .forward(&scatter_add_rows(&messages, &dsts, num_nodes));
        let h1 = if h1.numel() == 0 { h1 } else { h1.relu() };
        self.linear2.forward(&h1)
    }
}

/// `GraphSAGE` layer (Hamilton et al., 2017).
///
/// Uses sampled neighbors and mean/max/lstm aggregation:
///
/// ```text
/// h_i' = σ(W * CONCAT(h_i, AGG({h_j : j ∈ N(i)})))
/// ```
///
/// # Aggregation Types
///
/// - Mean: Average of neighbor features
/// - Max: Element-wise max
/// - Sum: Sum of neighbor features
///
/// # Reference
///
/// Hamilton, W. L., Ying, R., & Leskovec, J. (2017). Inductive Representation
/// Learning on Large Graphs. `NeurIPS`.
#[derive(Debug)]
pub struct GraphSAGEConv {
    /// Linear transformation for self + aggregated
    linear: Linear,
    /// Aggregation type
    aggregation: SAGEAggregation,
    /// Input feature dimension
    in_features: usize,
    /// Whether to normalize output
    normalize: bool,
    /// Sample size for neighbors (None = all)
    sample_size: Option<usize>,
}

/// Aggregation method for `GraphSAGE`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SAGEAggregation {
    /// Mean pooling
    Mean,
    /// Max pooling (element-wise)
    Max,
    /// Sum aggregation
    Sum,
}

impl GraphSAGEConv {
    /// Create a new `GraphSAGE` layer with mean aggregation.
    #[must_use]
    pub fn new(in_features: usize, out_features: usize) -> Self {
        Self {
            // CONCAT(self, agg) doubles input
            linear: Linear::new(in_features * 2, out_features),
            aggregation: SAGEAggregation::Mean,
            in_features,
            normalize: true,
            sample_size: None,
        }
    }

    /// Set aggregation type.
    #[must_use]
    pub fn with_aggregation(mut self, agg: SAGEAggregation) -> Self {
        self.aggregation = agg;
        self
    }

    /// Set neighbor sample size.
    #[must_use]
    pub fn with_sample_size(mut self, size: usize) -> Self {
        self.sample_size = Some(size);
        self
    }

    /// Disable output normalization.
    #[must_use]
    pub fn without_normalize(mut self) -> Self {
        self.normalize = false;
        self
    }

    /// Get aggregation type.
    #[must_use]
    pub fn aggregation(&self) -> SAGEAggregation {
        self.aggregation
    }

    /// Get sample size.
    #[must_use]
    pub fn sample_size(&self) -> Option<usize> {
        self.sample_size
    }
}

impl Module for GraphSAGEConv {
    fn forward(&self, _input: &Tensor) -> Tensor {
        panic!("GraphSAGEConv requires graph structure. Use forward_gnn() instead.");
    }

    fn parameters(&self) -> Vec<&Tensor> {
        self.linear.parameters()
    }

    fn parameters_mut(&mut self) -> Vec<&mut Tensor> {
        self.linear.parameters_mut()
    }
}

impl GNNModule for GraphSAGEConv {
    fn forward_gnn(&self, x: &Tensor, edge_index: &[EdgeIndex]) -> Tensor {
        let num_nodes = x.shape()[0];
        let in_features = x.shape()[1];

        assert_eq!(
            in_features, self.in_features,
            "Expected {} input features, got {}",
            self.in_features, in_features
        );

        // Build neighbor lists
        let mut neighbors: Vec<Vec<usize>> = vec![vec![]; num_nodes];
        for &(src, tgt) in edge_index {
            neighbors[tgt].push(src);
            neighbors[src].push(tgt); // Undirected
        }

        // Sample neighbors if needed
        if let Some(sample_size) = self.sample_size {
            for nbrs in &mut neighbors {
                // Simple deterministic sampling (first N)
                nbrs.truncate(sample_size);
            }
        }

        // Aggregate neighbors for each node; zeros for a node without neighbors
        let aggregated = match self.aggregation {
            SAGEAggregation::Mean => mean_rows(x, &neighbors),
            SAGEAggregation::Max => max_rows(x, &neighbors, |_| false),
            SAGEAggregation::Sum => sum_rows(x, &neighbors),
        };

        // Apply linear transformation
        let out = self.linear.forward(&concat_cols(x, &aggregated));

        // Normalize output if enabled
        if self.normalize {
            unit_rows(&out, 1e-8, 1e-8)
        } else {
            out
        }
    }
}

/// Edge convolution layer (Wang et al., 2019).
///
/// Dynamically constructs graph based on k-nearest neighbors in feature space:
///
/// ```text
/// h_i' = max_{j ∈ N(i)} MLP(CONCAT(h_i, h_j - h_i))
/// ```
#[derive(Debug)]
pub struct EdgeConv {
    /// MLP for edge features
    linear1: Linear,
    linear2: Linear,
    /// Input feature dimension
    in_features: usize,
    /// Output features
    out_features: usize,
}

impl EdgeConv {
    /// Create new `EdgeConv` layer.
    #[must_use]
    pub fn new(in_features: usize, hidden_features: usize, out_features: usize) -> Self {
        Self {
            // Input is CONCAT(h_i, h_j - h_i) = 2 * in_features
            linear1: Linear::new(in_features * 2, hidden_features),
            linear2: Linear::new(hidden_features, out_features),
            in_features,
            out_features,
        }
    }

    /// Get input feature dimension.
    #[must_use]
    pub fn in_features(&self) -> usize {
        self.in_features
    }

    /// Get output feature dimension.
    #[must_use]
    pub fn out_features(&self) -> usize {
        self.out_features
    }
}

impl Module for EdgeConv {
    fn forward(&self, _input: &Tensor) -> Tensor {
        panic!("EdgeConv requires graph structure. Use forward_gnn() instead.");
    }

    fn parameters(&self) -> Vec<&Tensor> {
        let mut params = self.linear1.parameters();
        params.extend(self.linear2.parameters());
        params
    }

    fn parameters_mut(&mut self) -> Vec<&mut Tensor> {
        let mut params = self.linear1.parameters_mut();
        params.extend(self.linear2.parameters_mut());
        params
    }
}

impl GNNModule for EdgeConv {
    fn forward_gnn(&self, x: &Tensor, edge_index: &[EdgeIndex]) -> Tensor {
        let num_nodes = x.shape()[0];
        let in_features = x.shape()[1];
        assert_eq!(
            in_features, self.in_features,
            "Expected {} input features, got {}",
            self.in_features, in_features
        );
        let mut neighbors: Vec<Vec<usize>> = vec![vec![]; num_nodes];
        for &(src, tgt) in edge_index {
            neighbors[tgt].push(src);
            neighbors[src].push(tgt);
        }
        // One row per (node, neighbor); a node without neighbors is its own.
        let (mut centre, mut other, mut rows) = (Vec::new(), Vec::new(), Vec::new());
        for (i, nbrs) in neighbors.iter_mut().enumerate() {
            if nbrs.is_empty() {
                nbrs.push(i);
            }
            rows.push((other.len()..other.len() + nbrs.len()).collect());
            centre.extend(std::iter::repeat_n(i, nbrs.len()));
            other.extend_from_slice(nbrs);
        }
        let h_i = gather_rows(x, &centre);
        let edge_feat = concat_cols(&h_i, &gather_rows(x, &other).sub(&h_i));
        let h1 = self.linear1.forward(&edge_feat);
        let h1 = if h1.numel() == 0 { h1 } else { h1.relu() };
        let h = self.linear2.forward(&h1);
        max_rows(&h, &rows, |max| max == f32::NEG_INFINITY)
    }
}
