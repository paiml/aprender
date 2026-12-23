#[allow(clippy::wildcard_imports)]
use super::*;
use crate::gnn::message::{max_rows, mean_rows, sum_rows, unit_rows};

/// `GraphSAGE` convolutional layer (Hamilton et al., 2017).
///
/// Implements the aggregation rule:
/// `h_v^(l+1)` = σ(W · `CONCAT(h_v^(l)`, `AGG({h_u^(l)` : u ∈ N(v)})))
///
/// Where AGG can be mean, max, sum, or LSTM aggregation.
///
/// # Example
/// ```
/// use aprender::nn::gnn::{SAGEConv, AdjacencyMatrix, SAGEAggregation};
/// use aprender::autograd::Tensor;
///
/// let sage = SAGEConv::new(64, 32).with_aggregation(SAGEAggregation::Mean);
/// let x = Tensor::new(&vec![0.1; 5 * 64], &[5, 64]);
/// let adj = AdjacencyMatrix::from_edge_index(&[[0, 1], [1, 2], [2, 3], [3, 4]], 5);
/// let out = sage.forward(&x, &adj);
/// assert_eq!(out.shape(), &[5, 32]);
/// ```
#[derive(Debug, Clone)]
pub struct SAGEConv {
    /// Input feature dimension
    in_features: usize,
    /// Output feature dimension
    out_features: usize,
    /// Weight for self features [`in_features`, `out_features`]
    weight_self: Tensor,
    /// Weight for neighbor aggregation [`in_features`, `out_features`]
    weight_neigh: Tensor,
    /// Bias vector [`out_features`]
    bias: Option<Tensor>,
    /// Aggregation method
    aggregation: SAGEAggregation,
    /// Whether to normalize output
    normalize: bool,
    /// Root weight (whether to include self in aggregation)
    root_weight: bool,
}

impl SAGEConv {
    /// Create a new `GraphSAGE` layer.
    ///
    /// # Arguments
    /// * `in_features` - Input feature dimension per node
    /// * `out_features` - Output feature dimension per node
    #[must_use]
    pub fn new(in_features: usize, out_features: usize) -> Self {
        let std = (2.0 / (in_features + out_features) as f32).sqrt();

        let weight_self_data: Vec<f32> = (0..in_features * out_features)
            .map(|i| (i as f32 * 0.13).sin() * std)
            .collect();

        let weight_neigh_data: Vec<f32> = (0..in_features * out_features)
            .map(|i| (i as f32 * 0.17).sin() * std)
            .collect();

        let bias_data = vec![0.0f32; out_features];

        Self {
            in_features,
            out_features,
            weight_self: Tensor::new(&weight_self_data, &[in_features, out_features])
                .requires_grad(),
            weight_neigh: Tensor::new(&weight_neigh_data, &[in_features, out_features])
                .requires_grad(),
            bias: Some(Tensor::new(&bias_data, &[out_features]).requires_grad()),
            aggregation: SAGEAggregation::Mean,
            normalize: false,
            root_weight: true,
        }
    }

    /// Set aggregation method.
    #[must_use]
    pub fn with_aggregation(mut self, agg: SAGEAggregation) -> Self {
        self.aggregation = agg;
        self
    }

    /// Enable L2 normalization of output.
    #[must_use]
    pub fn with_normalize(mut self) -> Self {
        self.normalize = true;
        self
    }

    /// Disable root weight (self features).
    #[must_use]
    pub fn without_root(mut self) -> Self {
        self.root_weight = false;
        self
    }

    /// Disable bias.
    #[must_use]
    pub fn without_bias(mut self) -> Self {
        self.bias = None;
        self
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

    /// Get aggregation method.
    #[must_use]
    pub fn aggregation(&self) -> SAGEAggregation {
        self.aggregation
    }

    /// Get references to all learnable parameters (`weight_self` if root weight is
    /// enabled, `weight_neigh`, and `bias` if enabled).
    #[must_use]
    pub fn parameters(&self) -> Vec<&Tensor> {
        let mut params = Vec::new();
        if self.root_weight {
            params.push(&self.weight_self);
        }
        params.push(&self.weight_neigh);
        params.extend(self.bias.as_ref());
        params
    }

    /// Get mutable references to all learnable parameters (for optimizers).
    pub fn parameters_mut(&mut self) -> Vec<&mut Tensor> {
        let mut params = Vec::new();
        if self.root_weight {
            params.push(&mut self.weight_self);
        }
        params.push(&mut self.weight_neigh);
        params.extend(self.bias.as_mut());
        params
    }

    /// Forward pass with neighbor aggregation.
    ///
    /// # Arguments
    /// * `x` - Node features [`num_nodes`, `in_features`]
    /// * `adj` - Adjacency matrix
    ///
    /// # Returns
    /// Output features [`num_nodes`, `out_features`]
    #[must_use]
    pub fn forward(&self, x: &Tensor, adj: &AdjacencyMatrix) -> Tensor {
        let num_nodes = x.shape()[0];
        let in_feat = x.shape()[1];

        assert_eq!(in_feat, self.in_features);

        // Aggregate the neighbors of each node (zeros for a node without any)
        let neighbor_lists = Self::build_neighbor_lists(adj, num_nodes);
        let aggregated = match self.aggregation {
            // Lstm uses mean as simplified fallback (full LSTM would need state)
            SAGEAggregation::Mean | SAGEAggregation::Lstm => mean_rows(x, &neighbor_lists),
            SAGEAggregation::Sum => sum_rows(x, &neighbor_lists),
            SAGEAggregation::Max => max_rows(x, &neighbor_lists, f32::is_infinite),
        };

        // out = x W_self + aggregated W_neigh + b
        let mut output = aggregated.matmul(&self.weight_neigh);
        if self.root_weight {
            output = x.matmul(&self.weight_self).add(&output);
        }
        if let Some(ref bias) = self.bias {
            output = output.broadcast_add(bias);
        }

        if self.normalize {
            unit_rows(&output, 1e-8, 1.0) // a zero row stays as it is
        } else {
            output
        }
    }

    /// Build adjacency neighbor lists (target -> list of sources).
    fn build_neighbor_lists(adj: &AdjacencyMatrix, num_nodes: usize) -> Vec<Vec<usize>> {
        let mut neighbor_lists: Vec<Vec<usize>> = vec![Vec::new(); num_nodes];
        for (&src, &tgt) in adj.edge_src().iter().zip(adj.edge_tgt().iter()) {
            if tgt < num_nodes && src < num_nodes {
                neighbor_lists[tgt].push(src);
            }
        }
        neighbor_lists
    }
}

/// Graph Attention Network layer (Veličković et al., 2018).
///
/// Implements multi-head attention over graph neighbors:
/// `α_ij` = `softmax_j(LeakyReLU(a^T` [`Wh_i` || `Wh_j`]))
/// h'_i = `σ(Σ_j` `α_ij` W `h_j`)
///
/// # Example
/// ```
/// use aprender::nn::gnn::{GATConv, AdjacencyMatrix};
/// use aprender::autograd::Tensor;
///
/// let gat = GATConv::new(64, 32, 4);  // 4 attention heads
/// let x = Tensor::new(&vec![0.1; 5 * 64], &[5, 64]);
/// let adj = AdjacencyMatrix::from_edge_index(&[[0, 1], [1, 2], [2, 3]], 5);
/// let out = gat.forward(&x, &adj);
/// assert_eq!(out.shape(), &[5, 128]);  // 32 * 4 heads
/// ```
#[derive(Debug, Clone)]
pub struct GATConv {
    /// Input feature dimension
    pub(crate) in_features: usize,
    /// Output feature dimension (per head)
    pub(crate) out_features: usize,
    /// Number of attention heads
    pub(crate) num_heads: usize,
    /// Linear transformation weight [`in_features`, `out_features` * `num_heads`]
    pub(crate) weight: Tensor,
    /// Attention weight for source nodes [`num_heads`, `out_features`]
    pub(crate) att_src: Tensor,
    /// Attention weight for target nodes [`num_heads`, `out_features`]
    pub(crate) att_tgt: Tensor,
    /// Bias [`out_features` * `num_heads`]
    pub(crate) bias: Option<Tensor>,
    /// Negative slope for `LeakyReLU`
    pub(crate) negative_slope: f32,
    /// Dropout probability
    pub(crate) dropout: f32,
    /// Whether to concatenate heads (true) or average them (false)
    pub(crate) concat: bool,
    /// Add self-loops
    pub(crate) add_self_loops: bool,
}

#[cfg(test)]
#[path = "tests_gradient.rs"]
mod tests_gradient;
