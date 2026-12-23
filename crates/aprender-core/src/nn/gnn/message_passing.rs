#[allow(clippy::wildcard_imports)]
use super::*;
use crate::autograd::scatter_add_rows;
use crate::gnn::message::attend;

impl GATConv {
    /// Create a new GAT layer.
    ///
    /// # Arguments
    /// * `in_features` - Input feature dimension per node
    /// * `out_features` - Output feature dimension per head
    /// * `num_heads` - Number of attention heads
    #[must_use]
    pub fn new(in_features: usize, out_features: usize, num_heads: usize) -> Self {
        let total_out = out_features * num_heads;
        let std = (2.0 / (in_features + out_features) as f32).sqrt();

        let weight_data: Vec<f32> = (0..in_features * total_out)
            .map(|i| (i as f32 * 0.11).sin() * std)
            .collect();

        let att_std = (1.0 / out_features as f32).sqrt();
        let att_src_data: Vec<f32> = (0..num_heads * out_features)
            .map(|i| (i as f32 * 0.19).sin() * att_std)
            .collect();

        let att_tgt_data: Vec<f32> = (0..num_heads * out_features)
            .map(|i| (i as f32 * 0.23).sin() * att_std)
            .collect();

        let bias_data = vec![0.0f32; total_out];

        Self {
            in_features,
            out_features,
            num_heads,
            weight: Tensor::new(&weight_data, &[in_features, total_out]).requires_grad(),
            att_src: Tensor::new(&att_src_data, &[num_heads, out_features]).requires_grad(),
            att_tgt: Tensor::new(&att_tgt_data, &[num_heads, out_features]).requires_grad(),
            bias: Some(Tensor::new(&bias_data, &[total_out]).requires_grad()),
            negative_slope: 0.2,
            dropout: 0.0,
            concat: true,
            add_self_loops: true,
        }
    }

    /// Set negative slope for `LeakyReLU`.
    #[must_use]
    pub fn with_negative_slope(mut self, slope: f32) -> Self {
        self.negative_slope = slope;
        self
    }

    /// Set dropout probability.
    #[must_use]
    pub fn with_dropout(mut self, p: f32) -> Self {
        self.dropout = p;
        self
    }

    /// Average heads instead of concatenating.
    #[must_use]
    pub fn without_concat(mut self) -> Self {
        self.concat = false;
        self
    }

    /// Disable automatic self-loop addition.
    #[must_use]
    pub fn without_self_loops(mut self) -> Self {
        self.add_self_loops = false;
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

    /// Get output feature dimension per head.
    #[must_use]
    pub fn out_features(&self) -> usize {
        self.out_features
    }

    /// Get number of attention heads.
    #[must_use]
    pub fn num_heads(&self) -> usize {
        self.num_heads
    }

    /// Get total output dimension (`out_features` * `num_heads` if concat, else `out_features`).
    #[must_use]
    pub fn total_out_features(&self) -> usize {
        if self.concat {
            self.out_features * self.num_heads
        } else {
            self.out_features
        }
    }

    /// Get references to all learnable parameters (`weight`, `att_src`, `att_tgt`,
    /// and `bias` if enabled).
    #[must_use]
    pub fn parameters(&self) -> Vec<&Tensor> {
        let mut params = vec![&self.weight, &self.att_src, &self.att_tgt];
        params.extend(self.bias.as_ref());
        params
    }

    /// Get mutable references to all learnable parameters (for optimizers).
    pub fn parameters_mut(&mut self) -> Vec<&mut Tensor> {
        let mut params = vec![&mut self.weight, &mut self.att_src, &mut self.att_tgt];
        params.extend(self.bias.as_mut());
        params
    }

    /// Sum over the heads of `[rows, heads * d]`: `[rows, d]`.
    fn sum_heads(&self, t: &Tensor) -> Tensor {
        let (rows, d) = (t.shape()[0], self.out_features);
        let row_of: Vec<usize> = (0..rows * self.num_heads)
            .map(|i| i / self.num_heads)
            .collect();
        scatter_add_rows(&t.view(&[rows * self.num_heads, d]), &row_of, rows)
    }

    /// Forward pass with multi-head attention.
    ///
    /// # Arguments
    /// * `x` - Node features [`num_nodes`, `in_features`]
    /// * `adj` - Adjacency matrix
    ///
    /// # Returns
    /// Output features [`num_nodes`, `out_features` * `num_heads`] if concat
    /// or [`num_nodes`, `out_features`] if averaging heads
    #[must_use]
    pub fn forward(&self, x: &Tensor, adj: &AdjacencyMatrix) -> Tensor {
        let num_nodes = x.shape()[0];
        assert_eq!(x.shape()[1], self.in_features);

        let adj_with_loops = if self.add_self_loops && !adj.has_self_loops() {
            adj.clone().add_self_loops()
        } else {
            adj.clone()
        };

        // Edges (source, target) inside the graph
        let edges: Vec<(usize, usize)> = adj_with_loops
            .edge_src()
            .iter()
            .zip(adj_with_loops.edge_tgt().iter())
            .map(|(&src, &tgt)| (src, tgt))
            .filter(|&(src, tgt)| src < num_nodes && tgt < num_nodes)
            .collect();
        let h = x.matmul(&self.weight);
        let scale = if self.concat {
            1.0
        } else {
            1.0 / self.num_heads as f32
        };
        // att_src weighs the node itself (the edge target), att_tgt its neighbor
        let output = attend(
            &h,
            &self.att_tgt,
            &self.att_src,
            &edges,
            self.negative_slope,
            scale,
        );

        // Heads are concatenated, or averaged along with their biases
        let output = if self.concat {
            output
        } else {
            self.sum_heads(&output)
        };
        match &self.bias {
            Some(bias) if self.concat => output.broadcast_add(bias),
            Some(bias) => {
                let summed = self.sum_heads(&bias.view(&[1, bias.numel()]));
                let heads = Tensor::from_vec(
                    vec![self.num_heads as f32; self.out_features],
                    &[1, self.out_features],
                );
                output.broadcast_add(&summed.div(&heads).view(&[self.out_features]))
            }
            None => output,
        }
    }
}

/// Message Passing Neural Network base trait.
///
/// Defines the generic message passing framework that underlies all GNN layers.
pub trait MessagePassing {
    /// Compute messages from source to target nodes.
    fn message(&self, x_src: &Tensor, x_tgt: &Tensor, edge_index: &AdjacencyMatrix) -> Tensor;

    /// Aggregate messages for each node.
    fn aggregate(
        &self,
        messages: &Tensor,
        edge_index: &AdjacencyMatrix,
        num_nodes: usize,
    ) -> Tensor;

    /// Update node representations based on aggregated messages.
    fn update(&self, x: &Tensor, aggregated: &Tensor) -> Tensor;

    /// Full message passing forward.
    // Contract: gnn-v1, equation = "message_passing"
    fn propagate(&self, x: &Tensor, edge_index: &AdjacencyMatrix) -> Tensor {
        let messages = self.message(x, x, edge_index);
        let aggregated = self.aggregate(&messages, edge_index, x.shape()[0]);
        self.update(x, &aggregated)
    }
}

#[cfg(test)]
mod tests;
