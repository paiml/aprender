use crate::autograd::{scatter_add_rows, Tensor};

use super::message::{max_rows, mean_rows};

/// The graph of each node and the number of graphs (one graph without `batch`).
fn graph_of_nodes(x: &Tensor, batch: Option<&[usize]>) -> (Vec<usize>, usize) {
    let num_nodes = x.shape()[0];
    match batch {
        Some(ids) => {
            let num_graphs = ids.iter().max().map_or(0, |&m| m + 1);
            (ids[..num_nodes].to_vec(), num_graphs)
        }
        None => (vec![0; num_nodes], 1),
    }
}

/// The nodes of each graph.
fn nodes_of_graphs(x: &Tensor, batch: Option<&[usize]>) -> Vec<Vec<usize>> {
    let (graph, num_graphs) = graph_of_nodes(x, batch);
    let mut nodes = vec![Vec::new(); num_graphs];
    for (node, &g) in graph.iter().enumerate() {
        nodes[g].push(node);
    }
    nodes
}

/// Global mean pooling for graph-level predictions.
///
/// Aggregates all node features into a single graph representation
/// by computing the mean across nodes.
// Contract: gnn-v1, equation = "global_mean_pool"
#[must_use]
pub fn global_mean_pool(x: &Tensor, batch: Option<&[usize]>) -> Tensor {
    contract_pre_global_mean_pool!(x.data());
    mean_rows(x, &nodes_of_graphs(x, batch))
}

/// Global sum pooling for graph-level predictions.
#[must_use]
pub fn global_sum_pool(x: &Tensor, batch: Option<&[usize]>) -> Tensor {
    let (graph, num_graphs) = graph_of_nodes(x, batch);
    scatter_add_rows(x, &graph, num_graphs)
}

/// Global max pooling for graph-level predictions.
// Contract: gnn-v1, equation = "global_max_pool"
pub fn global_max_pool(x: &Tensor, batch: Option<&[usize]>) -> Tensor {
    contract_pre_global_max_pool!(x.data());
    max_rows(x, &nodes_of_graphs(x, batch), |max| {
        max == f32::NEG_INFINITY
    })
}
