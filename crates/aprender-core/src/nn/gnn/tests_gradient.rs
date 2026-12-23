//! Every gradient of the `nn::gnn` layers against a central difference.

use super::*;
use crate::gnn::tests_gradient::{check, Params, EDGES, NODES};

fn adjacency() -> AdjacencyMatrix {
    let edges: Vec<[usize; 2]> = EDGES.iter().map(|&(s, t)| [s, t]).collect();
    AdjacencyMatrix::from_edge_index(&edges, NODES)
}

#[test]
fn nn_gcn_gradients() {
    let p: Params<GCNConv> = |m| {
        let mut all = vec![&mut m.weight];
        all.extend(m.bias.as_mut());
        all
    };
    let weighted = adjacency().with_weights(vec![0.5, 2.0, 1.5, 0.7]);
    for adj in [adjacency(), weighted] {
        let f = |m: &GCNConv, x: &Tensor| m.forward(x, &adj);
        check("nn GCNConv", &mut GCNConv::new(3, 2), p, &f);
        check(
            "nn GCNConv raw",
            &mut GCNConv::new(3, 2).without_normalize(),
            p,
            &f,
        );
        check(
            "nn GCNConv no bias",
            &mut GCNConv::new(3, 2).without_bias(),
            p,
            &f,
        );
    }
}

#[test]
fn nn_sage_gradients() {
    let p: Params<SAGEConv> = |m| {
        let mut all = vec![&mut m.weight_neigh];
        if m.root_weight {
            all.push(&mut m.weight_self);
        }
        all.extend(m.bias.as_mut());
        all
    };
    let adj = adjacency();
    let f = |m: &SAGEConv, x: &Tensor| m.forward(x, &adj);
    for agg in [
        SAGEAggregation::Mean,
        SAGEAggregation::Max,
        SAGEAggregation::Sum,
        SAGEAggregation::Lstm,
    ] {
        let new = || SAGEConv::new(3, 2).with_aggregation(agg);
        check("nn SAGEConv", &mut new(), p, &f);
        check("nn SAGEConv unit rows", &mut new().with_normalize(), p, &f);
        check("nn SAGEConv no root", &mut new().without_root(), p, &f);
    }
}

#[test]
fn nn_gat_gradients() {
    let p: Params<GATConv> = |m| {
        let mut all = vec![&mut m.weight, &mut m.att_src, &mut m.att_tgt];
        all.extend(m.bias.as_mut());
        all
    };
    let adj = adjacency();
    let f = |m: &GATConv, x: &Tensor| m.forward(x, &adj);
    check("nn GATConv", &mut GATConv::new(3, 2, 2), p, &f);
    check(
        "nn GATConv mean",
        &mut GATConv::new(3, 2, 3).without_concat(),
        p,
        &f,
    );
    check(
        "nn GATConv no loops",
        &mut GATConv::new(3, 2, 2).without_self_loops(),
        p,
        &f,
    );
}

#[test]
fn graphs_without_nodes_and_with_one_node_run() {
    let none = Tensor::zeros(&[0, 3]);
    let adj = AdjacencyMatrix::from_edge_index(&[], 0);
    assert_eq!(GCNConv::new(3, 2).forward(&none, &adj).shape(), &[0, 2]);
    let sage = SAGEConv::new(3, 2).with_normalize();
    assert_eq!(sage.forward(&none, &adj).shape(), &[0, 2]);
    assert_eq!(GATConv::new(3, 2, 2).forward(&none, &adj).shape(), &[0, 4]);

    // One row takes the vector product, two rows the matrix product.
    let row = [0.4, -0.7, 1.3];
    let one = Tensor::new(&row, &[1, 3]);
    let two = Tensor::new(&[row, row].concat(), &[2, 3]);
    let (a1, a2) = (
        AdjacencyMatrix::from_edge_index(&[], 1),
        AdjacencyMatrix::from_edge_index(&[], 2),
    );
    let gcn = GCNConv::new(3, 2);
    let (got, want) = (gcn.forward(&one, &a1), gcn.forward(&two, &a2));
    for (g, w) in got.data().iter().zip(want.data()) {
        assert!((g - w).abs() < 1e-6, "{g} {w}");
    }
}
