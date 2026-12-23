//! Parameter access, optimizer updates, stacked gradient flow, and edge cases for `nn::gnn`.

use super::*;
use crate::autograd::{clear_graph, get_grad, no_grad};
use crate::gnn::tests_gradient::{check, values, EDGES, NODES};
use crate::nn::optim::SGD;

fn adjacency() -> AdjacencyMatrix {
    let edges: Vec<[usize; 2]> = EDGES.iter().map(|&(s, t)| [s, t]).collect();
    AdjacencyMatrix::from_edge_index(&edges, NODES)
}

#[test]
fn nn_gnn_parameters_match_layer_configuration() {
    let mut gcn = GCNConv::new(3, 2);
    assert_eq!(gcn.parameters().len(), 2);
    assert_eq!(gcn.parameters()[0].shape(), &[3, 2]);
    assert_eq!(gcn.parameters()[1].shape(), &[2]);
    assert!(gcn.parameters().iter().all(|p| p.requires_grad_enabled()));
    let gcn_ids: Vec<_> = gcn.parameters().iter().map(|p| p.id()).collect();
    let gcn_mut_ids: Vec<_> = gcn.parameters_mut().iter().map(|p| p.id()).collect();
    assert_eq!(gcn_ids, gcn_mut_ids);
    assert_eq!(GCNConv::new(3, 2).without_bias().parameters().len(), 1);

    let sage = SAGEConv::new(3, 2);
    assert_eq!(sage.parameters().len(), 3);
    assert!(sage.parameters().iter().all(|p| p.requires_grad_enabled()));
    assert_eq!(SAGEConv::new(3, 2).without_root().parameters().len(), 2);
    assert_eq!(SAGEConv::new(3, 2).without_bias().parameters().len(), 2);
    assert_eq!(
        SAGEConv::new(3, 2)
            .without_root()
            .without_bias()
            .parameters()
            .len(),
        1
    );

    let gat = GATConv::new(3, 2, 2);
    assert_eq!(gat.parameters().len(), 4);
    assert_eq!(gat.parameters()[0].shape(), &[3, 4]);
    assert_eq!(gat.parameters()[1].shape(), &[2, 2]);
    assert_eq!(gat.parameters()[2].shape(), &[2, 2]);
    assert_eq!(gat.parameters()[3].shape(), &[4]);
    assert!(gat.parameters().iter().all(|p| p.requires_grad_enabled()));
    assert_eq!(GATConv::new(3, 2, 2).without_bias().parameters().len(), 3);
    assert_eq!(GATConv::new(3, 2, 2).without_concat().parameters().len(), 4);
}

fn assert_sgd_updates_all_params<M>(
    name: &str,
    layer: &mut M,
    params: fn(&mut M) -> Vec<&mut Tensor>,
    fwd: impl Fn(&M, &Tensor) -> Tensor,
) {
    for (i, p) in params(layer).into_iter().enumerate() {
        let v = values(p.numel(), i + 2);
        p.data_mut().copy_from_slice(&v);
    }
    let x = Tensor::new(&values(NODES * 3, 1), &[NODES, 3]);
    let initial_out = no_grad(|| fwd(layer, &x));
    let r = values(initial_out.numel(), 9);
    let scalar_loss = |out: &Tensor| -> f64 {
        out.data()
            .iter()
            .zip(&r)
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum()
    };
    let loss_before = scalar_loss(&initial_out);
    let before: Vec<Vec<f32>> = params(layer).iter().map(|p| p.data().to_vec()).collect();
    let mut opt = SGD::new(params(layer), 0.01);

    clear_graph();
    let out = fwd(layer, &x);
    out.backward_with_grad(Tensor::new(&r, out.shape()));
    opt.step_with_params(&mut params(layer));

    for (i, (prev, p)) in before.iter().zip(params(layer)).enumerate() {
        let diff: f32 = prev
            .iter()
            .zip(p.data())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            diff > 1e-6,
            "{name}: parameter {i} did not move after SGD step (max diff {diff})"
        );
    }
    let loss_after = scalar_loss(&no_grad(|| fwd(layer, &x)));
    assert!(
        loss_after < loss_before,
        "{name}: loss did not decrease ({loss_before} -> {loss_after})"
    );
}

#[test]
fn nn_gnn_layers_train_with_sgd() {
    let adj = adjacency();
    assert_sgd_updates_all_params(
        "nn GCNConv",
        &mut GCNConv::new(3, 2),
        GCNConv::parameters_mut,
        |m, x| m.forward(x, &adj),
    );
    assert_sgd_updates_all_params(
        "nn SAGEConv",
        &mut SAGEConv::new(3, 2),
        SAGEConv::parameters_mut,
        |m, x| m.forward(x, &adj),
    );
    assert_sgd_updates_all_params(
        "nn GATConv",
        &mut GATConv::new(3, 2, 2),
        GATConv::parameters_mut,
        |m, x| m.forward(x, &adj),
    );
}

#[test]
fn nn_gat_without_self_loops_empty_edges_preserves_zero_gradients() {
    clear_graph();
    let gat = GATConv::new(3, 2, 2).without_self_loops();
    let adj = AdjacencyMatrix::from_edge_index(&[], 3);
    let x = Tensor::ones(&[3, 3]).requires_grad();

    let out = gat.forward(&x, &adj);
    assert_eq!(out.shape(), &[3, 4]);
    out.backward_with_grad(Tensor::ones(&[3, 4]));

    let gx = get_grad(x.id()).expect("edgeless nn GATConv dropped input gradient");
    assert_eq!(gx.data(), &[0.0; 9]);
    let params = gat.parameters();
    assert_eq!(
        get_grad(params[0].id())
            .expect("edgeless nn GATConv dropped weight gradient")
            .data(),
        &[0.0; 12]
    );
    assert_eq!(
        get_grad(params[1].id())
            .expect("edgeless nn GATConv dropped att_src gradient")
            .data(),
        &[0.0; 4]
    );
    assert_eq!(
        get_grad(params[2].id())
            .expect("edgeless nn GATConv dropped att_tgt gradient")
            .data(),
        &[0.0; 4]
    );
    assert_eq!(
        get_grad(params[3].id())
            .expect("edgeless nn GATConv dropped bias gradient")
            .data(),
        &[3.0; 4]
    );
}

#[test]
fn nn_sage_max_replaces_infinities_with_zero_and_zero_grad() {
    clear_graph();
    let mut sage = SAGEConv::new(2, 2)
        .with_aggregation(SAGEAggregation::Max)
        .without_root()
        .without_bias();
    sage.parameters_mut()[0]
        .data_mut()
        .copy_from_slice(&[1.0, 0.0, 0.0, 1.0]);

    let x = Tensor::new(
        &[f32::NEG_INFINITY, f32::INFINITY, 3.0, f32::INFINITY],
        &[2, 2],
    )
    .requires_grad();
    let adj = AdjacencyMatrix::from_edge_index(&[[0, 1], [1, 1]], 2);
    let out = sage.forward(&x, &adj);
    assert_eq!(out.data(), &[0.0, 0.0, 3.0, 0.0]);

    out.backward_with_grad(Tensor::ones(&[2, 2]));
    let grad = get_grad(x.id()).expect("nn SAGEConv max dropped input gradient");
    assert_eq!(grad.data(), &[0.0, 0.0, 1.0, 0.0]);
}

#[test]
fn nn_sage_normalize_small_row_has_finite_exact_gradient() {
    clear_graph();
    let mut sage = SAGEConv::new(2, 2).with_normalize().without_bias();
    sage.parameters_mut()[0]
        .data_mut()
        .copy_from_slice(&[1.0, 0.0, 0.0, 1.0]);

    let x = Tensor::new(&[0.0, 0.0, 1e-10, -2e-10, 3.0, 4.0], &[3, 2]).requires_grad();
    let adj = AdjacencyMatrix::from_edge_index(&[], 3);
    let out = sage.forward(&x, &adj);
    assert_eq!(out.data()[0], 0.0);
    assert_eq!(out.data()[1], 0.0);
    assert!((out.data()[4] - 0.6).abs() < 1e-6);
    assert!((out.data()[5] - 0.8).abs() < 1e-6);

    out.backward_with_grad(Tensor::new(&[1.0, 2.0, -3.0, 4.0, 1.0, -2.0], &[3, 2]));
    let grad = get_grad(x.id()).expect("nn SAGEConv normalize dropped input gradient");
    for &v in grad.data() {
        assert!(v.is_finite(), "non-finite gradient {v}");
    }
    // Rows 0 and 1 have norm <= 1e-8 and small = 1.0 -> identity derivative.
    assert!((grad.data()[0] - 1.0).abs() < 1e-6);
    assert!((grad.data()[1] - 2.0).abs() < 1e-6);
    assert!((grad.data()[2] + 3.0).abs() < 1e-6);
    assert!((grad.data()[3] - 4.0).abs() < 1e-6);
}

#[test]
fn nn_gnn_stacked_layers_flow_gradient_to_first_layer() {
    let adj = adjacency();
    let mut gcn_pair = (GCNConv::new(3, 3), GCNConv::new(3, 2));
    check(
        "nn GCN+GCN stacked",
        &mut gcn_pair,
        |m| {
            let mut all = m.0.parameters_mut();
            all.extend(m.1.parameters_mut());
            all
        },
        &|m, x| m.1.forward(&m.0.forward(x, &adj), &adj),
    );
    let mut gcn_sage = (GCNConv::new(3, 3), SAGEConv::new(3, 2));
    check(
        "nn GCN+SAGE stacked",
        &mut gcn_sage,
        |m| {
            let mut all = m.0.parameters_mut();
            all.extend(m.1.parameters_mut());
            all
        },
        &|m, x| m.1.forward(&m.0.forward(x, &adj), &adj),
    );
}
