//! Edge-case forward and backward tests for `aprender::gnn` layers and message ops.

use super::message::{attend, concat_cols, max_rows, unit_rows};
use super::*;
use crate::autograd::{clear_graph, get_grad, no_grad};

#[test]
fn global_max_pool_replaces_neg_infinity_and_zeros_its_gradient() {
    clear_graph();
    let x = Tensor::new(&[f32::NEG_INFINITY, 1.0, f32::NEG_INFINITY, 3.0], &[2, 2]).requires_grad();
    let pooled = global_max_pool(&x, None);
    assert_eq!(pooled.shape(), &[1, 2]);
    assert_eq!(pooled.data(), &[0.0, 3.0]);

    pooled.backward_with_grad(Tensor::new(&[2.0, 5.0], &[1, 2]));
    let grad = get_grad(x.id()).expect("global_max_pool dropped input gradient");
    assert_eq!(grad.data(), &[0.0, 0.0, 0.0, 5.0]);

    // Batched pool with an empty gap graph id (1) and an all-neg-inf graph (2).
    clear_graph();
    let xb = Tensor::new(
        &[
            f32::NEG_INFINITY,
            -2.0,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
        ],
        &[2, 2],
    )
    .requires_grad();
    let batch = [0, 2];
    let out = global_max_pool(&xb, Some(&batch));
    assert_eq!(out.shape(), &[3, 2]);
    assert_eq!(out.data(), &[0.0, -2.0, 0.0, 0.0, 0.0, 0.0]);
    out.backward_with_grad(Tensor::ones(&[3, 2]));
    let grad_b = get_grad(xb.id()).expect("batched global_max_pool dropped input gradient");
    assert_eq!(grad_b.data(), &[0.0, 1.0, 0.0, 0.0]);
}

#[test]
fn max_rows_handles_ties_neg_infinity_and_nan() {
    // Ties route gradient to the first winning row.
    clear_graph();
    let x = Tensor::new(&[2.0, -1.0, 2.0, 5.0], &[2, 2]).requires_grad();
    let lists = [vec![0, 1]];
    let out = max_rows(&x, &lists, |_| false);
    assert_eq!(out.data(), &[2.0, 5.0]);
    out.backward_with_grad(Tensor::new(&[3.0, 7.0], &[1, 2]));
    let grad = get_grad(x.id()).expect("max_rows dropped input gradient");
    assert_eq!(grad.data(), &[3.0, 0.0, 0.0, 7.0]);

    // NaN alongside a finite value picks the finite value; NaN-only follows `is_none`.
    let x_nan = Tensor::new(&[f32::NAN, f32::NAN, f32::NAN, 2.0], &[2, 2]);
    let sage_out = no_grad(|| max_rows(&x_nan, &lists, |_| false));
    assert!(sage_out.data()[0].is_nan());
    assert_eq!(sage_out.data()[1], 2.0);
    let pool_out = no_grad(|| max_rows(&x_nan, &lists, |m| m == f32::NEG_INFINITY));
    assert_eq!(pool_out.data(), &[0.0, 2.0]);

    // GraphSAGE preserves -inf when all neighbors are -inf.
    let x_inf = Tensor::new(&[f32::NEG_INFINITY, f32::NEG_INFINITY], &[2, 1]);
    let inf_out = no_grad(|| max_rows(&x_inf, &lists, |_| false));
    assert_eq!(inf_out.data(), &[f32::NEG_INFINITY]);
}

#[test]
fn unit_rows_handles_zero_and_small_norm_with_exact_finite_gradient() {
    clear_graph();
    let eps = 1e-4_f32;
    let small = 2.0_f32;
    let x = Tensor::new(&[0.0, 0.0, 3e-5, -4e-5, 3.0, 4.0], &[3, 2]).requires_grad();
    let y = unit_rows(&x, eps, small);
    assert_eq!(y.data()[0], 0.0);
    assert_eq!(y.data()[1], 0.0);
    assert!((y.data()[2] - 1.5e-5).abs() < 1e-10);
    assert!((y.data()[3] + 2.0e-5).abs() < 1e-10);
    assert!((y.data()[4] - 0.6).abs() < 1e-6);
    assert!((y.data()[5] - 0.8).abs() < 1e-6);

    let g = [1.0_f32, -3.0, 2.0, 4.0, 1.0, -2.0];
    y.backward_with_grad(Tensor::new(&g, &[3, 2]));
    let grad = get_grad(x.id()).expect("unit_rows dropped input gradient");
    for &v in grad.data() {
        assert!(v.is_finite(), "non-finite unit_rows gradient {v}");
    }

    // Clamped rows (0 and 1): dy/dx = I / small, exact linear scaling without projection.
    assert!((grad.data()[0] - 0.5).abs() < 1e-6);
    assert!((grad.data()[1] + 1.5).abs() < 1e-6);
    assert!((grad.data()[2] - 1.0).abs() < 1e-6);
    assert!((grad.data()[3] - 2.0).abs() < 1e-6);

    // Normalized row (2): (g - y * <g, y>) / ||x||, with <g, y> = 0.6 - 1.6 = -1.0, ||x|| = 5.
    assert!((grad.data()[4] - (1.0 + 0.6) / 5.0).abs() < 1e-6);
    assert!((grad.data()[5] - (-2.0 + 0.8) / 5.0).abs() < 1e-6);
}

#[test]
fn attend_empty_edges_preserves_zero_gradients() {
    clear_graph();
    let h = Tensor::ones(&[3, 4]).requires_grad();
    let a_src = Tensor::ones(&[2, 2]).requires_grad();
    let a_dst = Tensor::ones(&[2, 2]).requires_grad();

    let out = attend(&h, &a_src, &a_dst, &[], 0.2, 1.0);
    assert_eq!(out.shape(), &[3, 4]);
    assert_eq!(out.data(), &[0.0; 12]);

    out.backward_with_grad(Tensor::ones(&[3, 4]));
    let gh = get_grad(h.id()).expect("attend with no edges dropped h gradient");
    let gs = get_grad(a_src.id()).expect("attend with no edges dropped a_src gradient");
    let gd = get_grad(a_dst.id()).expect("attend with no edges dropped a_dst gradient");
    assert_eq!(gh.data(), &[0.0; 12]);
    assert_eq!(gs.data(), &[0.0; 4]);
    assert_eq!(gd.data(), &[0.0; 4]);
}

#[test]
fn gcn_without_self_loops_empty_edges_preserves_zero_gradient() {
    clear_graph();
    let gcn = GCNConv::without_self_loops(3, 2);
    let x = Tensor::ones(&[2, 3]).requires_grad();
    let out = gcn.forward_gnn(&x, &[]);
    out.backward_with_grad(Tensor::ones(&[2, 2]));

    let gx = get_grad(x.id()).expect("edgeless GCNConv dropped input gradient");
    assert_eq!(gx.data(), &[0.0; 6]);
    let params = gcn.parameters();
    let gw = get_grad(params[0].id()).expect("edgeless GCNConv dropped weight gradient");
    let gb = get_grad(params[1].id()).expect("edgeless GCNConv dropped bias gradient");
    assert_eq!(gw.data(), &[0.0; 6]);
    assert_eq!(gb.data(), &[2.0, 2.0]);
}

#[test]
fn concat_cols_handles_zero_width_and_zero_rows() {
    clear_graph();
    let empty_cols = Tensor::zeros(&[2, 0]).requires_grad();
    let right = Tensor::new(&[1.0, 2.0, 3.0, 4.0], &[2, 2]).requires_grad();
    let c = concat_cols(&empty_cols, &right);
    assert_eq!(c.shape(), &[2, 2]);
    assert_eq!(c.data(), &[1.0, 2.0, 3.0, 4.0]);
    c.backward_with_grad(Tensor::new(&[5.0, 6.0, 7.0, 8.0], &[2, 2]));
    assert_eq!(
        get_grad(right.id())
            .expect("concat_cols dropped right gradient")
            .data(),
        &[5.0, 6.0, 7.0, 8.0]
    );
    assert_eq!(
        get_grad(empty_cols.id())
            .expect("concat_cols dropped zero-width left gradient")
            .shape(),
        &[2, 0]
    );

    let left_zero = Tensor::zeros(&[0, 2]);
    let right_zero = Tensor::zeros(&[0, 3]);
    assert_eq!(
        no_grad(|| concat_cols(&left_zero, &right_zero)).shape(),
        &[0, 5]
    );
}

#[test]
fn zero_node_layers_accept_empty_edges() {
    let none = Tensor::zeros(&[0, 3]);
    assert_eq!(GCNConv::new(3, 2).forward_gnn(&none, &[]).shape(), &[0, 2]);
    assert_eq!(
        GATConv::new(3, 2, 2).forward_gnn(&none, &[]).shape(),
        &[0, 4]
    );
    assert_eq!(
        GINConv::new(3, 4, 2).forward_gnn(&none, &[]).shape(),
        &[0, 2]
    );
    assert_eq!(
        GraphSAGEConv::new(3, 2).forward_gnn(&none, &[]).shape(),
        &[0, 2]
    );
    assert_eq!(
        EdgeConv::new(3, 4, 2).forward_gnn(&none, &[]).shape(),
        &[0, 2]
    );
}

#[test]
#[should_panic(expected = "out of bounds")]
fn gin_zero_nodes_with_oob_edge_panics() {
    let none = Tensor::zeros(&[0, 3]);
    let _ = GINConv::new(3, 4, 2).forward_gnn(&none, &[(0, 1)]);
}

#[test]
#[should_panic(expected = "index out of bounds")]
fn edge_conv_zero_nodes_with_oob_edge_panics() {
    let none = Tensor::zeros(&[0, 3]);
    let _ = EdgeConv::new(3, 4, 2).forward_gnn(&none, &[(0, 1)]);
}
