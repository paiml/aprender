use super::*;

#[test]
fn add_op_with_none_increments_n_leafs_and_excludes_from_n_ops() {
    let mut g = ComputeGraph::new();
    let l0 = g.add_op(
        TensorOp::None,
        0x1000,
        [8, 1, 1, 0],
        Vec::new(),
        OpParams::default(),
    );
    assert_eq!(g.n_leafs, 1);
    assert_eq!(g.n_ops(), 0);

    let _op = g.add_op(
        TensorOp::Silu,
        0x2000,
        [8, 1, 1, 0],
        vec![l0],
        OpParams::default(),
    );
    assert_eq!(g.n_leafs, 1, "non-None op must not increment n_leafs");
    assert_eq!(g.n_ops(), 1);
}

#[test]
fn n_ops_never_underflows_after_direct_nodes_mutation() {
    let mut g = ComputeGraph::new();
    let _l0 = g.add_leaf(0x1000, [8, 1, 1, 0]);
    let _l1 = g.add_leaf(0x2000, [8, 1, 1, 0]);
    assert_eq!(g.n_leafs, 2);

    // Clearing public `nodes` leaves `n_leafs > nodes.len()`; n_ops must return 0, not underflow.
    g.nodes.clear();
    assert_eq!(g.n_ops(), 0);

    // Direct push of a TensorOp::None node without bumping n_leafs must still be excluded.
    g.n_leafs = 0;
    g.nodes.push(TensorNode {
        op: TensorOp::None,
        data_ptr: 0x3000,
        shape: [8, 1, 1, 0],
        inputs: Vec::new(),
        params: OpParams::default(),
    });
    assert_eq!(g.n_ops(), 0);
}

#[test]
fn n_ops_counts_exact_non_none_ops_in_mixed_graph() {
    let mut g = ComputeGraph::new();
    let a = g.add_leaf(0x1000, [8, 1, 2, 0]);
    let b = g.add_leaf(0x2000, [8, 1, 2, 0]);
    let r = g.add_op(
        TensorOp::Add,
        0x3000,
        [8, 1, 2, 0],
        vec![a, b],
        OpParams::default(),
    );
    let n = g.add_op(
        TensorOp::RmsNorm,
        0x4000,
        [8, 1, 2, 0],
        vec![r],
        OpParams::default(),
    );
    let _s = g.add_op(
        TensorOp::Silu,
        0x5000,
        [8, 1, 2, 0],
        vec![n],
        OpParams::default(),
    );

    assert_eq!(g.nodes.len(), 5);
    assert_eq!(g.n_leafs, 2);
    assert_eq!(g.n_ops(), 3);
}
