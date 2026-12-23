//! Every gradient of every graph layer and graph pool against a central difference.

use super::*;
use crate::autograd::{clear_graph, get_grad, no_grad};

/// Node 1 has several neighbours and a self loop, node 4 has none.
pub(crate) const EDGES: [(usize, usize); 4] = [(0, 1), (2, 1), (1, 1), (3, 2)];
pub(crate) const NODES: usize = 5;

/// Distinct values with both signs (for up to 53 elements).
pub(crate) fn values(len: usize, seed: usize) -> Vec<f32> {
    (0..len)
        .map(|i| ((i * 37 + seed * 17 + 11) % 53) as f32 / 29.0 - 0.9)
        .collect()
}

pub(crate) type Params<M> = fn(&mut M) -> Vec<&mut Tensor>;

/// Gradients of `fwd` (run once, then as f(x) + f(x)) for the input and each parameter.
pub(crate) fn check<M>(
    name: &str,
    model: &mut M,
    params: Params<M>,
    fwd: &dyn Fn(&M, &Tensor) -> Tensor,
) {
    let x = Tensor::new(&values(NODES * 3, 1), &[NODES, 3]).requires_grad();
    for (i, p) in params(model).into_iter().enumerate() {
        let v = values(p.numel(), i + 2);
        p.data_mut().copy_from_slice(&v);
    }
    let shape = no_grad(|| fwd(model, &x)).shape().to_vec();
    let r = values(shape.iter().product(), 9);
    let loss = |m: &M, x: &Tensor| -> f64 {
        let out = no_grad(|| fwd(m, x));
        out.data()
            .iter()
            .zip(&r)
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum()
    };
    let h = 2e-3_f32;
    for times in [1.0_f64, 2.0] {
        clear_graph();
        let mut y = fwd(model, &x);
        if times > 1.0 {
            y = y.add(&fwd(model, &x));
        }
        y.backward_with_grad(Tensor::new(&r, &shape));
        let grad_x = get_grad(x.id()).unwrap_or_else(|| panic!("{name}: input has no gradient"));
        let ids: Vec<_> = params(model).iter().map(|p| p.id()).collect();
        let grads: Vec<Tensor> = ids
            .iter()
            .enumerate()
            .map(|(i, &id)| {
                get_grad(id).unwrap_or_else(|| panic!("{name}: parameter {i} has no gradient"))
            })
            .collect();
        for k in 0..x.numel() {
            let at = |d: f32| {
                let mut moved = x.clone();
                moved.data_mut()[k] += d;
                loss(model, &moved)
            };
            let numeric = times * (at(h) - at(-h)) / f64::from(2.0 * h);
            close(name, "input", k, grad_x.data()[k], numeric);
        }
        for (i, grad) in grads.iter().enumerate() {
            for k in 0..grad.numel() {
                let mut at = |d: f32| {
                    let old = params(model)[i].data()[k];
                    params(model)[i].data_mut()[k] = old + d;
                    let l = loss(model, &x);
                    params(model)[i].data_mut()[k] = old;
                    l
                };
                let numeric = times * (at(h) - at(-h)) / f64::from(2.0 * h);
                close(name, &format!("parameter {i}"), k, grad.data()[k], numeric);
            }
        }
    }
}

fn close(name: &str, what: &str, k: usize, got: f32, numeric: f64) {
    assert!(
        (f64::from(got) - numeric).abs() <= 3e-3 * (1.0 + numeric.abs()),
        "{name}: {what}[{k}] gradient {got}, central difference {numeric}"
    );
}

#[test]
fn gcn_gradients() {
    let p: Params<GCNConv> = |m| m.parameters_mut();
    let f = |m: &GCNConv, x: &Tensor| m.forward_gnn(x, &EDGES);
    check("GCNConv", &mut GCNConv::new(3, 2), p, &f);
    check(
        "GCNConv no loops",
        &mut GCNConv::without_self_loops(3, 2),
        p,
        &f,
    );
}

#[test]
fn gcn_stacked_first_layer_gradients() {
    let mut pair = (GCNConv::new(3, 3), GCNConv::new(3, 2));
    check(
        "GCNConv stacked",
        &mut pair,
        |m| {
            let mut all = m.0.parameters_mut();
            all.extend(m.1.parameters_mut());
            all
        },
        &|m, x| m.1.forward_gnn(&m.0.forward_gnn(x, &EDGES), &EDGES),
    );
}

#[test]
fn gin_gradients() {
    let mut gin = GINConv::new(3, 4, 2);
    gin.set_eps(0.3);
    check("GINConv", &mut gin, |m| m.parameters_mut(), &|m, x| {
        m.forward_gnn(x, &EDGES)
    });
}

#[test]
fn graph_sage_gradients() {
    let p: Params<GraphSAGEConv> = |m| m.parameters_mut();
    let f = |m: &GraphSAGEConv, x: &Tensor| m.forward_gnn(x, &EDGES);
    for agg in [
        SAGEAggregation::Mean,
        SAGEAggregation::Max,
        SAGEAggregation::Sum,
    ] {
        let new = || GraphSAGEConv::new(3, 2).with_aggregation(agg);
        check("GraphSAGEConv", &mut new(), p, &f);
        check("GraphSAGEConv raw", &mut new().without_normalize(), p, &f);
        check(
            "GraphSAGEConv sampled",
            &mut new().with_sample_size(2),
            p,
            &f,
        );
    }
}

#[test]
fn edge_conv_gradients() {
    check(
        "EdgeConv",
        &mut EdgeConv::new(3, 4, 2),
        |m| m.parameters_mut(),
        &|m, x| m.forward_gnn(x, &EDGES),
    );
}

#[test]
fn global_pool_gradients() {
    let batch = [0, 1, 0, 1, 1];
    let none: Params<()> = |()| Vec::new();
    for b in [None, Some(&batch[..])] {
        check("global_sum_pool", &mut (), none, &|(), x| {
            global_sum_pool(x, b)
        });
        check("global_mean_pool", &mut (), none, &|(), x| {
            global_mean_pool(x, b)
        });
        check("global_max_pool", &mut (), none, &|(), x| {
            global_max_pool(x, b)
        });
    }
}

#[test]
fn graphs_without_edges_or_nodes_still_run() {
    let x = Tensor::ones(&[2, 3]).requires_grad();
    let none = Tensor::zeros(&[0, 3]).requires_grad();
    let gcn = GCNConv::without_self_loops(3, 2);
    assert_eq!(gcn.forward_gnn(&x, &[]).shape(), &[2, 2]);
    let sage = GraphSAGEConv::new(3, 2).with_aggregation(SAGEAggregation::Max);
    assert_eq!(sage.forward_gnn(&x, &[]).shape(), &[2, 2]);
    assert_eq!(
        EdgeConv::new(3, 4, 2).forward_gnn(&none, &[]).shape(),
        &[0, 2]
    );
    assert_eq!(global_sum_pool(&none, None).data(), &[0.0; 3]);
    assert_eq!(global_max_pool(&none, None).data(), &[0.0; 3]);
    assert_eq!(global_mean_pool(&none, None).data(), &[0.0; 3]);
}

#[test]
fn gat_gradients() {
    check(
        "GATConv",
        &mut GATConv::new(3, 2, 2),
        |m| m.parameters_mut(),
        &|m, x| m.forward_gnn(x, &EDGES),
    );
}
