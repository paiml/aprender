//! `incoming_csr` replaced a search of every adjacency list for every node.
//! The old search is kept here as the reference: `PageRank` and Katz must
//! return the same bits as when they were built on it.

use super::centrality::GraphCentrality;
use super::*;

fn next_rand(state: &mut u64) -> usize {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    (*state >> 16) as usize
}

fn incoming_neighbors_reference(g: &Graph, v: NodeId) -> Vec<NodeId> {
    if !g.is_directed {
        return g.neighbors(v).to_vec();
    }
    (0..g.n_nodes)
        .filter(|&u| g.neighbors(u).contains(&v))
        .collect()
}

fn pagerank_reference(g: &Graph, damping: f64, max_iter: usize, tol: f64) -> Vec<f64> {
    let n = g.n_nodes;
    let mut ranks = vec![1.0 / n as f64; n];
    let mut new_ranks = vec![0.0; n];
    for _ in 0..max_iter {
        let mut dangling_sum = 0.0;
        for v in 0..n {
            if g.neighbors(v).is_empty() {
                dangling_sum += ranks[v];
            }
        }
        let dangling_contribution = damping * dangling_sum / n as f64;
        for (v, new_rank) in new_ranks.iter_mut().enumerate() {
            let (mut sum, mut c) = (0.0, 0.0);
            for u in incoming_neighbors_reference(g, v) {
                let y = (ranks[u] / g.neighbors(u).len() as f64) - c;
                let t = sum + y;
                c = (t - sum) - y;
                sum = t;
            }
            *new_rank = (1.0 - damping) / n as f64 + damping * sum + dangling_contribution;
        }
        let (mut diff, mut c) = (0.0, 0.0);
        for (a, b) in ranks.iter().zip(&new_ranks) {
            let y = (a - b).abs() - c;
            let t = diff + y;
            c = (t - diff) - y;
            diff = t;
        }
        if diff < tol {
            return new_ranks;
        }
        std::mem::swap(&mut ranks, &mut new_ranks);
    }
    ranks
}

fn katz_reference(g: &Graph, alpha: f64, max_iter: usize, tol: f64) -> Vec<f64> {
    let n = g.n_nodes;
    let mut x = vec![1.0; n];
    let mut x_new = vec![0.0; n];
    for _ in 0..max_iter {
        for (v, value) in x_new.iter_mut().enumerate() {
            let sum: f64 = incoming_neighbors_reference(g, v)
                .iter()
                .map(|&u| x[u])
                .sum();
            *value = 1.0 + alpha * sum;
        }
        let diff: f64 = x.iter().zip(&x_new).map(|(a, b)| (a - b).abs()).sum();
        if diff < tol {
            return x_new;
        }
        std::mem::swap(&mut x, &mut x_new);
    }
    x
}

fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|v| v.to_bits()).collect()
}

/// Random graphs with self-loops, duplicate edges, dangling and isolated
/// nodes, plus a few fixed shapes; each directed and undirected.
fn graphs() -> Vec<Graph> {
    let mut edge_lists: Vec<Vec<(NodeId, NodeId)>> = vec![
        vec![(0, 0)],
        vec![(0, 1)],
        vec![(3, 1)],
        vec![(0, 1), (0, 1), (1, 0), (1, 1)],
        (1..9).map(|v| (v, 0)).collect(),
        (1..9).map(|v| (0, v)).collect(),
    ];
    let mut state = 0x9E37_79B9_7F4A_7C15;
    for case in 0..40 {
        let n = 2 + case * 2;
        let m = next_rand(&mut state) % (4 * n) + 1;
        edge_lists.push(
            (0..m)
                .map(|_| (next_rand(&mut state) % n, next_rand(&mut state) % n))
                .collect(),
        );
    }
    edge_lists
        .iter()
        .flat_map(|edges| [true, false].map(|directed| Graph::from_edges(edges, directed)))
        .collect()
}

#[test]
fn incoming_csr_lists_the_same_sources_in_the_same_order() {
    for g in graphs() {
        let (offsets, sources) = g.incoming_csr();
        assert_eq!(offsets.len(), g.n_nodes + 1);
        for v in 0..g.n_nodes {
            assert_eq!(
                sources[offsets[v]..offsets[v + 1]],
                incoming_neighbors_reference(&g, v),
                "node {v} of {g:?}"
            );
        }
    }
    let empty = Graph::new(true);
    let (offsets, sources) = empty.incoming_csr();
    assert_eq!((offsets.len(), sources.len()), (1, 0));
}

#[test]
fn pagerank_and_katz_keep_their_bits() {
    for g in graphs() {
        for (max_iter, tol) in [(0, 1e-6), (1, 0.0), (15, 0.0), (100, 1e-6)] {
            let got = g.pagerank(0.85, max_iter, tol).expect("pagerank");
            let want = pagerank_reference(&g, 0.85, max_iter, tol);
            assert_eq!(bits(&got), bits(&want), "pagerank of {g:?}");

            let got = g.katz_centrality(0.1, max_iter, tol).expect("katz");
            let want = katz_reference(&g, 0.1, max_iter, tol);
            assert_eq!(bits(&got), bits(&want), "katz of {g:?}");
        }
    }
}
