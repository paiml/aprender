//! `clustering_coefficient` intersects sorted neighbor lists. The test of every
//! pair of neighbors with a linear search is the reference here.

use super::*;

fn next_rand(state: &mut u64) -> usize {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    (*state >> 16) as usize
}

fn clustering_reference(g: &Graph) -> f64 {
    let (mut triangles, mut triads) = (0_usize, 0_usize);
    for v in 0..g.num_nodes() {
        let neighbors = g.neighbors(v);
        for (i, &u) in neighbors.iter().enumerate() {
            for w in &neighbors[i + 1..] {
                triads += 1;
                triangles += usize::from(g.neighbors(u).contains(w));
            }
        }
    }
    if triads == 0 {
        0.0
    } else {
        triangles as f64 / triads as f64
    }
}

#[test]
fn clustering_coefficient_matches_the_pair_test() {
    let mut state = 0x2545_F491_4F6C_DD1D;
    for case in 0..80 {
        let n = 2 + next_rand(&mut state) % 60;
        // Has self-loops and repeated edges; the hub makes lists of very
        // different lengths
        let mut edges: Vec<(NodeId, NodeId)> = (0..n * (case % 8))
            .map(|_| (next_rand(&mut state) % n, next_rand(&mut state) % n))
            .collect();
        if case % 2 == 0 {
            let hub = next_rand(&mut state) % n;
            edges.extend((0..n).map(|leaf| (hub, leaf)));
        }
        for is_directed in [false, true] {
            let weighted: Vec<_> = edges.iter().map(|&(s, t)| (s, t, 1.5)).collect();
            for g in [
                Graph::from_edges(&edges, is_directed),
                Graph::from_weighted_edges(&weighted, is_directed),
            ] {
                assert_eq!(
                    g.clustering_coefficient().to_bits(),
                    clustering_reference(&g).to_bits(),
                    "directed {is_directed}: {edges:?}"
                );
            }
        }
    }
}
