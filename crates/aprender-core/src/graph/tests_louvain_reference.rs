//! Louvain keeps running community totals and modularity visits only pairs in
//! the same community. The full scans they replaced are the reference here.

use super::*;

fn next_rand(state: &mut u64) -> usize {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    (*state >> 16) as usize
}

fn modularity_gain_reference(
    g: &Graph,
    node: NodeId,
    from_comm: usize,
    to_comm: usize,
    node_to_comm: &[usize],
) -> f64 {
    let m = g.n_edges as f64;
    if from_comm == to_comm || m == 0.0 {
        return 0.0;
    }
    let two_m = 2.0 * m;
    let k_i = g.neighbors(node).len() as f64;
    let links = |comm: usize| {
        g.neighbors(node)
            .iter()
            .filter(|&&nb| node_to_comm[nb] == comm && nb != node)
            .count() as f64
    };
    let total = |comm: usize| -> f64 {
        node_to_comm
            .iter()
            .enumerate()
            .filter(|&(n, &c)| c == comm && n != node)
            .map(|(n, _)| g.neighbors(n).len() as f64)
            .sum()
    };
    (links(to_comm) - links(from_comm)) / m
        - k_i * (total(to_comm) - total(from_comm)) / (two_m * m)
}

/// The neighbouring community that gains most, or the node's own with gain 0.
fn best_move_reference(g: &Graph, node: NodeId, node_to_comm: &[usize]) -> (usize, f64) {
    let current = node_to_comm[node];
    let (mut best_comm, mut best_gain) = (current, 0.0);
    let mut tried = std::collections::HashSet::new();
    for &neighbor in g.neighbors(node) {
        let comm = node_to_comm[neighbor];
        if !tried.insert(comm) {
            continue;
        }
        let gain = modularity_gain_reference(g, node, current, comm, node_to_comm);
        if gain > best_gain {
            best_gain = gain;
            best_comm = comm;
        }
    }
    (best_comm, best_gain)
}

fn louvain_reference(g: &Graph) -> Vec<Vec<NodeId>> {
    let mut node_to_comm: Vec<usize> = (0..g.n_nodes).collect();
    let mut improved = true;
    let mut iteration = 0;
    while improved && iteration < 100 {
        improved = false;
        iteration += 1;
        for node in 0..g.n_nodes {
            let (best_comm, best_gain) = best_move_reference(g, node, &node_to_comm);
            if best_comm != node_to_comm[node] && best_gain > 1e-10 {
                node_to_comm[node] = best_comm;
                improved = true;
            }
        }
    }
    let mut communities: HashMap<usize, Vec<NodeId>> = HashMap::new();
    for (node, &comm) in node_to_comm.iter().enumerate() {
        communities.entry(comm).or_default().push(node);
    }
    communities.into_values().collect()
}

fn modularity_reference(g: &Graph, communities: &[Vec<NodeId>]) -> f64 {
    if g.n_nodes == 0 || communities.is_empty() || g.n_edges == 0 {
        return 0.0;
    }
    let mut community_map = vec![None; g.n_nodes];
    for (comm_id, community) in communities.iter().enumerate() {
        for &node in community {
            community_map[node] = Some(comm_id);
        }
    }
    let two_m = 2.0 * g.n_edges as f64;
    let degree = |v: NodeId| g.neighbors(v).len() as f64;
    let mut q = 0.0;
    for i in 0..g.n_nodes {
        for j in 0..g.n_nodes {
            if community_map[i].is_some() && community_map[i] == community_map[j] {
                let a_ij = f64::from(u8::from(g.neighbors(i).contains(&j)));
                q += a_ij - (degree(i) * degree(j)) / two_m;
            }
        }
    }
    q / two_m
}

/// Partition as a set: `louvain` lists communities in hash-map order.
fn sorted(mut communities: Vec<Vec<NodeId>>) -> Vec<Vec<NodeId>> {
    communities.sort();
    communities
}

/// Planted groups with noise, self-loops and duplicate edges.
fn random_graph(state: &mut u64, n: usize, directed: bool) -> Graph {
    let groups = next_rand(state) % 5 + 1;
    let m = next_rand(state) % (4 * n) + 1;
    let edges: Vec<(NodeId, NodeId)> = (0..m)
        .map(|_| {
            let u = next_rand(state) % n;
            let v = next_rand(state) % n;
            if next_rand(state) % 10 < 8 {
                (u, (v / groups * groups + u % groups).min(n - 1))
            } else {
                (u, v)
            }
        })
        .collect();
    Graph::from_edges(&edges, directed)
}

#[test]
fn louvain_finds_the_same_partition() {
    let mut state = 0x2545_F491_4F6C_DD1D;
    for case in 0..80 {
        let g = random_graph(&mut state, 2 + case, case % 4 == 0);
        assert_eq!(
            sorted(g.louvain()),
            sorted(louvain_reference(&g)),
            "case {case}: {g:?}"
        );
    }
}

#[test]
fn modularity_keeps_its_bits() {
    let mut state = 0xD1B5_4A32_D192_ED03;
    for case in 0..80 {
        let g = random_graph(&mut state, 2 + case, case % 4 == 0);
        let n = g.n_nodes;
        let k = next_rand(&mut state) % 6 + 1;
        // Random assignment: some nodes left out, some listed twice.
        let mut communities = vec![Vec::new(); k];
        for _ in 0..n {
            communities[next_rand(&mut state) % k].push(next_rand(&mut state) % n);
        }
        let partitions = [
            communities,
            g.louvain(),
            vec![(0..n).rev().collect()],
            (0..n).map(|v| vec![v]).collect(),
            vec![Vec::new()],
        ];
        for partition in &partitions {
            assert_eq!(
                g.modularity(partition).to_bits(),
                modularity_reference(&g, partition).to_bits(),
                "case {case}: {partition:?} of {g:?}"
            );
        }
    }
}
