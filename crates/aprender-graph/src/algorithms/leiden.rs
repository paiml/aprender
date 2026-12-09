//! Deterministic, seeded Leiden community detection (BIO-GRAPH-001, #8242)
//!
//! Implements the three phases of Traag, Waltman & van Eck (2019):
//! 1. **Fast local moving** over a seeded node visitation order (queue of active nodes),
//! 2. **Refinement** that only merges singletons into well-connected refined sub-communities,
//!    so every refined community is internally connected,
//! 3. **Aggregation** of refined sub-communities into super-nodes, initialised from the
//!    parent coarse partition, repeated until no level improves.
//!
//! The graph is treated as undirected: an edge `u -> v` of weight `w` contributes `w` to
//! `A[u][v]` and `A[v][u]`; a self-loop contributes `2w` to `A[u][u]`. Modularity is
//! `Q = Σ_c [in_c / 2m − γ (tot_c / 2m)²]`.
//!
//! Zero external dependencies: node visitation order comes from an in-file `SplitMix64` PRNG.
//!
//! # References
//! - Traag, Waltman & van Eck (2019): "From Louvain to Leiden: guaranteeing well-connected communities"

use super::louvain::CommunityDetectionResult;
use crate::{CsrGraph, NodeId};
use anyhow::{bail, Result};
use std::collections::VecDeque;

/// Configuration for [`leiden`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LeidenConfig {
    /// Seed for the node visitation permutations (same seed ⇒ bit-identical output)
    pub seed: u64,
    /// Modularity resolution `γ` (must be finite and `> 0`)
    pub resolution: f64,
    /// Maximum number of aggregation levels
    pub max_iterations: usize,
    /// Minimum modularity gain required to move a node (must be finite and `>= 0`)
    pub min_modularity_gain: f64,
}

impl LeidenConfig {
    /// Configuration with default `resolution` (1.0), `max_iterations` (50) and
    /// `min_modularity_gain` (1e-6) for the given seed.
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self { seed, resolution: 1.0, max_iterations: 50, min_modularity_gain: 1e-6 }
    }
}

/// Detect communities with the Leiden algorithm.
///
/// Communities are renumbered densely (`0..k`) in first-seen node order, and every returned
/// community is a connected subgraph. The reported `modularity` is the standard `γ = 1`
/// modularity, consistent with [`louvain`](super::louvain::louvain).
///
/// # Errors
///
/// Returns an error if `resolution` is not finite and positive, if
/// `min_modularity_gain` is not finite and non-negative, or if `graph` contains a negative
/// or non-finite edge weight.
///
/// # Example
///
/// ```
/// # use trueno_graph::{CsrGraph, NodeId, leiden, LeidenConfig};
/// let mut graph = CsrGraph::new();
/// graph.add_edge(NodeId(0), NodeId(1), 1.0)?;
/// graph.add_edge(NodeId(1), NodeId(0), 1.0)?;
/// let result = leiden(&graph, LeidenConfig::new(42))?;
/// assert_eq!(result.num_communities, 1);
/// # Ok::<(), anyhow::Error>(())
/// ```
pub fn leiden(graph: &CsrGraph, config: LeidenConfig) -> Result<CommunityDetectionResult> {
    validate(config)?;
    let g0 = WorkGraph::try_from_csr(graph)?;
    let n = g0.degree.len();
    let p = Params { gamma: config.resolution, min_gain: config.min_modularity_gain };

    let raw: Vec<usize> = if g0.total > 0.0 {
        let mut rng = SplitMix64(config.seed);
        optimise(g0.clone(), p, config.max_iterations, &mut rng)
    } else {
        (0..n).collect()
    };

    let (assign, k) = dense(&split_disconnected(&g0, &raw));
    let modularity = modularity(&g0, &assign, k);

    let mut communities: Vec<Vec<NodeId>> = vec![Vec::new(); k];
    for (v, &c) in assign.iter().enumerate() {
        if let Some(id) = u32::try_from(v).ok().map(NodeId) {
            communities[c].push(id);
        }
    }

    Ok(CommunityDetectionResult { communities, num_communities: k, modularity })
}

fn validate(config: LeidenConfig) -> Result<()> {
    if !config.resolution.is_finite() || config.resolution <= 0.0 {
        bail!("leiden: resolution must be finite and > 0, got {}", config.resolution);
    }
    if !config.min_modularity_gain.is_finite() || config.min_modularity_gain < 0.0 {
        bail!(
            "leiden: min_modularity_gain must be finite and >= 0, got {}",
            config.min_modularity_gain
        );
    }
    Ok(())
}

/// Resolution and gain threshold shared by all phases.
#[derive(Debug, Clone, Copy)]
struct Params {
    gamma: f64,
    min_gain: f64,
}

/// `SplitMix64`: tiny, fully deterministic PRNG with no external dependency.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Seeded Fisher–Yates shuffle of `0..n`.
    fn permutation(&mut self, n: usize) -> Vec<usize> {
        let mut order: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            let bound = u64::try_from(i + 1).unwrap_or(u64::MAX);
            let j = usize::try_from(self.next_u64() % bound).unwrap_or(0);
            order.swap(i, j);
        }
        order
    }
}

/// Symmetric weighted graph on dense indices `0..n`.
#[derive(Debug, Clone)]
struct WorkGraph {
    /// Off-diagonal merged weights `A[u][v]`, sorted by `v`
    adj: Vec<Vec<(usize, f64)>>,
    /// Diagonal `A[u][u]`
    self_loop: Vec<f64>,
    /// Weighted degree `k_u = Σ_v A[u][v]`
    degree: Vec<f64>,
    /// `2m = Σ_u k_u`
    total: f64,
}

impl WorkGraph {
    /// Build from ordered entries `(u, v, A[u][v])`; duplicate pairs are summed.
    fn from_entries(n: usize, mut entries: Vec<(usize, usize, f64)>) -> Self {
        entries.sort_unstable_by_key(|&(u, v, _)| (u, v));
        let mut adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
        let mut self_loop = vec![0.0; n];
        for (u, v, w) in entries {
            if u == v {
                self_loop[u] += w;
                continue;
            }
            match adj[u].last_mut() {
                Some((last, acc)) if *last == v => *acc += w,
                _ => adj[u].push((v, w)),
            }
        }
        let degree: Vec<f64> =
            (0..n).map(|u| self_loop[u] + adj[u].iter().map(|&(_, w)| w).sum::<f64>()).collect();
        let total = degree.iter().sum();
        Self { adj, self_loop, degree, total }
    }

    fn try_from_csr(graph: &CsrGraph) -> Result<Self> {
        let mut entries = Vec::with_capacity(graph.num_edges() * 2);
        for (src, targets, weights) in graph.iter_adjacency() {
            let u = src.0 as usize;
            for (&dst, &w) in targets.iter().zip(weights) {
                let v = dst as usize;
                let w = f64::from(w);
                if !w.is_finite() || w < 0.0 {
                    bail!("leiden: edge weight must be finite and >= 0, got {w}");
                }
                if w == 0.0 {
                    continue;
                }
                if u == v {
                    entries.push((u, u, 2.0 * w));
                } else {
                    entries.push((u, v, w));
                    entries.push((v, u, w));
                }
            }
        }
        Ok(Self::from_entries(graph.num_nodes(), entries))
    }

    /// Collapse nodes by `assign` (values `< k`) into a `k`-node graph.
    fn aggregate(&self, assign: &[usize], k: usize) -> Self {
        let mut entries = Vec::new();
        for (u, row) in self.adj.iter().enumerate() {
            let cu = assign[u];
            entries.push((cu, cu, self.self_loop[u]));
            for &(v, w) in row {
                entries.push((cu, assign[v], w));
            }
        }
        Self::from_entries(k, entries)
    }
}

/// Modularity gain of placing a node of degree `deg` into a community with `links` edge
/// weight to it and total degree `comm_tot` (up to a positive constant factor).
fn move_gain(links: f64, deg: f64, comm_tot: f64, gamma: f64, total: f64) -> f64 {
    links - gamma * deg * comm_tot / total
}

/// Scratch accumulator of edge weight from one node to each community.
struct Links {
    weight: Vec<f64>,
    seen: Vec<bool>,
    touched: Vec<usize>,
}

impl Links {
    fn new(n: usize) -> Self {
        Self { weight: vec![0.0; n], seen: vec![false; n], touched: Vec::new() }
    }

    fn add(&mut self, c: usize, w: f64) {
        if !self.seen[c] {
            self.seen[c] = true;
            self.touched.push(c);
        }
        self.weight[c] += w;
    }

    fn get(&self, c: usize) -> f64 {
        self.weight[c]
    }

    fn clear(&mut self) {
        for &c in &self.touched {
            self.weight[c] = 0.0;
            self.seen[c] = false;
        }
        self.touched.clear();
    }
}

/// Run levels until no level improves or `max_levels` is reached; returns the assignment
/// of every node of `g0` to a community id.
fn optimise(mut g: WorkGraph, p: Params, max_levels: usize, rng: &mut SplitMix64) -> Vec<usize> {
    let n = g.degree.len();
    let mut part: Vec<usize> = (0..n).collect();
    let mut node_of: Vec<usize> = (0..n).collect();
    for _ in 0..max_levels {
        if !local_moving(&g, &mut part, p, rng) {
            break;
        }
        let (refined, k) = dense(&refine(&g, &part, p, rng));
        for s in &mut node_of {
            *s = refined[*s];
        }
        let mut parent = vec![0; k];
        for (v, &rv) in refined.iter().enumerate() {
            parent[rv] = part[v];
        }
        let (next_part, _) = dense(&parent);
        let k_prev = g.degree.len();
        g = g.aggregate(&refined, k);
        part = next_part;
        if k == k_prev {
            break;
        }
    }
    (0..n).map(|v| part[node_of[v]]).collect()
}

/// Phase 1: fast local moving. Returns `true` if any node changed community.
fn local_moving(g: &WorkGraph, part: &mut [usize], p: Params, rng: &mut SplitMix64) -> bool {
    let n = g.degree.len();
    let mut comm_tot = vec![0.0; n];
    for (v, &c) in part.iter().enumerate() {
        comm_tot[c] += g.degree[v];
    }
    let mut queue: VecDeque<usize> = rng.permutation(n).into();
    let mut queued = vec![true; n];
    let mut links = Links::new(n);
    let mut moved = false;

    while let Some(v) = queue.pop_front() {
        queued[v] = false;
        let cur = part[v];
        let deg = g.degree[v];
        comm_tot[cur] -= deg;
        for &(u, w) in &g.adj[v] {
            links.add(part[u], w);
        }
        let target = best_target(g, &links, cur, &comm_tot, deg, p);
        links.clear();
        comm_tot[target] += deg;
        if target == cur {
            continue;
        }
        part[v] = target;
        moved = true;
        for &(u, _) in &g.adj[v] {
            if part[u] != target && !queued[u] {
                queued[u] = true;
                queue.push_back(u);
            }
        }
    }
    moved
}

/// Best community for a node currently in `cur`, or `cur` if no move clears the threshold.
fn best_target(
    g: &WorkGraph,
    links: &Links,
    cur: usize,
    comm_tot: &[f64],
    deg: f64,
    p: Params,
) -> usize {
    let cur_gain = move_gain(links.get(cur), deg, comm_tot[cur], p.gamma, g.total);
    let mut best = cur;
    let mut best_gain = cur_gain;
    for &c in &links.touched {
        let gain = move_gain(links.get(c), deg, comm_tot[c], p.gamma, g.total);
        if gain > best_gain {
            best = c;
            best_gain = gain;
        }
    }
    let delta_q = 2.0 * (best_gain - cur_gain) / g.total;
    if best != cur && delta_q > p.min_gain.max(f64::EPSILON) {
        best
    } else {
        cur
    }
}

/// Refined partition: node → refined community id, with per-community membership and degree.
struct Refinement {
    of: Vec<usize>,
    members: Vec<Vec<usize>>,
    deg: Vec<f64>,
}

impl Refinement {
    fn singletons(g: &WorkGraph) -> Self {
        let n = g.degree.len();
        Self {
            of: (0..n).collect(),
            members: (0..n).map(|v| vec![v]).collect(),
            deg: g.degree.clone(),
        }
    }

    fn move_to(&mut self, v: usize, t: usize, kv: f64) {
        let old = self.of[v];
        self.members[old].clear();
        self.deg[old] = 0.0;
        self.of[v] = t;
        self.members[t].push(v);
        self.deg[t] += kv;
    }

    /// `E(T, C \ T)`: weight from refined community `t` to the rest of coarse community `c`.
    fn external_weight(&self, g: &WorkGraph, t: usize, part: &[usize], c: usize) -> f64 {
        self.members[t]
            .iter()
            .flat_map(|&i| g.adj[i].iter())
            .filter(|&&(j, _)| part[j] == c && self.of[j] != t)
            .map(|&(_, w)| w)
            .sum()
    }
}

/// Immutable context shared across node refinement steps.
struct RefineCtx<'a> {
    g: &'a WorkGraph,
    part: &'a [usize],
    comm_deg: &'a [f64],
    p: Params,
}

/// Phase 2: refinement. Singletons merge into well-connected refined sub-communities
/// inside their coarse community, so every refined community stays connected.
fn refine(g: &WorkGraph, part: &[usize], p: Params, rng: &mut SplitMix64) -> Vec<usize> {
    let n = g.degree.len();
    let mut comm_deg = vec![0.0; n];
    for (v, &c) in part.iter().enumerate() {
        comm_deg[c] += g.degree[v];
    }
    let ctx = RefineCtx { g, part, comm_deg: &comm_deg, p };
    let mut r = Refinement::singletons(g);
    let mut links = Links::new(n);
    for v in rng.permutation(n) {
        if r.members[r.of[v]].len() == 1 {
            refine_node(&ctx, &mut r, &mut links, v);
        }
    }
    r.of
}

/// Try to merge singleton `v` into a well-connected refined community of its coarse community.
fn refine_node(ctx: &RefineCtx<'_>, r: &mut Refinement, links: &mut Links, v: usize) {
    let c = ctx.part[v];
    let kv = ctx.g.degree[v];
    let mut e_v = 0.0;
    for &(u, w) in &ctx.g.adj[v] {
        if ctx.part[u] == c {
            links.add(r.of[u], w);
            e_v += w;
        }
    }
    let rest = ctx.comm_deg[c] - kv;
    if e_v >= ctx.p.gamma * kv * rest / ctx.g.total {
        if let Some(t) = best_refined(ctx, links, r, c, v) {
            r.move_to(v, t, kv);
        }
    }
    links.clear();
}

/// Best well-connected refined community `T` for singleton `v` (gain `>= 0`, `links > 0`).
fn best_refined(
    ctx: &RefineCtx<'_>,
    links: &Links,
    r: &Refinement,
    c: usize,
    v: usize,
) -> Option<usize> {
    let kv = ctx.g.degree[v];
    let k_c = ctx.comm_deg[c];
    let mut best: Option<(usize, f64)> = None;
    for &t in &links.touched {
        let gain = links.get(t) - ctx.p.gamma * kv * r.deg[t] / ctx.g.total;
        if gain < 0.0 || best.is_some_and(|(_, bg)| gain <= bg) {
            continue;
        }
        let k_t = r.deg[t];
        let ext = r.external_weight(ctx.g, t, ctx.part, c);
        if ext >= ctx.p.gamma * k_t * (k_c - k_t) / ctx.g.total {
            best = Some((t, gain));
        }
    }
    best.map(|(t, _)| t)
}

/// Renumber ids densely in first-seen order; returns `(dense ids, count)`.
fn dense(ids: &[usize]) -> (Vec<usize>, usize) {
    let bound = ids.iter().max().map_or(0, |m| m + 1);
    let mut map = vec![usize::MAX; bound];
    let mut next = 0;
    let out = ids
        .iter()
        .map(|&id| {
            if map[id] == usize::MAX {
                map[id] = next;
                next += 1;
            }
            map[id]
        })
        .collect();
    (out, next)
}

/// Split every community into its connected components, so no returned community is
/// disconnected. Splitting never lowers modularity (no edges cross the parts).
fn split_disconnected(g: &WorkGraph, assign: &[usize]) -> Vec<usize> {
    let n = assign.len();
    let mut label = vec![usize::MAX; n];
    let mut next = 0;
    let mut stack = Vec::new();
    for s in 0..n {
        if label[s] != usize::MAX {
            continue;
        }
        label[s] = next;
        stack.push(s);
        while let Some(v) = stack.pop() {
            for &(u, _) in &g.adj[v] {
                if label[u] == usize::MAX && assign[u] == assign[v] {
                    label[u] = next;
                    stack.push(u);
                }
            }
        }
        next += 1;
    }
    label
}

/// Standard `γ = 1` modularity of a dense assignment with `k` communities.
fn modularity(g: &WorkGraph, assign: &[usize], k: usize) -> f64 {
    if g.total <= 0.0 {
        return 0.0;
    }
    let mut inside = vec![0.0; k];
    let mut tot = vec![0.0; k];
    for (v, &c) in assign.iter().enumerate() {
        tot[c] += g.degree[v];
        inside[c] += g.self_loop[v];
        for &(u, w) in &g.adj[v] {
            if assign[u] == c {
                inside[c] += w;
            }
        }
    }
    inside.iter().zip(&tot).map(|(i, t)| i / g.total - (t / g.total).powi(2)).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Undirected unit-weight graph from an edge list (both directions inserted).
    fn undirected(edges: &[(u32, u32)]) -> CsrGraph {
        let mut g = CsrGraph::new();
        for &(a, b) in edges {
            g.add_edge(NodeId(a), NodeId(b), 1.0).unwrap();
            if a != b {
                g.add_edge(NodeId(b), NodeId(a), 1.0).unwrap();
            }
        }
        g
    }

    fn clique(offset: u32, size: u32) -> Vec<(u32, u32)> {
        let mut edges = Vec::new();
        for i in 0..size {
            for j in (i + 1)..size {
                edges.push((offset + i, offset + j));
            }
        }
        edges
    }

    /// Ring of `count` cliques of `size` nodes, consecutive cliques joined by one edge.
    fn ring_of_cliques(count: u32, size: u32) -> CsrGraph {
        let mut edges = Vec::new();
        for c in 0..count {
            edges.extend(clique(c * size, size));
            edges.push((c * size, ((c + 1) % count) * size + 1));
        }
        undirected(&edges)
    }

    fn is_connected(graph: &CsrGraph, members: &[NodeId]) -> bool {
        let Some(&start) = members.first() else { return true };
        let mut seen = std::collections::HashSet::from([start]);
        let mut stack = vec![start];
        while let Some(v) = stack.pop() {
            let (targets, _) = graph.adjacency(v);
            for &t in targets {
                let u = NodeId(t);
                if members.contains(&u) && seen.insert(u) {
                    stack.push(u);
                }
            }
        }
        seen.len() == members.len()
    }

    #[test]
    fn test_empty_graph() {
        let r = leiden(&CsrGraph::new(), LeidenConfig::new(7)).unwrap();
        assert_eq!(r.num_communities, 0);
        assert!(r.communities.is_empty());
        assert_eq!(r.modularity, 0.0);
    }

    #[test]
    fn test_edgeless_graph_all_singletons() {
        // Zero-weight self-loop creates nodes 0..=3 without any real edge
        let mut g = CsrGraph::new();
        g.add_edge(NodeId(3), NodeId(3), 0.0).unwrap();
        let r = leiden(&g, LeidenConfig::new(1)).unwrap();
        assert_eq!(r.num_communities, 4);
        assert_eq!(r.modularity, 0.0);
        for (i, c) in r.communities.iter().enumerate() {
            assert_eq!(c, &vec![NodeId(i as u32)]);
        }
    }

    #[test]
    fn test_single_node_self_loop() {
        let mut g = CsrGraph::new();
        g.add_edge(NodeId(0), NodeId(0), 1.0).unwrap();
        let r = leiden(&g, LeidenConfig::new(0)).unwrap();
        assert_eq!(r.num_communities, 1);
        assert_eq!(r.communities[0], vec![NodeId(0)]);
        assert!(r.modularity.abs() < 1e-12);
    }

    #[test]
    fn test_invalid_config_refused() {
        let g = undirected(&[(0, 1)]);
        let base = LeidenConfig::new(3);
        let bad = [
            LeidenConfig { resolution: 0.0, ..base },
            LeidenConfig { resolution: -1.0, ..base },
            LeidenConfig { resolution: f64::NAN, ..base },
            LeidenConfig { resolution: f64::INFINITY, ..base },
            LeidenConfig { min_modularity_gain: -1e-3, ..base },
            LeidenConfig { min_modularity_gain: f64::NAN, ..base },
        ];
        for cfg in bad {
            assert!(leiden(&g, cfg).is_err(), "expected refusal for {cfg:?}");
        }
        assert!(leiden(&g, base).is_ok());
    }

    #[test]
    fn test_barbell_recovers_two_cliques() {
        // Two K4 cliques joined by a single bridge 3-4
        let mut edges = clique(0, 4);
        edges.extend(clique(4, 4));
        edges.push((3, 4));
        let g = undirected(&edges);
        let r = leiden(&g, LeidenConfig::new(42)).unwrap();
        assert_eq!(r.num_communities, 2);
        assert_eq!(r.get_community(NodeId(0)), r.get_community(NodeId(3)));
        assert_eq!(r.get_community(NodeId(4)), r.get_community(NodeId(7)));
        assert_ne!(r.get_community(NodeId(0)), r.get_community(NodeId(4)));
        assert!(r.modularity > 0.0);
    }

    #[test]
    fn test_every_community_is_connected() {
        // Ring of cliques stresses local moving; refinement must keep communities connected
        let g = ring_of_cliques(6, 5);
        for seed in 0..20 {
            let r = leiden(&g, LeidenConfig::new(seed)).unwrap();
            let mut assigned = 0;
            for members in &r.communities {
                assigned += members.len();
                assert!(is_connected(&g, members), "seed {seed}: disconnected {members:?}");
            }
            assert_eq!(assigned, g.num_nodes(), "seed {seed}: every node assigned once");
        }
    }

    #[test]
    fn test_disconnected_components_separate() {
        let mut edges = vec![(0, 1), (1, 2), (2, 0)];
        edges.extend([(3, 4), (4, 5), (5, 3)]);
        let g = undirected(&edges);
        let r = leiden(&g, LeidenConfig::new(9)).unwrap();
        assert_eq!(r.num_communities, 2);
        assert_ne!(r.get_community(NodeId(0)), r.get_community(NodeId(3)));
        assert!(r.modularity > 0.0);
    }

    #[test]
    fn test_determinism_bit_identical() {
        let g = ring_of_cliques(5, 4);
        let a = leiden(&g, LeidenConfig::new(12345)).unwrap();
        let b = leiden(&g, LeidenConfig::new(12345)).unwrap();
        assert_eq!(a.communities, b.communities);
        assert_eq!(a.modularity.to_bits(), b.modularity.to_bits());
    }

    #[test]
    fn test_resolution_sensitivity() {
        let g = ring_of_cliques(6, 5);
        let coarse = leiden(&g, LeidenConfig { resolution: 0.05, ..LeidenConfig::new(5) }).unwrap();
        let fine = leiden(&g, LeidenConfig { resolution: 4.0, ..LeidenConfig::new(5) }).unwrap();
        assert!(
            fine.num_communities > coarse.num_communities,
            "high resolution ({}) should split more than low ({})",
            fine.num_communities,
            coarse.num_communities
        );
    }

    #[test]
    fn test_dense_first_seen_numbering() {
        let g = undirected(&[(5, 6), (6, 7), (0, 1)]);
        let r = leiden(&g, LeidenConfig::new(2)).unwrap();
        // Community 0 must contain the lowest-numbered node that is assigned
        assert_eq!(r.get_community(NodeId(0)), Some(0));
        for (i, c) in r.communities.iter().enumerate() {
            assert!(!c.is_empty(), "community {i} must be non-empty");
        }
    }

    #[test]
    fn test_permutation_is_bijection() {
        let mut rng = SplitMix64(99);
        let mut perm = rng.permutation(50);
        perm.sort_unstable();
        assert_eq!(perm, (0..50).collect::<Vec<_>>());
        assert_eq!(SplitMix64(0).permutation(0), Vec::<usize>::new());
    }

    #[test]
    fn test_dense_maps_ids_in_first_seen_order() {
        let (out, k) = dense(&[7, 3, 7, 0, 3]);
        assert_eq!(out, vec![0, 1, 0, 2, 1]);
        assert_eq!(k, 3);
    }

    #[test]
    fn test_invalid_edge_weights_refused() {
        for bad_w in [-0.5_f32, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut g = CsrGraph::new();
            g.add_edge(NodeId(0), NodeId(1), bad_w).unwrap();
            assert!(
                leiden(&g, LeidenConfig::new(1)).is_err(),
                "expected refusal for weight {bad_w}"
            );
        }
    }

    #[test]
    fn test_zero_weight_edge_does_not_connect() {
        let mut g = CsrGraph::new();
        g.add_edge(NodeId(0), NodeId(1), 0.0).unwrap();
        g.add_edge(NodeId(1), NodeId(0), 0.0).unwrap();
        let r = leiden(&g, LeidenConfig::new(1)).unwrap();
        assert_eq!(r.num_communities, 2);
        assert_ne!(r.get_community(NodeId(0)), r.get_community(NodeId(1)));
    }
}
