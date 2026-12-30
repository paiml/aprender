//! Hierarchical Navigable Small World (HNSW) index.
//!
//! HNSW is a graph-based approximate nearest neighbor search algorithm
//! achieving O(log n) query complexity with high recall (>95%).
//!
//! # Algorithm
//!
//! - Multi-layer graph structure (like skip lists)
//! - Each node connects to M neighbors per layer
//! - Top layers: sparse (navigation), bottom layer: dense (all elements)
//! - Search: greedy descent from top to bottom
//!
//! # References
//!
//! Malkov & Yashunin (2018). "Efficient and robust approximate nearest
//! neighbor search using Hierarchical Navigable Small World graphs."
//! IEEE TPAMI. <https://arxiv.org/abs/1603.09320>
//!
//! # Examples
//!
//! ```
//! use aprender::index::hnsw::HNSWIndex;
//! use aprender::primitives::Vector;
//!
//! let mut index = HNSWIndex::new(16, 200, 0.0);
//!
//! // Add items
//! index.add("doc1", Vector::from_slice(&[1.0, 0.0, 0.0]));
//! index.add("doc2", Vector::from_slice(&[0.0, 1.0, 0.0]));
//! index.add("doc3", Vector::from_slice(&[0.8, 0.2, 0.0]));
//!
//! // Search
//! let query = Vector::from_slice(&[0.9, 0.1, 0.0]);
//! let results = index.search(&query, 2);
//!
//! assert_eq!(results[0].0, "doc1");  // Closest
//! ```

use crate::primitives::Vector;
use rand::rngs::{StdRng, ThreadRng};
use rand::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

/// Random number generator backend for HNSW probabilistic layer assignment.
#[derive(Debug)]
enum HnswRng {
    /// Non-deterministic thread-local RNG (`seed == 0.0` or post-deserialize).
    Thread(ThreadRng),
    /// Deterministic seeded RNG (`seed != 0.0`), boxed to avoid `large_enum_variant`.
    Seeded(Box<StdRng>),
}

impl Default for HnswRng {
    fn default() -> Self {
        Self::Thread(rand::rng())
    }
}

impl HnswRng {
    fn random_unit(&mut self) -> f64 {
        match self {
            Self::Thread(rng) => rng.random_range(0.0..1.0),
            Self::Seeded(rng) => rng.random_range(0.0..1.0),
        }
    }
}

/// Mutable search buffers threaded into [`HNSWIndex::explore_neighbors`].
struct LayerSearchState<'a> {
    visited: &'a mut HashSet<usize>,
    candidates: &'a mut Vec<(usize, f64)>,
    best: &'a mut Vec<(usize, f64)>,
}

/// HNSW index for approximate nearest neighbor search.
///
/// # Configuration
///
/// - `m`: Max connections per node (typical: 12-48)
/// - `ef_construction`: Size of dynamic candidate list during construction (typical: 100-200)
/// - `ml`: Level multiplier for probabilistic layer assignment (default: 1/ln(2))
#[derive(Debug, Serialize, Deserialize)]
pub struct HNSWIndex {
    /// Maximum number of connections per node
    m: usize,
    /// Maximum number of connections for layer 0 (2*M)
    max_m0: usize,
    /// Size of dynamic candidate list during construction
    ef_construction: usize,
    /// Level multiplier (1/ln(2) ≈ 1.44)
    ml: f64,
    /// All nodes in the graph
    nodes: Vec<Node>,
    /// Mapping from item ID to node index
    item_to_node: HashMap<String, usize>,
    /// Entry point (top layer node)
    entry_point: Option<usize>,
    /// Random number generator. Skipped on serde round-trip — replaced
    /// by a fresh thread-local RNG on deserialize because (a) RNG state
    /// is not part of the index's logical content and (b) `ThreadRng`
    /// is intentionally not serializable. HELIX-IDEA-001 Phase 1
    /// (`PersistentHnsw`) relies on this skip: the graph and node
    /// table round-trip exactly while RNG state regenerates lazily.
    #[serde(skip, default)]
    rng: HnswRng,
}

/// Node in the HNSW graph.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct Node {
    /// Item identifier
    item_id: String,
    /// Feature vector
    vector: Vector<f64>,
    /// Connections per layer (layer -> neighbor indices)
    connections: Vec<Vec<usize>>,
}

impl HNSWIndex {
    /// Create a new HNSW index.
    ///
    /// # Arguments
    ///
    /// * `m` - Maximum connections per node (12-48 recommended)
    /// * `ef_construction` - Construction parameter (100-200 recommended)
    /// * `seed` - Random seed for probabilistic layer assignment. Any non-zero
    ///   value seeds a deterministic `StdRng` from `seed.to_bits()`, so
    ///   replaying the same insertions produces an identical graph and
    ///   identical search results. A seed of `0.0` (including `-0.0`)
    ///   preserves non-deterministic `ThreadRng` behavior.
    ///
    /// # Examples
    ///
    /// ```
    /// use aprender::index::hnsw::HNSWIndex;
    ///
    /// // Non-deterministic ThreadRng (seed == 0.0)
    /// let index = HNSWIndex::new(16, 200, 0.0);
    ///
    /// // Deterministic seeded index (any non-zero seed)
    /// let seeded = HNSWIndex::new(16, 200, 42.0);
    /// ```
    #[must_use]
    pub fn new(m: usize, ef_construction: usize, seed: f64) -> Self {
        let rng = if seed == 0.0 {
            HnswRng::Thread(rand::rng())
        } else {
            HnswRng::Seeded(Box::new(StdRng::seed_from_u64(seed.to_bits())))
        };
        Self {
            m,
            max_m0: 2 * m,
            ef_construction,
            ml: 1.0 / (2.0_f64).ln(), // 1/ln(2)
            nodes: Vec::new(),
            item_to_node: HashMap::new(),
            entry_point: None,
            rng,
        }
    }

    /// Add an item to the index.
    ///
    /// # Arguments
    ///
    /// * `item_id` - Unique identifier for the item
    /// * `vector` - Feature vector
    ///
    /// # Examples
    ///
    /// ```
    /// use aprender::index::hnsw::HNSWIndex;
    /// use aprender::primitives::Vector;
    ///
    /// let mut index = HNSWIndex::new(16, 200, 0.0);
    /// index.add("item1", Vector::from_slice(&[1.0, 2.0, 3.0]));
    /// ```
    pub fn add(&mut self, item_id: impl Into<String>, vector: Vector<f64>) {
        let item_id = item_id.into();

        // Determine layer for this node
        let layer = self.random_layer();

        // Create node
        let node_idx = self.nodes.len();
        let connections = vec![Vec::new(); layer + 1];
        let node = Node {
            item_id: item_id.clone(),
            vector,
            connections,
        };

        self.nodes.push(node);
        self.item_to_node.insert(item_id, node_idx);

        // If first node, set as entry point
        if self.entry_point.is_none() {
            self.entry_point = Some(node_idx);
            return;
        }

        // Insert node into graph
        self.insert_node(node_idx, layer);
    }

    /// Search for k nearest neighbors.
    ///
    /// # Arguments
    ///
    /// * `query` - Query vector
    /// * `k` - Number of neighbors to return
    ///
    /// # Returns
    ///
    /// List of (`item_id`, distance) pairs, sorted by distance (closest first)
    ///
    /// # Examples
    ///
    /// ```
    /// use aprender::index::hnsw::HNSWIndex;
    /// use aprender::primitives::Vector;
    ///
    /// let mut index = HNSWIndex::new(16, 200, 0.0);
    /// index.add("a", Vector::from_slice(&[1.0, 0.0]));
    /// index.add("b", Vector::from_slice(&[0.0, 1.0]));
    ///
    /// let query = Vector::from_slice(&[0.9, 0.1]);
    /// let results = index.search(&query, 1);
    ///
    /// assert_eq!(results[0].0, "a");
    /// ```
    #[must_use]
    pub fn search(&self, query: &Vector<f64>, k: usize) -> Vec<(String, f64)> {
        if self.nodes.is_empty() || self.entry_point.is_none() {
            return Vec::new();
        }

        let ep = self.entry_point.expect("Entry point exists");
        let top_layer = self.nodes[ep].connections.len().saturating_sub(1);

        // Search from top layer to layer 1
        let mut curr = ep;
        for lc in (1..=top_layer).rev() {
            curr = self
                .search_layer(query, curr, 1, lc)
                .into_iter()
                .next()
                .unwrap_or(curr);
        }

        // Search layer 0 with ef
        let candidates = self.search_layer(query, curr, k.max(self.ef_construction), 0);

        // Return top-k with item IDs, sorted by distance (closest first)
        let mut results: Vec<(String, f64)> = candidates
            .into_iter()
            .map(|idx| {
                let node = &self.nodes[idx];
                let dist = Self::distance(query, &node.vector);
                (node.item_id.clone(), dist)
            })
            .collect();

        // Sort by distance (ascending - closest first)
        results.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));

        // Return top-k
        results.into_iter().take(k).collect()
    }

    /// Number of items in the index.
    ///
    /// # Examples
    ///
    /// ```
    /// use aprender::index::hnsw::HNSWIndex;
    /// use aprender::primitives::Vector;
    ///
    /// let mut index = HNSWIndex::new(16, 200, 0.0);
    /// assert_eq!(index.len(), 0);
    ///
    /// index.add("item1", Vector::from_slice(&[1.0]));
    /// assert_eq!(index.len(), 1);
    /// ```
    #[must_use]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Check if index is empty.
    ///
    /// # Examples
    ///
    /// ```
    /// use aprender::index::hnsw::HNSWIndex;
    ///
    /// let index = HNSWIndex::new(16, 200, 0.0);
    /// assert!(index.is_empty());
    /// ```
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Get the M parameter (max connections per node).
    ///
    /// # Examples
    ///
    /// ```
    /// use aprender::index::hnsw::HNSWIndex;
    ///
    /// let index = HNSWIndex::new(16, 200, 0.0);
    /// assert_eq!(index.m(), 16);
    /// ```
    #[must_use]
    pub fn m(&self) -> usize {
        self.m
    }

    /// Get the `ef_construction` parameter.
    ///
    /// # Examples
    ///
    /// ```
    /// use aprender::index::hnsw::HNSWIndex;
    ///
    /// let index = HNSWIndex::new(16, 200, 0.0);
    /// assert_eq!(index.ef_construction(), 200);
    /// ```
    #[must_use]
    pub fn ef_construction(&self) -> usize {
        self.ef_construction
    }

    /// Randomly select layer for new node.
    ///
    /// Uses exponential decay: P(layer = l) ~ exp(-l / ml)
    fn random_layer(&mut self) -> usize {
        let r: f64 = self.rng.random_unit();
        (-r.ln() * self.ml).floor() as usize
    }

    /// Insert node into the graph at specified layer.
    fn insert_node(&mut self, node_idx: usize, layer: usize) {
        let ep = self.entry_point.expect("Entry point exists");
        let top_layer = self.nodes[ep].connections.len().saturating_sub(1);

        // Search from top to target layer
        let mut curr = ep;
        for lc in (layer + 1..=top_layer).rev() {
            curr = self
                .search_layer_node(node_idx, curr, 1, lc)
                .into_iter()
                .next()
                .unwrap_or(curr);
        }

        // Insert at each layer from top down to 0
        for lc in (0..=layer).rev() {
            let candidates = self.search_layer_node(node_idx, curr, self.ef_construction, lc);

            // Select M nearest neighbors
            let m = if lc == 0 { self.max_m0 } else { self.m };
            let neighbors: Vec<usize> = candidates.into_iter().take(m).collect();

            // Add bidirectional connections
            for &neighbor in &neighbors {
                // Add neighbor to new node
                self.nodes[node_idx].connections[lc].push(neighbor);

                // Add new node to neighbor (with pruning if needed)
                // Only if neighbor has this layer
                if lc < self.nodes[neighbor].connections.len() {
                    self.nodes[neighbor].connections[lc].push(node_idx);
                    self.prune_connections(neighbor, lc, m);
                }
            }

            if let Some(&first) = neighbors.first() {
                curr = first;
            }
        }

        // Update entry point if new node has higher layer
        if layer > top_layer {
            self.entry_point = Some(node_idx);
        }
    }

    /// Search a single layer for nearest neighbors to query.
    fn search_layer(
        &self,
        query: &Vector<f64>,
        entry: usize,
        ef: usize,
        layer: usize,
    ) -> Vec<usize> {
        let mut visited = HashSet::new();
        let mut candidates = Vec::new();
        let mut best = Vec::new();

        // Initialize with entry point
        let entry_dist = Self::distance(query, &self.nodes[entry].vector);
        candidates.push((entry, entry_dist));
        best.push((entry, entry_dist));
        visited.insert(entry);

        while let Some((curr, _)) = candidates.pop() {
            // Get worst distance in best set
            let worst_best_dist = best
                .iter()
                .map(|(_, d)| *d)
                .fold(f64::NEG_INFINITY, f64::max);

            // Stop if current is farther than worst in best
            let curr_dist = Self::distance(query, &self.nodes[curr].vector);
            if curr_dist > worst_best_dist && best.len() >= ef {
                break;
            }

            // Explore neighbors
            if let Some(neighbors) = self.nodes[curr].connections.get(layer) {
                let mut state = LayerSearchState {
                    visited: &mut visited,
                    candidates: &mut candidates,
                    best: &mut best,
                };
                self.explore_neighbors(query, neighbors, ef, worst_best_dist, &mut state);
            }
        }

        best.into_iter().map(|(idx, _)| idx).collect()
    }

    /// Explore `neighbors` of a node, adding qualifying unvisited nodes to `candidates` and `best`.
    fn explore_neighbors(
        &self,
        query: &Vector<f64>,
        neighbors: &[usize],
        ef: usize,
        worst_best_dist: f64,
        state: &mut LayerSearchState<'_>,
    ) {
        for &neighbor in neighbors {
            if !state.visited.insert(neighbor) {
                continue;
            }
            let neighbor_dist = Self::distance(query, &self.nodes[neighbor].vector);
            if neighbor_dist < worst_best_dist || state.best.len() < ef {
                state.candidates.push((neighbor, neighbor_dist));
                state.best.push((neighbor, neighbor_dist));

                // Sort by distance (ascending)
                state
                    .candidates
                    .sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                state
                    .best
                    .sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));

                // Keep only ef best
                if state.best.len() > ef {
                    state.best.truncate(ef);
                }
            }
        }
    }

    /// Search a single layer for nearest neighbors to a node.
    fn search_layer_node(
        &self,
        node_idx: usize,
        entry: usize,
        ef: usize,
        layer: usize,
    ) -> Vec<usize> {
        self.search_layer(&self.nodes[node_idx].vector, entry, ef, layer)
    }

    /// Prune connections to maintain max M neighbors.
    fn prune_connections(&mut self, node_idx: usize, layer: usize, max_m: usize) {
        if self.nodes[node_idx].connections[layer].len() <= max_m {
            return;
        }

        // Get distances to all neighbors
        let node_vec = self.nodes[node_idx].vector.clone();
        let mut neighbors: Vec<(usize, f64)> = self.nodes[node_idx].connections[layer]
            .iter()
            .map(|&neighbor| {
                let dist = Self::distance(&node_vec, &self.nodes[neighbor].vector);
                (neighbor, dist)
            })
            .collect();

        // Sort by distance (ascending)
        neighbors.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));

        // Keep only max_m closest
        self.nodes[node_idx].connections[layer] = neighbors
            .into_iter()
            .take(max_m)
            .map(|(idx, _)| idx)
            .collect();
    }

    /// Compute cosine distance (1 - cosine similarity).
    ///
    /// Returns values in [0, 2]:
    /// - 0: identical vectors
    /// - 1: orthogonal
    /// - 2: opposite direction
    fn distance(a: &Vector<f64>, b: &Vector<f64>) -> f64 {
        if a.len() != b.len() {
            return f64::INFINITY;
        }

        // One pass for the three sums. Each still adds its terms in the order of the
        // vector, so the result has the same bits as with a pass for each.
        let (mut dot, mut aa, mut bb) = (0.0, 0.0, 0.0);
        for (&x, &y) in a.as_slice().iter().zip(b.as_slice()) {
            dot += x * y;
            aa += x * x;
            bb += y * y;
        }
        let (norm_a, norm_b) = (aa.sqrt(), bb.sqrt());

        if norm_a == 0.0 || norm_b == 0.0 {
            return f64::INFINITY;
        }

        let cos_sim = dot / (norm_a * norm_b);
        1.0 - cos_sim.clamp(-1.0, 1.0)
    }
}

#[cfg(test)]
#[path = "hnsw_tests.rs"]
mod tests;
