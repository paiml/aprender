pub(crate) use super::*;

#[test]
fn test_empty_index() {
    let index = HNSWIndex::new(16, 200, 0.0);
    assert!(index.is_empty());
    assert_eq!(index.len(), 0);
}

#[test]
fn test_add_single_item() {
    let mut index = HNSWIndex::new(16, 200, 0.0);
    index.add("item1", Vector::from_slice(&[1.0, 2.0, 3.0]));
    assert_eq!(index.len(), 1);
    assert!(!index.is_empty());
}

#[test]
fn test_search_single_item() {
    let mut index = HNSWIndex::new(16, 200, 0.0);
    index.add("item1", Vector::from_slice(&[1.0, 2.0, 3.0]));

    let query = Vector::from_slice(&[1.0, 2.0, 3.0]);
    let results = index.search(&query, 1);

    assert_eq!(results.len(), 1);
    assert_eq!(results[0].0, "item1");
    assert!(results[0].1 < 1e-6); // Distance ~0
}

#[test]
fn test_search_multiple_items() {
    let mut index = HNSWIndex::new(16, 200, 0.0);
    index.add("a", Vector::from_slice(&[1.0, 0.0, 0.0]));
    index.add("b", Vector::from_slice(&[0.0, 1.0, 0.0]));
    index.add("c", Vector::from_slice(&[0.0, 0.0, 1.0]));

    let query = Vector::from_slice(&[0.9, 0.1, 0.0]);
    let results = index.search(&query, 2);

    assert_eq!(results.len(), 2);
    assert_eq!(results[0].0, "a"); // Closest to [1,0,0]
}

#[test]
fn test_search_k_larger_than_index() {
    let mut index = HNSWIndex::new(16, 200, 0.0);
    index.add("a", Vector::from_slice(&[1.0]));
    index.add("b", Vector::from_slice(&[2.0]));

    let query = Vector::from_slice(&[1.5]);
    let results = index.search(&query, 10);

    assert_eq!(results.len(), 2); // Only 2 items available
}

#[test]
fn test_cosine_distance() {
    // Identical vectors
    let a = Vector::from_slice(&[1.0, 0.0]);
    let b = Vector::from_slice(&[1.0, 0.0]);
    assert!(HNSWIndex::distance(&a, &b) < 1e-10);

    // Orthogonal vectors
    let a = Vector::from_slice(&[1.0, 0.0]);
    let b = Vector::from_slice(&[0.0, 1.0]);
    assert!((HNSWIndex::distance(&a, &b) - 1.0).abs() < 1e-10);

    // Opposite vectors
    let a = Vector::from_slice(&[1.0, 0.0]);
    let b = Vector::from_slice(&[-1.0, 0.0]);
    assert!((HNSWIndex::distance(&a, &b) - 2.0).abs() < 1e-10);
}

#[test]
fn test_search_order_by_similarity() {
    let mut index = HNSWIndex::new(16, 200, 0.0);

    // Add items at different angles (cosine distance measures angle, not magnitude)
    index.add("closest", Vector::from_slice(&[1.0, 0.1])); // ~6 degrees from x-axis
    index.add("medium", Vector::from_slice(&[1.0, 1.0])); // 45 degrees from x-axis
    index.add("farthest", Vector::from_slice(&[0.1, 1.0])); // ~84 degrees from x-axis

    let query = Vector::from_slice(&[1.0, 0.0]); // 0 degrees from x-axis
    let results = index.search(&query, 3);

    assert_eq!(results.len(), 3);
    // Results should be ordered by cosine distance (ascending)
    assert!(
        results[0].1 <= results[1].1,
        "First result should be closest"
    );
    assert!(
        results[1].1 <= results[2].1,
        "Second result should be closer than or equal to third"
    );

    // Verify that "farthest" has the largest distance
    let farthest_dist = results
        .iter()
        .find(|(id, _)| id == "farthest")
        .expect("farthest should be in results")
        .1;
    let closest_dist = results
        .iter()
        .find(|(id, _)| id == "closest")
        .expect("closest should be in results")
        .1;
    assert!(
        farthest_dist > closest_dist,
        "Farthest should have larger distance than closest"
    );
}

#[test]
fn test_empty_search() {
    let index = HNSWIndex::new(16, 200, 0.0);
    let query = Vector::from_slice(&[1.0, 2.0]);
    let results = index.search(&query, 5);
    assert!(results.is_empty());
}

#[test]
fn test_search_debug() {
    let mut index = HNSWIndex::new(16, 200, 0.0);

    index.add("a", Vector::from_slice(&[1.0, 1.0]));
    index.add("b", Vector::from_slice(&[2.0, 2.0]));
    index.add("c", Vector::from_slice(&[10.0, 10.0]));

    let query = Vector::from_slice(&[0.9, 0.9]);
    let results = index.search(&query, 3);

    // Print results for debugging
    for (i, (id, dist)) in results.iter().enumerate() {
        eprintln!("[{i}] id={id}, dist={dist:.6}");
    }

    // Just check that we get 3 results
    assert_eq!(results.len(), 3);
}

// ================================================================
// Additional coverage tests for missed branches
// ================================================================

#[test]
fn test_distance_mismatched_lengths() {
    let a = Vector::from_slice(&[1.0, 2.0, 3.0]);
    let b = Vector::from_slice(&[1.0, 2.0]);
    let dist = HNSWIndex::distance(&a, &b);
    assert!(dist.is_infinite());
}

#[test]
fn test_distance_zero_vector_a() {
    let a = Vector::from_slice(&[0.0, 0.0, 0.0]);
    let b = Vector::from_slice(&[1.0, 2.0, 3.0]);
    let dist = HNSWIndex::distance(&a, &b);
    assert!(dist.is_infinite());
}

#[test]
fn test_distance_zero_vector_b() {
    let a = Vector::from_slice(&[1.0, 2.0, 3.0]);
    let b = Vector::from_slice(&[0.0, 0.0, 0.0]);
    let dist = HNSWIndex::distance(&a, &b);
    assert!(dist.is_infinite());
}

#[test]
fn test_distance_both_zero_vectors() {
    let a = Vector::from_slice(&[0.0, 0.0]);
    let b = Vector::from_slice(&[0.0, 0.0]);
    let dist = HNSWIndex::distance(&a, &b);
    assert!(dist.is_infinite());
}

#[test]
fn test_m_accessor() {
    let index = HNSWIndex::new(32, 100, 0.0);
    assert_eq!(index.m(), 32);
}

#[test]
fn test_ef_construction_accessor() {
    let index = HNSWIndex::new(16, 300, 0.0);
    assert_eq!(index.ef_construction(), 300);
}

#[test]
fn test_search_empty_query_on_nonempty_index() {
    // Test with a zero-length query vector against items with different length
    let mut index = HNSWIndex::new(16, 200, 0.0);
    index.add("item1", Vector::from_slice(&[1.0, 2.0, 3.0]));

    // Query with different dimension
    let query = Vector::from_slice(&[1.0, 2.0]);
    let results = index.search(&query, 1);

    // Should still return results (distance will be infinity)
    assert_eq!(results.len(), 1);
}

#[test]
fn test_add_many_items_triggers_pruning() {
    // Adding many items with small M to trigger connection pruning
    let mut index = HNSWIndex::new(2, 10, 0.0);

    for i in 0..20 {
        let val = (i as f64) * 0.1;
        index.add(format!("item{i}"), Vector::from_slice(&[val, 1.0 - val]));
    }

    assert_eq!(index.len(), 20);

    // Search should still work after pruning
    let query = Vector::from_slice(&[0.5, 0.5]);
    let results = index.search(&query, 5);
    assert!(!results.is_empty());
    assert!(results.len() <= 5);
}

#[test]
fn test_search_k_zero() {
    let mut index = HNSWIndex::new(16, 200, 0.0);
    index.add("item1", Vector::from_slice(&[1.0, 0.0]));

    let query = Vector::from_slice(&[1.0, 0.0]);
    let results = index.search(&query, 0);

    // k=0 means take(0) which yields empty
    assert!(results.is_empty());
}

#[test]
fn test_add_duplicate_id() {
    let mut index = HNSWIndex::new(16, 200, 0.0);
    index.add("same", Vector::from_slice(&[1.0, 0.0]));
    index.add("same", Vector::from_slice(&[0.0, 1.0]));

    // Both nodes exist (len=2) but item_to_node maps to the latest
    assert_eq!(index.len(), 2);
}

#[test]
fn test_high_dimensional_vectors() {
    let mut index = HNSWIndex::new(16, 200, 0.0);

    // 100-dimensional vectors (orthogonal-ish to avoid cosine distance edge cases)
    let v1: Vec<f64> = (0..100).map(|i| if i < 33 { 1.0 } else { 0.0 }).collect();
    let v2: Vec<f64> = (0..100)
        .map(|i| if (33..66).contains(&i) { 1.0 } else { 0.0 })
        .collect();
    let v3: Vec<f64> = (0..100).map(|i| if i >= 66 { 1.0 } else { 0.0 }).collect();

    index.add("a", Vector::from_slice(&v1));
    index.add("b", Vector::from_slice(&v2));
    index.add("c", Vector::from_slice(&v3));

    let query = Vector::from_slice(&v1);
    let results = index.search(&query, 2);

    assert_eq!(results.len(), 2);
    // "a" should be closest to itself
    assert_eq!(results[0].0, "a");
    assert!(results[0].1 < 1e-10);
}

#[test]
fn test_collinear_vectors() {
    // Vectors pointing in same direction but different magnitudes
    // Cosine distance should be 0 (identical direction)
    let a = Vector::from_slice(&[1.0, 2.0]);
    let b = Vector::from_slice(&[2.0, 4.0]);
    let dist = HNSWIndex::distance(&a, &b);
    assert!(dist < 1e-10, "Collinear vectors should have distance ~0");
}

#[test]
fn test_search_single_item_k_greater_than_one() {
    let mut index = HNSWIndex::new(16, 200, 0.0);
    index.add("only", Vector::from_slice(&[1.0, 0.0]));

    let query = Vector::from_slice(&[0.9, 0.1]);
    let results = index.search(&query, 5);

    // Only 1 item in index
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].0, "only");
}

/// The distance as it was, with one pass for each of its three sums.
fn distance_in_three_passes(a: &[f64], b: &[f64]) -> f64 {
    let dot: f64 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    let norm_a: f64 = a.iter().map(|x| x * x).sum::<f64>().sqrt();
    let norm_b: f64 = b.iter().map(|x| x * x).sum::<f64>().sqrt();
    if norm_a == 0.0 || norm_b == 0.0 {
        return f64::INFINITY;
    }
    1.0 - (dot / (norm_a * norm_b)).clamp(-1.0, 1.0)
}

#[test]
fn distance_in_one_pass_has_the_bits_of_three_passes() {
    let odd = [
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        0.0,
        -0.0,
        5e-324,
        1e200,
        -1e-200,
    ];
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    for round in 0..4000 {
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let len = (next() % 40) as usize;
        let mut vector = || -> Vec<f64> {
            (0..len)
                .map(|_| match (round % 3, next()) {
                    (0, r) => (r >> 32) as f64 / 1.0e9 - 2.0,
                    (1, r) => odd[r as usize % odd.len()],
                    // Zeros of both signs and a rare number.
                    (_, r) => [0.0, -0.0, 0.0, -0.0, 1.5][r as usize % 5],
                })
                .collect()
        };
        let (a, b) = (vector(), vector());
        let want = distance_in_three_passes(&a, &b);
        let got = HNSWIndex::distance(&Vector::from_slice(&a), &Vector::from_slice(&b));
        assert!(
            got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan()),
            "{a:?} {b:?}: {got} instead of {want}"
        );
    }
}

fn build_seeded_sample_index(seed: f64, count: usize) -> HNSWIndex {
    let mut index = HNSWIndex::new(8, 50, seed);
    for i in 0..count {
        let angle = (i as f64) * 0.37;
        let vec = Vector::from_slice(&[
            angle.cos(),
            angle.sin(),
            (angle * 0.5).cos(),
            (angle * 0.5).sin(),
        ]);
        index.add(format!("doc{i}"), vec);
    }
    index
}

#[test]
fn test_seeded_index_deterministic_graph_and_search() {
    let index_a = build_seeded_sample_index(42.0, 64);
    let index_b = build_seeded_sample_index(42.0, 64);

    assert_eq!(index_a.entry_point, index_b.entry_point);

    let levels_a: Vec<usize> = index_a.nodes.iter().map(|n| n.connections.len()).collect();
    let levels_b: Vec<usize> = index_b.nodes.iter().map(|n| n.connections.len()).collect();
    assert_eq!(levels_a, levels_b);

    let graph_a: Vec<(&str, &Vec<Vec<usize>>)> = index_a
        .nodes
        .iter()
        .map(|n| (n.item_id.as_str(), &n.connections))
        .collect();
    let graph_b: Vec<(&str, &Vec<Vec<usize>>)> = index_b
        .nodes
        .iter()
        .map(|n| (n.item_id.as_str(), &n.connections))
        .collect();
    assert_eq!(graph_a, graph_b);

    for q_idx in 0..8 {
        let angle = (q_idx as f64) * 0.71 + 0.13;
        let query = Vector::from_slice(&[
            angle.cos(),
            angle.sin(),
            (angle * 0.5).cos(),
            (angle * 0.5).sin(),
        ]);
        assert_eq!(index_a.search(&query, 5), index_b.search(&query, 5));
    }
}

#[test]
fn test_different_nonzero_seeds_produce_different_levels() {
    let index_1 = build_seeded_sample_index(1.0, 64);
    let index_2 = build_seeded_sample_index(2.0, 64);

    let levels_1: Vec<usize> = index_1.nodes.iter().map(|n| n.connections.len()).collect();
    let levels_2: Vec<usize> = index_2.nodes.iter().map(|n| n.connections.len()).collect();
    assert_ne!(levels_1, levels_2);

    // Distinct fractional seeds must also diverge (uses seed.to_bits(), not truncation to integer).
    let index_a = build_seeded_sample_index(0.25, 64);
    let index_b = build_seeded_sample_index(0.5, 64);
    let levels_a: Vec<usize> = index_a.nodes.iter().map(|n| n.connections.len()).collect();
    let levels_b: Vec<usize> = index_b.nodes.iter().map(|n| n.connections.len()).collect();
    assert_ne!(levels_a, levels_b);
}

#[test]
fn test_zero_seed_uses_thread_rng() {
    let index_pos_zero = HNSWIndex::new(16, 200, 0.0);
    let index_neg_zero = HNSWIndex::new(16, 200, -0.0);
    let index_seeded = HNSWIndex::new(16, 200, 42.0);

    assert!(matches!(index_pos_zero.rng, HnswRng::Thread(_)));
    assert!(matches!(index_neg_zero.rng, HnswRng::Thread(_)));
    assert!(matches!(index_seeded.rng, HnswRng::Seeded(_)));

    let mut index = index_pos_zero;
    index.add("a", Vector::from_slice(&[1.0, 0.0]));
    index.add("b", Vector::from_slice(&[0.0, 1.0]));
    let hits = index.search(&Vector::from_slice(&[0.9, 0.1]), 1);
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].0, "a");
}

#[test]
fn test_seeded_index_serde_roundtrip() {
    let index = build_seeded_sample_index(99.0, 16);
    let json = serde_json::to_string(&index).expect("serialize HNSWIndex");
    let restored: HNSWIndex = serde_json::from_str(&json).expect("deserialize HNSWIndex");

    assert!(matches!(restored.rng, HnswRng::Thread(_)));
    assert_eq!(index.entry_point, restored.entry_point);

    let levels_orig: Vec<usize> = index.nodes.iter().map(|n| n.connections.len()).collect();
    let levels_restored: Vec<usize> = restored.nodes.iter().map(|n| n.connections.len()).collect();
    assert_eq!(levels_orig, levels_restored);

    let query = Vector::from_slice(&[1.0, 0.0, 1.0, 0.0]);
    assert_eq!(index.search(&query, 5), restored.search(&query, 5));
}
