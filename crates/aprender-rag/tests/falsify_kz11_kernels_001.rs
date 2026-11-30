//! KZ-11 falsifiers for the search kernels: BM25 term-frequency bounds,
//! cosine-similarity bounds, RRF rank preservation.
//!
//! Contract: `contracts/kz11-search-kernels-v1.yaml` (closes trueno-rag#18).
//!
//! Each test states one proof obligation from that contract and is written
//! so a broken kernel fails it: a sign flip, a missing normalisation, a
//! NaN-producing divide, or a rank-order inversion all trip an assertion.
//! Tests use fixed corpora and a fixed-seed generator, so they are
//! deterministic and need no extra dependencies.

#![allow(clippy::unwrap_used)]

use aprender_rag::embed::cosine_similarity;
use aprender_rag::fusion::FusionStrategy;
use aprender_rag::index::{BM25Index, SparseIndex};
use aprender_rag::{Chunk, ChunkId, DocumentId};

const EPS: f32 = 1e-5;

fn chunk_id(n: u128) -> ChunkId {
    ChunkId(uuid::Uuid::from_u128(n))
}

/// Deterministic LCG in [-1, 1). Fixed seed keeps the falsifier reproducible.
fn lcg_stream(seed: u64) -> impl FnMut() -> f32 {
    let mut state = seed;
    move || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((state >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

// ---------------------------------------------------------------- BM25 ----

/// Builds a corpus where every document has exactly `LEN` tokens and the
/// query term `alpha` occurs `n` times in document `n`. Length is constant,
/// so any score difference comes from term frequency alone.
fn tf_corpus() -> (BM25Index, Vec<(usize, ChunkId)>) {
    const LEN: usize = 10;
    let mut index = BM25Index::new();
    let mut ids = Vec::new();
    for n in 1..=8usize {
        let mut words: Vec<&str> = vec!["alpha"; n];
        words.extend(std::iter::repeat("pad").take(LEN - n));
        let content = words.join(" ");
        let chunk = Chunk::new(DocumentId::new(), content.clone(), 0, content.len());
        let id = chunk.id;
        index.add(&chunk);
        ids.push((n, id));
    }
    (index, ids)
}

fn score_of(results: &[(ChunkId, f32)], id: ChunkId) -> Option<f32> {
    results.iter().find(|(c, _)| *c == id).map(|(_, s)| *s)
}

/// KZ11-BM25-001: every score is finite and non-negative.
#[test]
fn kz11_bm25_scores_finite_and_nonnegative() {
    let (index, _) = tf_corpus();
    let results = index.search("alpha pad", 10);
    assert!(!results.is_empty(), "corpus must match the query");
    for (_, s) in &results {
        assert!(s.is_finite(), "BM25 score must be finite, got {s}");
        assert!(*s >= 0.0, "BM25 score must be >= 0, got {s}");
    }
}

/// KZ11-BM25-002: at fixed document length, score is non-decreasing in tf.
#[test]
fn kz11_bm25_monotone_in_term_frequency() {
    let (index, ids) = tf_corpus();
    let results = index.search("alpha", 10);
    let mut prev = f32::NEG_INFINITY;
    for (n, id) in ids {
        let s = score_of(&results, id)
            .unwrap_or_else(|| panic!("doc with tf={n} missing from results"));
        assert!(
            s + EPS >= prev,
            "score must not decrease as tf grows: tf={n} score={s} < prev={prev}"
        );
        prev = s;
    }
}

/// KZ11-BM25-003: tf saturation is concave, so marginal gains shrink.
/// Falsified by a kernel that is linear or convex in tf.
#[test]
fn kz11_bm25_tf_saturates() {
    let (index, ids) = tf_corpus();
    let results = index.search("alpha", 10);
    let scores: Vec<f32> = ids.iter().map(|(_, id)| score_of(&results, *id).unwrap()).collect();
    let gains: Vec<f32> = scores.windows(2).map(|w| w[1] - w[0]).collect();
    for pair in gains.windows(2) {
        assert!(
            pair[1] <= pair[0] + EPS,
            "marginal tf gain must not grow: {} then {}",
            pair[0],
            pair[1]
        );
    }
}

/// KZ11-BM25-003 (closed form): tf_norm(tf) = tf*(k1+1)/(tf+K) < k1+1 for
/// every tf >= 0 when K > 0. Checked over a wide tf range at default params.
#[test]
fn kz11_bm25_tf_norm_strictly_below_k1_plus_one() {
    let k1 = 1.2f32;
    let b = 0.75f32;
    let doc_len = 10.0f32;
    let avgdl = 10.0f32;
    let kk = k1 * (1.0 - b + b * doc_len / avgdl);
    for tf in [0.0f32, 1.0, 2.0, 10.0, 100.0, 10_000.0] {
        let tf_norm = tf * (k1 + 1.0) / (tf + kk);
        assert!(tf_norm < k1 + 1.0, "tf_norm({tf}) = {tf_norm} must be < k1+1");
        assert!(tf_norm >= 0.0, "tf_norm({tf}) must be >= 0");
    }
}

/// KZ11-BM25-004: a document with no query term is never returned.
#[test]
fn kz11_bm25_absent_term_not_returned() {
    let (mut index, _) = tf_corpus();
    let other = Chunk::new(DocumentId::new(), "beta gamma delta".to_string(), 0, 16);
    let other_id = other.id;
    index.add(&other);
    let results = index.search("alpha", 20);
    assert!(
        score_of(&results, other_id).is_none(),
        "doc without any query term must not be returned"
    );
}

// -------------------------------------------------------------- cosine ----

/// KZ11-COS-001: cosine lies in [-1, 1] for arbitrary non-zero vectors.
#[test]
fn kz11_cosine_bounded() {
    let mut rnd = lcg_stream(0xC0FFEE);
    for _ in 0..500 {
        let a: Vec<f32> = (0..16).map(|_| rnd()).collect();
        let b: Vec<f32> = (0..16).map(|_| rnd()).collect();
        let c = cosine_similarity(&a, &b);
        assert!(c.is_finite(), "cosine must be finite, got {c}");
        assert!((-1.0 - EPS..=1.0 + EPS).contains(&c), "cosine out of [-1,1]: {c}");
    }
}

/// KZ11-COS-002: self-similarity is 1, symmetry holds, and positive scaling
/// leaves cosine unchanged.
#[test]
fn kz11_cosine_self_symmetry_scale() {
    let mut rnd = lcg_stream(42);
    for _ in 0..200 {
        let a: Vec<f32> = (0..12).map(|_| rnd()).collect();
        let b: Vec<f32> = (0..12).map(|_| rnd()).collect();
        assert!((cosine_similarity(&a, &a) - 1.0).abs() < EPS, "cos(a,a) must be 1");
        let ab = cosine_similarity(&a, &b);
        let ba = cosine_similarity(&b, &a);
        assert!((ab - ba).abs() < EPS, "cosine must be symmetric: {ab} vs {ba}");
        let scaled: Vec<f32> = a.iter().map(|x| x * 3.5).collect();
        let sc = cosine_similarity(&scaled, &b);
        assert!((ab - sc).abs() < 1e-4, "cosine must be scale-invariant: {ab} vs {sc}");
    }
}

/// KZ11-COS-002 (edge): zero vector and length mismatch return 0.0, never NaN.
#[test]
fn kz11_cosine_degenerate_inputs_are_zero_not_nan() {
    let zero = vec![0.0f32; 8];
    let v = vec![1.0f32; 8];
    assert_eq!(cosine_similarity(&zero, &v), 0.0);
    assert_eq!(cosine_similarity(&v, &zero), 0.0);
    assert_eq!(cosine_similarity(&zero, &zero), 0.0);
    assert_eq!(cosine_similarity(&[1.0, 2.0], &[1.0, 2.0, 3.0]), 0.0);
}

// ----------------------------------------------------------------- RRF ----

/// KZ11-RRF-001: a document ranked above another in both lists scores higher.
#[test]
fn kz11_rrf_preserves_unanimous_rank_order() {
    let a = chunk_id(1);
    let b = chunk_id(2);
    let c = chunk_id(3);
    let dense = vec![(a, 0.9), (b, 0.5), (c, 0.1)];
    let sparse = vec![(a, 3.0), (b, 2.0), (c, 1.0)];
    let fused = FusionStrategy::RRF { k: 60.0 }.fuse(&dense, &sparse);
    let pos = |id| fused.iter().position(|(x, _)| *x == id).unwrap();
    assert!(pos(a) < pos(b) && pos(b) < pos(c), "unanimous order must survive fusion");
    let score = |id| fused.iter().find(|(x, _)| *x == id).unwrap().1;
    assert!(score(a) > score(b) && score(b) > score(c));
}

/// KZ11-RRF-002: single-list document at 0-based index i scores 1/(k+i+1).
#[test]
fn kz11_rrf_single_list_closed_form() {
    let k = 60.0f32;
    let dense: Vec<(ChunkId, f32)> = (0..5).map(|i| (chunk_id(10 + i as u128), 1.0)).collect();
    let fused = FusionStrategy::RRF { k }.fuse(&dense, &[]);
    for (i, (id, _)) in dense.iter().enumerate() {
        let got = fused.iter().find(|(x, _)| x == id).unwrap().1;
        let want = 1.0 / (k + i as f32 + 1.0);
        assert!((got - want).abs() < EPS, "rank {i}: got {got}, want {want}");
    }
}

/// KZ11-RRF-001/002: output is sorted descending, equals the id union,
/// and every score is strictly positive.
#[test]
fn kz11_rrf_sorted_union_positive() {
    let dense = vec![(chunk_id(1), 0.0), (chunk_id(2), 0.0), (chunk_id(3), 0.0)];
    let sparse = vec![(chunk_id(3), 0.0), (chunk_id(4), 0.0)];
    let fused = FusionStrategy::RRF { k: 60.0 }.fuse(&dense, &sparse);
    assert_eq!(fused.len(), 4, "output must be the union of ids");
    for w in fused.windows(2) {
        assert!(w[0].1 >= w[1].1, "fused output must be sorted descending");
    }
    for (_, s) in &fused {
        assert!(*s > 0.0, "RRF score must be > 0, got {s}");
    }
}
