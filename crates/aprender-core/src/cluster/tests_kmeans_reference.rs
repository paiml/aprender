//! Assignment and k-means++ init no longer allocate per distance or revisit
//! old centroids. The versions they replaced are the reference: labels,
//! centroids, inertia and iteration count must match exactly.

use super::*;

fn next_rand(state: &mut u64) -> usize {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    (*state >> 16) as usize
}

fn assign_reference(model: &KMeans, x: &Matrix<f32>, centroids: &Matrix<f32>) -> Vec<usize> {
    (0..x.n_rows())
        .map(|i| {
            let point = x.row(i);
            let (mut min_dist, mut min_cluster) = (f32::INFINITY, 0);
            for k in 0..model.n_clusters {
                let dist = (&point - &centroids.row(k)).norm_squared();
                if dist < min_dist {
                    min_dist = dist;
                    min_cluster = k;
                }
            }
            min_cluster
        })
        .collect()
}

fn init_reference(model: &KMeans, x: &Matrix<f32>) -> Matrix<f32> {
    let (n, d) = x.shape();
    let mut data = Vec::new();
    append_row(
        &mut data,
        x,
        (model.random_state.unwrap_or(42) as usize) % n,
        d,
    );
    for _ in 1..model.n_clusters {
        let mut min_distances = vec![f32::INFINITY; n];
        for (i, min_dist) in min_distances.iter_mut().enumerate() {
            for c in 0..data.len() / d {
                let mut dist_sq = 0.0;
                for j in 0..d {
                    let diff = x.get(i, j) - data[c * d + j];
                    dist_sq += diff * diff;
                }
                if dist_sq < *min_dist {
                    *min_dist = dist_sq;
                }
            }
        }
        append_row(&mut data, x, argmax(&min_distances), d);
    }
    Matrix::from_vec(model.n_clusters, d, data).expect("shape")
}

fn bits(m: &Matrix<f32>) -> Vec<u32> {
    m.as_slice().iter().map(|v| v.to_bits()).collect()
}

/// Lloyd's loop as in `fit`, on the reference steps.
fn assert_same_fit(x: &Matrix<f32>, mut model: KMeans) {
    let mut centroids = init_reference(&model, x);
    assert_eq!(bits(&model.kmeans_plusplus_init(x)), bits(&centroids));

    let (mut labels, mut n_iter) = (vec![0; x.n_rows()], 0);
    for iter in 0..model.max_iter {
        labels = assign_reference(&model, x, &centroids);
        assert_eq!(model.assign_labels(x, &centroids), labels);
        let updated = model.update_centroids(x, &labels, &centroids);
        n_iter = iter + 1;
        let converged = model.centroids_converged(&centroids, &updated);
        centroids = updated;
        if converged {
            break;
        }
    }

    model.fit(x).expect("fit");
    assert_eq!(model.labels.as_ref(), Some(&labels));
    assert_eq!(bits(model.centroids()), bits(&centroids));
    assert_eq!(model.n_iter(), n_iter);
    assert_eq!(
        model.inertia().to_bits(),
        inertia(x, &centroids, &labels).to_bits()
    );
    assert_eq!(model.predict(x), assign_reference(&model, x, &centroids));
}

#[test]
fn fit_matches_the_reference() {
    let mut state = 0x2545_F491_4F6C_DD1D;
    for case in 0..60 {
        let n = 1 + next_rand(&mut state) % 90;
        let d = 1 + next_rand(&mut state) % 9;
        let k = 1 + next_rand(&mut state) % n.min(12);
        // Every third case sits on a small grid: ties and duplicate points.
        let data = (0..n * d)
            .map(|_| {
                let r = next_rand(&mut state);
                if case % 3 == 0 {
                    (r % 3) as f32
                } else {
                    (r % 1_000_003) as f32 * 1.3e-4 - 60.0
                }
            })
            .collect();
        let x = Matrix::from_vec(n, d, data).expect("shape");
        assert_same_fit(&x, KMeans::new(k).with_max_iter(20).with_random_state(case));
    }
}

fn uniform(state: &mut u64, n: usize, d: usize) -> Matrix<f32> {
    let data = (0..n * d)
        .map(|_| (next_rand(state) % 1_000_003) as f32 * 1e-3)
        .collect();
    Matrix::from_vec(n, d, data).expect("shape")
}

/// Small integers, so that distances tie, or uniform values. A few of them are
/// not finite when `bad` is set.
fn mixed(state: &mut u64, n: usize, d: usize, grid: bool, bad: bool) -> Matrix<f32> {
    let data = (0..n * d)
        .map(|_| {
            let r = next_rand(state);
            match r % 211 {
                0 if bad => f32::NAN,
                1 if bad => f32::INFINITY,
                2 if bad => f32::NEG_INFINITY,
                3 if bad => f32::MAX,
                _ if grid => (r % 3) as f32,
                _ => (r % 1_000_003) as f32 * 1.3e-4 - 60.0,
            }
        })
        .collect();
    Matrix::from_vec(n, d, data).expect("shape")
}

/// `compares_by_feature` picks one of two loops by speed alone: each of them
/// gives the reference labels on every shape, not only where it is picked.
#[test]
fn both_assignment_loops_match_the_reference() {
    let mut state = 0x9E37_79B9_7F4A_7C15;
    let mut picked = [0, 0];
    for k in [1, 2, 3, 5, 7, 8, 9, 15, 16, 17, 33] {
        for d in [1, 2, 8, 63, 64, 65] {
            for n in [1, 2, 5, 15, 16, 30] {
                picked[usize::from(compares_by_feature(k, d, n))] += 1;
                for (grid, bad) in [(false, false), (true, false), (false, true), (true, true)] {
                    let x = mixed(&mut state, n, d, grid, bad);
                    let centroids = mixed(&mut state, k, d, grid, bad);
                    let model = KMeans::new(k);
                    let labels = assign_reference(&model, &x, &centroids);
                    let case = format!("k {k}, d {d}, n {n}, grid {grid}, bad {bad}");
                    assert_eq!(model.assign_labels(&x, &centroids), labels, "{case}");

                    let rows = centroids.as_slice();
                    let mut by_row = vec![0; n];
                    assign_by_row(&x, rows, k, 0, &mut by_row);
                    assert_eq!(by_row, labels, "by row, {case}");

                    let mut by_feature = vec![0; n];
                    let reordered = centroids_by_feature(rows, k);
                    assign_by_feature(&x, &reordered, k, 0, &mut by_feature);
                    assert_eq!(by_feature, labels, "by feature, {case}");
                }
            }
        }
    }
    assert!(picked.iter().all(|&cases| cases > 0), "{picked:?}");
}

/// Large enough for several parallel tasks, the last one partial.
#[test]
fn parallel_assignment_matches_the_reference() {
    let mut state = 0xD1B5_4A32_D192_ED03;
    for k in [9, 18] {
        let x = uniform(&mut state, 9973, 6);
        assert_same_fit(&x, KMeans::new(k).with_max_iter(3).with_random_state(5));
    }
    // One sample alone is more work than a chunk should hold
    let centroids = uniform(&mut state, 128, 1200);
    let model = KMeans::new(128);
    for n in [5, 20] {
        let x = uniform(&mut state, n, 1200);
        assert_eq!(
            model.assign_labels(&x, &centroids),
            assign_reference(&model, &x, &centroids)
        );
    }
}

#[test]
fn non_finite_values_are_assigned_as_before() {
    let mut data: Vec<f32> = (0..40).map(|i| ((i * 13) % 17) as f32).collect();
    data[6] = f32::NAN;
    data[21] = f32::INFINITY;
    data[30] = f32::MAX;
    let x = Matrix::from_vec(20, 2, data).expect("shape");
    let model = KMeans::new(4).with_random_state(1);
    let centroids = init_reference(&model, &x);
    assert_eq!(bits(&model.kmeans_plusplus_init(&x)), bits(&centroids));
    assert_eq!(
        model.assign_labels(&x, &centroids),
        assign_reference(&model, &x, &centroids)
    );
}

#[test]
#[should_panic(expected = "Vector lengths must match for subtraction")]
fn predict_rejects_a_wrong_feature_count() {
    let x = Matrix::from_vec(3, 2, vec![0.0, 0.0, 1.0, 1.0, 5.0, 5.0]).expect("shape");
    let mut model = KMeans::new(2);
    model.fit(&x).expect("fit");
    let _ = model.predict(&Matrix::from_vec(2, 3, vec![0.0; 6]).expect("shape"));
}

/// With two or more clusters this used to end in a division by zero.
#[test]
fn samples_without_features_share_one_label() {
    for (n, k) in [(1, 1), (2, 2), (32, 1), (32, 3), (32, 9), (32, 32)] {
        let x = Matrix::from_vec(n, 0, Vec::new()).expect("shape");
        let mut model = KMeans::new(k);
        model.fit(&x).expect("fit");
        assert_eq!(model.labels.as_ref(), Some(&vec![0; n]));
        assert_eq!(model.predict(&x), vec![0; n]);
        assert_eq!(model.centroids().shape(), (k, 0));
        assert_eq!((model.inertia(), model.n_iter()), (0.0, 1));
    }
}

/// FALSIFY-KM-008: a cluster that loses its points keeps its centroid.
#[test]
fn falsify_km_008_empty_cluster_keeps_its_centroid() {
    let x = Matrix::from_vec(3, 2, vec![1.0, 2.0, 3.0, 4.0, 5.0, 9.0]).expect("shape");
    let old = Matrix::from_vec(3, 2, vec![0.5, 0.5, 7.0, -5.0, 4.0, 4.0]).expect("shape");
    let new = KMeans::new(3).update_centroids(&x, &[0, 0, 2], &old);
    assert_eq!(new.as_slice(), [2.0, 3.0, 7.0, -5.0, 5.0, 9.0]);
}
