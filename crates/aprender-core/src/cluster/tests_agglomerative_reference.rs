//! `fit` updates distances incrementally and keeps the nearest neighbor of
//! each row. The version that recomputed every linkage from the points and
//! scanned the whole matrix is the reference: labels and dendrogram, distance
//! bits included, must match.

use super::*;

fn next_rand(state: &mut u64) -> usize {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    (*state >> 16) as usize
}

/// Reads the rows value by value, not through `model.euclidean_distance`.
fn point_distance(x: &Matrix<f32>, a: usize, b: usize) -> f32 {
    let row = |r: usize| -> Vec<f32> { (0..x.n_cols()).map(|k| x.get(r, k)).collect() };
    crate::nn::functional::euclidean_distance(&row(a), &row(b))
}

fn closest_reference(distances: &[Vec<f32>], active: &[bool]) -> (usize, usize, f32) {
    let mut closest = (0, 1, f32::INFINITY);
    for i in 0..distances.len() {
        for j in (i + 1)..distances.len() {
            if active[i] && active[j] && distances[i][j] < closest.2 {
                closest = (i, j, distances[i][j]);
            }
        }
    }
    closest
}

fn linkage_reference(
    model: &AgglomerativeClustering,
    x: &Matrix<f32>,
    merged: &[usize],
    other: &[usize],
) -> f32 {
    let dists: Vec<f32> = merged
        .iter()
        .flat_map(|&a| other.iter().map(move |&b| (a, b)))
        .map(|(a, b)| point_distance(x, a, b))
        .collect();
    match model.linkage {
        Linkage::Single => dists.into_iter().fold(f32::INFINITY, f32::min),
        Linkage::Complete => dists.into_iter().fold(0.0_f32, f32::max),
        Linkage::Average => dists.iter().sum::<f32>() / dists.len() as f32,
        Linkage::Ward => {
            let centroid_dist = crate::nn::functional::euclidean_distance(
                &model.compute_centroid(x, merged),
                &model.compute_centroid(x, other),
            );
            let (n1, n2) = (merged.len() as f32, other.len() as f32);
            (2.0 * n1 * n2 / (n1 + n2)).sqrt() * centroid_dist
        }
    }
}

fn fit_reference(model: &AgglomerativeClustering, x: &Matrix<f32>) -> (Vec<usize>, Vec<Merge>) {
    let n = x.shape().0;
    let mut clusters: Vec<Vec<usize>> = (0..n).map(|i| vec![i]).collect();
    let mut active = vec![true; n];
    let mut dendrogram = Vec::new();
    let mut distances: Vec<Vec<f32>> = (0..n)
        .map(|i| (0..n).map(|j| point_distance(x, i, j)).collect())
        .collect();
    while active.iter().filter(|&&a| a).count() > model.n_clusters {
        let (i, j, distance) = closest_reference(&distances, &active);
        assert!(active[j], "the reference would never stop");
        let absorbed = std::mem::take(&mut clusters[j]);
        clusters[i].extend(absorbed);
        active[j] = false;
        dendrogram.push(Merge {
            clusters: (i, j),
            distance,
            size: clusters[i].len(),
        });
        for k in (0..n).filter(|&k| k != i && active[k]) {
            let dist = linkage_reference(model, x, &clusters[i], &clusters[k]);
            distances[i][k] = dist;
            distances[k][i] = dist;
        }
    }
    let mut labels = vec![0; n];
    for (id, cluster) in clusters.iter().filter(|c| !c.is_empty()).enumerate() {
        for &point in cluster {
            labels[point] = id;
        }
    }
    (labels, dendrogram)
}

fn assert_same_fit(x: &Matrix<f32>, n_clusters: usize, linkage: Linkage) {
    let mut model = AgglomerativeClustering::new(n_clusters, linkage);
    let (labels, dendrogram) = fit_reference(&model, x);
    model.fit(x).expect("fit");
    assert_eq!(model.labels(), &labels, "{linkage:?} {x:?}");
    let key = |m: &Merge| (m.clusters, m.distance.to_bits(), m.size);
    assert_eq!(
        model.dendrogram().iter().map(key).collect::<Vec<_>>(),
        dendrogram.iter().map(key).collect::<Vec<_>>(),
        "{linkage:?} {x:?}"
    );
}

const LINKAGES: [Linkage; 4] = [
    Linkage::Single,
    Linkage::Complete,
    Linkage::Average,
    Linkage::Ward,
];

#[test]
fn fit_matches_the_full_recomputation() {
    let mut state = 0x2545_F491_4F6C_DD1D;
    for case in 0..60 {
        let n = 1 + case;
        let d = 1 + next_rand(&mut state) % 5;
        // Even cases sit on a small grid: many equal distances and duplicate
        // points, so the choice among ties is exercised.
        let data = (0..n * d)
            .map(|_| {
                let r = next_rand(&mut state);
                if case % 2 == 0 {
                    (r % 4) as f32
                } else {
                    (r % 1_000_003) as f32 * 1.7e-3 - 800.0
                }
            })
            .collect();
        let x = Matrix::from_vec(n, d, data).expect("shape");
        for linkage in LINKAGES {
            for n_clusters in [1, 3, n + 1] {
                assert_same_fit(&x, n_clusters, linkage);
            }
        }
    }
}

#[test]
fn fit_matches_with_nan_and_infinite_rows() {
    let mut data: Vec<f32> = (0..24).map(|i| ((i * 7) % 11) as f32 * 0.3).collect();
    data[4] = f32::NAN;
    data[17] = f32::INFINITY;
    let x = Matrix::from_vec(12, 2, data).expect("shape");
    // Complete linkage folds NaN distances to 0, so it merges the NaN row and
    // only leaves the infinite one apart.
    assert_same_fit(&x, 2, Linkage::Complete);
    // The others leave the two bad rows apart.
    for linkage in [Linkage::Single, Linkage::Average, Linkage::Ward] {
        assert_same_fit(&x, 3, linkage);
    }
}

#[test]
fn fit_of_no_samples() {
    let x = Matrix::from_vec(0, 2, Vec::new()).expect("shape");
    for linkage in LINKAGES {
        assert_same_fit(&x, 1, linkage);
    }
}

/// These fits never returned: no pair was found, and the loop went on.
#[test]
fn fit_refuses_when_the_clusters_cannot_be_merged() {
    let rows = |values: &[f32]| Matrix::from_vec(values.len(), 1, values.to_vec()).expect("shape");
    for linkage in LINKAGES {
        for values in [
            [0.0, 1.0, f32::INFINITY, f32::INFINITY],
            [0.0, 1.0, f32::NEG_INFINITY, f32::INFINITY],
            [-1e30, -1e30, 0.0, 1e30],
        ] {
            let mut model = AgglomerativeClustering::new(1, linkage);
            assert!(model.fit(&rows(&values)).is_err(), "{linkage:?} {values:?}");
            assert!(!model.is_fitted());
        }
        let mut model = AgglomerativeClustering::new(0, linkage);
        assert!(model.fit(&rows(&[0.0, 1.0, 2.0])).is_err());
        assert!(model.fit(&rows(&[])).is_ok());
    }
}
