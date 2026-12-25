//! The expansion queue tracks its members in a bitmap instead of searching
//! itself. The searching version is the reference; labels must be equal.

use super::*;

fn next_rand(state: &mut u64) -> usize {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    (*state >> 16) as usize
}

fn region_reference(x: &Matrix<f32>, eps: f32, i: usize) -> Vec<usize> {
    let row = |r: usize| x.row(r).as_slice().to_vec();
    (0..x.n_rows())
        .filter(|&j| crate::nn::functional::euclidean_distance(&row(i), &row(j)) <= eps)
        .collect()
}

/// Appends the candidates that are not yet in the queue, searching the queue.
fn enqueue_unqueued(queue: &mut Vec<usize>, candidates: Vec<usize>) {
    for candidate in candidates {
        if !queue.contains(&candidate) {
            queue.push(candidate);
        }
    }
}

/// Grows cluster `cluster_id` from the neighborhood of its first core point.
fn expand_reference(
    x: &Matrix<f32>,
    eps: f32,
    min_samples: usize,
    cluster_id: i32,
    mut queue: Vec<usize>,
    labels: &mut [i32],
) {
    let mut next = 0;
    while next < queue.len() {
        let current = queue[next];
        next += 1;
        if labels[current] == -1 {
            labels[current] = cluster_id;
        }
        if labels[current] != -2 {
            continue;
        }
        labels[current] = cluster_id;
        let reached = region_reference(x, eps, current);
        if reached.len() >= min_samples {
            enqueue_unqueued(&mut queue, reached);
        }
    }
}

fn fit_reference(x: &Matrix<f32>, eps: f32, min_samples: usize) -> Vec<i32> {
    let n = x.n_rows();
    let mut labels = vec![-2; n];
    let mut cluster_id = 0;
    for point in 0..n {
        if labels[point] != -2 {
            continue;
        }
        let queue = region_reference(x, eps, point);
        if queue.len() < min_samples {
            labels[point] = -1;
            continue;
        }
        labels[point] = cluster_id;
        expand_reference(x, eps, min_samples, cluster_id, queue, &mut labels);
        cluster_id += 1;
    }
    labels
}

fn assert_same_labels(x: &Matrix<f32>, eps: f32, min_samples: usize) {
    let mut model = DBSCAN::new(eps, min_samples);
    model.fit(x).expect("fit");
    assert_eq!(
        model.labels(),
        &fit_reference(x, eps, min_samples),
        "eps {eps}, min_samples {min_samples}, {x:?}"
    );
}

#[test]
fn labels_match_the_reference() {
    let mut state = 0x2545_F491_4F6C_DD1D;
    for case in 0..50 {
        let n = case * 2;
        let d = 1 + next_rand(&mut state) % 4;
        let data = (0..n * d)
            .map(|_| {
                let r = next_rand(&mut state);
                if case % 2 == 0 {
                    (r % 6) as f32
                } else {
                    (r % 10_007) as f32 * 1e-3
                }
            })
            .collect();
        let x = Matrix::from_vec(n, d, data).expect("shape");
        for eps in [0.0, 0.7, 1.0, 3.0, 100.0] {
            for min_samples in [0, 1, 3, 8] {
                assert_same_labels(&x, eps, min_samples);
            }
        }
    }
}

/// A NaN row is not even its own neighbor, so its neighborhood is empty.
#[test]
fn labels_match_with_non_finite_rows() {
    let mut data: Vec<f32> = (0..30).map(|i| ((i * 7) % 5) as f32).collect();
    data[8] = f32::NAN;
    data[21] = f32::INFINITY;
    let x = Matrix::from_vec(15, 2, data).expect("shape");
    for min_samples in [0, 1, 2, 5] {
        assert_same_labels(&x, 1.5, min_samples);
    }
}
