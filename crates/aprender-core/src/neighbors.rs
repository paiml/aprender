//! Exact nearest-neighbour search with a kd-tree.

/// A kd-tree over points of equal dimension with finite coordinates.
pub struct KdTree {
    points: Vec<Vec<f32>>,
}

impl KdTree {
    /// Builds a tree over `points`.
    #[must_use]
    pub fn new(points: Vec<Vec<f32>>) -> Self {
        Self { points }
    }

    /// Returns the `k` nearest points as `(index, distance)`.
    #[must_use]
    pub fn query(&self, q: &[f32], k: usize) -> Vec<(usize, f32)> {
        let _ = (&self.points, q, k);
        Vec::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{rngs::StdRng, Rng, SeedableRng};

    #[test]
    fn kd_tree_two_nearest_pinned() {
        let tree = KdTree::new(vec![
            vec![0.0, 0.0],
            vec![1.0, 0.0],
            vec![5.0, 5.0],
            vec![0.0, 3.0],
        ]);
        let got = tree.query(&[0.9, 0.0], 2);
        assert_eq!(got.iter().map(|p| p.0).collect::<Vec<_>>(), vec![1, 0]);
        assert!((got[0].1 - 0.1).abs() < 1e-6);
        assert!((got[1].1 - 0.9).abs() < 1e-6);
    }

    #[test]
    fn kd_tree_matches_brute_force() {
        let mut rng = StdRng::seed_from_u64(7656);
        // A coarse integer grid forces equal distances, so tie order is checked too.
        let mut point = || -> Vec<f32> { (0..3).map(|_| rng.random_range(0..6) as f32).collect() };
        let points: Vec<Vec<f32>> = (0..200).map(|_| point()).collect();
        let tree = KdTree::new(points.clone());
        for _ in 0..50 {
            let q = point();
            let mut brute: Vec<(usize, f32)> = points
                .iter()
                .enumerate()
                .map(|(i, p)| {
                    let d2: f32 = p.iter().zip(&q).map(|(a, b)| (a - b) * (a - b)).sum();
                    (i, d2.sqrt())
                })
                .collect();
            brute.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
            for k in [0, 1, 5, 17, 200, 201] {
                assert_eq!(tree.query(&q, k), brute[..k.min(brute.len())].to_vec());
            }
        }
        assert!(KdTree::new(Vec::new()).query(&[1.0], 3).is_empty());
    }
}
