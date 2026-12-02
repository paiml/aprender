//! Exact nearest-neighbour search with a kd-tree.

/// A kd-tree over points of equal dimension with finite coordinates.
///
/// The tree is stored as one index array: the middle of every range is the node
/// that splits it, and the split axis cycles with the depth.
pub struct KdTree {
    points: Vec<Vec<f32>>,
    order: Vec<usize>,
}

impl KdTree {
    /// Builds a tree over `points`.
    ///
    /// # Panics
    ///
    /// If the points differ in dimension or hold a non-finite coordinate.
    #[must_use]
    pub fn new(points: Vec<Vec<f32>>) -> Self {
        let dim = points.first().map_or(0, Vec::len);
        assert!(
            points
                .iter()
                .all(|p| p.len() == dim && p.iter().all(|v| v.is_finite())),
            "kd-tree points need one dimension and finite coordinates"
        );
        let mut order: Vec<usize> = (0..points.len()).collect();
        build(&points, &mut order, 0);
        Self { points, order }
    }

    /// Returns the `k` nearest points as `(index, Euclidean distance)`, in
    /// ascending distance with ties broken by index.
    ///
    /// # Panics
    ///
    /// If `q` does not have the dimension of the points.
    #[must_use]
    pub fn query(&self, q: &[f32], k: usize) -> Vec<(usize, f32)> {
        if let Some(first) = self.points.first() {
            assert_eq!(q.len(), first.len(), "query dimension");
        }
        let mut best = Vec::new();
        if k > 0 {
            self.search(&self.order, 0, q, k, &mut best);
        }
        best.into_iter().map(|(i, d2)| (i, d2.sqrt())).collect()
    }

    /// `best` holds at most `k` `(index, squared distance)` pairs, nearest first.
    fn search(
        &self,
        range: &[usize],
        depth: usize,
        q: &[f32],
        k: usize,
        best: &mut Vec<(usize, f32)>,
    ) {
        let mid = range.len() / 2;
        let Some(&node) = range.get(mid) else {
            return;
        };
        let point = &self.points[node];
        let d2: f32 = point.iter().zip(q).map(|(a, b)| (a - b) * (a - b)).sum();
        let at = best.partition_point(|&(i, d)| d.total_cmp(&d2).then(i.cmp(&node)).is_lt());
        best.insert(at, (node, d2));
        best.truncate(k);

        if point.is_empty() {
            self.search(&range[..mid], depth + 1, q, k, best);
            self.search(&range[mid + 1..], depth + 1, q, k, best);
            return;
        }
        let axis = depth % point.len();
        let gap = q[axis] - point[axis];
        let (left, right) = (&range[..mid], &range[mid + 1..]);
        let (near, far) = if gap < 0.0 {
            (left, right)
        } else {
            (right, left)
        };
        self.search(near, depth + 1, q, k, best);
        // `<=` keeps an equally distant point with a smaller index reachable.
        if best.len() < k || best.last().is_some_and(|&(_, worst)| gap * gap <= worst) {
            self.search(far, depth + 1, q, k, best);
        }
    }
}

fn build(points: &[Vec<f32>], range: &mut [usize], depth: usize) {
    let dim = points.first().map_or(0, Vec::len);
    if range.len() < 2 || dim == 0 {
        return;
    }
    let axis = depth % dim;
    let mid = range.len() / 2;
    range.select_nth_unstable_by(mid, |&a, &b| points[a][axis].total_cmp(&points[b][axis]));
    let (left, right) = range.split_at_mut(mid);
    build(points, left, depth + 1);
    build(points, &mut right[1..], depth + 1);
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
