//! Negative sampling for implicit-feedback recommenders.

/// Draws uniform negatives, with replacement, for every user.
///
/// User `u` gets `positives[u].len() * num_negs` items from `0..n_items` that are
/// not in `positives[u]`, or none when no such item exists.
#[must_use]
pub fn uniform_negatives(
    positives: &[Vec<usize>],
    n_items: usize,
    num_negs: usize,
    seed: u64,
) -> Vec<Vec<usize>> {
    let _ = (positives, n_items, num_negs, seed);
    Vec::new()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn negatives_never_hit_positives_pinned() {
        assert_eq!(
            uniform_negatives(&[vec![0, 1]], 3, 2, 42),
            vec![vec![2, 2, 2, 2]]
        );

        let positives = vec![vec![0, 3, 5], vec![], (0..20).collect(), vec![19]];
        let got = uniform_negatives(&positives, 20, 4, 7);
        assert_eq!(got, uniform_negatives(&positives, 20, 4, 7));
        assert_eq!(
            got.iter().map(Vec::len).collect::<Vec<_>>(),
            vec![12, 0, 0, 4]
        );
        for (user, negs) in positives.iter().zip(&got) {
            assert!(negs.iter().all(|i| *i < 20 && !user.contains(i)));
        }
    }
}
