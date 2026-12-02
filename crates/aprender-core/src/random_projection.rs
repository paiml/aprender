//! Random projection helpers (CRUX-N-13).

/// Smallest target dimension the Johnson-Lindenstrauss lemma guarantees for
/// `n_samples` points at distortion `eps`:
/// `floor(4 ln n / (eps^2/2 - eps^3/3))`.
///
/// Returns `None` when `n_samples` is 0 or `eps` is outside `(0, 1)`.
#[must_use]
pub fn johnson_lindenstrauss_min_dim(n_samples: usize, eps: f64) -> Option<usize> {
    if n_samples == 0 || !(eps > 0.0 && eps < 1.0) {
        return None;
    }
    let denominator = eps.powi(2) / 2.0 - eps.powi(3) / 3.0;
    let dim = (4.0 * (n_samples as f64).ln() / denominator).floor();
    Some(dim as usize)
}

#[cfg(test)]
mod tests {
    use super::johnson_lindenstrauss_min_dim as min_dim;

    #[test]
    fn jl_min_dim_matches_sklearn_literals() {
        assert_eq!(min_dim(1000, 0.1), Some(5920));
        assert_eq!(min_dim(1_000_000, 0.1), Some(11841));
        assert_eq!(min_dim(1_000_000, 0.5), Some(663));
        assert_eq!(min_dim(1000, 1.0), None);
    }

    #[test]
    fn jl_min_dim_rejects_inputs_outside_domain() {
        assert_eq!(min_dim(0, 0.1), None);
        for eps in [0.0, -0.1, 1.5, f64::NAN, f64::INFINITY] {
            assert_eq!(min_dim(1000, eps), None, "eps={eps}");
        }
    }
}
