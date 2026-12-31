use super::*;
use crate::merge::{EvoMergeConfig, EvoMergeStrategy};

#[test]
fn test_cma_es_minimizes_quadratic_and_preserves_small_sigma_csa() {
    let target = [1.5f64, -2.0, 0.75];
    let mut cma = CmaState::new(3, 12, 0.5);
    let mut rng = SplitMix64::new(42);
    let mut best = f64::NEG_INFINITY;

    for gen in 0..40 {
        let mut cands = Vec::with_capacity(12);
        for _ in 0..12 {
            let params = cma.sample(&mut rng).expect("finite sample");
            let score =
                -params.iter().zip(target.iter()).map(|(a, b)| (a - b).powi(2)).sum::<f64>();
            best = best.max(score);
            cands.push(Candidate { params, score });
        }
        cands.sort_by(|a, b| b.score.total_cmp(&a.score));
        cma.update(&cands, gen);
    }
    assert!(best > -1e-2, "expected CMA-ES to converge near target, got {best}");
    assert!(cma.sigma.is_finite() && cma.sigma >= MIN_SIGMA);
}

#[test]
fn test_evo_config_validation_and_sigma_bound() {
    assert!(EvoMergeConfig::new(EvoMergeStrategy::Linear, 8, 10, 42).is_ok());
    assert!(EvoMergeConfig::new(EvoMergeStrategy::Linear, 0, 10, 42).is_err());
    assert!(EvoMergeConfig::new(EvoMergeStrategy::Linear, 8, 0, 42).is_err());

    let base_cfg = EvoMergeConfig::new(EvoMergeStrategy::Linear, 8, 10, 42).expect("valid");
    assert!(base_cfg.clone().with_initial_sigma(0.0).is_err());
    assert!(base_cfg.clone().with_initial_sigma(-0.5).is_err());
    assert!(base_cfg.clone().with_initial_sigma(f64::NAN).is_err());
    assert!(base_cfg.clone().with_initial_sigma(f64::INFINITY).is_err());
    assert!(base_cfg.clone().with_initial_sigma(1e5).is_err());
    assert!(base_cfg.with_initial_sigma(1e4).is_ok());
}
