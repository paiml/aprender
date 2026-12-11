use super::tests::{column, fixture, rows, SIX};
use super::*;

const DISPERSIONS: &str = include_str!("../../tests/fixtures/deseq2/r_test_dispersions.csv");

fn fixture_genes(counts: &[Vec<u64>], groups: &[u8]) -> (DispersionFit, Vec<GeneDispersion>) {
    let fit = shrink_dispersions(&rows(counts), groups).expect("fit");
    let genes = fit.genes.iter().map(|g| g.expect("counts")).collect();
    (fit, genes)
}

/// Adds genes with `count` in every `step`th sample only; their zeros keep them out of the
/// size factors.
fn with_spiky_genes(mut counts: Vec<Vec<u64>>, count: u64, steps: &[usize]) -> Vec<Vec<u64>> {
    for step in steps {
        let spike = |j: usize| if j % step == 0 { count } else { 0 };
        counts.push((0..100).map(spike).collect());
    }
    counts
}

#[test]
fn shrunken_dispersions_match_deseq2() {
    let (counts, groups) = fixture();
    let (_, genes) = fixture_genes(&counts, &groups);
    let want = column(DISPERSIONS);
    assert_eq!((genes.len(), want.len()), (10, 10));
    for (gene, want) in genes.iter().zip(want) {
        let error = gene.dispersion / want - 1.0;
        assert!(error.abs() < 1e-3, "{gene:?} vs {want}");
    }
}

#[test]
fn the_estimate_lies_between_the_gene_and_the_trend() {
    let (counts, groups) = fixture();
    let (fit, genes) = fixture_genes(&counts, &groups);
    for g in genes {
        let expected = fit.trend[0] + fit.trend[1] / g.base_mean;
        assert!((g.trend / expected - 1.0).abs() < 1e-12, "{g:?}");
        let (low, high) = (g.gene_wise.min(g.trend), g.gene_wise.max(g.trend));
        assert!(low < g.dispersion && g.dispersion < high, "{g:?}");
        assert!(!g.outlier, "{g:?}");
    }
}

#[test]
fn genes_without_overdispersion_do_not_move_the_fit() {
    let (mut counts, groups) = fixture();
    let (plain, _) = fixture_genes(&counts, &groups);
    // Less varied than Poisson counts; the zero keeps it out of the size factors.
    counts.push((0..100).map(|j| u64::from(j > 0)).collect());
    counts.push(vec![0; 100]);
    let fit = shrink_dispersions(&rows(&counts), &groups).expect("fit");
    assert_eq!(fit.trend, plain.trend);
    assert_eq!(fit.residual_variance, plain.residual_variance);
    assert_eq!(fit.genes[..10], plain.genes);
    let even = fit.genes[10].expect("counts");
    assert!(even.gene_wise < 1e-7 && !even.outlier, "{even:?}");
    assert!(
        even.dispersion > 0.05 * even.trend && even.dispersion < even.trend,
        "{even:?}"
    );
    assert_eq!(fit.genes[11], None);
}

#[test]
fn an_outlier_keeps_its_own_dispersion() {
    let (counts, groups) = fixture();
    // This gene lies between 2 and 3 standard deviations above the trend.
    let (fit, genes) = fixture_genes(&with_spiky_genes(counts, 5, &[12]), &groups);
    for (i, g) in genes.iter().enumerate() {
        let excess = (g.gene_wise / g.trend).ln();
        let outlier = excess > 2.0 * fit.residual_variance.sqrt();
        assert_eq!((g.outlier, i == 10), (outlier, outlier), "{g:?}");
        assert_eq!(g.dispersion == g.gene_wise, outlier, "{g:?}");
    }
}

#[test]
fn the_prior_variance_is_what_sampling_does_not_explain() {
    let (counts, groups) = fixture();
    let (fit, _) = fixture_genes(&counts, &groups);
    assert_eq!(fit.prior_variance, 0.25, "the floor");

    let spiky = with_spiky_genes(counts, 200, &[2, 3, 5, 7, 10, 20]);
    let (fit, genes) = fixture_genes(&spiky, &groups);
    let mut logs: Vec<f64> = genes.iter().map(|g| (g.gene_wise / g.trend).ln()).collect();
    let median = |v: &mut Vec<f64>| {
        v.sort_by(f64::total_cmp);
        (v[7] + v[8]) / 2.0
    };
    let centre = median(&mut logs);
    let mut spread: Vec<f64> = logs.iter().map(|l| (l - centre).abs()).collect();
    let variance = (1.4826 * median(&mut spread)).powi(2);
    assert!((fit.residual_variance / variance - 1.0).abs() < 1e-12);
    // trigamma(49), 98 residual degrees of freedom.
    let sampling: f64 = (49..2_000_000).map(|k| f64::from(k).powi(-2)).sum();
    assert!(fit.prior_variance > 0.25, "{fit:?}");
    assert!((fit.prior_variance - (variance - sampling)).abs() < 1e-6);
}

#[test]
fn trend_recovers_its_coefficients() {
    let xs = [0.01, 0.05, 0.1, 0.4, 1.0];
    let mut points: Vec<(f64, f64)> = xs.iter().map(|&x| (x, 0.05 + 2.0 * x)).collect();
    let close = |fit: Option<[f64; 2]>| {
        let [a, b] = fit.expect("fit");
        (a - 0.05).abs() < 1e-9 && (b - 2.0).abs() < 1e-9
    };
    assert!(close(fit_trend(&points)));
    // Genes far above or below the trend are left out of it.
    points.push((0.1, 60.0));
    points.push((0.1, 1e-6));
    assert!(close(fit_trend(&points)), "{:?}", fit_trend(&points));
}

#[test]
fn trend_drops_a_gene_that_only_the_first_fit_shows_to_be_far() {
    let xs = (1..=100).map(|k| f64::from(k) / 100.0);
    let mut points: Vec<(f64, f64)> = xs.map(|x| (x, 0.005 + 0.1 * x)).collect();
    points.push((0.5, 5.0));
    let [a, b] = fit_trend(&points).expect("fit");
    assert!((a - 0.005).abs() < 1e-9 && (b - 0.1).abs() < 1e-9);
}

#[test]
fn trend_is_a_gamma_fit() {
    // The Gamma score is zero at the fit; a least-squares fit fails this.
    let points = [(0.02, 0.1), (0.1, 0.4), (0.3, 0.5), (0.7, 2.0), (1.0, 1.6)];
    let [a, b] = fit_trend(&points).expect("fit");
    let score = |power: i32| -> f64 {
        let term = |&(x, d): &(f64, f64)| x.powi(power) * (d - a - b * x) / (a + b * x).powi(2);
        points.iter().map(term).sum()
    };
    assert!(score(0).abs() < 1e-6 && score(1).abs() < 1e-6);
}

#[test]
fn trends_without_two_positive_coefficients_are_refused() {
    let falling = [(0.1, 0.9), (0.4, 0.6), (0.8, 0.2)];
    assert_eq!(fit_trend(&falling), None);
    let through_negative = [(0.5, 0.2), (0.75, 0.6), (1.0, 1.0)];
    assert_eq!(fit_trend(&through_negative), None);
}

#[test]
fn genes_with_one_mean_between_them_are_refused() {
    // Rounding decides how the singular system comes out, so many means are tried.
    for mean in 1..120 {
        let x = 7.0 / f64::from(mean);
        let dispersion = |i: u32| (0.3 + 2.0 * x) * (1.0 + 0.1 * f64::from(i));
        let points: Vec<(f64, f64)> = (0..8).map(|i| (x, dispersion(i))).collect();
        for n in 0..=8 {
            let fit = gamma_identity_fit(&points[..n], [0.1, 1.0]);
            assert_eq!(fit, None, "{n} genes of mean {mean}/7");
        }
    }
}

#[test]
fn trigamma_matches_known_values() {
    let pi2 = std::f64::consts::PI.powi(2);
    for (x, want) in [(1.0, pi2 / 6.0), (0.5, pi2 / 2.0), (2.0, pi2 / 6.0 - 1.0)] {
        assert!((trigamma(x) - want).abs() < 1e-11, "{x}");
    }
}

#[test]
fn degenerate_inputs_are_refused_by_name() {
    let flat: &[u64] = &[10; 6];
    let wild: &[u64] = &[1, 2, 900, 3, 1, 700];
    let cases: [(&[&[u64]], &[u8], DispersionError, &str); 4] = [
        (
            &[],
            &SIX,
            DispersionError::Input(DeseqError::EmptyInput),
            "",
        ),
        (
            &[&flat[..5]],
            &[0, 0, 0, 1, 1],
            DispersionError::TooFewSamples,
            "need at least 6 samples",
        ),
        (
            &[flat, flat],
            &SIX,
            DispersionError::NoOverdispersedGene,
            "no gene is overdispersed",
        ),
        (
            &[flat, flat, wild],
            &SIX,
            DispersionError::TrendNotFitted,
            "the dispersion trend could not be fitted",
        ),
    ];
    for (counts, groups, want, text) in cases {
        assert_eq!(shrink_dispersions(counts, groups), Err(want.clone()));
        assert!(want.to_string().contains(text), "{want}");
    }
    let inner = DeseqError::EmptyInput;
    assert_eq!(
        DispersionError::Input(inner.clone()).to_string(),
        inner.to_string()
    );
}

#[test]
fn zero_mad_residual_variance_does_not_flag_mild_gene_as_outlier() {
    // 6 copies of `flat` (gene_wise <= USABLE_DISPERSION) anchor size_factors at 1.0 while
    // staying out of `usable`. The 3 identical copies of `a` share residual 0.0, making
    // mad_variance == 0.0, while `c` sits only slightly above the trend (not an outlier).
    let flat: &[u64] = &[100; 6];
    let a: &[u64] = &[120, 200, 280, 120, 200, 280];
    let b: &[u64] = &[2, 5, 8, 2, 5, 8];
    let c: &[u64] = &[1, 5, 9, 1, 5, 9];
    let fit = shrink_dispersions(&[flat, flat, flat, flat, flat, flat, a, a, a, b, c], &SIX)
        .expect("fit");
    assert_eq!(fit.residual_variance, 0.0);
    let c_fit = fit.genes[10].expect("counts");
    assert!(
        !c_fit.outlier,
        "mild gene above trend must not be flagged outlier when MAD is 0: {c_fit:?}"
    );
}
