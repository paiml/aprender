use super::*;

// Counts and the R outputs for them; provenance in `manifest.tsv` beside the files.
const COUNTS: &str = include_str!("../../tests/fixtures/deseq2/test_counts.csv");
const METADATA: &str = include_str!("../../tests/fixtures/deseq2/test_metadata.csv");
const SIZE_FACTORS: &str = include_str!("../../tests/fixtures/deseq2/r_test_size_factors.csv");

pub(super) const SIX: [u8; 6] = [0, 0, 0, 1, 1, 1];

/// The fields after the row name, for each row after the header.
fn csv(text: &str) -> Vec<Vec<&str>> {
    let rows = text.lines().skip(1);
    rows.map(|l| l.split(',').skip(1).collect()).collect()
}

/// The single column of an R vector written as CSV.
pub(super) fn column(text: &str) -> Vec<f64> {
    let number = |row: &Vec<&str>| row[0].parse().expect("number");
    csv(text).iter().map(number).collect()
}

pub(super) fn fixture() -> (Vec<Vec<u64>>, Vec<u8>) {
    let counts: Vec<Vec<u64>> = csv(COUNTS)
        .iter()
        .map(|row| row.iter().map(|v| v.parse().expect("count")).collect())
        .collect();
    let label = |row: &Vec<&str>| u8::from(row[0] == "\"B\"");
    let groups: Vec<u8> = csv(METADATA).iter().map(label).collect();
    assert_eq!((counts.len(), counts[0].len()), (10, 100));
    assert_eq!(groups.iter().filter(|&&g| g == 1).count(), 50);
    (counts, groups)
}

pub(super) fn rows(counts: &[Vec<u64>]) -> Vec<&[u64]> {
    counts.iter().map(Vec::as_slice).collect()
}

/// `nb_log_kernel` from the definition, for an integer count: `ln G(y+r) - ln G(r)` is the sum
/// of `ln(r + k)` over `k < y`.
fn kernel_by_definition(y: f64, mu: f64, alpha: f64) -> f64 {
    let r = 1.0 / alpha;
    let gammas: f64 = (0..y as u32).map(|k| (r + f64::from(k)).ln()).sum();
    gammas - y * (r + mu).ln() - r * (alpha * mu).ln_1p()
}

#[test]
fn size_factors_match_deseq2() {
    let (counts, _) = fixture();
    let got = size_factors(&rows(&counts)).expect("factors");
    let want = column(SIZE_FACTORS);
    assert_eq!(want.len(), 100);
    for (got, want) in got.iter().zip(want) {
        assert!((got / want - 1.0).abs() < 1e-12, "{got} vs {want}");
    }
}

#[test]
fn kernel_matches_its_definition() {
    for y in [0.0, 1.0, 7.0, 60.0] {
        for mu in [0.5, 3.0, 80.0] {
            for alpha in [1e-4, 0.03, 0.4, 7.0] {
                let got = nb_log_kernel(y, mu, alpha);
                let want = kernel_by_definition(y, mu, alpha);
                let scale = want.abs().max(1.0);
                assert!((got - want).abs() < 1e-9 * scale, "{y} {mu} {alpha}");
            }
        }
    }
}

#[test]
fn kernel_reaches_the_poisson_limit() {
    // Without `y ln mu - ln y!` the Poisson log-probability is `-mu`.
    let got = nb_log_kernel(20.0, 15.0, 1e-8);
    assert!((got + 15.0).abs() < 1e-5, "{got}");
}

#[test]
fn gene_wise_maximizes_the_cox_reid_likelihood() {
    let (counts, groups) = fixture();
    let factors = size_factors(&rows(&counts)).expect("factors");
    let got = gene_wise_dispersions(&rows(&counts), &groups).expect("dispersions");
    assert_eq!(got.len(), 10);
    for (row, got) in counts.iter().zip(got) {
        let got = got.expect("the gene has counts");
        let mean = |g: u8| {
            let members = (0..100).filter(|&j| groups[j] == g);
            members.map(|j| row[j] as f64 / factors[j]).sum::<f64>() / 50.0
        };
        let means = [mean(0), mean(1)];
        // det(X' W X) written out for the columns 1 and group.
        let objective = |alpha: f64| {
            let (mut all, mut treated, mut total) = (0.0, 0.0, 0.0);
            for j in 0..100 {
                let mu = (means[usize::from(groups[j])] * factors[j]).max(0.5);
                let w = 1.0 / (1.0 / mu + alpha);
                all += w;
                treated += w * f64::from(groups[j]);
                total += kernel_by_definition(row[j] as f64, mu, alpha);
            }
            total - 0.5 * (all * treated - treated * treated).ln()
        };
        for step in [0.001_f64, 0.1, 1.0] {
            assert!(objective(got) > objective(got * step.exp()), "{got}");
            assert!(objective(got) > objective(got / step.exp()), "{got}");
        }
    }
}

#[test]
fn a_gene_without_counts_has_no_dispersion() {
    let counts: [&[u64]; 2] = [&[10; 6], &[0; 6]];
    let got = gene_wise_dispersions(&counts, &SIX).expect("dispersions");
    assert_eq!((got[0].is_some(), got[1]), (true, None));
}

#[test]
fn estimates_stay_within_their_bounds() {
    // Equal counts vary less than Poisson; two counts in six vary more than the upper bound.
    let counts: [&[u64]; 3] = [&[10; 6], &[10; 6], &[0, 0, 900, 0, 0, 900]];
    let got = gene_wise_dispersions(&counts, &SIX).expect("dispersions");
    let (low, high) = (got[0].expect("counts"), got[2].expect("counts"));
    assert!((low / 1e-8 - 1.0).abs() < 1e-6, "{low}");
    assert!((high / 10.0 - 1.0).abs() < 1e-6, "{high}");
}

#[test]
fn means_below_half_a_count_are_raised_to_it() {
    let model = GeneModel::new(
        &[0, 1, 0, 0],
        &[0.0, 1.0, 0.0, 0.0],
        &[0.1; 4],
        &[0, 0, 1, 1],
    );
    let means = model.expect("counts").samples;
    assert!(means.iter().all(|s| s.1 == 0.5), "{means:?}");
}

#[test]
fn bad_inputs_are_refused() {
    let run = |counts: &[&[u64]], groups: &[u8]| gene_wise_dispersions(counts, groups);
    let row: &[u64] = &[9, 30, 4, 11, 2, 25];
    assert_eq!(run(&[], &SIX), Err(DeseqError::EmptyInput));
    let ragged = DeseqError::RaggedMatrix {
        row: 1,
        expected: 6,
        actual: 5,
    };
    assert_eq!(run(&[row, &row[1..]], &SIX), Err(ragged));
    let label = DeseqError::InvalidGroupLabel {
        sample: 5,
        label: 2,
    };
    assert_eq!(run(&[row], &[0, 0, 0, 1, 1, 2]), Err(label));
    let few = DeseqError::InsufficientReplicates { group: 1, count: 1 };
    assert_eq!(run(&[row], &[0, 0, 0, 0, 0, 1]), Err(few));
    let zeros: &[u64] = &[0; 6];
    assert_eq!(
        run(&[zeros], &SIX),
        Err(DeseqError::NoCompletePositiveGenes)
    );
}
