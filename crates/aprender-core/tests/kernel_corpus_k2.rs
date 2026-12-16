//! Falsification tests for CRUX Magnitude K-2 (#8150) fixed numerical corpus.

use aprender::verify::kernel_corpus::{
    classify_corpus_outcome, generate_corpus_case, CorpusCase, CorpusVerdict, SideOutcome,
};

#[test]
fn k2_negative_control_zero_shortcut_passes_zeros_and_fails_finite_random() {
    let ref_kernel = |xs: &[f32]| SideOutcome::Values(xs.iter().map(|x| x * 2.0).collect());
    let buggy_zero_shortcut = |xs: &[f32]| SideOutcome::Values(vec![0.0; xs.len()]);

    let zeros = generate_corpus_case(CorpusCase::Zeros, 16);
    assert_eq!(
        classify_corpus_outcome(&ref_kernel(&zeros), &buggy_zero_shortcut(&zeros), 1e-5),
        CorpusVerdict::Agree
    );

    let rand_a = generate_corpus_case(CorpusCase::FiniteRandomA, 16);
    assert_eq!(
        classify_corpus_outcome(&ref_kernel(&rand_a), &buggy_zero_shortcut(&rand_a), 1e-5),
        CorpusVerdict::Mismatch
    );
}

#[test]
fn k2_negative_control_both_sides_failing_is_no_agreement_not_pass() {
    let ref_fail = SideOutcome::Failed("reference panicked".to_string());
    let cand_fail = SideOutcome::Failed("candidate panicked".to_string());
    assert_eq!(
        classify_corpus_outcome(&ref_fail, &cand_fail, 1e-5),
        CorpusVerdict::NoAgreementBothFailed
    );
    let cand_ok = SideOutcome::Values(vec![1.0, 2.0]);
    assert_eq!(
        classify_corpus_outcome(&ref_fail, &cand_ok, 1e-5),
        CorpusVerdict::OneSidedFailure
    );
    let nan_out = SideOutcome::Values(vec![f32::NAN, 2.0]);
    assert_eq!(
        classify_corpus_outcome(&cand_ok, &nan_out, 1e-5),
        CorpusVerdict::OneSidedFailure
    );
}

#[test]
fn k2_all_six_corpus_cases_are_deterministic() {
    for case in CorpusCase::ALL {
        let a = generate_corpus_case(case, 32);
        let b = generate_corpus_case(case, 32);
        assert_eq!(a.len(), 32);
        assert_eq!(a, b);
    }
}
