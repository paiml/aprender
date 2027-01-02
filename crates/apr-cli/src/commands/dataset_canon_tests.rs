use super::*;

#[test]
fn canonicalizer_normalizes_nfkc_case_and_whitespace() {
    let a = canonicalize_jsonl_row(r#"{"instruction":"  ＦＯＯ   Bar ","output":"Baz"}"#, 1)
        .expect("a");
    let b = canonicalize_jsonl_row(r#"{"instruction":"foo bar","output":"baz"}"#, 1).expect("b");
    assert_eq!(a.sha256, b.sha256);
    assert_eq!(
        a.canonical_text,
        "\x1einstruction\x1ffoo bar\x1eoutput\x1fbaz"
    );
}

#[test]
fn canonicalizer_rejects_duplicate_keys_and_unknown_fields() {
    assert!(canonicalize_jsonl_row(r#"{"text":"a","text":"b"}"#, 1).is_err());
    assert!(canonicalize_jsonl_row(r#"{"text":"a","extra":1}"#, 1).is_err());
    assert!(
        canonicalize_jsonl_row(r#"{"messages":[{"role":"user","content":"hi","x":1}]}"#, 1)
            .is_err()
    );
}

#[test]
fn ngrams_never_cross_role_or_message_boundaries() {
    let train = vec![
        r#"{"messages":[{"role":"user","content":"one two three four five six seven"},{"role":"assistant","content":"eight nine ten eleven twelve thirteen"}]}"#.to_string(),
    ];
    let heldout = vec![
        r#"{"messages":[{"role":"user","content":"one two three four five six seven eight nine ten eleven twelve thirteen"}]}"#.to_string(),
    ];
    let report = audit_train_against_heldout(&train, &heldout).expect("audit");
    assert_eq!(report.exact_overlaps, 0);
    assert_eq!(report.ngram_overlaps, 0);
}

#[test]
fn detects_exact_13gram_and_short_row_overlaps() {
    let heldout = vec![
        r#"{"text":"alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi"}"#
            .to_string(),
        r#"{"text":"short secret answer"}"#.to_string(),
    ];
    let train = vec![
        // Exact match
        r#"{"text":"alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi"}"#
            .to_string(),
        // 13-gram overlap with different prefix/suffix
        r#"{"text":"prefix alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu suffix"}"#
            .to_string(),
        // Short-row (<13 words) overlap
        r#"{"text":"short secret answer"}"#.to_string(),
        // Clean row
        r#"{"text":"completely unrelated sentence about rust compilers and proofs"}"#.to_string(),
    ];
    let report = audit_train_against_heldout(&train, &heldout).expect("audit");
    assert_eq!(report.exact_overlaps, 2);
    assert_eq!(report.ngram_overlaps, 1);
    assert!(!report.is_clean());

    let short_train =
        vec![r#"{"instruction":"short secret answer","output":"different"}"#.to_string()];
    let short_report = audit_train_against_heldout(&short_train, &heldout).expect("short audit");
    assert_eq!(short_report.short_row_overlaps, 1);
    assert!(!short_report.is_clean());
}
