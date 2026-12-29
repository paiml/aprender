use super::*;
use crate::tokenizer::TokenizerConfig;

#[test]
fn test_align_vocab_size_128_and_256() {
    assert_eq!(align_vocab_size(50_257, 128).unwrap(), 50_304);
    assert_eq!(align_vocab_size(50_257, 256).unwrap(), 50_432);
    assert_eq!(align_vocab_size(32_768, 256).unwrap(), 32_768);
    assert!(align_vocab_size(0, 128).is_err());
    assert!(align_vocab_size(1000, 64).is_err());
}

#[test]
fn test_fertility_report_metrics_and_threshold() {
    let mut tok = BPETokenizer::new(TokenizerConfig::bpe().with_vocab_size(320));
    let corpus = ["hello world hello world", "rust pretrain engine rust pretrain"];
    tok.train(&corpus).unwrap();
    let ok = tok.fertility_report(&corpus, 0.5).unwrap();
    assert!(ok.bytes_per_token > 0.5);
    assert!(ok.tokens_per_doc > 0.0);
    assert!(!ok.exceeds_threshold);

    let flagged = tok.fertility_report(&corpus, 100.0).unwrap();
    assert!(flagged.exceeds_threshold);
    assert!(tok.fertility_report(&[], 1.0).is_err());
}

#[test]
fn test_fertility_report_rejects_non_finite_or_non_positive_threshold() {
    let mut tok = BPETokenizer::new(TokenizerConfig::bpe().with_vocab_size(320));
    let corpus = ["hello world hello world"];
    tok.train(&corpus).unwrap();
    assert!(tok.fertility_report(&corpus, f64::NAN).is_err());
    assert!(tok.fertility_report(&corpus, f64::INFINITY).is_err());
    assert!(tok.fertility_report(&corpus, f64::NEG_INFINITY).is_err());
    assert!(tok.fertility_report(&corpus, 0.0).is_err());
    assert!(tok.fertility_report(&corpus, -1.0).is_err());
}
