use super::{SampleMetadata, TestGenCorpus, TestGenSample};

fn make_numbered_corpus(n: usize) -> TestGenCorpus {
    let train = (0..n)
        .map(|i| TestGenSample {
            function: format!("fn_{i}"),
            unit_tests: format!("#[test] fn t_{i}() {{}}"),
            property_tests: None,
            metadata: SampleMetadata::default(),
        })
        .collect();
    TestGenCorpus { train, validation: Vec::new(), test: Vec::new() }
}

#[test]
fn shuffle_train_matches_pinned_order_for_seed_zero() {
    let mut corpus = make_numbered_corpus(6);
    corpus.shuffle_train(0);

    let order: Vec<&str> = corpus.train.iter().map(|s| s.function.as_str()).collect();
    // Pinned permutation of [0..6] under fixed 64-bit ARX hash for seed 0: [2, 1, 4, 3, 5, 0].
    assert_eq!(order, vec!["fn_2", "fn_1", "fn_4", "fn_3", "fn_5", "fn_0"]);

    let mut other = make_numbered_corpus(6);
    other.shuffle_train(1);
    let mut other_order: Vec<&str> = other.train.iter().map(|s| s.function.as_str()).collect();
    assert_ne!(other_order, order, "different seeds should give a different order");
    other_order.sort_unstable();
    assert_eq!(other_order, vec!["fn_0", "fn_1", "fn_2", "fn_3", "fn_4", "fn_5"]);
}
