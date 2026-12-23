use super::{InstructTrainer, InstructTrainingConfig};
use crate::finetune::instruct_corpus::InstructSample;
use crate::finetune::instruct_pipeline::{InstructConfig, InstructPipeline};
use crate::transformer::TransformerConfig;

fn make_numbered_samples(n: usize) -> Vec<InstructSample> {
    (0..n)
        .map(|i| InstructSample {
            instruction: format!("s{i}"),
            response: format!("r{i}"),
            system: None,
            metadata: None,
        })
        .collect()
}

#[test]
fn split_dataset_matches_pinned_order_for_seed_zero() {
    let corpus = make_numbered_samples(6);
    let (train, val) = InstructTrainer::split_dataset(&corpus, 0.3, 0);

    let val_ids: Vec<&str> = val.iter().map(|s| s.instruction.as_str()).collect();
    let train_ids: Vec<&str> = train.iter().map(|s| s.instruction.as_str()).collect();

    // Pinned permutation of [0..6] under fixed 64-bit ARX hash for seed 0: [2, 1, 4, 3, 5, 0].
    assert_eq!(val_ids, vec!["s2", "s1"]);
    assert_eq!(train_ids, vec!["s4", "s3", "s5", "s0"]);
}

#[test]
fn shuffle_train_matches_pinned_order_for_seed_zero_and_varies_by_epoch() {
    let cfg = InstructConfig { lora_rank: 4, max_seq_len: 32, ..InstructConfig::default() };
    let pipe = InstructPipeline::new(&TransformerConfig::tiny(), cfg).expect("pipeline");
    let train_cfg = InstructTrainingConfig { seed: 0, epochs: 1, ..Default::default() };
    let mut trainer = InstructTrainer::with_heldout(
        pipe,
        make_numbered_samples(6),
        make_numbered_samples(1),
        train_cfg,
    )
    .expect("trainer");

    trainer.shuffle_train(0);
    let epoch0_ids: Vec<&str> = trainer.train_data.iter().map(|s| s.instruction.as_str()).collect();
    assert_eq!(epoch0_ids, vec!["s2", "s1", "s4", "s3", "s5", "s0"]);

    let cfg2 = InstructConfig { lora_rank: 4, max_seq_len: 32, ..InstructConfig::default() };
    let pipe2 = InstructPipeline::new(&TransformerConfig::tiny(), cfg2).expect("pipeline");
    let train_cfg2 = InstructTrainingConfig { seed: 0, epochs: 1, ..Default::default() };
    let mut trainer2 = InstructTrainer::with_heldout(
        pipe2,
        make_numbered_samples(6),
        make_numbered_samples(1),
        train_cfg2,
    )
    .expect("trainer");

    trainer2.shuffle_train(1);
    let mut epoch1_ids: Vec<&str> =
        trainer2.train_data.iter().map(|s| s.instruction.as_str()).collect();
    assert_ne!(epoch1_ids, epoch0_ids, "different epochs should produce a different order");
    epoch1_ids.sort_unstable();
    assert_eq!(epoch1_ids, vec!["s0", "s1", "s2", "s3", "s4", "s5"]);
}
