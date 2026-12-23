//! Rows: classification and instruction fine-tuning, pruning, CITL.

use super::*;
use entrenar::decision::{CitlTrainer, ErrorFixPair};
use entrenar::finetune::multi_adapter_pipeline::{
    AdapterConfig, AdapterSchedule, MultiAdapterPipeline,
};
use entrenar::finetune::{InstructSample, InstructTrainer, InstructTrainingConfig};

// ---------------------------------------------------------------- classification / instruction fine-tuning

use entrenar::finetune::classification::SafetySample;
use entrenar::finetune::instruct_pipeline::{InstructConfig, InstructPipeline};
use entrenar::finetune::{ClassifyConfig, ClassifyPipeline, ClassifyTrainer, TrainingConfig};

fn byte_model() -> TransformerConfig {
    let mut c = tiny(2);
    c.vocab_size = 256;
    c.max_position_embeddings = 64;
    c
}
fn classify() -> ClassifyPipeline {
    let cfg = ClassifyConfig {
        num_classes: 2,
        lora_rank: 4,
        lora_alpha: 8.0,
        learning_rate: 1e-2,
        max_seq_len: 16,
        batch_size: 4,
        ..ClassifyConfig::default()
    };
    ClassifyPipeline::new(&byte_model(), cfg)
}
fn corpus() -> Vec<SafetySample> {
    (0..20)
        .map(|i| SafetySample {
            input: if i % 2 == 0 { format!("aaaa{}", i % 3) } else { format!("zzzz{}", i % 3) },
            label: i % 2,
        })
        .collect()
}
fn base_of(p: &ClassifyPipeline) -> Vec<(String, Vec<f32>)> {
    p.model.named_parameters().into_iter().map(|(n, t)| (n, data(t))).collect()
}

pub(super) fn classify_fine_tuning_trains_head_and_adapters_only() {
    let mut p = classify();
    let base = base_of(&p);
    let head = data(&p.classifier.weight);
    let ab: Vec<_> = p.lora_layers.iter().map(|l| (data(l.lora_a()), data(l.lora_b()))).collect();
    let c = corpus();
    let first = p.train_batch(&c).avg_loss;
    let mut last = first;
    for _ in 0..30 {
        last = p.train_batch(&c).avg_loss;
    }
    let stuck = p
        .lora_layers
        .iter()
        .zip(&ab)
        .filter(|(l, (a, b))| data(l.lora_a()) == *a || data(l.lora_b()) == *b)
        .count();
    let moved = base.iter().zip(base_of(&p)).filter(|((_, a), (_, b))| a != b).count();
    let b_zero = p.lora_layers.iter().all(|l| data(l.lora_b()).iter().all(|v| *v == 0.0));
    let grads = p.lora_layers.iter().filter(|l| l.lora_b().grad().is_some()).count();
    println!("adapter B still all zero: {b_zero}; adapters with a gradient: {grads}");
    println!(
        "classify: loss {first} -> {last}; adapters stuck {stuck}/{}; frozen moved {moved}",
        ab.len()
    );
    assert!(last < first * 0.5);
    assert_eq!((stuck, moved), (0, 0));
    assert!(head != data(&p.classifier.weight));
}

pub(super) fn instruct_fine_tuning_trains_adapters_only() {
    let mut p = InstructPipeline::new(
        &byte_model(),
        InstructConfig {
            lora_rank: 4,
            lora_alpha: 8.0,
            learning_rate: 1e-2,
            max_seq_len: 32,
            ..InstructConfig::default()
        },
    )
    .unwrap();
    let base: Vec<_> = p.model.parameters().iter().map(|t| data(t)).collect();
    let ab: Vec<_> = p.lora_layers().iter().map(|l| (data(l.lora_a()), data(l.lora_b()))).collect();
    let first = p.train_step(&[10, 11, 12], &[20, 21, 22]).unwrap().loss;
    let mut last = first;
    for _ in 0..30 {
        last = p.train_step(&[10, 11, 12], &[20, 21, 22]).unwrap().loss;
    }
    let moved = base.iter().zip(p.model.parameters()).filter(|(a, b)| **a != data(b)).count();
    let stuck = p
        .lora_layers()
        .iter()
        .zip(&ab)
        .filter(|(l, (a, b))| data(l.lora_a()) == *a || data(l.lora_b()) == *b)
        .count();
    assert_eq!(stuck, 0);
    println!("instruct: adapters stuck {stuck}");
    println!("instruct: loss {first} -> {last}; frozen moved {moved}");
    assert!(last < first);
    assert_eq!(moved, 0);
}

/// Stopping after some epochs, resuming from the saved checkpoint and finishing
/// must be the run that never stopped.
pub(super) fn classify_resume_continues_the_run() {
    let train_cfg = |dir: &std::path::Path| TrainingConfig {
        epochs: 4,
        save_every: 1,
        early_stopping_patience: 100,
        checkpoint_dir: dir.into(),
        ..TrainingConfig::default()
    };
    let d1 = tempfile::tempdir().unwrap();
    let mut whole = ClassifyTrainer::new(classify(), corpus(), train_cfg(d1.path())).unwrap();
    let r1 = whole.train();
    let d2 = tempfile::tempdir().unwrap();
    let mut resumed = ClassifyTrainer::new(classify(), corpus(), train_cfg(d2.path())).unwrap();
    // the checkpoint written after the second of the four epochs
    let done = resumed.resume_from_apr_checkpoint(&d1.path().join("epoch-1/model.apr")).unwrap();
    let r2 = resumed.train();
    let lr = |r: &entrenar::finetune::TrainResult| {
        r.epoch_metrics.iter().map(|m| (m.epoch, m.learning_rate)).collect::<Vec<_>>()
    };
    println!("uninterrupted (epoch, lr) {:?}", lr(&r1));
    println!("resume said epoch {done}; then (epoch, lr) {:?}", lr(&r2));
    let w1 = data(&whole.pipeline_mut().classifier.weight);
    let w2 = data(&resumed.pipeline_mut().classifier.weight);
    let worst = w1.iter().zip(&w2).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max);
    println!("largest classifier weight difference {worst}");
    assert_eq!(
        r2.epoch_metrics.len(),
        2,
        "resume ran {} epochs, 2 were left",
        r2.epoch_metrics.len()
    );
    assert!(worst < 1e-5);
}

// ---------------------------------------------------------------- prune + fine-tune

/// `PruneTrainer::run` must not report training and sparsity that did not happen.
pub(super) fn prune_trainer_does_what_it_reports() {
    use entrenar::prune::{PruneTrainer, PruneTrainerConfig};
    let cfg = PruneTrainerConfig { finetune_epochs: 4, ..PruneTrainerConfig::default() };
    let mut tr = PruneTrainer::new(cfg);
    let m = tr.run();
    println!("PruneTrainer::run() = {m:?}; succeeded {}", tr.succeeded());
    assert!(m.is_err(), "no model was ever given to the trainer, yet it reports success: {m:?}");
}

fn instruct_config() -> InstructConfig {
    InstructConfig {
        lora_rank: 4,
        lora_alpha: 8.0,
        learning_rate: 1e-2,
        max_seq_len: 32,
        ..InstructConfig::default()
    }
}

fn instruct_corpus() -> Vec<InstructSample> {
    (0..10)
        .map(|i| InstructSample {
            instruction: format!("say a{}", i % 2),
            response: "aaaa".to_string(),
            system: None,
            metadata: None,
        })
        .collect()
}

/// `InstructTrainer::train` without a tokenizer: it must train or refuse.
pub(super) fn instruct_trainer_trains_or_refuses() {
    let dir = tempfile::tempdir().unwrap();
    let cfg = InstructTrainingConfig {
        epochs: 3,
        checkpoint_dir: dir.path().into(),
        ..InstructTrainingConfig::default()
    };
    let pipeline = InstructPipeline::new(&byte_model(), instruct_config()).unwrap();
    let mut tr = InstructTrainer::new(pipeline, instruct_corpus(), cfg).unwrap();
    if let Ok(r) = tr.train() {
        let loss: Vec<f32> = r.epoch_metrics.iter().map(|m| m.train_loss).collect();
        println!("InstructTrainer train loss per epoch {loss:?}");
        assert!(loss[loss.len() - 1] < loss[0], "reported success, loss did not fall: {loss:?}");
    }
}

/// An adapter step of `MultiAdapterPipeline` without a tokenizer: it must train or refuse.
pub(super) fn multi_adapter_step_trains_or_refuses() {
    let base = InstructPipeline::new(&byte_model(), instruct_config()).unwrap();
    let mut p = MultiAdapterPipeline::new(base, AdapterSchedule::RoundRobin);
    let dir = tempfile::tempdir().unwrap();
    let cfg = AdapterConfig {
        data_path: dir.path().join("data.jsonl"),
        checkpoint_dir: dir.path().into(),
        instruct_config: instruct_config(),
    };
    p.add_adapter(cfg, instruct_corpus(), vec![]).unwrap();
    let before = data(p.adapters[0].lora_layers[0].lora_b());
    let step = p.train_step_adapter(0);
    if let Ok(step) = step {
        let moved = data(p.adapters[0].lora_layers[0].lora_b()) != before;
        println!("MultiAdapterPipeline step {step:?}; adapter moved {moved}");
        assert!(step.is_some() && moved, "a sample was used up and nothing was trained: {step:?}");
    }
}

/// `CitlTrainer::train` on pairs with a known linear map gives that map.
pub(super) fn citl_trainer_learns_the_map() {
    let pairs: Vec<ErrorFixPair> = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, -1.0]]
        .iter()
        .map(|&[a, b]: &[f32; 2]| ErrorFixPair::new(vec![a, b], vec![2.0 * a - b, b], 1.0))
        .collect();
    let tr = CitlTrainer::train(&pairs).unwrap();
    let got = tr.predict_fix(&[3.0, 1.0]);
    println!("CitlTrainer predicts {got:?}, the map gives [5, 1]");
    assert!(got.iter().zip([5.0, 1.0]).all(|(g, w)| (g - w).abs() < 1e-3), "{got:?}");
}
