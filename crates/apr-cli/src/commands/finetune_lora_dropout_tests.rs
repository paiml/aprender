use super::{check_lora_dropout_compat, cli_lora_dropout_or};
use entrenar::finetune::{instruct_pipeline::*, instruct_trainer::*};
use entrenar::transformer::TransformerConfig;

fn err<T: std::fmt::Debug>(r: crate::error::Result<T>) {
    assert!(format!("{r:?}").contains("lora-dropout"));
}

#[test]
fn lora_dropout_e2e_validation_training_eval_and_checkpoint() {
    assert_eq!(cli_lora_dropout_or(0.0, None).expect("n"), 0.0);
    assert_eq!(cli_lora_dropout_or(0.0, Some(0.25)).expect("v"), 0.25);
    [-0.1, 1.0, f32::NAN, f32::INFINITY].map(|b| err(cli_lora_dropout_or(0.0, Some(b))));
    let c = check_lora_dropout_compat;
    err(c(true, None, &[], "auto", 0.1));
    err(c(false, Some("classify"), &[], "auto", 0.1));
    err(c(false, None, &["d:c".into()], "auto", 0.1));
    err(c(false, None, &[], "wgpu", 0.1));
    let (mc, mut cfg) = (TransformerConfig::tiny(), InstructConfig::default());
    (cfg.lora_rank, cfg.max_seq_len) = (4, 128);
    let mut p0 = InstructPipeline::new(&mc, cfg.clone()).expect("p0");
    cfg.lora_dropout = 0.5;
    let mut pd = InstructPipeline::new(&mc, cfg).expect("pd");
    let (pr, rs) = (vec![1, 2, 3, 4], vec![5, 6, 7, 8]);
    p0.train_step(&pr, &rs).expect("s1");
    pd.train_step(&pr, &rs).expect("s1");
    assert!(p0.lora_layers()[0].lora_b().data() != pd.lora_layers()[0].lora_b().data());
    let l0 = p0.train_step(&pr, &rs).expect("s2").loss;
    assert!((l0 - pd.train_step(&pr, &rs).expect("s2").loss).abs() > 1e-6);
    assert!(pd.lora_layers().iter().all(|l| l.is_training()));
    pd.evaluate(&[pr.clone()], &[rs.clone()]);
    assert!(pd.lora_layers().iter().all(|l| !l.is_training()));
    pd.train_step(&pr, &rs).expect("s3");
    let _ = pd.generate("hi", &GenerateConfig::greedy(1));
    assert!(pd.lora_layers().iter().all(|l| !l.is_training()));
    let dir = tempfile::tempdir().expect("t");
    let mut tc = InstructTrainingConfig::default();
    (tc.epochs, tc.checkpoint_dir) = (1, dir.path().into());
    let s = serde_json::from_str(r#"{"instruction":"a","response":"b"}"#).expect("s");
    let mut tr = InstructTrainer::new(pd, vec![s; 2], tc).expect("tr");
    tr.train().expect("train");
    let m = std::fs::read_to_string(dir.path().join("best/metadata.json")).expect("m");
    assert!(m.contains("\"lora_dropout\": 0.5"));
}
