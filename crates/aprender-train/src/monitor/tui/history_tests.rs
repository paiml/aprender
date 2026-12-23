use super::*;
use crate::monitor::tui::app::TrainingStateWriter;
use crate::monitor::tui::state::{GpuTelemetry, TrainingSnapshot, TrainingState, TrainingStatus};
use crate::train::callback::{CallbackContext, MonitorCallback, TrainerCallback};
use crate::train::pretrain::{
    LinearDecaySynthetic, PretrainConfig, PretrainLoop, ScriptedVal, TrainingRegime,
};
use tempfile::TempDir;

#[test]
fn roundtrip_and_append_only() {
    let dir = TempDir::new().expect("tempdir");
    let log_path = dir.path().join("training_log.jsonl");

    append_history(dir.path(), 1, 2.5, 1e-4, 0.8).expect("append step 1");
    let first_bytes = fs::read(&log_path).expect("read after step 1");
    assert!(!first_bytes.is_empty());

    append_history(dir.path(), 2, 1.9, 9e-5, 0.6).expect("append step 2");
    let all_bytes = fs::read(&log_path).expect("read after step 2");
    assert!(all_bytes.len() > first_bytes.len());
    assert!(all_bytes.starts_with(&first_bytes), "history file must only be appended");

    let text = String::from_utf8(all_bytes).expect("utf8");
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.len(), 2);
    let raw0: serde_json::Value = serde_json::from_str(lines[0]).expect("valid json");
    assert_eq!(raw0["type"], "step");
    assert_eq!(raw0["step"], 1);

    let pts = read_history(dir.path()).expect("read_history");
    assert_eq!(pts.len(), 2);
    assert_eq!(pts[0].step, 1);
    assert!((pts[0].loss.expect("loss 1") - 2.5).abs() < 1e-6);
    assert!((pts[0].lr.expect("lr 1") - 1e-4).abs() < 1e-7);
    assert!((pts[0].grad_norm.expect("gnorm 1") - 0.8).abs() < 1e-6);
    assert!(pts[0].timestamp > 0);
    assert_eq!(pts[1].step, 2);
    assert!((pts[1].loss.expect("loss 2") - 1.9).abs() < 1e-6);
}

#[test]
fn non_finite_values_write_null_and_read_none() {
    let dir = TempDir::new().expect("tempdir");
    append_history(dir.path(), 7, f32::NAN, f32::INFINITY, f32::NEG_INFINITY)
        .expect("append nan/inf");

    let text = fs::read_to_string(dir.path().join("training_log.jsonl")).expect("read raw");
    let val: serde_json::Value = serde_json::from_str(text.trim()).expect("valid json");
    assert_eq!(val["type"], "step");
    assert_eq!(val["step"], 7);
    assert!(val["loss"].is_null());
    assert!(val["lr"].is_null());
    assert!(val["grad_norm"].is_null());

    let pts = read_history(dir.path()).expect("read_history");
    assert_eq!(pts.len(), 1);
    assert_eq!(pts[0].step, 7);
    assert!(pts[0].loss.is_none());
    assert!(pts[0].lr.is_none());
    assert!(pts[0].grad_norm.is_none());
}

#[test]
fn half_line_not_read_and_next_append_does_not_glue() {
    let dir = TempDir::new().expect("tempdir");
    let log_path = dir.path().join("training_log.jsonl");

    // Even a syntactically complete JSON object without trailing '\n' is not read yet.
    fs::write(
        &log_path,
        r#"{"type":"step","step":99,"loss":1.0,"lr":0.001,"grad_norm":0.5,"timestamp":1}"#,
    )
    .expect("write unterminated");
    assert!(read_history(dir.path()).expect("read").is_empty());

    // Now write one complete line followed by a truncated mid-write line.
    fs::remove_file(&log_path).expect("remove");
    append_history(dir.path(), 1, 2.0, 1e-4, 0.5).expect("append 1");
    let mut f = OpenOptions::new().append(true).open(&log_path).expect("open append");
    f.write_all(br#"{"type":"step","step":2,"loss":1.5"#).expect("write half line");
    drop(f);

    let before = read_history(dir.path()).expect("read before recovery");
    assert_eq!(before.len(), 1);
    assert_eq!(before[0].step, 1);

    // Next append must start with '\n' so step 3 is not glued onto the half line.
    append_history(dir.path(), 3, 1.2, 5e-5, 0.4).expect("append 3");
    let after = read_history(dir.path()).expect("read after recovery");
    assert_eq!(after.len(), 2);
    assert_eq!(after[0].step, 1);
    assert_eq!(after[1].step, 3);
    assert!((after[1].loss.expect("loss 3") - 1.2).abs() < 1e-6);
}

#[test]
fn other_types_and_bad_lines_skipped() {
    let dir = TempDir::new().expect("tempdir");
    let content = concat!(
        "{\"type\":\"config\",\"num_params\":1000,\"timestamp\":1}\n",
        "{\"type\":\"eval\",\"step\":1,\"val_loss\":2.1,\"timestamp\":2}\n",
        "not json at all\n",
        "{\"type\":\"step\",\"step\":5,\"loss\":1.25,\"lr\":0.001,\"tok_s\":900.0,\"grad_norm\":0.5,\"epoch\":0,\"timestamp\":3}\n",
        "{\"type\":\"complete\",\"step\":5,\"final_loss\":1.25,\"timestamp\":4}\n",
    );
    fs::write(dir.path().join("training_log.jsonl"), content).expect("write");

    let pts = read_history(dir.path()).expect("read_history");
    assert_eq!(pts.len(), 1);
    assert_eq!(pts[0].step, 5);
    assert!((pts[0].loss.expect("loss") - 1.25).abs() < 1e-6);
    assert!((pts[0].lr.expect("lr") - 0.001).abs() < 1e-6);
    assert!((pts[0].grad_norm.expect("gnorm") - 0.5).abs() < 1e-6);
    assert_eq!(pts[0].timestamp, 3);
}

#[test]
fn missing_file_is_empty() {
    let dir = TempDir::new().expect("tempdir");
    assert!(read_history(dir.path()).expect("missing file").is_empty());
    assert!(read_history(&dir.path().join("no_such_dir")).expect("missing dir").is_empty());
}

#[test]
fn update_step_writes_one_line_per_step_over_two_epochs() {
    let dir = TempDir::new().expect("tempdir");
    let mut writer = TrainingStateWriter::new(dir.path(), "exp", "model");
    writer.set_epochs(2, 3);
    writer.start().expect("start");

    for epoch in 1..=2 {
        for step in 1..=3 {
            let loss = 3.0 - ((epoch - 1) * 3 + step) as f32 * 0.2;
            writer.update_step(epoch, step, loss, 1e-4, 0.7, 500.0, 0.8).expect("update_step");
        }
    }

    let pts = read_history(dir.path()).expect("read_history");
    let steps: Vec<u64> = pts.iter().map(|p| p.step).collect();
    assert_eq!(steps, vec![1, 2, 3, 4, 5, 6]);
    assert!((pts[5].grad_norm.expect("grad_norm") - 0.7).abs() < 1e-6);
}

#[test]
fn monitor_callback_writes_with_run_dir_and_skips_without() {
    let dir = TempDir::new().expect("tempdir");
    let mut no_dir = MonitorCallback::new();
    let ctx1 = CallbackContext { global_step: 1, loss: 2.0, lr: 1e-3, ..Default::default() };
    let ctx2 = CallbackContext { global_step: 2, loss: 1.5, lr: 5e-4, ..Default::default() };
    no_dir.on_step_end(&ctx1);
    assert!(!dir.path().join("training_log.jsonl").exists());

    let mut with_dir = MonitorCallback::new().with_run_dir(dir.path());
    with_dir.on_step_end(&ctx1);
    with_dir.on_step_end(&ctx2);

    let pts = read_history(dir.path()).expect("read_history");
    assert_eq!(pts.len(), 2);
    assert_eq!(pts[0].step, 1);
    assert!((pts[0].loss.expect("loss 1") - 2.0).abs() < 1e-6);
    assert!((pts[0].lr.expect("lr 1") - 1e-3).abs() < 1e-6);
    assert!(pts[0].grad_norm.is_none());
    assert_eq!(pts[1].step, 2);
    assert!((pts[1].loss.expect("loss 2") - 1.5).abs() < 1e-6);
    assert!(pts[1].grad_norm.is_none());
}

#[test]
fn pretrain_loop_three_steps_writes_three_lines() {
    let dir = TempDir::new().expect("tempdir");
    let run_dir = dir.path().join("run");
    let cfg = PretrainConfig {
        dataset_path: dir.path().join("data.jsonl"),
        tokenizer_dir: dir.path().join("tok"),
        run_dir: run_dir.clone(),
        lr_max: 1.0e-4,
        lr_min: 1.0e-6,
        warmup_steps: 1,
        total_steps: 3,
        batch_size: 2,
        seq_length: 4,
        steps_per_epoch: 10,
        seed: 42,
        grad_clip: 1.0,
        weight_decay: 0.01,
        target_val_loss: 0.0,
        patience_epochs: usize::MAX,
        min_epochs_before_early_stop: usize::MAX,
        regime: TrainingRegime::Finetune,
    };
    let step_fn = LinearDecaySynthetic { start_loss: 3.0, decay_per_step: 0.2, grad_norm: 0.7 };
    let val_fn = ScriptedVal { sequence: vec![2.5] };
    let mut loop_ = PretrainLoop::new(cfg, step_fn, val_fn);
    let _ = loop_.run();

    let pts = read_history(&run_dir).expect("read_history");
    let steps: Vec<u64> = pts.iter().map(|p| p.step).collect();
    assert_eq!(steps, vec![1, 2, 3]);
    assert!((pts[0].loss.expect("loss 1") - 3.0).abs() < 1e-5);
    assert!((pts[1].loss.expect("loss 2") - 2.8).abs() < 1e-5);
    assert!((pts[2].loss.expect("loss 3") - 2.6).abs() < 1e-5);
    assert!((pts[0].grad_norm.expect("gnorm") - 0.7).abs() < 1e-5);
    assert!(pts[0].lr.is_some());
}

#[test]
fn cpu_running_snapshot_deduped_and_cuda_snapshot_ignored() {
    let cpu_dir = TempDir::new().expect("cpu tempdir");
    let cpu_state = TrainingState::new(cpu_dir.path());
    let cpu_gpu = Some(GpuTelemetry { device_name: "CPU".into(), ..Default::default() });

    let init = TrainingSnapshot {
        step: 0,
        loss: 0.0,
        learning_rate: 0.0,
        gradient_norm: 0.0,
        gpu: cpu_gpu.clone(),
        status: TrainingStatus::Initializing,
        ..Default::default()
    };
    cpu_state.write(&init).expect("write init");
    assert!(read_history(cpu_dir.path()).expect("read after init").is_empty());

    let run_s1 = TrainingSnapshot {
        epoch: 1,
        total_epochs: 2,
        step: 1,
        steps_per_epoch: 10,
        loss: 2.1,
        learning_rate: 1e-4,
        gradient_norm: 0.0,
        gpu: cpu_gpu,
        status: TrainingStatus::Running,
        ..Default::default()
    };
    cpu_state.write(&run_s1).expect("write s1 first");
    cpu_state.write(&run_s1).expect("write s1 dup");
    let pts = read_history(cpu_dir.path()).expect("read after dup");
    assert_eq!(pts.len(), 1);
    assert_eq!(pts[0].step, 1);
    assert!((pts[0].loss.expect("loss") - 2.1).abs() < 1e-6);
    assert!((pts[0].lr.expect("lr") - 1e-4).abs() < 1e-7);
    assert!(pts[0].grad_norm.is_none(), "0.0 grad_norm must be cleaned to NaN/null");

    let run_s2 = TrainingSnapshot { step: 2, loss: 1.8, ..run_s1 };
    cpu_state.write(&run_s2).expect("write s2");
    assert_eq!(read_history(cpu_dir.path()).expect("read s2").len(), 2);

    // CUDA Running snapshot must NOT append from TrainingState::write.
    let cuda_dir = TempDir::new().expect("cuda tempdir");
    let cuda_state = TrainingState::new(cuda_dir.path());
    let cuda_snap = TrainingSnapshot {
        epoch: 1,
        total_epochs: 2,
        step: 1,
        steps_per_epoch: 10,
        loss: 2.0,
        learning_rate: 1e-4,
        gradient_norm: 0.5,
        gpu: Some(GpuTelemetry {
            device_name: "RTX 4090".into(),
            vram_total_gb: 24.0,
            ..Default::default()
        }),
        status: TrainingStatus::Running,
        ..Default::default()
    };
    cuda_state.write(&cuda_snap).expect("write cuda");
    assert!(read_history(cuda_dir.path()).expect("read cuda").is_empty());
}

#[test]
fn zero_grad_norm_writes_null_while_zero_loss_and_lr_stay() {
    let dir = TempDir::new().expect("tempdir");
    append_history(dir.path(), 1, 0.0, 0.0, 0.0).expect("append zeros");

    let text = fs::read_to_string(dir.path().join("training_log.jsonl")).expect("read raw");
    let val: serde_json::Value = serde_json::from_str(text.trim()).expect("valid json");
    assert!(val["grad_norm"].is_null(), "0.0 grad_norm must be written as null");
    assert_eq!(val["loss"].as_f64(), Some(0.0), "0.0 loss must stay");
    assert_eq!(val["lr"].as_f64(), Some(0.0), "0.0 lr must stay");

    let pts = read_history(dir.path()).expect("read_history");
    assert_eq!(pts.len(), 1);
    assert!(pts[0].grad_norm.is_none());
    assert_eq!(pts[0].loss, Some(0.0));
    assert_eq!(pts[0].lr, Some(0.0));

    let dir2 = TempDir::new().expect("tempdir2");
    let mut writer = TrainingStateWriter::new(dir2.path(), "exp", "model");
    writer.set_epochs(1, 2);
    writer.start().expect("start");
    writer.update_step(1, 1, 0.0, 0.0, 0.0, 100.0, 0.5).expect("update_step");

    let raw2 = fs::read_to_string(dir2.path().join("training_log.jsonl")).expect("read raw2");
    let val2: serde_json::Value = serde_json::from_str(raw2.trim()).expect("valid json2");
    assert!(val2["grad_norm"].is_null(), "update_step 0.0 grad_norm must be null");
    assert_eq!(val2["loss"].as_f64(), Some(0.0));
    assert_eq!(val2["lr"].as_f64(), Some(0.0));

    let pts2 = read_history(dir2.path()).expect("read_history2");
    assert_eq!(pts2.len(), 1);
    assert!(pts2[0].grad_norm.is_none());
    assert_eq!(pts2[0].loss, Some(0.0));
    assert_eq!(pts2[0].lr, Some(0.0));
}

#[test]
fn a_line_of_the_cuda_loop_is_read_and_its_zero_grad_norm_is_not_a_measurement() {
    let dir = TempDir::new().expect("tempdir");
    let line = |step: u64, norm: f32| {
        format!(
            "{{\"type\":\"step\",\"step\":{step},\"loss\":1.5,\"lr\":0.001,\"tok_s\":9.0,\
             \"grad_norm\":{norm},\"epoch\":0,\"timestamp\":7}}\n"
        )
    };
    let text = line(1, 0.0) + &line(2, 0.5);
    fs::write(dir.path().join("training_log.jsonl"), text).expect("write");

    let pts = read_history(dir.path()).expect("read_history");
    assert_eq!(pts.iter().map(|p| p.grad_norm).collect::<Vec<_>>(), [None, Some(0.5)]);
}
