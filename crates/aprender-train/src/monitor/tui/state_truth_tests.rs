use super::*;
use crate::monitor::tui::app::TrainingStateWriter;
use crate::monitor::tui::color::ColorMode;
use crate::monitor::tui::dashboard::TrainingDashboard;
use crate::monitor::tui::headless::{HeadlessOutput, HeadlessWriter, OutputFormat};
use crate::monitor::tui::panel::{MetricsPanel, Panel};
use crate::monitor::tui::render::render_layout_colored;
use tempfile::TempDir;

#[test]
fn default_snapshot_has_nan_unmeasured_metrics() {
    let snap = TrainingSnapshot::default();
    assert!(snap.loss.is_nan());
    assert!(snap.learning_rate.is_nan());
    assert!(snap.gradient_norm.is_nan());
    assert!(snap.accuracy.is_nan());
    assert!(snap.tokens_per_second.is_nan());
    assert!(snap.samples_per_second.is_nan());
    assert!(snap.estimated_remaining().is_none());
}

#[test]
fn nan_and_inf_roundtrip_writes_null_and_reads_nan() {
    let dir = TempDir::new().expect("tempdir");
    let mut state = TrainingState::new(dir.path());
    let snap = TrainingSnapshot {
        epoch: 1,
        total_epochs: 2,
        step: 5,
        steps_per_epoch: 10,
        loss: f32::NAN,
        loss_history: vec![2.0, f32::NAN, f32::INFINITY, 1.5],
        learning_rate: f32::INFINITY,
        lr_history: vec![1e-4, f32::NAN],
        gradient_norm: f32::NAN,
        accuracy: f32::NAN,
        tokens_per_second: f32::INFINITY,
        samples_per_second: f32::NAN,
        gpu: Some(GpuTelemetry {
            device_name: "RTX 4090".into(),
            utilization_percent: f32::NAN,
            vram_used_gb: f32::INFINITY,
            vram_total_gb: 24.0,
            temperature_celsius: f32::NAN,
            power_watts: f32::NAN,
            power_limit_watts: f32::INFINITY,
            processes: Vec::new(),
        }),
        status: TrainingStatus::Running,
        ..Default::default()
    };

    state.write(&snap).expect("write");
    let text = fs::read_to_string(state.path()).expect("read raw json");
    assert!(text.contains("null"), "expected null in file: {text}");
    let val: serde_json::Value = serde_json::from_str(&text).expect("valid json");
    assert!(val["loss"].is_null());
    assert!(val["learning_rate"].is_null());
    assert!(val["loss_history"][1].is_null());
    assert!(val["loss_history"][2].is_null());
    assert!(val["lr_history"][1].is_null());
    assert!(val["gpu"]["utilization_percent"].is_null());
    assert!(val["gpu"]["vram_used_gb"].is_null());

    let restored = state.read().expect("read").expect("some");
    assert!(restored.loss.is_nan());
    assert!(restored.learning_rate.is_nan());
    assert!(restored.gradient_norm.is_nan());
    assert!(restored.accuracy.is_nan());
    assert!(restored.tokens_per_second.is_nan());
    assert!(restored.samples_per_second.is_nan());
    assert!((restored.loss_history[0] - 2.0).abs() < 1e-6);
    assert!(restored.loss_history[1].is_nan());
    assert!(restored.loss_history[2].is_nan());
    assert!((restored.loss_history[3] - 1.5).abs() < 1e-6);
    assert!(restored.lr_history[1].is_nan());
    let gpu = restored.gpu.expect("gpu present");
    assert!((gpu.vram_total_gb - 24.0).abs() < 1e-6);
    assert!(gpu.utilization_percent.is_nan());
    assert!(gpu.vram_used_gb.is_nan());
    assert!(gpu.temperature_celsius.is_nan());
    assert!(gpu.power_watts.is_nan());
    assert!(gpu.power_limit_watts.is_nan());
}

#[test]
fn loader_like_snapshot_cleaned_on_write() {
    let dir = TempDir::new().expect("tempdir");
    let mut state = TrainingState::new(dir.path());
    let loader_snap = TrainingSnapshot {
        epoch: 0,
        total_epochs: 3,
        step: 0,
        steps_per_epoch: 100,
        loss: 0.0,
        learning_rate: 0.0,
        gradient_norm: 0.0,
        accuracy: 0.0,
        tokens_per_second: 0.0,
        samples_per_second: 0.0,
        gpu: Some(GpuTelemetry {
            device_name: "CPU".into(),
            vram_total_gb: 24.0,
            ..Default::default()
        }),
        status: TrainingStatus::Initializing,
        ..Default::default()
    };

    state.write(&loader_snap).expect("write");
    let raw: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(state.path()).expect("read")).expect("json");
    for key in [
        "loss",
        "learning_rate",
        "gradient_norm",
        "accuracy",
        "tokens_per_second",
        "samples_per_second",
        "gpu",
    ] {
        assert!(raw[key].is_null(), "expected {key} to be null, got {}", raw[key]);
    }

    let read = state.read().expect("read").expect("some");
    assert!(read.loss.is_nan());
    assert!(read.learning_rate.is_nan());
    assert!(read.gradient_norm.is_nan());
    assert!(read.accuracy.is_nan());
    assert!(read.tokens_per_second.is_nan());
    assert!(read.samples_per_second.is_nan());
    assert!(read.gpu.is_none());

    // Non-CPU GPU with 0 total VRAM is also dropped; measured samples_per_second preserves 0.0 accuracy.
    let zero_vram = TrainingSnapshot {
        epoch: 1,
        total_epochs: 1,
        step: 1,
        steps_per_epoch: 10,
        loss: 1.0,
        learning_rate: 1e-4,
        gradient_norm: 0.0,
        accuracy: 0.0,
        tokens_per_second: 50.0,
        samples_per_second: 10.0,
        gpu: Some(GpuTelemetry {
            device_name: "RTX 4090".into(),
            vram_total_gb: 0.0,
            ..Default::default()
        }),
        status: TrainingStatus::Running,
        ..Default::default()
    };
    state.write(&zero_vram).expect("write");
    let mut fresh = TrainingState::new(dir.path());
    let read2 = fresh.read().expect("read").expect("some");
    assert!(read2.gpu.is_none());
    assert!(read2.gradient_norm.is_nan());
    assert!((read2.accuracy - 0.0).abs() < f32::EPSILON);
}

#[test]
fn set_gpu_populates_unread_fields_with_nan() {
    let dir = TempDir::new().expect("tempdir");
    let mut writer = TrainingStateWriter::new(dir.path(), "exp", "model");
    writer.set_gpu("RTX 4090", 24.0);
    writer.start().expect("start");

    let mut state = TrainingState::new(dir.path());
    let snap = state.read().expect("read").expect("some");
    let gpu = snap.gpu.expect("gpu");
    assert_eq!(gpu.device_name, "RTX 4090");
    assert!((gpu.vram_total_gb - 24.0).abs() < f32::EPSILON);
    assert!(gpu.utilization_percent.is_nan());
    assert!(gpu.vram_used_gb.is_nan());
    assert!(gpu.temperature_celsius.is_nan());
    assert!(gpu.power_watts.is_nan());
    assert!(gpu.power_limit_watts.is_nan());
}

#[test]
fn update_step_over_two_epochs_writes_global_step_and_total_steps() {
    let dir = TempDir::new().expect("tempdir");
    let mut writer = TrainingStateWriter::new(dir.path(), "exp", "model");
    writer.set_epochs(2, 10);
    writer.start().expect("start");
    writer.update_step(1, 10, 1.5, 1e-4, 0.8, 100.0, 0.5).expect("step e1");
    writer.update_step(2, 3, 1.1, 8e-5, 0.7, 110.0, 0.7).expect("step e2");

    let raw: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(writer.state_path()).expect("read"))
            .expect("json");
    assert_eq!(raw["step"], 13);
    assert_eq!(raw["steps"], 20);
    assert_eq!(raw["pid"], serde_json::json!(std::process::id()));
    assert_eq!(raw["pid"], serde_json::json!(std::process::id()));

    let mut state = TrainingState::new(dir.path());
    let snap = state.read().expect("read").expect("some");
    assert_eq!(snap.step, 13);
    assert_eq!(snap.global_step(), 13);
    assert_eq!(snap.step_in_epoch(), 3);
    assert_eq!(snap.total_steps(), 20);
    assert!((snap.progress_percent() - 65.0).abs() < 0.01);

    let headless = HeadlessOutput::from(&snap);
    assert_eq!(headless.step, 13);
    assert_eq!(headless.steps, 20);

    let mut buf = Vec::new();
    HeadlessWriter::new(&mut buf, OutputFormat::Text).write(&snap).expect("text");
    let text = String::from_utf8(buf).expect("utf8");
    assert!(text.contains("Step 13/20"), "got: {text}");

    let rendered = render_layout_colored(&snap, 80, ColorMode::Mono);
    assert!(rendered.contains("Step  3/10"), "got: {rendered}");

    assert!(MetricsPanel { snapshot: &snap }.verify().is_valid());
    let mut over = snap;
    over.step = 21;
    assert!(!MetricsPanel { snapshot: &over }.verify().is_valid());
}

#[test]
fn write_text_default_snapshot_and_shown_helper() {
    assert_eq!(shown(f32::NAN, |v| format!("{v:.2}")), "-");
    assert_eq!(shown(f32::INFINITY, |v| format!("{v:.2}")), "inf");
    assert_eq!(shown(f32::NEG_INFINITY, |v| format!("{v:.2}")), "-inf");
    assert_eq!(shown(1.25, |v| format!("{v:.2}")), "1.25");

    let mut snap = TrainingSnapshot::default();
    snap.gpu = Some(GpuTelemetry {
        device_name: "RTX 4090".into(),
        utilization_percent: f32::NAN,
        vram_used_gb: f32::NAN,
        vram_total_gb: 24.0,
        temperature_celsius: f32::NAN,
        power_watts: f32::NAN,
        power_limit_watts: f32::NAN,
        processes: Vec::new(),
    });
    let mut buf = Vec::new();
    HeadlessWriter::new(&mut buf, OutputFormat::Text).write(&snap).expect("write_text");
    let text = String::from_utf8(buf).expect("utf8");
    assert!(text.contains("Loss: -"), "got: {text}");
    assert!(text.contains("Acc: -"), "got: {text}");
    assert!(text.contains("LR: -"), "got: {text}");
    assert!(text.contains("Grad: -"), "got: {text}");
    assert!(text.contains("Util: -"), "got: {text}");
    assert!(!text.contains("NaN"), "unexpected NaN in: {text}");
}

#[test]
fn loss_trend_skips_non_finite_values() {
    let snap_trend = TrainingSnapshot {
        loss_history: vec![10.0, f32::NAN, 8.0, f32::INFINITY, 6.0, 4.0, 2.0],
        ..Default::default()
    };
    assert_eq!(snap_trend.loss_trend(), LossTrend::Decreasing);

    let snap_all_nan = TrainingSnapshot { loss_history: vec![f32::NAN; 6], ..Default::default() };
    assert_eq!(snap_all_nan.loss_trend(), LossTrend::Unknown);
}

#[test]
fn a_gpu_value_that_was_not_read_is_drawn_as_a_dash() {
    let dir = TempDir::new().expect("tempdir");
    let mut writer = TrainingStateWriter::new(dir.path(), "exp", "model");
    writer.set_gpu("RTX 4090", 24.0);
    writer.start().expect("start");
    let mut dash = TrainingDashboard::new(dir.path().to_path_buf());
    dash.refresh();
    let mut canvas = presentar_core::RecordingCanvas::new();
    presentar_core::Widget::layout(&mut dash, presentar_core::Rect::new(0.0, 0.0, 120.0, 40.0));
    presentar_core::Widget::paint(&dash, &mut canvas);
    let drawn = format!("{:?}", canvas.commands());
    assert!(drawn.contains("Util: -  VRAM: -  Temp: -"), "got: {drawn}");
}

#[test]
fn sample_peek_and_gpu_process_non_finite_roundtrip_as_nan() {
    let dir = TempDir::new().expect("tempdir");
    let mut state = TrainingState::new(dir.path());
    let snap = TrainingSnapshot {
        status: TrainingStatus::Running,
        gpu: Some(GpuTelemetry {
            device_name: "RTX 4090".into(),
            vram_total_gb: 24.0,
            processes: vec![GpuProcessInfo {
                pid: 42,
                exe_path: "/usr/bin/apr".into(),
                gpu_memory_mb: 1024,
                cpu_percent: f32::INFINITY,
                rss_mb: 512,
            }],
            ..Default::default()
        }),
        sample: Some(SamplePeek {
            input_preview: "in".into(),
            target_preview: "tgt".into(),
            generated_preview: "gen".into(),
            token_match_percent: f32::NAN,
        }),
        ..Default::default()
    };

    state.write(&snap).expect("write");
    let restored = state.read().expect("read").expect("snapshot present");
    let gpu = restored.gpu.expect("gpu present");
    assert_eq!(gpu.processes.len(), 1);
    assert!(gpu.processes[0].cpu_percent.is_nan());
    let sample = restored.sample.expect("sample present");
    assert!(sample.token_match_percent.is_nan());
}
