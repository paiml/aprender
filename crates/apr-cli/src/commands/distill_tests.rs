use super::*;

fn write_logit_config(dir: &Path) -> std::path::PathBuf {
    for name in ["teacher", "student", "data"] {
        std::fs::write(dir.join(name), b"x").expect("write");
    }
    let path = dir.join("cfg.yaml");
    let d = dir.display();
    std::fs::write(
        &path,
        format!(
            "teacher:\n  model_id: {d}/teacher\n\
             student:\n  model_id: {d}/student\n\
             dataset:\n  path: {d}/data\n\
             output:\n  dir: {d}/run\n"
        ),
    )
    .expect("write cfg");
    path
}

#[test]
fn config_stages_refuse_and_write_nothing() {
    let dir = tempfile::tempdir().expect("tempdir");
    let cfg = write_logit_config(dir.path());
    for stage in ["precompute", "train"] {
        let result = run(
            None,
            None,
            None,
            None,
            "standard",
            3.0,
            0.7,
            1,
            false,
            Some(&cfg),
            Some(stage),
            "fixture",
            None,
            true,
        );
        let msg = result.expect_err("stage must be refused").to_string();
        assert!(msg.contains("--backend cuda"), "stage {stage}: {msg}");
        assert!(
            !dir.path().join("run").exists(),
            "stage {stage} wrote files"
        );
    }
}

#[test]
fn positional_distill_refuses_and_writes_nothing() {
    let dir = tempfile::tempdir().expect("tempdir");
    let teacher = dir.path().join("t.apr");
    let mut writer = aprender::serialization::apr::AprWriter::new();
    writer.add_tensor_f32("w", vec![2], &[1.0, 2.0]);
    writer.write(&teacher).expect("write teacher");
    let out = dir.path().join("o.apr");

    for (strategy, student, plan) in [
        ("standard", Some(&teacher), false),
        ("progressive", None, false),
        ("ensemble", Some(&teacher), false),
        ("standard", Some(&teacher), true),
    ] {
        let result = run(
            Some(&teacher),
            student.map(|p| p.as_path()),
            None,
            Some(&out),
            strategy,
            3.0,
            0.7,
            1,
            plan,
            None,
            None,
            "fixture",
            None,
            true,
        );
        let message = result.expect_err("nothing was distilled").to_string();
        assert!(
            message.contains("--backend cuda"),
            "{strategy} (plan={plan}): {message}"
        );
        assert!(!out.exists(), "{strategy} (plan={plan}) wrote a file");
    }
}

#[test]
fn cuda_backend_refuses_missing_dataset_and_ignored_options() {
    let teacher = Path::new("/nonexistent/teacher.apr");
    let data = Path::new("/nonexistent/data.jsonl");
    let cfg = Path::new("/nonexistent/cfg.yaml");
    let shards = Path::new("/nonexistent/shards");

    // Missing --dataset
    let msg = run(
        Some(teacher),
        Some(teacher),
        None,
        Some(teacher),
        "standard",
        3.0,
        0.7,
        1,
        false,
        None,
        None,
        "cuda",
        None,
        true,
    )
    .expect_err("no dataset")
    .to_string();
    assert!(msg.contains("--dataset"), "{msg}");

    // Ignored options alongside --backend cuda --dataset
    for (data_opt, cfg_opt, stage_opt, strategy) in [
        (Some(data), None, None, "standard"),
        (None, Some(cfg), None, "standard"),
        (None, None, Some("train"), "standard"),
        (None, None, None, "progressive"),
    ] {
        let err = run(
            Some(teacher),
            Some(teacher),
            data_opt,
            Some(teacher),
            strategy,
            3.0,
            0.7,
            1,
            false,
            cfg_opt,
            stage_opt,
            "cuda",
            Some(shards),
            true,
        )
        .expect_err("ignored option with --backend cuda must be refused");
        assert!(
            err.to_string().contains("--backend cuda"),
            "{strategy}/{stage_opt:?}: {err}"
        );
    }
}

#[test]
fn distill_rejects_nan_temperature_and_alpha() {
    assert!(validate_distill_params(f64::NAN, 0.5).is_err());
    assert!(validate_distill_params(f64::INFINITY, 0.5).is_err());
    assert!(validate_distill_params(3.0, f64::NAN).is_err());
}

#[test]
fn config_mode_refuses_ignored_positional_and_path_flags() {
    let dir = tempfile::tempdir().expect("tempdir");
    let prompts = dir.path().join("prompts.jsonl");
    std::fs::write(&prompts, "{\"prompt\":\"hi\"}\n").expect("write prompts");
    let cfg = dir.path().join("text.yaml");
    std::fs::write(
        &cfg,
        "teacher:\n  model: teacher.apr\n\
         synthetic_data:\n  prompts: prompts.jsonl\n  output: out.jsonl\n",
    )
    .expect("write text config");

    // Baseline: `--config <text.yaml> --plan` alone succeeds.
    run(
        None,
        None,
        None,
        None,
        "standard",
        3.0,
        0.7,
        1,
        true,
        Some(&cfg),
        None,
        "fixture",
        None,
        true,
    )
    .expect("valid text config --plan alone succeeds");

    let extra = dir.path().join("extra.apr");
    for (label, teacher, student, data, out, dataset) in [
        ("teacher", Some(extra.as_path()), None, None, None, None),
        ("student", None, Some(extra.as_path()), None, None, None),
        ("data", None, None, Some(extra.as_path()), None, None),
        ("output", None, None, None, Some(extra.as_path()), None),
        ("dataset", None, None, None, None, Some(extra.as_path())),
    ] {
        let err = run(
            teacher,
            student,
            data,
            out,
            "standard",
            3.0,
            0.7,
            1,
            true,
            Some(&cfg),
            None,
            "fixture",
            dataset,
            true,
        )
        .expect_err("must refuse ignored flag alongside --config");
        assert!(
            err.to_string().contains("--config"),
            "{label}: unexpected error {err}"
        );
    }
}

fn write_zero_tensor_safetensors(path: &Path) {
    let header = br#"{"__metadata__":{"teacher_model":"teacher.apr"}}"#;
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header);
    std::fs::write(path, bytes).expect("write empty safetensors");
}

#[test]
fn finalize_cuda_output_reports_model_apr_and_removes_empty_safetensors() {
    let dir = tempfile::tempdir().expect("tempdir");
    let out_dir = dir.path().join("distilled");
    std::fs::create_dir_all(&out_dir).expect("mkdir");
    let empty_st = out_dir.join("model.safetensors");
    write_zero_tensor_safetensors(&empty_st);

    // Without model.apr, must fail rather than report success on the empty stub.
    let err =
        finalize_cuda_output(&out_dir, &empty_st).expect_err("missing model.apr must be refused");
    assert!(err.to_string().contains("model.apr"), "{err}");

    // With model.apr written, returns model.apr and deletes the empty safetensors stub.
    let apr = out_dir.join("model.apr");
    std::fs::write(&apr, b"APR\0trained").expect("write model.apr");
    let resolved = finalize_cuda_output(&out_dir, &empty_st).expect("finalize cuda output");
    assert_eq!(resolved, apr);
    assert!(
        !empty_st.exists(),
        "empty model.safetensors stub must be removed"
    );
    assert_eq!(std::fs::read(&apr).expect("read apr"), b"APR\0trained");

    // A non-empty safetensors file is never deleted.
    let real_st = out_dir.join("real.safetensors");
    let real_header = br#"{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
    let mut real_bytes = (real_header.len() as u64).to_le_bytes().to_vec();
    real_bytes.extend_from_slice(real_header);
    real_bytes.extend_from_slice(&1.0_f32.to_le_bytes());
    std::fs::write(&real_st, real_bytes).expect("write real safetensors");
    let resolved = finalize_cuda_output(&out_dir, &real_st).expect("finalize with real st");
    assert_eq!(resolved, apr);
    assert!(
        real_st.exists(),
        "non-empty safetensors must not be deleted"
    );

    // Smoke mode (empty reported path) passes through without error.
    let smoke = finalize_cuda_output(&out_dir, Path::new("")).expect("smoke path");
    assert!(smoke.as_os_str().is_empty());
}

#[cfg(feature = "training")]
#[test]
fn finalize_cuda_output_cleans_up_real_pipeline_apr_export_without_gpu() {
    use entrenar_distill::{
        DistillConfig, FixtureStudent, FixtureTeacher, Pipeline, StudentLogitsProvider,
        SyntheticBatchSource,
    };

    struct MockAprStudent(FixtureStudent);
    impl StudentLogitsProvider for MockAprStudent {
        fn vocab_size(&self) -> usize {
            self.0.vocab_size()
        }
        fn logits_for_batch(
            &mut self,
            input_ids: &[Vec<u32>],
        ) -> entrenar_common::Result<Vec<Vec<f32>>> {
            self.0.logits_for_batch(input_ids)
        }
        fn apply_kd_gradient(&mut self, gradient: &[Vec<f32>]) -> entrenar_common::Result<()> {
            self.0.apply_kd_gradient(gradient)
        }
        fn save_checkpoint(&mut self, path: &Path) -> entrenar_common::Result<()> {
            std::fs::write(path, b"APR\0trained-weights").map_err(|e| {
                entrenar_common::EntrenarError::Io {
                    context: format!("write {}", path.display()),
                    source: e,
                }
            })
        }
    }

    let dir = tempfile::tempdir().expect("tempdir");
    let teacher = dir.path().join("teacher.apr");
    let student = dir.path().join("student.apr");
    std::fs::write(&teacher, b"APR\0teacher").expect("write teacher");
    std::fs::write(&student, b"APR\0student").expect("write student");
    let out_dir = dir.path().join("distilled");

    let mut cfg = DistillConfig::minimal(
        teacher.to_str().expect("utf8"),
        student.to_str().expect("utf8"),
    );
    cfg.output.dir = out_dir.clone();
    cfg.training.epochs = 1;
    cfg.training.batch_size = 4;

    let mut pipeline = Pipeline::new(&cfg)
        .with_max_steps(None)
        .with_batch_source(Box::new(SyntheticBatchSource::new(8)))
        .with_teacher(Box::new(FixtureTeacher::new(8)))
        .with_student(Box::new(MockAprStudent(FixtureStudent::new(8, 0.0, 0.1))));
    let result = pipeline.execute().expect("pipeline execute");
    // Unmodified Pipeline::export wrote an empty model.safetensors and returned it.
    assert_eq!(result.output_path, out_dir.join("model.safetensors"));

    let resolved = finalize_cuda_output(&out_dir, &result.output_path).expect("finalize");
    assert_eq!(resolved, out_dir.join("model.apr"));
    assert!(!out_dir.join("model.safetensors").exists());
    assert_eq!(
        std::fs::read(&resolved).expect("read model.apr"),
        b"APR\0trained-weights"
    );
    assert!(out_dir.join("distillation_metadata.json").exists());
}
