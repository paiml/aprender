use super::*;
use entrenar::finetune::instruct_pipeline::LoraModule;

#[rustfmt::skip]
fn run_tm(mp: Option<&Path>, sz: Option<&str>, plan: bool, tm: Option<&str>) -> Result<()> {
    run(mp, "lora", Some(8), 16.0, plan, None, None, None, false, 1, Some(1e-4), sz,
        None, 2, "auto", false, None, false, None, "auto", None, None, None, None, 0,
        &[], None, true, false, 0, None, None, tm)
}

#[test]
fn absent_and_valid_target_modules_preserve_canonical_q_and_v() {
    let want = [LoraModule::QProj, LoraModule::VProj];
    assert_eq!(cli_target_modules_or(None).unwrap(), want);
    for raw in ["q_proj,v_proj", "v_proj,q_proj", " Q_PROJ , v_proj "] {
        assert_eq!(cli_target_modules_or(Some(raw)).unwrap(), want, "{raw}");
    }
}

#[test]
fn bogus_empty_and_unsupported_target_modules_are_refused() {
    let err = |s: &str| cli_target_modules_or(Some(s)).unwrap_err().to_string();
    assert!(err("q_proj,bogus_proj").contains("bogus_proj"));
    for empty in ["", "   "] {
        assert!(err(empty).contains("empty"), "{empty:?}");
    }
    for (raw, name) in [
        ("all-linear", "down_proj"),
        ("all_linear", "k_proj"),
        ("q_proj,k_proj", "k_proj"),
    ] {
        let msg = err(raw);
        assert!(
            msg.contains("not supported") && msg.contains(name),
            "{raw}: {msg}"
        );
    }
}

#[test]
fn run_refuses_bad_and_unsupported_targets_before_model_load() {
    let missing = Path::new("/nonexistent/8634-c2-model.apr");
    for (raw, name) in [
        ("bogus_proj", "bogus_proj"),
        ("", "empty"),
        ("all-linear", "down_proj"),
        ("q_proj,k_proj", "k_proj"),
    ] {
        let msg = run_tm(Some(missing), None, false, Some(raw))
            .unwrap_err()
            .to_string();
        assert!(
            msg.contains(name) && !msg.contains("Cannot read model"),
            "{raw:?}: {msg}"
        );
    }
}

#[test]
fn valid_target_modules_populates_instruct_config_and_plans() {
    let targets = cli_target_modules_or(Some("q_proj,v_proj")).unwrap();
    let opt = resolve_run_config(1_000_000_000, 16.0, FinetuneMethod::LoRA, Some(8)).unwrap();
    assert_eq!(
        build_instruct_config(&opt, 1e-4, 1, None, targets.clone()).lora_target_modules,
        targets
    );
    run_tm(None, Some("1B"), true, Some("q_proj,v_proj")).unwrap();
    run_tm(None, Some("1B"), true, None).unwrap();
}
