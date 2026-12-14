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
fn bogus_and_empty_target_modules_are_refused_by_name() {
    let err = |s: &str| {
        cli_target_modules_or(Some(s))
            .expect_err("must refuse")
            .to_string()
    };
    for bad in ["bogus_proj", "embed_tokens", "lm_head"] {
        assert!(err(bad).contains(bad), "must name {bad}: {}", err(bad));
        let combo = format!("q_proj,{bad}");
        assert!(
            err(&combo).contains(bad),
            "must name {bad}: {}",
            err(&combo)
        );
    }
    for empty in ["", "   "] {
        assert!(err(empty).contains("empty"), "{empty:?}");
    }
}

#[test]
fn all_linear_and_subsets_are_accepted_in_canonical_order() {
    assert_eq!(
        cli_target_modules_or(Some("all-linear")).expect("all-linear"),
        LoraModule::ALL.to_vec()
    );
    assert_eq!(
        cli_target_modules_or(Some("ALL_LINEAR")).expect("ALL_LINEAR"),
        LoraModule::ALL.to_vec()
    );
    assert_eq!(
        cli_target_modules_or(Some("down_proj, q_proj, k_proj, gate_proj")).expect("subset"),
        vec![
            LoraModule::QProj,
            LoraModule::KProj,
            LoraModule::GateProj,
            LoraModule::DownProj,
        ]
    );
}

#[test]
fn run_refuses_bad_targets_and_plans_all_linear_before_model_load() {
    let missing = Path::new("/nonexistent/8634-c2-model.apr");
    for (raw, name) in [
        ("bogus_proj", "bogus_proj"),
        ("embed_tokens", "embed_tokens"),
        ("lm_head", "lm_head"),
        ("", "empty"),
    ] {
        let msg = run_tm(Some(missing), None, false, Some(raw))
            .expect_err("bad target must refuse")
            .to_string();
        assert!(
            msg.contains(name) && !msg.contains("Cannot read model"),
            "{raw:?}: {msg}"
        );
    }
    run_tm(None, Some("1B"), true, Some("all-linear")).expect("plan all-linear");
    run_tm(None, Some("1B"), true, Some("q_proj,k_proj,v_proj,o_proj")).expect("plan attn");
}

#[test]
fn wgpu_route_refuses_every_target_set_but_q_and_v_before_any_work() {
    assert_eq!(wgpu_target_refusal(&LoraModule::default_targets()), None);
    let msg = wgpu_target_refusal(&LoraModule::ALL).expect("all-linear must be refused on WGPU");
    assert!(
        msg.contains("q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")
            && msg.contains("q_proj,v_proj")
            && msg.contains("--gpu-backend cpu"),
        "{msg}"
    );
    assert!(wgpu_target_refusal(&[LoraModule::QProj]).is_some());
    assert!(wgpu_target_refusal(&[])
        .expect("empty refused")
        .contains("(none)"));
}

#[test]
fn valid_target_modules_populates_instruct_config_and_plans() {
    let targets = cli_target_modules_or(Some("all-linear")).expect("all-linear");
    let opt = resolve_run_config(1_000_000_000, 16.0, FinetuneMethod::LoRA, Some(8)).expect("plan");
    let cfg = build_instruct_config(&opt, 1e-4, 1, None, targets.clone());
    assert_eq!(cfg.lora_target_modules.len(), 7);
    assert_eq!(cfg.lora_target_modules, targets);
    run_tm(None, Some("1B"), true, Some("q_proj,v_proj")).expect("plan qv");
    run_tm(None, Some("1B"), true, None).expect("plan default");
}
