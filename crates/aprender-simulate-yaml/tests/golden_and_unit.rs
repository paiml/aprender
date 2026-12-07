//! Integration and falsification tests for `aprender-simulate-yaml`.

use simular_yaml::{
    apply_url_params, build_scene_frame, decode_base64, emit_rdf_nt, encode_base64,
    encode_url_params, evaluate_parameter_contracts, is_sim_yaml_v1, repair_parameters, sha256_hex,
    AprMlp, CompiledExpr, ContractBadge, ContractKind, ContractMode, ContractSpec, ContractStatus,
    MlpLayer, PlayerInput, RepairRule, SimEngine, SimManifest, SimYamlError, Value,
};
use std::collections::{BTreeMap, BTreeSet};

const STAGED_ROCKET_YAML: &str = include_str!("../examples/staged-rocket.sim.yaml");
const PONG_ARENA_YAML: &str = include_str!("../examples/pong-arena.game.yaml");

#[test]
fn staged_rocket_tsiolkovsky_invariant_holds_every_tick() {
    assert!(is_sim_yaml_v1(STAGED_ROCKET_YAML));
    let manifest = SimManifest::from_yaml_str(STAGED_ROCKET_YAML).expect("valid staged-rocket");
    let mut engine = SimEngine::new(manifest.clone(), ContractMode::Strict).expect("engine init");

    let mut max_residual = 0.0_f64;
    let mut reached_stage2 = false;
    let mut reached_burnout2 = false;

    for _ in 0..4500 {
        let tel = engine
            .step_once(PlayerInput::default())
            .expect("strict step must pass tsiolkovsky_step_invariant");
        assert!(tel.contracts.all_ok());
        let st = engine.state();
        let stage = st["stage"];
        let burning = st["burning"];
        let m = st["m"];
        let dv_ideal = st["dv_ideal"];
        let dv_expected = st["dv_expected"];
        let (ve_act, m0_act) = if stage < 1.5 {
            (
                manifest.parameters["ve1"].value,
                manifest.parameters["m0_1"].value,
            )
        } else {
            reached_stage2 = true;
            if burning < 0.5 {
                reached_burnout2 = true;
            }
            (
                manifest.parameters["ve2"].value,
                manifest.parameters["m0_2"].value,
            )
        };
        let analytical = dv_expected + ve_act * libm::log(m0_act / m);
        let res = libm::fabs(dv_ideal - analytical);
        if res > max_residual {
            max_residual = res;
        }
        assert!(
            res <= 1e-6 * ve_act.max(1.0),
            "tsiolkovsky residual {res} exceeded tolerance at step {}",
            tel.step
        );
    }

    assert!(reached_stage2, "rocket should stage to stage 2");
    assert!(reached_burnout2, "rocket should complete stage 2 burn");
    assert!(
        max_residual < 1e-6,
        "unexpectedly large residual: {max_residual:e}"
    );
    eprintln!(
        "MEASURED staged-rocket max tsiolkovsky_step_invariant residual = {max_residual:.3e}"
    );

    // Determinism check: identical trajectory SHA-256 across independent run
    let mut engine2 = SimEngine::new(manifest, ContractMode::Strict).expect("engine2 init");
    engine2.run_steps(4500).expect("run 4500 steps");
    assert_eq!(engine.trajectory_sha256(), engine2.trajectory_sha256());
    assert_eq!(engine.trajectory_sha256().len(), 64);
}

#[test]
fn staged_rocket_presets_pass_strict_invariants() {
    for preset in ["vacuum_tsiolkovsky", "single_stage_suborbital"] {
        let mut manifest =
            SimManifest::from_yaml_str(STAGED_ROCKET_YAML).expect("valid staged-rocket");
        manifest.apply_preset(preset).expect("apply preset");
        let mut engine = SimEngine::new(manifest, ContractMode::Strict).expect("init preset");
        let tel = engine.run_steps(3000).expect("preset run must pass strict");
        assert!(tel.contracts.all_ok(), "preset `{preset}` falsified");
        let frame = build_scene_frame(&engine);
        assert_eq!(frame.contract_badge, ContractBadge::Ok);
        assert!(!frame.primitives.is_empty());
    }
}

#[test]
fn pong_arena_zero_tunneling_and_apr_mlp_verified() {
    let manifest = SimManifest::from_yaml_str(PONG_ARENA_YAML).expect("valid pong-arena");
    let mut engine = SimEngine::new(manifest.clone(), ContractMode::Strict).expect("game init");

    let initial_ai_y = engine.bodies()[2].pos[1];
    let mut ai_moved = false;

    for tick in 0..600 {
        let vertical = if (tick / 60) % 2 == 0 { 0.5 } else { -0.5 };
        let tel = engine
            .step_once(PlayerInput {
                vertical,
                pointer_y: None,
            })
            .expect("pong strict tick must pass speed_bounded_no_tunnel");
        assert!(tel.contracts.all_ok());
        assert!(!engine.tunneled());
        if libm::fabs(engine.bodies()[2].pos[1] - initial_ai_y) > 1e-3 {
            ai_moved = true;
        }
    }
    assert!(ai_moved, "APR MLP AI brain should move paddle_right");

    // Determinism check
    let mut engine2 = SimEngine::new(manifest, ContractMode::Strict).expect("game2 init");
    for tick in 0..600 {
        let vertical = if (tick / 60) % 2 == 0 { 0.5 } else { -0.5 };
        engine2
            .step_once(PlayerInput {
                vertical,
                pointer_y: None,
            })
            .expect("tick");
    }
    assert_eq!(engine.trajectory_sha256(), engine2.trajectory_sha256());

    let frame = build_scene_frame(&engine);
    assert_eq!(frame.contract_badge, ContractBadge::Ok);
    assert_eq!(frame.primitives.len(), 3);
}

#[test]
fn apr_mlp_sha256_mismatch_and_xor_validation() {
    let mut manifest = SimManifest::from_yaml_str(PONG_ARENA_YAML).expect("valid pong-arena");
    if let Some(brain) = manifest.ai_brain.as_mut() {
        brain.sha256 = Some("0".repeat(64));
    }
    let err = manifest.validate().expect_err("tampered sha256 must fail");
    assert!(matches!(err, SimYamlError::Sha256Mismatch { .. }));

    // Both weights_b64 and model_path set -> XOR violation
    let mut both = SimManifest::from_yaml_str(PONG_ARENA_YAML).expect("valid pong-arena");
    if let Some(brain) = both.ai_brain.as_mut() {
        brain.model_path = Some("models/pong_ai.apr".to_string());
    }
    let err = both
        .validate()
        .expect_err("both weights_b64 and model_path must fail");
    assert!(matches!(err, SimYamlError::InvalidField { .. }));

    // Neither set -> XOR violation
    let mut neither = SimManifest::from_yaml_str(PONG_ARENA_YAML).expect("valid pong-arena");
    if let Some(brain) = neither.ai_brain.as_mut() {
        brain.weights_b64 = None;
    }
    let err = neither
        .validate()
        .expect_err("neither weights_b64 nor model_path must fail");
    assert!(matches!(err, SimYamlError::InvalidField { .. }));
}

#[test]
fn ok_falsified_repair_ok_roundtrip_and_url_codec() {
    // 1. Staged rocket: break mf_1 > m0_1 -> Studio reports FALSIFIED -> repair() -> OK
    let mut rocket = SimManifest::from_yaml_str(STAGED_ROCKET_YAML).expect("valid rocket");
    let defaults: BTreeMap<String, f64> = rocket
        .parameters
        .iter()
        .map(|(k, v)| (k.clone(), v.value))
        .collect();
    rocket.parameters.get_mut("mf_1").expect("mf_1").value = 12000.0;

    let report = evaluate_parameter_contracts(&rocket, ContractMode::Studio).expect("studio eval");
    assert!(!report.all_ok());
    assert!(matches!(
        report.first_falsified(),
        Some(ContractStatus::Falsified { id, .. }) if id == "stage1_mass_ratio"
    ));

    let outcome = repair_parameters(&mut rocket).expect("repair succeeds");
    assert!(outcome.passes <= 8);
    assert!(outcome.modified.contains_key("mf_1"));
    assert_eq!(rocket.parameters["mf_1"].value, 9000.0);

    let after = evaluate_parameter_contracts(&rocket, ContractMode::Strict).expect("strict ok");
    assert!(after.all_ok());

    // URL #p= codec roundtrip
    let hash = encode_url_params(&rocket, &defaults);
    assert_eq!(hash, "#p=mf_1=9000");

    let mut reloaded = SimManifest::from_yaml_str(STAGED_ROCKET_YAML).expect("reload");
    let count = apply_url_params(&mut reloaded, &hash).expect("apply url params");
    assert_eq!(count, 1);
    assert_eq!(reloaded.parameters["mf_1"].value, 9000.0);

    // Reject unknown and out-of-bounds URL params
    assert!(apply_url_params(&mut reloaded, "#p=unknown_param=1.0").is_err());
    assert!(apply_url_params(&mut reloaded, "#p=mf_1=999999.0").is_err());
    assert!(apply_url_params(&mut reloaded, "#p=mf_1=NaN").is_err());

    // 2. Pong arena: break restitution = 1.5 -> repair() clamps to 1.0 -> OK
    let mut pong = SimManifest::from_yaml_str(PONG_ARENA_YAML).expect("valid pong");
    pong.parameters.get_mut("restitution").expect("rest").value = 1.5;
    let outcome = repair_parameters(&mut pong).expect("pong repair");
    assert!(outcome.modified.contains_key("restitution"));
    assert_eq!(pong.parameters["restitution"].value, 1.0);
}

#[test]
fn cyclic_repair_dag_is_rejected() {
    let mut manifest = SimManifest::from_yaml_str(STAGED_ROCKET_YAML).expect("valid rocket");
    manifest.contracts.push(ContractSpec {
        id: "cycle_back".to_string(),
        kind: ContractKind::ParameterInvariant,
        expr: "m0_1 >= mf_1".to_string(),
        repair: Some(RepairRule {
            param: "m0_1".to_string(),
            clamp_expr: "max(m0_1, mf_1 * 1.1)".to_string(),
        }),
    });
    let err = manifest
        .validate()
        .expect_err("cyclic repair graph must fail");
    assert!(matches!(err, SimYamlError::CyclicRepairGraph(_)));
}

#[test]
fn expression_dsl_bounds_and_builtins() {
    // Unknown symbol rejected
    let allowed: BTreeSet<String> = ["x".to_string()].into_iter().collect();
    assert!(matches!(
        CompiledExpr::parse_and_resolve("x + y", &allowed),
        Err(SimYamlError::UnknownSymbol { .. })
    ));

    // Depth > 16 rejected
    let deep = "((((((((((((((((((1))))))))))))))))))";
    assert!(matches!(
        CompiledExpr::parse(deep),
        Err(SimYamlError::ExprLimitExceeded { .. })
    ));

    // Nodes > 64 rejected
    let many = std::iter::repeat_n("1", 40).collect::<Vec<_>>().join(" + ");
    assert!(matches!(
        CompiledExpr::parse(&many),
        Err(SimYamlError::ExprLimitExceeded { .. })
    ));

    // -0.0 canonicalized to +0.0
    let expr = CompiledExpr::parse("-0.0").expect("parse");
    let v = expr.eval_f64(&|_| Ok(Value::Num(0.0))).expect("eval");
    assert!(v.is_sign_positive() && v == 0.0);

    // Division by zero rejected as NonFinite
    let div0 = CompiledExpr::parse("1.0 / 0.0").expect("parse");
    assert!(matches!(
        div0.eval_f64(&|_| Ok(Value::Num(0.0))),
        Err(SimYamlError::NonFinite { .. })
    ));

    // Builtins check
    let expr = CompiledExpr::parse(
        "abs(-3) + min(4, 2) + max(1, 5) + clamp(10, 0, 3) + hypot(3, 4) + sqrt(9) + if(true, 1, 0)",
    )
    .expect("parse builtins");
    let val = expr.eval_f64(&|_| Ok(Value::Num(0.0))).expect("eval");
    assert_eq!(val, 3.0 + 2.0 + 5.0 + 3.0 + 5.0 + 3.0 + 1.0);
}

#[test]
fn deny_unknown_fields_rejects_extra_keys() {
    let bad = format!("{STAGED_ROCKET_YAML}\nextra_bogus_field: 123\n");
    assert!(SimManifest::from_yaml_str(&bad).is_err());
}

#[test]
fn base64_and_apr_v1_roundtrip() {
    let mlp = AprMlp {
        format_version: 1,
        input_dim: 2,
        output_dim: 1,
        layers: vec![MlpLayer {
            in_dim: 2,
            out_dim: 1,
            weights: vec![0.5, -0.5],
            biases: vec![0.1],
        }],
    };
    let raw = mlp.to_v1_bytes();
    let b64 = encode_base64(&raw);
    let decoded = decode_base64(&b64).expect("decode");
    assert_eq!(decoded, raw);
    let sha = sha256_hex(&decoded);
    let parsed = AprMlp::from_bytes(&decoded, Some(&sha)).expect("parse");
    assert_eq!(parsed, mlp);
    let out = parsed.forward(&[1.0, 0.0]).expect("forward");
    assert_eq!(out.len(), 1);
    assert!(libm::fabs(out[0] - libm::tanh(0.6)) < 1e-7);
}

#[test]
fn emit_rdf_nt_has_zero_blank_nodes_and_expanded_iris() {
    let contract_path =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../contracts/sim-spec-v1.yaml");
    let contract_text = std::fs::read_to_string(&contract_path).expect("read sim-spec-v1.yaml");
    let shapes_only: String = contract_text
        .lines()
        .skip_while(|l| !l.starts_with("shapes:"))
        .take_while(|l| !l.starts_with("equations:"))
        .collect::<Vec<_>>()
        .join("\n");
    let shapes_tmp = std::env::temp_dir().join("sim-spec-v1-shapes-test.yaml");
    std::fs::write(&shapes_tmp, &shapes_only).expect("write temp shapes");

    for (name, yaml) in [
        ("staged-rocket", STAGED_ROCKET_YAML),
        ("pong-arena", PONG_ARENA_YAML),
    ] {
        let manifest = SimManifest::from_yaml_str(yaml).expect("valid yaml");
        let nt = emit_rdf_nt(&manifest);
        assert!(!nt.is_empty());
        assert!(
            !nt.contains("_:"),
            "N-Triples must contain zero blank nodes"
        );
        assert!(nt.contains("<https://paiml.com/sim#SimManifest>"));
        assert!(nt.contains("<https://paiml.com/sim#Integrator>"));
        assert!(nt.contains("<https://paiml.com/sim#Contract>"));

        let tmp = std::env::temp_dir().join(format!("sim-yaml-{name}.nt"));
        std::fs::write(&tmp, &nt).expect("write temp nt");
        let out = std::process::Command::new("pv")
            .args([
                "shape-validate",
                "--shapes",
                shapes_tmp.to_str().expect("utf8"),
                tmp.to_str().expect("utf8"),
            ])
            .output()
            .expect("pv binary must be available on PATH for SHACL validation");
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        eprintln!("pv shape-validate [{name}]: {}", stdout.trim());
        assert!(
            out.status.success(),
            "pv shape-validate failed for {name}:\nstdout: {stdout}\nstderr: {stderr}"
        );
        assert!(
            stdout.contains("conforms") && stdout.contains("0 violation(s)"),
            "unexpected pv shape-validate output for {name}: {stdout}"
        );
        let _ = std::fs::remove_file(&tmp);
    }
    let _ = std::fs::remove_file(&shapes_tmp);
}

#[test]
fn tunneling_falsification_flips_contract_to_falsified() {
    let mut manifest = SimManifest::from_yaml_str(PONG_ARENA_YAML).expect("valid pong");
    manifest.integrator.max_substeps = 1;
    let bs = manifest
        .parameters
        .get_mut("ball_speed")
        .expect("ball_speed");
    bs.max = 200.0;
    bs.value = 120.0;

    let mut engine = SimEngine::new(manifest, ContractMode::Studio).expect("studio init");
    let mut saw_tunneled = false;
    let mut saw_falsified = false;
    for _ in 0..30 {
        let tel = engine
            .step_once(PlayerInput::default())
            .expect("studio step");
        if engine.tunneled() {
            saw_tunneled = true;
        }
        if matches!(
            tel.contracts.first_falsified(),
            Some(ContractStatus::Falsified { id, .. }) if id == "speed_bounded_no_tunnel"
        ) {
            saw_falsified = true;
            let frame = build_scene_frame(&engine);
            assert_eq!(frame.contract_badge, ContractBadge::Falsified);
            break;
        }
    }
    assert!(
        saw_tunneled,
        "extreme velocity with max_substeps=1 must set tunneled=true"
    );
    assert!(
        saw_falsified,
        "speed_bounded_no_tunnel must flip to FALSIFIED"
    );
}

#[test]
fn crafted_oom_apr_header_returns_error_without_panicking() {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"APRN");
    buf.extend_from_slice(&1u16.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes());
    buf.extend_from_slice(&u32::MAX.to_le_bytes());
    buf.extend_from_slice(&1u32.to_le_bytes());
    buf.extend_from_slice(&u32::MAX.to_le_bytes());
    buf.extend_from_slice(&1u32.to_le_bytes());

    let err = AprMlp::from_bytes(&buf, None).expect_err("crafted OOM header must fail");
    assert!(matches!(err, SimYamlError::InvalidAprModel(_)));
}

#[test]
fn apr_v2_format_and_model_path_validation() {
    let mlp = AprMlp {
        format_version: 2,
        input_dim: 5,
        output_dim: 1,
        layers: vec![MlpLayer {
            in_dim: 5,
            out_dim: 1,
            weights: vec![0.0, 1.0, 0.0, 0.0, -1.0],
            biases: vec![0.0],
        }],
    };
    let mut v2_bytes = mlp.to_v1_bytes();
    v2_bytes[0..4].copy_from_slice(b"APR\0");
    v2_bytes[4..6].copy_from_slice(&2u16.to_le_bytes());
    let v2_sha = sha256_hex(&v2_bytes);
    let parsed_v2 = AprMlp::from_bytes(&v2_bytes, Some(&v2_sha)).expect("valid v2");
    assert_eq!(parsed_v2.format_version, 2);

    let model_file = std::env::temp_dir().join("sim-yaml-test-pong.apr");
    std::fs::write(&model_file, &v2_bytes).expect("write temp apr");

    // Valid model_path
    let mut manifest = SimManifest::from_yaml_str(PONG_ARENA_YAML).expect("valid pong");
    let brain = manifest.ai_brain.as_mut().expect("ai_brain");
    brain.weights_b64 = None;
    brain.model_path = Some(model_file.to_string_lossy().into_owned());
    brain.sha256 = Some(v2_sha);
    manifest
        .validate()
        .expect("valid model_path passes validate");
    let mut engine = SimEngine::new(manifest.clone(), ContractMode::Strict).expect("engine init");
    engine.run_steps(5).expect("step with model_path");

    // SHA mismatch on model_path
    let mut bad_sha = manifest.clone();
    bad_sha.ai_brain.as_mut().expect("ai").sha256 = Some("f".repeat(64));
    assert!(matches!(
        bad_sha.validate(),
        Err(SimYamlError::Sha256Mismatch { .. })
    ));

    // Missing model_path
    let mut missing = manifest;
    missing.ai_brain.as_mut().expect("ai").model_path =
        Some("/nonexistent/path/model.apr".to_string());
    assert!(matches!(missing.validate(), Err(SimYamlError::Io { .. })));

    let _ = std::fs::remove_file(&model_file);
}

#[test]
fn serialization_roundtrips_and_game_feature_matrix() {
    // YAML + JSON roundtrip
    let m1 = SimManifest::from_yaml_str(STAGED_ROCKET_YAML).expect("yaml");
    let json = m1.to_json_string().expect("to json");
    let m2 = SimManifest::from_json_str(&json).expect("from json");
    let yaml2 = m2.to_yaml_string().expect("to yaml");
    let m3 = SimManifest::from_yaml_str(&yaml2).expect("reparse yaml");
    assert_eq!(m1.id, m3.id);

    // Elastic collision, AxisLock::X, WallResponse::Goal, ProportionalTracker, pointer_y, Polyline3D
    let mut pong = SimManifest::from_yaml_str(PONG_ARENA_YAML).expect("valid pong");
    pong.collisions[0].mode = simular_yaml::CollisionMode::Elastic;
    pong.bodies[1].axis_lock = Some(simular_yaml::AxisLock::X);
    let brain = pong.ai_brain.as_mut().expect("ai");
    brain.kind = simular_yaml::AiBrainKind::ProportionalTracker;
    brain.weights_b64 = None;
    brain.sha256 = None;
    brain.outputs = vec!["paddle_right.vy_cmd".to_string()];

    let mut engine = SimEngine::new(pong, ContractMode::Studio).expect("init");
    for _ in 0..120 {
        engine
            .step_once(PlayerInput {
                vertical: 0.0,
                pointer_y: Some(0.45),
            })
            .expect("step");
    }

    let poly = simular_yaml::DrawPrimitive::Polyline3D {
        id: "trace".to_string(),
        points: vec![[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]],
        color: "#ffffff".to_string(),
    };
    let poly_json = serde_json::to_string(&poly).expect("serialize polyline");
    assert!(poly_json.contains("polyline3_d"));
}

#[test]
fn integrator_soundness_duplicate_repair_and_unrepairable() {
    // VelocityVerlet rejected on generic first-order ODE simulation
    let mut verlet = SimManifest::from_yaml_str(STAGED_ROCKET_YAML).expect("valid");
    verlet.integrator.method = simular_yaml::IntegratorMethod::VelocityVerlet;
    assert!(matches!(
        verlet.validate(),
        Err(SimYamlError::UnsupportedIntegrator { .. })
    ));

    // SymplecticEuler (midpoint) runs smoothly on simulation
    let mut mid = SimManifest::from_yaml_str(STAGED_ROCKET_YAML).expect("valid");
    mid.integrator.method = simular_yaml::IntegratorMethod::SymplecticEuler;
    let mut eng = SimEngine::new(mid, ContractMode::Studio).expect("init midpoint");
    eng.run_steps(20).expect("midpoint step");

    // Duplicate repair.param rejected
    let mut dup = SimManifest::from_yaml_str(STAGED_ROCKET_YAML).expect("valid");
    dup.contracts.push(ContractSpec {
        id: "dup_mf1".to_string(),
        kind: ContractKind::ParameterInvariant,
        expr: "mf_1 > 0.0".to_string(),
        repair: Some(RepairRule {
            param: "mf_1".to_string(),
            clamp_expr: "max(mf_1, 500.0)".to_string(),
        }),
    });
    assert!(matches!(
        dup.validate(),
        Err(SimYamlError::InvalidField { .. })
    ));

    // Unrepairable contract (no repair rule can satisfy impossible invariant)
    let mut unrep = SimManifest::from_yaml_str(PONG_ARENA_YAML).expect("valid");
    unrep.contracts.push(ContractSpec {
        id: "impossible".to_string(),
        kind: ContractKind::ParameterInvariant,
        expr: "ball_speed < 0.0".to_string(),
        repair: None,
    });
    assert!(matches!(
        repair_parameters(&mut unrep),
        Err(SimYamlError::Unrepairable(_))
    ));

    // Chained left-associative expression exceeding true AST height 16 rejected
    let chained = std::iter::repeat_n("1", 18).collect::<Vec<_>>().join(" + ");
    assert!(matches!(
        CompiledExpr::parse(&chained),
        Err(SimYamlError::ExprLimitExceeded { .. })
    ));
}
