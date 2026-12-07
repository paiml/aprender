//! Comprehensive edge-case and branch coverage tests for `aprender-simulate-yaml`.

use simular_yaml::{
    apply_url_params, decode_base64, emit_rdf_nt, encode_base64, encode_url_params,
    evaluate_parameter_contracts, repair_parameters, AprMlp, AxisLock, BodyShape, BodySpec,
    CollisionMode, CompiledExpr, ContractKind, ContractMode, ContractSpec, EventSpec,
    InputNormSpec, IntegratorMethod, MlpLayer, ParameterSpec, PresetSpec, RepairRule, SimEngine,
    SimManifest, SimYamlError, Value, WallResponse, WallSide, WallSpec,
};
use std::collections::BTreeMap;

const STAGED_ROCKET_YAML: &str = include_str!("../examples/staged-rocket.sim.yaml");
const PONG_ARENA_YAML: &str = include_str!("../examples/pong-arena.game.yaml");

#[test]
fn rdf_escapes_all_special_characters() {
    let mut m = SimManifest::from_yaml_str(STAGED_ROCKET_YAML).expect("valid");
    m.title = "Line1\nLine2\r\t\"quoted\"\\slash".to_string();
    let nt = emit_rdf_nt(&m);
    assert!(nt.contains("\\n"));
    assert!(nt.contains("\\r"));
    assert!(nt.contains("\\t"));
    assert!(nt.contains("\\\"quoted\\\""));
    assert!(nt.contains("\\\\slash"));
}

#[test]
fn base64_and_apr_mlp_error_branches() {
    // 1-byte and 2-byte padding roundtrips + whitespace skipping
    for raw in [b"a".as_slice(), b"ab".as_slice(), b"abc".as_slice()] {
        let enc = encode_base64(raw);
        let with_ws = format!("  {enc}\n ");
        assert_eq!(decode_base64(&with_ws).expect("decode"), raw);
    }

    // Invalid base64 inputs
    assert!(matches!(
        decode_base64("AA=A"),
        Err(SimYamlError::InvalidBase64(_))
    ));
    assert!(matches!(
        decode_base64("ABC"),
        Err(SimYamlError::InvalidBase64(_))
    ));
    assert!(matches!(
        decode_base64("AB@D"),
        Err(SimYamlError::InvalidBase64(_))
    ));
    assert!(matches!(
        decode_base64("A==="),
        Err(SimYamlError::InvalidBase64(_))
    ));

    // Too short header
    assert!(matches!(
        AprMlp::from_bytes(&[0u8; 8], None),
        Err(SimYamlError::InvalidAprModel(_))
    ));
}

#[test]
fn apr_mlp_header_and_weight_error_branches() {
    // Bad magic / version
    let mut bad_magic = [0u8; 16];
    bad_magic[0..4].copy_from_slice(b"NOPE");
    assert!(matches!(
        AprMlp::from_bytes(&bad_magic, None),
        Err(SimYamlError::InvalidAprModel(_))
    ));

    // Invalid layer count (0 and 9)
    for lc in [0u16, 9u16] {
        let mut buf = Vec::from(*b"APRN");
        buf.extend_from_slice(&1u16.to_le_bytes());
        buf.extend_from_slice(&lc.to_le_bytes());
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&1u32.to_le_bytes());
        assert!(matches!(
            AprMlp::from_bytes(&buf, None),
            Err(SimYamlError::InvalidAprModel(_))
        ));
    }

    // Zero layer dim
    let mut zero_dim = Vec::from(*b"APRN");
    zero_dim.extend_from_slice(&1u16.to_le_bytes());
    zero_dim.extend_from_slice(&1u16.to_le_bytes());
    zero_dim.extend_from_slice(&1u32.to_le_bytes());
    zero_dim.extend_from_slice(&1u32.to_le_bytes());
    zero_dim.extend_from_slice(&0u32.to_le_bytes());
    zero_dim.extend_from_slice(&1u32.to_le_bytes());
    assert!(matches!(
        AprMlp::from_bytes(&zero_dim, None),
        Err(SimYamlError::InvalidAprModel(_))
    ));

    // Trailing bytes, dim mismatch, non-finite weight, forward dim mismatch
    let mlp = AprMlp {
        format_version: 1,
        input_dim: 2,
        output_dim: 1,
        layers: vec![MlpLayer {
            in_dim: 2,
            out_dim: 1,
            weights: vec![0.5, -0.5],
            biases: vec![0.0],
        }],
    };
    let mut trailing = mlp.to_v1_bytes();
    trailing.push(0xFF);
    assert!(matches!(
        AprMlp::from_bytes(&trailing, None),
        Err(SimYamlError::InvalidAprModel(_))
    ));

    let mut wrong_out = mlp.to_v1_bytes();
    wrong_out[12..16].copy_from_slice(&2u32.to_le_bytes());
    assert!(matches!(
        AprMlp::from_bytes(&wrong_out, None),
        Err(SimYamlError::InvalidAprModel(_))
    ));

    let mut wrong_in = mlp.to_v1_bytes();
    wrong_in[8..12].copy_from_slice(&3u32.to_le_bytes());
    assert!(matches!(
        AprMlp::from_bytes(&wrong_in, None),
        Err(SimYamlError::InvalidAprModel(_))
    ));

    let mut nan_w = mlp.to_v1_bytes();
    nan_w[24..28].copy_from_slice(&f32::NAN.to_le_bytes());
    assert!(matches!(
        AprMlp::from_bytes(&nan_w, None),
        Err(SimYamlError::NonFinite { .. })
    ));

    assert!(matches!(
        mlp.forward(&[1.0]),
        Err(SimYamlError::InvalidAprModel(_))
    ));
}

#[test]
fn expression_operators_builtins_and_error_paths() {
    let lookup = |sym: &str| -> Result<Value, SimYamlError> {
        match sym {
            "a" => Ok(Value::Num(2.0)),
            "flag" => Ok(Value::Bool(true)),
            _ => Err(SimYamlError::UnknownSymbol {
                symbol: sym.to_string(),
                expr: "test".to_string(),
            }),
        }
    };

    // Boolean operators & comparisons
    let expr = CompiledExpr::parse("false || true && (2 == 2) && (2 != 3) && (3 > 1) && (2 >= 2)")
        .expect("parse");
    assert!(expr.eval_bool(&lookup).expect("eval"));
    assert!(!CompiledExpr::parse("false && true")
        .expect("p")
        .eval_bool(&lookup)
        .expect("e"));
    assert!(CompiledExpr::parse("true || false")
        .expect("p")
        .eval_bool(&lookup)
        .expect("e"));
    assert!(!CompiledExpr::parse("false || false")
        .expect("p")
        .eval_bool(&lookup)
        .expect("e"));

    // All math builtins + branches
    let math = CompiledExpr::parse(
        "sin(0.5) + cos(0.5) + ln(2.0) + exp(0.0) + min(1.0, 2.0) + max(2.0, 1.0) + clamp(-1.0, 0.0, 5.0) + clamp(2.0, 0.0, 5.0) + if(false, 1.0, 3.0)",
    )
    .expect("math");
    assert!(math.eval_f64(&lookup).expect("eval").is_finite());

    // Contract detail on boolean & failing And
    let (ok, _, _, _) = CompiledExpr::parse("flag")
        .expect("p")
        .eval_contract_detail(&lookup)
        .expect("e");
    assert!(ok);
    let (ok2, _, _, res2) = CompiledExpr::parse("!flag")
        .expect("p")
        .eval_contract_detail(&lookup)
        .expect("e");
    assert!(!ok2 && res2 == 1.0);
    let (ok3, _, _, _) = CompiledExpr::parse("1 > 2 && flag")
        .expect("p")
        .eval_contract_detail(&lookup)
        .expect("e");
    assert!(!ok3);

    // Type mismatches
    assert!(matches!(
        CompiledExpr::parse("flag").expect("p").eval_f64(&lookup),
        Err(SimYamlError::ExprTypeMismatch { .. })
    ));
    assert!(matches!(
        CompiledExpr::parse("a").expect("p").eval_bool(&lookup),
        Err(SimYamlError::ExprTypeMismatch { .. })
    ));

    // Syntax / lex / arity errors
    for bad in [
        "1 2",
        "1.2.3",
        "1 $ 2",
        "(1 + 2",
        "1 +",
        "bogus(1)",
        "abs(1, 2)",
        "abs(1",
        "min(1)",
        "if(true, 1)",
    ] {
        assert!(
            CompiledExpr::parse(bad).is_err(),
            "expected error for `{bad}`"
        );
    }

    // Scientific notation with + exponent & leading dot
    let sci = CompiledExpr::parse(".5 + 1e+2").expect("sci");
    assert_eq!(sci.eval_f64(&lookup).expect("e"), 100.5);
}

#[test]
fn contracts_and_url_codec_edge_cases() {
    let mut rocket = SimManifest::from_yaml_str(STAGED_ROCKET_YAML).expect("valid");
    let defaults: BTreeMap<String, f64> = rocket
        .parameters
        .iter()
        .map(|(k, v)| (k.clone(), v.value))
        .collect();
    assert_eq!(encode_url_params(&rocket, &defaults), "");

    // Empty / trivial fragments
    assert_eq!(apply_url_params(&mut rocket, "").expect("empty"), 0);
    assert_eq!(apply_url_params(&mut rocket, "#").expect("hash"), 0);
    assert_eq!(apply_url_params(&mut rocket, "#p=").expect("p="), 0);
    assert_eq!(
        apply_url_params(&mut rocket, "p=mf_1=4000").expect("no hash"),
        1
    );
    assert_eq!(rocket.parameters["mf_1"].value, 4000.0);

    // Invalid URL fragments
    for bad in ["bad=1", "#p=noequals", "#p=mf_1=notanumber", "#p=mf_1=1.0"] {
        assert!(apply_url_params(&mut rocket, bad).is_err(), "bad `{bad}`");
    }

    // Strict parameter contract failure
    rocket.parameters.get_mut("mf_1").expect("mf_1").value = 15000.0;
    assert!(matches!(
        evaluate_parameter_contracts(&rocket, ContractMode::Strict),
        Err(SimYamlError::ContractFalsified { .. })
    ));
}

#[test]
fn manifest_validation_error_branches() {
    // Version, id, integrator
    let mut m = SimManifest::from_yaml_str(STAGED_ROCKET_YAML).expect("valid");
    m.sim_version = "2.0".to_string();
    assert!(matches!(
        m.validate(),
        Err(SimYamlError::UnsupportedVersion(_))
    ));

    let mut m = SimManifest::from_yaml_str(STAGED_ROCKET_YAML).expect("valid");
    m.id = "Bad_Id".to_string();
    assert!(matches!(
        m.validate(),
        Err(SimYamlError::InvalidField { .. })
    ));

    let mut m = SimManifest::from_yaml_str(STAGED_ROCKET_YAML).expect("valid");
    m.integrator.dt_ns = 0;
    assert!(matches!(
        m.validate(),
        Err(SimYamlError::InvalidField { .. })
    ));

    let mut m = SimManifest::from_yaml_str(STAGED_ROCKET_YAML).expect("valid");
    m.integrator.max_substeps = 0;
    assert!(matches!(
        m.validate(),
        Err(SimYamlError::InvalidField { .. })
    ));

    // Parameter bounds & non-finite
    let mut m = SimManifest::from_yaml_str(STAGED_ROCKET_YAML).expect("valid");
    m.parameters.get_mut("ve1").expect("ve1").min = 5000.0;
    assert!(matches!(
        m.validate(),
        Err(SimYamlError::InvalidField { .. })
    ));

    let mut m = SimManifest::from_yaml_str(STAGED_ROCKET_YAML).expect("valid");
    m.parameters.get_mut("ve1").expect("ve1").value = f64::NAN;
    assert!(matches!(m.validate(), Err(SimYamlError::NonFinite { .. })));

    // Preset errors
    let mut m = SimManifest::from_yaml_str(STAGED_ROCKET_YAML).expect("valid");
    assert!(m.apply_preset("nonexistent").is_err());
    m.presets.push(PresetSpec {
        id: "bad_p".to_string(),
        label: "Bad".to_string(),
        overrides: [("no_such_param".to_string(), 1.0)].into_iter().collect(),
    });
    assert!(m.validate().is_err());
    assert!(m.apply_preset("bad_p").is_err());

    let mut m = SimManifest::from_yaml_str(STAGED_ROCKET_YAML).expect("valid");
    m.presets.push(PresetSpec {
        id: "nan_p".to_string(),
        label: "NaN".to_string(),
        overrides: [("ve1".to_string(), f64::INFINITY)].into_iter().collect(),
    });
    assert!(m.validate().is_err());
    assert!(m.apply_preset("nan_p").is_err());

    // Simulation section errors
    let mut m = SimManifest::from_yaml_str(STAGED_ROCKET_YAML).expect("valid");
    m.state.clear();
    assert!(matches!(
        m.validate(),
        Err(SimYamlError::MissingSection { .. })
    ));
}

#[test]
fn manifest_simulation_and_contract_error_branches() {
    let mut m = SimManifest::from_yaml_str(STAGED_ROCKET_YAML).expect("valid");
    m.deriv.clear();
    assert!(matches!(
        m.validate(),
        Err(SimYamlError::MissingSection { .. })
    ));

    let mut m = SimManifest::from_yaml_str(STAGED_ROCKET_YAML).expect("valid");
    m.deriv.remove("y");
    assert!(matches!(
        m.validate(),
        Err(SimYamlError::InvalidField { .. })
    ));

    let mut m = SimManifest::from_yaml_str(STAGED_ROCKET_YAML).expect("valid");
    m.deriv.insert("extra_var".to_string(), "0.0".to_string());
    assert!(matches!(
        m.validate(),
        Err(SimYamlError::InvalidField { .. })
    ));

    let mut m = SimManifest::from_yaml_str(STAGED_ROCKET_YAML).expect("valid");
    m.events[0]
        .assign
        .insert("ghost".to_string(), "0.0".to_string());
    assert!(matches!(
        m.validate(),
        Err(SimYamlError::InvalidField { .. })
    ));

    let mut m = SimManifest::from_yaml_str(STAGED_ROCKET_YAML).expect("valid");
    m.bodies.push(BodySpec {
        id: "b".to_string(),
        shape: BodyShape::Circle,
        radius: Some(0.1),
        size: None,
        pos: [0.0, 0.0],
        vel: None,
        axis_lock: None,
    });
    assert!(matches!(
        m.validate(),
        Err(SimYamlError::UnexpectedSection { .. })
    ));

    // Contract errors
    let mut m = SimManifest::from_yaml_str(STAGED_ROCKET_YAML).expect("valid");
    m.contracts.clear();
    assert!(matches!(
        m.validate(),
        Err(SimYamlError::MissingSection { .. })
    ));

    let mut m = SimManifest::from_yaml_str(STAGED_ROCKET_YAML).expect("valid");
    let dup = m.contracts[0].clone();
    m.contracts.push(dup);
    assert!(matches!(
        m.validate(),
        Err(SimYamlError::InvalidField { .. })
    ));

    let mut m = SimManifest::from_yaml_str(STAGED_ROCKET_YAML).expect("valid");
    m.contracts[0].repair = Some(RepairRule {
        param: "missing_param".to_string(),
        clamp_expr: "1.0".to_string(),
    });
    assert!(matches!(
        m.validate(),
        Err(SimYamlError::InvalidField { .. })
    ));
}

#[test]
fn game_manifest_validation_error_branches() {
    let mut g = SimManifest::from_yaml_str(PONG_ARENA_YAML).expect("valid");
    g.derived.insert("d".to_string(), "1.0".to_string());
    assert!(matches!(
        g.validate(),
        Err(SimYamlError::UnexpectedSection { .. })
    ));

    let mut g = SimManifest::from_yaml_str(PONG_ARENA_YAML).expect("valid");
    g.arena = None;
    assert!(matches!(
        g.validate(),
        Err(SimYamlError::MissingSection { .. })
    ));

    let mut g = SimManifest::from_yaml_str(PONG_ARENA_YAML).expect("valid");
    g.arena.as_mut().expect("a").dimensions = 4;
    assert!(matches!(
        g.validate(),
        Err(SimYamlError::InvalidField { .. })
    ));

    let mut g = SimManifest::from_yaml_str(PONG_ARENA_YAML).expect("valid");
    g.arena.as_mut().expect("a").bounds = [1.0, 0.0, 0.0, 1.0];
    assert!(matches!(
        g.validate(),
        Err(SimYamlError::InvalidField { .. })
    ));

    let mut g = SimManifest::from_yaml_str(PONG_ARENA_YAML).expect("valid");
    g.bodies.clear();
    assert!(matches!(
        g.validate(),
        Err(SimYamlError::MissingSection { .. })
    ));

    let mut g = SimManifest::from_yaml_str(PONG_ARENA_YAML).expect("valid");
    let dup_body = g.bodies[0].clone();
    g.bodies.push(dup_body);
    assert!(matches!(
        g.validate(),
        Err(SimYamlError::InvalidField { .. })
    ));

    let mut g = SimManifest::from_yaml_str(PONG_ARENA_YAML).expect("valid");
    g.bodies[0].radius = Some(-1.0);
    assert!(matches!(
        g.validate(),
        Err(SimYamlError::InvalidField { .. })
    ));

    let mut g = SimManifest::from_yaml_str(PONG_ARENA_YAML).expect("valid");
    g.bodies[1].size = Some([0.0, 0.1]);
    assert!(matches!(
        g.validate(),
        Err(SimYamlError::InvalidField { .. })
    ));
}

#[test]
fn game_manifest_ai_and_collision_error_branches() {
    let mut g = SimManifest::from_yaml_str(PONG_ARENA_YAML).expect("valid");
    g.collisions[0].pair[1] = "no_body".to_string();
    assert!(matches!(
        g.validate(),
        Err(SimYamlError::InvalidField { .. })
    ));

    let mut g = SimManifest::from_yaml_str(PONG_ARENA_YAML).expect("valid");
    g.controls[0].target = "no_body".to_string();
    assert!(matches!(
        g.validate(),
        Err(SimYamlError::InvalidField { .. })
    ));

    let mut g = SimManifest::from_yaml_str(PONG_ARENA_YAML).expect("valid");
    g.ai_brain.as_mut().expect("ai").target = "no_body".to_string();
    assert!(matches!(
        g.validate(),
        Err(SimYamlError::InvalidField { .. })
    ));

    let mut g = SimManifest::from_yaml_str(PONG_ARENA_YAML).expect("valid");
    g.ai_brain
        .as_mut()
        .expect("ai")
        .inputs
        .push("bogus.sym".to_string());
    assert!(matches!(
        g.validate(),
        Err(SimYamlError::UnknownSymbol { .. })
    ));

    let mut g = SimManifest::from_yaml_str(PONG_ARENA_YAML).expect("valid");
    g.ai_brain.as_mut().expect("ai").input_norm = Some(InputNormSpec {
        mean: vec![0.0],
        std: vec![1.0],
    });
    assert!(matches!(
        g.validate(),
        Err(SimYamlError::InvalidField { .. })
    ));

    let mut g = SimManifest::from_yaml_str(PONG_ARENA_YAML).expect("valid");
    g.ai_brain
        .as_mut()
        .expect("ai")
        .input_norm
        .as_mut()
        .expect("n")
        .std[0] = 0.0;
    assert!(matches!(
        g.validate(),
        Err(SimYamlError::InvalidField { .. })
    ));

    let mut g = SimManifest::from_yaml_str(PONG_ARENA_YAML).expect("valid");
    g.ai_brain.as_mut().expect("ai").outputs = vec!["paddle_right.vz_cmd".to_string()];
    assert!(matches!(
        g.validate(),
        Err(SimYamlError::InvalidField { .. })
    ));
}

#[test]
fn engine_simulation_and_game_edge_branches() {
    // 1. Simulation with exact_event_clamping = false + event without guard_expr + t/step symbols
    let mut sim = SimManifest::from_yaml_str(STAGED_ROCKET_YAML).expect("valid");
    sim.integrator.exact_event_clamping = false;
    sim.events.push(EventSpec {
        id: "step_check".to_string(),
        when: "t >= 0.05 && step >= 1".to_string(),
        guard_expr: None,
        assign: [("burning".to_string(), "burning".to_string())]
            .into_iter()
            .collect(),
    });
    let mut eng = SimEngine::new(sim, ContractMode::Studio).expect("init");
    eng.run_steps(5).expect("steps");

    // 2. Cyclic derived dependency rejected in SimEngine::new
    let mut cyc = SimManifest::from_yaml_str(STAGED_ROCKET_YAML).expect("valid");
    cyc.derived
        .insert("a_cyc".to_string(), "b_cyc + 1.0".to_string());
    cyc.derived
        .insert("b_cyc".to_string(), "a_cyc + 1.0".to_string());
    assert!(matches!(
        SimEngine::new(cyc, ContractMode::Studio),
        Err(SimYamlError::InvalidField { .. })
    ));

    // 3. Game with elastic left/right walls, goal scoring, initial overlap, vx_cmd AI, and Strict falsification
    let mut g = SimManifest::from_yaml_str(PONG_ARENA_YAML).expect("valid");
    // Place ball overlapping left paddle -> exercises t_enter < 0 initial-overlap pushout
    g.bodies[0].pos = [0.05, 0.3];
    g.bodies[0].vel = Some(["-ball_speed".to_string(), "0.0".to_string()]);
    // Make left/right walls elastic to exercise WallSide::Left / WallSide::Right elastic bounce
    g.arena.as_mut().expect("a").walls = vec![
        WallSpec {
            side: WallSide::Top,
            response: WallResponse::Elastic,
            restitution: Some(1.0),
            award_score: None,
            reset_entity: None,
        },
        WallSpec {
            side: WallSide::Bottom,
            response: WallResponse::Elastic,
            restitution: Some(1.0),
            award_score: None,
            reset_entity: None,
        },
        WallSpec {
            side: WallSide::Left,
            response: WallResponse::Elastic,
            restitution: Some(1.0),
            award_score: None,
            reset_entity: None,
        },
        WallSpec {
            side: WallSide::Right,
            response: WallResponse::Elastic,
            restitution: Some(1.0),
            award_score: None,
            reset_entity: None,
        },
    ];
    g.bodies[2].axis_lock = Some(AxisLock::X);
    let brain = g.ai_brain.as_mut().expect("ai");
    brain.outputs = vec!["paddle_right.vx_cmd".to_string()];
    brain.input_norm = None;
    let mut g_eng = SimEngine::new(g, ContractMode::Studio).expect("init");
    g_eng.run_steps(40).expect("run elastic walls");

    // 4. Goal scoring path + score.<side> + t + step telemetry
    let mut goal_g = SimManifest::from_yaml_str(PONG_ARENA_YAML).expect("valid");
    goal_g.bodies[0].pos = [0.97, 0.05];
    goal_g.bodies[0].vel = Some(["ball_speed".to_string(), "0.0".to_string()]);
    goal_g.contracts.push(ContractSpec {
        id: "score_nonneg".to_string(),
        kind: ContractKind::RuntimeInvariant,
        expr: "score.left >= 0 && t >= 0 && step >= 0".to_string(),
        repair: None,
    });
    let mut goal_eng = SimEngine::new(goal_g, ContractMode::Strict).expect("init");
    goal_eng.run_steps(10).expect("goal step");
    assert!(goal_eng.scores().get("left").copied().unwrap_or(0) >= 1);

    // 5. Strict runtime contract falsification
    let mut strict_fail = SimManifest::from_yaml_str(PONG_ARENA_YAML).expect("valid");
    strict_fail.contracts.push(ContractSpec {
        id: "always_false".to_string(),
        kind: ContractKind::RuntimeInvariant,
        expr: "ball.speed < 0.0".to_string(),
        repair: None,
    });
    assert!(matches!(
        SimEngine::new(strict_fail, ContractMode::Strict),
        Err(SimYamlError::ContractFalsified { .. })
    ));

    // Keep unused imports clean
    let _ = (
        CollisionMode::PongElastic,
        IntegratorMethod::Rk4,
        ParameterSpec {
            value: 1.0,
            min: 0.0,
            max: 2.0,
            unit: "1".to_string(),
        },
    );
    let _ = repair_parameters;
}
