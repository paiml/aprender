//! F-TVU-001 dual-authoring parity tests: YAML-lowered vs pure-Rust `AppController`.

use presentar_core::app_controller::{
    AppController, AppControllerError, AppSchema, ParamKind, ParamSpec, ParamValue,
};
use presentar_yaml::app_lower::DeclarativeAppController;

#[test]
fn yaml_lowered_and_rust_builder_produce_identical_state_hash() {
    let yaml = r#"
name: qlora-live
version: "0.78.0"
params:
  - key: lr
    kind: float
    default:
      type: float
      value: 0.0002
    min: 0.000001
    max: 0.1
  - key: rank
    kind: int
    default:
      type: int
      value: 16
    min: 4
    max: 128
  - key: method
    kind: enum
    default:
      type: enum
      value: qlora
    choices: [qlora, lora, full]
"#;
    let mut from_yaml = DeclarativeAppController::from_yaml(yaml).expect("parse yaml");
    let schema = AppSchema {
        name: "qlora-live".into(),
        version: "0.78.0".into(),
        params: vec![
            ParamSpec {
                key: "lr".into(),
                kind: ParamKind::Float,
                default: ParamValue::Float(0.0002),
                min: Some(0.000001),
                max: Some(0.1),
                choices: vec![],
            },
            ParamSpec {
                key: "rank".into(),
                kind: ParamKind::Int,
                default: ParamValue::Int(16),
                min: Some(4.0),
                max: Some(128.0),
                choices: vec![],
            },
            ParamSpec {
                key: "method".into(),
                kind: ParamKind::Enum,
                default: ParamValue::Enum("qlora".into()),
                min: None,
                max: None,
                choices: vec!["qlora".into(), "lora".into(), "full".into()],
            },
        ],
    };
    let mut from_rust = DeclarativeAppController::from_schema(schema).expect("from schema");

    assert_eq!(from_yaml.state_hash(), from_rust.state_hash());
    from_yaml
        .set_param("rank", ParamValue::Int(32))
        .expect("yaml set");
    from_rust
        .set_param("rank", ParamValue::Int(32))
        .expect("rust set");
    from_yaml.record_metric("loss", 0.42).expect("yaml metric");
    from_rust.record_metric("loss", 0.42).expect("rust metric");

    let fy = from_yaml.step().expect("yaml step");
    let fr = from_rust.step().expect("rust step");
    assert_eq!(fy, fr);
}

#[test]
fn refuses_malformed_yaml_and_non_finite_metric() {
    assert!(matches!(
        DeclarativeAppController::from_yaml("name: ''\nversion: '1'\nparams: []\n"),
        Err(AppControllerError::InvalidSchema(_))
    ));
    let mut ctrl = DeclarativeAppController::from_yaml("name: demo\nversion: '1'\nparams: []\n")
        .expect("valid");
    assert!(matches!(
        ctrl.record_metric("loss", f64::NAN),
        Err(AppControllerError::NonFiniteValue { .. })
    ));
}
