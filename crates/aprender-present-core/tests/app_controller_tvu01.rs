//! F-TVU-001 falsification tests for `AppController`, `AppSchema`, `ParamValue`, and `state_hash`.

use presentar_core::app_controller::{
    compute_state_hash, validate_value_against_spec, AppController, AppControllerError, AppFrame,
    AppSchema, ParamKind, ParamSpec, ParamValue,
};
use std::collections::BTreeMap;

struct CounterApp {
    schema: AppSchema,
    params: BTreeMap<String, ParamValue>,
    tick: u64,
    metrics: BTreeMap<String, f64>,
}

impl CounterApp {
    fn new(schema: AppSchema) -> Result<Self, AppControllerError> {
        let params = schema.default_params()?;
        Ok(Self {
            schema,
            params,
            tick: 0,
            metrics: BTreeMap::new(),
        })
    }
}

impl AppController for CounterApp {
    fn schema(&self) -> &AppSchema {
        &self.schema
    }
    fn params(&self) -> &BTreeMap<String, ParamValue> {
        &self.params
    }
    fn set_param(&mut self, key: &str, value: ParamValue) -> Result<(), AppControllerError> {
        let spec = self
            .schema
            .spec(key)
            .ok_or_else(|| AppControllerError::UnknownParam(key.to_string()))?;
        validate_value_against_spec(spec, &value)?;
        self.params.insert(key.to_string(), value);
        Ok(())
    }
    fn step(&mut self) -> Result<AppFrame, AppControllerError> {
        self.tick += 1;
        let lr = match self.params.get("lr") {
            Some(ParamValue::Float(v)) => *v,
            _ => 0.0,
        };
        self.metrics
            .insert("loss".into(), 1.0 / (1.0 + lr * self.tick as f64));
        Ok(AppFrame {
            tick: self.tick,
            metrics: self.metrics.clone(),
            state_hash: self.state_hash(),
        })
    }
    fn state_hash(&self) -> String {
        compute_state_hash(
            &self.schema.name,
            &self.schema.version,
            self.tick,
            &self.params,
            &self.metrics,
        )
    }
}

fn sample_schema() -> AppSchema {
    AppSchema {
        name: "train-monitor".into(),
        version: "0.78.0".into(),
        params: vec![
            ParamSpec {
                key: "lr".into(),
                kind: ParamKind::Float,
                default: ParamValue::Float(1e-4),
                min: Some(1e-6),
                max: Some(1.0),
                choices: vec![],
            },
            ParamSpec {
                key: "mode".into(),
                kind: ParamKind::Enum,
                default: ParamValue::Enum("qlora".into()),
                min: None,
                max: None,
                choices: vec!["qlora".into(), "lora".into(), "full".into()],
            },
        ],
    }
}

#[test]
fn f_tvu_001_identical_sequences_yield_identical_blake3_state_hash() {
    let mut a = CounterApp::new(sample_schema()).expect("init a");
    let mut b = CounterApp::new(sample_schema()).expect("init b");
    a.set_param("lr", ParamValue::Float(2e-4)).expect("set lr");
    b.set_param("lr", ParamValue::Float(2e-4)).expect("set lr");
    let fa = a.step().expect("step a");
    let fb = b.step().expect("step b");
    assert_eq!(fa.state_hash, fb.state_hash);
    assert_eq!(fa.state_hash.len(), 64);

    // Changing any param must alter state_hash.
    b.set_param("mode", ParamValue::Enum("full".into()))
        .expect("set mode");
    assert_ne!(a.state_hash(), b.state_hash());
}

#[test]
fn refuses_nan_inf_unknown_param_out_of_range_and_duplicate_schema() {
    let mut app = CounterApp::new(sample_schema()).expect("init");
    assert!(matches!(
        app.set_param("lr", ParamValue::Float(f64::NAN)),
        Err(AppControllerError::NonFiniteValue { .. })
    ));
    assert!(matches!(
        app.set_param("lr", ParamValue::Float(f64::INFINITY)),
        Err(AppControllerError::NonFiniteValue { .. })
    ));
    assert!(matches!(
        app.set_param("lr", ParamValue::Float(5.0)),
        Err(AppControllerError::OutOfRange { .. })
    ));
    assert!(matches!(
        app.set_param("mode", ParamValue::Enum("invalid".into())),
        Err(AppControllerError::OutOfRange { .. })
    ));
    assert!(matches!(
        app.set_param("missing", ParamValue::Bool(true)),
        Err(AppControllerError::UnknownParam(_))
    ));
    assert!(matches!(
        app.set_param("lr", ParamValue::Int(1)),
        Err(AppControllerError::TypeMismatch { .. })
    ));

    let mut dup = sample_schema();
    dup.params.push(dup.params[0].clone());
    assert!(matches!(
        dup.validate(),
        Err(AppControllerError::InvalidSchema(_))
    ));
}

#[test]
fn signed_zero_normalizes_identically_in_state_hash() {
    let mut p_pos = BTreeMap::new();
    p_pos.insert("x".into(), ParamValue::Float(0.0));
    let mut p_neg = BTreeMap::new();
    p_neg.insert("x".into(), ParamValue::Float(-0.0));
    let m = BTreeMap::new();
    assert_eq!(
        compute_state_hash("a", "1", 0, &p_pos, &m),
        compute_state_hash("a", "1", 0, &p_neg, &m)
    );
}

#[test]
fn int_bounds_reject_large_i64_past_f64_mantissa_and_hash_forbids_key_collision() {
    let spec = ParamSpec {
        key: "big".into(),
        kind: ParamKind::Int,
        default: ParamValue::Int(0),
        min: Some(-9_007_199_254_740_992.0),
        max: Some(9_007_199_254_740_992.0),
        choices: vec![],
    };
    assert!(validate_value_against_spec(&spec, &ParamValue::Int(9_007_199_254_740_992)).is_ok());
    assert!(matches!(
        validate_value_against_spec(&spec, &ParamValue::Int(9_007_199_254_740_993)),
        Err(AppControllerError::OutOfRange { .. })
    ));
    assert!(matches!(
        validate_value_against_spec(&spec, &ParamValue::Int(-9_007_199_254_740_993)),
        Err(AppControllerError::OutOfRange { .. })
    ));

    let mut p1 = BTreeMap::new();
    p1.insert("a=b\0\x1epb".into(), ParamValue::Bool(false));
    let mut p2 = BTreeMap::new();
    p2.insert("a".into(), ParamValue::Bool(false));
    p2.insert("b".into(), ParamValue::Bool(false));
    let m = BTreeMap::new();
    assert_ne!(
        compute_state_hash("app", "1", 0, &p1, &m),
        compute_state_hash("app", "1", 0, &p2, &m)
    );
}
