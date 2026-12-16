//! Canonical BLAKE3 `state_hash`, `AppFrame`, and `AppController` trait (`TVU-01`, `#8662`).

use super::app_controller::{AppControllerError, AppSchema, ParamValue};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Deterministic frame snapshot emitted by [`AppController::step`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AppFrame {
    pub tick: u64,
    pub metrics: BTreeMap<String, f64>,
    pub state_hash: String,
}

/// Canonical BLAKE3 hex digest over `(schema_name, schema_version, tick, params, metrics)`.
#[must_use]
pub fn compute_state_hash(
    schema_name: &str,
    schema_version: &str,
    tick: u64,
    params: &BTreeMap<String, ParamValue>,
    metrics: &BTreeMap<String, f64>,
) -> String {
    let mut h = blake3::Hasher::new();
    h.update(b"tvu-state-v1\0");
    h.update(schema_name.as_bytes());
    h.update(b"\0");
    h.update(schema_version.as_bytes());
    h.update(b"\0");
    h.update(&tick.to_le_bytes());
    for (k, v) in params {
        h.update(b"\x1ep");
        h.update(k.as_bytes());
        h.update(b"=");
        match v {
            ParamValue::Bool(b) => {
                h.update(&[b'b', u8::from(*b)]);
            }
            ParamValue::Int(i) => {
                h.update(b"i");
                h.update(&i.to_le_bytes());
            }
            ParamValue::Float(f) => {
                let norm = if *f == 0.0 { 0.0_f64 } else { *f };
                h.update(b"f");
                h.update(&norm.to_bits().to_le_bytes());
            }
            ParamValue::Text(s) => {
                h.update(b"t");
                h.update(&(s.len() as u64).to_le_bytes());
                h.update(s.as_bytes());
            }
            ParamValue::Enum(s) => {
                h.update(b"e");
                h.update(&(s.len() as u64).to_le_bytes());
                h.update(s.as_bytes());
            }
        }
    }
    for (k, v) in metrics {
        let norm = if *v == 0.0 { 0.0_f64 } else { *v };
        h.update(b"\x1em");
        h.update(k.as_bytes());
        h.update(b"=");
        h.update(&norm.to_bits().to_le_bytes());
    }
    h.finalize().to_hex().to_string()
}

/// Canonical surface-agnostic application controller (`TVU-01`, `F-TVU-001`).
pub trait AppController {
    fn schema(&self) -> &AppSchema;
    fn params(&self) -> &BTreeMap<String, ParamValue>;
    fn set_param(&mut self, key: &str, value: ParamValue) -> Result<(), AppControllerError>;
    fn step(&mut self) -> Result<AppFrame, AppControllerError>;
    fn state_hash(&self) -> String;
}
