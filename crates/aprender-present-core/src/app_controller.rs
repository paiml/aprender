//! Canonical `AppController` IR for `TRAIN-VISUALIZE-UNIFY-001` (`TVU-01`, `#8662`).

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

/// Typed parameter value accepted by an [`AppController`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", content = "value", rename_all = "snake_case")]
pub enum ParamValue {
    Bool(bool),
    Int(i64),
    Float(f64),
    Text(String),
    Enum(String),
}

impl ParamValue {
    #[must_use]
    pub const fn kind(&self) -> ParamKind {
        match self {
            Self::Bool(_) => ParamKind::Bool,
            Self::Int(_) => ParamKind::Int,
            Self::Float(_) => ParamKind::Float,
            Self::Text(_) => ParamKind::Text,
            Self::Enum(_) => ParamKind::Enum,
        }
    }

    pub fn validate_finite(&self, key: &str) -> Result<(), AppControllerError> {
        if matches!(self, Self::Float(v) if !v.is_finite()) {
            return Err(AppControllerError::NonFiniteValue { key: key.into() });
        }
        Ok(())
    }
}

/// Kind tag for a declared parameter in [`AppSchema`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ParamKind {
    Bool,
    Int,
    Float,
    Text,
    Enum,
}

/// Schema specification for a single parameter.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ParamSpec {
    pub key: String,
    pub kind: ParamKind,
    pub default: ParamValue,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max: Option<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub choices: Vec<String>,
}

/// Declarative schema of an [`AppController`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AppSchema {
    pub name: String,
    pub version: String,
    pub params: Vec<ParamSpec>,
}

impl AppSchema {
    pub fn validate(&self) -> Result<(), AppControllerError> {
        if self.name.trim().is_empty() || self.version.trim().is_empty() {
            return Err(AppControllerError::InvalidSchema(
                "empty app name/version".into(),
            ));
        }
        let mut seen = BTreeSet::new();
        for p in &self.params {
            if p.key.trim().is_empty() || !seen.insert(p.key.as_str()) {
                return Err(AppControllerError::InvalidSchema(format!(
                    "bad key '{}'",
                    p.key
                )));
            }
            validate_value_against_spec(p, &p.default)?;
        }
        Ok(())
    }

    #[must_use]
    pub fn spec(&self, key: &str) -> Option<&ParamSpec> {
        self.params.iter().find(|p| p.key == key)
    }

    pub fn default_params(&self) -> Result<BTreeMap<String, ParamValue>, AppControllerError> {
        self.validate()?;
        Ok(self
            .params
            .iter()
            .map(|p| (p.key.clone(), p.default.clone()))
            .collect())
    }
}

/// Validates `value` against `spec` (kind, finiteness, bounds, enum choices).
pub fn validate_value_against_spec(
    spec: &ParamSpec,
    value: &ParamValue,
) -> Result<(), AppControllerError> {
    if value.kind() != spec.kind {
        return Err(AppControllerError::TypeMismatch {
            key: spec.key.clone(),
            expected: spec.kind,
            got: value.kind(),
        });
    }
    value.validate_finite(&spec.key)?;
    if let (Some(lo), Some(hi)) = (spec.min, spec.max) {
        if !lo.is_finite() || !hi.is_finite() || lo > hi {
            return Err(AppControllerError::InvalidSchema(format!(
                "bounds [{lo}, {hi}]"
            )));
        }
    }
    match value {
        ParamValue::Int(v) => check_int_bounds(&spec.key, *v, spec.min, spec.max)?,
        ParamValue::Float(v) => check_bounds(&spec.key, *v, spec.min, spec.max)?,
        ParamValue::Enum(s) if !spec.choices.iter().any(|c| c == s) => {
            return Err(AppControllerError::OutOfRange {
                key: spec.key.clone(),
                detail: format!("choice '{s}'"),
            });
        }
        ParamValue::Bool(_) | ParamValue::Text(_) | ParamValue::Enum(_) => {}
    }
    Ok(())
}

fn check_int_bounds(
    key: &str,
    v: i64,
    min: Option<f64>,
    max: Option<f64>,
) -> Result<(), AppControllerError> {
    const I64_MIN_F64: f64 = -9_223_372_036_854_775_808.0; // -2^63 (exact)
    const I64_MAX_PLUS1_F64: f64 = 9_223_372_036_854_775_808.0; // +2^63 (exact)
    if let Some(lo) = min {
        if !lo.is_finite() || lo >= I64_MAX_PLUS1_F64 || (lo > I64_MIN_F64 && v < lo.ceil() as i64)
        {
            return Err(AppControllerError::OutOfRange {
                key: key.into(),
                detail: format!("{v} < min"),
            });
        }
    }
    if let Some(hi) = max {
        if !hi.is_finite() || hi < I64_MIN_F64 || (hi < I64_MAX_PLUS1_F64 && v > hi.floor() as i64)
        {
            return Err(AppControllerError::OutOfRange {
                key: key.into(),
                detail: format!("{v} > max"),
            });
        }
    }
    Ok(())
}

fn check_bounds(
    key: &str,
    v: f64,
    min: Option<f64>,
    max: Option<f64>,
) -> Result<(), AppControllerError> {
    if min.is_some_and(|lo| !lo.is_finite() || v < lo) {
        return Err(AppControllerError::OutOfRange {
            key: key.into(),
            detail: format!("{v} < min"),
        });
    }
    if max.is_some_and(|hi| !hi.is_finite() || v > hi) {
        return Err(AppControllerError::OutOfRange {
            key: key.into(),
            detail: format!("{v} > max"),
        });
    }
    Ok(())
}

/// Errors produced by [`AppController`] validation or execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AppControllerError {
    InvalidSchema(String),
    UnknownParam(String),
    TypeMismatch {
        key: String,
        expected: ParamKind,
        got: ParamKind,
    },
    NonFiniteValue {
        key: String,
    },
    OutOfRange {
        key: String,
        detail: String,
    },
}

impl fmt::Display for AppControllerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSchema(msg) => write!(f, "invalid app schema: {msg}"),
            Self::UnknownParam(k) => write!(f, "unknown parameter: '{k}'"),
            Self::TypeMismatch { key, expected, got } => {
                write!(f, "param '{key}': expected {expected:?}, got {got:?}")
            }
            Self::NonFiniteValue { key } => write!(f, "param '{key}': non-finite float refused"),
            Self::OutOfRange { key, detail } => write!(f, "param '{key}' out of range: {detail}"),
        }
    }
}

impl std::error::Error for AppControllerError {}

pub use crate::app_controller_hash::{compute_state_hash, AppController, AppFrame};
