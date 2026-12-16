//! Declarative `app.yaml` lowering into canonical [`AppController`] (`TVU-02`, `#8662`).

use presentar_core::app_controller::{
    compute_state_hash, validate_value_against_spec, AppController, AppControllerError, AppFrame,
    AppSchema, ParamSpec, ParamValue,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Declarative YAML app definition lowered into an [`AppSchema`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AppYamlSpec {
    pub name: String,
    pub version: String,
    #[serde(default)]
    pub params: Vec<ParamSpec>,
}

/// Pure-Rust [`AppController`] lowered directly from an `app.yaml` document.
#[derive(Debug, Clone)]
pub struct DeclarativeAppController {
    schema: AppSchema,
    params: BTreeMap<String, ParamValue>,
    tick: u64,
    metrics: BTreeMap<String, f64>,
}

impl DeclarativeAppController {
    /// Parses `yaml_src` and validates it into a deterministic [`DeclarativeAppController`].
    pub fn from_yaml(yaml_src: &str) -> Result<Self, AppControllerError> {
        let parsed: AppYamlSpec = serde_saphyr::from_str(yaml_src)
            .map_err(|e| AppControllerError::InvalidSchema(format!("yaml parse error: {e}")))?;
        Self::from_schema(AppSchema {
            name: parsed.name,
            version: parsed.version,
            params: parsed.params,
        })
    }

    /// Constructs a controller directly from a typed [`AppSchema`] (dual-authoring parity).
    pub fn from_schema(schema: AppSchema) -> Result<Self, AppControllerError> {
        let params = schema.default_params()?;
        Ok(Self {
            schema,
            params,
            tick: 0,
            metrics: BTreeMap::new(),
        })
    }

    /// Records a finite metric into the current frame; refuses `NaN`/`±Inf`.
    pub fn record_metric(&mut self, key: &str, value: f64) -> Result<(), AppControllerError> {
        if !value.is_finite() {
            return Err(AppControllerError::NonFiniteValue {
                key: key.to_string(),
            });
        }
        self.metrics.insert(key.to_string(), value);
        Ok(())
    }
}

impl AppController for DeclarativeAppController {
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
