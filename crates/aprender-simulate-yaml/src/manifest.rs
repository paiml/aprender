//! Unified `sim_version: "1.0"` declarative schema for simulations and games.
//!
//! All schema structs enforce `#[serde(deny_unknown_fields)]`.

use crate::apr_mlp::{decode_base64, AprMlp};
use crate::contracts::validate_repair_dag;
use crate::error::SimYamlError;
use crate::expression::CompiledExpr;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// Maximum allowed `dt_ns` (100 ms = 100_000_000 ns).
pub const MAX_DT_NS: u64 = 100_000_000;

/// Supported schema version literal.
pub const SIM_VERSION_V1: &str = "1.0";

/// Top-level `sim_version: "1.0"` manifest.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SimManifest {
    /// Must be `"1.0"`.
    pub sim_version: String,
    /// `simulation` (generic smooth ODE) or `game` (swept 2D/3D primitives).
    pub kind: SimKind,
    /// Kebab-case unique identifier.
    pub id: String,
    /// Human-readable title.
    pub title: String,
    /// Deterministic PRNG/run seed.
    pub seed: u64,
    /// Fixed-timestep integrator settings.
    pub integrator: IntegratorSpec,
    /// Tunable bounded parameters.
    #[serde(default)]
    pub parameters: BTreeMap<String, ParameterSpec>,
    /// ODE state variables (`kind: simulation`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub state: BTreeMap<String, StateVarSpec>,
    /// Derived scalar expressions (`kind: simulation`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub derived: BTreeMap<String, String>,
    /// Time derivatives for each state variable (`kind: simulation`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub deriv: BTreeMap<String, String>,
    /// Discrete mode-switching events (`kind: simulation`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub events: Vec<EventSpec>,
    /// Named parameter presets.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub presets: Vec<PresetSpec>,
    /// Bounded playfield (`kind: game`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arena: Option<ArenaSpec>,
    /// Rigid bodies (`kind: game`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub bodies: Vec<BodySpec>,
    /// Pairwise collision rules (`kind: game`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub collisions: Vec<CollisionSpec>,
    /// Interactive player controls (`kind: game`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub controls: Vec<ControlSpec>,
    /// Optional AI controller (`kind: game`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ai_brain: Option<AiBrainSpec>,
    /// Parameter and runtime invariant contracts.
    #[serde(default)]
    pub contracts: Vec<ContractSpec>,
}

/// Top-level manifest kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SimKind {
    /// Generic smooth ODE with discrete mode-switching events.
    Simulation,
    /// Verified 2D/3D swept-collision game primitives.
    Game,
}

impl SimKind {
    /// String tag used in YAML and RDF emission.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Simulation => "simulation",
            Self::Game => "game",
        }
    }
}

/// Fixed-timestep integrator configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IntegratorSpec {
    /// Numerical integration method.
    pub method: IntegratorMethod,
    /// Exact integer nanosecond step size in `(0, 100_000_000]`.
    pub dt_ns: u64,
    /// Maximum substeps per tick for event clamping or swept collisions.
    #[serde(default = "default_max_substeps")]
    pub max_substeps: u32,
    /// Enable exact `[0, sub_dt]` -> event -> `[sub_dt, dt]` bisection splitting.
    #[serde(default)]
    pub exact_event_clamping: bool,
}

const fn default_max_substeps() -> u32 {
    8
}

/// Supported numerical integration schemes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IntegratorMethod {
    /// Classical 4th-order Runge-Kutta.
    Rk4,
    /// Symplectic (semi-implicit) Euler.
    SymplecticEuler,
    /// Velocity Verlet.
    VelocityVerlet,
}

impl IntegratorMethod {
    /// Canonical string representation.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Rk4 => "rk4",
            Self::SymplecticEuler => "symplectic_euler",
            Self::VelocityVerlet => "velocity_verlet",
        }
    }
}

/// Bounded numeric parameter.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ParameterSpec {
    /// Current numeric value.
    pub value: f64,
    /// Inclusive lower bound.
    pub min: f64,
    /// Inclusive upper bound.
    pub max: f64,
    /// Physical unit label.
    pub unit: String,
}

/// ODE state variable specification.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StateVarSpec {
    /// Initial-value expression (evaluated against parameters).
    pub init: String,
    /// Physical unit label.
    pub unit: String,
}

/// Discrete mode-switching event specification.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EventSpec {
    /// Unique event identifier.
    pub id: String,
    /// Boolean trigger predicate.
    pub when: String,
    /// Optional smooth scalar guard `g(state) = 0` for exact bisection clamping.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub guard_expr: Option<String>,
    /// State variable assignments executed when the event fires.
    pub assign: BTreeMap<String, String>,
}

/// Named parameter override preset.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PresetSpec {
    /// Preset identifier.
    pub id: String,
    /// Human-readable preset label.
    pub label: String,
    /// Parameter overrides applied by this preset.
    pub overrides: BTreeMap<String, f64>,
}

/// Arena specification for `kind: game`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ArenaSpec {
    /// Spatial dimensions (`2` or `3`).
    pub dimensions: u8,
    /// Axis-aligned bounds `[x_min, x_max, y_min, y_max]`.
    pub bounds: [f64; 4],
    /// Arena boundary wall behaviors.
    #[serde(default)]
    pub walls: Vec<WallSpec>,
}

/// Arena wall behavior.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WallSpec {
    /// Wall side (`top`, `bottom`, `left`, `right`).
    pub side: WallSide,
    /// Wall response mode (`elastic` or `goal`).
    pub response: WallResponse,
    /// Restitution coefficient for `elastic` walls.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub restitution: Option<f64>,
    /// Score side awarded on `goal` contact.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub award_score: Option<String>,
    /// Entity ID reset to initial position on `goal` contact.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reset_entity: Option<String>,
}

/// Cardinal wall side.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WallSide {
    /// `y == y_max`
    Top,
    /// `y == y_min`
    Bottom,
    /// `x == x_min`
    Left,
    /// `x == x_max`
    Right,
}

/// Wall collision response.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WallResponse {
    /// Reflect velocity component with optional restitution.
    Elastic,
    /// Increment score and reset entity.
    Goal,
}

/// Rigid body specification for `kind: game`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BodySpec {
    /// Unique body identifier.
    pub id: String,
    /// Primitive geometry (`circle` or `rect`).
    pub shape: BodyShape,
    /// Radius for `circle` bodies.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub radius: Option<f64>,
    /// `[width, height]` for `rect` bodies.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size: Option<[f64; 2]>,
    /// Initial `[x, y]` position.
    pub pos: [f64; 2],
    /// Optional initial `[vx, vy]` velocity expressions.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vel: Option<[String; 2]>,
    /// Optional axis lock (`x` or `y`) restricting body translation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub axis_lock: Option<AxisLock>,
}

/// Primitive rigid body shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BodyShape {
    /// 2D circle / 3D sphere projection.
    Circle,
    /// Axis-aligned rectangle.
    Rect,
}

/// Axis translation lock.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AxisLock {
    /// Free along X only (Y fixed).
    X,
    /// Free along Y only (X fixed).
    Y,
}

/// Pairwise collision rule.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CollisionSpec {
    /// Pair of body IDs `[body_a, body_b]`.
    pub pair: [String; 2],
    /// Collision response mode.
    pub mode: CollisionMode,
    /// Restitution expression (e.g. `"restitution"` or `"1.0"`).
    pub restitution: String,
    /// Maximum deflection angle in radians for `pong_elastic`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_deflect_rad: Option<f64>,
}

/// Pairwise collision response mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CollisionMode {
    /// Speed-preserving swept circle-vs-rect reflection with hit-offset deflection.
    PongElastic,
    /// Standard elastic reflection.
    Elastic,
}

/// Interactive input control binding.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ControlSpec {
    /// Input modality.
    pub input: ControlInput,
    /// Target body ID.
    pub target: String,
    /// Speed expression.
    pub speed: String,
}

/// Supported control inputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ControlInput {
    /// Vertical keyboard arrows / W-S.
    KeyboardVertical,
    /// Pointer drag / touch target.
    PointerDrag,
}

/// AI controller specification for `kind: game`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AiBrainSpec {
    /// Target body ID controlled by the AI.
    pub target: String,
    /// AI brain implementation kind.
    pub kind: AiBrainKind,
    /// Inline base64-encoded `.apr` v1/v2 MLP weights (XOR `model_path` for `apr_mlp_v1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weights_b64: Option<String>,
    /// External `.apr` file path (XOR `weights_b64` for `apr_mlp_v1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_path: Option<String>,
    /// Expected 64-hex SHA-256 digest of the raw `.apr` bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    /// Ordered telemetry input symbols fed into the AI model.
    #[serde(default)]
    pub inputs: Vec<String>,
    /// Optional z-score normalization `(x - mean) / std`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_norm: Option<InputNormSpec>,
    /// Output command bindings (e.g. `["paddle_right.vy_cmd"]`).
    #[serde(default)]
    pub outputs: Vec<String>,
    /// Output scale expression (e.g. `"paddle_speed"`).
    pub output_scale: String,
}

/// AI brain kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AiBrainKind {
    /// Pure-byte `.apr` v1/v2 MLP tensor network.
    AprMlpV1,
    /// Deterministic proportional ball-tracking controller.
    ProportionalTracker,
}

/// Feature-wise z-score normalization parameters.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InputNormSpec {
    /// Per-input mean vector.
    pub mean: Vec<f64>,
    /// Per-input standard deviation vector (strictly positive).
    pub std: Vec<f64>,
}

/// Declarative contract specification.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ContractSpec {
    /// Unique contract identifier.
    pub id: String,
    /// `parameter_invariant` or `runtime_invariant`.
    pub kind: ContractKind,
    /// Boolean invariant expression.
    pub expr: String,
    /// Optional parameter repair projection rule.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repair: Option<RepairRule>,
}

/// Contract evaluation phase.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ContractKind {
    /// Evaluated on parameters before stepping.
    ParameterInvariant,
    /// Evaluated on every fixed tick during execution.
    RuntimeInvariant,
}

impl ContractKind {
    /// Canonical string representation.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ParameterInvariant => "parameter_invariant",
            Self::RuntimeInvariant => "runtime_invariant",
        }
    }
}

/// Parameter repair projection rule.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RepairRule {
    /// Target parameter to modify.
    pub param: String,
    /// Scalar projection expression computing the repaired parameter value.
    pub clamp_expr: String,
}

/// Quick check for whether a YAML/JSON document declares `sim_version: "1.0"`.
#[must_use]
pub fn is_sim_yaml_v1(content: &str) -> bool {
    content.lines().any(|line| {
        let trimmed = line.trim();
        trimmed.starts_with("sim_version:") || trimmed.starts_with("\"sim_version\"")
    })
}

impl SimManifest {
    /// Parse a YAML manifest using `serde-saphyr`.
    #[cfg(feature = "yaml")]
    pub fn from_yaml_str(yaml: &str) -> Result<Self, SimYamlError> {
        let manifest: Self =
            serde_saphyr::from_str(yaml).map_err(|e| SimYamlError::YamlParse(e.to_string()))?;
        manifest.validate()?;
        Ok(manifest)
    }

    /// Parse a JSON manifest.
    pub fn from_json_str(json: &str) -> Result<Self, SimYamlError> {
        let manifest: Self = serde_json::from_str(json)?;
        manifest.validate()?;
        Ok(manifest)
    }

    /// Serialize to compact canonical JSON.
    pub fn to_json_string(&self) -> Result<String, SimYamlError> {
        Ok(serde_json::to_string(self)?)
    }

    /// Serialize to YAML.
    #[cfg(feature = "yaml")]
    pub fn to_yaml_string(&self) -> Result<String, SimYamlError> {
        serde_saphyr::to_string(self).map_err(|e| SimYamlError::YamlParse(e.to_string()))
    }

    /// Apply a named preset's parameter overrides in place.
    pub fn apply_preset(&mut self, preset_id: &str) -> Result<(), SimYamlError> {
        let overrides = self
            .presets
            .iter()
            .find(|p| p.id == preset_id)
            .ok_or_else(|| SimYamlError::InvalidField {
                field: "presets".to_string(),
                reason: format!("unknown preset `{preset_id}`"),
            })?
            .overrides
            .clone();
        for (name, val) in overrides {
            let param =
                self.parameters
                    .get_mut(&name)
                    .ok_or_else(|| SimYamlError::InvalidField {
                        field: format!("presets.{preset_id}.overrides.{name}"),
                        reason: format!("unknown parameter `{name}`"),
                    })?;
            if !val.is_finite() {
                return Err(SimYamlError::NonFinite {
                    context: format!("presets.{preset_id}.overrides.{name}"),
                });
            }
            param.value = val;
        }
        Ok(())
    }

    /// Validate schema integrity, static expression symbols, repair DAG acyclicity,
    /// and `.apr` MLP weights/XOR constraints.
    pub fn validate(&self) -> Result<(), SimYamlError> {
        if self.sim_version != SIM_VERSION_V1 {
            return Err(SimYamlError::UnsupportedVersion(self.sim_version.clone()));
        }
        validate_kebab_id(&self.id)?;
        validate_integrator(&self.integrator, self.kind)?;
        validate_parameters(&self.parameters)?;
        validate_presets(&self.presets, &self.parameters)?;

        let all_symbols = match self.kind {
            SimKind::Simulation => self.validate_simulation_sections()?,
            SimKind::Game => self.validate_game_sections()?,
        };

        self.validate_contracts(&all_symbols)?;
        validate_repair_dag(self)?;
        Ok(())
    }

    /// Collect the static symbol set visible to runtime expressions.
    #[must_use]
    pub fn runtime_symbols(&self) -> BTreeSet<String> {
        let mut syms = BTreeSet::new();
        syms.insert("t".to_string());
        syms.insert("step".to_string());
        for p in self.parameters.keys() {
            syms.insert(p.clone());
        }
        match self.kind {
            SimKind::Simulation => {
                for s in self.state.keys() {
                    syms.insert(s.clone());
                }
                for d in self.derived.keys() {
                    syms.insert(d.clone());
                }
            }
            SimKind::Game => {
                syms.insert("collision.tunneled".to_string());
                for b in &self.bodies {
                    for suffix in ["x", "y", "vx", "vy", "speed"] {
                        syms.insert(format!("{}.{suffix}", b.id));
                    }
                }
                if let Some(arena) = &self.arena {
                    for wall in &arena.walls {
                        if let Some(side) = &wall.award_score {
                            syms.insert(format!("score.{side}"));
                        }
                    }
                }
            }
        }
        syms
    }

    fn validate_simulation_sections(&self) -> Result<BTreeSet<String>, SimYamlError> {
        self.ensure_no_game_sections()?;
        self.ensure_state_and_deriv_match()?;
        let param_syms: BTreeSet<String> = self.parameters.keys().cloned().collect();
        for spec in self.state.values() {
            CompiledExpr::parse_and_resolve(&spec.init, &param_syms)?;
        }
        let syms = self.runtime_symbols();
        validate_expr_map(&self.derived, &syms)?;
        validate_expr_map(&self.deriv, &syms)?;
        self.validate_events(&syms)?;
        Ok(syms)
    }

    fn ensure_no_game_sections(&self) -> Result<(), SimYamlError> {
        if self.arena.is_some()
            || !self.bodies.is_empty()
            || !self.collisions.is_empty()
            || !self.controls.is_empty()
            || self.ai_brain.is_some()
        {
            return Err(SimYamlError::UnexpectedSection {
                kind: "simulation".to_string(),
                section: "arena/bodies/collisions/controls/ai_brain".to_string(),
            });
        }
        Ok(())
    }

    fn ensure_state_and_deriv_match(&self) -> Result<(), SimYamlError> {
        if self.state.is_empty() {
            return Err(SimYamlError::MissingSection {
                kind: "simulation".to_string(),
                section: "state".to_string(),
            });
        }
        if self.deriv.is_empty() {
            return Err(SimYamlError::MissingSection {
                kind: "simulation".to_string(),
                section: "deriv".to_string(),
            });
        }
        for key in self.state.keys() {
            if !self.deriv.contains_key(key) {
                return Err(SimYamlError::InvalidField {
                    field: format!("deriv.{key}"),
                    reason: format!("missing derivative for state variable `{key}`"),
                });
            }
        }
        for key in self.deriv.keys() {
            if !self.state.contains_key(key) {
                return Err(SimYamlError::InvalidField {
                    field: format!("deriv.{key}"),
                    reason: format!("derivative references undeclared state variable `{key}`"),
                });
            }
        }
        Ok(())
    }

    fn validate_events(&self, syms: &BTreeSet<String>) -> Result<(), SimYamlError> {
        for ev in &self.events {
            CompiledExpr::parse_and_resolve(&ev.when, syms)?;
            if let Some(guard) = &ev.guard_expr {
                CompiledExpr::parse_and_resolve(guard, syms)?;
            }
            for (target, rhs) in &ev.assign {
                if !self.state.contains_key(target) {
                    return Err(SimYamlError::InvalidField {
                        field: format!("events.{}.assign.{target}", ev.id),
                        reason: format!("undeclared state variable `{target}`"),
                    });
                }
                CompiledExpr::parse_and_resolve(rhs, syms)?;
            }
        }
        Ok(())
    }

    fn validate_game_sections(&self) -> Result<BTreeSet<String>, SimYamlError> {
        if !self.state.is_empty()
            || !self.deriv.is_empty()
            || !self.derived.is_empty()
            || !self.events.is_empty()
        {
            return Err(SimYamlError::UnexpectedSection {
                kind: "game".to_string(),
                section: "state/deriv/derived/events".to_string(),
            });
        }
        let arena = self
            .arena
            .as_ref()
            .ok_or_else(|| SimYamlError::MissingSection {
                kind: "game".to_string(),
                section: "arena".to_string(),
            })?;
        validate_arena(arena)?;
        if self.bodies.is_empty() {
            return Err(SimYamlError::MissingSection {
                kind: "game".to_string(),
                section: "bodies".to_string(),
            });
        }
        let body_ids = validate_bodies(&self.bodies, &self.parameters)?;
        let syms = self.runtime_symbols();
        validate_collisions(&self.collisions, &body_ids, &syms)?;
        validate_controls(&self.controls, &body_ids, &syms)?;
        if let Some(brain) = &self.ai_brain {
            validate_ai_brain(brain, &body_ids, &syms)?;
        }
        Ok(syms)
    }

    fn validate_contracts(&self, runtime_syms: &BTreeSet<String>) -> Result<(), SimYamlError> {
        if self.contracts.is_empty() {
            return Err(SimYamlError::MissingSection {
                kind: self.kind.as_str().to_string(),
                section: "contracts".to_string(),
            });
        }
        let param_syms: BTreeSet<String> = self.parameters.keys().cloned().collect();
        let mut seen = BTreeSet::new();
        for c in &self.contracts {
            if !seen.insert(c.id.clone()) {
                return Err(SimYamlError::InvalidField {
                    field: format!("contracts.{}", c.id),
                    reason: "duplicate contract id".to_string(),
                });
            }
            let allowed = match c.kind {
                ContractKind::ParameterInvariant => &param_syms,
                ContractKind::RuntimeInvariant => runtime_syms,
            };
            CompiledExpr::parse_and_resolve(&c.expr, allowed)?;
            if let Some(repair) = &c.repair {
                if !self.parameters.contains_key(&repair.param) {
                    return Err(SimYamlError::InvalidField {
                        field: format!("contracts.{}.repair.param", c.id),
                        reason: format!("unknown parameter `{}`", repair.param),
                    });
                }
                CompiledExpr::parse_and_resolve(&repair.clamp_expr, &param_syms)?;
            }
        }
        Ok(())
    }
}

fn validate_kebab_id(id: &str) -> Result<(), SimYamlError> {
    let bytes = id.as_bytes();
    let valid = !bytes.is_empty()
        && bytes[0].is_ascii_lowercase()
        && !bytes.ends_with(b"-")
        && !id.contains("--")
        && bytes
            .iter()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || *b == b'-');
    if !valid {
        return Err(SimYamlError::InvalidField {
            field: "id".to_string(),
            reason: format!("`{id}` must be kebab-case (`^[a-z][a-z0-9]*(-[a-z0-9]+)*$`)"),
        });
    }
    Ok(())
}

fn validate_integrator(spec: &IntegratorSpec, kind: SimKind) -> Result<(), SimYamlError> {
    if spec.dt_ns == 0 || spec.dt_ns > MAX_DT_NS {
        return Err(SimYamlError::InvalidField {
            field: "integrator.dt_ns".to_string(),
            reason: format!("dt_ns={} must be in (0, {MAX_DT_NS}]", spec.dt_ns),
        });
    }
    if spec.max_substeps == 0 || spec.max_substeps > 64 {
        return Err(SimYamlError::InvalidField {
            field: "integrator.max_substeps".to_string(),
            reason: format!("max_substeps={} must be in 1..=64", spec.max_substeps),
        });
    }
    if kind == SimKind::Simulation && spec.method == IntegratorMethod::VelocityVerlet {
        return Err(SimYamlError::UnsupportedIntegrator {
            method: spec.method.as_str().to_string(),
            kind: kind.as_str().to_string(),
        });
    }
    Ok(())
}

fn validate_parameters(params: &BTreeMap<String, ParameterSpec>) -> Result<(), SimYamlError> {
    for (name, p) in params {
        if !p.value.is_finite() || !p.min.is_finite() || !p.max.is_finite() {
            return Err(SimYamlError::NonFinite {
                context: format!("parameters.{name}"),
            });
        }
        if p.min > p.max {
            return Err(SimYamlError::InvalidField {
                field: format!("parameters.{name}"),
                reason: format!("min ({}) > max ({})", p.min, p.max),
            });
        }
    }
    Ok(())
}

fn validate_presets(
    presets: &[PresetSpec],
    params: &BTreeMap<String, ParameterSpec>,
) -> Result<(), SimYamlError> {
    for preset in presets {
        for (name, val) in &preset.overrides {
            if !params.contains_key(name) {
                return Err(SimYamlError::InvalidField {
                    field: format!("presets.{}.overrides.{name}", preset.id),
                    reason: format!("unknown parameter `{name}`"),
                });
            }
            if !val.is_finite() {
                return Err(SimYamlError::NonFinite {
                    context: format!("presets.{}.overrides.{name}", preset.id),
                });
            }
        }
    }
    Ok(())
}

fn validate_arena(arena: &ArenaSpec) -> Result<(), SimYamlError> {
    if arena.dimensions != 2 && arena.dimensions != 3 {
        return Err(SimYamlError::InvalidField {
            field: "arena.dimensions".to_string(),
            reason: "dimensions must be 2 or 3".to_string(),
        });
    }
    let [x0, x1, y0, y1] = arena.bounds;
    if !x0.is_finite()
        || !x1.is_finite()
        || !y0.is_finite()
        || !y1.is_finite()
        || x0 >= x1
        || y0 >= y1
    {
        return Err(SimYamlError::InvalidField {
            field: "arena.bounds".to_string(),
            reason: "bounds must be finite with x_min < x_max and y_min < y_max".to_string(),
        });
    }
    Ok(())
}

fn validate_expr_map(
    map: &BTreeMap<String, String>,
    syms: &BTreeSet<String>,
) -> Result<(), SimYamlError> {
    for expr in map.values() {
        CompiledExpr::parse_and_resolve(expr, syms)?;
    }
    Ok(())
}

fn validate_bodies(
    bodies: &[BodySpec],
    params: &BTreeMap<String, ParameterSpec>,
) -> Result<BTreeSet<String>, SimYamlError> {
    let param_syms: BTreeSet<String> = params.keys().cloned().collect();
    let mut ids = BTreeSet::new();
    for b in bodies {
        if !ids.insert(b.id.clone()) {
            return Err(SimYamlError::InvalidField {
                field: format!("bodies.{}", b.id),
                reason: "duplicate body id".to_string(),
            });
        }
        validate_body_geometry(b)?;
        if let Some([vx, vy]) = &b.vel {
            CompiledExpr::parse_and_resolve(vx, &param_syms)?;
            CompiledExpr::parse_and_resolve(vy, &param_syms)?;
        }
    }
    Ok(ids)
}

fn validate_body_geometry(b: &BodySpec) -> Result<(), SimYamlError> {
    match b.shape {
        BodyShape::Circle if b.radius.is_some_and(|r| r.is_finite() && r > 0.0) => Ok(()),
        BodyShape::Circle => Err(SimYamlError::InvalidField {
            field: format!("bodies.{}.radius", b.id),
            reason: "circle body requires positive finite radius".to_string(),
        }),
        BodyShape::Rect
            if b.size
                .is_some_and(|[w, h]| w.is_finite() && h.is_finite() && w > 0.0 && h > 0.0) =>
        {
            Ok(())
        }
        BodyShape::Rect => Err(SimYamlError::InvalidField {
            field: format!("bodies.{}.size", b.id),
            reason: "rect body requires positive finite [width, height]".to_string(),
        }),
    }
}

fn validate_collisions(
    collisions: &[CollisionSpec],
    body_ids: &BTreeSet<String>,
    syms: &BTreeSet<String>,
) -> Result<(), SimYamlError> {
    for col in collisions {
        for id in &col.pair {
            if !body_ids.contains(id) {
                return Err(SimYamlError::InvalidField {
                    field: "collisions.pair".to_string(),
                    reason: format!("unknown body id `{id}`"),
                });
            }
        }
        CompiledExpr::parse_and_resolve(&col.restitution, syms)?;
    }
    Ok(())
}

fn validate_controls(
    controls: &[ControlSpec],
    body_ids: &BTreeSet<String>,
    syms: &BTreeSet<String>,
) -> Result<(), SimYamlError> {
    for ctrl in controls {
        if !body_ids.contains(&ctrl.target) {
            return Err(SimYamlError::InvalidField {
                field: "controls.target".to_string(),
                reason: format!("unknown body id `{}`", ctrl.target),
            });
        }
        CompiledExpr::parse_and_resolve(&ctrl.speed, syms)?;
    }
    Ok(())
}

fn validate_ai_brain(
    brain: &AiBrainSpec,
    body_ids: &BTreeSet<String>,
    syms: &BTreeSet<String>,
) -> Result<(), SimYamlError> {
    if !body_ids.contains(&brain.target) {
        return Err(SimYamlError::InvalidField {
            field: "ai_brain.target".to_string(),
            reason: format!("unknown body id `{}`", brain.target),
        });
    }
    CompiledExpr::parse_and_resolve(&brain.output_scale, syms)?;
    for inp in &brain.inputs {
        if !syms.contains(inp) {
            return Err(SimYamlError::UnknownSymbol {
                symbol: inp.clone(),
                expr: "ai_brain.inputs".to_string(),
            });
        }
    }
    if let Some(norm) = &brain.input_norm {
        validate_input_norm(norm, brain.inputs.len())?;
    }
    validate_ai_outputs(brain)?;
    if brain.kind == AiBrainKind::AprMlpV1 {
        validate_apr_mlp_source(brain)?;
    }
    Ok(())
}

fn validate_ai_outputs(brain: &AiBrainSpec) -> Result<(), SimYamlError> {
    for out in &brain.outputs {
        let valid_vx = format!("{}.vx_cmd", brain.target);
        let valid_vy = format!("{}.vy_cmd", brain.target);
        if out != &valid_vx && out != &valid_vy {
            return Err(SimYamlError::InvalidField {
                field: "ai_brain.outputs".to_string(),
                reason: format!(
                    "unsupported output `{out}` (expected `{valid_vx}` or `{valid_vy}`)"
                ),
            });
        }
    }
    Ok(())
}

fn validate_input_norm(norm: &InputNormSpec, expected_len: usize) -> Result<(), SimYamlError> {
    if norm.mean.len() != expected_len || norm.std.len() != expected_len {
        return Err(SimYamlError::InvalidField {
            field: "ai_brain.input_norm".to_string(),
            reason: "mean and std lengths must match ai_brain.inputs length".to_string(),
        });
    }
    if norm.std.iter().any(|&s| !s.is_finite() || s <= 0.0) {
        return Err(SimYamlError::InvalidField {
            field: "ai_brain.input_norm.std".to_string(),
            reason: "std values must be finite and strictly positive".to_string(),
        });
    }
    Ok(())
}

fn validate_apr_mlp_source(brain: &AiBrainSpec) -> Result<(), SimYamlError> {
    if brain.weights_b64.is_some() == brain.model_path.is_some() {
        return Err(SimYamlError::InvalidField {
            field: "ai_brain".to_string(),
            reason: "apr_mlp_v1 requires exactly one of `weights_b64` or `model_path`".to_string(),
        });
    }
    if let Some(b64) = &brain.weights_b64 {
        let bytes = decode_base64(b64)?;
        validate_apr_mlp_bytes(&bytes, brain)?;
    }
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(path) = &brain.model_path {
        let bytes = std::fs::read(path).map_err(|e| SimYamlError::Io {
            path: path.clone(),
            reason: e.to_string(),
        })?;
        validate_apr_mlp_bytes(&bytes, brain)?;
    }
    Ok(())
}

fn validate_apr_mlp_bytes(bytes: &[u8], brain: &AiBrainSpec) -> Result<(), SimYamlError> {
    let mlp = AprMlp::from_bytes(bytes, brain.sha256.as_deref())?;
    if mlp.input_dim != brain.inputs.len() || mlp.output_dim != brain.outputs.len() {
        return Err(SimYamlError::InvalidAprModel(format!(
            "MLP dims ({} -> {}) do not match inputs/outputs ({} -> {})",
            mlp.input_dim,
            mlp.output_dim,
            brain.inputs.len(),
            brain.outputs.len()
        )));
    }
    Ok(())
}
