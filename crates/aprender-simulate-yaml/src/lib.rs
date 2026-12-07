//! `aprender-simulate-yaml` (`simular_yaml`) — Declarative provable simulations and games.
//!
//! Pure leaf crate with zero dependency on `aprender-simulate`. Provides:
//! - Unified `sim_version: "1.0"` schema for generic smooth ODE simulations (`kind: simulation`)
//!   and verified swept-collision 2D/3D games (`kind: game`)
//! - Bounded pure-math & boolean expression AST (`libm` deterministic across `x86_64`/`aarch64`/`wasm32`)
//! - Inline pure-byte base64 decoder and `.apr` v1/v2 MLP tensor reader with SHA-256 verification
//! - Dual-mode contract evaluator (`Strict` vs `Studio`), DAG-acyclic fixed-point `repair()`,
//!   and `#p=` URL parameter codec
//! - Expanded N-Triples RDF emitter (`emit_rdf_nt`) with zero blank nodes
//! - Renderer-agnostic scene draw-list (`build_scene_frame`)

#![deny(unsafe_code)]
#![deny(clippy::imprecise_flops)]

pub mod apr_mlp;
pub mod contracts;
pub mod engine;
pub mod error;
pub mod expression;
pub mod manifest;
pub mod rdf;
pub mod scene;

pub use apr_mlp::{decode_base64, encode_base64, sha256_hex, AprMlp, MlpLayer};
pub use contracts::{
    apply_url_params, encode_url_params, evaluate_parameter_contracts, repair_parameters,
    validate_repair_dag, ContractMode, ContractReport, ContractStatus, RepairOutcome,
};
pub use engine::{BodyState, PlayerInput, SimEngine, StepTelemetry};
pub use error::SimYamlError;
pub use expression::{canonicalize_f64, CompiledExpr, Value, MAX_EXPR_DEPTH, MAX_EXPR_NODES};
pub use manifest::{
    is_sim_yaml_v1, AiBrainKind, AiBrainSpec, ArenaSpec, AxisLock, BodyShape, BodySpec,
    CollisionMode, CollisionSpec, ContractKind, ContractSpec, ControlInput, ControlSpec, EventSpec,
    InputNormSpec, IntegratorMethod, IntegratorSpec, ParameterSpec, PresetSpec, RepairRule,
    SimKind, SimManifest, StateVarSpec, WallResponse, WallSide, WallSpec, MAX_DT_NS,
    SIM_VERSION_V1,
};
pub use rdf::{emit_rdf_nt, SIM_NS};
pub use scene::{build_scene_frame, ContractBadge, DrawPrimitive, SceneFrame};
