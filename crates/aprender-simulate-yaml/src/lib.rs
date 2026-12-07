//! `aprender-simulate-yaml` (`simular_yaml`) — Declarative provable simulations and games.
//!
//! Pure leaf crate with zero dependency on `aprender-simulate`. Provides:
//! - Compact zero-`serde` binary IR (`binary_ir`) for ultra-lean `wasm32` bundles
//! - Unified `sim_version: "1.0"` schema for generic smooth ODE simulations (`kind: simulation`)
//!   and verified swept-collision 2D/3D games (`kind: game`) (`json`/`yaml` features)
//! - Bounded pure-math & boolean expression AST (`libm` deterministic across `x86_64`/`aarch64`/`wasm32`)
//! - Inline pure-byte base64 decoder and `.apr` v1/v2 MLP tensor reader with SHA-256 verification
//! - Dual-mode contract evaluator (`Strict` vs `Studio`), DAG-acyclic fixed-point `repair()`,
//!   and `#p=` URL parameter codec
//! - Expanded N-Triples RDF emitter (`emit_rdf_nt`) with zero blank nodes
//! - Renderer-agnostic scene draw-list (`build_scene_frame`)

#![deny(unsafe_code)]
#![deny(clippy::imprecise_flops)]

pub mod binary_ir;

#[cfg(feature = "json")]
pub mod apr_mlp;
#[cfg(feature = "json")]
pub mod contracts;
#[cfg(feature = "json")]
pub mod engine;
#[cfg(feature = "json")]
pub mod error;
#[cfg(feature = "json")]
pub mod expression;
#[cfg(feature = "json")]
pub mod manifest;
#[cfg(feature = "json")]
pub mod rdf;
#[cfg(feature = "json")]
pub mod scene;

pub use binary_ir::{
    decode_base64_lean, decode_binary_ir, BinaryBody, BinaryContractStatus, BinaryParam,
    BinaryScene, ExprOp, SimRuntimeIr, SIMBIN_MAGIC, SIMBIN_VERSION,
};

#[cfg(feature = "json")]
pub use binary_ir::encode_binary_ir;

#[cfg(feature = "json")]
pub use apr_mlp::{decode_base64, encode_base64, sha256_hex, AprMlp, MlpLayer};
#[cfg(feature = "json")]
pub use contracts::{
    apply_url_params, encode_url_params, evaluate_parameter_contracts, repair_parameters,
    validate_repair_dag, ContractMode, ContractReport, ContractStatus, RepairOutcome,
};
#[cfg(feature = "json")]
pub use engine::{BodyState, PlayerInput, SimEngine, StepTelemetry};
#[cfg(feature = "json")]
pub use error::SimYamlError;
#[cfg(feature = "json")]
pub use expression::{canonicalize_f64, CompiledExpr, Value, MAX_EXPR_DEPTH, MAX_EXPR_NODES};
#[cfg(feature = "json")]
pub use manifest::{
    is_sim_yaml_v1, AiBrainKind, AiBrainSpec, ArenaSpec, AxisLock, BodyShape, BodySpec,
    CollisionMode, CollisionSpec, ContractKind, ContractSpec, ControlInput, ControlSpec, EventSpec,
    InputNormSpec, IntegratorMethod, IntegratorSpec, ParameterSpec, PresetSpec, RepairRule,
    SimKind, SimManifest, StateVarSpec, WallResponse, WallSide, WallSpec, MAX_DT_NS,
    SIM_VERSION_V1,
};
#[cfg(feature = "json")]
pub use rdf::{emit_rdf_nt, SIM_NS};
#[cfg(feature = "json")]
pub use scene::{build_scene_frame, ContractBadge, DrawPrimitive, SceneFrame};
