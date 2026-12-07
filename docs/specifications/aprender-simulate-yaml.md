# `aprender-simulate-yaml` — Declarative Provable Simulations & Games Specification

- **Status:** Active (PR 1 Implementation)
- **Date:** 2026-12-07
- **Spec Version:** 1.0.0
- **Crate:** `crates/aprender-simulate-yaml` (`[lib] name = "simular_yaml"`)
- **Contract:** `contracts/sim-spec-v1.yaml`

---

## 1. Purpose & Architecture

`aprender-simulate-yaml` is a publishable, pure-Rust leaf crate in the `paiml/aprender` monorepo that parses, validates, repairs, steps, emits RDF N-Triples for, and renders draw-lists from declarative `sim_version: "1.0"` YAML/JSON manifests.

### 1.1 Leaf-Crate Invariant & Dependency Budget

- **Zero dependency on `aprender-simulate`** (no Cargo cycle). `aprender-simulate` depends on `aprender-simulate-yaml` to wire `apr sim validate`, `apr sim run`, and `apr sim repair`.
- **Publishable** (no `publish = false`), registered in `scripts/cascade-publish.sh` in `TIERS[1]` strictly before `TIERS[10]` (`apr-cli`) and `TIERS[13]` (`aprender-simulate`).
- **Core (`default-features = false`):** `serde`, `serde_json`, `sha2`, `libm`, `thiserror` only. Zero `clap`, `regex`, `rand`, `base64`, or `apr-format`.
- **`yaml` feature (enabled by default on native, disabled on `wasm32`):** adds `serde-saphyr` for full YAML 1.2 parsing.
- **Safety & Lint Policy:** `#![deny(unsafe_code)]`, `#![deny(clippy::imprecise_flops)]`, zero `.unwrap()` in non-test code, `cognitive-complexity <= 15`, `#[serde(deny_unknown_fields)]` on all schema structs.

---

## 2. Unified `sim_version: "1.0"` Schema

Every manifest declares:
- `sim_version`: `"1.0"`
- `kind`: `"simulation"` | `"game"`
- `id`: kebab-case identifier (`^[a-z][a-z0-9]*(-[a-z0-9]+)*$`)
- `title`: human-readable title
- `seed`: `u64` deterministic seed
- `integrator`: `{ method: rk4 | symplectic_euler | velocity_verlet, dt_ns: u64 in (0, 100_000_000], max_substeps: u32, exact_event_clamping: bool }`
  - On general first-order ODEs (`kind: simulation`), `rk4` runs 4th-order Runge-Kutta, `symplectic_euler` runs explicit RK2 midpoint (`t + 0.5*dt`), and `velocity_verlet` is rejected with `UnsupportedIntegrator`.
- `parameters`: map of parameter ID -> `{ value: f64, min: f64, max: f64, unit: String }`
- `contracts`: list of `{ id, kind: parameter_invariant | runtime_invariant, expr, repair? }`

### 2.1 `kind: simulation` (Generic Smooth ODE + Discrete Mode-Switching Events)

- `state`: map of state variable ID -> `{ init: Expr, unit: String }`
- `derived`: map of derived variable ID -> `Expr` (evaluated in declaration/topological order before `deriv`)
- `deriv`: map of state variable ID -> `Expr` (smooth vector field within each discrete mode)
- `events`: list of `{ id, when: BoolExpr, guard_expr?: ScalarExpr, assign: Map<StateId, Expr> }`
  - When `exact_event_clamping: true` and an event triggers during `[0, dt]`, the engine bisects the smooth guard `g(sub_dt) = 0` on `[0, dt]`, integrates `[0, sub_dt]`, applies `assign`, and integrates `[sub_dt, dt]` within the same `dt_ns` tick (preserving exact `t(k) = k * dt_ns`).
- `presets`: optional list of `{ id, label, overrides: Map<ParamId, f64> }`

### 2.2 `kind: game` (Swept 2D Rigid Primitives + Pure-Byte `.apr` MLP AI Brain)

- `arena`: `{ dimensions: 2 | 3, bounds: [x_min, x_max, y_min, y_max], walls: [...] }`
  - Wall responses: `elastic` (`restitution`) or `goal` (`award_score`, `reset_entity`).
- `bodies`: list of `{ id, shape: circle | rect, radius?, size?, pos: [x, y], vel?: [Expr, Expr], axis_lock?: x | y }`
- `collisions`: list of `{ pair: [body_a, body_b], mode: pong_elastic | elastic, restitution: Expr, max_deflect_rad?: f64 }`
  - `pong_elastic`: swept circle-vs-rect reflection preserving `|v_ball| * restitution` via normal-only bounce and hit-offset deflection angle (zero paddle vertical momentum injection, zero tunneling).
- `controls`: list of `{ input: keyboard_vertical | pointer_drag, target: body_id, speed: Expr }`
- `ai_brain`: optional `{ target, kind: apr_mlp_v1 | proportional_tracker, weights_b64?, model_path?, sha256?, inputs, input_norm?: { mean, std }, outputs, output_scale }`
  - When `kind == apr_mlp_v1`, `weights_b64` XOR `model_path` is strictly enforced at parse/validation time.
  - Pure-byte inline base64 decoder + pure-byte `.apr` v1/v2 MLP tensor reader with mandatory SHA-256 verification when `sha256` is specified.

---

## 3. Bounded Expression DSL (`expression.rs`)

- **Hard Bounds:** max AST depth `16`, max AST nodes `64`, zero loops, zero recursion, zero heap allocation during evaluation.
- **Operators:** unary `-`, `!`; arithmetic `+`, `-`, `*`, `/`; comparisons `<`, `<=`, `>`, `>=`, `==`, `!=`; logical `&&`, `||`.
- **Builtins:** `abs`, `min`, `max`, `clamp`, `sqrt`, `sin`, `cos`, `ln`, `exp`, `hypot`, `if(cond, a, b)`. All transcendental/sqrt operations call pure-Rust `libm` for bit-identical `x86_64`/`aarch64`/`wasm32` results.
- **Canonicalization & Safety:** `-0.0` canonicalized to `+0.0`; `NaN` or `±Inf` immediately returns `EvalError::NonFinite`.
- **Static Symbol Resolution:** every identifier is resolved before stepping against `parameters`, `state`, `derived`, clock (`t`, `step`), or game telemetry (`<body_id>.{x, y, vx, vy, speed}`, `collision.tunneled`, `score.<side>`). Unknown identifiers are hard validation errors.

---

## 4. Dual-Mode Contracts, DAG Repair & `#p=` URL Codec (`contracts.rs`)

- **Strict Mode (CLI / CI):** fails closed on any invalid YAML, unknown field, SHACL violation, or falsified contract.
- **Studio Mode (Interactive / WASM):** evaluates all contracts every fixed tick without panicking, emitting `ContractStatus::Ok` or `ContractStatus::Falsified { id, expr, lhs, rhs, residual }`.
- **DAG-Acyclic `repair()`:**
  1. Builds dependency graph `repair.param -> identifiers(repair.clamp_expr)` at validation time; cycles return `SimYamlError::CyclicRepairGraph`.
  2. Topologically sorts repair rules.
  3. Runs up to `8` passes: clamps all parameters to `[min, max]` before the pass, evaluates each repair rule in topological order, and immediately clamps the modified parameter to `[min, max]` after each update.
  4. Verifies fixed-point convergence (`max_delta == 0.0`) and that all `parameter_invariant` contracts evaluate to `Ok`; otherwise returns `SimYamlError::Unrepairable`.
- **`#p=` URL Codec:** deterministic `key=value&...` encoding of non-default parameter overrides; strictly validated against declared parameter names, finiteness, and bounds on load.

---

## 5. Cross-Platform Determinism & Telemetry Digest (`engine.rs`)

- Fixed integer nanosecond clock `dt_ns: u64`; `t(k) = (k * dt_ns) as f64 * 1e-9`.
- Pure-Rust `libm` math across all targets.
- Canonical trajectory SHA-256 digest hashes every step's `step`, `t_ns`, and sorted state/body telemetry quantized to `1e-9` fixed-point `i128` little-endian bytes (`round(v * 1e9)`).

---

## 6. SHACL / RDF N-Triples Emission (`rdf.rs` & `contracts/sim-spec-v1.yaml`)

- `emit_rdf_nt(&SimManifest) -> String` emits expanded `https://paiml.com/sim#` IRIs with **zero blank nodes**.
- Validated against `contracts/sim-spec-v1.yaml` via `pv shape-validate --shapes contracts/sim-spec-v1.yaml <nt-file>`.

---

## 7. CLI Integration (`apr sim`)

- `apr sim validate <path>`: auto-detects `sim_version: "1.0"` and validates schema, expressions, repair DAG, `.apr` weights SHA-256, and parameter invariants.
- `apr sim run <path> [--seed N] [-v]`: auto-detects `sim_version: "1.0"`, runs deterministic fixed-step simulation, checks all runtime invariants in Strict mode, and prints telemetry + trajectory SHA-256 digest.
- `apr sim repair <path> [--output <path>] [--in-place]`: repairs falsified parameter invariants using the DAG-acyclic fixed-point solver and outputs repaired YAML/JSON.
