# TRAIN-VISUALIZE-UNIFY-001 (`v0.78.0`)

Tracking epic: `paiml/aprender#8662` | Contract: `contracts/train-visualize-unify-v1.yaml`

## 1. Goal

Unify training telemetry, interactive visualizations, simulations, and a sovereign local artifact Hub (`pacha://`) behind one canonical pure-Rust IR (`AppController`) executed deterministically across Browser WASM, TUI, Headless CLI, and MCP.

## 2. Architecture

### 2.1 Canonical `AppController` IR (`TVU-01`, `TVU-02`)
- **`aprender-present-core::app_controller`**:
  - `AppSchema` / `ParamSpec` / `ParamKind` / `ParamValue` validate non-empty unique keys, finite numeric bounds (`min <= max`), enum membership, and refuse `NaN`/`±Inf`.
  - `compute_state_hash` computes a 64-hex BLAKE3 digest over `(schema_name, schema_version, tick, sorted params, sorted metrics)`, normalizing `-0.0` to `+0.0`.
- **`aprender-present-yaml::app_lower`**:
  - `DeclarativeAppController::from_yaml` lowers declarative `app.yaml` into the identical `AppController` implementation as pure-Rust `from_schema`.

### 2.2 Live Training WAL Reduction (`TVU-03`)
- **`aprender-train-protocol::monitor`**:
  - `TrainingMonitorState` deterministically reduces CRC32-verified `SequencedTrainEvent` records (`StateChanged`, `StepMetrics`, `EvalMetrics`, `GpuTelemetry`, `AndonAlert`, `CheckpointSaved`) while enforcing strictly monotonic `seq_id` and preserving the 3-dependency runtime budget (`F-TVU-004`).

### 2.3 Sovereign Local Hub Bundles (`HUB-01`)
- **`aprender-registry::bundle`**:
  - Extends `pacha://` artifact kinds to all 5 classes: `Model`, `Dataset`, `Recipe`, `Space`, and `Visualization`.
  - `BundleManifest` enforces strict relative POSIX path validation (refusing `/`, `..`, `\`, NUL, `.`, empty, and duplicate paths) and computes an order-independent BLAKE3 Merkle root (`verify_integrity`).

## 3. Falsification Matrix

| ID | Invariant | Verification |
|---|---|---|
| `F-TVU-001` | YAML-lowered and Rust-built `AppController` produce identical BLAKE3 `state_hash` | `app_controller_tvu01.rs`, `app_lower_tvu02.rs` |
| `F-TVU-002` | `TrainingMonitorState` enforces monotonic `seq_id` and exact WAL reduction | `monitor_tvu03.rs` |
| `F-TVU-003` | `BundleManifest` refuses path traversal & detects any entry/kind tamper | `bundle_hub01.rs` |
| `F-TVU-004` | `aprender-train-protocol` retains `<= 3` runtime dependencies | `aprender-train-protocol/src/lib.rs` (`f_proto_001_runtime_deps_only`) |
