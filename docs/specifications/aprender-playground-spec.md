# `aprender-playground` Architecture & Roadmap Specification

**Version:** 1.0.0  
**Target Release:** `0.84.0` (Phase 1)  
**Crates:** `aprender-physics`, `aprender-playground`, `aprender-simbake`  
**Provable Contracts:** `contracts/physics-dynamics-v1.yaml`, `contracts/rl-ppo-v1.yaml`

---

## 1. Executive Summary

`aprender-playground` is a pure-Rust reinforcement learning and robotics simulation suite built directly on `aprender-physics` and `aprender-simbake`. It provides deterministic MJCF-backed control environments, vectorized batch stepping, in-process Proximal Policy Optimization (PPO), zero-allocation-friendly policy deployment (`DeployPolicy`), and bit-reproducible trajectory baking (`OPSD1` FCPXML digests via `aprender-simbake`).

Design invariants:
- **Fail-closed numerics:** Every observation, action, reward, hyperparameter, and serialized weight is checked for finiteness and domain bounds; invalid inputs return `PlaygroundError` without silent clamping or panics.
- **Bit-exact determinism:** Per-environment seeding via `SplitMix64` guarantees identical rollouts, updates, and `OPSD1` bake digests for identical seeds.
- **Zero-dependency inference:** `DeployPolicy::act_deterministic` executes on stack scratch buffers (for widths `<= 256`) with zero heap allocations per control tick.

---

## 2. System Architecture

```text
+-----------------------------------------------------------------------+
|                       aprender-playground                             |
|                                                                       |
|  +------------------+   +------------------+   +-------------------+  |
|  | dm_control       |   | env::VecEnv<E>   |   | ppo::PpoTrainer   |  |
|  |  - Cartpole      |-->|  - SplitMix64    |-->|  - MlpActorCritic |  |
|  |  - Pendulum      |   |  - Auto-reset    |   |  - RunningMeanStd |  |
|  |  - Reacher       |   |  - Batch step    |   |  - GAE-Lambda     |  |
|  |  - HalfCheetah   |   +------------------+   |  - Clipped PPO    |  |
|  |  - Walker2d      |                          |  - AdamW + Clip   |  |
|  |  - Hopper        |                          +---------+---------+  |
|  +--------+---------+                                    |            |
|           |                                              v            |
|           | MJCF / step()                      +-------------------+  |
|           v                                    | deploy::          |  |
|  +------------------+                          | DeployPolicy      |  |
|  | aprender-physics |                          |  - Zero-alloc act |  |
|  |  - PhysicsModel  |                          |  - JSON/.apr I/O  |  |
|  |  - PhysicsState  |                          +---------+---------+  |
|  |  - Articulated   |                                    |            |
|  |    Dynamics +    |                                    v            |
|  |    Contact PGS   |                          +-------------------+  |
|  +------------------+                          | bake::            |  |
|                                                | PhysicsBakeAdapter|  |
|                                                |  -> aprender-     |  |
|                                                |     simbake       |  |
|                                                |     (OPSD1 XML)   |  |
|                                                +-------------------+  |
+-----------------------------------------------------------------------+
```

### 2.1 Module Breakdown

| Module | Responsibility | Key Public Types |
|---|---|---|
| `error.rs` | Structured fail-closed error hierarchy & finiteness guards | `PlaygroundError`, `PlaygroundResult<T>` |
| `env.rs` | Core RL environment trait, `SplitMix64` PRNG, synchronous batched runner | `PlaygroundEnv`, `StepOutput`, `StepInfo`, `VecEnv<E>`, `VecBatchStep` |
| `dm_control.rs` | 6 classic-control MJCF benchmarks + smooth tolerance rewards + registry | `CartpoleEnv`, `PendulumEnv`, `ReacherEnv`, `HalfCheetahEnv`, `Walker2dEnv`, `HopperEnv`, `EnvRegistry`, `tolerance` |
| `ppo.rs` | Pure-Rust batched PPO with orthogonal init, Welford RMS, GAE, AdamW | `PpoConfig`, `RunningMeanStd`, `MlpActorCritic`, `RolloutBuffer`, `compute_gae`, `AdamW`, `PpoTrainer` |
| `deploy.rs` | Stack-scratch deterministic inference & `.apr`/JSON policy export | `DeployPolicy`, `DenseLayer`, `DEPLOY_POLICY_FORMAT_VERSION` |
| `bake.rs` | `aprender-simbake::Bakeable` adapter for deterministic rollout baking | `PhysicsBakeAdapter`, `BakeConfig`, `BakeOutput`, `BodyVisual`, `bake_env_rollout` |

---

## 3. Three-Phase Roadmap

### Phase 1 (`0.84.0`) — Classic Control (`dm_control`), Pure-Rust PPO & SIMBAKE Bridge
- **Physics substrate:** CPU articulated rigid-body dynamics (`CRBA`/`RNEA`), unit-quaternion integration, projected Gauss-Seidel (PGS) Coulomb contact solver, MJCF & URDF parsers in `aprender-physics`.
- **Benchmarks:** 6 `dm_control` environments (`CartpoleEnv` swingup & balance, `PendulumEnv`, `ReacherEnv`, `HalfCheetahEnv`, `Walker2dEnv`, `HopperEnv`) via `EnvRegistry`.
- **RL training:** In-process batched `PpoTrainer` with Welford observation normalization, GAE-Lambda, clipped surrogate & clipped value losses, entropy regularization, and decoupled AdamW with global gradient norm clipping.
- **Deployment & baking:** `DeployPolicy` JSON export and `PhysicsBakeAdapter` producing verified `OPSD1` digests via `aprender-simbake`.

### Phase 2 (`0.85.0`) — CUDA PTX 4,096-Env Batching, Go1/G1 Locomotion & SAC
- **GPU batched physics:** `trueno-gpu` PTX kernels executing `4,096` parallel `PhysicsState` instances per device with warp-level contact solving and zero host-device sync inside rollouts.
- **Legged locomotion suite:** Unitree Go1 quadruped and Unitree G1 humanoid MJCF/URDF models with height-field terrain, domain randomization (friction, mass, motor strength, latency), and velocity-tracking rewards.
- **Off-policy RL:** Soft Actor-Critic (SAC) with twin Q-critics, automatic entropy temperature tuning, and GPU-resident replay buffers.

### Phase 3 (`0.86.0`) — Manipulation, GPU Batch Vision & Edge Jetson Deployment
- **Manipulation tasks:** Tabletop grasping, Franka Panda / dual-arm pick-and-place, dexterous in-hand reorientation with signed-distance-field (SDF) mesh contacts.
- **GPU batch vision:** Offscreen Vulkan/PTX raycast RGB-D renderer producing batched `64x64` / `128x128` observations for visuomotor policies.
- **Edge deployment:** `no_std`-compatible `DeployPolicy` execution target with TensorRT / Jetson Orin real-time `500 Hz` control loop verification and hardware-in-the-loop safety envelopes.

---

## 4. Four-Tier Falsification Matrix

Every claim in `aprender-playground` is falsifiable across four verification tiers:

| Tier | Scope | Contract / Mechanism | Falsification Criterion |
|---|---|---|---|
| **Tier 1: Algebraic & Contract Invariants** | `contracts/physics-dynamics-v1.yaml`, `contracts/rl-ppo-v1.yaml` | Mass-matrix SPD (`v^T M v > 0`), unit quaternion norm (`\|\|q\|\| = 1`), Coulomb friction cone (`\|\|f_t\|\| <= mu * f_n`), GAE identities (`lambda=0` TD(0), `lambda=1` MC), PPO surrogate bounds | Any counterexample violating SPD, unit-norm, friction-cone, GAE identity, or clip bound falsifies the kernel |
| **Tier 2: Unit & Property Determinism** | `crates/aprender-playground/src/*.rs` (`#[cfg(test)]`) | Fixed-seed `VecEnv` rollout identity, `DeployPolicy` parity with `MlpActorCritic`, JSON roundtrip exactness, fail-closed rejection of NaN/Inf/bad dims | Any non-deterministic drift between identical seeds or silent acceptance of NaN/Inf falsifies the module |
| **Tier 3: Training Convergence & Energy Stability** | End-to-end PPO benchmarks (`Cartpole`, `Pendulum`, `HalfCheetah`) | Monotonic return improvement over random baseline; bounded mechanical energy on passive free-fall/pendulum trajectories | Failure to improve episode return or unbounded energy blow-up under passive dynamics falsifies the solver/trainer |
| **Tier 4: Reproducible SIMBAKE Artifact Verification** | `bake::bake_env_rollout` + `aprender_simbake::parse_sim_fcpxml` | Bit-exact `OPSD1` digest equality across repeated runs and full FCPXML writer-reader roundtrip | Any digest mismatch or FCPXML refusal (`R6`, `R7`, `R11`, `R12`, `F-16`) falsifies the baking bridge |
