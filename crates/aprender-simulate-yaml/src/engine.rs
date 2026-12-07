//! Deterministic fixed-`dt_ns` simulation & swept-2D game execution engine.
//!
//! - Pure-Rust `libm` math for bit-identical `x86_64`, `aarch64`, and `wasm32` execution
//! - Exact `[0, sub_dt]` -> event -> `[sub_dt, dt]` bisection substep splitting for `kind: simulation`
//! - Swept circle-vs-rect CCD + speed-preserving `pong_elastic` reflection + `.apr` MLP AI brain for `kind: game`
//! - Canonical `1e-9` fixed-point quantized telemetry SHA-256 trajectory digest

use crate::apr_mlp::{decode_base64, AprMlp};
use crate::contracts::{
    evaluate_parameter_contracts, ContractMode, ContractReport, ContractStatus,
};
use crate::error::SimYamlError;
use crate::expression::{canonicalize_f64, CompiledExpr, Value};
use crate::manifest::{
    AiBrainKind, AxisLock, BodyShape, CollisionMode, IntegratorMethod, SimKind, SimManifest,
    WallResponse, WallSide,
};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

const BISECTION_ITERS: usize = 52;
const FIXED_POINT_SCALE: f64 = 1_000_000_000.0;

/// Player input snapshot for a single fixed tick of `kind: game`.
#[derive(Debug, Clone, Copy, Default)]
pub struct PlayerInput {
    /// Vertical keyboard axis in `[-1.0, 1.0]`.
    pub vertical: f64,
    /// Optional pointer Y coordinate in arena units.
    pub pointer_y: Option<f64>,
}

/// Live body state for `kind: game`.
#[derive(Debug, Clone)]
pub struct BodyState {
    /// Body identifier.
    pub id: String,
    /// Geometry kind.
    pub shape: BodyShape,
    /// Radius (for `Circle`).
    pub radius: f64,
    /// `[width, height]` (for `Rect`).
    pub size: [f64; 2],
    /// Current `[x, y]` position.
    pub pos: [f64; 2],
    /// Current `[vx, vy]` velocity.
    pub vel: [f64; 2],
    /// Initial `[x, y]` position for goal resets.
    pub init_pos: [f64; 2],
    /// Initial `[vx, vy]` velocity for goal resets.
    pub init_vel: [f64; 2],
    /// Optional axis lock.
    pub axis_lock: Option<AxisLock>,
}

impl BodyState {
    /// Euclidean speed `hypot(vx, vy)` via `libm`.
    #[must_use]
    pub fn speed(&self) -> f64 {
        libm::hypot(self.vel[0], self.vel[1])
    }
}

/// Snapshot of a single executed step.
#[derive(Debug, Clone)]
pub struct StepTelemetry {
    /// Step index (`0` = initial state, `k` after `k` steps).
    pub step: u64,
    /// Exact integer nanosecond simulation time `step * dt_ns`.
    pub t_ns: u64,
    /// Contract evaluation report for this tick.
    pub contracts: ContractReport,
}

struct CompiledEvent {
    when: CompiledExpr,
    guard: Option<CompiledExpr>,
    assign: Vec<(String, CompiledExpr)>,
}

struct CompiledContract {
    id: String,
    expr: CompiledExpr,
}

struct CompiledCollision {
    body_a: usize,
    body_b: usize,
    mode: CollisionMode,
    restitution: CompiledExpr,
    max_deflect_rad: f64,
}

struct CompiledControl {
    target: usize,
    speed: CompiledExpr,
}

struct LoadedAiBrain {
    target: usize,
    kind: AiBrainKind,
    mlp: Option<AprMlp>,
    inputs: Vec<String>,
    output_axes: Vec<usize>,
    norm_mean: Vec<f64>,
    norm_std: Vec<f64>,
    output_scale: CompiledExpr,
}

#[derive(Debug, Clone, Copy)]
enum GameHit {
    Paddle { col_idx: usize, nx: f64 },
    Wall { wall_idx: usize },
}

/// Deterministic fixed-step simulation & game runtime.
pub struct SimEngine {
    manifest: SimManifest,
    mode: ContractMode,
    step: u64,
    t_ns: u64,
    hasher: Sha256,
    last_contracts: ContractReport,
    // Simulation state
    state_keys: Vec<String>,
    state_vals: BTreeMap<String, f64>,
    derived_order: Vec<(String, CompiledExpr)>,
    deriv_exprs: Vec<(String, CompiledExpr)>,
    events: Vec<CompiledEvent>,
    // Game state
    bodies: Vec<BodyState>,
    body_index: BTreeMap<String, usize>,
    collisions: Vec<CompiledCollision>,
    controls: Vec<CompiledControl>,
    ai_brain: Option<LoadedAiBrain>,
    scores: BTreeMap<String, u64>,
    tunneled: bool,
    // Shared contracts
    contracts: Vec<CompiledContract>,
}

impl SimEngine {
    /// Construct and initialize a deterministic engine from a validated manifest.
    pub fn new(manifest: SimManifest, mode: ContractMode) -> Result<Self, SimYamlError> {
        manifest.validate()?;
        let param_report = evaluate_parameter_contracts(&manifest, mode)?;
        let contracts = compile_contracts(&manifest)?;

        let mut engine = Self {
            manifest,
            mode,
            step: 0,
            t_ns: 0,
            hasher: Sha256::new(),
            last_contracts: param_report,
            state_keys: Vec::new(),
            state_vals: BTreeMap::new(),
            derived_order: Vec::new(),
            deriv_exprs: Vec::new(),
            events: Vec::new(),
            bodies: Vec::new(),
            body_index: BTreeMap::new(),
            collisions: Vec::new(),
            controls: Vec::new(),
            ai_brain: None,
            scores: BTreeMap::new(),
            tunneled: false,
            contracts,
        };

        match engine.manifest.kind {
            SimKind::Simulation => engine.init_simulation()?,
            SimKind::Game => engine.init_game()?,
        }

        engine.hash_current_state();
        engine.last_contracts = engine.eval_all_contracts()?;
        Ok(engine)
    }

    /// Access the underlying manifest.
    #[must_use]
    pub fn manifest(&self) -> &SimManifest {
        &self.manifest
    }

    /// Current step count.
    #[must_use]
    pub const fn step_count(&self) -> u64 {
        self.step
    }

    /// Current exact integer nanosecond clock.
    #[must_use]
    pub const fn time_ns(&self) -> u64 {
        self.t_ns
    }

    /// Current simulation time in seconds.
    #[must_use]
    pub fn time_secs(&self) -> f64 {
        (self.t_ns as f64) * 1e-9
    }

    /// Current ODE state map (`kind: simulation`).
    #[must_use]
    pub fn state(&self) -> &BTreeMap<String, f64> {
        &self.state_vals
    }

    /// Current rigid bodies (`kind: game`).
    #[must_use]
    pub fn bodies(&self) -> &[BodyState] {
        &self.bodies
    }

    /// Current scores (`kind: game`).
    #[must_use]
    pub fn scores(&self) -> &BTreeMap<String, u64> {
        &self.scores
    }

    /// Whether any collision tunneled (`kind: game`).
    #[must_use]
    pub const fn tunneled(&self) -> bool {
        self.tunneled
    }

    /// Most recent contract evaluation report.
    #[must_use]
    pub fn last_contracts(&self) -> &ContractReport {
        &self.last_contracts
    }

    /// Canonical `1e-9` fixed-point quantized trajectory SHA-256 hex digest.
    #[must_use]
    pub fn trajectory_sha256(&self) -> String {
        let digest = self.hasher.clone().finalize();
        let mut hex = String::with_capacity(64);
        for byte in digest {
            use std::fmt::Write as _;
            let _ = write!(&mut hex, "{byte:02x}");
        }
        hex
    }

    /// Advance the simulation or game by one exact `dt_ns` tick.
    pub fn step_once(&mut self, input: PlayerInput) -> Result<StepTelemetry, SimYamlError> {
        let dt_ns = self.manifest.integrator.dt_ns;
        let dt = (dt_ns as f64) * 1e-9;

        match self.manifest.kind {
            SimKind::Simulation => self.step_simulation(dt)?,
            SimKind::Game => self.step_game(dt, input)?,
        }

        self.step = self.step.saturating_add(1);
        self.t_ns = self.t_ns.saturating_add(dt_ns);
        self.hash_current_state();

        let report = self.eval_all_contracts()?;
        self.last_contracts = report.clone();
        Ok(StepTelemetry {
            step: self.step,
            t_ns: self.t_ns,
            contracts: report,
        })
    }

    /// Run `steps` consecutive fixed ticks with default input.
    pub fn run_steps(&mut self, steps: u64) -> Result<StepTelemetry, SimYamlError> {
        let mut last = StepTelemetry {
            step: self.step,
            t_ns: self.t_ns,
            contracts: self.last_contracts.clone(),
        };
        for _ in 0..steps {
            last = self.step_once(PlayerInput::default())?;
        }
        Ok(last)
    }

    fn init_simulation(&mut self) -> Result<(), SimYamlError> {
        self.state_keys = self.manifest.state.keys().cloned().collect();
        let params = &self.manifest.parameters;
        let lookup = |sym: &str| -> Result<Value, SimYamlError> {
            params.get(sym).map(|p| Value::Num(p.value)).ok_or_else(|| {
                SimYamlError::UnknownSymbol {
                    symbol: sym.to_string(),
                    expr: "state.init".to_string(),
                }
            })
        };
        for (k, spec) in &self.manifest.state {
            let expr = CompiledExpr::parse(&spec.init)?;
            let val = expr.eval_f64(&lookup)?;
            self.state_vals.insert(k.clone(), val);
        }
        self.derived_order = topo_sort_derived(&self.manifest.derived)?;
        for k in &self.state_keys {
            let expr_str =
                self.manifest
                    .deriv
                    .get(k)
                    .ok_or_else(|| SimYamlError::InvalidField {
                        field: format!("deriv.{k}"),
                        reason: "missing derivative".to_string(),
                    })?;
            self.deriv_exprs
                .push((k.clone(), CompiledExpr::parse(expr_str)?));
        }
        for ev in &self.manifest.events {
            let when = CompiledExpr::parse(&ev.when)?;
            let guard = ev
                .guard_expr
                .as_deref()
                .map(CompiledExpr::parse)
                .transpose()?;
            let mut assign = Vec::with_capacity(ev.assign.len());
            for (k, rhs) in &ev.assign {
                assign.push((k.clone(), CompiledExpr::parse(rhs)?));
            }
            self.events.push(CompiledEvent {
                when,
                guard,
                assign,
            });
        }
        Ok(())
    }

    fn init_game(&mut self) -> Result<(), SimYamlError> {
        let params = &self.manifest.parameters;
        let lookup = |sym: &str| -> Result<Value, SimYamlError> {
            params.get(sym).map(|p| Value::Num(p.value)).ok_or_else(|| {
                SimYamlError::UnknownSymbol {
                    symbol: sym.to_string(),
                    expr: "body.vel".to_string(),
                }
            })
        };
        for (idx, b) in self.manifest.bodies.iter().enumerate() {
            let vel = if let Some([vx_e, vy_e]) = &b.vel {
                [
                    CompiledExpr::parse(vx_e)?.eval_f64(&lookup)?,
                    CompiledExpr::parse(vy_e)?.eval_f64(&lookup)?,
                ]
            } else {
                [0.0, 0.0]
            };
            self.body_index.insert(b.id.clone(), idx);
            self.bodies.push(BodyState {
                id: b.id.clone(),
                shape: b.shape,
                radius: b.radius.unwrap_or(0.0),
                size: b.size.unwrap_or([0.0, 0.0]),
                pos: b.pos,
                vel,
                init_pos: b.pos,
                init_vel: vel,
                axis_lock: b.axis_lock,
            });
        }
        if let Some(arena) = &self.manifest.arena {
            for wall in &arena.walls {
                if let Some(side) = &wall.award_score {
                    self.scores.insert(side.clone(), 0);
                }
            }
        }
        for col in &self.manifest.collisions {
            let body_a =
                *self
                    .body_index
                    .get(&col.pair[0])
                    .ok_or_else(|| SimYamlError::InvalidField {
                        field: "collisions.pair".to_string(),
                        reason: format!("unknown body `{}`", col.pair[0]),
                    })?;
            let body_b =
                *self
                    .body_index
                    .get(&col.pair[1])
                    .ok_or_else(|| SimYamlError::InvalidField {
                        field: "collisions.pair".to_string(),
                        reason: format!("unknown body `{}`", col.pair[1]),
                    })?;
            self.collisions.push(CompiledCollision {
                body_a,
                body_b,
                mode: col.mode,
                restitution: CompiledExpr::parse(&col.restitution)?,
                max_deflect_rad: col.max_deflect_rad.unwrap_or(1.05),
            });
        }
        for ctrl in &self.manifest.controls {
            let target =
                *self
                    .body_index
                    .get(&ctrl.target)
                    .ok_or_else(|| SimYamlError::InvalidField {
                        field: "controls.target".to_string(),
                        reason: format!("unknown body `{}`", ctrl.target),
                    })?;
            self.controls.push(CompiledControl {
                target,
                speed: CompiledExpr::parse(&ctrl.speed)?,
            });
        }
        if let Some(brain) = &self.manifest.ai_brain {
            self.ai_brain = Some(load_ai_brain(brain, &self.body_index)?);
        }
        Ok(())
    }

    fn step_simulation(&mut self, dt: f64) -> Result<(), SimYamlError> {
        let max_substeps = self.manifest.integrator.max_substeps as usize;
        let mut t_cur = self.time_secs();
        let mut rem_dt = dt;
        let mut cur = self.state_vals.clone();

        for _ in 0..max_substeps {
            if rem_dt <= 1e-15 {
                break;
            }
            let (next_state, next_t, next_rem, done) =
                self.step_simulation_substep(&cur, t_cur, rem_dt)?;
            cur = next_state;
            t_cur = next_t;
            rem_dt = next_rem;
            if done {
                break;
            }
        }

        self.state_vals = cur;
        Ok(())
    }

    fn step_simulation_substep(
        &self,
        cur: &BTreeMap<String, f64>,
        t_cur: f64,
        rem_dt: f64,
    ) -> Result<(BTreeMap<String, f64>, f64, f64, bool), SimYamlError> {
        let next = self.integrate_smooth(cur, t_cur, rem_dt)?;
        let triggered = self.find_triggered_events(&next, t_cur + rem_dt)?;
        if triggered.is_empty() {
            return Ok((next, t_cur + rem_dt, 0.0, true));
        }
        if self.manifest.integrator.exact_event_clamping {
            let (ev_idx, sub_dt, hit_state) =
                self.find_earliest_event(cur, t_cur, rem_dt, &triggered)?;
            let after = self.apply_event(&hit_state, t_cur + sub_dt, ev_idx)?;
            let nt = canonicalize_f64(t_cur + sub_dt, "substep t_cur")?;
            let nrem = canonicalize_f64((rem_dt - sub_dt).max(0.0), "substep rem_dt")?;
            let stuck = sub_dt <= 1e-15 && self.eval_event_when(&after, nt, ev_idx)?;
            Ok((after, nt, nrem, stuck))
        } else {
            let after = self.apply_event(&next, t_cur + rem_dt, triggered[0])?;
            Ok((after, t_cur + rem_dt, 0.0, true))
        }
    }

    fn integrate_smooth(
        &self,
        state: &BTreeMap<String, f64>,
        t_start: f64,
        dt: f64,
    ) -> Result<BTreeMap<String, f64>, SimYamlError> {
        match self.manifest.integrator.method {
            IntegratorMethod::Rk4 => self.rk4_step(state, t_start, dt),
            IntegratorMethod::SymplecticEuler => self.midpoint_step(state, t_start, dt),
            IntegratorMethod::VelocityVerlet => Err(SimYamlError::UnsupportedIntegrator {
                method: "velocity_verlet".to_string(),
                kind: "simulation".to_string(),
            }),
        }
    }

    fn rk4_step(
        &self,
        s0: &BTreeMap<String, f64>,
        t0: f64,
        dt: f64,
    ) -> Result<BTreeMap<String, f64>, SimYamlError> {
        let k1 = self.eval_derivs(s0, t0)?;
        let s1 = add_scaled(s0, &k1, 0.5 * dt)?;
        let k2 = self.eval_derivs(&s1, t0 + 0.5 * dt)?;
        let s2 = add_scaled(s0, &k2, 0.5 * dt)?;
        let k3 = self.eval_derivs(&s2, t0 + 0.5 * dt)?;
        let s3 = add_scaled(s0, &k3, dt)?;
        let k4 = self.eval_derivs(&s3, t0 + dt)?;

        let mut out = BTreeMap::new();
        for (idx, key) in self.state_keys.iter().enumerate() {
            let v0 = s0.get(key).copied().unwrap_or(0.0);
            let dv = (dt / 6.0) * (k1[idx] + 2.0 * k2[idx] + 2.0 * k3[idx] + k4[idx]);
            out.insert(key.clone(), canonicalize_f64(v0 + dv, key)?);
        }
        Ok(out)
    }

    fn midpoint_step(
        &self,
        s0: &BTreeMap<String, f64>,
        t0: f64,
        dt: f64,
    ) -> Result<BTreeMap<String, f64>, SimYamlError> {
        let k1 = self.eval_derivs(s0, t0)?;
        let s_mid = add_scaled(s0, &k1, 0.5 * dt)?;
        let k2 = self.eval_derivs(&s_mid, t0 + 0.5 * dt)?;
        add_scaled(s0, &k2, dt)
    }

    fn eval_derived(
        &self,
        state: &BTreeMap<String, f64>,
        t_eval: f64,
    ) -> Result<BTreeMap<String, f64>, SimYamlError> {
        let mut derived = BTreeMap::new();
        for (name, expr) in &self.derived_order {
            let val = self.eval_sim_f64(expr, state, &derived, t_eval)?;
            derived.insert(name.clone(), val);
        }
        Ok(derived)
    }

    fn eval_derivs(
        &self,
        state: &BTreeMap<String, f64>,
        t_eval: f64,
    ) -> Result<Vec<f64>, SimYamlError> {
        let derived = self.eval_derived(state, t_eval)?;
        let mut out = Vec::with_capacity(self.deriv_exprs.len());
        for (_, expr) in &self.deriv_exprs {
            out.push(self.eval_sim_f64(expr, state, &derived, t_eval)?);
        }
        Ok(out)
    }

    fn find_triggered_events(
        &self,
        state: &BTreeMap<String, f64>,
        t_eval: f64,
    ) -> Result<Vec<usize>, SimYamlError> {
        let mut triggered = Vec::new();
        for idx in 0..self.events.len() {
            if self.eval_event_when(state, t_eval, idx)? {
                triggered.push(idx);
            }
        }
        Ok(triggered)
    }

    fn find_earliest_event(
        &self,
        s_start: &BTreeMap<String, f64>,
        t_start: f64,
        rem_dt: f64,
        triggered: &[usize],
    ) -> Result<(usize, f64, BTreeMap<String, f64>), SimYamlError> {
        let mut best: Option<(usize, f64, BTreeMap<String, f64>)> = None;
        for &ev_idx in triggered {
            let (sub_dt, hit) = if self.events[ev_idx].guard.is_some() {
                self.bisect_event(s_start, t_start, rem_dt, ev_idx)?
            } else {
                (rem_dt, self.integrate_smooth(s_start, t_start, rem_dt)?)
            };
            if best.as_ref().is_none_or(|(_, b_dt, _)| sub_dt < *b_dt) {
                best = Some((ev_idx, sub_dt, hit));
            }
        }
        best.ok_or_else(|| SimYamlError::InvalidField {
            field: "events".to_string(),
            reason: "no triggered event resolved".to_string(),
        })
    }

    fn eval_event_when(
        &self,
        state: &BTreeMap<String, f64>,
        t_eval: f64,
        ev_idx: usize,
    ) -> Result<bool, SimYamlError> {
        let derived = self.eval_derived(state, t_eval)?;
        let lookup = |sym: &str| self.lookup_sim_symbol(sym, state, &derived, t_eval);
        self.events[ev_idx].when.eval_bool(&lookup)
    }

    fn eval_event_guard(
        &self,
        state: &BTreeMap<String, f64>,
        t_eval: f64,
        ev_idx: usize,
    ) -> Result<f64, SimYamlError> {
        let Some(guard) = &self.events[ev_idx].guard else {
            return Ok(0.0);
        };
        let derived = self.eval_derived(state, t_eval)?;
        self.eval_sim_f64(guard, state, &derived, t_eval)
    }

    fn bisect_event(
        &self,
        s_start: &BTreeMap<String, f64>,
        t_start: f64,
        rem_dt: f64,
        ev_idx: usize,
    ) -> Result<(f64, BTreeMap<String, f64>), SimYamlError> {
        let g0 = self.eval_event_guard(s_start, t_start, ev_idx)?;
        if g0 == 0.0 || self.eval_event_when(s_start, t_start, ev_idx)? {
            return Ok((0.0, s_start.clone()));
        }
        let mut lo = 0.0;
        let mut hi = rem_dt;
        for _ in 0..BISECTION_ITERS {
            let mid = 0.5 * (lo + hi);
            let s_mid = self.integrate_smooth(s_start, t_start, mid)?;
            let g_mid = self.eval_event_guard(&s_mid, t_start + mid, ev_idx)?;
            if (g0 > 0.0 && g_mid > 0.0) || (g0 < 0.0 && g_mid < 0.0) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let sub_dt = 0.5 * (lo + hi);
        let hit = self.integrate_smooth(s_start, t_start, sub_dt)?;
        Ok((sub_dt, hit))
    }

    fn apply_event(
        &self,
        state: &BTreeMap<String, f64>,
        t_eval: f64,
        ev_idx: usize,
    ) -> Result<BTreeMap<String, f64>, SimYamlError> {
        let derived = self.eval_derived(state, t_eval)?;
        let mut next = state.clone();
        for (target, rhs) in &self.events[ev_idx].assign {
            let val = self.eval_sim_f64(rhs, state, &derived, t_eval)?;
            next.insert(target.clone(), val);
        }
        Ok(next)
    }

    fn eval_sim_f64(
        &self,
        expr: &CompiledExpr,
        state: &BTreeMap<String, f64>,
        derived: &BTreeMap<String, f64>,
        t_eval: f64,
    ) -> Result<f64, SimYamlError> {
        let lookup = |sym: &str| self.lookup_sim_symbol(sym, state, derived, t_eval);
        expr.eval_f64(&lookup)
    }

    fn lookup_sim_symbol(
        &self,
        sym: &str,
        state: &BTreeMap<String, f64>,
        derived: &BTreeMap<String, f64>,
        t_eval: f64,
    ) -> Result<Value, SimYamlError> {
        if sym == "t" {
            return Ok(Value::Num(t_eval));
        }
        if sym == "step" {
            return Ok(Value::Num(self.step as f64));
        }
        if let Some(&v) = state.get(sym) {
            return Ok(Value::Num(v));
        }
        if let Some(&v) = derived.get(sym) {
            return Ok(Value::Num(v));
        }
        if let Some(p) = self.manifest.parameters.get(sym) {
            return Ok(Value::Num(p.value));
        }
        Err(SimYamlError::UnknownSymbol {
            symbol: sym.to_string(),
            expr: "simulation".to_string(),
        })
    }

    fn step_game(&mut self, dt: f64, input: PlayerInput) -> Result<(), SimYamlError> {
        self.apply_controls(input)?;
        self.apply_ai_brain()?;
        self.integrate_paddles(dt)?;
        self.integrate_dynamic_bodies_swept(dt)?;
        Ok(())
    }

    fn apply_controls(&mut self, input: PlayerInput) -> Result<(), SimYamlError> {
        let lookup_fn = |sym: &str| self.lookup_game_symbol(sym);
        let mut cmds = Vec::with_capacity(self.controls.len());
        for ctrl in &self.controls {
            let speed = ctrl.speed.eval_f64(&lookup_fn)?;
            cmds.push((ctrl.target, speed));
        }
        for (target, speed) in cmds {
            let body = &mut self.bodies[target];
            if let Some(py) = input.pointer_y {
                let diff = py - body.pos[1];
                let vy = (diff * 12.0).clamp(-speed, speed);
                body.vel[1] = canonicalize_f64(vy, "control.pointer_y")?;
            } else {
                let vy = input.vertical.clamp(-1.0, 1.0) * speed;
                body.vel[1] = canonicalize_f64(vy, "control.vertical")?;
            }
        }
        Ok(())
    }

    fn apply_ai_brain(&mut self) -> Result<(), SimYamlError> {
        let Some(brain) = &self.ai_brain else {
            return Ok(());
        };
        let raw_inputs = self.collect_ai_inputs(&brain.inputs)?;
        let scale = brain
            .output_scale
            .eval_f64(&|sym| self.lookup_game_symbol(sym))?;
        let cmds = compute_ai_outputs(brain, &raw_inputs, self.bodies[brain.target].pos[1], scale)?;
        let target = brain.target;
        let axes = brain.output_axes.clone();
        if cmds.len() < axes.len() {
            return Err(SimYamlError::InvalidAprModel(format!(
                "AI brain produced {} outputs for {} output bindings",
                cmds.len(),
                axes.len()
            )));
        }
        for (i, axis) in axes.into_iter().enumerate() {
            let val = cmds[i].clamp(-scale, scale);
            self.bodies[target].vel[axis] = canonicalize_f64(val, "ai_brain.cmd")?;
        }
        Ok(())
    }

    fn collect_ai_inputs(&self, inputs: &[String]) -> Result<Vec<f64>, SimYamlError> {
        let mut raw = Vec::with_capacity(inputs.len());
        for sym in inputs {
            raw.push(self.lookup_game_symbol(sym)?.as_num(sym)?);
        }
        Ok(raw)
    }

    fn integrate_paddles(&mut self, dt: f64) -> Result<(), SimYamlError> {
        let Some(arena) = &self.manifest.arena else {
            return Ok(());
        };
        let [x0, x1, y0, y1] = arena.bounds;
        for body in &mut self.bodies {
            match body.axis_lock {
                Some(AxisLock::Y) => {
                    let hh = 0.5 * body.size[1];
                    let ny = (body.pos[1] + body.vel[1] * dt).clamp(y0 + hh, y1 - hh);
                    body.pos[1] = canonicalize_f64(ny, "paddle.y")?;
                }
                Some(AxisLock::X) => {
                    let hw = 0.5 * body.size[0];
                    let nx = (body.pos[0] + body.vel[0] * dt).clamp(x0 + hw, x1 - hw);
                    body.pos[0] = canonicalize_f64(nx, "paddle.x")?;
                }
                None => {}
            }
        }
        Ok(())
    }

    fn integrate_dynamic_bodies_swept(&mut self, dt: f64) -> Result<(), SimYamlError> {
        self.tunneled = false;
        let max_substeps = self.manifest.integrator.max_substeps as usize;
        for idx in 0..self.bodies.len() {
            if self.bodies[idx].axis_lock.is_some() {
                continue;
            }
            self.step_single_dynamic_body(idx, dt, max_substeps)?;
            self.check_post_step_tunneling(idx);
        }
        Ok(())
    }

    fn step_single_dynamic_body(
        &mut self,
        idx: usize,
        dt: f64,
        max_substeps: usize,
    ) -> Result<(), SimYamlError> {
        let mut rem_dt = dt;
        for _ in 0..max_substeps {
            if rem_dt <= 1e-12 {
                break;
            }
            if let Some((toi, hit)) = self.find_earliest_game_hit(idx, rem_dt) {
                let reset = self.apply_game_hit(idx, hit, toi, rem_dt)?;
                if reset {
                    return Ok(());
                }
                let consumed = (rem_dt * toi).max(if toi == 0.0 { 1e-9 } else { 0.0 });
                rem_dt = canonicalize_f64((rem_dt - consumed).max(0.0), "swept rem_dt")?;
            } else {
                self.advance_body_free(idx, rem_dt)?;
                rem_dt = 0.0;
                break;
            }
        }
        if rem_dt > 1e-12 {
            self.tunneled = true;
            self.advance_body_free(idx, rem_dt)?;
        }
        Ok(())
    }

    fn advance_body_free(&mut self, idx: usize, dt: f64) -> Result<(), SimYamlError> {
        self.bodies[idx].pos[0] = canonicalize_f64(
            self.bodies[idx].pos[0] + self.bodies[idx].vel[0] * dt,
            "body.x",
        )?;
        self.bodies[idx].pos[1] = canonicalize_f64(
            self.bodies[idx].pos[1] + self.bodies[idx].vel[1] * dt,
            "body.y",
        )?;
        Ok(())
    }

    fn find_earliest_game_hit(&self, ball_idx: usize, rem_dt: f64) -> Option<(f64, GameHit)> {
        let mut best: Option<(f64, GameHit)> = None;
        if let Some((toi, col_idx, nx)) = self.find_earliest_paddle_hit(ball_idx, rem_dt) {
            best = Some((toi, GameHit::Paddle { col_idx, nx }));
        }
        if let Some((toi, wall_idx)) = self.find_earliest_wall_hit(ball_idx, rem_dt) {
            if best.is_none_or(|(b_toi, _)| toi < b_toi) {
                best = Some((toi, GameHit::Wall { wall_idx }));
            }
        }
        best
    }

    fn apply_game_hit(
        &mut self,
        idx: usize,
        hit: GameHit,
        toi: f64,
        rem_dt: f64,
    ) -> Result<bool, SimYamlError> {
        match hit {
            GameHit::Paddle { col_idx, nx } => {
                self.resolve_paddle_hit(idx, col_idx, toi, rem_dt, nx)?;
                Ok(false)
            }
            GameHit::Wall { wall_idx } => self.resolve_single_wall(idx, wall_idx, toi, rem_dt),
        }
    }

    fn find_earliest_paddle_hit(&self, ball_idx: usize, rem_dt: f64) -> Option<(f64, usize, f64)> {
        let ball = &self.bodies[ball_idx];
        let mut best: Option<(f64, usize, f64)> = None;

        for (col_idx, col) in self.collisions.iter().enumerate() {
            let Some(other_idx) = other_body_in_pair(col, ball_idx) else {
                continue;
            };
            let rect = &self.bodies[other_idx];
            if rect.shape != BodyShape::Rect {
                continue;
            }
            let dx = ball.vel[0] * rem_dt;
            let dy = ball.vel[1] * rem_dt;
            let hw = 0.5 * rect.size[0] + ball.radius;
            let hh = 0.5 * rect.size[1] + ball.radius;
            if let Some((toi, nx)) = swept_point_aabb(
                ball.pos[0],
                ball.pos[1],
                dx,
                dy,
                rect.pos[0] - hw,
                rect.pos[0] + hw,
                rect.pos[1] - hh,
                rect.pos[1] + hh,
            ) {
                if best.is_none_or(|(b_toi, _, _)| toi < b_toi) {
                    best = Some((toi, col_idx, nx));
                }
            }
        }
        best
    }

    fn find_earliest_wall_hit(&self, ball_idx: usize, rem_dt: f64) -> Option<(f64, usize)> {
        let arena = self.manifest.arena.as_ref()?;
        let body = &self.bodies[ball_idx];
        let mut best: Option<(f64, usize)> = None;
        for (wall_idx, wall) in arena.walls.iter().enumerate() {
            if let Some(toi) = swept_wall_toi(body, wall.side, arena.bounds, rem_dt) {
                if best.is_none_or(|(b_toi, _)| toi < b_toi) {
                    best = Some((toi, wall_idx));
                }
            }
        }
        best
    }

    fn resolve_single_wall(
        &mut self,
        idx: usize,
        wall_idx: usize,
        toi: f64,
        rem_dt: f64,
    ) -> Result<bool, SimYamlError> {
        let Some(arena) = self.manifest.arena.clone() else {
            return Ok(false);
        };
        let wall = &arena.walls[wall_idx];
        self.advance_body_free(idx, rem_dt * toi)?;
        match wall.response {
            WallResponse::Elastic => {
                apply_elastic_wall(
                    &mut self.bodies[idx],
                    wall.side,
                    arena.bounds,
                    wall.restitution.unwrap_or(1.0),
                )?;
                Ok(false)
            }
            WallResponse::Goal => {
                self.apply_goal_wall(wall.award_score.as_deref(), wall.reset_entity.as_deref());
                Ok(true)
            }
        }
    }

    fn check_post_step_tunneling(&mut self, ball_idx: usize) {
        if self.escaped_elastic_walls(ball_idx) || self.inside_any_paddle(ball_idx) {
            self.tunneled = true;
        }
    }

    fn escaped_elastic_walls(&self, ball_idx: usize) -> bool {
        let Some(arena) = &self.manifest.arena else {
            return false;
        };
        let ball = &self.bodies[ball_idx];
        let [x0, x1, y0, y1] = arena.bounds;
        arena.walls.iter().any(|wall| {
            wall.response == WallResponse::Elastic
                && match wall.side {
                    WallSide::Top => ball.pos[1] + ball.radius > y1 + 1e-4,
                    WallSide::Bottom => ball.pos[1] - ball.radius < y0 - 1e-4,
                    WallSide::Left => ball.pos[0] - ball.radius < x0 - 1e-4,
                    WallSide::Right => ball.pos[0] + ball.radius > x1 + 1e-4,
                }
        })
    }

    fn inside_any_paddle(&self, ball_idx: usize) -> bool {
        let ball = &self.bodies[ball_idx];
        self.collisions.iter().any(|col| {
            let Some(other_idx) = other_body_in_pair(col, ball_idx) else {
                return false;
            };
            let rect = &self.bodies[other_idx];
            if rect.shape != BodyShape::Rect {
                return false;
            }
            let hw = 0.5 * rect.size[0] + ball.radius - 1e-4;
            let hh = 0.5 * rect.size[1] + ball.radius - 1e-4;
            libm::fabs(ball.pos[0] - rect.pos[0]) < hw && libm::fabs(ball.pos[1] - rect.pos[1]) < hh
        })
    }

    fn resolve_paddle_hit(
        &mut self,
        ball_idx: usize,
        col_idx: usize,
        toi: f64,
        rem_dt: f64,
        nx: f64,
    ) -> Result<(), SimYamlError> {
        let col = &self.collisions[col_idx];
        let rect_idx = if col.body_a == ball_idx {
            col.body_b
        } else {
            col.body_a
        };
        let rest = col
            .restitution
            .eval_f64(&|sym| self.lookup_game_symbol(sym))?;
        let mode = col.mode;
        let max_deflect = col.max_deflect_rad;

        let rect_pos = self.bodies[rect_idx].pos;
        let rect_size = self.bodies[rect_idx].size;
        let ball = &mut self.bodies[ball_idx];

        let hit_x = ball.pos[0] + ball.vel[0] * rem_dt * toi;
        let hit_y = ball.pos[1] + ball.vel[1] * rem_dt * toi;
        let dir_x = if nx != 0.0 {
            nx
        } else if ball.vel[0] < 0.0 {
            1.0
        } else {
            -1.0
        };
        let hw = 0.5 * rect_size[0] + ball.radius;
        ball.pos[0] = canonicalize_f64(rect_pos[0] + dir_x * (hw + 1e-6), "ball.hit_x")?;
        ball.pos[1] = canonicalize_f64(hit_y, "ball.hit_y")?;

        let speed_in = ball.speed();
        let speed_out = canonicalize_f64(speed_in * rest, "ball.speed_out")?;
        match mode {
            CollisionMode::PongElastic => {
                let hh = 0.5 * rect_size[1] + ball.radius;
                let rel_y = ((hit_y - rect_pos[1]) / hh).clamp(-1.0, 1.0);
                let angle = rel_y * max_deflect;
                ball.vel[0] = canonicalize_f64(dir_x * speed_out * libm::cos(angle), "ball.vx")?;
                ball.vel[1] = canonicalize_f64(speed_out * libm::sin(angle), "ball.vy")?;
            }
            CollisionMode::Elastic => {
                ball.vel[0] = canonicalize_f64(-ball.vel[0] * rest, "ball.vx")?;
                ball.vel[1] = canonicalize_f64(ball.vel[1] * rest, "ball.vy")?;
            }
        }
        let _ = hit_x;
        Ok(())
    }

    fn apply_goal_wall(&mut self, award_score: Option<&str>, reset_entity: Option<&str>) {
        if let Some(side) = award_score {
            *self.scores.entry(side.to_string()).or_insert(0) += 1;
        }
        if let Some(reset_id) = reset_entity {
            if let Some(&r_idx) = self.body_index.get(reset_id) {
                let body = &mut self.bodies[r_idx];
                body.pos = body.init_pos;
                body.vel = body.init_vel;
            }
        }
    }

    fn lookup_game_symbol(&self, sym: &str) -> Result<Value, SimYamlError> {
        if let Some(v) = self.lookup_game_builtin_or_param(sym) {
            return Ok(v);
        }
        if let Some((body_id, field)) = sym.split_once('.') {
            if let Some(v) = self.lookup_body_field(body_id, field) {
                return Ok(Value::Num(v));
            }
        }
        Err(SimYamlError::UnknownSymbol {
            symbol: sym.to_string(),
            expr: "game".to_string(),
        })
    }

    fn lookup_game_builtin_or_param(&self, sym: &str) -> Option<Value> {
        if sym == "t" {
            return Some(Value::Num(self.time_secs()));
        }
        if sym == "step" {
            return Some(Value::Num(self.step as f64));
        }
        if sym == "collision.tunneled" {
            return Some(Value::Bool(self.tunneled));
        }
        if let Some(p) = self.manifest.parameters.get(sym) {
            return Some(Value::Num(p.value));
        }
        if let Some(side) = sym.strip_prefix("score.") {
            return Some(Value::Num(
                self.scores.get(side).copied().unwrap_or(0) as f64
            ));
        }
        None
    }

    fn lookup_body_field(&self, body_id: &str, field: &str) -> Option<f64> {
        let &idx = self.body_index.get(body_id)?;
        let b = &self.bodies[idx];
        match field {
            "x" => Some(b.pos[0]),
            "y" => Some(b.pos[1]),
            "vx" => Some(b.vel[0]),
            "vy" => Some(b.vel[1]),
            "speed" => Some(b.speed()),
            _ => None,
        }
    }

    fn eval_all_contracts(&self) -> Result<ContractReport, SimYamlError> {
        let mut statuses = Vec::with_capacity(self.contracts.len());
        let t_now = self.time_secs();
        let derived = if self.manifest.kind == SimKind::Simulation {
            self.eval_derived(&self.state_vals, t_now)?
        } else {
            BTreeMap::new()
        };

        for c in &self.contracts {
            let (passed, lhs, rhs, residual) = match self.manifest.kind {
                SimKind::Simulation => c.expr.eval_contract_detail(&|sym| {
                    self.lookup_sim_symbol(sym, &self.state_vals, &derived, t_now)
                })?,
                SimKind::Game => c
                    .expr
                    .eval_contract_detail(&|sym| self.lookup_game_symbol(sym))?,
            };
            if passed {
                statuses.push(ContractStatus::Ok { id: c.id.clone() });
            } else {
                if self.mode == ContractMode::Strict {
                    return Err(SimYamlError::ContractFalsified {
                        id: c.id.clone(),
                        expr: c.expr.source().to_string(),
                        lhs,
                        rhs,
                        residual,
                    });
                }
                statuses.push(ContractStatus::Falsified {
                    id: c.id.clone(),
                    expr: c.expr.source().to_string(),
                    lhs,
                    rhs,
                    residual,
                });
            }
        }
        Ok(ContractReport { statuses })
    }

    fn hash_current_state(&mut self) {
        self.hasher.update(self.step.to_le_bytes());
        self.hasher.update(self.t_ns.to_le_bytes());
        match self.manifest.kind {
            SimKind::Simulation => {
                for &v in self.state_vals.values() {
                    let q = quantize_1e9(v);
                    self.hasher.update(q.to_le_bytes());
                }
            }
            SimKind::Game => {
                for b in &self.bodies {
                    for v in [b.pos[0], b.pos[1], b.vel[0], b.vel[1]] {
                        self.hasher.update(quantize_1e9(v).to_le_bytes());
                    }
                }
                for &s in self.scores.values() {
                    self.hasher.update(s.to_le_bytes());
                }
                self.hasher.update([u8::from(self.tunneled)]);
            }
        }
    }
}

fn quantize_1e9(v: f64) -> i128 {
    libm::round(v * FIXED_POINT_SCALE) as i128
}

fn add_scaled(
    base: &BTreeMap<String, f64>,
    derivs: &[f64],
    scale: f64,
) -> Result<BTreeMap<String, f64>, SimYamlError> {
    let mut out = BTreeMap::new();
    for ((k, &v), &d) in base.iter().zip(derivs.iter()) {
        out.insert(k.clone(), canonicalize_f64(v + d * scale, k)?);
    }
    Ok(out)
}

fn compile_contracts(manifest: &SimManifest) -> Result<Vec<CompiledContract>, SimYamlError> {
    let mut out = Vec::with_capacity(manifest.contracts.len());
    for c in &manifest.contracts {
        out.push(CompiledContract {
            id: c.id.clone(),
            expr: CompiledExpr::parse(&c.expr)?,
        });
    }
    Ok(out)
}

fn apply_elastic_wall(
    body: &mut BodyState,
    side: WallSide,
    [x0, x1, y0, y1]: [f64; 4],
    rest: f64,
) -> Result<(), SimYamlError> {
    let r = body.radius;
    match side {
        WallSide::Top => {
            body.pos[1] = canonicalize_f64(y1 - r, "wall.top")?;
            if body.vel[1] > 0.0 {
                body.vel[1] = canonicalize_f64(-body.vel[1] * rest, "wall.vy")?;
            }
        }
        WallSide::Bottom => {
            body.pos[1] = canonicalize_f64(y0 + r, "wall.bottom")?;
            if body.vel[1] < 0.0 {
                body.vel[1] = canonicalize_f64(-body.vel[1] * rest, "wall.vy")?;
            }
        }
        WallSide::Left => {
            body.pos[0] = canonicalize_f64(x0 + r, "wall.left")?;
            if body.vel[0] < 0.0 {
                body.vel[0] = canonicalize_f64(-body.vel[0] * rest, "wall.vx")?;
            }
        }
        WallSide::Right => {
            body.pos[0] = canonicalize_f64(x1 - r, "wall.right")?;
            if body.vel[0] > 0.0 {
                body.vel[0] = canonicalize_f64(-body.vel[0] * rest, "wall.vx")?;
            }
        }
    }
    Ok(())
}

fn topo_sort_derived(
    derived: &BTreeMap<String, String>,
) -> Result<Vec<(String, CompiledExpr)>, SimYamlError> {
    let (mut compiled, mut indegree) = compile_derived_map(derived)?;
    let edges = build_derived_edges(&compiled, derived, &mut indegree);
    let order = drain_derived_dag(&mut compiled, &mut indegree, &edges, derived.len());
    if order.len() != derived.len() {
        return Err(SimYamlError::InvalidField {
            field: "derived".to_string(),
            reason: "cyclic dependency among derived expressions".to_string(),
        });
    }
    Ok(order)
}

type CompiledDerivedMap = (BTreeMap<String, CompiledExpr>, BTreeMap<String, usize>);

fn compile_derived_map(
    derived: &BTreeMap<String, String>,
) -> Result<CompiledDerivedMap, SimYamlError> {
    let mut compiled = BTreeMap::new();
    let mut indegree = BTreeMap::new();
    for (k, v) in derived {
        compiled.insert(k.clone(), CompiledExpr::parse(v)?);
        indegree.insert(k.clone(), 0);
    }
    Ok((compiled, indegree))
}

fn build_derived_edges(
    compiled: &BTreeMap<String, CompiledExpr>,
    derived: &BTreeMap<String, String>,
    indegree: &mut BTreeMap<String, usize>,
) -> BTreeMap<String, Vec<String>> {
    let mut edges: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (k, expr) in compiled {
        let deps: BTreeSet<&str> = expr
            .symbols()
            .iter()
            .map(String::as_str)
            .filter(|&s| s != k && derived.contains_key(s))
            .collect();
        for dep in deps {
            edges.entry(dep.to_string()).or_default().push(k.clone());
            *indegree.entry(k.clone()).or_insert(0) += 1;
        }
    }
    edges
}

fn drain_derived_dag(
    compiled: &mut BTreeMap<String, CompiledExpr>,
    indegree: &mut BTreeMap<String, usize>,
    edges: &BTreeMap<String, Vec<String>>,
    cap: usize,
) -> Vec<(String, CompiledExpr)> {
    let mut queue: VecDeque<String> = indegree
        .iter()
        .filter(|(_, &deg)| deg == 0)
        .map(|(k, _)| k.clone())
        .collect();
    let mut order = Vec::with_capacity(cap);
    while let Some(u) = queue.pop_front() {
        if let Some(expr) = compiled.remove(&u) {
            order.push((u.clone(), expr));
        }
        release_derived_neighbors(&u, indegree, edges, &mut queue);
    }
    order
}

fn release_derived_neighbors(
    u: &str,
    indegree: &mut BTreeMap<String, usize>,
    edges: &BTreeMap<String, Vec<String>>,
    queue: &mut VecDeque<String>,
) {
    let Some(neighbors) = edges.get(u) else {
        return;
    };
    for v in neighbors {
        if let Some(deg) = indegree.get_mut(v) {
            *deg -= 1;
            if *deg == 0 {
                queue.push_back(v.clone());
            }
        }
    }
}

fn load_ai_brain(
    brain: &crate::manifest::AiBrainSpec,
    body_index: &BTreeMap<String, usize>,
) -> Result<LoadedAiBrain, SimYamlError> {
    let target = *body_index
        .get(&brain.target)
        .ok_or_else(|| SimYamlError::InvalidField {
            field: "ai_brain.target".to_string(),
            reason: format!("unknown body `{}`", brain.target),
        })?;
    let mlp = if brain.kind == AiBrainKind::AprMlpV1 {
        let bytes = if let Some(b64) = &brain.weights_b64 {
            decode_base64(b64)?
        } else if let Some(path) = &brain.model_path {
            std::fs::read(path).map_err(|e| SimYamlError::Io {
                path: path.clone(),
                reason: e.to_string(),
            })?
        } else {
            return Err(SimYamlError::InvalidField {
                field: "ai_brain".to_string(),
                reason: "apr_mlp_v1 requires weights_b64 or model_path".to_string(),
            });
        };
        let parsed = AprMlp::from_bytes(&bytes, brain.sha256.as_deref())?;
        if parsed.input_dim != brain.inputs.len() || parsed.output_dim != brain.outputs.len() {
            return Err(SimYamlError::InvalidAprModel(format!(
                "MLP dims ({} -> {}) do not match inputs/outputs ({} -> {})",
                parsed.input_dim,
                parsed.output_dim,
                brain.inputs.len(),
                brain.outputs.len()
            )));
        }
        Some(parsed)
    } else {
        None
    };
    let (norm_mean, norm_std) = match &brain.input_norm {
        Some(n) => (n.mean.clone(), n.std.clone()),
        None => (vec![0.0; brain.inputs.len()], vec![1.0; brain.inputs.len()]),
    };
    let output_axes: Vec<usize> = if brain.outputs.is_empty() {
        vec![1]
    } else {
        brain
            .outputs
            .iter()
            .map(|o| usize::from(!o.ends_with(".vx_cmd")))
            .collect()
    };
    Ok(LoadedAiBrain {
        target,
        kind: brain.kind,
        mlp,
        inputs: brain.inputs.clone(),
        output_axes,
        norm_mean,
        norm_std,
        output_scale: CompiledExpr::parse(&brain.output_scale)?,
    })
}

fn compute_ai_outputs(
    brain: &LoadedAiBrain,
    raw_inputs: &[f64],
    pad_y: f64,
    scale: f64,
) -> Result<Vec<f64>, SimYamlError> {
    match brain.kind {
        AiBrainKind::AprMlpV1 => {
            let mut norm = Vec::with_capacity(raw_inputs.len());
            for (i, &x) in raw_inputs.iter().enumerate() {
                let m = brain.norm_mean.get(i).copied().unwrap_or(0.0);
                let s = brain.norm_std.get(i).copied().unwrap_or(1.0);
                norm.push(canonicalize_f64((x - m) / s, "ai_brain.norm")?);
            }
            let out = brain
                .mlp
                .as_ref()
                .ok_or_else(|| SimYamlError::InvalidAprModel("missing loaded MLP".to_string()))?
                .forward(&norm)?;
            Ok(out.into_iter().map(|v| v * scale).collect())
        }
        AiBrainKind::ProportionalTracker => {
            let ball_y = raw_inputs.get(1).copied().unwrap_or(0.0);
            Ok(vec![((ball_y - pad_y) * 8.0).clamp(-1.0, 1.0) * scale])
        }
    }
}

fn other_body_in_pair(col: &CompiledCollision, body_idx: usize) -> Option<usize> {
    if col.body_a == body_idx {
        Some(col.body_b)
    } else if col.body_b == body_idx {
        Some(col.body_a)
    } else {
        None
    }
}

fn swept_wall_toi(
    body: &BodyState,
    side: WallSide,
    [x0, x1, y0, y1]: [f64; 4],
    rem_dt: f64,
) -> Option<f64> {
    let r = body.radius;
    let (dist, vel) = match side {
        WallSide::Top => ((y1 - r) - body.pos[1], body.vel[1]),
        WallSide::Bottom => (body.pos[1] - (y0 + r), -body.vel[1]),
        WallSide::Left => (body.pos[0] - (x0 + r), -body.vel[0]),
        WallSide::Right => ((x1 - r) - body.pos[0], body.vel[0]),
    };
    if dist <= 0.0 && vel > 0.0 {
        return Some(0.0);
    }
    if vel <= 1e-15 {
        return None;
    }
    let toi = dist / (vel * rem_dt);
    (0.0..=1.0).contains(&toi).then_some(toi)
}

/// Swept 2D point-vs-AABB slab test returning earliest `(toi in [0, 1], normal_x)`.
/// Handles initial overlap (`t_enter <= 0 <= t_exit`) by returning `toi = 0.0` with minimum-separation normal.
#[allow(clippy::too_many_arguments)]
fn swept_point_aabb(
    px: f64,
    py: f64,
    dx: f64,
    dy: f64,
    min_x: f64,
    max_x: f64,
    min_y: f64,
    max_y: f64,
) -> Option<(f64, f64)> {
    let (tx_min, tx_max, nx) = slab_axis(px, dx, min_x, max_x)?;
    let (ty_min, ty_max, _) = slab_axis(py, dy, min_y, max_y)?;
    let t_enter = if tx_min > ty_min { tx_min } else { ty_min };
    let t_exit = if tx_max < ty_max { tx_max } else { ty_max };
    if t_enter <= t_exit && t_exit >= 0.0 && t_enter <= 1.0 {
        if t_enter < 0.0 {
            let sep_nx = if (px - min_x) < (max_x - px) {
                -1.0
            } else {
                1.0
            };
            Some((0.0, sep_nx))
        } else {
            let hit_nx = if tx_min >= ty_min { nx } else { 0.0 };
            Some((t_enter, hit_nx))
        }
    } else {
        None
    }
}

fn slab_axis(p: f64, d: f64, min_v: f64, max_v: f64) -> Option<(f64, f64, f64)> {
    if libm::fabs(d) < 1e-15 {
        if p >= min_v && p <= max_v {
            Some((f64::NEG_INFINITY, f64::INFINITY, 0.0))
        } else {
            None
        }
    } else {
        let t1 = (min_v - p) / d;
        let t2 = (max_v - p) / d;
        if t1 <= t2 {
            Some((t1, t2, -1.0))
        } else {
            Some((t2, t1, 1.0))
        }
    }
}
