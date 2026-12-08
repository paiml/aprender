//! Compact zero-`serde`, zero-`sha2` binary IR (`.simbin`) with full `SimEngine` parity.
//!
//! - Native (`json` feature): `encode_binary_ir(&SimManifest)` lowers validated manifests
//!   (ODE + exact event clamping + swept 2D games + `pong_elastic` + `.apr` MLP AI brain)
//!   into flat RPN bytecode.
//! - `wasm32` (`--no-default-features`): `decode_binary_ir(&[u8])` hardens untrusted input
//!   against OOM/trailing-byte/DAG-cycle/non-finite attacks and executes deterministically
//!   using only `libm`.

/// Magic header for `.simbin` binary IR payloads.
pub const SIMBIN_MAGIC: [u8; 4] = *b"SIMB";
/// Binary IR schema version.
pub const SIMBIN_VERSION: u8 = 1;

const BISECTION_ITERS: usize = 52;
const SLOT_CLOCK_T: u16 = 0xFF00;
const SLOT_CLOCK_STEP: u16 = 0xFF01;
const SLOT_TUNNELED: u16 = 0xFF02;
const SLOT_BODY_FLAG: u16 = 0x8000;

const SIMPLE_OPS: [ExprOp; 25] = [
    ExprOp::Neg,
    ExprOp::Not,
    ExprOp::Add,
    ExprOp::Sub,
    ExprOp::Mul,
    ExprOp::Div,
    ExprOp::Lt,
    ExprOp::Le,
    ExprOp::Gt,
    ExprOp::Ge,
    ExprOp::Eq,
    ExprOp::Ne,
    ExprOp::And,
    ExprOp::Or,
    ExprOp::Abs,
    ExprOp::Min,
    ExprOp::Max,
    ExprOp::Clamp,
    ExprOp::Sqrt,
    ExprOp::Sin,
    ExprOp::Cos,
    ExprOp::Ln,
    ExprOp::Exp,
    ExprOp::Hypot,
    ExprOp::Select,
];

/// Compact stack-VM opcode for pre-compiled expressions.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ExprOp {
    /// Push constant `f64` literal.
    PushConst(f64),
    /// Load value from resolved symbol slot.
    LoadSlot(u16),
    /// Unary `-x`.
    Neg,
    /// Logical `!b`.
    Not,
    /// `a + b`.
    Add,
    /// `a - b`.
    Sub,
    /// `a * b`.
    Mul,
    /// `a / b`.
    Div,
    /// `a < b`.
    Lt,
    /// `a <= b`.
    Le,
    /// `a > b`.
    Gt,
    /// `a >= b`.
    Ge,
    /// `a == b`.
    Eq,
    /// `a != b`.
    Ne,
    /// `a && b`.
    And,
    /// `a || b`.
    Or,
    /// `abs(x)`.
    Abs,
    /// `min(a, b)`.
    Min,
    /// `max(a, b)`.
    Max,
    /// `clamp(x, lo, hi)`.
    Clamp,
    /// `sqrt(x)`.
    Sqrt,
    /// `sin(x)`.
    Sin,
    /// `cos(x)`.
    Cos,
    /// `ln(x)`.
    Ln,
    /// `exp(x)`.
    Exp,
    /// `hypot(a, b)`.
    Hypot,
    /// `if(cond, a, b)`.
    Select,
    /// Unconditional forward jump skipping `u16` ops.
    Jump(u16),
    /// Pop condition; if `0.0`, jump forward skipping `u16` ops.
    JumpIfFalse(u16),
}

const TAG_JUMP: u8 = 250;
const TAG_JUMP_IF_FALSE: u8 = 251;

/// Parameter entry stored in `.simbin`.
#[derive(Debug, Clone, PartialEq)]
pub struct BinaryParam {
    /// Parameter name.
    pub name: String,
    /// Current value.
    pub value: f64,
    /// Default value (for `#p=` diffing).
    pub default_value: f64,
    /// Inclusive lower bound.
    pub min: f64,
    /// Inclusive upper bound.
    pub max: f64,
    /// Physical unit label.
    pub unit: String,
}

/// Preset override bundle stored in `.simbin`.
#[derive(Debug, Clone, PartialEq)]
pub struct BinaryPreset {
    /// Preset identifier.
    pub id: String,
    /// `(param_index, override_value)` pairs.
    pub overrides: Vec<(u16, f64)>,
}

/// Compiled contract + optional repair rule stored in `.simbin`.
#[derive(Debug, Clone, PartialEq)]
pub struct BinaryContract {
    /// Contract identifier.
    pub id: String,
    /// `0` = parameter invariant, `1` = runtime invariant.
    pub kind: u8,
    /// Compiled boolean bytecode expression.
    pub expr: Vec<ExprOp>,
    /// Optional `(param_index, clamp_expr)` repair rule.
    pub repair: Option<(u16, Vec<ExprOp>)>,
}

/// Discrete event rule for `kind: simulation`.
#[derive(Debug, Clone, PartialEq)]
pub struct BinaryEvent {
    /// Trigger condition bytecode.
    pub when: Vec<ExprOp>,
    /// Optional smooth zero-crossing guard bytecode for exact event clamping.
    pub guard: Option<Vec<ExprOp>>,
    /// `(state_index, rhs_bytecode)` assignments.
    pub assigns: Vec<(u16, Vec<ExprOp>)>,
}

/// Game body stored in `.simbin`.
#[derive(Debug, Clone, PartialEq)]
pub struct BinaryBody {
    /// Entity identifier.
    pub id: String,
    /// `0` = circle, `1` = rect.
    pub shape: u8,
    /// Radius (for circles).
    pub radius: f64,
    /// `[width, height]` (for rects).
    pub size: [f64; 2],
    /// Initial position `[x, y]`.
    pub init_pos: [f64; 2],
    /// Initial velocity `[vx, vy]`.
    pub init_vel: [f64; 2],
    /// Current position `[x, y]`.
    pub pos: [f64; 2],
    /// Current velocity `[vx, vy]`.
    pub vel: [f64; 2],
    /// Initial velocity expressions `[vx_expr, vy_expr]`.
    pub init_vel_exprs: [Vec<ExprOp>; 2],
    /// Axis lock (`0` = none, `1` = X, `2` = Y).
    pub axis_lock: u8,
}

/// Arena wall rule stored in `.simbin`.
#[derive(Debug, Clone, PartialEq)]
pub struct BinaryWall {
    /// `0` = Top, `1` = Bottom, `2` = Left, `3` = Right.
    pub side: u8,
    /// `0` = Elastic, `1` = Goal.
    pub response: u8,
    /// Elastic restitution.
    pub restitution: f64,
    /// Optional score side name for `Goal`.
    pub award_score: Option<String>,
    /// Optional body index to reset on `Goal`.
    pub reset_entity: Option<u16>,
}

/// Collision pair rule stored in `.simbin`.
#[derive(Debug, Clone, PartialEq)]
pub struct BinaryCollision {
    /// First body index.
    pub body_a: u16,
    /// Second body index.
    pub body_b: u16,
    /// `0` = Elastic, `1` = PongElastic.
    pub mode: u8,
    /// Restitution expression bytecode.
    pub restitution: Vec<ExprOp>,
    /// Maximum paddle deflection angle in radians.
    pub max_deflect_rad: f64,
}

/// Player control binding stored in `.simbin`.
#[derive(Debug, Clone, PartialEq)]
pub struct BinaryControl {
    /// Target body index.
    pub target: u16,
    /// Speed expression bytecode.
    pub speed: Vec<ExprOp>,
}

/// Dense MLP layer stored in `.simbin`.
#[derive(Debug, Clone, PartialEq)]
pub struct BinaryMlpLayer {
    /// Input feature dimension.
    pub in_dim: u16,
    /// Output feature dimension.
    pub out_dim: u16,
    /// Row-major `f32` weight matrix (`out_dim * in_dim`).
    pub weights: Vec<f32>,
    /// `f32` bias vector (`out_dim`).
    pub biases: Vec<f32>,
}

/// AI brain specification stored in `.simbin`.
#[derive(Debug, Clone, PartialEq)]
pub struct BinaryAiBrain {
    /// Target body index.
    pub target: u16,
    /// `0` = AprMlpV1, `1` = ProportionalTracker.
    pub kind: u8,
    /// Resolved input symbol slots.
    pub input_slots: Vec<u16>,
    /// Input normalization means.
    pub norm_mean: Vec<f64>,
    /// Input normalization standard deviations.
    pub norm_std: Vec<f64>,
    /// Output velocity axes (`0` = vx, `1` = vy).
    pub output_axes: Vec<u8>,
    /// Output speed scale expression bytecode.
    pub output_scale: Vec<ExprOp>,
    /// Pre-decoded MLP layers (empty for `ProportionalTracker`).
    pub layers: Vec<BinaryMlpLayer>,
}

/// Contract evaluation status emitted by `SimRuntimeIr`.
#[derive(Debug, Clone, PartialEq)]
pub enum BinaryContractStatus {
    /// All contracts satisfied.
    Ok,
    /// First failing contract identifier.
    Falsified {
        /// Contract identifier.
        id: String,
    },
}

/// Lightweight scene snapshot emitted by `SimRuntimeIr::scene`.
#[derive(Debug, Clone, PartialEq)]
pub struct BinaryScene {
    /// `2` or `3`.
    pub dimensions: u8,
    /// Current simulation time in seconds.
    pub time_s: f64,
    /// Current fixed-step counter.
    pub step: u64,
    /// Viewport bounds `[min_x, max_x, min_y, max_y]`.
    pub bounds: [f64; 4],
    /// Live contract status.
    pub contract: BinaryContractStatus,
}

/// Self-contained zero-`serde` binary-IR simulation/game runtime.
#[derive(Debug, Clone)]
pub struct SimRuntimeIr {
    /// Manifest identifier.
    pub id: String,
    /// Manifest title.
    pub title: String,
    /// `0` = Simulation, `1` = Game.
    pub kind: u8,
    /// `2` or `3`.
    pub dimensions: u8,
    /// Integrator method (`0` = RK4, `1` = SymplecticEuler).
    pub integrator_method: u8,
    /// Fixed step size in nanoseconds.
    pub dt_ns: u64,
    /// Maximum substeps per fixed tick.
    pub max_substeps: u16,
    /// Whether smooth guard bisection is enabled for ODE events.
    pub exact_event_clamping: bool,
    /// World bounds `[min_x, max_x, min_y, max_y]`.
    pub bounds: [f64; 4],
    /// Parameters (mutable in Studio).
    pub params: Vec<BinaryParam>,
    /// Presets.
    pub presets: Vec<BinaryPreset>,
    /// Parameter & runtime contracts.
    pub contracts: Vec<BinaryContract>,
    /// State initializers (Simulation).
    pub state_inits: Vec<Vec<ExprOp>>,
    /// State variable names (Simulation).
    pub state_names: Vec<String>,
    /// Derived variable expressions in topological order (Simulation).
    pub derived_exprs: Vec<Vec<ExprOp>>,
    /// Derivative expressions (Simulation).
    pub deriv_exprs: Vec<Vec<ExprOp>>,
    /// Discrete events (Simulation).
    pub events: Vec<BinaryEvent>,
    /// Live ODE state values.
    pub state_vals: Vec<f64>,
    /// Live derived values.
    pub derived_vals: Vec<f64>,
    /// Live game bodies.
    pub bodies: Vec<BinaryBody>,
    /// Arena walls (Game).
    pub walls: Vec<BinaryWall>,
    /// Body collision rules (Game).
    pub collisions: Vec<BinaryCollision>,
    /// Player controls (Game).
    pub controls: Vec<BinaryControl>,
    /// Optional AI brain (Game).
    pub ai_brain: Option<BinaryAiBrain>,
    /// Scoreboard `(side, count)` (Game).
    pub scores: Vec<(String, u64)>,
    /// Current step index.
    pub step: u64,
    /// Whether any swept collision tunneled.
    pub tunneled: bool,
    /// Cached contract status.
    pub contract_status: BinaryContractStatus,
    /// Topologically sorted contract indices with repair rules.
    pub repair_order: Vec<usize>,
}

#[derive(Clone, Copy)]
enum GameHit {
    Paddle { col_idx: usize, nx: f64 },
    Wall { wall_idx: usize },
}

impl SimRuntimeIr {
    /// Reset simulation/game state to `t = 0` using current parameter values.
    pub fn reset(&mut self) {
        self.step = 0;
        self.tunneled = false;
        self.scores.clear();
        if self.init_state_and_bodies().is_err() {
            self.contract_status = BinaryContractStatus::Falsified {
                id: String::from("non_finite"),
            };
            return;
        }
        self.evaluate_contracts();
    }

    /// Current simulation time in seconds.
    #[must_use]
    pub fn time_secs(&self) -> f64 {
        (self.step as f64) * (self.dt_ns as f64) * 1e-9
    }

    /// Score for a given side (`0` if unset).
    #[must_use]
    pub fn score(&self, side: &str) -> u64 {
        self.scores
            .iter()
            .find(|(s, _)| s == side)
            .map_or(0, |(_, v)| *v)
    }

    /// Mutate a parameter by name (allows out-of-box values in Studio to trigger `FALSIFIED`).
    pub fn set_param(&mut self, key: &str, value: f64) -> bool {
        if !value.is_finite() {
            return false;
        }
        let Some(p) = self.params.iter_mut().find(|p| p.name == key) else {
            return false;
        };
        p.value = canon_zero(value);
        self.reset();
        true
    }

    /// Apply a named preset and reset.
    pub fn apply_preset(&mut self, id: &str) -> bool {
        let Some(preset) = self.presets.iter().find(|p| p.id == id).cloned() else {
            return false;
        };
        for (idx, val) in preset.overrides {
            if let Some(p) = self.params.get_mut(usize::from(idx)) {
                p.value = canon_zero(val);
            }
        }
        self.reset();
        true
    }

    /// Run 8-pass topologically-ordered box-clamped fixed-point repair on parameter contracts.
    pub fn repair(&mut self) -> Result<(), &'static str> {
        let mut converged = false;
        for _ in 0..8 {
            if self.apply_repair_pass()? == 0.0 {
                converged = true;
                break;
            }
        }
        if !converged {
            return Err("repair did not reach fixed point");
        }
        self.reset();
        if self.contract_status == BinaryContractStatus::Ok {
            Ok(())
        } else {
            Err("unrepairable parameter state")
        }
    }

    fn apply_repair_pass(&mut self) -> Result<f64, &'static str> {
        let mut max_delta = 0.0_f64;
        for p in &mut self.params {
            let clamped = canon_zero(clamp_f64(p.value, p.min, p.max));
            let d = (clamped - p.value).abs();
            if d > max_delta {
                max_delta = d;
            }
            p.value = clamped;
        }
        let order = self.repair_order.clone();
        for idx in order {
            let delta = self.apply_single_repair(idx)?;
            if delta > max_delta {
                max_delta = delta;
            }
        }
        Ok(max_delta)
    }

    fn apply_single_repair(&mut self, contract_idx: usize) -> Result<f64, &'static str> {
        let Some((param_idx, ops)) = self.contracts[contract_idx].repair.clone() else {
            return Ok(0.0);
        };
        let t_now = self.time_secs();
        let new_val = self.eval_ops_at(&ops, &self.state_vals, &self.derived_vals, t_now)?;
        let Some(p) = self.params.get_mut(usize::from(param_idx)) else {
            return Err("invalid repair param index");
        };
        let clamped = canon_zero(clamp_f64(new_val, p.min, p.max));
        let delta = (clamped - p.value).abs();
        p.value = clamped;
        Ok(delta)
    }

    /// Update a body's position (and optionally its initial position at `t = 0`).
    /// Non-finite coordinates are refused, as in `set_param`.
    pub fn set_body_pos(&mut self, id: &str, pos: [f64; 2], as_initial: bool) -> bool {
        if !pos.iter().all(|v| v.is_finite()) {
            return false;
        }
        let Some(body) = self.bodies.iter_mut().find(|b| b.id == id) else {
            return false;
        };
        body.pos = [canon_zero(pos[0]), canon_zero(pos[1])];
        if as_initial {
            body.init_pos = body.pos;
        }
        true
    }

    /// Advance the runtime by `substeps` fixed ticks.
    pub fn step_n(&mut self, substeps: u32) {
        let dt = (self.dt_ns as f64) * 1e-9;
        for _ in 0..substeps {
            let res = if self.kind == 0 {
                self.step_simulation(dt)
            } else {
                self.step_game(dt, 0.0, None)
            };
            if res.is_err() {
                self.contract_status = BinaryContractStatus::Falsified {
                    id: String::from("non_finite"),
                };
                return;
            }
            self.step = self.step.saturating_add(1);
            self.evaluate_contracts();
        }
    }

    /// Build a lightweight scene summary.
    #[must_use]
    pub fn scene(&self) -> BinaryScene {
        let bounds = if self.kind == 0 {
            let y = self
                .state_names
                .iter()
                .position(|n| n == "y")
                .and_then(|i| self.state_vals.get(i).copied())
                .unwrap_or(0.0);
            let t = self.time_secs();
            [0.0, t.max(10.0), 0.0, y.max(100.0)]
        } else {
            self.bounds
        };
        BinaryScene {
            dimensions: self.dimensions,
            time_s: self.time_secs(),
            step: self.step,
            bounds,
            contract: self.contract_status.clone(),
        }
    }

    fn init_state_and_bodies(&mut self) -> Result<(), &'static str> {
        let n_state = self.state_inits.len();
        self.state_vals = vec![0.0; n_state];
        let empty_der = vec![0.0; self.derived_exprs.len()];
        for i in 0..n_state {
            let v = self.eval_ops_at(&self.state_inits[i], &self.state_vals, &empty_der, 0.0)?;
            self.state_vals[i] = v;
        }
        self.derived_vals = self.eval_derived_vec(&self.state_vals, 0.0)?;

        for i in 0..self.bodies.len() {
            let vx = self.eval_ops_at(
                &self.bodies[i].init_vel_exprs[0],
                &self.state_vals,
                &self.derived_vals,
                0.0,
            )?;
            let vy = self.eval_ops_at(
                &self.bodies[i].init_vel_exprs[1],
                &self.state_vals,
                &self.derived_vals,
                0.0,
            )?;
            self.bodies[i].pos = self.bodies[i].init_pos;
            self.bodies[i].init_vel = [vx, vy];
            self.bodies[i].vel = [vx, vy];
        }
        Ok(())
    }

    fn eval_derived_vec(&self, state: &[f64], t_eval: f64) -> Result<Vec<f64>, &'static str> {
        let mut der = vec![0.0; self.derived_exprs.len()];
        for (i, ops) in self.derived_exprs.iter().enumerate() {
            der[i] = self.eval_ops_at(ops, state, &der, t_eval)?;
        }
        Ok(der)
    }

    fn eval_derivs_at(&self, state: &[f64], t_eval: f64) -> Result<Vec<f64>, &'static str> {
        let der = self.eval_derived_vec(state, t_eval)?;
        let mut out = Vec::with_capacity(self.deriv_exprs.len());
        for ops in &self.deriv_exprs {
            out.push(self.eval_ops_at(ops, state, &der, t_eval)?);
        }
        Ok(out)
    }

    // -----------------------------------------------------------------------
    // Simulation ODE + exact event clamping (matches SimEngine)
    // -----------------------------------------------------------------------

    fn step_simulation(&mut self, dt: f64) -> Result<(), &'static str> {
        let mut t_cur = self.time_secs();
        let mut rem_dt = dt;
        let mut cur = self.state_vals.clone();
        if cur.is_empty() {
            return Ok(());
        }
        let max_sub = usize::from(self.max_substeps.max(1));
        for _ in 0..max_sub {
            if rem_dt <= 1e-15 {
                break;
            }
            let (next_s, next_t, next_rem, done) = self.sim_substep(&cur, t_cur, rem_dt)?;
            cur = next_s;
            t_cur = next_t;
            rem_dt = next_rem;
            if done {
                break;
            }
        }
        self.state_vals = cur;
        self.derived_vals = self.eval_derived_vec(&self.state_vals, t_cur)?;
        Ok(())
    }

    fn sim_substep(
        &self,
        cur: &[f64],
        t_cur: f64,
        rem_dt: f64,
    ) -> Result<(Vec<f64>, f64, f64, bool), &'static str> {
        let next = self.integrate_smooth(cur, t_cur, rem_dt)?;
        let triggered = self.find_triggered_events(&next, t_cur + rem_dt)?;
        if triggered.is_empty() {
            return Ok((next, t_cur + rem_dt, 0.0, true));
        }
        if !self.exact_event_clamping {
            let after = self.apply_event(&next, t_cur + rem_dt, triggered[0])?;
            return Ok((after, t_cur + rem_dt, 0.0, true));
        }
        let (ev_idx, sub_dt, hit) = self.find_earliest_event(cur, t_cur, rem_dt, &triggered)?;
        let after = self.apply_event(&hit, t_cur + sub_dt, ev_idx)?;
        let nt = canon_finite(t_cur + sub_dt)?;
        let nrem = canon_finite((rem_dt - sub_dt).max(0.0))?;
        let stuck = sub_dt <= 1e-15 && self.eval_event_when(&after, nt, ev_idx)?;
        Ok((after, nt, nrem, stuck))
    }

    fn integrate_smooth(&self, s0: &[f64], t0: f64, dt: f64) -> Result<Vec<f64>, &'static str> {
        if self.integrator_method == 1 {
            let k1 = self.eval_derivs_at(s0, t0)?;
            let mid = add_scaled(s0, &k1, 0.5 * dt)?;
            let k2 = self.eval_derivs_at(&mid, t0 + 0.5 * dt)?;
            return add_scaled(s0, &k2, dt);
        }
        let k1 = self.eval_derivs_at(s0, t0)?;
        let s1 = add_scaled(s0, &k1, 0.5 * dt)?;
        let k2 = self.eval_derivs_at(&s1, t0 + 0.5 * dt)?;
        let s2 = add_scaled(s0, &k2, 0.5 * dt)?;
        let k3 = self.eval_derivs_at(&s2, t0 + 0.5 * dt)?;
        let s3 = add_scaled(s0, &k3, dt)?;
        let k4 = self.eval_derivs_at(&s3, t0 + dt)?;
        let mut out = Vec::with_capacity(s0.len());
        for i in 0..s0.len() {
            let v = s0[i] + (dt / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
            out.push(canon_finite(v)?);
        }
        Ok(out)
    }

    fn find_triggered_events(
        &self,
        state: &[f64],
        t_eval: f64,
    ) -> Result<Vec<usize>, &'static str> {
        let mut hits = Vec::new();
        for idx in 0..self.events.len() {
            if self.eval_event_when(state, t_eval, idx)? {
                hits.push(idx);
            }
        }
        Ok(hits)
    }

    fn eval_event_when(
        &self,
        state: &[f64],
        t_eval: f64,
        ev_idx: usize,
    ) -> Result<bool, &'static str> {
        let der = self.eval_derived_vec(state, t_eval)?;
        let v = self.eval_ops_at(&self.events[ev_idx].when, state, &der, t_eval)?;
        Ok(v != 0.0)
    }

    fn eval_event_guard(
        &self,
        state: &[f64],
        t_eval: f64,
        ev_idx: usize,
    ) -> Result<f64, &'static str> {
        let Some(guard) = &self.events[ev_idx].guard else {
            return Ok(if self.eval_event_when(state, t_eval, ev_idx)? {
                -1.0
            } else {
                1.0
            });
        };
        let der = self.eval_derived_vec(state, t_eval)?;
        self.eval_ops_at(guard, state, &der, t_eval)
    }

    fn find_earliest_event(
        &self,
        s_start: &[f64],
        t_start: f64,
        rem_dt: f64,
        triggered: &[usize],
    ) -> Result<(usize, f64, Vec<f64>), &'static str> {
        let mut best_idx = triggered[0];
        let (mut best_dt, mut best_state) =
            self.bisect_event(s_start, t_start, rem_dt, best_idx)?;
        for &ev_idx in &triggered[1..] {
            let (cand_dt, cand_state) = self.bisect_event(s_start, t_start, rem_dt, ev_idx)?;
            if cand_dt < best_dt {
                best_idx = ev_idx;
                best_dt = cand_dt;
                best_state = cand_state;
            }
        }
        Ok((best_idx, best_dt, best_state))
    }

    fn bisect_event(
        &self,
        s_start: &[f64],
        t_start: f64,
        rem_dt: f64,
        ev_idx: usize,
    ) -> Result<(f64, Vec<f64>), &'static str> {
        let g0 = self.eval_event_guard(s_start, t_start, ev_idx)?;
        if g0 == 0.0 || self.eval_event_when(s_start, t_start, ev_idx)? {
            return Ok((0.0, s_start.to_vec()));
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
        state: &[f64],
        t_eval: f64,
        ev_idx: usize,
    ) -> Result<Vec<f64>, &'static str> {
        let der = self.eval_derived_vec(state, t_eval)?;
        let mut next = state.to_vec();
        for &(slot, ref rhs) in &self.events[ev_idx].assigns {
            let val = self.eval_ops_at(rhs, state, &der, t_eval)?;
            let idx = usize::from(slot);
            if idx >= next.len() {
                return Err("event state index out of bounds");
            }
            next[idx] = val;
        }
        Ok(next)
    }

    // -----------------------------------------------------------------------
    // Swept 2D Game Engine + pong_elastic + AI brain (matches SimEngine)
    // -----------------------------------------------------------------------

    fn step_game(
        &mut self,
        dt: f64,
        vertical: f64,
        pointer_y: Option<f64>,
    ) -> Result<(), &'static str> {
        self.apply_controls(vertical, pointer_y)?;
        self.apply_ai_brain()?;
        self.integrate_paddles(dt)?;
        self.integrate_dynamic_swept(dt)
    }

    fn apply_controls(
        &mut self,
        vertical: f64,
        pointer_y: Option<f64>,
    ) -> Result<(), &'static str> {
        let t_now = self.time_secs();
        let mut cmds = Vec::with_capacity(self.controls.len());
        for ctrl in &self.controls {
            let speed =
                self.eval_ops_at(&ctrl.speed, &self.state_vals, &self.derived_vals, t_now)?;
            cmds.push((usize::from(ctrl.target), speed));
        }
        for (target, speed) in cmds {
            let Some(body) = self.bodies.get_mut(target) else {
                continue;
            };
            let vy = if let Some(py) = pointer_y {
                clamp_f64((py - body.pos[1]) * 12.0, -speed, speed)
            } else {
                clamp_f64(vertical, -1.0, 1.0) * speed
            };
            body.vel[1] = canon_finite(vy)?;
        }
        Ok(())
    }

    fn apply_ai_brain(&mut self) -> Result<(), &'static str> {
        let Some(brain) = self.ai_brain.clone() else {
            return Ok(());
        };
        let t_now = self.time_secs();
        let mut raw = Vec::with_capacity(brain.input_slots.len());
        for &slot in &brain.input_slots {
            raw.push(self.load_slot_at(slot, &self.state_vals, &self.derived_vals, t_now));
        }
        let scale = self.eval_ops_at(
            &brain.output_scale,
            &self.state_vals,
            &self.derived_vals,
            t_now,
        )?;
        let target = usize::from(brain.target);
        let pad_y = self.bodies.get(target).map_or(0.0, |b| b.pos[1]);
        let cmds = eval_ai_brain(&brain, &raw, pad_y, scale)?;
        let Some(body) = self.bodies.get_mut(target) else {
            return Err("invalid ai_brain target");
        };
        for (i, &axis) in brain.output_axes.iter().enumerate() {
            let val = clamp_f64(*cmds.get(i).ok_or("ai_brain output count")?, -scale, scale);
            body.vel[usize::from(axis)] = canon_finite(val)?;
        }
        Ok(())
    }

    fn integrate_paddles(&mut self, dt: f64) -> Result<(), &'static str> {
        let [x0, x1, y0, y1] = self.bounds;
        for body in &mut self.bodies {
            match body.axis_lock {
                2 => {
                    let hh = 0.5 * body.size[1];
                    body.pos[1] =
                        canon_finite(clamp_f64(body.pos[1] + body.vel[1] * dt, y0 + hh, y1 - hh))?;
                }
                1 => {
                    let hw = 0.5 * body.size[0];
                    body.pos[0] =
                        canon_finite(clamp_f64(body.pos[0] + body.vel[0] * dt, x0 + hw, x1 - hw))?;
                }
                _ => {}
            }
        }
        Ok(())
    }

    fn integrate_dynamic_swept(&mut self, dt: f64) -> Result<(), &'static str> {
        self.tunneled = false;
        let max_sub = usize::from(self.max_substeps.max(1));
        for idx in 0..self.bodies.len() {
            if self.bodies[idx].axis_lock != 0 {
                continue;
            }
            self.step_single_dynamic(idx, dt, max_sub)?;
            self.check_post_step_tunneling(idx);
        }
        Ok(())
    }

    fn step_single_dynamic(
        &mut self,
        idx: usize,
        dt: f64,
        max_sub: usize,
    ) -> Result<(), &'static str> {
        let mut rem_dt = dt;
        for _ in 0..max_sub {
            if rem_dt <= 1e-12 {
                break;
            }
            if let Some((toi, hit)) = self.find_earliest_game_hit(idx, rem_dt) {
                if self.apply_game_hit(idx, hit, toi, rem_dt)? {
                    return Ok(());
                }
                let consumed = (rem_dt * toi).max(if toi == 0.0 { 1e-9 } else { 0.0 });
                rem_dt = canon_finite((rem_dt - consumed).max(0.0))?;
            } else {
                self.advance_body_free(idx, rem_dt)?;
                return Ok(());
            }
        }
        if rem_dt > 1e-12 {
            self.tunneled = true;
            self.advance_body_free(idx, rem_dt)?;
        }
        Ok(())
    }

    fn advance_body_free(&mut self, idx: usize, dt: f64) -> Result<(), &'static str> {
        self.bodies[idx].pos[0] =
            canon_finite(self.bodies[idx].pos[0] + self.bodies[idx].vel[0] * dt)?;
        self.bodies[idx].pos[1] =
            canon_finite(self.bodies[idx].pos[1] + self.bodies[idx].vel[1] * dt)?;
        Ok(())
    }

    fn find_earliest_game_hit(&self, ball_idx: usize, rem_dt: f64) -> Option<(f64, GameHit)> {
        let mut best = self
            .find_earliest_paddle_hit(ball_idx, rem_dt)
            .map(|(toi, col_idx, nx)| (toi, GameHit::Paddle { col_idx, nx }));
        if let Some((toi, wall_idx)) = self.find_earliest_wall_hit(ball_idx, rem_dt) {
            if best.is_none_or(|(b_toi, _)| toi < b_toi) {
                best = Some((toi, GameHit::Wall { wall_idx }));
            }
        }
        best
    }

    fn find_earliest_paddle_hit(&self, ball_idx: usize, rem_dt: f64) -> Option<(f64, usize, f64)> {
        let ball = &self.bodies[ball_idx];
        let mut best: Option<(f64, usize, f64)> = None;
        for (col_idx, col) in self.collisions.iter().enumerate() {
            let Some(other) = other_in_pair(col, ball_idx) else {
                continue;
            };
            let rect = &self.bodies[other];
            if rect.shape != 1 {
                continue;
            }
            let hw = 0.5 * rect.size[0] + ball.radius;
            let hh = 0.5 * rect.size[1] + ball.radius;
            if let Some((toi, nx)) = swept_point_aabb(
                ball.pos,
                [ball.vel[0] * rem_dt, ball.vel[1] * rem_dt],
                [
                    rect.pos[0] - hw,
                    rect.pos[0] + hw,
                    rect.pos[1] - hh,
                    rect.pos[1] + hh,
                ],
            ) {
                if best.is_none_or(|(b_toi, _, _)| toi < b_toi) {
                    best = Some((toi, col_idx, nx));
                }
            }
        }
        best
    }

    fn find_earliest_wall_hit(&self, ball_idx: usize, rem_dt: f64) -> Option<(f64, usize)> {
        let body = &self.bodies[ball_idx];
        let mut best: Option<(f64, usize)> = None;
        for (wall_idx, wall) in self.walls.iter().enumerate() {
            if let Some(toi) = swept_wall_toi(body, wall.side, self.bounds, rem_dt) {
                if best.is_none_or(|(b_toi, _)| toi < b_toi) {
                    best = Some((toi, wall_idx));
                }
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
    ) -> Result<bool, &'static str> {
        match hit {
            GameHit::Paddle { col_idx, nx } => {
                self.resolve_paddle_hit(idx, col_idx, toi, rem_dt, nx)?;
                Ok(false)
            }
            GameHit::Wall { wall_idx } => self.resolve_wall_hit(idx, wall_idx, toi, rem_dt),
        }
    }

    fn resolve_paddle_hit(
        &mut self,
        ball_idx: usize,
        col_idx: usize,
        toi: f64,
        rem_dt: f64,
        nx: f64,
    ) -> Result<(), &'static str> {
        let col = self.collisions[col_idx].clone();
        let rect_idx = other_in_pair(&col, ball_idx).ok_or("invalid collision pair")?;
        let t_now = self.time_secs();
        let rest = self.eval_ops_at(
            &col.restitution,
            &self.state_vals,
            &self.derived_vals,
            t_now,
        )?;
        let rect_pos = self.bodies[rect_idx].pos;
        let rect_size = self.bodies[rect_idx].size;
        let ball = &mut self.bodies[ball_idx];

        let hit_y = ball.pos[1] + ball.vel[1] * rem_dt * toi;
        let dir_x = if nx != 0.0 {
            nx
        } else if ball.vel[0] < 0.0 {
            1.0
        } else {
            -1.0
        };
        let hw = 0.5 * rect_size[0] + ball.radius;
        ball.pos[0] = canon_finite(rect_pos[0] + dir_x * (hw + 1e-6))?;
        ball.pos[1] = canon_finite(hit_y)?;

        let speed_out = canon_finite(libm::hypot(ball.vel[0], ball.vel[1]) * rest)?;
        if col.mode == 1 {
            let hh = 0.5 * rect_size[1] + ball.radius;
            let rel_y = clamp_f64((hit_y - rect_pos[1]) / hh, -1.0, 1.0);
            let angle = rel_y * col.max_deflect_rad;
            ball.vel[0] = canon_finite(dir_x * speed_out * libm::cos(angle))?;
            ball.vel[1] = canon_finite(speed_out * libm::sin(angle))?;
        } else {
            ball.vel[0] = canon_finite(-ball.vel[0] * rest)?;
            ball.vel[1] = canon_finite(ball.vel[1] * rest)?;
        }
        Ok(())
    }

    fn resolve_wall_hit(
        &mut self,
        idx: usize,
        wall_idx: usize,
        toi: f64,
        rem_dt: f64,
    ) -> Result<bool, &'static str> {
        let wall = self.walls[wall_idx].clone();
        self.advance_body_free(idx, rem_dt * toi)?;
        if wall.response == 0 {
            apply_elastic_wall(
                &mut self.bodies[idx],
                wall.side,
                self.bounds,
                wall.restitution,
            )?;
            Ok(false)
        } else {
            if let Some(side) = wall.award_score {
                if let Some((_, cnt)) = self.scores.iter_mut().find(|(s, _)| s == &side) {
                    *cnt = cnt.saturating_add(1);
                } else {
                    self.scores.push((side, 1));
                }
            }
            if let Some(r_idx) = wall.reset_entity {
                if let Some(body) = self.bodies.get_mut(usize::from(r_idx)) {
                    body.pos = body.init_pos;
                    body.vel = body.init_vel;
                }
            }
            Ok(true)
        }
    }

    fn check_post_step_tunneling(&mut self, ball_idx: usize) {
        let ball = &self.bodies[ball_idx];
        let [x0, x1, y0, y1] = self.bounds;
        let escaped = self.walls.iter().any(|w| {
            w.response == 0
                && match w.side {
                    0 => ball.pos[1] + ball.radius > y1 + 1e-4,
                    1 => ball.pos[1] - ball.radius < y0 - 1e-4,
                    2 => ball.pos[0] - ball.radius < x0 - 1e-4,
                    3 => ball.pos[0] + ball.radius > x1 + 1e-4,
                    _ => false,
                }
        });
        let inside = self.collisions.iter().any(|col| {
            other_in_pair(col, ball_idx).is_some_and(|other| {
                let r = &self.bodies[other];
                r.shape == 1
                    && libm::fabs(ball.pos[0] - r.pos[0]) < 0.5 * r.size[0] + ball.radius - 1e-4
                    && libm::fabs(ball.pos[1] - r.pos[1]) < 0.5 * r.size[1] + ball.radius - 1e-4
            })
        });
        if escaped || inside {
            self.tunneled = true;
        }
    }

    // -----------------------------------------------------------------------
    // Contract & Bytecode VM evaluation
    // -----------------------------------------------------------------------

    fn evaluate_contracts(&mut self) {
        let t_now = self.time_secs();
        let der = match self.eval_derived_vec(&self.state_vals, t_now) {
            Ok(d) => d,
            Err(_) => {
                self.contract_status = BinaryContractStatus::Falsified {
                    id: String::from("non_finite"),
                };
                return;
            }
        };
        for c in &self.contracts {
            let passed = self
                .eval_ops_at(&c.expr, &self.state_vals, &der, t_now)
                .is_ok_and(|v| v != 0.0);
            if !passed {
                self.contract_status = BinaryContractStatus::Falsified { id: c.id.clone() };
                return;
            }
        }
        self.contract_status = BinaryContractStatus::Ok;
    }

    fn load_slot_at(&self, slot: u16, state: &[f64], derived: &[f64], t_eval: f64) -> f64 {
        match slot {
            SLOT_CLOCK_T => return t_eval,
            SLOT_CLOCK_STEP => return self.step as f64,
            SLOT_TUNNELED => return bool_f64(self.tunneled),
            _ if (slot & SLOT_BODY_FLAG) != 0 => return self.load_body_slot(slot),
            _ => {}
        }
        let idx = usize::from(slot);
        let np = self.params.len();
        if idx < np {
            return self.params[idx].value;
        }
        let ns = state.len();
        if idx < np + ns {
            return state[idx - np];
        }
        derived.get(idx - np - ns).copied().unwrap_or(0.0)
    }

    fn load_body_slot(&self, slot: u16) -> f64 {
        let raw = slot & !SLOT_BODY_FLAG;
        let Some(b) = self.bodies.get(usize::from(raw >> 3)) else {
            return 0.0;
        };
        match raw & 0x7 {
            0 => b.pos[0],
            1 => b.pos[1],
            2 => b.vel[0],
            3 => b.vel[1],
            4 => libm::hypot(b.vel[0], b.vel[1]),
            _ => 0.0,
        }
    }

    fn eval_ops_at(
        &self,
        ops: &[ExprOp],
        state: &[f64],
        derived: &[f64],
        t_eval: f64,
    ) -> Result<f64, &'static str> {
        let mut stack = [0.0_f64; 64];
        let mut sp = 0usize;
        let mut pc = 0usize;
        while pc < ops.len() {
            let op = ops[pc];
            pc += 1;
            match op {
                ExprOp::Jump(skip) => {
                    pc = advance_pc(pc, skip, ops.len())?;
                }
                ExprOp::JumpIfFalse(skip) => {
                    if pop_val(&stack, &mut sp)? == 0.0 {
                        pc = advance_pc(pc, skip, ops.len())?;
                    }
                }
                _ => exec_op(op, self, state, derived, t_eval, &mut stack, &mut sp)?,
            }
        }
        if sp == 1 && stack[0].is_finite() {
            Ok(canon_zero(stack[0]))
        } else {
            Err("VM stack or non-finite error")
        }
    }
}

fn eval_ai_brain(
    brain: &BinaryAiBrain,
    raw: &[f64],
    pad_y: f64,
    scale: f64,
) -> Result<Vec<f64>, &'static str> {
    if brain.kind == 1 {
        let ball_y = raw.get(1).copied().unwrap_or(0.0);
        return Ok(vec![clamp_f64((ball_y - pad_y) * 8.0, -1.0, 1.0) * scale]);
    }
    let mut cur = Vec::with_capacity(raw.len());
    for (i, &x) in raw.iter().enumerate() {
        let m = brain.norm_mean.get(i).copied().unwrap_or(0.0);
        let s = brain.norm_std.get(i).copied().unwrap_or(1.0);
        cur.push(canon_finite((x - m) / s)?);
    }
    for layer in &brain.layers {
        cur = forward_layer(layer, &cur)?;
    }
    Ok(cur.into_iter().map(|v| v * scale).collect())
}

fn forward_layer(layer: &BinaryMlpLayer, cur: &[f64]) -> Result<Vec<f64>, &'static str> {
    let in_d = usize::from(layer.in_dim);
    let out_d = usize::from(layer.out_dim);
    if cur.len() != in_d {
        return Err("MLP input dimension mismatch");
    }
    let mut next = Vec::with_capacity(out_d);
    for o in 0..out_d {
        let mut acc = f64::from(layer.biases[o]);
        let row = o * in_d;
        for (i, &x) in cur.iter().enumerate() {
            acc += f64::from(layer.weights[row + i]) * x;
        }
        next.push(canon_finite(libm::tanh(acc))?);
    }
    Ok(next)
}

fn other_in_pair(col: &BinaryCollision, idx: usize) -> Option<usize> {
    let a = usize::from(col.body_a);
    let b = usize::from(col.body_b);
    if a == idx {
        Some(b)
    } else if b == idx {
        Some(a)
    } else {
        None
    }
}

fn swept_wall_toi(
    body: &BinaryBody,
    side: u8,
    [x0, x1, y0, y1]: [f64; 4],
    rem_dt: f64,
) -> Option<f64> {
    let r = body.radius;
    let (dist, vel) = match side {
        0 => ((y1 - r) - body.pos[1], body.vel[1]),
        1 => (body.pos[1] - (y0 + r), -body.vel[1]),
        2 => (body.pos[0] - (x0 + r), -body.vel[0]),
        3 => ((x1 - r) - body.pos[0], body.vel[0]),
        _ => return None,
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

fn swept_point_aabb(pos: [f64; 2], disp: [f64; 2], aabb: [f64; 4]) -> Option<(f64, f64)> {
    let (tx_min, tx_max, nx) = slab_axis(pos[0], disp[0], aabb[0], aabb[1])?;
    let (ty_min, ty_max, _) = slab_axis(pos[1], disp[1], aabb[2], aabb[3])?;
    let t_enter = tx_min.max(ty_min);
    let t_exit = tx_max.min(ty_max);
    if t_enter <= t_exit && t_exit >= 0.0 && t_enter <= 1.0 {
        if t_enter < 0.0 {
            let sep = if (pos[0] - aabb[0]) < (aabb[1] - pos[0]) {
                -1.0
            } else {
                1.0
            };
            Some((0.0, sep))
        } else {
            Some((t_enter, if tx_min >= ty_min { nx } else { 0.0 }))
        }
    } else {
        None
    }
}

fn slab_axis(p: f64, d: f64, min_v: f64, max_v: f64) -> Option<(f64, f64, f64)> {
    if libm::fabs(d) < 1e-15 {
        (p >= min_v && p <= max_v).then_some((f64::NEG_INFINITY, f64::INFINITY, 0.0))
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

fn apply_elastic_wall(
    body: &mut BinaryBody,
    side: u8,
    [x0, x1, y0, y1]: [f64; 4],
    rest: f64,
) -> Result<(), &'static str> {
    let r = body.radius;
    match side {
        0 => {
            body.pos[1] = canon_finite(y1 - r)?;
            if body.vel[1] > 0.0 {
                body.vel[1] = canon_finite(-body.vel[1] * rest)?;
            }
        }
        1 => {
            body.pos[1] = canon_finite(y0 + r)?;
            if body.vel[1] < 0.0 {
                body.vel[1] = canon_finite(-body.vel[1] * rest)?;
            }
        }
        2 => {
            body.pos[0] = canon_finite(x0 + r)?;
            if body.vel[0] < 0.0 {
                body.vel[0] = canon_finite(-body.vel[0] * rest)?;
            }
        }
        3 => {
            body.pos[0] = canon_finite(x1 - r)?;
            if body.vel[0] > 0.0 {
                body.vel[0] = canon_finite(-body.vel[0] * rest)?;
            }
        }
        _ => return Err("invalid wall side"),
    }
    Ok(())
}

fn add_scaled(base: &[f64], derivs: &[f64], scale: f64) -> Result<Vec<f64>, &'static str> {
    let mut out = Vec::with_capacity(base.len());
    for (&b, &d) in base.iter().zip(derivs.iter()) {
        out.push(canon_finite(b + d * scale)?);
    }
    Ok(out)
}

fn exec_op(
    op: ExprOp,
    rt: &SimRuntimeIr,
    state: &[f64],
    derived: &[f64],
    t_eval: f64,
    stack: &mut [f64; 64],
    sp: &mut usize,
) -> Result<(), &'static str> {
    match op {
        ExprOp::PushConst(v) => push_val(stack, sp, v),
        ExprOp::LoadSlot(s) => push_val(stack, sp, rt.load_slot_at(s, state, derived, t_eval)),
        ExprOp::Neg
        | ExprOp::Not
        | ExprOp::Abs
        | ExprOp::Sqrt
        | ExprOp::Sin
        | ExprOp::Cos
        | ExprOp::Ln
        | ExprOp::Exp => exec_unary(op, stack, sp),
        ExprOp::Clamp | ExprOp::Select => exec_ternary(op, stack, sp),
        _ => exec_binary(op, stack, sp),
    }
}

fn push_val(stack: &mut [f64; 64], sp: &mut usize, v: f64) -> Result<(), &'static str> {
    if *sp >= stack.len() || !v.is_finite() {
        return Err("VM non-finite or stack overflow");
    }
    stack[*sp] = canon_zero(v);
    *sp += 1;
    Ok(())
}

fn pop_val(stack: &[f64; 64], sp: &mut usize) -> Result<f64, &'static str> {
    if *sp == 0 {
        return Err("VM stack underflow");
    }
    *sp -= 1;
    Ok(stack[*sp])
}

fn exec_unary(op: ExprOp, stack: &mut [f64; 64], sp: &mut usize) -> Result<(), &'static str> {
    let a = pop_val(stack, sp)?;
    let res = match op {
        ExprOp::Neg => -a,
        ExprOp::Not => bool_f64(a == 0.0),
        ExprOp::Abs => a.abs(),
        ExprOp::Sqrt => libm::sqrt(a),
        ExprOp::Sin => libm::sin(a),
        ExprOp::Cos => libm::cos(a),
        ExprOp::Ln => libm::log(a),
        ExprOp::Exp => libm::exp(a),
        _ => return Err("invalid unary op"),
    };
    push_val(stack, sp, res)
}

fn exec_binary(op: ExprOp, stack: &mut [f64; 64], sp: &mut usize) -> Result<(), &'static str> {
    let b = pop_val(stack, sp)?;
    let a = pop_val(stack, sp)?;
    let res = match op {
        ExprOp::Add => a + b,
        ExprOp::Sub => a - b,
        ExprOp::Mul => a * b,
        ExprOp::Div => a / b,
        ExprOp::Lt => bool_f64(a < b),
        ExprOp::Le => bool_f64(a <= b),
        ExprOp::Gt => bool_f64(a > b),
        ExprOp::Ge => bool_f64(a >= b),
        ExprOp::Eq => bool_f64(a == b),
        ExprOp::Ne => bool_f64(a != b),
        ExprOp::And => bool_f64(a != 0.0 && b != 0.0),
        ExprOp::Or => bool_f64(a != 0.0 || b != 0.0),
        ExprOp::Min => a.min(b),
        ExprOp::Max => a.max(b),
        ExprOp::Hypot => libm::hypot(a, b),
        _ => return Err("invalid binary op"),
    };
    push_val(stack, sp, res)
}

fn exec_ternary(op: ExprOp, stack: &mut [f64; 64], sp: &mut usize) -> Result<(), &'static str> {
    let c = pop_val(stack, sp)?;
    let b = pop_val(stack, sp)?;
    let a = pop_val(stack, sp)?;
    let res = match op {
        ExprOp::Clamp => clamp_f64(a, b, c),
        ExprOp::Select => {
            if a != 0.0 {
                b
            } else {
                c
            }
        }
        _ => return Err("invalid ternary op"),
    };
    push_val(stack, sp, res)
}

fn advance_pc(pc: usize, skip: u16, len: usize) -> Result<usize, &'static str> {
    let target = pc
        .checked_add(usize::from(skip))
        .ok_or("VM jump overflow")?;
    if target > len {
        return Err("VM jump out of bounds");
    }
    Ok(target)
}

#[inline]
fn bool_f64(b: bool) -> f64 {
    if b {
        1.0
    } else {
        0.0
    }
}

#[inline]
fn clamp_f64(v: f64, lo: f64, hi: f64) -> f64 {
    if v < lo {
        lo
    } else if v > hi {
        hi
    } else {
        v
    }
}

#[inline]
fn canon_zero(v: f64) -> f64 {
    if v == 0.0 {
        0.0
    } else {
        v
    }
}

#[inline]
fn canon_finite(v: f64) -> Result<f64, &'static str> {
    if v.is_finite() {
        Ok(canon_zero(v))
    } else {
        Err("non-finite value")
    }
}

/// Strict pure-byte base64 decoder (`% 4` length, final-only padding, and zeroed trailing bits).
pub fn decode_base64_lean(input: &str) -> Result<Vec<u8>, &'static str> {
    let clean: Vec<u8> = input.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    if !clean.len().is_multiple_of(4) {
        return Err("invalid base64 length");
    }
    let chunks = clean.as_chunks::<4>().0;
    let mut out = Vec::with_capacity(chunks.len() * 3);
    let last = chunks.len().saturating_sub(1);
    for (idx, chunk) in chunks.iter().enumerate() {
        decode_b64_quad(chunk, idx == last, &mut out)?;
    }
    Ok(out)
}

fn decode_b64_quad(quad: &[u8], is_last: bool, out: &mut Vec<u8>) -> Result<(), &'static str> {
    let a = b64_val(quad[0])?;
    let b = b64_val(quad[1])?;
    if quad[2] == b'=' {
        if !is_last || quad[3] != b'=' || (b & 0x0F) != 0 {
            return Err("invalid base64 padding");
        }
        out.push((a << 2) | (b >> 4));
        return Ok(());
    }
    let c = b64_val(quad[2])?;
    if quad[3] == b'=' {
        if !is_last || (c & 0x03) != 0 {
            return Err("invalid base64 padding");
        }
        out.push((a << 2) | (b >> 4));
        out.push((b << 4) | (c >> 2));
        return Ok(());
    }
    let d = b64_val(quad[3])?;
    out.push((a << 2) | (b >> 4));
    out.push((b << 4) | (c >> 2));
    out.push((c << 6) | d);
    Ok(())
}

fn b64_val(byte: u8) -> Result<u8, &'static str> {
    match byte {
        b'A'..=b'Z' => Ok(byte - b'A'),
        b'a'..=b'z' => Ok(byte - b'a' + 26),
        b'0'..=b'9' => Ok(byte - b'0' + 52),
        b'+' => Ok(62),
        b'/' => Ok(63),
        _ => Err("invalid base64 character"),
    }
}

// ---------------------------------------------------------------------------
// Hardened binary reader (zero serde, OOM-proof, trailing-byte-proof)
// ---------------------------------------------------------------------------

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    fn read_count(&mut self, min_elem_bytes: usize) -> Result<usize, &'static str> {
        let count = usize::from(self.u16()?);
        self.check_count(count, min_elem_bytes)
    }

    fn check_count(&self, count: usize, min_elem_bytes: usize) -> Result<usize, &'static str> {
        let needed = count.checked_mul(min_elem_bytes).ok_or("count overflow")?;
        if needed > self.remaining() {
            return Err("truncated binary IR");
        }
        Ok(count)
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], &'static str> {
        let end = self.pos.checked_add(n).ok_or("binary IR overflow")?;
        if end > self.data.len() {
            return Err("unexpected EOF in binary IR");
        }
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn u8(&mut self) -> Result<u8, &'static str> {
        Ok(self.take(1)?[0])
    }

    fn u16(&mut self) -> Result<u16, &'static str> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn u64(&mut self) -> Result<u64, &'static str> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn f32(&mut self) -> Result<f32, &'static str> {
        let b = self.take(4)?;
        let v = f32::from_bits(u32::from_le_bytes([b[0], b[1], b[2], b[3]]));
        if !v.is_finite() {
            return Err("non-finite f32 in binary IR");
        }
        Ok(v)
    }

    fn f64(&mut self) -> Result<f64, &'static str> {
        let v = f64::from_bits(self.u64()?);
        canon_finite(v)
    }

    fn string(&mut self) -> Result<String, &'static str> {
        let len = usize::from(self.u16()?);
        let bytes = self.take(len)?;
        let s = core::str::from_utf8(bytes).map_err(|_| "invalid UTF-8 in binary IR")?;
        Ok(String::from(s))
    }

    fn ops(&mut self) -> Result<Vec<ExprOp>, &'static str> {
        let n = self.read_count(1)?;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            let tag = self.u8()?;
            let op = match tag {
                0 => ExprOp::PushConst(self.f64()?),
                1 => ExprOp::LoadSlot(self.u16()?),
                TAG_JUMP => ExprOp::Jump(self.u16()?),
                TAG_JUMP_IF_FALSE => ExprOp::JumpIfFalse(self.u16()?),
                _ => *SIMPLE_OPS
                    .get(usize::from(tag - 2))
                    .ok_or("unknown ExprOp tag")?,
            };
            out.push(op);
        }
        for (i, &op) in out.iter().enumerate() {
            if let ExprOp::Jump(skip) | ExprOp::JumpIfFalse(skip) = op {
                advance_pc(i + 1, skip, out.len())?;
            }
        }
        Ok(out)
    }
}

/// Decode and strictly validate a `.simbin` binary IR buffer into `SimRuntimeIr`.
pub fn decode_binary_ir(bytes: &[u8]) -> Result<SimRuntimeIr, &'static str> {
    let mut r = Reader::new(bytes);
    if r.take(4)? != SIMBIN_MAGIC {
        return Err("invalid SIMBIN magic");
    }
    if r.u8()? != SIMBIN_VERSION {
        return Err("unsupported SIMBIN version");
    }
    let kind = r.u8()?;
    let dimensions = r.u8()?;
    let integrator_method = r.u8()?;
    let dt_ns = r.u64()?;
    let max_substeps = r.u16()?;
    let exact_event_clamping = r.u8()? != 0;
    let bounds = [r.f64()?, r.f64()?, r.f64()?, r.f64()?];
    validate_header(
        kind,
        dimensions,
        integrator_method,
        dt_ns,
        max_substeps,
        bounds,
    )?;

    let id = r.string()?;
    let title = r.string()?;
    let params = decode_params(&mut r)?;
    let presets = decode_presets(&mut r, params.len())?;
    let contracts = decode_contracts(&mut r, params.len())?;
    let repair_order = validate_repair_dag_binary(&contracts, params.len())?;

    let (state_names, state_inits, derived_exprs, deriv_exprs, events) = decode_sim_part(&mut r)?;
    let (bodies, walls, collisions, controls, ai_brain) = decode_game_part(&mut r)?;

    if r.pos != bytes.len() {
        return Err("trailing bytes in binary IR");
    }

    let mut rt = SimRuntimeIr {
        id,
        title,
        kind,
        dimensions,
        integrator_method,
        dt_ns,
        max_substeps,
        exact_event_clamping,
        bounds,
        params,
        presets,
        contracts,
        state_inits,
        state_names,
        derived_exprs,
        deriv_exprs,
        events,
        state_vals: Vec::new(),
        derived_vals: Vec::new(),
        bodies,
        walls,
        collisions,
        controls,
        ai_brain,
        scores: Vec::new(),
        step: 0,
        tunneled: false,
        contract_status: BinaryContractStatus::Ok,
        repair_order,
    };
    rt.reset();
    Ok(rt)
}

fn validate_header(
    kind: u8,
    dims: u8,
    method: u8,
    dt_ns: u64,
    max_substeps: u16,
    bounds: [f64; 4],
) -> Result<(), &'static str> {
    if kind > 1 || (dims != 2 && dims != 3) || method > 1 || dt_ns == 0 || max_substeps == 0 {
        return Err("invalid SIMBIN header");
    }
    if bounds[0] >= bounds[1] || bounds[2] >= bounds[3] {
        return Err("invalid SIMBIN bounds");
    }
    Ok(())
}

fn validate_repair_dag_binary(
    contracts: &[BinaryContract],
    n_params: usize,
) -> Result<Vec<usize>, &'static str> {
    let mut owner: Vec<Option<usize>> = vec![None; n_params];
    let mut indeg = vec![0u16; n_params];
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n_params];
    for (c_idx, c) in contracts.iter().enumerate() {
        if let Some((p_idx, _)) = &c.repair {
            let dst = usize::from(*p_idx);
            if owner[dst].is_some() {
                return Err("duplicate repair target in binary IR");
            }
            owner[dst] = Some(c_idx);
        }
        record_repair_edges(c, n_params, &mut adj, &mut indeg);
    }
    let mut queue: Vec<usize> = (0..n_params).filter(|&i| indeg[i] == 0).collect();
    let mut visited = 0usize;
    let mut order = Vec::new();
    while let Some(u) = queue.pop() {
        visited += 1;
        if let Some(c_idx) = owner[u] {
            order.push(c_idx);
        }
        for &v in &adj[u] {
            indeg[v] -= 1;
            if indeg[v] == 0 {
                queue.push(v);
            }
        }
    }
    if visited == n_params {
        Ok(order)
    } else {
        Err("cyclic repair graph in binary IR")
    }
}

fn record_repair_edges(
    contract: &BinaryContract,
    n_params: usize,
    adj: &mut [Vec<usize>],
    indeg: &mut [u16],
) {
    let Some((p_idx, ops)) = &contract.repair else {
        return;
    };
    let dst = usize::from(*p_idx);
    for &op in ops {
        if let ExprOp::LoadSlot(slot) = op {
            let src = usize::from(slot);
            if src < n_params && src != dst {
                adj[src].push(dst);
                indeg[dst] = indeg[dst].saturating_add(1);
            }
        }
    }
}

fn decode_params(r: &mut Reader<'_>) -> Result<Vec<BinaryParam>, &'static str> {
    let n = r.read_count(28)?;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let name = r.string()?;
        let value = r.f64()?;
        let min = r.f64()?;
        let max = r.f64()?;
        if min > max {
            return Err("invalid param min > max");
        }
        let unit = r.string()?;
        out.push(BinaryParam {
            name,
            value,
            default_value: value,
            min,
            max,
            unit,
        });
    }
    Ok(out)
}

fn decode_presets(r: &mut Reader<'_>, n_params: usize) -> Result<Vec<BinaryPreset>, &'static str> {
    let n = r.read_count(4)?;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let id = r.string()?;
        let m = r.read_count(10)?;
        let mut overrides = Vec::with_capacity(m);
        for _ in 0..m {
            let p_idx = r.u16()?;
            if usize::from(p_idx) >= n_params {
                return Err("preset param index out of bounds");
            }
            overrides.push((p_idx, r.f64()?));
        }
        out.push(BinaryPreset { id, overrides });
    }
    Ok(out)
}

fn decode_contracts(
    r: &mut Reader<'_>,
    n_params: usize,
) -> Result<Vec<BinaryContract>, &'static str> {
    let n = r.read_count(6)?;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let id = r.string()?;
        let kind = r.u8()?;
        if kind > 1 {
            return Err("invalid contract kind");
        }
        let expr = r.ops()?;
        let has_rep = r.u8()?;
        let repair = match has_rep {
            0 => None,
            1 => {
                let p_idx = r.u16()?;
                if usize::from(p_idx) >= n_params {
                    return Err("repair param index out of bounds");
                }
                Some((p_idx, r.ops()?))
            }
            _ => return Err("invalid repair flag"),
        };
        out.push(BinaryContract {
            id,
            kind,
            expr,
            repair,
        });
    }
    Ok(out)
}

type SimPart = (
    Vec<String>,
    Vec<Vec<ExprOp>>,
    Vec<Vec<ExprOp>>,
    Vec<Vec<ExprOp>>,
    Vec<BinaryEvent>,
);

fn decode_sim_part(r: &mut Reader<'_>) -> Result<SimPart, &'static str> {
    let n_state = r.read_count(6)?;
    let mut state_names = Vec::with_capacity(n_state);
    let mut state_inits = Vec::with_capacity(n_state);
    let mut deriv_exprs = Vec::with_capacity(n_state);
    for _ in 0..n_state {
        state_names.push(r.string()?);
        state_inits.push(r.ops()?);
        deriv_exprs.push(r.ops()?);
    }
    let n_der = r.read_count(2)?;
    let mut derived_exprs = Vec::with_capacity(n_der);
    for _ in 0..n_der {
        derived_exprs.push(r.ops()?);
    }
    let n_ev = r.read_count(5)?;
    let mut events = Vec::with_capacity(n_ev);
    for _ in 0..n_ev {
        let when = r.ops()?;
        let guard = match r.u8()? {
            0 => None,
            1 => Some(r.ops()?),
            _ => return Err("invalid guard flag"),
        };
        let n_asgn = r.read_count(4)?;
        let mut assigns = Vec::with_capacity(n_asgn);
        for _ in 0..n_asgn {
            assigns.push((r.u16()?, r.ops()?));
        }
        events.push(BinaryEvent {
            when,
            guard,
            assigns,
        });
    }
    Ok((state_names, state_inits, derived_exprs, deriv_exprs, events))
}

type GamePart = (
    Vec<BinaryBody>,
    Vec<BinaryWall>,
    Vec<BinaryCollision>,
    Vec<BinaryControl>,
    Option<BinaryAiBrain>,
);

fn decode_game_part(r: &mut Reader<'_>) -> Result<GamePart, &'static str> {
    let bodies = decode_bodies(r)?;
    let n_bodies = bodies.len();
    let walls = decode_walls(r, n_bodies)?;
    let collisions = decode_collisions(r, n_bodies)?;
    let controls = decode_controls(r, n_bodies)?;
    let ai_brain = match r.u8()? {
        0 => None,
        1 => Some(decode_ai_brain(r, n_bodies)?),
        _ => return Err("invalid ai_brain flag"),
    };
    Ok((bodies, walls, collisions, controls, ai_brain))
}

fn decode_bodies(r: &mut Reader<'_>) -> Result<Vec<BinaryBody>, &'static str> {
    let n = r.read_count(48)?;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let id = r.string()?;
        let shape = r.u8()?;
        if shape > 1 {
            return Err("invalid body shape");
        }
        let radius = r.f64()?;
        let size = [r.f64()?, r.f64()?];
        let pos = [r.f64()?, r.f64()?];
        let vx = r.ops()?;
        let vy = r.ops()?;
        let axis_lock = r.u8()?;
        if axis_lock > 2 {
            return Err("invalid axis_lock");
        }
        out.push(BinaryBody {
            id,
            shape,
            radius,
            size,
            init_pos: pos,
            init_vel: [0.0, 0.0],
            pos,
            vel: [0.0, 0.0],
            init_vel_exprs: [vx, vy],
            axis_lock,
        });
    }
    Ok(out)
}

fn decode_walls(r: &mut Reader<'_>, n_bodies: usize) -> Result<Vec<BinaryWall>, &'static str> {
    let n = r.read_count(12)?;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let side = r.u8()?;
        let response = r.u8()?;
        if side > 3 || response > 1 {
            return Err("invalid wall enum");
        }
        let restitution = r.f64()?;
        let award_score = match r.u8()? {
            0 => None,
            1 => Some(r.string()?),
            _ => return Err("invalid award flag"),
        };
        let reset_entity = match r.u8()? {
            0 => None,
            1 => {
                let idx = r.u16()?;
                if usize::from(idx) >= n_bodies {
                    return Err("wall reset_entity out of bounds");
                }
                Some(idx)
            }
            _ => return Err("invalid reset flag"),
        };
        out.push(BinaryWall {
            side,
            response,
            restitution,
            award_score,
            reset_entity,
        });
    }
    Ok(out)
}

fn decode_collisions(
    r: &mut Reader<'_>,
    n_bodies: usize,
) -> Result<Vec<BinaryCollision>, &'static str> {
    let n = r.read_count(15)?;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let body_a = r.u16()?;
        let body_b = r.u16()?;
        let mode = r.u8()?;
        if usize::from(body_a) >= n_bodies || usize::from(body_b) >= n_bodies || mode > 1 {
            return Err("invalid collision spec");
        }
        let restitution = r.ops()?;
        let max_deflect_rad = r.f64()?;
        out.push(BinaryCollision {
            body_a,
            body_b,
            mode,
            restitution,
            max_deflect_rad,
        });
    }
    Ok(out)
}

fn decode_controls(
    r: &mut Reader<'_>,
    n_bodies: usize,
) -> Result<Vec<BinaryControl>, &'static str> {
    let n = r.read_count(4)?;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let target = r.u16()?;
        if usize::from(target) >= n_bodies {
            return Err("control target out of bounds");
        }
        out.push(BinaryControl {
            target,
            speed: r.ops()?,
        });
    }
    Ok(out)
}

fn decode_ai_brain(r: &mut Reader<'_>, n_bodies: usize) -> Result<BinaryAiBrain, &'static str> {
    let target = r.u16()?;
    let kind = r.u8()?;
    if usize::from(target) >= n_bodies || kind > 1 {
        return Err("invalid ai_brain header");
    }
    let n_in = r.read_count(18)?;
    let mut input_slots = Vec::with_capacity(n_in);
    let mut norm_mean = Vec::with_capacity(n_in);
    let mut norm_std = Vec::with_capacity(n_in);
    for _ in 0..n_in {
        input_slots.push(r.u16()?);
        norm_mean.push(r.f64()?);
        norm_std.push(r.f64()?);
    }
    let n_ax = r.read_count(1)?;
    let mut output_axes = Vec::with_capacity(n_ax);
    for _ in 0..n_ax {
        let ax = r.u8()?;
        if ax > 1 {
            return Err("invalid ai output axis");
        }
        output_axes.push(ax);
    }
    let output_scale = r.ops()?;
    let n_layers = r.read_count(4)?;
    let mut layers = Vec::with_capacity(n_layers);
    for _ in 0..n_layers {
        layers.push(decode_mlp_layer(r)?);
    }
    Ok(BinaryAiBrain {
        target,
        kind,
        input_slots,
        norm_mean,
        norm_std,
        output_axes,
        output_scale,
        layers,
    })
}

fn decode_mlp_layer(r: &mut Reader<'_>) -> Result<BinaryMlpLayer, &'static str> {
    let in_dim = r.u16()?;
    let out_dim = r.u16()?;
    let n_w = usize::from(in_dim)
        .checked_mul(usize::from(out_dim))
        .ok_or("MLP weight overflow")?;
    let n_w = r.check_count(n_w, 4)?;
    let n_b = r.check_count(usize::from(out_dim), 4)?;
    let mut weights = Vec::with_capacity(n_w);
    for _ in 0..n_w {
        weights.push(r.f32()?);
    }
    let mut biases = Vec::with_capacity(n_b);
    for _ in 0..n_b {
        biases.push(r.f32()?);
    }
    Ok(BinaryMlpLayer {
        in_dim,
        out_dim,
        weights,
        biases,
    })
}

// ---------------------------------------------------------------------------
// Native encoder (`json` feature)
// ---------------------------------------------------------------------------

#[cfg(feature = "json")]
mod encoder {
    use std::collections::{BTreeMap, BTreeSet, VecDeque};

    use super::{
        ExprOp, SIMBIN_MAGIC, SIMBIN_VERSION, SIMPLE_OPS, SLOT_BODY_FLAG, SLOT_CLOCK_STEP,
        SLOT_CLOCK_T, SLOT_TUNNELED, TAG_JUMP, TAG_JUMP_IF_FALSE,
    };
    use crate::apr_mlp::{decode_base64, AprMlp};
    use crate::expression::CompiledExpr;
    use crate::manifest::{
        AiBrainKind, AxisLock, BodyShape, CollisionMode, ContractKind, IntegratorMethod, SimKind,
        SimManifest, WallResponse, WallSide,
    };

    fn write_u16(out: &mut Vec<u8>, v: usize) -> Result<(), &'static str> {
        let n = u16::try_from(v).map_err(|_| "length exceeds u16")?;
        out.extend_from_slice(&n.to_le_bytes());
        Ok(())
    }

    fn write_str(out: &mut Vec<u8>, s: &str) -> Result<(), &'static str> {
        write_u16(out, s.len())?;
        out.extend_from_slice(s.as_bytes());
        Ok(())
    }

    fn write_f64(out: &mut Vec<u8>, v: f64) {
        out.extend_from_slice(&v.to_bits().to_le_bytes());
    }

    fn write_ops(out: &mut Vec<u8>, ops: &[ExprOp]) -> Result<(), &'static str> {
        write_u16(out, ops.len())?;
        for &op in ops {
            match op {
                ExprOp::PushConst(v) => {
                    out.push(0);
                    write_f64(out, v);
                }
                ExprOp::LoadSlot(s) => {
                    out.push(1);
                    out.extend_from_slice(&s.to_le_bytes());
                }
                ExprOp::Jump(skip) => {
                    out.push(TAG_JUMP);
                    out.extend_from_slice(&skip.to_le_bytes());
                }
                ExprOp::JumpIfFalse(skip) => {
                    out.push(TAG_JUMP_IF_FALSE);
                    out.extend_from_slice(&skip.to_le_bytes());
                }
                other => {
                    let idx = SIMPLE_OPS
                        .iter()
                        .position(|&candidate| candidate == other)
                        .ok_or("unknown ExprOp")?;
                    out.push((idx + 2) as u8);
                }
            }
        }
        Ok(())
    }

    /// Bodies addressable by a `LoadSlot`: `SLOT_BODY_FLAG | b_idx << 3 | field`
    /// must stay below `SLOT_CLOCK_T` (0xFF00), so `b_idx < 0xFE0` (4064).
    const MAX_BODY_SLOTS: usize = ((SLOT_CLOCK_T - SLOT_BODY_FLAG) >> 3) as usize;

    /// Param/state/derived slots must stay below `SLOT_BODY_FLAG`, or the VM
    /// would read them as body fields.
    fn scalar_slot(i: usize) -> Option<u16> {
        u16::try_from(i).ok().filter(|&s| s < SLOT_BODY_FLAG)
    }

    struct SymTable<'a> {
        params: Vec<&'a str>,
        states: Vec<&'a str>,
        derived: Vec<String>,
        bodies: Vec<&'a str>,
    }

    impl<'a> SymTable<'a> {
        fn from_manifest(m: &'a SimManifest, derived_order: Vec<String>) -> Self {
            Self {
                params: m.parameters.keys().map(String::as_str).collect(),
                states: m.state.keys().map(String::as_str).collect(),
                derived: derived_order,
                bodies: m.bodies.iter().map(|b| b.id.as_str()).collect(),
            }
        }

        fn resolve(&self, sym: &str) -> Option<u16> {
            match sym {
                "t" => return Some(SLOT_CLOCK_T),
                "step" => return Some(SLOT_CLOCK_STEP),
                "collision.tunneled" => return Some(SLOT_TUNNELED),
                _ => {}
            }
            if let Some(i) = self.params.iter().position(|&k| k == sym) {
                return scalar_slot(i);
            }
            if let Some(i) = self.states.iter().position(|&k| k == sym) {
                return scalar_slot(self.params.len() + i);
            }
            if let Some(i) = self.derived.iter().position(|k| k == sym) {
                return scalar_slot(self.params.len() + self.states.len() + i);
            }
            let (b_id, field) = sym.split_once('.')?;
            let b_idx = self.bodies.iter().position(|&k| k == b_id)?;
            // `load_slot_at` tests the clock slots before the body flag, so a
            // body slot must stay below SLOT_CLOCK_T, and `b_idx << 3` must not
            // spill into the flag bit. Unaddressable bodies fail to resolve.
            if b_idx >= MAX_BODY_SLOTS {
                return None;
            }
            let f_code: u16 = match field {
                "x" => 0,
                "y" => 1,
                "vx" => 2,
                "vy" => 3,
                "speed" => 4,
                _ => return None,
            };
            Some(SLOT_BODY_FLAG | ((u16::try_from(b_idx).ok()?) << 3) | f_code)
        }

        fn compile(&self, src: &str) -> Result<Vec<ExprOp>, &'static str> {
            let expr = CompiledExpr::parse(src).map_err(|_| "expression parse failed")?;
            expr.to_binary_ops(&|s| self.resolve(s))
        }
    }

    type DerivedGraph = (BTreeMap<String, usize>, BTreeMap<String, Vec<String>>);

    fn build_derived_graph(
        derived: &BTreeMap<String, String>,
    ) -> Result<DerivedGraph, &'static str> {
        let mut indeg: BTreeMap<String, usize> =
            derived.keys().map(|k| (k.clone(), 0usize)).collect();
        let mut edges: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for (k, src) in derived {
            let expr = CompiledExpr::parse(src).map_err(|_| "derived parse failed")?;
            let deps: BTreeSet<&str> = expr
                .symbols()
                .iter()
                .map(String::as_str)
                .filter(|&s| s != k && derived.contains_key(s))
                .collect();
            for dep in deps {
                edges.entry(dep.to_string()).or_default().push(k.clone());
                if let Some(d) = indeg.get_mut(k) {
                    *d += 1;
                }
            }
        }
        Ok((indeg, edges))
    }

    fn topo_derived_names(derived: &BTreeMap<String, String>) -> Result<Vec<String>, &'static str> {
        let (mut indeg, edges) = build_derived_graph(derived)?;
        let mut q: VecDeque<String> = indeg
            .iter()
            .filter(|(_, &d)| d == 0)
            .map(|(k, _)| k.clone())
            .collect();
        let mut order = Vec::with_capacity(derived.len());
        while let Some(u) = q.pop_front() {
            order.push(u.clone());
            for v in edges.get(&u).into_iter().flatten() {
                if let Some(d) = indeg.get_mut(v) {
                    *d -= 1;
                    if *d == 0 {
                        q.push_back(v.clone());
                    }
                }
            }
        }
        if order.len() != derived.len() {
            return Err("cyclic derived expressions");
        }
        Ok(order)
    }

    fn encode_header_and_params(
        out: &mut Vec<u8>,
        manifest: &SimManifest,
        syms: &SymTable<'_>,
    ) -> Result<(), &'static str> {
        out.extend_from_slice(&SIMBIN_MAGIC);
        out.push(SIMBIN_VERSION);
        out.push(match manifest.kind {
            SimKind::Simulation => 0,
            SimKind::Game => 1,
        });
        out.push(manifest.arena.as_ref().map_or(2, |a| a.dimensions));
        out.push(match manifest.integrator.method {
            IntegratorMethod::Rk4 => 0,
            IntegratorMethod::SymplecticEuler | IntegratorMethod::VelocityVerlet => 1,
        });
        out.extend_from_slice(&manifest.integrator.dt_ns.to_le_bytes());
        let max_sub = usize::try_from(manifest.integrator.max_substeps)
            .map_err(|_| "max_substeps exceeds usize")?;
        write_u16(out, max_sub)?;
        out.push(u8::from(manifest.integrator.exact_event_clamping));
        let bounds = manifest
            .arena
            .as_ref()
            .map_or([0.0, 1.0, 0.0, 1.0], |a| a.bounds);
        for b in bounds {
            write_f64(out, b);
        }
        write_str(out, &manifest.id)?;
        write_str(out, &manifest.title)?;

        write_u16(out, manifest.parameters.len())?;
        for (name, spec) in &manifest.parameters {
            write_str(out, name)?;
            write_f64(out, spec.value);
            write_f64(out, spec.min);
            write_f64(out, spec.max);
            write_str(out, &spec.unit)?;
        }
        write_u16(out, manifest.presets.len())?;
        for preset in &manifest.presets {
            write_str(out, &preset.id)?;
            write_u16(out, preset.overrides.len())?;
            for (k, &v) in &preset.overrides {
                let idx = syms
                    .params
                    .iter()
                    .position(|&p| p == k)
                    .ok_or("unknown preset parameter")?;
                write_u16(out, idx)?;
                write_f64(out, v);
            }
        }
        Ok(())
    }

    fn encode_contracts_and_sim(
        out: &mut Vec<u8>,
        manifest: &SimManifest,
        syms: &SymTable<'_>,
    ) -> Result<(), &'static str> {
        write_u16(out, manifest.contracts.len())?;
        for c in &manifest.contracts {
            write_str(out, &c.id)?;
            out.push(match c.kind {
                ContractKind::ParameterInvariant => 0,
                ContractKind::RuntimeInvariant => 1,
            });
            write_ops(out, &syms.compile(&c.expr)?)?;
            if let Some(rep) = &c.repair {
                out.push(1);
                let idx = syms
                    .params
                    .iter()
                    .position(|&p| p == rep.param)
                    .ok_or("unknown repair parameter")?;
                write_u16(out, idx)?;
                write_ops(out, &syms.compile(&rep.clamp_expr)?)?;
            } else {
                out.push(0);
            }
        }

        write_u16(out, manifest.state.len())?;
        for (name, spec) in &manifest.state {
            write_str(out, name)?;
            write_ops(out, &syms.compile(&spec.init)?)?;
            let deriv_src = manifest.deriv.get(name).map_or("0.0", String::as_str);
            write_ops(out, &syms.compile(deriv_src)?)?;
        }

        write_u16(out, syms.derived.len())?;
        for name in &syms.derived {
            let expr_src = manifest.derived.get(name).map_or("0.0", String::as_str);
            write_ops(out, &syms.compile(expr_src)?)?;
        }

        write_u16(out, manifest.events.len())?;
        for ev in &manifest.events {
            write_ops(out, &syms.compile(&ev.when)?)?;
            if let Some(g) = &ev.guard_expr {
                out.push(1);
                write_ops(out, &syms.compile(g)?)?;
            } else {
                out.push(0);
            }
            write_u16(out, ev.assign.len())?;
            for (lhs, rhs) in &ev.assign {
                let idx = syms
                    .states
                    .iter()
                    .position(|&s| s == lhs)
                    .ok_or("unknown event assign state")?;
                write_u16(out, idx)?;
                write_ops(out, &syms.compile(rhs)?)?;
            }
        }
        Ok(())
    }

    fn encode_game_part(
        out: &mut Vec<u8>,
        manifest: &SimManifest,
        syms: &SymTable<'_>,
    ) -> Result<(), &'static str> {
        encode_bodies(out, manifest, syms)?;
        encode_walls(out, manifest, syms)?;
        encode_collisions_and_controls(out, manifest, syms)?;
        encode_ai_brain(out, manifest, syms)
    }

    fn encode_bodies(
        out: &mut Vec<u8>,
        manifest: &SimManifest,
        syms: &SymTable<'_>,
    ) -> Result<(), &'static str> {
        write_u16(out, manifest.bodies.len())?;
        for body in &manifest.bodies {
            write_str(out, &body.id)?;
            out.push(match body.shape {
                BodyShape::Circle => 0,
                BodyShape::Rect => 1,
            });
            write_f64(out, body.radius.unwrap_or(0.02));
            let sz = body.size.unwrap_or([0.02, 0.02]);
            write_f64(out, sz[0]);
            write_f64(out, sz[1]);
            write_f64(out, body.pos[0]);
            write_f64(out, body.pos[1]);
            let v_exprs = body
                .vel
                .as_ref()
                .map_or(["0.0", "0.0"], |v| [v[0].as_str(), v[1].as_str()]);
            write_ops(out, &syms.compile(v_exprs[0])?)?;
            write_ops(out, &syms.compile(v_exprs[1])?)?;
            out.push(match body.axis_lock {
                None => 0,
                Some(AxisLock::X) => 1,
                Some(AxisLock::Y) => 2,
            });
        }
        Ok(())
    }

    fn encode_walls(
        out: &mut Vec<u8>,
        manifest: &SimManifest,
        syms: &SymTable<'_>,
    ) -> Result<(), &'static str> {
        let walls = manifest
            .arena
            .as_ref()
            .map_or(&[][..], |a| a.walls.as_slice());
        write_u16(out, walls.len())?;
        for w in walls {
            out.push(match w.side {
                WallSide::Top => 0,
                WallSide::Bottom => 1,
                WallSide::Left => 2,
                WallSide::Right => 3,
            });
            out.push(match w.response {
                WallResponse::Elastic => 0,
                WallResponse::Goal => 1,
            });
            write_f64(out, w.restitution.unwrap_or(1.0));
            if let Some(side) = &w.award_score {
                out.push(1);
                write_str(out, side)?;
            } else {
                out.push(0);
            }
            if let Some(reset_id) = &w.reset_entity {
                out.push(1);
                let idx = syms
                    .bodies
                    .iter()
                    .position(|&b| b == reset_id)
                    .ok_or("unknown wall reset_entity")?;
                write_u16(out, idx)?;
            } else {
                out.push(0);
            }
        }
        Ok(())
    }

    fn encode_collisions_and_controls(
        out: &mut Vec<u8>,
        manifest: &SimManifest,
        syms: &SymTable<'_>,
    ) -> Result<(), &'static str> {
        write_u16(out, manifest.collisions.len())?;
        for col in &manifest.collisions {
            let a = syms
                .bodies
                .iter()
                .position(|&b| b == col.pair[0])
                .ok_or("unknown collision body A")?;
            let b = syms
                .bodies
                .iter()
                .position(|&k| k == col.pair[1])
                .ok_or("unknown collision body B")?;
            write_u16(out, a)?;
            write_u16(out, b)?;
            out.push(match col.mode {
                CollisionMode::Elastic => 0,
                CollisionMode::PongElastic => 1,
            });
            write_ops(out, &syms.compile(&col.restitution)?)?;
            write_f64(out, col.max_deflect_rad.unwrap_or(1.05));
        }

        write_u16(out, manifest.controls.len())?;
        for ctrl in &manifest.controls {
            let target = syms
                .bodies
                .iter()
                .position(|&b| b == ctrl.target)
                .ok_or("unknown control target")?;
            write_u16(out, target)?;
            write_ops(out, &syms.compile(&ctrl.speed)?)?;
        }
        Ok(())
    }

    fn encode_ai_brain(
        out: &mut Vec<u8>,
        manifest: &SimManifest,
        syms: &SymTable<'_>,
    ) -> Result<(), &'static str> {
        let Some(brain) = &manifest.ai_brain else {
            out.push(0);
            return Ok(());
        };
        out.push(1);
        let target = syms
            .bodies
            .iter()
            .position(|&b| b == brain.target)
            .ok_or("unknown ai_brain target")?;
        write_u16(out, target)?;
        out.push(match brain.kind {
            AiBrainKind::AprMlpV1 => 0,
            AiBrainKind::ProportionalTracker => 1,
        });
        let (means, stds) = match &brain.input_norm {
            Some(n) => (n.mean.as_slice(), n.std.as_slice()),
            None => (&[][..], &[][..]),
        };
        write_u16(out, brain.inputs.len())?;
        for (i, sym) in brain.inputs.iter().enumerate() {
            let slot = syms.resolve(sym).ok_or("unknown ai input symbol")?;
            out.extend_from_slice(&slot.to_le_bytes());
            write_f64(out, means.get(i).copied().unwrap_or(0.0));
            write_f64(out, stds.get(i).copied().unwrap_or(1.0));
        }
        let axes: Vec<u8> = if brain.outputs.is_empty() {
            vec![1]
        } else {
            brain
                .outputs
                .iter()
                .map(|o| u8::from(!o.ends_with(".vx_cmd")))
                .collect()
        };
        write_u16(out, axes.len())?;
        for ax in axes {
            out.push(ax);
        }
        write_ops(out, &syms.compile(&brain.output_scale)?)?;
        encode_mlp_layers(out, brain)
    }

    fn encode_mlp_layers(
        out: &mut Vec<u8>,
        brain: &crate::manifest::AiBrainSpec,
    ) -> Result<(), &'static str> {
        if brain.kind != AiBrainKind::AprMlpV1 {
            write_u16(out, 0)?;
            return Ok(());
        }
        let b64 = brain
            .weights_b64
            .as_deref()
            .ok_or("missing weights_b64 for binary IR")?;
        let raw = decode_base64(b64).map_err(|_| "invalid weights_b64")?;
        let mlp = AprMlp::from_bytes(&raw, brain.sha256.as_deref())
            .map_err(|_| "invalid .apr MLP weights")?;
        write_u16(out, mlp.layers.len())?;
        for layer in &mlp.layers {
            write_u16(out, layer.in_dim)?;
            write_u16(out, layer.out_dim)?;
            for &w in &layer.weights {
                out.extend_from_slice(&w.to_bits().to_le_bytes());
            }
            for &b in &layer.biases {
                out.extend_from_slice(&b.to_bits().to_le_bytes());
            }
        }
        Ok(())
    }

    /// Encode a validated `SimManifest` into compact `.simbin` binary IR bytes.
    pub fn encode_binary_ir(manifest: &SimManifest) -> Result<Vec<u8>, &'static str> {
        let derived_order = topo_derived_names(&manifest.derived)?;
        let syms = SymTable::from_manifest(manifest, derived_order);
        let mut out = Vec::with_capacity(512);
        encode_header_and_params(&mut out, manifest, &syms)?;
        encode_contracts_and_sim(&mut out, manifest, &syms)?;
        encode_game_part(&mut out, manifest, &syms)?;
        Ok(out)
    }

    #[cfg(test)]
    mod slot_range_tests {
        use super::*;

        fn table(names: &[String], n_bodies: usize) -> (Vec<&str>, Vec<String>) {
            let bodies: Vec<String> = (0..n_bodies).map(|i| format!("b{i}")).collect();
            (names.iter().map(String::as_str).collect(), bodies)
        }

        /// A body slot must never alias the clock slots (0xFF00..) or another
        /// body: `b_idx << 3` only has 12 bits below the body flag.
        #[test]
        fn body_slots_never_alias_clock_or_wrap() {
            let (params, bodies) = table(&[], 4097);
            let syms = SymTable {
                params,
                states: Vec::new(),
                derived: Vec::new(),
                bodies: bodies.iter().map(String::as_str).collect(),
            };
            let last_ok = syms.resolve("b4063.speed").expect("last addressable body");
            assert!(last_ok < SLOT_CLOCK_T);
            // 4064 << 3 | 0x8000 == 0xFF00 == SLOT_CLOCK_T: must be refused.
            assert_eq!(syms.resolve("b4064.x"), None);
            // 4096 << 3 overflows into the flag bit and would alias body 0.
            assert_eq!(syms.resolve("b4096.x"), None);
            assert_eq!(syms.resolve("b0.x"), Some(SLOT_BODY_FLAG));
        }

        /// A scalar slot at or above `SLOT_BODY_FLAG` would be read as a body.
        #[test]
        fn scalar_slots_stay_below_body_flag() {
            let names: Vec<String> = (0..=usize::from(SLOT_BODY_FLAG))
                .map(|i| format!("p{i}"))
                .collect();
            let (params, _) = table(&names, 0);
            let syms = SymTable {
                params,
                states: Vec::new(),
                derived: Vec::new(),
                bodies: Vec::new(),
            };
            assert_eq!(syms.resolve("p32767"), Some(0x7FFF));
            assert_eq!(syms.resolve("p32768"), None);
        }
    }
}

#[cfg(feature = "json")]
pub use encoder::encode_binary_ir;

#[cfg(all(test, feature = "yaml"))]
mod tests {
    use super::*;
    use crate::contracts::ContractMode;
    use crate::engine::{PlayerInput, SimEngine};
    use crate::manifest::SimManifest;

    const ROCKET_YAML: &str = include_str!("../examples/staged-rocket.sim.yaml");
    const PONG_YAML: &str = include_str!("../examples/pong-arena.game.yaml");

    #[test]
    fn differential_parity_staged_rocket_both_stages() {
        let rocket = SimManifest::from_yaml_str(ROCKET_YAML).expect("rocket yaml");
        let bytes = encode_binary_ir(&rocket).expect("encode rocket");
        let mut rt = decode_binary_ir(&bytes).expect("decode rocket");

        // Run past Stage 1 burnout (~116.7s = 2334 steps) and Stage 2 burnout (~196.7s = 3934 steps)
        // in Vacuum Tsiolkovsky preset to verify exact event clamping + tsiolkovsky_step_invariant.
        assert!(rt.apply_preset("vacuum_tsiolkovsky"));
        let mut m_vac = rocket;
        m_vac.apply_preset("vacuum_tsiolkovsky").expect("preset");
        let mut native = SimEngine::new(m_vac, ContractMode::Strict).expect("native vac");

        for _ in 0..4200 {
            native
                .step_once(PlayerInput::default())
                .expect("native step");
            rt.step_n(1);
            assert_eq!(rt.contract_status, BinaryContractStatus::Ok);
        }
        for (i, name) in rt.state_names.iter().enumerate() {
            let nat_v = native.state()[name];
            let bin_v = rt.state_vals[i];
            assert!(
                (nat_v - bin_v).abs() <= 1e-9 * nat_v.abs().max(1.0),
                "state {name} diverged: native={nat_v} vs binary={bin_v}"
            );
        }
        assert!(rt.set_param("mf_1", 15000.0));
        assert!(matches!(
            rt.contract_status,
            BinaryContractStatus::Falsified { .. }
        ));
        assert!(rt.repair().is_ok());
        assert_eq!(rt.contract_status, BinaryContractStatus::Ok);
    }

    #[test]
    fn differential_parity_pong_arena_ccd_and_ai() {
        let pong = SimManifest::from_yaml_str(PONG_YAML).expect("pong yaml");
        let bytes = encode_binary_ir(&pong).expect("encode pong");
        let mut rt = decode_binary_ir(&bytes).expect("decode pong");
        let mut native = SimEngine::new(pong, ContractMode::Strict).expect("native pong");

        for _ in 0..300 {
            native
                .step_once(PlayerInput::default())
                .expect("native pong");
            rt.step_n(1);
            assert_eq!(rt.contract_status, BinaryContractStatus::Ok);
            assert_eq!(rt.tunneled, false);
        }
        for (nb, bb) in native.bodies().iter().zip(rt.bodies.iter()) {
            assert!((nb.pos[0] - bb.pos[0]).abs() <= 1e-9);
            assert!((nb.pos[1] - bb.pos[1]).abs() <= 1e-9);
            assert!((nb.vel[0] - bb.vel[0]).abs() <= 1e-9);
            assert!((nb.vel[1] - bb.vel[1]).abs() <= 1e-9);
        }
        for (side, &cnt) in native.scores() {
            assert_eq!(rt.score(side), cnt);
        }
    }

    /// `set_body_pos` refuses NaN/Inf like `set_param` does, leaving the body untouched.
    #[test]
    fn set_body_pos_rejects_non_finite() {
        let pong = SimManifest::from_yaml_str(PONG_YAML).expect("pong yaml");
        let mut rt = decode_binary_ir(&encode_binary_ir(&pong).expect("encode")).expect("decode");
        let before = rt.bodies[0].clone();
        assert!(!rt.set_body_pos("ball", [f64::NAN, 0.3], false));
        assert!(!rt.set_body_pos("ball", [0.3, f64::INFINITY], true));
        assert_eq!(rt.bodies[0], before);
        assert!(rt.set_body_pos("ball", [0.25, 0.35], true));
        assert_eq!(rt.bodies[0].init_pos, [0.25, 0.35]);
    }

    #[test]
    fn decoder_rejects_malformed_oom_and_trailing_bytes() {
        let pong = SimManifest::from_yaml_str(PONG_YAML).expect("pong yaml");
        let mut valid = encode_binary_ir(&pong).expect("encode pong");
        valid.push(0xAA);
        assert!(decode_binary_ir(&valid).is_err());

        // Crafted OOM count (65535 params with 0 remaining bytes).
        let mut oom = Vec::new();
        oom.extend_from_slice(&SIMBIN_MAGIC);
        oom.extend_from_slice(&[SIMBIN_VERSION, 0, 2, 0]);
        oom.extend_from_slice(&16_666_667u64.to_le_bytes());
        oom.extend_from_slice(&8u16.to_le_bytes());
        oom.push(1);
        for b in [0.0_f64, 1.0, 0.0, 1.0] {
            oom.extend_from_slice(&b.to_bits().to_le_bytes());
        }
        oom.extend_from_slice(&[0, 0, 0, 0, 0xFF, 0xFF]);
        assert!(decode_binary_ir(&oom).is_err());

        assert_eq!(decode_base64_lean("U0lNQg==").expect("b64"), b"SIMB");
        assert!(decode_base64_lean("U0lN").is_ok());
        assert!(decode_base64_lean("ABC").is_err());
        assert!(decode_base64_lean("AA=A").is_err());
        assert!(decode_base64_lean("@@@@").is_err());
    }

    /// A collision pair that does not involve the ball must be skipped rather
    /// than aborting `find_earliest_paddle_hit` before later ball-paddle pairs.
    #[test]
    fn find_earliest_paddle_hit_skips_non_ball_pairs() {
        let pong = SimManifest::from_yaml_str(PONG_YAML).expect("pong yaml");
        let mut rt = decode_binary_ir(&encode_binary_ir(&pong).expect("encode")).expect("decode");
        let ball_idx = rt.bodies.iter().position(|b| b.id == "ball").expect("ball");
        let paddle_idx = rt.bodies.iter().position(|b| b.shape == 1).expect("paddle");
        // Insert a non-ball pair at index 0 before the ball-paddle pairs.
        rt.collisions.insert(
            0,
            BinaryCollision {
                body_a: paddle_idx as u16,
                body_b: paddle_idx as u16,
                mode: 1,
                restitution: vec![ExprOp::PushConst(1.0)],
                max_deflect_rad: 1.0,
            },
        );
        let pad_pos = rt.bodies[paddle_idx].pos;
        rt.bodies[ball_idx].pos = [pad_pos[0] + 0.05, pad_pos[1]];
        rt.bodies[ball_idx].vel = [-5.0, 0.0];
        let hit = rt.find_earliest_paddle_hit(ball_idx, 0.1);
        assert!(
            hit.is_some(),
            "paddle hit after non-ball pair must be found"
        );
    }

    /// `And`, `Or`, and `if(...)` short-circuit in the binary VM just like
    /// native `expression.rs`, so guarded division-by-zero branches never fault.
    #[test]
    fn short_circuit_and_or_if_match_native_on_guarded_div_zero() {
        use crate::expression::{CompiledExpr, Value};
        let pong = SimManifest::from_yaml_str(PONG_YAML).expect("pong yaml");
        let mut rt = decode_binary_ir(&encode_binary_ir(&pong).expect("encode")).expect("decode");
        rt.params.push(BinaryParam {
            name: String::from("x"),
            value: 0.0,
            default_value: 0.0,
            min: -10.0,
            max: 10.0,
            unit: String::new(),
        });
        let x_slot = (rt.params.len() - 1) as u16;

        let cases = [
            ("if(x != 0, 1 / x, 0)", 0.0, 0.0),
            ("if(x != 0, 1 / x, 0)", 4.0, 0.25),
            ("if(x == 0, 7, 1 / x)", 0.0, 7.0),
            ("if(x == 0, 7, 1 / x)", 2.0, 0.5),
            ("x != 0 && 1 / x > 0.1", 0.0, 0.0),
            ("x != 0 && 1 / x > 0.1", 2.0, 1.0),
            ("x == 0 || 1 / x > 0.1", 0.0, 1.0),
            ("x == 0 || 1 / x > 0.1", 20.0, 0.0),
        ];
        for (src, x_val, want) in cases {
            rt.params[usize::from(x_slot)].value = x_val;
            let expr = CompiledExpr::parse(src).expect("parse");
            let native_val = match expr.eval(&|_| Ok(Value::Num(x_val))).expect("native") {
                Value::Num(n) => n,
                Value::Bool(b) => bool_f64(b),
            };
            assert_eq!(native_val, want, "native {src} @ x={x_val}");

            let ops = expr.to_binary_ops(&|_| Some(x_slot)).expect("lower");
            // Round-trip bytecode through binary serialization as well.
            let mut buf = Vec::new();
            let count = u16::try_from(ops.len()).expect("len");
            buf.extend_from_slice(&count.to_le_bytes());
            for &op in &ops {
                match op {
                    ExprOp::PushConst(v) => {
                        buf.push(0);
                        buf.extend_from_slice(&v.to_bits().to_le_bytes());
                    }
                    ExprOp::LoadSlot(s) => {
                        buf.push(1);
                        buf.extend_from_slice(&s.to_le_bytes());
                    }
                    ExprOp::Jump(sk) => {
                        buf.push(TAG_JUMP);
                        buf.extend_from_slice(&sk.to_le_bytes());
                    }
                    ExprOp::JumpIfFalse(sk) => {
                        buf.push(TAG_JUMP_IF_FALSE);
                        buf.extend_from_slice(&sk.to_le_bytes());
                    }
                    other => {
                        let idx = SIMPLE_OPS.iter().position(|&c| c == other).expect("op");
                        buf.push((idx + 2) as u8);
                    }
                }
            }
            let decoded = Reader::new(&buf).ops().expect("decode ops");
            let got = rt.eval_ops_at(&decoded, &[], &[], 0.0).expect("vm eval");
            assert_eq!(got, native_val, "vm {src} @ x={x_val}");
        }

        // Out-of-bounds jump in untrusted bytecode must be refused at decode time.
        let bad_jump = [1u8, 0, TAG_JUMP, 5, 0];
        assert!(Reader::new(&bad_jump).ops().is_err());
    }

    /// `clamp_f64` matches native `expression.rs` even when `lo > hi`.
    #[test]
    fn clamp_f64_matches_native_when_lo_gt_hi() {
        use crate::expression::{CompiledExpr, Value};
        let expr = CompiledExpr::parse("clamp(x, lo, hi)").expect("parse");
        for (x, lo, hi) in [
            (5.0, 10.0, 2.0),
            (15.0, 10.0, 2.0),
            (5.0, 1.0, 10.0),
            (-1.0, 1.0, 10.0),
            (20.0, 1.0, 10.0),
        ] {
            let native = expr
                .eval_f64(&|name| {
                    Ok(Value::Num(match name {
                        "x" => x,
                        "lo" => lo,
                        _ => hi,
                    }))
                })
                .expect("native clamp");
            assert_eq!(clamp_f64(x, lo, hi), native, "clamp({x}, {lo}, {hi})");
        }
    }

    /// Strict base64 rejects non-final padding and non-zero unused trailing bits.
    #[test]
    fn decode_base64_lean_strict_padding_and_canonical_bits() {
        assert_eq!(decode_base64_lean("").expect("empty"), b"");
        assert_eq!(decode_base64_lean("AA==").expect("1 byte"), b"\x00");
        assert_eq!(decode_base64_lean("AAA=").expect("2 bytes"), b"\x00\x00");
        assert!(decode_base64_lean("AA==AAAA").is_err(), "non-final ==");
        assert!(decode_base64_lean("AAA=AAAA").is_err(), "non-final =");
        assert!(decode_base64_lean("AB==").is_err(), "non-zero pad bits ==");
        assert!(decode_base64_lean("AAB=").is_err(), "non-zero pad bits =");
        assert!(decode_base64_lean("====").is_err(), "all padding");
    }
}
