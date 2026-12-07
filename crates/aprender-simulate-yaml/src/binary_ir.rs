//! Compact zero-`serde`, zero-`sha2` binary IR (`.simbin`) for ultra-lean `wasm32` bundles.
//!
//! - Native (`json` feature): `encode_binary_ir(&SimManifest) -> Result<Vec<u8>, &'static str>`
//!   compiles validated manifests and bounded math expressions into flat RPN bytecode.
//! - `wasm32` (`--no-default-features`): `decode_binary_ir(&[u8])` + `SimRuntimeIr`
//!   executes both smooth RK4 ODE simulations and swept-2D games using only `libm`.

/// Magic header for `.simbin` binary IR payloads.
pub const SIMBIN_MAGIC: [u8; 4] = *b"SIMB";
/// Binary IR schema version.
pub const SIMBIN_VERSION: u8 = 1;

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
}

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
    /// Current position `[x, y]`.
    pub pos: [f64; 2],
    /// Current velocity `[vx, vy]`.
    pub vel: [f64; 2],
    /// Initial velocity expressions `[vx_expr, vy_expr]`.
    pub init_vel_exprs: [Vec<ExprOp>; 2],
    /// Axis lock (`0` = none, `1` = X, `2` = Y).
    pub axis_lock: u8,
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
    /// Fixed step size in nanoseconds.
    pub dt_ns: u64,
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
    /// Derived variable expressions (Simulation).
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
    /// Wall responses: `>= 0.0` elastic restitution, `< 0.0` goal reset (`[top, bottom, left, right]`).
    pub wall_restitution: [f64; 4],
    /// Current step index.
    pub step: u64,
    /// Whether any swept collision tunneled.
    pub tunneled: bool,
    /// Cached contract status.
    pub contract_status: BinaryContractStatus,
}

impl SimRuntimeIr {
    /// Reset simulation/game state to `t = 0` using current parameter values.
    pub fn reset(&mut self) {
        self.step = 0;
        self.tunneled = false;
        self.init_state_and_bodies();
        self.evaluate_contracts();
    }

    /// Current simulation time in seconds.
    #[must_use]
    pub fn time_secs(&self) -> f64 {
        (self.step as f64) * (self.dt_ns as f64) * 1e-9
    }

    /// Mutate a parameter by name and re-evaluate contracts.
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

    /// Run 8-pass box-clamped fixed-point repair on parameter contracts.
    pub fn repair(&mut self) -> Result<(), &'static str> {
        for _ in 0..8 {
            if self.apply_repair_pass() == 0.0 {
                break;
            }
        }
        self.reset();
        if self.contract_status == BinaryContractStatus::Ok {
            Ok(())
        } else {
            Err("unrepairable parameter state")
        }
    }

    fn apply_repair_pass(&mut self) -> f64 {
        for p in &mut self.params {
            p.value = canon_zero(clamp_f64(p.value, p.min, p.max));
        }
        let mut max_delta = 0.0_f64;
        for i in 0..self.contracts.len() {
            let delta = self.apply_single_repair(i);
            if delta > max_delta {
                max_delta = delta;
            }
        }
        max_delta
    }

    fn apply_single_repair(&mut self, contract_idx: usize) -> f64 {
        let Some((param_idx, ops)) = self.contracts[contract_idx].repair.clone() else {
            return 0.0;
        };
        let Some(new_val) = self.eval_ops(&ops) else {
            return 0.0;
        };
        let Some(p) = self.params.get_mut(usize::from(param_idx)) else {
            return 0.0;
        };
        let clamped = canon_zero(clamp_f64(new_val, p.min, p.max));
        let delta = (clamped - p.value).abs();
        p.value = clamped;
        delta
    }

    /// Update a body's position (and optionally its initial position at `t = 0`).
    pub fn set_body_pos(&mut self, id: &str, pos: [f64; 2], as_initial: bool) -> bool {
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
        for _ in 0..substeps {
            if self.kind == 0 {
                self.step_ode_rk4();
            } else {
                self.step_game_tick();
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

    fn init_state_and_bodies(&mut self) {
        let n_state = self.state_inits.len();
        self.state_vals.resize(n_state, 0.0);
        for i in 0..n_state {
            let ops = self.state_inits[i].clone();
            self.state_vals[i] = self.eval_ops(&ops).unwrap_or(0.0);
        }
        self.recompute_derived();

        let n_bodies = self.bodies.len();
        for i in 0..n_bodies {
            let vx_ops = self.bodies[i].init_vel_exprs[0].clone();
            let vy_ops = self.bodies[i].init_vel_exprs[1].clone();
            let vx = self.eval_ops(&vx_ops).unwrap_or(0.0);
            let vy = self.eval_ops(&vy_ops).unwrap_or(0.0);
            self.bodies[i].pos = self.bodies[i].init_pos;
            self.bodies[i].vel = [vx, vy];
        }
    }

    fn recompute_derived(&mut self) {
        let n = self.derived_exprs.len();
        self.derived_vals.resize(n, 0.0);
        for i in 0..n {
            let ops = self.derived_exprs[i].clone();
            self.derived_vals[i] = self.eval_ops(&ops).unwrap_or(0.0);
        }
    }

    fn eval_derivs(&mut self) -> Vec<f64> {
        self.recompute_derived();
        let n = self.deriv_exprs.len();
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let ops = self.deriv_exprs[i].clone();
            out.push(self.eval_ops(&ops).unwrap_or(0.0));
        }
        out
    }

    fn step_ode_rk4(&mut self) {
        let dt = (self.dt_ns as f64) * 1e-9;
        let y0 = self.state_vals.clone();
        let n = y0.len();
        if n == 0 {
            return;
        }
        let k1 = self.eval_derivs();
        for i in 0..n {
            self.state_vals[i] = y0[i] + 0.5 * dt * k1[i];
        }
        let k2 = self.eval_derivs();
        for i in 0..n {
            self.state_vals[i] = y0[i] + 0.5 * dt * k2[i];
        }
        let k3 = self.eval_derivs();
        for i in 0..n {
            self.state_vals[i] = y0[i] + dt * k3[i];
        }
        let k4 = self.eval_derivs();
        for i in 0..n {
            let next = y0[i] + (dt / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
            self.state_vals[i] = canon_zero(next);
        }
        self.recompute_derived();
        self.fire_events();
    }

    fn fire_events(&mut self) {
        let n_ev = self.events.len();
        for i in 0..n_ev {
            let when = self.events[i].when.clone();
            let triggered = self.eval_ops(&when).unwrap_or(0.0) != 0.0;
            if triggered {
                let assigns = self.events[i].assigns.clone();
                let mut next_vals = self.state_vals.clone();
                for (slot, rhs) in assigns {
                    if let Some(v) = self.eval_ops(&rhs) {
                        if let Some(dst) = next_vals.get_mut(usize::from(slot)) {
                            *dst = canon_zero(v);
                        }
                    }
                }
                self.state_vals = next_vals;
                self.recompute_derived();
            }
        }
    }

    fn step_game_tick(&mut self) {
        let dt = (self.dt_ns as f64) * 1e-9;
        let bounds = self.bounds;
        let walls = self.wall_restitution;
        for b in &mut self.bodies {
            if b.axis_lock != 2 {
                b.pos[0] = canon_zero(b.pos[0] + b.vel[0] * dt);
            }
            if b.axis_lock != 1 {
                b.pos[1] = canon_zero(b.pos[1] + b.vel[1] * dt);
            }
            if b.shape == 0 {
                collide_circle_walls(b, bounds, walls);
            }
        }
    }

    fn evaluate_contracts(&mut self) {
        let count = self.contracts.len();
        for i in 0..count {
            let ops = self.contracts[i].expr.clone();
            let ok = self.eval_ops(&ops).is_some_and(|v| v != 0.0);
            if !ok {
                self.contract_status = BinaryContractStatus::Falsified {
                    id: self.contracts[i].id.clone(),
                };
                return;
            }
        }
        self.contract_status = BinaryContractStatus::Ok;
    }

    fn load_slot(&self, slot: u16) -> f64 {
        match slot {
            SLOT_CLOCK_T => return self.time_secs(),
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
        let ns = self.state_vals.len();
        if idx < np + ns {
            return self.state_vals[idx - np];
        }
        self.derived_vals.get(idx - np - ns).copied().unwrap_or(0.0)
    }

    fn load_body_slot(&self, slot: u16) -> f64 {
        let raw = slot & !SLOT_BODY_FLAG;
        let b_idx = usize::from(raw >> 3);
        let Some(b) = self.bodies.get(b_idx) else {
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

    fn eval_ops(&self, ops: &[ExprOp]) -> Option<f64> {
        let mut stack = [0.0_f64; 64];
        let mut sp = 0usize;
        for &op in ops {
            exec_op(op, self, &mut stack, &mut sp)?;
        }
        if sp == 1 && stack[0].is_finite() {
            Some(canon_zero(stack[0]))
        } else {
            None
        }
    }
}

fn collide_circle_walls(b: &mut BinaryBody, bounds: [f64; 4], walls: [f64; 4]) {
    let [x_min, x_max, y_min, y_max] = bounds;
    let r = b.radius;
    if b.pos[1] + r > y_max {
        b.pos[1] = y_max - r;
        b.vel[1] = -b.vel[1].abs() * walls[0].max(0.0);
    } else if b.pos[1] - r < y_min {
        b.pos[1] = y_min + r;
        b.vel[1] = b.vel[1].abs() * walls[1].max(0.0);
    }
    collide_horizontal_wall(b, x_min, x_max, walls[2], walls[3]);
}

fn collide_horizontal_wall(
    b: &mut BinaryBody,
    x_min: f64,
    x_max: f64,
    left_rest: f64,
    right_rest: f64,
) {
    let r = b.radius;
    if b.pos[0] - r < x_min {
        if left_rest < 0.0 {
            b.pos = b.init_pos;
        } else {
            b.pos[0] = x_min + r;
            b.vel[0] = b.vel[0].abs() * left_rest;
        }
    } else if b.pos[0] + r > x_max {
        if right_rest < 0.0 {
            b.pos = b.init_pos;
        } else {
            b.pos[0] = x_max - r;
            b.vel[0] = -b.vel[0].abs() * right_rest;
        }
    }
}

fn exec_op(op: ExprOp, rt: &SimRuntimeIr, stack: &mut [f64; 64], sp: &mut usize) -> Option<()> {
    match op {
        ExprOp::PushConst(v) => push_val(stack, sp, v),
        ExprOp::LoadSlot(s) => push_val(stack, sp, rt.load_slot(s)),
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

fn push_val(stack: &mut [f64; 64], sp: &mut usize, v: f64) -> Option<()> {
    if *sp >= stack.len() || !v.is_finite() {
        return None;
    }
    stack[*sp] = canon_zero(v);
    *sp += 1;
    Some(())
}

fn pop_val(stack: &[f64; 64], sp: &mut usize) -> Option<f64> {
    if *sp == 0 {
        return None;
    }
    *sp -= 1;
    Some(stack[*sp])
}

fn exec_unary(op: ExprOp, stack: &mut [f64; 64], sp: &mut usize) -> Option<()> {
    let a = pop_val(stack, sp)?;
    let res = match op {
        ExprOp::Neg => -a,
        ExprOp::Not => {
            if a == 0.0 {
                1.0
            } else {
                0.0
            }
        }
        ExprOp::Abs => a.abs(),
        ExprOp::Sqrt => libm::sqrt(a),
        ExprOp::Sin => libm::sin(a),
        ExprOp::Cos => libm::cos(a),
        ExprOp::Ln => libm::log(a),
        ExprOp::Exp => libm::exp(a),
        _ => return None,
    };
    push_val(stack, sp, res)
}

fn exec_binary(op: ExprOp, stack: &mut [f64; 64], sp: &mut usize) -> Option<()> {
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
        _ => return None,
    };
    push_val(stack, sp, res)
}

fn exec_ternary(op: ExprOp, stack: &mut [f64; 64], sp: &mut usize) -> Option<()> {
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
        _ => return None,
    };
    push_val(stack, sp, res)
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
    v.max(lo).min(hi)
}

#[inline]
fn canon_zero(v: f64) -> f64 {
    if v == 0.0 {
        0.0
    } else {
        v
    }
}

/// Pure-byte base64 decoder with zero external dependencies.
pub fn decode_base64_lean(input: &str) -> Result<Vec<u8>, &'static str> {
    let mut out = Vec::with_capacity((input.len() * 3) / 4);
    let mut buf = 0u32;
    let mut bits = 0u8;
    for byte in input.bytes() {
        if byte.is_ascii_whitespace() || byte == b'=' {
            continue;
        }
        let val = match byte {
            b'A'..=b'Z' => byte - b'A',
            b'a'..=b'z' => byte - b'a' + 26,
            b'0'..=b'9' => byte - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return Err("invalid base64 character"),
        };
        buf = (buf << 6) | u32::from(val);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xFF) as u8);
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Binary reader (zero serde)
// ---------------------------------------------------------------------------

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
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

    fn f64(&mut self) -> Result<f64, &'static str> {
        let v = f64::from_bits(self.u64()?);
        if !v.is_finite() {
            return Err("non-finite float in binary IR");
        }
        Ok(canon_zero(v))
    }

    fn string(&mut self) -> Result<String, &'static str> {
        let len = usize::from(self.u16()?);
        let bytes = self.take(len)?;
        let s = core::str::from_utf8(bytes).map_err(|_| "invalid UTF-8 in binary IR")?;
        Ok(String::from(s))
    }

    fn ops(&mut self) -> Result<Vec<ExprOp>, &'static str> {
        let n = usize::from(self.u16()?);
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            let tag = self.u8()?;
            let op = match tag {
                0 => ExprOp::PushConst(self.f64()?),
                1 => ExprOp::LoadSlot(self.u16()?),
                _ => *SIMPLE_OPS
                    .get(usize::from(tag - 2))
                    .ok_or("unknown ExprOp tag")?,
            };
            out.push(op);
        }
        Ok(out)
    }
}

/// Decode a `.simbin` binary IR buffer into an executable `SimRuntimeIr`.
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
    let dt_ns = r.u64()?;
    let bounds = [r.f64()?, r.f64()?, r.f64()?, r.f64()?];
    let id = r.string()?;
    let title = r.string()?;

    let params = decode_params(&mut r)?;
    let presets = decode_presets(&mut r)?;
    let contracts = decode_contracts(&mut r)?;

    let (state_names, state_inits, derived_exprs, deriv_exprs, events) = decode_sim_part(&mut r)?;
    let (bodies, wall_restitution) = decode_game_part(&mut r)?;

    let mut rt = SimRuntimeIr {
        id,
        title,
        kind,
        dimensions,
        dt_ns,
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
        wall_restitution,
        step: 0,
        tunneled: false,
        contract_status: BinaryContractStatus::Ok,
    };
    rt.reset();
    Ok(rt)
}

fn decode_params(r: &mut Reader<'_>) -> Result<Vec<BinaryParam>, &'static str> {
    let n = usize::from(r.u16()?);
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let name = r.string()?;
        let value = r.f64()?;
        let min = r.f64()?;
        let max = r.f64()?;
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

fn decode_presets(r: &mut Reader<'_>) -> Result<Vec<BinaryPreset>, &'static str> {
    let n = usize::from(r.u16()?);
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let id = r.string()?;
        let m = usize::from(r.u16()?);
        let mut overrides = Vec::with_capacity(m);
        for _ in 0..m {
            overrides.push((r.u16()?, r.f64()?));
        }
        out.push(BinaryPreset { id, overrides });
    }
    Ok(out)
}

fn decode_contracts(r: &mut Reader<'_>) -> Result<Vec<BinaryContract>, &'static str> {
    let n = usize::from(r.u16()?);
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let id = r.string()?;
        let kind = r.u8()?;
        let expr = r.ops()?;
        let has_repair = r.u8()? != 0;
        let repair = if has_repair {
            Some((r.u16()?, r.ops()?))
        } else {
            None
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
    let n_state = usize::from(r.u16()?);
    let mut state_names = Vec::with_capacity(n_state);
    let mut state_inits = Vec::with_capacity(n_state);
    let mut deriv_exprs = Vec::with_capacity(n_state);
    for _ in 0..n_state {
        state_names.push(r.string()?);
        state_inits.push(r.ops()?);
        deriv_exprs.push(r.ops()?);
    }
    let n_der = usize::from(r.u16()?);
    let mut derived_exprs = Vec::with_capacity(n_der);
    for _ in 0..n_der {
        derived_exprs.push(r.ops()?);
    }
    let n_ev = usize::from(r.u16()?);
    let mut events = Vec::with_capacity(n_ev);
    for _ in 0..n_ev {
        let when = r.ops()?;
        let n_asgn = usize::from(r.u16()?);
        let mut assigns = Vec::with_capacity(n_asgn);
        for _ in 0..n_asgn {
            assigns.push((r.u16()?, r.ops()?));
        }
        events.push(BinaryEvent { when, assigns });
    }
    Ok((state_names, state_inits, derived_exprs, deriv_exprs, events))
}

fn decode_game_part(r: &mut Reader<'_>) -> Result<(Vec<BinaryBody>, [f64; 4]), &'static str> {
    let n_bodies = usize::from(r.u16()?);
    let mut bodies = Vec::with_capacity(n_bodies);
    for _ in 0..n_bodies {
        let id = r.string()?;
        let shape = r.u8()?;
        let radius = r.f64()?;
        let size = [r.f64()?, r.f64()?];
        let pos = [r.f64()?, r.f64()?];
        let vx = r.ops()?;
        let vy = r.ops()?;
        let axis_lock = r.u8()?;
        bodies.push(BinaryBody {
            id,
            shape,
            radius,
            size,
            init_pos: pos,
            pos,
            vel: [0.0, 0.0],
            init_vel_exprs: [vx, vy],
            axis_lock,
        });
    }
    let walls = [r.f64()?, r.f64()?, r.f64()?, r.f64()?];
    Ok((bodies, walls))
}

// ---------------------------------------------------------------------------
// Native encoder (`json` feature)
// ---------------------------------------------------------------------------

#[cfg(feature = "json")]
mod encoder {
    use super::{
        ExprOp, SIMBIN_MAGIC, SIMBIN_VERSION, SIMPLE_OPS, SLOT_BODY_FLAG, SLOT_CLOCK_STEP,
        SLOT_CLOCK_T, SLOT_TUNNELED,
    };
    use crate::expression::CompiledExpr;
    use crate::manifest::{
        AxisLock, BodyShape, ContractKind, SimKind, SimManifest, WallResponse, WallSide,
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

    struct SymTable<'a> {
        params: Vec<&'a str>,
        states: Vec<&'a str>,
        derived: Vec<&'a str>,
        bodies: Vec<&'a str>,
    }

    impl<'a> SymTable<'a> {
        fn from_manifest(m: &'a SimManifest) -> Self {
            Self {
                params: m.parameters.keys().map(String::as_str).collect(),
                states: m.state.keys().map(String::as_str).collect(),
                derived: m.derived.keys().map(String::as_str).collect(),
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
                return u16::try_from(i).ok();
            }
            if let Some(i) = self.states.iter().position(|&k| k == sym) {
                return u16::try_from(self.params.len() + i).ok();
            }
            if let Some(i) = self.derived.iter().position(|&k| k == sym) {
                return u16::try_from(self.params.len() + self.states.len() + i).ok();
            }
            let (b_id, field) = sym.split_once('.')?;
            let b_idx = self.bodies.iter().position(|&k| k == b_id)?;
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
        out.extend_from_slice(&manifest.integrator.dt_ns.to_le_bytes());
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

        write_u16(out, manifest.derived.len())?;
        for expr_src in manifest.derived.values() {
            write_ops(out, &syms.compile(expr_src)?)?;
        }

        write_u16(out, manifest.events.len())?;
        for ev in &manifest.events {
            write_ops(out, &syms.compile(&ev.when)?)?;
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

        let mut walls = [1.0_f64; 4];
        if let Some(arena) = &manifest.arena {
            for w in &arena.walls {
                let idx = match w.side {
                    WallSide::Top => 0,
                    WallSide::Bottom => 1,
                    WallSide::Left => 2,
                    WallSide::Right => 3,
                };
                walls[idx] = match w.response {
                    WallResponse::Elastic => w.restitution.unwrap_or(1.0),
                    WallResponse::Goal => -1.0,
                };
            }
        }
        for w in walls {
            write_f64(out, w);
        }
        Ok(())
    }

    /// Encode a validated `SimManifest` into compact `.simbin` binary IR bytes.
    pub fn encode_binary_ir(manifest: &SimManifest) -> Result<Vec<u8>, &'static str> {
        let syms = SymTable::from_manifest(manifest);
        let mut out = Vec::with_capacity(512);
        encode_header_and_params(&mut out, manifest, &syms)?;
        encode_contracts_and_sim(&mut out, manifest, &syms)?;
        encode_game_part(&mut out, manifest, &syms)?;
        Ok(out)
    }
}

#[cfg(feature = "json")]
pub use encoder::encode_binary_ir;

#[cfg(all(test, feature = "yaml"))]
mod tests {
    use super::*;
    use crate::manifest::SimManifest;

    const ROCKET_YAML: &str = include_str!("../examples/staged-rocket.sim.yaml");
    const PONG_YAML: &str = include_str!("../examples/pong-arena.game.yaml");

    #[test]
    fn binary_ir_roundtrip_staged_rocket() {
        let rocket = SimManifest::from_yaml_str(ROCKET_YAML).expect("rocket yaml");
        let bytes = encode_binary_ir(&rocket).expect("encode rocket");
        assert!(bytes.starts_with(&SIMBIN_MAGIC));
        let mut rt = decode_binary_ir(&bytes).expect("decode rocket");
        assert_eq!(rt.contract_status, BinaryContractStatus::Ok);
        rt.step_n(5);
        assert_eq!(rt.step, 5);
        assert!(rt.set_param("mf_1", 15000.0));
        assert!(matches!(
            rt.contract_status,
            BinaryContractStatus::Falsified { .. }
        ));
        assert!(rt.repair().is_ok());
        assert_eq!(rt.contract_status, BinaryContractStatus::Ok);
        assert!(rt.apply_preset("vacuum_tsiolkovsky"));
    }

    #[test]
    fn binary_ir_roundtrip_pong_and_base64() {
        let pong = SimManifest::from_yaml_str(PONG_YAML).expect("pong yaml");
        let pbytes = encode_binary_ir(&pong).expect("encode pong");
        let mut prt = decode_binary_ir(&pbytes).expect("decode pong");
        assert_eq!(prt.bodies.len(), 3);
        prt.step_n(10);
        assert_eq!(prt.step, 10);
        assert!(prt.set_body_pos("ball", [0.25, 0.45], true));
        assert!(prt.set_param("restitution", 1.5));
        assert!(matches!(
            prt.contract_status,
            BinaryContractStatus::Falsified { .. }
        ));
        assert!(prt.repair().is_ok());
        assert_eq!(prt.contract_status, BinaryContractStatus::Ok);
        assert_eq!(decode_base64_lean("U0lNQg==").expect("b64"), b"SIMB");
        assert!(decode_base64_lean("@@@").is_err());
        assert!(decode_binary_ir(b"NOPE").is_err());
    }
}
