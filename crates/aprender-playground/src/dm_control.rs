//! Classic-control `dm_control` benchmark environments defined via embedded MJCF XML
//! and backed by `aprender-physics`.

use std::f64::consts::{PI, TAU};

use aprender_physics::{parse_mjcf, step, PhysicsModel, PhysicsState};

use crate::env::{PlaygroundEnv, SplitMix64, StepInfo, StepOutput};
use crate::error::{check_finite_scalar, check_finite_slice, PlaygroundError, PlaygroundResult};

/// Smooth MuJoCo `dm_control`-style tolerance reward function in `[0.0, 1.0]`.
///
/// Returns `1.0` when `x` lies in `[lower, upper]`, and decays smoothly via a Gaussian
/// sigmoid outside the interval so that at distance `margin` the value equals `value_at_margin`.
pub fn tolerance(x: f64, lower: f64, upper: f64, margin: f64, value_at_margin: f64) -> f64 {
    if !x.is_finite() {
        return 0.0;
    }
    if x >= lower && x <= upper {
        return 1.0;
    }
    if margin <= 0.0 || !margin.is_finite() {
        return 0.0;
    }
    let dist = if x < lower { lower - x } else { x - upper };
    let v = value_at_margin.clamp(1e-6, 1.0 - 1e-6);
    let scale = (-2.0 * v.ln()).sqrt();
    let scaled = (dist / margin) * scale;
    (-0.5 * scaled * scaled).exp()
}

/// Applies clamped action to `state.ctrl` and advances physics by `substeps` steps.
fn advance_physics(
    model: &PhysicsModel,
    state: &mut PhysicsState,
    action: &[f64],
    expected_action_dim: usize,
    substeps: usize,
) -> PlaygroundResult<()> {
    if action.len() != expected_action_dim {
        return Err(PlaygroundError::DimensionMismatch(format!(
            "action len {} != expected {expected_action_dim}",
            action.len()
        )));
    }
    check_finite_slice("action", action)?;
    for (dst, &src) in state.ctrl.iter_mut().zip(action.iter()) {
        *dst = src.clamp(-1.0, 1.0);
    }
    for _ in 0..substeps {
        step(model, state)?;
    }
    check_finite_slice("qpos", &state.qpos)?;
    check_finite_slice("qvel", &state.qvel)?;
    Ok(())
}

fn build_step_info(state: &PhysicsState, step_count: usize, episode_return: f64) -> StepInfo {
    StepInfo {
        step_count,
        sim_time: state.time,
        kinetic_energy: state.kinetic_energy,
        potential_energy: state.potential_energy,
        contact_count: state.contacts.len(),
        episode_return,
    }
}

fn q_at(slice: &[f64], idx: usize) -> f64 {
    slice.get(idx).copied().unwrap_or(0.0)
}

fn set_q(slice: &mut [f64], idx: usize, val: f64) {
    if let Some(slot) = slice.get_mut(idx) {
        *slot = val;
    }
}

// ============================================================================
// 1. Cartpole (Swingup & Balance)
// ============================================================================

const CARTPOLE_MJCF: &str = r#"<mujoco model="cartpole">
  <option timestep="0.01" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="rail" type="capsule" fromto="-3 0 0 3 0 0" size="0.02"/>
    <body name="cart" pos="0 0 0">
      <joint name="slider" type="slide" axis="1 0 0" range="-3 3" damping="0.05"/>
      <geom name="cart_geom" type="box" size="0.15 0.1 0.08" mass="1.0"/>
      <body name="pole" pos="0 0 0">
        <joint name="hinge" type="hinge" axis="0 1 0" damping="0.01"/>
        <geom name="pole_geom" type="capsule" fromto="0 0 0 0 0 0.6" size="0.03" mass="0.2"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="slide_motor" joint="slider" gear="10"/>
  </actuator>
</mujoco>"#;

/// Operating mode for [`CartpoleEnv`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CartpoleMode {
    /// Start hanging downward and swing up to balance upright.
    Swingup,
    /// Start near upright and maintain balance.
    Balance,
}

/// Classic Cartpole benchmark environment (`swingup` or `balance`).
pub struct CartpoleEnv {
    mode: CartpoleMode,
    model: PhysicsModel,
    state: PhysicsState,
    step_count: usize,
    max_steps: usize,
    episode_return: f64,
}

impl CartpoleEnv {
    /// Creates a new `CartpoleEnv` in the specified mode.
    pub fn new(mode: CartpoleMode) -> PlaygroundResult<Self> {
        let model = parse_mjcf(CARTPOLE_MJCF)?;
        let state = PhysicsState::new(&model);
        Ok(Self {
            mode,
            model,
            state,
            step_count: 0,
            max_steps: 1000,
            episode_return: 0.0,
        })
    }

    fn observe(&self) -> Vec<f64> {
        let x = q_at(&self.state.qpos, 0);
        let theta = q_at(&self.state.qpos, 1);
        let vx = q_at(&self.state.qvel, 0);
        let omega = q_at(&self.state.qvel, 1);
        vec![x, theta.cos(), theta.sin(), vx, omega]
    }
}

impl PlaygroundEnv for CartpoleEnv {
    fn name(&self) -> &str {
        match self.mode {
            CartpoleMode::Swingup => "cartpole_swingup",
            CartpoleMode::Balance => "cartpole_balance",
        }
    }

    fn obs_dim(&self) -> usize {
        5
    }

    fn action_dim(&self) -> usize {
        1
    }

    fn max_steps(&self) -> usize {
        self.max_steps
    }

    fn reset(&mut self, seed: u64) -> PlaygroundResult<Vec<f64>> {
        self.state.reset(&self.model);
        self.step_count = 0;
        self.episode_return = 0.0;
        let mut rng = SplitMix64::new(seed);
        match self.mode {
            CartpoleMode::Swingup => {
                set_q(&mut self.state.qpos, 0, rng.next_uniform(-0.1, 0.1));
                set_q(&mut self.state.qpos, 1, PI + rng.next_uniform(-0.1, 0.1));
                set_q(&mut self.state.qvel, 0, rng.next_uniform(-0.05, 0.05));
                set_q(&mut self.state.qvel, 1, rng.next_uniform(-0.05, 0.05));
            }
            CartpoleMode::Balance => {
                set_q(&mut self.state.qpos, 0, rng.next_uniform(-0.05, 0.05));
                set_q(&mut self.state.qpos, 1, rng.next_uniform(-0.05, 0.05));
                set_q(&mut self.state.qvel, 0, rng.next_uniform(-0.02, 0.02));
                set_q(&mut self.state.qvel, 1, rng.next_uniform(-0.02, 0.02));
            }
        }
        Ok(self.observe())
    }

    fn step(&mut self, action: &[f64]) -> PlaygroundResult<StepOutput> {
        advance_physics(&self.model, &mut self.state, action, 1, 2)?;
        self.step_count += 1;

        let x = q_at(&self.state.qpos, 0);
        let theta = q_at(&self.state.qpos, 1);
        let omega = q_at(&self.state.qvel, 1);
        let u = action[0].clamp(-1.0, 1.0);

        let upright = (theta.cos() + 1.0) * 0.5;
        let centered = (1.0 + tolerance(x, -0.25, 0.25, 2.0, 0.1)) * 0.5;
        let small_control = (4.0 + tolerance(u, -0.0, 0.0, 1.0, 0.1)) / 5.0;
        let small_velocity = (1.0 + tolerance(omega, -0.0, 0.0, 5.0, 0.1)) * 0.5;
        let reward = upright * centered * small_control * small_velocity;
        check_finite_scalar("cartpole_reward", reward)?;
        self.episode_return += reward;

        let terminated = match self.mode {
            CartpoleMode::Swingup => x.abs() > 3.0,
            CartpoleMode::Balance => x.abs() > 2.4 || theta.cos() < 0.0,
        };
        let truncated = !terminated && self.step_count >= self.max_steps;

        Ok(StepOutput {
            obs: self.observe(),
            reward,
            terminated,
            truncated,
            info: build_step_info(&self.state, self.step_count, self.episode_return),
        })
    }

    fn model(&self) -> &PhysicsModel {
        &self.model
    }

    fn state(&self) -> &PhysicsState {
        &self.state
    }
}

// ============================================================================
// 2. Pendulum
// ============================================================================

const PENDULUM_MJCF: &str = r#"<mujoco model="pendulum">
  <option timestep="0.02" gravity="0 0 -9.81"/>
  <worldbody>
    <body name="pole" pos="0 0 0">
      <joint name="hinge" type="hinge" axis="0 1 0" damping="0.02"/>
      <geom name="pole_geom" type="capsule" fromto="0 0 0 0 0 0.5" size="0.03" mass="1.0"/>
    </body>
  </worldbody>
  <actuator>
    <motor name="torque" joint="hinge" gear="3"/>
  </actuator>
</mujoco>"#;

/// Torque-limited inverted pendulum swing-up benchmark.
pub struct PendulumEnv {
    model: PhysicsModel,
    state: PhysicsState,
    step_count: usize,
    max_steps: usize,
    episode_return: f64,
}

impl PendulumEnv {
    /// Creates a new `PendulumEnv`.
    pub fn new() -> PlaygroundResult<Self> {
        let model = parse_mjcf(PENDULUM_MJCF)?;
        let state = PhysicsState::new(&model);
        Ok(Self {
            model,
            state,
            step_count: 0,
            max_steps: 500,
            episode_return: 0.0,
        })
    }

    fn observe(&self) -> Vec<f64> {
        let theta = q_at(&self.state.qpos, 0);
        let omega = q_at(&self.state.qvel, 0);
        vec![theta.cos(), theta.sin(), omega]
    }
}

impl PlaygroundEnv for PendulumEnv {
    fn name(&self) -> &str {
        "pendulum"
    }

    fn obs_dim(&self) -> usize {
        3
    }

    fn action_dim(&self) -> usize {
        1
    }

    fn max_steps(&self) -> usize {
        self.max_steps
    }

    fn reset(&mut self, seed: u64) -> PlaygroundResult<Vec<f64>> {
        self.state.reset(&self.model);
        self.step_count = 0;
        self.episode_return = 0.0;
        let mut rng = SplitMix64::new(seed);
        set_q(&mut self.state.qpos, 0, rng.next_uniform(-PI, PI));
        set_q(&mut self.state.qvel, 0, rng.next_uniform(-1.0, 1.0));
        Ok(self.observe())
    }

    fn step(&mut self, action: &[f64]) -> PlaygroundResult<StepOutput> {
        advance_physics(&self.model, &mut self.state, action, 1, 1)?;
        self.step_count += 1;

        let theta = q_at(&self.state.qpos, 0);
        let omega = q_at(&self.state.qvel, 0);
        let u = action[0].clamp(-1.0, 1.0);

        let upright = tolerance(theta.cos(), 0.95, 1.0, 1.95, 0.1);
        let calm = tolerance(omega, -0.5, 0.5, 4.0, 0.1);
        let reward = upright * (0.8 + 0.2 * calm) - 0.01 * u * u;
        check_finite_scalar("pendulum_reward", reward)?;
        self.episode_return += reward;

        let truncated = self.step_count >= self.max_steps;
        Ok(StepOutput {
            obs: self.observe(),
            reward,
            terminated: false,
            truncated,
            info: build_step_info(&self.state, self.step_count, self.episode_return),
        })
    }

    fn model(&self) -> &PhysicsModel {
        &self.model
    }

    fn state(&self) -> &PhysicsState {
        &self.state
    }
}

// ============================================================================
// 3. Reacher (2-link planar arm)
// ============================================================================

const REACHER_MJCF: &str = r#"<mujoco model="reacher">
  <option timestep="0.01" gravity="0 0 0"/>
  <worldbody>
    <body name="arm" pos="0 0 0">
      <joint name="shoulder" type="hinge" axis="0 0 1" damping="0.05"/>
      <geom name="arm_geom" type="capsule" fromto="0 0 0 0.2 0 0" size="0.015" mass="0.5"/>
      <body name="hand" pos="0.2 0 0">
        <joint name="elbow" type="hinge" axis="0 0 1" range="-2.8 2.8" damping="0.05"/>
        <geom name="hand_geom" type="capsule" fromto="0 0 0 0.2 0 0" size="0.012" mass="0.3"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="shoulder_motor" joint="shoulder" gear="1.5"/>
    <motor name="elbow_motor" joint="elbow" gear="1.0"/>
  </actuator>
</mujoco>"#;

const REACHER_L1: f64 = 0.2;
const REACHER_L2: f64 = 0.2;

/// Planar 2-link arm reaching a randomized 2D target.
pub struct ReacherEnv {
    model: PhysicsModel,
    state: PhysicsState,
    target: [f64; 2],
    step_count: usize,
    max_steps: usize,
    episode_return: f64,
}

impl ReacherEnv {
    /// Creates a new `ReacherEnv`.
    pub fn new() -> PlaygroundResult<Self> {
        let model = parse_mjcf(REACHER_MJCF)?;
        let state = PhysicsState::new(&model);
        Ok(Self {
            model,
            state,
            target: [0.2, 0.0],
            step_count: 0,
            max_steps: 500,
            episode_return: 0.0,
        })
    }

    /// Returns the current 2D target coordinates `[x, y]`.
    pub fn target(&self) -> [f64; 2] {
        self.target
    }

    fn end_effector(&self) -> [f64; 2] {
        let q0 = q_at(&self.state.qpos, 0);
        let q1 = q_at(&self.state.qpos, 1);
        let x = REACHER_L1 * q0.cos() + REACHER_L2 * (q0 + q1).cos();
        let y = REACHER_L1 * q0.sin() + REACHER_L2 * (q0 + q1).sin();
        [x, y]
    }

    fn observe(&self) -> Vec<f64> {
        let q0 = q_at(&self.state.qpos, 0);
        let q1 = q_at(&self.state.qpos, 1);
        let v0 = q_at(&self.state.qvel, 0);
        let v1 = q_at(&self.state.qvel, 1);
        let ee = self.end_effector();
        vec![
            q0.cos(),
            q0.sin(),
            q1.cos(),
            q1.sin(),
            v0,
            v1,
            ee[0] - self.target[0],
            ee[1] - self.target[1],
        ]
    }
}

impl PlaygroundEnv for ReacherEnv {
    fn name(&self) -> &str {
        "reacher"
    }

    fn obs_dim(&self) -> usize {
        8
    }

    fn action_dim(&self) -> usize {
        2
    }

    fn max_steps(&self) -> usize {
        self.max_steps
    }

    fn reset(&mut self, seed: u64) -> PlaygroundResult<Vec<f64>> {
        self.state.reset(&self.model);
        self.step_count = 0;
        self.episode_return = 0.0;
        let mut rng = SplitMix64::new(seed);
        set_q(&mut self.state.qpos, 0, rng.next_uniform(-PI, PI));
        set_q(&mut self.state.qpos, 1, rng.next_uniform(-1.5, 1.5));
        set_q(&mut self.state.qvel, 0, rng.next_uniform(-0.05, 0.05));
        set_q(&mut self.state.qvel, 1, rng.next_uniform(-0.05, 0.05));

        let radius = rng.next_uniform(0.1, 0.35);
        let angle = rng.next_uniform(0.0, TAU);
        self.target = [radius * angle.cos(), radius * angle.sin()];
        Ok(self.observe())
    }

    fn step(&mut self, action: &[f64]) -> PlaygroundResult<StepOutput> {
        advance_physics(&self.model, &mut self.state, action, 2, 2)?;
        self.step_count += 1;

        let ee = self.end_effector();
        let dx = ee[0] - self.target[0];
        let dy = ee[1] - self.target[1];
        let dist = (dx * dx + dy * dy).sqrt();
        let ctrl_cost =
            0.01 * (action[0].clamp(-1.0, 1.0).powi(2) + action[1].clamp(-1.0, 1.0).powi(2));
        let reward = tolerance(dist, 0.0, 0.03, 0.35, 0.1) - ctrl_cost;
        check_finite_scalar("reacher_reward", reward)?;
        self.episode_return += reward;

        let truncated = self.step_count >= self.max_steps;
        Ok(StepOutput {
            obs: self.observe(),
            reward,
            terminated: false,
            truncated,
            info: build_step_info(&self.state, self.step_count, self.episode_return),
        })
    }

    fn model(&self) -> &PhysicsModel {
        &self.model
    }

    fn state(&self) -> &PhysicsState {
        &self.state
    }
}

// ============================================================================
// 4. HalfCheetah (planar 6-DOF articulated runner)
// ============================================================================

const HALF_CHEETAH_MJCF: &str = r#"<mujoco model="half_cheetah">
  <option timestep="0.01" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="floor" type="plane" size="20 20 0.1" pos="0 0 0"/>
    <body name="torso" pos="0 0 0.7">
      <joint name="rootx" type="slide" axis="1 0 0" damping="0.0"/>
      <joint name="rootz" type="slide" axis="0 0 1" damping="0.0"/>
      <joint name="rooty" type="hinge" axis="0 1 0" damping="0.0"/>
      <geom name="torso_geom" type="capsule" fromto="-0.5 0 0 0.5 0 0" size="0.046" mass="6.0"/>
      <body name="bthigh" pos="-0.5 0 0">
        <joint name="bthigh" type="hinge" axis="0 1 0" range="-0.52 1.05" damping="6.0"/>
        <geom name="bthigh_geom" type="capsule" fromto="0 0 0 0.16 0 -0.25" size="0.046" mass="1.5"/>
        <body name="bshin" pos="0.16 0 -0.25">
          <joint name="bshin" type="hinge" axis="0 1 0" range="-0.785 0.785" damping="4.5"/>
          <geom name="bshin_geom" type="capsule" fromto="0 0 0 -0.28 0 -0.14" size="0.046" mass="1.0"/>
          <body name="bfoot" pos="-0.28 0 -0.14">
            <joint name="bfoot" type="hinge" axis="0 1 0" range="-0.4 0.785" damping="3.0"/>
            <geom name="bfoot_geom" type="capsule" fromto="0 0 0 0.12 0 -0.18" size="0.046" mass="0.6"/>
          </body>
        </body>
      </body>
      <body name="fthigh" pos="0.5 0 0">
        <joint name="fthigh" type="hinge" axis="0 1 0" range="-1.0 0.7" damping="4.5"/>
        <geom name="fthigh_geom" type="capsule" fromto="0 0 0 -0.14 0 -0.24" size="0.046" mass="1.4"/>
        <body name="fshin" pos="-0.14 0 -0.24">
          <joint name="fshin" type="hinge" axis="0 1 0" range="-1.2 0.87" damping="3.0"/>
          <geom name="fshin_geom" type="capsule" fromto="0 0 0 0.18 0 -0.18" size="0.046" mass="0.9"/>
          <body name="ffoot" pos="0.18 0 -0.18">
            <joint name="ffoot" type="hinge" axis="0 1 0" range="-0.5 0.5" damping="1.5"/>
            <geom name="ffoot_geom" type="capsule" fromto="0 0 0 0.1 0 -0.14" size="0.046" mass="0.5"/>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="bthigh_m" joint="bthigh" gear="120"/>
    <motor name="bshin_m" joint="bshin" gear="90"/>
    <motor name="bfoot_m" joint="bfoot" gear="60"/>
    <motor name="fthigh_m" joint="fthigh" gear="120"/>
    <motor name="fshin_m" joint="fshin" gear="60"/>
    <motor name="ffoot_m" joint="ffoot" gear="30"/>
  </actuator>
</mujoco>"#;

/// Planar 6-DOF articulated HalfCheetah runner with ground contact.
pub struct HalfCheetahEnv {
    model: PhysicsModel,
    state: PhysicsState,
    step_count: usize,
    max_steps: usize,
    episode_return: f64,
}

impl HalfCheetahEnv {
    /// Creates a new `HalfCheetahEnv`.
    pub fn new() -> PlaygroundResult<Self> {
        let model = parse_mjcf(HALF_CHEETAH_MJCF)?;
        let state = PhysicsState::new(&model);
        Ok(Self {
            model,
            state,
            step_count: 0,
            max_steps: 1000,
            episode_return: 0.0,
        })
    }

    fn observe(&self) -> Vec<f64> {
        let mut obs = Vec::with_capacity(17);
        for i in 1..9 {
            obs.push(q_at(&self.state.qpos, i));
        }
        for i in 0..9 {
            obs.push(q_at(&self.state.qvel, i));
        }
        obs
    }
}

impl PlaygroundEnv for HalfCheetahEnv {
    fn name(&self) -> &str {
        "half_cheetah"
    }

    fn obs_dim(&self) -> usize {
        17
    }

    fn action_dim(&self) -> usize {
        6
    }

    fn max_steps(&self) -> usize {
        self.max_steps
    }

    fn reset(&mut self, seed: u64) -> PlaygroundResult<Vec<f64>> {
        self.state.reset(&self.model);
        self.step_count = 0;
        self.episode_return = 0.0;
        let mut rng = SplitMix64::new(seed);
        for q in &mut self.state.qpos {
            *q += rng.next_uniform(-0.05, 0.05);
        }
        for v in &mut self.state.qvel {
            *v += rng.next_normal() * 0.05;
        }
        Ok(self.observe())
    }

    fn step(&mut self, action: &[f64]) -> PlaygroundResult<StepOutput> {
        let x_before = q_at(&self.state.qpos, 0);
        let substeps = 5;
        advance_physics(&self.model, &mut self.state, action, 6, substeps)?;
        self.step_count += 1;

        let x_after = q_at(&self.state.qpos, 0);
        let dt = (self.model.timestep * substeps as f64).max(1e-6);
        let forward_vel = (x_after - x_before) / dt;
        let ctrl_cost: f64 = 0.1
            * action
                .iter()
                .map(|&u| u.clamp(-1.0, 1.0).powi(2))
                .sum::<f64>();
        let reward = forward_vel - ctrl_cost;
        check_finite_scalar("half_cheetah_reward", reward)?;
        self.episode_return += reward;

        let truncated = self.step_count >= self.max_steps;
        Ok(StepOutput {
            obs: self.observe(),
            reward,
            terminated: false,
            truncated,
            info: build_step_info(&self.state, self.step_count, self.episode_return),
        })
    }

    fn model(&self) -> &PhysicsModel {
        &self.model
    }

    fn state(&self) -> &PhysicsState {
        &self.state
    }
}

// ============================================================================
// 5. Walker2d (planar 6-DOF biped)
// ============================================================================

const WALKER2D_MJCF: &str = r#"<mujoco model="walker2d">
  <option timestep="0.005" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="floor" type="plane" size="20 20 0.1" pos="0 0 0"/>
    <body name="torso" pos="0 0 1.25">
      <joint name="rootx" type="slide" axis="1 0 0" damping="0.0"/>
      <joint name="rootz" type="slide" axis="0 0 1" damping="0.0"/>
      <joint name="rooty" type="hinge" axis="0 1 0" damping="0.0"/>
      <geom name="torso_geom" type="capsule" fromto="0 0 -0.2 0 0 0.2" size="0.05" mass="3.5"/>
      <body name="thigh" pos="0 0 -0.2">
        <joint name="thigh_joint" type="hinge" axis="0 1 0" range="-1.5 0.5" damping="0.5"/>
        <geom name="thigh_geom" type="capsule" fromto="0 0 0 0 0 -0.45" size="0.05" mass="1.8"/>
        <body name="leg" pos="0 0 -0.45">
          <joint name="leg_joint" type="hinge" axis="0 1 0" range="-1.5 0.0" damping="0.5"/>
          <geom name="leg_geom" type="capsule" fromto="0 0 0 0 0 -0.5" size="0.04" mass="1.2"/>
          <body name="foot" pos="0 0 -0.5">
            <joint name="foot_joint" type="hinge" axis="0 1 0" range="-0.78 0.78" damping="0.5"/>
            <geom name="foot_geom" type="capsule" fromto="-0.05 0 0 0.15 0 0" size="0.04" mass="0.6"/>
          </body>
        </body>
      </body>
      <body name="thigh_left" pos="0 0 -0.2">
        <joint name="thigh_left_joint" type="hinge" axis="0 1 0" range="-1.5 0.5" damping="0.5"/>
        <geom name="thigh_left_geom" type="capsule" fromto="0 0 0 0 0 -0.45" size="0.05" mass="1.8"/>
        <body name="leg_left" pos="0 0 -0.45">
          <joint name="leg_left_joint" type="hinge" axis="0 1 0" range="-1.5 0.0" damping="0.5"/>
          <geom name="leg_left_geom" type="capsule" fromto="0 0 0 0 0 -0.5" size="0.04" mass="1.2"/>
          <body name="foot_left" pos="0 0 -0.5">
            <joint name="foot_left_joint" type="hinge" axis="0 1 0" range="-0.78 0.78" damping="0.5"/>
            <geom name="foot_left_geom" type="capsule" fromto="-0.05 0 0 0.15 0 0" size="0.04" mass="0.6"/>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="thigh_m" joint="thigh_joint" gear="100"/>
    <motor name="leg_m" joint="leg_joint" gear="100"/>
    <motor name="foot_m" joint="foot_joint" gear="100"/>
    <motor name="thigh_left_m" joint="thigh_left_joint" gear="100"/>
    <motor name="leg_left_m" joint="leg_left_joint" gear="100"/>
    <motor name="foot_left_m" joint="foot_left_joint" gear="100"/>
  </actuator>
</mujoco>"#;

/// Planar 6-DOF bipedal Walker2d locomotion benchmark.
pub struct Walker2dEnv {
    model: PhysicsModel,
    state: PhysicsState,
    step_count: usize,
    max_steps: usize,
    episode_return: f64,
}

impl Walker2dEnv {
    /// Creates a new `Walker2dEnv`.
    pub fn new() -> PlaygroundResult<Self> {
        let model = parse_mjcf(WALKER2D_MJCF)?;
        let state = PhysicsState::new(&model);
        Ok(Self {
            model,
            state,
            step_count: 0,
            max_steps: 1000,
            episode_return: 0.0,
        })
    }

    fn observe(&self) -> Vec<f64> {
        let mut obs = Vec::with_capacity(17);
        for i in 1..9 {
            obs.push(q_at(&self.state.qpos, i));
        }
        for i in 0..9 {
            obs.push(q_at(&self.state.qvel, i).clamp(-10.0, 10.0));
        }
        obs
    }
}

impl PlaygroundEnv for Walker2dEnv {
    fn name(&self) -> &str {
        "walker2d"
    }

    fn obs_dim(&self) -> usize {
        17
    }

    fn action_dim(&self) -> usize {
        6
    }

    fn max_steps(&self) -> usize {
        self.max_steps
    }

    fn reset(&mut self, seed: u64) -> PlaygroundResult<Vec<f64>> {
        self.state.reset(&self.model);
        self.step_count = 0;
        self.episode_return = 0.0;
        let mut rng = SplitMix64::new(seed);
        for q in &mut self.state.qpos {
            *q += rng.next_uniform(-0.005, 0.005);
        }
        for v in &mut self.state.qvel {
            *v += rng.next_uniform(-0.005, 0.005);
        }
        Ok(self.observe())
    }

    fn step(&mut self, action: &[f64]) -> PlaygroundResult<StepOutput> {
        let x_before = q_at(&self.state.qpos, 0);
        let substeps = 4;
        advance_physics(&self.model, &mut self.state, action, 6, substeps)?;
        self.step_count += 1;

        let x_after = q_at(&self.state.qpos, 0);
        let torso_z = 1.25 + q_at(&self.state.qpos, 1);
        let pitch = q_at(&self.state.qpos, 2);
        let dt = (self.model.timestep * substeps as f64).max(1e-6);
        let vx = (x_after - x_before) / dt;

        let standing = tolerance(torso_z, 1.05, 1.8, 0.5, 0.1);
        let upright = tolerance(pitch, -0.3, 0.3, 0.7, 0.1);
        let move_reward = tolerance(vx, 1.0, 4.0, 1.0, 0.1);
        let ctrl_cost: f64 = 0.001
            * action
                .iter()
                .map(|&u| u.clamp(-1.0, 1.0).powi(2))
                .sum::<f64>();
        let reward =
            standing * upright * (0.5 + 0.5 * move_reward) + 0.25 * vx.max(0.0) - ctrl_cost;
        check_finite_scalar("walker2d_reward", reward)?;
        self.episode_return += reward;

        let terminated = torso_z < 0.5 || torso_z > 2.2 || pitch.abs() > 1.2;
        let truncated = !terminated && self.step_count >= self.max_steps;

        Ok(StepOutput {
            obs: self.observe(),
            reward,
            terminated,
            truncated,
            info: build_step_info(&self.state, self.step_count, self.episode_return),
        })
    }

    fn model(&self) -> &PhysicsModel {
        &self.model
    }

    fn state(&self) -> &PhysicsState {
        &self.state
    }
}

// ============================================================================
// 6. Hopper (planar 3-DOF hopper)
// ============================================================================

const HOPPER_MJCF: &str = r#"<mujoco model="hopper">
  <option timestep="0.005" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="floor" type="plane" size="20 20 0.1" pos="0 0 0"/>
    <body name="torso" pos="0 0 1.25">
      <joint name="rootx" type="slide" axis="1 0 0" damping="0.0"/>
      <joint name="rootz" type="slide" axis="0 0 1" damping="0.0"/>
      <joint name="rooty" type="hinge" axis="0 1 0" damping="0.0"/>
      <geom name="torso_geom" type="capsule" fromto="0 0 -0.2 0 0 0.2" size="0.05" mass="3.5"/>
      <body name="thigh" pos="0 0 -0.2">
        <joint name="thigh_joint" type="hinge" axis="0 1 0" range="-1.5 0.5" damping="0.5"/>
        <geom name="thigh_geom" type="capsule" fromto="0 0 0 0 0 -0.45" size="0.05" mass="1.8"/>
        <body name="leg" pos="0 0 -0.45">
          <joint name="leg_joint" type="hinge" axis="0 1 0" range="-1.5 0.0" damping="0.5"/>
          <geom name="leg_geom" type="capsule" fromto="0 0 0 0 0 -0.5" size="0.04" mass="1.2"/>
          <body name="foot" pos="0 0 -0.5">
            <joint name="foot_joint" type="hinge" axis="0 1 0" range="-0.78 0.78" damping="0.5"/>
            <geom name="foot_geom" type="capsule" fromto="-0.06 0 0 0.2 0 0" size="0.04" mass="0.6"/>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="thigh_m" joint="thigh_joint" gear="200"/>
    <motor name="leg_m" joint="leg_joint" gear="200"/>
    <motor name="foot_m" joint="foot_joint" gear="200"/>
  </actuator>
</mujoco>"#;

/// Planar 3-DOF monoped Hopper benchmark.
pub struct HopperEnv {
    model: PhysicsModel,
    state: PhysicsState,
    step_count: usize,
    max_steps: usize,
    episode_return: f64,
}

impl HopperEnv {
    /// Creates a new `HopperEnv`.
    pub fn new() -> PlaygroundResult<Self> {
        let model = parse_mjcf(HOPPER_MJCF)?;
        let state = PhysicsState::new(&model);
        Ok(Self {
            model,
            state,
            step_count: 0,
            max_steps: 1000,
            episode_return: 0.0,
        })
    }

    fn observe(&self) -> Vec<f64> {
        let mut obs = Vec::with_capacity(11);
        for i in 1..6 {
            obs.push(q_at(&self.state.qpos, i));
        }
        for i in 0..6 {
            obs.push(q_at(&self.state.qvel, i).clamp(-10.0, 10.0));
        }
        obs
    }
}

impl PlaygroundEnv for HopperEnv {
    fn name(&self) -> &str {
        "hopper"
    }

    fn obs_dim(&self) -> usize {
        11
    }

    fn action_dim(&self) -> usize {
        3
    }

    fn max_steps(&self) -> usize {
        self.max_steps
    }

    fn reset(&mut self, seed: u64) -> PlaygroundResult<Vec<f64>> {
        self.state.reset(&self.model);
        self.step_count = 0;
        self.episode_return = 0.0;
        let mut rng = SplitMix64::new(seed);
        for q in &mut self.state.qpos {
            *q += rng.next_uniform(-0.005, 0.005);
        }
        for v in &mut self.state.qvel {
            *v += rng.next_uniform(-0.005, 0.005);
        }
        Ok(self.observe())
    }

    fn step(&mut self, action: &[f64]) -> PlaygroundResult<StepOutput> {
        let x_before = q_at(&self.state.qpos, 0);
        let substeps = 4;
        advance_physics(&self.model, &mut self.state, action, 3, substeps)?;
        self.step_count += 1;

        let x_after = q_at(&self.state.qpos, 0);
        let torso_z = 1.25 + q_at(&self.state.qpos, 1);
        let pitch = q_at(&self.state.qpos, 2);
        let dt = (self.model.timestep * substeps as f64).max(1e-6);
        let vx = (x_after - x_before) / dt;

        let standing = tolerance(torso_z, 0.9, 1.8, 0.45, 0.1);
        let upright = tolerance(pitch, -0.25, 0.25, 0.6, 0.1);
        let ctrl_cost: f64 = 0.001
            * action
                .iter()
                .map(|&u| u.clamp(-1.0, 1.0).powi(2))
                .sum::<f64>();
        let reward = standing * upright + vx - ctrl_cost;
        check_finite_scalar("hopper_reward", reward)?;
        self.episode_return += reward;

        let terminated = torso_z < 0.45 || pitch.abs() > 0.9;
        let truncated = !terminated && self.step_count >= self.max_steps;

        Ok(StepOutput {
            obs: self.observe(),
            reward,
            terminated,
            truncated,
            info: build_step_info(&self.state, self.step_count, self.episode_return),
        })
    }

    fn model(&self) -> &PhysicsModel {
        &self.model
    }

    fn state(&self) -> &PhysicsState {
        &self.state
    }
}

// ============================================================================
// Environment Registry
// ============================================================================

/// Registry for constructing built-in `dm_control` benchmark environments by name.
pub struct EnvRegistry;

impl EnvRegistry {
    /// Lists all canonical environment names supported by [`EnvRegistry::create`].
    pub fn available() -> &'static [&'static str] {
        &[
            "cartpole_swingup",
            "cartpole_balance",
            "pendulum",
            "reacher",
            "half_cheetah",
            "walker2d",
            "hopper",
        ]
    }

    /// Instantiates a built-in environment by name.
    pub fn create(name: &str) -> PlaygroundResult<Box<dyn PlaygroundEnv>> {
        match name {
            "cartpole" | "cartpole_swingup" => {
                Ok(Box::new(CartpoleEnv::new(CartpoleMode::Swingup)?))
            }
            "cartpole_balance" => Ok(Box::new(CartpoleEnv::new(CartpoleMode::Balance)?)),
            "pendulum" => Ok(Box::new(PendulumEnv::new()?)),
            "reacher" => Ok(Box::new(ReacherEnv::new()?)),
            "half_cheetah" | "halfcheetah" => Ok(Box::new(HalfCheetahEnv::new()?)),
            "walker2d" => Ok(Box::new(Walker2dEnv::new()?)),
            "hopper" => Ok(Box::new(HopperEnv::new()?)),
            other => Err(PlaygroundError::InvalidConfig(format!(
                "unknown environment '{other}'; available: {}",
                Self::available().join(", ")
            ))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tolerance_bounds_and_symmetry() {
        assert_eq!(tolerance(0.5, 0.0, 1.0, 1.0, 0.1), 1.0);
        let at_margin_hi = tolerance(2.0, 0.0, 1.0, 1.0, 0.1);
        let at_margin_lo = tolerance(-1.0, 0.0, 1.0, 1.0, 0.1);
        assert!((at_margin_hi - 0.1).abs() < 1e-6);
        assert!((at_margin_lo - 0.1).abs() < 1e-6);
        assert_eq!(tolerance(f64::NAN, 0.0, 1.0, 1.0, 0.1), 0.0);
    }

    #[test]
    fn registry_creates_all_six_benchmarks_and_steps_cleanly() {
        for &name in EnvRegistry::available() {
            let mut env = EnvRegistry::create(name).expect("create env");
            assert_eq!(env.name(), name);
            let obs = env.reset(42).expect("reset env");
            assert_eq!(obs.len(), env.obs_dim());
            assert!(obs.iter().all(|v| v.is_finite()));

            let action = vec![0.1; env.action_dim()];
            let out = env.step(&action).expect("step env");
            assert_eq!(out.obs.len(), env.obs_dim());
            assert!(out.obs.iter().all(|v| v.is_finite()));
            assert!(out.reward.is_finite());
            assert_eq!(out.info.step_count, 1);
        }
    }

    #[test]
    fn registry_rejects_unknown_name() {
        let err = EnvRegistry::create("nonexistent_env");
        assert!(matches!(err, Err(PlaygroundError::InvalidConfig(_))));
    }

    #[test]
    fn reacher_target_is_within_workspace_annulus() {
        let mut env = ReacherEnv::new().expect("reacher");
        let _ = env.reset(99).expect("reset");
        let [tx, ty] = env.target();
        let r = (tx * tx + ty * ty).sqrt();
        assert!((0.1..=0.35).contains(&r));
    }
}
