//! `sim.run`: one engine run from a [`SimConfig`]; the output is a [`Trajectory`].
//!
//! [`SimConfig`] has no key for the initial bodies or the run length, so both are arguments.
//!
//! The run is a pure function of its arguments: [`SimEngine`] is stepped on the calling thread and
//! reads no clock. None of the engine's integrators or force fields draws a random number today, so
//! the seed is written to the trajectory header and does not change the values.

use validator::Validate;

use crate::config::{SimConfig, TimestepMode};
use crate::engine::state::Vec3;
use crate::engine::{SimClock, SimEngine, SimState};
use crate::error::{SimError, SimResult};

/// First eight bytes of [`Trajectory::to_bytes`]; the last one is the format version.
const MAGIC: &[u8; 8] = b"SIMTRAJ1";

/// One body at time zero.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Body {
    /// Mass, finite and above zero.
    pub mass: f64,
    /// Position at time zero.
    pub position: Vec3,
    /// Velocity at time zero.
    pub velocity: Vec3,
}

/// State of every variable at time zero and after each step.
#[derive(Debug, Clone, PartialEq)]
pub struct Trajectory {
    /// Seed of the run.
    pub seed: u64,
    /// Step length in nanoseconds. Row `k` is the state at `k * step_nanos`.
    pub step_nanos: u64,
    /// Variable names: `body<i>.` then `x`, `y`, `z`, `vx`, `vy` or `vz`.
    pub variables: Vec<String>,
    /// Rows in time order, each with one value per variable in the order of `variables`.
    pub values: Vec<f64>,
}

impl Trajectory {
    /// The canonical binary form. Integers are unsigned 64-bit little-endian, values are IEEE 754
    /// 64-bit little-endian.
    ///
    /// ```text
    /// "SIMTRAJ1"  seed  step_nanos
    /// variable count, then per variable: byte length, UTF-8 name
    /// value count, then the values
    /// ```
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = MAGIC.to_vec();
        let put = |out: &mut Vec<u8>, n: u64| out.extend(n.to_le_bytes());
        put(&mut out, self.seed);
        put(&mut out, self.step_nanos);
        put(&mut out, self.variables.len() as u64);
        for name in &self.variables {
            put(&mut out, name.len() as u64);
            out.extend(name.as_bytes());
        }
        put(&mut out, self.values.len() as u64);
        for value in &self.values {
            out.extend(value.to_le_bytes());
        }
        out
    }

    /// SHA-256 of [`Self::to_bytes`] as 64 lowercase hex characters.
    #[must_use]
    pub fn sha256(&self) -> String {
        crate::determinism::spec_sha256(&self.to_bytes())
    }

    /// Append one row. A NaN or an infinity is refused even when the Jidoka guard is off.
    fn push_row(&mut self, state: &SimState) -> SimResult<()> {
        let start = self.values.len();
        for (p, v) in state.positions().iter().zip(state.velocities()) {
            self.values.extend([p.x, p.y, p.z, v.x, v.y, v.z]);
        }
        let mut row = self.variables.iter().zip(&self.values[start..]);
        match row.find(|(_, value)| !value.is_finite()) {
            Some((name, _)) => Err(SimError::NonFiniteValue {
                location: name.clone(),
            }),
            None => Ok(()),
        }
    }
}

/// Run `steps` fixed steps of the configured engine from `bodies`.
///
/// Every row is held in memory.
///
/// # Errors
///
/// - [`SimError::Validation`] if a field of `config` is out of range.
/// - [`SimError::Config`], naming the field, if `config` asks for something a fixed-step physics
///   run does not do, `bodies` or a mass is unusable, or `steps` is zero or passes the end of
///   simulation time.
/// - Any error of [`SimEngine::new`] (an unimplemented integrator or physics engine) or
///   [`SimEngine::step`] (a Jidoka stop).
pub fn run(config: &SimConfig, bodies: &[Body], steps: u64) -> SimResult<Trajectory> {
    check_config(config)?;
    check_bodies(bodies)?;
    let step_nanos = SimClock::new(config.get_timestep()).timestep_nanos();
    if steps == 0 || steps.checked_mul(step_nanos).is_none() {
        return Err(SimError::config(format!(
            "steps: {steps} must be at least 1, and steps times {step_nanos} ns must fit in 64 bits"
        )));
    }

    let mut engine = SimEngine::new(config.clone())?;
    for body in bodies {
        engine
            .state_mut()
            .add_body(body.mass, body.position, body.velocity);
    }
    let mut trajectory = Trajectory {
        seed: config.reproducibility.seed,
        step_nanos,
        variables: (0..bodies.len())
            .flat_map(|i| ["x", "y", "z", "vx", "vy", "vz"].map(|axis| format!("body{i}.{axis}")))
            .collect(),
        values: Vec::new(),
    };
    trajectory.push_row(engine.state())?;
    for _ in 0..steps {
        engine.step()?;
        trajectory.push_row(engine.state())?;
    }
    Ok(trajectory)
}

/// Refuse a config the engine would run as something else.
fn check_config(config: &SimConfig) -> SimResult<()> {
    config.validate()?;
    let domains = &config.domains;
    let dt = domains.physics.timestep.dt;
    let refusal = if !dt.is_finite() {
        // The range check lets NaN through.
        format!("domains.physics.timestep.dt: {dt} is not finite")
    } else if !domains.physics.enabled {
        "domains.physics.enabled: false leaves sim.run nothing to run".to_owned()
    } else if matches!(domains.physics.timestep.mode, TimestepMode::Adaptive) {
        "domains.physics.timestep.mode: 'adaptive' is not implemented; use 'fixed'".to_owned()
    } else if domains.monte_carlo.enabled {
        "domains.monte_carlo.enabled: sim.run does no Monte Carlo".to_owned()
    } else if domains.optimization.enabled {
        "domains.optimization.enabled: sim.run does no optimization".to_owned()
    } else {
        return Ok(());
    };
    Err(SimError::config(refusal))
}

/// Refuse an empty run and an unphysical mass. Positions and velocities are checked as row 0.
fn check_bodies(bodies: &[Body]) -> SimResult<()> {
    if bodies.is_empty() {
        return Err(SimError::config("bodies: at least one is required"));
    }
    let bad = |mass: f64| !mass.is_finite() || mass <= 0.0;
    match bodies.iter().position(|body| bad(body.mass)) {
        Some(i) => Err(SimError::config(format!(
            "body{i}.mass: {} must be finite and above zero",
            bodies[i].mass
        ))),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests;
