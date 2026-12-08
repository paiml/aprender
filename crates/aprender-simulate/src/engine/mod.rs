//! Core simulation engine.
//!
//! Implements the central simulation loop with:
//! - Deterministic RNG (PCG with partitioned seeds)
//! - Event scheduling with deterministic ordering
//! - Jidoka guards for stop-on-error
//! - State management

pub mod clock;
pub mod jidoka;
pub mod rng;
pub mod scheduler;
pub mod state;

use serde::{Deserialize, Serialize};

pub use clock::SimClock;
pub use jidoka::{JidokaGuard, JidokaViolation};
pub use rng::SimRng;
pub use scheduler::{EventScheduler, ScheduledEvent};
pub use state::SimState;

use crate::config::{IntegratorType, PhysicsEngine as ConfigPhysicsEngine, SimConfig};
use crate::domains::physics::{
    CentralForceField, EulerIntegrator, ForceField, GravityField, Integrator, PhysicsEngine,
    RK4Integrator, VerletIntegrator,
};
use crate::engine::state::Vec3;
use crate::error::{SimError, SimResult};

/// Simulation time representation.
///
/// Uses a fixed-point representation for reproducibility across platforms.
/// Internal representation is in nanoseconds to avoid floating-point issues.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, Default,
)]
pub struct SimTime {
    /// Time in nanoseconds from simulation start.
    nanos: u64,
}

impl SimTime {
    /// Zero time (simulation start).
    pub const ZERO: Self = Self { nanos: 0 };

    /// Create time from seconds.
    ///
    /// # Panics
    ///
    /// Panics if seconds is negative or not finite.
    #[must_use]
    pub fn from_secs(secs: f64) -> Self {
        assert!(secs >= 0.0, "SimTime cannot be negative");
        assert!(secs.is_finite(), "SimTime must be finite");
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let nanos = (secs * 1_000_000_000.0) as u64;
        Self { nanos }
    }

    /// Create time from nanoseconds.
    #[must_use]
    pub const fn from_nanos(nanos: u64) -> Self {
        Self { nanos }
    }

    /// Get time as seconds (f64).
    #[must_use]
    pub fn as_secs_f64(&self) -> f64 {
        self.nanos as f64 / 1_000_000_000.0
    }

    /// Get time as nanoseconds.
    #[must_use]
    pub const fn as_nanos(&self) -> u64 {
        self.nanos
    }

    /// Add duration to time.
    #[must_use]
    pub const fn add_nanos(self, nanos: u64) -> Self {
        Self {
            nanos: self.nanos + nanos,
        }
    }

    /// Subtract duration from time, saturating at zero.
    #[must_use]
    pub const fn saturating_sub_nanos(self, nanos: u64) -> Self {
        Self {
            nanos: self.nanos.saturating_sub(nanos),
        }
    }
}

impl std::ops::Add for SimTime {
    type Output = Self;

    fn add(self, rhs: Self) -> Self::Output {
        Self {
            nanos: self.nanos + rhs.nanos,
        }
    }
}

impl std::ops::Sub for SimTime {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self::Output {
        Self {
            nanos: self.nanos.saturating_sub(rhs.nanos),
        }
    }
}

impl std::fmt::Display for SimTime {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:.9}s", self.as_secs_f64())
    }
}

/// Build the named integrator. An unimplemented name is refused, never substituted.
fn integrator_for(kind: &IntegratorType) -> SimResult<Box<dyn Integrator + Send + Sync>> {
    let name = match kind {
        IntegratorType::Euler => return Ok(Box::new(EulerIntegrator::new())),
        IntegratorType::Verlet => return Ok(Box::new(VerletIntegrator::new())),
        IntegratorType::Rk4 => return Ok(Box::new(RK4Integrator::new())),
        IntegratorType::Rk78 => "rk78",
        IntegratorType::SymplecticEuler => "symplectic-euler",
    };
    Err(SimError::config(format!(
        "integrator '{name}' is not implemented; use 'euler', 'verlet' or 'rk4'"
    )))
}

/// Build the force field of the named physics engine. Same rule as [`integrator_for`].
fn force_field_for(engine: &ConfigPhysicsEngine) -> SimResult<Box<dyn ForceField + Send + Sync>> {
    let name = match engine {
        ConfigPhysicsEngine::RigidBody => return Ok(Box::new(GravityField::default())),
        // Default mu=1.0 for now
        ConfigPhysicsEngine::Orbital => {
            return Ok(Box::new(CentralForceField::new(1.0, Vec3::zero())))
        }
        ConfigPhysicsEngine::Fluid => "fluid",
        ConfigPhysicsEngine::Discrete => "discrete",
    };
    Err(SimError::config(format!(
        "physics engine '{name}' is not implemented; use 'rigid-body' or 'orbital'"
    )))
}

/// Main simulation engine.
///
/// Coordinates all subsystems:
/// - Event scheduling
/// - State management
/// - Jidoka monitoring
/// - Checkpointing
/// - Physics simulation
pub struct SimEngine {
    /// Current simulation state.
    state: SimState,
    /// Event scheduler.
    scheduler: EventScheduler,
    /// Jidoka guard for anomaly detection.
    jidoka: JidokaGuard,
    /// Simulation clock.
    clock: SimClock,
    /// Random number generator.
    rng: SimRng,
    /// Physics engine (optional).
    physics: Option<PhysicsEngine>,
    /// Configuration (stored for reference and future use).
    #[allow(dead_code)]
    config: SimConfig,
}

impl SimEngine {
    /// Create a new simulation engine from configuration.
    ///
    /// # Errors
    ///
    /// Returns [`SimError::Config`] if physics is enabled and the configured
    /// integrator or physics engine is not implemented here.
    pub fn new(config: SimConfig) -> SimResult<Self> {
        let seed = config.reproducibility.seed;
        let rng = SimRng::new(seed);
        let jidoka = JidokaGuard::from_config(&config);
        let clock = SimClock::new(config.get_timestep());

        // Initialize Physics Engine based on config
        let physics = if config.domains.physics.enabled {
            let integrator = integrator_for(&config.domains.physics.integrator.integrator_type)?;
            let force_field = force_field_for(&config.domains.physics.engine)?;

            Some(PhysicsEngine::new_boxed(force_field, integrator))
        } else {
            None
        };

        Ok(Self {
            state: SimState::default(),
            scheduler: EventScheduler::new(),
            jidoka,
            clock,
            rng,
            physics,
            config,
        })
    }

    /// Get current simulation time.
    #[must_use]
    #[allow(clippy::missing_const_for_fn)] // Delegating to non-const method
    pub fn current_time(&self) -> SimTime {
        self.clock.current_time()
    }

    /// Get current simulation state.
    #[must_use]
    pub const fn state(&self) -> &SimState {
        &self.state
    }

    /// Get mutable reference to state.
    #[must_use]
    pub fn state_mut(&mut self) -> &mut SimState {
        &mut self.state
    }

    /// Get reference to RNG.
    #[must_use]
    pub const fn rng(&self) -> &SimRng {
        &self.rng
    }

    /// Get mutable reference to RNG.
    #[must_use]
    pub fn rng_mut(&mut self) -> &mut SimRng {
        &mut self.rng
    }

    /// Step the simulation forward by one timestep.
    ///
    /// # Errors
    ///
    /// Returns `SimError` if:
    /// - Jidoka violation detected (NaN, energy drift, constraint)
    /// - Domain engine error
    pub fn step(&mut self) -> SimResult<()> {
        // Advance clock
        self.clock.tick();

        // Process scheduled events
        while let Some(event) = self.scheduler.next_before(self.clock.current_time()) {
            self.state.apply_event(&event.event)?;
        }

        // Run Physics Step
        if let Some(physics) = &self.physics {
            physics.step(&mut self.state, self.clock.dt())?;
        }

        // Jidoka check (stop-on-error)
        self.jidoka.check(&self.state)?;

        Ok(())
    }

    /// Run simulation for specified duration.
    ///
    /// # Errors
    ///
    /// Returns error if any step fails.
    pub fn run_for(&mut self, duration: SimTime) -> SimResult<()> {
        let end_time = self.clock.current_time() + duration;

        while self.clock.current_time() < end_time {
            self.step()?;
        }

        Ok(())
    }

    /// Run simulation until predicate returns true.
    ///
    /// # Errors
    ///
    /// Returns error if any step fails.
    pub fn run_until<F>(&mut self, predicate: F) -> SimResult<()>
    where
        F: Fn(&SimState) -> bool,
    {
        while !predicate(&self.state) {
            self.step()?;
        }

        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use crate::config::SimConfig;

    #[test]
    fn test_sim_time_creation() {
        let t1 = SimTime::from_secs(1.5);
        assert!((t1.as_secs_f64() - 1.5).abs() < 1e-9);

        let t2 = SimTime::from_nanos(1_500_000_000);
        assert_eq!(t1, t2);
    }

    #[test]
    fn test_sim_time_arithmetic() {
        let t1 = SimTime::from_secs(1.0);
        let t2 = SimTime::from_secs(0.5);

        let sum = t1 + t2;
        assert!((sum.as_secs_f64() - 1.5).abs() < 1e-9);

        let diff = t1 - t2;
        assert!((diff.as_secs_f64() - 0.5).abs() < 1e-9);
    }

    #[test]
    fn test_sim_time_ordering() {
        let t1 = SimTime::from_secs(1.0);
        let t2 = SimTime::from_secs(2.0);

        assert!(t1 < t2);
        assert!(t2 > t1);
        assert_eq!(t1, t1);
    }

    #[test]
    fn test_sim_time_display() {
        let t = SimTime::from_secs(1.234_567_890);
        let s = t.to_string();
        assert!(s.contains("1.234567890"));
    }

    #[test]
    fn test_sim_time_zero() {
        let t = SimTime::ZERO;
        assert_eq!(t.as_nanos(), 0);
        assert!((t.as_secs_f64() - 0.0).abs() < f64::EPSILON);
    }

    #[test]
    fn test_sim_time_add_nanos() {
        let t = SimTime::from_secs(1.0);
        let t2 = t.add_nanos(500_000_000);
        assert!((t2.as_secs_f64() - 1.5).abs() < 1e-9);
    }

    #[test]
    fn test_sim_time_saturating_sub() {
        let t = SimTime::from_secs(1.0);
        let t2 = t.saturating_sub_nanos(500_000_000);
        assert!((t2.as_secs_f64() - 0.5).abs() < 1e-9);

        // Saturating at zero
        let t3 = t.saturating_sub_nanos(2_000_000_000);
        assert_eq!(t3.as_nanos(), 0);
    }

    #[test]
    fn test_sim_time_default() {
        let t: SimTime = Default::default();
        assert_eq!(t.as_nanos(), 0);
    }

    #[test]
    fn test_sim_time_hash() {
        use std::collections::HashSet;
        let mut set = HashSet::new();
        set.insert(SimTime::from_secs(1.0));
        set.insert(SimTime::from_secs(2.0));
        set.insert(SimTime::from_secs(1.0)); // Duplicate
        assert_eq!(set.len(), 2);
    }

    #[test]
    fn test_sim_time_clone() {
        let t1 = SimTime::from_secs(1.0);
        let t2 = t1;
        assert_eq!(t1, t2);
    }

    #[test]
    fn test_sim_time_sub_saturating() {
        let t1 = SimTime::from_secs(1.0);
        let t2 = SimTime::from_secs(2.0);
        // Sub uses saturating_sub
        let diff = t1 - t2;
        assert_eq!(diff.as_nanos(), 0);
    }

    #[test]
    fn test_sim_engine_new() {
        let config = SimConfig::builder().seed(42).build();
        let engine = SimEngine::new(config);
        assert!(engine.is_ok());
    }

    #[test]
    fn test_sim_engine_initial_time() {
        let config = SimConfig::builder().seed(42).build();
        let engine = SimEngine::new(config).unwrap();
        assert_eq!(engine.current_time(), SimTime::ZERO);
    }

    #[test]
    fn test_sim_engine_state() {
        let config = SimConfig::builder().seed(42).build();
        let engine = SimEngine::new(config).unwrap();
        let state = engine.state();
        assert_eq!(state.num_bodies(), 0);
    }

    #[test]
    fn test_sim_engine_state_mut() {
        let config = SimConfig::builder().seed(42).build();
        let mut engine = SimEngine::new(config).unwrap();
        let state = engine.state_mut();
        // Add a body to test mutability
        state.add_body(1.0, state::Vec3::zero(), state::Vec3::zero());
        assert_eq!(state.num_bodies(), 1);
    }

    #[test]
    fn test_sim_engine_rng() {
        let config = SimConfig::builder().seed(42).build();
        let engine = SimEngine::new(config).unwrap();
        let _rng = engine.rng();
    }

    #[test]
    fn test_sim_engine_rng_mut() {
        let config = SimConfig::builder().seed(42).build();
        let mut engine = SimEngine::new(config).unwrap();
        let rng = engine.rng_mut();
        let _ = rng.gen_f64();
    }

    #[test]
    fn test_sim_engine_step() {
        let config = SimConfig::builder().seed(42).build();
        let mut engine = SimEngine::new(config).unwrap();
        let result = engine.step();
        assert!(result.is_ok());
        assert!(engine.current_time() > SimTime::ZERO);
    }

    #[test]
    fn test_sim_engine_multiple_steps() {
        let config = SimConfig::builder().seed(42).build();
        let mut engine = SimEngine::new(config).unwrap();

        for _ in 0..10 {
            engine.step().unwrap();
        }

        assert!(engine.current_time() > SimTime::ZERO);
    }

    #[test]
    fn test_sim_engine_run_for() {
        let config = SimConfig::builder().seed(42).build();
        let mut engine = SimEngine::new(config).unwrap();

        let duration = SimTime::from_secs(0.1);
        let result = engine.run_for(duration);
        assert!(result.is_ok());
        assert!(engine.current_time() >= duration);
    }

    #[test]
    fn test_sim_engine_run_until() {
        let config = SimConfig::builder().seed(42).timestep(0.001).build();
        let mut engine = SimEngine::new(config).unwrap();

        // Add a body so we have something to check
        engine
            .state_mut()
            .add_body(1.0, state::Vec3::zero(), state::Vec3::zero());

        // run_until checks predicate based on state
        // Stop when bodies exist (immediate)
        let result = engine.run_until(|state| state.num_bodies() > 0);

        // This is a test that it runs without error
        assert!(result.is_ok());
    }

    #[test]
    fn test_sim_engine_run_until_immediate() {
        let config = SimConfig::builder().seed(42).build();
        let mut engine = SimEngine::new(config).unwrap();

        // Predicate immediately true
        let result = engine.run_until(|_state| true);
        assert!(result.is_ok());
        assert_eq!(engine.current_time(), SimTime::ZERO);
    }

    fn physics_config(line: &str) -> SimConfig {
        let yaml = format!("reproducibility:\n  seed: 42\ndomains:\n  physics:\n    {line}\n");
        SimConfig::from_yaml(&yaml).expect(line)
    }

    /// Every value of a config enum. The match is built from the same list, so
    /// a new variant does not compile until it is listed here, and so tested.
    macro_rules! every_variant {
        ($ty:ident: $($variant:ident),+) => {{
            let all = [$($ty::$variant),+];
            match all[0] {
                $($ty::$variant)|+ => {}
            }
            all
        }};
    }

    /// The only values `SimEngine::new` refuses, spelled as in YAML.
    const REFUSED: [&str; 4] = ["rk78", "symplectic-euler", "fluid", "discrete"];

    /// `(name, YAML line)` for every integrator and every physics engine.
    fn every_physics_choice() -> Vec<(String, String)> {
        fn name<T: serde::Serialize>(value: &T) -> String {
            let yaml = serde_yaml::to_string(value).expect("unit variant");
            yaml.trim().to_owned()
        }
        let integrators = every_variant!(IntegratorType: Euler, Verlet, Rk4, Rk78, SymplecticEuler)
            .map(|kind| {
                let name = name(&kind);
                let line = format!("integrator: {{ integrator_type: {name} }}");
                (name, line)
            });
        let engines = every_variant!(ConfigPhysicsEngine: RigidBody, Orbital, Fluid, Discrete).map(
            |engine| {
                let name = name(&engine);
                let line = format!("engine: {name}");
                (name, line)
            },
        );
        integrators.into_iter().chain(engines).collect()
    }

    #[test]
    fn test_sim_engine_refuses_unimplemented_choice_by_name() {
        let (refused, _): (Vec<_>, Vec<_>) = every_physics_choice()
            .into_iter()
            .partition(|(name, _)| REFUSED.contains(&name.as_str()));
        assert_eq!(refused.len(), REFUSED.len(), "{refused:?}");

        for (name, line) in refused {
            let config = physics_config(&line);
            assert!(config.domains.physics.enabled, "{line}");
            let err = SimEngine::new(config).err().expect(&line);
            assert!(matches!(err, SimError::Config { .. }), "{line}: {err}");
            assert!(
                err.to_string().contains(&format!("'{name}'")),
                "{line}: {err}"
            );
        }
    }

    #[test]
    fn test_sim_engine_accepts_implemented_choices() {
        for (name, line) in every_physics_choice() {
            if !REFUSED.contains(&name.as_str()) {
                let engine = SimEngine::new(physics_config(&line)).expect(&line);
                assert!(engine.physics.is_some(), "{line}");
            }
        }
        // Physics off: nothing is built, so nothing is substituted.
        let off = physics_config("enabled: false\n    engine: fluid");
        assert!(SimEngine::new(off).is_ok());
    }

    #[test]
    fn test_sim_engine_default_config_builds_physics() {
        let config = SimConfig::default();
        let physics = &config.domains.physics;
        assert!(physics.enabled);
        assert!(matches!(physics.engine, ConfigPhysicsEngine::RigidBody));
        assert!(matches!(
            physics.integrator.integrator_type,
            IntegratorType::Verlet
        ));

        let engine = SimEngine::new(config).expect("default config");
        assert!(engine.physics.is_some());
    }
}
