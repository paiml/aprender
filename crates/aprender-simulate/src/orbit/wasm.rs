//! WASM bindings for orbit simulation.
//!
//! Provides JavaScript-callable functions for orbital mechanics simulation
//! with the same physics as the native implementation (AC-6: epsilon-identical).
//!
//! # Contract & Runtime Verification Policy
//!
//! Provable-contracts (`pv`) precondition/postcondition macros
//! (`contract_pre_*!` / `contract_post_*!`) expand to `debug_assert!` and are
//! active in `cargo test` and debug builds only (zero cost in release).
//! Release WASM builds run only the lightweight runtime [`OrbitJidokaGuard`]
//! anomaly monitor (energy drift, angular momentum drift, and finiteness).
//!
//! Each preset constructor binds its governing Equation Model Card ID:
//! - [`OrbitSimulation::earth_sun`] / [`OrbitSimulation::circular_orbit`] -> `"physics/kepler_two_body"`
//! - [`OrbitSimulation::inner_solar_system`] -> `"physics/n_body_gravitational"`
//! - [`OrbitSimulation::lagrange_l4`] / [`OrbitSimulation::lagrange_l2`] -> `"physics/restricted_three_body"`
//! - Integrator (all presets) -> `"physics/yoshida_symplectic_4th"`
//!
//! # Example (JavaScript)
//!
//! ```javascript
//! import init, { OrbitSimulation, SimulationConfig } from 'simular';
//!
//! async function main() {
//!     await init();
//!
//!     const sim = OrbitSimulation.earth_sun();
//!     for (let i = 0; i < 365; i++) {
//!         sim.step_days(1.0);
//!         const state = sim.get_state();
//!         console.log(`Day ${i}: Earth at (${state.earth_x}, ${state.earth_y})`);
//!     }
//! }
//! ```

// WASM-bindgen exports don't need #[must_use] - values returned to JS
#![allow(clippy::must_use_candidate)]

use wasm_bindgen::prelude::*;

use crate::demos::{DemoEngine, OrbitalEngine};
use crate::orbit::jidoka::{JidokaResponse, OrbitJidokaConfig, OrbitJidokaGuard};
use crate::orbit::physics::{NBodyState, YoshidaIntegrator};
use crate::orbit::scenarios::{
    KeplerConfig, LagrangeConfig, NBodyConfig, EMC_KEPLER_TWO_BODY, EMC_NBODY_GRAVITATIONAL,
    EMC_RESTRICTED_THREE_BODY, EMC_YOSHIDA_SYMPLECTIC_4TH,
};
use crate::orbit::units::{OrbitTime, AU};

/// Embedded default Earth-Sun YAML configuration.
const DEFAULT_ORBIT_YAML: &str = include_str!("../../examples/experiments/orbit_earth_sun.yaml");

/// Maximum permitted single integration timestep in seconds (1 Julian year).
/// Guards against astronomical/overflow steps (e.g. `1e308`) from untrusted JS.
const MAX_DT_SECONDS: f64 = 365.25 * 86_400.0;

/// Maximum permitted step count in a single `run_steps` call to prevent
/// unbounded main-thread stalls from untrusted JS callers.
const MAX_RUN_STEPS: u32 = 100_000;

/// WASM-exported orbit simulation state.
#[wasm_bindgen]
pub struct OrbitSimulation {
    state: NBodyState,
    initial_state: NBodyState,
    integrator: YoshidaIntegrator,
    jidoka: OrbitJidokaGuard,
    emc_id: &'static str,
    sim_time_seconds: f64,
    paused: bool,
    halted: bool,
}

#[wasm_bindgen]
impl OrbitSimulation {
    /// Create a new Earth-Sun Keplerian orbit simulation.
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self::earth_sun()
    }

    /// Create Earth-Sun system from YAML configuration.
    #[wasm_bindgen]
    pub fn earth_sun() -> Self {
        // Load from embedded YAML for YAML-first architecture
        Self::from_config(&Self::load_default_config())
    }

    /// Load the default configuration from embedded YAML.
    fn load_default_config() -> KeplerConfig {
        OrbitalEngine::from_yaml(DEFAULT_ORBIT_YAML)
            .map(|e| e.kepler_config())
            .unwrap_or_default()
    }

    /// Create from an initial `NBodyState` and governing EMC card ID.
    fn from_state(state: NBodyState, emc_id: &'static str) -> Self {
        let mut jidoka = OrbitJidokaGuard::new(OrbitJidokaConfig::default());
        jidoka.initialize(&state);
        let initial_state = state.clone();

        Self {
            state,
            initial_state,
            integrator: YoshidaIntegrator::new(),
            jidoka,
            emc_id,
            sim_time_seconds: 0.0,
            paused: false,
            halted: false,
        }
    }

    /// Create from a specific Kepler configuration.
    fn from_config(config: &KeplerConfig) -> Self {
        Self::from_state(config.build(1e6), EMC_KEPLER_TWO_BODY)
    }

    /// Create the inner solar system preset (Sun + Mercury, Venus, Earth, Mars),
    /// bound to `"physics/n_body_gravitational"`.
    #[wasm_bindgen]
    pub fn inner_solar_system() -> Self {
        let config = NBodyConfig::inner_solar_system();
        Self::from_state(config.build(1e9), EMC_NBODY_GRAVITATIONAL)
    }

    /// Create the Sun-Earth L4 (Trojan) Lagrange preset,
    /// bound to `"physics/restricted_three_body"`.
    #[wasm_bindgen]
    pub fn lagrange_l4() -> Self {
        let config = LagrangeConfig::sun_earth_l4();
        Self::from_state(config.build(1e9), EMC_RESTRICTED_THREE_BODY)
    }

    /// Create the Sun-Earth L2 (JWST) Lagrange preset,
    /// bound to `"physics/restricted_three_body"`.
    ///
    /// Uses `1e6` m softening (`(1e6 / 1.5e9)^2 ≈ 4.4e-7`), keeping Earth's
    /// gravitational pull at L2 physically accurate instead of over-softening.
    #[wasm_bindgen]
    pub fn lagrange_l2() -> Self {
        let config = LagrangeConfig::sun_earth_l2();
        Self::from_state(config.build(1e6), EMC_RESTRICTED_THREE_BODY)
    }

    /// Create a circular orbit with custom parameters,
    /// bound to `"physics/kepler_two_body"`.
    ///
    /// Invalid inputs (non-finite values, `central_mass_kg <= 0`,
    /// `orbiter_mass_kg < 0`, `radius_m <= 0`, or underflow/overflow producing
    /// non-finite state/energy/angular momentum) fall back to a halted,
    /// paused default Earth-Sun state so NaN/Inf velocities are never created.
    #[wasm_bindgen]
    pub fn circular_orbit(central_mass_kg: f64, orbiter_mass_kg: f64, radius_m: f64) -> Self {
        let valid = central_mass_kg.is_finite()
            && orbiter_mass_kg.is_finite()
            && radius_m.is_finite()
            && central_mass_kg > 0.0
            && orbiter_mass_kg >= 0.0
            && radius_m > 0.0;
        if !valid {
            return Self::halted_default();
        }
        let config = KeplerConfig::circular(central_mass_kg, orbiter_mass_kg, radius_m);
        let state = config.build(radius_m * 1e-6);
        if !(state.is_finite()
            && state.total_energy().is_finite()
            && state.angular_momentum_magnitude().is_finite())
        {
            return Self::halted_default();
        }
        Self::from_state(state, EMC_KEPLER_TWO_BODY)
    }

    fn halted_default() -> Self {
        let mut sim = Self::earth_sun();
        sim.paused = true;
        sim.halted = true;
        sim
    }

    /// Return the governing Equation Model Card ID for the active preset.
    #[wasm_bindgen(getter)]
    pub fn emc_id(&self) -> String {
        self.emc_id.to_string()
    }

    /// Return the Equation Model Card ID for the Yoshida 4th-order integrator.
    #[wasm_bindgen(getter)]
    pub fn integrator_emc_id(&self) -> String {
        EMC_YOSHIDA_SYMPLECTIC_4TH.to_string()
    }

    /// Step the simulation forward by the given time in seconds.
    ///
    /// Rejects non-finite, non-positive, or excessively large timesteps
    /// (`> MAX_DT_SECONDS`) without mutating state. On integrator error or
    /// fatal Jidoka halt, restores the pre-step snapshot and marks the
    /// simulation halted until [`Self::reset`] is called.
    #[wasm_bindgen]
    pub fn step(&mut self, dt_seconds: f64) -> bool {
        if self.paused
            || self.halted
            || !dt_seconds.is_finite()
            || dt_seconds <= 0.0
            || dt_seconds > MAX_DT_SECONDS
        {
            return false;
        }

        let prev_state = self.state.clone();
        let dt = OrbitTime::from_seconds(dt_seconds);
        if self.integrator.step(&mut self.state, dt).is_err() {
            self.state = prev_state;
            self.paused = true;
            self.halted = true;
            return false;
        }

        // Check Jidoka guards before advancing sim_time_seconds so Halt rollback is exact.
        let response = self.jidoka.check(&self.state);
        match response {
            JidokaResponse::Continue | JidokaResponse::Warning { .. } => {
                self.sim_time_seconds += dt_seconds;
                true
            }
            JidokaResponse::Pause { .. } => {
                self.sim_time_seconds += dt_seconds;
                self.paused = true;
                false
            }
            JidokaResponse::Halt { .. } => {
                self.state = prev_state;
                self.paused = true;
                self.halted = true;
                false
            }
        }
    }

    /// Step the simulation forward by days.
    #[wasm_bindgen]
    pub fn step_days(&mut self, days: f64) -> bool {
        contract_pre_iterator!(self.state.bodies);
        if !days.is_finite() || days <= 0.0 {
            return false;
        }
        self.step(days * 86400.0)
    }

    /// Step the simulation forward by hours.
    #[wasm_bindgen]
    pub fn step_hours(&mut self, hours: f64) -> bool {
        contract_pre_iterator!(self.state.bodies);
        if !hours.is_finite() || hours <= 0.0 {
            return false;
        }
        self.step(hours * 3600.0)
    }

    /// Run multiple steps with a given dt (for performance).
    #[wasm_bindgen]
    pub fn run_steps(&mut self, num_steps: u32, dt_seconds: f64) -> u32 {
        contract_pre_iterator!(self.state.bodies);
        if num_steps > MAX_RUN_STEPS
            || !dt_seconds.is_finite()
            || dt_seconds <= 0.0
            || dt_seconds > MAX_DT_SECONDS
        {
            return 0;
        }
        let mut completed = 0;
        for _ in 0..num_steps {
            if !self.step(dt_seconds) {
                break;
            }
            completed += 1;
        }
        completed
    }

    /// Get simulation time in seconds.
    #[wasm_bindgen(getter)]
    pub fn sim_time(&self) -> f64 {
        self.sim_time_seconds
    }

    /// Get simulation time in days.
    #[wasm_bindgen(getter)]
    pub fn sim_time_days(&self) -> f64 {
        self.sim_time_seconds / 86400.0
    }

    /// Check if simulation is paused.
    #[wasm_bindgen(getter)]
    pub fn paused(&self) -> bool {
        self.paused
    }

    /// Resume a paused simulation.
    ///
    /// No-op if the simulation is fatally halted (call [`Self::reset`] first).
    #[wasm_bindgen]
    pub fn resume(&mut self) {
        if !self.halted {
            self.paused = false;
        }
    }

    /// Reset the simulation to its original initial state and preset EMC.
    #[wasm_bindgen]
    pub fn reset(&mut self) {
        self.state = self.initial_state.clone();
        self.jidoka = OrbitJidokaGuard::new(OrbitJidokaConfig::default());
        self.jidoka.initialize(&self.state);
        self.sim_time_seconds = 0.0;
        self.paused = false;
        self.halted = false;
    }

    /// Get the number of bodies.
    #[wasm_bindgen(getter)]
    pub fn num_bodies(&self) -> usize {
        self.state.num_bodies()
    }

    /// Get total energy of the system (J).
    #[wasm_bindgen(getter)]
    pub fn total_energy(&self) -> f64 {
        self.state.total_energy()
    }

    /// Get total angular momentum magnitude (kg*m^2/s).
    #[wasm_bindgen(getter)]
    pub fn angular_momentum(&self) -> f64 {
        self.state.angular_momentum_magnitude()
    }

    /// Get body position X in meters.
    #[wasm_bindgen]
    pub fn body_x(&self, index: usize) -> f64 {
        if index < self.state.bodies.len() {
            let (x, _, _) = self.state.bodies[index].position.as_meters();
            x
        } else {
            f64::NAN
        }
    }

    /// Get body position Y in meters.
    #[wasm_bindgen]
    pub fn body_y(&self, index: usize) -> f64 {
        if index < self.state.bodies.len() {
            let (_, y, _) = self.state.bodies[index].position.as_meters();
            y
        } else {
            f64::NAN
        }
    }

    /// Get body position Z in meters.
    #[wasm_bindgen]
    pub fn body_z(&self, index: usize) -> f64 {
        if index < self.state.bodies.len() {
            let (_, _, z) = self.state.bodies[index].position.as_meters();
            z
        } else {
            f64::NAN
        }
    }

    /// Get body position X in AU.
    #[wasm_bindgen]
    pub fn body_x_au(&self, index: usize) -> f64 {
        self.body_x(index) / AU
    }

    /// Get body position Y in AU.
    #[wasm_bindgen]
    pub fn body_y_au(&self, index: usize) -> f64 {
        self.body_y(index) / AU
    }

    /// Get body position Z in AU.
    #[wasm_bindgen]
    pub fn body_z_au(&self, index: usize) -> f64 {
        self.body_z(index) / AU
    }

    /// Get body velocity X in m/s.
    #[wasm_bindgen]
    pub fn body_vx(&self, index: usize) -> f64 {
        if index < self.state.bodies.len() {
            let (vx, _, _) = self.state.bodies[index].velocity.as_mps();
            vx
        } else {
            f64::NAN
        }
    }

    /// Get body velocity Y in m/s.
    #[wasm_bindgen]
    pub fn body_vy(&self, index: usize) -> f64 {
        if index < self.state.bodies.len() {
            let (_, vy, _) = self.state.bodies[index].velocity.as_mps();
            vy
        } else {
            f64::NAN
        }
    }

    /// Get body velocity Z in m/s.
    #[wasm_bindgen]
    pub fn body_vz(&self, index: usize) -> f64 {
        if index < self.state.bodies.len() {
            let (_, _, vz) = self.state.bodies[index].velocity.as_mps();
            vz
        } else {
            f64::NAN
        }
    }

    /// Get body mass in kg.
    #[wasm_bindgen]
    pub fn body_mass(&self, index: usize) -> f64 {
        if index < self.state.bodies.len() {
            self.state.bodies[index].mass.as_kg()
        } else {
            f64::NAN
        }
    }

    /// Get Jidoka status as JSON string.
    #[wasm_bindgen]
    pub fn jidoka_status_json(&self) -> String {
        let status = self.jidoka.status();
        format!(
            r#"{{"energy_ok":{},"angular_momentum_ok":{},"finite_ok":{},"energy_error":{},"angular_momentum_error":{},"warning_count":{}}}"#,
            status.energy_ok,
            status.angular_momentum_ok,
            status.finite_ok,
            status.energy_error,
            status.angular_momentum_error,
            status.warning_count,
        )
    }

    /// Get all body positions as a flat array [x0, y0, z0, x1, y1, z1, ...] in meters.
    #[wasm_bindgen]
    pub fn positions_flat(&self) -> Vec<f64> {
        let mut positions = Vec::with_capacity(self.state.bodies.len() * 3);
        for body in &self.state.bodies {
            let (x, y, z) = body.position.as_meters();
            positions.push(x);
            positions.push(y);
            positions.push(z);
        }
        positions
    }

    /// Get all body velocities as a flat array [vx0, vy0, vz0, ...] in m/s.
    #[wasm_bindgen]
    pub fn velocities_flat(&self) -> Vec<f64> {
        let mut velocities = Vec::with_capacity(self.state.bodies.len() * 3);
        for body in &self.state.bodies {
            let (vx, vy, vz) = body.velocity.as_mps();
            velocities.push(vx);
            velocities.push(vy);
            velocities.push(vz);
        }
        velocities
    }

    /// Get all body positions in AU as flat array.
    #[wasm_bindgen]
    pub fn positions_au_flat(&self) -> Vec<f64> {
        let mut positions = Vec::with_capacity(self.state.bodies.len() * 3);
        for body in &self.state.bodies {
            let (x, y, z) = body.position.as_meters();
            positions.push(x / AU);
            positions.push(y / AU);
            positions.push(z / AU);
        }
        positions
    }
}

impl Default for OrbitSimulation {
    fn default() -> Self {
        Self::new()
    }
}

/// Initialize WASM module.
/// Called automatically when the WASM module is loaded.
#[wasm_bindgen(start)]
pub fn init() {
    // Future: Add console_error_panic_hook for better error messages
    // when debugging WASM in browser dev tools.
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_orbit_simulation_new() {
        let sim = OrbitSimulation::new();
        assert_eq!(sim.num_bodies(), 2);
        assert!(!sim.paused());
    }

    #[test]
    fn test_orbit_simulation_step() {
        let mut sim = OrbitSimulation::new();
        let initial_energy = sim.total_energy();

        assert!(sim.step(3600.0)); // 1 hour
        assert!(sim.sim_time() > 0.0);

        // Energy should be conserved
        let final_energy = sim.total_energy();
        let rel_error = (final_energy - initial_energy).abs() / initial_energy.abs();
        assert!(rel_error < 1e-9);
    }

    #[test]
    fn test_orbit_simulation_step_days() {
        let mut sim = OrbitSimulation::new();
        assert!(sim.step_days(1.0));
        assert!((sim.sim_time_days() - 1.0).abs() < 0.001);
    }

    #[test]
    fn test_orbit_simulation_run_steps() {
        let mut sim = OrbitSimulation::new();
        let completed = sim.run_steps(24, 3600.0); // 24 hours
        assert_eq!(completed, 24);
        assert!((sim.sim_time_days() - 1.0).abs() < 0.001);
    }

    #[test]
    fn test_orbit_simulation_body_positions() {
        let sim = OrbitSimulation::new();

        // Sun at origin
        assert!(sim.body_x(0).abs() < 1e-10);
        assert!(sim.body_y(0).abs() < 1e-10);

        // Earth at ~1 AU
        let earth_r = (sim.body_x(1).powi(2) + sim.body_y(1).powi(2)).sqrt();
        assert!((earth_r / AU - 0.983).abs() < 0.01); // Perihelion
    }

    #[test]
    fn test_orbit_simulation_reset() {
        let mut sim = OrbitSimulation::new();
        let initial_x = sim.body_x(1);

        sim.step_days(10.0);
        assert!((sim.body_x(1) - initial_x).abs() > 1e6); // Moved

        sim.reset();
        assert!((sim.body_x(1) - initial_x).abs() < 1.0); // Back to start
        assert!(sim.sim_time() < 0.001);
    }

    #[test]
    fn test_orbit_simulation_positions_flat() {
        let sim = OrbitSimulation::new();
        let positions = sim.positions_flat();

        assert_eq!(positions.len(), 6); // 2 bodies * 3 coords
        assert!(positions[0].abs() < 1e-10); // Sun x
        assert!(positions[1].abs() < 1e-10); // Sun y
    }

    #[test]
    fn test_orbit_simulation_jidoka_status() {
        let sim = OrbitSimulation::new();
        let status = sim.jidoka_status_json();

        assert!(status.contains("energy_ok"));
        assert!(status.contains("angular_momentum_ok"));
        assert!(status.contains("finite_ok"));
        assert!(status.contains("warning_count"));
    }

    #[test]
    fn test_circular_orbit() {
        let sim = OrbitSimulation::circular_orbit(
            1.989e30, // Sun mass
            5.972e24, // Earth mass
            AU,       // 1 AU
        );
        assert_eq!(sim.num_bodies(), 2);
    }

    #[test]
    fn test_orbit_simulation_invalid_body_index() {
        let sim = OrbitSimulation::new();
        assert!(sim.body_x(999).is_nan());
        assert!(sim.body_y(999).is_nan());
        assert!(sim.body_vx(999).is_nan());
        assert!(sim.body_mass(999).is_nan());
    }

    #[test]
    fn test_orbit_simulation_body_z() {
        let sim = OrbitSimulation::new();
        // Z should be near zero for planar orbit
        assert!(sim.body_z(0).abs() < 1e-10);
        assert!(sim.body_z(1).abs() < 1e-10);
        // Invalid index
        assert!(sim.body_z(999).is_nan());
    }

    #[test]
    fn test_orbit_simulation_body_y_au() {
        let sim = OrbitSimulation::new();
        // Sun at origin
        assert!(sim.body_y_au(0).abs() < 1e-15);
    }

    #[test]
    fn test_orbit_simulation_body_vy() {
        let sim = OrbitSimulation::new();
        // Earth has velocity in y direction
        let vy = sim.body_vy(1);
        assert!(vy.abs() > 20000.0); // Should be ~30 km/s
                                     // Invalid index
        assert!(sim.body_vy(999).is_nan());
    }

    #[test]
    fn test_orbit_simulation_body_vz() {
        let sim = OrbitSimulation::new();
        // Z velocity should be zero for planar orbit
        assert!(sim.body_vz(0).abs() < 1e-10);
        assert!(sim.body_vz(1).abs() < 1e-10);
        // Invalid index
        assert!(sim.body_vz(999).is_nan());
    }

    #[test]
    fn test_orbit_simulation_step_hours() {
        let mut sim = OrbitSimulation::new();
        assert!(sim.step_hours(1.0)); // 1 hour
        assert!((sim.sim_time() - 3600.0).abs() < 0.001);
    }

    #[test]
    fn test_orbit_simulation_pause_resume() {
        let mut sim = OrbitSimulation::new();
        assert!(!sim.paused());

        // Manually pause
        sim.paused = true;
        assert!(sim.paused());

        // Step should fail when paused
        assert!(!sim.step(3600.0));

        // Resume
        sim.resume();
        assert!(!sim.paused());

        // Step should work again
        assert!(sim.step(3600.0));
    }

    #[test]
    fn test_orbit_simulation_velocities_flat() {
        let sim = OrbitSimulation::new();
        let velocities = sim.velocities_flat();

        assert_eq!(velocities.len(), 6); // 2 bodies * 3 coords
                                         // Sun should have near-zero velocity
        assert!(velocities[0].abs() < 1e-10);
        assert!(velocities[1].abs() < 1e-10);
        assert!(velocities[2].abs() < 1e-10);
    }

    #[test]
    fn test_orbit_simulation_positions_au_flat() {
        let sim = OrbitSimulation::new();
        let positions = sim.positions_au_flat();

        assert_eq!(positions.len(), 6); // 2 bodies * 3 coords
                                        // Sun at origin
        assert!(positions[0].abs() < 1e-15);
        assert!(positions[1].abs() < 1e-15);
        assert!(positions[2].abs() < 1e-15);
        // Earth at ~1 AU in x
        assert!((positions[3] - 0.983).abs() < 0.02); // Perihelion
    }

    #[test]
    fn test_orbit_simulation_default() {
        let sim = OrbitSimulation::default();
        assert_eq!(sim.num_bodies(), 2);
    }

    #[test]
    fn test_orbit_simulation_angular_momentum() {
        let sim = OrbitSimulation::new();
        let l = sim.angular_momentum();
        assert!(l > 0.0);
    }

    #[test]
    fn test_orbit_simulation_run_steps_paused() {
        let mut sim = OrbitSimulation::new();
        sim.paused = true;

        // Should complete 0 steps when paused
        let completed = sim.run_steps(10, 3600.0);
        assert_eq!(completed, 0);
    }

    #[test]
    fn test_orbit_simulation_body_x_au() {
        let sim = OrbitSimulation::new();
        // Earth at perihelion ~0.983 AU
        let x_au = sim.body_x_au(1);
        assert!((x_au - 0.983).abs() < 0.02);
    }

    #[test]
    fn test_wasm_init() {
        // The init function should not panic
        init();
    }

    #[test]
    fn test_orbit_simulation_sim_time_days() {
        let mut sim = OrbitSimulation::new();
        sim.step_days(10.5);
        assert!((sim.sim_time_days() - 10.5).abs() < 0.001);
    }

    #[test]
    fn test_wasm_preset_emc_card_bindings() {
        let earth_sun = OrbitSimulation::earth_sun();
        assert_eq!(earth_sun.emc_id(), EMC_KEPLER_TWO_BODY);
        assert_eq!(earth_sun.integrator_emc_id(), EMC_YOSHIDA_SYMPLECTIC_4TH);

        let inner = OrbitSimulation::inner_solar_system();
        assert_eq!(inner.num_bodies(), 5);
        assert_eq!(inner.emc_id(), EMC_NBODY_GRAVITATIONAL);
        assert_eq!(inner.integrator_emc_id(), EMC_YOSHIDA_SYMPLECTIC_4TH);

        let l4 = OrbitSimulation::lagrange_l4();
        assert_eq!(l4.num_bodies(), 3);
        assert_eq!(l4.emc_id(), EMC_RESTRICTED_THREE_BODY);
        assert_eq!(l4.integrator_emc_id(), EMC_YOSHIDA_SYMPLECTIC_4TH);

        let l2 = OrbitSimulation::lagrange_l2();
        assert_eq!(l2.num_bodies(), 3);
        assert_eq!(l2.emc_id(), EMC_RESTRICTED_THREE_BODY);
    }

    #[test]
    fn test_wasm_golden_trajectory_parity_with_native() {
        let yoshida = YoshidaIntegrator::new();
        let dt = OrbitTime::from_seconds(3600.0);

        // 1. Earth-Sun preset (loaded from DEFAULT_ORBIT_YAML) matches native step-for-step
        let mut wasm_earth = OrbitSimulation::earth_sun();
        assert_eq!(wasm_earth.run_steps(240, 3600.0), 240);
        let mut native_earth = OrbitSimulation::load_default_config().build(1e6);
        for _ in 0..240 {
            yoshida
                .step(&mut native_earth, dt)
                .expect("native earth step");
        }
        let (nx, ny, nz) = native_earth.bodies[1].position.as_meters();
        assert!((wasm_earth.body_x(1) - nx).abs() < 1e-6);
        assert!((wasm_earth.body_y(1) - ny).abs() < 1e-6);
        assert!((wasm_earth.body_z(1) - nz).abs() < 1e-6);
        assert!((wasm_earth.body_z_au(1) - nz / AU).abs() < 1e-15);

        // 2. Inner solar system preset matches native NBodyConfig step-for-step
        let mut wasm_inner = OrbitSimulation::inner_solar_system();
        assert_eq!(wasm_inner.run_steps(120, 3600.0), 120);
        let mut native_inner = NBodyConfig::inner_solar_system().build(1e9);
        for _ in 0..120 {
            yoshida
                .step(&mut native_inner, dt)
                .expect("native inner step");
        }
        for i in 0..native_inner.num_bodies() {
            let (x, y, z) = native_inner.bodies[i].position.as_meters();
            assert!((wasm_inner.body_x(i) - x).abs() < 1e-6);
            assert!((wasm_inner.body_y(i) - y).abs() < 1e-6);
            assert!((wasm_inner.body_z(i) - z).abs() < 1e-6);
        }

        // 3. Lagrange L4 preset matches native LagrangeConfig step-for-step
        let mut wasm_l4 = OrbitSimulation::lagrange_l4();
        assert_eq!(wasm_l4.run_steps(120, 3600.0), 120);
        let mut native_l4 = LagrangeConfig::sun_earth_l4().build(1e9);
        for _ in 0..120 {
            yoshida.step(&mut native_l4, dt).expect("native l4 step");
        }
        for i in 0..native_l4.num_bodies() {
            let (x, y, z) = native_l4.bodies[i].position.as_meters();
            assert!((wasm_l4.body_x(i) - x).abs() < 1e-6);
            assert!((wasm_l4.body_y(i) - y).abs() < 1e-6);
            assert!((wasm_l4.body_z(i) - z).abs() < 1e-6);
        }
    }

    #[test]
    fn test_wasm_lagrange_l2_softening_and_energy_conservation() {
        let mut l2 = OrbitSimulation::lagrange_l2();
        assert_eq!(l2.num_bodies(), 3);
        assert_eq!(l2.state.softening(), 1e6);

        let e0 = l2.state.total_energy();
        let completed = l2.run_steps(240, 3600.0);
        assert_eq!(completed, 240);
        assert!(!l2.paused());

        let e1 = l2.state.total_energy();
        let rel_err = (e1 - e0).abs() / e0.abs();
        assert!(
            rel_err < 1e-6,
            "L2 relative energy drift too large: {rel_err}"
        );
    }

    #[test]
    fn test_wasm_rejects_non_finite_step_inputs_without_corrupting_state() {
        let mut sim = OrbitSimulation::earth_sun();
        let x0 = sim.body_x(1);
        let y0 = sim.body_y(1);
        let t0 = sim.sim_time();

        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(!sim.step(bad), "step({bad}) must return false");
            assert!(!sim.step_days(bad), "step_days({bad}) must return false");
            assert!(!sim.step_hours(bad), "step_hours({bad}) must return false");
            assert_eq!(sim.run_steps(10, bad), 0, "run_steps(10, {bad}) must be 0");
        }

        assert_eq!(sim.body_x(1), x0);
        assert_eq!(sim.body_y(1), y0);
        assert_eq!(sim.sim_time(), t0);
        assert!(!sim.paused());
        assert!(sim.step_hours(1.0));
        assert!(sim.sim_time() > t0);
    }

    #[test]
    fn test_wasm_rejects_invalid_circular_orbit_and_halts() {
        for (m1, m2, r) in [
            (f64::NAN, 1.0, AU),
            (1.989e30, f64::INFINITY, AU),
            (1.989e30, 1.0, f64::NEG_INFINITY),
            (0.0, 1.0, AU),
            (-1.0, 1.0, AU),
            (1.989e30, -1.0, AU),
            (1.989e30, 1.0, 0.0),
            (1.989e30, 1.0, -AU),
            (1e-200, 1.0, 1e-200),
            (1e250, 1e250, 1.0),
        ] {
            let mut sim = OrbitSimulation::circular_orbit(m1, m2, r);
            assert!(sim.paused(), "invalid circular_orbit must start paused");
            sim.resume();
            assert!(sim.paused(), "resume() must not unpause halted simulation");
            assert!(!sim.step(3600.0));
            assert!(sim.body_x(1).is_finite());
            assert!(sim.body_vy(1).is_finite());
        }
    }

    #[test]
    fn test_wasm_rejects_non_positive_and_huge_dt_and_caps_run_steps() {
        let mut sim = OrbitSimulation::earth_sun();
        let x0 = sim.body_x(1);
        let y0 = sim.body_y(1);
        let t0 = sim.sim_time();

        assert!(!sim.step(0.0));
        assert!(!sim.step(-3600.0));
        assert!(!sim.step(1e308));
        assert!(!sim.step_days(0.0));
        assert!(!sim.step_days(-1.0));
        assert!(!sim.step_hours(0.0));
        assert!(!sim.step_hours(-1.0));
        assert_eq!(sim.run_steps(u32::MAX, 0.0), 0);
        assert_eq!(sim.run_steps(u32::MAX, 3600.0), 0);

        // State must be completely uncorrupted.
        assert_eq!(sim.body_x(1), x0);
        assert_eq!(sim.body_y(1), y0);
        assert_eq!(sim.sim_time(), t0);
        assert!(!sim.paused());
    }

    #[test]
    fn test_wasm_reset_preserves_preset_state_and_clears_halt() {
        let mut l2 = OrbitSimulation::lagrange_l2();
        let x0 = l2.body_x(2);
        assert_eq!(l2.run_steps(24, 3600.0), 24);
        assert!(l2.sim_time() > 0.0);

        // Simulate fatal halt -> resume must stay paused, reset must recover.
        l2.paused = true;
        l2.halted = true;
        l2.resume();
        assert!(l2.paused());

        l2.reset();
        assert!(!l2.paused());
        assert_eq!(l2.num_bodies(), 3);
        assert_eq!(l2.emc_id(), EMC_RESTRICTED_THREE_BODY);
        assert_eq!(l2.sim_time(), 0.0);
        assert_eq!(l2.body_x(2), x0);
        assert!(l2.step(3600.0));
    }
}
