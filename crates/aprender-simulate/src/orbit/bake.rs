//! SIMBAKE S4a (#8443): deterministic fixed-step Yoshida opt-in for orbit.
use crate::orbit::physics::{AdaptiveIntegrator, NBodyState, YoshidaIntegrator};
use crate::orbit::units::{OrbitTime, AU};
use crate::orbit::{camera3d::OrbitCamera3D, scenarios::ScenarioType};
use aprender_simbake::bake::{Bakeable, Body};
use aprender_simbake::blob::sha256_hex;
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OrbitBakeIntegrator {
    YoshidaFixed,
    Adaptive,
}
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum OrbitBakeError {
    #[error("adaptive integrator is refused for deterministic baking (F-5 / R6); use fixed-step Yoshida")]
    AdaptiveIntegratorRefused,
    #[error("invalid timestep dt={0}: must be finite and > 0")]
    InvalidTimestep(f64),
}
#[derive(Debug, Clone)]
pub struct OrbitBake(NBodyState, f64, [String; 6]);
impl OrbitBake {
    /// Construct a deterministic fixed-step `OrbitBake` wrapper for `scenario`.
    ///
    /// # Errors
    ///
    /// Returns [`OrbitBakeError`] if `integrator` is adaptive or `dt_s` is non-finite or `<= 0.0`.
    pub fn new(
        scenario: &ScenarioType,
        integrator: OrbitBakeIntegrator,
        dt_s: f64,
        seed: Option<u64>,
    ) -> Result<Self, OrbitBakeError> {
        if integrator == OrbitBakeIntegrator::Adaptive {
            return Err(OrbitBakeError::AdaptiveIntegratorRefused);
        }
        if !dt_s.is_finite() || dt_s <= 0.0 {
            return Err(OrbitBakeError::InvalidTimestep(dt_s));
        }
        let state = match scenario {
            ScenarioType::Kepler(s) => s.build(1e6),
            ScenarioType::NBody(s) => s.build(1e9),
            ScenarioType::Hohmann(s) => s.build_initial(1e6),
            ScenarioType::Lagrange(s) => s.build(1e9),
        };
        let ver = concat!("aprender-simulate:", env!("CARGO_PKG_VERSION"));
        let (sha, m) = (sha256_hex(ver.as_bytes()), scenario.emc_id());
        let psha = sha256_hex(format!("{scenario:?}:{dt_s}").as_bytes());
        let sd = seed.map_or_else(|| "none".into(), |s| s.to_string());
        let id = ["aprender-simulate", &sha, m, &sd, &psha, "AU"].map(str::to_string);
        Ok(Self(state, dt_s, id))
    }
    /// Type-level refusal for adaptive integrators during deterministic baking.
    ///
    /// # Errors
    ///
    /// Always returns [`OrbitBakeError::AdaptiveIntegratorRefused`].
    pub fn refuse_adaptive(_: &AdaptiveIntegrator) -> Result<Self, OrbitBakeError> {
        Err(OrbitBakeError::AdaptiveIntegratorRefused)
    }
}
impl Bakeable for OrbitBake {
    fn dt(&self) -> f64 {
        self.1
    }
    fn step(&mut self) {
        let _ = YoshidaIntegrator::new().step(&mut self.0, OrbitTime::from_seconds(self.1));
    }
    fn snapshot(&self) -> ([f64; 3], [f64; 4], Vec<Body>) {
        let cam = OrbitCamera3D::default();
        let m: [f64; 16] = cam.view_matrix().0.map(f64::from);
        let q = |a: f64, b: f64| a.max(0.0).sqrt().copysign(b) * 0.5;
        let rot = [
            q(1.0 + m[0] - m[5] - m[10], m[9] - m[6]),
            q(1.0 - m[0] + m[5] - m[10], m[2] - m[8]),
            q(1.0 - m[0] - m[5] + m[10], m[4] - m[1]),
            q(1.0 + m[0] + m[5] + m[10], 1.0),
        ];
        let cols = [[1.0, 0.8, 0.0, 1.0], [0.39, 0.58, 0.93, 1.0]];
        let mut bodies = Vec::with_capacity(self.0.bodies.len());
        for (i, b) in self.0.bodies.iter().enumerate() {
            let (x, y, z) = b.position.as_meters();
            let (sc, col) = (if i == 0 { 0.08 } else { 0.04 }, cols[usize::from(i > 0)]);
            let pos = [x / AU, y / AU, z / AU];
            bodies.push((format!("body_{i}"), "sphere", pos, sc, col));
        }
        (cam.eye_position_au(), rot, bodies)
    }
    fn identity(&self) -> [String; 6] {
        self.2.clone()
    }
}
