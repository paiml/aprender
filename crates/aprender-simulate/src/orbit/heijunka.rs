//! Heijunka (平準化) - Time-budget load leveling.
//!
//! Implements Toyota's Heijunka principle for consistent frame delivery:
//! - Time-budget per frame (16ms target for 60 FPS)
//! - Graceful quality degradation when budget exceeded
//! - Prevents Mura (unevenness) from O(N²) computation
//!
//! # Design Philosophy
//!
//! Rather than dropping frames or stuttering, Heijunka reduces simulation
//! fidelity (substeps) to maintain consistent visual delivery.
//!
//! # References
//!
//! [34] Liker, "The Toyota Way," McGraw-Hill, 2004.

use serde::{Deserialize, Serialize};

use crate::error::SimResult;
use crate::orbit::physics::{NBodyState, YoshidaIntegrator};
use crate::orbit::units::OrbitTime;

/// Quality level for adaptive degradation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default, Serialize, Deserialize)]
pub enum QualityLevel {
    /// Minimum quality (fewest substeps).
    Minimum,
    /// Low quality.
    Low,
    /// Medium quality.
    Medium,
    /// High quality (default).
    #[default]
    High,
    /// Maximum quality (most substeps).
    Maximum,
}

impl QualityLevel {
    /// Degrade to next lower quality level.
    #[must_use]
    pub fn degrade(self) -> Self {
        match self {
            Self::Maximum => Self::High,
            Self::High => Self::Medium,
            Self::Medium => Self::Low,
            Self::Low | Self::Minimum => Self::Minimum,
        }
    }

    /// Upgrade to next higher quality level.
    #[must_use]
    pub fn upgrade(self) -> Self {
        match self {
            Self::Minimum => Self::Low,
            Self::Low => Self::Medium,
            Self::Medium => Self::High,
            Self::High | Self::Maximum => Self::Maximum,
        }
    }

    /// Get substep multiplier for this quality level.
    #[must_use]
    pub fn substep_multiplier(self) -> usize {
        contract_pre_iterator!();
        match self {
            Self::Minimum => 1,
            Self::Low => 2,
            Self::Medium => 4,
            Self::High => 8,
            Self::Maximum => 16,
        }
    }
}

/// Heijunka scheduler configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HeijunkaConfig {
    /// Total frame budget in milliseconds (default: 16ms for 60 FPS).
    pub frame_budget_ms: f64,
    /// Physics budget as fraction of frame budget (default: 0.5).
    pub physics_budget_fraction: f64,
    /// Base time step in seconds.
    pub base_dt: f64,
    /// Maximum substeps per frame.
    pub max_substeps: usize,
    /// Minimum substeps per frame.
    pub min_substeps: usize,
    /// Auto-adjust quality based on performance.
    pub auto_adjust_quality: bool,
    /// Consecutive frames below budget needed to upgrade quality.
    pub upgrade_threshold: usize,
}

impl Default for HeijunkaConfig {
    fn default() -> Self {
        Self {
            frame_budget_ms: 16.0,        // 60 FPS
            physics_budget_fraction: 0.5, // 50% for physics
            base_dt: 3600.0,              // 1 hour simulation time per step
            max_substeps: 100,
            min_substeps: 1,
            auto_adjust_quality: true,
            upgrade_threshold: 10,
        }
    }
}

impl HeijunkaConfig {
    /// Get physics budget in milliseconds.
    #[must_use]
    pub fn physics_budget_ms(&self) -> f64 {
        self.frame_budget_ms * self.physics_budget_fraction
    }
}

/// Result of a Heijunka frame execution.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FrameResult {
    /// Number of substeps executed.
    pub substeps: usize,
    /// Time spent on physics in milliseconds.
    pub physics_time_ms: f64,
    /// Current quality level.
    pub quality: QualityLevel,
    /// Whether budget was exceeded.
    pub budget_exceeded: bool,
    /// Simulation time advanced.
    pub sim_time_advanced: f64,
}

/// Heijunka status for visualization.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct HeijunkaStatus {
    /// Current frame budget (ms).
    pub budget_ms: f64,
    /// Time used in last frame (ms).
    pub used_ms: f64,
    /// Substeps in last frame.
    pub substeps: usize,
    /// Current quality level.
    pub quality: QualityLevel,
    /// Average physics time over recent frames (ms).
    pub avg_physics_ms: f64,
    /// Budget utilization (0.0 - 1.0+).
    pub utilization: f64,
}

/// Heijunka scheduler for load-leveled simulation.
#[derive(Debug, Clone)]
pub struct HeijunkaScheduler {
    config: HeijunkaConfig,
    quality: QualityLevel,
    integrator: YoshidaIntegrator,
    consecutive_under_budget: usize,
    physics_times: Vec<f64>,
    status: HeijunkaStatus,
}

impl HeijunkaScheduler {
    /// Utilization ratio above which [`Self::observe_frame_time`] immediately
    /// degrades quality (`physics_time_ms > budget_ms * DEGRADE_UTILIZATION_THRESHOLD`,
    /// i.e., strictly over the configured physics budget).
    pub const DEGRADE_UTILIZATION_THRESHOLD: f64 = 1.0;

    /// Utilization ratio below which consecutive frames count toward upgrading
    /// quality (`physics_time_ms < budget_ms * UPGRADE_UTILIZATION_THRESHOLD`).
    pub const UPGRADE_UTILIZATION_THRESHOLD: f64 = 0.5;

    /// Create a new Heijunka scheduler.
    #[must_use]
    pub fn new(config: HeijunkaConfig) -> Self {
        Self {
            config,
            quality: QualityLevel::default(),
            integrator: YoshidaIntegrator::new(),
            consecutive_under_budget: 0,
            physics_times: Vec::with_capacity(100),
            status: HeijunkaStatus::default(),
        }
    }

    /// Get scheduler configuration.
    #[must_use]
    pub fn config(&self) -> &HeijunkaConfig {
        &self.config
    }

    /// Get current quality level.
    #[must_use]
    pub fn quality(&self) -> QualityLevel {
        self.quality
    }

    /// Set quality level manually.
    pub fn set_quality(&mut self, quality: QualityLevel) {
        self.quality = quality;
    }

    /// Get current status for visualization.
    #[must_use]
    pub fn status(&self) -> &HeijunkaStatus {
        &self.status
    }

    /// Execute one deterministic frame of simulation (NB-SIM-002).
    ///
    /// Executes the exact target substep count derived from `self.quality` and
    /// `self.config` without reading the wall clock or any other ambient value.
    ///
    /// Because no wall-clock timing is read inside the step loop, the returned
    /// [`FrameResult`] always reports `physics_time_ms: 0.0` and
    /// `budget_exceeded: false`, and `auto_adjust_quality` is only driven when
    /// an interactive caller invokes [`Self::observe_frame_time`] out-of-band.
    /// Previously observed `status.used_ms` and `status.utilization` values are
    /// preserved across `execute_frame` so `observe_frame_time` may be called
    /// either before or after `execute_frame`.
    ///
    /// # Errors
    ///
    /// Returns error if physics integration fails.
    pub fn execute_frame(&mut self, state: &mut NBodyState) -> SimResult<FrameResult> {
        let budget_ms = self.config.physics_budget_ms();
        let target_substeps = self
            .quality
            .substep_multiplier()
            .min(self.config.max_substeps)
            .max(self.config.min_substeps);

        let dt = OrbitTime::from_seconds(self.config.base_dt);
        let mut sim_time_advanced = 0.0;
        for _ in 0..target_substeps {
            self.integrator.step(state, dt)?;
            sim_time_advanced += self.config.base_dt;
        }

        self.status.budget_ms = budget_ms;
        self.status.substeps = target_substeps;
        self.status.quality = self.quality;
        self.status.avg_physics_ms = self.avg_physics_ms();

        Ok(FrameResult {
            substeps: target_substeps,
            physics_time_ms: 0.0,
            quality: self.quality,
            budget_exceeded: false,
            sim_time_advanced,
        })
    }

    /// Record an externally measured frame duration (ms) for interactive view
    /// quality adaptation outside the deterministic step loop.
    ///
    /// When `config.auto_adjust_quality` is enabled:
    /// - Immediately degrades quality when
    ///   `physics_time_ms > budget_ms * Self::DEGRADE_UTILIZATION_THRESHOLD`
    ///   (strictly above the configured physics budget).
    /// - Counts consecutive frames with
    ///   `physics_time_ms < budget_ms * Self::UPGRADE_UTILIZATION_THRESHOLD`
    ///   and upgrades quality once `config.upgrade_threshold` is reached.
    ///
    /// Non-finite or negative values are ignored so status metrics stay finite.
    pub fn observe_frame_time(&mut self, physics_time_ms: f64) {
        if !physics_time_ms.is_finite() || physics_time_ms < 0.0 {
            return;
        }
        let budget_ms = self.config.physics_budget_ms();
        let budget_exceeded = physics_time_ms > budget_ms * Self::DEGRADE_UTILIZATION_THRESHOLD;

        self.physics_times.push(physics_time_ms);
        if self.physics_times.len() > 100 {
            self.physics_times.remove(0);
        }

        if self.config.auto_adjust_quality {
            self.adjust_quality(budget_exceeded, physics_time_ms, budget_ms);
        }

        self.status.budget_ms = budget_ms;
        self.status.used_ms = physics_time_ms;
        self.status.quality = self.quality;
        self.status.avg_physics_ms = self.avg_physics_ms();
        self.status.utilization = if budget_ms > 0.0 {
            physics_time_ms / budget_ms
        } else {
            0.0
        };
    }

    fn avg_physics_ms(&self) -> f64 {
        if self.physics_times.is_empty() {
            0.0
        } else {
            self.physics_times.iter().sum::<f64>() / self.physics_times.len() as f64
        }
    }

    fn adjust_quality(&mut self, budget_exceeded: bool, physics_time_ms: f64, budget_ms: f64) {
        if budget_exceeded {
            // Immediately degrade quality if over budget
            self.quality = self.quality.degrade();
            self.consecutive_under_budget = 0;
        } else if physics_time_ms < budget_ms * Self::UPGRADE_UTILIZATION_THRESHOLD {
            // Only upgrade if significantly under budget
            self.consecutive_under_budget += 1;
            if self.consecutive_under_budget >= self.config.upgrade_threshold {
                self.quality = self.quality.upgrade();
                self.consecutive_under_budget = 0;
            }
        } else {
            // Reset counter if close to budget
            self.consecutive_under_budget = 0;
        }
    }

    /// Estimate substeps possible within budget for given state.
    #[must_use]
    pub fn estimate_substeps(&self, _state: &NBodyState) -> usize {
        contract_pre_iterator!();
        // Use historical average to estimate
        if self.physics_times.is_empty() {
            return self.quality.substep_multiplier();
        }

        let avg_per_step = self.physics_times.iter().sum::<f64>()
            / self.physics_times.len() as f64
            / self.config.max_substeps.max(1) as f64;

        if avg_per_step > 0.0 {
            let budget_ms = self.config.physics_budget_ms();
            (budget_ms / avg_per_step) as usize
        } else {
            self.quality.substep_multiplier()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::orbit::physics::OrbitBody;
    use crate::orbit::units::{OrbitMass, Position3D, Velocity3D, AU, EARTH_MASS, G, SOLAR_MASS};

    fn create_test_state() -> NBodyState {
        let v_circular = (G * SOLAR_MASS / AU).sqrt();
        let bodies = vec![
            OrbitBody::new(
                OrbitMass::from_kg(SOLAR_MASS),
                Position3D::zero(),
                Velocity3D::zero(),
            ),
            OrbitBody::new(
                OrbitMass::from_kg(EARTH_MASS),
                Position3D::from_au(1.0, 0.0, 0.0),
                Velocity3D::from_mps(0.0, v_circular, 0.0),
            ),
        ];
        NBodyState::new(bodies, 1e6)
    }

    #[test]
    fn test_quality_level_degrade() {
        assert_eq!(QualityLevel::Maximum.degrade(), QualityLevel::High);
        assert_eq!(QualityLevel::High.degrade(), QualityLevel::Medium);
        assert_eq!(QualityLevel::Medium.degrade(), QualityLevel::Low);
        assert_eq!(QualityLevel::Low.degrade(), QualityLevel::Minimum);
        assert_eq!(QualityLevel::Minimum.degrade(), QualityLevel::Minimum);
    }

    #[test]
    fn test_quality_level_upgrade() {
        assert_eq!(QualityLevel::Minimum.upgrade(), QualityLevel::Low);
        assert_eq!(QualityLevel::Low.upgrade(), QualityLevel::Medium);
        assert_eq!(QualityLevel::Medium.upgrade(), QualityLevel::High);
        assert_eq!(QualityLevel::High.upgrade(), QualityLevel::Maximum);
        assert_eq!(QualityLevel::Maximum.upgrade(), QualityLevel::Maximum);
    }

    #[test]
    fn test_quality_level_substep_multiplier() {
        assert_eq!(QualityLevel::Minimum.substep_multiplier(), 1);
        assert_eq!(QualityLevel::Low.substep_multiplier(), 2);
        assert_eq!(QualityLevel::Medium.substep_multiplier(), 4);
        assert_eq!(QualityLevel::High.substep_multiplier(), 8);
        assert_eq!(QualityLevel::Maximum.substep_multiplier(), 16);
    }

    #[test]
    fn test_heijunka_config_default() {
        let config = HeijunkaConfig::default();
        assert!((config.frame_budget_ms - 16.0).abs() < 1e-10);
        assert!((config.physics_budget_fraction - 0.5).abs() < 1e-10);
        assert!(config.auto_adjust_quality);
    }

    #[test]
    fn test_heijunka_config_physics_budget() {
        let config = HeijunkaConfig::default();
        let physics_budget = config.physics_budget_ms();
        assert!((physics_budget - 8.0).abs() < 1e-10);
    }

    #[test]
    fn test_heijunka_scheduler_creation() {
        let config = HeijunkaConfig::default();
        let scheduler = HeijunkaScheduler::new(config);
        assert_eq!(scheduler.quality(), QualityLevel::High);
    }

    #[test]
    fn test_heijunka_scheduler_set_quality() {
        let config = HeijunkaConfig::default();
        let mut scheduler = HeijunkaScheduler::new(config);

        scheduler.set_quality(QualityLevel::Low);
        assert_eq!(scheduler.quality(), QualityLevel::Low);
    }

    #[test]
    fn test_heijunka_execute_frame() {
        let mut config = HeijunkaConfig::default();
        config.frame_budget_ms = 1000.0; // Large budget for test
        config.max_substeps = 4;

        let mut scheduler = HeijunkaScheduler::new(config);
        let mut state = create_test_state();

        let result = scheduler.execute_frame(&mut state).expect("frame failed");

        assert!(result.substeps > 0);
        assert!(result.sim_time_advanced > 0.0);
        assert!(result.physics_time_ms >= 0.0);
    }

    #[test]
    fn test_heijunka_status_update() {
        let mut config = HeijunkaConfig::default();
        config.frame_budget_ms = 1000.0;
        config.max_substeps = 2;

        let mut scheduler = HeijunkaScheduler::new(config);
        let mut state = create_test_state();

        scheduler.execute_frame(&mut state).expect("frame failed");

        let status = scheduler.status();
        assert!((status.budget_ms - 500.0).abs() < 1e-10); // 50% of 1000
        assert!(status.used_ms >= 0.0);
        assert!(status.substeps > 0);
    }

    #[test]
    fn test_heijunka_frame_result() {
        let result = FrameResult {
            substeps: 4,
            physics_time_ms: 5.0,
            quality: QualityLevel::High,
            budget_exceeded: false,
            sim_time_advanced: 14400.0,
        };

        assert_eq!(result.substeps, 4);
        assert!(!result.budget_exceeded);
    }

    #[test]
    fn test_heijunka_estimate_substeps() {
        let config = HeijunkaConfig::default();
        let scheduler = HeijunkaScheduler::new(config);
        let state = create_test_state();

        let estimate = scheduler.estimate_substeps(&state);
        assert!(estimate > 0);
    }

    #[test]
    fn test_heijunka_auto_quality_disabled() {
        let mut config = HeijunkaConfig::default();
        config.auto_adjust_quality = false;
        config.frame_budget_ms = 20.0; // physics_budget_ms = 10.0
        config.upgrade_threshold = 2;

        let mut scheduler = HeijunkaScheduler::new(config);
        let mut state = create_test_state();

        let initial_quality = QualityLevel::Medium;
        scheduler.set_quality(initial_quality);

        for _ in 0..5 {
            scheduler.execute_frame(&mut state).expect("frame failed");
            // Over-budget observations would immediately degrade Medium -> Low if enabled.
            scheduler.observe_frame_time(9999.0);
        }
        assert_eq!(scheduler.quality(), initial_quality);

        // Consecutive under-budget observations would upgrade Medium -> High if enabled.
        for _ in 0..5 {
            scheduler.observe_frame_time(0.1);
        }
        assert_eq!(scheduler.quality(), initial_quality);
    }

    #[test]
    fn nb_sim_002_execute_frame_is_bit_deterministic_even_under_tiny_budget() {
        let config = HeijunkaConfig {
            frame_budget_ms: 1e-9, // 1 picosecond; wall-clock loop would exit early & degrade
            physics_budget_fraction: 0.5,
            base_dt: 3600.0,
            max_substeps: 8,
            min_substeps: 1,
            auto_adjust_quality: true,
            upgrade_threshold: 2,
        };

        let mut sched_a = HeijunkaScheduler::new(config.clone());
        let mut sched_b = HeijunkaScheduler::new(config);
        let mut state_a = create_test_state();
        let mut state_b = create_test_state();

        for _ in 0..5 {
            let res_a = sched_a.execute_frame(&mut state_a).expect("frame a");
            let res_b = sched_b.execute_frame(&mut state_b).expect("frame b");
            assert_eq!(res_a.substeps, 8);
            assert_eq!(res_b.substeps, 8);
            assert_eq!(res_a.quality, QualityLevel::High);
            assert_eq!(res_b.quality, QualityLevel::High);
            assert!(!res_a.budget_exceeded);
            assert_eq!(res_a.physics_time_ms.to_bits(), 0.0_f64.to_bits());
            assert_eq!(sched_a.status().used_ms.to_bits(), 0.0_f64.to_bits());
            assert_eq!(sched_a.status().utilization.to_bits(), 0.0_f64.to_bits());
            assert_eq!(
                res_a.sim_time_advanced.to_bits(),
                (8.0 * 3600.0_f64).to_bits()
            );
            assert_eq!(
                res_a.sim_time_advanced.to_bits(),
                res_b.sim_time_advanced.to_bits()
            );
        }

        // Fractional base_dt preserves exact running-sum semantics (0.1 summed 3 times).
        let frac_cfg = HeijunkaConfig {
            base_dt: 0.1,
            max_substeps: 3,
            ..HeijunkaConfig::default()
        };
        let mut frac_sched = HeijunkaScheduler::new(frac_cfg);
        let mut frac_state = create_test_state();
        let frac_res = frac_sched
            .execute_frame(&mut frac_state)
            .expect("fractional frame");
        assert_eq!(
            frac_res.sim_time_advanced.to_bits(),
            (0.0_f64 + 0.1 + 0.1 + 0.1).to_bits()
        );

        for (body_a, body_b) in state_a.bodies.iter().zip(state_b.bodies.iter()) {
            let (ax, ay, az) = body_a.position.as_meters();
            let (bx, by, bz) = body_b.position.as_meters();
            assert_eq!(
                (ax.to_bits(), ay.to_bits(), az.to_bits()),
                (bx.to_bits(), by.to_bits(), bz.to_bits())
            );
            let (avx, avy, avz) = body_a.velocity.as_mps();
            let (bvx, bvy, bvz) = body_b.velocity.as_mps();
            assert_eq!(
                (avx.to_bits(), avy.to_bits(), avz.to_bits()),
                (bvx.to_bits(), bvy.to_bits(), bvz.to_bits())
            );
        }
    }

    fn find_ambient_clock_token(production_src: &str) -> Option<&'static str> {
        let forbidden = [
            concat!("std::", "time"),
            concat!("Inst", "ant"),
            concat!("System", "Time"),
            concat!(".elap", "sed("),
            concat!("chr", "ono"),
            concat!("Utc", "::now"),
            concat!("std::", "env"),
            concat!("thread_", "rng"),
        ];
        forbidden
            .into_iter()
            .find(|token| production_src.contains(token))
    }

    #[test]
    fn nb_sim_002_no_wall_clock_reads_in_heijunka_production_source() {
        const CFG_TEST: &str = concat!("#[cfg(", "test)]");
        let src = include_str!("heijunka.rs");
        assert_eq!(
            src.matches(CFG_TEST).count(),
            1,
            "expected a single cfg(test) block at the end of heijunka.rs"
        );
        let prod = src
            .split(CFG_TEST)
            .next()
            .expect("test module marker present");
        assert_eq!(
            find_ambient_clock_token(prod),
            None,
            "NB-SIM-002 violated: ambient clock or env/rng reference in heijunka production code"
        );
        // Planted defect falsification: brace imports, module aliases, Instant, .elapsed(),
        // chrono, std::env, and thread_rng must all be caught when spliced into production code.
        for (defect, expected) in [
            ("use std::time::{Duration, Instant};\n", "std::time"),
            ("use std::time as t;\n", "std::time"),
            ("let start = Instant::now();\n", "Instant"),
            ("let dt = start.elapsed();\n", ".elapsed("),
            ("let _ = std::env::var(\"X\");\n", "std::env"),
            ("let _ = rand::thread_rng();\n", "thread_rng"),
        ] {
            let mutated = format!("{prod}\n{defect}");
            assert_eq!(find_ambient_clock_token(&mutated), Some(expected));
        }
    }

    #[test]
    fn test_observe_frame_time_degrades_upgrades_caps_and_ignores_invalid() {
        let config = HeijunkaConfig {
            frame_budget_ms: 20.0, // physics_budget_ms = 10.0
            physics_budget_fraction: 0.5,
            base_dt: 3600.0,
            max_substeps: 10,
            min_substeps: 1,
            auto_adjust_quality: true,
            upgrade_threshold: 2,
        };
        let mut sched = HeijunkaScheduler::new(config);
        let mut state = create_test_state();

        // Invalid observations are ignored.
        sched.observe_frame_time(f64::NAN);
        sched.observe_frame_time(f64::INFINITY);
        sched.observe_frame_time(-1.0);
        assert_eq!(sched.quality(), QualityLevel::High);
        assert_eq!(sched.status().used_ms.to_bits(), 0.0_f64.to_bits());

        // Exact threshold (== budget_ms * DEGRADE_UTILIZATION_THRESHOLD) does not degrade.
        let at_budget =
            sched.config().physics_budget_ms() * HeijunkaScheduler::DEGRADE_UTILIZATION_THRESHOLD;
        sched.observe_frame_time(at_budget);
        assert_eq!(sched.quality(), QualityLevel::High);
        assert!((sched.status().utilization - 1.0).abs() < 1e-10);

        // Over budget (> 10.0 ms) degrades immediately, and calling execute_frame afterwards
        // returns deterministic FrameResult (physics_time_ms=0.0, budget_exceeded=false) while
        // preserving the externally observed status.used_ms and status.utilization.
        sched.observe_frame_time(12.0);
        assert_eq!(sched.quality(), QualityLevel::Medium);
        assert!((sched.status().utilization - 1.2).abs() < 1e-10);
        let frame_after_obs = sched.execute_frame(&mut state).expect("frame");
        assert_eq!(frame_after_obs.physics_time_ms.to_bits(), 0.0_f64.to_bits());
        assert!(!frame_after_obs.budget_exceeded);
        assert!((sched.status().used_ms - 12.0).abs() < 1e-10);
        assert!((sched.status().utilization - 1.2).abs() < 1e-10);

        // One under-budget (< 5.0 ms) followed by mid-range (6.0 ms) resets counter.
        sched.observe_frame_time(2.0);
        assert_eq!(sched.quality(), QualityLevel::Medium);
        sched.observe_frame_time(6.0);
        assert_eq!(sched.quality(), QualityLevel::Medium);

        // Two consecutive under-budget (< 5.0 ms) upgrade back to High.
        sched.observe_frame_time(2.0);
        sched.observe_frame_time(2.0);
        assert_eq!(sched.quality(), QualityLevel::High);

        // Distinct values prove the 100-entry rolling cap evicts earlier 100.0 ms samples:
        // after 100 samples of 2.0 ms, avg_physics_ms must equal exactly 2.0 (not ~6.67),
        // and estimate_substeps = budget_ms (10.0) / (2.0 / max_substeps 10) = 50.
        let mut cap_sched = HeijunkaScheduler::new(HeijunkaConfig {
            frame_budget_ms: 20.0,
            physics_budget_fraction: 0.5,
            max_substeps: 10,
            auto_adjust_quality: false,
            ..HeijunkaConfig::default()
        });
        for _ in 0..5 {
            cap_sched.observe_frame_time(100.0);
        }
        for _ in 0..100 {
            cap_sched.observe_frame_time(2.0);
        }
        assert!((cap_sched.status().avg_physics_ms - 2.0).abs() < 1e-10);
        assert_eq!(cap_sched.estimate_substeps(&state), 50);

        // Zero average time falls back cleanly in estimate_substeps, and zero budget avoids
        // div-by-0 both with auto_adjust_quality off and on (0.0 stays High, >0.0 degrades).
        let zero_cfg = HeijunkaConfig {
            frame_budget_ms: 0.0,
            auto_adjust_quality: true,
            ..HeijunkaConfig::default()
        };
        let mut zero_sched = HeijunkaScheduler::new(zero_cfg);
        zero_sched.observe_frame_time(0.0);
        assert_eq!(zero_sched.quality(), QualityLevel::High);
        assert_eq!(zero_sched.status().utilization.to_bits(), 0.0_f64.to_bits());
        assert_eq!(
            zero_sched.estimate_substeps(&state),
            zero_sched.quality().substep_multiplier()
        );
        zero_sched.observe_frame_time(1.0);
        assert_eq!(zero_sched.quality(), QualityLevel::Medium);
        assert_eq!(zero_sched.status().utilization.to_bits(), 0.0_f64.to_bits());
    }
}
