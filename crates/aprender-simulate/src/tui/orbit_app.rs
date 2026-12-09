//! Orbit TUI application state and logic.
//!
//! This module provides reusable library state and logic (`OrbitApp`) for
//! interactive orbit UI frontends and demos. Terminal I/O and event loops live
//! in downstream frontends or examples (`examples/orbit_demo.rs`); this crate
//! does not ship a standalone `orbit-tui` binary.
//!
//! # `ComputeBlocks` Integration (SIMULAR-CB-001)
//!
//! Uses SIMD-optimized `SparklineBlock` and `LoadTrendBlock` from presentar-terminal
//! for energy/momentum conservation visualization and frame budget trends.

use crate::demos::{DemoEngine, OrbitalEngine};
use crate::orbit::physics::YoshidaIntegrator;
use crate::orbit::prelude::*;
use crate::orbit::render::OrbitTrail;
use crate::tui::compute_blocks::SimulationMetrics;
use crossterm::event::KeyCode;

/// Embedded default Earth-Sun YAML configuration.
const DEFAULT_ORBIT_YAML: &str = include_str!("../../examples/experiments/orbit_earth_sun.yaml");

/// Application state for the orbit TUI demo.
pub struct OrbitApp {
    /// N-body simulation state.
    pub state: NBodyState,
    /// Jidoka guard for physics validation.
    pub jidoka: OrbitJidokaGuard,
    /// Heijunka scheduler for frame budgeting.
    pub heijunka: HeijunkaScheduler,
    /// Yoshida integrator (stored for reference).
    _integrator: YoshidaIntegrator,
    /// Orbit trails for visualization.
    pub trails: Vec<OrbitTrail>,
    /// Configuration for the orbit.
    pub config: KeplerConfig,
    /// Whether the simulation is paused.
    pub paused: bool,
    /// Time scale multiplier.
    pub time_scale: f64,
    /// Simulated time in days.
    pub sim_time_days: f64,
    /// Frame counter.
    pub frame_count: u64,
    /// Whether the app should quit.
    pub should_quit: bool,
    /// SIMD-optimized simulation metrics (`ComputeBlocks` from presentar-terminal)
    pub metrics: SimulationMetrics,
}

impl OrbitApp {
    /// Create a new orbit application with default Earth-Sun configuration.
    ///
    /// Uses the embedded `orbit_earth_sun.yaml` configuration.
    #[must_use]
    pub fn new() -> Self {
        // Load from embedded YAML for YAML-first architecture
        Self::from_yaml(DEFAULT_ORBIT_YAML)
            .unwrap_or_else(|_| Self::from_config(KeplerConfig::default()))
    }

    /// Create from YAML configuration string.
    ///
    /// # Errors
    ///
    /// Returns error if YAML parsing fails.
    pub fn from_yaml(yaml: &str) -> Result<Self, crate::demos::DemoError> {
        let engine = OrbitalEngine::from_yaml(yaml)?;
        let config = engine.kepler_config();
        Ok(Self::from_config(config))
    }

    /// Create from a specific `KeplerConfig`.
    #[must_use]
    pub fn from_config(config: KeplerConfig) -> Self {
        let state = config.build(1e6);

        let mut jidoka = OrbitJidokaGuard::new(OrbitJidokaConfig::default());
        jidoka.initialize(&state);

        let heijunka_config = HeijunkaConfig {
            frame_budget_ms: 33.0, // 30 FPS target
            physics_budget_fraction: 0.5,
            base_dt: 3600.0, // 1 hour per physics step
            max_substeps: 24,
            ..HeijunkaConfig::default()
        };
        let heijunka = HeijunkaScheduler::new(heijunka_config);

        let trails = vec![
            OrbitTrail::new(0),   // Sun doesn't need trail
            OrbitTrail::new(500), // Earth trail
        ];

        Self {
            state,
            jidoka,
            heijunka,
            _integrator: YoshidaIntegrator::new(),
            trails,
            config,
            paused: false,
            time_scale: 1.0,
            sim_time_days: 0.0,
            frame_count: 0,
            should_quit: false,
            metrics: SimulationMetrics::new(),
        }
    }

    /// Reset the simulation to initial state.
    pub fn reset(&mut self) {
        self.state = self.config.build(1e6);
        self.jidoka = OrbitJidokaGuard::new(OrbitJidokaConfig::default());
        self.jidoka.initialize(&self.state);
        self.sim_time_days = 0.0;
        self.frame_count = 0;
        self.metrics.reset();

        for trail in &mut self.trails {
            trail.clear();
        }
    }

    /// Run Jidoka anomaly checks and pause the simulation on `Pause`/`Halt`.
    fn check_jidoka(&mut self) {
        let response = self.jidoka.check(&self.state);
        if response.should_pause() || response.should_halt() {
            self.paused = true;
        }
    }

    /// Record `ComputeBlock` metrics and increment the completed frame counter.
    fn record_frame_metrics(&mut self) {
        // Update ComputeBlock metrics (SIMD-optimized sparklines)
        let energy = self.state.total_energy();
        let momentum = self.state.angular_momentum_magnitude();
        let heijunka_status = self.heijunka.status();
        self.metrics
            .update(energy, momentum, heijunka_status.utilization);

        self.frame_count += 1;
    }

    /// Advance simulation time and append body positions to orbit trails.
    fn apply_frame_advancement(&mut self, sim_time_advanced: f64) {
        self.sim_time_days += sim_time_advanced / 86400.0;

        for (i, body) in self.state.bodies.iter().enumerate() {
            if i < self.trails.len() {
                let (x, y, _) = body.position.as_meters();
                self.trails[i].push(x, y);
            }
        }
    }

    /// Execute one frame, optionally sampling `clock_ms` (a monotonic millisecond clock)
    /// strictly before and after [`HeijunkaScheduler::execute_frame`] to feed
    /// [`HeijunkaScheduler::observe_frame_time`] before recording `ComputeBlock` metrics.
    fn run_frame_with_clock<F>(&mut self, mut clock_ms: Option<F>)
    where
        F: FnMut() -> f64,
    {
        if self.paused {
            return;
        }

        let start_ms = clock_ms.as_mut().map(|clock| clock());
        let result = self.heijunka.execute_frame(&mut self.state);

        match result {
            Ok(frame) => {
                if let (Some(t0), Some(mut clock)) = (start_ms, clock_ms) {
                    self.heijunka.observe_frame_time(clock() - t0);
                }
                self.apply_frame_advancement(frame.sim_time_advanced);
                self.check_jidoka();
                self.record_frame_metrics();
            }
            Err(_) => {
                // No timing observation or ComputeBlock sample on integration failure;
                // still run Jidoka so non-finite states pause the simulation cleanly.
                self.check_jidoka();
            }
        }
    }

    /// Execute one interactive frame using a caller-supplied monotonic millisecond
    /// clock sampled strictly before and after [`HeijunkaScheduler::execute_frame`].
    pub(crate) fn run_frame_timed(&mut self, clock_ms: impl FnMut() -> f64) {
        self.run_frame_with_clock(Some(clock_ms));
    }

    /// Update the simulation for one deterministic frame (no wall-clock reads).
    ///
    /// If `self.paused` is `true`, this is a no-op. If
    /// [`HeijunkaScheduler::execute_frame`] returns `Err`, simulation time, trails,
    /// `ComputeBlock` metrics, `frame_count`, and prior [`HeijunkaStatus`] are left
    /// unchanged while [`OrbitJidokaGuard`] still inspects `state` so non-finite
    /// faults pause the simulation.
    pub fn update(&mut self) {
        self.run_frame_with_clock(None::<fn() -> f64>);
    }

    /// Record an externally measured host physics frame duration (ms) out-of-band
    /// for Heijunka adaptive quality scaling (NB-SIM-002 / #8206).
    ///
    /// Delegates to [`HeijunkaScheduler::observe_frame_time`], which degrades quality
    /// when `frame_time_ms > budget_ms * HeijunkaScheduler::DEGRADE_UTILIZATION_THRESHOLD`
    /// and ignores non-finite or negative values. Because
    /// [`HeijunkaScheduler::execute_frame`] preserves `status.used_ms` and
    /// `status.utilization` across deterministic steps, external event loops may
    /// call this before or after [`Self::update`].
    pub fn observe_frame_time(&mut self, frame_time_ms: f64) {
        self.heijunka.observe_frame_time(frame_time_ms);
    }

    /// Execute one interactive frame, measuring only
    /// [`HeijunkaScheduler::execute_frame`] wall-clock duration out-of-band
    /// (excluding trail updates and Jidoka/metrics work) and feeding it to
    /// [`HeijunkaScheduler::observe_frame_time`] before recording `ComputeBlock`
    /// metrics.
    ///
    /// Intended for interactive frontends and demos (such as
    /// `examples/orbit_demo.rs` with `--features tui`) that embed [`OrbitApp`]
    /// inside an event loop; this crate ships library state only (no standalone
    /// TUI binary).
    ///
    /// If `self.paused` is `true`, this is a no-op. If `execute_frame` returns
    /// `Err`, no timing observation or `ComputeBlock` sample is recorded, prior
    /// [`HeijunkaStatus`] metrics (`used_ms`, `utilization`, `quality`,
    /// `avg_physics_ms`) are preserved, and [`OrbitJidokaGuard`] still inspects
    /// `state` so fatal non-finite states pause the simulation. Headless and
    /// deterministic callers should call [`Self::update`] instead.
    pub fn update_interactive(&mut self) {
        let mut started: Option<std::time::Instant> = None;
        self.run_frame_timed(|| {
            if let Some(t0) = started {
                t0.elapsed().as_secs_f64() * 1000.0
            } else {
                started = Some(std::time::Instant::now());
                0.0
            }
        });
    }

    /// Handle a key press.
    pub fn handle_key(&mut self, key: KeyCode) {
        match key {
            KeyCode::Char('q') | KeyCode::Esc => self.should_quit = true,
            KeyCode::Char(' ') => self.paused = !self.paused,
            KeyCode::Char('r') => self.reset(),
            KeyCode::Char('+' | '=') => {
                self.time_scale = (self.time_scale * 2.0).min(1000.0);
            }
            KeyCode::Char('-') => {
                self.time_scale = (self.time_scale / 2.0).max(0.1);
            }
            _ => {}
        }
    }

    /// Get the Jidoka status for display.
    #[must_use]
    pub fn jidoka_status(&self) -> &JidokaStatus {
        self.jidoka.status()
    }

    /// Get the Heijunka status for display.
    #[must_use]
    pub fn heijunka_status(&self) -> HeijunkaStatus {
        self.heijunka.status().clone()
    }

    /// Get the total energy of the system.
    #[must_use]
    pub fn total_energy(&self) -> f64 {
        self.state.total_energy()
    }
}

impl Default for OrbitApp {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_new_app() {
        let app = OrbitApp::new();
        assert!(!app.paused);
        assert!(!app.should_quit);
        assert_eq!(app.frame_count, 0);
        assert!((app.time_scale - 1.0).abs() < f64::EPSILON);
    }

    #[test]
    fn test_reset() {
        let mut app = OrbitApp::new();
        app.frame_count = 100;
        app.sim_time_days = 50.0;
        app.reset();
        assert_eq!(app.frame_count, 0);
        assert!((app.sim_time_days).abs() < f64::EPSILON);
    }

    #[test]
    fn test_handle_key_quit() {
        let mut app = OrbitApp::new();
        assert!(!app.should_quit);
        app.handle_key(KeyCode::Char('q'));
        assert!(app.should_quit);
    }

    #[test]
    fn test_handle_key_esc() {
        let mut app = OrbitApp::new();
        assert!(!app.should_quit);
        app.handle_key(KeyCode::Esc);
        assert!(app.should_quit);
    }

    #[test]
    fn test_handle_key_pause() {
        let mut app = OrbitApp::new();
        assert!(!app.paused);
        app.handle_key(KeyCode::Char(' '));
        assert!(app.paused);
        app.handle_key(KeyCode::Char(' '));
        assert!(!app.paused);
    }

    #[test]
    fn test_handle_key_reset() {
        let mut app = OrbitApp::new();
        app.frame_count = 50;
        app.handle_key(KeyCode::Char('r'));
        assert_eq!(app.frame_count, 0);
    }

    #[test]
    fn test_handle_key_time_scale_increase() {
        let mut app = OrbitApp::new();
        let initial = app.time_scale;
        app.handle_key(KeyCode::Char('+'));
        assert!((app.time_scale - initial * 2.0).abs() < f64::EPSILON);
    }

    #[test]
    fn test_handle_key_time_scale_increase_equals() {
        let mut app = OrbitApp::new();
        let initial = app.time_scale;
        app.handle_key(KeyCode::Char('='));
        assert!((app.time_scale - initial * 2.0).abs() < f64::EPSILON);
    }

    #[test]
    fn test_handle_key_time_scale_decrease() {
        let mut app = OrbitApp::new();
        app.time_scale = 4.0;
        app.handle_key(KeyCode::Char('-'));
        assert!((app.time_scale - 2.0).abs() < f64::EPSILON);
    }

    #[test]
    fn test_time_scale_max_limit() {
        let mut app = OrbitApp::new();
        app.time_scale = 900.0;
        app.handle_key(KeyCode::Char('+'));
        assert!((app.time_scale - 1000.0).abs() < f64::EPSILON);
    }

    #[test]
    fn test_time_scale_min_limit() {
        let mut app = OrbitApp::new();
        app.time_scale = 0.15;
        app.handle_key(KeyCode::Char('-'));
        assert!((app.time_scale - 0.1).abs() < 0.01);
    }

    #[test]
    fn test_update_when_paused() {
        let mut app = OrbitApp::new();
        app.paused = true;
        let initial_frame = app.frame_count;
        app.update();
        assert_eq!(app.frame_count, initial_frame);
    }

    #[test]
    fn test_update_increments_frame() {
        let mut app = OrbitApp::new();
        assert_eq!(app.frame_count, 0);
        app.update();
        assert_eq!(app.frame_count, 1);
    }

    #[test]
    fn test_jidoka_status() {
        let mut app = OrbitApp::new();
        // Run at least one update to initialize jidoka properly
        app.update();
        let status = app.jidoka_status();
        // After one update, checks should pass
        assert!(status.finite_ok);
    }

    #[test]
    fn test_heijunka_status() {
        let mut app = OrbitApp::new();
        // Run at least one update to get valid heijunka stats
        app.update();
        let status = app.heijunka_status();
        // Budget should be set from config; deterministic update keeps used_ms == 0.0
        assert!(status.budget_ms > 0.0);
        assert!((status.used_ms - 0.0).abs() < f64::EPSILON);
        assert!((status.utilization - 0.0).abs() < f64::EPSILON);
    }

    #[test]
    fn test_observe_frame_time_adapts_quality_and_ignores_invalid() {
        let mut app = OrbitApp::new();
        let cfg = app.heijunka.config().clone();
        assert!(cfg.auto_adjust_quality);

        // Run one deterministic update so budget_ms is populated from HeijunkaConfig.
        app.update();
        assert_eq!(app.heijunka.quality(), QualityLevel::High);
        assert_eq!(app.metrics.frame_budget.len(), 1);
        assert!((app.metrics.frame_budget.average() - 0.0).abs() < f32::EPSILON);

        let budget_ms = cfg.physics_budget_ms();
        assert!(budget_ms > 0.0);
        assert!((app.heijunka_status().budget_ms - budget_ms).abs() < 1e-12);

        // Per HeijunkaScheduler::observe_frame_time (src/orbit/heijunka.rs), degradation
        // requires physics_time_ms > budget_ms * DEGRADE_UTILIZATION_THRESHOLD (strict >).
        // Observing exactly the threshold keeps QualityLevel::High with utilization == 1.0.
        let at_threshold_ms = budget_ms * HeijunkaScheduler::DEGRADE_UTILIZATION_THRESHOLD;
        app.observe_frame_time(at_threshold_ms);
        let at_threshold = app.heijunka_status();
        assert_eq!(at_threshold.quality, QualityLevel::High);
        assert!((at_threshold.used_ms - at_threshold_ms).abs() < 1e-12);
        assert!(
            (at_threshold.utilization - HeijunkaScheduler::DEGRADE_UTILIZATION_THRESHOLD).abs()
                < 1e-12
        );

        // Exceeding the configured degradation threshold degrades High -> Medium immediately.
        let over_budget_ms = at_threshold_ms + 1.0;
        let expected_util = over_budget_ms / budget_ms;
        app.observe_frame_time(over_budget_ms);
        let degraded = app.heijunka_status();
        assert_eq!(degraded.quality, QualityLevel::Medium);
        assert!((degraded.used_ms - over_budget_ms).abs() < 1e-12);
        assert!((degraded.utilization - expected_util).abs() < 1e-12);

        // Non-finite and negative durations are ignored, preserving prior status.
        app.observe_frame_time(f64::NAN);
        app.observe_frame_time(f64::INFINITY);
        app.observe_frame_time(f64::NEG_INFINITY);
        app.observe_frame_time(-5.0);
        let after_invalid = app.heijunka_status();
        assert_eq!(after_invalid.quality, QualityLevel::Medium);
        assert!((after_invalid.used_ms - over_budget_ms).abs() < 1e-12);
        assert!((after_invalid.utilization - expected_util).abs() < 1e-12);

        // Per HeijunkaScheduler::execute_frame (src/orbit/heijunka.rs), deterministic
        // steps preserve previously observed status.used_ms and status.utilization so
        // observe_frame_time may be called either before or after execute_frame.
        // Calling update() therefore preserves used_ms/utilization, applies Medium's
        // substep count, and forwards utilization into ComputeBlock FrameBudgetTrend.
        app.update();
        let after_update = app.heijunka_status();
        let expected_substeps = QualityLevel::Medium
            .substep_multiplier()
            .clamp(cfg.min_substeps, cfg.max_substeps);
        assert_eq!(after_update.quality, QualityLevel::Medium);
        assert_eq!(after_update.substeps, expected_substeps);
        assert!((after_update.used_ms - over_budget_ms).abs() < 1e-12);
        assert!((after_update.utilization - expected_util).abs() < 1e-12);
        assert_eq!(app.metrics.frame_budget.len(), 2);
        let expected_second_pct = (expected_util * 100.0).clamp(0.0, 200.0) as f32;
        let expected_avg_pct = expected_second_pct / 2.0;
        assert!((app.metrics.frame_budget.average() - expected_avg_pct).abs() < 1e-4);
    }

    #[test]
    fn test_update_interactive_records_timing_and_respects_pause() {
        let mut app = OrbitApp::new();
        app.paused = true;
        app.update_interactive();
        assert_eq!(app.frame_count, 0);
        assert!((app.heijunka_status().used_ms - 0.0).abs() < f64::EPSILON);
        assert!(app.metrics.frame_budget.is_empty());

        app.paused = false;
        app.update_interactive();
        assert_eq!(app.frame_count, 1);
        let status = app.heijunka_status();
        assert!(status.budget_ms > 0.0);
        assert!(status.substeps > 0);
        // Wall-clock elapsed time on coarse system timers can legally round to 0.0 ms,
        // so assert finite non-negative here (deterministic timing pipeline is verified
        // separately via run_frame_timed with an injected clock).
        assert!(status.used_ms.is_finite() && status.used_ms >= 0.0);
        assert!(status.utilization.is_finite() && status.utilization >= 0.0);
        assert_eq!(app.metrics.frame_budget.len(), 1);

        // Non-vacuity check on the wall-clock path without coarse-clock flakiness:
        // seed an impossibly large sentinel duration (1e9 ms); execute_frame alone
        // would preserve it, so update_interactive must overwrite it with the real
        // measured duration (even if that rounds to 0.0 ms on a coarse timer).
        let sentinel_ms = 1e9;
        app.observe_frame_time(sentinel_ms);
        assert!((app.heijunka_status().used_ms - sentinel_ms).abs() < 1e-6);

        app.update_interactive();
        assert_eq!(app.frame_count, 2);
        let updated = app.heijunka_status();
        assert!(updated.substeps > 0);
        assert!(updated.used_ms.is_finite() && updated.used_ms >= 0.0);
        assert!(updated.used_ms < sentinel_ms);
        assert_eq!(app.metrics.frame_budget.len(), 2);
    }

    #[test]
    fn test_run_frame_timed_deterministic_clock_feeds_scheduler_and_metrics() {
        let mut app = OrbitApp::new();
        let cfg = app.heijunka.config().clone();
        let budget_ms = cfg.physics_budget_ms();
        assert!(budget_ms > 0.0);

        // Paused frame must not sample the clock, advance physics, or record metrics.
        app.paused = true;
        let mut paused_clock_calls = 0usize;
        app.run_frame_timed(|| {
            paused_clock_calls += 1;
            100.0
        });
        assert_eq!(paused_clock_calls, 0);
        assert_eq!(app.frame_count, 0);
        assert!(app.metrics.frame_budget.is_empty());

        // Frame 1: under-budget synthetic duration (25% of physics budget) feeds exact
        // used_ms, utilization, and FrameBudgetTrend percentage without upgrading quality.
        assert!(cfg.upgrade_threshold > 1);
        app.paused = false;
        let under_budget_ms = budget_ms * 0.25;
        let mut frame1_samples = [100.0, 100.0 + under_budget_ms].into_iter();
        app.run_frame_timed(|| frame1_samples.next().expect("two clock samples"));
        assert!(frame1_samples.next().is_none());

        let status1 = app.heijunka_status();
        assert_eq!(app.frame_count, 1);
        assert!(status1.substeps > 0);
        assert_eq!(status1.quality, QualityLevel::High);
        assert!((status1.used_ms - under_budget_ms).abs() < 1e-12);
        assert!((status1.utilization - 0.25).abs() < 1e-12);
        assert_eq!(app.metrics.frame_budget.len(), 1);
        assert!((app.metrics.frame_budget.average() - 25.0).abs() < 1e-4);

        // Frame 2: over-budget synthetic duration strictly above the scheduler's
        // DEGRADE_UTILIZATION_THRESHOLD degrades High -> Medium and updates metrics.
        let over_budget_ms = budget_ms * HeijunkaScheduler::DEGRADE_UTILIZATION_THRESHOLD + 1.0;
        let expected_util2 = over_budget_ms / budget_ms;
        let mut frame2_samples = [200.0, 200.0 + over_budget_ms].into_iter();
        app.run_frame_timed(|| frame2_samples.next().expect("two clock samples"));
        assert!(frame2_samples.next().is_none());

        let status2 = app.heijunka_status();
        assert_eq!(app.frame_count, 2);
        assert!(status2.substeps > 0);
        assert_eq!(status2.quality, QualityLevel::Medium);
        assert!((status2.used_ms - over_budget_ms).abs() < 1e-12);
        assert!((status2.utilization - expected_util2).abs() < 1e-12);
        assert_eq!(app.metrics.frame_budget.len(), 2);
        let pct2 = (expected_util2 * 100.0).clamp(0.0, 200.0) as f32;
        let expected_avg = (25.0_f32 + pct2) / 2.0;
        assert!((app.metrics.frame_budget.average() - expected_avg).abs() < 1e-4);
    }

    #[test]
    fn test_update_interactive_err_preserves_status_and_records_no_observation() {
        // 1. Exercise real update_interactive() when execute_frame returns Err.
        let mut app = OrbitApp::new();
        let budget_ms = app.heijunka.config().physics_budget_ms();
        let prior_used_ms = budget_ms * 0.25;
        let mut init_samples = [10.0, 10.0 + prior_used_ms].into_iter();
        app.run_frame_timed(|| init_samples.next().expect("two clock samples"));

        let prior_status = app.heijunka_status();
        let prior_sim_time = app.sim_time_days;
        let prior_budget_len = app.metrics.frame_budget.len();
        let prior_budget_avg = app.metrics.frame_budget.average();
        assert_eq!(app.frame_count, 1);
        assert_eq!(prior_budget_len, 1);
        assert!((prior_status.used_ms - prior_used_ms).abs() < 1e-12);

        // Corrupt Earth velocity to NaN so YoshidaIntegrator::step -> execute_frame
        // fails with Err(SimError::NonFiniteValue) on the first substep.
        app.state.bodies[1].velocity = Velocity3D::from_mps(f64::NAN, 0.0, 0.0);

        app.update_interactive();

        let after_err = app.heijunka_status();
        assert_eq!(after_err.used_ms.to_bits(), prior_status.used_ms.to_bits());
        assert_eq!(
            after_err.utilization.to_bits(),
            prior_status.utilization.to_bits()
        );
        assert_eq!(after_err.quality, prior_status.quality);
        assert_eq!(
            after_err.avg_physics_ms.to_bits(),
            prior_status.avg_physics_ms.to_bits()
        );
        assert_eq!(app.metrics.frame_budget.len(), prior_budget_len);
        assert_eq!(
            app.metrics.frame_budget.average().to_bits(),
            prior_budget_avg.to_bits()
        );
        assert_eq!(app.frame_count, 1);
        assert_eq!(app.sim_time_days.to_bits(), prior_sim_time.to_bits());
        assert!(app.paused);
        assert!(!app.jidoka_status().finite_ok);

        // 2. Also prove deterministically via run_frame_timed that even an over-budget
        // synthetic clock does not record a second sample or degrade quality on Err.
        let mut app_timed = OrbitApp::new();
        app_timed.observe_frame_time(prior_used_ms);
        let timed_prior = app_timed.heijunka_status();
        app_timed.state.bodies[1].velocity = Velocity3D::from_mps(f64::NAN, 0.0, 0.0);

        let mut clock_calls = 0usize;
        let over_budget_ms = budget_ms * HeijunkaScheduler::DEGRADE_UTILIZATION_THRESHOLD + 50.0;
        let mut samples = [0.0, over_budget_ms].into_iter();
        app_timed.run_frame_timed(|| {
            clock_calls += 1;
            samples.next().expect("clock sample")
        });

        // Only the pre-execute_frame start sample was read; post-frame sample was skipped.
        assert_eq!(clock_calls, 1);
        let timed_after = app_timed.heijunka_status();
        assert_eq!(timed_after.used_ms.to_bits(), timed_prior.used_ms.to_bits());
        assert_eq!(
            timed_after.utilization.to_bits(),
            timed_prior.utilization.to_bits()
        );
        assert_eq!(timed_after.quality, QualityLevel::High);
        assert_eq!(app_timed.metrics.frame_budget.len(), 0);
        assert_eq!(app_timed.frame_count, 0);
        assert!(app_timed.paused);
    }

    #[test]
    fn test_total_energy() {
        let app = OrbitApp::new();
        let energy = app.total_energy();
        // Energy should be negative for bound orbits
        assert!(energy < 0.0);
    }

    #[test]
    fn test_default() {
        let app = OrbitApp::default();
        assert!(!app.should_quit);
    }

    #[test]
    fn test_unknown_key_ignored() {
        let mut app = OrbitApp::new();
        let paused_before = app.paused;
        let quit_before = app.should_quit;
        app.handle_key(KeyCode::Char('x')); // Unknown key
        assert_eq!(app.paused, paused_before);
        assert_eq!(app.should_quit, quit_before);
    }

    #[test]
    fn test_trails_initialized() {
        let app = OrbitApp::new();
        assert_eq!(app.trails.len(), 2);
    }

    #[test]
    fn test_update_advances_time() {
        let mut app = OrbitApp::new();
        let initial_time = app.sim_time_days;
        app.update();
        assert!(app.sim_time_days > initial_time || app.paused);
    }
}
