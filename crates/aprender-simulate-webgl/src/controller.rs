//! Pure-Rust simulation controller, preset registry, readout throttle, and
//! WebGL2 context-loss/restore state machine.
//!
//! Everything in this module compiles and tests natively on Linux with zero
//! browser or `web-sys` dependency.

use simular::orbit::camera3d::OrbitCamera3D;
use simular::orbit::jidoka::{JidokaResponse, OrbitJidokaConfig, OrbitJidokaGuard};
use simular::orbit::physics::{NBodyState, OrbitBody, YoshidaIntegrator};
use simular::orbit::scenarios::{
    KeplerConfig, LagrangeConfig, NBodyConfig, EMC_KEPLER_TWO_BODY, EMC_NBODY_GRAVITATIONAL,
    EMC_RESTRICTED_THREE_BODY, EMC_YOSHIDA_SYMPLECTIC_4TH,
};
use simular::orbit::units::{
    OrbitMass, OrbitTime, Position3D, Velocity3D, AU, EARTH_MASS, G, SOLAR_MASS,
};

use crate::mesh::{build_trail_ribbon, TrailMesh, TrailRing};

/// Default per-frame physics time budget in milliseconds.
pub const DEFAULT_FRAME_BUDGET_MS: f64 = 4.0;

/// Default DOM telemetry readout interval in milliseconds (2 Hz = 500 ms).
pub const DEFAULT_READOUT_INTERVAL_MS: f64 = 500.0;

/// Maximum time to wait for `webglcontextrestored` before falling back to the
/// static poster image (milliseconds).
pub const CONTEXT_RESTORE_TIMEOUT_MS: f64 = 5_000.0;

/// Maximum device pixel ratio applied to the WebGL2 drawing buffer.
pub const MAX_DPR: f64 = 2.0;

/// Default maximum trail points retained per body.
pub const DEFAULT_TRAIL_CAPACITY: usize = 256;

/// Minimum allowed integer substeps per frame.
pub const MIN_SPEED_SUBSTEPS: u32 = 1;

/// Maximum allowed integer substeps per frame.
pub const MAX_SPEED_SUBSTEPS: u32 = 64;

/// Stride in `f32` elements per instanced sphere:
/// `[rel_x, rel_y, rel_z, radius_au, r, g, b, emissive]`.
pub const INSTANCE_FLOATS: usize = 8;

/// CSS selector for sibling preset `<select>` dropdowns.
pub const PRESET_SELECT_SELECTOR: &str = "[data-sim-action=\"preset\"]";

/// CSS selector for sibling speed `<select>` dropdowns.
pub const SPEED_SELECT_SELECTOR: &str = "[data-sim-action=\"speed\"]";

/// CSS selector for preset click buttons, explicitly excluding `<canvas>` so
/// clicking or dragging `<canvas data-sim-preset="...">` never resets the sim.
pub const PRESET_BUTTON_SELECTOR: &str = "[data-sim-preset]:not(canvas)";

/// Resolve the initial preset from `<canvas data-sim-preset="...">`, defaulting
/// to [`Preset::EarthSun`] when the attribute is absent or unrecognized.
#[must_use]
pub fn resolve_initial_preset(attr: Option<&str>) -> Preset {
    attr.and_then(Preset::from_name).unwrap_or(Preset::EarthSun)
}

/// Canonical `<select>` option value corresponding to `preset`.
#[must_use]
pub const fn preset_select_value(preset: Preset) -> &'static str {
    preset.as_str()
}

/// Cap the browser `devicePixelRatio` to `[1.0, MAX_DPR]` (`2.0`).
#[must_use]
pub fn capped_dpr(device_pixel_ratio: f64) -> f64 {
    if device_pixel_ratio.is_finite() && device_pixel_ratio > 0.0 {
        device_pixel_ratio.clamp(1.0, MAX_DPR)
    } else {
        1.0
    }
}

/// Supported 3D orbital presets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Preset {
    /// Two-body Earth-Sun Keplerian orbit (`"earth_sun"`).
    EarthSun,
    /// Inner solar system: Sun + Mercury, Venus, Earth, Mars (`"inner_planets"`).
    InnerPlanets,
    /// Sun-Earth L4 Trojan Lagrange restricted three-body system (`"lagrange"`).
    Lagrange,
    /// Earth-to-Mars Hohmann transfer orbit (`"hohmann"`).
    Hohmann,
    /// Highly eccentric Halley-class comet orbit (`"halley_comet"`).
    HalleyComet,
    /// Equal-mass binary star with circumbinary planet (`"binary_star"`).
    BinaryStar,
    /// Earth-Moon-Sun three-body system (`"earth_moon"`).
    EarthMoon,
    /// Sun-Jupiter L4/L5 Trojan asteroid equilibrium cluster (`"trojan_swarm"`).
    TrojanSwarm,
}

fn body_xy(m: f64, x: f64, y: f64, vx: f64, vy: f64) -> OrbitBody {
    OrbitBody::new(
        OrbitMass::from_kg(m),
        Position3D::from_meters(x, y, 0.0),
        Velocity3D::from_mps(vx, vy, 0.0),
    )
}

const fn vis(r: f32, c: [f32; 3], e: f32, t: f32) -> BodyVisual {
    BodyVisual {
        radius_au: r,
        color: c,
        emissive: e,
        trail_half_width_au: t,
    }
}

impl Preset {
    /// Parse a preset name from a DOM attribute or control value
    /// (accepts both canonical snake_case and kebab-case aliases).
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim() {
            "earth_sun" | "earth-sun" => Some(Self::EarthSun),
            "inner_planets" | "inner-planets" => Some(Self::InnerPlanets),
            "lagrange" | "lagrange_l4" | "lagrange-l4" => Some(Self::Lagrange),
            "hohmann" | "hohmann_transfer" | "hohmann-transfer" => Some(Self::Hohmann),
            "halley_comet" | "halley-comet" | "halley" => Some(Self::HalleyComet),
            "binary_star" | "binary-star" => Some(Self::BinaryStar),
            "earth_moon" | "earth-moon" => Some(Self::EarthMoon),
            "trojan_swarm" | "trojan-swarm" | "trojans" => Some(Self::TrojanSwarm),
            _ => None,
        }
    }

    /// Canonical string identifier for this preset.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::EarthSun => "earth_sun",
            Self::InnerPlanets => "inner_planets",
            Self::Lagrange => "lagrange",
            Self::Hohmann => "hohmann",
            Self::HalleyComet => "halley_comet",
            Self::BinaryStar => "binary_star",
            Self::EarthMoon => "earth_moon",
            Self::TrojanSwarm => "trojan_swarm",
        }
    }

    /// Governing Equation Model Card ID for this preset.
    #[must_use]
    pub const fn emc_id(self) -> &'static str {
        match self {
            Self::EarthSun => EMC_KEPLER_TWO_BODY,
            Self::InnerPlanets
            | Self::Hohmann
            | Self::HalleyComet
            | Self::BinaryStar
            | Self::EarthMoon => EMC_NBODY_GRAVITATIONAL,
            Self::Lagrange | Self::TrojanSwarm => EMC_RESTRICTED_THREE_BODY,
        }
    }

    /// Fixed integration timestep in seconds (symplectic Yoshida 4th-order).
    #[must_use]
    pub const fn fixed_dt_seconds(self) -> f64 {
        match self {
            Self::EarthSun | Self::Lagrange | Self::Hohmann => 3_600.0,
            Self::InnerPlanets | Self::HalleyComet | Self::BinaryStar => 1_800.0,
            Self::EarthMoon => 900.0,
            Self::TrojanSwarm => 7_200.0,
        }
    }

    /// Default integer substeps per animation frame at 1x speed.
    #[must_use]
    pub const fn default_substeps(self) -> u32 {
        match self {
            Self::EarthSun | Self::Lagrange | Self::Hohmann => 12,
            Self::InnerPlanets | Self::HalleyComet | Self::BinaryStar => 24,
            Self::EarthMoon => 16,
            Self::TrojanSwarm => 32,
        }
    }

    /// Build the initial `NBodyState` for this preset.
    #[must_use]
    pub fn build_state(self) -> NBodyState {
        let mu_sun = G * SOLAR_MASS;
        match self {
            Self::EarthSun => KeplerConfig::earth_sun().build(1e6),
            Self::InnerPlanets => NBodyConfig::inner_solar_system().build(1e9),
            Self::Lagrange => LagrangeConfig::sun_earth_l4().build(1e9),
            Self::Hohmann => {
                let (r1, r2) = (AU, 1.524 * AU);
                let (v1, v2) = ((mu_sun / r1).sqrt(), (mu_sun / r2).sqrt());
                let v_tr = (2.0 * mu_sun * r2 / (r1 * (r1 + r2))).sqrt();
                let (ea, ma) = (-0.08_f64, 0.77_f64);
                let (ex, ey, evx, evy) =
                    (r1 * ea.cos(), r1 * ea.sin(), -v1 * ea.sin(), v1 * ea.cos());
                let (mx, my, mvx, mvy) =
                    (r2 * ma.cos(), r2 * ma.sin(), -v2 * ma.sin(), v2 * ma.cos());
                NBodyState::new(
                    vec![
                        body_xy(SOLAR_MASS, 0.0, 0.0, 0.0, 0.0),
                        body_xy(EARTH_MASS, ex, ey, evx, evy),
                        body_xy(6.417e23, mx, my, mvx, mvy),
                        body_xy(1_000.0, r1, 0.0, 0.0, v_tr),
                    ],
                    1e9,
                )
            }
            Self::HalleyComet => {
                let (ecc, a) = (0.967, 17.834 * AU);
                let rp = a * (1.0 - ecc);
                let (vp, ve) = ((mu_sun * (1.0 + ecc) / rp).sqrt(), (mu_sun / AU).sqrt());
                NBodyState::new(
                    vec![
                        body_xy(SOLAR_MASS, 0.0, 0.0, 0.0, 0.0),
                        body_xy(EARTH_MASS, -AU, 0.0, 0.0, -ve),
                        body_xy(2.2e14, rp, 0.0, 0.0, vp),
                    ],
                    1e9,
                )
            }
            Self::BinaryStar => {
                let (ms, rs, rp) = (0.5 * SOLAR_MASS, 0.2 * AU, 1.6 * AU);
                let (vs, vp) = ((G * ms / (4.0 * rs)).sqrt(), -(mu_sun / rp).sqrt());
                NBodyState::new(
                    vec![
                        body_xy(ms, -rs, 0.0, 0.0, -vs),
                        body_xy(ms, rs, 0.0, 0.0, vs),
                        body_xy(EARTH_MASS, 0.0, rp, vp, 0.0),
                    ],
                    1e9,
                )
            }
            Self::EarthMoon => {
                let (rm, mm) = (3.844e8, 7.342e22);
                let mu = mm / (EARTH_MASS + mm);
                let (ve, vm) = ((mu_sun / AU).sqrt(), (G * (EARTH_MASS + mm) / rm).sqrt());
                let (xe, xm) = (AU - mu * rm, AU + (1.0 - mu) * rm);
                NBodyState::new(
                    vec![
                        body_xy(SOLAR_MASS, 0.0, 0.0, 0.0, 0.0),
                        body_xy(EARTH_MASS, xe, 0.0, 0.0, ve - mu * vm),
                        body_xy(mm, xm, 0.0, 0.0, ve + (1.0 - mu) * vm),
                    ],
                    1e6,
                )
            }
            Self::TrojanSwarm => {
                let (mj, rj) = (1.898_13e27, 5.204 * AU);
                let (m_tot, mu) = (SOLAR_MASS + mj, mj / (SOLAR_MASS + mj));
                let w = (G * m_tot / rj.powi(3)).sqrt();
                let (xj, vj) = ((1.0 - mu) * rj, w * (1.0 - mu) * rj);
                let mut bodies = vec![
                    body_xy(SOLAR_MASS, -mu * rj, 0.0, 0.0, -w * mu * rj),
                    body_xy(mj, xj, 0.0, 0.0, vj),
                ];
                for deg in [56.0_f64, 60.0, 64.0, -56.0, -60.0, -64.0] {
                    let th = deg.to_radians();
                    let (x, y) = (-mu * rj + rj * th.cos(), rj * th.sin());
                    bodies.push(body_xy(1e18, x, y, -w * y, w * x));
                }
                NBodyState::new(bodies, 1e9)
            }
        }
    }

    /// Default 3D orbit camera framing the preset's XY orbital plane obliquely.
    #[must_use]
    pub fn default_camera(self) -> OrbitCamera3D {
        let (target, distance_au) = match self {
            Self::EarthSun | Self::Lagrange => ([0.0, 0.0, 0.0], 2.8),
            Self::InnerPlanets | Self::Hohmann => ([0.0, 0.0, 0.0], 3.8),
            Self::BinaryStar => ([0.0, 0.0, 0.0], 4.2),
            Self::HalleyComet => ([0.0, 0.0, 0.0], 6.0),
            Self::EarthMoon => ([1.0, 0.0, 0.0], 0.05),
            Self::TrojanSwarm => ([0.0, 0.0, 0.0], 13.5),
        };
        OrbitCamera3D::new(
            target,
            std::f64::consts::FRAC_PI_2 + 0.35,
            0.45,
            distance_au,
        )
    }

    /// Visual styling (radius in AU, RGB color, emissive weight, trail half-width in AU)
    /// for body `index` in this preset.
    #[must_use]
    pub const fn body_visual(self, index: usize) -> BodyVisual {
        match (self, index) {
            (Self::EarthMoon, 0) => vis(0.06, [1.0, 0.85, 0.35], 1.0, 0.0),
            (Self::BinaryStar, 0) => vis(0.085, [1.0, 0.85, 0.35], 1.0, 0.0),
            (_, 0) => vis(0.11, [1.0, 0.85, 0.35], 1.0, 0.0),
            (Self::EarthSun, 1) => vis(0.048, [0.25, 0.62, 0.98], 0.15, 0.008),
            (Self::InnerPlanets, 1) => vis(0.028, [0.76, 0.72, 0.68], 0.15, 0.006),
            (Self::InnerPlanets, 2) => vis(0.040, [0.95, 0.78, 0.45], 0.15, 0.007),
            (Self::InnerPlanets, 3) | (Self::Hohmann | Self::HalleyComet, 1) => {
                vis(0.044, [0.25, 0.62, 0.98], 0.15, 0.008)
            }
            (Self::InnerPlanets, 4) | (Self::Hohmann, 2) => {
                vis(0.036, [0.90, 0.42, 0.28], 0.15, 0.007)
            }
            (Self::Hohmann, 3) => vis(0.024, [0.45, 0.95, 1.0], 0.60, 0.006),
            (Self::HalleyComet, 2) => vis(0.032, [0.70, 0.92, 1.0], 0.65, 0.008),
            (Self::BinaryStar, 1) => vis(0.085, [0.65, 0.82, 1.0], 1.0, 0.006),
            (Self::BinaryStar, 2) => vis(0.045, [0.25, 0.62, 0.98], 0.15, 0.007),
            (Self::EarthMoon, 1) => vis(0.0008, [0.25, 0.62, 0.98], 0.20, 0.00018),
            (Self::EarthMoon, 2) => vis(0.0005, [0.86, 0.88, 0.94], 0.30, 0.00014),
            (Self::Lagrange, 1) => vis(0.046, [0.25, 0.62, 0.98], 0.15, 0.008),
            (Self::Lagrange, 2) => vis(0.032, [0.35, 0.95, 0.65], 0.35, 0.007),
            (Self::TrojanSwarm, 1) => vis(0.10, [0.88, 0.68, 0.45], 0.20, 0.012),
            (Self::TrojanSwarm, _) => vis(0.045, [0.45, 0.92, 0.62], 0.35, 0.008),
            _ => vis(0.032, [0.85, 0.85, 0.90], 0.20, 0.006),
        }
    }
}

/// Visual parameters for a single celestial body.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BodyVisual {
    /// Visual sphere radius in AU (exaggerated for legibility).
    pub radius_au: f32,
    /// RGB color in `[0.0, 1.0]`.
    pub color: [f32; 3],
    /// Emissive weight in `[0.0, 1.0]` (`1.0` = unlit star).
    pub emissive: f32,
    /// Trail ribbon half-width in AU (`0.0` disables trail for the central star).
    pub trail_half_width_au: f32,
}

/// WebGL2 lifecycle and context-loss/restore state machine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ContextState {
    /// Waiting for `IntersectionObserver` to bring the canvas near the viewport.
    /// The static poster image remains visible.
    Uninitialized,
    /// WebGL2 context is active and rendering.
    Active,
    /// `webglcontextlost` fired; simulation is paused while awaiting restore.
    ContextLost {
        /// Timestamp (ms) when context loss occurred.
        lost_at_ms: f64,
        /// Whether the simulation was actively playing before context loss.
        was_playing: bool,
    },
    /// WebGL2 is unavailable or context restore timed out; poster fallback is shown.
    FallbackPoster,
}

impl ContextState {
    /// Whether the static poster fallback should currently be visible.
    #[must_use]
    pub const fn show_poster(self) -> bool {
        matches!(self, Self::Uninitialized | Self::FallbackPoster)
    }

    /// Whether the WebGL2 renderer is currently active and able to draw.
    #[must_use]
    pub const fn is_active(self) -> bool {
        matches!(self, Self::Active)
    }
}

/// Pure-Rust controller driving the 3D orbital WebGL2 renderer.
#[derive(Debug, Clone)]
pub struct OrbitWebController {
    preset: Preset,
    state: NBodyState,
    integrator: YoshidaIntegrator,
    jidoka: OrbitJidokaGuard,
    camera: OrbitCamera3D,
    trails: Vec<TrailRing>,
    playing: bool,
    speed_substeps: u32,
    fixed_dt_seconds: f64,
    frame_budget_ms: f64,
    sim_time_seconds: f64,
    initial_energy: f64,
    initial_angular_momentum: f64,
    guard_ok: bool,
    reduced_motion: bool,
    frames_rendered: u64,
    dirty: bool,
    last_readout_ms: Option<f64>,
    readout_interval_ms: f64,
    context_state: ContextState,
    restore_timeout_ms: f64,
}

impl OrbitWebController {
    /// Create a new controller for `preset` with the given `prefers-reduced-motion` flag.
    ///
    /// When `reduced_motion` is `true`, the simulation starts paused and renders
    /// exactly one initial frame until the user explicitly interacts.
    #[must_use]
    pub fn new(preset: Preset, reduced_motion: bool) -> Self {
        let state = preset.build_state();
        let mut jidoka = OrbitJidokaGuard::new(OrbitJidokaConfig::default());
        jidoka.initialize(&state);

        let initial_energy = state.total_energy();
        let initial_angular_momentum = state.angular_momentum_magnitude();
        let trails = Self::init_trails(&state);

        Self {
            preset,
            state,
            integrator: YoshidaIntegrator::new(),
            jidoka,
            camera: preset.default_camera(),
            trails,
            playing: !reduced_motion,
            speed_substeps: preset.default_substeps(),
            fixed_dt_seconds: preset.fixed_dt_seconds(),
            frame_budget_ms: DEFAULT_FRAME_BUDGET_MS,
            sim_time_seconds: 0.0,
            initial_energy,
            initial_angular_momentum,
            guard_ok: true,
            reduced_motion,
            frames_rendered: 0,
            dirty: true,
            last_readout_ms: None,
            readout_interval_ms: DEFAULT_READOUT_INTERVAL_MS,
            context_state: ContextState::Uninitialized,
            restore_timeout_ms: CONTEXT_RESTORE_TIMEOUT_MS,
        }
    }

    fn init_trails(state: &NBodyState) -> Vec<TrailRing> {
        state
            .bodies
            .iter()
            .map(|body| {
                let mut ring = TrailRing::new(DEFAULT_TRAIL_CAPACITY);
                ring.push(body.position.as_meters());
                ring
            })
            .collect()
    }

    /// Start or resume playback (clears any reduced-motion initial pause).
    ///
    /// No-op while the Jidoka guard is tripped or the WebGL context is lost or
    /// permanently in poster fallback mode.
    pub const fn play(&mut self) {
        if self.guard_ok
            && !matches!(
                self.context_state,
                ContextState::ContextLost { .. } | ContextState::FallbackPoster
            )
        {
            self.playing = true;
            self.dirty = true;
        }
    }

    /// Pause playback.
    pub const fn pause(&mut self) {
        self.playing = false;
    }

    /// Toggle play/pause state and return the new `is_playing` value.
    pub const fn toggle_play(&mut self) -> bool {
        if self.playing {
            self.pause();
        } else {
            self.play();
        }
        self.playing
    }

    /// Reset the current preset to `t = 0`, reinitializing Jidoka guards and trails.
    pub fn reset(&mut self) {
        let state = self.preset.build_state();
        self.jidoka = OrbitJidokaGuard::new(OrbitJidokaConfig::default());
        self.jidoka.initialize(&state);
        self.initial_energy = state.total_energy();
        self.initial_angular_momentum = state.angular_momentum_magnitude();
        self.trails = Self::init_trails(&state);
        self.state = state;
        self.sim_time_seconds = 0.0;
        self.guard_ok = true;
        self.camera = self.preset.default_camera();
        match &mut self.context_state {
            ContextState::ContextLost { was_playing, .. } => {
                *was_playing = !self.reduced_motion;
                self.playing = false;
            }
            ContextState::FallbackPoster => {
                self.playing = false;
            }
            ContextState::Uninitialized | ContextState::Active => {
                self.playing = !self.reduced_motion;
            }
        }
        self.dirty = true;
    }

    /// Switch to a different preset and reset simulation state.
    pub fn set_preset(&mut self, preset: Preset) {
        self.preset = preset;
        self.fixed_dt_seconds = preset.fixed_dt_seconds();
        self.speed_substeps = preset.default_substeps();
        self.reset();
    }

    /// Set integer substeps per frame at fixed `dt` (clamped to `[1, 64]`).
    pub fn set_speed_substeps(&mut self, substeps: u32) {
        self.speed_substeps = substeps.clamp(MIN_SPEED_SUBSTEPS, MAX_SPEED_SUBSTEPS);
    }

    /// Current integer substeps per frame.
    #[must_use]
    pub const fn speed_substeps(&self) -> u32 {
        self.speed_substeps
    }

    /// Update `prefers-reduced-motion` preference.
    ///
    /// Enabling reduced motion pauses active playback while preserving the
    /// rendered frame.
    pub const fn set_reduced_motion(&mut self, reduced: bool) {
        self.reduced_motion = reduced;
        if reduced {
            self.playing = false;
        }
    }

    /// Whether `prefers-reduced-motion` is active.
    #[must_use]
    pub const fn is_reduced_motion(&self) -> bool {
        self.reduced_motion
    }

    /// Whether the simulation is currently advancing each frame.
    #[must_use]
    pub const fn is_playing(&self) -> bool {
        self.playing
    }

    /// Active preset.
    #[must_use]
    pub const fn preset(&self) -> Preset {
        self.preset
    }

    /// Borrow the 3D orbit camera.
    #[must_use]
    pub const fn camera(&self) -> &OrbitCamera3D {
        &self.camera
    }

    /// Orbit camera by `(delta_yaw, delta_pitch)` radians and mark frame dirty.
    pub fn orbit_camera(&mut self, delta_yaw: f64, delta_pitch: f64) {
        self.camera.orbit(delta_yaw, delta_pitch);
        self.dirty = true;
    }

    /// Multiplicatively zoom the camera (`< 1.0` in, `> 1.0` out) and mark frame dirty.
    pub fn zoom_camera(&mut self, factor: f64) {
        self.camera.zoom(factor);
        self.dirty = true;
    }

    /// Set the per-frame physics budget in milliseconds (clamped to `[0.5, 16.0]`).
    pub fn set_frame_budget_ms(&mut self, budget_ms: f64) {
        if budget_ms.is_finite() {
            self.frame_budget_ms = budget_ms.clamp(0.5, 16.0);
        }
    }

    /// Current WebGL context lifecycle state.
    #[must_use]
    pub const fn context_state(&self) -> ContextState {
        self.context_state
    }

    /// Mark the WebGL2 context as initialized and ready to draw.
    pub const fn on_gl_ready(&mut self) {
        self.context_state = ContextState::Active;
        self.dirty = true;
    }

    /// Mark WebGL2 as unavailable; keep the static poster visible.
    pub const fn on_gl_unavailable(&mut self) {
        self.context_state = ContextState::FallbackPoster;
        self.playing = false;
    }

    /// Handle `webglcontextlost`: pause simulation and record loss timestamp.
    pub const fn on_context_lost(&mut self, now_ms: f64) {
        let was_playing = self.playing;
        self.playing = false;
        self.context_state = ContextState::ContextLost {
            lost_at_ms: if now_ms.is_finite() { now_ms } else { 0.0 },
            was_playing,
        };
    }

    /// Handle `webglcontextrestored`: return to `Active`, resume if previously
    /// playing (and guard is healthy), and mark dirty for immediate redraw.
    pub const fn on_context_restored(&mut self) {
        let should_resume = match self.context_state {
            ContextState::ContextLost { was_playing, .. } => was_playing && self.guard_ok,
            _ => false,
        };
        self.context_state = ContextState::Active;
        self.playing = should_resume;
        self.dirty = true;
    }

    /// Check whether a lost WebGL context has exceeded `restore_timeout_ms`.
    ///
    /// Transitions to [`ContextState::FallbackPoster`] and returns `true` when
    /// the timeout has elapsed.
    pub fn check_restore_timeout(&mut self, now_ms: f64) -> bool {
        if let ContextState::ContextLost { lost_at_ms, .. } = self.context_state {
            if now_ms.is_finite() && (now_ms - lost_at_ms) >= self.restore_timeout_ms {
                self.context_state = ContextState::FallbackPoster;
                self.playing = false;
                return true;
            }
        }
        false
    }

    fn step_once(&mut self, dt: OrbitTime) -> bool {
        if self.integrator.step(&mut self.state, dt).is_err() {
            self.guard_ok = false;
            self.playing = false;
            return false;
        }
        self.sim_time_seconds += self.fixed_dt_seconds;

        match self.jidoka.check(&self.state) {
            JidokaResponse::Continue | JidokaResponse::Warning { .. } => true,
            JidokaResponse::Pause { .. } | JidokaResponse::Halt { .. } => {
                self.guard_ok = false;
                self.playing = false;
                false
            }
        }
    }

    /// Advance physics by up to `speed_substeps` fixed-`dt` Yoshida steps,
    /// stopping early if `elapsed_ms_fn()` reaches `frame_budget_ms` or if
    /// the Jidoka guard pauses/halts the simulation.
    ///
    /// Returns the number of substeps actually executed.
    pub fn advance_frame<F>(&mut self, mut elapsed_ms_fn: F) -> u32
    where
        F: FnMut() -> f64,
    {
        if !self.playing || !self.guard_ok || !self.context_state.is_active() {
            return 0;
        }

        let dt = OrbitTime::from_seconds(self.fixed_dt_seconds);
        let mut executed = 0_u32;

        for _ in 0..self.speed_substeps {
            if !self.step_once(dt) {
                break;
            }
            executed += 1;

            // Cap substeps near the 4 ms per-frame physics budget.
            let elapsed = elapsed_ms_fn();
            if elapsed.is_finite() && elapsed >= self.frame_budget_ms {
                break;
            }
        }

        if executed > 0 {
            for (body, ring) in self.state.bodies.iter().zip(self.trails.iter_mut()) {
                ring.push(body.position.as_meters());
            }
            if self.preset == Preset::EarthMoon {
                let (x, y, z) = self.state.bodies[1].position.as_meters();
                self.camera.target_au = [x / AU, y / AU, z / AU];
            }
            self.dirty = true;
        }

        executed
    }

    /// Whether a WebGL2 frame should be drawn on this animation tick.
    ///
    /// Under `prefers-reduced-motion`, returns `true` for the very first frame
    /// (`frames_rendered == 0`) and whenever the user interacts (`dirty == true`),
    /// avoiding continuous GPU work while paused.
    #[must_use]
    pub const fn should_render_frame(&self) -> bool {
        self.context_state.is_active() && (self.playing || self.dirty || self.frames_rendered == 0)
    }

    /// Record that a frame has been drawn and clear the dirty flag.
    pub const fn mark_frame_rendered(&mut self) {
        self.frames_rendered = self.frames_rendered.saturating_add(1);
        self.dirty = false;
    }

    /// Total number of frames rendered so far.
    #[must_use]
    pub const fn frames_rendered(&self) -> u64 {
        self.frames_rendered
    }

    /// 2 Hz (`500ms`) DOM readout throttle check.
    ///
    /// Returns `true` on the first call or whenever at least `readout_interval_ms`
    /// has elapsed since the previous readout update.
    pub fn should_update_readout(&mut self, now_ms: f64) -> bool {
        if !now_ms.is_finite() {
            return false;
        }
        match self.last_readout_ms {
            None => {
                self.last_readout_ms = Some(now_ms);
                true
            }
            Some(prev) if (now_ms - prev) >= self.readout_interval_ms => {
                self.last_readout_ms = Some(now_ms);
                true
            }
            Some(_) => false,
        }
    }

    // -----------------------------------------------------------------------
    // Scalar telemetry getters (zero JSON serialization on the hot path)
    // -----------------------------------------------------------------------

    /// Relative mechanical energy drift `|E(t) - E(0)| / |E(0)|`.
    #[must_use]
    pub fn energy_drift(&self) -> f64 {
        let denom = self.initial_energy.abs();
        if denom <= f64::EPSILON {
            return 0.0;
        }
        (self.state.total_energy() - self.initial_energy).abs() / denom
    }

    /// Relative angular momentum magnitude drift `||L(t)| - |L(0)|| / |L(0)|`.
    #[must_use]
    pub fn angular_momentum_drift(&self) -> f64 {
        let denom = self.initial_angular_momentum.abs();
        if denom <= f64::EPSILON {
            return 0.0;
        }
        (self.state.angular_momentum_magnitude() - self.initial_angular_momentum).abs() / denom
    }

    /// Whether the Jidoka runtime guard is currently healthy.
    #[must_use]
    pub const fn guard_ok(&self) -> bool {
        self.guard_ok
    }

    /// Governing Equation Model Card ID for the active preset.
    #[must_use]
    pub const fn emc_id(&self) -> &'static str {
        self.preset.emc_id()
    }

    /// Equation Model Card ID for the Yoshida 4th-order symplectic integrator.
    #[must_use]
    pub const fn integrator_emc_id(&self) -> &'static str {
        EMC_YOSHIDA_SYMPLECTIC_4TH
    }

    /// Elapsed simulated time in Earth days.
    #[must_use]
    pub const fn sim_time_days(&self) -> f64 {
        self.sim_time_seconds / 86_400.0
    }

    /// Number of celestial bodies in the active preset.
    #[must_use]
    pub const fn body_count(&self) -> usize {
        self.state.bodies.len()
    }

    // -----------------------------------------------------------------------
    // Camera-relative f64 -> f32 GPU upload builders
    // -----------------------------------------------------------------------

    /// Compute the camera-relative `projection * view` matrix (`[f32; 16]`)
    /// for the given viewport aspect ratio (`width / height`).
    #[must_use]
    pub fn camera_relative_vp_matrix(&self, aspect: f32) -> [f32; 16] {
        let proj = self.camera.projection_matrix(aspect);
        let view = self.camera.view_matrix_camera_relative();
        proj.mul_mat4(&view).to_array()
    }

    /// Camera-relative AU position of body 0 (the central Sun) as `[f32; 3]`,
    /// used as the point-light source in `SPHERE_FRAGMENT_SHADER`.
    #[must_use]
    pub fn sun_camera_relative_f32(&self) -> [f32; 3] {
        self.state.bodies.first().map_or([0.0, 0.0, 0.0], |sun| {
            self.camera.au_camera_relative_f32(sun.position.as_meters())
        })
    }

    /// Pack per-body instanced sphere data (`body_count * 8` floats):
    /// `[rel_x, rel_y, rel_z, radius_au, r, g, b, emissive]`.
    ///
    /// World positions in meters (`f64`) are converted to AU and camera-relative
    /// offsets subtracted in `f64` before casting to `f32`.
    #[must_use]
    pub fn build_instance_data(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.state.bodies.len() * INSTANCE_FLOATS);
        for (i, body) in self.state.bodies.iter().enumerate() {
            let rel = self
                .camera
                .au_camera_relative_f32(body.position.as_meters());
            let vis = self.preset.body_visual(i);
            out.extend_from_slice(&[
                rel[0],
                rel[1],
                rel[2],
                vis.radius_au,
                vis.color[0],
                vis.color[1],
                vis.color[2],
                vis.emissive,
            ]);
        }
        out
    }

    /// Build camera-facing triangle-strip trail ribbons for all orbiting bodies
    /// whose `trail_half_width_au > 0.0`.
    #[must_use]
    pub fn build_trail_meshes(&self) -> Vec<TrailMesh> {
        let eye = self.camera.eye_position_au();
        let target = self.camera.target_au;
        let cam_fwd = [
            (target[0] - eye[0]) as f32,
            (target[1] - eye[1]) as f32,
            (target[2] - eye[2]) as f32,
        ];

        let mut meshes = Vec::with_capacity(self.trails.len());
        let mut rel_points = Vec::with_capacity(DEFAULT_TRAIL_CAPACITY);

        for (i, ring) in self.trails.iter().enumerate() {
            let vis = self.preset.body_visual(i);
            if vis.trail_half_width_au <= 0.0 || ring.len() < 2 {
                continue;
            }
            rel_points.clear();
            for pos_m in ring.iter_oldest_to_newest() {
                rel_points.push(self.camera.au_camera_relative_f32(pos_m));
            }
            let mesh = build_trail_ribbon(&rel_points, vis.color, vis.trail_half_width_au, cam_fwd);
            if mesh.is_drawable() {
                meshes.push(mesh);
            }
        }
        meshes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preset_parsing_and_emc_ids() {
        assert_eq!(Preset::from_name("earth_sun"), Some(Preset::EarthSun));
        assert_eq!(
            Preset::from_name("inner_planets"),
            Some(Preset::InnerPlanets)
        );
        assert_eq!(Preset::from_name("lagrange"), Some(Preset::Lagrange));
        assert_eq!(Preset::from_name("unknown"), None);

        assert_eq!(Preset::EarthSun.emc_id(), "physics/kepler_two_body");
        assert_eq!(
            Preset::InnerPlanets.emc_id(),
            "physics/n_body_gravitational"
        );
        assert_eq!(Preset::Lagrange.emc_id(), "physics/restricted_three_body");
    }

    #[test]
    fn capped_dpr_clamps_to_one_through_two() {
        assert_eq!(capped_dpr(1.0), 1.0);
        assert_eq!(capped_dpr(1.5), 1.5);
        assert_eq!(capped_dpr(2.0), 2.0);
        assert_eq!(capped_dpr(3.0), 2.0);
        assert_eq!(capped_dpr(0.5), 1.0);
        assert_eq!(capped_dpr(0.0), 1.0);
        assert_eq!(capped_dpr(-2.0), 1.0);
        assert_eq!(capped_dpr(f64::NAN), 1.0);
        assert_eq!(capped_dpr(f64::INFINITY), 1.0);
    }

    #[test]
    fn reduced_motion_draws_one_frame_and_starts_paused() {
        let mut ctrl = OrbitWebController::new(Preset::EarthSun, true);
        ctrl.on_gl_ready();

        assert!(!ctrl.is_playing());
        assert!(ctrl.is_reduced_motion());
        assert!(ctrl.should_render_frame());

        // Advance does nothing while paused.
        assert_eq!(ctrl.advance_frame(|| 0.0), 0);

        // After rendering 1 frame, it stops requesting frames until user interacts.
        ctrl.mark_frame_rendered();
        assert_eq!(ctrl.frames_rendered(), 1);
        assert!(!ctrl.should_render_frame());

        // Camera orbit marks dirty for a single interactive redraw.
        ctrl.orbit_camera(0.1, 0.05);
        assert!(ctrl.should_render_frame());
        ctrl.mark_frame_rendered();
        assert!(!ctrl.should_render_frame());
    }

    #[test]
    fn advance_frame_respects_four_ms_budget_and_conservation() {
        let mut ctrl = OrbitWebController::new(Preset::EarthSun, false);
        ctrl.on_gl_ready();
        ctrl.set_speed_substeps(20);

        // Simulate 1.5 ms per substep: should stop after 3 steps (4.5 ms >= 4.0 ms).
        let mut calls = 0_u32;
        let ran = ctrl.advance_frame(|| {
            calls += 1;
            f64::from(calls) * 1.5
        });
        assert_eq!(ran, 3);
        assert!(ctrl.guard_ok());
        assert!(ctrl.energy_drift() < 1e-9);
        assert!(ctrl.angular_momentum_drift() < 1e-9);
        assert!(ctrl.sim_time_days() > 0.0);
    }

    #[test]
    fn readout_throttle_enforces_2hz_500ms_interval() {
        let mut ctrl = OrbitWebController::new(Preset::InnerPlanets, false);
        assert!(ctrl.should_update_readout(100.0));
        assert!(!ctrl.should_update_readout(300.0));
        assert!(!ctrl.should_update_readout(599.9));
        assert!(ctrl.should_update_readout(600.0));
        assert!(!ctrl.should_update_readout(900.0));
        assert!(ctrl.should_update_readout(1100.0));
        assert!(!ctrl.should_update_readout(f64::NAN));
    }

    #[test]
    fn context_loss_restore_and_timeout_state_machine() {
        let mut ctrl = OrbitWebController::new(Preset::Lagrange, false);
        assert_eq!(ctrl.context_state(), ContextState::Uninitialized);
        assert!(ctrl.context_state().show_poster());

        ctrl.on_gl_ready();
        assert_eq!(ctrl.context_state(), ContextState::Active);
        assert!(!ctrl.context_state().show_poster());
        assert!(ctrl.is_playing());

        // Context lost pauses simulation.
        ctrl.on_context_lost(1000.0);
        assert!(!ctrl.is_playing());
        assert!(!ctrl.check_restore_timeout(3000.0));

        // Context restored resumes playback.
        ctrl.on_context_restored();
        assert_eq!(ctrl.context_state(), ContextState::Active);
        assert!(ctrl.is_playing());

        // Second context loss that exceeds 5000ms timeout falls back to poster.
        ctrl.on_context_lost(2000.0);
        assert!(ctrl.check_restore_timeout(7000.0));
        assert_eq!(ctrl.context_state(), ContextState::FallbackPoster);
        assert!(ctrl.context_state().show_poster());
        assert!(!ctrl.is_playing());
    }

    #[test]
    fn instance_data_and_trails_build_cleanly_for_all_presets() {
        for preset in [Preset::EarthSun, Preset::InnerPlanets, Preset::Lagrange] {
            let mut ctrl = OrbitWebController::new(preset, false);
            ctrl.on_gl_ready();
            // Run a few frames so trails accumulate at least 2 points.
            for _ in 0..4 {
                let ran = ctrl.advance_frame(|| 0.1);
                assert!(ran > 0);
            }

            let instances = ctrl.build_instance_data();
            assert_eq!(instances.len(), ctrl.body_count() * INSTANCE_FLOATS);
            assert!(instances.iter().all(|v| v.is_finite()));

            let trails = ctrl.build_trail_meshes();
            assert_eq!(trails.len(), ctrl.body_count() - 1);
            for trail in &trails {
                assert!(trail.is_drawable());
                assert!(trail.vertices.iter().all(|v| v.is_finite()));
            }

            let vp = ctrl.camera_relative_vp_matrix(16.0 / 9.0);
            assert!(vp.iter().all(|v| v.is_finite()));
            assert_eq!(ctrl.emc_id(), preset.emc_id());
            assert_eq!(ctrl.integrator_emc_id(), "physics/yoshida_symplectic_4th");
        }
    }

    #[test]
    fn reset_and_preset_switch_reinitialize_cleanly() {
        let mut ctrl = OrbitWebController::new(Preset::EarthSun, false);
        ctrl.on_gl_ready();
        ctrl.advance_frame(|| 0.0);
        assert!(ctrl.sim_time_days() > 0.0);

        ctrl.reset();
        assert_eq!(ctrl.sim_time_days(), 0.0);
        assert_eq!(ctrl.energy_drift(), 0.0);

        ctrl.set_preset(Preset::InnerPlanets);
        assert_eq!(ctrl.preset(), Preset::InnerPlanets);
        assert_eq!(ctrl.body_count(), 5);
        assert_eq!(ctrl.emc_id(), "physics/n_body_gravitational");
    }

    #[test]
    fn preset_as_str_roundtrips_with_from_name() {
        for preset in [Preset::EarthSun, Preset::InnerPlanets, Preset::Lagrange] {
            assert_eq!(Preset::from_name(preset.as_str()), Some(preset));
        }
    }

    #[test]
    fn play_pause_toggle_and_reduced_motion_controls() {
        let mut ctrl = OrbitWebController::new(Preset::EarthSun, false);
        ctrl.on_gl_ready();
        assert!(ctrl.is_playing());

        ctrl.pause();
        assert!(!ctrl.is_playing());

        assert!(ctrl.toggle_play());
        assert!(ctrl.is_playing());
        assert!(!ctrl.toggle_play());
        assert!(!ctrl.is_playing());

        ctrl.play();
        assert!(ctrl.is_playing());

        ctrl.set_reduced_motion(true);
        assert!(ctrl.is_reduced_motion());
        assert!(!ctrl.is_playing());

        ctrl.set_reduced_motion(false);
        assert!(!ctrl.is_reduced_motion());
    }

    #[test]
    fn camera_zoom_sun_pos_and_frame_budget_clamp() {
        let mut ctrl = OrbitWebController::new(Preset::EarthSun, false);
        ctrl.on_gl_ready();

        let d0 = ctrl.camera().distance_au;
        ctrl.zoom_camera(0.5);
        assert!(ctrl.camera().distance_au < d0);

        let sun_rel = ctrl.sun_camera_relative_f32();
        assert!(sun_rel.iter().all(|v| v.is_finite()));

        ctrl.set_frame_budget_ms(0.5);
        ctrl.set_speed_substeps(10);
        let ran = ctrl.advance_frame(|| 0.6);
        assert_eq!(ran, 1);

        // Non-finite budget is ignored.
        ctrl.set_frame_budget_ms(f64::NAN);
        assert_eq!(ctrl.speed_substeps(), 10);
    }

    #[test]
    fn play_and_reset_blocked_under_context_lost_and_fallback_poster() {
        // FallbackPoster via on_gl_unavailable blocks play() and reset().
        let mut ctrl = OrbitWebController::new(Preset::EarthSun, false);
        ctrl.on_gl_unavailable();
        assert_eq!(ctrl.context_state(), ContextState::FallbackPoster);
        assert!(!ctrl.is_playing());

        ctrl.play();
        assert!(!ctrl.is_playing());

        ctrl.reset();
        assert!(!ctrl.is_playing());
        assert_eq!(ctrl.context_state(), ContextState::FallbackPoster);

        // ContextLost blocks play() and reset() keeps playing == false while updating was_playing.
        let mut ctrl2 = OrbitWebController::new(Preset::Lagrange, false);
        ctrl2.on_gl_ready();
        ctrl2.pause();
        ctrl2.on_context_lost(500.0);
        assert!(!ctrl2.is_playing());

        ctrl2.play();
        assert!(!ctrl2.is_playing());

        // Reset while ContextLost updates was_playing = !reduced_motion (true), keeps playing = false.
        ctrl2.reset();
        assert!(!ctrl2.is_playing());
        assert_eq!(
            ctrl2.context_state(),
            ContextState::ContextLost {
                lost_at_ms: 500.0,
                was_playing: true,
            }
        );

        // Restoring context resumes playback because reset updated was_playing to true.
        ctrl2.on_context_restored();
        assert_eq!(ctrl2.context_state(), ContextState::Active);
        assert!(ctrl2.is_playing());

        // Restoring when already Active sets playing to false (no ContextLost state).
        ctrl2.on_context_restored();
        assert_eq!(ctrl2.context_state(), ContextState::Active);
        assert!(!ctrl2.is_playing());
    }

    #[test]
    fn preset_button_selector_excludes_canvas() {
        assert_eq!(PRESET_BUTTON_SELECTOR, "[data-sim-preset]:not(canvas)");
        assert!(PRESET_BUTTON_SELECTOR.contains(":not(canvas)"));
        assert_eq!(PRESET_SELECT_SELECTOR, "[data-sim-action=\"preset\"]");
        assert_eq!(SPEED_SELECT_SELECTOR, "[data-sim-action=\"speed\"]");
    }

    #[test]
    fn initial_preset_resolution_and_select_sync_value() {
        assert_eq!(resolve_initial_preset(None), Preset::EarthSun);
        assert_eq!(resolve_initial_preset(Some("")), Preset::EarthSun);
        assert_eq!(resolve_initial_preset(Some("unknown")), Preset::EarthSun);
        assert_eq!(
            resolve_initial_preset(Some("inner_planets")),
            Preset::InnerPlanets
        );
        assert_eq!(
            resolve_initial_preset(Some("inner-planets")),
            Preset::InnerPlanets
        );
        assert_eq!(resolve_initial_preset(Some("earth-sun")), Preset::EarthSun);
        assert_eq!(resolve_initial_preset(Some("lagrange")), Preset::Lagrange);
        assert_eq!(
            resolve_initial_preset(Some("lagrange-l4")),
            Preset::Lagrange
        );

        for preset in [Preset::EarthSun, Preset::InnerPlanets, Preset::Lagrange] {
            let val = preset_select_value(preset);
            assert_eq!(val, preset.as_str());
            assert_eq!(Preset::from_name(val), Some(preset));
        }
    }
}
