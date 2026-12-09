//! Physics builders and visual palettes for the extended 3D orbital presets
//! (`Hohmann`, `HalleyComet`, `BinaryStar`, `EarthMoon`, `TrojanSwarm`).

use std::f64::consts::PI;

use simular::orbit::physics::{NBodyState, OrbitBody};
use simular::orbit::units::{OrbitMass, Position3D, Velocity3D, AU, EARTH_MASS, G, SOLAR_MASS};

use crate::controller::{BodyVisual, Preset};

/// Softening length (m) for extended presets (1000 km — negligible at AU scales).
const EXTENDED_SOFTENING_M: f64 = 1e6;

/// Shift all body positions and velocities into the zero-momentum barycentric
/// frame so the system center of mass stays pinned at `(0, 0, 0)` with zero
/// secular camera drift.
fn center_barycenter(bodies: &mut [OrbitBody]) {
    let mut total_mass = 0.0_f64;
    let (mut rx, mut ry, mut rz) = (0.0_f64, 0.0_f64, 0.0_f64);
    let (mut vx, mut vy, mut vz) = (0.0_f64, 0.0_f64, 0.0_f64);

    for body in bodies.iter() {
        let m = body.mass.as_kg();
        let (px, py, pz) = body.position.as_meters();
        let (bvx, bvy, bvz) = body.velocity.as_mps();
        total_mass += m;
        rx += m * px;
        ry += m * py;
        rz += m * pz;
        vx += m * bvx;
        vy += m * bvy;
        vz += m * bvz;
    }

    if total_mass <= 0.0 || !total_mass.is_finite() {
        return;
    }

    let inv_m = 1.0 / total_mass;
    let pos_cm = [rx * inv_m, ry * inv_m, rz * inv_m];
    let vel_cm = [vx * inv_m, vy * inv_m, vz * inv_m];

    for body in bodies.iter_mut() {
        let (px, py, pz) = body.position.as_meters();
        let (bvx, bvy, bvz) = body.velocity.as_mps();
        body.position = Position3D::from_meters(px - pos_cm[0], py - pos_cm[1], pz - pos_cm[2]);
        body.velocity = Velocity3D::from_mps(bvx - vel_cm[0], bvy - vel_cm[1], bvz - vel_cm[2]);
    }
}

/// Sun + Earth (1.0 AU) + phase-aligned Mars (1.524 AU) + Hohmann transfer spacecraft.
#[must_use]
pub fn build_hohmann_state() -> NBodyState {
    let mu = G * SOLAR_MASS;
    let r1 = AU;
    let r2 = 1.524 * AU;
    let a_transfer = 0.5 * (r1 + r2);

    let v_earth = (mu / r1).sqrt();
    let v_mars = (mu / r2).sqrt();

    // Exact Hohmann transfer arrival phase angle for Mars.
    let t_transfer = PI * (a_transfer.powi(3) / mu).sqrt();
    let omega_mars = (mu / r2.powi(3)).sqrt();
    let mars_phase = PI - omega_mars * t_transfer;

    // Start spacecraft at 0.12 rad ahead of Earth (well outside Earth's visual
    // sphere and Hill sphere) with a 3 deg inclination so multi-year synodic
    // passages never trigger close Earth encounters.
    let sc_angle = 0.12_f64;
    let sc_inc = 3.0_f64.to_radians();
    let v_peri = (mu * (2.0 / r1 - 1.0 / a_transfer)).sqrt();
    let v_xy = v_peri * sc_inc.cos();

    let mut bodies = vec![
        OrbitBody::new(
            OrbitMass::from_kg(SOLAR_MASS),
            Position3D::zero(),
            Velocity3D::zero(),
        ),
        OrbitBody::new(
            OrbitMass::from_kg(EARTH_MASS),
            Position3D::from_meters(r1, 0.0, 0.0),
            Velocity3D::from_mps(0.0, v_earth, 0.0),
        ),
        OrbitBody::new(
            OrbitMass::from_kg(0.107 * EARTH_MASS),
            Position3D::from_meters(r2 * mars_phase.cos(), r2 * mars_phase.sin(), 0.0),
            Velocity3D::from_mps(-v_mars * mars_phase.sin(), v_mars * mars_phase.cos(), 0.0),
        ),
        OrbitBody::new(
            OrbitMass::from_kg(1_000.0),
            Position3D::from_meters(r1 * sc_angle.cos(), r1 * sc_angle.sin(), 0.0),
            Velocity3D::from_mps(
                -v_xy * sc_angle.sin(),
                v_xy * sc_angle.cos(),
                v_peri * sc_inc.sin(),
            ),
        ),
    ];

    center_barycenter(&mut bodies);
    NBodyState::new(bodies, EXTENDED_SOFTENING_M)
}

/// Sun + Earth reference orbit (1.0 AU) + Halley-class eccentric comet
/// (`a = 1.8 AU`, `e = 0.72`, 18 deg 3D inclination).
#[must_use]
pub fn build_halley_comet_state() -> NBodyState {
    let mu = G * SOLAR_MASS;
    let v_earth = (mu / AU).sqrt();

    let a = 1.8 * AU;
    let ecc = 0.72_f64;
    let r_peri = a * (1.0 - ecc);
    let v_peri = (mu * (1.0 + ecc) / (a * (1.0 - ecc))).sqrt();
    let inc = 18.0_f64.to_radians();

    let mut bodies = vec![
        OrbitBody::new(
            OrbitMass::from_kg(SOLAR_MASS),
            Position3D::zero(),
            Velocity3D::zero(),
        ),
        OrbitBody::new(
            OrbitMass::from_kg(EARTH_MASS),
            Position3D::from_meters(AU, 0.0, 0.0),
            Velocity3D::from_mps(0.0, v_earth, 0.0),
        ),
        OrbitBody::new(
            OrbitMass::from_kg(1e14),
            Position3D::from_meters(-r_peri, 0.0, 0.0),
            Velocity3D::from_mps(0.0, -v_peri * inc.cos(), v_peri * inc.sin()),
        ),
    ];

    center_barycenter(&mut bodies);
    NBodyState::new(bodies, EXTENDED_SOFTENING_M)
}

/// Equal-mass binary stars (`0.5 M_sun` each at `+-0.35 AU`) + circumbinary
/// planet at `2.1 AU` (Holman-Wiegert stable, safely outside `a_crit ~ 1.67 AU`).
#[must_use]
pub fn build_binary_star_state() -> NBodyState {
    let star_mass = 0.5 * SOLAR_MASS;
    let r_bin = 0.35 * AU;
    // Exact circular binary orbital speed: v = sqrt(G * M_star / (4 * r_bin)).
    let v_bin = (G * star_mass / (4.0 * r_bin)).sqrt();

    let r_planet = 2.1 * AU;
    let v_planet = (G * (2.0 * star_mass) / r_planet).sqrt();

    let mut bodies = vec![
        OrbitBody::new(
            OrbitMass::from_kg(star_mass),
            Position3D::from_meters(-r_bin, 0.0, 0.0),
            Velocity3D::from_mps(0.0, -v_bin, 0.0),
        ),
        OrbitBody::new(
            OrbitMass::from_kg(star_mass),
            Position3D::from_meters(r_bin, 0.0, 0.0),
            Velocity3D::from_mps(0.0, v_bin, 0.0),
        ),
        OrbitBody::new(
            OrbitMass::from_kg(EARTH_MASS),
            Position3D::from_meters(0.0, r_planet, 0.0),
            Velocity3D::from_mps(-v_planet, 0.0, 0.0),
        ),
    ];

    center_barycenter(&mut bodies);
    NBodyState::new(bodies, EXTENDED_SOFTENING_M)
}

/// Sun + planet at `1.0 AU` + visually resolved Moon (`0.055 AU` at `0.396 R_Hill < 0.4895`)
/// with exact two-body relative lunar velocity.
#[must_use]
pub fn build_earth_moon_state() -> NBodyState {
    // 0.008 M_sun primary gives r_Hill ~ 0.139 AU, so r_moon = 0.055 AU sits
    // at 0.396 * r_Hill (< 0.4895 prograde Hill stability boundary) with zero
    // visual overlap (0.026 + 0.012 = 0.038 AU < 0.055 AU).
    let m_primary = 0.008 * SOLAR_MASS;
    let m_moon = 1e-4 * m_primary;
    let r_orbit = AU;
    let r_moon = 0.055 * AU;

    let v_helio = (G * (SOLAR_MASS + m_primary + m_moon) / r_orbit).sqrt();
    let v_moon_rel = (G * (m_primary + m_moon) / r_moon).sqrt();
    let frac_moon = m_moon / (m_primary + m_moon);

    let mut bodies = vec![
        OrbitBody::new(
            OrbitMass::from_kg(SOLAR_MASS),
            Position3D::zero(),
            Velocity3D::zero(),
        ),
        OrbitBody::new(
            OrbitMass::from_kg(m_primary),
            Position3D::from_meters(r_orbit - r_moon * frac_moon, 0.0, 0.0),
            Velocity3D::from_mps(0.0, v_helio - v_moon_rel * frac_moon, 0.0),
        ),
        OrbitBody::new(
            OrbitMass::from_kg(m_moon),
            Position3D::from_meters(r_orbit + r_moon * (1.0 - frac_moon), 0.0, 0.0),
            Velocity3D::from_mps(0.0, v_helio + v_moon_rel * (1.0 - frac_moon), 0.0),
        ),
    ];

    center_barycenter(&mut bodies);
    NBodyState::new(bodies, EXTENDED_SOFTENING_M)
}

/// Sun + Jupiter-like giant (`r = 1.6 AU`, `m = 1e-3 M_sun`) + 4 Trojan test
/// bodies clustered around both L4 (`+60 deg`) and L5 (`-60 deg`).
#[must_use]
pub fn build_trojan_swarm_state() -> NBodyState {
    let m_giant = 1e-3 * SOLAR_MASS;
    let r_giant = 1.6 * AU;
    let v_giant = (G * (SOLAR_MASS + m_giant) / r_giant).sqrt();

    let mut bodies = Vec::with_capacity(6);
    bodies.push(OrbitBody::new(
        OrbitMass::from_kg(SOLAR_MASS),
        Position3D::zero(),
        Velocity3D::zero(),
    ));
    bodies.push(OrbitBody::new(
        OrbitMass::from_kg(m_giant),
        Position3D::from_meters(r_giant, 0.0, 0.0),
        Velocity3D::from_mps(0.0, v_giant, 0.0),
    ));

    // Two bodies near L4 (+56 deg, +64 deg) and two near L5 (-56 deg, -64 deg).
    for deg in [56.0_f64, 64.0, -56.0, -64.0] {
        let theta = deg.to_radians();
        bodies.push(OrbitBody::new(
            OrbitMass::from_kg(1e15),
            Position3D::from_meters(r_giant * theta.cos(), r_giant * theta.sin(), 0.0),
            Velocity3D::from_mps(-v_giant * theta.sin(), v_giant * theta.cos(), 0.0),
        ));
    }

    center_barycenter(&mut bodies);
    NBodyState::new(bodies, EXTENDED_SOFTENING_M)
}

/// Visual styling for the 5 extended presets.
#[must_use]
pub const fn extended_body_visual(preset: Preset, index: usize) -> Option<BodyVisual> {
    match (preset, index) {
        (Preset::Hohmann | Preset::HalleyComet, 1) => Some(BodyVisual {
            radius_au: 0.044,
            color: [0.25, 0.62, 0.98],
            emissive: 0.15,
            trail_half_width_au: 0.008,
        }),
        (Preset::EarthMoon, 1) => Some(BodyVisual {
            // Planet scaled so 0.026 + 0.012 = 0.038 < 0.055 AU lunar separation.
            radius_au: 0.026,
            color: [0.25, 0.62, 0.98],
            emissive: 0.15,
            trail_half_width_au: 0.007,
        }),
        (Preset::Hohmann, 2) => Some(BodyVisual {
            // Mars
            radius_au: 0.038,
            color: [0.90, 0.42, 0.28],
            emissive: 0.15,
            trail_half_width_au: 0.007,
        }),
        (Preset::Hohmann, 3) => Some(BodyVisual {
            // Transfer spacecraft
            radius_au: 0.028,
            color: [0.98, 0.95, 0.35],
            emissive: 0.55,
            trail_half_width_au: 0.009,
        }),
        (Preset::HalleyComet, 2) => Some(BodyVisual {
            // Eccentric icy comet
            radius_au: 0.034,
            color: [0.55, 0.92, 1.0],
            emissive: 0.5,
            trail_half_width_au: 0.010,
        }),
        (Preset::BinaryStar, 0) => Some(BodyVisual {
            // Primary star A (with orbital trail)
            radius_au: 0.095,
            color: [1.0, 0.82, 0.35],
            emissive: 1.0,
            trail_half_width_au: 0.007,
        }),
        (Preset::BinaryStar, 1) => Some(BodyVisual {
            // Companion star B (warm blue-white)
            radius_au: 0.095,
            color: [0.72, 0.86, 1.0],
            emissive: 1.0,
            trail_half_width_au: 0.007,
        }),
        (Preset::BinaryStar, 2) => Some(BodyVisual {
            // Circumbinary planet
            radius_au: 0.044,
            color: [0.30, 0.82, 0.62],
            emissive: 0.15,
            trail_half_width_au: 0.008,
        }),
        (Preset::EarthMoon, 2) => Some(BodyVisual {
            // Moon (0.012 AU radius, zero overlap with 0.026 AU planet at 0.055 AU)
            radius_au: 0.012,
            color: [0.85, 0.86, 0.90],
            emissive: 0.25,
            trail_half_width_au: 0.004,
        }),
        (Preset::TrojanSwarm, 1) => Some(BodyVisual {
            // Jupiter-like giant
            radius_au: 0.068,
            color: [0.92, 0.68, 0.45],
            emissive: 0.15,
            trail_half_width_au: 0.008,
        }),
        (Preset::TrojanSwarm, 2 | 3) => Some(BodyVisual {
            // L4 Trojans (leading, emerald)
            radius_au: 0.026,
            color: [0.35, 0.95, 0.65],
            emissive: 0.35,
            trail_half_width_au: 0.005,
        }),
        (Preset::TrojanSwarm, 4 | 5) => Some(BodyVisual {
            // L5 Trojans (trailing, violet-cyan)
            radius_au: 0.026,
            color: [0.75, 0.58, 0.98],
            emissive: 0.35,
            trail_half_width_au: 0.005,
        }),
        _ => None,
    }
}
