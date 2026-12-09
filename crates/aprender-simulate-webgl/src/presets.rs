//! Physics builders and visual palettes for the extended 3D orbital presets
//! (`Hohmann`, `HalleyComet`, `BinaryStar`).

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

/// Visual styling for the extended presets.
#[must_use]
pub const fn extended_body_visual(preset: Preset, index: usize) -> Option<BodyVisual> {
    match (preset, index) {
        (Preset::Hohmann | Preset::HalleyComet, 1) => Some(BodyVisual {
            radius_au: 0.044,
            color: [0.25, 0.62, 0.98],
            emissive: 0.15,
            trail_half_width_au: 0.008,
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
        _ => None,
    }
}
