//! Physics builders and visual palettes for the extended 3D orbital presets
//! (`HalleyComet`).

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

/// Visual styling for the extended presets.
#[must_use]
pub const fn extended_body_visual(preset: Preset, index: usize) -> Option<BodyVisual> {
    match (preset, index) {
        (Preset::HalleyComet, 1) => Some(BodyVisual {
            radius_au: 0.044,
            color: [0.25, 0.62, 0.98],
            emissive: 0.15,
            trail_half_width_au: 0.008,
        }),
        (Preset::HalleyComet, 2) => Some(BodyVisual {
            // Eccentric icy comet
            radius_au: 0.034,
            color: [0.55, 0.92, 1.0],
            emissive: 0.5,
            trail_half_width_au: 0.010,
        }),
        _ => None,
    }
}
