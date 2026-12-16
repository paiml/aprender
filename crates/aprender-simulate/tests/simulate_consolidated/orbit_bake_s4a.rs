//! SIMBAKE S4a (#8443): Orbit `Bakeable` opt-in (fixed-step Yoshida),
//! adaptive integrator refusal, byte-identical two-run bake & OPSD1 digest,
//! and F-9 AU-scale `f64` vs `f32` projection precision measurement.

use aprender_simbake::bake::{bake_sim, Bakeable};
use aprender_simbake::model::Rational;
use aprender_simbake::sim::{verify_s3_facts, DEFAULT_MAX_BYTES};
use aprender_simbake::{bake_digest, parse_sim_fcpxml};
use simular::orbit::bake::{OrbitBake, OrbitBakeError, OrbitBakeIntegrator};
use simular::orbit::camera3d::OrbitCamera3D;
use simular::orbit::physics::{AdaptiveIntegrator, YoshidaIntegrator};
use simular::orbit::scenarios::{
    HohmannConfig, KeplerConfig, LagrangeConfig, NBodyConfig, ScenarioType,
};
use simular::orbit::units::{OrbitTime, AU};

fn earth_sun(
    integrator: OrbitBakeIntegrator,
    dt: f64,
    seed: Option<u64>,
) -> Result<OrbitBake, OrbitBakeError> {
    OrbitBake::new(
        &ScenarioType::Kepler(KeplerConfig::earth_sun()),
        integrator,
        dt,
        seed,
    )
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn norm3(v: [f64; 3]) -> [f64; 3] {
    let l = dot3(v, v).sqrt();
    [v[0] / l, v[1] / l, v[2] / l]
}

/// F-9: pixel error `[cam_rel_f32, world_au_f32, raw_meters_f32]` vs pure-`f64` projection.
fn f9_projection_delta_px(
    cam: &OrbitCamera3D,
    m: (f64, f64, f64),
    vp: (u32, u32),
) -> Option<[f64; 3]> {
    let (eye, vw, vh) = (cam.eye_position_au(), f64::from(vp.0), f64::from(vp.1));
    let f = norm3([
        cam.target_au[0] - eye[0],
        cam.target_au[1] - eye[1],
        cam.target_au[2] - eye[2],
    ]);
    let s = norm3(cross3(f, [0.0, 1.0, 0.0]));
    let u = cross3(s, f);
    let rel = [m.0 / AU - eye[0], m.1 / AU - eye[1], m.2 / AU - eye[2]];
    let (w, g, asp) = (
        dot3(f, rel),
        1.0 / (f64::from(cam.fov_y_rad) * 0.5).tan(),
        vw / vh,
    );
    if !w.is_finite() || w <= 0.0 {
        return None;
    }
    let px = |nx: f64, ny: f64| ((nx + 1.0) * 0.5 * vw, (1.0 - ny) * 0.5 * vh);
    let p64 = px((g / asp) * dot3(s, rel) / w, g * dot3(u, rel) / w);
    let (vpm, a32) = (cam.view_projection_matrix(asp as f32), AU as f32);
    let err = |n: [f32; 3]| {
        let q = px(f64::from(n[0]), f64::from(n[1]));
        (p64.0 - q.0).hypot(p64.1 - q.1)
    };
    let mut out = [
        cam.project_point_ndc(m, asp as f32).map_or(0.0, err),
        0.0,
        0.0,
    ];
    let pts = [
        [(m.0 / AU) as f32, (m.1 / AU) as f32, (m.2 / AU) as f32],
        [m.0 as f32 / a32, m.1 as f32 / a32, m.2 as f32 / a32],
    ];
    for (i, [x, y, z]) in pts.into_iter().enumerate() {
        let c = vpm.mul_vec4([x, y, z, 1.0]);
        out[i + 1] = err([c[0] / c[3], c[1] / c[3], c[2] / c[3]]);
    }
    Some(out)
}

#[test]
fn s4a_adaptive_integrator_is_explicitly_refused_with_typed_error() {
    let err = earth_sun(OrbitBakeIntegrator::Adaptive, 3600.0, Some(42))
        .expect_err("adaptive integrator must be refused");
    assert_eq!(err, OrbitBakeError::AdaptiveIntegratorRefused);

    let adaptive = AdaptiveIntegrator::new(3600.0, 60.0, 7200.0, 0.01 * AU);
    let err2 = OrbitBake::refuse_adaptive(&adaptive).expect_err("AdaptiveIntegrator refused");
    assert_eq!(err2, OrbitBakeError::AdaptiveIntegratorRefused);

    for bad_dt in [0.0, -3600.0, f64::NAN, f64::INFINITY] {
        let err_dt = earth_sun(OrbitBakeIntegrator::YoshidaFixed, bad_dt, Some(42))
            .expect_err("invalid dt refused");
        assert!(matches!(err_dt, OrbitBakeError::InvalidTimestep { .. }));
    }
}

#[test]
fn s4a_two_orbit_bakes_are_byte_identical_with_identical_scene_digest() {
    let fps = Rational { num: 24, den: 1 };
    let proj = ("perspective", 45.0);
    let mut bake_a = earth_sun(OrbitBakeIntegrator::YoshidaFixed, 3600.0, Some(42)).expect("a");
    let mut bake_b = earth_sun(OrbitBakeIntegrator::YoshidaFixed, 3600.0, Some(42)).expect("b");

    let (_, xml_a, dig_a) = bake_sim(&mut bake_a, "orbit-earth-sun", fps, 60, 24, proj).expect("a");
    let (_, xml_b, dig_b) = bake_sim(&mut bake_b, "orbit-earth-sun", fps, 60, 24, proj).expect("b");

    assert_eq!(xml_a, xml_b, "R3: two orbit bakes must be byte-identical");
    assert_eq!(dig_a, dig_b, "OPSD1 scene digests must match");
    assert_eq!(dig_a.len(), 64);

    let parsed = parse_sim_fcpxml(&xml_a).expect("parse baked fcpxml");
    assert_eq!(bake_digest(&parsed).expect("recompute digest"), dig_a);

    let facts = verify_s3_facts(&xml_a, DEFAULT_MAX_BYTES).expect("s3 facts");
    assert!(facts.sb5_ok());
    assert!(facts.sb6_ok());
    assert_eq!(facts.entities, 2);
    eprintln!(
        "S4a Earth-Sun 60f (k=24, dt=3600s): fcpxml_bytes={}, opsd1={}",
        facts.file_bytes, dig_a
    );

    let mut nbody = OrbitBake::new(
        &ScenarioType::NBody(NBodyConfig::inner_solar_system()),
        OrbitBakeIntegrator::YoshidaFixed,
        3600.0,
        Some(42),
    )
    .expect("nbody yoshida");
    let (nbody_proj, nbody_xml, nbody_dig) =
        bake_sim(&mut nbody, "orbit-inner-solar", fps, 60, 24, proj).expect("nbody");
    assert_eq!(nbody_proj.entities.len(), 5);
    assert!(nbody_xml.len() <= DEFAULT_MAX_BYTES);
    eprintln!(
        "S4a Inner Solar System 60f (k=24, dt=3600s): fcpxml_bytes={}, opsd1={}",
        nbody_xml.len(),
        nbody_dig
    );

    let mut alt_seed = earth_sun(OrbitBakeIntegrator::YoshidaFixed, 3600.0, Some(99)).expect("alt");
    let (_, alt_xml, alt_dig) =
        bake_sim(&mut alt_seed, "orbit-earth-sun", fps, 60, 24, proj).expect("alt");
    assert_ne!(alt_xml, xml_a);
    assert_eq!(alt_dig, dig_a);

    let mut alt_kepler = KeplerConfig::earth_sun();
    alt_kepler.eccentricity = 0.2;
    let mut alt_orbit = OrbitBake::new(
        &ScenarioType::Kepler(alt_kepler),
        OrbitBakeIntegrator::YoshidaFixed,
        3600.0,
        Some(42),
    )
    .expect("alt orbit");
    let (_, _, alt_orbit_dig) =
        bake_sim(&mut alt_orbit, "orbit-earth-sun", fps, 60, 24, proj).expect("alt");
    assert_ne!(alt_orbit_dig, dig_a);
}

fn measure_orbit_f9(follow: bool, dist_au: f64) -> [f64; 3] {
    let mut state = KeplerConfig::earth_sun().build(1e6);
    let yoshida = YoshidaIntegrator::new();
    let dt = OrbitTime::from_seconds(3600.0);
    let mut cam = if follow {
        OrbitCamera3D::new([1.0, 0.0, 0.0], 0.4, 0.3, dist_au)
    } else {
        OrbitCamera3D::default()
    };
    let mut max_px = [0.0_f64; 3];
    for frame in 0..365 {
        if frame > 0 {
            for _ in 0..24 {
                yoshida.step(&mut state, dt).expect("yoshida step");
            }
        }
        let m = state.bodies[1].position.as_meters();
        if follow {
            cam.set_target_au([m.0 / AU, m.1 / AU, m.2 / AU]);
        }
        let d = f9_projection_delta_px(&cam, m, (1920, 1080)).expect("in front");
        for i in 0..3 {
            max_px[i] = max_px[i].max(d[i]);
        }
    }
    max_px
}

#[test]
fn s4a_f9_au_scale_f64_vs_f32_projection_difference_measured() {
    let default_px = measure_orbit_f9(false, 3.0);
    let closeup_px = measure_orbit_f9(true, 0.05);
    for v in default_px.into_iter().chain(closeup_px) {
        assert!(v.is_finite());
    }
    // Tight numeric bounds on cam_rel, world_au, and raw_m projection deltas (1920x1080).
    assert!(default_px[0] < 1e-3, "default cam_rel={}", default_px[0]);
    assert!(default_px[1] < 1e-3, "default world_au={}", default_px[1]);
    assert!(default_px[2] < 1e-3, "default raw_m={}", default_px[2]);
    assert!((default_px[1] - default_px[2]).abs() < 1e-4);

    assert!(closeup_px[0] < 1e-4, "closeup cam_rel={}", closeup_px[0]);
    assert!(closeup_px[1] < 1e-2, "closeup world_au={}", closeup_px[1]);
    assert!(closeup_px[2] < 1e-2, "closeup raw_m={}", closeup_px[2]);
    assert!(
        closeup_px[0] < closeup_px[1],
        "cam_rel ({}) must beat world_au ({}) in close-up",
        closeup_px[0],
        closeup_px[1]
    );
    assert!((closeup_px[1] - closeup_px[2]).abs() < 5e-3);
    assert_eq!(default_px, measure_orbit_f9(false, 3.0));
    eprintln!(
        "F-9 AU-scale f64 vs f32 (1920x1080, 365 frames): default(cam_rel={:.6e} px, world_au={:.6e} px, raw_m={:.6e} px); closeup_0.05AU(cam_rel={:.6e} px, world_au={:.6e} px, raw_m={:.6e} px)",
        default_px[0], default_px[1], default_px[2],
        closeup_px[0], closeup_px[1], closeup_px[2],
    );
}

#[test]
fn s4a_orbit_bake_supports_hohmann_lagrange_and_none_seed() {
    let fps = Rational { num: 24, den: 1 };
    let proj = ("perspective", 45.0);

    let mut hohmann = OrbitBake::new(
        &ScenarioType::Hohmann(HohmannConfig::earth_to_mars()),
        OrbitBakeIntegrator::YoshidaFixed,
        3600.0,
        None,
    )
    .expect("hohmann");
    assert_eq!(hohmann.identity()[3], "none");
    let (h_proj, h_xml, h_dig) =
        bake_sim(&mut hohmann, "orbit-hohmann", fps, 10, 4, proj).expect("bake hohmann");
    assert_eq!(h_proj.entities.len(), 2);
    assert_eq!(
        bake_digest(&parse_sim_fcpxml(&h_xml).expect("parse hohmann")).expect("digest"),
        h_dig
    );

    let mut lagrange = OrbitBake::new(
        &ScenarioType::Lagrange(LagrangeConfig::sun_earth_l2()),
        OrbitBakeIntegrator::YoshidaFixed,
        3600.0,
        Some(7),
    )
    .expect("lagrange");
    assert_eq!(lagrange.identity()[3], "7");
    let (l_proj, l_xml, l_dig) =
        bake_sim(&mut lagrange, "orbit-lagrange", fps, 10, 4, proj).expect("bake lagrange");
    assert_eq!(l_proj.entities.len(), 3);
    assert_eq!(
        bake_digest(&parse_sim_fcpxml(&l_xml).expect("parse lagrange")).expect("digest"),
        l_dig
    );
}

#[test]
fn s4a_orbit_bake_propagates_step_failure_as_r6() {
    let bad_kepler = KeplerConfig {
        central_mass: f64::NAN,
        ..KeplerConfig::earth_sun()
    };
    let mut bake = OrbitBake::new(
        &ScenarioType::Kepler(bad_kepler),
        OrbitBakeIntegrator::YoshidaFixed,
        3600.0,
        Some(1),
    )
    .expect("dt is valid so constructor succeeds");
    let err = bake_sim(
        &mut bake,
        "orbit-nan",
        Rational { num: 24, den: 1 },
        3,
        1,
        ("perspective", 45.0),
    )
    .expect_err("NonFiniteValue step failure must refuse with R6");
    assert_eq!(err.rule, "R6");
}
