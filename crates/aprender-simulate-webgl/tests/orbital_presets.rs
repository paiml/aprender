use aprender_simulate_webgl::{
    build_e2e_html, preset_select_value, resolve_initial_preset, OrbitWebController, Preset,
    INSTANCE_FLOATS,
};

const ALL_PRESETS: [Preset; 8] = [
    Preset::EarthSun,
    Preset::InnerPlanets,
    Preset::Lagrange,
    Preset::Hohmann,
    Preset::HalleyComet,
    Preset::BinaryStar,
    Preset::EarthMoon,
    Preset::TrojanSwarm,
];

#[test]
fn all_eight_presets_parse_and_roundtrip() {
    let aliases = [
        ("hohmann", Preset::Hohmann),
        ("hohmann-transfer", Preset::Hohmann),
        ("hohmann_transfer", Preset::Hohmann),
        ("halley_comet", Preset::HalleyComet),
        ("halley-comet", Preset::HalleyComet),
        ("halley", Preset::HalleyComet),
        ("binary_star", Preset::BinaryStar),
        ("binary-star", Preset::BinaryStar),
        ("earth_moon", Preset::EarthMoon),
        ("earth-moon", Preset::EarthMoon),
        ("trojan_swarm", Preset::TrojanSwarm),
        ("trojan-swarm", Preset::TrojanSwarm),
        ("trojans", Preset::TrojanSwarm),
    ];
    for (name, expected) in aliases {
        assert_eq!(Preset::from_name(name), Some(expected), "alias {name}");
        assert_eq!(resolve_initial_preset(Some(name)), expected);
    }
    for preset in ALL_PRESETS {
        let s = preset.as_str();
        assert_eq!(Preset::from_name(s), Some(preset));
        assert_eq!(preset_select_value(preset), s);
        let html = build_e2e_html("sim_boot.js", preset).expect("valid e2e html");
        assert!(html.contains(&format!("data-sim-preset=\"{s}\"")));
        assert!(html.contains(&format!("value=\"{s}\"")));
    }
}

#[test]
fn preset_body_counts_and_orbital_geometry() {
    let check_count = |p: Preset, expected: usize| {
        let ctrl = OrbitWebController::new(p, false);
        assert_eq!(ctrl.body_count(), expected, "{p:?}");
    };
    check_count(Preset::Hohmann, 4);
    check_count(Preset::HalleyComet, 3);
    check_count(Preset::BinaryStar, 3);
    check_count(Preset::EarthMoon, 3);
    check_count(Preset::TrojanSwarm, 8);

    // Halley comet state has high eccentricity (~0.967) and stays bound.
    let halley = Preset::HalleyComet.build_state();
    let mu = 6.674_30e-11 * halley.bodies[0].mass.as_kg();
    let (rx, ry, rz) = halley.bodies[2].position.as_meters();
    let (vx, vy, vz) = halley.bodies[2].velocity.as_mps();
    let r = (rx * rx + ry * ry + rz * rz).sqrt();
    let v2 = vx * vx + vy * vy + vz * vz;
    let hx = ry * vz - rz * vy;
    let hy = rz * vx - rx * vz;
    let hz = rx * vy - ry * vx;
    let h2 = hx * hx + hy * hy + hz * hz;
    let eps = 0.5 * v2 - mu / r;
    assert!(eps < 0.0, "Halley comet must be bound");
    let ecc = (1.0 + 2.0 * eps * h2 / (mu * mu)).sqrt();
    assert!((ecc - 0.967).abs() < 0.01, "expected e ≈ 0.967, got {ecc}");

    // Binary star: equal stellar masses and balanced initial momentum.
    let bin = Preset::BinaryStar.build_state();
    assert_eq!(bin.bodies[0].mass.as_kg(), bin.bodies[1].mass.as_kg());
    let (_, vy0, _) = bin.bodies[0].velocity.as_mps();
    let (_, vy1, _) = bin.bodies[1].velocity.as_mps();
    assert!((vy0 + vy1).abs() < 1e-6);

    // EarthMoon camera starts framed close to Earth for visible lunar motion.
    let em_ctrl = OrbitWebController::new(Preset::EarthMoon, false);
    assert!(em_ctrl.camera().distance_au < 0.5);
    assert!(em_ctrl.camera().target_au[0] > 0.9);
}

#[test]
fn all_eight_presets_conserve_energy_and_angular_momentum_under_yoshida4() {
    for preset in ALL_PRESETS {
        let mut ctrl = OrbitWebController::new(preset, false);
        ctrl.on_gl_ready();

        let initial_target = ctrl.camera().target_au;
        for _ in 0..80 {
            let ran = ctrl.advance_frame(|| 0.05);
            assert!(ran > 0, "{preset:?} stopped advancing");
        }

        assert!(ctrl.guard_ok(), "{preset:?} tripped Jidoka guard");
        assert!(
            ctrl.energy_drift() < 1e-6,
            "{preset:?} energy drift {} >= 1e-6",
            ctrl.energy_drift()
        );
        assert!(
            ctrl.angular_momentum_drift() < 1e-9,
            "{preset:?} angular momentum drift {} >= 1e-9",
            ctrl.angular_momentum_drift()
        );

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

        if preset == Preset::EarthMoon {
            assert_ne!(
                ctrl.camera().target_au,
                initial_target,
                "EarthMoon camera should track Earth"
            );
        }
    }
}
