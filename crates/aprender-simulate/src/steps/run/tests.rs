use super::*;

fn config(seed: u64, physics: &str) -> SimConfig {
    let yaml =
        format!("reproducibility: {{ seed: {seed} }}\ndomains: {{ physics: {{ {physics} }} }}\n");
    SimConfig::from_yaml(&yaml).expect(physics)
}

const FALL: &str = "integrator: { integrator_type: rk4 }, timestep: { dt: 0.01 }";
const ORBIT: &str =
    "engine: orbital, integrator: { integrator_type: rk4 }, timestep: { dt: 0.001 }";

fn body(position: Vec3, velocity: Vec3) -> Body {
    Body {
        mass: 2.0,
        position,
        velocity,
    }
}

/// Two eccentric orbits, so that the values use many mantissa bits.
fn orbiters() -> [Body; 2] {
    [
        body(Vec3::new(1.0, 0.0, 0.1), Vec3::new(0.0, 1.1, 0.0)),
        body(Vec3::new(0.0, 2.0, 0.0), Vec3::new(-0.6, 0.0, 0.2)),
    ]
}

fn orbit_hash(seed: u64) -> String {
    run(&config(seed, ORBIT), &orbiters(), 200)
        .expect("orbit")
        .sha256()
}

fn refusal(config: &SimConfig, bodies: &[Body], steps: u64) -> String {
    run(config, bodies, steps)
        .expect_err("a refusal")
        .to_string()
}

#[test]
fn same_seed_gives_the_same_hash_at_one_and_many_threads() {
    let expected = orbit_hash(42);
    for threads in [1, 2, 8] {
        let hashes: Vec<String> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..threads)
                .map(|_| scope.spawn(|| orbit_hash(42)))
                .collect();
            handles
                .into_iter()
                .map(|handle| handle.join().expect("thread"))
                .collect()
        });
        assert_eq!(hashes, vec![expected.clone(); threads]);
    }
}

#[test]
fn the_seed_is_in_the_hash_and_not_in_the_values() {
    let [a, b] = [1, 2].map(|seed| run(&config(seed, ORBIT), &orbiters(), 20).expect("orbit run"));
    assert_ne!(a.sha256(), b.sha256());
    assert_eq!(a.values, b.values);
}

#[test]
fn one_changed_bit_of_one_value_changes_the_hash() {
    let trajectory = run(&config(42, ORBIT), &orbiters(), 20).expect("orbit run");
    let mut other = trajectory.clone();
    let last = other.values.last_mut().expect("a value");
    *last = f64::from_bits(last.to_bits() ^ 1);
    assert_ne!(trajectory.sha256(), other.sha256());
}

#[test]
fn free_fall_matches_the_closed_form_at_every_row() {
    let start = body(Vec3::new(1.0, 2.0, 100.0), Vec3::new(0.5, 0.0, 3.0));
    let trajectory = run(&config(42, FALL), &[start], 100).expect("free fall");
    assert_eq!(trajectory.step_nanos, 10_000_000);
    assert_eq!(trajectory.values.len(), 101 * 6);
    for (k, row) in trajectory.values.chunks(6).enumerate() {
        let t = k as f64 * 0.01;
        let expected = [
            1.0 + 0.5 * t,
            2.0,
            100.0 + 3.0 * t - 4.905 * t * t,
            0.5,
            0.0,
            3.0 - 9.81 * t,
        ];
        for (name, (value, want)) in trajectory.variables.iter().zip(row.iter().zip(expected)) {
            assert!(
                (value - want).abs() < 1e-9,
                "row {k} {name}: {value} {want}"
            );
        }
    }
}

#[test]
fn the_canonical_bytes_are_header_then_values() {
    let start = body(Vec3::new(1.0, 2.0, 3.0), Vec3::new(4.0, 5.0, 6.0));
    let trajectory = run(&config(7, FALL), &[start], 1).expect("one step");

    let mut expected = b"SIMTRAJ1".to_vec();
    expected.extend(7_u64.to_le_bytes());
    expected.extend(10_000_000_u64.to_le_bytes());
    expected.extend(6_u64.to_le_bytes());
    for name in ["x", "y", "z", "vx", "vy", "vz"] {
        expected.extend((6 + name.len() as u64).to_le_bytes());
        expected.extend(format!("body0.{name}").bytes());
    }
    expected.extend(12_u64.to_le_bytes());
    for value in [1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0] {
        expected.extend(value.to_le_bytes());
    }
    let bytes = trajectory.to_bytes();
    assert_eq!(bytes[..expected.len()], expected[..]);
    assert_eq!(bytes.len(), expected.len() + 6 * 8);
}

#[test]
fn an_unimplemented_integrator_or_engine_is_refused_by_name() {
    for (physics, name) in [
        ("integrator: { integrator_type: rk78 }", "'rk78'"),
        (
            "integrator: { integrator_type: symplectic-euler }",
            "'symplectic-euler'",
        ),
        ("engine: fluid", "'fluid'"),
        ("engine: discrete", "'discrete'"),
    ] {
        let message = refusal(&config(42, physics), &orbiters(), 1);
        assert!(message.contains(name), "{name}: {message}");
    }
}

#[test]
fn a_setting_the_run_would_ignore_is_refused_by_name() {
    let cases: [(&str, fn(&mut SimConfig)); 4] = [
        ("domains.physics.enabled", |c| {
            c.domains.physics.enabled = false;
        }),
        ("domains.physics.timestep.mode: 'adaptive'", |c| {
            c.domains.physics.timestep.mode = TimestepMode::Adaptive;
        }),
        ("domains.monte_carlo.enabled", |c| {
            c.domains.monte_carlo.enabled = true;
        }),
        ("domains.optimization.enabled", |c| {
            c.domains.optimization.enabled = true;
        }),
    ];
    for (name, edit) in cases {
        let mut config = config(42, ORBIT);
        edit(&mut config);
        let message = refusal(&config, &orbiters(), 1);
        assert!(message.contains(name), "{name}: {message}");
    }
}

#[test]
fn a_timestep_the_clock_would_panic_on_is_refused_by_name() {
    for dt in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let mut config = config(42, ORBIT);
        config.domains.physics.timestep.dt = dt;
        let message = refusal(&config, &orbiters(), 1);
        assert!(message.contains("dt"), "{dt}: {message}");
    }
}

#[test]
fn bad_bodies_and_steps_are_refused_by_name() {
    let config = config(42, ORBIT);
    assert!(refusal(&config, &[], 1).contains("bodies"));

    for mass in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let mut bodies = orbiters();
        bodies[1].mass = mass;
        let message = refusal(&config, &bodies, 1);
        assert!(message.contains("body1.mass"), "{mass}: {message}");
    }

    let mut bodies = orbiters();
    bodies[1].velocity.y = f64::NAN;
    assert!(refusal(&config, &bodies, 1).contains("body1.vy"));

    // The second overflows simulation time: refused before the first step.
    for steps in [0, u64::MAX] {
        let message = refusal(&config, &orbiters(), steps);
        assert!(message.contains("steps:"), "{steps}: {message}");
    }
}

#[test]
fn a_value_that_overflows_is_refused_with_the_guard_off() {
    let mut config = config(42, FALL);
    config.domains.physics.timestep.dt = 1.0;
    config.jidoka.check_finite = false;
    config.jidoka.check_energy = false;
    let fast = body(Vec3::zero(), Vec3::new(1.0e308, 0.0, 0.0));
    let error = run(&config, &[fast], 5).expect_err("overflow");
    assert!(
        matches!(&error, SimError::NonFiniteValue { location } if location == "body0.x"),
        "{error}"
    );
}

#[test]
fn a_jidoka_stop_is_returned() {
    let mut config = config(42, FALL);
    config.domains.physics.integrator.integrator_type = crate::config::IntegratorType::Euler;
    let error = run(
        &config,
        &[body(Vec3::new(0.0, 0.0, 100.0), Vec3::zero())],
        100,
    )
    .expect_err("Euler gains energy");
    assert!(matches!(error, SimError::EnergyDrift { .. }), "{error}");
}
