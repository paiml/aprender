use aprender_simulate_webgl::demos::{
    MonteCarloPiDemo, QueueingDemo, SirEpidemicDemo, SplitMix64, TspGraspDemo,
};

#[test]
fn splitmix64_is_deterministic_and_distinct_seeds_diverge() {
    let mut a = SplitMix64::new(42);
    let mut b = SplitMix64::new(42);
    let mut c = SplitMix64::new(43);

    let seq_a: Vec<u64> = (0..16).map(|_| a.next_u64()).collect();
    let seq_b: Vec<u64> = (0..16).map(|_| b.next_u64()).collect();
    let seq_c: Vec<u64> = (0..16).map(|_| c.next_u64()).collect();

    assert_eq!(seq_a, seq_b);
    assert_ne!(seq_a, seq_c);

    for _ in 0..32 {
        let u = a.next_f64();
        assert!((0.0..1.0).contains(&u), "out of [0,1): {u}");
    }
}

#[test]
fn queueing_mm1_and_mmc_satisfy_littles_law_identity() {
    for (servers, lambda, mu) in [(1, 0.7, 1.0), (3, 2.1, 1.0)] {
        let mut q1 = QueueingDemo::new(99, servers, lambda, mu);
        let mut q2 = QueueingDemo::new(99, servers, lambda, mu);
        for _ in 0..200 {
            q1.step(0.5);
            q2.step(0.5);
        }
        assert_eq!(q1.arrivals, q2.arrivals);
        assert_eq!(q1.departures, q2.departures);
        assert!(q1.arrivals > 20);
        assert!(q1.departures > 10);

        let (l, lam, w) = q1.metrics();
        assert!((l - lam * w).abs() < 1e-10, "L={l} vs lambda*W={}", lam * w);
    }
}

#[test]
fn queueing_and_sir_ignore_non_positive_or_non_finite_dt() {
    let mut q = QueueingDemo::new(99, 1, 0.7, 1.0);
    q.step(1.0);
    let before = (q.arrivals, q.departures, q.queue_len, q.metrics());
    for bad_dt in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        q.step(bad_dt);
    }
    assert_eq!(
        (q.arrivals, q.departures, q.queue_len),
        (before.0, before.1, before.2)
    );
    assert!((q.metrics().0 - before.3 .0).abs() <= f64::EPSILON);

    let mut sir = SirEpidemicDemo::new(1_000.0, 5.0, 0.4, 0.1);
    sir.step(0.1);
    let state_before = sir.0;
    for bad_dt in [0.0, -0.5, f64::NAN, f64::INFINITY] {
        sir.step(bad_dt);
    }
    assert_eq!(sir.0.map(f64::to_bits), state_before.map(f64::to_bits));
}

#[test]
fn tsp_grasp_optimizes_tour_monotonically_and_deterministically() {
    let mut t1 = TspGraspDemo::new(7, 16);
    let mut t2 = TspGraspDemo::new(7, 16);
    assert_eq!(t1.cities.len(), 16);
    assert!(t1
        .cities
        .iter()
        .all(|c| c[0].is_finite() && c[1].is_finite()));

    let init_len = t1.tour_length();
    let mut prev_len = init_len;

    for _ in 0..40 {
        t1.step();
        t2.step();
        let len = t1.tour_length();
        assert!(
            len <= prev_len + 1e-12,
            "tour lengthened: {len} > {prev_len}"
        );
        prev_len = len;
    }

    assert_eq!(t1.tour, t2.tour);
    assert!(t1.tour_length() < init_len);
    let imp_pct = 100.0 * (init_len - t1.tour_length()) / init_len;
    assert!(imp_pct > 1.0);
}

#[test]
fn monte_carlo_pi_converges_deterministically_with_antithetic_pairs() {
    let mut mc1 = MonteCarloPiDemo::new(1234);
    let mut mc2 = MonteCarloPiDemo::new(1234);
    mc1.step(20_000);
    mc2.step(20_000);

    assert_eq!(mc1.0, 40_000);
    assert_eq!(mc1.1, mc2.1);
    let err = (std::f64::consts::PI - mc1.pi_estimate()).abs();
    assert!(err < 0.03, "abs error too high: {err}");
}

#[test]
fn sir_epidemic_rk4_conserves_population_and_tracks_peak() {
    let mut sir = SirEpidemicDemo::new(1_000.0, 5.0, 0.4, 0.1);
    assert!((sir.metrics().0 - 4.0).abs() < 1e-12);

    for _ in 0..800 {
        sir.step(0.1);
        assert!(sir.0.iter().all(|v| v.is_finite() && *v >= 0.0));
        let drift = sir.metrics().1;
        assert!(drift < 1e-12, "S+I+R drift {drift} >= 1e-12");
    }

    assert!(sir.1 > 300.0);
    assert!(sir.0[2] > 900.0);
}

#[test]
fn tsp_grasp_default_step_returns_false_without_panicking() {
    assert!(!TspGraspDemo::default().step());
}
