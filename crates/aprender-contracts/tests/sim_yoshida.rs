//! SIM-L1 falsifiers (contracts/simular/sim-yoshida-drift-v1.yaml).
use provable_contracts::sim::*;

const STEPS: usize = 10_000;
const DT: f64 = 2.5e-4; // years: 2.5 simulated years
const DRIFT_TOL: f64 = 1.0e-11;
/// sha256 of the 10,000-step chain. Identical on x86_64, aarch64, wasm32.
const GOLDEN: &str = "aeea1b70effa6e43f25124d387589cf89fa250415c8cc5732c8a0cace63bffc9";

#[test]
fn yoshida_chain_hash_is_pinned() {
    let mut s = Yoshida4(TwoBody::earth_sun(DT));
    assert_eq!(hex(&run_chain(&mut s, STEPS)), GOLDEN);
}

#[test]
fn yoshida_chain_hash_is_repeatable() {
    let a = run_chain(&mut Yoshida4(TwoBody::earth_sun(DT)), STEPS);
    let b = run_chain(&mut Yoshida4(TwoBody::earth_sun(DT)), STEPS);
    assert_eq!(a, b);
}

#[test]
fn yoshida_energy_drift_below_1e_11() {
    let d = max_drift(&mut Yoshida4(TwoBody::earth_sun(DT)), STEPS);
    assert!(d < DRIFT_TOL, "max relative energy drift {d:e}");
}

#[test]
fn planted_euler_fails_drift_by_step_50() {
    let k = first_step_over_drift(&mut ExplicitEuler(TwoBody::earth_sun(DT)), STEPS, DRIFT_TOL);
    assert!(
        matches!(k, Some(k) if k <= 50),
        "euler first failing step: {k:?}"
    );
    // and the same bound holds the real integrator for all steps
    assert_eq!(
        first_step_over_drift(&mut Yoshida4(TwoBody::earth_sun(DT)), STEPS, DRIFT_TOL),
        None
    );
}

#[test]
fn canonical_hash_folds_zero_and_nan() {
    let h = |x: f64| {
        let mut c = CanonicalHasher::new();
        c.update_f64(x);
        c.finalize()
    };
    assert_eq!(h(0.0), h(-0.0));
    assert_eq!(h(f64::NAN), h(-f64::NAN));
    assert_eq!(h(f64::NAN), h(f64::from_bits(0x7ff0_0000_0000_0001)));
    assert_ne!(h(1.0), h(-1.0));
    assert_ne!(h(f64::NAN), h(f64::INFINITY));
}

#[test]
fn kernel_source_bans_std_transcendentals() {
    let src = include_str!("../src/sim.rs");
    let prod = src.split("// END-PROD").next().unwrap_or(src);
    for banned in [
        ".sin(",
        ".cos(",
        ".tan(",
        ".exp(",
        ".ln(",
        ".log(",
        ".powf(",
        ".powi(",
        ".cbrt(",
        ".atan",
        ".hypot(",
        ".mul_add(",
    ] {
        let hits: Vec<_> = prod
            .lines()
            .filter(|l| !l.trim_start().starts_with("//") && l.contains(banned))
            .collect();
        assert!(hits.is_empty(), "banned {banned}: {hits:?}");
    }
}
