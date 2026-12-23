//! The rule of `ProvableContracts.Claims.amdahl_bounds` on the real `amdahl`
//! (contract `blis-thread-cap-v1`, FT-THREADCAP-005).

use super::amdahl;

/// The gain is at least 1, at most the number of threads, and at most `1 / (1 - p)`. The proof is
/// about real numbers; `f64` rounding gets one part in 10^12.
#[test]
fn amdahl_gain_stays_between_one_and_both_bounds() {
    const ROUND: f64 = 1e-12;
    for step in 0..=1000u32 {
        let p = f64::from(step) / 1000.0;
        let mut before = 0.0;
        for n in 1..=256usize {
            let gain = amdahl(p, n);
            assert!(gain >= 1.0 - ROUND, "p {p} n {n}: gain {gain} is under 1");
            assert!(
                gain <= n as f64 * (1.0 + ROUND),
                "p {p} n {n}: gain {gain} is over n"
            );
            if p < 1.0 {
                let limit = 1.0 / (1.0 - p);
                assert!(
                    gain <= limit * (1.0 + ROUND),
                    "p {p} n {n}: gain {gain} over {limit}"
                );
            }
            assert!(
                gain >= before * (1.0 - ROUND),
                "p {p} n {n}: one more thread costs gain"
            );
            before = gain;
        }
    }
    // The example of the proof: 95 of 100 parts, 8 threads.
    assert!((amdahl(0.95, 8) - 160.0 / 27.0).abs() < 1e-12);
}
