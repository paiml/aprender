//! Default-CI boundary tests for `auto_q4k_uses_hw_dp4a` (P1b / #8079).

use super::auto_q4k_uses_hw_dp4a;

#[test]
fn auto_q4k_uses_hw_dp4a_pins_all_boundaries() {
    // Without DP4A hardware support, always false (even on discrete sm_75..sm_9x).
    for cc in [0u32, 60, 70, 74, 75, 80, 86, 87, 89, 90, 99, 100, 120, 121] {
        assert!(
            !auto_q4k_uses_hw_dp4a(false, cc),
            "has_dp4a=false must never select HwDp4a (cc={cc})"
        );
    }

    // Below sm_75 (pre-Turing): always false even if has_dp4a=true (kills lower bound 75).
    for cc in [0u32, 60, 70, 74] {
        assert!(
            !auto_q4k_uses_hw_dp4a(true, cc),
            "cc={cc} < 75 must stay on Mwv"
        );
    }

    // Integrated Jetson Orin (sm_87): stays on Mwv (kills cc != 87 deletion).
    assert!(!auto_q4k_uses_hw_dp4a(true, 87));

    // Discrete DP4A GPUs (75 <= cc <= 99, cc != 87): true (kills lower=75, 86/88 around 87, upper=99).
    for cc in [75u32, 80, 86, 88, 89, 90, 99] {
        assert!(
            auto_q4k_uses_hw_dp4a(true, cc),
            "cc={cc} in 75..=99 (excl. 87) with DP4A must select HwDp4a"
        );
    }

    // Blackwell (cc >= 100: B100/B200 sm_100, RTX 50xx sm_120, GB10 sm_121): stays on fp32 Mwv.
    for cc in [100u32, 103, 120, 121, 130] {
        assert!(
            !auto_q4k_uses_hw_dp4a(true, cc),
            "Blackwell cc={cc} >= 100 must stay on Mwv"
        );
    }
}
