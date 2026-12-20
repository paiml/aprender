//! Unit tests for hard binary veto (SRL-01b, Refs #9394).

use super::{apply_binary_veto, VerifiableOutcome};

#[test]
fn binary_veto_zeroes_unverified_and_preserves_verified_exact_literals() {
    let unverified_high = VerifiableOutcome {
        verified: false,
        shaped_reward: 0.99,
    };
    assert_eq!(unverified_high.effective_reward().expect("unverified"), 0.0);

    let unverified_max = VerifiableOutcome {
        verified: false,
        shaped_reward: 1.0,
    };
    assert_eq!(
        unverified_max.effective_reward().expect("unverified max"),
        0.0
    );

    let verified_zero = VerifiableOutcome {
        verified: true,
        shaped_reward: 0.0,
    };
    assert_eq!(verified_zero.effective_reward().expect("verified 0"), 0.0);

    let verified_mid = VerifiableOutcome {
        verified: true,
        shaped_reward: 0.75,
    };
    assert_eq!(
        verified_mid.effective_reward().expect("verified 0.75"),
        0.75
    );

    let verified_max = VerifiableOutcome {
        verified: true,
        shaped_reward: 1.0,
    };
    assert_eq!(verified_max.effective_reward().expect("verified 1.0"), 1.0);

    let batch = [
        VerifiableOutcome {
            verified: true,
            shaped_reward: 0.8,
        },
        VerifiableOutcome {
            verified: false,
            shaped_reward: 0.95,
        },
        VerifiableOutcome {
            verified: true,
            shaped_reward: 0.25,
        },
        VerifiableOutcome {
            verified: false,
            shaped_reward: 0.0,
        },
    ];
    let rewards = apply_binary_veto(&batch).expect("batch veto");
    assert_eq!(rewards, vec![0.8, 0.0, 0.25, 0.0]);
}

#[test]
fn binary_veto_fails_closed_on_empty_non_finite_and_out_of_bounds() {
    assert!(apply_binary_veto(&[]).is_err());

    // Invalid shaped_reward MUST fail closed even when verified == false
    for verified in [false, true] {
        for bad in [
            -1e-12,
            -0.5,
            1.0 + 1e-12,
            2.0,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ] {
            let o = VerifiableOutcome {
                verified,
                shaped_reward: bad,
            };
            assert!(
                o.effective_reward().is_err(),
                "verified={verified} bad={bad} must fail closed"
            );
            assert!(
                apply_binary_veto(&[
                    VerifiableOutcome {
                        verified: true,
                        shaped_reward: 0.5
                    },
                    o,
                ])
                .is_err(),
                "batch containing invalid outcome must fail closed"
            );
        }
    }
}
