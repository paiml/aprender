use super::*;

#[test]
fn checked_shape_lens_enforces_nonzero_overflow_and_max_elems() {
    assert_eq!(checked_shape_lens((0, 16, 4)), None);
    assert_eq!(checked_shape_lens((16, 0, 4)), None);
    assert_eq!(checked_shape_lens((16, 16, 0)), None);
    assert_eq!(checked_shape_lens((2, 3, 4)), Some((6, 12, 8)));
    assert_eq!(
        checked_shape_lens((4096, 4096, 1)),
        Some((16_777_216, 4096, 4096))
    );
    assert_eq!(checked_shape_lens((4096, 4097, 1)), None);
    assert_eq!(checked_shape_lens((24_929, 673, 1)), None); // 16_777_217 == MAX_SHAPE_ELEMS + 1
    assert_eq!(checked_shape_lens((1, 4096, 4097)), None);
    assert_eq!(checked_shape_lens((4096, 1, 4097)), None);
    assert_eq!(checked_shape_lens((u32::MAX, u32::MAX, 1)), None);
}

#[test]
fn check_safety_pins_warps_tile_pow2_and_smem_boundary() {
    let mk = |w: u8, t: u16| KernelAction {
        num_warps: w,
        tile_size: t,
        prefetch_dist: 1,
        dispatch_path: 0,
    };
    assert!(check_safety(mk(1, 16)).is_ok());
    assert!(check_safety(mk(12, 256)).is_ok());
    assert!(check_safety(mk(16, 128)).is_ok());
    for arm in 0..4 {
        assert!(check_safety(KernelAction::for_arm(arm)).is_ok());
    }
    for bad in [
        mk(0, 64),
        mk(17, 16),
        mk(4, 8),
        mk(4, 512),
        mk(4, 48),
        mk(13, 256),
    ] {
        assert_eq!(check_safety(bad), Err(GateFailure::SafetyBounds));
    }
}

#[test]
fn check_parity_validates_oracle_first_and_kills_all_tolerance_and_l2_mutants() {
    assert_eq!(
        check_parity((0, 64, 1), &[], &[]),
        Err(VerifyVerdict::Inconclusive(NoiseReason::InvalidContext))
    );
    assert_eq!(
        check_parity((2, 64, 1), &[1.0, 1.0], &[1.0]),
        Err(VerifyVerdict::Inconclusive(NoiseReason::OracleDegenerate))
    );
    assert_eq!(
        check_parity((2, 64, 1), &[f32::NAN, 1.0], &[f32::NAN, 1.0]),
        Err(VerifyVerdict::Inconclusive(NoiseReason::OracleDegenerate))
    );
    // Oracle-first order: bad cand len AND degenerate oracle MUST return OracleDegenerate (not ParityMismatch).
    assert_eq!(
        check_parity((1, 1, 1), &[0.0, 0.0], &[0.005]),
        Err(VerifyVerdict::Inconclusive(NoiseReason::OracleDegenerate))
    );
    // k=10000 -> atol=0.01 -> floor=1.0; exact boundary ng/len == floor*floor == 1.0 MUST be Ok (kills < -> <=).
    assert!(check_parity((2, 10_000, 1), &[1.0, 1.0], &[1.0, 1.0]).is_ok());
    // k=10000 -> atol=0.01 -> floor=1.0; oracle=[0.995, 0.995] kills 100.0*atol -> 99.0*atol.
    assert_eq!(
        check_parity((2, 10_000, 1), &[0.995, 0.995], &[0.995, 0.995]),
        Err(VerifyVerdict::Inconclusive(NoiseReason::OracleDegenerate))
    );
    // Oracle +INF and -INF kill !g.is_finite() -> g.is_nan().
    for bad_o in [f32::INFINITY, f32::NEG_INFINITY] {
        assert_eq!(
            check_parity(
                (2, 100, 2),
                &[2.0, -3.0, 4.0, -5.0],
                &[bad_o, -3.0, 4.0, -5.0]
            ),
            Err(VerifyVerdict::Inconclusive(NoiseReason::OracleDegenerate))
        );
    }
    // RMS floor `ng/len < floor*floor` vs `< floor`: RMS=0.05 -> ng/len=0.0025 >= 1e-4 (Ok) but < 0.01.
    assert!(check_parity((1, 1, 1), &[0.05], &[0.05]).is_ok());

    let oracle = [2.0f32, -3.0, 4.0, -5.0];
    assert!(check_parity((2, 100, 2), &oracle, &oracle).is_ok());
    // L-tol `+ -> -` mutant: atol=0.001, 1e-4*2.0=0.0002 -> bound=0.0012; d=0.0011 passes (mutant 0.0008 rejects).
    assert!(check_parity((2, 100, 2), &[2.0011, -3.0, 4.0, -5.0], &oracle).is_ok());
    // L-tol `g.abs() -> g` mutant: g=-3.0, d=0.001 passes with atol+0.0003=0.0013 (mutant 0.0007 rejects).
    assert!(check_parity((2, 100, 2), &[2.0, -3.001, 4.0, -5.0], &oracle).is_ok());
    // L-tol atol `1e-4 -> 1e-3` (d=0.005 > 0.0012) and rtol `1e-4 -> 1e-3` (d=0.002 > 0.0012).
    assert_eq!(
        check_parity((2, 100, 2), &[2.005, -3.0, 4.0, -5.0], &oracle),
        Err(VerifyVerdict::Rejected(GateFailure::ParityMismatch))
    );
    assert_eq!(
        check_parity((2, 100, 2), &[2.002, -3.0, 4.0, -5.0], &oracle),
        Err(VerifyVerdict::Rejected(GateFailure::ParityMismatch))
    );

    // Prefix-matching short (len 3) and long (len 5) slices kill `cand.len() != len` deletion and `!=` -> `<`.
    assert_eq!(
        check_parity((2, 100, 2), &[2.0, -3.0, 4.0], &oracle),
        Err(VerifyVerdict::Rejected(GateFailure::ParityMismatch))
    );
    assert_eq!(
        check_parity((2, 100, 2), &[2.0, -3.0, 4.0, -5.0, 0.0], &oracle),
        Err(VerifyVerdict::Rejected(GateFailure::ParityMismatch))
    );
    // Candidate non-finite: NaN, +INF, -INF (kills is_finite -> !is_nan).
    for bad_f in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert_eq!(
            check_parity((2, 100, 2), &[bad_f, -3.0, 4.0, -5.0], &oracle),
            Err(VerifyVerdict::Rejected(GateFailure::NonFiniteOutput))
        );
    }
    assert_eq!(
        check_parity((2, 100, 2), &[2.05, -3.0, 4.0, -5.0], &oracle),
        Err(VerifyVerdict::Rejected(GateFailure::ParityMismatch))
    );
    // Kills `1e-4 * f64::from(g).abs()` -> `f64::from(c).abs()` (with large companion so L2 does not mask).
    let (g_edge, c_edge) = (-0.5f32, (-0.5f64 - 0.001_050_05) as f32);
    let d_edge = (f64::from(c_edge) - f64::from(g_edge)).abs();
    assert!(d_edge > 1e-3 + 1e-4 * f64::from(g_edge).abs());
    assert!(d_edge <= 1e-3 + 1e-4 * f64::from(c_edge).abs());
    assert!(d_edge * d_edge <= 1e-6 * (100.0 + 0.25));
    assert_eq!(
        check_parity((2, 100, 1), &[10.0, c_edge], &[10.0, g_edge]),
        Err(VerifyVerdict::Rejected(GateFailure::ParityMismatch))
    );
    // L2 const `1e-6*ng` vs `1e-5*ng`: shift 0.0015 on [1.0;4] -> err_sq=9e-6 > 4e-6 (rejects; 1e-5*4=4e-5 accepts).
    assert_eq!(
        check_parity((2, 10_000, 2), &[1.0015; 4], &[1.0; 4]),
        Err(VerifyVerdict::Rejected(GateFailure::ParityMismatch))
    );
    // L2 denom `1e-6*ng` vs `1e-6*len`: shift 0.0015 on [2.0;4] -> err_sq=9e-6 <= 1.6e-5 (Ok; 1e-6*4=4e-6 rejects).
    assert!(check_parity((2, 10_000, 2), &[2.0015; 4], &[2.0; 4]).is_ok());
}
