use super::*;

fn small_cfg() -> Qwen4B2Config {
    Qwen4B2Config::new(64, 32, 8, 2, 4, 32, 2, 8, 4, 32, 100, 1e-6).expect("small cfg")
}

#[test]
fn test_verify_mtp_b2_step_accept_reject_and_telemetry() {
    let mut tel = Qwen4MtpTelemetry {
        mtp_enabled: true,
        ple_layer_ran: true,
        ..Default::default()
    };
    assert_eq!(tel.acceptance_rate(), 0.0);
    assert_eq!(tel.tokens_per_step(), 0.0);

    // Step 1: draft matches target_tok0 -> accept both tokens, advance cursor +2
    let r1 = verify_mtp_b2_step(42, 42, 77, 100, 10, &mut tel).expect("accept");
    assert_eq!(
        r1,
        Qwen4MtpVerifyOutcome::AcceptedBoth {
            tok0: 42,
            tok1: 77,
            next_pos: 12,
        }
    );
    assert_eq!(tel.steps, 1);
    assert_eq!(tel.drafted, 1);
    assert_eq!(tel.accepted, 1);
    assert_eq!(tel.rollbacks, 0);
    assert!((tel.acceptance_rate() - 1.0).abs() < 1e-12);
    assert!((tel.tokens_per_step() - 2.0).abs() < 1e-12);

    // Step 2: draft mismatches target_tok0 -> rollback slot 1, advance cursor +1
    let r2 = verify_mtp_b2_step(5, 19, 88, 100, 12, &mut tel).expect("reject");
    assert_eq!(
        r2,
        Qwen4MtpVerifyOutcome::RejectedDraft {
            tok0: 19,
            next_pos: 13,
        }
    );
    assert_eq!(tel.steps, 2);
    assert_eq!(tel.drafted, 2);
    assert_eq!(tel.accepted, 1);
    assert_eq!(tel.rollbacks, 1);
    assert_eq!(tel.accepted + tel.rollbacks, tel.drafted);
    assert!((tel.acceptance_rate() - 0.5).abs() < 1e-12);
    assert!((tel.tokens_per_step() - 1.5).abs() < 1e-12);
}

#[test]
fn test_verify_mtp_b2_step_fail_closed_nan_oob_and_pos_overflow() {
    let mut tel = Qwen4MtpTelemetry::default();
    assert_eq!(
        verify_mtp_b2_step(1, u32::MAX, 2, 100, 0, &mut tel).unwrap_err(),
        "NaN sentinel in B=2 argmax logits"
    );
    assert_eq!(
        verify_mtp_b2_step(1, 2, u32::MAX, 100, 0, &mut tel).unwrap_err(),
        "NaN sentinel in B=2 argmax logits"
    );
    assert_eq!(
        verify_mtp_b2_step(0, 0, 0, 0, 0, &mut tel).unwrap_err(),
        "token id out of vocab range"
    );
    assert_eq!(
        verify_mtp_b2_step(100, 0, 0, 100, 0, &mut tel).unwrap_err(),
        "token id out of vocab range"
    );
    assert_eq!(
        verify_mtp_b2_step(0, 100, 0, 100, 0, &mut tel).unwrap_err(),
        "token id out of vocab range"
    );
    assert_eq!(
        verify_mtp_b2_step(0, 0, 100, 100, 0, &mut tel).unwrap_err(),
        "token id out of vocab range"
    );
    assert_eq!(
        verify_mtp_b2_step(0, 0, 1, 100, u32::MAX - 1, &mut tel).unwrap_err(),
        "cursor position overflow"
    );
    // Telemetry must remain untouched on all fail-closed errors
    assert_eq!(tel, Qwen4MtpTelemetry::default());
    // Boundary: u32::MAX - 2 succeeds
    let ok = verify_mtp_b2_step(99, 99, 99, 100, u32::MAX - 2, &mut tel).expect("max pos ok");
    assert_eq!(
        ok,
        Qwen4MtpVerifyOutcome::AcceptedBoth {
            tok0: 99,
            tok1: 99,
            next_pos: u32::MAX,
        }
    );
}

#[test]
fn test_check_gdn_b2_lens_exact_boundaries() {
    let cfg = small_cfg(); // nk=2, dk=8 (qk=16), nv=4, dv=32 (v=128), state=1024
    assert!(check_gdn_b2_lens([16; 4], [128; 4], [4; 6], 1024, &cfg).is_ok());
    for i in 0..4 {
        let mut qk = [16; 4];
        qk[i] = 15;
        assert_eq!(
            check_gdn_b2_lens(qk, [128; 4], [4; 6], 1024, &cfg).unwrap_err(),
            "gdn_decode2 q/k buffer too short"
        );
    }
    for i in 0..4 {
        let mut vo = [128; 4];
        vo[i] = 127;
        assert_eq!(
            check_gdn_b2_lens([16; 4], vo, [4; 6], 1024, &cfg).unwrap_err(),
            "gdn_decode2 v/o buffer too short"
        );
    }
    for i in 0..6 {
        let mut ab = [4; 6];
        ab[i] = 3;
        assert_eq!(
            check_gdn_b2_lens([16; 4], [128; 4], ab, 1024, &cfg).unwrap_err(),
            "gdn_decode2 alpha/beta/dt/a buffer too short"
        );
    }
    assert_eq!(
        check_gdn_b2_lens([16; 4], [128; 4], [4; 6], 1023, &cfg).unwrap_err(),
        "gdn_decode2 state buffer too short"
    );
}

#[test]
fn test_check_moe_b2_lens_exact_boundaries() {
    let cfg = small_cfg(); // h=64, nf=32, nx=8, tk=2 => gu_exp=2176, dn_exp=2176, gu_all=17408, mid=64
    let ok_w = [17_408, 17_408, 17_408, 2_176, 2_176, 2_176];
    assert!(check_moe_b2_lens(
        [64, 64],
        [64, 64],
        [32, 32],
        [64, 64],
        ok_w,
        [2, 2, 1],
        &cfg
    )
    .is_ok());

    for bad_x in [[63, 64], [64, 63]] {
        assert_eq!(
            check_moe_b2_lens(bad_x, [64, 64], [32, 32], [64, 64], ok_w, [2, 2, 1], &cfg)
                .unwrap_err(),
            "moe_b2 x/out buffer too short"
        );
    }
    for bad_o in [[63, 64], [64, 63]] {
        assert_eq!(
            check_moe_b2_lens([64, 64], [64, 64], [32, 32], bad_o, ok_w, [2, 2, 1], &cfg)
                .unwrap_err(),
            "moe_b2 x/out buffer too short"
        );
    }
    for bad_h in [[63, 64], [64, 63]] {
        assert_eq!(
            check_moe_b2_lens([64, 64], bad_h, [32, 32], [64, 64], ok_w, [2, 2, 1], &cfg)
                .unwrap_err(),
            "moe_b2 hidden buffer too short"
        );
    }
    for bad_sh in [[31, 32], [32, 31]] {
        assert_eq!(
            check_moe_b2_lens([64, 64], [64, 64], bad_sh, [64, 64], ok_w, [2, 2, 1], &cfg)
                .unwrap_err(),
            "moe_b2 hidden buffer too short"
        );
    }
    for i in 0..3 {
        let mut w = ok_w;
        w[i] -= 1;
        assert_eq!(
            check_moe_b2_lens([64, 64], [64, 64], [32, 32], [64, 64], w, [2, 2, 1], &cfg)
                .unwrap_err(),
            "moe_b2 routed expert weight buffer too short"
        );
    }
    for i in 3..6 {
        let mut w = ok_w;
        w[i] -= 1;
        assert_eq!(
            check_moe_b2_lens([64, 64], [64, 64], [32, 32], [64, 64], w, [2, 2, 1], &cfg)
                .unwrap_err(),
            "moe_b2 shared expert weight buffer too short"
        );
    }
    for bad_r in [[1, 2, 1], [2, 1, 1], [2, 2, 0]] {
        assert_eq!(
            check_moe_b2_lens([64, 64], [64, 64], [32, 32], [64, 64], ok_w, bad_r, &cfg)
                .unwrap_err(),
            "moe_b2 routing/shexp_gate buffer too short"
        );
    }
}
