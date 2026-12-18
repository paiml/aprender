use super::{
    check_buffer_lens, check_routing_ids, checked_slot_next, combine_errors, validate_max_seq,
    validate_routing_update, validate_runner_dims,
};

#[test]
fn runner_dims_refuses_zero_unaligned_and_grid_overflow() {
    assert_eq!(
        validate_runner_dims(32, 32, 4, 2).expect("ne=32 valid"),
        (32, 32, 4, 2)
    );
    assert_eq!(
        validate_runner_dims(64, 32, 4, 2).expect("valid dims"),
        (64, 32, 4, 2)
    );
    validate_runner_dims(64, 32, 256, 65_535).expect("max top_k");
    validate_runner_dims(126_322_560, 32, 4, 2).expect("exact u32 expert_bytes boundary");
    validate_runner_dims(32, 1_048_576, 4, 4096).expect("exact 2^32 top_k*n_ff boundary");
    for (ne, nf, nx, tk, needle) in [
        (0, 32, 4, 2, "multiples of 32"),
        (48, 32, 4, 2, "multiples of 32"),
        (65, 32, 4, 2, "multiples of 32"),
        (64, 0, 4, 2, "multiples of 32"),
        (64, 48, 4, 2, "multiples of 32"),
        (64, 33, 4, 2, "multiples of 32"),
        (64, 32, 0, 2, "num_experts"),
        (64, 32, 4, 0, "top_k"),
        (64, 32, 70_000, 65_536, "65535"),
        (126_322_592, 32, 4, 2, "expert_bytes overflows u32"),
        (
            4_042_383_904,
            4_294_901_696,
            4,
            1,
            "expert_bytes overflows u32",
        ),
        (32, 1_048_576, 4, 4097, "top_k * n_ff exceeds 2^32"),
        // 513 * 8_372_256 = 2^32 + 32 (smallest aligned multiple of 32 above 2^32)
        (32, 8_372_256, 4, 513, "top_k * n_ff exceeds 2^32"),
    ] {
        let e = validate_runner_dims(ne, nf, nx, tk).expect_err("must refuse");
        assert!(e.contains(needle), "expected {needle} in {e}");
    }
}

#[test]
fn routing_update_is_atomic_and_respects_sentinel() {
    check_routing_ids(&[0, 3, u32::MAX], 4).expect("num_experts-1 and u32::MAX valid");
    let e_oob = check_routing_ids(&[4, 0], 4).expect_err("== num_experts refused");
    assert!(e_oob.contains("out of range"), "{e_oob}");

    validate_routing_update(&[0, 3], 3, 2, 3, 4).expect("distinct buf lens valid");
    let e_id_len = validate_routing_update(&[0], 3, 2, 3, 4).expect_err("short top_ids");
    assert!(e_id_len.contains("length mismatch"), "{e_id_len}");
    let e_wt_len = validate_routing_update(&[0, 1], 2, 2, 3, 4).expect_err("short top_weights");
    assert!(e_wt_len.contains("length mismatch"), "{e_wt_len}");
    let e_bad_id = validate_routing_update(&[0, 4], 2, 2, 2, 4).expect_err("bad id");
    assert!(e_bad_id.contains("out of range"), "{e_bad_id}");
}

#[test]
fn buffer_lens_checks_all_11_slots_alignment_and_overflow() {
    let ok = [
        64,
        64,
        4 * 32 * 2 * 34,
        4 * 32 * 2 * 34,
        4 * 64 * 34,
        2,
        2,
        64,
        32,
        64 * 34,
        1,
    ];
    check_buffer_lens(
        32,
        32,
        4,
        2,
        [
            32,
            32,
            4 * 32 * 34,
            4 * 32 * 34,
            4 * 32 * 34,
            2,
            2,
            64,
            32,
            32 * 34,
            1,
        ],
    )
    .expect("ne=32 valid");
    check_buffer_lens(64, 32, 4, 2, ok).expect("exact 11 lens pass");
    for idx in 0..11 {
        let mut short = ok;
        short[idx] -= 1;
        let e = check_buffer_lens(64, 32, 4, 2, short).expect_err("slot too small");
        assert!(e.contains("too small"), "slot {idx}: {e}");
    }
    let huge = 1usize << 31;
    for (ne, nf, nx, tk, needle) in [
        (huge, huge, huge, 1, "size overflow"),
        // nx = 0 exercises sh_b overflow independently of gu_b
        (1usize << 33, 1usize << 33, 0, 1, "size overflow"),
        (64, 32, 1, usize::MAX, "size overflow"),
        (48, 32, 4, 2, "multiples of 32"),
        (65, 32, 4, 2, "multiples of 32"),
        (64, 48, 4, 2, "multiples of 32"),
        (64, 33, 4, 2, "multiples of 32"),
        (0, 32, 4, 2, "multiples of 32"),
        (64, 0, 4, 2, "multiples of 32"),
    ] {
        let e = check_buffer_lens(ne, nf, nx, tk, [usize::MAX; 11]).expect_err("must refuse");
        assert!(e.contains(needle), "expected {needle} in {e}");
    }
}

#[test]
fn slot_cursor_and_combine_errors_preserve_boundaries_and_both_errs() {
    assert_eq!(validate_max_seq(1).expect("max_seq=1 valid"), 1);
    assert_eq!(validate_max_seq(0).unwrap_err(), "max_seq must be > 0");
    assert_eq!(checked_slot_next(14, 2, 16).expect("exact boundary"), 16);
    assert!(checked_slot_next(15, 2, 16)
        .unwrap_err()
        .contains("exceeds max_seq"));
    assert!(checked_slot_next(u32::MAX, 1, u32::MAX)
        .unwrap_err()
        .contains("exceeds max_seq"));

    assert_eq!(combine_errors(Ok(()), Ok(7u32)).expect("ok"), 7);
    assert!(combine_errors::<()>(Err("e1".into()), Ok(()))
        .unwrap_err()
        .contains("e1"));
    assert!(combine_errors::<()>(Ok(()), Err("e2".into()))
        .unwrap_err()
        .contains("e2"));
    let both = combine_errors::<()>(Err("e1".into()), Err("e2".into())).unwrap_err();
    assert_eq!(both, "e1; secondary error: e2");
}
