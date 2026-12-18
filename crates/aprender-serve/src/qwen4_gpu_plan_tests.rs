use super::{checked_gdn_state_elems, combine_errors, plan_gdn_step, plan_moe_step};

#[test]
fn plan_gdn_and_state_elems_refuse_every_mismatch_and_overflow() {
    assert_eq!(checked_gdn_state_elems(8, 32, 32).expect("valid"), 8192);
    assert!(checked_gdn_state_elems(usize::MAX, 2, 2)
        .unwrap_err()
        .contains("state_elems overflow"));

    assert_eq!(
        plan_gdn_step(2, 32, 8, 32, [64, 64, 256, 8, 8], true, true, 32, 32).expect("valid gdn"),
        (64, 256)
    );
    for (nk, dk, nv, dv, lens, dt_f32, a_f32, dt_b, a_b, needle) in [
        (
            usize::MAX,
            2,
            8,
            32,
            [0; 5],
            true,
            true,
            32,
            32,
            "qk size overflow",
        ),
        (
            2,
            32,
            usize::MAX,
            2,
            [0; 5],
            true,
            true,
            32,
            32,
            "v size overflow",
        ),
        (
            2,
            32,
            8,
            32,
            [63, 64, 256, 8, 8],
            true,
            true,
            32,
            32,
            "slice length mismatch",
        ),
        (
            2,
            32,
            8,
            32,
            [64, 63, 256, 8, 8],
            true,
            true,
            32,
            32,
            "slice length mismatch",
        ),
        (
            2,
            32,
            8,
            32,
            [64, 64, 255, 8, 8],
            true,
            true,
            32,
            32,
            "slice length mismatch",
        ),
        (
            2,
            32,
            8,
            32,
            [64, 64, 256, 7, 8],
            true,
            true,
            32,
            32,
            "slice length mismatch",
        ),
        (
            2,
            32,
            8,
            32,
            [64, 64, 256, 8, 7],
            true,
            true,
            32,
            32,
            "slice length mismatch",
        ),
        (
            2,
            32,
            8,
            32,
            [64, 64, 256, 8, 8],
            false,
            true,
            32,
            32,
            "must be F32",
        ),
        (
            2,
            32,
            8,
            32,
            [64, 64, 256, 8, 8],
            true,
            false,
            32,
            32,
            "must be F32",
        ),
        (
            2,
            32,
            8,
            32,
            [64, 64, 256, 8, 8],
            true,
            true,
            31,
            32,
            "must be F32",
        ),
        (
            2,
            32,
            8,
            32,
            [64, 64, 256, 8, 8],
            true,
            true,
            32,
            31,
            "must be F32",
        ),
    ] {
        let e = plan_gdn_step(nk, dk, nv, dv, lens, dt_f32, a_f32, dt_b, a_b).expect_err("refuse");
        assert!(e.contains(needle), "expected {needle} in {e}");
    }
}

#[test]
fn plan_moe_step_and_combine_errors_cover_all_guards_and_boundaries() {
    let q8_w = [4 * 32 * 2 * 34, 4 * 32 * 2 * 34, 4 * 64 * 34, 64 * 34];
    assert_eq!(
        plan_moe_step(true, true, 64, 32, 4, 2, [64, 2, 32], &[0, 3], q8_w).expect("exact Q8_0"),
        (64, 32, 4, 2, 64)
    );
    let q4_w = [4 * 256 * 144, 4 * 256 * 144, 4 * 256 * 144, 256 * 144];
    assert_eq!(
        plan_moe_step(false, true, 256, 256, 4, 2, [256, 2, 256], &[0, 3], q4_w)
            .expect("exact Q4K"),
        (256, 256, 4, 2, 512)
    );
    // Exact gridDim.y = 65535 boundary accepted; 65536 refused.
    let ids_max = vec![0u32; 65_535];
    assert_eq!(
        plan_moe_step(
            true,
            true,
            32,
            32,
            65_535,
            65_535,
            [32, 65_535, 32],
            &ids_max,
            [usize::MAX; 4]
        )
        .expect("tk=65535 valid")
        .3,
        65_535
    );
    for idx in 0..4 {
        let mut s8 = q8_w;
        s8[idx] -= 1;
        assert!(
            plan_moe_step(true, true, 64, 32, 4, 2, [64, 2, 32], &[0, 3], s8)
                .unwrap_err()
                .contains("shorter than expected")
        );
        let mut s4 = q4_w;
        s4[idx] -= 1;
        assert!(
            plan_moe_step(false, true, 256, 256, 4, 2, [256, 2, 256], &[0, 3], s4)
                .unwrap_err()
                .contains("shorter than expected")
        );
    }
    for (is_q8, valid_dt, ne, nf, nx, tk, lens, ids, needle) in [
        (
            true,
            false,
            64,
            32,
            4,
            2,
            [64, 2, 32],
            &[0u32, 1][..],
            "uniform Q8_0 or Q4_K",
        ),
        (
            true,
            true,
            64,
            32,
            0,
            1,
            [64, 1, 32],
            &[0],
            "top_k must be in 1..=",
        ),
        (
            true,
            true,
            64,
            32,
            4,
            0,
            [64, 0, 32],
            &[],
            "top_k must be in 1..=",
        ),
        (
            true,
            true,
            64,
            32,
            4,
            5,
            [64, 5, 32],
            &[0, 1, 2, 3, 0],
            "top_k must be in 1..=",
        ),
        (
            true,
            true,
            64,
            32,
            70_000,
            65_536,
            [64, 65_536, 32],
            &[0],
            "top_k must be in 1..=",
        ),
        (
            true,
            true,
            64,
            32,
            4,
            2,
            [63, 2, 32],
            &[0, 1],
            "slice length mismatch",
        ),
        (
            true,
            true,
            64,
            32,
            4,
            2,
            [64, 1, 32],
            &[0, 1],
            "slice length mismatch",
        ),
        (
            true,
            true,
            64,
            32,
            4,
            2,
            [64, 2, 31],
            &[0, 1],
            "slice length mismatch",
        ),
        (
            true,
            true,
            64,
            32,
            4,
            2,
            [64, 2, 32],
            &[0],
            "slice length mismatch",
        ),
        (
            true,
            true,
            64,
            32,
            4,
            2,
            [64, 2, 32],
            &[4, 1],
            "out of range",
        ),
        (
            true,
            true,
            (u32::MAX as usize) + 1,
            32,
            4,
            1,
            [0, 1, 32],
            &[0],
            "overflows u32",
        ),
        (
            true,
            true,
            64,
            (u32::MAX as usize) + 1,
            4,
            1,
            [64, 1, 0],
            &[0],
            "overflows u32",
        ),
        (
            true,
            true,
            64,
            32,
            (u32::MAX as usize) + 1,
            1,
            [64, 1, 32],
            &[0],
            "overflows u32",
        ),
        (true, true, 0, 32, 4, 1, [0, 1, 32], &[0], "not aligned"),
        (true, true, 64, 0, 4, 1, [64, 1, 0], &[0], "not aligned"),
        (true, true, 65, 32, 4, 1, [65, 1, 32], &[0], "not aligned"),
        (true, true, 64, 33, 4, 1, [64, 1, 33], &[0], "not aligned"),
        (
            false,
            true,
            128,
            256,
            4,
            1,
            [128, 1, 256],
            &[0],
            "not aligned",
        ),
        (
            false,
            true,
            256,
            128,
            4,
            1,
            [256, 1, 128],
            &[0],
            "not aligned",
        ),
        (
            true,
            true,
            1usize << 31,
            1usize << 31,
            4,
            1,
            [1usize << 31, 1, 1usize << 31],
            &[0],
            "overflow",
        ),
    ] {
        let e = plan_moe_step(is_q8, valid_dt, ne, nf, nx, tk, lens, ids, [usize::MAX; 4])
            .expect_err("refuse");
        assert!(e.contains(needle), "expected {needle} in {e}");
    }

    assert_eq!(combine_errors(Ok(()), Ok(9u32)).expect("ok"), 9);
    assert!(combine_errors::<()>(Err("l".into()), Ok(()))
        .unwrap_err()
        .contains("l"));
    assert!(combine_errors::<()>(Ok(()), Err("s".into()))
        .unwrap_err()
        .contains("s"));
    let both = combine_errors::<()>(Err("l".into()), Err("s".into())).unwrap_err();
    assert!(both.contains("l") && both.contains("stream sync also failed") && both.contains("s"));
}
