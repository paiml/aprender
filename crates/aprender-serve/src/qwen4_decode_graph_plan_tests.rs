use super::{
    buffer_len_table, check_buffer_lens, check_routing_ids, checked_slot_next, combine_errors,
    commit_checkpoint, finish_capture, new_checked, validate_max_seq, validate_routing_update,
    validate_runner_dims,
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

#[test]
fn new_checked_commit_checkpoint_buffer_table_and_finish_capture() {
    // new_checked: validates both runner dims and max_seq
    assert_eq!(
        new_checked(64, 96, 5, 3, 128).expect("valid"),
        (64, 96, 5, 3, 128)
    );
    assert_eq!(
        new_checked(0, 96, 5, 3, 128).unwrap_err(),
        "MoE dims must be positive multiples of 32"
    );
    assert_eq!(
        new_checked(64, 96, 0, 3, 128).unwrap_err(),
        "num_experts must be > 0 and top_k in 1..=65535"
    );
    assert_eq!(
        new_checked(64, 96, 5, 3, 0).unwrap_err(),
        "max_seq must be > 0"
    );
    // S2-S4 guard-order pins:
    assert_eq!(
        new_checked(0, 96, 5, 3, 0).unwrap_err(),
        "MoE dims must be positive multiples of 32"
    );
    assert_eq!(
        validate_runner_dims(0, 32, 0, 2).unwrap_err(),
        "MoE dims must be positive multiples of 32"
    );
    assert_eq!(
        validate_runner_dims(32, 4_294_901_696, 4, 2).unwrap_err(),
        "expert_bytes overflows u32"
    );

    // commit_checkpoint: missing checkpoint, overflow, exact max_seq boundary, and valid commit
    let mut none_cp: Option<u32> = None;
    assert_eq!(
        commit_checkpoint(&mut none_cp, 1, 16).unwrap_err(),
        "no active MTP checkpoint"
    );
    let mut exact_cp: Option<u32> = Some(14);
    assert_eq!(
        commit_checkpoint(&mut exact_cp, 2, 16).expect("exact boundary"),
        16
    );
    assert_eq!(exact_cp, None);
    let mut ov_cp: Option<u32> = Some(15);
    assert_eq!(
        commit_checkpoint(&mut ov_cp, 2, 16).unwrap_err(),
        "slot cursor exceeds max_seq"
    );
    assert_eq!(ov_cp, None, "take() clears checkpoint even on overflow");
    let mut ok_cp: Option<u32> = Some(10);
    assert_eq!(commit_checkpoint(&mut ok_cp, 3, 16).expect("ok"), 13);
    assert_eq!(ok_cp, None, "commit clears checkpoint");

    // buffer_len_table: distinct dims (ne=64, nf=96, nx=5, tk=3) so any field swap fails
    let tbl = buffer_len_table(64, 96, 5, 3).expect("valid table");
    let expected = [
        ("x", 64usize),
        ("out", 64),
        ("gate_exps", 5 * 96 * 2 * 34),
        ("up_exps", 5 * 96 * 2 * 34),
        ("down_exps", 5 * 64 * 3 * 34),
        ("top_ids", 3),
        ("top_weights", 3),
        ("hidden_mid", 3 * 96),
        ("shexp_hidden", 96),
        ("down_shexp", 64 * 3 * 34),
        ("shexp_gate", 1),
    ];
    assert_eq!(tbl, expected);

    // finish_capture: exact message and order for all 4 combinations
    assert_eq!(finish_capture(Ok(()), Ok(42u32)).expect("ok"), 42);
    assert_eq!(
        finish_capture::<u32>(Ok(()), Err("sync_fail".into())).unwrap_err(),
        "sync_fail"
    );
    assert_eq!(
        finish_capture::<u32>(Err("launch_fail".into()), Ok(1)).unwrap_err(),
        "launch_fail"
    );
    assert_eq!(
        finish_capture::<u32>(Err("launch_fail".into()), Err("sync_fail".into())).unwrap_err(),
        "launch_fail; secondary error: sync_fail"
    );

    // Fake-ops seam tests: apply_cursor_write leaves host pos unchanged on write Err
    // and passes `next` (not old `pos`) to the write closure (F3).
    let mut pos = 5u32;
    assert_eq!(
        super::apply_cursor_write::<&str>(&mut pos, 7, |_| Err("h2d_fail")).unwrap_err(),
        "h2d_fail"
    );
    assert_eq!(
        pos, 5,
        "host pos must not advance before device write succeeds"
    );
    assert_eq!(
        super::apply_cursor_write::<&str>(&mut pos, 7, |n| {
            if n == 7 {
                Ok(())
            } else {
                Err("wrong_arg")
            }
        }),
        Ok(7)
    );
    assert_eq!(pos, 7);

    // apply_routing_update: refuses [4, 0] before write, succeeds with unequal lens (F4/D),
    // and propagates write error (C).
    let mut wrote = false;
    let re = super::apply_routing_update::<String>(
        &[4, 0],
        2,
        2,
        2,
        4,
        || {
            wrote = true;
            Ok(())
        },
        |s| s,
    )
    .unwrap_err();
    assert!(re.contains("out of range"), "{re}");
    assert!(!wrote);

    super::apply_routing_update::<String>(
        &[0, 1],
        3,
        2,
        3,
        4,
        || {
            wrote = true;
            Ok(())
        },
        |s| s,
    )
    .expect("valid routing update with distinct ids/wts lens");
    assert!(wrote);

    let we = super::apply_routing_update::<String>(
        &[0, 1],
        3,
        2,
        3,
        4,
        || Err("write_boom".into()),
        |s| s,
    )
    .unwrap_err();
    assert_eq!(we, "write_boom");

    // run_capture_seq: happy trace + all 4 error branches (F5/H).
    let mut ctx = ();
    let trace = std::cell::RefCell::new(Vec::<&str>::new());
    let g = super::run_capture_seq::<(), u32, String>(
        &mut ctx,
        Ok(()),
        || {
            trace.borrow_mut().push("pre_sync");
            Ok(())
        },
        |_| trace.borrow_mut().push("reset"),
        || {
            trace.borrow_mut().push("begin");
            Ok(())
        },
        |_| {
            trace.borrow_mut().push("enqueue");
            Ok(())
        },
        || {
            trace.borrow_mut().push("end");
            Ok(99)
        },
        |s| s,
    )
    .expect("capture ok");
    assert_eq!(g, 99);
    assert_eq!(
        *trace.borrow(),
        vec!["pre_sync", "reset", "begin", "enqueue", "end"]
    );

    let t_val = std::cell::RefCell::new(Vec::<&str>::new());
    assert_eq!(
        super::run_capture_seq::<(), u32, String>(
            &mut ctx,
            Err("v_err".into()),
            || {
                t_val.borrow_mut().push("pre_sync");
                Ok(())
            },
            |_| t_val.borrow_mut().push("reset"),
            || Ok(()),
            |_| Ok(()),
            || Ok(1),
            |s| s,
        )
        .unwrap_err(),
        "v_err"
    );
    assert!(t_val.borrow().is_empty());

    let t_ps = std::cell::RefCell::new(Vec::<&str>::new());
    assert_eq!(
        super::run_capture_seq::<(), u32, String>(
            &mut ctx,
            Ok(()),
            || {
                t_ps.borrow_mut().push("pre_sync");
                Err("ps_err".into())
            },
            |_| t_ps.borrow_mut().push("reset"),
            || Ok(()),
            |_| Ok(()),
            || Ok(1),
            |s| s,
        )
        .unwrap_err(),
        "ps_err"
    );
    assert_eq!(*t_ps.borrow(), vec!["pre_sync"]);

    let t_bg = std::cell::RefCell::new(Vec::<&str>::new());
    assert_eq!(
        super::run_capture_seq::<(), u32, String>(
            &mut ctx,
            Ok(()),
            || Ok(()),
            |_| t_bg.borrow_mut().push("reset"),
            || {
                t_bg.borrow_mut().push("begin");
                Err("bg_err".into())
            },
            |_| {
                t_bg.borrow_mut().push("enqueue");
                Ok(())
            },
            || {
                t_bg.borrow_mut().push("end");
                Ok(1)
            },
            |s| s,
        )
        .unwrap_err(),
        "bg_err"
    );
    assert_eq!(*t_bg.borrow(), vec!["reset", "begin"]);

    // enqueue Err -> MUST still call end (capture never left open, H).
    let t_eq = std::cell::RefCell::new(Vec::<&str>::new());
    assert_eq!(
        super::run_capture_seq::<(), u32, String>(
            &mut ctx,
            Ok(()),
            || Ok(()),
            |_| {},
            || Ok(()),
            |_| {
                t_eq.borrow_mut().push("enqueue");
                Err("eq_err".into())
            },
            || {
                t_eq.borrow_mut().push("end");
                Ok(1)
            },
            |s| s,
        )
        .unwrap_err(),
        "eq_err"
    );
    assert_eq!(*t_eq.borrow(), vec!["enqueue", "end"]);

    // step_mtp_verify: accept, reject (verifying rollback ran, J), commit Err, rollback Err (F6).
    let (mut prop, mut acc, mut rb) = (0u64, 0u64, 0u64);
    assert_eq!(
        super::step_mtp_verify::<(), &str>(
            &mut ctx,
            7,
            7,
            &mut prop,
            &mut acc,
            &mut rb,
            |_| Ok(()),
            |_| Err("no")
        ),
        Ok(true)
    );
    assert_eq!((prop, acc, rb), (1, 1, 0));
    let mut rolled = false;
    assert_eq!(
        super::step_mtp_verify::<(), &str>(
            &mut ctx,
            7,
            8,
            &mut prop,
            &mut acc,
            &mut rb,
            |_| Err("no"),
            |_| {
                rolled = true;
                Ok(())
            }
        ),
        Ok(false)
    );
    assert!(rolled, "reject path must invoke rollback()");
    assert_eq!((prop, acc, rb), (2, 1, 1));
    assert_eq!(
        super::step_mtp_verify::<(), &str>(
            &mut ctx,
            7,
            7,
            &mut prop,
            &mut acc,
            &mut rb,
            |_| Err("boom"),
            |_| Ok(())
        ),
        Err("boom")
    );
    assert_eq!((prop, acc, rb), (3, 1, 1));
    let (mut p2, mut a2, mut r2) = (0u64, 0u64, 0u64);
    assert_eq!(
        super::step_mtp_verify::<(), &str>(
            &mut ctx,
            7,
            8,
            &mut p2,
            &mut a2,
            &mut r2,
            |_| Err("no"),
            |_| Err("rb_err")
        ),
        Err("rb_err")
    );
    assert_eq!((p2, a2, r2), (1, 0, 0));

    // Kill `top_ids.len() != -> <`, `top_wts_len != -> <`, and `draft == target -> >=`.
    assert!(super::validate_routing_update(&[0, 1, 2], 3, 2, 3, 4).is_err());
    assert!(super::validate_routing_update(&[0, 1], 4, 2, 3, 4).is_err());
    let mut rolled_gt = false;
    let (mut p3, mut a3, mut r3) = (0u64, 0u64, 0u64);
    assert_eq!(
        super::step_mtp_verify::<(), &str>(
            &mut ctx,
            8,
            7,
            &mut p3,
            &mut a3,
            &mut r3,
            |_| Err("must_not_commit"),
            |_| {
                rolled_gt = true;
                Ok(())
            }
        ),
        Ok(false)
    );
    assert!(rolled_gt, "draft > target must take rollback path");
    assert_eq!((p3, a3, r3), (1, 0, 1));
}
