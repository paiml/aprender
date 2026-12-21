use super::{
    build_qsa_rope_tables, checked_gdn_state_elems, combine_launch_sync_generic, dtype_tag_for,
    gdn_f32_flags, get_or_init_moe_slot, lm_head_bf16_kernel_args, moe_cache_slot, plan_gdn_step,
    plan_lm_head_init, plan_lm_head_step, plan_moe_step, plan_q8_matvec, plan_qsa_init,
    plan_qsa_step, q8_gemv1_kernel_args, select_layer, select_qsa_layer,
    supports_lm_head_gpu_for_reader, supports_lm_head_gpu_spec, supports_moe_gpu_for_reader,
    supports_moe_gpu_qtypes, supports_q8_matvec_spec, to_u32_dim, Bf16WeightPtr, F32InputPtr,
    F32OutPtr, LmHeadDims, Q8WeightPtr, Qwen4WeightDtype,
};

#[test]
fn plan_gdn_and_state_elems_refuse_every_mismatch_and_overflow() {
    assert_eq!(checked_gdn_state_elems(8, 32, 32).expect("valid"), 8192);
    // Distinct dk != dv kills `v.checked_mul(dk)` -> `v.checked_mul(dv)`.
    assert_eq!(checked_gdn_state_elems(2, 4, 8).expect("dk!=dv"), 64);
    assert_eq!(to_u32_dim(42, "dim").expect("u32 ok"), 42);
    assert_eq!(
        to_u32_dim(u32::MAX as usize, "dim").expect("u32::MAX boundary ok"),
        u32::MAX
    );
    assert_eq!(
        to_u32_dim(u32::MAX as usize + 1, "dim").unwrap_err(),
        "dim overflows u32"
    );
    assert_eq!(dtype_tag_for(Qwen4WeightDtype::Q8_0), 1);
    assert_eq!(dtype_tag_for(Qwen4WeightDtype::Q4K), 2);
    for other in [
        Qwen4WeightDtype::F32,
        Qwen4WeightDtype::F16,
        Qwen4WeightDtype::IQ4NL,
        Qwen4WeightDtype::BF16,
    ] {
        assert_eq!(dtype_tag_for(other), 0);
    }
    assert_eq!(dtype_tag_for(Qwen4WeightDtype::Q5K), 3);
    assert_eq!(dtype_tag_for(Qwen4WeightDtype::Q6K), 4);
    assert_eq!(dtype_tag_for(Qwen4WeightDtype::IQ4XS), 5);
    assert_eq!(
        gdn_f32_flags(Qwen4WeightDtype::F32, Qwen4WeightDtype::F32),
        (true, true)
    );
    assert_eq!(
        gdn_f32_flags(Qwen4WeightDtype::F16, Qwen4WeightDtype::F32),
        (false, true)
    );
    assert_eq!(
        gdn_f32_flags(Qwen4WeightDtype::F32, Qwen4WeightDtype::Q8_0),
        (true, false)
    );
    assert_eq!(
        gdn_f32_flags(Qwen4WeightDtype::BF16, Qwen4WeightDtype::Q4K),
        (false, false)
    );
    let blocks = [10u32, 20u32];
    assert_eq!(select_layer(&blocks, 0, Some(true)), Ok(&10));
    assert_eq!(select_layer(&blocks, 1, None), Ok(&20));
    assert_eq!(
        select_layer(&blocks, 2, None).unwrap_err(),
        "invalid layer index"
    );
    assert_eq!(
        select_layer(&blocks, 1, Some(false)).unwrap_err(),
        "layer is not GDN"
    );
    assert!(checked_gdn_state_elems(usize::MAX, 2, 2)
        .unwrap_err()
        .contains("state_elems overflow"));
    assert!(checked_gdn_state_elems(1usize << 32, 1usize << 32, 1)
        .unwrap_err()
        .contains("state_elems overflow"));
    assert!(
        checked_gdn_state_elems(1usize << 32, 1usize << 16, 1usize << 17)
            .unwrap_err()
            .contains("state_elems overflow")
    );

    // combine_launch_sync_generic preserves original error variant on single-side error.
    #[derive(Debug, PartialEq, Eq)]
    enum E {
        A,
        B,
        Wrapped(String),
    }
    impl std::fmt::Display for E {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "{self:?}")
        }
    }
    assert_eq!(
        combine_launch_sync_generic(Ok(()), Ok(()), E::Wrapped),
        Ok(())
    );
    assert_eq!(
        combine_launch_sync_generic(Err(E::A), Ok(()), E::Wrapped),
        Err(E::A)
    );
    assert_eq!(
        combine_launch_sync_generic(Ok(()), Err(E::B), E::Wrapped),
        Err(E::B)
    );
    let both = combine_launch_sync_generic(Err(E::A), Err(E::B), E::Wrapped).unwrap_err();
    assert!(
        matches!(both, E::Wrapped(ref s) if s.contains("A") && s.contains("stream sync also failed") && s.contains("B"))
    );

    assert_eq!(
        plan_gdn_step(2, 32, 8, 32, [64, 64, 256, 8, 8], true, true, 32, 32).expect("valid gdn"),
        (64, 256)
    );
    // Distinct dk != dv kills `nk*dk` <-> `nk*dv` and `nv*dv` <-> `nv*dk` swaps.
    assert_eq!(
        plan_gdn_step(2, 16, 8, 32, [32, 32, 256, 8, 8], true, true, 32, 32).expect("dk<dv"),
        (32, 256)
    );
    assert_eq!(
        plan_gdn_step(2, 32, 8, 16, [64, 64, 128, 8, 8], true, true, 32, 32).expect("dk>dv"),
        (64, 128)
    );
    let nv_ovf = 1usize << 62;
    assert!(plan_gdn_step(
        1,
        1,
        nv_ovf,
        1,
        [1, 1, nv_ovf, nv_ovf, nv_ovf],
        true,
        true,
        0,
        0
    )
    .unwrap_err()
    .contains("nv byte size overflow"));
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
    let q8 = [1u8; 4];
    let q4 = [2u8; 4];
    let q8_w = [4 * 32 * 2 * 34, 4 * 32 * 2 * 34, 4 * 64 * 34, 64 * 34];
    assert_eq!(
        plan_moe_step(q8, 64, 32, 4, 2, [64, 2, 32], &[0, 3], q8_w).expect("exact Q8_0"),
        (64, 32, 4, 2, 64)
    );
    let q4_w = [4 * 256 * 144, 4 * 256 * 144, 4 * 256 * 144, 256 * 144];
    assert_eq!(
        plan_moe_step(q4, 256, 256, 4, 2, [256, 2, 256], &[0, 3], q4_w).expect("exact Q4K"),
        (256, 256, 4, 2, 512)
    );
    let ids_max = vec![0u32; 65_535];
    assert_eq!(
        plan_moe_step(
            q8,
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
        assert!(plan_moe_step(q8, 64, 32, 4, 2, [64, 2, 32], &[0, 3], s8)
            .unwrap_err()
            .contains("shorter than expected"));
        let mut s4 = q4_w;
        s4[idx] -= 1;
        assert!(
            plan_moe_step(q4, 256, 256, 4, 2, [256, 2, 256], &[0, 3], s4)
                .unwrap_err()
                .contains("shorter than expected")
        );
    }
    for (dts, ne, nf, nx, tk, lens, ids, needle) in [
        (
            [0, 0, 0, 0],
            64,
            32,
            4,
            2,
            [64, 2, 32],
            &[0u32, 1][..],
            "uniform Q8_0/Q4_K or UD-Q4_K_M",
        ),
        (
            [1, 2, 1, 1],
            64,
            32,
            4,
            2,
            [64, 2, 32],
            &[0, 1],
            "uniform Q8_0/Q4_K or UD-Q4_K_M",
        ),
        (
            [1, 1, 2, 1],
            64,
            32,
            4,
            2,
            [64, 2, 32],
            &[0, 1],
            "uniform Q8_0/Q4_K or UD-Q4_K_M",
        ),
        (
            [1, 1, 1, 2],
            64,
            32,
            4,
            2,
            [64, 2, 32],
            &[0, 1],
            "uniform Q8_0/Q4_K or UD-Q4_K_M",
        ),
        (q8, 64, 32, 0, 1, [64, 1, 32], &[0], "top_k must be in 1..="),
        (q8, 64, 32, 4, 0, [64, 0, 32], &[], "top_k must be in 1..="),
        (
            q8,
            64,
            32,
            4,
            5,
            [64, 5, 32],
            &[0, 1, 2, 3, 0],
            "top_k must be in 1..=",
        ),
        (
            q8,
            64,
            32,
            70_000,
            65_536,
            [64, 65_536, 32],
            &[0],
            "top_k must be in 1..=",
        ),
        (
            q8,
            64,
            32,
            4,
            2,
            [63, 2, 32],
            &[0, 1],
            "slice length mismatch",
        ),
        (
            q8,
            64,
            32,
            4,
            2,
            [64, 1, 32],
            &[0, 1],
            "slice length mismatch",
        ),
        (
            q8,
            64,
            32,
            4,
            2,
            [64, 2, 31],
            &[0, 1],
            "slice length mismatch",
        ),
        (q8, 64, 32, 4, 2, [64, 2, 32], &[0], "slice length mismatch"),
        (q8, 64, 32, 4, 2, [64, 2, 32], &[4, 1], "out of range"),
        (
            q8,
            (u32::MAX as usize) + 1,
            32,
            4,
            1,
            [0, 1, 32],
            &[0],
            "overflows u32",
        ),
        (
            q8,
            64,
            (u32::MAX as usize) + 1,
            4,
            1,
            [64, 1, 0],
            &[0],
            "overflows u32",
        ),
        (
            q8,
            64,
            32,
            (u32::MAX as usize) + 1,
            1,
            [64, 1, 32],
            &[0],
            "overflows u32",
        ),
        (q8, 0, 32, 4, 1, [0, 1, 32], &[0], "not aligned"),
        (q8, 64, 0, 4, 1, [64, 1, 0], &[0], "not aligned"),
        (q8, 65, 32, 4, 1, [65, 1, 32], &[0], "not aligned"),
        (q8, 64, 33, 4, 1, [64, 1, 33], &[0], "not aligned"),
        (q4, 128, 256, 4, 1, [128, 1, 256], &[0], "not aligned"),
        (q4, 256, 128, 4, 1, [256, 1, 128], &[0], "not aligned"),
        (
            q8,
            1usize << 31,
            1usize << 31,
            4,
            1,
            [1usize << 31, 1, 1usize << 31],
            &[0],
            "overflow",
        ),
    ] {
        let e = plan_moe_step(dts, ne, nf, nx, tk, lens, ids, [usize::MAX; 4]).expect_err("refuse");
        assert!(e.contains(needle), "expected {needle} in {e}");
    }
}

#[test]
fn moe_family_gdn_select_exec_step_and_launch_then_sync_ordering() {
    use super::{
        combine_launch_sync_generic, exec_step_and_read, run_launch_then_sync,
        run_two_launches_then_sync, select_gdn_layer, select_moe_family, Qwen4WeightDtype,
    };
    assert_eq!(
        select_moe_family(Qwen4WeightDtype::Q8_0, || "q8", || "q4k"),
        Ok("q8")
    );
    assert_eq!(
        select_moe_family(Qwen4WeightDtype::Q4K, || "q8", || "q4k"),
        Ok("q4k")
    );
    for other in [
        Qwen4WeightDtype::F32,
        Qwen4WeightDtype::F16,
        Qwen4WeightDtype::Q5K,
        Qwen4WeightDtype::Q6K,
        Qwen4WeightDtype::IQ4NL,
        Qwen4WeightDtype::IQ4XS,
        Qwen4WeightDtype::BF16,
    ] {
        assert!(
            select_moe_family(other, || "q8", || "q4k").is_err(),
            "{other:?} must be refused"
        );
    }

    // select_gdn_layer checks both layer bounds and GDN state presence.
    let blks = ["b0", "b1"];
    let states = [Some(100u32), None];
    assert_eq!(select_gdn_layer(&blks, &states, 0), Ok((&"b0", &100u32)));
    assert_eq!(
        select_gdn_layer(&blks, &states, 1).unwrap_err(),
        "layer is not GDN"
    );
    assert_eq!(
        select_gdn_layer(&blks, &states, 2).unwrap_err(),
        "invalid layer index"
    );

    // exec_step_and_read: failing launch_sync skips readback and leaves steps unchanged.
    let mut steps = 0u64;
    let mut read_called = false;
    let e1 = exec_step_and_read::<u32, &str>(
        Err("launch_err"),
        || {
            read_called = true;
            Ok(99)
        },
        &mut steps,
    )
    .unwrap_err();
    assert_eq!(e1, "launch_err");
    assert!(!read_called);
    assert_eq!(steps, 0);

    // Failing read leaves steps unchanged; Ok increments steps and returns output.
    let e2 = exec_step_and_read::<u32, &str>(Ok(()), || Err("read_err"), &mut steps).unwrap_err();
    assert_eq!(e2, "read_err");
    assert_eq!(steps, 0);
    assert_eq!(
        exec_step_and_read::<u32, &str>(Ok(()), || Ok(42), &mut steps),
        Ok(42)
    );
    assert_eq!(steps, 1);

    // Exact full-string assertion kills `{e}` <-> `{se}` swap.
    let err = combine_launch_sync_generic::<String>(
        Err("launch_boom".into()),
        Err("sync_boom".into()),
        |s| s,
    )
    .expect_err("both fail");
    assert_eq!(err, "launch_boom; stream sync also failed: sync_boom");

    // Single launch-then-sync ordering: sync ALWAYS runs after launch even on launch Err.
    let order = std::cell::RefCell::new(Vec::<&str>::new());
    let r = run_launch_then_sync::<String>(
        || {
            order.borrow_mut().push("launch");
            Err("launch_fail".into())
        },
        || {
            order.borrow_mut().push("sync");
            Err("sync_fail".into())
        },
        |s| s,
    )
    .expect_err("both");
    assert_eq!(*order.borrow(), vec!["launch", "sync"]);
    assert_eq!(r, "launch_fail; stream sync also failed: sync_fail");

    // Two launches-then-sync: when l1 fails, l2 is skipped and sync STILL runs!
    let order2 = std::cell::RefCell::new(Vec::<&str>::new());
    let r2 = run_two_launches_then_sync::<String>(
        || {
            order2.borrow_mut().push("l1");
            Err("l1_fail".into())
        },
        || {
            order2.borrow_mut().push("l2");
            Ok(())
        },
        || {
            order2.borrow_mut().push("sync");
            Ok(())
        },
        |s| s,
    )
    .expect_err("l1 fails");
    assert_eq!(*order2.borrow(), vec!["l1", "sync"]);
    assert_eq!(r2, "l1_fail");

    let order3 = std::cell::RefCell::new(Vec::<&str>::new());
    run_two_launches_then_sync::<String>(
        || {
            order3.borrow_mut().push("l1");
            Ok(())
        },
        || {
            order3.borrow_mut().push("l2");
            Ok(())
        },
        || {
            order3.borrow_mut().push("sync");
            Ok(())
        },
        |s| s,
    )
    .expect("all ok");
    assert_eq!(*order3.borrow(), vec!["l1", "l2", "sync"]);

    // Exact MoE kernel-pair names (Q8_0 vs Q4_K distinct) & gate/up arg order.
    assert_eq!(
        super::moe_kernel_names(Qwen4WeightDtype::Q8_0),
        Ok((
            "qwen4_moe_indirect_gate_up_swiglu_q8_0",
            "qwen4_moe_indirect_down_shared_q8_0",
        ))
    );
    assert_eq!(
        super::moe_kernel_names(Qwen4WeightDtype::Q4K),
        Ok((
            "qwen4_moe_indirect_gate_up_swiglu_q4k",
            "qwen4_moe_indirect_down_shared_q4k",
        ))
    );
    assert_eq!(
        super::moe_kernel_names(Qwen4WeightDtype::F32),
        Err("MoE GPU kernel requires Q8_0 or Q4K".to_string())
    );
    assert_eq!(
        super::moe_gate_up_args("x", "gate", "up", "ids", "mid"),
        ["x", "gate", "up", "ids", "mid"]
    );

    // Per-expert bytes or mid_n (= tk * nf) > u32::MAX must be refused before kernel u32 wrap/panic.
    // Q8_0: 65536 * (65536/32) * 34 = 4_563_402_752 > u32::MAX.
    assert_eq!(
        plan_moe_step(
            [1, 1, 1, 1],
            65_536,
            65_536,
            2,
            1,
            [65_536, 1, 65_536],
            &[0],
            [usize::MAX; 4],
        ),
        Err("MoE per-expert or mid size overflows u32".to_string())
    );
    // Q4_K: 131072 * (131072/256) * 144 = 9_663_676_416 > u32::MAX.
    assert_eq!(
        plan_moe_step(
            [2, 2, 2, 2],
            131_072,
            131_072,
            2,
            1,
            [131_072, 1, 131_072],
            &[0],
            [usize::MAX; 4],
        ),
        Err("MoE per-expert or mid size overflows u32".to_string())
    );
    // mid_n = tk * nf = 44 * 100_000_000 = 4_400_000_000 > u32::MAX refused; tk = 42 accepted.
    assert_eq!(
        plan_moe_step(
            [1, 1, 1, 1],
            32,
            100_000_000,
            256,
            44,
            [32, 44, 100_000_000],
            &(0u32..44).collect::<Vec<_>>(),
            [usize::MAX; 4],
        ),
        Err("MoE per-expert or mid size overflows u32".to_string())
    );
    assert!(plan_moe_step(
        [1, 1, 1, 1],
        32,
        100_000_000,
        256,
        42,
        [32, 42, 100_000_000],
        &(0u32..42).collect::<Vec<_>>(),
        [usize::MAX; 4],
    )
    .is_ok());
}

#[test]
fn select_qsa_layer_and_plan_qsa_init_boundaries() {
    let blocks = [10u8, 20u8];
    let caches: [Option<u32>; 2] = [None, Some(99)];
    assert_eq!(select_qsa_layer(&blocks, &caches, 1), Ok((&20u8, &99u32)));
    assert_eq!(
        select_qsa_layer(&blocks, &caches, 0),
        Err("layer is not QSA".to_string())
    );
    assert_eq!(
        select_qsa_layer(&blocks, &caches, 2),
        Err("invalid layer index".to_string())
    );

    assert_eq!(
        plan_qsa_init(16, 2, 256, 64, 4096),
        Ok((16, 2, 256, 64, 4096, 4096 * 2 * 256))
    );
    assert_eq!(plan_qsa_init(2, 2, 32, 32, 1), Ok((2, 2, 32, 32, 1, 64)));
    assert_eq!(
        plan_qsa_init(1, 1, 512, 512, 2),
        Ok((1, 1, 512, 512, 2, 1024))
    );

    for (label, res, needle) in [
        ("nh=0", plan_qsa_init(0, 2, 32, 16, 8), "GQA head counts"),
        ("nkv=0", plan_qsa_init(4, 0, 32, 16, 8), "GQA head counts"),
        (
            "nh%nkv!=0",
            plan_qsa_init(15, 2, 32, 16, 8),
            "GQA head counts",
        ),
        ("hd=16", plan_qsa_init(4, 2, 16, 16, 8), "pow2 in 32..=512"),
        (
            "hd=1024",
            plan_qsa_init(4, 2, 1024, 16, 8),
            "pow2 in 32..=512",
        ),
        (
            "hd=192",
            plan_qsa_init(4, 2, 192, 16, 8),
            "pow2 in 32..=512",
        ),
        ("rot=0", plan_qsa_init(4, 2, 32, 0, 8), "rotary_dim"),
        ("rot=15", plan_qsa_init(4, 2, 32, 15, 8), "rotary_dim"),
        ("rot>hd", plan_qsa_init(4, 2, 32, 64, 8), "rotary_dim"),
        ("max_seq=0", plan_qsa_init(4, 2, 32, 16, 0), "max_seq"),
        (
            "nh+nkv u32 overflow",
            plan_qsa_init(u32::MAX as usize, 1, 32, 16, 1),
            "overflow u32",
        ),
        (
            "nh*hd u32 overflow",
            plan_qsa_init(1 << 25, 1, 256, 16, 1),
            "overflow u32",
        ),
        (
            "kv u32 overflow",
            plan_qsa_init(4, 2, 256, 16, u32::MAX as usize),
            "KV cache size overflows u32",
        ),
    ] {
        let e = res.expect_err(label);
        assert!(e.contains(needle), "{label}: got {e:?}");
    }
}

#[test]
fn build_qsa_rope_tables_and_plan_qsa_step_boundaries() {
    let (cos, sin) = build_qsa_rope_tables(3, 4, 10_000.0).expect("rope tables");
    assert_eq!(cos.len(), 12);
    assert_eq!(sin.len(), 12);
    // pos = 0: cos = 1, sin = 0
    for i in 0..4 {
        assert!((cos[i] - 1.0).abs() < 1e-6);
        assert!(sin[i].abs() < 1e-6);
    }
    // pos = 1: j = 0 -> angle 1.0; j = 1 -> angle 10_000^(-0.5) = 0.01; mirrored across half=2
    let (s0, c0) = 1.0_f64.sin_cos();
    let (s1, c1) = 0.01_f64.sin_cos();
    assert!((cos[4] - c0 as f32).abs() < 1e-6);
    assert!((cos[6] - c0 as f32).abs() < 1e-6);
    assert!((sin[4] - s0 as f32).abs() < 1e-6);
    assert!((sin[6] - s0 as f32).abs() < 1e-6);
    assert!((cos[5] - c1 as f32).abs() < 1e-6);
    assert!((cos[7] - c1 as f32).abs() < 1e-6);
    assert!((sin[5] - s1 as f32).abs() < 1e-6);
    assert!((sin[7] - s1 as f32).abs() < 1e-6);

    for (label, res) in [
        ("max_seq=0", build_qsa_rope_tables(0, 4, 10_000.0)),
        ("rot=0", build_qsa_rope_tables(4, 0, 10_000.0)),
        ("rot=3", build_qsa_rope_tables(4, 3, 10_000.0)),
        ("theta=0", build_qsa_rope_tables(4, 4, 0.0)),
        ("theta<0", build_qsa_rope_tables(4, 4, -10.0)),
        ("theta=nan", build_qsa_rope_tables(4, 4, f64::NAN)),
        ("theta=inf", build_qsa_rope_tables(4, 4, f64::INFINITY)),
        ("overflow", build_qsa_rope_tables(usize::MAX, 2, 10_000.0)),
    ] {
        assert!(res.is_err(), "{label} must fail");
    }

    assert_eq!(
        plan_qsa_step(4, 2, 32, 16, 15, [128, 64, 64, 128], true, true, 128, 128),
        Ok((128, 64))
    );
    for (label, res, needle) in [
        (
            "pos==max_seq",
            plan_qsa_step(4, 2, 32, 16, 16, [128, 64, 64, 128], true, true, 128, 128),
            "out of range",
        ),
        (
            "bad q",
            plan_qsa_step(4, 2, 32, 16, 0, [127, 64, 64, 128], true, true, 128, 128),
            "slice length mismatch",
        ),
        (
            "bad k",
            plan_qsa_step(4, 2, 32, 16, 0, [128, 63, 64, 128], true, true, 128, 128),
            "slice length mismatch",
        ),
        (
            "bad v",
            plan_qsa_step(4, 2, 32, 16, 0, [128, 64, 63, 128], true, true, 128, 128),
            "slice length mismatch",
        ),
        (
            "bad gate",
            plan_qsa_step(4, 2, 32, 16, 0, [128, 64, 64, 127], true, true, 128, 128),
            "slice length mismatch",
        ),
        (
            "qn !f32",
            plan_qsa_step(4, 2, 32, 16, 0, [128, 64, 64, 128], false, true, 128, 128),
            "must be F32",
        ),
        (
            "kn !f32",
            plan_qsa_step(4, 2, 32, 16, 0, [128, 64, 64, 128], true, false, 128, 128),
            "must be F32",
        ),
        (
            "short qn",
            plan_qsa_step(4, 2, 32, 16, 0, [128, 64, 64, 128], true, true, 127, 128),
            "must be F32",
        ),
        (
            "short kn",
            plan_qsa_step(4, 2, 32, 16, 0, [128, 64, 64, 128], true, true, 128, 127),
            "must be F32",
        ),
        (
            "q overflow",
            plan_qsa_step(usize::MAX, 2, 2, 16, 0, [0, 4, 4, 0], true, true, 8, 8),
            "q size overflow",
        ),
        (
            "kv overflow",
            plan_qsa_step(4, usize::MAX, 2, 16, 0, [8, 0, 0, 8], true, true, 8, 8),
            "kv size overflow",
        ),
    ] {
        let e = res.expect_err(label);
        assert!(e.contains(needle), "{label}: got {e:?}");
    }
}

#[test]
fn supports_moe_gpu_qtypes_and_reader_pin_uniform_quant_and_alignment() {
    assert!(supports_moe_gpu_qtypes([8, 8, 8, 8], 64, 32));
    assert!(supports_moe_gpu_qtypes([12, 12, 12, 12], 512, 256));
    assert!(!supports_moe_gpu_qtypes([0, 0, 0, 0], 256, 256));
    assert!(!supports_moe_gpu_qtypes([8, 12, 8, 8], 256, 256));
    assert!(!supports_moe_gpu_qtypes([8, 8, 8, 12], 256, 256));
    assert!(!supports_moe_gpu_qtypes([8, 8, 8, 8], 48, 32));
    assert!(!supports_moe_gpu_qtypes([8, 8, 8, 8], 64, 48));
    assert!(!supports_moe_gpu_qtypes([12, 12, 12, 12], 128, 256));
    assert!(!supports_moe_gpu_qtypes([12, 12, 12, 12], 256, 128));
    assert!(!supports_moe_gpu_qtypes([8, 8, 8, 8], 0, 32));
    assert!(!supports_moe_gpu_qtypes([8, 8, 8, 8], 32, 0));

    // Reader-level check on synthetic GGUF with Q8_0 (layer 0) vs F32 (layer 1) vs missing (layer 2).
    use crate::gguf::qwen4_split_reader::Qwen4SplitReader;
    use crate::gguf::test_factory::GGUFBuilder;
    let dir = std::env::temp_dir().join(format!("q4_moe_qtype_rdr_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    let path = dir.join("m.gguf");
    let q8_bytes = vec![0u8; 34 * 2 * 32];
    let f32_vals = vec![0.0f32; 32 * 32];
    let mut gb = GGUFBuilder::new()
        .add_string("general.architecture", "qwen4exp")
        .add_u32("split.no", 0)
        .add_u32("split.count", 1)
        .add_u32("split.tensors.count", 24)
        .add_q8_0_tensor("blk.0.ffn_gate_exps.weight", &[2, 32, 32], &q8_bytes)
        .add_q8_0_tensor("blk.0.ffn_up_exps.weight", &[2, 32, 32], &q8_bytes)
        .add_q8_0_tensor("blk.0.ffn_down_exps.weight", &[2, 32, 32], &q8_bytes)
        .add_q8_0_tensor(
            "blk.0.ffn_down_shexp.weight",
            &[32, 32],
            &q8_bytes[..34 * 32],
        )
        .add_f32_tensor("blk.1.ffn_gate_exps.weight", &[1, 32, 32], &f32_vals)
        .add_f32_tensor("blk.1.ffn_up_exps.weight", &[1, 32, 32], &f32_vals)
        .add_f32_tensor("blk.1.ffn_down_exps.weight", &[1, 32, 32], &f32_vals)
        .add_f32_tensor("blk.1.ffn_down_shexp.weight", &[32, 32], &f32_vals);
    // Layers 2..=5: each replaces exactly one of the 4 MoE tensors with F32 (kills any ks[] swap).
    let names = [
        "ffn_gate_exps.weight",
        "ffn_up_exps.weight",
        "ffn_down_exps.weight",
        "ffn_down_shexp.weight",
    ];
    for (bad_idx, layer) in (2..=5usize).enumerate() {
        for (i, suffix) in names.iter().enumerate() {
            let key = format!("blk.{layer}.{suffix}");
            gb = if i == bad_idx {
                if i == 3 {
                    gb.add_f32_tensor(&key, &[32, 32], &f32_vals)
                } else {
                    gb.add_f32_tensor(&key, &[1, 32, 32], &f32_vals)
                }
            } else if i == 3 {
                gb.add_q8_0_tensor(&key, &[32, 32], &q8_bytes[..34 * 32])
            } else {
                gb.add_q8_0_tensor(&key, &[2, 32, 32], &q8_bytes)
            };
        }
    }
    let bytes = gb.build();
    std::fs::write(&path, bytes).expect("write");
    let rdr = Qwen4SplitReader::open_from_shard(&path).expect("open");
    assert!(supports_moe_gpu_for_reader(&rdr, 0, 32, 32));
    assert!(!supports_moe_gpu_for_reader(&rdr, 0, 48, 32));
    for bad_layer in 1..=5 {
        assert!(
            !supports_moe_gpu_for_reader(&rdr, bad_layer, 32, 32),
            "layer {bad_layer} (F32 / mixed-qtype) must be refused"
        );
    }
    assert!(
        !supports_moe_gpu_for_reader(&rdr, 6, 32, 32),
        "missing layer 6 must be refused"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn supports_lm_head_gpu_and_plan_step_pin_all_boundaries() {
    assert!(supports_lm_head_gpu_spec(30, &[16, 32], 32));
    assert!(!supports_lm_head_gpu_spec(0, &[16, 32], 32));
    assert!(!supports_lm_head_gpu_spec(1, &[16, 32], 32));
    assert!(!supports_lm_head_gpu_spec(8, &[16, 32], 32));
    assert!(!supports_lm_head_gpu_spec(30, &[16], 32));
    assert!(!supports_lm_head_gpu_spec(30, &[1, 16, 32], 32));
    assert!(!supports_lm_head_gpu_spec(30, &[0, 32], 32));
    assert!(!supports_lm_head_gpu_spec(30, &[16, 0], 0));
    assert!(!supports_lm_head_gpu_spec(30, &[16, 31], 32));
    assert!(!supports_lm_head_gpu_spec(30, &[1 << 20, 1 << 11], 1 << 11));
    assert!(supports_lm_head_gpu_spec(
        30,
        &[1 << 20, (1 << 11) - 1],
        (1 << 11) - 1
    ));
    let (mut pw, mut px, mut po) = (
        Bf16WeightPtr(0x1111_0001),
        F32InputPtr(0x2222_0002),
        F32OutPtr(0x3333_0003),
    );
    let args = lm_head_bf16_kernel_args(&mut pw, &mut px, &mut po);
    // SAFETY: Each slot points directly at the local u64 field of pw/px/po above.
    let vals = unsafe {
        [
            *(args[0].cast::<u64>()),
            *(args[1].cast::<u64>()),
            *(args[2].cast::<u64>()),
        ]
    };
    assert_eq!(vals, [0x1111_0001, 0x2222_0002, 0x3333_0003]);
    // Pin the entire impl Kernel for Qwen4Bf16GemvKernel body verbatim in default CI (no cuda feature)
    // so any mutation to .param order, load_param_u64, row/k2/k4/r4 strides, BF16 shift/shared handoff,
    // FMA operands, warp shuffle reduction, k+=32 step, or store target fails immediately.
    let kernel_src = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../aprender-gpu/src/kernels/fused/qwen4_lm_head_bf16.rs"),
    )
    .expect("read qwen4_lm_head_bf16.rs");
    let k_start = kernel_src
        .find("impl Kernel for Qwen4Bf16GemvKernel {")
        .expect("impl Kernel for Qwen4Bf16GemvKernel");
    let k_end = kernel_src[k_start..]
        .find("\n}\n")
        .map(|i| k_start + i + 2)
        .expect("end of impl Kernel for Qwen4Bf16GemvKernel");
    let expected_kernel_impl = concat!(
        "impl Kernel for Qwen4Bf16GemvKernel {\n",
        "    fn name(&self) -> &str { \"qwen4_bf16_gemv\" }\n",
        "    fn build_ptx(&self) -> PtxKernel {\n",
        "        let (rows, cols) = (self.rows, self.cols);\n",
        "        PtxKernel::new(self.name())\n",
        "            .param(PtxType::U64, \"w_bf16_ptr\").param(PtxType::U64, \"x_ptr\").param(PtxType::U64, \"out_ptr\")\n",
        "            .shared_memory(128)\n",
        "            .build(move |ctx| {\n",
        "                let row = ctx.special_reg(PtxReg::CtaIdX); let lane = ctx.special_reg(PtxReg::TidX);\n",
        "                let rows_r = ctx.mov_u32_imm(rows); let oob = ctx.setp_ge_u32(row, rows_r); ctx.branch_if(oob, \"exit\");\n",
        "                let w_ptr = ctx.load_param_u64(\"w_bf16_ptr\"); let x_ptr = ctx.load_param_u64(\"x_ptr\");\n",
        "                let row_el = ctx.mul_u32(row, cols); let row_off = ctx.mul_wide_u32(row_el, 2); let w_row = ctx.add_u64(w_ptr, row_off);\n",
        "                let lane4 = ctx.mul_u32(lane, 4); let lane_s = ctx.cvt_u64_u32(lane4);\n",
        "                let c16 = ctx.mov_u32_imm(16); let cols_r = ctx.mov_u32_imm(cols);\n",
        "                let acc = ctx.mov_f32_imm(0.0); let k = ctx.mov_u32_imm(0); ctx.add_u32_reg_inplace(k, lane);\n",
        "                ctx.label(\"k_loop\");\n",
        "                let done = ctx.setp_ge_u32(k, cols_r); ctx.branch_if(done, \"k_done\");\n",
        "                let k2 = ctx.mul_wide_u32(k, 2); let wa = ctx.add_u64(w_row, k2);\n",
        "                let raw16 = ctx.ld_global_u16(wa); let u32_lo = ctx.cvt_u32_u16(raw16); let bits = ctx.shl_u32(u32_lo, c16);\n",
        "                ctx.st_shared_u32(lane_s, bits); let wv = ctx.ld_shared_f32(lane_s);\n",
        "                let k4 = ctx.mul_wide_u32(k, 4); let xa = ctx.add_u64(x_ptr, k4); let xv = ctx.ld_global_f32(xa);\n",
        "                ctx.fma_f32_inplace(acc, wv, xv);\n",
        "                ctx.add_u32_inplace(k, 32); ctx.branch(\"k_loop\");\n",
        "                ctx.label(\"k_done\");\n",
        "                let mut sum = acc;\n",
        "                for off in [16, 8, 4, 2, 1] { let other = ctx.shfl_down_f32(sum, off, 0xFFFF_FFFF); sum = ctx.add_f32(sum, other); }\n",
        "                let z0 = ctx.mov_u32_imm(0); let nl0 = ctx.setp_ne_u32(lane, z0); ctx.branch_if(nl0, \"exit\");\n",
        "                let out_ptr = ctx.load_param_u64(\"out_ptr\"); let r4 = ctx.mul_wide_u32(row, 4); let oa = ctx.add_u64(out_ptr, r4);\n",
        "                ctx.st_global_f32(oa, sum);\n",
        "                ctx.label(\"exit\"); ctx.ret();\n",
        "            })\n",
        "    }\n",
        "}",
    );
    assert_eq!(
        &kernel_src[k_start..k_end],
        expected_kernel_impl,
        "Qwen4Bf16GemvKernel::build_ptx must match pinned golden verbatim"
    );
    // Pin CUDA-gated Qwen4GpuRunner call sites (non-comment code inside open() and lm_head_gpu()).
    let runner_code: String = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("src/cuda/executor/qwen4_gpu_runner.rs"),
    )
    .expect("read qwen4_gpu_runner.rs")
    .lines()
    .filter(|l| !l.trim_start().starts_with("//"))
    .collect::<Vec<_>>()
    .join("\n");
    let open_lm_start = runner_code
        .find("let lm_head_bf16 = match weights.globals.get(\"output.weight\")")
        .expect("lm_head_bf16 init block");
    let open_lm_end = runner_code[open_lm_start..]
        .find("\n    }\n")
        .map(|i| open_lm_start + i + 6)
        .expect("end of open() fn");
    let expected_open_lm = concat!(
        "let lm_head_bf16 = match weights.globals.get(\"output.weight\").and_then(|w| plan_lm_head_init(w.dtype == Qwen4WeightDtype::BF16, &w.dims, cfg.layer.attn.indexer.hidden)) {\n",
        "            Some(d) => {\n",
        "                let k = Qwen4Bf16GemvKernel::new(d.vocab, d.hidden);\n",
        "                let m = CudaModule::from_ptx(&exec.context, &k.emit_ptx())?;\n",
        "                Some((k, m))\n",
        "            }\n",
        "            None => None,\n",
        "        };\n",
        "        let m_q8_gemv1 = CudaModule::from_ptx(&exec.context, &Qwen4Q8_0Gemv1Kernel::new(32, 1).emit_ptx())?;\n",
        "        let m_bf16_gemv1 = CudaModule::from_ptx(&exec.context, &Qwen4Bf16Gemv1Kernel.emit_ptx())?;\n",
        "        let telemetry = Qwen4GpuTelemetry { total_device_bytes: weights.total_device_bytes as u64, trunk_blocks: weights.blocks.len(), mtp_loaded: weights.mtp_block.is_some(), gdn_gpu_steps: 0, qsa_gpu_steps: 0, moe_gpu_steps: 0, lm_head_gpu_steps: 0, q8_matvec_gpu_steps: 0 };\n",
        "        Ok(Self { exec, cfg, weights, gdn_states, k_gdn, m_gdn, qsa_kv, qsa_kv_elems, rope_cos, rope_sin, k_qsa_prep, m_qsa_prep, k_qsa_dec, m_qsa_dec, moe_cache: [None, None], ud_gu_cache: [None, None, None], ud_dn_cache: [None, None], m_q8_gemv1, m_bf16_gemv1, q8_scratch_x: None, q8_scratch_y: None, f32_scratch: [None, None, None, None, None, None], u32_scratch: None, lm_head_bf16, telemetry })\n",
        "    }",
    );
    assert_eq!(
        &runner_code[open_lm_start..open_lm_end],
        expected_open_lm,
        "Qwen4GpuRunner::open LM-head init block must match pinned golden verbatim"
    );
    let lm_start = runner_code
        .find("pub fn lm_head_gpu(")
        .expect("lm_head_gpu fn");
    let lm_end = runner_code[lm_start..]
        .find("\n    }\n")
        .map(|i| lm_start + i + 6)
        .expect("end of lm_head_gpu fn");
    let expected_lm_body = concat!(
        "pub fn lm_head_gpu(&mut self, x: &[f32]) -> Result<Vec<f32>, GpuError> {\n",
        "        let w = self.weights.globals.get(\"output.weight\").ok_or_else(|| bad(\"missing output.weight\"))?;\n",
        "        let vocab = usize::try_from(*w.dims.first().unwrap_or(&0)).map_err(|_| bad(\"vocab overflows usize\"))?;\n",
        "        let (v_u, _) = plan_lm_head_step(vocab, self.cfg.layer.attn.indexer.hidden, x.len(), w.dtype == Qwen4WeightDtype::BF16, w.buf.len()).map_err(bad)?;\n",
        "        let (k_lm, m_lm) = self.lm_head_bf16.as_mut().ok_or_else(|| bad(\"BF16 LM-head kernel not initialized\"))?;\n",
        "        let (dx, dout) = (GpuBuffer::from_host_device(&self.exec.context, x)?, GpuBuffer::<f32>::new_device(&self.exec.context, v_u as usize)?);\n",
        "        let (mut pw, mut px, mut po) = (Bf16WeightPtr(w.buf.as_ptr()), F32InputPtr(dx.as_ptr()), F32OutPtr(dout.as_ptr()));\n",
        "        let mut args: [*mut c_void; 3] = lm_head_bf16_kernel_args(&mut pw, &mut px, &mut po);\n",
        "        let lc = LaunchConfig { grid: k_lm.grid(), block: k_lm.block(), shared_mem: k_lm.shared_mem_bytes() };\n",
        "        let ls = run_launch_then_sync(|| unsafe { self.exec.stream.launch_kernel(m_lm, k_lm.name(), &lc, &mut args) }, || self.exec.stream.synchronize(), bad);\n",
        "        exec_step_and_read(ls, || { let mut out = vec![0.0f32; v_u as usize]; dout.copy_to_host(&mut out)?; Ok(out) }, &mut self.telemetry.lm_head_gpu_steps)\n",
        "    }",
    );
    assert_eq!(
        &runner_code[lm_start..lm_end],
        expected_lm_body,
        "Qwen4GpuRunner::lm_head_gpu must match pinned golden verbatim"
    );
    assert_eq!(
        plan_lm_head_init(true, &[248_320, 2048], 2048),
        Some(LmHeadDims {
            vocab: 248_320,
            hidden: 2048,
        })
    );
    assert_eq!(plan_lm_head_init(false, &[248_320, 2048], 2048), None);
    assert_eq!(plan_lm_head_init(true, &[248_320, 1024], 2048), None);

    assert_eq!(
        plan_lm_head_step(16, 32, 32, true, 16 * 32 * 2).expect("exact valid"),
        (16, 32)
    );
    for (label, res, needle) in [
        (
            "non-bf16",
            plan_lm_head_step(16, 32, 32, false, 16 * 32 * 2),
            "BF16",
        ),
        (
            "zero hidden",
            plan_lm_head_step(16, 0, 0, true, 0),
            "input length mismatch",
        ),
        (
            "x len mismatch",
            plan_lm_head_step(16, 32, 31, true, 16 * 32 * 2),
            "input length mismatch",
        ),
        ("zero vocab", plan_lm_head_step(0, 32, 32, true, 0), "vocab"),
        (
            "bf16 overflow",
            plan_lm_head_step(1 << 20, 1 << 11, 1 << 11, true, usize::MAX),
            "size overflow",
        ),
        (
            "short buffer",
            plan_lm_head_step(16, 32, 32, true, 16 * 32 * 2 - 1),
            "shorter than expected",
        ),
    ] {
        let e = res.expect_err(label);
        assert!(e.contains(needle), "{label}: got {e:?}");
    }

    use crate::gguf::qwen4_split_reader::Qwen4SplitReader;
    use crate::gguf::test_factory::GGUFBuilder;
    let dir = std::env::temp_dir().join(format!("q4_lm_head_rdr_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    let bf16_p = dir.join("bf16.gguf");
    std::fs::write(
        &bf16_p,
        GGUFBuilder::new()
            .add_string("general.architecture", "qwen4exp")
            .add_u32("split.no", 0)
            .add_u32("split.count", 1)
            .add_u32("split.tensors.count", 1)
            .add_bf16_tensor("output.weight", &[16, 32], &vec![0u8; 16 * 32 * 2])
            .build(),
    )
    .expect("write bf16");
    let r_bf16 = Qwen4SplitReader::open_from_shard(&bf16_p).expect("open bf16");
    assert!(supports_lm_head_gpu_for_reader(&r_bf16, 32));
    assert!(!supports_lm_head_gpu_for_reader(&r_bf16, 16));

    let f32_p = dir.join("f32.gguf");
    std::fs::write(
        &f32_p,
        GGUFBuilder::new()
            .add_string("general.architecture", "qwen4exp")
            .add_u32("split.no", 0)
            .add_u32("split.count", 1)
            .add_u32("split.tensors.count", 1)
            .add_f32_tensor("output.weight", &[16, 32], &vec![0.0f32; 16 * 32])
            .build(),
    )
    .expect("write f32");
    let r_f32 = Qwen4SplitReader::open_from_shard(&f32_p).expect("open f32");
    assert!(!supports_lm_head_gpu_for_reader(&r_f32, 32));

    let miss_p = dir.join("miss.gguf");
    std::fs::write(
        &miss_p,
        GGUFBuilder::new()
            .add_string("general.architecture", "qwen4exp")
            .add_u32("split.no", 0)
            .add_u32("split.count", 1)
            .add_u32("split.tensors.count", 1)
            .add_f32_tensor("other.weight", &[16, 32], &vec![0.0f32; 16 * 32])
            .build(),
    )
    .expect("write miss");
    let r_miss = Qwen4SplitReader::open_from_shard(&miss_p).expect("open miss");
    assert!(!supports_lm_head_gpu_for_reader(&r_miss, 32));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn moe_cache_slot_and_step_moe_gpu_cache_compile_once_per_dtype() {
    assert_eq!(moe_cache_slot(Qwen4WeightDtype::Q8_0), Ok(0));
    assert_eq!(moe_cache_slot(Qwen4WeightDtype::Q4K), Ok(1));
    for other in [
        Qwen4WeightDtype::F32,
        Qwen4WeightDtype::F16,
        Qwen4WeightDtype::Q5K,
        Qwen4WeightDtype::Q6K,
        Qwen4WeightDtype::IQ4NL,
        Qwen4WeightDtype::IQ4XS,
        Qwen4WeightDtype::BF16,
    ] {
        assert_eq!(
            moe_cache_slot(other).unwrap_err(),
            "MoE GPU kernel requires Q8_0 or Q4K"
        );
    }

    let mut slots: [Option<u32>; 2] = [None, None];
    let mut inits = 0usize;
    assert_eq!(
        *get_or_init_moe_slot(
            &mut slots,
            0,
            || {
                inits += 1;
                Ok::<u32, String>(101)
            },
            |s| s
        )
        .expect("init slot 0"),
        101
    );
    assert_eq!(inits, 1);
    assert_eq!(
        *get_or_init_moe_slot(
            &mut slots,
            0,
            || {
                inits += 1;
                Ok::<u32, String>(999)
            },
            |s| s
        )
        .expect("cache hit slot 0"),
        101
    );
    assert_eq!(inits, 1, "cache hit must not re-invoke init");
    // Error during init leaves slot 1 None so subsequent retry initializes it.
    assert_eq!(
        get_or_init_moe_slot(
            &mut slots,
            1,
            || {
                inits += 1;
                Err::<u32, String>("ptx boom".into())
            },
            |s| s
        )
        .unwrap_err(),
        "ptx boom"
    );
    assert_eq!(slots[1], None);
    assert_eq!(
        *get_or_init_moe_slot(
            &mut slots,
            1,
            || {
                inits += 1;
                Ok::<u32, String>(202)
            },
            |s| s
        )
        .expect("retry slot 1"),
        202
    );
    assert_eq!(inits, 3);
    assert_eq!(
        get_or_init_moe_slot(&mut slots, 2, || Ok::<u32, String>(0), |s| s).unwrap_err(),
        "invalid MoE cache slot 2"
    );

    // Pin Qwen4GpuRunner::step_moe_gpu body verbatim in default CI (no cuda feature).
    let runner_code: String = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("src/cuda/executor/qwen4_gpu_runner.rs"),
    )
    .expect("read qwen4_gpu_runner.rs")
    .lines()
    .filter(|l| !l.trim_start().starts_with("//"))
    .collect::<Vec<_>>()
    .join("\n");
    let m_start = runner_code
        .find("pub fn step_moe_gpu(")
        .expect("step_moe_gpu fn");
    let m_end = runner_code[m_start..]
        .find("\n    }\n")
        .map(|i| m_start + i + 6)
        .expect("end of step_moe_gpu fn");
    let expected_moe_body = concat!(
        "pub fn step_moe_gpu(&mut self, il: usize, x: &[f32], top_ids: &[u32], top_weights: &[f32], shexp_hidden: &[f32], shexp_gate: f32) -> Result<Vec<f32>, GpuError> {\n",
        "        let (ne, nf, nx, tk) = (self.cfg.layer.attn.indexer.hidden, self.cfg.layer.expert_ffn, self.cfg.layer.num_experts, self.cfg.layer.top_k);\n",
        "        let blk = select_layer(&self.weights.blocks, il, None).map_err(bad)?;\n",
        "        let ([dt_gu, dt_dn], tags, [mut pg, mut pu, mut pd, mut psd], w_lens) = moe_weight_ptrs(blk)?;\n",
        "        let (ne_u, nf_u, nx_u32, tk_u, mid_n) = plan_moe_step(tags, ne, nf, nx, tk, [x.len(), top_weights.len(), shexp_hidden.len()], top_ids, w_lens).map_err(bad)?;\n",
        "        let is_ud = is_ud_moe_dtypes(tags);\n",
        "        let [s0, s1, s2, s3, s4, s5] = &mut self.f32_scratch;\n",
        "        let (dx, dids, dwts) = (upload_scratch(&self.exec.context, s0, x)?, upload_scratch(&self.exec.context, &mut self.u32_scratch, top_ids)?, upload_scratch(&self.exec.context, s1, top_weights)?);\n",
        "        let (dsh, dsg) = (upload_scratch(&self.exec.context, s2, shexp_hidden)?, upload_scratch(&self.exec.context, s3, &[shexp_gate])?);\n",
        "        let (dmid, dout) = (alloc_scratch(&self.exec.context, s4, if is_ud { mid_n * 2 } else { mid_n })?, alloc_scratch(&self.exec.context, s5, if is_ud { ne * 2 } else { ne })?);\n",
        "        let (mut px, mut pids, mut pmid, mut pw, mut psh, mut psg, mut po) = (dx.as_ptr(), dids.as_ptr(), dmid.as_ptr(), dwts.as_ptr(), dsh.as_ptr(), dsg.as_ptr(), dout.as_ptr());\n",
        "        let ls = if is_ud {\n",
        "            let (mut pmid_pad, mut po_pad) = (pmid + (mid_n * 4) as u64, po + (ne * 4) as u64);\n",
        "            let mut a1 = ud_gu4_args((&mut px as *mut u64).cast(), (&mut pg as *mut u64).cast(), (&mut pu as *mut u64).cast(), (&mut pids as *mut u64).cast(), (&mut pmid as *mut u64).cast(), (&mut pmid_pad as *mut u64).cast());\n",
        "            let mut a2 = ud_dn4_args((&mut pmid as *mut u64).cast(), (&mut pd as *mut u64).cast(), (&mut pids as *mut u64).cast(), (&mut pw as *mut u64).cast(), (&mut psh as *mut u64).cast(), (&mut psd as *mut u64).cast(), (&mut psg as *mut u64).cast(), (&mut po as *mut u64).cast(), (&mut po_pad as *mut u64).cast());\n",
        "            let (s_gu, s_dn) = (ud_gu_slot(dt_gu).map_err(bad)?, ud_dn_slot(dt_dn).map_err(bad)?);\n",
        "            let (n1, c1, m1) = get_or_init_moe_slot(&mut self.ud_gu_cache, s_gu, || { let (n, p, g, b) = build_ud_gu_spec(dt_gu, ne_u, nf_u, nx_u32, tk_u)?; Ok((n, LaunchConfig { grid: g, block: b, shared_mem: 0 }, CudaModule::from_ptx(&self.exec.context, &p)?)) }, bad)?;\n",
        "            let (n2, c2, m2) = get_or_init_moe_slot(&mut self.ud_dn_cache, s_dn, || { let (n, p, g, b) = build_ud_dn_spec(dt_dn, ne_u, nf_u, nx_u32, tk_u)?; Ok((n, LaunchConfig { grid: g, block: b, shared_mem: 0 }, CudaModule::from_ptx(&self.exec.context, &p)?)) }, bad)?;\n",
        "            run_two_launches_then_sync(|| unsafe { self.exec.stream.launch_kernel(m1, n1, c1, &mut a1) }, || unsafe { self.exec.stream.launch_kernel(m2, n2, c2, &mut a2) }, || self.exec.stream.synchronize(), bad)\n",
        "        } else {\n",
        "            let mut a1: [*mut c_void; 5] = moe_gate_up_args((&mut px as *mut u64).cast(), (&mut pg as *mut u64).cast(), (&mut pu as *mut u64).cast(), (&mut pids as *mut u64).cast(), (&mut pmid as *mut u64).cast());\n",
        "            let mut a2: [*mut c_void; 8] = [(&mut pmid as *mut u64).cast(), (&mut pd as *mut u64).cast(), (&mut pids as *mut u64).cast(), (&mut pw as *mut u64).cast(), (&mut psh as *mut u64).cast(), (&mut psd as *mut u64).cast(), (&mut psg as *mut u64).cast(), (&mut po as *mut u64).cast()];\n",
        "            let slot = moe_cache_slot(dt_gu).map_err(bad)?;\n",
        "            let (n1, c1, m1, n2, c2, m2) = get_or_init_moe_slot(&mut self.moe_cache, slot, || {\n",
        "                let ((n1, ptx1, g1, b1), (n2, ptx2, g2, b2)) = build_moe_specs(dt_gu, ne_u, nf_u, nx_u32, tk_u)?;\n",
        "                let (m1, m2) = (CudaModule::from_ptx(&self.exec.context, &ptx1)?, CudaModule::from_ptx(&self.exec.context, &ptx2)?);\n",
        "                Ok((n1, LaunchConfig { grid: g1, block: b1, shared_mem: 0 }, m1, n2, LaunchConfig { grid: g2, block: b2, shared_mem: 0 }, m2))\n",
        "            }, bad)?;\n",
        "            run_two_launches_then_sync(|| unsafe { self.exec.stream.launch_kernel(m1, n1, c1, &mut a1) }, || unsafe { self.exec.stream.launch_kernel(m2, n2, c2, &mut a2) }, || self.exec.stream.synchronize(), bad)\n",
        "        };\n",
        "        exec_step_and_read(ls, || { let mut out = vec![0.0f32; ne]; dout.copy_to_host_at(&mut out, 0)?; Ok(out) }, &mut self.telemetry.moe_gpu_steps)\n",
        "    }",
    );
    assert_eq!(
        &runner_code[m_start..m_end],
        expected_moe_body,
        "Qwen4GpuRunner::step_moe_gpu must match pinned golden verbatim"
    );
}

#[test]
fn q8_matvec_plan_args_and_runner_pin_all_boundaries() {
    assert!(supports_q8_matvec_spec(8, &[16, 64], 64));
    assert!(!supports_q8_matvec_spec(0, &[16, 64], 64));
    assert!(!supports_q8_matvec_spec(12, &[16, 64], 64));
    assert!(!supports_q8_matvec_spec(30, &[16, 64], 64));
    assert!(!supports_q8_matvec_spec(8, &[64], 64));
    assert!(!supports_q8_matvec_spec(8, &[1, 16, 64], 64));
    assert!(!supports_q8_matvec_spec(8, &[0, 64], 64));
    assert!(!supports_q8_matvec_spec(8, &[16, 0], 0));
    assert!(!supports_q8_matvec_spec(8, &[16, 48], 48));
    assert!(!supports_q8_matvec_spec(8, &[16, 64], 32));
    assert!(!supports_q8_matvec_spec(
        8,
        &[u64::from(u32::MAX) + 1, 32],
        32
    ));

    assert_eq!(
        plan_q8_matvec(&[16, 64], 64, true, 16 * 2 * 34).expect("valid q8 matvec"),
        (64, 16)
    );
    for (label, res, needle) in [
        (
            "non-q8",
            plan_q8_matvec(&[16, 64], 64, false, 16 * 2 * 34),
            "Q8_0 weight",
        ),
        (
            "non-2d",
            plan_q8_matvec(&[64], 64, true, 2 * 34),
            "2D weight",
        ),
        ("zero n", plan_q8_matvec(&[0, 64], 64, true, 0), "mismatch"),
        (
            "k%32",
            plan_q8_matvec(&[16, 48], 48, true, 1024),
            "mismatch",
        ),
        (
            "x_len",
            plan_q8_matvec(&[16, 64], 32, true, 16 * 2 * 34),
            "mismatch",
        ),
        (
            "n u32",
            plan_q8_matvec(&[u64::from(u32::MAX) + 1, 32], 32, true, usize::MAX),
            "overflows u32",
        ),
        (
            "short",
            plan_q8_matvec(&[16, 64], 64, true, 16 * 2 * 34 - 1),
            "shorter than expected",
        ),
    ] {
        let e = res.expect_err(label);
        assert!(e.contains(needle), "{label}: got {e:?}");
    }

    let (mut pw, mut px, mut po, mut k, mut n) = (
        Q8WeightPtr(0x1111_0001),
        F32InputPtr(0x2222_0002),
        F32OutPtr(0x3333_0003),
        super::KDim(2048u32),
        super::NDim(248_320u32),
    );
    let args = q8_gemv1_kernel_args(&mut pw, &mut px, &mut po, &mut k, &mut n);
    // SAFETY: Each pointer in args points directly to the corresponding local variable above.
    unsafe {
        assert_eq!(*(args[0].cast::<u64>()), 0x1111_0001);
        assert_eq!(*(args[1].cast::<u64>()), 0x2222_0002);
        assert_eq!(*(args[2].cast::<u64>()), 0x3333_0003);
        assert_eq!(*(args[3].cast::<u32>()), 2048);
        assert_eq!(*(args[4].cast::<u32>()), 248_320);
    }

    // Pin Qwen4Q8_0Gemv1Kernel name & .param order in qwen4_q8_gemv_vec.rs from default CI.
    let q8_src = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../aprender-gpu/src/kernels/fused/qwen4_q8_gemv_vec.rs"),
    )
    .expect("read qwen4_q8_gemv_vec.rs");
    let expected_builder = concat!(
        "fn build_q8_vec_ptx(name: &str, batch2: bool, four_warp: bool) -> PtxKernel {\n",
        "    let mut b = PtxKernel::new(name).param(PtxType::U64, \"w_ptr\").param(PtxType::U64, \"x0_ptr\");\n",
        "    if batch2 { b = b.param(PtxType::U64, \"x1_ptr\"); }\n",
        "    b = b.param(PtxType::U64, \"y0_ptr\");\n",
        "    if batch2 { b = b.param(PtxType::U64, \"y1_ptr\"); }\n",
        "    b.param(PtxType::U32, \"k_dim\").param(PtxType::U32, \"n_dim\").build(move |ctx| emit_q8_vec_body(ctx, batch2, four_warp))\n",
        "}",
    );
    assert!(q8_src.contains(expected_builder));
    assert!(q8_src.contains("\"qwen4_q8_0_gemv1_4warp\""));

    // Pin Qwen4GpuRunner::matvec_q8_gpu body verbatim in default CI (no cuda feature).
    let runner_code: String = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("src/cuda/executor/qwen4_gpu_runner.rs"),
    )
    .expect("read qwen4_gpu_runner.rs")
    .lines()
    .filter(|l| !l.trim_start().starts_with("//"))
    .collect::<Vec<_>>()
    .join("\n");
    let q_start = runner_code
        .find("pub fn matvec_q8_gpu(")
        .expect("matvec_q8_gpu fn");
    let q_end = runner_code[q_start..]
        .find("\n    }\n")
        .map(|i| q_start + i + 6)
        .expect("end of matvec_q8_gpu fn");
    let mut q8_steps = 0u64;
    let events = std::cell::RefCell::new(Vec::<&'static str>::new());
    let globals = std::collections::HashMap::from([(
        "output.weight",
        (0x1001u64, vec![17u64, 64], true, 17 * 2 * 34),
    )]);
    let blocks = [
        std::collections::HashMap::from([(
            "ssm_out.weight",
            (0x2001u64, vec![64u64, 32], true, 64 * 34),
        )]),
        std::collections::HashMap::from([(
            "attn_q.weight",
            (0x3001u64, vec![33u64, 64], true, 33 * 2 * 34),
        )]),
    ];
    for (layer, key, x_len, want_ptr, want_grid) in [
        (None, "output.weight", 64usize, 0x1001u64, (5u32, 1, 1)),
        (Some(0), "ssm_out.weight", 32usize, 0x2001u64, (16u32, 1, 1)),
        (Some(1), "attn_q.weight", 64usize, 0x3001u64, (9u32, 1, 1)),
    ] {
        let &(w_ptr, ref dims, is_q8, w_bytes) = match layer {
            Some(il) => super::select_layer(&blocks, il, None)
                .expect("layer")
                .get(key)
                .expect("blk tensor"),
            None => globals.get(key).expect("global tensor"),
        };
        let out = super::exec_q8_matvec_step(
            dims,
            x_len,
            is_q8,
            w_bytes,
            |mut kd, mut nd, grid, block, kname| {
                assert_eq!(kd, super::KDim(x_len as u32));
                assert_eq!(nd, super::NDim(dims[0] as u32));
                assert_eq!(grid, want_grid);
                assert_eq!(block, (128, 1, 1));
                assert_eq!(kname, "qwen4_q8_0_gemv1_4warp");
                let (mut pw, mut px, mut po) =
                    (Q8WeightPtr(w_ptr), F32InputPtr(0xAAAA), F32OutPtr(0xBBBB));
                let args = q8_gemv1_kernel_args(&mut pw, &mut px, &mut po, &mut kd, &mut nd);
                // SAFETY: Local variables outlive the dereference below.
                unsafe {
                    assert_eq!(*(args[0].cast::<u64>()), want_ptr);
                    assert_eq!(*(args[3].cast::<u32>()), x_len as u32);
                    assert_eq!(*(args[4].cast::<u32>()), dims[0] as u32);
                }
                super::run_launch_then_sync(
                    || {
                        events.borrow_mut().push("launch");
                        Ok::<(), String>(())
                    },
                    || {
                        events.borrow_mut().push("sync");
                        Ok::<(), String>(())
                    },
                    |s| s,
                )?;
                Ok::<Vec<f32>, String>(vec![1.25f32; nd.0 as usize])
            },
            &mut q8_steps,
            |s| s,
        )
        .expect("exec_q8_matvec_step ok");
        assert_eq!(out, vec![1.25f32; dims[0] as usize]);
    }
    assert_eq!(q8_steps, 3);
    assert_eq!(
        *events.borrow(),
        vec!["launch", "sync", "launch", "sync", "launch", "sync"]
    );
    assert!(super::exec_q8_matvec_step(
        &[17, 64],
        64,
        true,
        17 * 2 * 34,
        |_, _, _, _, _| Err::<Vec<f32>, String>("launch boom".into()),
        &mut q8_steps,
        |s| s,
    )
    .is_err());
    assert_eq!(q8_steps, 3, "launch error must not increment steps");

    let weights_src = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/cuda/executor/qwen4_weights.rs"),
    )
    .expect("read qwen4_weights.rs");
    assert!(
        weights_src.contains("pub buf: GpuBuffer<u8>"),
        "Qwen4DeviceTensor::buf must be GpuBuffer<u8> so w.buf.len() is exact byte count"
    );

    let expected_q8_body = concat!(
        "pub fn matvec_q8_gpu(&mut self, layer: Option<usize>, key: &str, x: &[f32]) -> Result<Vec<f32>, GpuError> {\n",
        "        let w = match layer { Some(il) => select_layer(&self.weights.blocks, il, None).map_err(bad)?.tensors.get(key), None => self.weights.globals.get(key) }.ok_or_else(|| bad(format!(\"missing {key}\")))?;\n",
        "        let (ctx, stream, sx, sy) = (&self.exec.context, &mut self.exec.stream, &mut self.q8_scratch_x, &mut self.q8_scratch_y);\n",
        "        if w.dtype == Qwen4WeightDtype::BF16 {\n",
        "            let m_bf16 = &mut self.m_bf16_gemv1;\n",
        "            return exec_bf16_matvec_step(&w.dims, x.len(), true, w.buf.len(), |mut kd, mut nd, grid, block, smem, kname| {\n",
        "                let dx = ensure_scratch_buf(sx, x.len(), |n| GpuBuffer::<f32>::new_device(ctx, n))?;\n",
        "                dx.copy_from_host_at(x, 0)?;\n",
        "                let dout = ensure_scratch_buf(sy, nd.0 as usize, |n| GpuBuffer::<f32>::new_device(ctx, n))?;\n",
        "                let (mut pw, mut px, mut po) = (Bf16WeightPtr(w.buf.as_ptr()), F32InputPtr(dx.as_ptr()), F32OutPtr(dout.as_ptr()));\n",
        "                let mut args: [*mut c_void; 5] = bf16_gemv1_kernel_args(&mut pw, &mut px, &mut po, &mut kd, &mut nd);\n",
        "                let lc = LaunchConfig { grid, block, shared_mem: smem };\n",
        "                run_launch_then_sync(|| unsafe { stream.launch_kernel(m_bf16, kname, &lc, &mut args) }, || stream.synchronize(), bad)?;\n",
        "                let mut out = vec![0.0f32; nd.0 as usize];\n",
        "                dout.copy_to_host_at(&mut out, 0)?;\n",
        "                Ok(out)\n",
        "            }, &mut self.telemetry.q8_matvec_gpu_steps, bad);\n",
        "        }\n",
        "        let m_q8 = &mut self.m_q8_gemv1;\n",
        "        exec_q8_matvec_step(&w.dims, x.len(), w.dtype == Qwen4WeightDtype::Q8_0, w.buf.len(), |mut kd, mut nd, grid, block, kname| {\n",
        "            let dx = ensure_scratch_buf(sx, x.len(), |n| GpuBuffer::<f32>::new_device(ctx, n))?;\n",
        "            dx.copy_from_host_at(x, 0)?;\n",
        "            let dout = ensure_scratch_buf(sy, nd.0 as usize, |n| GpuBuffer::<f32>::new_device(ctx, n))?;\n",
        "            let (mut pw, mut px, mut po) = (Q8WeightPtr(w.buf.as_ptr()), F32InputPtr(dx.as_ptr()), F32OutPtr(dout.as_ptr()));\n",
        "            let mut args: [*mut c_void; 5] = q8_gemv1_kernel_args(&mut pw, &mut px, &mut po, &mut kd, &mut nd);\n",
        "            let lc = LaunchConfig { grid, block, shared_mem: 0 };\n",
        "            run_launch_then_sync(|| unsafe { stream.launch_kernel(m_q8, kname, &lc, &mut args) }, || stream.synchronize(), bad)?;\n",
        "            let mut out = vec![0.0f32; nd.0 as usize];\n",
        "            dout.copy_to_host_at(&mut out, 0)?;\n",
        "            Ok(out)\n",
        "        }, &mut self.telemetry.q8_matvec_gpu_steps, bad)\n",
        "    }",
    );
    assert_eq!(
        &runner_code[q_start..q_end],
        expected_q8_body,
        "Qwen4GpuRunner::matvec_q8_gpu must match pinned golden verbatim"
    );
}

#[test]
fn ensure_scratch_buf_reuses_grows_and_preserves_on_alloc_error() {
    let mut slot: Option<(usize, Vec<u8>)> = None;
    let mut allocs = 0usize;
    let b1 = super::ensure_scratch_buf(&mut slot, 32, |n| {
        allocs += 1;
        Ok::<Vec<u8>, &str>(vec![1u8; n])
    })
    .expect("initial alloc");
    assert_eq!(b1.len(), 32);
    assert_eq!(allocs, 1);

    // Smaller and exact-cap requests reuse without reallocating (kills `<` -> `<=` mutant).
    let b2 = super::ensure_scratch_buf(&mut slot, 16, |n| {
        allocs += 1;
        Ok::<Vec<u8>, &str>(vec![2u8; n])
    })
    .expect("smaller reuse");
    assert_eq!(b2.len(), 32);
    assert_eq!(b2[0], 1);
    let b3 = super::ensure_scratch_buf(&mut slot, 32, |n| {
        allocs += 1;
        Ok::<Vec<u8>, &str>(vec![3u8; n])
    })
    .expect("exact-cap reuse");
    assert_eq!(b3.len(), 32);
    assert_eq!(b3[0], 1);
    assert_eq!(allocs, 1);

    // Exact cap + 1 request (33 > 32) must grow (kills `cap < need` -> `cap + 1 < need`).
    let b33 = super::ensure_scratch_buf(&mut slot, 33, |n| {
        allocs += 1;
        Ok::<Vec<u8>, &str>(vec![33u8; n])
    })
    .expect("cap+1 grow alloc");
    assert_eq!(b33.len(), 33);
    assert_eq!(b33[0], 33);
    assert_eq!(allocs, 2);

    // Larger request reallocates to the new capacity.
    let b4 = super::ensure_scratch_buf(&mut slot, 64, |n| {
        allocs += 1;
        Ok::<Vec<u8>, &str>(vec![4u8; n])
    })
    .expect("grow alloc");
    assert_eq!(b4.len(), 64);
    assert_eq!(b4[0], 4);
    assert_eq!(allocs, 3);

    // Failed growth allocation leaves the existing scratch buffer intact.
    assert_eq!(
        super::ensure_scratch_buf(&mut slot, 128, |_| {
            allocs += 1;
            Err::<Vec<u8>, &str>("oom")
        }),
        Err("oom")
    );
    assert_eq!(allocs, 4);
    assert_eq!(slot.as_ref().expect("preserved").0, 64);
    assert_eq!(slot.as_ref().expect("preserved").1[0], 4);
}

#[test]
fn qwen4_step_scratch_helpers_and_gdn_qsa_reuse_are_pinned_verbatim() {
    let runner_code: String = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("src/cuda/executor/qwen4_gpu_runner.rs"),
    )
    .expect("read qwen4_gpu_runner.rs")
    .lines()
    .filter(|l| !l.trim_start().starts_with("//"))
    .collect::<Vec<_>>()
    .join("\n");

    let expected_helpers = concat!(
        "fn upload_scratch<'a, T: Copy>(ctx: &trueno_gpu::driver::CudaContext, slot: &'a mut Option<(usize, GpuBuffer<T>)>, data: &[T]) -> Result<&'a GpuBuffer<T>, GpuError> {\n",
        "    let b = ensure_scratch_buf(slot, data.len(), |n| GpuBuffer::<T>::new_device(ctx, n))?;\n",
        "    b.copy_from_host_at(data, 0)?;\n",
        "    Ok(b)\n",
        "}\n",
        "#[rustfmt::skip]\n",
        "fn alloc_scratch<'a, T>(ctx: &trueno_gpu::driver::CudaContext, slot: &'a mut Option<(usize, GpuBuffer<T>)>, len: usize) -> Result<&'a GpuBuffer<T>, GpuError> {\n",
        "    ensure_scratch_buf(slot, len, |n| GpuBuffer::<T>::new_device(ctx, n)).map(|b| &*b)\n",
        "}",
    );
    assert!(
        runner_code.contains(expected_helpers),
        "upload_scratch/alloc_scratch helpers must match pinned golden verbatim"
    );

    let gdn_start = runner_code
        .find("pub fn step_gdn_state_gpu(")
        .expect("step_gdn_state_gpu fn");
    let gdn_end = runner_code[gdn_start..]
        .find("\n    }\n")
        .map(|i| gdn_start + i + 6)
        .expect("end of step_gdn_state_gpu");
    let gdn_body = &runner_code[gdn_start..gdn_end];
    for needle in [
        "let [s0, s1, s2, s3, s4, s5] = &mut self.f32_scratch;",
        "let (dq, dk, dv) = (upload_scratch(&self.exec.context, s0, q)?, upload_scratch(&self.exec.context, s1, k)?, upload_scratch(&self.exec.context, s2, v)?);",
        "let (dal, dbr, dout) = (upload_scratch(&self.exec.context, s3, alpha)?, upload_scratch(&self.exec.context, s4, beta_raw)?, alloc_scratch(&self.exec.context, s5, v_n)?);",
        "dout.copy_to_host_at(&mut out, 0)?;",
    ] {
        assert!(gdn_body.contains(needle), "step_gdn_state_gpu missing `{needle}`");
    }
    assert!(
        !gdn_body.contains("GpuBuffer::from_host_device")
            && !gdn_body.contains("GpuBuffer::<f32>::new_device"),
        "step_gdn_state_gpu must not allocate per-step GpuBuffers"
    );

    let qsa_start = runner_code
        .find("pub fn step_qsa_gpu(")
        .expect("step_qsa_gpu fn");
    let qsa_end = runner_code[qsa_start..]
        .find("\n    }\n")
        .map(|i| qsa_start + i + 6)
        .expect("end of step_qsa_gpu");
    let qsa_body = &runner_code[qsa_start..qsa_end];
    for needle in [
        "let [s0, s1, s2, s3, s4, s5] = &mut self.f32_scratch;",
        "let (dq, dk, dv, dg) = (upload_scratch(&self.exec.context, s0, q_raw)?, upload_scratch(&self.exec.context, s1, k_raw)?, upload_scratch(&self.exec.context, s2, v_raw)?, upload_scratch(&self.exec.context, s3, gate)?);",
        "let (dpos, dq_out, dout) = (upload_scratch(&self.exec.context, &mut self.u32_scratch, &[pos])?, alloc_scratch(&self.exec.context, s4, q_n)?, alloc_scratch(&self.exec.context, s5, q_n)?);",
        "dout.copy_to_host_at(&mut out, 0)?;",
    ] {
        assert!(qsa_body.contains(needle), "step_qsa_gpu missing `{needle}`");
    }
    assert!(
        !qsa_body.contains("GpuBuffer::from_host_device")
            && !qsa_body.contains("GpuBuffer::<f32>::new_device"),
        "step_qsa_gpu must not allocate per-step GpuBuffers"
    );
}

#[test]
fn plan_q8_matvec_multi_and_runner_pin_all_boundaries() {
    assert_eq!(
        super::plan_q8_matvec_multi(&[], 32).unwrap_err(),
        "Q8_0 batched matvec requires 1..=3 weights"
    );
    let d1 = [4u64, 32];
    let d2 = [8u64, 32];
    let d3 = [17u64, 32];
    assert_eq!(
        super::plan_q8_matvec_multi(
            &[
                (&d1, true, 4 * 34),
                (&d2, true, 8 * 34),
                (&d3, true, 17 * 34),
                (&d1, true, 4 * 34),
            ],
            32
        )
        .unwrap_err(),
        "Q8_0 batched matvec requires 1..=3 weights"
    );
    let plans1 = super::plan_q8_matvec_multi(&[(&d1, true, 4 * 34)], 32).expect("1-weight batch");
    assert_eq!(plans1, vec![(super::KDim(32), super::NDim(4), (1, 1, 1))]);
    let plans = super::plan_q8_matvec_multi(
        &[
            (&d1, true, 4 * 34),
            (&d2, true, 8 * 34),
            (&d3, true, 17 * 34),
        ],
        32,
    )
    .expect("3-weight batch valid");
    assert_eq!(
        plans,
        vec![
            (super::KDim(32), super::NDim(4), (1, 1, 1)),
            (super::KDim(32), super::NDim(8), (2, 1, 1)),
            (super::KDim(32), super::NDim(17), (5, 1, 1)),
        ]
    );
    assert_eq!(
        super::plan_q8_matvec_multi(&[(&d1, true, 4 * 34), (&d2, false, 8 * 34)], 32).unwrap_err(),
        "Q8_0 matvec GPU requires Q8_0 weight"
    );
    let bad_k = [8u64, 64];
    assert_eq!(
        super::plan_q8_matvec_multi(&[(&d1, true, 4 * 34), (&bad_k, true, 8 * 2 * 34)], 32)
            .unwrap_err(),
        "Q8_0 matvec dim or input length mismatch"
    );
    assert_eq!(
        super::plan_q8_matvec_multi(&[(&d1, true, 4 * 34 - 1)], 32).unwrap_err(),
        "resident Q8_0 weight buffer shorter than expected"
    );
    let zero_k = [16u64, 0];
    assert_eq!(
        super::plan_q8_matvec_multi(&[(&zero_k, true, 0)], 0).unwrap_err(),
        "Q8_0 matvec dim or input length mismatch"
    );
    let d3d = [16u64, 64, 2];
    assert_eq!(
        super::plan_q8_matvec_multi(&[(&d3d, true, 16 * 2 * 34)], 64).unwrap_err(),
        "Q8_0 matvec requires 2D weight"
    );
    let big_k = [16u64, 1u64 << 32];
    assert_eq!(
        super::plan_q8_matvec_multi(&[(&big_k, true, 0)], 1usize << 32).unwrap_err(),
        "k overflows u32"
    );
    let row_ovf = [16u64, 4_042_322_176];
    assert_eq!(
        super::plan_q8_matvec_multi(&[(&row_ovf, true, 0)], 4_042_322_176).unwrap_err(),
        "Q8_0 row_bytes overflow"
    );
    assert!(!super::supports_q8_matvec_spec(8, &d3d, 64));
    assert!(!super::supports_q8_matvec_spec(8, &big_k, 1usize << 32));
    assert!(!super::supports_q8_matvec_spec(8, &row_ovf, 4_042_322_176));
    assert!(super::supports_q8_matvec_spec(8, &[1, 64], 64));
    assert_eq!(super::plan_q8_matvec(&[1, 64], 64, true, 68), Ok((64, 1)));
    assert!(!super::supports_q8_matvec_spec(8, &[16, 32], 64));
    assert_eq!(
        super::plan_q8_matvec(&[16, 32], 64, true, 544).unwrap_err(),
        "Q8_0 matvec dim or input length mismatch"
    );
    assert!(super::supports_q8_matvec_spec(
        8,
        &[u64::from(u32::MAX), 32],
        32
    ));
    assert!(!super::supports_q8_matvec_spec(
        8,
        &[u64::from(u32::MAX) + 1, 32],
        32
    ));
    assert!(super::supports_q8_matvec_spec(
        8,
        &[16, 2_100_000_000],
        2_100_000_000
    ));
    assert_eq!(
        super::plan_q8_matvec(
            &[16, 2_100_000_000],
            2_100_000_000,
            true,
            16 * 65_625_000 * 34
        ),
        Ok((2_100_000_000, 16))
    );

    let runner_code: String = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("src/cuda/executor/qwen4_gpu_runner.rs"),
    )
    .expect("read qwen4_gpu_runner.rs")
    .lines()
    .filter(|l| !l.trim_start().starts_with("//"))
    .collect::<Vec<_>>()
    .join("\n");
    let m_start = runner_code
        .find("pub fn matvec_q8_multi_gpu(")
        .expect("matvec_q8_multi_gpu fn");
    let m_end = runner_code[m_start..]
        .find("\n    }\n")
        .map(|i| m_start + i + 6)
        .expect("end of matvec_q8_multi_gpu fn");
    let expected_multi_body = concat!(
        "pub fn matvec_q8_multi_gpu(&mut self, il: usize, keys: &[&str], x: &[f32]) -> Result<Vec<Vec<f32>>, GpuError> {\n",
        "        let blk = select_layer(&self.weights.blocks, il, None).map_err(bad)?;\n",
        "        let mut ws = Vec::with_capacity(keys.len());\n",
        "        for &k in keys { ws.push(blk.tensors.get(k).ok_or_else(|| bad(format!(\"missing {k}\")))?); }\n",
        "        let specs: Vec<(&[u64], bool, usize)> = ws.iter().map(|w| (w.dims.as_slice(), w.dtype == Qwen4WeightDtype::Q8_0, w.buf.len())).collect();\n",
        "        let plans = plan_q8_matvec_multi(&specs, x.len()).map_err(bad)?;\n",
        "        let [s0, s1, s2, s3, ..] = &mut self.f32_scratch;\n",
        "        let dx = upload_scratch(&self.exec.context, s0, x)?;\n",
        "        let mut douts = Vec::with_capacity(plans.len());\n",
        "        for (slot, &(_, nd, _)) in [s1, s2, s3].into_iter().zip(&plans) { douts.push(alloc_scratch(&self.exec.context, slot, nd.0 as usize)?); }\n",
        "        let (stream, m_q8) = (&mut self.exec.stream, &mut self.m_q8_gemv1);\n",
        "        run_launch_then_sync(|| {\n",
        "            for (i, &(mut kd, mut nd, grid)) in plans.iter().enumerate() {\n",
        "                let (mut pw, mut px, mut po) = (Q8WeightPtr(ws[i].buf.as_ptr()), F32InputPtr(dx.as_ptr()), F32OutPtr(douts[i].as_ptr()));\n",
        "                let mut args: [*mut c_void; 5] = q8_gemv1_kernel_args(&mut pw, &mut px, &mut po, &mut kd, &mut nd);\n",
        "                let lc = LaunchConfig { grid, block: (128, 1, 1), shared_mem: 0 };\n",
        "                unsafe { stream.launch_kernel(m_q8, \"qwen4_q8_0_gemv1_4warp\", &lc, &mut args)?; }\n",
        "            }\n",
        "            Ok(())\n",
        "        }, || stream.synchronize(), bad)?;\n",
        "        let mut outs = Vec::with_capacity(plans.len());\n",
        "        for (i, &(_, nd, _)) in plans.iter().enumerate() { let mut out = vec![0.0f32; nd.0 as usize]; douts[i].copy_to_host_at(&mut out, 0)?; outs.push(out); }\n",
        "        self.telemetry.q8_matvec_gpu_steps += plans.len() as u64;\n",
        "        Ok(outs)\n",
        "    }",
    );
    assert_eq!(
        &runner_code[m_start..m_end],
        expected_multi_body,
        "Qwen4GpuRunner::matvec_q8_multi_gpu must match pinned golden verbatim"
    );
}

#[test]
fn ud_q4km_mixed_moe_plan_slots_args_and_supports_are_pinned() {
    use super::{
        dtype_tag_for, is_ud_moe_dtypes, plan_moe_step, supports_moe_gpu_qtypes, ud_dn4_args,
        ud_dn_slot, ud_gu4_args, ud_gu_slot, Qwen4WeightDtype,
    };

    // Pin dtype_tag_for across all variants.
    assert_eq!(dtype_tag_for(Qwen4WeightDtype::Q8_0), 1);
    assert_eq!(dtype_tag_for(Qwen4WeightDtype::Q4K), 2);
    assert_eq!(dtype_tag_for(Qwen4WeightDtype::Q5K), 3);
    assert_eq!(dtype_tag_for(Qwen4WeightDtype::Q6K), 4);
    assert_eq!(dtype_tag_for(Qwen4WeightDtype::IQ4XS), 5);
    assert_eq!(dtype_tag_for(Qwen4WeightDtype::F32), 0);
    assert_eq!(dtype_tag_for(Qwen4WeightDtype::BF16), 0);

    // Pin ud_gu_slot and ud_dn_slot across EVERY Qwen4WeightDtype variant (compile-time exhaustive).
    let all_dtypes = [
        Qwen4WeightDtype::F32,
        Qwen4WeightDtype::F16,
        Qwen4WeightDtype::BF16,
        Qwen4WeightDtype::Q8_0,
        Qwen4WeightDtype::Q4K,
        Qwen4WeightDtype::Q5K,
        Qwen4WeightDtype::Q6K,
        Qwen4WeightDtype::IQ4NL,
        Qwen4WeightDtype::IQ4XS,
    ];
    for dt in all_dtypes {
        let want_gu = match dt {
            Qwen4WeightDtype::IQ4XS => Ok(0),
            Qwen4WeightDtype::Q4K => Ok(1),
            Qwen4WeightDtype::Q5K => Ok(2),
            Qwen4WeightDtype::F32
            | Qwen4WeightDtype::F16
            | Qwen4WeightDtype::BF16
            | Qwen4WeightDtype::Q8_0
            | Qwen4WeightDtype::Q6K
            | Qwen4WeightDtype::IQ4NL => Err("UD MoE gate/up requires IQ4XS, Q4K, or Q5K".into()),
        };
        assert_eq!(ud_gu_slot(dt), want_gu, "ud_gu_slot({dt:?})");
        let want_dn = match dt {
            Qwen4WeightDtype::Q5K => Ok(0),
            Qwen4WeightDtype::Q6K => Ok(1),
            Qwen4WeightDtype::F32
            | Qwen4WeightDtype::F16
            | Qwen4WeightDtype::BF16
            | Qwen4WeightDtype::Q8_0
            | Qwen4WeightDtype::Q4K
            | Qwen4WeightDtype::IQ4NL
            | Qwen4WeightDtype::IQ4XS => Err("UD MoE down requires Q5K or Q6K".into()),
        };
        assert_eq!(ud_dn_slot(dt), want_dn, "ud_dn_slot({dt:?})");
    }

    // Pin all 6 UD-Q4_K_M combinations: {Q4K(12), Q5K(13), IQ4XS(23)} x {Q5K(13), Q6K(14)} + Q8_0(8).
    let gu_specs = [(12u32, 2u8, 144usize), (13, 3, 176), (23, 5, 136)];
    let dn_specs = [(13u32, 3u8, 176usize), (14, 4, 210)];
    let (ne, nf, nx, tk) = (256usize, 256usize, 4usize, 2usize);
    for &(gu_qt, gu_tag, gu_bb) in &gu_specs {
        for &(dn_qt, dn_tag, dn_bb) in &dn_specs {
            let tags = [gu_tag, gu_tag, dn_tag, 1];
            assert!(is_ud_moe_dtypes(tags));
            assert!(supports_moe_gpu_qtypes([gu_qt, gu_qt, dn_qt, 8], ne, nf));
            assert!(!supports_moe_gpu_qtypes([gu_qt, gu_qt, dn_qt, 8], 128, nf));
            assert!(!supports_moe_gpu_qtypes([gu_qt, gu_qt, dn_qt, 8], ne, 128));
            // Misaligned ne=128 or nf=128 must fail plan_moe_step for EVERY UD gu_tag/dn_tag combo.
            assert_eq!(
                plan_moe_step(
                    tags,
                    128,
                    nf,
                    nx,
                    tk,
                    [128, tk, nf],
                    &[0, 3],
                    [usize::MAX; 4]
                )
                .unwrap_err(),
                "MoE dims not aligned to quant block"
            );
            assert_eq!(
                plan_moe_step(
                    tags,
                    ne,
                    128,
                    nx,
                    tk,
                    [ne, tk, 128],
                    &[0, 3],
                    [usize::MAX; 4]
                )
                .unwrap_err(),
                "MoE dims not aligned to quant block"
            );
            let gu_b = nx * nf * (ne / 256) * gu_bb;
            let dn_b = nx * ne * (nf / 256) * dn_bb;
            let sh_b = ne * (nf / 32) * 34;
            assert_eq!(
                plan_moe_step(
                    tags,
                    ne,
                    nf,
                    nx,
                    tk,
                    [ne, tk, nf],
                    &[0, 3],
                    [gu_b, gu_b, dn_b, sh_b]
                ),
                Ok((ne as u32, nf as u32, nx as u32, tk as u32, tk * nf))
            );
            // Exact byte-length boundary checks for each tensor.
            assert!(plan_moe_step(
                tags,
                ne,
                nf,
                nx,
                tk,
                [ne, tk, nf],
                &[0, 3],
                [gu_b - 1, gu_b, dn_b, sh_b]
            )
            .is_err());
            assert!(plan_moe_step(
                tags,
                ne,
                nf,
                nx,
                tk,
                [ne, tk, nf],
                &[0, 3],
                [gu_b, gu_b, dn_b - 1, sh_b]
            )
            .is_err());
            assert!(plan_moe_step(
                tags,
                ne,
                nf,
                nx,
                tk,
                [ne, tk, nf],
                &[0, 3],
                [gu_b, gu_b, dn_b, sh_b - 1]
            )
            .is_err());
        }
    }
    // Negative mixed combinations must be refused (exhaustive tag-set pins).
    assert!(!is_ud_moe_dtypes([2, 3, 3, 1])); // gate != up
    for bad_gu in [0u8, 1, 4, 6] {
        assert!(!is_ud_moe_dtypes([bad_gu, bad_gu, 3, 1]));
    }
    for bad_dn in [0u8, 1, 2, 5, 6] {
        assert!(!is_ud_moe_dtypes([2, 2, bad_dn, 1]));
    }
    for bad_sh in [0u8, 2, 3, 4, 5] {
        assert!(!is_ud_moe_dtypes([2, 2, 3, bad_sh]));
    }
    assert!(!supports_moe_gpu_qtypes([12, 13, 13, 8], ne, nf));
    for q in 0u32..=32 {
        assert_eq!(
            supports_moe_gpu_qtypes([q, q, 13, 8], ne, nf),
            matches!(q, 12 | 13 | 23),
            "gu qtype {q}"
        );
        assert_eq!(
            supports_moe_gpu_qtypes([12, 12, q, 8], ne, nf),
            matches!(q, 13 | 14),
            "dn qtype {q}"
        );
        assert_eq!(
            supports_moe_gpu_qtypes([12, 12, 13, q], ne, nf),
            q == 8,
            "sh qtype {q}"
        );
    }
    // Zero dims must be refused in UD arm (kills `ne > 0 && nf > 0` deletion).
    assert!(!supports_moe_gpu_qtypes([12, 12, 13, 8], 0, nf));
    assert!(!supports_moe_gpu_qtypes([12, 12, 13, 8], ne, 0));
    // Uniform non-{Q8_0,Q4_K} tags must be refused by plan_moe_step.
    for bad_uni in [0u8, 3, 4, 5] {
        assert!(plan_moe_step(
            [bad_uni; 4],
            256,
            256,
            4,
            2,
            [256, 2, 256],
            &[0, 3],
            [usize::MAX; 4],
        )
        .is_err());
    }
    // Misaligned nf (128 % 256 != 0) must fail plan_moe_step even with huge weight buffers.
    assert!(plan_moe_step(
        [2, 2, 3, 1],
        256,
        128,
        4,
        2,
        [256, 2, 128],
        &[0, 3],
        [usize::MAX; 4],
    )
    .is_err());
    // Pin sh_exp u32 overflow (gu_exp=2.28G, dn_exp=2.95G fit u32; sh_exp=4.56G > u32::MAX).
    assert_eq!(
        plan_moe_step(
            [5, 5, 3, 1],
            65_536,
            65_536,
            4,
            2,
            [65_536, 2, 65_536],
            &[0, 3],
            [usize::MAX; 4],
        )
        .unwrap_err(),
        "MoE per-expert or mid size overflows u32"
    );
    // Pin sh_exp usize mul overflow (gu_exp=9.80e18, dn_exp=1.27e19 fit u64; sh_exp=1.96e19 overflows).
    assert_eq!(
        plan_moe_step(
            [5, 5, 3, 1],
            4_294_967_040,
            4_294_967_040,
            2,
            1,
            [4_294_967_040, 1, 4_294_967_040],
            &[0],
            [usize::MAX; 4],
        )
        .unwrap_err(),
        "MoE size overflow"
    );

    // Pin B=4 argument layout: lanes 1..3 alias one pad address benignly by value identity.
    assert_eq!(
        ud_gu4_args(1u64, 2, 3, 4, 5, 6),
        [1, 1, 1, 1, 2, 3, 4, 5, 6, 6, 6]
    );
    assert_eq!(
        ud_dn4_args(1u64, 2, 3, 4, 5, 6, 7, 8, 9),
        [1, 1, 1, 1, 2, 3, 4, 5, 5, 5, 5, 6, 7, 8, 9, 9, 9]
    );

    // Default-CI full-block verbatim pin on cuda/executor/qwen4_gpu_runner.rs:45-68
    // (build_ud_gu_spec, build_ud_dn_spec, moe_weight_ptrs — kills scrutinee, Err text, tensor key, and tag mutants).
    let runner_src = include_str!("cuda/executor/qwen4_gpu_runner.rs");
    let expected_ud_helpers = concat!(
        "#[rustfmt::skip]\n",
        "fn build_ud_gu_spec(dt: Qwen4WeightDtype, ne: u32, nf: u32, nx: u32, tk: u32) -> Result<MoeKernelSpec, GpuError> {\n",
        "    match dt {\n",
        "        Qwen4WeightDtype::IQ4XS => { let k = Qwen4MoeIndirectGateUpSwigluIq4xs4Kernel::new(ne, nf, nx, tk); Ok((k.name().into(), k.emit_ptx(), k.grid(), k.block())) }\n",
        "        Qwen4WeightDtype::Q4K => { let k = Qwen4MoeIndirectGateUpSwigluQ4k4Kernel::new(ne, nf, nx, tk); Ok((k.name().into(), k.emit_ptx(), k.grid(), k.block())) }\n",
        "        Qwen4WeightDtype::Q5K => { let k = Qwen4MoeIndirectGateUpSwigluQ5k4Kernel::new(ne, nf, nx, tk); Ok((k.name().into(), k.emit_ptx(), k.grid(), k.block())) }\n",
        "        _ => Err(bad(\"UD MoE gate/up requires IQ4XS, Q4K, or Q5K\")),\n",
        "    }\n",
        "}\n",
        "#[rustfmt::skip]\n",
        "fn build_ud_dn_spec(dt: Qwen4WeightDtype, ne: u32, nf: u32, nx: u32, tk: u32) -> Result<MoeKernelSpec, GpuError> {\n",
        "    match dt {\n",
        "        Qwen4WeightDtype::Q5K => { let k = Qwen4MoeIndirectDownSharedQ5k4Kernel::new(ne, nf, nx, tk); Ok((k.name().into(), k.emit_ptx(), k.grid(), k.block())) }\n",
        "        Qwen4WeightDtype::Q6K => { let k = Qwen4MoeIndirectDownSharedQ6k4Kernel::new(ne, nf, nx, tk); Ok((k.name().into(), k.emit_ptx(), k.grid(), k.block())) }\n",
        "        _ => Err(bad(\"UD MoE down requires Q5K or Q6K\")),\n",
        "    }\n",
        "}\n",
        "#[rustfmt::skip]\n",
        "fn moe_weight_ptrs(blk: &super::qwen4_weights::Qwen4BlockDeviceWeights) -> Result<([Qwen4WeightDtype; 2], [u8; 4], [u64; 4], [usize; 4]), GpuError> {\n",
        "    let get = |k: &str| blk.tensors.get(k).ok_or_else(|| bad(format!(\"missing {k}\")));\n",
        "    let (wg, wu, wd, wsd) = (get(\"ffn_gate_exps.weight\")?, get(\"ffn_up_exps.weight\")?, get(\"ffn_down_exps.weight\")?, get(\"ffn_down_shexp.weight\")?);\n",
        "    let tags = [dtype_tag_for(wg.dtype), dtype_tag_for(wu.dtype), dtype_tag_for(wd.dtype), dtype_tag_for(wsd.dtype)];\n",
        "    Ok(([wg.dtype, wd.dtype], tags, [wg.buf.as_ptr(), wu.buf.as_ptr(), wd.buf.as_ptr(), wsd.buf.as_ptr()], [wg.buf.len(), wu.buf.len(), wd.buf.len(), wsd.buf.len()]))\n",
        "}",
    );
    assert!(
        runner_src.contains(expected_ud_helpers),
        "qwen4_gpu_runner.rs build_ud_gu_spec/build_ud_dn_spec/moe_weight_ptrs must match pinned golden verbatim"
    );
}

#[test]
fn bf16_matvec_spec_plan_exec_and_args_pin_all_boundaries() {
    // supports_bf16_matvec_spec: qtype 30, 2D [n, k], n>0, k>0, k==x_len, no u64 overflow.
    assert!(super::supports_bf16_matvec_spec(30, &[2048, 8192], 8192));
    assert!(super::supports_bf16_matvec_spec(30, &[1, 7], 7));
    assert!(!super::supports_bf16_matvec_spec(8, &[2048, 8192], 8192));
    assert!(!super::supports_bf16_matvec_spec(0, &[2048, 8192], 8192));
    assert!(!super::supports_bf16_matvec_spec(30, &[2048], 8192));
    assert!(!super::supports_bf16_matvec_spec(
        30,
        &[2048, 8192, 1],
        8192
    ));
    assert!(!super::supports_bf16_matvec_spec(30, &[0, 8192], 8192));
    assert!(!super::supports_bf16_matvec_spec(30, &[2048, 0], 0));
    assert!(!super::supports_bf16_matvec_spec(30, &[2048, 8192], 8191));
    assert!(!super::supports_bf16_matvec_spec(30, &[u64::MAX, 1], 1));
    // Accepting edge k = u32::MAX - 32 vs rejecting k = u32::MAX - 31 (kills `<` / `>=` / MAX-33 mutants).
    let max_k = u64::from(u32::MAX - 32);
    assert!(super::supports_bf16_matvec_spec(
        30,
        &[1, max_k],
        max_k as usize
    ));
    assert_eq!(
        super::plan_bf16_matvec(&[1, max_k], max_k as usize, true, usize::MAX),
        Ok((u32::MAX - 32, 1))
    );
    assert!(!super::supports_bf16_matvec_spec(
        30,
        &[1, u64::from(u32::MAX - 31)],
        (u32::MAX - 31) as usize
    ));
    assert!(super::plan_bf16_matvec(
        &[1, u64::from(u32::MAX - 31)],
        (u32::MAX - 31) as usize,
        true,
        usize::MAX
    )
    .is_err());
    // Product fits usize, *2 overflows usize (kills wrapping_mul(2) in both supports and plan).
    assert!(!super::supports_bf16_matvec_spec(
        30,
        &[u64::from(u32::MAX), max_k],
        max_k as usize
    ));
    assert!(super::plan_bf16_matvec(
        &[u64::from(u32::MAX), max_k],
        max_k as usize,
        true,
        usize::MAX
    )
    .is_err());

    // supports_dense_gpu_matvec_spec accepts Q8_0 (k%32==0) and BF16 (any k>0), rejects F32/Q4_K.
    assert!(super::supports_dense_gpu_matvec_spec(8, &[16, 64], 64));
    assert!(!super::supports_dense_gpu_matvec_spec(8, &[16, 33], 33));
    assert!(super::supports_dense_gpu_matvec_spec(30, &[16, 33], 33));
    assert!(!super::supports_dense_gpu_matvec_spec(0, &[16, 64], 64));
    assert!(!super::supports_dense_gpu_matvec_spec(12, &[16, 64], 64));

    // plan_bf16_matvec exact dims/bytes/errors (including n==0 and k==0).
    assert_eq!(
        super::plan_bf16_matvec(&[2048, 8192], 8192, true, 2048 * 8192 * 2),
        Ok((8192, 2048))
    );
    assert!(super::plan_bf16_matvec(&[0, 8192], 8192, true, 0).is_err());
    assert!(super::plan_bf16_matvec(&[2048, 0], 0, true, 0).is_err());
    // (S1) n > u32::MAX must fail closed (kills `to_u32_dim(..,"n")?` -> `as u32`).
    assert!(super::plan_bf16_matvec(&[4_294_967_296, 8], 8, true, usize::MAX).is_err());
    assert!(super::plan_bf16_matvec(&[2048, 8192], 8192, false, 2048 * 8192 * 2).is_err());
    assert!(super::plan_bf16_matvec(&[2048, 8192], 8192, true, 2048 * 8192 * 2 - 1).is_err());
    assert!(super::plan_bf16_matvec(&[2048, 8192], 4096, true, 2048 * 8192 * 2).is_err());
    assert!(super::plan_bf16_matvec(&[2048], 8192, true, 2048 * 8192 * 2).is_err());

    // exec_bf16_matvec_step pins grid/block/smem/kname and counter increment on Ok only.
    let mut counter = 0u64;
    let out = super::exec_bf16_matvec_step(
        &[4, 8],
        8,
        true,
        4 * 8 * 2,
        |kd, nd, grid, block, smem, kname| {
            assert_eq!((kd.0, nd.0), (8, 4));
            assert_eq!(grid, (4, 1, 1));
            assert_eq!(block, (32, 1, 1));
            assert_eq!(smem, 128);
            assert_eq!(kname, "qwen4_bf16_gemv1");
            Ok::<Vec<f32>, String>(vec![1.0, 2.0, 3.0, 4.0])
        },
        &mut counter,
        |e| e,
    )
    .expect("bf16 step ok");
    assert_eq!(out, vec![1.0, 2.0, 3.0, 4.0]);
    assert_eq!(counter, 1);

    let err = super::exec_bf16_matvec_step(
        &[4, 8],
        8,
        true,
        4 * 8 * 2,
        |_, _, _, _, _, _| Err::<Vec<f32>, String>("launch failed".into()),
        &mut counter,
        |e| e,
    )
    .expect_err("launch err propagates");
    assert_eq!(err, "launch failed");
    assert_eq!(counter, 1, "counter must not increment on Err");

    // bf16_gemv1_kernel_args pins exact 5-arg pointer order [pw, px, po, pk, pn].
    let (mut pw, mut px, mut po, mut pk, mut pn) = (
        super::Bf16WeightPtr(0x1000),
        super::F32InputPtr(0x2000),
        super::F32OutPtr(0x3000),
        super::KDim(8192),
        super::NDim(2048),
    );
    let args = super::bf16_gemv1_kernel_args(&mut pw, &mut px, &mut po, &mut pk, &mut pn);
    assert_eq!(args[0], std::ptr::addr_of_mut!(pw.0).cast());
    assert_eq!(args[1], std::ptr::addr_of_mut!(px.0).cast());
    assert_eq!(args[2], std::ptr::addr_of_mut!(po.0).cast());
    assert_eq!(args[3], std::ptr::addr_of_mut!(pk.0).cast());
    assert_eq!(args[4], std::ptr::addr_of_mut!(pn.0).cast());
}
