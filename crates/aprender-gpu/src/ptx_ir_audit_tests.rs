use super::*;

const GOOD_PTX_89: &str = "\
.version 8.0
.target sm_89
.address_size 64

.visible .entry stub() {
    ret;
}
";

fn sample_input<'a>(name: &'a str, ptx: &'a str) -> PtxAuditInput<'a> {
    PtxAuditInput {
        name,
        contract_id: "ptx-codegen-safety-v1",
        equation: "target_directive_present",
        ptx,
        grid: (1, 1, 1),
        block: (32, 1, 1),
        shared_mem_bytes: 0,
        target_sm: 89,
    }
}

fn six_good<'a>() -> [PtxAuditInput<'a>; 6] {
    [
        sample_input("k0", GOOD_PTX_89),
        sample_input("k1", GOOD_PTX_89),
        sample_input("k2", GOOD_PTX_89),
        sample_input("k3", GOOD_PTX_89),
        sample_input("k4", GOOD_PTX_89),
        sample_input("k5", GOOD_PTX_89),
    ]
}

#[test]
fn audit_is_order_independent_and_rejects_vacuity_and_bad_metadata() {
    assert_eq!(MIN_KERNELS_REQUIRED, 6);
    assert_eq!(MAX_SHARED_MEM_BYTES, 49_152);
    assert_eq!(MAX_THREADS_PER_BLOCK, 1024);
    assert_eq!(SCHEMA_VERSION, "ptx-ir-audit-v1");

    let forward = six_good();
    let mut reversed = six_good();
    reversed.reverse();
    let rf = audit_ptx_kernels(&forward).expect("forward");
    let rr = audit_ptx_kernels(&reversed).expect("reversed");
    assert_eq!(rf, rr);
    assert_eq!(rf.to_json(), rr.to_json());
    assert!(rf.passed);
    assert_eq!(rf.failed_count, 0);
    assert_eq!(rf.audited_count, 6);
    assert_eq!(rf.min_kernels_required, 6);
    assert_eq!(rf.schema_version, "ptx-ir-audit-v1");
    assert_eq!(rf.receipt_sha256.len(), 64);
    assert!(rf.receipt_sha256.bytes().all(|b| b.is_ascii_hexdigit()));
    assert!(rf.to_json().starts_with(
        "{\"schema_version\":\"ptx-ir-audit-v1\",\"min_kernels_required\":6,\"audited_count\":6,\"failed_count\":0,\"passed\":true,\"kernels\":["
    ));
    assert!(rf
        .to_json()
        .ends_with(&format!(",\"receipt_sha256\":\"{}\"}}", rf.receipt_sha256)));
    let names: Vec<&str> = rf.kernels.iter().map(|k| k.name.as_str()).collect();
    assert_eq!(names, vec!["k0", "k1", "k2", "k3", "k4", "k5"]);

    // Changing 1 byte in PTX mutates both ptx_sha256 and receipt_sha256.
    let mut tweaked = six_good();
    tweaked[0].ptx =
        ".version 8.0\n.target sm_89\n.address_size 64\n.visible .entry stub2() { ret; }\n";
    let rt = audit_ptx_kernels(&tweaked).expect("tweaked");
    assert_ne!(rf.kernels[0].ptx_sha256, rt.kernels[0].ptx_sha256);
    assert_ne!(rf.receipt_sha256, rt.receipt_sha256);

    // Anti-vacuity: 0 and 5 kernels fail closed with exact error message.
    assert_eq!(
        audit_ptx_kernels(&[]).unwrap_err(),
        "anti-vacuity refusal: audited 0 kernels, minimum required is 6"
    );
    assert_eq!(
        audit_ptx_kernels(&forward[..5]).unwrap_err(),
        "anti-vacuity refusal: audited 5 kernels, minimum required is 6"
    );

    // Metadata validation: empty or JSON-breaking characters fail closed.
    for mutate in [
        (|v: &mut [PtxAuditInput<'_>]| v[0].name = "") as fn(&mut [PtxAuditInput<'_>]),
        |v| v[0].contract_id = "",
        |v| v[0].equation = "",
        |v| v[0].name = "bad\"name",
        |v| v[0].contract_id = "bad\\id",
        |v| v[0].equation = "bad\neq",
    ] {
        let mut bad = six_good();
        mutate(&mut bad);
        assert_eq!(
            audit_ptx_kernels(&bad).unwrap_err(),
            "invalid kernel audit metadata: empty or unescaped JSON character"
        );
    }

    // Duplicate kernel name fails closed.
    let mut dup = six_good();
    dup[5].name = "k0";
    assert_eq!(
        audit_ptx_kernels(&dup).unwrap_err(),
        "duplicate kernel name in audit: k0"
    );
}

#[test]
fn known_bad_ptx_and_boundary_violations_fail_audit() {
    // 1. target_present failures: missing .version, missing .address_size 64,
    //    missing .target, wrong SM target, duplicate .target.
    for bad_ptx in [
        ".target sm_89\n.address_size 64\n",
        ".version 8.0\n.target sm_89\n",
        ".version 8.0\n.address_size 64\n",
        ".version 8.0\n.target sm_70\n.address_size 64\n",
        ".version 8.0\n.target sm_89\n.target sm_89\n.address_size 64\n",
    ] {
        let mut inp = six_good();
        inp[0].ptx = bad_ptx;
        let rec = audit_ptx_kernels(&inp).expect("audit runs");
        assert!(!rec.passed, "expected fail for: {bad_ptx}");
        assert_eq!(rec.failed_count, 1);
        assert!(!rec.kernels[0].target_present);
    }

    // 2. barrier_safe: loop early-exit before bar.sync / bar.arrive fails,
    //    while exit AFTER bar.sync, after _done/_end, or with no barrier passes.
    for (bar_inst, pred) in [("bar.sync 0;", "@%p0"), ("bar.arrive 0, 32;", "@!%p0")] {
        let bad_barrier_ptx = format!(
            ".version 8.0\n.target sm_89\n.address_size 64\n.visible .entry bad_bar() {{\n\
             k_loop:\n{pred} bra exit;\n{bar_inst}\nbra k_loop;\nk_loop_done:\nexit:\nret;\n}}\n"
        );
        let mut inp_bar = six_good();
        inp_bar[0].ptx = &bad_barrier_ptx;
        let rec_bar = audit_ptx_kernels(&inp_bar).expect("barrier audit");
        assert!(!rec_bar.passed, "bar={bar_inst} pred={pred} must fail");
        assert_eq!(rec_bar.failed_count, 1);
        assert!(rec_bar.kernels[0].target_present);
        assert!(!rec_bar.kernels[0].barrier_safe);
    }
    for safe_ptx in [
        ".version 8.0\n.target sm_89\n.address_size 64\n.visible .entry ok1() {\nk_loop:\nbar.sync 0;\n@%p0 bra exit;\nbra k_loop;\nk_loop_done:\nexit:\nret;\n}\n",
        ".version 8.0\n.target sm_89\n.address_size 64\n.visible .entry ok2() {\nk_loop:\nbar.sync 0;\nbra k_loop;\nk_loop_end:\n@%p0 bra exit;\nexit:\nret;\n}\n",
        ".version 8.0\n.target sm_89\n.address_size 64\n.visible .entry ok3() {\nk_loop:\n@%p0 bra exit;\nbra k_loop;\nexit:\nret;\n}\n",
    ] {
        let mut inp = six_good();
        inp[0].ptx = safe_ptx;
        assert!(
            audit_ptx_kernels(&inp).expect("safe barrier").passed,
            "expected safe for: {safe_ptx}"
        );
    }

    // 3. tile_valid boundaries: 49_152 passes, 49_156 fails, 49_150 (unaligned) fails.
    let mut inp_ok_tile = six_good();
    inp_ok_tile[0].shared_mem_bytes = MAX_SHARED_MEM_BYTES;
    assert!(audit_ptx_kernels(&inp_ok_tile).expect("48KiB ok").passed);

    for bad_smem in [MAX_SHARED_MEM_BYTES + 4, MAX_SHARED_MEM_BYTES - 2] {
        let mut inp = six_good();
        inp[0].shared_mem_bytes = bad_smem;
        let rec = audit_ptx_kernels(&inp).expect("smem audit");
        assert!(!rec.passed, "smem={bad_smem} must fail");
        assert_eq!(rec.failed_count, 1);
        assert!(!rec.kernels[0].tile_valid);
    }

    // 4. launch_bounds_valid boundaries: grid zeros, non-warp block, >1024, overflow.
    let mut inp_max_blk = six_good();
    inp_max_blk[0].block = (32, 32, 1);
    assert!(audit_ptx_kernels(&inp_max_blk).expect("1024 ok").passed);

    for (grid, block) in [
        ((0, 1, 1), (32, 1, 1)),
        ((1, 0, 1), (32, 1, 1)),
        ((1, 1, 0), (32, 1, 1)),
        ((1, 1, 1), (0, 1, 1)),
        ((1, 1, 1), (31, 1, 1)),
        ((1, 1, 1), (33, 1, 1)),
        ((1, 1, 1), (1056, 1, 1)),
        ((1, 1, 1), (u32::MAX, 2, 1)),
        ((1, 1, 1), (2, 2, u32::MAX)),
    ] {
        let mut inp = six_good();
        inp[0].grid = grid;
        inp[0].block = block;
        let rec = audit_ptx_kernels(&inp).expect("launch audit");
        assert!(!rec.passed, "grid={grid:?} block={block:?} must fail");
        assert_eq!(rec.failed_count, 1);
        assert!(!rec.kernels[0].launch_bounds_valid);
    }
}
