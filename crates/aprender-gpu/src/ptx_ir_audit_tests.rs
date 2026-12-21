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
    assert!(rf
        .receipt_sha256
        .bytes()
        .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)));
    // Pin exact receipt_sha256 == SHA-256(canonical kernels JSON array).
    assert_eq!(
        rf.receipt_sha256,
        sha256_hex(format_kernels_json(&rf.kernels).as_bytes())
    );
    let names: Vec<&str> = rf.kernels.iter().map(|k| k.name.as_str()).collect();
    assert_eq!(names, vec!["k0", "k1", "k2", "k3", "k4", "k5"]);

    // Known-answer SHA-256 vector for empty PTX (kills uppercase hex and reversed byte order).
    let mut empty_ptx = six_good();
    empty_ptx[0].ptx = "";
    let re = audit_ptx_kernels(&empty_ptx).expect("empty ptx");
    assert_eq!(
        re.kernels[0].ptx_sha256,
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_ne!(rf.receipt_sha256, re.receipt_sha256);

    // Full exact to_json() pin with distinct per-kernel bool combinations.
    let mut mixed = six_good();
    mixed[0].ptx = "";
    mixed[1].ptx =
        ".version 8.0\n.target sm_89\n.address_size 64\nk_loop:\n@%p0 ret;\nbar.sync 0;\nbra k_loop;\n";
    mixed[2].shared_mem_bytes = MAX_SHARED_MEM_BYTES + 4;
    mixed[3].block = (16, 1, 1);
    let rm = audit_ptx_kernels(&mixed).expect("mixed");
    assert!(!rm.passed);
    assert_eq!(rm.failed_count, 4);
    let expected_json = format!(
        "{{\"schema_version\":\"ptx-ir-audit-v1\",\"min_kernels_required\":6,\"audited_count\":6,\"failed_count\":4,\"passed\":false,\"kernels\":[\
         {{\"name\":\"k0\",\"contract_id\":\"ptx-codegen-safety-v1\",\"equation\":\"target_directive_present\",\"target_present\":false,\"barrier_safe\":true,\"tile_valid\":true,\"launch_bounds_valid\":true,\"ptx_sha256\":\"{}\"}},\
         {{\"name\":\"k1\",\"contract_id\":\"ptx-codegen-safety-v1\",\"equation\":\"target_directive_present\",\"target_present\":true,\"barrier_safe\":false,\"tile_valid\":true,\"launch_bounds_valid\":true,\"ptx_sha256\":\"{}\"}},\
         {{\"name\":\"k2\",\"contract_id\":\"ptx-codegen-safety-v1\",\"equation\":\"target_directive_present\",\"target_present\":true,\"barrier_safe\":true,\"tile_valid\":false,\"launch_bounds_valid\":true,\"ptx_sha256\":\"{}\"}},\
         {{\"name\":\"k3\",\"contract_id\":\"ptx-codegen-safety-v1\",\"equation\":\"target_directive_present\",\"target_present\":true,\"barrier_safe\":true,\"tile_valid\":true,\"launch_bounds_valid\":false,\"ptx_sha256\":\"{}\"}},\
         {{\"name\":\"k4\",\"contract_id\":\"ptx-codegen-safety-v1\",\"equation\":\"target_directive_present\",\"target_present\":true,\"barrier_safe\":true,\"tile_valid\":true,\"launch_bounds_valid\":true,\"ptx_sha256\":\"{}\"}},\
         {{\"name\":\"k5\",\"contract_id\":\"ptx-codegen-safety-v1\",\"equation\":\"target_directive_present\",\"target_present\":true,\"barrier_safe\":true,\"tile_valid\":true,\"launch_bounds_valid\":true,\"ptx_sha256\":\"{}\"}}\
         ],\"receipt_sha256\":\"{}\"}}",
        rm.kernels[0].ptx_sha256,
        rm.kernels[1].ptx_sha256,
        rm.kernels[2].ptx_sha256,
        rm.kernels[3].ptx_sha256,
        rm.kernels[4].ptx_sha256,
        rm.kernels[5].ptx_sha256,
        rm.receipt_sha256,
    );
    assert_eq!(rm.to_json(), expected_json);

    // Anti-vacuity: 0 and 5 kernels fail closed with exact error message.
    assert_eq!(
        audit_ptx_kernels(&[]).unwrap_err(),
        "anti-vacuity refusal: audited 0 kernels, minimum required is 6"
    );
    assert_eq!(
        audit_ptx_kernels(&forward[..5]).unwrap_err(),
        "anti-vacuity refusal: audited 5 kernels, minimum required is 6"
    );

    // Metadata validation: empty or JSON-breaking / control chars (incl. tab) fail closed.
    for mutate in [
        (|v: &mut [PtxAuditInput<'_>]| v[0].name = "") as fn(&mut [PtxAuditInput<'_>]),
        |v| v[0].contract_id = "",
        |v| v[0].equation = "",
        |v| v[0].name = "bad\"name",
        |v| v[0].name = "bad\tname",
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
    // 1. target_present: indented directives + non-target .targetX pass; bad/missing/dup/prefix fail.
    let mut indented = six_good();
    indented[0].ptx = "  .version 8.0\n.targetX\n  .target sm_89\n  .address_size 64\n";
    assert!(audit_ptx_kernels(&indented).expect("indented ok").passed);

    for bad_ptx in [
        ".target sm_89\n.address_size 64\n",
        ".versionX 8.0\n.target sm_89\n.address_size 64\n",
        ".version 8.0\n.target sm_89\n",
        ".version 8.0\n.target sm_89\n.address_size 32\n",
        ".version 8.0\n.target sm_89\n.address_size 164\n",
        ".version 8.0\n.target sm_89\n.address_size 640\n",
        ".version 8.0\n.address_size 64\n",
        ".version 8.0\n.target sm_70\n.address_size 64\n",
        ".version 8.0\n.target sm_890\n.address_size 64\n",
        ".version 8.0\n.target sm_89\n.target sm_89\n.address_size 64\n",
    ] {
        let mut inp = six_good();
        inp[0].ptx = bad_ptx;
        let rec = audit_ptx_kernels(&inp).expect("audit runs");
        assert!(!rec.passed, "expected fail for: {bad_ptx}");
        assert_eq!(rec.failed_count, 1);
        assert!(!rec.kernels[0].target_present);
    }

    // 2. barrier_safe: statement-level CFG back-edge loops (all barrier ops, exit;, ret;, ret.uni;,
    //    brx.*, multi-statement lines, label+inst lines, block comments, unknown targets, .rfind).
    for (lbl, bar_inst, exit_inst, esc_lbl) in [
        ("k_loop", "bar.sync 0;", "@%p0 bra exit;", "exit"),
        ("k_loop", "bar.arrive 0, 32;", "@!%p0 bra exit;", "exit"),
        ("k_loop", "bar.warp.sync 0;", "@%p0 bra exit;", "exit"),
        ("k_loop", "bar.cta.sync 0;", "@%p0 bra exit;", "exit"),
        ("k_loop", "bar.cta.arrive 0;", "@%p0 bra exit;", "exit"),
        (
            "k_loop",
            "bar.red.and.b32 %r0, 0, %p1;",
            "@%p0 bra exit;",
            "exit",
        ),
        ("k_loop", "barrier.sync 0;", "@%p0 bra exit;", "exit"),
        (
            "k_loop",
            "barrier.sync.aligned 0;",
            "@%p0 bra exit;",
            "exit",
        ),
        ("k_loop", "barrier.cta.sync 0;", "@%p0 bra exit;", "exit"),
        (
            "k_loop",
            "barrier.cta.sync.aligned 0;",
            "@%p0 bra exit;",
            "exit",
        ),
        (
            "k_loop",
            "barrier.cluster.arrive;",
            "@%p0 bra exit;",
            "exit",
        ),
        ("k_loop", "bar.sync 0;", "bra.uni exit;", "exit"),
        ("k_loop", "bar.sync 0;", "@%p0 bra $L__BB0_9;", "$L__BB0_9"),
        ("head", "bar.sync 0;", "@%p0 bra exit;", "exit"),
        (".loop_x", "bar.sync 0;", "@%p0 bra exit;", "exit"),
        ("$L__BB0_2", "bar.sync 0;", "@%p0 ret;", "exit"),
        ("k_loop", "bar.sync 0;", "@%p0 ret.uni;", "exit"),
        ("k_loop", "bar.sync 0;", "@%p0 exit;", "exit"),
        ("k_loop", "bar.sync 0;", "brx.idx %r0, tbl;", "exit"),
        ("k_loop", "bar.sync 0;", "ret ;", "exit"),
        ("k_loop", "bar.sync 0;", "@%p0\tret;", "exit"),
        ("k_loop", "bar.sync 0;", "ret; // done", "exit"),
        ("k_loop", "bar.sync 0;", "bra\texit;", "exit"),
    ] {
        let bad_barrier_ptx = format!(
            ".version 8.0\n.target sm_89\n.address_size 64\n.visible .entry bad_bar() {{\n\
             {lbl}:\n{exit_inst}\n{bar_inst}\nbra {lbl};\n{esc_lbl}:\nret;\n}}\n"
        );
        let mut inp_bar = six_good();
        inp_bar[0].ptx = &bad_barrier_ptx;
        let rec_bar = audit_ptx_kernels(&inp_bar).expect("barrier audit");
        assert!(
            !rec_bar.passed,
            "lbl={lbl} bar={bar_inst} exit={exit_inst} must fail"
        );
        assert_eq!(rec_bar.failed_count, 1);
        assert!(rec_bar.kernels[0].target_present);
        assert!(!rec_bar.kernels[0].barrier_safe);
    }

    // Multi-statement lines, label+inst, block comments, malformed/chained labels, brx back-edge, p<hdr.
    for extra_bad in [
        ".version 8.0\n.target sm_89\n.address_size 64\nk_loop:\n@%p0 bra exit; bar.sync 0;\nbra k_loop;\nexit:\nret;\n",
        ".version 8.0\n.target sm_89\n.address_size 64\nk_loop:\n@%p0 bra exit;\nbar.sync 0; bra k_loop;\nexit:\nret;\n",
        ".version 8.0\n.target sm_89\n.address_size 64\nk_loop: @%p0 bra exit;\nbar.sync 0;\nbra k_loop;\nexit:\nret;\n",
        ".version 8.0\n.target sm_89\n.address_size 64\nk_loop:\n@%p0 bra exit;\nmid: bar.sync 0;\nbra k_loop;\nexit:\nret;\n",
        ".version 8.0\n.target sm_89\n.address_size 64\nk_loop:\n@%p0 bra exit;\nm: n: bar.sync 0;\nbra k_loop;\nexit:\nret;\n",
        ".version 8.0\n.target sm_89\n.address_size 64\nk_loop:\n@%p0 bra exit;\nx y: bar.sync 0;\nbra k_loop;\nexit:\nret;\n",
        ".version 8.0\n.target sm_89\n.address_size 64\nk_loop:\n@%p0 bra exit;\nx\ty: bar.sync 0;\nbra k_loop;\nexit:\nret;\n",
        ".version 8.0\n.target sm_89\n.address_size 64\nk_loop:\n@%p0 bra exit;\n: bar.sync 0;\nbra k_loop;\nexit:\nret;\n",
        ".version 8.0\n.target sm_89\n.address_size 64\nk_loop:\n@%p0 bra exit;\n/* b */ bar.sync 0;\nbra k_loop;\nexit:\nret;\n",
        ".version 8.0\n.target sm_89\n.address_size 64\nk_loop:\n@%p0 /* x */ bra exit;\nbar.sync 0;\nbra k_loop;\nexit:\nret;\n",
        ".version 8.0\n.target sm_89\n.address_size 64\nk_loop:\n@%p0 bra exit;\nbar.sync 0;\nbrx.idx %r0, tbl;\nexit:\nret;\n",
        ".version 8.0\n.target sm_89\n.address_size 64\npre:\nmov.u32 %r0, 0;\nk_loop:\n@%p0 bra pre;\nbar.sync 0;\nbra k_loop;\nexit:\nret;\n",
        ".version 8.0\n.target sm_89\n.address_size 64\nk_loop:\nbar.sync 0;\n@%p0 bra exit;\nbar.sync 0;\nbra k_loop;\nexit:\nret;\n",
        ".version 8.0\n.target sm_89\n.address_size 64\nk_loop:\n@%p0 bra nowhere;\nbar.sync 0;\nbra k_loop;\nret;\n",
        ".version 8.0\n.target sm_89\n.address_size 64\nbar.sync 0;\nk_loop:\n@%p0 bra exit;\nbar.sync 0;\nbra k_loop;\nexit:\nret;\n",
    ] {
        let mut inp = six_good();
        inp[0].ptx = extra_bad;
        let rec = audit_ptx_kernels(&inp).expect("extra bad barrier");
        assert!(!rec.passed, "expected fail for: {extra_bad}");
        assert!(!rec.kernels[0].barrier_safe);
    }

    // Safe cases: exit after last barrier, internal branch (incl. bra hdr killing p<hdr->p<=hdr),
    // post-loop exit, comments, non-barrier bar.xyz/barrier.xyz, brx without barrier, no barrier.
    for safe_ptx in [
        ".version 8.0\n.target sm_89\n.address_size 64\nk_loop:\nbar.sync 0;\n@%p0 bra exit;\nbra k_loop;\nk_loop_done:\nexit:\nret;\n",
        ".version 8.0\n.target sm_89\n.address_size 64\nk_loop:\n@%p0 bra k_loop;\nbar.sync 0;\nbra k_loop;\nexit:\nret;\n",
        ".version 8.0\n.target sm_89\n.address_size 64\nk_loop:\n@%p0 bra inner;\ninner:\nbar.sync 0;\nbra k_loop;\nexit:\nret;\n",
        ".version 8.0\n.target sm_89\n.address_size 64\nk_loop: bar.sync 0;\n@%p0 bra exit;\nbra k_loop;\nexit:\nret;\n",
        ".version 8.0\n.target sm_89\n.address_size 64\nk_loop:\nbar.sync 0;\nbra k_loop;\nk_loop_done:\n@%p0 bra exit;\nexit:\nret;\n",
        ".version 8.0\n.target sm_89\n.address_size 64\nk_loop:\n// a; ret;\nbar.sync 0;\nbra k_loop;\nexit:\nret;\n",
        ".version 8.0\n.target sm_89\n.address_size 64\nk_loop:\n/* a; ret; */\nbar.sync 0;\nbra k_loop;\nexit:\nret;\n",
        ".version 8.0\n.target sm_89\n.address_size 64\nk_loop:\n@%p0 bra exit;\nbar.xyz 0;\nbra k_loop;\nexit:\nret;\n",
        ".version 8.0\n.target sm_89\n.address_size 64\nk_loop:\n@%p0 bra exit;\nbarrier.xyz 0;\nbra k_loop;\nexit:\nret;\n",
        ".version 8.0\n.target sm_89\n.address_size 64\nk_loop:\n@%p0 bra tail;\nbar.sync 0;\ntail:\nbra k_loop;\nexit:\nret;\n",
        ".version 8.0\n.target sm_89\n.address_size 64\nstart:\n@%p0 bra exit;\nbar.sync 0;\nexit:\nret;\n",
        ".version 8.0\n.target sm_89\n.address_size 64\nk_loop:\n@%p0 bra exit;\nbrx.idx %r0, tbl;\nexit:\nret;\n",
        ".version 8.0\n.target sm_89\n.address_size 64\nk_loop:\n@%p0 bra exit;\nbra k_loop;\nexit:\nret;\n",
    ] {
        let mut inp = six_good();
        inp[0].ptx = safe_ptx;
        assert!(
            audit_ptx_kernels(&inp).expect("safe barrier").passed,
            "expected safe for: {safe_ptx}"
        );
    }

    // 3. tile_valid boundaries: 4 and 49_152 pass; 49_156 and 49_150 fail.
    for ok_smem in [4usize, MAX_SHARED_MEM_BYTES] {
        let mut inp = six_good();
        inp[0].shared_mem_bytes = ok_smem;
        assert!(
            audit_ptx_kernels(&inp).expect("ok smem").passed,
            "smem={ok_smem} must pass"
        );
    }
    for bad_smem in [MAX_SHARED_MEM_BYTES + 4, MAX_SHARED_MEM_BYTES - 2] {
        let mut inp = six_good();
        inp[0].shared_mem_bytes = bad_smem;
        let rec = audit_ptx_kernels(&inp).expect("smem audit");
        assert!(!rec.passed, "smem={bad_smem} must fail");
        assert_eq!(rec.failed_count, 1);
        assert!(!rec.kernels[0].tile_valid);
    }

    // 4. launch_bounds_valid: all 3 block axes, warp multiple, overflow wrapping to 32/64.
    for ok_blk in [(32, 32, 1), (1, 32, 1), (1, 1, 32)] {
        let mut inp = six_good();
        inp[0].block = ok_blk;
        assert!(
            audit_ptx_kernels(&inp).expect("ok blk").passed,
            "block={ok_blk:?} must pass"
        );
    }
    for (grid, block) in [
        ((0, 1, 1), (32, 1, 1)),
        ((1, 0, 1), (32, 1, 1)),
        ((1, 1, 0), (32, 1, 1)),
        ((1, 1, 1), (0, 1, 1)),
        ((1, 1, 1), (16, 1, 1)),
        ((1, 1, 1), (31, 1, 1)),
        ((1, 1, 1), (33, 1, 1)),
        ((1, 1, 1), (33, 32, 1)),
        ((1, 1, 1), (1056, 1, 1)),
        ((1, 1, 1), (2_147_483_664, 2, 1)),
        ((1, 1, 1), (2_147_483_680, 2, 1)),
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
