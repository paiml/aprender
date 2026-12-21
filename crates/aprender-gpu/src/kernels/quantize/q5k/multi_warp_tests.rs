use super::*;

#[test]
fn test_mwv_q5k_name_params_shared_mem_and_barrier_safety() {
    let k4 = MultiWarpQ5KGemvKernel::with_warps(4096, 2048, 4);
    assert_eq!(k4.name(), "mwv_q5k_gemv");
    let ptx = k4.emit_ptx();
    assert!(ptx.contains(".visible .entry mwv_q5k_gemv"));
    let p_y = ptx.find(".param .u64 y_ptr").expect("y_ptr param");
    let p_w = ptx.find(".param .u64 w_ptr").expect("w_ptr param");
    let p_x = ptx.find(".param .u64 x_ptr").expect("x_ptr param");
    let p_k = ptx.find(".param .u32 k_dim").expect("k_dim param");
    let p_n = ptx.find(".param .u32 n_dim").expect("n_dim param");
    assert!(p_y < p_w && p_w < p_x && p_x < p_k && p_k < p_n);
    assert!(k4.analyze_barrier_safety().is_safe);

    let loop_start = ptx.find("mwv_q5k_sb_loop:").expect("sb loop");
    let loop_end = ptx.find("mwv_q5k_sb_end:").expect("sb end");
    let prologue = &ptx[..loop_start];
    let loop_body = &ptx[loop_start..loop_end];
    let epilogue = &ptx[loop_end..];

    // 1. Prologue-anchored checks (cannot be satisfied by loop body).
    // OOB guard uses strict `>=` (setp.ge.u32, 0 setp.gt.u32).
    assert_eq!(prologue.matches("setp.ge.u32").count(), 1);
    assert_eq!(prologue.matches("setp.gt.u32").count(), 0);
    // Ceiling superblock count adds 255 to k_dim.
    assert!(
        prologue
            .lines()
            .map(str::trim)
            .any(|l| l.starts_with("add.u32") && l.ends_with(", 255;")),
        "missing k_dim + 255 in prologue"
    );
    // Exact ordered mask/shift immediates in prologue: [63, 15, 1, 4, 6] (kills swap & shift mutants).
    let pro_movs: Vec<&str> = prologue
        .lines()
        .map(str::trim)
        .filter(|l| l.starts_with("mov.u32"))
        .collect();
    let expected_imms = [", 63;", ", 15;", ", 1;", ", 4;", ", 6;", ", 0;"];
    let mut pos = 0usize;
    for needle in expected_imms {
        let rel = pro_movs[pos..]
            .iter()
            .position(|l| l.ends_with(needle))
            .unwrap_or_else(|| {
                panic!("missing ordered prologue mov.u32 `{needle}` in {pro_movs:?}")
            });
        pos += rel + 1;
    }
    // Pin sb_idx += warp_id right before mwv_q5k_sb_loop: (kills deleted add_u32_reg_inplace).
    let warp_reg = prologue
        .lines()
        .map(str::trim)
        .find(|l| l.starts_with("div.u32") && l.ends_with(", 32;"))
        .expect("warp_id div.u32")
        .split_whitespace()
        .nth(1)
        .expect("warp_reg")
        .trim_end_matches(',');
    let last_pro = prologue
        .lines()
        .map(str::trim)
        .rfind(|l| !l.is_empty())
        .expect("last prologue line");
    assert!(
        last_pro.starts_with("add.u32") && last_pro.ends_with(&format!(", {warp_reg};")),
        "expected sb_idx += warp_id (`{warp_reg}`) right before sb_loop, got `{last_pro}`"
    );

    // 2. Loop-body-anchored checks.
    assert_eq!(loop_body.matches("ld.global.b16").count(), 2);
    assert_eq!(loop_body.matches("ld.global.u8").count(), 17);
    assert_eq!(loop_body.matches("ld.global.f32").count(), 8);
    assert_eq!(loop_body.matches("fma.rn.f32").count(), 8);
    assert_eq!(loop_body.matches("sub.f32").count(), 8);
    assert!(!loop_body.contains("div.u32"));
    assert!(!loop_body.contains("rem.u32"));
    // Pin setp.lt.u32 compares against the exact k_dim register loaded in prologue (x8, 0 setp.le).
    let k_dim_reg = prologue
        .lines()
        .map(str::trim)
        .find(|l| l.contains("[k_dim]"))
        .expect("ld.param k_dim")
        .split_whitespace()
        .nth(1)
        .expect("k_dim_reg")
        .trim_end_matches(',');
    let lt_lines: Vec<&str> = loop_body
        .lines()
        .map(str::trim)
        .filter(|l| l.starts_with("setp.lt.u32"))
        .collect();
    assert_eq!(lt_lines.len(), 8);
    assert_eq!(loop_body.matches("setp.le.u32").count(), 0);
    for l in &lt_lines {
        assert!(
            l.ends_with(&format!(", {k_dim_reg};")),
            "expected setp.lt.u32 against k_dim (`{k_dim_reg}`), got `{l}`"
        );
    }
    // Pin exact ordered mov.u64 offsets in loop body: dmin(2), scales(4..=15), qh(16), qs(48,80,112,144).
    let loop_u64_imms: Vec<u64> = loop_body
        .lines()
        .map(str::trim)
        .filter(|l| l.starts_with("mov.u64"))
        .filter_map(|l| l.rsplit(", ").next()?.trim_end_matches(';').parse().ok())
        .collect();
    assert_eq!(
        loop_u64_imms,
        vec![2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 48, 80, 112, 144]
    );

    // 3. Epilogue-anchored checks: 5 shfl strides, warp_id*4 smem store, bar.sync placement, ordered w*4 reads.
    let shfl_lines: Vec<&str> = epilogue
        .lines()
        .map(str::trim)
        .filter(|l| l.starts_with("shfl.sync.down.b32"))
        .collect();
    assert_eq!(shfl_lines.len(), 5);
    for (line, stride) in shfl_lines.iter().zip([16u32, 8, 4, 2, 1]) {
        assert!(line.contains(&format!(", {stride},")));
    }
    assert!(
        epilogue
            .lines()
            .map(str::trim)
            .any(|l| l.starts_with("mul.lo.u32") && l.contains(warp_reg) && l.ends_with(", 4;")),
        "missing warp_id * 4 shared-memory store offset in epilogue"
    );
    let skip_sm = epilogue.find("mwv_q5k_skip_sm:").expect("skip_sm label");
    let bar = epilogue.find("bar.sync 0;").expect("bar.sync 0");
    let first_ld_sm = epilogue.find("ld.shared.f32").expect("ld.shared.f32");
    assert!(skip_sm < bar && bar < first_ld_sm);
    assert!(epilogue.contains("st.shared.f32"));
    assert!(epilogue.contains("st.global.f32"));

    // 4. Pin exact super-block stride + shared memory bytes + ordered w*4 smem reads across ALL warp counts.
    for warps in [1u32, 2, 3, 4, 6, 8] {
        let kw = MultiWarpQ5KGemvKernel::with_warps(256, 64, warps);
        assert_eq!(kw.num_warps, warps);
        assert_eq!(kw.build_ptx().shared_memory_bytes(), (warps * 4) as usize);
        let wp = kw.emit_ptx();
        assert_eq!(wp.matches("ld.shared.f32").count(), warps as usize);
        let ls = wp.find("mwv_q5k_sb_loop:").expect("loop start");
        let le = wp.find("mwv_q5k_sb_end:").expect("loop end");
        let lines: Vec<&str> = wp[ls..le]
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .collect();
        let bra_idx = lines
            .iter()
            .position(|&l| l == "bra mwv_q5k_sb_loop;")
            .expect("bra mwv_q5k_sb_loop");
        let stride_line = lines[bra_idx - 1];
        assert!(
            stride_line.starts_with("add.u32") && stride_line.ends_with(&format!(", {warps};")),
            "expected sb_idx stride {warps} before branch, got `{stride_line}`"
        );
        let epi_u64_imms: Vec<u64> = wp[le..]
            .lines()
            .map(str::trim)
            .filter(|l| l.starts_with("mov.u64"))
            .filter_map(|l| l.rsplit(", ").next()?.trim_end_matches(';').parse().ok())
            .collect();
        let want_sm_offs: Vec<u64> = (0..u64::from(warps)).map(|w| w * 4).collect();
        assert_eq!(epi_u64_imms, want_sm_offs);
    }
    let k0 = MultiWarpQ5KGemvKernel::with_warps(256, 64, 0);
    assert_eq!(k0.num_warps, 1);
    assert_eq!(k0.build_ptx().shared_memory_bytes(), 4);
    assert_eq!(k0.emit_ptx().matches("ld.shared.f32").count(), 1);
}
