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
    assert!(ptx.contains("st.shared.f32"));
    assert!(ptx.contains("st.global.f32"));
    assert!(k4.analyze_barrier_safety().is_safe);

    // Exact bar.sync placement: AFTER mwv_q5k_skip_sm: and BEFORE first ld.shared.f32.
    let skip_sm = ptx.find("mwv_q5k_skip_sm:").expect("skip_sm label");
    let bar = ptx.find("bar.sync 0;").expect("bar.sync 0");
    let first_ld_sm = ptx.find("ld.shared.f32").expect("ld.shared.f32");
    assert!(skip_sm < bar && bar < first_ld_sm);

    // Pin all 5 warp-reduction shfl.sync.down.b32 strides (16, 8, 4, 2, 1).
    let shfl_lines: Vec<&str> = ptx
        .lines()
        .map(str::trim)
        .filter(|l| l.starts_with("shfl.sync.down.b32"))
        .collect();
    assert_eq!(shfl_lines.len(), 5);
    for (line, stride) in shfl_lines.iter().zip([16u32, 8, 4, 2, 1]) {
        assert!(
            line.contains(&format!(", {stride},")),
            "expected shfl stride {stride} in `{line}`"
        );
    }

    // Exact hoisted global load counts per superblock:
    // 2 f16 (d, dmin), 17 u8 (12 scales + 1 qh + 4 qs), 8 predicated f32 (x).
    assert_eq!(ptx.matches("ld.global.b16").count(), 2);
    assert_eq!(ptx.matches("ld.global.u8").count(), 17);
    assert_eq!(ptx.matches("ld.global.f32").count(), 8);
    assert_eq!(ptx.matches("fma.rn.f32").count(), 8);

    // Pin decode_scale_min / qh bitmask & shift constants in prologue.
    for imm in [63u32, 15, 1, 4, 6] {
        let needle = format!(", {imm};");
        assert!(
            ptx.lines()
                .map(str::trim)
                .any(|l| l.starts_with("mov.u32") && l.ends_with(&needle)),
            "missing mov.u32 immediate {imm}"
        );
    }

    // Zero div/rem inside the super-block loop (all sub-block indices are compile-time constants).
    let loop_start = ptx.find("mwv_q5k_sb_loop:").expect("sb loop");
    let loop_end = ptx.find("mwv_q5k_sb_end:").expect("sb end");
    let loop_body = &ptx[loop_start..loop_end];
    assert!(!loop_body.contains("div.u32"));
    assert!(!loop_body.contains("rem.u32"));
    // Pin k_dim bounds check uses strict `<` (setp.lt.u32 x8, zero setp.le.u32).
    assert_eq!(loop_body.matches("setp.lt.u32").count(), 8);
    assert_eq!(loop_body.matches("setp.le.u32").count(), 0);
    // Exact mov.u64 immediate checks for qh (16) and qs chunks (48, 80, 112, 144) — never substring-loose.
    for off in [16u64, 48, 80, 112, 144] {
        let needle = format!(", {off};");
        assert!(
            loop_body
                .lines()
                .map(str::trim)
                .any(|l| l.starts_with("mov.u64") && l.ends_with(&needle)),
            "missing exact mov.u64 offset {off} in sb loop"
        );
    }

    // Pin exact super-block stride (add.u32 ..., {warps}; right before bra mwv_q5k_sb_loop;),
    // shared memory bytes, and ld.shared.f32 count across ALL warp counts.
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
    }
    // num_warps == 0 clamps to 1 warp (4 bytes smem, 1 ld.shared.f32, stride 1).
    let k0 = MultiWarpQ5KGemvKernel::with_warps(256, 64, 0);
    assert_eq!(k0.num_warps, 1);
    assert_eq!(k0.build_ptx().shared_memory_bytes(), 4);
    assert_eq!(k0.emit_ptx().matches("ld.shared.f32").count(), 1);
}
