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
    assert!(ptx.contains("bar.sync"));
    assert!(ptx.contains("shfl.sync.down.b32"));
    assert!(ptx.contains("st.shared.f32"));
    assert!(ptx.contains("ld.shared.f32"));
    assert!(ptx.contains("st.global.f32"));
    assert!(k4.analyze_barrier_safety().is_safe);

    // Exact hoisted global load counts per superblock:
    // 2 f16 (d, dmin), 17 u8 (12 scales + 1 qh + 4 qs), 8 predicated f32 (x).
    assert_eq!(ptx.matches("ld.global.b16").count(), 2);
    assert_eq!(ptx.matches("ld.global.u8").count(), 17);
    assert_eq!(ptx.matches("ld.global.f32").count(), 8);
    assert_eq!(ptx.matches("fma.rn.f32").count(), 8);
    // Zero div/rem inside the super-block loop (all sub-block indices are compile-time constants).
    let loop_start = ptx.find("mwv_q5k_sb_loop:").expect("sb loop");
    let loop_end = ptx.find("mwv_q5k_sb_end:").expect("sb end");
    let loop_body = &ptx[loop_start..loop_end];
    assert!(!loop_body.contains("div.u32"));
    assert!(!loop_body.contains("rem.u32"));
    // Pin super-block byte size (176), qh offset (16), qs chunk offsets (48, 80, 112, 144), and stride.
    assert!(loop_body.contains("176"));
    for off in ["16;", "48;", "80;", "112;", "144;"] {
        assert!(loop_body.contains(off), "missing offset {off} in sb loop");
    }
    assert!(loop_body.contains("add.u32") && loop_body.contains(", 4;"));

    for warps in [1u32, 2, 3, 4, 6, 8] {
        let kw = MultiWarpQ5KGemvKernel::with_warps(256, 64, warps);
        assert_eq!(kw.num_warps, warps);
        assert_eq!(kw.build_ptx().shared_memory_bytes(), (warps * 4) as usize);
        assert_eq!(
            kw.emit_ptx().matches("ld.shared.f32").count(),
            warps as usize
        );
    }
    // num_warps == 0 clamps to 1 warp (4 bytes smem, 1 ld.shared.f32).
    let k0 = MultiWarpQ5KGemvKernel::with_warps(256, 64, 0);
    assert_eq!(k0.num_warps, 1);
    assert_eq!(k0.build_ptx().shared_memory_bytes(), 4);
    assert_eq!(k0.emit_ptx().matches("ld.shared.f32").count(), 1);
}
