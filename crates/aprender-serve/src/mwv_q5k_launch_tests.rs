use super::plan_mwv_q5k_launch;

#[test]
fn plan_mwv_q5k_launch_clamps_warps_and_separates_cache_keys_and_block_dims() {
    // Zero warps clamps to 1 warp / 32 threads (kills `.max(1)` removal).
    assert_eq!(plan_mwv_q5k_launch(256, 64, 0), (1, [256, 64, 1], 32));
    // Default GPU profile (3 warps = 96 threads).
    assert_eq!(plan_mwv_q5k_launch(256, 64, 3), (3, [256, 64, 3], 96));
    // Distinct warp counts for identical (k, n) must produce distinct cache keys and block widths.
    let p4 = plan_mwv_q5k_launch(256, 64, 4);
    let p1 = plan_mwv_q5k_launch(256, 64, 1);
    assert_eq!(p4, (4, [256, 64, 4], 128));
    assert_eq!(p1, (1, [256, 64, 1], 32));
    assert_ne!(p4.1, p1.1);
    assert_ne!(p4.2, p1.2);
    // Distinct k, n, warps pin argument order (kills k/n swap).
    assert_eq!(plan_mwv_q5k_launch(1024, 128, 6), (6, [1024, 128, 6], 192));

    // Default-CI verbatim pin on cuda/executor/device.rs::q5k_gemv_into dispatch & LaunchConfig.
    let dev_src = include_str!("cuda/executor/device.rs");
    let fn_idx = dev_src
        .find("pub fn q5k_gemv_into(")
        .expect("q5k_gemv_into");
    let body = &dev_src[fn_idx..fn_idx + 900];
    let expected_setup = concat!(
        "        // Multi-warp Q5_K GEMV with hoisted scale/qh/qs loads (Stage 2a)\n",
        "        let (num_warps, key_dims, block_x) =\n",
        "            crate::mwv_q5k_launch::plan_mwv_q5k_launch(k, n, self.gpu_profile.mwv_warps);\n",
        "        let kernel_type = KernelType::MwvQ5KGemv { k, n, num_warps };\n",
        "        let kernel_name = self.kernels.kernel_name(&kernel_type);\n",
        "        let cache_key = module_key!(\n",
        "            self, \"mwv_q5k_gemv_{}_{}_{}\", key_dims[0], key_dims[1], key_dims[2]\n",
        "        );\n",
        "        let config = LaunchConfig::grid_2d(n, 1, block_x, 1);",
    );
    assert!(
        body.contains(expected_setup),
        "device.rs::q5k_gemv_into launch setup must match pinned golden verbatim"
    );

    // Default-CI verbatim pins on aprender-gpu multi_warp.rs warp/shared-memory/reduction invariants.
    let mw_src = include_str!("../../aprender-gpu/src/kernels/quantize/q5k/multi_warp.rs");
    for needle in [
        "num_warps: num_warps.max(1)",
        "let num_warps = self.num_warps.max(1);",
        ".shared_memory((num_warps * 4) as usize)",
        "ctx.add_u32_inplace(sb_idx, num_warps);",
        "for stride in [16u32, 8, 4, 2, 1] { let tmp = ctx.shfl_down_f32(acc, stride, 0xFFFF_FFFF); ctx.add_f32_inplace(acc, tmp); }",
        "ctx.bar_sync(0);",
        "for w in 0..num_warps { let wo = ctx.mov_u64_imm(u64::from(w * 4)); let pv = ctx.ld_shared_f32(wo); ctx.add_f32_inplace(fs, pv); }",
    ] {
        assert!(
            mw_src.contains(needle),
            "multi_warp.rs must match pinned line: {needle}"
        );
    }
}
