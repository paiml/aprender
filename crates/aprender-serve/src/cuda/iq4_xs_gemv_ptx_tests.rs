use super::{CudaKernels, KernelType, IQ4_XS_GEMV_BLOCK_THREADS};
use crate::quantize::iq_grids::KVALUES_IQ4NL;

#[test]
fn iq4_xs_gemv_block_threads_is_four_warps() {
    assert_eq!(IQ4_XS_GEMV_BLOCK_THREADS, 128);
    assert_eq!(IQ4_XS_GEMV_BLOCK_THREADS % 32, 0);
}

#[test]
fn iq4_xs_gemv_ptx_uses_four_warp_coalesced_loads_and_shared_lut() {
    let kernels = CudaKernels::new();
    let kt = KernelType::Iq4XsGemv { k: 4096, n: 4096 };
    let name = kernels.kernel_name(&kt);
    let ptx = kernels.generate_ptx(&kt);

    assert_eq!(name, "iq4_xs_gemv_warp_reduce");
    assert!(ptx.contains(".visible .entry iq4_xs_gemv_warp_reduce("));
    assert!(ptx.contains(".shared .align 4 .f32 s_lut[16];"));
    assert!(ptx.contains(".shared .align 4 .f32 s_warp[4];"));

    // Codebook in PTX matches canonical KVALUES_IQ4NL table exactly.
    let expected_lut = format!(
        "kvalues_iq4nl[16] = {{{}}};",
        KVALUES_IQ4NL
            .iter()
            .map(i8::to_string)
            .collect::<Vec<_>>()
            .join(", ")
    );
    assert!(
        ptx.contains(&expected_lut),
        "missing canonical LUT: {expected_lut}"
    );

    // Coalesced header + qs + vectorized x loads and 4-warp stride.
    assert!(ptx.contains("ld.global.u32 %r14, [%rd4];"));
    assert!(ptx.contains("ld.global.u32 %r16, [%rd4+4];"));
    assert!(ptx.contains("ld.global.u32 %r19, [%rd5];"));
    assert!(ptx.contains("ld.global.v4.f32 {%f4, %f5, %f6, %f7}, [%rd6];"));
    assert!(ptx.contains("ld.global.v4.f32 {%f8, %f9, %f10, %f11}, [%rd6+64];"));
    assert!(ptx.contains("add.u32 %r13, %r13, 4;"));

    // Inner super-block loop uses shared LUT only (zero global codebook loads inside loop).
    let blk_start = ptx.find("$L_iq_blk:").expect("missing $L_iq_blk");
    let blk_end = ptx.find("$L_iq_blk_end:").expect("missing $L_iq_blk_end");
    let loop_body = &ptx[blk_start..blk_end];
    assert!(
        !loop_body.contains("ld.global.s32"),
        "inner loop must not read codebook from global memory"
    );
    assert_eq!(
        loop_body.matches("ld.shared.f32").count(),
        8,
        "expected 8 unrolled shared LUT lookups per lane per super-block"
    );

    // Every unrolled byte shift (0/4, 8/12, 16/20, 24/28) and tail-x offset is emitted.
    for b in 0..4u32 {
        assert!(loop_body.contains(&format!("shr.u32 %r21, %r19, {};", b * 8)));
        assert!(loop_body.contains(&format!("shr.u32 %r22, %r19, {};", b * 8 + 4)));
    }
    for (i, off) in [
        (4, 0),
        (5, 1),
        (6, 2),
        (7, 3),
        (8, 16),
        (9, 17),
        (10, 18),
        (11, 19),
    ] {
        assert!(loop_body.contains(&format!("add.u32 %r21, %r20, {off};")));
        assert!(loop_body.contains(&format!("ld.global.f32 %f{i}, [%rd6];")));
    }

    // Two-stage reduction: 5 warp-shuffle steps + 4-warp shared sum.
    let epilogue = &ptx[blk_end..];
    for delta in [16u32, 8, 4, 2, 1] {
        assert!(epilogue.contains(&format!(
            "shfl.sync.down.b32 %f14, %f0, {delta}, 31, 0xffffffff;"
        )));
    }
    for off in ["[%rd11]", "[%rd11+4]", "[%rd11+8]", "[%rd11+12]"] {
        assert!(epilogue.contains(off), "missing 4-warp shared load {off}");
    }
}
