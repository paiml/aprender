use super::{validate_iq3_xxs_gemv_alignment, CudaKernels, KernelType, IQ3_XXS_GEMV_BLOCK_THREADS};

fn parse_ptx_array_u32(ptx: &str, prefix: &str) -> Vec<u32> {
    let rest = ptx.split_once(prefix).expect("missing PTX array prefix").1;
    let body = rest.split_once("};").expect("missing PTX array end").0;
    body.split(',')
        .map(|s| s.trim().parse::<u32>().expect("valid u32 entry"))
        .collect()
}

fn fnv1a_u32s(xs: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &x in xs {
        for b in x.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}

fn fnv1a_u8s(xs: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in xs {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

#[test]
fn iq3_xxs_gemv_block_threads_and_alignment_validator() {
    use crate::cuda::executor::CudaExecutor;

    assert_eq!(IQ3_XXS_GEMV_BLOCK_THREADS, 128);
    assert_eq!(IQ3_XXS_GEMV_BLOCK_THREADS % 32, 0);

    assert_eq!(validate_iq3_xxs_gemv_alignment(0x1002, 0x2010), Ok(()));
    assert_eq!(
        validate_iq3_xxs_gemv_alignment(0, 0x2010),
        Err("iq3_xxs_gemv_into: w_ptr 0x0 null or not 2B aligned".to_string())
    );
    assert_eq!(
        validate_iq3_xxs_gemv_alignment(0x1001, 0x2010),
        Err("iq3_xxs_gemv_into: w_ptr 0x1001 null or not 2B aligned".to_string())
    );
    assert_eq!(
        validate_iq3_xxs_gemv_alignment(0x1002, 0),
        Err("iq3_xxs_gemv_into: x_ptr 0x0 null or not 16B aligned".to_string())
    );
    assert_eq!(
        validate_iq3_xxs_gemv_alignment(0x1002, 0x2008),
        Err("iq3_xxs_gemv_into: x_ptr 0x2008 null or not 16B aligned".to_string())
    );

    // Test pure launch-prep and arg-ptr helpers called by CudaExecutor::iq3_xxs_gemv_into
    // with real GpuBuffer<f32> inputs (ManuallyDrop prevents cuMemFree on synthetic ptrs):
    // pins pointer/length validation, 4-warp LaunchConfig (shared_mem == 0), cache key,
    // and exact 5-element kernel arg pointer mapping on CPU PR lanes.
    let buf = |ptr: u64, len: usize| {
        // SAFETY: synthetic pointer never dereferenced or freed (wrapped in ManuallyDrop).
        std::mem::ManuallyDrop::new(unsafe {
            trueno_gpu::driver::GpuBuffer::<f32>::from_raw_parts(ptr, len)
        })
    };
    let (inp, out) = (buf(0x2010, 4096), buf(0x3004, 17));
    let (kt, key, cfg, mut args) =
        CudaExecutor::prepare_iq3_xxs_gemv_launch(0x1002, &inp, &out, 17, 4096).unwrap();
    assert!(matches!(kt, KernelType::Iq3XxsGemv { k: 4096, n: 17 }));
    assert_eq!(key, "iq3_xxs_gemv_4096_17");
    assert_eq!(cfg.grid, (17, 1, 1));
    assert_eq!(cfg.block, (128, 1, 1));
    assert_eq!(cfg.shared_mem, 0);
    assert_eq!(args, [0x3004, 0x1002, 0x2010, 4096, 17]);
    let ptrs = CudaExecutor::iq3_xxs_gemv_arg_ptrs(&mut args);
    // SAFETY: `ptrs` points directly into live stack array `args` (`[y, w, x, k, n]`).
    unsafe {
        assert_eq!(*(ptrs[0] as *const u64), 0x3004);
        assert_eq!(*(ptrs[1] as *const u64), 0x1002);
        assert_eq!(*(ptrs[2] as *const u64), 0x2010);
        assert_eq!(*(ptrs[3] as *const u32), 4096);
        assert_eq!(*(ptrs[4] as *const u32), 17);
    }
    for (w, (ip, il), (op, ol)) in [
        (0, (0x2010, 4096), (0x3004, 17)),
        (0x1001, (0x2010, 4096), (0x3004, 17)),
        (0x1002, (0, 4096), (0x3004, 17)),
        (0x1002, (0x2008, 4096), (0x3004, 17)),
        (0x1002, (0x2010, 4096), (0, 17)),
        (0x1002, (0x2010, 4096), (0x3002, 17)),
        (0x1002, (0x2010, 4095), (0x3004, 17)),
        (0x1002, (0x2010, 4096), (0x3004, 16)),
        (0x1002, (0x3004, 17), (0x2010, 4096)),
    ] {
        let (ib, ob) = (buf(ip, il), buf(op, ol));
        assert!(CudaExecutor::prepare_iq3_xxs_gemv_launch(w, &ib, &ob, 17, 4096).is_err());
    }
}

#[test]
fn iq3_xxs_gemv_ptx_matches_complete_four_warp_shared_lut_kernel() {
    let kernels = CudaKernels::new();
    let kt = KernelType::Iq3XxsGemv { k: 4096, n: 4096 };
    assert_eq!(kernels.kernel_name(&kt), "iq3_xxs_gemv_warp_reduce");
    let ptx = kernels.generate_ptx(&kt);

    // Pin exact PTX module header (.version, .target, .address_size 64).
    assert!(
        ptx.starts_with(concat!(
            "\n.version 7.5\n",
            ".target sm_70\n",
            ".address_size 64\n\n",
            "// IQ3XXS_GRID: 256 packed 4-magnitude entries ",
            "(GENERATED from quantize::iq_grids::IQ3XXS_GRID).\n",
            ".global .align 4 .u32 iq3xxs_grid_g[256] = {",
        )),
        "PTX header mismatch"
    );

    // Independent hardcoded FNV-1a digests and literal boundary entries parsed directly
    // from the emitted PTX (does not import IQ3XXS_GRID / KSIGNS_IQ2XS): any single
    // corrupted entry in iq_grids.rs fails this test on CPU PR lanes.
    let grid = parse_ptx_array_u32(&ptx, ".global .align 4 .u32 iq3xxs_grid_g[256] = {");
    assert_eq!(grid.len(), 256);
    assert_eq!(
        (grid[0], grid[1], grid[127], grid[255]),
        (0x0404_0404, 0x0404_0414, 0x141c_0c24, 0x3e34_1c04)
    );
    assert_eq!(fnv1a_u32s(&grid), 0xdfa5_dc83_d6a1_55d5);

    let signs: Vec<u8> = parse_ptx_array_u32(&ptx, ".global .align 1 .u8 iq3xxs_ksigns_g[128] = {")
        .into_iter()
        .map(|v| u8::try_from(v).expect("u8 sign entry"))
        .collect();
    assert_eq!(signs.len(), 128);
    assert_eq!(
        (signs[0], signs[1], signs[63], signs[127]),
        (0x00, 0x81, 0x3f, 0xff)
    );
    assert_eq!(fnv1a_u8s(&signs), 0xf19b_a8f8_c329_2ba5);

    // Complete entry body golden: pins every instruction, barrier, shift, tail-x guard,
    // sign bit, FMA pairing, warp shuffle, and 4-warp reduction (0 unpinned lines).
    let entry_start = ptx
        .find(".visible .entry iq3_xxs_gemv_warp_reduce(")
        .expect("missing entry");
    let entry = &ptx[entry_start..];
    let mut expected = String::from(concat!(
        ".visible .entry iq3_xxs_gemv_warp_reduce(\n",
        "    .param .u64 y_ptr,\n",
        "    .param .u64 w_ptr,\n",
        "    .param .u64 x_ptr,\n",
        "    .param .u32 k_dim,\n",
        "    .param .u32 n_dim\n",
        ")\n",
        "{\n",
        "    .shared .align 4 .u32 s_grid[256];\n",
        "    .shared .align 4 .u8 s_ksigns[128];\n",
        "    .shared .align 4 .f32 s_warp[4];\n",
        "    .reg .u32 %r<34>;\n",
        "    .reg .u64 %rd<18>;\n",
        "    .reg .f32 %f<20>;\n",
        "    .reg .b16 %h<2>;\n",
        "    .reg .pred %p<12>;\n\n",
        "    mov.u32 %r0, %tid.x;\n",
        "    mov.u32 %r1, %ctaid.x;\n",
        "    ld.param.u32 %r2, [n_dim];\n",
        "    ld.param.u32 %r3, [k_dim];\n",
        "    ld.param.u64 %rd0, [y_ptr];\n",
        "    ld.param.u64 %rd1, [w_ptr];\n",
        "    ld.param.u64 %rd2, [x_ptr];\n\n",
        "    setp.ge.u32 %p0, %r1, %r2;\n",
        "    @%p0 bra $L_x3_exit;\n\n",
        "    mov.u64 %rd10, s_grid;\n",
        "    mov.u64 %rd15, s_ksigns;\n",
        "    mov.u64 %rd11, iq3xxs_grid_g;\n",
        "    mul.wide.u32 %rd12, %r0, 4;\n",
        "    add.u64 %rd11, %rd11, %rd12;\n",
        "    add.u64 %rd13, %rd10, %rd12;\n",
        "    ld.global.u32 %r4, [%rd11];\n",
        "    st.shared.u32 [%rd13], %r4;\n",
        "    ld.global.u32 %r4, [%rd11+512];\n",
        "    st.shared.u32 [%rd13+512], %r4;\n",
        "    mov.u64 %rd11, iq3xxs_ksigns_g;\n",
        "    cvt.u64.u32 %rd12, %r0;\n",
        "    add.u64 %rd11, %rd11, %rd12;\n",
        "    add.u64 %rd13, %rd15, %rd12;\n",
        "    ld.global.u8 %r4, [%rd11];\n",
        "    st.shared.u8 [%rd13], %r4;\n",
        "    bar.sync 0;\n\n",
        "    add.u32 %r4, %r3, 255;\n",
        "    shr.u32 %r4, %r4, 8;\n",
        "    shr.u32 %r28, %r3, 8;\n",
        "    mul.lo.u32 %r5, %r4, 98;\n",
        "    mul.wide.u32 %rd3, %r1, %r5;\n",
        "    add.u64 %rd3, %rd1, %rd3;\n\n",
        "    shr.u32 %r29, %r0, 5;\n",
        "    and.b32 %r30, %r0, 31;\n",
        "    shr.u32 %r6, %r30, 2;\n",
        "    and.b32 %r7, %r30, 3;\n",
        "    shl.b32 %r9, %r6, 2;\n",
        "    add.u32 %r9, %r9, 66;\n",
        "    shl.b32 %r16, %r6, 3;\n",
        "    shl.b32 %r19, %r7, 1;\n",
        "    add.u32 %r16, %r16, %r19;\n",
        "    add.u32 %r16, %r16, 2;\n",
        "    mul.lo.u32 %r10, %r7, 7;\n",
        "    shl.b32 %r27, %r6, 5;\n",
        "    shl.b32 %r31, %r7, 3;\n",
        "    add.u32 %r27, %r27, %r31;\n\n",
        "    mov.f32 %f0, 0f00000000;\n",
        "    mov.u32 %r8, %r29;\n\n",
        "$L_x3_blk:\n",
        "    setp.ge.u32 %p1, %r8, %r4;\n",
        "    @%p1 bra $L_x3_blk_end;\n\n",
        "    mul.wide.u32 %rd4, %r8, 98;\n",
        "    add.u64 %rd4, %rd3, %rd4;\n",
        "    ld.global.b16 %h0, [%rd4];\n",
        "    cvt.f32.f16 %f1, %h0;\n\n",
        "    cvt.u64.u32 %rd5, %r9;\n",
        "    add.u64 %rd5, %rd4, %rd5;\n",
        "    ld.global.u16 %r12, [%rd5];\n",
        "    ld.global.u16 %r13, [%rd5+2];\n",
        "    shl.b32 %r13, %r13, 16;\n",
        "    or.b32 %r12, %r12, %r13;\n\n",
        "    shr.u32 %r14, %r12, 28;\n",
        "    cvt.rn.f32.u32 %f2, %r14;\n",
        "    add.f32 %f2, %f2, 0f3F000000;\n",
        "    mul.f32 %f2, %f2, 0f3F000000;\n",
        "    mul.f32 %f3, %f1, %f2;\n\n",
        "    shr.u32 %r15, %r12, %r10;\n",
        "    and.b32 %r15, %r15, 127;\n",
        "    cvt.u64.u32 %rd7, %r15;\n",
        "    add.u64 %rd7, %rd15, %rd7;\n",
        "    ld.shared.u8 %r25, [%rd7];\n\n",
        "    cvt.u64.u32 %rd6, %r16;\n",
        "    add.u64 %rd6, %rd4, %rd6;\n",
        "    ld.global.u16 %r17, [%rd6];\n",
        "    shr.u32 %r18, %r17, 8;\n",
        "    and.b32 %r17, %r17, 255;\n\n",
        "    mul.wide.u32 %rd8, %r17, 4;\n",
        "    add.u64 %rd8, %rd10, %rd8;\n",
        "    ld.shared.u32 %r22, [%rd8];\n",
        "    mul.wide.u32 %rd9, %r18, 4;\n",
        "    add.u64 %rd9, %rd10, %rd9;\n",
        "    ld.shared.u32 %r23, [%rd9];\n\n",
        "    shl.b32 %r26, %r8, 8;\n",
        "    add.u32 %r26, %r26, %r27;\n",
        "    setp.lt.u32 %p2, %r8, %r28;\n",
        "    @!%p2 bra $L_x3_tail_x;\n",
        "    mul.wide.u32 %rd12, %r26, 4;\n",
        "    add.u64 %rd12, %rd2, %rd12;\n",
        "    ld.global.v4.f32 {%f4, %f5, %f6, %f7}, [%rd12];\n",
        "    ld.global.v4.f32 {%f8, %f9, %f10, %f11}, [%rd12+16];\n",
        "    bra $L_x3_dot;\n\n",
        "$L_x3_tail_x:\n",
    ));
    for off in 0..8u32 {
        let f = 4 + off;
        expected.push_str(&format!(
            concat!(
                "    mov.f32 %f{f}, 0f00000000;\n",
                "    add.u32 %r32, %r26, {off};\n",
                "    setp.lt.u32 %p3, %r32, %r3;\n",
                "    @!%p3 bra $L_x3_tx_{off};\n",
                "    mul.wide.u32 %rd12, %r32, 4;\n",
                "    add.u64 %rd12, %rd2, %rd12;\n",
                "    ld.global.f32 %f{f}, [%rd12];\n",
                "$L_x3_tx_{off}:\n",
            ),
            f = f,
            off = off,
        ));
    }
    expected.push_str("$L_x3_dot:\n    mov.f32 %f2, 0f00000000;\n");
    for j in 0..4u32 {
        let (sh, fl, fh, sj2) = (j * 8, 4 + j, 8 + j, j + 4);
        expected.push_str(&format!(
            concat!(
                "    shr.u32 %r32, %r22, {sh};\n",
                "    and.b32 %r32, %r32, 255;\n",
                "    cvt.rn.f32.u32 %f12, %r32;\n",
                "    shr.u32 %r33, %r25, {j};\n",
                "    and.b32 %r33, %r33, 1;\n",
                "    setp.ne.u32 %p4, %r33, 0;\n",
                "    @%p4 neg.f32 %f12, %f12;\n",
                "    fma.rn.f32 %f2, %f12, %f{fl}, %f2;\n",
                "    shr.u32 %r32, %r23, {sh};\n",
                "    and.b32 %r32, %r32, 255;\n",
                "    cvt.rn.f32.u32 %f13, %r32;\n",
                "    shr.u32 %r33, %r25, {sj2};\n",
                "    and.b32 %r33, %r33, 1;\n",
                "    setp.ne.u32 %p5, %r33, 0;\n",
                "    @%p5 neg.f32 %f13, %f13;\n",
                "    fma.rn.f32 %f2, %f13, %f{fh}, %f2;\n",
            ),
            sh = sh,
            j = j,
            fl = fl,
            fh = fh,
            sj2 = sj2,
        ));
    }
    expected.push_str(concat!(
        "    fma.rn.f32 %f0, %f3, %f2, %f0;\n",
        "    add.u32 %r8, %r8, 4;\n",
        "    bra $L_x3_blk;\n\n",
        "$L_x3_blk_end:\n",
        "    shfl.sync.down.b32 %f14, %f0, 16, 31, 0xffffffff;\n",
        "    add.f32 %f0, %f0, %f14;\n",
        "    shfl.sync.down.b32 %f14, %f0, 8, 31, 0xffffffff;\n",
        "    add.f32 %f0, %f0, %f14;\n",
        "    shfl.sync.down.b32 %f14, %f0, 4, 31, 0xffffffff;\n",
        "    add.f32 %f0, %f0, %f14;\n",
        "    shfl.sync.down.b32 %f14, %f0, 2, 31, 0xffffffff;\n",
        "    add.f32 %f0, %f0, %f14;\n",
        "    shfl.sync.down.b32 %f14, %f0, 1, 31, 0xffffffff;\n",
        "    add.f32 %f0, %f0, %f14;\n\n",
        "    setp.eq.u32 %p6, %r30, 0;\n",
        "    @!%p6 bra $L_x3_wr_done;\n",
        "    mov.u64 %rd11, s_warp;\n",
        "    mul.wide.u32 %rd12, %r29, 4;\n",
        "    add.u64 %rd11, %rd11, %rd12;\n",
        "    st.shared.f32 [%rd11], %f0;\n",
        "$L_x3_wr_done:\n",
        "    bar.sync 0;\n\n",
        "    setp.ne.u32 %p7, %r0, 0;\n",
        "    @%p7 bra $L_x3_exit;\n",
        "    mov.u64 %rd11, s_warp;\n",
        "    ld.shared.f32 %f14, [%rd11];\n",
        "    ld.shared.f32 %f15, [%rd11+4];\n",
        "    ld.shared.f32 %f16, [%rd11+8];\n",
        "    ld.shared.f32 %f17, [%rd11+12];\n",
        "    add.f32 %f14, %f14, %f15;\n",
        "    add.f32 %f16, %f16, %f17;\n",
        "    add.f32 %f0, %f14, %f16;\n\n",
        "    mul.wide.u32 %rd14, %r1, 4;\n",
        "    add.u64 %rd14, %rd0, %rd14;\n",
        "    st.global.f32 [%rd14], %f0;\n\n",
        "$L_x3_exit:\n",
        "    ret;\n",
        "}\n",
    ));
    assert_eq!(entry, expected);

    // Zero global LUT loads inside the super-block loop (all LUT reads hit .shared).
    let blk_start = entry.find("$L_x3_blk:").expect("missing $L_x3_blk");
    let blk_end = entry.find("$L_x3_blk_end:").expect("missing $L_x3_blk_end");
    let loop_body = &entry[blk_start..blk_end];
    // Independent literal magnitude-shift (0, 8, 16, 24) and sign-bit (0..3 vs 4..7) checks
    // (no formula shared with generator): kills sh j*8->j*4 and sj2 j+4->j on CPU PR lanes.
    for (sh, g1_bit, g2_bit, fl, fh) in [
        (0, 0, 4, 4, 8),
        (8, 1, 5, 5, 9),
        (16, 2, 6, 6, 10),
        (24, 3, 7, 7, 11),
    ] {
        let g1_step = format!(
            concat!(
                "    shr.u32 %r32, %r22, {sh};\n",
                "    and.b32 %r32, %r32, 255;\n",
                "    cvt.rn.f32.u32 %f12, %r32;\n",
                "    shr.u32 %r33, %r25, {g1_bit};\n",
                "    and.b32 %r33, %r33, 1;\n",
                "    setp.ne.u32 %p4, %r33, 0;\n",
                "    @%p4 neg.f32 %f12, %f12;\n",
                "    fma.rn.f32 %f2, %f12, %f{fl}, %f2;\n",
            ),
            sh = sh,
            g1_bit = g1_bit,
            fl = fl,
        );
        let g2_step = format!(
            concat!(
                "    shr.u32 %r32, %r23, {sh};\n",
                "    and.b32 %r32, %r32, 255;\n",
                "    cvt.rn.f32.u32 %f13, %r32;\n",
                "    shr.u32 %r33, %r25, {g2_bit};\n",
                "    and.b32 %r33, %r33, 1;\n",
                "    setp.ne.u32 %p5, %r33, 0;\n",
                "    @%p5 neg.f32 %f13, %f13;\n",
                "    fma.rn.f32 %f2, %f13, %f{fh}, %f2;\n",
            ),
            sh = sh,
            g2_bit = g2_bit,
            fh = fh,
        );
        assert!(
            loop_body.contains(&g1_step),
            "missing g1 sh={sh} bit={g1_bit}"
        );
        assert!(
            loop_body.contains(&g2_step),
            "missing g2 sh={sh} bit={g2_bit}"
        );
    }
    assert!(!loop_body.contains("ld.global.u32"));
    assert!(!loop_body.contains("ld.global.u8"));
    assert_eq!(loop_body.matches("ld.shared.u32").count(), 2);
    assert_eq!(loop_body.matches("ld.shared.u8").count(), 1);
}

fn four_warp_row_dot(row: &[u8], x: &[f32], k: usize) -> f32 {
    use crate::quantize::iq3_xxs::{dequantize_iq3_xxs_block, IQ3_XXS_BLOCK_BYTES};

    let (nb, full_nb) = (k.div_ceil(256), k / 256);
    let mut blk_buf = [0.0f32; 256];
    let mut warp_sums = [0.0f32; 4];
    for (warp, slot) in warp_sums.iter_mut().enumerate() {
        let mut acc = 0.0f32;
        for blk in (warp..nb).step_by(4) {
            let off = blk * IQ3_XXS_BLOCK_BYTES;
            dequantize_iq3_xxs_block(&row[off..off + IQ3_XXS_BLOCK_BYTES], &mut blk_buf);
            let lim = if blk < full_nb { 256 } else { k - blk * 256 };
            acc += blk_buf[..lim]
                .iter()
                .zip(&x[blk * 256..blk * 256 + lim])
                .map(|(&w, &v)| w * v)
                .sum::<f32>();
        }
        *slot = acc;
    }
    (warp_sums[0] + warp_sums[1]) + (warp_sums[2] + warp_sums[3])
}

fn ref_row_dot(row: &[u8], x: &[f32], k: usize) -> f64 {
    use crate::quantize::iq3_xxs::{dequantize_iq3_xxs_block, IQ3_XXS_BLOCK_BYTES};

    let nb = k.div_ceil(256);
    let mut blk_buf = [0.0f32; 256];
    (0..nb)
        .map(|blk| {
            let off = blk * IQ3_XXS_BLOCK_BYTES;
            dequantize_iq3_xxs_block(&row[off..off + IQ3_XXS_BLOCK_BYTES], &mut blk_buf);
            let lim = (k - blk * 256).min(256);
            blk_buf[..lim]
                .iter()
                .zip(&x[blk * 256..blk * 256 + lim])
                .map(|(&w, &v)| f64::from(w) * f64::from(v))
                .sum::<f64>()
        })
        .sum()
}

#[test]
fn iq3_xxs_four_warp_stride_and_tail_mask_match_dequant_for_small_and_tail_k() {
    use crate::quantize::iq3_xxs::IQ3_XXS_BLOCK_BYTES;

    let d_scales: [u16; 4] = [0x3400, 0xB800, 0x3E00, 0xBC00];
    for &(k, n) in &[(128usize, 5usize), (256, 5), (300, 5), (3584, 3)] {
        let nb = k.div_ceil(256);
        let row_bytes = nb * IQ3_XXS_BLOCK_BYTES;
        let mut w = Vec::with_capacity(n * row_bytes);
        let mut st = 0xCAFE_BABEu32;
        for blk_idx in 0..(n * nb) {
            w.extend_from_slice(&d_scales[blk_idx % d_scales.len()].to_le_bytes());
            for _ in 2..IQ3_XXS_BLOCK_BYTES {
                st = st.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                w.push((st >> 24) as u8);
            }
        }
        let x: Vec<f32> = (0..k)
            .map(|i| (((i * 7 + 3) % 17) as f32 - 8.0) * 0.25)
            .collect();
        for r in 0..n {
            let row = &w[r * row_bytes..(r + 1) * row_bytes];
            let got = four_warp_row_dot(row, &x, k);
            let exp = ref_row_dot(row, &x, k);
            let tol = 1e-5 * (1.0 + exp.abs() as f32);
            assert!(
                (got - exp as f32).abs() <= tol,
                "k={k} n={n} r={r}: got={got} exp={exp} tol={tol}"
            );
        }
    }
}

#[test]
#[ignore = "requires CUDA GPU"]
fn iq3_xxs_gemv_device_tail_and_non_pow2_match_cpu_oracle() {
    use crate::cuda::executor::CudaExecutor;
    use crate::quantize::iq3_xxs::{dequantize_iq3_xxs_block, IQ3_XXS_BLOCK_BYTES};
    use trueno_gpu::driver::GpuBuffer;

    let mut exec = CudaExecutor::new(0).expect("CUDA GPU required for ignored device test");
    let d_scales: [u16; 4] = [0x3400, 0xB800, 0x3E00, 0xBC00];

    // Covers k < 256 (128), k == 256, k % 256 != 0 tail (300), and non-pow2 (3584).
    for &(k, n) in &[(128usize, 13usize), (256, 17), (300, 19), (3584, 17)] {
        let nb = k.div_ceil(256);
        let mut w = Vec::with_capacity(n * nb * IQ3_XXS_BLOCK_BYTES);
        let mut st = 0xCAFE_BABEu32;
        for blk_idx in 0..(n * nb) {
            w.extend_from_slice(&d_scales[blk_idx % d_scales.len()].to_le_bytes());
            for _ in 2..IQ3_XXS_BLOCK_BYTES {
                st = st.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                w.push((st >> 24) as u8);
            }
        }
        let x: Vec<f32> = (0..k)
            .map(|i| (((i * 7 + 3) % 17) as f32 - 8.0) * 0.25)
            .collect();

        let w_buf = GpuBuffer::from_host(exec.context(), &w).unwrap();
        let x_buf = GpuBuffer::from_host(exec.context(), &x).unwrap();
        let y_buf = GpuBuffer::from_host(exec.context(), &vec![f32::NAN; n]).unwrap();
        exec.iq3_xxs_gemv_into(w_buf.as_ptr(), &x_buf, &y_buf, n as u32, k as u32)
            .unwrap();
        exec.synchronize().unwrap();
        let mut got = vec![0.0f32; n];
        y_buf.copy_to_host(&mut got).unwrap();

        let mut blk_buf = [0.0f32; 256];
        for r in 0..n {
            let mut exp = 0.0f64;
            for b in 0..nb {
                let off = (r * nb + b) * IQ3_XXS_BLOCK_BYTES;
                dequantize_iq3_xxs_block(&w[off..off + IQ3_XXS_BLOCK_BYTES], &mut blk_buf);
                let lim = (k - b * 256).min(256);
                for j in 0..lim {
                    exp += f64::from(blk_buf[j]) * f64::from(x[b * 256 + j]);
                }
            }
            let tol = 1e-5 * (1.0 + exp.abs() as f32);
            assert!(
                (got[r] - exp as f32).abs() <= tol,
                "k={k} n={n} r={r}: got={} exp={exp} tol={tol}",
                got[r]
            );
        }
    }
}
