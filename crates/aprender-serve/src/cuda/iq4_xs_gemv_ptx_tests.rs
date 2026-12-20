use super::{validate_iq4_xs_gemv_alignment, CudaKernels, KernelType, IQ4_XS_GEMV_BLOCK_THREADS};
use crate::quantize::iq_grids::KVALUES_IQ4NL;

#[test]
fn iq4_xs_gemv_block_threads_and_alignment_validator() {
    assert_eq!(IQ4_XS_GEMV_BLOCK_THREADS, 128);
    assert_eq!(IQ4_XS_GEMV_BLOCK_THREADS % 32, 0);

    assert_eq!(validate_iq4_xs_gemv_alignment(0x1004, 0x2010), Ok(()));
    assert_eq!(
        validate_iq4_xs_gemv_alignment(0x1002, 0x2010),
        Err("iq4_xs_gemv_into: w_ptr 0x1002 not 4-byte aligned".to_string())
    );
    assert_eq!(
        validate_iq4_xs_gemv_alignment(0x1004, 0x2008),
        Err("iq4_xs_gemv_into: x_ptr 0x2008 not 16-byte aligned".to_string())
    );
}

#[test]
fn iq4_xs_gemv_ptx_uses_four_warp_coalesced_loads_and_shared_lut() {
    let kernels = CudaKernels::new();
    let kt = KernelType::Iq4XsGemv { k: 4096, n: 4096 };
    assert_eq!(kernels.kernel_name(&kt), "iq4_xs_gemv_warp_reduce");
    let ptx = kernels.generate_ptx(&kt);

    assert!(ptx.contains(".visible .entry iq4_xs_gemv_warp_reduce("));
    assert!(ptx.contains(".param .u32 k_dim,"));
    assert!(ptx.contains(".param .u32 n_dim"));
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

    // Prologue (`%tid.x`, `%ctaid.x`, all 5 `.param` loads), CTA-uniform row guard,
    // full `s_lut` load chain (`tid < 16`), and both `bar.sync 0` barriers.
    let prologue_pos = ptx
        .find(concat!(
            "    mov.u32 %r0, %tid.x;\n",
            "    mov.u32 %r1, %ctaid.x;\n",
            "    ld.param.u32 %r2, [n_dim];\n",
            "    ld.param.u32 %r3, [k_dim];\n",
            "    ld.param.u64 %rd0, [y_ptr];\n",
            "    ld.param.u64 %rd1, [w_ptr];\n",
            "    ld.param.u64 %rd2, [x_ptr];\n",
        ))
        .expect("missing mov + ld.param prologue");
    let guard_pos = ptx
        .find("setp.ge.u32 %p0, %r1, %r2;\n    @%p0 bra $L_iq_exit;")
        .expect("missing CTA-uniform row guard");
    let lut_bar_pos = ptx
        .find(concat!(
            "    mov.u64 %rd10, s_lut;\n",
            "    setp.lt.u32 %p1, %r0, 16;\n",
            "    @!%p1 bra $L_iq_lut_done;\n",
            "    mov.u64 %rd11, kvalues_iq4nl;\n",
            "    mul.wide.u32 %rd12, %r0, 4;\n",
            "    add.u64 %rd11, %rd11, %rd12;\n",
            "    ld.global.s32 %r4, [%rd11];\n",
            "    cvt.rn.f32.s32 %f1, %r4;\n",
            "    add.u64 %rd13, %rd10, %rd12;\n",
            "    st.shared.f32 [%rd13], %f1;\n",
            "$L_iq_lut_done:\n",
            "    bar.sync 0;\n",
        ))
        .expect("missing s_lut load chain + bar.sync 0");
    let warp_bar_pos = ptx
        .find("st.shared.f32 [%rd11], %f0;\n$L_iq_wr_done:\n    bar.sync 0;")
        .expect("missing bar.sync 0 after s_warp store");
    assert!(prologue_pos < guard_pos && guard_pos < lut_bar_pos && lut_bar_pos < warp_bar_pos);

    // 4-warp K-stride + lane/sub-block/offset setup (`warp`, `lane`, `ib`, `j0`, shifts, `qs` off).
    assert!(ptx.contains(concat!(
        "    shr.u32 %r6, %r0, 5;\n",
        "    and.b32 %r7, %r0, 31;\n",
        "    shr.u32 %r8, %r7, 2;\n",
        "    and.b32 %r9, %r7, 3;\n",
        "    shl.b32 %r9, %r9, 2;\n",
        "    shl.b32 %r10, %r8, 2;\n",
        "    shl.b32 %r11, %r8, 1;\n",
        "    shl.b32 %r12, %r8, 5;\n",
        "    add.u32 %r12, %r12, %r9;\n",
    )));
    assert!(ptx.contains(concat!(
        "    mul.lo.u32 %r14, %r4, 136;\n",
        "    mul.wide.u32 %rd3, %r1, %r14;\n",
        "    add.u64 %rd3, %rd1, %rd3;\n",
        "    mul.wide.u32 %rd14, %r7, 4;\n",
        "    add.u64 %rd14, %rd14, 8;\n",
    )));
    assert!(ptx.contains(concat!(
        "    mov.f32 %f0, 0f00000000;\n",
        "    mov.u32 %r13, %r6;\n\n",
        "$L_iq_blk:\n",
        "    setp.ge.u32 %p2, %r13, %r4;\n",
        "    @%p2 bra $L_iq_blk_end;\n\n",
        "    mul.wide.u32 %rd4, %r13, 136;\n",
        "    add.u64 %rd4, %rd3, %rd4;\n",
    )));

    // Header `d` (`%h0` low 16b -> `cvt.f32.f16`), `scales_h` (`>> 16`), `scales_l`,
    // full 6-bit scale decode (`ls_lo | ls_hi`, `dl = d * (ls - 32.0)`), and coalesced `qs`/`x`.
    assert!(ptx.contains("add.u32 %r4, %r3, 255;\n    shr.u32 %r4, %r4, 8;"));
    assert!(ptx.contains("shr.u32 %r5, %r3, 8;"));
    assert!(ptx.contains(concat!(
        "    ld.global.u32 %r14, [%rd4];\n",
        "    mov.b32 {%h0, %h1}, %r14;\n",
        "    cvt.f32.f16 %f1, %h0;\n",
        "    shr.u32 %r15, %r14, 16;\n",
        "    ld.global.u32 %r16, [%rd4+4];\n",
        "    shr.u32 %r17, %r16, %r10;\n",
        "    and.b32 %r17, %r17, 15;\n",
        "    shr.u32 %r18, %r15, %r11;\n",
        "    and.b32 %r18, %r18, 3;\n",
        "    shl.b32 %r18, %r18, 4;\n",
        "    or.b32 %r17, %r17, %r18;\n",
        "    cvt.rn.f32.u32 %f2, %r17;\n",
        "    sub.f32 %f2, %f2, 0f42000000;\n",
        "    mul.f32 %f2, %f1, %f2;\n",
    )));
    assert!(ptx.contains("add.u64 %rd5, %rd4, %rd14;\n    ld.global.u32 %r19, [%rd5];"));
    assert!(ptx.contains(concat!(
        "    shl.b32 %r20, %r13, 8;\n",
        "    add.u32 %r20, %r20, %r12;\n",
        "    setp.lt.u32 %p3, %r13, %r5;\n",
        "    @!%p3 bra $L_iq_tail_x;\n",
        "    mul.wide.u32 %rd6, %r20, 4;\n",
        "    add.u64 %rd6, %rd2, %rd6;\n",
        "    ld.global.v4.f32 {%f4, %f5, %f6, %f7}, [%rd6];\n",
        "    ld.global.v4.f32 {%f8, %f9, %f10, %f11}, [%rd6+64];\n",
        "    bra $L_iq_dot;\n",
    )));
    assert!(ptx.contains("$L_iq_dot:\n    mov.f32 %f3, 0f00000000;\n"));
    assert!(ptx.contains(concat!(
        "    fma.rn.f32 %f0, %f2, %f3, %f0;\n",
        "    add.u32 %r13, %r13, 4;\n",
        "    bra $L_iq_blk;\n",
    )));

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

    // Every unrolled byte shift + shared LUT load + exact `x`-register FMA pairing.
    for b in 0..4u32 {
        let (sl, sh, fl, fh) = (b * 8, b * 8 + 4, 4 + b, 8 + b);
        let dot_pair = format!(
            concat!(
                "    shr.u32 %r21, %r19, {sl};\n",
                "    and.b32 %r21, %r21, 15;\n",
                "    mul.wide.u32 %rd7, %r21, 4;\n",
                "    add.u64 %rd7, %rd10, %rd7;\n",
                "    ld.shared.f32 %f12, [%rd7];\n",
                "    fma.rn.f32 %f3, %f12, %f{fl}, %f3;\n",
                "    shr.u32 %r22, %r19, {sh};\n",
                "    and.b32 %r22, %r22, 15;\n",
                "    mul.wide.u32 %rd8, %r22, 4;\n",
                "    add.u64 %rd8, %rd10, %rd8;\n",
                "    ld.shared.f32 %f13, [%rd8];\n",
                "    fma.rn.f32 %f3, %f13, %f{fh}, %f3;\n",
            ),
            sl = sl,
            sh = sh,
            fl = fl,
            fh = fh,
        );
        assert!(loop_body.contains(&dot_pair), "missing dot pair b={b}");
    }
    // Order-sensitive tail-x bounds guard (`setp.lt.u32 %p4`, `@!%p4 bra`, `add.u64 %rd6, %rd2`).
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
        let block = format!(
            concat!(
                "    mov.f32 %f{i}, 0f00000000;\n",
                "    add.u32 %r21, %r20, {off};\n",
                "    setp.lt.u32 %p4, %r21, %r3;\n",
                "    @!%p4 bra $L_iq_tx_{i};\n",
                "    mul.wide.u32 %rd6, %r21, 4;\n",
                "    add.u64 %rd6, %rd2, %rd6;\n",
                "    ld.global.f32 %f{i}, [%rd6];\n",
                "$L_iq_tx_{i}:",
            ),
            i = i,
            off = off,
        );
        assert!(
            loop_body.contains(&block),
            "missing guarded tail-x load block for f{i} off={off}"
        );
    }

    // Two-stage reduction: 5 warp-shuffle + add pairs, lane-0 s_warp store,
    // thread-0 4-warp shared load + combine + y store.
    let epilogue = &ptx[blk_end..];
    for delta in [16u32, 8, 4, 2, 1] {
        let step = format!(
            concat!(
                "    shfl.sync.down.b32 %f14, %f0, {delta}, 31, 0xffffffff;\n",
                "    add.f32 %f0, %f0, %f14;",
            ),
            delta = delta,
        );
        assert!(epilogue.contains(&step), "missing shfl+add delta={delta}");
    }
    assert!(epilogue.contains(concat!(
        "    setp.eq.u32 %p5, %r7, 0;\n",
        "    @!%p5 bra $L_iq_wr_done;\n",
        "    mov.u64 %rd11, s_warp;\n",
        "    mul.wide.u32 %rd12, %r6, 4;\n",
        "    add.u64 %rd11, %rd11, %rd12;\n",
        "    st.shared.f32 [%rd11], %f0;\n",
        "$L_iq_wr_done:\n",
        "    bar.sync 0;\n",
    )));
    assert!(epilogue.contains(concat!(
        "    setp.ne.u32 %p6, %r0, 0;\n",
        "    @%p6 bra $L_iq_exit;\n",
        "    mov.u64 %rd11, s_warp;\n",
        "    ld.shared.f32 %f14, [%rd11];\n",
        "    ld.shared.f32 %f15, [%rd11+4];\n",
        "    ld.shared.f32 %f16, [%rd11+8];\n",
        "    ld.shared.f32 %f17, [%rd11+12];\n",
        "    add.f32 %f14, %f14, %f15;\n",
        "    add.f32 %f16, %f16, %f17;\n",
        "    add.f32 %f0, %f14, %f16;\n",
    )));
    assert!(epilogue.contains(concat!(
        "    mul.wide.u32 %rd12, %r1, 4;\n",
        "    add.u64 %rd12, %rd0, %rd12;\n",
        "    st.global.f32 [%rd12], %f0;\n\n",
        "$L_iq_exit:\n",
        "    ret;\n",
    )));
}

#[test]
#[ignore = "requires CUDA GPU"]
fn iq4_xs_gemv_device_tail_and_non_pow2_match_cpu_oracle() {
    use crate::cuda::executor::CudaExecutor;
    use crate::quantize::iq4_xs::{dequantize_iq4_xs_block, IQ4_XS_BLOCK_BYTES};
    use trueno_gpu::driver::GpuBuffer;

    let mut exec = CudaExecutor::new(0).expect("CUDA GPU required for ignored device test");
    // Non-1.0 f16 scales (0.25, -0.5, 1.5, -1.0) so `cvt.f32.f16 %f1` is exercised.
    let d_scales: [u16; 4] = [0x3400, 0xB800, 0x3E00, 0xBC00];

    // Exercises non-multiple-of-256 tail (`k=300, n=19`) and non-pow2 (`k=3584, n=17`).
    for &(k, n) in &[(300usize, 19usize), (3584, 17)] {
        let nb = k.div_ceil(256);
        let mut w = Vec::with_capacity(n * nb * IQ4_XS_BLOCK_BYTES);
        let mut st = 0x1234_5678u32;
        for blk_idx in 0..(n * nb) {
            w.extend_from_slice(&d_scales[blk_idx % d_scales.len()].to_le_bytes());
            for _ in 2..IQ4_XS_BLOCK_BYTES {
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
        exec.iq4_xs_gemv_into(w_buf.as_ptr(), &x_buf, &y_buf, n as u32, k as u32)
            .unwrap();
        exec.synchronize().unwrap();
        let mut got = vec![0.0f32; n];
        y_buf.copy_to_host(&mut got).unwrap();

        let mut blk_buf = [0.0f32; 256];
        for r in 0..n {
            let mut exp = 0.0f64;
            for b in 0..nb {
                let off = (r * nb + b) * IQ4_XS_BLOCK_BYTES;
                dequantize_iq4_xs_block(&w[off..off + IQ4_XS_BLOCK_BYTES], &mut blk_buf);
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
