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
    let expected_lut = format!(
        "kvalues_iq4nl[16] = {{{}}};",
        KVALUES_IQ4NL
            .iter()
            .map(i8::to_string)
            .collect::<Vec<_>>()
            .join(", ")
    );

    // Cover standard, non-power-of-two (k=3584 = 14 super-blocks), and non-multiple-of-256 tail (k=300).
    for &(k, n) in &[
        (256u32, 17u32),
        (300, 19),
        (1024, 1024),
        (3584, 1024),
        (2560, 9216),
        (4096, 4096),
    ] {
        let kt = KernelType::Iq4XsGemv { k, n };
        assert_eq!(kernels.kernel_name(&kt), "iq4_xs_gemv_warp_reduce");
        let ptx = kernels.generate_ptx(&kt);

        assert!(ptx.contains(".visible .entry iq4_xs_gemv_warp_reduce("));
        assert!(ptx.contains(".shared .align 4 .f32 s_lut[16];"));
        assert!(ptx.contains(".shared .align 4 .f32 s_warp[4];"));
        assert!(
            ptx.contains(&expected_lut),
            "missing canonical LUT: {expected_lut}"
        );

        // Super-block count (ceil(k/256)), full-block count (k/256), 136B stride, scale ls-32, tail guard.
        assert!(ptx.contains("add.u32 %r4, %r3, 255;\n    shr.u32 %r4, %r4, 8;"));
        assert!(ptx.contains("shr.u32 %r5, %r3, 8;"));
        assert!(ptx.contains("mul.lo.u32 %r14, %r4, 136;"));
        assert!(ptx.contains("mul.wide.u32 %rd4, %r13, 136;"));
        assert!(ptx.contains("shl.b32 %r18, %r18, 4;\n    or.b32 %r17, %r17, %r18;"));
        assert!(ptx.contains("sub.f32 %f2, %f2, 0f42000000;"));
        assert!(ptx.contains("setp.lt.u32 %p3, %r13, %r5;\n    @!%p3 bra $L_iq_tail_x;"));
        assert!(ptx.contains("fma.rn.f32 %f0, %f2, %f3, %f0;"));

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
}

#[test]
fn iq4_xs_gemv_device_tail_and_non_pow2_match_cpu_oracle() {
    use crate::cuda::executor::CudaExecutor;
    use crate::quantize::iq4_xs::{dequantize_iq4_xs_block, IQ4_XS_BLOCK_BYTES};
    use trueno_gpu::driver::GpuBuffer;

    let Ok(mut exec) = CudaExecutor::new(0) else {
        return; // No CUDA device on CPU-only PR lane
    };

    // Exercises BOTH non-multiple-of-256 tail (k=300, n=19 -> $L_iq_tail_x) and non-pow2 (k=3584, n=17).
    for &(k, n) in &[(300usize, 19usize), (3584, 17)] {
        let nb = k.div_ceil(256);
        let mut w = Vec::with_capacity(n * nb * IQ4_XS_BLOCK_BYTES);
        let mut st = 0x1234_5678u32;
        for _ in 0..(n * nb) {
            w.extend_from_slice(&0x3C00u16.to_le_bytes()); // d = 1.0
            for _ in 2..IQ4_XS_BLOCK_BYTES {
                st = st.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                w.push((st >> 24) as u8);
            }
        }
        let x: Vec<f32> = (0..k)
            .map(|i| (((i * 7 + 3) % 17) as f32 - 8.0) * 0.25)
            .collect();

        let w_buf = GpuBuffer::from_host(&exec.context, &w).unwrap();
        let x_buf = GpuBuffer::from_host(&exec.context, &x).unwrap();
        let y_buf = GpuBuffer::from_host(&exec.context, &vec![f32::NAN; n]).unwrap();
        exec.iq4_xs_gemv_into(w_buf.as_ptr(), &x_buf, &y_buf, n as u32, k as u32)
            .unwrap();
        exec.stream.synchronize().unwrap();
        let mut got = vec![0.0f32; n];
        y_buf.copy_to_host(&mut got).unwrap();

        let mut blk_buf = [0.0f32; 256];
        for r in 0..n {
            let mut exp = 0.0f64;
            for b in 0..nb {
                let off = (r * nb + b) * IQ4_XS_BLOCK_BYTES;
                dequantize_iq4_xs_block(&w[off..off + IQ4_XS_BLOCK_BYTES], &mut blk_buf).unwrap();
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
