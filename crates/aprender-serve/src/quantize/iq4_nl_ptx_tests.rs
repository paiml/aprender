use super::{
    build_iq4_nl_launch, generate_iq4_nl_gemv_ptx, Iq4NlBlock, Iq4NlDeviceBuf, Iq4NlGrid,
    IQ4_NL_GEMV_BLOCK_THREADS,
};

struct MockBuf(u64);
impl Iq4NlDeviceBuf for MockBuf {
    fn device_ptr(&self) -> u64 {
        self.0
    }
}

fn parse_ptx_i32_array(ptx: &str, prefix: &str) -> Vec<i32> {
    let rest = ptx.split_once(prefix).expect("missing PTX array prefix").1;
    let body = rest.split_once("};").expect("missing PTX array end").0;
    body.split(',')
        .map(|s| s.trim().parse::<i32>().expect("valid i32 entry"))
        .collect()
}

#[test]
fn iq4_nl_launch_plan_pins_typed_args_grid_and_alignment() {
    assert_eq!(IQ4_NL_GEMV_BLOCK_THREADS, 128);
    assert_eq!(IQ4_NL_GEMV_BLOCK_THREADS % 32, 0);

    let (inp, out) = (MockBuf(0x2004), MockBuf(0x3008));
    let mut plan = build_iq4_nl_launch(0x1002, &inp, &out, 17, 4096).unwrap();
    assert_eq!(plan.cache_key, "iq4_nl_gemv_4096_17");
    assert_eq!(plan.grid, Iq4NlGrid((17, 1, 1)));
    assert_eq!(plan.block, Iq4NlBlock((128, 1, 1)));
    assert_eq!(plan.shared_mem, 0);
    assert_eq!(plan.args, [0x3008, 0x1002, 0x2004, 4096, 17]);
    let ptrs = plan.arg_ptrs();
    // SAFETY: `ptrs` points directly into live stack array `plan.args`.
    unsafe {
        assert_eq!(*(ptrs[0] as *const u64), 0x3008);
        assert_eq!(*(ptrs[1] as *const u64), 0x1002);
        assert_eq!(*(ptrs[2] as *const u64), 0x2004);
        assert_eq!(*(ptrs[3] as *const u32), 4096);
        assert_eq!(*(ptrs[4] as *const u32), 17);
    }

    // Pin PTX .param declaration order matches plan.args [y_ptr, w_ptr, x_ptr, k_dim, n_dim].
    let ptx = generate_iq4_nl_gemv_ptx();
    let i_y = ptx.find(".param .u64 y_ptr").expect("y_ptr param");
    let i_w = ptx.find(".param .u64 w_ptr").expect("w_ptr param");
    let i_x = ptx.find(".param .u64 x_ptr").expect("x_ptr param");
    let i_k = ptx.find(".param .u32 k_dim").expect("k_dim param");
    let i_n = ptx.find(".param .u32 n_dim").expect("n_dim param");
    assert!(i_y < i_w && i_w < i_x && i_x < i_k && i_k < i_n);

    for (w, x, y, exp_err) in [
        (
            0,
            0x2004,
            0x3008,
            "iq4_nl_gemv_into: w_ptr 0x0 null or not 2B aligned",
        ),
        (
            0x1001,
            0x2004,
            0x3008,
            "iq4_nl_gemv_into: w_ptr 0x1001 null or not 2B aligned",
        ),
        (
            0x1002,
            0,
            0x3008,
            "iq4_nl_gemv_into: x_ptr 0x0 null or not 4B aligned",
        ),
        (
            0x1002,
            0x2002,
            0x3008,
            "iq4_nl_gemv_into: x_ptr 0x2002 null or not 4B aligned",
        ),
        (
            0x1002,
            0x2004,
            0,
            "iq4_nl_gemv_into: y_ptr 0x0 null or not 4B aligned",
        ),
        (
            0x1002,
            0x2004,
            0x3002,
            "iq4_nl_gemv_into: y_ptr 0x3002 null or not 4B aligned",
        ),
    ] {
        assert_eq!(
            build_iq4_nl_launch(w, &MockBuf(x), &MockBuf(y), 17, 4096),
            Err(exp_err.to_string())
        );
    }

    // Pin cuda-gated call-site arg order in weight.rs and LaunchConfig field mapping in
    // iq4_nl_ptx.rs so input/output, n/k, or grid/block swaps fail default non-CUDA CI.
    let strip = |src: &str| -> String {
        src.lines()
            .map(|l| l.split("//").next().unwrap_or("").trim())
            .collect::<Vec<_>>()
            .join(" ")
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
    };
    let w_src = strip(include_str!("../cuda/executor/weight.rs"));
    assert!(
        w_src.contains("build_iq4_nl_launch( weight_ptr, input, output, n, k, )")
            || w_src.contains("build_iq4_nl_launch(weight_ptr, input, output, n, k,)")
    );
    let p_src = strip(include_str!("iq4_nl_ptx.rs"));
    assert!(p_src.contains(
        "LaunchConfig { grid: self.grid.0, block: self.block.0, shared_mem: self.shared_mem }"
    ));
}

#[test]
fn iq4_nl_gemv_ptx_matches_complete_four_warp_shared_lut_kernel() {
    let ptx = generate_iq4_nl_gemv_ptx();

    assert!(
        ptx.starts_with(concat!(
            "\n.version 7.5\n",
            ".target sm_70\n",
            ".address_size 64\n\n",
            "// The 16 non-linear IQ4_NL levels: quantize::iq_grids::KVALUES_IQ4NL.\n",
            ".global .align 4 .s32 kvalues_iq4nl_b[16] = {",
        )),
        "PTX header mismatch"
    );

    // Independent hardcoded 16-entry IQ4_NL codebook check (does not import KVALUES_IQ4NL).
    let parsed = parse_ptx_i32_array(&ptx, ".global .align 4 .s32 kvalues_iq4nl_b[16] = {");
    assert_eq!(
        parsed,
        vec![-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]
    );

    let entry_start = ptx
        .find(".visible .entry iq4_nl_gemv_warp_reduce(")
        .expect("missing iq4_nl_gemv_warp_reduce entry");
    let entry = &ptx[entry_start..];
    let expected = concat!(
        ".visible .entry iq4_nl_gemv_warp_reduce(\n",
        "    .param .u64 y_ptr,\n",
        "    .param .u64 w_ptr,\n",
        "    .param .u64 x_ptr,\n",
        "    .param .u32 k_dim,\n",
        "    .param .u32 n_dim\n",
        ")\n",
        "{\n",
        "    .shared .align 4 .f32 s_lut[16];\n",
        "    .shared .align 4 .f32 s_warp[4];\n",
        "    .reg .u32 %r<32>;\n",
        "    .reg .u64 %rd<16>;\n",
        "    .reg .f32 %f<18>;\n",
        "    .reg .b16 %h<2>;\n",
        "    .reg .pred %p<8>;\n\n",
        "    mov.u32 %r0, %tid.x;\n",
        "    mov.u32 %r1, %ctaid.x;\n",
        "    ld.param.u32 %r2, [n_dim];\n",
        "    ld.param.u32 %r3, [k_dim];\n",
        "    ld.param.u64 %rd0, [y_ptr];\n",
        "    ld.param.u64 %rd1, [w_ptr];\n",
        "    ld.param.u64 %rd2, [x_ptr];\n\n",
        "    setp.ge.u32 %p0, %r1, %r2;\n",
        "    @%p0 bra $L_nl_exit;\n\n",
        "    mov.u64 %rd10, s_lut;\n",
        "    setp.lt.u32 %p1, %r0, 16;\n",
        "    @!%p1 bra $L_nl_lut_done;\n",
        "    mov.u64 %rd11, kvalues_iq4nl_b;\n",
        "    mul.wide.u32 %rd12, %r0, 4;\n",
        "    add.u64 %rd11, %rd11, %rd12;\n",
        "    add.u64 %rd13, %rd10, %rd12;\n",
        "    ld.global.s32 %r21, [%rd11];\n",
        "    cvt.rn.f32.s32 %f4, %r21;\n",
        "    st.shared.f32 [%rd13], %f4;\n",
        "$L_nl_lut_done:\n",
        "    bar.sync 0;\n\n",
        "    mov.f32 %f0, 0f00000000;\n",
        "    add.u32 %r4, %r3, 31;\n",
        "    shr.u32 %r4, %r4, 5;\n",
        "    mul.lo.u32 %r5, %r4, 18;\n",
        "    mul.wide.u32 %rd3, %r1, %r5;\n",
        "    add.u64 %rd3, %rd1, %rd3;\n\n",
        "    shr.u32 %r29, %r0, 5;\n",
        "    and.b32 %r30, %r0, 31;\n",
        "    and.b32 %r7, %r30, 15;\n",
        "    shr.u32 %r6, %r30, 4;\n",
        "    shl.b32 %r19, %r6, 2;\n",
        "    mov.u32 %r8, %r29;\n\n",
        "$L_nl_blk:\n",
        "    setp.ge.u32 %p2, %r8, %r4;\n",
        "    @%p2 bra $L_nl_blk_end;\n\n",
        "    mul.wide.u32 %rd4, %r8, 18;\n",
        "    add.u64 %rd4, %rd3, %rd4;\n",
        "    ld.global.b16 %h0, [%rd4];\n",
        "    cvt.f32.f16 %f1, %h0;\n",
        "    cvt.u64.u32 %rd7, %r7;\n",
        "    add.u64 %rd7, %rd4, %rd7;\n",
        "    add.u64 %rd7, %rd7, 2;\n",
        "    ld.global.u8 %r18, [%rd7];\n",
        "    shr.u32 %r20, %r18, %r19;\n",
        "    and.b32 %r20, %r20, 15;\n",
        "    mul.wide.u32 %rd8, %r20, 4;\n",
        "    add.u64 %rd8, %rd10, %rd8;\n",
        "    ld.shared.f32 %f4, [%rd8];\n",
        "    mul.f32 %f5, %f1, %f4;\n",
        "    shl.b32 %r22, %r8, 5;\n",
        "    add.u32 %r22, %r22, %r30;\n",
        "    setp.ge.u32 %p3, %r22, %r3;\n",
        "    @%p3 bra $L_nl_skip;\n",
        "    mul.wide.u32 %rd9, %r22, 4;\n",
        "    add.u64 %rd9, %rd2, %rd9;\n",
        "    ld.global.f32 %f6, [%rd9];\n",
        "    fma.rn.f32 %f0, %f5, %f6, %f0;\n",
        "$L_nl_skip:\n",
        "    add.u32 %r8, %r8, 4;\n",
        "    bra $L_nl_blk;\n\n",
        "$L_nl_blk_end:\n",
        "    shfl.sync.down.b32 %f10, %f0, 16, 31, 0xffffffff;\n",
        "    add.f32 %f0, %f0, %f10;\n",
        "    shfl.sync.down.b32 %f11, %f0, 8, 31, 0xffffffff;\n",
        "    add.f32 %f0, %f0, %f11;\n",
        "    shfl.sync.down.b32 %f12, %f0, 4, 31, 0xffffffff;\n",
        "    add.f32 %f0, %f0, %f12;\n",
        "    shfl.sync.down.b32 %f13, %f0, 2, 31, 0xffffffff;\n",
        "    add.f32 %f0, %f0, %f13;\n",
        "    shfl.sync.down.b32 %f14, %f0, 1, 31, 0xffffffff;\n",
        "    add.f32 %f0, %f0, %f14;\n\n",
        "    setp.eq.u32 %p4, %r30, 0;\n",
        "    @!%p4 bra $L_nl_wr_done;\n",
        "    mov.u64 %rd11, s_warp;\n",
        "    mul.wide.u32 %rd12, %r29, 4;\n",
        "    add.u64 %rd11, %rd11, %rd12;\n",
        "    st.shared.f32 [%rd11], %f0;\n",
        "$L_nl_wr_done:\n",
        "    bar.sync 0;\n\n",
        "    setp.ne.u32 %p5, %r0, 0;\n",
        "    @%p5 bra $L_nl_exit;\n",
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
        "$L_nl_exit:\n",
        "    ret;\n",
        "}\n",
    );
    assert_eq!(entry, expected);

    // Zero global LUT reads inside the block loop (all codebook lookups hit s_lut in .shared).
    let blk_start = entry.find("$L_nl_blk:").expect("missing $L_nl_blk");
    let blk_end = entry.find("$L_nl_blk_end:").expect("missing $L_nl_blk_end");
    let loop_body = &entry[blk_start..blk_end];
    assert!(loop_body.contains("ld.shared.f32 %f4, [%rd8];"));
    assert!(!loop_body.contains("kvalues_iq4nl_b"));
    assert!(!loop_body.contains("ld.global.s32"));
}

fn four_warp_iq4_nl_row_dot(row: &[u8], x: &[f32], k: usize) -> f32 {
    const LUT: [f32; 16] = [
        -127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0, 1.0, 13.0, 25.0, 38.0, 53.0,
        69.0, 89.0, 113.0,
    ];
    let nb = k.div_ceil(32);
    let mut warp_sums = [0.0f32; 4];
    for (warp, wsum) in warp_sums.iter_mut().enumerate() {
        let mut lane_sum = 0.0f32;
        for lane in 0..32usize {
            let (jlow, shift) = (lane & 15, (lane >> 4) * 4);
            let mut acc = 0.0f32;
            let mut blk = warp;
            while blk < nb {
                let b = &row[blk * 18..(blk + 1) * 18];
                let d = half::f16::from_le_bytes([b[0], b[1]]).to_f32();
                let nib = ((b[2 + jlow] >> shift) & 15) as usize;
                let x_idx = blk * 32 + lane;
                if x_idx < k {
                    acc = (d * LUT[nib]).mul_add(x[x_idx], acc);
                }
                blk += 4;
            }
            lane_sum += acc;
        }
        *wsum = lane_sum;
    }
    (warp_sums[0] + warp_sums[1]) + (warp_sums[2] + warp_sums[3])
}

#[test]
fn iq4_nl_four_warp_stride_and_tail_match_dequant_oracle() {
    use crate::quantize::iq4_nl::dequantize_iq4_nl_block;

    let d_scales: [u16; 4] = [0x3400, 0xB800, 0x3E00, 0xBC00];
    for &(k, n) in &[
        (16usize, 5usize),
        (32, 5),
        (48, 5),
        (128, 5),
        (300, 5),
        (3584, 3),
    ] {
        let nb = k.div_ceil(32);
        let row_bytes = nb * 18;
        let mut w = Vec::with_capacity(n * row_bytes);
        let mut st = 0xDEAD_BEEFu32;
        for blk_idx in 0..(n * nb) {
            w.extend_from_slice(&d_scales[blk_idx % d_scales.len()].to_le_bytes());
            for _ in 2..18 {
                st = st.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                w.push((st >> 24) as u8);
            }
        }
        let x: Vec<f32> = (0..k)
            .map(|i| (((i * 11 + 5) % 19) as f32 - 9.0) * 0.25)
            .collect();
        let mut blk_buf = [0.0f32; 32];
        for r in 0..n {
            let row = &w[r * row_bytes..(r + 1) * row_bytes];
            let got = four_warp_iq4_nl_row_dot(row, &x, k);
            let mut exp = 0.0f64;
            for b in 0..nb {
                dequantize_iq4_nl_block(&row[b * 18..(b + 1) * 18], &mut blk_buf);
                let lim = (k - b * 32).min(32);
                for j in 0..lim {
                    exp += f64::from(blk_buf[j]) * f64::from(x[b * 32 + j]);
                }
            }
            let tol = 1e-5 * (1.0 + exp.abs() as f32);
            assert!(
                (got - exp as f32).abs() <= tol,
                "k={k} n={n} r={r}: got={got} exp={exp} tol={tol}"
            );
        }
    }
}
