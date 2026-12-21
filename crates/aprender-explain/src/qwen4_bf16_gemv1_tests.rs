//! Default-CI PTX structural regression pin for `Qwen4Bf16Gemv1Kernel` (P4 / #8079).

use trueno_gpu::kernels::{Kernel, Qwen4Bf16Gemv1Kernel};

#[test]
fn qwen4_bf16_gemv1_ptx_pins_params_64bit_offset_and_warp_reduce() {
    let k = Qwen4Bf16Gemv1Kernel;
    assert_eq!(k.name(), "qwen4_bf16_gemv1");

    let ptx = k.emit_ptx();
    let lines: Vec<&str> = ptx.lines().map(str::trim).collect();
    assert!(ptx.contains(".entry qwen4_bf16_gemv1"));
    assert!(
        lines
            .iter()
            .any(|l| l.starts_with(".shared .align") && l.contains("[128];")),
        "Qwen4Bf16Gemv1Kernel must allocate exact 128 bytes of shared memory (32 lanes * 4B)"
    );

    // Exact 5 `.param` declarations in exact ABI order matching `bf16_gemv1_kernel_args`.
    let params: Vec<&str> = lines
        .iter()
        .copied()
        .filter(|l| l.starts_with(".param "))
        .collect();
    assert_eq!(params.len(), 5, "expected 5 params, got {params:?}");
    assert!(params[0].contains(".u64") && params[0].contains("w_bf16_ptr"));
    assert!(params[1].contains(".u64") && params[1].contains("x_ptr"));
    assert!(params[2].contains(".u64") && params[2].contains("out_ptr"));
    assert!(params[3].contains(".u32") && params[3].contains("k_dim"));
    assert!(params[4].contains(".u32") && params[4].contains("n_dim"));

    // Trace row (%ctaid.x), lane (%tid.x), k_dim, n_dim registers.
    let row_reg = lines
        .iter()
        .find_map(|l| l.strip_prefix("mov.u32 ")?.strip_suffix(", %ctaid.x;"))
        .expect("mov.u32 <row>, %ctaid.x;")
        .trim();
    let lane_reg = lines
        .iter()
        .find_map(|l| l.strip_prefix("mov.u32 ")?.strip_suffix(", %tid.x;"))
        .expect("mov.u32 <lane>, %tid.x;")
        .trim();
    let k_dim_reg = lines
        .iter()
        .find_map(|l| l.strip_prefix("ld.param.u32 ")?.strip_suffix(", [k_dim];"))
        .expect("ld.param.u32 <k_dim>, [k_dim];")
        .trim();
    let n_dim_reg = lines
        .iter()
        .find_map(|l| l.strip_prefix("ld.param.u32 ")?.strip_suffix(", [n_dim];"))
        .expect("ld.param.u32 <n_dim>, [n_dim];")
        .trim();

    // Block-uniform OOB exit guard: `setp.ge.u32 <oob>, <row>, <n_dim>;` + `@<oob> bra exit;`
    let oob_pred = lines
        .iter()
        .find_map(|l| {
            l.strip_prefix("setp.ge.u32 ")?
                .strip_suffix(&format!(", {row_reg}, {n_dim_reg};"))
        })
        .expect("setp.ge.u32 <oob>, <row>, <n_dim>;")
        .trim();
    assert!(
        lines.iter().any(|l| *l == format!("@{oob_pred} bra exit;")),
        "missing @{oob_pred} bra exit;"
    );

    // 64-bit row offset: `mul.wide.u32 <row_el>, <row>, <k_dim>;` followed by *2 (`mul.lo.u64` / `shl.b64`).
    let row_el_reg = lines
        .iter()
        .find_map(|l| {
            l.strip_prefix("mul.wide.u32 ")?
                .strip_suffix(&format!(", {row_reg}, {k_dim_reg};"))
        })
        .expect("missing 64-bit mul.wide.u32 <row_el>, <row>, <k_dim>;")
        .trim();
    let w_ptr_reg = lines
        .iter()
        .find_map(|l| {
            l.strip_prefix("ld.param.u64 ")?
                .strip_suffix(", [w_bf16_ptr];")
        })
        .expect("ld.param.u64 <w_ptr>, [w_bf16_ptr];")
        .trim();
    let x_ptr_reg = lines
        .iter()
        .find_map(|l| l.strip_prefix("ld.param.u64 ")?.strip_suffix(", [x_ptr];"))
        .expect("ld.param.u64 <x_ptr>, [x_ptr];")
        .trim();
    let out_ptr_reg = lines
        .iter()
        .find_map(|l| {
            l.strip_prefix("ld.param.u64 ")?
                .strip_suffix(", [out_ptr];")
        })
        .expect("ld.param.u64 <out_ptr>, [out_ptr];")
        .trim();
    let row_off_reg = lines
        .iter()
        .find_map(|l| {
            l.strip_prefix("mul.lo.u64 ")
                .and_then(|r| r.strip_suffix(&format!(", {row_el_reg}, 2;")))
                .or_else(|| {
                    l.strip_prefix("shl.b64 ")
                        .and_then(|r| r.strip_suffix(&format!(", {row_el_reg}, 1;")))
                })
        })
        .expect("row_el must be multiplied by 2 bytes/BF16 in 64-bit")
        .trim();
    let w_row_reg = lines
        .iter()
        .find_map(|l| {
            l.strip_prefix("add.u64 ")?
                .strip_suffix(&format!(", {w_ptr_reg}, {row_off_reg};"))
        })
        .expect("missing w_row = add.u64(w_ptr, row_off)")
        .trim();

    // (S4) Pin smem lane stride (`lane * 4`), `acc = 0.0`, `k_loop` done guard (`setp.ge.u32`),
    // distinct `k*2`, `k*4`, and `row*4` wide strides, BF16 unpack, FMA, and `k += 32`.
    assert!(
        lines.iter().any(|l| {
            (l.starts_with("mul.lo.u32 ") && l.ends_with(&format!(", {lane_reg}, 4;")))
                || (l.starts_with("shl.b32 ") && l.ends_with(&format!(", {lane_reg}, 2;")))
        }),
        "missing smem lane stride (lane * 4)"
    );
    let acc_reg = lines
        .iter()
        .find_map(|l| {
            let low = l.to_ascii_lowercase();
            (low.starts_with("mov.f32 ")
                && (low.ends_with(", 0f00000000;") || low.ends_with(", 0.0;")))
            .then(|| {
                l.split_whitespace()
                    .nth(1)
                    .expect("acc reg")
                    .trim_end_matches(',')
            })
        })
        .expect("missing acc init mov.f32 <acc>, 0.0");
    let loop_idx = lines
        .iter()
        .position(|l| *l == "k_loop:")
        .expect("missing k_loop:");
    let done_idx = lines
        .iter()
        .position(|l| *l == "k_done:")
        .expect("missing k_done:");
    let loop_lines = &lines[loop_idx..done_idx];
    let done_line = loop_lines
        .iter()
        .find(|l| l.starts_with("setp.ge.u32 ") && l.ends_with(&format!(", {k_dim_reg};")))
        .expect("k_loop must use exact setp.ge.u32 <done>, <k>, <k_dim>; (not gt)");
    let done_pred = done_line
        .strip_prefix("setp.ge.u32 ")
        .expect("setp.ge.u32")
        .split(',')
        .next()
        .expect("done pred")
        .trim();
    assert!(
        loop_lines
            .iter()
            .any(|l| *l == format!("@{done_pred} bra k_done;")),
        "missing @{done_pred} bra k_done; loop exit branch"
    );
    assert!(
        loop_lines.iter().any(|l| *l == "bra k_loop;"),
        "missing bra k_loop; loop back-edge"
    );
    let k_reg = done_line.split(',').nth(1).expect("k reg").trim();
    let k2_reg = loop_lines
        .iter()
        .find_map(|l| {
            l.strip_prefix("mul.wide.u32 ")?
                .strip_suffix(&format!(", {k_reg}, 2;"))
        })
        .expect("missing k*2 wide offset")
        .trim();
    assert!(
        loop_lines
            .iter()
            .any(|l| l.starts_with("add.u64 ") && l.ends_with(&format!(", {w_row_reg}, {k2_reg};"))),
        "missing wa = add.u64(w_row, k2)"
    );
    let k4_reg = loop_lines
        .iter()
        .find_map(|l| {
            l.strip_prefix("mul.wide.u32 ")?
                .strip_suffix(&format!(", {k_reg}, 4;"))
        })
        .expect("missing k*4 wide offset")
        .trim();
    assert!(
        loop_lines
            .iter()
            .any(|l| l.starts_with("add.u64 ") && l.ends_with(&format!(", {x_ptr_reg}, {k4_reg};"))),
        "missing xa = add.u64(x_ptr, k4) (base must be x_ptr)"
    );
    let r4_reg = lines[done_idx..]
        .iter()
        .find_map(|l| {
            l.strip_prefix("mul.wide.u32 ")?
                .strip_suffix(&format!(", {row_reg}, 4;"))
        })
        .expect("missing row*4 output stride")
        .trim();
    assert!(
        lines[done_idx..]
            .iter()
            .any(|l| l.starts_with("add.u64 ")
                && l.ends_with(&format!(", {out_ptr_reg}, {r4_reg};"))),
        "missing oa = add.u64(out_ptr, r4) (base must be out_ptr)"
    );
    let c16_reg = lines
        .iter()
        .find_map(|l| l.strip_prefix("mov.u32 ")?.strip_suffix(", 16;"))
        .expect("mov.u32 <c16>, 16;")
        .trim();
    assert!(loop_lines.iter().any(|l| l.starts_with("ld.global.u16 ")));
    assert!(loop_lines.iter().any(|l| l.starts_with("cvt.u32.u16 ")));
    assert!(
        loop_lines
            .iter()
            .any(|l| l.starts_with("shl.b32 ") && l.ends_with(&format!(", {c16_reg};"))),
        "BF16 unpack must shift left by 16 ({c16_reg})"
    );
    assert!(loop_lines.iter().any(|l| l.starts_with("st.shared.u32 ")));
    assert!(loop_lines.iter().any(|l| l.starts_with("ld.shared.f32 ")));
    assert!(loop_lines.iter().any(|l| l.starts_with("ld.global.f32 ")));
    assert!(loop_lines
        .iter()
        .any(|l| l.starts_with(&format!("fma.rn.f32 {acc_reg},"))));
    assert!(
        loop_lines
            .iter()
            .any(|l| l.starts_with("add.u32 ") && l.ends_with(&format!(", {k_reg}, 32;"))),
        "missing k += 32 loop stride on {k_reg}"
    );

    // Warp shfl reduction [16,8,4,2,1] with full-warp mask 0xffffffff and exact add.f32 chain.
    let shfl_post: Vec<(usize, &str)> = lines[done_idx..]
        .iter()
        .enumerate()
        .filter(|(_, l)| l.starts_with("shfl.sync.down."))
        .map(|(i, l)| (done_idx + i, *l))
        .collect();
    let mut shfl_deltas = Vec::with_capacity(5);
    let mut cur_sum = acc_reg;
    for &(si, sl) in &shfl_post {
        let parts: Vec<&str> = sl
            .split(',')
            .map(|s| s.trim().trim_end_matches(';'))
            .collect();
        let mask = parts[4].to_ascii_lowercase();
        assert!(mask == "0xffffffff" || mask == "4294967295");
        shfl_deltas.push(parts[2].parse::<u32>().expect("numeric shfl delta"));
        let shfl_dst = parts[0].split_whitespace().nth(1).expect("shfl dst");
        assert_eq!(parts[1], cur_sum, "shfl src must chain from {cur_sum}");
        let add_line = lines[si + 1];
        assert!(
            add_line.starts_with("add.f32 ")
                && add_line.ends_with(&format!(", {cur_sum}, {shfl_dst};")),
            "expected add.f32 <next>, {cur_sum}, {shfl_dst}; got `{add_line}`"
        );
        cur_sum = add_line
            .split_whitespace()
            .nth(1)
            .expect("add dst")
            .trim_end_matches(',');
    }
    assert_eq!(shfl_deltas, vec![16, 8, 4, 2, 1]);

    // Lane-0 guard before st.global.f32 (`setp.ne.u32 <nl0>, <lane>, <z0>;` + `@<nl0> bra exit;`).
    let store_idx = lines
        .iter()
        .position(|l| l.starts_with("st.global.f32 "))
        .expect("missing st.global.f32");
    let nl0_pred = lines[..store_idx]
        .iter()
        .rev()
        .find_map(|l| l.strip_prefix("setp.ne.u32 ")?.split(',').next())
        .expect("missing lane-0 setp.ne.u32 guard before st.global.f32")
        .trim();
    assert!(
        lines[..store_idx]
            .iter()
            .any(|l| l.starts_with(&format!("setp.ne.u32 {nl0_pred}, {lane_reg},"))),
        "lane-0 guard must compare lane ({lane_reg}) != 0"
    );
    assert!(
        lines[..store_idx]
            .iter()
            .any(|l| *l == format!("@{nl0_pred} bra exit;")),
        "missing @{nl0_pred} bra exit; before st.global.f32"
    );
}
