//! Default-CI PTX structural regression pin for `Qwen4Bf16Gemv1Kernel` (P4 / #8079).

use trueno_gpu::kernels::{Kernel, Qwen4Bf16Gemv1Kernel};

#[test]
fn qwen4_bf16_gemv1_ptx_pins_params_64bit_offset_and_warp_reduce() {
    let k = Qwen4Bf16Gemv1Kernel;
    assert_eq!(k.name(), "qwen4_bf16_gemv1");

    let ptx = k.emit_ptx();
    let lines: Vec<&str> = ptx.lines().map(str::trim).collect();
    assert!(ptx.contains(".entry qwen4_bf16_gemv1"));
    assert!(ptx.contains(".shared .align"));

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
    assert!(
        lines.iter().any(|l| {
            (l.starts_with("mul.lo.u64 ") && l.ends_with(&format!(", {row_el_reg}, 2;")))
                || (l.starts_with("shl.b64 ") && l.ends_with(&format!(", {row_el_reg}, 1;")))
        }),
        "row_el ({row_el_reg}) must be multiplied by 2 bytes/BF16 in 64-bit"
    );

    // BF16 load width (u16 -> u32 << 16 via smem bitcast), k*2 / k*4 wide offsets, FMA, and k += 32 step.
    let c16_reg = lines
        .iter()
        .find_map(|l| l.strip_prefix("mov.u32 ")?.strip_suffix(", 16;"))
        .expect("mov.u32 <c16>, 16;")
        .trim();
    assert!(lines.iter().any(|l| l.starts_with("ld.global.u16 ")));
    assert!(lines.iter().any(|l| l.starts_with("cvt.u32.u16 ")));
    assert!(
        lines
            .iter()
            .any(|l| l.starts_with("shl.b32 ") && l.ends_with(&format!(", {c16_reg};"))),
        "BF16 unpack must shift left by 16 ({c16_reg})"
    );
    assert!(lines.iter().any(|l| l.starts_with("st.shared.u32 ")));
    assert!(lines.iter().any(|l| l.starts_with("ld.shared.f32 ")));
    assert!(lines.iter().any(|l| l.starts_with("ld.global.f32 ")));
    assert!(lines.iter().any(|l| l.starts_with("fma.rn.f32 ")));
    assert!(
        lines
            .iter()
            .any(|l| l.starts_with("mul.wide.u32 ") && l.ends_with(", 2;")),
        "missing k*2 wide offset"
    );
    assert!(
        lines
            .iter()
            .any(|l| l.starts_with("mul.wide.u32 ") && l.ends_with(", 4;")),
        "missing k*4 wide offset"
    );
    assert!(
        lines
            .iter()
            .any(|l| l.starts_with("add.u32 ") && l.ends_with(", 32;")),
        "missing k += 32 loop stride"
    );

    // Warp shfl reduction [16,8,4,2,1] with full-warp mask 0xffffffff.
    let shfl_deltas: Vec<u32> = lines
        .iter()
        .filter(|l| l.starts_with("shfl.sync.down."))
        .map(|l| {
            let parts: Vec<&str> = l
                .split(',')
                .map(|s| s.trim().trim_end_matches(';'))
                .collect();
            let mask = parts[4].to_ascii_lowercase();
            assert!(mask == "0xffffffff" || mask == "4294967295");
            parts[2].parse::<u32>().expect("numeric shfl delta")
        })
        .collect();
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
