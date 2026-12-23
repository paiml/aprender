//! Default-CI PTX structural regression pins for P1a (`FALSIFY-Q4K-ADA-PARITY-001`).
//!
//! Lives in `aprender-explain` (which enables `aprender-gpu/cuda` unconditionally) so
//! default CI (`cargo test --lib`) runs these pure-Rust PTX codegen checks without a GPU:
//! 1. `FusedGateUpSwigluHwDp4aQ4KGemvKernel`: high-block `dmin` low-4-bit extraction
//!    must shift `sc811 >> 4`, mask with `0x0F0F_0F0F`, and OR with `((sc47 >> 6) & 0x0303_0303) << 4`
//!    for both gate and up weights.
//! 2. `FusedQKVHwDp4aQ4KGemvKernel`: identical high-block `dmin` extraction for both K and V.
//! 3. `Q8QuantizeKernel`: all 10 `shfl.sync.down` reductions (deltas `[16,8,4,2,1]` twice,
//!    mask `0xffffffff`) execute BEFORE the lane-0 branch (`lane_id < 1`), the only earlier
//!    exit branch is block-uniform, and lane 0 stores `scale` at `+32` and `sum` at `+34`.

use trueno_gpu::kernels::{
    FusedGateUpSwigluHwDp4aQ4KGemvKernel, FusedQKVHwDp4aQ4KGemvKernel, Kernel, Q8QuantizeKernel,
};

fn find_u32_imm_reg<'a>(ptx: &'a str, imm_dec: u32) -> &'a str {
    let dec = format!(", {imm_dec};");
    let hex = format!(", 0x{imm_dec:x};");
    let hex_up = format!(", 0x{imm_dec:X};");
    for line in ptx.lines().map(str::trim) {
        if let Some(rest) = line.strip_prefix("mov.u32 ") {
            if line.ends_with(&dec) || line.ends_with(&hex) || line.ends_with(&hex_up) {
                if let Some(dst) = rest.split(',').next() {
                    return dst.trim();
                }
            }
        }
    }
    panic!("missing mov.u32 immediate {imm_dec} (0x{imm_dec:x})");
}

fn find_u64_imm_reg<'a>(lines: &[&'a str], imm: u64) -> &'a str {
    let dec = format!(", {imm};");
    let hex = format!(", 0x{imm:x};");
    for line in lines {
        if let Some(rest) = line.strip_prefix("mov.u64 ") {
            if line.ends_with(&dec) || line.ends_with(&hex) {
                if let Some(dst) = rest.split(',').next() {
                    return dst.trim();
                }
            }
        }
    }
    panic!("missing mov.u64 immediate {imm}");
}

/// Verifies the full high-block `dmin` extraction chain for a single matrix:
/// `mn_hi_raw = sc811 >> 4`, `mn_hi_low = mn_hi_raw & mask_4bit`,
/// `t = (sc47 >> 6) & mask_2bit`, `mn_hi_top = t << 4`, `mn_hi4 = mn_hi_low | mn_hi_top`.
fn assert_dmin_hi_chain(
    lines: &[&str],
    sc811: &str,
    sc47: &str,
    mask4_reg: &str,
    mask2_reg: &str,
    label: &str,
) {
    let shr4_needle = format!(", {sc811}, 4;");
    let shr4_idx = lines
        .iter()
        .position(|l| {
            (l.starts_with("shr.b32 ") || l.starts_with("shr.u32 ")) && l.ends_with(&shr4_needle)
        })
        .unwrap_or_else(|| panic!("{label}: missing shr.{sc811}, 4"));
    let mn_hi_raw = lines[shr4_idx]
        .split_whitespace()
        .nth(1)
        .expect("shr dst")
        .trim_end_matches(',');

    // Immediately next instruction masks mn_hi_raw with c_mask_4bit (0x0F0F_0F0F).
    let and4_line = lines[shr4_idx + 1];
    assert!(
        and4_line.starts_with("and.b32 ")
            && and4_line.ends_with(&format!(", {mn_hi_raw}, {mask4_reg};")),
        "{label}: expected and.b32 ..., {mn_hi_raw}, {mask4_reg}; got `{and4_line}`"
    );
    let mn_hi_low = and4_line
        .split_whitespace()
        .nth(1)
        .expect("and4 dst")
        .trim_end_matches(',');

    // Next 4 instructions: (sc47 >> 6) & mask_2bit, << 4, | mn_hi_low.
    let shr6_line = lines[shr4_idx + 2];
    assert!(
        (shr6_line.starts_with("shr.b32 ") || shr6_line.starts_with("shr.u32 "))
            && shr6_line.ends_with(&format!(", {sc47}, 6;")),
        "{label}: expected shr ..., {sc47}, 6; got `{shr6_line}`"
    );
    let t1 = shr6_line
        .split_whitespace()
        .nth(1)
        .expect("shr6 dst")
        .trim_end_matches(',');

    let and2_line = lines[shr4_idx + 3];
    assert!(
        and2_line.starts_with("and.b32 ") && and2_line.ends_with(&format!(", {t1}, {mask2_reg};")),
        "{label}: expected and.b32 ..., {t1}, {mask2_reg}; got `{and2_line}`"
    );
    let t2 = and2_line
        .split_whitespace()
        .nth(1)
        .expect("and2 dst")
        .trim_end_matches(',');

    let shl4_line = lines[shr4_idx + 4];
    assert!(
        shl4_line.starts_with("shl.b32 ") && shl4_line.ends_with(&format!(", {t2}, 4;")),
        "{label}: expected shl.b32 ..., {t2}, 4; got `{shl4_line}`"
    );
    let mn_hi_top = shl4_line
        .split_whitespace()
        .nth(1)
        .expect("shl4 dst")
        .trim_end_matches(',');

    let or_line = lines[shr4_idx + 5];
    assert!(
        or_line.starts_with("or.b32 ")
            && or_line.ends_with(&format!(", {mn_hi_low}, {mn_hi_top};")),
        "{label}: expected or.b32 ..., {mn_hi_low}, {mn_hi_top}; got `{or_line}`"
    );
}

fn assert_dual_q4k_dmin_hi_extraction(ptx: &str, loop_label: &str, kernel_name: &str) {
    let mask4_reg = find_u32_imm_reg(ptx, 0x0F0F_0F0F);
    let mask2_reg = find_u32_imm_reg(ptx, 0x0303_0303);
    let start = ptx
        .find(loop_label)
        .unwrap_or_else(|| panic!("{kernel_name}: missing {loop_label}"));
    let lines: Vec<&str> = ptx[start..].lines().map(str::trim).collect();

    let mut scale_loads: Vec<&str> = Vec::new();
    for line in &lines {
        if let Some(rest) = line.strip_prefix("ld.global.u32 ") {
            if let Some(dst) = rest.split(',').next() {
                scale_loads.push(dst.trim());
                if scale_loads.len() == 6 {
                    break;
                }
            }
        }
    }
    assert_eq!(
        scale_loads.len(),
        6,
        "{kernel_name}: expected 6 scale ld.global.u32 loads"
    );

    let (sc03_a, sc47_a, sc811_a, sc03_b, sc47_b, sc811_b) = (
        scale_loads[0],
        scale_loads[1],
        scale_loads[2],
        scale_loads[3],
        scale_loads[4],
        scale_loads[5],
    );

    let count_shr = |reg: &str, shift: u32| -> usize {
        let needle = format!(", {reg}, {shift};");
        lines
            .iter()
            .filter(|l| {
                (l.starts_with("shr.b32 ") || l.starts_with("shr.u32 ")) && l.ends_with(&needle)
            })
            .count()
    };

    assert_eq!(count_shr(sc811_a, 4), 1, "{kernel_name}: A sc811>>4");
    assert_eq!(count_shr(sc811_b, 4), 1, "{kernel_name}: B sc811>>4");
    assert_eq!(count_shr(sc03_a, 6), 1, "{kernel_name}: A sc03>>6");
    assert_eq!(count_shr(sc47_a, 6), 1, "{kernel_name}: A sc47>>6");
    assert_eq!(count_shr(sc03_b, 6), 1, "{kernel_name}: B sc03>>6");
    assert_eq!(count_shr(sc47_b, 6), 1, "{kernel_name}: B sc47>>6");

    assert_dmin_hi_chain(
        &lines,
        sc811_a,
        sc47_a,
        mask4_reg,
        mask2_reg,
        &format!("{kernel_name} matrix A"),
    );
    assert_dmin_hi_chain(
        &lines,
        sc811_b,
        sc47_b,
        mask4_reg,
        mask2_reg,
        &format!("{kernel_name} matrix B"),
    );
}

#[test]
fn fused_gate_up_dp4a_extracts_dmin_hi_from_sc811_shr4() {
    let ptx = FusedGateUpSwigluHwDp4aQ4KGemvKernel::new(1536, 4096).emit_ptx();
    assert_dual_q4k_dmin_hi_extraction(&ptx, "fgs_sb_loop:", "fused_gate_up_swiglu_hw_dp4a");
}

#[test]
fn fused_qkv_dp4a_extracts_dmin_hi_from_sc811_shr4() {
    let ptx = FusedQKVHwDp4aQ4KGemvKernel::new(1536, 128, 12, 2).emit_ptx();
    assert_dual_q4k_dmin_hi_extraction(&ptx, "fkv_sb_loop:", "fused_qkv_hw_dp4a");
}

#[test]
fn q8_quantize_runs_all_warp_shuffles_before_lane0_branch() {
    let ptx = Q8QuantizeKernel::new(1536).emit_ptx();
    let lines: Vec<&str> = ptx.lines().map(str::trim).collect();

    let lane0_branch_idx = lines
        .iter()
        .position(|l| l.starts_with("@!%p") && l.ends_with("bra exit;"))
        .expect("q8_quantize must contain @!%p... bra exit; lane-0 branch");

    // Only the block-uniform CTA OOB guard (predicate derived from %ctaid.x) may branch before shfl.sync.down.
    let prior_branches: Vec<(usize, &str)> = lines[..lane0_branch_idx]
        .iter()
        .enumerate()
        .filter(|(_, l)| l.contains("bra "))
        .map(|(i, l)| (i, *l))
        .collect();
    assert_eq!(prior_branches.len(), 1);
    let (oob_idx, oob_bra) = prior_branches[0];
    let oob_pred = oob_bra
        .strip_prefix('@')
        .expect("OOB branch must be predicated")
        .split_whitespace()
        .next()
        .expect("OOB pred reg");
    let ctaid_reg = lines[..oob_idx]
        .iter()
        .find_map(|l| {
            l.strip_prefix("mov.u32 ")
                .and_then(|rest| rest.strip_suffix(", %ctaid.x;"))
                .map(str::trim)
        })
        .expect("missing mov.u32 <reg>, %ctaid.x;");
    assert!(
        lines[..oob_idx]
            .iter()
            .any(|l| l.starts_with(&format!("setp.ge.u32 {oob_pred}, {ctaid_reg},"))),
        "prior branch predicate {oob_pred} must be block-uniform setp.ge.u32 on %ctaid.x ({ctaid_reg})"
    );

    // (N3) Pin lane-0 predicate: `setp.lt.u32 %p_lane0, %r_lane, %r_one` where `%r_lane = %tid.x % 32` and `%r_one = 1`.
    let tid_reg = lines[..lane0_branch_idx]
        .iter()
        .find_map(|l| {
            l.strip_prefix("mov.u32 ")
                .and_then(|rest| rest.strip_suffix(", %tid.x;"))
                .map(str::trim)
        })
        .expect("missing mov.u32 <reg>, %tid.x;");
    let lane_reg = lines[..lane0_branch_idx]
        .iter()
        .find_map(|l| {
            l.strip_prefix("rem.u32 ")
                .and_then(|rest| rest.strip_suffix(&format!(", {tid_reg}, 32;")))
                .map(str::trim)
        })
        .expect("missing rem.u32 <lane>, %tid.x, 32;");
    let pred_reg = lines[lane0_branch_idx]
        .strip_prefix("@!")
        .expect("@!")
        .split_whitespace()
        .next()
        .expect("pred reg");
    let setp_line = lines[..lane0_branch_idx]
        .iter()
        .rev()
        .find(|l| l.starts_with(&format!("setp.lt.u32 {pred_reg},")))
        .expect("missing setp.lt.u32 for lane-0 predicate");
    let setp_parts: Vec<&str> = setp_line
        .split(',')
        .map(|s| s.trim().trim_end_matches(';'))
        .collect();
    assert_eq!(setp_parts.len(), 3, "unexpected setp format: {setp_line}");
    assert_eq!(
        setp_parts[1], lane_reg,
        "lane-0 predicate LHS must be lane_id ({lane_reg}), got `{setp_line}`"
    );
    let one_reg = setp_parts[2];
    assert!(
        lines[..lane0_branch_idx]
            .iter()
            .any(|l| *l == format!("mov.u32 {one_reg}, 1;")),
        "lane-0 predicate RHS {one_reg} must be mov.u32 {one_reg}, 1; (setp=`{setp_line}`)"
    );

    // Pin all 10 shfl.sync.down ops BEFORE lane-0 branch: exact deltas [16,8,4,2,1] x2
    // and full-warp mask 0xffffffff (0 after lane-0 branch).
    let shfl_before: Vec<(usize, &str)> = lines[..lane0_branch_idx]
        .iter()
        .enumerate()
        .filter(|(_, l)| l.starts_with("shfl.sync.down."))
        .map(|(i, l)| (i, *l))
        .collect();
    assert_eq!(
        shfl_before.len(),
        10,
        "expected 10 shfl.sync.down before branch"
    );
    assert_eq!(
        lines[lane0_branch_idx..]
            .iter()
            .filter(|l| l.starts_with("shfl.sync.down."))
            .count(),
        0,
        "no shfl.sync.down allowed after lane-0 branch"
    );

    let mut deltas: Vec<u32> = Vec::with_capacity(10);
    for (_, l) in &shfl_before {
        // Format: `shfl.sync.down.b32 %f_dst, %f_src, <delta>, 31, <mask>;`
        let parts: Vec<&str> = l
            .split(',')
            .map(|s| s.trim().trim_end_matches(';'))
            .collect();
        assert_eq!(parts.len(), 5, "unexpected shfl format: {l}");
        deltas.push(parts[2].parse::<u32>().expect("numeric shfl delta"));
        assert_eq!(
            parts[3], "31",
            "shfl.sync.down clamp operand must be 31 (S1), got `{l}`"
        );
        let mask = parts[4].to_ascii_lowercase();
        assert!(
            mask == "0xffffffff" || mask == "4294967295",
            "shfl.sync.down must use full-warp mask 0xffffffff, got `{l}`"
        );
    }
    assert_eq!(
        deltas,
        vec![16, 8, 4, 2, 1, 16, 8, 4, 2, 1],
        "both max_abs and sum reductions must use exact deltas [16,8,4,2,1]"
    );

    // Pin the full 5-step signed sum reduction chain:
    // (A) First sum shfl source must be the signed `ld.global.f32` `val` reg (not `abs.f32`).
    // (B) Every step must emit `add.f32 <next>, <cur_sum>, <shfl_dst>;` (kills `add(sum, sum)` or dropped term).
    let val_reg = lines[..lane0_branch_idx]
        .iter()
        .find_map(|l| {
            l.strip_prefix("ld.global.f32 ")
                .and_then(|rest| rest.split(',').next())
                .map(str::trim)
        })
        .expect("missing ld.global.f32 val load");
    let mut cur_sum_reg = val_reg;
    for &(shfl_idx, shfl_line) in &shfl_before[5..10] {
        // `shfl.sync.down.b32 %f_dst, %f_src, <delta>, 31, <mask>;`
        let shfl_parts: Vec<&str> = shfl_line
            .split(',')
            .map(|s| s.trim().trim_end_matches(';'))
            .collect();
        let shfl_dst = shfl_parts[0]
            .split_whitespace()
            .nth(1)
            .expect("shfl dst reg");
        let shfl_src = shfl_parts[1];
        assert_eq!(
            shfl_src, cur_sum_reg,
            "sum shfl source must be `{cur_sum_reg}` (signed val chain), got `{shfl_line}`"
        );
        let add_line = lines[shfl_idx + 1];
        assert!(
            add_line.starts_with("add.f32 ")
                && add_line.ends_with(&format!(", {cur_sum_reg}, {shfl_dst};")),
            "expected `add.f32 <next>, {cur_sum_reg}, {shfl_dst};` after `{shfl_line}`, got `{add_line}`"
        );
        cur_sum_reg = add_line
            .split_whitespace()
            .nth(1)
            .expect("add dst reg")
            .trim_end_matches(',');
    }
    let final_sum_reg = cur_sum_reg;

    // (N1) Trace `block_base = out_ptr + mul.wide.u32(block_id, 36)` so d_addr/s_addr cannot use raw out_ptr.
    let out_ptr_reg = lines[..lane0_branch_idx]
        .iter()
        .find_map(|l| {
            l.strip_prefix("ld.param.u64 ")
                .and_then(|rest| rest.strip_suffix(", [out_ptr];"))
                .map(str::trim)
        })
        .expect("missing ld.param.u64 <out_ptr>, [out_ptr];");
    let c36_reg = find_u32_imm_reg(&ptx, 36);
    let block_off_reg = lines[..lane0_branch_idx]
        .iter()
        .find_map(|l| {
            l.strip_prefix("mul.wide.u32 ")
                .and_then(|rest| rest.strip_suffix(&format!(", {ctaid_reg}, {c36_reg};")))
                .map(str::trim)
        })
        .expect("missing mul.wide.u32 <off>, block_id, 36;");
    let block_base_reg = lines[..lane0_branch_idx]
        .iter()
        .find_map(|l| {
            l.strip_prefix("add.u64 ")
                .and_then(|rest| rest.strip_suffix(&format!(", {out_ptr_reg}, {block_off_reg};")))
                .map(str::trim)
        })
        .expect("missing add.u64 <block_base>, out_ptr, block_offset;");

    // (N2) Trace `scale = mul.f32(bcast_max_abs, inv_127)` where `inv_127 = mov.f32 1.0/127.0`
    // so offset-32 cvt cannot store val/max_abs/scale_eps or multiply by a wrong constant.
    let inv_127_hex = format!("0f{:08x}", (1.0f32 / 127.0f32).to_bits());
    let inv_127_reg = lines[..lane0_branch_idx]
        .iter()
        .find_map(|l| {
            let low = l.to_ascii_lowercase();
            (low.starts_with("mov.f32 ") && low.ends_with(&format!(", {inv_127_hex};"))).then(
                || {
                    l.split_whitespace()
                        .nth(1)
                        .expect("inv_127 reg")
                        .trim_end_matches(',')
                },
            )
        })
        .unwrap_or_else(|| panic!("missing mov.f32 <inv_127>, {inv_127_hex};"));
    // Pin full 5-step max-abs reduction chain (`abs.f32` -> 5x `max.f32` -> `shfl.sync.idx` lane 0).
    let abs_reg = lines[..lane0_branch_idx]
        .iter()
        .find_map(|l| {
            l.strip_prefix("abs.f32 ")
                .and_then(|rest| rest.strip_suffix(&format!(", {val_reg};")))
                .map(str::trim)
        })
        .expect("missing abs.f32 <abs_val>, <val>;");
    let mut cur_max_reg = abs_reg;
    for &(shfl_idx, shfl_line) in &shfl_before[0..5] {
        let shfl_parts: Vec<&str> = shfl_line
            .split(',')
            .map(|s| s.trim().trim_end_matches(';'))
            .collect();
        let shfl_dst = shfl_parts[0]
            .split_whitespace()
            .nth(1)
            .expect("max shfl dst reg");
        assert_eq!(
            shfl_parts[1], cur_max_reg,
            "max_abs shfl source must be `{cur_max_reg}`, got `{shfl_line}`"
        );
        let max_line = lines[shfl_idx + 1];
        assert!(
            max_line.starts_with("max.f32 ")
                && max_line.ends_with(&format!(", {cur_max_reg}, {shfl_dst};")),
            "expected `max.f32 <next>, {cur_max_reg}, {shfl_dst};` after `{shfl_line}`, got `{max_line}`"
        );
        cur_max_reg = max_line
            .split_whitespace()
            .nth(1)
            .expect("max dst reg")
            .trim_end_matches(',');
    }
    let bcast_line = lines[..lane0_branch_idx]
        .iter()
        .find(|l| l.starts_with("shfl.sync.idx."))
        .expect("missing shfl.sync.idx broadcast of max_abs");
    let bcast_parts: Vec<&str> = bcast_line
        .split(',')
        .map(|s| s.trim().trim_end_matches(';'))
        .collect();
    assert_eq!(
        bcast_parts.len(),
        5,
        "unexpected shfl.sync.idx format: {bcast_line}"
    );
    assert_eq!(
        bcast_parts[1], cur_max_reg,
        "shfl.sync.idx must broadcast final max_abs"
    );
    assert_eq!(
        bcast_parts[2], "0",
        "shfl.sync.idx must broadcast from lane 0"
    );
    assert_eq!(bcast_parts[3], "31", "shfl.sync.idx clamp must be 31");
    let bcast_mask = bcast_parts[4].to_ascii_lowercase();
    assert!(bcast_mask == "0xffffffff" || bcast_mask == "4294967295");
    let bcast_max_reg = bcast_parts[0]
        .split_whitespace()
        .nth(1)
        .expect("bcast dst reg");
    let scale_reg = lines[..lane0_branch_idx]
        .iter()
        .find_map(|l| {
            l.strip_prefix("mul.f32 ").and_then(|rest| {
                let parts: Vec<&str> = rest
                    .split(',')
                    .map(|s| s.trim().trim_end_matches(';'))
                    .collect();
                (parts.len() == 3 && parts[1] == bcast_max_reg && parts[2] == inv_127_reg)
                    .then_some(parts[0])
            })
        })
        .expect("missing mul.f32 <scale>, <bcast_max_abs>, <inv_127>;");

    let tail = &lines[lane0_branch_idx..];
    let off32_reg = find_u64_imm_reg(tail, 32);
    let off34_reg = find_u64_imm_reg(tail, 34);

    let d_addr_reg = tail
        .iter()
        .find(|l| {
            l.starts_with("add.u64 ") && l.ends_with(&format!(", {block_base_reg}, {off32_reg};"))
        })
        .expect("d_addr = block_base + 32")
        .split_whitespace()
        .nth(1)
        .expect("d_addr")
        .trim_end_matches(',');
    let s_addr_reg = tail
        .iter()
        .find(|l| {
            l.starts_with("add.u64 ") && l.ends_with(&format!(", {block_base_reg}, {off34_reg};"))
        })
        .expect("s_addr = block_base + 34")
        .split_whitespace()
        .nth(1)
        .expect("s_addr")
        .trim_end_matches(',');

    // (S2) Extract the two f16 conversions in tail: exact `cvt.rn.f16.f32` rounding mode (kills Rn->Rz).
    let cvts: Vec<(&str, &str)> = tail
        .iter()
        .filter(|l| l.starts_with("cvt.") && l.contains(".f16.f32 "))
        .map(|l| {
            let mut toks = l.split_whitespace();
            let op = toks.next().expect("cvt op");
            assert_eq!(
                op, "cvt.rn.f16.f32",
                "f16 conversion must use round-to-nearest-even (cvt.rn.f16.f32), got `{l}`"
            );
            let dst = toks.next().expect("cvt dst").trim_end_matches(',');
            let src = toks.next().expect("cvt src").trim_end_matches(';');
            (dst, src)
        })
        .collect();
    assert_eq!(cvts.len(), 2, "expected 2 f16 conversions (scale and sum)");
    let (scale_f16, scale_src) = cvts[0];
    let (sum_f16, sum_src) = cvts[1];
    assert_eq!(
        scale_src, scale_reg,
        "offset 32 must store scale ({scale_reg}), not `{scale_src}`"
    );
    assert_eq!(sum_src, final_sum_reg, "offset 34 must store final sum");

    assert!(
        tail.iter().any(|l| {
            (l.starts_with("st.global.b16 ") || l.starts_with("st.global.u16 "))
                && l.ends_with(&format!("[{d_addr_reg}], {scale_f16};"))
        }),
        "scale_f16 ({scale_f16}) must be stored at offset 32 ({d_addr_reg})"
    );
    assert!(
        tail.iter().any(|l| {
            (l.starts_with("st.global.b16 ") || l.starts_with("st.global.u16 "))
                && l.ends_with(&format!("[{s_addr_reg}], {sum_f16};"))
        }),
        "sum_f16 ({sum_f16}) must be stored at offset 34 ({s_addr_reg})"
    );
}
