use super::*;
use crate::quantize::dequant::dequantize_q5_k;

/// Software `wasm32::simd128` intrinsic shim so `imp::matvec4`, `sb_step`, and `dot16`
/// execute line-for-line on native host CI tests against independent `dequantize_q5_k`.
#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
pub(super) mod wasm_shim {
    use core::cell::Cell;

    std::thread_local! {
        static LOAD_COUNT: Cell<usize> = const { Cell::new(0) };
    }

    pub(crate) fn reset_loads() {
        LOAD_COUNT.with(|c| c.set(0));
    }
    pub(crate) fn load_count() -> usize {
        LOAD_COUNT.with(Cell::get)
    }

    #[allow(non_camel_case_types)]
    #[derive(Copy, Clone)]
    pub(crate) struct v128(pub [u8; 16]);

    pub(crate) fn u8x16_splat(v: u8) -> v128 {
        v128([v; 16])
    }
    pub(crate) fn f32x4_splat(v: f32) -> v128 {
        let mut b = [0u8; 16];
        for i in 0..4 {
            b[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        v128(b)
    }
    pub(crate) unsafe fn v128_load(p: *const v128) -> v128 {
        LOAD_COUNT.with(|c| c.set(c.get() + 1));
        let mut b = [0u8; 16];
        // SAFETY: Caller guarantees 16 readable bytes at `p` (unaligned allowed in wasm32).
        unsafe { core::ptr::copy_nonoverlapping(p.cast::<u8>(), b.as_mut_ptr(), 16) };
        v128(b)
    }
    pub(crate) fn v128_and(a: v128, b: v128) -> v128 {
        v128(core::array::from_fn(|i| a.0[i] & b.0[i]))
    }
    pub(crate) fn v128_or(a: v128, b: v128) -> v128 {
        v128(core::array::from_fn(|i| a.0[i] | b.0[i]))
    }
    pub(crate) fn u8x16_shl(a: v128, s: u32) -> v128 {
        v128(core::array::from_fn(|i| a.0[i].wrapping_shl(s & 7)))
    }
    pub(crate) fn u8x16_shr(a: v128, s: u32) -> v128 {
        v128(core::array::from_fn(|i| a.0[i].wrapping_shr(s & 7)))
    }
    fn pack_i16x8(vals: [i16; 8]) -> v128 {
        let mut b = [0u8; 16];
        for i in 0..8 {
            b[i * 2..i * 2 + 2].copy_from_slice(&vals[i].to_le_bytes());
        }
        v128(b)
    }
    fn unpack_i16x8(v: v128) -> [i16; 8] {
        core::array::from_fn(|i| i16::from_le_bytes([v.0[i * 2], v.0[i * 2 + 1]]))
    }
    fn pack_i32x4(vals: [i32; 4]) -> v128 {
        let mut b = [0u8; 16];
        for i in 0..4 {
            b[i * 4..i * 4 + 4].copy_from_slice(&vals[i].to_le_bytes());
        }
        v128(b)
    }
    fn unpack_i32x4(v: v128) -> [i32; 4] {
        core::array::from_fn(|i| i32::from_le_bytes(v.0[i * 4..i * 4 + 4].try_into().unwrap()))
    }
    fn pack_f32x4(vals: [f32; 4]) -> v128 {
        let mut b = [0u8; 16];
        for i in 0..4 {
            b[i * 4..i * 4 + 4].copy_from_slice(&vals[i].to_le_bytes());
        }
        v128(b)
    }
    fn unpack_f32x4(v: v128) -> [f32; 4] {
        core::array::from_fn(|i| f32::from_le_bytes(v.0[i * 4..i * 4 + 4].try_into().unwrap()))
    }
    pub(crate) fn i16x8_extend_low_u8x16(a: v128) -> v128 {
        pack_i16x8(core::array::from_fn(|i| i16::from(a.0[i])))
    }
    pub(crate) fn i16x8_extend_high_u8x16(a: v128) -> v128 {
        pack_i16x8(core::array::from_fn(|i| i16::from(a.0[i + 8])))
    }
    pub(crate) fn i32x4_extend_low_i16x8(a: v128) -> v128 {
        let u = unpack_i16x8(a);
        pack_i32x4(core::array::from_fn(|i| i32::from(u[i])))
    }
    pub(crate) fn i32x4_extend_high_i16x8(a: v128) -> v128 {
        let u = unpack_i16x8(a);
        pack_i32x4(core::array::from_fn(|i| i32::from(u[i + 4])))
    }
    pub(crate) fn f32x4_convert_i32x4(a: v128) -> v128 {
        let u = unpack_i32x4(a);
        pack_f32x4(core::array::from_fn(|i| u[i] as f32))
    }
    pub(crate) fn f32x4_mul(a: v128, b: v128) -> v128 {
        let (x, y) = (unpack_f32x4(a), unpack_f32x4(b));
        pack_f32x4(core::array::from_fn(|i| x[i] * y[i]))
    }
    pub(crate) fn f32x4_add(a: v128, b: v128) -> v128 {
        let (x, y) = (unpack_f32x4(a), unpack_f32x4(b));
        pack_f32x4(core::array::from_fn(|i| x[i] + y[i]))
    }
    pub(crate) fn f32x4_extract_lane<const LANE: usize>(a: v128) -> f32 {
        unpack_f32x4(a)[LANE]
    }
}

#[test]
fn validate_q5k_matvec4_accepts_valid_and_rejects_all_bad_shapes() {
    assert_eq!(validate_q5k_matvec4([176, 256, 1], 256, 1).expect("ok"), 1);
    assert_eq!(
        validate_q5k_matvec4([5 * 2 * 176, 512, 5], 512, 5).expect("ok"),
        2
    );
    // Zero / unaligned dims (128 and 384 kill mutating QK_K 256 -> 128/64/32/16)
    assert!(validate_q5k_matvec4([0, 0, 1], 0, 1).is_err());
    assert!(validate_q5k_matvec4([0, 128, 1], 128, 1).is_err());
    assert!(validate_q5k_matvec4([176, 384, 1], 384, 1).is_err());
    assert!(validate_q5k_matvec4([176, 255, 1], 255, 1).is_err());
    assert!(validate_q5k_matvec4([176, 257, 1], 257, 1).is_err());
    assert!(validate_q5k_matvec4([0, 256, 0], 256, 0).is_err());
    // Shorter and longer w, act, out
    assert!(validate_q5k_matvec4([351, 512, 1], 512, 1).is_err());
    assert!(validate_q5k_matvec4([353, 512, 1], 512, 1).is_err());
    assert!(validate_q5k_matvec4([352, 256, 1], 512, 1).is_err());
    assert!(validate_q5k_matvec4([352, 768, 1], 512, 1).is_err());
    assert!(validate_q5k_matvec4([704, 512, 1], 512, 2).is_err());
    assert!(validate_q5k_matvec4([704, 512, 3], 512, 2).is_err());
    // Overflow checks killing checked_mul -> wrapping_mul on both multiplications
    let big_out = 1usize << (usize::BITS - 4);
    assert!(validate_q5k_matvec4([0, 256, big_out], 256, big_out).is_err());
    let half = 1usize << (usize::BITS / 2);
    assert!(validate_q5k_matvec4([0, half * 256, half], half * 256, half).is_err());
}

fn build_q5k_fixture(out_d: usize, nsb: usize) -> Vec<u8> {
    let mut w = vec![0u8; out_d * nsb * Q5K_SB_BYTES];
    let f16s: [[u8; 2]; 5] = [
        [0x00, 0x3C], // 1.0
        [0x00, 0xB8], // -0.5
        [0x00, 0x34], // 0.25
        [0x00, 0x40], // 2.0
        [0x00, 0xBC], // -1.0
    ];
    for r in 0..out_d {
        for sb in 0..nsb {
            let o = (r * nsb + sb) * Q5K_SB_BYTES;
            let (fd, fm) = (f16s[(r + sb) % 5], f16s[(r + sb + 2) % 5]);
            w[o] = fd[0];
            w[o + 1] = fd[1];
            w[o + 2] = fm[0];
            w[o + 3] = fm[1];
            for s in 0..12 {
                w[o + 4 + s] = (((r * 5 + sb * 11 + s * 7) % 63) + 1) as u8;
            }
            for i in 0..32 {
                w[o + 16 + i] = ((r * 17 + sb * 13 + i * 9) & 0xFF) as u8;
            }
            for i in 0..128 {
                w[o + 48 + i] = ((r * 13 + sb * 7 + i * 5) & 0xFF) as u8;
            }
        }
    }
    w
}

fn assert_q5k_matvec4_matches(in_d: usize, out_d: usize) {
    let nsb = in_d / QK_K;
    let rb = nsb * Q5K_SB_BYTES;
    let w = build_q5k_fixture(out_d, nsb);
    let act: Vec<f32> = (0..in_d)
        .map(|i| (((i * 23 + 7) % 101) as f32 - 50.0) * 0.03125)
        .collect();
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    wasm_shim::reset_loads();
    let mut out_simd = vec![1234.5f32; out_d];
    imp::matvec4(&w, &act, &mut out_simd, (nsb, out_d)).expect("simd ok");
    // Exact v128_load count per 4-row block per super-block: 4*2 (qh) + 4*(16 act + 8 ql) = 104.
    // Kills `od & !3 -> 0`, `od & !7`, and `od & !1`.
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    assert_eq!(wasm_shim::load_count(), (out_d / 4) * nsb * 104);

    let mut out_pub = vec![1234.5f32; out_d];
    fused_q5k_matvec4_into(&w, &act, in_d, out_d, &mut out_pub).expect("pub ok");
    for r in 0..out_d {
        let deq = dequantize_q5_k(&w[r * rb..(r + 1) * rb]).expect("dequant ok");
        let expected: f32 = deq.iter().zip(&act).map(|(x, y)| x * y).sum();
        assert!(
            (out_simd[r] - expected).abs() < 1e-2,
            "SIMD out_d={out_d} row {r}: got {}, expected {expected}",
            out_simd[r]
        );
        assert!(
            (out_pub[r] - expected).abs() < 1e-2,
            "pub out_d={out_d} row {r}: got {}, expected {expected}",
            out_pub[r]
        );
    }
}

#[test]
fn imp_simd_q5k_matvec4_executes_natively_and_matches_dequantize_q5_k() {
    // out_d=8 (2 full 4-row blocks, kills hoisted acc reset), out_d=10 (2 blocks + 2 tail, kills
    // od & !1 / !7 / 0), out_d=7 (1 block + 3 tail), out_d=5 (1 block + 1 tail).
    for out_d in [8, 10, 7, 6, 5] {
        assert_q5k_matvec4_matches(512, out_d);
    }
    let (in_d, out_d) = (512, 5);
    let w = build_q5k_fixture(out_d, in_d / QK_K);
    let act = vec![0.25f32; in_d];
    let mut out_pub = vec![0.0f32; out_d];
    assert!(fused_q5k_matvec4_into(&w, &act, in_d, out_d + 1, &mut out_pub).is_err());
    let mut short_out = vec![0.0f32; out_d - 1];
    assert!(fused_q5k_matvec4_into(&w, &act, in_d, out_d, &mut short_out).is_err());
    let mut long_out = vec![0.0f32; out_d + 1];
    assert!(fused_q5k_matvec4_into(&w, &act, in_d, out_d, &mut long_out).is_err());
}

#[test]
fn wasm_matvec4_dispatch_routes_q5k_q6k_and_rejects_other_formats_or_zero_dims() {
    use crate::quantize::format_trait::{Q4_0Fmt, Q5K, Q6K};
    use crate::quantize::generic_matvec::{
        select_wasm_kernel, wasm_matvec4_dispatch, WasmMatvec4Kernel,
    };

    // Pure routing predicate tests (Q5K, Q6K, other sb_bytes, wrong elems_per_sb, zero dims)
    assert_eq!(
        select_wasm_kernel(Q5K_SB_BYTES, QK_K, (256, 4)),
        Some(WasmMatvec4Kernel::Q5K)
    );
    assert_eq!(
        select_wasm_kernel(210, QK_K, (256, 4)),
        Some(WasmMatvec4Kernel::Q6K)
    );
    assert_eq!(select_wasm_kernel(999, QK_K, (256, 4)), None);
    assert_eq!(select_wasm_kernel(Q5K_SB_BYTES, 32, (256, 4)), None);
    assert_eq!(select_wasm_kernel(210, 32, (256, 4)), None);
    assert_eq!(select_wasm_kernel(Q5K_SB_BYTES, QK_K, (0, 4)), None);
    assert_eq!(select_wasm_kernel(Q5K_SB_BYTES, QK_K, (256, 0)), None);

    // End-to-end dispatch arm verification (kills swapping Q5K/Q6K dispatch arms)
    let (in_d, out_d) = (256, 4);
    let act: Vec<f32> = (0..in_d).map(|i| (i as f32) * 0.01 - 1.0).collect();
    let w5 = build_q5k_fixture(out_d, 1);
    let mut out5 = vec![99.0f32; out_d];
    wasm_matvec4_dispatch::<Q5K>(&w5, &act, (in_d, out_d), &mut out5)
        .expect("Q5K dispatched")
        .expect("Q5K ok");
    let mut ref5 = vec![0.0f32; out_d];
    fused_q5k_matvec4_into(&w5, &act, in_d, out_d, &mut ref5).expect("ref5 ok");
    assert_eq!(out5, ref5);
    let w6 = vec![0u8; out_d * 210];
    let mut out6 = vec![99.0f32; out_d];
    wasm_matvec4_dispatch::<Q6K>(&w6, &act, (in_d, out_d), &mut out6)
        .expect("Q6K dispatched")
        .expect("Q6K ok");
    assert_eq!(out6, vec![0.0f32; out_d]);
    let w40 = vec![0u8; out_d * 8 * 18];
    let mut out40 = vec![99.0f32; out_d];
    assert!(wasm_matvec4_dispatch::<Q4_0Fmt>(&w40, &act, (0, out_d), &mut out40).is_none());
}

#[test]
fn qmat_matvec_routes_q5_k_and_skips_iq4() {
    use crate::qwen4_qmat::{QExperts, QMat};

    let cols = QK_K;
    let x: Vec<f32> = (0..cols).map(|i| ((i % 19) as f32 - 9.0) * 0.05).collect();
    for &rows in &[1usize, 2, 3, 4, 5, 6, 8] {
        let w = build_q5k_fixture(rows, 1);
        let qm = QMat::new("test.q5k", 13, &[rows as u64, cols as u64], &w).unwrap();
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        wasm_shim::reset_loads();
        let got = qm.matvec(&x).unwrap();
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        assert_eq!(wasm_shim::load_count(), (rows / 4) * 104);
        for (r, &g) in got.iter().enumerate() {
            let deq = dequantize_q5_k(&w[r * Q5K_SB_BYTES..(r + 1) * Q5K_SB_BYTES]).unwrap();
            let exp: f32 = deq.iter().zip(&x).map(|(&a, &b)| a * b).sum();
            assert!(
                (g - exp).abs() < 1e-3,
                "rows={rows} r={r}: got={g} exp={exp}"
            );
        }
    }

    // QExperts slice for Q5_K also routes through q5k_f32_matvec4_simd_into and matches expert(1) rows 4..8
    let exp_w = build_q5k_fixture(12, 1);
    let experts = QExperts::new("test.exp_q5k", 13, &[3, 4, cols as u64], &exp_w).unwrap();
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    wasm_shim::reset_loads();
    let exp_out = experts.expert(1).unwrap().matvec(&x).unwrap();
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    assert_eq!(wasm_shim::load_count(), 104);
    for (local_r, &g) in exp_out.iter().enumerate() {
        let global_r = 4 + local_r;
        let deq = dequantize_q5_k(&exp_w[global_r * Q5K_SB_BYTES..(global_r + 1) * Q5K_SB_BYTES])
            .unwrap();
        let exp: f32 = deq.iter().zip(&x).map(|(&a, &b)| a * b).sum();
        assert!(
            (g - exp).abs() < 1e-3,
            "expert(1) row {local_r}: got={g} exp={exp}"
        );
    }

    // Fall-through dtypes (IQ4_NL=20, IQ4_XS=23) reach and pass the Q5K guard without hitting q5k simd
    for &(qtype, row_bytes) in &[(20u32, 8 * 18usize), (23, 136)] {
        let raw = vec![0u8; 4 * row_bytes];
        let qm_other = QMat::new("test.iq4", qtype, &[4, cols as u64], &raw).unwrap();
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        wasm_shim::reset_loads();
        let got_other = qm_other.matvec(&x).unwrap();
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        assert_eq!(wasm_shim::load_count(), 0);
        assert_eq!(got_other.len(), 4);
    }

    // Independent hand-computed literal Q5_K oracle (no dequantize_q5_k / extract_scale_min):
    // d=1.0 (0x3C00), dmin=0.5 (0x3800), sc[0..4]=1, m[0..4]=2, sc[4..8]=3, m[4..8]=4, qh=0, qs=0x55 (q=5)
    // Sub-blocks 0..4 (128 elems): 1.0*1*5 - 0.5*2 = 4.0 -> 512.0
    // Sub-blocks 4..8 (128 elems): 1.0*3*5 - 0.5*4 = 13.0 -> 1664.0; sum with x=[1.0;256] = 2176.0
    let mut lit_sb = [0u8; Q5K_SB_BYTES];
    lit_sb[0..2].copy_from_slice(&0x3C00u16.to_le_bytes());
    lit_sb[2..4].copy_from_slice(&0x3800u16.to_le_bytes());
    lit_sb[4..8].copy_from_slice(&[1, 1, 1, 1]);
    lit_sb[8..12].copy_from_slice(&[2, 2, 2, 2]);
    lit_sb[12..16].copy_from_slice(&[0x43, 0x43, 0x43, 0x43]);
    lit_sb[48..176].fill(0x55);
    let mut lit_w = Vec::with_capacity(5 * Q5K_SB_BYTES);
    for _ in 0..5 {
        lit_w.extend_from_slice(&lit_sb);
    }
    let ones = vec![1.0f32; cols];
    let qm_lit = QMat::new("test.q5k_lit", 13, &[5, cols as u64], &lit_w).unwrap();
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    wasm_shim::reset_loads();
    let got_lit = qm_lit.matvec(&ones).unwrap();
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    assert_eq!(wasm_shim::load_count(), 104);
    assert_eq!(got_lit, vec![2176.0f32; 5]);

    // High-bit scale/min oracle (bits 6-7 set on scales[0..4]=0x41 and scales[4..8]=0x82):
    // sc[0..4]=1, m[0..4]=2 -> 128*(1*5 - 0.5*2) = 512.0;
    // sc[4..8]=3|((0x41>>6)<<4)=19, m[4..8]=4|((0x82>>6)<<4)=36 -> 128*(19*5 - 0.5*36) = 9856.0;
    // total = 10368.0 (kills dropping either high-bit term in extract_scale_min).
    let mut hi_sb = lit_sb;
    hi_sb[4..8].copy_from_slice(&[0x41; 4]);
    hi_sb[8..12].copy_from_slice(&[0x82; 4]);
    let mut hi_w = Vec::with_capacity(5 * Q5K_SB_BYTES);
    for _ in 0..5 {
        hi_w.extend_from_slice(&hi_sb);
    }
    let qm_hi = QMat::new("test.q5k_hi", 13, &[5, cols as u64], &hi_w).unwrap();
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    wasm_shim::reset_loads();
    let got_hi = qm_hi.matvec(&ones).unwrap();
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    assert_eq!(wasm_shim::load_count(), 104);
    assert_eq!(got_hi, vec![10368.0f32; 5]);

    // Direct entry validator pins on q5k_f32_matvec4_simd_into (short w, zero cols, zero rows, bad x/out)
    let mut o1 = [0.0f32; 1];
    assert!(q5k_f32_matvec4_simd_into(&[0u8; 175], &x, (cols, 1), &mut o1).is_err());
    assert!(q5k_f32_matvec4_simd_into(&[], &[], (0, 1), &mut o1).is_err());
    assert!(q5k_f32_matvec4_simd_into(&[], &x, (cols, 0), &mut []).is_err());
    assert!(
        q5k_f32_matvec4_simd_into(&[0u8; Q5K_SB_BYTES], &x[..255], (cols, 1), &mut o1).is_err()
    );
    assert!(q5k_f32_matvec4_simd_into(&[0u8; Q5K_SB_BYTES], &x, (cols, 1), &mut [0.0; 2]).is_err());
}
