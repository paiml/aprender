use super::*;
use crate::quantize::dequant::dequantize_q6_k;

/// Software `wasm32::simd128` intrinsic shim so `imp::matvec4`, `sb_step`, and `acc_scaled`
/// execute line-for-line on native host CI tests (testing exact bit-unpacking, scale indexing,
/// activation offsets, and lane accumulation against `dequantize_q6_k`).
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
    pub(crate) fn i8x16_splat(v: i8) -> v128 {
        v128([v as u8; 16])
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
    pub(crate) fn i8x16_sub(a: v128, b: v128) -> v128 {
        v128(core::array::from_fn(|i| a.0[i].wrapping_sub(b.0[i])))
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
    pub(crate) fn i16x8_extend_low_i8x16(a: v128) -> v128 {
        pack_i16x8(core::array::from_fn(|i| i16::from(a.0[i] as i8)))
    }
    pub(crate) fn i16x8_extend_high_i8x16(a: v128) -> v128 {
        pack_i16x8(core::array::from_fn(|i| i16::from(a.0[i + 8] as i8)))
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
fn validate_q6k_matvec4_accepts_valid_and_rejects_all_bad_shapes() {
    assert_eq!(validate_q6k_matvec4([210, 256, 1], 256, 1).expect("ok"), 1);
    assert_eq!(
        validate_q6k_matvec4([5 * 2 * 210, 512, 5], 512, 5).expect("ok"),
        2
    );
    // Zero / unaligned dims (128 and 384 kill mutating QK_K 256 -> 128/64/32/16)
    assert!(validate_q6k_matvec4([0, 0, 1], 0, 1).is_err());
    assert!(validate_q6k_matvec4([0, 128, 1], 128, 1).is_err());
    assert!(validate_q6k_matvec4([210, 384, 1], 384, 1).is_err());
    assert!(validate_q6k_matvec4([210, 255, 1], 255, 1).is_err());
    assert!(validate_q6k_matvec4([210, 257, 1], 257, 1).is_err());
    assert!(validate_q6k_matvec4([0, 256, 0], 256, 0).is_err());
    // Shorter and longer w, act, out
    assert!(validate_q6k_matvec4([419, 512, 1], 512, 1).is_err());
    assert!(validate_q6k_matvec4([421, 512, 1], 512, 1).is_err());
    assert!(validate_q6k_matvec4([420, 256, 1], 512, 1).is_err());
    assert!(validate_q6k_matvec4([420, 768, 1], 512, 1).is_err());
    assert!(validate_q6k_matvec4([840, 512, 1], 512, 2).is_err());
    assert!(validate_q6k_matvec4([840, 512, 3], 512, 2).is_err());
    // Overflow checks killing checked_mul -> wrapping_mul on both multiplications
    let big_out = 1usize << (usize::BITS - 4);
    assert!(validate_q6k_matvec4([0, 256, big_out], 256, big_out).is_err());
    let half = 1usize << (usize::BITS / 2);
    assert!(validate_q6k_matvec4([0, half * 256, half], half * 256, half).is_err());
}

fn build_q6k_fixture(out_d: usize, nsb: usize) -> Vec<u8> {
    let mut w = vec![0u8; out_d * nsb * Q6K_SB_BYTES];
    let f16s: [[u8; 2]; 5] = [
        [0x00, 0x3C], // 1.0
        [0x00, 0xB8], // -0.5
        [0x00, 0x34], // 0.25
        [0x00, 0x40], // 2.0
        [0x00, 0xBC], // -1.0
    ];
    for r in 0..out_d {
        for sb in 0..nsb {
            let o = (r * nsb + sb) * Q6K_SB_BYTES;
            for i in 0..128 {
                w[o + i] = ((r * 13 + sb * 7 + i * 5) & 0xFF) as u8;
            }
            for i in 0..64 {
                w[o + 128 + i] = ((r * 17 + sb * 11 + i * 9) & 0xFF) as u8;
            }
            for s in 0..16 {
                let sc_val = (((r * 5 + sb * 9 + s * 7) % 31) as i32 - 15) as i8;
                w[o + 192 + s] = sc_val as u8;
            }
            let fd = f16s[(r + sb) % 5];
            w[o + 208] = fd[0];
            w[o + 209] = fd[1];
        }
    }
    w
}

#[test]
fn imp_simd_matvec4_executes_natively_and_matches_dequantize_q6_k() {
    let (in_d, out_d, nsb) = (512, 5, 2);
    let rb = nsb * Q6K_SB_BYTES;
    let w = build_q6k_fixture(out_d, nsb);
    let act: Vec<f32> = (0..in_d)
        .map(|i| (((i * 23 + 7) % 101) as f32 - 50.0) * 0.03125)
        .collect();
    // Execute the exact SIMD128 kernel (`imp::matvec4` -> `sb_step` -> `acc_scaled`) natively
    let mut out_simd = vec![1234.5f32; out_d];
    imp::matvec4(&w, &act, &mut out_simd, (nsb, out_d)).expect("simd ok");
    // Also exercise the public entry point
    let mut out_pub = vec![1234.5f32; out_d];
    fused_q6k_matvec4_into(&w, &act, in_d, out_d, &mut out_pub).expect("pub ok");

    for r in 0..out_d {
        let deq = dequantize_q6_k(&w[r * rb..(r + 1) * rb]).expect("dequant ok");
        let expected: f32 = deq.iter().zip(&act).map(|(x, y)| x * y).sum();
        assert!(
            (out_simd[r] - expected).abs() < 1e-3,
            "SIMD row {r}: got {}, expected {expected}",
            out_simd[r]
        );
        assert!(
            (out_pub[r] - expected).abs() < 1e-3,
            "pub row {r}: got {}, expected {expected}",
            out_pub[r]
        );
    }
    // Public entry point rejects mismatched out_d and short/long out with valid w/act
    assert!(fused_q6k_matvec4_into(&w, &act, in_d, out_d + 1, &mut out_pub).is_err());
    let mut short_out = vec![0.0f32; out_d - 1];
    assert!(fused_q6k_matvec4_into(&w, &act, in_d, out_d, &mut short_out).is_err());
    let mut long_out = vec![0.0f32; out_d + 1];
    assert!(fused_q6k_matvec4_into(&w, &act, in_d, out_d, &mut long_out).is_err());
}

#[test]
fn qmat_matvec_routes_q6_k_and_skips_iq4() {
    use crate::qwen4_qmat::{QExperts, QMat};

    let cols = QK_K;
    let x: Vec<f32> = (0..cols).map(|i| ((i % 19) as f32 - 9.0) * 0.05).collect();
    for &rows in &[1usize, 2, 3, 4, 5, 6, 8] {
        let w = build_q6k_fixture(rows, 1);
        let qm = QMat::new("test.q6k", 14, &[rows as u64, cols as u64], &w).unwrap();
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        wasm_shim::reset_loads();
        let got = qm.matvec(&x).unwrap();
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        assert_eq!(wasm_shim::load_count(), (rows / 4) * 112);
        for (r, &g) in got.iter().enumerate() {
            let deq = dequantize_q6_k(&w[r * Q6K_SB_BYTES..(r + 1) * Q6K_SB_BYTES]).unwrap();
            let exp: f32 = deq.iter().zip(&x).map(|(&a, &b)| a * b).sum();
            assert!(
                (g - exp).abs() < 1e-3,
                "rows={rows} r={r}: got={g} exp={exp}"
            );
        }
    }

    // QExperts slice for Q6_K also routes through q6k_f32_matvec4_simd_into and matches expert(1) rows 4..8
    let exp_w = build_q6k_fixture(12, 1);
    let experts = QExperts::new("test.exp_q6k", 14, &[3, 4, cols as u64], &exp_w).unwrap();
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    wasm_shim::reset_loads();
    let exp_out = experts.expert(1).unwrap().matvec(&x).unwrap();
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    assert_eq!(wasm_shim::load_count(), 112);
    for (local_r, &g) in exp_out.iter().enumerate() {
        let global_r = 4 + local_r;
        let deq = dequantize_q6_k(&exp_w[global_r * Q6K_SB_BYTES..(global_r + 1) * Q6K_SB_BYTES])
            .unwrap();
        let exp: f32 = deq.iter().zip(&x).map(|(&a, &b)| a * b).sum();
        assert!(
            (g - exp).abs() < 1e-3,
            "expert(1) row {local_r}: got={g} exp={exp}"
        );
    }

    // Fall-through dtypes (IQ4_NL=20, IQ4_XS=23) reach and pass the Q6K guard without hitting q6k simd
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

    // Direct entry validator pins on q6k_f32_matvec4_simd_into (short w, zero cols, zero rows, bad x/out)
    let mut o1 = [0.0f32; 1];
    assert!(q6k_f32_matvec4_simd_into(&[0u8; 209], &x, (cols, 1), &mut o1).is_err());
    assert!(q6k_f32_matvec4_simd_into(&[], &[], (0, 1), &mut o1).is_err());
    assert!(q6k_f32_matvec4_simd_into(&[], &x, (cols, 0), &mut []).is_err());
    assert!(
        q6k_f32_matvec4_simd_into(&[0u8; Q6K_SB_BYTES], &x[..255], (cols, 1), &mut o1).is_err()
    );
    assert!(q6k_f32_matvec4_simd_into(&[0u8; Q6K_SB_BYTES], &x, (cols, 1), &mut [0.0; 2]).is_err());
}
