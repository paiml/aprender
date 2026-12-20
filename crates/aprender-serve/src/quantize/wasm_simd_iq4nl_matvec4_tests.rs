use super::*;
use crate::quantize::iq4_nl::{dequantize_iq4_nl, IQ4_NL_BLOCK_BYTES};

/// Software `wasm32::simd128` intrinsic shim so `imp::run`, `blk_dot`, and `dot16`
/// execute line-for-line on native host CI tests against `dequantize_iq4_nl`.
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
    pub(crate) fn u8x16_shr(a: v128, s: u32) -> v128 {
        v128(core::array::from_fn(|i| a.0[i] >> (s & 7)))
    }
    pub(crate) fn i8x16_swizzle(a: v128, s: v128) -> v128 {
        v128(core::array::from_fn(|i| {
            let idx = s.0[i] as usize;
            if idx < 16 {
                a.0[idx]
            } else {
                0
            }
        }))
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
        pack_i16x8(core::array::from_fn(|i| (a.0[i] as i8) as i16))
    }
    pub(crate) fn i16x8_extend_high_i8x16(a: v128) -> v128 {
        pack_i16x8(core::array::from_fn(|i| (a.0[i + 8] as i8) as i16))
    }
    pub(crate) fn i32x4_extend_low_i16x8(a: v128) -> v128 {
        let s = unpack_i16x8(a);
        pack_i32x4(core::array::from_fn(|i| s[i] as i32))
    }
    pub(crate) fn i32x4_extend_high_i16x8(a: v128) -> v128 {
        let s = unpack_i16x8(a);
        pack_i32x4(core::array::from_fn(|i| s[i + 4] as i32))
    }
    pub(crate) fn f32x4_convert_i32x4(a: v128) -> v128 {
        pack_f32x4(unpack_i32x4(a).map(|x| x as f32))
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

fn build_iq4nl_fixture(out_d: usize, nb: usize) -> Vec<u8> {
    let mut w = Vec::with_capacity(out_d * nb * IQ4_NL_BLOCK_BYTES);
    let scales: [u16; 4] = [0x3800, 0x3C00, 0xB800, 0x3400]; // 0.5, 1.0, -0.5, 0.25
    for r in 0..out_d {
        for b in 0..nb {
            w.extend_from_slice(&scales[(r + b) % 4].to_le_bytes());
            for j in 0..16 {
                let lo = ((r * 5 + b * 3 + j) & 0x0F) as u8;
                let hi = ((r * 7 + b * 11 + (15 - j)) & 0x0F) as u8;
                w.push(lo | (hi << 4));
            }
        }
    }
    w
}

fn make_acts(in_d: usize) -> Vec<f32> {
    (0..in_d).map(|i| ((i % 19) as f32 - 9.0) * 0.125).collect()
}

#[test]
fn validate_iq4nl_matvec4_rejects_bad_shapes_overflow_and_entry_calls() {
    assert_eq!(validate_iq4nl_matvec4([18, 32, 1], 32, 1).unwrap(), 1);
    assert_eq!(validate_iq4nl_matvec4([144, 64, 4], 64, 4).unwrap(), 2);
    assert!(validate_iq4nl_matvec4([0, 0, 4], 0, 4).is_err());
    assert!(validate_iq4nl_matvec4([18, 31, 1], 31, 1).is_err());
    assert!(validate_iq4nl_matvec4([18, 33, 1], 33, 1).is_err());
    assert!(validate_iq4nl_matvec4([0, 32, 0], 32, 0).is_err());
    assert!(validate_iq4nl_matvec4([17, 32, 1], 32, 1).is_err());
    assert!(validate_iq4nl_matvec4([19, 32, 1], 32, 1).is_err());
    assert!(validate_iq4nl_matvec4([18, 31, 1], 32, 1).is_err());
    assert!(validate_iq4nl_matvec4([18, 33, 1], 32, 1).is_err());
    assert!(validate_iq4nl_matvec4([18, 32, 0], 32, 1).is_err());
    assert!(validate_iq4nl_matvec4([18, 32, 2], 32, 1).is_err());
    // Pin 1st checked_mul (`out_d * nb`) overflow
    let half = 1usize << (usize::BITS / 2);
    assert!(validate_iq4nl_matvec4([0, half * 32, half], half * 32, half).is_err());
    // Pin 2nd checked_mul (`* 18`) overflow
    let big18 = (usize::MAX / IQ4_NL_BLOCK_BYTES) + 1;
    let wrapped = big18.wrapping_mul(IQ4_NL_BLOCK_BYTES);
    assert!(validate_iq4nl_matvec4([wrapped, 32, big18], 32, big18).is_err());

    // Direct entry-call rejections through `iq4nl_f32_matvec4_into`
    let x32 = [1.0f32; 32];
    let mut o1 = [0.0f32; 1];
    assert!(matches!(
        iq4nl_f32_matvec4_into(&[0u8; 17], &x32, (32, 1), &mut o1),
        Err(RealizarError::InvalidShape { .. })
    ));
    assert!(matches!(
        iq4nl_f32_matvec4_into(&[], &[], (0, 1), &mut o1),
        Err(RealizarError::InvalidShape { .. })
    ));
    assert!(matches!(
        iq4nl_f32_matvec4_into(&[], &x32, (32, 0), &mut []),
        Err(RealizarError::InvalidShape { .. })
    ));
    assert!(matches!(
        iq4nl_f32_matvec4_into(&[0u8; 18], &x32[..31], (32, 1), &mut o1),
        Err(RealizarError::InvalidShape { .. })
    ));
    assert!(matches!(
        iq4nl_f32_matvec4_into(&[0u8; 18], &[1.0f32; 33], (32, 1), &mut o1),
        Err(RealizarError::InvalidShape { .. })
    ));
    assert!(matches!(
        iq4nl_f32_matvec4_into(&[0u8; 18], &x32, (32, 1), &mut [0.0f32; 2]),
        Err(RealizarError::InvalidShape { .. })
    ));
}

#[test]
fn iq4nl_f32_matvec4_matches_dequant_across_dims_and_exact_loads() {
    for &nb in &[1usize, 2, 3] {
        let in_d = nb * IQ4_NL_BLOCK_ELEMS;
        let acts = make_acts(in_d);
        let rb = nb * IQ4_NL_BLOCK_BYTES;
        for &out_d in &[1usize, 2, 3, 4, 5, 6, 7, 8, 10] {
            let w = build_iq4nl_fixture(out_d, nb);
            let mut got = vec![f32::NAN; out_d];
            #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
            wasm_shim::reset_loads();
            iq4nl_f32_matvec4_into(&w, &acts, (in_d, out_d), &mut got).unwrap();
            #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
            {
                let expect = 1 + nb * (12 * (out_d / 4) + 9 * (out_d % 4));
                assert_eq!(wasm_shim::load_count(), expect);
            }
            for (r, &g) in got.iter().enumerate() {
                let deq = dequantize_iq4_nl(&w[r * rb..(r + 1) * rb]).unwrap();
                let exp: f32 = deq.iter().zip(&acts).map(|(&a, &b)| a * b).sum();
                assert!(
                    (g - exp).abs() < 1e-4,
                    "nb={nb} out_d={out_d} r={r}: got={g} exp={exp}"
                );
            }
        }
    }
}

#[test]
fn literal_iq4nl_oracle_exercises_all_16_kvalues_and_lane_order() {
    // Independent hand-computed oracle (does NOT call dequantize_iq4_nl):
    // Byte j in 0..16: low nibble = j (KVALUES_IQ4NL[0..16]), high nibble = 15 - j.
    // x[j] = +(j + 1) for j in 0..16, x[j + 16] = -(j + 1) for j in 0..16.
    // Low sum = sum_{j=0..15} KVALUES_IQ4NL[j]*(j+1) = 5668 - 1533 = 4135.
    // High sum = -sum_{k=0..15} KVALUES_IQ4NL[k]*(16-k) = -(17*(-94) - 4135) = 5733.
    // Unscaled sum = 9868; d=0.5 (0x3800) -> 4934.0; d=-0.25 (0xB400) -> -2467.0.
    let blk = |d_bits: u16| -> [u8; IQ4_NL_BLOCK_BYTES] {
        let mut b = [0u8; IQ4_NL_BLOCK_BYTES];
        b[0..2].copy_from_slice(&d_bits.to_le_bytes());
        for j in 0..16 {
            b[2 + j] = (j as u8) | (((15 - j) as u8) << 4);
        }
        b
    };
    let mut w = Vec::with_capacity(5 * IQ4_NL_BLOCK_BYTES);
    let d_seq = [0x3800u16, 0xB400, 0x3800, 0xB400, 0x3800];
    for &db in &d_seq {
        w.extend_from_slice(&blk(db));
    }
    let mut x = [0.0f32; 32];
    for j in 0..16 {
        x[j] = (j + 1) as f32;
        x[j + 16] = -((j + 1) as f32);
    }
    let mut out = [f32::NAN; 5];
    iq4nl_f32_matvec4_into(&w, &x, (32, 5), &mut out).unwrap();
    assert_eq!(out, [4934.0, -2467.0, 4934.0, -2467.0, 4934.0]);
}

#[test]
fn qmat_matvec_routes_iq4_nl_and_skips_iq4_xs() {
    use crate::qwen4_qmat::{QExperts, QMat};

    let cols = 64usize;
    let nb = cols / IQ4_NL_BLOCK_ELEMS;
    let rb = nb * IQ4_NL_BLOCK_BYTES;
    let x = make_acts(cols);
    for &rows in &[1usize, 2, 3, 4, 5, 6, 8] {
        let w = build_iq4nl_fixture(rows, nb);
        let qm = QMat::new("test.iq4nl", 20, &[rows as u64, cols as u64], &w).unwrap();
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        wasm_shim::reset_loads();
        let got = qm.matvec(&x).unwrap();
        #[cfg(not(any(
            target_arch = "aarch64",
            all(target_arch = "wasm32", target_feature = "simd128")
        )))]
        assert_eq!(
            wasm_shim::load_count(),
            1 + nb * (12 * (rows / 4) + 9 * (rows % 4))
        );
        for (r, &g) in got.iter().enumerate() {
            let deq = dequantize_iq4_nl(&w[r * rb..(r + 1) * rb]).unwrap();
            let exp: f32 = deq.iter().zip(&x).map(|(&a, &b)| a * b).sum();
            assert!(
                (g - exp).abs() < 1e-4,
                "rows={rows} r={r}: got={g} exp={exp}"
            );
        }
    }

    // QExperts slice for IQ4_NL routes through iq4nl_f32_matvec4_into and matches expert(1) rows 4..8
    let exp_w = build_iq4nl_fixture(12, nb);
    let experts = QExperts::new("test.exp_iq4nl", 20, &[3, 4, cols as u64], &exp_w).unwrap();
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    wasm_shim::reset_loads();
    let exp_out = experts.expert(1).unwrap().matvec(&x).unwrap();
    #[cfg(not(any(
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    assert_eq!(wasm_shim::load_count(), 1 + nb * 12);
    for (local_r, &g) in exp_out.iter().enumerate() {
        let global_r = 4 + local_r;
        let deq = dequantize_iq4_nl(&exp_w[global_r * rb..(global_r + 1) * rb]).unwrap();
        let exp: f32 = deq.iter().zip(&x).map(|(&a, &b)| a * b).sum();
        assert!(
            (g - exp).abs() < 1e-4,
            "expert(1) row {local_r}: got={g} exp={exp}"
        );
    }

    // Fall-through dtype IQ4_XS (qtype=23, 136 bytes per 256 elems) with nonzero weights
    // reaches & passes Iq4Nl guard, exercising the scalar path with non-trivial output
    let x256 = make_acts(256);
    let mut raw_xs = vec![0u8; 4 * 136];
    for r in 0..4 {
        let base = r * 136;
        raw_xs[base..base + 2].copy_from_slice(&0x3800u16.to_le_bytes()); // d = 0.5
        for (i, slot) in raw_xs[base + 2..base + 136].iter_mut().enumerate() {
            *slot = ((r * 17 + i * 13 + 5) & 0xFF) as u8;
        }
    }
    let qm_xs = QMat::new("test.iq4xs", 23, &[4, 256], &raw_xs).unwrap();
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    wasm_shim::reset_loads();
    let got_xs = qm_xs.matvec(&x256).unwrap();
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    assert_eq!(wasm_shim::load_count(), 0);
    for (r, &g) in got_xs.iter().enumerate() {
        let deq = crate::quantize::dequantize_iq4_xs(&raw_xs[r * 136..(r + 1) * 136]).unwrap();
        let exp: f32 = deq.iter().zip(&x256).map(|(&a, &b)| a * b).sum();
        assert!(exp.abs() > 1.0, "IQ4_XS row {r} oracle must be nonzero");
        assert!((g - exp).abs() < 1e-3, "IQ4_XS row {r}: got={g} exp={exp}");
    }
}
