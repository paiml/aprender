use super::*;
use crate::quantize::iq4_xs::{dequantize_iq4_xs, IQ4_XS_BLOCK_BYTES};

/// Software `wasm32::simd128` intrinsic shim so `imp::run`, `sb_scales`, `sub_dot`, and `dot16`
/// execute line-for-line on native host CI tests against `dequantize_iq4_xs`.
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

fn build_iq4xs_fixture(out_d: usize, nsb: usize) -> Vec<u8> {
    let mut w = Vec::with_capacity(out_d * nsb * IQ4_XS_BLOCK_BYTES);
    let ds: [u16; 4] = [0x3400, 0x3800, 0xB400, 0x3000]; // 0.25, 0.5, -0.25, 0.125
    for r in 0..out_d {
        for sb in 0..nsb {
            w.extend_from_slice(&ds[(r + sb) % 4].to_le_bytes());
            let sh: u16 = 0xB1E4u16.rotate_left(((r + sb) * 3) as u32);
            w.extend_from_slice(&sh.to_le_bytes());
            for s in 0..4 {
                w.push((((r * 3 + sb * 5 + s * 2) & 0x0F) | (((r * 7 + s * 3) & 0x0F) << 4)) as u8);
            }
            for j in 0..128 {
                let lo = ((r * 5 + sb * 3 + j) & 0x0F) as u8;
                let hi = ((r * 7 + sb * 11 + (127 - j)) & 0x0F) as u8;
                w.push(lo | (hi << 4));
            }
        }
    }
    w
}

fn make_acts(in_d: usize) -> Vec<f32> {
    (0..in_d)
        .map(|i| ((i % 19) as f32 - 9.0) * 0.03125)
        .collect()
}

#[test]
fn validate_iq4xs_matvec4_rejects_bad_shapes_overflow_and_entry_calls() {
    assert_eq!(validate_iq4xs_matvec4([136, 256, 1], 256, 1).unwrap(), 1);
    assert_eq!(validate_iq4xs_matvec4([1088, 512, 4], 512, 4).unwrap(), 2);
    assert!(validate_iq4xs_matvec4([0, 0, 4], 0, 4).is_err());
    assert!(validate_iq4xs_matvec4([136, 255, 1], 255, 1).is_err());
    assert!(validate_iq4xs_matvec4([136, 257, 1], 257, 1).is_err());
    assert!(validate_iq4xs_matvec4([0, 256, 0], 256, 0).is_err());
    assert!(validate_iq4xs_matvec4([135, 256, 1], 256, 1).is_err());
    assert!(validate_iq4xs_matvec4([137, 256, 1], 256, 1).is_err());
    assert!(validate_iq4xs_matvec4([136, 255, 1], 256, 1).is_err());
    assert!(validate_iq4xs_matvec4([136, 257, 1], 256, 1).is_err());
    assert!(validate_iq4xs_matvec4([136, 256, 0], 256, 1).is_err());
    assert!(validate_iq4xs_matvec4([136, 256, 2], 256, 1).is_err());
    // Pin 1st checked_mul (`out_d * nsb`) overflow
    let half = 1usize << (usize::BITS / 2);
    assert!(validate_iq4xs_matvec4([0, half * 256, half], half * 256, half).is_err());
    // Pin 2nd checked_mul (`* 136`) overflow
    let big136 = (usize::MAX / IQ4_XS_BLOCK_BYTES) + 1;
    let wrapped = big136.wrapping_mul(IQ4_XS_BLOCK_BYTES);
    assert!(validate_iq4xs_matvec4([wrapped, 256, big136], 256, big136).is_err());

    // Direct entry-call rejections through `iq4xs_f32_matvec4_into`
    let x256 = [1.0f32; 256];
    let mut o1 = [0.0f32; 1];
    assert!(matches!(
        iq4xs_f32_matvec4_into(&[0u8; 135], &x256, (256, 1), &mut o1),
        Err(RealizarError::InvalidShape { .. })
    ));
    assert!(matches!(
        iq4xs_f32_matvec4_into(&[], &[], (0, 1), &mut o1),
        Err(RealizarError::InvalidShape { .. })
    ));
    assert!(matches!(
        iq4xs_f32_matvec4_into(&[], &x256, (256, 0), &mut []),
        Err(RealizarError::InvalidShape { .. })
    ));
    assert!(matches!(
        iq4xs_f32_matvec4_into(&[0u8; 136], &x256[..255], (256, 1), &mut o1),
        Err(RealizarError::InvalidShape { .. })
    ));
    assert!(matches!(
        iq4xs_f32_matvec4_into(&[0u8; 136], &[1.0f32; 257], (256, 1), &mut o1),
        Err(RealizarError::InvalidShape { .. })
    ));
    assert!(matches!(
        iq4xs_f32_matvec4_into(&[0u8; 136], &x256, (256, 1), &mut [0.0f32; 2]),
        Err(RealizarError::InvalidShape { .. })
    ));
}

#[test]
fn iq4xs_f32_matvec4_matches_dequant_across_dims_and_exact_loads() {
    for &nsb in &[1usize, 2] {
        let in_d = nsb * IQ4_XS_BLOCK_ELEMS;
        let acts = make_acts(in_d);
        let rb = nsb * IQ4_XS_BLOCK_BYTES;
        for &out_d in &[1usize, 2, 3, 4, 5, 6, 7, 8, 10] {
            let w = build_iq4xs_fixture(out_d, nsb);
            let mut got = vec![f32::NAN; out_d];
            #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
            wasm_shim::reset_loads();
            iq4xs_f32_matvec4_into(&w, &acts, (in_d, out_d), &mut got).unwrap();
            #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
            {
                let expect = 1 + nsb * (96 * (out_d / 4) + 72 * (out_d % 4));
                assert_eq!(wasm_shim::load_count(), expect);
            }
            for (r, &g) in got.iter().enumerate() {
                let deq = dequantize_iq4_xs(&w[r * rb..(r + 1) * rb]).unwrap();
                let exp: f32 = deq.iter().zip(&acts).map(|(&a, &b)| a * b).sum();
                let tol = 1e-5 * (1.0 + exp.abs());
                assert!(
                    (g - exp).abs() <= tol,
                    "nsb={nsb} out_d={out_d} r={r}: got={g} exp={exp} tol={tol}"
                );
            }
        }
    }
}

#[test]
fn literal_iq4xs_oracle_exercises_scales_l_scales_h_and_all_16_kvalues() {
    // Independent hand-computed oracle (does NOT call dequantize_iq4_xs):
    // scales_l = [0x21, 0x43, 0x65, 0x87] -> lo nibbles [1,2,3,4,5,6,7,8]
    // Asymmetric scales_h = 0x1BE4 (lo=0xE4 != hi=0x1B) -> 2-bit hi fields [0,1,2,3,3,2,1,0]
    // ls = [1,18,35,52,53,38,23,8] -> (ls-32) = [-31,-14,3,20,21,6,-9,-24].
    // Sub-block ib has distinct act scale (ib+1), so unscaled dot = (ib+1)*9868 (kills swapped ib & ib%4):
    // sum_{ib=0..7} (ls[ib]-32)*(ib+1) = -31 - 28 + 9 + 80 + 105 + 36 - 63 - 192 = -84.
    // d = 0.25 (0x3400) -> 0.25 * (-84) * 9868 = -207228.0;
    // d = -0.5 (0xB800) -> -0.5 * (-84) * 9868 = +414456.0.
    let sb_lit = |d_bits: u16| -> [u8; IQ4_XS_BLOCK_BYTES] {
        let mut b = [0u8; IQ4_XS_BLOCK_BYTES];
        b[0..2].copy_from_slice(&d_bits.to_le_bytes());
        b[2..4].copy_from_slice(&0x1BE4u16.to_le_bytes());
        b[4..8].copy_from_slice(&[0x21, 0x43, 0x65, 0x87]);
        for ib in 0..8 {
            for j in 0..16 {
                b[8 + 16 * ib + j] = (j as u8) | (((15 - j) as u8) << 4);
            }
        }
        b
    };
    let mut w = Vec::with_capacity(5 * IQ4_XS_BLOCK_BYTES);
    for &db in &[0x3400u16, 0xB800, 0x3400, 0xB800, 0x3400] {
        w.extend_from_slice(&sb_lit(db));
    }
    let mut x = [0.0f32; 256];
    for ib in 0..8 {
        let s = (ib + 1) as f32;
        for j in 0..16 {
            x[32 * ib + j] = ((j + 1) as f32) * s;
            x[32 * ib + 16 + j] = -((j + 1) as f32) * s;
        }
    }
    let mut out = [f32::NAN; 5];
    iq4xs_f32_matvec4_into(&w, &x, (256, 5), &mut out).unwrap();
    assert_eq!(out, [-207228.0, 414456.0, -207228.0, 414456.0, -207228.0]);
}

#[test]
fn qmat_matvec_routes_iq4_xs_and_skips_other_dtypes() {
    use crate::qwen4_qmat::{QExperts, QMat};

    let cols = IQ4_XS_BLOCK_ELEMS;
    let x = make_acts(cols);
    for &rows in &[1usize, 2, 3, 4, 5, 6, 8] {
        let w = build_iq4xs_fixture(rows, 1);
        let qm = QMat::new("test.iq4xs", 23, &[rows as u64, cols as u64], &w).unwrap();
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        wasm_shim::reset_loads();
        let got = qm.matvec(&x).unwrap();
        #[cfg(not(any(
            target_arch = "aarch64",
            all(target_arch = "wasm32", target_feature = "simd128")
        )))]
        assert_eq!(
            wasm_shim::load_count(),
            1 + (96 * (rows / 4) + 72 * (rows % 4))
        );
        for (r, &g) in got.iter().enumerate() {
            let deq = dequantize_iq4_xs(&w[r * IQ4_XS_BLOCK_BYTES..(r + 1) * IQ4_XS_BLOCK_BYTES])
                .unwrap();
            let exp: f32 = deq.iter().zip(&x).map(|(&a, &b)| a * b).sum();
            let tol = 1e-5 * (1.0 + exp.abs());
            assert!(
                (g - exp).abs() <= tol,
                "rows={rows} r={r}: got={g} exp={exp}"
            );
        }
    }

    // QExperts slice for IQ4_XS routes through iq4xs_f32_matvec4_into and matches expert(1) rows 4..8
    let exp_w = build_iq4xs_fixture(12, 1);
    let experts = QExperts::new("test.exp_iq4xs", 23, &[3, 4, cols as u64], &exp_w).unwrap();
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    wasm_shim::reset_loads();
    let exp_out = experts.expert(1).unwrap().matvec(&x).unwrap();
    #[cfg(not(any(
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    assert_eq!(wasm_shim::load_count(), 97);
    for (local_r, &g) in exp_out.iter().enumerate() {
        let global_r = 4 + local_r;
        let deq = dequantize_iq4_xs(
            &exp_w[global_r * IQ4_XS_BLOCK_BYTES..(global_r + 1) * IQ4_XS_BLOCK_BYTES],
        )
        .unwrap();
        let exp: f32 = deq.iter().zip(&x).map(|(&a, &b)| a * b).sum();
        let tol = 1e-5 * (1.0 + exp.abs());
        assert!(
            (g - exp).abs() <= tol,
            "expert(1) row {local_r}: got={g} exp={exp}"
        );
    }

    // Non-IQ4_XS dtypes: Q4_K (qtype=12, bypasses matvec_wasm completely) and IQ4_NL (qtype=20,
    // routes to its own separate module shim) must leave THIS module's LOAD_COUNT == 0
    let mut raw_q4k = vec![0u8; 4 * 144];
    for r in 0..4 {
        let b = r * 144;
        raw_q4k[b..b + 2].copy_from_slice(&0x3C00u16.to_le_bytes()); // d = 1.0
        raw_q4k[b + 4..b + 8].fill(1);
        raw_q4k[b + 16..b + 144].fill(0x55);
    }
    let qm_q4k = QMat::new("test.q4k", 12, &[4, 256], &raw_q4k).unwrap();
    let ones = vec![1.0f32; 256];
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    wasm_shim::reset_loads();
    let got_q4k = qm_q4k.matvec(&ones).unwrap();
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    assert_eq!(wasm_shim::load_count(), 0);
    assert!(got_q4k.iter().all(|v| v.abs() > 1.0));

    let mut raw_nl = vec![0u8; 4 * 8 * 18];
    for b in 0..32 {
        raw_nl[b * 18..b * 18 + 2].copy_from_slice(&0x3800u16.to_le_bytes());
        raw_nl[b * 18 + 2..b * 18 + 18].fill(0xF0);
    }
    let qm_nl = QMat::new("test.iq4nl", 20, &[4, 256], &raw_nl).unwrap();
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    wasm_shim::reset_loads();
    let got_nl = qm_nl.matvec(&x).unwrap();
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    assert_eq!(wasm_shim::load_count(), 0);
    assert!(got_nl.iter().all(|v| v.abs() > 1.0));
}
