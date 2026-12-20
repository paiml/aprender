use super::*;

/// Software `wasm32::simd128` intrinsic shim so `imp::run`, `dot8_f16`, and `f16x4`
/// execute line-for-line on native host CI tests against `dequantize_f16`.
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

    fn pack_u32x4(vals: [u32; 4]) -> v128 {
        let mut b = [0u8; 16];
        for i in 0..4 {
            b[i * 4..i * 4 + 4].copy_from_slice(&vals[i].to_le_bytes());
        }
        v128(b)
    }
    fn unpack_u32x4(v: v128) -> [u32; 4] {
        core::array::from_fn(|i| u32::from_le_bytes(v.0[i * 4..i * 4 + 4].try_into().unwrap()))
    }
    fn pack_f32x4(vals: [f32; 4]) -> v128 {
        pack_u32x4(vals.map(f32::to_bits))
    }
    fn unpack_f32x4(v: v128) -> [f32; 4] {
        unpack_u32x4(v).map(f32::from_bits)
    }
    pub(crate) fn f32x4(a: f32, b: f32, c: f32, d: f32) -> v128 {
        pack_f32x4([a, b, c, d])
    }
    pub(crate) fn f32x4_splat(v: f32) -> v128 {
        pack_f32x4([v; 4])
    }
    pub(crate) fn u32x4_splat(v: u32) -> v128 {
        pack_u32x4([v; 4])
    }
    pub(crate) unsafe fn v128_load(p: *const v128) -> v128 {
        LOAD_COUNT.with(|c| c.set(c.get() + 1));
        let mut b = [0u8; 16];
        // SAFETY: Caller guarantees 16 readable bytes at `p` (unaligned allowed in wasm32).
        unsafe { core::ptr::copy_nonoverlapping(p.cast::<u8>(), b.as_mut_ptr(), 16) };
        v128(b)
    }
    pub(crate) fn u32x4_extend_low_u16x8(v: v128) -> v128 {
        pack_u32x4(core::array::from_fn(|i| {
            u16::from_le_bytes([v.0[i * 2], v.0[i * 2 + 1]]) as u32
        }))
    }
    pub(crate) fn u32x4_extend_high_u16x8(v: v128) -> v128 {
        pack_u32x4(core::array::from_fn(|i| {
            u16::from_le_bytes([v.0[(i + 4) * 2], v.0[(i + 4) * 2 + 1]]) as u32
        }))
    }
    pub(crate) fn u32x4_shr(a: v128, s: u32) -> v128 {
        pack_u32x4(unpack_u32x4(a).map(|x| x >> (s & 31)))
    }
    pub(crate) fn u32x4_shl(a: v128, s: u32) -> v128 {
        pack_u32x4(unpack_u32x4(a).map(|x| x << (s & 31)))
    }
    pub(crate) fn u32x4_add(a: v128, b: v128) -> v128 {
        let (x, y) = (unpack_u32x4(a), unpack_u32x4(b));
        pack_u32x4(core::array::from_fn(|i| x[i].wrapping_add(y[i])))
    }
    pub(crate) fn u32x4_eq(a: v128, b: v128) -> v128 {
        let (x, y) = (unpack_u32x4(a), unpack_u32x4(b));
        pack_u32x4(core::array::from_fn(|i| {
            if x[i] == y[i] {
                u32::MAX
            } else {
                0
            }
        }))
    }
    pub(crate) fn u32x4_extract_lane<const LANE: usize>(a: v128) -> u32 {
        unpack_u32x4(a)[LANE]
    }
    pub(crate) fn v128_and(a: v128, b: v128) -> v128 {
        v128(core::array::from_fn(|i| a.0[i] & b.0[i]))
    }
    pub(crate) fn v128_or(a: v128, b: v128) -> v128 {
        v128(core::array::from_fn(|i| a.0[i] | b.0[i]))
    }
    pub(crate) fn v128_not(a: v128) -> v128 {
        v128(a.0.map(|x| !x))
    }
    pub(crate) fn v128_any_true(a: v128) -> bool {
        a.0.iter().any(|&x| x != 0)
    }
    pub(crate) fn v128_bitselect(a: v128, b: v128, c: v128) -> v128 {
        v128(core::array::from_fn(|i| {
            (a.0[i] & c.0[i]) | (b.0[i] & !c.0[i])
        }))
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

fn make_f16_matrix(out_d: usize, in_d: usize) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(out_d * in_d * 2);
    for r in 0..out_d {
        for c in 0..in_d {
            let v = if (r + c) % 13 == 0 {
                0.0f32
            } else {
                (((r * 17 + c * 7) % 31) as f32 - 15.0) * 0.25
            };
            bytes.extend_from_slice(&half::f16::from_f32(v).to_le_bytes());
        }
    }
    bytes
}

fn make_acts(in_d: usize) -> Vec<f32> {
    (0..in_d).map(|i| ((i % 19) as f32 - 9.0) * 0.125).collect()
}

fn scalar_ref_f16(w: &[u8], x: &[f32], in_d: usize, out_d: usize) -> Vec<f32> {
    let rb = in_d * 2;
    (0..out_d)
        .map(|r| {
            let row = crate::quantize::dequantize_f16(&w[r * rb..(r + 1) * rb]).unwrap();
            row.iter().zip(x.iter()).map(|(a, b)| a * b).sum()
        })
        .collect()
}

#[test]
fn validate_f16_matvec4_rejects_bad_shapes_and_overflow() {
    assert!(validate_f16_matvec4([64, 8, 4], 8, 4).is_ok());
    assert!(validate_f16_matvec4([8, 1, 4], 1, 4).is_ok());
    assert!(validate_f16_matvec4([2, 1, 1], 1, 1).is_ok());
    assert!(validate_f16_matvec4([0, 0, 4], 0, 4).is_err());
    assert!(validate_f16_matvec4([0, 8, 0], 8, 0).is_err());
    assert!(validate_f16_matvec4([62, 8, 4], 8, 4).is_err());
    assert!(validate_f16_matvec4([66, 8, 4], 8, 4).is_err());
    assert!(validate_f16_matvec4([64, 7, 4], 8, 4).is_err());
    assert!(validate_f16_matvec4([64, 9, 4], 8, 4).is_err());
    assert!(validate_f16_matvec4([64, 8, 3], 8, 4).is_err());
    assert!(validate_f16_matvec4([64, 8, 5], 8, 4).is_err());
    // Pin 1st checked_mul (`out_d * in_d`) overflow against wrapping_mul.
    let half = 1usize << (usize::BITS / 2);
    assert!(validate_f16_matvec4([0, half, half], half, half).is_err());
    // Pin 2nd checked_mul (`* 2`) overflow against wrapping_mul.
    let big2 = (usize::MAX / 2) + 1;
    let wrapped = big2.wrapping_mul(2);
    assert!(validate_f16_matvec4([wrapped, 1, big2], 1, big2).is_err());

    // Pin that `f16_f32_matvec4_into` / `imp::run` itself enforces `validate_f16_matvec4`
    // before entering the unsafe raw-pointer loops.
    let x8 = [1.0f32; 8];
    let mut out2 = [0.0f32; 2];
    assert!(matches!(
        f16_f32_matvec4_into(&[0u8; 31], &x8, (8, 2), &mut out2),
        Err(RealizarError::InvalidShape { .. })
    ));
    let mut out1 = [0.0f32; 1];
    assert!(matches!(
        f16_f32_matvec4_into(&[0u8; 32], &x8, (8, 2), &mut out1),
        Err(RealizarError::InvalidShape { .. })
    ));
    assert!(matches!(
        f16_f32_matvec4_into(&[], &[], (0, 2), &mut out2),
        Err(RealizarError::InvalidShape { .. })
    ));
    assert!(matches!(
        f16_f32_matvec4_into(&[0u8; 32], &x8[..7], (8, 2), &mut out2),
        Err(RealizarError::InvalidShape { .. })
    ));
    let x9 = [1.0f32; 9];
    assert!(matches!(
        f16_f32_matvec4_into(&[0u8; 32], &x9, (8, 2), &mut out2),
        Err(RealizarError::InvalidShape { .. })
    ));
    let mut out3 = [0.0f32; 3];
    assert!(matches!(
        f16_f32_matvec4_into(&[0u8; 32], &x8, (8, 2), &mut out3),
        Err(RealizarError::InvalidShape { .. })
    ));
}

#[test]
fn f16_f32_matvec4_matches_dequant_across_dims_and_tails() {
    for &in_d in &[32usize, 24, 19, 11, 5, 1] {
        let acts = make_acts(in_d);
        for &out_d in &[1usize, 2, 3, 5, 6, 7, 8, 10] {
            let w = make_f16_matrix(out_d, in_d);
            let expected = scalar_ref_f16(&w, &acts, in_d, out_d);
            let mut got = vec![f32::NAN; out_d];
            #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
            wasm_shim::reset_loads();
            f16_f32_matvec4_into(&w, &acts, (in_d, out_d), &mut got).unwrap();
            #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
            {
                let chunks = in_d / 8;
                let expect_loads = chunks * (6 * (out_d / 4) + 3 * (out_d % 4));
                assert_eq!(wasm_shim::load_count(), expect_loads);
            }
            for r in 0..out_d {
                let diff = (got[r] - expected[r]).abs();
                assert!(
                    diff < 1e-4,
                    "in_d={in_d} out_d={out_d} r={r}: got={} exp={}",
                    got[r],
                    expected[r]
                );
            }
        }
    }
}

fn push_f16_row(buf: &mut Vec<u8>, bits: &[u16]) {
    for &h in bits {
        buf.extend_from_slice(&h.to_le_bytes());
    }
}

#[test]
fn literal_f16_oracle_covers_normal_zero_subnormal_inf_nan() {
    // 5 rows x 10 cols (1 full 4-row SIMD group + 1 remainder row, 8-col SIMD + 2-col tail).
    // Row 0: 1.0 (0x3C00) x 8 + 0.5 (0x3800) x 2 -> dot with all-1s = 9.0
    // Row 1: +0.0 (0x0000), -0.0 (0x8000), -2.0 (0xC000) x 6 + 0.0 x 2 -> dot = -12.0
    // Row 2: subnormal 0x0001 (2^-24) + 0x03FF (1023 * 2^-24) + zeros -> exact subnormal sum
    // Row 3: +Inf (0x7C00) + zeros -> +Inf
    // Row 4: NaN (0x7E00) + zeros -> NaN (tail row exercises f16x4 special path too)
    let mut w = Vec::with_capacity(5 * 10 * 2);
    push_f16_row(&mut w, &[0x3C00; 8]);
    push_f16_row(&mut w, &[0x3800, 0x3800]);
    push_f16_row(
        &mut w,
        &[
            0x0000, 0x8000, 0xC000, 0xC000, 0xC000, 0xC000, 0xC000, 0xC000, 0x0000, 0x8000,
        ],
    );
    push_f16_row(&mut w, &[0x0001, 0x03FF, 0, 0, 0, 0, 0, 0, 0x0001, 0]);
    push_f16_row(&mut w, &[0x7C00, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    push_f16_row(&mut w, &[0x7E00, 0, 0, 0, 0, 0, 0, 0, 0, 0]);

    let x = vec![1.0f32; 10];
    let mut out = vec![0.0f32; 5];
    f16_f32_matvec4_into(&w, &x, (10, 5), &mut out).unwrap();

    assert_eq!(out[0], 9.0);
    assert_eq!(out[1], -12.0);
    let expect_sub =
        half::f16::from_bits(0x0001).to_f32() * 2.0 + half::f16::from_bits(0x03FF).to_f32();
    assert!(
        (out[2] - expect_sub).abs() < 1e-10,
        "subnormal got={} exp={expect_sub}",
        out[2]
    );
    assert!(out[3].is_infinite() && out[3].is_sign_positive());
    assert!(out[4].is_nan());

    // Pin `v128_bitselect` zero-lane mask: all +0.0 and all -0.0 8-col SIMD chunks must yield 0.0
    // (deleting `v128_bitselect` returns `2^-12` = 2.44e-4 for +0.0 and `-2^-12` for -0.0).
    let x8 = [1.0f32; 8];
    let mut o1 = [f32::NAN; 1];
    let mut w_pos0 = Vec::with_capacity(16);
    push_f16_row(&mut w_pos0, &[0x0000; 8]);
    f16_f32_matvec4_into(&w_pos0, &x8, (8, 1), &mut o1).unwrap();
    assert_eq!(o1[0], 0.0);

    let mut w_neg0 = Vec::with_capacity(16);
    push_f16_row(&mut w_neg0, &[0x8000; 8]);
    f16_f32_matvec4_into(&w_neg0, &x8, (8, 1), &mut o1).unwrap();
    assert_eq!(o1[0], 0.0);

    // Non-dyadic F16 row (0x3555 ~= 0.33325195) pins rounding accuracy
    let mut w_nd = Vec::with_capacity(16);
    push_f16_row(&mut w_nd, &[0x3555; 8]);
    f16_f32_matvec4_into(&w_nd, &x8, (8, 1), &mut o1).unwrap();
    let expect_nd = half::f16::from_bits(0x3555).to_f32() * 8.0;
    assert!((o1[0] - expect_nd).abs() < 1e-6);
}

#[test]
fn qmat_matvec_routes_f16_and_skips_others() {
    use crate::qwen4_qmat::QMat;
    let (rows, cols) = (6usize, 32usize);
    let dims = [rows as u64, cols as u64];
    let w = make_f16_matrix(rows, cols);
    let x = make_acts(cols);
    let expected = scalar_ref_f16(&w, &x, cols, rows);
    // ggml type id 1 = F16
    let qm = QMat::new("test.f16", 1, &dims, &w).unwrap();
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    wasm_shim::reset_loads();
    let got = qm.matvec(&x).unwrap();
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    assert!(
        wasm_shim::load_count() > 0,
        "QMat::matvec must route F16 to wasm_simd_f16_matvec4"
    );
    for (r, (&g, &e)) in got.iter().zip(expected.iter()).enumerate() {
        assert!((g - e).abs() < 1e-4, "row {r}: got={g} exp={e}");
    }

    // Non-F16 dtypes (F32=0, Q8_0=8, BF16=30) must NOT route through F16 SIMD path
    for &(qtype, bytes_len) in &[
        (0u32, rows * cols * 4),
        (8, rows * 34),
        (30, rows * cols * 2),
    ] {
        let raw = vec![0u8; bytes_len];
        let qm_other = QMat::new("test.other", qtype, &dims, &raw).unwrap();
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        wasm_shim::reset_loads();
        let got_other = qm_other.matvec(&x).unwrap();
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        assert_eq!(
            wasm_shim::load_count(),
            0,
            "qtype={qtype} must not hit F16 matvec4"
        );
        assert_eq!(got_other.len(), rows);
    }
}
