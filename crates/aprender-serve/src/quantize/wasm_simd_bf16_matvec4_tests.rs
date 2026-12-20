use super::*;
use crate::inference::simd_bf16_to_f32;

/// Software `wasm32::simd128` intrinsic shim so `imp::run` and `dot8` execute
/// line-for-line on native host CI tests against independent `simd_bf16_to_f32`.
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
        let mut b = [0u8; 16];
        for i in 0..4 {
            b[i * 4..i * 4 + 4].copy_from_slice(&vals[i].to_le_bytes());
        }
        v128(b)
    }
    fn unpack_f32x4(v: v128) -> [f32; 4] {
        core::array::from_fn(|i| f32::from_le_bytes(v.0[i * 4..i * 4 + 4].try_into().unwrap()))
    }
    pub(crate) fn u32x4_extend_low_u16x8(a: v128) -> v128 {
        pack_u32x4(core::array::from_fn(|i| {
            u32::from(u16::from_le_bytes([a.0[i * 2], a.0[i * 2 + 1]]))
        }))
    }
    pub(crate) fn u32x4_extend_high_u16x8(a: v128) -> v128 {
        pack_u32x4(core::array::from_fn(|i| {
            u32::from(u16::from_le_bytes([a.0[(i + 4) * 2], a.0[(i + 4) * 2 + 1]]))
        }))
    }
    pub(crate) fn i32x4_shl(a: v128, s: u32) -> v128 {
        let u = unpack_u32x4(a);
        pack_u32x4(core::array::from_fn(|i| u[i].wrapping_shl(s & 31)))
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

fn f32_to_bf16_le(v: f32) -> [u8; 2] {
    ((v.to_bits() >> 16) as u16).to_le_bytes()
}

#[test]
fn validate_bf16_matvec4_accepts_valid_and_rejects_all_bad_shapes() {
    validate_bf16_matvec4([2, 1, 1], 1, 1).expect("ok");
    validate_bf16_matvec4([5 * 19 * 2, 19, 5], 19, 5).expect("ok");
    // Zero dims
    assert!(validate_bf16_matvec4([0, 0, 1], 0, 1).is_err());
    assert!(validate_bf16_matvec4([0, 8, 0], 8, 0).is_err());
    // Shorter and longer w, act, out
    assert!(validate_bf16_matvec4([15, 8, 1], 8, 1).is_err());
    assert!(validate_bf16_matvec4([17, 8, 1], 8, 1).is_err());
    assert!(validate_bf16_matvec4([16, 7, 1], 8, 1).is_err());
    assert!(validate_bf16_matvec4([16, 9, 1], 8, 1).is_err());
    assert!(validate_bf16_matvec4([32, 8, 1], 8, 2).is_err());
    assert!(validate_bf16_matvec4([32, 8, 3], 8, 2).is_err());
    // Overflow checks killing checked_mul -> wrapping_mul on BOTH multiplications
    let big_out = 1usize << (usize::BITS - 1);
    assert!(validate_bf16_matvec4([0, 1, big_out], 1, big_out).is_err());
    let big2 = (1usize << (usize::BITS - 1)) + 3;
    assert!(validate_bf16_matvec4([big2.wrapping_mul(2), 1, big2], 1, big2).is_err());
    let half = 1usize << (usize::BITS / 2);
    assert!(validate_bf16_matvec4([0, half, half], half, half).is_err());
}

fn build_bf16_fixture(out_d: usize, in_d: usize) -> Vec<u8> {
    let mut w = Vec::with_capacity(out_d * in_d * 2);
    for r in 0..out_d {
        for c in 0..in_d {
            let v = (((r * 29 + c * 17) % 97) as f32 - 48.0) * 0.0625;
            w.extend_from_slice(&f32_to_bf16_le(v));
        }
    }
    w
}

fn assert_bf16_matvec4_matches(in_d: usize, out_d: usize) {
    let rb = in_d * 2;
    let w = build_bf16_fixture(out_d, in_d);
    let act: Vec<f32> = (0..in_d)
        .map(|i| (((i * 23 + 7) % 101) as f32 - 50.0) * 0.03125)
        .collect();
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    wasm_shim::reset_loads();
    let mut out = vec![1234.5f32; out_d];
    bf16_f32_matvec4_into(&w, &act, (in_d, out_d), &mut out).expect("ok");
    // Exact v128_load count: 4-row x 8-col does (2 act + 4 bf16) = 6; tail row does (2 + 1) = 3.
    // Kills `od & !3 -> 0 / !7 / !1` AND `id & !7 -> 0 / !15 / !3`.
    let n8 = in_d / 8;
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    assert_eq!(
        wasm_shim::load_count(),
        (out_d / 4) * n8 * 6 + (out_d % 4) * n8 * 3
    );

    for r in 0..out_d {
        let deq = simd_bf16_to_f32(&w[r * rb..(r + 1) * rb]);
        let expected: f32 = deq.iter().zip(&act).map(|(x, y)| x * y).sum();
        assert!(
            (out[r] - expected).abs() < 1e-4,
            "in_d={in_d} out_d={out_d} row {r}: got {}, expected {expected}",
            out[r]
        );
    }
}

#[test]
fn imp_simd_bf16_matvec4_executes_natively_and_matches_simd_bf16_to_f32() {
    // Covers 8-aligned (32), non-8-aligned with tail (19 = 2*8 + 3), and pure-tail (5 < 8),
    // across out_d in {1,2,3} (tail-only), {5,6,7} (1 block + tail), {8,10} (2 blocks + tail).
    for in_d in [32, 19, 5] {
        for out_d in [1, 2, 3, 5, 6, 7, 8, 10] {
            assert_bf16_matvec4_matches(in_d, out_d);
        }
    }
    let (in_d, out_d) = (19, 5);
    let w = build_bf16_fixture(out_d, in_d);
    let act = vec![0.25f32; in_d];
    let mut out = vec![0.0f32; out_d];
    assert!(bf16_f32_matvec4_into(&w, &act, (in_d, out_d + 1), &mut out).is_err());
    let mut short_out = vec![0.0f32; out_d - 1];
    assert!(bf16_f32_matvec4_into(&w, &act, (in_d, out_d), &mut short_out).is_err());
    let mut long_out = vec![0.0f32; out_d + 1];
    assert!(bf16_f32_matvec4_into(&w, &act, (in_d, out_d), &mut long_out).is_err());
}

fn build_literal_bf16_row(s: f32) -> Vec<u8> {
    let mut row = Vec::with_capacity(22);
    for (n, v) in [(4, 2.0 * s), (4, -1.0 * s), (3, 0.5 * s)] {
        for _ in 0..n {
            row.extend_from_slice(&f32_to_bf16_le(v));
        }
    }
    row
}

/// Hand-computed literal BF16 oracle (independent of `simd_bf16_to_f32`) with exact BF16 powers
/// of two and negative values across SIMD + scalar tail columns (`in_d = 11 = 8 + 3`) and
/// `out_d in {1, 2, 3, 5}`.
#[test]
fn literal_bf16_expected_values_with_simd_and_scalar_tail_cols() {
    // 11 cols per row: cols 0..4 = +2.0, cols 4..8 = -1.0, cols 8..11 = +0.5
    // multiplied by row scale s_r in [1.0, -2.0, 0.5, 4.0, -1.0]:
    // act = [1.0; 11] -> base sum = 4*2.0 + 4*(-1.0) + 3*0.5 = 5.5
    // Expected row r = s_r * 5.5: [5.5, -11.0, 2.75, 22.0, -5.5]
    let scales: [f32; 5] = [1.0, -2.0, 0.5, 4.0, -1.0];
    let expected_all: [f32; 5] = [5.5, -11.0, 2.75, 22.0, -5.5];
    let act = vec![1.0f32; 11];
    for out_d in [1usize, 2, 3, 5] {
        let w: Vec<u8> = scales[..out_d]
            .iter()
            .flat_map(|&s| build_literal_bf16_row(s))
            .collect();
        let mut out = vec![-999.0f32; out_d];
        bf16_f32_matvec4_into(&w, &act, (11, out_d), &mut out).expect("ok");
        for (r, (&got, &exp)) in out.iter().zip(&expected_all[..out_d]).enumerate() {
            assert!(
                (got - exp).abs() < 1e-6,
                "literal out_d={out_d} row {r}: got {got}, expected {exp}"
            );
        }
    }
}

#[test]
fn qmat_matvec_routes_bf16_through_simd128_and_skips_f32() {
    use crate::qwen4_qmat::QMat;
    let (in_d, out_d) = (19usize, 5usize);
    let w = build_bf16_fixture(out_d, in_d);
    let act: Vec<f32> = (0..in_d).map(|i| (i as f32) * 0.1 - 0.5).collect();
    let qmat = QMat::new("bf16_route", 30, &[out_d as u64, in_d as u64], &w).expect("bf16 qmat");
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    wasm_shim::reset_loads();
    let got = qmat.matvec(&act).expect("bf16 matvec");
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    assert_eq!(
        wasm_shim::load_count(),
        (out_d / 4) * (in_d / 8) * 6 + (out_d % 4) * (in_d / 8) * 3
    );
    let mut ref_out = vec![0.0f32; out_d];
    bf16_f32_matvec4_into(&w, &act, (in_d, out_d), &mut ref_out).expect("ref ok");
    assert_eq!(got, ref_out);

    let f32_bytes = vec![0u8; 4 * 8 * 4];
    let qf32 = QMat::new("f32_skip", 0, &[4, 8], &f32_bytes).expect("f32 qmat");
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    wasm_shim::reset_loads();
    let z = qf32.matvec(&[1.0f32; 8]).expect("f32 matvec");
    assert_eq!(z, vec![0.0f32; 4]);
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    assert_eq!(wasm_shim::load_count(), 0);
}
