use super::*;
use crate::quantize::dequant::dequantize_q4_0;

/// Software `wasm32::simd128` intrinsic shim so `imp::run`, `blk_dot`, and `dot16`
/// execute line-for-line on native host CI tests against independent `dequantize_q4_0`.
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
        v128(core::array::from_fn(|i| a.0[i].wrapping_shr(s & 7)))
    }
    pub(crate) fn i8x16_sub(a: v128, b: v128) -> v128 {
        v128(core::array::from_fn(|i| {
            (a.0[i] as i8).wrapping_sub(b.0[i] as i8) as u8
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
fn validate_q40_f32_matvec4_accepts_valid_and_rejects_all_bad_shapes() {
    assert_eq!(validate_q40_f32_matvec4([18, 32, 1], 32, 1).expect("ok"), 1);
    assert_eq!(
        validate_q40_f32_matvec4([5 * 4 * 18, 128, 5], 128, 5).expect("ok"),
        4
    );
    // Zero / unaligned dims (16 and 48 kill mutating BLOCK_SIZE 32 -> 16/8/4)
    assert!(validate_q40_f32_matvec4([0, 0, 1], 0, 1).is_err());
    assert!(validate_q40_f32_matvec4([0, 16, 1], 16, 1).is_err());
    assert!(validate_q40_f32_matvec4([18, 48, 1], 48, 1).is_err());
    assert!(validate_q40_f32_matvec4([18, 31, 1], 31, 1).is_err());
    assert!(validate_q40_f32_matvec4([18, 33, 1], 33, 1).is_err());
    assert!(validate_q40_f32_matvec4([0, 32, 0], 32, 0).is_err());
    // Shorter and longer w, act, out
    assert!(validate_q40_f32_matvec4([35, 64, 1], 64, 1).is_err());
    assert!(validate_q40_f32_matvec4([37, 64, 1], 64, 1).is_err());
    assert!(validate_q40_f32_matvec4([36, 32, 1], 64, 1).is_err());
    assert!(validate_q40_f32_matvec4([36, 96, 1], 64, 1).is_err());
    assert!(validate_q40_f32_matvec4([72, 64, 1], 64, 2).is_err());
    assert!(validate_q40_f32_matvec4([72, 64, 3], 64, 2).is_err());
    // Overflow checks killing checked_mul -> wrapping_mul on BOTH multiplications
    let big_out = 1usize << (usize::BITS - 4);
    assert!(
        validate_q40_f32_matvec4([big_out.wrapping_mul(18), 32, big_out], 32, big_out).is_err()
    );
    assert!(validate_q40_f32_matvec4([0, 32, big_out], 32, big_out).is_err());
    let half = 1usize << (usize::BITS / 2);
    assert!(validate_q40_f32_matvec4([0, half * 32, half], half * 32, half).is_err());
}

fn build_q40_fixture(out_d: usize, nb: usize) -> Vec<u8> {
    let mut w = vec![0u8; out_d * nb * Q40_BLK_BYTES];
    let f16s: [[u8; 2]; 5] = [
        [0x00, 0x3C], // 1.0
        [0x00, 0xB8], // -0.5
        [0x00, 0x34], // 0.25
        [0x00, 0x40], // 2.0
        [0x00, 0xBC], // -1.0
    ];
    for r in 0..out_d {
        for b in 0..nb {
            let o = (r * nb + b) * Q40_BLK_BYTES;
            let fd = f16s[(r + b) % 5];
            w[o] = fd[0];
            w[o + 1] = fd[1];
            for i in 0..16 {
                w[o + 2 + i] = ((r * 31 + b * 17 + i * 13) & 0xFF) as u8;
            }
        }
    }
    w
}

fn assert_q40_f32_matvec4_matches(in_d: usize, out_d: usize) {
    let nb = in_d / BLOCK_SIZE;
    let rb = nb * Q40_BLK_BYTES;
    let w = build_q40_fixture(out_d, nb);
    let act: Vec<f32> = (0..in_d)
        .map(|i| (((i * 23 + 7) % 101) as f32 - 50.0) * 0.03125)
        .collect();
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    wasm_shim::reset_loads();
    let mut out = vec![1234.5f32; out_d];
    q40_f32_matvec4_into(&w, &act, (in_d, out_d), &mut out).expect("ok");
    // Exact v128_load count: 4-row block does (8 act + 4*1 qb) = 12; tail row does (8 act + 1 qb) = 9.
    // Kills `od & !3 -> 0`, `od & !7`, and `od & !1`.
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    assert_eq!(
        wasm_shim::load_count(),
        (out_d / 4) * nb * 12 + (out_d % 4) * nb * 9
    );

    for r in 0..out_d {
        let deq = dequantize_q4_0(&w[r * rb..(r + 1) * rb]).expect("dequant ok");
        let expected: f32 = deq.iter().zip(&act).map(|(x, y)| x * y).sum();
        assert!(
            (out[r] - expected).abs() < 1e-3,
            "out_d={out_d} row {r}: got {}, expected {expected}",
            out[r]
        );
    }
}

#[test]
fn imp_simd_q40_f32_matvec4_executes_natively_and_matches_dequantize_q4_0() {
    for out_d in [1, 2, 3, 5, 6, 7, 8, 10] {
        assert_q40_f32_matvec4_matches(128, out_d);
    }
    let (in_d, out_d) = (128, 5);
    let w = build_q40_fixture(out_d, in_d / BLOCK_SIZE);
    let act = vec![0.25f32; in_d];
    let mut out_pub = vec![0.0f32; out_d];
    assert!(q40_f32_matvec4_into(&w, &act, (in_d, out_d + 1), &mut out_pub).is_err());
    let mut short_out = vec![0.0f32; out_d - 1];
    assert!(q40_f32_matvec4_into(&w, &act, (in_d, out_d), &mut short_out).is_err());
    let mut long_out = vec![0.0f32; out_d + 1];
    assert!(q40_f32_matvec4_into(&w, &act, (in_d, out_d), &mut long_out).is_err());
}

/// Hand-computed literal Q4_0 oracle (independent of `dequantize_q4_0`) with signed post-bias
/// nibbles (`nibble - 8`) and signed `f16` scales across `out_d in {1, 2, 3, 5}`.
#[test]
fn literal_q40_expected_values_with_signed_nibbles_and_scales() {
    // 2 blocks (64 elems, 36 bytes) per row:
    // Block 0: d = d_r, qs[0..16] = 0x3A -> lo=10 (+2), hi=3 (-5) -> sum_q = 16*2 + 16*(-5) = -48
    // Block 1: d = -0.5 (0xB800), qs[0..16] = 0xB2 -> lo=2 (-6), hi=11 (+3) -> sum_q = 16*(-6) + 16*3 = -48
    // act[0..64] = 1.0 -> row r = d_r * (-48.0) + (-0.5) * (-48.0) = -48.0 * d_r + 24.0:
    //   r=0 (d= 1.0): -24.0
    //   r=1 (d= 2.0): -72.0
    //   r=2 (d=-0.5):  48.0
    //   r=3 (d= 0.5):   0.0
    //   r=4 (d=-1.0):  72.0
    let d_f16: [[u8; 2]; 5] = [
        [0x00, 0x3C], //  1.0
        [0x00, 0x40], //  2.0
        [0x00, 0xB8], // -0.5
        [0x00, 0x38], //  0.5
        [0x00, 0xBC], // -1.0
    ];
    let expected_all: [f32; 5] = [-24.0, -72.0, 48.0, 0.0, 72.0];
    let act = vec![1.0f32; 64];
    for out_d in [1usize, 2, 3, 5] {
        let mut w = vec![0u8; out_d * 2 * Q40_BLK_BYTES];
        for r in 0..out_d {
            let b0 = r * 2 * Q40_BLK_BYTES;
            w[b0..b0 + 2].copy_from_slice(&d_f16[r]);
            w[b0 + 2..b0 + 18].fill(0x3A);
            let b1 = b0 + Q40_BLK_BYTES;
            w[b1..b1 + 2].copy_from_slice(&[0x00, 0xB8]); // -0.5
            w[b1 + 2..b1 + 18].fill(0xB2);
        }
        let mut out = vec![-999.0f32; out_d];
        q40_f32_matvec4_into(&w, &act, (64, out_d), &mut out).expect("ok");
        for r in 0..out_d {
            assert!(
                (out[r] - expected_all[r]).abs() < 1e-5,
                "literal out_d={out_d} row {r}: got {}, expected {}",
                out[r],
                expected_all[r]
            );
        }
    }
}

#[test]
fn wasm_matvec4_dispatch_routes_all_five_formats_and_rejects_bad_guards() {
    use crate::quantize::format_trait::Q4_0Fmt;
    use crate::quantize::generic_matvec::{
        select_wasm_kernel, wasm_matvec4_dispatch, WasmMatvec4Kernel,
    };

    // Positive + negative (sb, el) guard pins for ALL 5 QuantBlockFormat entries
    assert_eq!(
        select_wasm_kernel(Q40_BLK_BYTES, BLOCK_SIZE, (64, 4)),
        Some(WasmMatvec4Kernel::Q40)
    );
    assert_eq!(select_wasm_kernel(Q40_BLK_BYTES, 256, (256, 4)), None);
    assert_eq!(select_wasm_kernel(Q40_BLK_BYTES, BLOCK_SIZE, (0, 4)), None);
    assert_eq!(select_wasm_kernel(Q40_BLK_BYTES, BLOCK_SIZE, (64, 0)), None);
    assert_eq!(
        select_wasm_kernel(34, BLOCK_SIZE, (64, 4)),
        Some(WasmMatvec4Kernel::Q80)
    );
    assert_eq!(select_wasm_kernel(34, 256, (256, 4)), None);
    assert_eq!(
        select_wasm_kernel(144, 256, (256, 4)),
        Some(WasmMatvec4Kernel::Q4K)
    );
    assert_eq!(select_wasm_kernel(144, BLOCK_SIZE, (256, 4)), None);
    assert_eq!(
        select_wasm_kernel(176, 256, (256, 4)),
        Some(WasmMatvec4Kernel::Q5K)
    );
    assert_eq!(select_wasm_kernel(176, BLOCK_SIZE, (256, 4)), None);
    assert_eq!(
        select_wasm_kernel(210, 256, (256, 4)),
        Some(WasmMatvec4Kernel::Q6K)
    );
    assert_eq!(select_wasm_kernel(210, BLOCK_SIZE, (256, 4)), None);
    assert_eq!(select_wasm_kernel(999, BLOCK_SIZE, (64, 4)), None);
    assert_eq!(select_wasm_kernel(999, 256, (256, 4)), None);

    let (in_d, out_d) = (64, 4);
    let act: Vec<f32> = (0..in_d).map(|i| (i as f32) * 0.01 - 0.3).collect();
    let w40 = build_q40_fixture(out_d, 2);
    let mut out40 = vec![99.0f32; out_d];
    wasm_matvec4_dispatch::<Q4_0Fmt>(&w40, &act, (in_d, out_d), &mut out40)
        .expect("Q4_0 dispatched")
        .expect("Q4_0 ok");
    let mut ref40 = vec![0.0f32; out_d];
    q40_f32_matvec4_into(&w40, &act, (in_d, out_d), &mut ref40).expect("ref40 ok");
    assert_eq!(out40, ref40);
    assert!(wasm_matvec4_dispatch::<Q4_0Fmt>(&w40, &act, (0, out_d), &mut out40).is_none());
}
