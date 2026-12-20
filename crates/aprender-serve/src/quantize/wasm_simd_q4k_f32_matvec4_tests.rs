use super::*;
use crate::quantize::dequant::dequantize_q4_k;

/// Software `wasm32::simd128` intrinsic shim so `imp::matvec4`, `sb_step`, and `dot16`
/// execute line-for-line on native host CI tests against independent `dequantize_q4_k`.
#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
pub(super) mod wasm_shim {
    use core::sync::atomic::{AtomicUsize, Ordering};

    static LOAD_COUNT: AtomicUsize = AtomicUsize::new(0);

    pub(crate) fn reset_loads() {
        LOAD_COUNT.store(0, Ordering::Relaxed);
    }
    pub(crate) fn load_count() -> usize {
        LOAD_COUNT.load(Ordering::Relaxed)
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
        LOAD_COUNT.fetch_add(1, Ordering::Relaxed);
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
fn validate_q4k_f32_matvec4_accepts_valid_and_rejects_all_bad_shapes() {
    assert_eq!(
        validate_q4k_f32_matvec4([144, 256, 1], 256, 1).expect("ok"),
        1
    );
    assert_eq!(
        validate_q4k_f32_matvec4([5 * 2 * 144, 512, 5], 512, 5).expect("ok"),
        2
    );
    // Zero / unaligned dims (128 and 384 kill mutating QK_K 256 -> 128/64/32/16)
    assert!(validate_q4k_f32_matvec4([0, 0, 1], 0, 1).is_err());
    assert!(validate_q4k_f32_matvec4([0, 128, 1], 128, 1).is_err());
    assert!(validate_q4k_f32_matvec4([144, 384, 1], 384, 1).is_err());
    assert!(validate_q4k_f32_matvec4([144, 255, 1], 255, 1).is_err());
    assert!(validate_q4k_f32_matvec4([144, 257, 1], 257, 1).is_err());
    assert!(validate_q4k_f32_matvec4([0, 256, 0], 256, 0).is_err());
    // Shorter and longer w, act, out
    assert!(validate_q4k_f32_matvec4([287, 512, 1], 512, 1).is_err());
    assert!(validate_q4k_f32_matvec4([289, 512, 1], 512, 1).is_err());
    assert!(validate_q4k_f32_matvec4([288, 256, 1], 512, 1).is_err());
    assert!(validate_q4k_f32_matvec4([288, 768, 1], 512, 1).is_err());
    assert!(validate_q4k_f32_matvec4([576, 512, 1], 512, 2).is_err());
    assert!(validate_q4k_f32_matvec4([576, 512, 3], 512, 2).is_err());
    // Overflow checks killing checked_mul -> wrapping_mul on both multiplications
    let big_out = 1usize << (usize::BITS - 4);
    assert!(validate_q4k_f32_matvec4([0, 256, big_out], 256, big_out).is_err());
    let half = 1usize << (usize::BITS / 2);
    assert!(validate_q4k_f32_matvec4([0, half * 256, half], half * 256, half).is_err());
}

fn build_q4k_fixture(out_d: usize, nsb: usize) -> Vec<u8> {
    let mut w = vec![0u8; out_d * nsb * Q4K_SB_BYTES];
    let f16s: [[u8; 2]; 5] = [
        [0x00, 0x3C], // 1.0
        [0x00, 0xB8], // -0.5
        [0x00, 0x34], // 0.25
        [0x00, 0x40], // 2.0
        [0x00, 0xBC], // -1.0
    ];
    for r in 0..out_d {
        for sb in 0..nsb {
            let o = (r * nsb + sb) * Q4K_SB_BYTES;
            let (fd, fm) = (f16s[(r + sb) % 5], f16s[(r + sb + 2) % 5]);
            w[o] = fd[0];
            w[o + 1] = fd[1];
            w[o + 2] = fm[0];
            w[o + 3] = fm[1];
            for s in 0..12 {
                // Full 8-bit values so high bits (>> 6) for sub-blocks 4..7 are non-zero.
                w[o + 4 + s] = (((r * 29 + sb * 43 + s * 37) % 251) + 1) as u8;
            }
            for i in 0..128 {
                w[o + 16 + i] = ((r * 13 + sb * 7 + i * 5) & 0xFF) as u8;
            }
        }
    }
    w
}

fn assert_q4k_f32_matvec4_matches(in_d: usize, out_d: usize) {
    let nsb = in_d / QK_K;
    let rb = nsb * Q4K_SB_BYTES;
    let w = build_q4k_fixture(out_d, nsb);
    let act: Vec<f32> = (0..in_d)
        .map(|i| (((i * 23 + 7) % 101) as f32 - 50.0) * 0.03125)
        .collect();
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    wasm_shim::reset_loads();
    let mut out_simd = vec![1234.5f32; out_d];
    imp::run(&w, &act, (in_d, out_d), &mut out_simd).expect("simd ok");
    // Exact v128_load count per 4-row block per super-block: 4*(16 act + 8 ql) = 96.
    // Kills `od & !3 -> 0`, `od & !7`, and `od & !1`.
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    assert_eq!(wasm_shim::load_count(), (out_d / 4) * nsb * 96);

    let mut out_pub = vec![1234.5f32; out_d];
    q4k_f32_matvec4_into(&w, &act, (in_d, out_d), &mut out_pub).expect("pub ok");
    for r in 0..out_d {
        let deq = dequantize_q4_k(&w[r * rb..(r + 1) * rb]).expect("dequant ok");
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
fn imp_simd_q4k_f32_matvec4_executes_natively_and_matches_dequantize_q4_k() {
    // out_d in {1,2,3} (tail-only, 0 SIMD blocks), out_d=8 (2 full 4-row blocks, kills hoisted acc
    // reset), out_d=10 (2 blocks + 2 tail, kills od & !1 / !7 / 0), out_d=7,6,5 (1 block + tail).
    for out_d in [1, 2, 3, 5, 6, 7, 8, 10] {
        assert_q4k_f32_matvec4_matches(512, out_d);
    }
    let (in_d, out_d) = (512, 5);
    let w = build_q4k_fixture(out_d, in_d / QK_K);
    let act = vec![0.25f32; in_d];
    let mut out_pub = vec![0.0f32; out_d];
    assert!(q4k_f32_matvec4_into(&w, &act, (in_d, out_d + 1), &mut out_pub).is_err());
    assert!(imp::run(&w, &act, (in_d, out_d + 1), &mut out_pub).is_err());
    let mut short_out = vec![0.0f32; out_d - 1];
    assert!(q4k_f32_matvec4_into(&w, &act, (in_d, out_d), &mut short_out).is_err());
    let mut long_out = vec![0.0f32; out_d + 1];
    assert!(q4k_f32_matvec4_into(&w, &act, (in_d, out_d), &mut long_out).is_err());
}

/// Hand-computed literal Q4_K oracle (independent of `extract_scale_min`) with high-bit scales
/// (bits 6..7 set for sub-blocks 4..7) across tail-only (`out_d = 1, 2, 3`) and 4-row (`out_d = 5`).
#[test]
fn literal_q4k_expected_values_with_high_bit_scales_for_small_and_tiled_out_d() {
    // 1 super-block (256 elems, 144 bytes) per row:
    // d = 1.0 (0x3C00), dmin = 0.5 (0x3800)
    // scales[0..4] = [0xC1, 0xC2, 0xC3, 0xC4] -> blocks 0..3: sc = 1,2,3,4; high2 of sc[4..7] = 3 (48)
    // scales[4..8] = [0x41, 0x42, 0x43, 0x44] -> blocks 0..3: m  = 1,2,3,4; high2 of m[4..7]  = 1 (16)
    // scales[8..12] = [0x21, 0x22, 0x23, 0x24] -> blocks 4..7:
    //   sc = (1,2,3,4) | (3 << 4) = 49, 50, 51, 52
    //   m  = (2,2,2,2) | (1 << 4) = 18, 18, 18, 18
    // qs[0..128] = 0x31 -> low nibble (even blocks 0,2,4,6) = 1, high nibble (odd blocks 1,3,5,7) = 3.
    // act = all 1.0 -> each 32-elem sub-block contributes 32 * (d * sc * q - dmin * m):
    //   b0: 32*(1*1*1 - 0.5*1) =  16.0    b4: 32*(1*49*1 - 0.5*18) = 1280.0
    //   b1: 32*(1*2*3 - 0.5*2) = 160.0    b5: 32*(1*50*3 - 0.5*18) = 4512.0
    //   b2: 32*(1*3*1 - 0.5*3) =  48.0    b6: 32*(1*51*1 - 0.5*18) = 1344.0
    //   b3: 32*(1*4*3 - 0.5*4) = 320.0    b7: 32*(1*52*3 - 0.5*18) = 4704.0
    // Row scale multiplier for row r: d = (r+1) via f16 [1.0, 2.0, 3.0, 4.0, 0.5], dmin = 0.5.
    // Base sum_q = 32*(1+6+3+12+49+150+51+156) = 32*428 = 13696.0
    // Base sum_m = 32*(1+2+3+4+18+18+18+18)   = 32*82  = 2624.0; dmin * sum_m = 1312.0
    // Expected row r: d_r * 13696.0 - 1312.0:
    //   r=0 (d=1.0): 12384.0
    //   r=1 (d=2.0): 26080.0
    //   r=2 (d=3.0): 39776.0
    //   r=3 (d=4.0): 53472.0
    //   r=4 (d=0.5):  5536.0
    let d_f16: [[u8; 2]; 5] = [
        [0x00, 0x3C], // 1.0
        [0x00, 0x40], // 2.0
        [0x00, 0x42], // 3.0
        [0x00, 0x44], // 4.0
        [0x00, 0x38], // 0.5
    ];
    let expected_all: [f32; 5] = [12384.0, 26080.0, 39776.0, 53472.0, 5536.0];
    let act = vec![1.0f32; QK_K];
    for out_d in [1usize, 2, 3, 5] {
        let mut w = vec![0u8; out_d * Q4K_SB_BYTES];
        for r in 0..out_d {
            let o = r * Q4K_SB_BYTES;
            w[o..o + 2].copy_from_slice(&d_f16[r]);
            w[o + 2..o + 4].copy_from_slice(&[0x00, 0x38]); // dmin = 0.5
            w[o + 4..o + 16].copy_from_slice(&[
                0xC1, 0xC2, 0xC3, 0xC4, 0x41, 0x42, 0x43, 0x44, 0x21, 0x22, 0x23, 0x24,
            ]);
            w[o + 16..o + 144].fill(0x31);
        }
        let mut out_simd = vec![-1.0f32; out_d];
        imp::run(&w, &act, (QK_K, out_d), &mut out_simd).expect("imp::run ok");
        let mut out_pub = vec![-1.0f32; out_d];
        q4k_f32_matvec4_into(&w, &act, (QK_K, out_d), &mut out_pub).expect("pub ok");
        for r in 0..out_d {
            assert!(
                (out_simd[r] - expected_all[r]).abs() < 1e-4,
                "literal SIMD out_d={out_d} row {r}: got {}, expected {}",
                out_simd[r],
                expected_all[r]
            );
            assert!(
                (out_pub[r] - expected_all[r]).abs() < 1e-4,
                "literal pub out_d={out_d} row {r}: got {}, expected {}",
                out_pub[r],
                expected_all[r]
            );
        }
    }
}

#[test]
fn wasm_matvec4_dispatch_routes_q4k_and_rejects_unhandled_or_zero_dims() {
    use crate::quantize::format_trait::{Q4_0Fmt, Q4K};
    use crate::quantize::generic_matvec::{
        select_wasm_kernel, wasm_matvec4_dispatch, WasmMatvec4Kernel,
    };

    assert_eq!(
        select_wasm_kernel(Q4K_SB_BYTES, QK_K, (256, 4)),
        Some(WasmMatvec4Kernel::Q4K)
    );
    assert_eq!(select_wasm_kernel(Q4K_SB_BYTES, 32, (256, 4)), None);
    assert_eq!(select_wasm_kernel(Q4K_SB_BYTES, QK_K, (0, 4)), None);
    assert_eq!(select_wasm_kernel(Q4K_SB_BYTES, QK_K, (256, 0)), None);
    assert_eq!(select_wasm_kernel(18, 32, (256, 4)), None);
    assert_eq!(select_wasm_kernel(999, QK_K, (256, 4)), None);

    let (in_d, out_d) = (256, 4);
    let act: Vec<f32> = (0..in_d).map(|i| (i as f32) * 0.01 - 1.0).collect();
    let w4 = build_q4k_fixture(out_d, 1);
    let mut out4 = vec![99.0f32; out_d];
    wasm_matvec4_dispatch::<Q4K>(&w4, &act, (in_d, out_d), &mut out4)
        .expect("Q4K dispatched")
        .expect("Q4K ok");
    let mut ref4 = vec![0.0f32; out_d];
    q4k_f32_matvec4_into(&w4, &act, (in_d, out_d), &mut ref4).expect("ref4 ok");
    assert_eq!(out4, ref4);

    let w40 = vec![0u8; out_d * 8 * 18];
    let mut out40 = vec![99.0f32; out_d];
    assert!(wasm_matvec4_dispatch::<Q4_0Fmt>(&w40, &act, (in_d, out_d), &mut out40).is_none());
}
