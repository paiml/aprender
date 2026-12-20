use super::*;
use crate::quantize::dequant::dequantize_q8_0;

/// Software `wasm32::simd128` intrinsic shim so `imp::run`, `blk_dot`, and `dot16`
/// execute line-for-line on native host CI tests against independent `dequantize_q8_0`.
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

    pub(crate) unsafe fn v128_load(p: *const v128) -> v128 {
        LOAD_COUNT.with(|c| c.set(c.get() + 1));
        let mut b = [0u8; 16];
        // SAFETY: Caller guarantees 16 readable bytes at `p` (unaligned allowed in wasm32).
        unsafe { core::ptr::copy_nonoverlapping(p.cast::<u8>(), b.as_mut_ptr(), 16) };
        v128(b)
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
fn validate_q80_f32_matvec4_accepts_valid_and_rejects_all_bad_shapes() {
    assert_eq!(validate_q80_f32_matvec4([34, 32, 1], 32, 1).expect("ok"), 1);
    assert_eq!(
        validate_q80_f32_matvec4([5 * 4 * 34, 128, 5], 128, 5).expect("ok"),
        4
    );
    // Zero / unaligned dims (16 and 48 kill mutating BLOCK_SIZE 32 -> 16/8/4)
    assert!(validate_q80_f32_matvec4([0, 0, 1], 0, 1).is_err());
    assert!(validate_q80_f32_matvec4([0, 16, 1], 16, 1).is_err());
    assert!(validate_q80_f32_matvec4([34, 48, 1], 48, 1).is_err());
    assert!(validate_q80_f32_matvec4([34, 31, 1], 31, 1).is_err());
    assert!(validate_q80_f32_matvec4([34, 33, 1], 33, 1).is_err());
    assert!(validate_q80_f32_matvec4([0, 32, 0], 32, 0).is_err());
    // Shorter and longer w, act, out
    assert!(validate_q80_f32_matvec4([67, 64, 1], 64, 1).is_err());
    assert!(validate_q80_f32_matvec4([69, 64, 1], 64, 1).is_err());
    assert!(validate_q80_f32_matvec4([68, 32, 1], 64, 1).is_err());
    assert!(validate_q80_f32_matvec4([68, 96, 1], 64, 1).is_err());
    assert!(validate_q80_f32_matvec4([136, 64, 1], 64, 2).is_err());
    assert!(validate_q80_f32_matvec4([136, 64, 3], 64, 2).is_err());
    // Overflow checks killing checked_mul -> wrapping_mul on BOTH multiplications:
    // big_out * 1 = big_out (no overflow), big_out.wrapping_mul(34) != 0 (kills 2nd checked_mul)
    let big_out = 1usize << (usize::BITS - 4);
    assert!(
        validate_q80_f32_matvec4([big_out.wrapping_mul(34), 32, big_out], 32, big_out).is_err()
    );
    assert!(validate_q80_f32_matvec4([0, 32, big_out], 32, big_out).is_err());
    // half * half wraps to 0 on 1st checked_mul (kills 1st checked_mul -> wrapping_mul)
    let half = 1usize << (usize::BITS / 2);
    assert!(validate_q80_f32_matvec4([0, half * 32, half], half * 32, half).is_err());
}

fn build_q80_fixture(out_d: usize, nb: usize) -> Vec<u8> {
    let mut w = vec![0u8; out_d * nb * Q80_BLK_BYTES];
    let f16s: [[u8; 2]; 5] = [
        [0x00, 0x3C], // 1.0
        [0x00, 0xB8], // -0.5
        [0x00, 0x34], // 0.25
        [0x00, 0x40], // 2.0
        [0x00, 0xBC], // -1.0
    ];
    for r in 0..out_d {
        for b in 0..nb {
            let o = (r * nb + b) * Q80_BLK_BYTES;
            let fd = f16s[(r + b) % 5];
            w[o] = fd[0];
            w[o + 1] = fd[1];
            for i in 0..32 {
                // Full signed i8 range including negative values (-128..=127)
                let q = (((r * 31 + b * 17 + i * 13) % 251) as i32 - 125) as i8;
                w[o + 2 + i] = q as u8;
            }
        }
    }
    w
}

fn assert_q80_f32_matvec4_matches(in_d: usize, out_d: usize) {
    let nb = in_d / BLOCK_SIZE;
    let rb = nb * Q80_BLK_BYTES;
    let w = build_q80_fixture(out_d, nb);
    let act: Vec<f32> = (0..in_d)
        .map(|i| (((i * 23 + 7) % 101) as f32 - 50.0) * 0.03125)
        .collect();
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    wasm_shim::reset_loads();
    let mut out = vec![1234.5f32; out_d];
    q80_f32_matvec4_into(&w, &act, (in_d, out_d), &mut out).expect("ok");
    // Exact v128_load count: 4-row block does (8 act + 4*2 q) = 16; tail row does (8 act + 2 q) = 10.
    // Kills `od & !3 -> 0`, `od & !7`, and `od & !1`.
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    assert_eq!(
        wasm_shim::load_count(),
        (out_d / 4) * nb * 16 + (out_d % 4) * nb * 10
    );

    for r in 0..out_d {
        let deq = dequantize_q8_0(&w[r * rb..(r + 1) * rb]).expect("dequant ok");
        let expected: f32 = deq.iter().zip(&act).map(|(x, y)| x * y).sum();
        assert!(
            (out[r] - expected).abs() < 1e-3,
            "out_d={out_d} row {r}: got {}, expected {expected}",
            out[r]
        );
    }
}

#[test]
fn imp_simd_q80_f32_matvec4_executes_natively_and_matches_dequantize_q8_0() {
    // out_d in {1,2,3} (tail-only), out_d=8 (2 full 4-row blocks, kills hoisted acc reset),
    // out_d=10 (2 blocks + 2 tail, kills od & !1 / !7 / 0), out_d=7,6,5 (1 block + tail).
    for out_d in [1, 2, 3, 5, 6, 7, 8, 10] {
        assert_q80_f32_matvec4_matches(128, out_d);
    }
    let (in_d, out_d) = (128, 5);
    let w = build_q80_fixture(out_d, in_d / BLOCK_SIZE);
    let act = vec![0.25f32; in_d];
    let mut out_pub = vec![0.0f32; out_d];
    assert!(q80_f32_matvec4_into(&w, &act, (in_d, out_d + 1), &mut out_pub).is_err());
    let mut short_out = vec![0.0f32; out_d - 1];
    assert!(q80_f32_matvec4_into(&w, &act, (in_d, out_d), &mut short_out).is_err());
    let mut long_out = vec![0.0f32; out_d + 1];
    assert!(q80_f32_matvec4_into(&w, &act, (in_d, out_d), &mut long_out).is_err());
}

/// Hand-computed literal Q8_0 oracle (independent of `dequantize_q8_0`) with both positive and
/// negative signed `i8` quants and signed `f16` scales across `out_d in {1, 2, 3, 5}`.
#[test]
fn literal_q80_expected_values_with_signed_quants_and_scales() {
    // 2 blocks (64 elems, 68 bytes) per row:
    // Block 0: d = d_r, qs[0..16] = +2, qs[16..32] = -5  (sum_q = 16*2 + 16*(-5) = -48)
    // Block 1: d = -0.5 (0xB800), qs[0..16] = -10, qs[16..32] = +3 (sum_q = 16*(-10) + 16*3 = -112)
    // act[0..64] = 1.0 -> row r = d_r * (-48.0) + (-0.5) * (-112.0) = -48.0 * d_r + 56.0:
    //   r=0 (d= 1.0):  8.0
    //   r=1 (d= 2.0): -40.0
    //   r=2 (d=-0.5): 80.0
    //   r=3 (d= 0.5): 32.0
    //   r=4 (d=-1.0): 104.0
    let d_f16: [[u8; 2]; 5] = [
        [0x00, 0x3C], //  1.0
        [0x00, 0x40], //  2.0
        [0x00, 0xB8], // -0.5
        [0x00, 0x38], //  0.5
        [0x00, 0xBC], // -1.0
    ];
    let expected_all: [f32; 5] = [8.0, -40.0, 80.0, 32.0, 104.0];
    let act = vec![1.0f32; 64];
    for out_d in [1usize, 2, 3, 5] {
        let mut w = vec![0u8; out_d * 2 * Q80_BLK_BYTES];
        for r in 0..out_d {
            let b0 = r * 2 * Q80_BLK_BYTES;
            w[b0..b0 + 2].copy_from_slice(&d_f16[r]);
            w[b0 + 2..b0 + 18].fill(2i8 as u8);
            w[b0 + 18..b0 + 34].fill((-5i8) as u8);
            let b1 = b0 + Q80_BLK_BYTES;
            w[b1..b1 + 2].copy_from_slice(&[0x00, 0xB8]); // -0.5
            w[b1 + 2..b1 + 18].fill((-10i8) as u8);
            w[b1 + 18..b1 + 34].fill(3i8 as u8);
        }
        let mut out = vec![-999.0f32; out_d];
        q80_f32_matvec4_into(&w, &act, (64, out_d), &mut out).expect("ok");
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
fn wasm_matvec4_dispatch_routes_q80_and_rejects_unhandled_or_zero_dims() {
    use crate::quantize::format_trait::{Q4_0Fmt, Q8_0Fmt};
    use crate::quantize::generic_matvec::{
        select_wasm_kernel, wasm_matvec4_dispatch, WasmMatvec4Kernel,
    };

    assert_eq!(
        select_wasm_kernel(Q80_BLK_BYTES, BLOCK_SIZE, (64, 4)),
        Some(WasmMatvec4Kernel::Q80)
    );
    assert_eq!(select_wasm_kernel(Q80_BLK_BYTES, 256, (256, 4)), None);
    // Pin `, QK_K` guards on Q4K/Q5K/Q6K arms (must reject BLOCK_SIZE=32, accept QK_K=256)
    assert_eq!(select_wasm_kernel(144, BLOCK_SIZE, (256, 4)), None);
    assert_eq!(select_wasm_kernel(176, BLOCK_SIZE, (256, 4)), None);
    assert_eq!(select_wasm_kernel(210, BLOCK_SIZE, (256, 4)), None);
    assert_eq!(
        select_wasm_kernel(144, 256, (256, 4)),
        Some(WasmMatvec4Kernel::Q4K)
    );
    assert_eq!(
        select_wasm_kernel(176, 256, (256, 4)),
        Some(WasmMatvec4Kernel::Q5K)
    );
    assert_eq!(
        select_wasm_kernel(210, 256, (256, 4)),
        Some(WasmMatvec4Kernel::Q6K)
    );
    assert_eq!(select_wasm_kernel(Q80_BLK_BYTES, BLOCK_SIZE, (0, 4)), None);
    assert_eq!(select_wasm_kernel(Q80_BLK_BYTES, BLOCK_SIZE, (64, 0)), None);
    assert_eq!(select_wasm_kernel(18, 256, (256, 4)), None);
    assert_eq!(select_wasm_kernel(999, BLOCK_SIZE, (64, 4)), None);

    let (in_d, out_d) = (64, 4);
    let act: Vec<f32> = (0..in_d).map(|i| (i as f32) * 0.01 - 0.3).collect();
    let w8 = build_q80_fixture(out_d, 2);
    let mut out8 = vec![99.0f32; out_d];
    wasm_matvec4_dispatch::<Q8_0Fmt>(&w8, &act, (in_d, out_d), &mut out8)
        .expect("Q8_0 dispatched")
        .expect("Q8_0 ok");
    let mut ref8 = vec![0.0f32; out_d];
    q80_f32_matvec4_into(&w8, &act, (in_d, out_d), &mut ref8).expect("ref8 ok");
    assert_eq!(out8, ref8);

    let w40 = vec![0u8; out_d * 2 * 18];
    let mut out40 = vec![99.0f32; out_d];
    assert!(wasm_matvec4_dispatch::<Q4_0Fmt>(&w40, &act, (0, out_d), &mut out40).is_none());
}

#[test]
fn qmat_matvec_routes_q8_0_and_skips_others() {
    use crate::quantize::dequant::dequantize_q8_0_into;
    use crate::qwen4_qmat::{QExperts, QMat};

    for &cols in &[32usize, 64] {
        let nb = cols / BLOCK_SIZE;
        let x: Vec<f32> = (0..cols).map(|i| ((i % 19) as f32 - 9.0) * 0.125).collect();
        for &rows in &[1usize, 2, 3, 4, 5, 6, 8] {
            let w = build_q80_fixture(rows, nb);
            let dims = [rows as u64, cols as u64];
            let qm = QMat::new("test.q8_0", 8, &dims, &w).unwrap();
            #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
            wasm_shim::reset_loads();
            let got = qm.matvec(&x).unwrap();
            #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
            assert!(
                wasm_shim::load_count() > 0,
                "QMat::matvec must route Q8_0 (rows={rows}, cols={cols}) to wasm_simd_q80_f32_matvec4"
            );
            let rb = nb * Q80_BLK_BYTES;
            let mut row_buf = vec![0.0f32; cols];
            for (r, &g) in got.iter().enumerate() {
                dequantize_q8_0_into(&w[r * rb..(r + 1) * rb], &mut row_buf).unwrap();
                let exp: f32 = row_buf.iter().zip(&x).map(|(&a, &b)| a * b).sum();
                assert!(
                    (g - exp).abs() < 1e-4,
                    "rows={rows} cols={cols} r={r}: got={g} exp={exp}"
                );
            }
        }
    }

    // QExperts slice for Q8_0 also routes through q80_f32_matvec4_into and matches expert(1) rows 2..4
    let exp_w = build_q80_fixture(6, 2);
    let x64: Vec<f32> = (0..64).map(|i| ((i % 13) as f32 - 6.0) * 0.125).collect();
    let experts = QExperts::new("test.exp_q8", 8, &[3, 2, 64], &exp_w).unwrap();
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    wasm_shim::reset_loads();
    let exp_out = experts.expert(1).unwrap().matvec(&x64).unwrap();
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    assert!(wasm_shim::load_count() > 0);
    assert_eq!(exp_out.len(), 2);
    let rb64 = 2 * Q80_BLK_BYTES;
    let mut row64 = vec![0.0f32; 64];
    for (local_r, &g) in exp_out.iter().enumerate() {
        let global_r = 2 + local_r;
        dequantize_q8_0_into(&exp_w[global_r * rb64..(global_r + 1) * rb64], &mut row64).unwrap();
        let exp: f32 = row64.iter().zip(&x64).map(|(&a, &b)| a * b).sum();
        assert!(
            (g - exp).abs() < 1e-4,
            "expert(1) row {local_r}: got={g} exp={exp}"
        );
    }

    // Dtypes that reach and fall past the `self.dtype == Dtype::Q8_0` guard (Q5_K=13, Q6_K=14)
    // must take the scalar fallback and NEVER invoke `wasm_simd_q80_f32_matvec4` (load_count == 0).
    let (rows_k, cols_k) = (2usize, 256usize);
    let dims_k = [rows_k as u64, cols_k as u64];
    let x256: Vec<f32> = (0..cols_k).map(|i| (i as f32) * 0.01).collect();
    for &(qtype, blk_bytes) in &[(13u32, 176usize), (14, 210)] {
        let raw = vec![0u8; rows_k * blk_bytes];
        let qm_other = QMat::new("test.other", qtype, &dims_k, &raw).unwrap();
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        wasm_shim::reset_loads();
        let got_other = qm_other.matvec(&x256).unwrap();
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        assert_eq!(
            wasm_shim::load_count(),
            0,
            "qtype={qtype} must fall past Q8_0 guard without hitting q80_f32_matvec4_into"
        );
        assert_eq!(got_other, vec![0.0f32; rows_k]);
    }
}
