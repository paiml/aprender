#[cfg(not(target_arch = "aarch64"))]
#[allow(non_camel_case_types)]
pub(super) mod neon_shim {
    use core::cell::Cell;
    thread_local! { static FMA_COUNT: Cell<usize> = const { Cell::new(0) }; }
    pub fn reset_fma_count() {
        FMA_COUNT.with(|c| c.set(0));
    }
    pub fn fma_count() -> usize {
        FMA_COUNT.with(Cell::get)
    }
    #[derive(Clone, Copy)]
    pub struct uint8x16_t(pub [u8; 16]);
    #[derive(Clone, Copy)]
    pub struct int8x16_t(pub [i8; 16]);
    #[derive(Clone, Copy)]
    pub struct int8x8_t(pub [i8; 8]);
    #[derive(Clone, Copy)]
    pub struct int16x8_t(pub [i16; 8]);
    #[derive(Clone, Copy)]
    pub struct int16x4_t(pub [i16; 4]);
    #[derive(Clone, Copy)]
    pub struct int32x4_t(pub [i32; 4]);
    #[derive(Clone, Copy)]
    pub struct float32x4_t(pub [f32; 4]);
    pub unsafe fn vld1q_u8(p: *const u8) -> uint8x16_t {
        let mut b = [0u8; 16];
        core::ptr::copy_nonoverlapping(p, b.as_mut_ptr(), 16);
        uint8x16_t(b)
    }
    pub unsafe fn vdupq_n_u8(v: u8) -> uint8x16_t {
        uint8x16_t([v; 16])
    }
    pub unsafe fn vdupq_n_s8(v: i8) -> int8x16_t {
        int8x16_t([v; 16])
    }
    pub unsafe fn vandq_u8(a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
        uint8x16_t(core::array::from_fn(|i| a.0[i] & b.0[i]))
    }
    pub unsafe fn vorrq_u8(a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
        uint8x16_t(core::array::from_fn(|i| a.0[i] | b.0[i]))
    }
    pub unsafe fn vshrq_n_u8<const N: i32>(a: uint8x16_t) -> uint8x16_t {
        uint8x16_t(core::array::from_fn(|i| a.0[i] >> N))
    }
    pub unsafe fn vshlq_n_u8<const N: i32>(a: uint8x16_t) -> uint8x16_t {
        uint8x16_t(core::array::from_fn(|i| a.0[i] << N))
    }
    pub unsafe fn vreinterpretq_s8_u8(a: uint8x16_t) -> int8x16_t {
        int8x16_t(core::array::from_fn(|i| a.0[i] as i8))
    }
    pub unsafe fn vsubq_s8(a: int8x16_t, b: int8x16_t) -> int8x16_t {
        int8x16_t(core::array::from_fn(|i| a.0[i].wrapping_sub(b.0[i])))
    }
    pub unsafe fn vget_low_s8(a: int8x16_t) -> int8x8_t {
        int8x8_t(core::array::from_fn(|i| a.0[i]))
    }
    pub unsafe fn vmovl_s8(a: int8x8_t) -> int16x8_t {
        int16x8_t(core::array::from_fn(|i| i16::from(a.0[i])))
    }
    pub unsafe fn vmovl_high_s8(a: int8x16_t) -> int16x8_t {
        int16x8_t(core::array::from_fn(|i| i16::from(a.0[i + 8])))
    }
    pub unsafe fn vget_low_s16(a: int16x8_t) -> int16x4_t {
        int16x4_t(core::array::from_fn(|i| a.0[i]))
    }
    pub unsafe fn vmovl_s16(a: int16x4_t) -> int32x4_t {
        int32x4_t(core::array::from_fn(|i| i32::from(a.0[i])))
    }
    pub unsafe fn vmovl_high_s16(a: int16x8_t) -> int32x4_t {
        int32x4_t(core::array::from_fn(|i| i32::from(a.0[i + 4])))
    }
    pub unsafe fn vcvtq_f32_s32(a: int32x4_t) -> float32x4_t {
        float32x4_t(core::array::from_fn(|i| a.0[i] as f32))
    }
    pub unsafe fn vld1q_f32(p: *const f32) -> float32x4_t {
        let mut b = [0f32; 4];
        core::ptr::copy_nonoverlapping(p, b.as_mut_ptr(), 4);
        float32x4_t(b)
    }
    pub unsafe fn vdupq_n_f32(v: f32) -> float32x4_t {
        float32x4_t([v; 4])
    }
    pub unsafe fn vmulq_f32(a: float32x4_t, b: float32x4_t) -> float32x4_t {
        float32x4_t(core::array::from_fn(|i| a.0[i] * b.0[i]))
    }
    pub unsafe fn vfmaq_f32(a: float32x4_t, b: float32x4_t, c: float32x4_t) -> float32x4_t {
        FMA_COUNT.with(|n| n.set(n.get() + 1));
        float32x4_t(core::array::from_fn(|i| b.0[i].mul_add(c.0[i], a.0[i])))
    }
    pub unsafe fn vaddq_f32(a: float32x4_t, b: float32x4_t) -> float32x4_t {
        float32x4_t(core::array::from_fn(|i| a.0[i] + b.0[i]))
    }
    pub unsafe fn vaddvq_f32(a: float32x4_t) -> f32 {
        (a.0[0] + a.0[1]) + (a.0[2] + a.0[3])
    }
}

use super::q6k_f32_matvec4_neon_into;
use crate::error::RealizarError;
use crate::quantize::dequant::dequantize_q6_k;

fn make_q6k_sb(d: f32, sc: [i8; 16], ql: [u8; 128], qh: [u8; 64]) -> [u8; 210] {
    let mut sb = [0u8; 210];
    sb[0..128].copy_from_slice(&ql);
    sb[128..192].copy_from_slice(&qh);
    for (i, &s) in sc.iter().enumerate() {
        sb[192 + i] = s as u8;
    }
    sb[208..210].copy_from_slice(&half::f16::from_f32(d).to_le_bytes());
    sb
}

fn synth_weights(rows: usize, nsb: usize) -> Vec<u8> {
    let mut w = Vec::with_capacity(rows * nsb * 210);
    for r in 0..rows {
        for s in 0..nsb {
            let seed = (r * 31 + s * 17 + 5) as u32;
            let d = 0.01 * ((seed % 9) as f32 + 1.0);
            let sc = core::array::from_fn(|i| {
                let v = ((seed.wrapping_mul(13) + i as u32 * 7) % 19) as i8 - 9;
                if v == 0 {
                    1
                } else {
                    v
                }
            });
            let ql =
                core::array::from_fn(|i| ((seed.wrapping_mul(29) + i as u32 * 11) & 0xFF) as u8);
            let qh =
                core::array::from_fn(|i| ((seed.wrapping_mul(41) + i as u32 * 13) & 0xFF) as u8);
            w.extend_from_slice(&make_q6k_sb(d, sc, ql, qh));
        }
    }
    w
}

#[test]
fn neon_q6k_literal_oracle_all_16_scales_and_qh_bitpairs() {
    // Independent hand-computed oracle: d=0.5, ql=0x42 (lo=2, hi=4), qh=0xE4 (bits 0,1,2,3 -> q=-30,-14,+4,+20).
    // Half 0: 16*(-30)*(1+2) + 16*(-14)*(-1-2) + 16*4*(3+4) + 16*20*(-3-4) = -2560
    // Half 1: 16*(-30)*(5+6) + 16*(-14)*(-5-6) + 16*4*(7+8) + 16*20*(-7-8) = -6656
    // Total = 0.5 * (-2560 - 6656) = -4608.0
    let sc: [i8; 16] = [1, 2, -1, -2, 3, 4, -3, -4, 5, 6, -5, -6, 7, 8, -7, -8];
    let sb = make_q6k_sb(0.5, sc, [0x42; 128], [0xE4; 64]);
    let w: Vec<u8> = (0..5).flat_map(|_| sb).collect();
    let x = [1.0f32; 256];
    let mut out = [-999.0f32; 5];
    #[cfg(not(target_arch = "aarch64"))]
    neon_shim::reset_fma_count();
    q6k_f32_matvec4_neon_into(&w, &x, (256, 5), &mut out).expect("literal q6k");
    for (r, &v) in out.iter().enumerate() {
        assert!(
            (v - (-4608.0)).abs() < 1e-3,
            "row {r}: got {v}, exp -4608.0"
        );
    }
    // 5 rows * 1 sb * 4 slices * 4 sub-blocks * 3 FMAs per acc16 = 240 FMAs.
    #[cfg(not(target_arch = "aarch64"))]
    assert_eq!(neon_shim::fma_count(), 5 * 4 * 4 * 3);
}

#[test]
fn neon_q6k_matches_dequantize_across_rows_and_superblocks() {
    for &nsb in &[1usize, 2] {
        let in_d = nsb * 256;
        let x: Vec<f32> = (0..in_d)
            .map(|i| ((i as f32 * 0.137).sin()) * 0.5)
            .collect();
        for &rows in &[1usize, 2, 3, 4, 5, 6, 7, 8, 10] {
            let w = synth_weights(rows, nsb);
            let mut got = vec![-999.0f32; rows];
            #[cfg(not(target_arch = "aarch64"))]
            neon_shim::reset_fma_count();
            q6k_f32_matvec4_neon_into(&w, &x, (in_d, rows), &mut got).expect("matvec4");
            #[cfg(not(target_arch = "aarch64"))]
            assert_eq!(neon_shim::fma_count(), rows * nsb * 4 * 4 * 3);
            for r in 0..rows {
                let row_w = &w[r * nsb * 210..(r + 1) * nsb * 210];
                let dq = dequantize_q6_k(row_w).expect("dequant q6k");
                let exp: f32 = dq.iter().zip(&x).map(|(&a, &b)| a * b).sum();
                assert!(
                    (got[r] - exp).abs() <= 1e-3 * exp.abs().max(1.0),
                    "nsb={nsb} rows={rows} r={r}: got={} exp={exp}",
                    got[r]
                );
            }
        }
    }
}

#[test]
fn neon_q6k_qmat_routing_experts_and_skip_non_q6k() {
    use crate::qwen4_qmat::{QExperts, QMat};
    #[cfg(not(target_arch = "aarch64"))]
    let _guard = crate::quantize::neon_iq4xs_matvec4::tests::ForceNeonGuard::enable();
    let x: Vec<f32> = (0..256).map(|i| (i as f32 + 1.0) * 0.01).collect();
    for &rows in &[1usize, 4, 5, 8] {
        let w = synth_weights(rows, 1);
        // ggml type 14 = Q6_K
        let qm = QMat::new("test.q6k", 14, &[rows as u64, 256], &w).expect("QMat");
        #[cfg(not(target_arch = "aarch64"))]
        neon_shim::reset_fma_count();
        let got = qm.matvec(&x).expect("matvec");
        #[cfg(not(target_arch = "aarch64"))]
        assert_eq!(neon_shim::fma_count(), rows * 4 * 4 * 3);
        for (r, &g) in got.iter().enumerate() {
            let dq = dequantize_q6_k(&w[r * 210..(r + 1) * 210]).expect("dq");
            let exp: f32 = dq.iter().zip(&x).map(|(&a, &b)| a * b).sum();
            assert!((g - exp).abs() <= 1e-3 * exp.abs().max(1.0));
        }
    }
    // QExperts::expert(1) slices byte offset cleanly.
    let w_exp = synth_weights(10, 1);
    let qe = QExperts::new("exp.q6k", 14, &[2, 5, 256], &w_exp).expect("QExperts");
    let e1 = qe.expert(1).expect("expert 1");
    let got = e1.matvec(&x).expect("e1 matvec");
    for (r, &g) in got.iter().enumerate() {
        let off = (5 + r) * 210;
        let dq = dequantize_q6_k(&w_exp[off..off + 210]).expect("dq");
        let exp: f32 = dq.iter().zip(&x).map(|(&a, &b)| a * b).sum();
        assert!((g - exp).abs() <= 1e-3 * exp.abs().max(1.0));
    }
    // Non-Q6K (ggml type 13 = Q5_K) must NOT invoke Q6K NEON kernel (fma_count == 0).
    let w_q5k = vec![0u8; 4 * 176];
    let q5 = QMat::new("test.q5k", 13, &[4, 256], &w_q5k).expect("Q5K");
    #[cfg(not(target_arch = "aarch64"))]
    neon_shim::reset_fma_count();
    let _ = q5.matvec(&x).expect("q5k matvec");
    #[cfg(not(target_arch = "aarch64"))]
    assert_eq!(neon_shim::fma_count(), 0);
}

#[test]
fn neon_q6k_rejects_bad_dims_and_shapes() {
    let err = q6k_f32_matvec4_neon_into(&[], &[], (0, 1), &mut [0.0]).unwrap_err();
    assert!(
        matches!(err, RealizarError::InvalidShape { ref reason } if reason.contains("bad dims"))
    );
    let err =
        q6k_f32_matvec4_neon_into(&[0u8; 210], &[0.0; 255], (255, 1), &mut [0.0]).unwrap_err();
    assert!(
        matches!(err, RealizarError::InvalidShape { ref reason } if reason.contains("bad dims"))
    );
    let err =
        q6k_f32_matvec4_neon_into(&[0u8; 209], &[0.0; 256], (256, 1), &mut [0.0]).unwrap_err();
    assert!(
        matches!(err, RealizarError::InvalidShape { ref reason } if reason.contains("shape mismatch"))
    );
    let err =
        q6k_f32_matvec4_neon_into(&[0u8; 210], &[0.0; 255], (256, 1), &mut [0.0]).unwrap_err();
    assert!(
        matches!(err, RealizarError::InvalidShape { ref reason } if reason.contains("shape mismatch"))
    );
    let err = q6k_f32_matvec4_neon_into(&[0u8; 210], &[0.0; 256], (256, 1), &mut []).unwrap_err();
    assert!(
        matches!(err, RealizarError::InvalidShape { ref reason } if reason.contains("shape mismatch"))
    );
}
