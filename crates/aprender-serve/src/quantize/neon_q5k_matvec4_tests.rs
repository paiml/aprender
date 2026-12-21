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
    pub struct uint8x8_t(pub [u8; 8]);
    #[derive(Clone, Copy)]
    pub struct uint16x8_t(pub [u16; 8]);
    #[derive(Clone, Copy)]
    pub struct uint16x4_t(pub [u16; 4]);
    #[derive(Clone, Copy)]
    pub struct uint32x4_t(pub [u32; 4]);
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
    pub unsafe fn vandq_u8(a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
        uint8x16_t(core::array::from_fn(|i| a.0[i] & b.0[i]))
    }
    pub unsafe fn vorrq_u8(a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
        uint8x16_t(core::array::from_fn(|i| a.0[i] | b.0[i]))
    }
    pub unsafe fn vtstq_u8(a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
        uint8x16_t(core::array::from_fn(|i| {
            if (a.0[i] & b.0[i]) != 0 {
                0xFF
            } else {
                0
            }
        }))
    }
    pub unsafe fn vshrq_n_u8<const N: i32>(a: uint8x16_t) -> uint8x16_t {
        uint8x16_t(core::array::from_fn(|i| a.0[i] >> N))
    }
    pub unsafe fn vget_low_u8(a: uint8x16_t) -> uint8x8_t {
        uint8x8_t(core::array::from_fn(|i| a.0[i]))
    }
    pub unsafe fn vmovl_u8(a: uint8x8_t) -> uint16x8_t {
        uint16x8_t(core::array::from_fn(|i| u16::from(a.0[i])))
    }
    pub unsafe fn vmovl_high_u8(a: uint8x16_t) -> uint16x8_t {
        uint16x8_t(core::array::from_fn(|i| u16::from(a.0[i + 8])))
    }
    pub unsafe fn vget_low_u16(a: uint16x8_t) -> uint16x4_t {
        uint16x4_t(core::array::from_fn(|i| a.0[i]))
    }
    pub unsafe fn vmovl_u16(a: uint16x4_t) -> uint32x4_t {
        uint32x4_t(core::array::from_fn(|i| u32::from(a.0[i])))
    }
    pub unsafe fn vmovl_high_u16(a: uint16x8_t) -> uint32x4_t {
        uint32x4_t(core::array::from_fn(|i| u32::from(a.0[i + 4])))
    }
    pub unsafe fn vcvtq_f32_u32(a: uint32x4_t) -> float32x4_t {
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

use super::q5k_f32_matvec4_neon_into;
use crate::error::RealizarError;
use crate::quantize::dequant::dequantize_q5_k;

fn make_q5k_sb(d: f32, dmin: f32, sc: [u8; 12], qh: [u8; 32], qs: [u8; 128]) -> [u8; 176] {
    let mut sb = [0u8; 176];
    sb[0..2].copy_from_slice(&half::f16::from_f32(d).to_le_bytes());
    sb[2..4].copy_from_slice(&half::f16::from_f32(dmin).to_le_bytes());
    sb[4..16].copy_from_slice(&sc);
    sb[16..48].copy_from_slice(&qh);
    sb[48..176].copy_from_slice(&qs);
    sb
}

fn synth_weights(rows: usize, nsb: usize) -> Vec<u8> {
    let mut w = Vec::with_capacity(rows * nsb * 176);
    for r in 0..rows {
        for s in 0..nsb {
            let seed = (r * 37 + s * 19 + 7) as u32;
            let d = 0.01 * ((seed % 7) as f32 + 1.0);
            let dmin = 0.005 * (((seed + 3) % 5) as f32 + 1.0);
            let sc =
                core::array::from_fn(|i| ((seed.wrapping_mul(17) + i as u32 * 23) & 0xFF) as u8);
            let qh =
                core::array::from_fn(|i| ((seed.wrapping_mul(31) + i as u32 * 13) & 0xFF) as u8);
            let qs =
                core::array::from_fn(|i| ((seed.wrapping_mul(43) + i as u32 * 11) & 0xFF) as u8);
            w.extend_from_slice(&make_q5k_sb(d, dmin, sc, qh, qs));
        }
    }
    w
}

#[test]
fn neon_q5k_literal_oracle_high_bits_and_qh_mask() {
    // Independent hand-computed oracle:
    // d=0.5, dmin=0.25, scales[0..4]=[0x41,0x82,0xC3,0x44], scales[4..8]=[0x41,0x81,0xC2,0x42],
    // scales[8..12]=[0x11,0x22,0x33,0x44] -> sc=[1,2,3,4,17,34,51,20], m=[1,1,2,2,17,34,51,20].
    // qs=0x32 (lo=2, hi=3), qh=0xAA (odd bits set -> +16 on odd sub-blocks -> q_even=2, q_odd=19).
    // x=1.0 -> sum_q = 32*(2*72 + 19*60) = 41088, sum_m = 32*128 = 4096.
    // Expected = 0.5*41088 - 0.25*4096 = 19520.0.
    let sc: [u8; 12] = [
        0x41, 0x82, 0xC3, 0x44, 0x41, 0x81, 0xC2, 0x42, 0x11, 0x22, 0x33, 0x44,
    ];
    let sb = make_q5k_sb(0.5, 0.25, sc, [0xAA; 32], [0x32; 128]);
    let w: Vec<u8> = (0..5).flat_map(|_| sb).collect();
    let x = [1.0f32; 256];
    let mut out = [-999.0f32; 5];
    #[cfg(not(target_arch = "aarch64"))]
    neon_shim::reset_fma_count();
    q5k_f32_matvec4_neon_into(&w, &x, (256, 5), &mut out).expect("literal q5k");
    for (r, &v) in out.iter().enumerate() {
        assert!((v - 19_520.0).abs() < 1e-2, "row {r}: got {v}, exp 19520.0");
    }
    // 5 rows * 1 sb * 4 chunks * 2 acc2 * 5 FMAs per acc2 = 200 FMAs.
    #[cfg(not(target_arch = "aarch64"))]
    assert_eq!(neon_shim::fma_count(), 5 * 40);
}

#[test]
fn neon_q5k_matches_dequantize_across_rows_and_superblocks() {
    for &nsb in &[1usize, 2] {
        let in_d = nsb * 256;
        let x: Vec<f32> = (0..in_d)
            .map(|i| ((i as f32 * 0.173).sin()) * 0.5)
            .collect();
        for &rows in &[1usize, 2, 3, 4, 5, 6, 7, 8, 10] {
            let w = synth_weights(rows, nsb);
            let mut got = vec![-999.0f32; rows];
            #[cfg(not(target_arch = "aarch64"))]
            neon_shim::reset_fma_count();
            q5k_f32_matvec4_neon_into(&w, &x, (in_d, rows), &mut got).expect("matvec4");
            #[cfg(not(target_arch = "aarch64"))]
            assert_eq!(neon_shim::fma_count(), rows * nsb * 40);
            for r in 0..rows {
                let row_w = &w[r * nsb * 176..(r + 1) * nsb * 176];
                let dq = dequantize_q5_k(row_w).expect("dequant q5k");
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
fn neon_q5k_qmat_routing_experts_and_skip_non_q5k() {
    use crate::qwen4_qmat::{QExperts, QMat};
    #[cfg(not(target_arch = "aarch64"))]
    let _guard = crate::quantize::neon_iq4xs_matvec4::tests::ForceNeonGuard::enable();
    let x: Vec<f32> = (0..256).map(|i| (i as f32 + 1.0) * 0.01).collect();
    for &rows in &[1usize, 4, 5, 8] {
        let w = synth_weights(rows, 1);
        // ggml type 13 = Q5_K
        let qm = QMat::new("test.q5k", 13, &[rows as u64, 256], &w).expect("QMat");
        #[cfg(not(target_arch = "aarch64"))]
        neon_shim::reset_fma_count();
        let got = qm.matvec(&x).expect("matvec");
        #[cfg(not(target_arch = "aarch64"))]
        assert_eq!(neon_shim::fma_count(), rows * 40);
        for (r, &g) in got.iter().enumerate() {
            let dq = dequantize_q5_k(&w[r * 176..(r + 1) * 176]).expect("dq");
            let exp: f32 = dq.iter().zip(&x).map(|(&a, &b)| a * b).sum();
            assert!((g - exp).abs() <= 1e-3 * exp.abs().max(1.0));
        }
    }
    let w_exp = synth_weights(10, 1);
    let qe = QExperts::new("exp.q5k", 13, &[2, 5, 256], &w_exp).expect("QExperts");
    let e1 = qe.expert(1).expect("expert 1");
    let got = e1.matvec(&x).expect("e1 matvec");
    for (r, &g) in got.iter().enumerate() {
        let off = (5 + r) * 176;
        let dq = dequantize_q5_k(&w_exp[off..off + 176]).expect("dq");
        let exp: f32 = dq.iter().zip(&x).map(|(&a, &b)| a * b).sum();
        assert!((g - exp).abs() <= 1e-3 * exp.abs().max(1.0));
    }
    // Non-Q5K (ggml type 14 = Q6_K) must NOT invoke Q5K NEON kernel (fma_count == 0).
    let w_q6k = vec![0u8; 4 * 210];
    let q6 = QMat::new("test.q6k", 14, &[4, 256], &w_q6k).expect("Q6K");
    #[cfg(not(target_arch = "aarch64"))]
    neon_shim::reset_fma_count();
    let _ = q6.matvec(&x).expect("q6k matvec");
    #[cfg(not(target_arch = "aarch64"))]
    assert_eq!(neon_shim::fma_count(), 0);
}

#[test]
fn neon_q5k_rejects_bad_dims_and_shapes() {
    let err = q5k_f32_matvec4_neon_into(&[], &[], (0, 1), &mut [0.0]).unwrap_err();
    assert!(
        matches!(err, RealizarError::InvalidShape { ref reason } if reason.contains("bad dims"))
    );
    let err =
        q5k_f32_matvec4_neon_into(&[0u8; 176], &[0.0; 255], (255, 1), &mut [0.0]).unwrap_err();
    assert!(
        matches!(err, RealizarError::InvalidShape { ref reason } if reason.contains("bad dims"))
    );
    let err =
        q5k_f32_matvec4_neon_into(&[0u8; 175], &[0.0; 256], (256, 1), &mut [0.0]).unwrap_err();
    assert!(
        matches!(err, RealizarError::InvalidShape { ref reason } if reason.contains("shape mismatch"))
    );
    let err =
        q5k_f32_matvec4_neon_into(&[0u8; 176], &[0.0; 255], (256, 1), &mut [0.0]).unwrap_err();
    assert!(
        matches!(err, RealizarError::InvalidShape { ref reason } if reason.contains("shape mismatch"))
    );
    let err = q5k_f32_matvec4_neon_into(&[0u8; 176], &[0.0; 256], (256, 1), &mut []).unwrap_err();
    assert!(
        matches!(err, RealizarError::InvalidShape { ref reason } if reason.contains("shape mismatch"))
    );
}
