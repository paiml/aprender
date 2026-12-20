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
    pub struct int8x8_t(pub [i8; 8]);
    #[derive(Clone, Copy)]
    pub struct int8x16_t(pub [i8; 16]);
    #[derive(Clone, Copy)]
    pub struct int16x4_t(pub [i16; 4]);
    #[derive(Clone, Copy)]
    pub struct int16x8_t(pub [i16; 8]);
    #[derive(Clone, Copy)]
    pub struct int32x4_t(pub [i32; 4]);
    #[derive(Clone, Copy)]
    pub struct float32x4_t(pub [f32; 4]);
    pub unsafe fn vld1q_s8(p: *const i8) -> int8x16_t {
        let mut b = [0i8; 16];
        core::ptr::copy_nonoverlapping(p, b.as_mut_ptr(), 16);
        int8x16_t(b)
    }
    pub unsafe fn vld1q_f32(p: *const f32) -> float32x4_t {
        let mut b = [0f32; 4];
        core::ptr::copy_nonoverlapping(p, b.as_mut_ptr(), 4);
        float32x4_t(b)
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

use super::q80_f32_matvec4_neon_into;
use crate::error::RealizarError;
use crate::quantize::dequant::dequantize_q8_0;

fn make_q80_block(d: f32, qs: [i8; 32]) -> [u8; 34] {
    let mut blk = [0u8; 34];
    blk[0..2].copy_from_slice(&half::f16::from_f32(d).to_le_bytes());
    for (i, &q) in qs.iter().enumerate() {
        blk[2 + i] = q as u8;
    }
    blk
}

#[test]
fn q80_neon_literal_hand_computed_oracle() {
    // 5 rows (4 main + 1 tail) x 32 cols (1 Q8_0 block per row), x = [1.0; 32].
    // Row 0: d=0.5, qs=[+2; 16] ++ [-1; 16] => 0.5 * (32 - 16) = 8.0
    // Row 1: d=-0.25, qs=[-4; 32] => -0.25 * (-128) = 32.0
    // Row 2: d=2.0, qs=[i as i8 - 16] => sum(-16..16) = -16 => 2.0 * (-16) = -32.0
    // Row 3: d=1.5, qs=[+3; 8, -1; 24] => 1.5 * (24 - 24) = 0.0
    // Row 4: d=-0.5, qs=[+1; 32] => -0.5 * 32 = -16.0
    let mut q0 = [-1i8; 32];
    q0[..16].fill(2);
    let q1 = [-4i8; 32];
    let q2: [i8; 32] = core::array::from_fn(|i| i as i8 - 16);
    let mut q3 = [-1i8; 32];
    q3[..8].fill(3);
    let q4 = [1i8; 32];
    let mut w = Vec::with_capacity(5 * 34);
    for (d, q) in [(0.5, q0), (-0.25, q1), (2.0, q2), (1.5, q3), (-0.5, q4)] {
        w.extend_from_slice(&make_q80_block(d, q));
    }
    let x = [1.0f32; 32];
    let mut out = [f32::NAN; 5];
    #[cfg(not(target_arch = "aarch64"))]
    neon_shim::reset_fma_count();
    q80_f32_matvec4_neon_into(&w, &x, (32, 5), &mut out).unwrap();
    assert_eq!(out, [8.0, 32.0, -32.0, 0.0, -16.0]);
    // 4 vfmaq_f32 per Q8_0 block (2 halves * 2 d8 calls) * 5 rows = 20.
    #[cfg(not(target_arch = "aarch64"))]
    assert_eq!(neon_shim::fma_count(), 20);
}

#[test]
fn q80_neon_matches_dequantize_across_shapes_and_fma_counts() {
    for &in_d in &[32usize, 64, 96] {
        let nb = in_d / 32;
        let x: Vec<f32> = (0..in_d)
            .map(|i| (((i * 7 + 3) % 15) as f32 - 7.0) * 0.25)
            .collect();
        for &out_d in &[1usize, 2, 3, 4, 5, 6, 7, 8, 10] {
            let mut w = Vec::with_capacity(out_d * nb * 34);
            let mut st = 0x1234_5678u32;
            for r in 0..out_d {
                for b in 0..nb {
                    let d = if (r + b) % 2 == 0 { 0.125 } else { -0.25 };
                    let qs: [i8; 32] = core::array::from_fn(|_| {
                        st = st.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                        (st >> 24) as i8
                    });
                    w.extend_from_slice(&make_q80_block(d, qs));
                }
            }
            let deq = dequantize_q8_0(&w).unwrap();
            let mut got = vec![f32::NAN; out_d];
            #[cfg(not(target_arch = "aarch64"))]
            neon_shim::reset_fma_count();
            q80_f32_matvec4_neon_into(&w, &x, (in_d, out_d), &mut got).unwrap();
            #[cfg(not(target_arch = "aarch64"))]
            assert_eq!(neon_shim::fma_count(), 4 * nb * out_d);
            for (r, &g) in got.iter().enumerate() {
                let exp: f64 = deq[r * in_d..(r + 1) * in_d]
                    .iter()
                    .zip(x.iter())
                    .map(|(&wv, &xv)| f64::from(wv) * f64::from(xv))
                    .sum();
                assert!(
                    (g - exp as f32).abs() <= 1e-4 * (1.0 + exp.abs() as f32),
                    "in_d={in_d} out_d={out_d} r={r}: got={g} exp={exp}"
                );
            }
        }
    }
}

#[test]
fn q80_neon_rejects_bad_dims_and_shapes() {
    let mut out = [0.0f32; 4];
    let x = [1.0f32; 32];
    let w = [0u8; 136];
    for (wl, xl, ol, in_d, out_d, needle) in [
        (136, 32, 4, 0, 4, "bad dims: 0x4"),
        (136, 32, 4, 31, 4, "bad dims: 31x4"),
        (136, 32, 4, 32, 0, "bad dims: 32x0"),
        (134, 32, 4, 32, 4, "bad shape: 134/32/4"),
        (136, 31, 4, 32, 4, "bad shape: 136/31/4"),
        (136, 32, 3, 32, 4, "bad shape: 136/32/3"),
    ] {
        let err = q80_f32_matvec4_neon_into(&w[..wl], &x[..xl], (in_d, out_d), &mut out[..ol])
            .unwrap_err();
        match err {
            RealizarError::InvalidShape { reason } => {
                assert!(reason.contains(needle), "expected '{needle}' in '{reason}'")
            },
            other => panic!("unexpected error: {other:?}"),
        }
    }
}

#[test]
fn qmat_matvec_routes_q80_through_neon_and_skips_other_dtypes() {
    use crate::qwen4_qmat::QMat;
    #[cfg(not(target_arch = "aarch64"))]
    let _g = crate::quantize::neon_iq4xs_matvec4::tests::ForceNeonGuard::enable();

    let (rows, cols) = (6usize, 64usize);
    let nb = cols / 32;
    let x: Vec<f32> = (0..cols).map(|i| ((i % 9) as f32 - 4.0) * 0.25).collect();
    let mut w = Vec::with_capacity(rows * nb * 34);
    for r in 0..rows {
        for b in 0..nb {
            let qs: [i8; 32] = core::array::from_fn(|j| ((r * 7 + b * 13 + j) % 21) as i8 - 10);
            w.extend_from_slice(&make_q80_block(0.25, qs));
        }
    }
    let deq = dequantize_q8_0(&w).unwrap();
    let qm = QMat::new("test.q80", 8, &[rows as u64, cols as u64], &w).unwrap();
    #[cfg(not(target_arch = "aarch64"))]
    neon_shim::reset_fma_count();
    let got = qm.matvec(&x).unwrap();
    #[cfg(not(target_arch = "aarch64"))]
    assert_eq!(neon_shim::fma_count(), 4 * nb * rows);
    for (r, &g) in got.iter().enumerate() {
        let exp: f64 = deq[r * cols..(r + 1) * cols]
            .iter()
            .zip(x.iter())
            .map(|(&wv, &xv)| f64::from(wv) * f64::from(xv))
            .sum();
        assert!((g - exp as f32).abs() <= 1e-4 * (1.0 + exp.abs() as f32));
    }

    // Fall-through dtype (BF16, ggml type 30) must not hit the Q8_0 NEON kernel.
    let bf16_bytes: Vec<u8> = (0..rows * cols)
        .flat_map(|i| (((i as f32).to_bits() >> 16) as u16).to_le_bytes())
        .collect();
    let qm_bf16 = QMat::new("test.bf16", 30, &[rows as u64, cols as u64], &bf16_bytes).unwrap();
    #[cfg(not(target_arch = "aarch64"))]
    neon_shim::reset_fma_count();
    let _ = qm_bf16.matvec(&x).unwrap();
    #[cfg(not(target_arch = "aarch64"))]
    assert_eq!(neon_shim::fma_count(), 0);
}
