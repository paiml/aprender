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
    pub struct float32x4_t(pub [f32; 4]);
    pub unsafe fn vld1q_f32(p: *const f32) -> float32x4_t {
        let mut b = [0f32; 4];
        core::ptr::copy_nonoverlapping(p, b.as_mut_ptr(), 4);
        float32x4_t(b)
    }
    pub unsafe fn vdupq_n_f32(v: f32) -> float32x4_t {
        float32x4_t([v; 4])
    }
    pub unsafe fn vfmaq_f32(a: float32x4_t, b: float32x4_t, c: float32x4_t) -> float32x4_t {
        FMA_COUNT.with(|n| n.set(n.get() + 1));
        float32x4_t(core::array::from_fn(|i| b.0[i].mul_add(c.0[i], a.0[i])))
    }
    pub unsafe fn vaddvq_f32(a: float32x4_t) -> f32 {
        (a.0[0] + a.0[1]) + (a.0[2] + a.0[3])
    }
}

use super::f16_f32_matvec4_neon_into;
use crate::error::RealizarError;

fn f32_to_f16_le(v: f32) -> [u8; 2] {
    half::f16::from_f32(v).to_le_bytes()
}

fn ref_f16_matvec(w: &[u8], x: &[f32], in_d: usize, out_d: usize) -> Vec<f32> {
    (0..out_d)
        .map(|r| {
            let mut sum = 0.0f64;
            for (c, &xv) in x.iter().enumerate().take(in_d) {
                let off = (r * in_d + c) * 2;
                let wv = half::f16::from_le_bytes([w[off], w[off + 1]]).to_f32();
                sum += f64::from(wv) * f64::from(xv);
            }
            sum as f32
        })
        .collect()
}

#[test]
fn f16_neon_literal_hand_computed_oracle_with_tail() {
    let rows: [[f32; 5]; 5] = [
        [1.0, -2.0, 0.5, 4.0, -0.25],
        [-1.5, 0.0, 2.0, -0.5, 3.0],
        [0.25, 1.0, 1.0, 1.0, 1.0],
        [2.0, 2.0, -0.5, -2.0, 0.5],
        [-3.0, 0.5, 0.25, 4.0, -1.0],
    ];
    let x = [2.0f32, 3.0, -4.0, 0.5, 8.0];
    let expected = [-6.0f32, 12.75, 8.0, 15.0, -11.5];
    let w: Vec<u8> = rows
        .iter()
        .flat_map(|r| r.iter().flat_map(|&v| f32_to_f16_le(v)))
        .collect();
    let mut out = [f32::NAN; 5];
    #[cfg(not(target_arch = "aarch64"))]
    neon_shim::reset_fma_count();
    f16_f32_matvec4_neon_into(&w, &x, (5, 5), &mut out).unwrap();
    assert_eq!(out, expected);
    #[cfg(not(target_arch = "aarch64"))]
    assert_eq!(neon_shim::fma_count(), 5);
}

#[test]
fn f16_neon_matches_reference_across_all_shapes_and_fma_counts() {
    for &in_d in &[1usize, 2, 3, 4, 5, 7, 8, 13, 16] {
        let x: Vec<f32> = (0..in_d)
            .map(|i| (((i * 7 + 3) % 15) as f32 - 7.0) * 0.25)
            .collect();
        for &out_d in &[1usize, 2, 3, 4, 5, 6, 7, 8, 10] {
            let mut w = Vec::with_capacity(out_d * in_d * 2);
            for r in 0..out_d {
                for c in 0..in_d {
                    let v = ((((r * 13 + c * 5 + 1) % 19) as f32) - 9.0) * 0.5;
                    w.extend_from_slice(&f32_to_f16_le(v));
                }
            }
            let exp = ref_f16_matvec(&w, &x, in_d, out_d);
            let mut got = vec![f32::NAN; out_d];
            #[cfg(not(target_arch = "aarch64"))]
            neon_shim::reset_fma_count();
            f16_f32_matvec4_neon_into(&w, &x, (in_d, out_d), &mut got).unwrap();
            #[cfg(not(target_arch = "aarch64"))]
            assert_eq!(neon_shim::fma_count(), (in_d / 4) * out_d);
            for (r, (&g, &e)) in got.iter().zip(exp.iter()).enumerate() {
                assert!(
                    (g - e).abs() <= 1e-4 * (1.0 + e.abs()),
                    "in_d={in_d} out_d={out_d} r={r}: got={g} exp={e}"
                );
            }
        }
    }
}

#[test]
fn f16_neon_rejects_bad_dims_and_shapes() {
    let mut out = [0.0f32; 4];
    let x = [1.0f32; 4];
    let w = [0u8; 32];
    for (wl, xl, ol, in_d, out_d, needle) in [
        (32, 4, 4, 0, 4, "bad f16 shape: 32/4/4 (0x4)"),
        (32, 4, 4, 4, 0, "bad f16 shape: 32/4/4 (4x0)"),
        (30, 4, 4, 4, 4, "bad f16 shape: 30/4/4 (4x4)"),
        (32, 3, 4, 4, 4, "bad f16 shape: 32/3/4 (4x4)"),
        (32, 4, 3, 4, 4, "bad f16 shape: 32/4/3 (4x4)"),
    ] {
        let err = f16_f32_matvec4_neon_into(&w[..wl], &x[..xl], (in_d, out_d), &mut out[..ol])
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
fn qmat_matvec_routes_f16_through_neon_and_skips_other_dtypes() {
    use crate::qwen4_qmat::QMat;
    #[cfg(not(target_arch = "aarch64"))]
    let _g = crate::quantize::neon_iq4xs_matvec4::tests::ForceNeonGuard::enable();

    let (rows, cols) = (6usize, 9usize);
    let x: Vec<f32> = (0..cols).map(|i| (i as f32 - 4.0) * 0.5).collect();
    let w: Vec<u8> = (0..rows * cols)
        .flat_map(|i| f32_to_f16_le((((i * 11 + 3) % 17) as f32 - 8.0) * 0.25))
        .collect();
    let exp = ref_f16_matvec(&w, &x, cols, rows);
    let qm = QMat::new("test.f16", 1, &[rows as u64, cols as u64], &w).unwrap();
    #[cfg(not(target_arch = "aarch64"))]
    neon_shim::reset_fma_count();
    let got = qm.matvec(&x).unwrap();
    #[cfg(not(target_arch = "aarch64"))]
    assert_eq!(neon_shim::fma_count(), (cols / 4) * rows);
    for (r, (&g, &e)) in got.iter().zip(exp.iter()).enumerate() {
        assert!((g - e).abs() <= 1e-4 * (1.0 + e.abs()), "r={r}: {g} vs {e}");
    }

    // Fall-through dtype (BF16, ggml type 30) must not hit the F16 NEON kernel.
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
