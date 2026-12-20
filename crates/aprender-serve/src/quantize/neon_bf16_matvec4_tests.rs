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
    pub struct uint16x4_t(pub [u16; 4]);
    #[derive(Clone, Copy)]
    pub struct uint32x4_t(pub [u32; 4]);
    #[derive(Clone, Copy)]
    pub struct float32x4_t(pub [f32; 4]);
    pub unsafe fn vld1_u16(p: *const u16) -> uint16x4_t {
        let mut b = [0u16; 4];
        core::ptr::copy_nonoverlapping(p, b.as_mut_ptr(), 4);
        uint16x4_t(b)
    }
    pub unsafe fn vld1q_f32(p: *const f32) -> float32x4_t {
        let mut b = [0f32; 4];
        core::ptr::copy_nonoverlapping(p, b.as_mut_ptr(), 4);
        float32x4_t(b)
    }
    pub unsafe fn vdupq_n_f32(v: f32) -> float32x4_t {
        float32x4_t([v; 4])
    }
    pub unsafe fn vshll_n_u16<const N: i32>(a: uint16x4_t) -> uint32x4_t {
        uint32x4_t(core::array::from_fn(|i| u32::from(a.0[i]) << N))
    }
    pub unsafe fn vreinterpretq_f32_u32(a: uint32x4_t) -> float32x4_t {
        float32x4_t(core::array::from_fn(|i| f32::from_bits(a.0[i])))
    }
    pub unsafe fn vfmaq_f32(a: float32x4_t, b: float32x4_t, c: float32x4_t) -> float32x4_t {
        FMA_COUNT.with(|n| n.set(n.get() + 1));
        float32x4_t(core::array::from_fn(|i| b.0[i].mul_add(c.0[i], a.0[i])))
    }
    pub unsafe fn vaddvq_f32(a: float32x4_t) -> f32 {
        (a.0[0] + a.0[1]) + (a.0[2] + a.0[3])
    }
}

use super::bf16_f32_matvec4_neon_into;
use crate::error::RealizarError;

fn f32_to_bf16_le(v: f32) -> [u8; 2] {
    ((v.to_bits() >> 16) as u16).to_le_bytes()
}

fn ref_bf16_matvec(w: &[u8], x: &[f32], in_d: usize, out_d: usize) -> Vec<f32> {
    (0..out_d)
        .map(|r| {
            let mut sum = 0.0f64;
            for (c, &xv) in x.iter().enumerate().take(in_d) {
                let off = (r * in_d + c) * 2;
                let bits = u16::from_le_bytes([w[off], w[off + 1]]);
                sum += f64::from(f32::from_bits(u32::from(bits) << 16)) * f64::from(xv);
            }
            sum as f32
        })
        .collect()
}

#[test]
fn bf16_neon_literal_hand_computed_oracle_with_tail() {
    // 5 columns (4 SIMD + 1 scalar tail) x 5 rows (4 main + 1 tail row).
    // Row 0: [1.0, -2.0, 0.5, 4.0, -0.25] dot [2.0, 3.0, -4.0, 0.5, 8.0] = 2 - 6 - 2 + 2 - 2 = -6.0
    // Row 1: [-1.5, 0.0, 2.0, -0.5, 3.0] dot x = -3 + 0 - 8 - 0.25 + 24 = 12.75
    // Row 2: [0.25, 1.0, 1.0, 1.0, 1.0] dot x = 0.5 + 3 - 4 + 0.5 + 8 = 8.0
    // Row 3: [2.0, 2.0, -0.5, -2.0, 0.5] dot x = 4 + 6 + 2 - 1 + 4 = 15.0
    // Row 4: [-3.0, 0.5, 0.25, 4.0, -1.0] dot x = -6 + 1.5 - 1 + 2 - 8 = -11.5
    let rows: [[f32; 5]; 5] = [
        [1.0, -2.0, 0.5, 4.0, -0.25],
        [-1.5, 0.0, 2.0, -0.5, 3.0],
        [0.25, 1.0, 1.0, 1.0, 1.0],
        [2.0, 2.0, -0.5, -2.0, 0.5],
        [-3.0, 0.5, 0.25, 4.0, -1.0],
    ];
    let x = [2.0f32, 3.0, -4.0, 0.5, 8.0];
    let expected = [-6.0f32, 12.75, 8.0, 15.0, -11.5];
    let mut w = Vec::with_capacity(5 * 5 * 2);
    for row in &rows {
        for &v in row {
            w.extend_from_slice(&f32_to_bf16_le(v));
        }
    }
    let mut out = [f32::NAN; 5];
    #[cfg(not(target_arch = "aarch64"))]
    neon_shim::reset_fma_count();
    bf16_f32_matvec4_neon_into(&w, &x, (5, 5), &mut out).unwrap();
    assert_eq!(out, expected);
    #[cfg(not(target_arch = "aarch64"))]
    assert_eq!(neon_shim::fma_count(), 5);
}

#[test]
fn bf16_neon_matches_reference_across_all_shapes_and_fma_counts() {
    for &in_d in &[1usize, 2, 3, 4, 5, 7, 8, 13, 16] {
        let x: Vec<f32> = (0..in_d)
            .map(|i| (((i * 7 + 3) % 15) as f32 - 7.0) * 0.25)
            .collect();
        for &out_d in &[1usize, 2, 3, 4, 5, 6, 7, 8, 10] {
            let mut w = Vec::with_capacity(out_d * in_d * 2);
            for r in 0..out_d {
                for c in 0..in_d {
                    let v = ((((r * 13 + c * 5 + 1) % 19) as f32) - 9.0) * 0.5;
                    w.extend_from_slice(&f32_to_bf16_le(v));
                }
            }
            let exp = ref_bf16_matvec(&w, &x, in_d, out_d);
            let mut got = vec![f32::NAN; out_d];
            #[cfg(not(target_arch = "aarch64"))]
            neon_shim::reset_fma_count();
            bf16_f32_matvec4_neon_into(&w, &x, (in_d, out_d), &mut got).unwrap();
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
fn bf16_neon_rejects_bad_dims_and_shapes() {
    let mut out = [0.0f32; 4];
    let x = [1.0f32; 4];
    let w = [0u8; 32];
    for (wl, xl, ol, in_d, out_d, needle) in [
        (32, 4, 4, 0, 4, "bad dims: 0x4"),
        (32, 4, 4, 4, 0, "bad dims: 4x0"),
        (30, 4, 4, 4, 4, "bad shape: 30/4/4"),
        (32, 3, 4, 4, 4, "bad shape: 32/3/4"),
        (32, 4, 3, 4, 4, "bad shape: 32/4/3"),
    ] {
        let err = bf16_f32_matvec4_neon_into(&w[..wl], &x[..xl], (in_d, out_d), &mut out[..ol])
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
fn qmat_matvec_routes_bf16_through_neon_and_skips_other_dtypes() {
    use crate::qwen4_qmat::QMat;
    #[cfg(not(target_arch = "aarch64"))]
    let _g = crate::quantize::neon_iq4xs_matvec4::tests::ForceNeonGuard::enable();

    let (rows, cols) = (6usize, 9usize);
    let x: Vec<f32> = (0..cols).map(|i| (i as f32 - 4.0) * 0.5).collect();
    let mut w = Vec::with_capacity(rows * cols * 2);
    for r in 0..rows {
        for c in 0..cols {
            let v = (((r * 11 + c * 3) % 17) as f32 - 8.0) * 0.25;
            w.extend_from_slice(&f32_to_bf16_le(v));
        }
    }
    let exp = ref_bf16_matvec(&w, &x, cols, rows);
    let qm = QMat::new("test.bf16", 30, &[rows as u64, cols as u64], &w).unwrap();
    #[cfg(not(target_arch = "aarch64"))]
    neon_shim::reset_fma_count();
    let got = qm.matvec(&x).unwrap();
    #[cfg(not(target_arch = "aarch64"))]
    assert_eq!(neon_shim::fma_count(), (cols / 4) * rows);
    for (r, (&g, &e)) in got.iter().zip(exp.iter()).enumerate() {
        assert!((g - e).abs() <= 1e-4 * (1.0 + e.abs()), "r={r}: {g} vs {e}");
    }

    // Fall-through dtype (F32, ggml type 0) must not hit the BF16 NEON kernel.
    let f32_bytes: Vec<u8> = (0..rows * cols)
        .flat_map(|i| ((i as f32) * 0.125).to_le_bytes())
        .collect();
    let qm_f32 = QMat::new("test.f32", 0, &[rows as u64, cols as u64], &f32_bytes).unwrap();
    #[cfg(not(target_arch = "aarch64"))]
    neon_shim::reset_fma_count();
    let _ = qm_f32.matvec(&x).unwrap();
    #[cfg(not(target_arch = "aarch64"))]
    assert_eq!(neon_shim::fma_count(), 0);
}
