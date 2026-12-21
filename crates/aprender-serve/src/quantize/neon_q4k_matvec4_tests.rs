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

use super::q4k_f32_matvec4_neon_into;
use crate::error::RealizarError;
use crate::quantize::dequant::dequantize_q4_k;

fn make_q4k_sb(d: f32, dmin: f32, sc: [u8; 12], qs: [u8; 128]) -> [u8; 144] {
    let mut sb = [0u8; 144];
    sb[0..2].copy_from_slice(&half::f16::from_f32(d).to_le_bytes());
    sb[2..4].copy_from_slice(&half::f16::from_f32(dmin).to_le_bytes());
    sb[4..16].copy_from_slice(&sc);
    sb[16..144].copy_from_slice(&qs);
    sb
}

fn ref_q4k_matvec(w: &[u8], x: &[f32], in_d: usize, out_d: usize) -> Vec<f32> {
    let rb = (in_d / 256) * 144;
    (0..out_d)
        .map(|r| {
            let deq = dequantize_q4_k(&w[r * rb..(r + 1) * rb]).unwrap();
            deq.iter()
                .zip(x.iter())
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum::<f64>() as f32
        })
        .collect()
}

#[test]
fn q4k_neon_literal_hand_computed_oracle_with_high_bits_and_tail() {
    let x = [1.0f32; 256];
    let mut sc0 = [0u8; 12];
    sc0[0] = 2;
    let mut sc1 = [0u8; 12];
    sc1[1] = 4;
    sc1[4] = 3;
    let mut sc2 = [0u8; 12];
    sc2[0] = 0x40;
    sc2[4] = 0x80;
    sc2[8] = 0x21;
    let mut sc3 = [0u8; 12];
    sc3[3] = 0xC0;
    sc3[7] = 0x40;
    sc3[11] = 0x15;
    let mut sc4 = [0u8; 12];
    sc4[2] = 6;
    sc4[6] = 2;

    let sbs = [
        make_q4k_sb(0.5, 0.25, sc0, [0x03; 128]),
        make_q4k_sb(1.0, 0.5, sc1, [0x50; 128]),
        make_q4k_sb(0.25, 0.5, sc2, [0x02; 128]),
        make_q4k_sb(2.0, 1.0, sc3, [0x40; 128]),
        make_q4k_sb(0.5, 0.25, sc4, [0x07; 128]),
    ];
    let w: Vec<u8> = sbs.iter().flat_map(|s| s.iter().copied()).collect();
    let expected = [96.0f32, 592.0, -272.0, 13024.0, 656.0];
    let mut out = [f32::NAN; 5];
    #[cfg(not(target_arch = "aarch64"))]
    neon_shim::reset_fma_count();
    q4k_f32_matvec4_neon_into(&w, &x, (256, 5), &mut out).unwrap();
    assert_eq!(out, expected);
    #[cfg(not(target_arch = "aarch64"))]
    assert_eq!(neon_shim::fma_count(), 40 * 5);
}

#[test]
fn q4k_neon_matches_dequant_across_all_shapes_and_fma_counts() {
    for &in_d in &[256usize, 512] {
        let nsb = in_d / 256;
        let x: Vec<f32> = (0..in_d)
            .map(|i| (((i * 13 + 7) % 19) as f32 - 9.0) * 0.125)
            .collect();
        for &out_d in &[1usize, 2, 3, 4, 5, 6, 7, 8] {
            let mut w = Vec::with_capacity(out_d * nsb * 144);
            for r in 0..out_d {
                for s in 0..nsb {
                    let d = (((r * 5 + s * 3) % 7) as f32 + 1.0) * 0.0625;
                    let dmin = (((r * 3 + s * 5) % 5) as f32 + 1.0) * 0.03125;
                    let sc =
                        core::array::from_fn(|j| ((r * 23 + s * 17 + j * 41 + 19) & 0xFF) as u8);
                    let qs = core::array::from_fn(|j| ((r * 31 + s * 13 + j * 11) & 0xFF) as u8);
                    w.extend_from_slice(&make_q4k_sb(d, dmin, sc, qs));
                }
            }
            let exp = ref_q4k_matvec(&w, &x, in_d, out_d);
            let mut got = vec![f32::NAN; out_d];
            #[cfg(not(target_arch = "aarch64"))]
            neon_shim::reset_fma_count();
            q4k_f32_matvec4_neon_into(&w, &x, (in_d, out_d), &mut got).unwrap();
            #[cfg(not(target_arch = "aarch64"))]
            assert_eq!(neon_shim::fma_count(), 40 * nsb * out_d);
            for (r, (&g, &e)) in got.iter().zip(exp.iter()).enumerate() {
                assert!(
                    (g - e).abs() <= 1e-3 * (1.0 + e.abs()),
                    "in_d={in_d} out_d={out_d} r={r}: got={g} exp={e}"
                );
            }
        }
    }
}

#[test]
fn q4k_neon_rejects_bad_dims_and_shapes() {
    let mut out = [0.0f32; 4];
    let x = [1.0f32; 256];
    let w = [0u8; 576];
    for (wl, xl, ol, in_d, out_d, needle) in [
        (576, 256, 4, 0, 4, "bad dims: 0x4"),
        (576, 256, 4, 255, 4, "bad dims: 255x4"),
        (576, 256, 4, 256, 0, "bad dims: 256x0"),
        (575, 256, 4, 256, 4, "bad shape: 575/256/4"),
        (576, 255, 4, 256, 4, "bad shape: 576/255/4"),
        (576, 256, 3, 256, 4, "bad shape: 576/256/3"),
    ] {
        let err = q4k_f32_matvec4_neon_into(&w[..wl], &x[..xl], (in_d, out_d), &mut out[..ol])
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
fn qmat_matvec_routes_q4k_through_neon_and_skips_other_dtypes() {
    use crate::qwen4_qmat::QMat;
    #[cfg(not(target_arch = "aarch64"))]
    let _g = crate::quantize::neon_iq4xs_matvec4::tests::ForceNeonGuard::enable();

    let (rows, cols) = (6usize, 256usize);
    let x: Vec<f32> = (0..cols).map(|i| (i as f32 - 127.0) * 0.015625).collect();
    let mut w = Vec::with_capacity(rows * 144);
    for r in 0..rows {
        let sc = core::array::from_fn(|j| ((r * 19 + j * 37 + 5) & 0xFF) as u8);
        let qs = core::array::from_fn(|j| ((r * 29 + j * 13) & 0xFF) as u8);
        w.extend_from_slice(&make_q4k_sb(0.125, 0.0625, sc, qs));
    }
    let exp = ref_q4k_matvec(&w, &x, cols, rows);
    // ggml type 12 = Q4_K
    let qm = QMat::new("test.q4k", 12, &[rows as u64, cols as u64], &w).unwrap();
    #[cfg(not(target_arch = "aarch64"))]
    neon_shim::reset_fma_count();
    let got = qm.matvec(&x).unwrap();
    #[cfg(not(target_arch = "aarch64"))]
    assert_eq!(neon_shim::fma_count(), 40 * rows);
    for (r, (&g, &e)) in got.iter().zip(exp.iter()).enumerate() {
        assert!((g - e).abs() <= 1e-3 * (1.0 + e.abs()), "r={r}: {g} vs {e}");
    }

    // Fall-through dtype (F32, ggml type 0) must not hit the Q4_K NEON kernel.
    let f32_bytes: Vec<u8> = (0..rows * cols)
        .flat_map(|i| ((i % 7) as f32).to_le_bytes())
        .collect();
    let qm_f32 = QMat::new("test.f32", 0, &[rows as u64, cols as u64], &f32_bytes).unwrap();
    #[cfg(not(target_arch = "aarch64"))]
    neon_shim::reset_fma_count();
    let _ = qm_f32.matvec(&x).unwrap();
    #[cfg(not(target_arch = "aarch64"))]
    assert_eq!(neon_shim::fma_count(), 0);
}
