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
    pub unsafe fn vshrq_n_u8<const N: i32>(a: uint8x16_t) -> uint8x16_t {
        uint8x16_t(core::array::from_fn(|i| a.0[i] >> N))
    }
    pub unsafe fn vreinterpretq_s8_u8(a: uint8x16_t) -> int8x16_t {
        int8x16_t(core::array::from_fn(|i| a.0[i] as i8))
    }
    pub unsafe fn vsubq_s8(a: int8x16_t, b: int8x16_t) -> int8x16_t {
        int8x16_t(core::array::from_fn(|i| a.0[i].wrapping_sub(b.0[i])))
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

use super::q40_f32_matvec4_neon_into;
use crate::error::RealizarError;
use crate::quantize::dequant::dequantize_q4_0;

fn make_q40_block(d_f32: f32, qs: [u8; 16]) -> [u8; 18] {
    let mut blk = [0u8; 18];
    blk[0..2].copy_from_slice(&half::f16::from_f32(d_f32).to_le_bytes());
    blk[2..18].copy_from_slice(&qs);
    blk
}

fn ref_q40_matvec(w: &[u8], x: &[f32], in_d: usize, out_d: usize) -> Vec<f32> {
    let rb = (in_d / 32) * 18;
    (0..out_d)
        .map(|r| {
            let deq = dequantize_q4_0(&w[r * rb..(r + 1) * rb]).unwrap();
            deq.iter()
                .zip(x.iter())
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum::<f64>() as f32
        })
        .collect()
}

#[test]
fn q40_neon_literal_hand_computed_oracle_with_tail() {
    // Low nibbles -> elems 0..16, high nibbles -> elems 16..32, each minus 8.
    // Row 0: d=0.5, all bytes 0xA9 -> lo=9-8=+1 (x16), hi=10-8=+2 (x16).
    //   With x = [1.0; 16] ++ [-0.5; 16]: dot = 0.5 * (16*1*1 + 16*2*(-0.5)) = 0.5 * 0 = 0.0
    // Row 1: d=2.0, all bytes 0x3F -> lo=15-8=+7 (x16), hi=3-8=-5 (x16).
    //   dot = 2.0 * (16*7*1 + 16*(-5)*(-0.5)) = 2.0 * (112 + 40) = 304.0
    // Row 2: d=-1.0, byte i = (0x80 | 0x08) except i=0 is 0xF0 (lo=-8, hi=+7).
    //   dot = -1.0 * (-8*1 + 7*(-0.5)) = 11.5
    // Row 3: d=0.25, all bytes 0x00 -> lo=-8 (x16), hi=-8 (x16).
    //   dot = 0.25 * (16*(-8)*1 + 16*(-8)*(-0.5)) = 0.25 * (-64) = -16.0
    // Row 4 (tail): d=1.5, byte i=15 is 0x79 (lo=+1, hi=-1), rest 0x88 (0, 0).
    //   dot = 1.5 * (1*1 + (-1)*(-0.5)) = 2.25
    let mut r2 = [0x88u8; 16];
    r2[0] = 0xF0;
    let mut r4 = [0x88u8; 16];
    r4[15] = 0x79;
    let blocks = [
        make_q40_block(0.5, [0xA9; 16]),
        make_q40_block(2.0, [0x3F; 16]),
        make_q40_block(-1.0, r2),
        make_q40_block(0.25, [0x00; 16]),
        make_q40_block(1.5, r4),
    ];
    let w: Vec<u8> = blocks.iter().flat_map(|b| b.iter().copied()).collect();
    let mut x = [1.0f32; 32];
    x[16..32].fill(-0.5);
    let expected = [0.0f32, 304.0, 11.5, -16.0, 2.25];
    let mut out = [f32::NAN; 5];
    #[cfg(not(target_arch = "aarch64"))]
    neon_shim::reset_fma_count();
    q40_f32_matvec4_neon_into(&w, &x, (32, 5), &mut out).unwrap();
    assert_eq!(out, expected);
    #[cfg(not(target_arch = "aarch64"))]
    assert_eq!(neon_shim::fma_count(), 20);
}

#[test]
fn q40_neon_matches_dequant_across_all_shapes_and_fma_counts() {
    for &in_d in &[32usize, 64, 96] {
        let nb = in_d / 32;
        let x: Vec<f32> = (0..in_d)
            .map(|i| (((i * 11 + 5) % 19) as f32 - 9.0) * 0.25)
            .collect();
        for &out_d in &[1usize, 2, 3, 4, 5, 6, 7, 8, 10] {
            let mut w = Vec::with_capacity(out_d * nb * 18);
            for r in 0..out_d {
                for b in 0..nb {
                    let d = (((r * 7 + b * 3) % 9) as f32 - 4.0) * 0.25;
                    let qs = core::array::from_fn(|j| ((r * 29 + b * 17 + j * 13) & 0xFF) as u8);
                    w.extend_from_slice(&make_q40_block(d, qs));
                }
            }
            let exp = ref_q40_matvec(&w, &x, in_d, out_d);
            let mut got = vec![f32::NAN; out_d];
            #[cfg(not(target_arch = "aarch64"))]
            neon_shim::reset_fma_count();
            q40_f32_matvec4_neon_into(&w, &x, (in_d, out_d), &mut got).unwrap();
            #[cfg(not(target_arch = "aarch64"))]
            assert_eq!(neon_shim::fma_count(), 4 * nb * out_d);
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
fn q40_neon_rejects_bad_dims_and_shapes() {
    let mut out = [0.0f32; 4];
    let x = [1.0f32; 32];
    let w = [0u8; 72];
    for (wl, xl, ol, in_d, out_d, needle) in [
        (72, 32, 4, 0, 4, "bad dims: 0x4"),
        (72, 32, 4, 31, 4, "bad dims: 31x4"),
        (72, 32, 4, 32, 0, "bad dims: 32x0"),
        (70, 32, 4, 32, 4, "bad shape: 70/32/4"),
        (72, 31, 4, 32, 4, "bad shape: 72/31/4"),
        (72, 32, 3, 32, 4, "bad shape: 72/32/3"),
    ] {
        let err = q40_f32_matvec4_neon_into(&w[..wl], &x[..xl], (in_d, out_d), &mut out[..ol])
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
fn generic_parallel_matvec_routes_q40_through_neon_and_skips_q80() {
    use crate::quantize::format_trait::{Q4_0Fmt, Q8_0Fmt};
    use crate::quantize::generic_matvec::generic_parallel_matvec_into;
    #[cfg(not(target_arch = "aarch64"))]
    let _g = crate::quantize::neon_iq4xs_matvec4::tests::ForceNeonGuard::enable();

    let (in_d, out_d) = (64usize, 6usize);
    let x: Vec<f32> = (0..in_d).map(|i| (i as f32 - 31.0) * 0.125).collect();
    let mut w = Vec::with_capacity(out_d * 2 * 18);
    for r in 0..out_d {
        for b in 0..2 {
            let qs = core::array::from_fn(|j| ((r * 37 + b * 19 + j * 11) & 0xFF) as u8);
            w.extend_from_slice(&make_q40_block(0.5 + 0.25 * b as f32, qs));
        }
    }
    let exp = ref_q40_matvec(&w, &x, in_d, out_d);
    let mut got = vec![f32::NAN; out_d];
    #[cfg(not(target_arch = "aarch64"))]
    neon_shim::reset_fma_count();
    generic_parallel_matvec_into::<Q4_0Fmt>(&w, &x, in_d, out_d, &mut got, |_, _| {
        panic!("Q4_0 should route through NEON matvec4")
    })
    .unwrap();
    #[cfg(not(target_arch = "aarch64"))]
    assert_eq!(neon_shim::fma_count(), 4 * 2 * out_d);
    for (r, (&g, &e)) in got.iter().zip(exp.iter()).enumerate() {
        assert!((g - e).abs() <= 1e-4 * (1.0 + e.abs()), "r={r}: {g} vs {e}");
    }

    // Q8_0 (34B/32) must NOT hit the Q4_0 NEON kernel (Q4_0 fma_count == 0; Q8_0 routes to its own NEON kernel).
    let w_q80 = vec![0u8; out_d * 2 * 34];
    let mut got_q80 = vec![-1.0f32; out_d];
    #[cfg(not(target_arch = "aarch64"))]
    neon_shim::reset_fma_count();
    generic_parallel_matvec_into::<Q8_0Fmt>(&w_q80, &x, in_d, out_d, &mut got_q80, |_, _| Ok(42.0))
        .unwrap();
    #[cfg(not(target_arch = "aarch64"))]
    assert_eq!(neon_shim::fma_count(), 0);
    assert_eq!(got_q80, vec![0.0f32; out_d]);

    // Zero-dimension calls (both in_d==0 and out_d==0 independently) must return None cleanly.
    let mut empty = [];
    generic_parallel_matvec_into::<Q4_0Fmt>(&[], &[], 0, 0, &mut empty, |_, _| Ok(0.0)).unwrap();
    let mut z_out = [9.0f32; 4];
    generic_parallel_matvec_into::<Q4_0Fmt>(&[], &[], 0, 4, &mut z_out, |_, _| Ok(0.0)).unwrap();
    assert_eq!(z_out, [0.0f32; 4]);
    generic_parallel_matvec_into::<Q4_0Fmt>(&[], &x[..32], 32, 0, &mut empty, |_, _| Ok(0.0))
        .unwrap();
}
