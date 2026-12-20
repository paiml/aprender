use super::*;
use crate::error::RealizarError;
use crate::quantize::iq4_nl::{dequantize_iq4_nl, IQ4_NL_BLOCK_BYTES, IQ4_NL_BLOCK_ELEMS};

/// Software ARM64 NEON intrinsic shim so `imp::run`, `blk_dot`, and `dot16` execute
/// line-for-line on x86_64 host CI while real hardware NEON executes on `aarch64`.
#[cfg(not(target_arch = "aarch64"))]
pub(super) mod neon_shim {
    use core::cell::Cell;

    std::thread_local! {
        static TBL_COUNT: Cell<usize> = const { Cell::new(0) };
    }

    pub(crate) fn reset_tbls() {
        TBL_COUNT.with(|c| c.set(0));
    }
    pub(crate) fn tbl_count() -> usize {
        TBL_COUNT.with(Cell::get)
    }

    #[allow(non_camel_case_types)]
    #[derive(Copy, Clone)]
    pub(crate) struct int8x8_t(pub [i8; 8]);
    #[allow(non_camel_case_types)]
    #[derive(Copy, Clone)]
    pub(crate) struct int8x16_t(pub [i8; 16]);
    #[allow(non_camel_case_types)]
    #[derive(Copy, Clone)]
    pub(crate) struct uint8x16_t(pub [u8; 16]);
    #[allow(non_camel_case_types)]
    #[derive(Copy, Clone)]
    pub(crate) struct int16x4_t(pub [i16; 4]);
    #[allow(non_camel_case_types)]
    #[derive(Copy, Clone)]
    pub(crate) struct int16x8_t(pub [i16; 8]);
    #[allow(non_camel_case_types)]
    #[derive(Copy, Clone)]
    pub(crate) struct int32x4_t(pub [i32; 4]);
    #[allow(non_camel_case_types)]
    #[derive(Copy, Clone)]
    pub(crate) struct float32x4_t(pub [f32; 4]);

    pub(crate) unsafe fn vld1q_s8(p: *const i8) -> int8x16_t {
        let mut a = [0i8; 16];
        // SAFETY: Caller guarantees 16 readable `i8` bytes at `p`.
        unsafe { core::ptr::copy_nonoverlapping(p, a.as_mut_ptr(), 16) };
        int8x16_t(a)
    }
    pub(crate) unsafe fn vld1q_u8(p: *const u8) -> uint8x16_t {
        let mut a = [0u8; 16];
        // SAFETY: Caller guarantees 16 readable `u8` bytes at `p`.
        unsafe { core::ptr::copy_nonoverlapping(p, a.as_mut_ptr(), 16) };
        uint8x16_t(a)
    }
    pub(crate) unsafe fn vld1q_f32(p: *const f32) -> float32x4_t {
        let mut a = [0.0f32; 4];
        // SAFETY: Caller guarantees 4 readable `f32` elements at `p`.
        unsafe { core::ptr::copy_nonoverlapping(p, a.as_mut_ptr(), 4) };
        float32x4_t(a)
    }
    pub(crate) fn vdupq_n_u8(v: u8) -> uint8x16_t {
        uint8x16_t([v; 16])
    }
    pub(crate) fn vandq_u8(a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
        uint8x16_t(core::array::from_fn(|i| a.0[i] & b.0[i]))
    }
    pub(crate) fn vshrq_n_u8<const N: i32>(a: uint8x16_t) -> uint8x16_t {
        uint8x16_t(core::array::from_fn(|i| a.0[i] >> (N as u32)))
    }
    pub(crate) fn vqtbl1q_s8(t: int8x16_t, idx: uint8x16_t) -> int8x16_t {
        TBL_COUNT.with(|c| c.set(c.get() + 1));
        int8x16_t(core::array::from_fn(|i| {
            let k = idx.0[i] as usize;
            if k < 16 {
                t.0[k]
            } else {
                0
            }
        }))
    }
    pub(crate) fn vget_low_s8(a: int8x16_t) -> int8x8_t {
        int8x8_t(core::array::from_fn(|i| a.0[i]))
    }
    pub(crate) fn vmovl_s8(a: int8x8_t) -> int16x8_t {
        int16x8_t(core::array::from_fn(|i| a.0[i] as i16))
    }
    pub(crate) fn vmovl_high_s8(a: int8x16_t) -> int16x8_t {
        int16x8_t(core::array::from_fn(|i| a.0[i + 8] as i16))
    }
    pub(crate) fn vget_low_s16(a: int16x8_t) -> int16x4_t {
        int16x4_t(core::array::from_fn(|i| a.0[i]))
    }
    pub(crate) fn vmovl_s16(a: int16x4_t) -> int32x4_t {
        int32x4_t(core::array::from_fn(|i| a.0[i] as i32))
    }
    pub(crate) fn vmovl_high_s16(a: int16x8_t) -> int32x4_t {
        int32x4_t(core::array::from_fn(|i| a.0[i + 4] as i32))
    }
    pub(crate) fn vcvtq_f32_s32(a: int32x4_t) -> float32x4_t {
        float32x4_t(a.0.map(|x| x as f32))
    }
    pub(crate) fn vmulq_f32(a: float32x4_t, b: float32x4_t) -> float32x4_t {
        float32x4_t(core::array::from_fn(|i| a.0[i] * b.0[i]))
    }
    pub(crate) fn vfmaq_f32(acc: float32x4_t, a: float32x4_t, b: float32x4_t) -> float32x4_t {
        float32x4_t(core::array::from_fn(|i| a.0[i].mul_add(b.0[i], acc.0[i])))
    }
    pub(crate) fn vaddq_f32(a: float32x4_t, b: float32x4_t) -> float32x4_t {
        float32x4_t(core::array::from_fn(|i| a.0[i] + b.0[i]))
    }
    pub(crate) fn vaddvq_f32(a: float32x4_t) -> f32 {
        a.0.iter().sum()
    }
}

fn build_iq4nl_fixture(out_d: usize, nb: usize) -> Vec<u8> {
    let mut w = Vec::with_capacity(out_d * nb * IQ4_NL_BLOCK_BYTES);
    let scales: [u16; 4] = [0x3800, 0x3C00, 0xB800, 0x3400];
    for r in 0..out_d {
        for b in 0..nb {
            w.extend_from_slice(&scales[(r + b) % 4].to_le_bytes());
            for j in 0..16 {
                let lo = ((r * 5 + b * 3 + j) & 0x0F) as u8;
                let hi = ((r * 7 + b * 11 + (15 - j)) & 0x0F) as u8;
                w.push(lo | (hi << 4));
            }
        }
    }
    w
}

fn make_acts(in_d: usize) -> Vec<f32> {
    (0..in_d).map(|i| ((i % 19) as f32 - 9.0) * 0.125).collect()
}

#[test]
fn neon_iq4nl_entry_rejects_bad_shapes() {
    let assert_bad = |res: crate::error::Result<()>, expect: &str| match res {
        Err(RealizarError::InvalidShape { reason }) => {
            assert_eq!(reason, expect, "unexpected InvalidShape reason");
        },
        other => panic!("expected InvalidShape({expect:?}), got {other:?}"),
    };
    let x32 = [1.0f32; 32];
    let mut o1 = [0.0f32; 1];
    assert_bad(
        iq4nl_f32_matvec4_neon_into(&[0u8; 17], &x32, (32, 1), &mut o1),
        "bad iq4_nl shape: 17/32/1 (32x1)",
    );
    assert_bad(
        iq4nl_f32_matvec4_neon_into(&[], &[], (0, 1), &mut o1),
        "bad iq4_nl shape: 0/0/1 (0x1)",
    );
    assert_bad(
        iq4nl_f32_matvec4_neon_into(&[], &x32, (32, 0), &mut []),
        "bad iq4_nl shape: 0/32/0 (32x0)",
    );
    assert_bad(
        iq4nl_f32_matvec4_neon_into(&[0u8; 18], &x32[..31], (32, 1), &mut o1),
        "bad iq4_nl shape: 18/31/1 (32x1)",
    );
    assert_bad(
        iq4nl_f32_matvec4_neon_into(&[0u8; 18], &[1.0f32; 33], (32, 1), &mut o1),
        "bad iq4_nl shape: 18/33/1 (32x1)",
    );
    assert_bad(
        iq4nl_f32_matvec4_neon_into(&[0u8; 18], &x32, (32, 1), &mut [0.0f32; 2]),
        "bad iq4_nl shape: 18/32/2 (32x1)",
    );
    // For in_d=31, nb=31/32=0 => need=0, so w=&[] matches `need` and ONLY `!in_d.is_multiple_of(32)` rejects.
    assert_bad(
        iq4nl_f32_matvec4_neon_into(&[], &[1.0f32; 31], (31, 1), &mut o1),
        "bad iq4_nl shape: 0/31/1 (31x1)",
    );
    // For in_d=33, nb=33/32=1 => need=18, so w=&[0u8; 18] matches `need` and ONLY `!in_d.is_multiple_of(32)` rejects.
    assert_bad(
        iq4nl_f32_matvec4_neon_into(&[0u8; 18], &[1.0f32; 33], (33, 1), &mut o1),
        "bad iq4_nl shape: 18/33/1 (33x1)",
    );
}

#[test]
fn neon_iq4nl_matvec4_matches_dequant_across_dims_and_tbl_count() {
    for &nb in &[1usize, 2, 3] {
        let in_d = nb * IQ4_NL_BLOCK_ELEMS;
        let acts = make_acts(in_d);
        let rb = nb * IQ4_NL_BLOCK_BYTES;
        for &out_d in &[1usize, 2, 3, 4, 5, 6, 7, 8, 10] {
            let w = build_iq4nl_fixture(out_d, nb);
            let mut got = vec![f32::NAN; out_d];
            #[cfg(not(target_arch = "aarch64"))]
            neon_shim::reset_tbls();
            iq4nl_f32_matvec4_neon_into(&w, &acts, (in_d, out_d), &mut got).unwrap();
            #[cfg(not(target_arch = "aarch64"))]
            assert_eq!(neon_shim::tbl_count(), 2 * out_d * nb);
            for (r, &g) in got.iter().enumerate() {
                let deq = dequantize_iq4_nl(&w[r * rb..(r + 1) * rb]).unwrap();
                let exp: f32 = deq.iter().zip(&acts).map(|(&a, &b)| a * b).sum();
                let tol = 1e-5 * (1.0 + exp.abs());
                assert!(
                    (g - exp).abs() <= tol,
                    "nb={nb} out_d={out_d} r={r}: got={g} exp={exp} tol={tol}"
                );
            }
        }
    }
}

#[test]
fn neon_literal_iq4nl_oracle_exercises_all_16_kvalues_and_lane_order() {
    // Independent hand-computed oracle (does NOT call dequantize_iq4_nl):
    // Byte j in 0..16: low nibble = j (KVALUES_IQ4NL[0..16]), high nibble = 15 - j.
    // x[j] = +(j + 1) for j in 0..16, x[j + 16] = -(j + 1) for j in 0..16.
    // Low sum = 4135, High sum = 5733 -> unscaled = 9868;
    // d = 0.5 (0x3800) -> 4934.0; d = -0.25 (0xB400) -> -2467.0.
    let blk = |d_bits: u16| -> [u8; IQ4_NL_BLOCK_BYTES] {
        let mut b = [0u8; IQ4_NL_BLOCK_BYTES];
        b[0..2].copy_from_slice(&d_bits.to_le_bytes());
        for j in 0..16 {
            b[2 + j] = (j as u8) | (((15 - j) as u8) << 4);
        }
        b
    };
    let mut w = Vec::with_capacity(5 * IQ4_NL_BLOCK_BYTES);
    for &db in &[0x3800u16, 0xB400, 0x3800, 0xB400, 0x3800] {
        w.extend_from_slice(&blk(db));
    }
    let mut x = [0.0f32; 32];
    for j in 0..16 {
        x[j] = (j + 1) as f32;
        x[j + 16] = -((j + 1) as f32);
    }
    let mut out = [f32::NAN; 5];
    iq4nl_f32_matvec4_neon_into(&w, &x, (32, 5), &mut out).unwrap();
    assert_eq!(out, [4934.0, -2467.0, 4934.0, -2467.0, 4934.0]);
}

#[test]
fn qmat_and_qexperts_iq4nl_match_dequant_and_skip_q4k() {
    use crate::qwen4_qmat::{QExperts, QMat};

    let cols = 64usize;
    let nb = cols / IQ4_NL_BLOCK_ELEMS;
    let rb = nb * IQ4_NL_BLOCK_BYTES;
    let x = make_acts(cols);
    for &rows in &[1usize, 2, 3, 4, 5, 6, 8] {
        let w = build_iq4nl_fixture(rows, nb);
        let qm = QMat::new("test.neon_iq4nl", 20, &[rows as u64, cols as u64], &w).unwrap();
        let got = qm.matvec(&x).unwrap();
        for (r, &g) in got.iter().enumerate() {
            let deq = dequantize_iq4_nl(&w[r * rb..(r + 1) * rb]).unwrap();
            let exp: f32 = deq.iter().zip(&x).map(|(&a, &b)| a * b).sum();
            let tol = 1e-5 * (1.0 + exp.abs());
            assert!(
                (g - exp).abs() <= tol,
                "rows={rows} r={r}: got={g} exp={exp}"
            );
        }
    }

    let exp_w = build_iq4nl_fixture(12, nb);
    let experts = QExperts::new("test.neon_exp_iq4nl", 20, &[3, 4, cols as u64], &exp_w).unwrap();
    let exp_out = experts.expert(1).unwrap().matvec(&x).unwrap();
    for (local_r, &g) in exp_out.iter().enumerate() {
        let global_r = 4 + local_r;
        let deq = dequantize_iq4_nl(&exp_w[global_r * rb..(global_r + 1) * rb]).unwrap();
        let exp: f32 = deq.iter().zip(&x).map(|(&a, &b)| a * b).sum();
        let tol = 1e-5 * (1.0 + exp.abs());
        assert!(
            (g - exp).abs() <= tol,
            "expert(1) row {local_r}: got={g} exp={exp}"
        );
    }

    // Nonzero Q4_K (qtype=12) must not route through neon_iq4nl_matvec4
    let mut raw_q4k = vec![0u8; 4 * 144];
    for r in 0..4 {
        let b = r * 144;
        raw_q4k[b..b + 2].copy_from_slice(&0x3C00u16.to_le_bytes());
        raw_q4k[b + 4..b + 8].fill(1);
        raw_q4k[b + 16..b + 144].fill(0x55);
    }
    let qm_q4k = QMat::new("test.q4k", 12, &[4, 256], &raw_q4k).unwrap();
    #[cfg(not(target_arch = "aarch64"))]
    neon_shim::reset_tbls();
    let got_q4k = qm_q4k.matvec(&vec![1.0f32; 256]).unwrap();
    #[cfg(not(target_arch = "aarch64"))]
    assert_eq!(neon_shim::tbl_count(), 0);
    assert!(got_q4k.iter().all(|v| v.abs() > 1.0));
}
