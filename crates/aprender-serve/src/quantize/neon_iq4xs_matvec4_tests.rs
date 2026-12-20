use super::*;
use crate::error::RealizarError;
use crate::quantize::iq4_xs::{dequantize_iq4_xs, IQ4_XS_BLOCK_BYTES, IQ4_XS_BLOCK_ELEMS};
use core::cell::Cell;

std::thread_local! {
    static NEON_IQ4XS_CALLS: Cell<usize> = const { Cell::new(0) };
    #[cfg(not(target_arch = "aarch64"))]
    static FORCE_NEON_IQ4: Cell<bool> = const { Cell::new(false) };
}
#[cfg(not(target_arch = "aarch64"))]
pub(crate) fn force_neon_iq4() -> bool {
    FORCE_NEON_IQ4.with(Cell::get)
}
#[cfg(not(target_arch = "aarch64"))]
pub(crate) struct ForceNeonGuard;
#[cfg(not(target_arch = "aarch64"))]
impl ForceNeonGuard {
    pub(crate) fn enable() -> Self {
        FORCE_NEON_IQ4.with(|c| c.set(true));
        Self
    }
}
#[cfg(not(target_arch = "aarch64"))]
impl Drop for ForceNeonGuard {
    fn drop(&mut self) {
        FORCE_NEON_IQ4.with(|c| c.set(false));
    }
}
pub(super) fn bump_calls() {
    NEON_IQ4XS_CALLS.with(|c| c.set(c.get() + 1));
}
fn reset_calls() {
    NEON_IQ4XS_CALLS.with(|c| c.set(0));
}
fn call_count() -> usize {
    NEON_IQ4XS_CALLS.with(Cell::get)
}

/// Software ARM64 NEON intrinsic shim so `imp::run`, `sub_dot`, `sb_scales`, and `dot16`
/// execute line-for-line on x86_64 host CI while real hardware NEON executes on `aarch64`.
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

fn build_iq4xs_fixture(out_d: usize, nsb: usize) -> Vec<u8> {
    let mut w = Vec::with_capacity(out_d * nsb * IQ4_XS_BLOCK_BYTES);
    let scales: [u16; 4] = [0x3800, 0x3C00, 0xB800, 0x3400];
    for r in 0..out_d {
        for sb in 0..nsb {
            w.extend_from_slice(&scales[(r + sb) % 4].to_le_bytes());
            // Asymmetric 16-bit `scales_h` (`lo != hi`) so wrong-half shift mutants fail.
            let sh = 0xB1E4u16.rotate_left(((r + sb) * 3) as u32);
            w.extend_from_slice(&sh.to_le_bytes());
            for k in 0..4 {
                w.push(
                    (((r * 3 + sb * 5 + k * 7) & 0x0F) | (((r + sb + k * 5) & 0x0F) << 4)) as u8,
                );
            }
            for ib in 0..8 {
                for j in 0..16 {
                    let lo = ((r * 5 + sb * 3 + ib * 7 + j) & 0x0F) as u8;
                    let hi = ((r * 7 + sb * 11 + ib * 5 + (15 - j)) & 0x0F) as u8;
                    w.push(lo | (hi << 4));
                }
            }
        }
    }
    w
}

fn make_acts(in_d: usize) -> Vec<f32> {
    (0..in_d)
        .map(|i| ((i % 23) as f32 - 11.0) * 0.125)
        .collect()
}

#[test]
fn neon_iq4xs_entry_rejects_bad_shapes() {
    let assert_bad = |res: crate::error::Result<()>, expect: &str| match res {
        Err(RealizarError::InvalidShape { reason }) => {
            assert_eq!(reason, expect, "unexpected InvalidShape reason");
        },
        other => panic!("expected InvalidShape({expect:?}), got {other:?}"),
    };
    let x256 = [1.0f32; 256];
    let mut o1 = [0.0f32; 1];
    assert_bad(
        iq4xs_f32_matvec4_neon_into(&[0u8; 135], &x256, (256, 1), &mut o1),
        "bad iq4_xs shape: 135/256/1 (256x1)",
    );
    assert_bad(
        iq4xs_f32_matvec4_neon_into(&[], &[], (0, 1), &mut o1),
        "bad iq4_xs shape: 0/0/1 (0x1)",
    );
    assert_bad(
        iq4xs_f32_matvec4_neon_into(&[], &x256, (256, 0), &mut []),
        "bad iq4_xs shape: 0/256/0 (256x0)",
    );
    assert_bad(
        iq4xs_f32_matvec4_neon_into(&[0u8; 136], &x256[..255], (256, 1), &mut o1),
        "bad iq4_xs shape: 136/255/1 (256x1)",
    );
    assert_bad(
        iq4xs_f32_matvec4_neon_into(&[0u8; 136], &[1.0f32; 257], (256, 1), &mut o1),
        "bad iq4_xs shape: 136/257/1 (256x1)",
    );
    assert_bad(
        iq4xs_f32_matvec4_neon_into(&[0u8; 136], &x256, (256, 1), &mut [0.0f32; 2]),
        "bad iq4_xs shape: 136/256/2 (256x1)",
    );
    // For in_d=255, nsb=255/256=0 => need=0, so w=&[] matches `need` and ONLY `!in_d.is_multiple_of(256)` rejects.
    assert_bad(
        iq4xs_f32_matvec4_neon_into(&[], &[1.0f32; 255], (255, 1), &mut o1),
        "bad iq4_xs shape: 0/255/1 (255x1)",
    );
    // For in_d=257, nsb=257/256=1 => need=136, so w=&[0u8; 136] matches `need` and ONLY `!in_d.is_multiple_of(256)` rejects.
    assert_bad(
        iq4xs_f32_matvec4_neon_into(&[0u8; 136], &[1.0f32; 257], (257, 1), &mut o1),
        "bad iq4_xs shape: 136/257/1 (257x1)",
    );
}

#[test]
fn neon_iq4xs_matvec4_matches_dequant_across_dims_and_tbl_count() {
    for &nsb in &[1usize, 2] {
        let in_d = nsb * IQ4_XS_BLOCK_ELEMS;
        let acts = make_acts(in_d);
        let rb = nsb * IQ4_XS_BLOCK_BYTES;
        for &out_d in &[1usize, 2, 3, 4, 5, 6, 7, 8, 10] {
            let w = build_iq4xs_fixture(out_d, nsb);
            let mut got = vec![f32::NAN; out_d];
            #[cfg(not(target_arch = "aarch64"))]
            neon_shim::reset_tbls();
            iq4xs_f32_matvec4_neon_into(&w, &acts, (in_d, out_d), &mut got).unwrap();
            #[cfg(not(target_arch = "aarch64"))]
            assert_eq!(neon_shim::tbl_count(), 16 * out_d * nsb);
            for (r, &g) in got.iter().enumerate() {
                let deq = dequantize_iq4_xs(&w[r * rb..(r + 1) * rb]).unwrap();
                let exp: f32 = deq.iter().zip(&acts).map(|(&a, &b)| a * b).sum();
                let tol = 1e-5 * (1.0 + exp.abs());
                assert!(
                    (g - exp).abs() <= tol,
                    "nsb={nsb} out_d={out_d} r={r}: got={g} exp={exp} tol={tol}"
                );
            }
        }
    }
}

#[test]
fn neon_literal_iq4xs_oracle_exercises_scales_h_and_all_16_kvalues() {
    // Independent hand-computed oracle (does NOT call dequantize_iq4_xs):
    // Asymmetric `scales_h = 0x1BE4` (`lo=0xE4 != hi=0x1B`): 2-bit pairs = [0,1,2,3,3,2,1,0].
    // `scales_l = [0x21, 0x43, 0x65, 0x87]` -> lo nibbles [1,2,3,4,5,6,7,8].
    // 6-bit ls = [1, 18, 35, 52, 53, 38, 23, 8] -> (ls - 32) = [-31,-14,+3,+20,+21,+6,-9,-24].
    // Weighted by (ib + 1): sum_{ib=0..8} (ib+1)*(ls[ib]-32) = -84;
    // per-sub-block unscaled dot = 9868 -> total = -84 * 9868 = -828912.
    // d = 0.25 (0x3400) -> -207228.0; d = -0.5 (0xB800) -> +414456.0.
    let sb = |d_bits: u16| -> [u8; IQ4_XS_BLOCK_BYTES] {
        let mut b = [0u8; IQ4_XS_BLOCK_BYTES];
        b[0..2].copy_from_slice(&d_bits.to_le_bytes());
        b[2..4].copy_from_slice(&0x1BE4u16.to_le_bytes());
        b[4..8].copy_from_slice(&[0x21, 0x43, 0x65, 0x87]);
        for ib in 0..8 {
            for j in 0..16 {
                b[8 + ib * 16 + j] = (j as u8) | (((15 - j) as u8) << 4);
            }
        }
        b
    };
    let mut w = Vec::with_capacity(5 * IQ4_XS_BLOCK_BYTES);
    for &db in &[0x3400u16, 0xB800, 0x3400, 0xB800, 0x3400] {
        w.extend_from_slice(&sb(db));
    }
    let mut x = [0.0f32; 256];
    for ib in 0..8 {
        let w_ib = (ib + 1) as f32;
        for j in 0..16 {
            x[ib * 32 + j] = (j + 1) as f32 * w_ib;
            x[ib * 32 + 16 + j] = -((j + 1) as f32 * w_ib);
        }
    }
    let mut out = [f32::NAN; 5];
    iq4xs_f32_matvec4_neon_into(&w, &x, (256, 5), &mut out).unwrap();
    assert_eq!(out, [-207228.0, 414456.0, -207228.0, 414456.0, -207228.0]);
}

#[test]
fn qmat_and_qexperts_iq4xs_match_dequant_and_skip_other_dtypes() {
    use crate::qwen4_qmat::{QExperts, QMat};

    #[cfg(not(target_arch = "aarch64"))]
    let _guard = ForceNeonGuard::enable();
    let cols = 512usize;
    let nsb = cols / IQ4_XS_BLOCK_ELEMS;
    let rb = nsb * IQ4_XS_BLOCK_BYTES;
    let x = make_acts(cols);
    for &rows in &[1usize, 2, 3, 4, 5, 6, 8] {
        let w = build_iq4xs_fixture(rows, nsb);
        let qm = QMat::new("test.neon_iq4xs", 23, &[rows as u64, cols as u64], &w).unwrap();
        // Exercises the production QMat::matvec dispatch arm on BOTH x86_64 and aarch64;
        // deleting the arm or the Dtype::Iq4Xs match fails call_count() == 1 on x86_64 CI.
        reset_calls();
        #[cfg(not(target_arch = "aarch64"))]
        neon_shim::reset_tbls();
        let got = qm.matvec(&x).unwrap();
        assert_eq!(
            call_count(),
            1,
            "QMat::matvec must route IQ4_XS through NEON"
        );
        #[cfg(not(target_arch = "aarch64"))]
        assert_eq!(neon_shim::tbl_count(), 16 * rows * nsb);
        for (r, &g) in got.iter().enumerate() {
            let deq = dequantize_iq4_xs(&w[r * rb..(r + 1) * rb]).unwrap();
            let exp: f32 = deq.iter().zip(&x).map(|(&a, &b)| a * b).sum();
            let tol = 1e-5 * (1.0 + exp.abs());
            assert!(
                (g - exp).abs() <= tol,
                "rows={rows} r={r}: got={g} exp={exp}"
            );
        }
    }

    let exp_w = build_iq4xs_fixture(12, nsb);
    let experts = QExperts::new("test.neon_exp_iq4xs", 23, &[3, 4, cols as u64], &exp_w).unwrap();
    reset_calls();
    #[cfg(not(target_arch = "aarch64"))]
    neon_shim::reset_tbls();
    let exp_out = experts.expert(1).unwrap().matvec(&x).unwrap();
    assert_eq!(
        call_count(),
        1,
        "QExperts::expert(1).matvec must route IQ4_XS through NEON"
    );
    #[cfg(not(target_arch = "aarch64"))]
    assert_eq!(neon_shim::tbl_count(), 16 * 4 * nsb);
    for (local_r, &g) in exp_out.iter().enumerate() {
        let global_r = 4 + local_r;
        let deq = dequantize_iq4_xs(&exp_w[global_r * rb..(global_r + 1) * rb]).unwrap();
        let exp: f32 = deq.iter().zip(&x).map(|(&a, &b)| a * b).sum();
        let tol = 1e-5 * (1.0 + exp.abs());
        assert!(
            (g - exp).abs() <= tol,
            "expert(1) row {local_r}: got={g} exp={exp}"
        );
    }

    // Nonzero Q4_K (qtype=12) and IQ4_NL (qtype=20) must not route through neon_iq4xs_matvec4
    let mut raw_q4k = vec![0u8; 4 * 144];
    for r in 0..4 {
        let b = r * 144;
        raw_q4k[b..b + 2].copy_from_slice(&0x3C00u16.to_le_bytes());
        raw_q4k[b + 4..b + 8].fill(1);
        raw_q4k[b + 16..b + 144].fill(0x55);
    }
    let qm_q4k = QMat::new("test.q4k", 12, &[4, 256], &raw_q4k).unwrap();
    reset_calls();
    #[cfg(not(target_arch = "aarch64"))]
    neon_shim::reset_tbls();
    let got_q4k = qm_q4k.matvec(&vec![1.0f32; 256]).unwrap();
    assert_eq!(call_count(), 0);
    #[cfg(not(target_arch = "aarch64"))]
    assert_eq!(neon_shim::tbl_count(), 0);
    assert!(got_q4k.iter().all(|v| v.abs() > 1.0));

    let mut raw_iq4nl = vec![0u8; 4 * 18];
    for r in 0..4 {
        let b = r * 18;
        raw_iq4nl[b..b + 2].copy_from_slice(&0x3C00u16.to_le_bytes());
        raw_iq4nl[b + 2..b + 18].fill(0xFF);
    }
    let qm_iq4nl = QMat::new("test.iq4nl", 20, &[4, 32], &raw_iq4nl).unwrap();
    reset_calls();
    #[cfg(not(target_arch = "aarch64"))]
    neon_shim::reset_tbls();
    let got_iq4nl = qm_iq4nl.matvec(&vec![1.0f32; 32]).unwrap();
    assert_eq!(call_count(), 0);
    #[cfg(not(target_arch = "aarch64"))]
    assert_eq!(neon_shim::tbl_count(), 0);
    assert!(got_iq4nl.iter().all(|v| v.abs() > 1.0));
}
