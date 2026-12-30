use super::super::dequant::{
    dequantize_q4_0, dequantize_q4_k, dequantize_q5_k, dequantize_q6_k, dequantize_q8_0,
};
use super::super::format_trait::{Q4_0Fmt, Q8_0Fmt, QuantBlockFormat, QuantFamily, Q4K, Q5K, Q6K};
use super::{generic_parallel_matvec_into, neon_matvec4_dispatch};
use crate::error::Result;

fn panic_dot(_: &[u8], _: &[f32]) -> Result<f32> {
    panic!("generic_parallel_matvec_into must route through NEON matvec4, not scalar dot_fn");
}

struct UnknownFmt;
impl QuantBlockFormat for UnknownFmt {
    const FORMAT_ID: &'static str = "UNKNOWN";
    const FAMILY: QuantFamily = QuantFamily::Simple;
    const ELEMENTS_PER_SUPERBLOCK: usize = 32;
    const SUPERBLOCK_BYTES: usize = 99;
    const SUBBLOCKS_PER_SUPERBLOCK: usize = 1;
    const ELEMENTS_PER_SUBBLOCK: usize = 32;
    const QUANT_BITS: u8 = 4;
    const HAS_DMIN: bool = false;
    const QUANT_SIGNED: bool = false;
    const ZERO_OFFSET: i32 = 0;
    const ULP_TOLERANCE: u32 = 1;
    const BITS_PER_WEIGHT: f32 = 4.0;
    const D_OFFSET: usize = 0;
    const DMIN_OFFSET: usize = 0;
    const SCALES_OFFSET: usize = 0;
    const SCALES_BYTES: usize = 0;
    const QS_OFFSET: usize = 0;
    const QS_BYTES: usize = 0;
    fn read_d(_: &[u8]) -> f32 {
        0.0
    }
    fn read_dmin(_: &[u8]) -> f32 {
        0.0
    }
    fn extract_subblock_scale(_: &[u8], _: usize) -> f32 {
        0.0
    }
    fn extract_subblock_min(_: &[u8], _: usize) -> f32 {
        0.0
    }
    fn dequant_value(_: &[u8], _: usize) -> f32 {
        0.0
    }
}

fn synth_blocks(rows: usize, sb_bytes: usize, d_off: usize) -> Vec<u8> {
    let mut w = vec![0u8; rows * sb_bytes];
    let half_one = half::f16::from_f32(0.125).to_le_bytes();
    for r in 0..rows {
        let row = &mut w[r * sb_bytes..(r + 1) * sb_bytes];
        for (i, b) in row.iter_mut().enumerate() {
            *b = ((r * 29 + i * 13 + 7) & 0x7F) as u8;
        }
        row[d_off..d_off + 2].copy_from_slice(&half_one);
    }
    w
}

fn assert_matvec_matches<F: QuantBlockFormat>(
    w: &[u8],
    x: &[f32],
    rows: usize,
    dequant: fn(&[u8]) -> Result<Vec<f32>>,
) {
    let mut got = vec![-999.0f32; rows];
    generic_parallel_matvec_into::<F>(w, x, x.len(), rows, &mut got, panic_dot).expect("neon");
    let sb = F::SUPERBLOCK_BYTES;
    for (r, &g) in got.iter().enumerate() {
        let dq = dequant(&w[r * sb..(r + 1) * sb]).expect("dequant");
        let exp: f32 = dq.iter().zip(x.iter()).map(|(&a, &b)| a * b).sum();
        assert!(
            (g - exp).abs() <= 1e-3 * exp.abs().max(1.0),
            "{} row {r}: got={g} exp={exp}",
            F::FORMAT_ID
        );
    }
}

#[test]
fn generic_parallel_matvec_routes_all_5_formats_through_neon() {
    #[cfg(not(target_arch = "aarch64"))]
    let _g = crate::quantize::neon_iq4xs_matvec4::tests::ForceNeonGuard::enable();

    let x32: Vec<f32> = (0..32).map(|i| (i as f32 - 15.0) * 0.05).collect();
    let x30: Vec<f32> = x32[..30].to_vec();
    let x256: Vec<f32> = (0..256).map(|i| (i as f32 * 0.11).sin() * 0.25).collect();
    let x200: Vec<f32> = x256[..200].to_vec();

    for &rows in &[5usize, 9] {
        let w_q40 = synth_blocks(rows, 18, 0);
        assert_matvec_matches::<Q4_0Fmt>(&w_q40, &x32, rows, dequantize_q4_0);
        assert_matvec_matches::<Q4_0Fmt>(&w_q40, &x30, rows, dequantize_q4_0);

        let w_q80 = synth_blocks(rows, 34, 0);
        assert_matvec_matches::<Q8_0Fmt>(&w_q80, &x32, rows, dequantize_q8_0);
        assert_matvec_matches::<Q8_0Fmt>(&w_q80, &x30, rows, dequantize_q8_0);

        let w_q4k = synth_blocks(rows, 144, 0);
        assert_matvec_matches::<Q4K>(&w_q4k, &x256, rows, dequantize_q4_k);
        assert_matvec_matches::<Q4K>(&w_q4k, &x200, rows, dequantize_q4_k);

        let w_q5k = synth_blocks(rows, 176, 0);
        assert_matvec_matches::<Q5K>(&w_q5k, &x256, rows, dequantize_q5_k);
        assert_matvec_matches::<Q5K>(&w_q5k, &x200, rows, dequantize_q5_k);

        let w_q6k = synth_blocks(rows, 210, 208);
        assert_matvec_matches::<Q6K>(&w_q6k, &x256, rows, dequantize_q6_k);
        assert_matvec_matches::<Q6K>(&w_q6k, &x200, rows, dequantize_q6_k);
    }
}

#[test]
fn neon_matvec4_dispatch_returns_none_for_zero_dims_and_unknown_format() {
    let mut out = [0.0f32; 4];
    assert!(neon_matvec4_dispatch::<Q4K>(&[], &[], (0, 4), &mut out).is_none());
    assert!(neon_matvec4_dispatch::<Q4K>(&[], &[], (256, 0), &mut out).is_none());
    assert!(
        neon_matvec4_dispatch::<UnknownFmt>(&[0u8; 99], &[0.0; 32], (32, 1), &mut out[..1])
            .is_none()
    );
}

std::thread_local! {
    static MAX_ROWS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Called by `neon_matvec4_dispatch`: the most rows one kernel call got on this thread.
pub(super) fn note_rows(rows: usize) {
    MAX_ROWS.with(|m| m.set(m.get().max(rows)));
}

/// A kernel call is one task. Before the tiles, a matrix of any size was ONE call on ONE core.
fn assert_tiled<F: QuantBlockFormat>(d_off: usize) {
    let sb = F::SUPERBLOCK_BYTES;
    let x: Vec<f32> = (0..F::ELEMENTS_PER_SUPERBLOCK)
        .map(|i| (i as f32 * 0.11).sin() * 0.25)
        .collect();
    for rows in [255usize, 256, 515] {
        let w = synth_blocks(rows, sb, d_off);
        let mut whole = vec![0.0f32; rows];
        neon_matvec4_dispatch::<F>(&w, &x, (x.len(), rows), &mut whole)
            .expect("known format")
            .expect("whole");
        // One worker, so that every task runs on this thread and the counter sees it.
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .expect("pool");
        let (got, most) = pool.install(|| {
            #[cfg(not(target_arch = "aarch64"))]
            let _g = crate::quantize::neon_iq4xs_matvec4::tests::ForceNeonGuard::enable();
            let mut got = vec![-999.0f32; rows];
            generic_parallel_matvec_into::<F>(&w, &x, x.len(), rows, &mut got, panic_dot)
                .expect("tiled");
            (got, MAX_ROWS.with(std::cell::Cell::get))
        });
        let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&got), bits(&whole), "{} rows={rows}", F::FORMAT_ID);
        let want = if rows < 256 { rows } else { 64 };
        assert_eq!(
            most,
            want,
            "{} rows={rows}: rows in one kernel call",
            F::FORMAT_ID
        );
    }
}

#[test]
fn neon_matvec_of_a_large_matrix_is_split_into_tiles_with_equal_results() {
    assert_tiled::<Q4_0Fmt>(0);
    assert_tiled::<Q8_0Fmt>(0);
    assert_tiled::<Q4K>(0);
    assert_tiled::<Q5K>(0);
    assert_tiled::<Q6K>(208);
}

#[test]
fn a_large_matrix_of_an_unknown_format_still_falls_back() {
    let mut out = vec![7.0f32; 300];
    let w = vec![0u8; 300 * 99];
    assert!(super::neon_matvec4_tiles::<UnknownFmt>(&w, &[0.0; 32], (32, 300), &mut out).is_none());
    assert!(out.iter().all(|&v| v == 7.0));
}
