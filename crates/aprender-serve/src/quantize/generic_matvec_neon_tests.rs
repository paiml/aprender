use super::super::dequant::{
    dequantize_q4_0, dequantize_q4_k, dequantize_q5_k, dequantize_q6_k, dequantize_q8_0,
};
use super::super::format_trait::{Q4_0Fmt, Q8_0Fmt, QuantBlockFormat, QuantFamily, Q4K, Q5K, Q6K};
use super::{
    generic_parallel_matvec_into, neon_chunk_byte_range, neon_matvec4_dispatch,
    neon_matvec4_parallel_into, neon_matvec4_parallel_with, select_neon_kernel,
    should_parallelize_neon, NeonMatvec4Kernel,
};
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
        if d_off == 0 && sb_bytes >= 144 {
            row[2..4].copy_from_slice(&half_one);
        }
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
    assert!(neon_matvec4_parallel_into::<Q4K>(&[], &[], (0, 4), &mut out).is_none());
    assert!(neon_matvec4_parallel_into::<Q4K>(&[], &[], (256, 0), &mut out).is_none());
    assert!(neon_matvec4_parallel_into::<UnknownFmt>(
        &[0u8; 99],
        &[0.0; 32],
        (32, 1),
        &mut out[..1]
    )
    .is_none());
    // Short weight or short output returns Err instead of panicking.
    assert!(
        neon_matvec4_parallel_into::<Q4K>(&[0u8; 100], &[0.0; 256], (256, 4), &mut out)
            .expect("some")
            .is_err()
    );
    assert!(neon_matvec4_parallel_into::<Q4K>(
        &[0u8; 4 * 144],
        &[0.0; 256],
        (256, 4),
        &mut out[..3]
    )
    .expect("some")
    .is_err());
}

#[test]
fn neon_parallel_policy_chunk_counts_and_error_propagation() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    assert_eq!(
        select_neon_kernel::<Q4_0Fmt>(),
        Some(NeonMatvec4Kernel::Q40)
    );
    assert_eq!(
        select_neon_kernel::<Q8_0Fmt>(),
        Some(NeonMatvec4Kernel::Q80)
    );
    assert_eq!(select_neon_kernel::<Q4K>(), Some(NeonMatvec4Kernel::Q4K));
    assert_eq!(select_neon_kernel::<Q5K>(), Some(NeonMatvec4Kernel::Q5K));
    assert_eq!(select_neon_kernel::<Q6K>(), Some(NeonMatvec4Kernel::Q6K));
    assert_eq!(select_neon_kernel::<UnknownFmt>(), None);

    assert!(!should_parallelize_neon(0));
    assert!(!should_parallelize_neon(255));
    assert!(should_parallelize_neon(256));
    assert!(should_parallelize_neon(301));

    assert_eq!(neon_chunk_byte_range(0, 64, 144), (0, 64 * 144));
    assert_eq!(neon_chunk_byte_range(1, 64, 144), (64 * 144, 128 * 144));
    assert_eq!(neon_chunk_byte_range(4, 45, 144), (256 * 144, 301 * 144));

    let x = vec![0.0f32; 256];
    for &(rows, expected_calls) in &[(255usize, 1usize), (256, 4), (301, 5)] {
        let w = vec![0u8; rows * 144];
        let mut out = vec![0.0f32; rows];
        let calls = AtomicUsize::new(0);
        let res =
            neon_matvec4_parallel_with::<Q4K, _>(&w, &x, (256, rows), &mut out, |k, _, _, _, _| {
                assert_eq!(k, NeonMatvec4Kernel::Q4K);
                calls.fetch_add(1, Ordering::Relaxed);
                Ok(())
            });
        assert!(res.expect("some").is_ok());
        assert_eq!(calls.load(Ordering::Relaxed), expected_calls, "rows={rows}");
    }

    // Exercise parallel try_for_each error propagation on chunk failure.
    let w = vec![0u8; 301 * 144];
    let mut out = vec![0.0f32; 301];
    let err_res =
        neon_matvec4_parallel_with::<Q4K, _>(&w, &x, (256, 301), &mut out, |_, _, _, d, _| {
            if d.1 == 45 {
                Err(crate::error::RealizarError::InvalidShape {
                    reason: "injected tail error".into(),
                })
            } else {
                Ok(())
            }
        });
    assert!(err_res.expect("some").is_err());
}

#[test]
fn generic_parallel_matvec_parallelizes_all_5_formats_across_midi_tiles() {
    #[cfg(not(target_arch = "aarch64"))]
    let _g = crate::quantize::neon_iq4xs_matvec4::tests::ForceNeonGuard::enable();

    // 301 >= PARALLEL_THRESHOLD (256), 301 % MIDI_TILE_M (64) == 45, and 45 % 4 == 1 (ragged tail).
    let rows = 301usize;
    let x32: Vec<f32> = (0..32).map(|i| (i as f32 - 15.0) * 0.05).collect();
    let x256: Vec<f32> = (0..256).map(|i| (i as f32 * 0.11).sin() * 0.25).collect();

    assert_matvec_matches::<Q4_0Fmt>(&synth_blocks(rows, 18, 0), &x32, rows, dequantize_q4_0);
    assert_matvec_matches::<Q8_0Fmt>(&synth_blocks(rows, 34, 0), &x32, rows, dequantize_q8_0);
    assert_matvec_matches::<Q4K>(&synth_blocks(rows, 144, 0), &x256, rows, dequantize_q4_k);
    assert_matvec_matches::<Q5K>(&synth_blocks(rows, 176, 0), &x256, rows, dequantize_q5_k);
    assert_matvec_matches::<Q6K>(&synth_blocks(rows, 210, 208), &x256, rows, dequantize_q6_k);
}

#[test]
fn fused_q4k_parallel_matvec_routes_through_neon_fp32_path_and_rejects_short_weights() {
    #[cfg(not(target_arch = "aarch64"))]
    let _g = crate::quantize::neon_iq4xs_matvec4::tests::ForceNeonGuard::enable();

    // Outlier at index 0 (100.0) + small values (0.05) in indices 1..256:
    // Q8K quantization zeroes out 0.05 (|q| = round(0.05 / (100/127)) = 0) with large error,
    // whereas NEON FP32 matvec4 preserves full FP32 precision (<= 1e-3).
    let mut x = vec![0.05f32; 256];
    x[0] = 100.0;
    for &rows in &[9usize, 301usize] {
        let w = synth_blocks(rows, 144, 0);
        let mut got = vec![-999.0f32; rows];
        crate::quantize::fused_q4k_parallel_matvec_into(&w, &x, 256, rows, &mut got)
            .expect("fused_q4k neon");
        for (r, &g) in got.iter().enumerate() {
            let dq = dequantize_q4_k(&w[r * 144..(r + 1) * 144]).expect("dequant");
            let exp: f32 = dq.iter().zip(x.iter()).map(|(&a, &b)| a * b).sum();
            assert!(
                (g - exp).abs() <= 1e-3 * exp.abs().max(1.0),
                "fused_q4k neon row {r} (rows={rows}): got={g} exp={exp}"
            );
        }
    }

    // Up-front weight length validation rejects truncated buffer.
    let mut out = vec![0.0f32; 4];
    assert!(
        crate::quantize::fused_q4k_parallel_matvec_into(&[0u8; 100], &x, 256, 4, &mut out).is_err()
    );
}

#[cfg(not(target_arch = "aarch64"))]
#[test]
fn fused_q4k_parallel_matvec_uses_q8k_path_when_neon_guard_is_disabled() {
    // Without ForceNeonGuard on non-aarch64, neon_matvec4_enabled() is false so the Q8K path runs
    // (quantizing 0.05 to 0 under the 100.0 outlier, > 1.0 error). Kills `if neon_matvec4_enabled()` -> `if true`.
    let mut x = vec![0.05f32; 256];
    x[0] = 100.0;
    let w = synth_blocks(9, 144, 0);
    let mut got = vec![-999.0f32; 9];
    crate::quantize::fused_q4k_parallel_matvec_into(&w, &x, 256, 9, &mut got)
        .expect("fused_q4k q8k");
    let dq = dequantize_q4_k(&w[..144]).expect("dequant");
    let exp: f32 = dq.iter().zip(x.iter()).map(|(&a, &b)| a * b).sum();
    assert!(
        (got[0] - exp).abs() > 1.0,
        "expected Q8K quantization error (> 1.0) without ForceNeonGuard, got={} exp={}",
        got[0],
        exp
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

#[test]
fn neon_parallel_handles_multi_superblock_oversized_buffers_and_overflow() {
    // Multi-superblock (in_dim=512 -> 2 superblocks) and non-multiple (in_dim=300 -> 2 superblocks)
    // plus oversized w and out buffers (tail of out must stay untouched).
    for in_dim in [512usize, 300] {
        let rows = 260usize;
        let sb_per_row = in_dim.div_ceil(256);
        let row_bytes = sb_per_row * 144;
        let needed = rows * row_bytes;
        let mut w = synth_blocks(rows * sb_per_row, 144, 0);
        w.extend_from_slice(&vec![0xAAu8; 256]); // oversized weight tail
        let x: Vec<f32> = (0..in_dim).map(|i| (i as f32 * 0.03).cos() * 0.2).collect();
        let mut out = vec![-777.0f32; rows + 13]; // oversized output tail

        let chunks = std::sync::atomic::AtomicUsize::new(0);
        let res = super::neon_matvec4_parallel_with::<Q4K, _>(
            &w,
            &x,
            (in_dim, rows),
            &mut out,
            |_k, w_chunk, acts_chunk, d, out_chunk| {
                assert_eq!(w_chunk.len(), d.1 * row_bytes);
                assert_eq!(acts_chunk.len(), in_dim);
                assert_eq!(out_chunk.len(), d.1);
                out_chunk.fill(1.0);
                chunks.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                Ok(())
            },
        )
        .expect("Q4K selected");
        assert!(res.is_ok(), "in_dim={in_dim} failed: {res:?}");
        assert_eq!(chunks.load(std::sync::atomic::Ordering::Relaxed), 5); // 4*64 + 4
        assert!(out[..rows].iter().all(|&v| v == 1.0));
        assert!(out[rows..].iter().all(|&v| v == -777.0));

        // Short acts slice rejected up front
        let mut out_short = vec![0.0f32; rows];
        let short_acts = super::neon_matvec4_parallel_with::<Q4K, _>(
            &w,
            &x[..in_dim - 1],
            (in_dim, rows),
            &mut out_short,
            |_, _, _, _, _| Ok(()),
        )
        .expect("Q4K selected");
        assert!(short_acts.is_err());
    }

    // Overflow in bytes_per_row / needed must return Err(InvalidShape) rather than wrapping to 0
    let mut out = vec![0.0f32; 4];
    let overflow = super::neon_matvec4_parallel_with::<Q4K, _>(
        &[],
        &[],
        (usize::MAX, 4),
        &mut out,
        |_, _, _, _, _| Ok(()),
    )
    .expect("Q4K selected");
    assert!(overflow.is_err());
}
