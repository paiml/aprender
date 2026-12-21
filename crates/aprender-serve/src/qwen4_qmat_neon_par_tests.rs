use super::QMat;
use std::sync::atomic::{AtomicUsize, Ordering};

fn quant_scale_stride(dtype_tag: u32, row_bytes: usize) -> usize {
    match dtype_tag {
        8 => 34,
        20 => 18,
        12 => 144,
        13 => 176,
        14 => 210,
        23 => 136,
        _ => row_bytes,
    }
}

fn fill_quant_row(row: &mut [u8], r: usize, dtype_tag: u32) {
    for (j, byte) in row.iter_mut().enumerate() {
        *byte = ((r * 13 + j * 7 + dtype_tag as usize) & 0x7F) as u8;
    }
    let stride = quant_scale_stride(dtype_tag, row.len());
    for blk in (0..row.len()).step_by(stride) {
        if dtype_tag == 14 {
            row[blk + 208] = 0x00;
            row[blk + 209] = 0x38;
        } else {
            row[blk] = ((r & 0x3F) as u8) | 0x01;
            row[blk + 1] = 0x38;
            if dtype_tag == 12 || dtype_tag == 13 {
                row[blk + 2] = 0x00;
                row[blk + 3] = 0x34;
            }
        }
    }
}

fn fill_dense_row(row: &mut [u8], r: usize, dtype_tag: u32) {
    if dtype_tag == 0 {
        for (c, chunk) in row.chunks_exact_mut(4).enumerate() {
            let v = ((r as f32) * 0.125 + (c as f32) * 0.03125) - 4.0;
            chunk.copy_from_slice(&v.to_le_bytes());
        }
    } else {
        let (exp, mask, mult) = if dtype_tag == 1 {
            (0x3C00u16, 0x03FF, 7)
        } else {
            (0x3F80u16, 0x007F, 5)
        };
        for (c, chunk) in row.chunks_exact_mut(2).enumerate() {
            let bits = exp | (((r * mult + c) & mask) as u16);
            chunk.copy_from_slice(&bits.to_le_bytes());
        }
    }
}

fn deterministic_bytes(rows: usize, row_bytes: usize, dtype_tag: u32) -> Vec<u8> {
    let mut out = vec![0u8; rows * row_bytes];
    for (r, row) in out.chunks_exact_mut(row_bytes).enumerate() {
        if matches!(dtype_tag, 0 | 1 | 30) {
            fill_dense_row(row, r, dtype_tag);
        } else {
            fill_quant_row(row, r, dtype_tag);
        }
    }
    out
}

fn input_vec(cols: usize) -> Vec<f32> {
    (0..cols).map(|c| ((c % 17) as f32 - 8.0) * 0.125).collect()
}

/// Independent scalar dequantize + f64 dot oracle (bypasses `matvec_neon_tile` dispatch).
fn scalar_oracle(m: &QMat<'_>, x: &[f32]) -> Vec<f32> {
    let mut row_buf = vec![0.0f32; m.cols()];
    (0..m.rows())
        .map(|r| {
            m.decode_row(r, &mut row_buf).unwrap();
            row_buf
                .iter()
                .zip(x)
                .map(|(&w, &a)| (w as f64) * (a as f64))
                .sum::<f64>() as f32
        })
        .collect()
}

#[test]
fn neon_par_tile_boundary_64_serial_vs_65_parallel() {
    assert_eq!(QMat::NEON_PAR_TILE_ROWS, 64);
    let cols = 8usize;
    let x = input_vec(cols);

    // 64 rows: stays on single-tile path (local counter == 0, kills <= -> <).
    let b64 = deterministic_bytes(64, cols * 4, 0);
    let m64 = QMat::new("t64", 0, &[64, cols as u64], &b64).unwrap();
    let (mut got64, mut want64) = (vec![-999.0f32; 64], vec![0.0f32; 64]);
    let c64 = AtomicUsize::new(0);
    m64.matvec_neon_iq4_counted(&x, &mut got64, Some(&c64))
        .unwrap()
        .unwrap();
    assert_eq!(c64.load(Ordering::Relaxed), 0);
    m64.matvec_neon_tile(&b64, &x, &mut want64).unwrap();
    assert_eq!(got64, want64);

    // 65 rows: splits into 2 parallel tiles (64 + 1, kills <= -> <= 65 and tile-size edits).
    let b65 = deterministic_bytes(65, cols * 4, 0);
    let m65 = QMat::new("t65", 0, &[65, cols as u64], &b65).unwrap();
    let (mut got65, mut want65) = (vec![-999.0f32; 65], vec![0.0f32; 65]);
    let c65 = AtomicUsize::new(0);
    m65.matvec_neon_iq4_counted(&x, &mut got65, Some(&c65))
        .unwrap()
        .unwrap();
    assert_eq!(c65.load(Ordering::Relaxed), 2);
    m65.matvec_neon_tile(&b65, &x, &mut want65).unwrap();
    assert_eq!(got65, want65);
    assert!(got65.windows(2).any(|w| w[0] != w[1]));
}

#[test]
fn neon_par_131_rows_matches_scalar_oracle_and_single_tile_all_9_dtypes() {
    // (ggml_type, cols, row_bytes) covering all 9 QMat dtypes with 131 = 64 + 64 + 3 rows.
    const CASES: [(u32, usize, usize); 9] = [
        (0, 16, 64),    // F32
        (1, 16, 32),    // F16
        (30, 16, 32),   // BF16
        (8, 32, 34),    // Q8_0
        (20, 32, 18),   // IQ4_NL
        (12, 256, 144), // Q4_K
        (13, 256, 176), // Q5_K
        (14, 256, 210), // Q6_K
        (23, 256, 136), // IQ4_XS
    ];
    for (qtype, cols, row_bytes) in CASES {
        let bytes = deterministic_bytes(131, row_bytes, qtype);
        let m = QMat::new("par", qtype, &[131, cols as u64], &bytes).unwrap();
        let x = input_vec(cols);
        let (mut got, mut want) = (vec![-999.0f32; 131], vec![0.0f32; 131]);
        let tiles = AtomicUsize::new(0);
        m.matvec_neon_iq4_counted(&x, &mut got, Some(&tiles))
            .unwrap()
            .unwrap();
        assert_eq!(tiles.load(Ordering::Relaxed), 3, "qtype={qtype}");

        // 1. Bit-exact match against single-tile NEON execution.
        m.matvec_neon_tile(&bytes, &x, &mut want).unwrap();
        for (r, (&g, &w)) in got.iter().zip(&want).enumerate() {
            assert_eq!(
                g.to_bits(),
                w.to_bits(),
                "single-tile qtype={qtype} row={r}"
            );
        }
        // 2. Independent scalar dequantize + f64 dot oracle (kills swapping any 2 dtype arms).
        let oracle = scalar_oracle(&m, &x);
        for (r, (&g, &o)) in got.iter().zip(&oracle).enumerate() {
            let tol = 1e-4_f32 * o.abs().max(1.0);
            assert!(
                (g - o).abs() <= tol,
                "oracle qtype={qtype} row={r}: got={g} oracle={o}"
            );
        }
        assert!(
            got.windows(2).any(|w| w[0] != w[1]),
            "qtype={qtype} rows must differ"
        );
    }
}

#[test]
fn neon_par_propagates_tile_error_with_tensor_name() {
    let bytes = deterministic_bytes(131, 32, 0);
    let m = QMat::new("bad_tensor", 0, &[131, 8], &bytes).unwrap();
    let mut out = vec![0.0f32; 131];
    let err = m
        .matvec_neon_iq4(&[1.0f32; 4], &mut out)
        .unwrap()
        .unwrap_err();
    assert!(err.starts_with("bad_tensor: "), "got: {err}");
}
