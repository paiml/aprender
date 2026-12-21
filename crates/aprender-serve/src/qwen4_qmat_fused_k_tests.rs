use super::{Dtype, QMat, FUSED_K_CALLS, SKIP_WASM_IN_TEST};

struct SkipEarlierArmsGuard;
impl SkipEarlierArmsGuard {
    fn new() -> Self {
        SKIP_WASM_IN_TEST.with(|f| f.set(true));
        Self
    }
}
impl Drop for SkipEarlierArmsGuard {
    fn drop(&mut self) {
        SKIP_WASM_IN_TEST.with(|f| f.set(false));
    }
}

fn quant_bytes(rows: usize, qtype: u32, row_bytes: usize) -> Vec<u8> {
    let mut out = vec![0u8; rows * row_bytes];
    for (r, row) in out.chunks_exact_mut(row_bytes).enumerate() {
        for (j, byte) in row.iter_mut().enumerate() {
            *byte = ((r * 13 + j * 7 + qtype as usize) & 0x7F) as u8;
        }
        if qtype == 13 {
            // Q5_K: leading f16 d (~0.5, distinct per row) and dmin (0.25)
            row[0] = ((r & 0x3F) as u8) | 0x01;
            row[1] = 0x38;
            row[2] = 0x00;
            row[3] = 0x34;
        } else if qtype == 14 {
            // Q6_K: trailing f16 d (~0.5, distinct per row) at bytes 208..210
            row[208] = ((r & 0x3F) as u8) | 0x01;
            row[209] = 0x38;
        }
    }
    out
}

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
fn qmat_matvec_routes_q5k_and_q6k_through_fused_parallel_arm() {
    let x: Vec<f32> = (0..256).map(|c| ((c % 17) as f32 - 8.0) * 0.125).collect();
    // Arm-order check: with earlier arms active (default), Q5K/Q6K must hit WASM or NEON
    // BEFORE matvec_fused_q5k_q6k (kills moving matvec_fused_q5k_q6k above earlier arms
    // and kills flipping run_earlier).
    for (qtype, row_bytes, name) in [
        (13u32, 176usize, "q5k_order"),
        (14u32, 210usize, "q6k_order"),
    ] {
        let bytes = quant_bytes(4, qtype, row_bytes);
        let m = QMat::new(name, qtype, &[4, 256], &bytes).unwrap();
        FUSED_K_CALLS.with(|c| c.set(0));
        let _ = m.matvec(&x).unwrap();
        assert_eq!(
            FUSED_K_CALLS.with(core::cell::Cell::get),
            0,
            "{name} must be handled by wasm arm before fused_q5k_q6k"
        );
        #[cfg(not(target_arch = "aarch64"))]
        {
            let _force_neon = crate::quantize::neon_iq4xs_matvec4::tests::ForceNeonGuard::enable();
            FUSED_K_CALLS.with(|c| c.set(0));
            let _ = m.matvec(&x).unwrap();
            assert_eq!(
                FUSED_K_CALLS.with(core::cell::Cell::get),
                0,
                "{name} must be handled by neon arm before fused_q5k_q6k"
            );
        }
    }

    #[cfg(not(target_arch = "aarch64"))]
    let _force_neon = crate::quantize::neon_iq4xs_matvec4::tests::ForceNeonGuard::enable();
    let guard = SkipEarlierArmsGuard::new();
    for (qtype, row_bytes, name) in [(13u32, 176usize, "q5k_mv"), (14u32, 210usize, "q6k_mv")] {
        let bytes = quant_bytes(4, qtype, row_bytes);
        let m = QMat::new(name, qtype, &[4, 256], &bytes).unwrap();
        FUSED_K_CALLS.with(|c| c.set(0));
        let got = m.matvec(&x).unwrap();
        assert_eq!(
            FUSED_K_CALLS.with(core::cell::Cell::get),
            1,
            "{name} must hit fused arm"
        );
        let want = scalar_oracle(&m, &x);
        for (r, (&g, &w)) in got.iter().zip(&want).enumerate() {
            assert!(
                (g - w).abs() <= 1e-4_f32 * (w.abs() + 1.0),
                "{name} row={r}"
            );
        }
    }
    // Non-Q5K/Q6K dtype (Q8_0) must not increment FUSED_K_CALLS.
    let q8_bytes = vec![0u8; 2 * 34];
    let q8 = QMat::new("q8_mv", 8, &[2, 32], &q8_bytes).unwrap();
    FUSED_K_CALLS.with(|c| c.set(0));
    let _ = q8.matvec(&[1.0f32; 32]).unwrap();
    assert_eq!(FUSED_K_CALLS.with(core::cell::Cell::get), 0);

    // Error propagation through QMat::matvec for both Q5K and Q6K
    // (kills falling through on Err at return res.map).
    for (dtype, row_bytes, name) in [
        (Dtype::Q5K, 176usize, "bad_q5k_mv"),
        (Dtype::Q6K, 210usize, "bad_q6k_mv"),
    ] {
        let short_bytes = vec![0u8; row_bytes];
        let bad = QMat {
            name,
            dtype,
            rows: 2,
            cols: 256,
            row_bytes,
            bytes: &short_bytes,
        };
        FUSED_K_CALLS.with(|c| c.set(0));
        let err = bad.matvec(&x).unwrap_err();
        assert_eq!(FUSED_K_CALLS.with(core::cell::Cell::get), 1);
        assert!(err.starts_with(&format!("{name}: ")), "got: {err}");
    }

    drop(guard);
    assert!(
        !SKIP_WASM_IN_TEST.with(core::cell::Cell::get),
        "SkipEarlierArmsGuard must restore SKIP_WASM_IN_TEST to false on drop"
    );
}

#[test]
fn fused_q5k_q6k_matches_scalar_oracle_across_70_rows() {
    let x: Vec<f32> = (0..256).map(|c| ((c % 17) as f32 - 8.0) * 0.125).collect();
    for (qtype, row_bytes, name) in [(13u32, 176usize, "q5k"), (14u32, 210usize, "q6k")] {
        let bytes = quant_bytes(70, qtype, row_bytes);
        let m = QMat::new(name, qtype, &[70, 256], &bytes).unwrap();
        let mut got = vec![-999.0f32; 70];
        m.matvec_fused_q5k_q6k(&x, &mut got)
            .expect("Some")
            .expect("Ok");
        let want = scalar_oracle(&m, &x);
        for (r, (&g, &w)) in got.iter().zip(&want).enumerate() {
            let tol = 1e-4_f32 * (w.abs() + 1.0);
            assert!((g - w).abs() <= tol, "{name} row={r}: got={g} want={w}");
        }
        assert!(
            got.windows(2).any(|w| w[0] != w[1]),
            "{name} rows must differ"
        );
    }
}

#[test]
fn fused_q5k_q6k_returns_none_for_other_dtypes() {
    const OTHERS: [(u32, usize, usize); 7] = [
        (0, 16, 64),    // F32
        (1, 16, 32),    // F16
        (30, 16, 32),   // BF16
        (8, 32, 34),    // Q8_0
        (12, 256, 144), // Q4_K
        (20, 32, 18),   // IQ4_NL
        (23, 256, 136), // IQ4_XS
    ];
    for (qtype, cols, row_bytes) in OTHERS {
        let bytes = vec![0u8; 2 * row_bytes];
        let m = QMat::new("other", qtype, &[2, cols as u64], &bytes).unwrap();
        let x = vec![1.0f32; cols];
        let mut out = vec![-999.0f32; 2];
        assert!(
            m.matvec_fused_q5k_q6k(&x, &mut out).is_none(),
            "qtype={qtype}"
        );
        assert_eq!(out, [-999.0f32; 2]);
    }
}

#[test]
fn fused_q5k_q6k_propagates_errors_with_tensor_name() {
    for (qtype, row_bytes, name) in [(13u32, 176usize, "bad_q5k"), (14u32, 210usize, "bad_q6k")] {
        let bytes = quant_bytes(2, qtype, row_bytes);
        let m = QMat::new(name, qtype, &[2, 256], &bytes).unwrap();
        let mut out = vec![0.0f32; 2];
        let err = m
            .matvec_fused_q5k_q6k(&[1.0f32; 16], &mut out)
            .expect("Some")
            .unwrap_err();
        assert!(err.starts_with(&format!("{name}: ")), "got: {err}");
    }
}
