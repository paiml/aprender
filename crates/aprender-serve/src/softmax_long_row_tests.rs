//! A softmax over a long row must divide by the sum of its exponentials, not by an `f32` running sum
//! that drifts by one rounding per element.

/// One high logit before many low ones, a flat row, and a row without order.
fn long_rows() -> Vec<Vec<f32>> {
    let mut peak = vec![0.0f32; 4096];
    peak[0] = 6.0;
    let mut state = 3u64;
    let mixed = (0..32_000)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(11);
            (state >> 40) as f32 / (1u64 << 24) as f32 * 5.0
        })
        .collect();
    vec![peak, vec![0.1; 30_000], mixed]
}

/// `ln(sum(exp(row)))` in `f64`
fn log_sum_exp(row: &[f32]) -> f64 {
    row.iter().map(|&x| f64::from(x).exp()).sum::<f64>().ln()
}

fn in_place(f: fn(&mut [f32])) -> impl Fn(&[f32]) -> Vec<f32> {
    move |row| {
        let mut out = row.to_vec();
        f(&mut out);
        out
    }
}

type Softmax = Box<dyn Fn(&[f32]) -> Vec<f32>>;

/// The weights add up, in `f64`, to 1 within `2^-22`, whatever the length of the row.
#[test]
fn softmax_of_a_long_row_sums_to_one() {
    let mut kernels: Vec<(&str, Softmax)> = vec![
        (
            "quantize::softmax_simd",
            Box::new(in_place(crate::quantize::softmax_simd)),
        ),
        (
            "quantize::softmax_scalar",
            Box::new(in_place(crate::quantize::activation::softmax_scalar)),
        ),
        (
            "inference::simd_softmax",
            Box::new(in_place(crate::inference::simd_softmax)),
        ),
        (
            "generate::logits_to_probs",
            Box::new(|row: &[f32]| {
                let mut indexed: Vec<(usize, f32)> = row.iter().copied().enumerate().collect();
                indexed.sort_by(|a, b| b.1.total_cmp(&a.1));
                crate::generate::logits_to_probs(&indexed)
            }),
        ),
    ];
    #[cfg(feature = "gpu")]
    {
        kernels.push(("gpu::scalar_softmax", Box::new(crate::gpu::scalar_softmax)));
        kernels.push(("gpu::simd_softmax", Box::new(crate::gpu::simd_softmax)));
    }
    let mut bad = Vec::new();
    for (name, softmax) in &kernels {
        for (i, row) in long_rows().iter().enumerate() {
            let sum: f64 = softmax(row).iter().map(|&p| f64::from(p)).sum();
            if (sum - 1.0).abs() > f64::from(2.0f32.powi(-22)) {
                bad.push(format!("{name}, row {i}: {sum}"));
            }
        }
    }
    assert!(bad.is_empty(), "{bad:#?}");
}

/// The log-probabilities of a long row use the same sum.
#[test]
fn logprobs_of_a_long_row_match_f64() {
    for (i, row) in long_rows().iter().enumerate() {
        let want = log_sum_exp(row);
        let full = f64::from(crate::gguf::logsumexp_full(row));
        assert!((full - want).abs() < 2e-6, "row {i}: {full} against {want}");
        let first = f64::from(crate::gguf::logprob_of(row, 0));
        let want = f64::from(row[0]) - want;
        assert!(
            (first - want).abs() < 2e-6,
            "row {i}: {first} against {want}"
        );
    }
}
