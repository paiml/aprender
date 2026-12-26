//! Tests of `contracts/int8-symmetric-quant-v1.yaml`: 8 bits, symmetric, one scale per row.

use super::{
    calibrate_per_channel, dequantize_tensor, quantize_tensor, QuantGranularity, QuantMode,
    QuantizedTensor,
};

fn quantize_rows(weights: &[f32], rows: usize) -> QuantizedTensor {
    let shape = [rows, weights.len() / rows];
    quantize_tensor(weights, &shape, QuantGranularity::PerChannel, QuantMode::Symmetric, 8)
}

/// Numbers in [-1, 1).
struct Random(u64);

impl Random {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / 8_388_608.0 - 1.0
    }
}

/// Matrices of 6 rows: every row has its own size, from the smallest f32 to 2^127, and its own
/// distribution: uniform, heavy tail, two values, one outlier, sparse. Every fifth matrix is fp16.
fn matrices() -> Vec<Vec<f32>> {
    let sizes = [1e-45, 1e-30, 1e-9, 1.1e-8, 1e-6, 0.02, 1.0, 300.0, 6e4, 1e20, 2f32.powi(127)];
    let mut random = Random(0x9E37_79B9_7F4A_7C15);
    let mut out = Vec::new();
    for n in 0..200usize {
        let cols = [1, 2, 7, 64, 385][n % 5];
        let mut matrix = Vec::new();
        for row in 0..6 {
            let size = sizes[(n + row * 3) % sizes.len()];
            for col in 0..cols {
                let u = random.next();
                let unit = match (n + row) % 5 {
                    0 => u,
                    1 => (0.01 / u).clamp(-1.0, 1.0),
                    2 => 1f32.copysign(u),
                    3 => [u * 0.003, 1.0][usize::from(col == 0)],
                    _ => [0.0, u][usize::from(col % 3 == 0)],
                };
                let w = unit * size;
                matrix.push(if n % 5 == 4 {
                    half::f16::from_f32(w.clamp(-65504.0, 65504.0)).to_f32()
                } else {
                    w
                });
            }
        }
        out.push(matrix);
    }
    out
}

/// ISQ-EQ-001: the bound per row, for the dequantized weights and for the integer sum.
#[test]
fn falsify_i8q_001_matvec_error_is_within_the_row_bound() {
    // The fixed tolerance of 0.05 does not hold: 0.0039 is quantized to 0 beside a weight of 1.
    let q = quantize_rows(&[1.0, 0.0039], 1);
    assert_eq!(q.data, [127, 0]);
    let error = f64::from(0.0039f32) * 100.0; // activations 0 and 100
    assert!(error > 0.38, "{error}");
    assert!(error <= 0.501 * f64::from(q.params.scales[0]) * 100.0);

    let mut random = Random(42);
    let mut closest = 0.0f64;
    for weights in matrices() {
        let (q, cols) = (quantize_rows(&weights, 6), weights.len() / 6);
        let back = dequantize_tensor(&q);
        for (r, &scale) in q.params.scales.iter().enumerate() {
            let row = r * cols..(r + 1) * cols;
            let x: Vec<f64> = row.clone().map(|_| f64::from(random.next()) * 100.0).collect();
            let s = f64::from(scale);
            let half_step = (0.5 + 2f64.powi(-15)) * s;
            let dot = |w: &dyn Fn(usize) -> f64| -> f64 {
                row.clone().zip(&x).map(|(i, x)| w(i) * x).sum()
            };
            let exact = dot(&|i| f64::from(weights[i]));
            let bound = half_step * x.iter().map(|x| x.abs()).sum::<f64>();
            for got in [dot(&|i| f64::from(back[i])), s * dot(&|i| f64::from(q.data[i]))] {
                assert!((got - exact).abs() <= bound, "{got} {exact} {bound}");
            }
            for i in row {
                let error = (f64::from(back[i]) - f64::from(weights[i])).abs();
                assert!(error <= half_step, "{} {} {s}", weights[i], back[i]);
                closest = closest.max(error / half_step);
            }
        }
    }
    assert!(closest > 0.99, "the bound is far from what happens: {closest}");
}

/// ISQ-INV-002
#[test]
fn falsify_i8q_002_one_byte_per_weight() {
    for weights in matrices() {
        let q = quantize_rows(&weights, 6);
        assert_eq!(q.data.len(), weights.len());
        assert_eq!(std::mem::size_of_val(&q.data[..]), weights.len());
        assert_eq!(q.memory_bytes(), weights.len() + 4 * 6);
    }
}

/// ISQ-INV-003: also for rows whose maximum divided by 127 is 0 in f32.
#[test]
fn falsify_i8q_003_scale_is_positive_for_every_row() {
    assert_eq!(1e-45f32 / 127.0, 0.0);
    let tiny = calibrate_per_channel(&[1e-45, 0.0, 0.0, 0.0], 2, 8, QuantMode::Symmetric);
    assert_eq!(tiny.scales, [1e-8 / 127.0; 2]);
    for weights in matrices() {
        let q = quantize_rows(&weights, 6);
        for (row, &scale) in weights.chunks(weights.len() / 6).zip(&q.params.scales) {
            let max = row.iter().fold(0.0f32, |m, w| m.max(w.abs()));
            assert!(scale >= 2f32.powi(-35));
            assert_eq!(scale, max.max(1e-8) / 127.0);
        }
    }
}

/// ISQ-INV-004: the clamp allows -128, but no weight needs it.
#[test]
fn falsify_i8q_004_integers_are_within_127() {
    let mut ends = [0usize; 2];
    for weights in matrices() {
        for q in quantize_rows(&weights, 6).data {
            assert!(q >= -127);
            ends[0] += usize::from(q == -127);
            ends[1] += usize::from(q == 127);
        }
    }
    assert!(ends.iter().all(|&n| n > 100), "{ends:?}");
}

/// ISQ-INV-005
#[test]
fn falsify_i8q_005_zero_row_gives_the_bias() {
    let q = quantize_rows(&[0.0, -0.0, 0.0, 3.0, -2.0, 1.0], 2);
    assert_eq!(q.data[..3], [0, 0, 0]);
    assert_eq!(q.params.scales[0], 1e-8 / 127.0);
    assert!(dequantize_tensor(&q)[..3].iter().all(|&w| w == 0.0));
    let (x, bias) = ([1e30f32, -7.0, 0.5], 0.25f32);
    let sum: f32 = q.data[..3].iter().zip(x).map(|(&q, x)| f32::from(q) * x).sum();
    assert_eq!(q.params.scales[0] * sum + bias, bias);
}
