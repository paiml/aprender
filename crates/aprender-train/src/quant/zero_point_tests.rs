//! Regression tests for asymmetric 8-bit zero-point calibration (range includes 0).

use crate::quant::{
    calibrate_min_max, calibrate_per_channel, calibrate_per_group, calibrate_per_tensor,
    dequantize_with_params, quantize_with_params, FakeQuantConfig, FakeQuantize, QuantMode,
    QuantParams,
};
use crate::Tensor;

// Hand-worked 8-bit asymmetric cases (range anchored to include 0):
//   [10, 11]   -> scale 11/255, zp 0   (10 -> q 232 -> 10.00784)
//   [-11, -10] -> scale 11/255, zp 255 (-10 -> q 23 -> -10.00784)
//   [5, 5]     -> scale 5/255,  zp 0   (5 comes back as 5)
//   [0, 0]     -> scale 1.0,    zp 0   (0 comes back as 0)
//   [-1, 3]    -> scale 4/255,  zp 64  (-1 -> q 0 -> -1.00392; 3 -> q 255 -> 2.99608)
const CASES: [([f32; 2], f32, i32); 5] = [
    ([10.0, 11.0], 11.0 / 255.0, 0),
    ([-11.0, -10.0], 11.0 / 255.0, 255),
    ([5.0, 5.0], 5.0 / 255.0, 0),
    ([0.0, 0.0], 1.0, 0),
    ([-1.0, 3.0], 4.0 / 255.0, 64),
];

fn assert_case(data: &[f32], scale: f32, zp: i32, exp_scale: f32, exp_zp: i32, deq: &[f32]) {
    assert!((scale - exp_scale).abs() < 1e-6, "{data:?}: scale {scale} != {exp_scale}");
    assert_eq!(zp, exp_zp, "{data:?}: zp {zp} != {exp_zp}");
    assert_eq!(data.len(), deq.len());
    for (&x, &x2) in data.iter().zip(deq) {
        assert!((x2 - x).abs() <= scale / 2.0, "{data:?}: x={x}, x2={x2}, scale={scale}");
    }
}

fn assert_two_blocks(vals: &[f32; 4], p: &QuantParams, exp_scale: f32, exp_zp: i32) {
    assert_eq!((p.scales.len(), p.zero_points.len()), (2, 2));
    let deq = dequantize_with_params(&quantize_with_params(vals, p), p);
    assert_case(&vals[..2], p.scales[0], p.zero_points[0], exp_scale, exp_zp, &deq[..2]);
    assert_case(&vals[2..], p.scales[1], p.zero_points[1], 4.0 / 255.0, 64, &deq[2..]);
}

#[test]
fn fake_quantize_asymmetric_zero_point() {
    for (data, exp_scale, exp_zp) in CASES {
        let mut fq = FakeQuantize::new(FakeQuantConfig::asymmetric(8));
        fq.calibrate(&data);
        let out = fq.forward(&Tensor::from_vec(data.to_vec(), false));
        let deq = out.data().as_slice().expect("contiguous");
        assert_case(&data, fq.scale(), fq.zero_point(), exp_scale, exp_zp, deq);
    }
}

#[test]
fn per_tensor_asymmetric_zero_point() {
    for (data, exp_scale, exp_zp) in CASES {
        let p = calibrate_per_tensor(&data, 8, QuantMode::Asymmetric);
        let deq = dequantize_with_params(&quantize_with_params(&data, &p), &p);
        assert_case(&data, p.scales[0], p.zero_points[0], exp_scale, exp_zp, &deq);
    }
}

#[test]
fn per_channel_asymmetric_zero_point() {
    for (data, exp_scale, exp_zp) in CASES {
        let vals = [data[0], data[1], -1.0, 3.0];
        let p = calibrate_per_channel(&vals, 2, 8, QuantMode::Asymmetric);
        assert_two_blocks(&vals, &p, exp_scale, exp_zp);
    }
}

#[test]
fn per_group_asymmetric_zero_point() {
    for (data, exp_scale, exp_zp) in CASES {
        let vals = [data[0], data[1], -1.0, 3.0];
        let p = calibrate_per_group(&vals, 2, 8, QuantMode::Asymmetric);
        assert_two_blocks(&vals, &p, exp_scale, exp_zp);
    }
}

#[test]
fn calibrator_asymmetric_zero_point() {
    for (data, exp_scale, exp_zp) in CASES {
        let r = calibrate_min_max(&data, 8, false);
        let deq = data.map(|x| {
            let q = ((x / r.scale).round() + r.zero_point as f32).clamp(0.0, 255.0);
            (q - r.zero_point as f32) * r.scale
        });
        assert_case(&data, r.scale, r.zero_point, exp_scale, exp_zp, &deq);
    }
}

#[test]
#[should_panic(expected = "not divisible")]
fn per_channel_rejects_indivisible_length() {
    calibrate_per_channel(&[1.0, 2.0, 3.0, 4.0, 5.0], 2, 8, QuantMode::Asymmetric);
}
