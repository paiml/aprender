#![cfg(test)]
#[allow(clippy::wildcard_imports)]
use super::*;

fn lin(w: &[f32], b: Option<&[f32]>, i: usize, o: usize) -> QuantizedLinear {
    QuantizedLinear::from_float(w, b, i, o, &FakeQuantConfig::int8())
}

fn set_scale(w: f32, b: Option<&[f32]>, s: f32) -> QuantizedLinear {
    let mut q = lin(&[w], b, 1, 1);
    q.set_input_scale(s);
    q
}

macro_rules! panics {
    ($name:ident, $msg:literal, $body:expr) => {
        #[test]
        #[should_panic(expected = $msg)]
        fn $name() {
            let _ = $body;
        }
    };
}

panics!(quant_input_zero_in, "in_features > 0", lin(&[], None, 0, 1));
panics!(
    quant_input_weights_len,
    "weights len 3",
    lin(&[1.0; 3], None, 2, 2)
);
panics!(
    quant_input_bias_len,
    "bias len 1",
    lin(&[1.0; 2], Some(&[1.0]), 1, 2)
);
panics!(
    quant_input_nan_weight,
    "weight[0] must",
    lin(&[f32::NAN], None, 1, 1)
);
panics!(
    quant_input_nan_bias,
    "bias[0] must",
    lin(&[1.0], Some(&[f32::NAN]), 1, 1)
);
panics!(
    quant_input_scale_zero,
    "input_scale must",
    set_scale(1.0, None, 0.0)
);
panics!(
    quant_input_scale_nan,
    "input_scale must",
    set_scale(1.0, None, f32::NAN)
);
panics!(
    quant_input_scale_product,
    "output_scale",
    set_scale(1e-20, None, 1e-30)
);

fn assert_panics<T>(f: impl FnOnce() -> T, expected: &str) {
    let Err(err) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) else {
        panic!("expected panic");
    };
    let s = err.downcast_ref::<&str>().copied().unwrap_or("");
    let msg = err.downcast_ref::<String>().map_or(s, String::as_str);
    assert!(msg.contains(expected), "missing {expected:?} in {msg:?}");
}

#[test]
fn quant_input_bias_unscaled_and_small_scale_refused() {
    let mut edge = lin(&[127.0], Some(&[-2_147_467_392.0]), 1, 1);
    assert_panics(|| edge.forward_quantized(&[0]), "may overflow i32");
    assert_panics(|| edge.set_input_scale(1.0), "may overflow i32");
}

#[test]
fn quant_input_bias_fits_after_set_input_scale() {
    let mut q = lin(&[127.0 * 2.0_f32.powi(-30)], Some(&[2.0]), 1, 1);
    assert_panics(|| q.forward_quantized(&[1]), "may overflow i32");
    assert_panics(|| q.set_input_scale(1.0), "may overflow i32");
    q.set_input_scale(1024.0);
    assert_eq!(q.output_scale().to_bits(), 2.0_f32.powi(-20).to_bits());
    assert_eq!(q.forward_quantized(&[1]), [2_097_279]);
}

panics!(
    quant_input_bias_small_scale,
    "may overflow i32",
    set_scale(127.0, Some(&[1.0]), 1e-10)
);
panics!(
    quant_input_too_many_inputs,
    "132105 inputs may",
    lin(&[1.0; 132_105], None, 132_105, 1)
);
panics!(
    quant_input_len,
    "not a multiple",
    lin(&[1.0; 2], None, 2, 1).forward_quantized(&[1; 3])
);

#[test]
fn quant_input_boundaries() {
    // One input leaves i32::MAX - 16256 for the bias; 2_147_467_264 is the largest f32 below.
    let bias = [2_147_467_264.0, -2_147_467_264.0];
    let q = lin(&[127.0, -127.0], Some(&bias), 1, 2);
    assert_eq!(q.forward_quantized(&[127]), [2_147_483_393, -2_147_483_393]);
    let widest = lin(&vec![1.0; 132_104], None, 132_104, 1);
    assert_eq!(
        widest.forward_quantized(&vec![-128; 132_104]),
        [-2_147_482_624]
    );
}

fn cfg(bits: usize, symmetric: bool) -> FakeQuantConfig {
    let mut c = FakeQuantConfig::int8();
    (c.bits, c.symmetric) = (bits, symmetric);
    c
}

fn observed() -> QuantObserver {
    let mut o = QuantObserver::new(ObserverMethod::MinMax);
    o.observe(&[-1.0, 1.0]);
    o
}

panics!(
    quant_input_fq_sym_1,
    "got 1",
    FakeQuantize::new(cfg(1, true))
);
panics!(
    quant_input_fq_asym_0,
    "bits in 1..=30",
    FakeQuantize::new(cfg(0, false))
);
panics!(
    quant_input_fq_sym_31,
    "got 31",
    FakeQuantize::new(cfg(31, true))
);
panics!(
    quant_input_observer_bits,
    "bits in 1..=30, got 32",
    observed().compute_qparams(&cfg(32, false))
);

#[test]
fn quant_input_fake_quantize_bits_boundaries() {
    for (bits, symmetric) in [(2, true), (30, true), (1, false), (30, false)] {
        let (scale, zero_point) = observed().compute_qparams(&cfg(bits, symmetric));
        assert!(scale.is_finite() && scale > 0.0 && zero_point.is_finite());
        let out = FakeQuantize::new(cfg(bits, symmetric)).fake_quantize(&[-1.0, 1.0]);
        assert!(out.iter().all(|v| v.is_finite()));
    }
}

#[test]
fn quant_input_weight_scale_underflow() {
    let sub = [f32::from_bits(63), f32::from_bits(1)];
    assert_panics(|| lin(&sub, None, 2, 1), "weight_scale");
    assert_panics(|| lin(&sub, Some(&[0.0]), 2, 1), "weight_scale");
    let mut q = lin(&[f32::from_bits(64), f32::from_bits(1)], Some(&[0.0]), 2, 1);
    assert_eq!(q.output_scale().to_bits(), 1);
    assert_eq!(q.forward_quantized(&[1, 1]), [65]);
    q.set_input_scale(1.0);
    assert_eq!(q.output_scale().to_bits(), 1);
}

#[test]
fn quant_input_scale_underflow_and_asym() {
    let (tiny, sub) = ([0.0, f32::MIN_POSITIVE], [0.0, f32::from_bits(63)]);
    let mut fq = FakeQuantize::new(cfg(30, true));
    assert_panics(|| fq.fake_quantize(&tiny), "quantization scale");
    assert_panics(|| fq.disable_calibration(), "no data was observed");
    let dq = DynamicQuantizer::new(FakeQuantConfig::int8());
    assert_panics(|| dq.quantize(&sub), "quantization scale");
    for (bits, data) in [(30, tiny), (8, sub)] {
        let mut a = FakeQuantize::new(cfg(bits, false));
        let out = a.fake_quantize(&data);
        assert!(a.scale() > 0.0 && out.iter().all(|v| v.is_finite()));
    }
    for (bits, hi) in [(30, 64.0 * f32::MIN_POSITIVE), (8, f32::from_bits(64))] {
        let mut s = FakeQuantize::new(cfg(bits, true));
        let out = s.fake_quantize(&[0.0, hi]);
        assert_eq!(s.scale().to_bits(), 1);
        assert_eq!(out[1].to_bits(), hi.to_bits());
    }
}

#[test]
fn quant_input_range_invalid_bits() {
    for (bits, symmetric, expected) in [
        (0, true, "bits in 2..=30, got 0"),
        (0, false, "bits in 1..=30, got 0"),
        (1, true, "bits in 2..=30, got 1"),
        (31, true, "bits in 2..=30, got 31"),
        (31, false, "bits in 1..=30, got 31"),
        (32, true, "bits in 2..=30, got 32"),
        (32, false, "bits in 1..=30, got 32"),
    ] {
        assert_panics(|| cfg(bits, symmetric).quant_range(), expected);
    }
}
