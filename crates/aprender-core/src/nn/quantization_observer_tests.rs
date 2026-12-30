#![cfg(test)]
use super::*;

use std::panic::{catch_unwind, AssertUnwindSafe};

fn bits(obs: &QuantObserver) -> (u32, u32) {
    (obs.range().0.to_bits(), obs.range().1.to_bits())
}

fn assert_refuses(obs: &mut QuantObserver, data: &[f32], expected: &str) {
    let before = bits(obs);
    let res = catch_unwind(AssertUnwindSafe(|| obs.observe(data)));
    let err = res.expect_err("expected observe to panic");
    let s = err.downcast_ref::<&str>().copied().unwrap_or("");
    let msg = err.downcast_ref::<String>().map_or(s, String::as_str);
    assert!(msg.contains(expected), "missing {expected:?} in {msg:?}");
    assert_eq!(bits(obs), before);
}

fn observe_both(a: &mut QuantObserver, b: &mut QuantObserver, data: &[f32]) {
    a.observe(data);
    b.observe(data);
    assert_eq!(bits(a), bits(b));
}

#[test]
fn observer_finite_refuses_non_finite_all_methods() {
    for method in [
        ObserverMethod::MinMax,
        ObserverMethod::Percentile,
        ObserverMethod::MovingAverage,
        ObserverMethod::MeanStd,
    ] {
        let mut obs = QuantObserver::new(method);
        let mut clean = obs.clone();
        assert_refuses(&mut obs, &[1.0, f32::NAN, 2.0], "got NaN at index 1");
        assert_refuses(&mut obs, &[1.0, 2.0, f32::INFINITY], "got inf at index 2");
        assert_refuses(&mut obs, &[f32::NEG_INFINITY, 1.0], "got -inf at index 0");
        observe_both(&mut obs, &mut clean, &[10.0, 20.0]);
    }
}

#[test]
fn observer_finite_overflow_and_wide_range() {
    let mut ms = QuantObserver::new(ObserverMethod::MeanStd);
    let mut ms_clean = ms.clone();
    observe_both(&mut ms, &mut ms_clean, &[-1.0, 1.0]);
    assert_refuses(&mut ms, &[f32::MAX, f32::MAX], "[NaN, inf]");
    assert_refuses(&mut ms, &[0.0, 1.0e20], "[-inf, inf]");
    observe_both(&mut ms, &mut ms_clean, &[-2.0, 2.0]);

    let mut mm = QuantObserver::new(ObserverMethod::MinMax);
    mm.observe(&[-2.0e38]);
    assert_refuses(&mut mm, &[2.0e38], "(width inf)");

    let mut ma = QuantObserver::new(ObserverMethod::MovingAverage);
    let mut ma_clean = ma.clone();
    assert_refuses(&mut ma, &[-f32::MAX, f32::MAX], "(width inf)");
    observe_both(&mut ma, &mut ma_clean, &[0.0, f32::MAX]);
    assert_refuses(&mut ma, &[-f32::MAX, f32::MAX], "(width inf)");
    observe_both(&mut ma, &mut ma_clean, &[2.0, 8.0]);
}

#[test]
#[should_panic(expected = "no data was observed")]
fn observer_finite_fake_quantize_uncalibrated_after_refused() {
    let mut fq = FakeQuantize::new(FakeQuantConfig::int8());
    let res = catch_unwind(AssertUnwindSafe(|| fq.fake_quantize(&[f32::NAN])));
    assert!(res.is_err(), "fake_quantize must refuse NaN");
    fq.disable_calibration();
}

#[test]
fn observer_finite_accepts_max_width_boundary() {
    let half = f32::MAX / 2.0;
    let mut obs = QuantObserver::new(ObserverMethod::MinMax);
    obs.observe(&[-half, half]);
    assert_eq!(bits(&obs), ((-half).to_bits(), half.to_bits()));
    let mut cfg = FakeQuantConfig::int8();
    cfg.symmetric = false;
    let (scale, zp) = obs.compute_qparams(&cfg);
    assert!(scale.is_finite() && scale > 0.0 && zp.is_finite());
}

#[test]
fn observer_finite_frozen_layer_takes_non_finite_data() {
    let mut fq = FakeQuantize::new(FakeQuantConfig::int8());
    let _ = fq.fake_quantize(&[-1.0, 1.0]);
    fq.disable_calibration();
    let out = fq.fake_quantize(&[f32::INFINITY, f32::NAN]);
    assert!((out[0] - 1.0).abs() < 1e-6 && out[1].is_nan(), "{out:?}");
}
