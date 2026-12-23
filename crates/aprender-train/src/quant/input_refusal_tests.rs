//! Tests that invalid quantization inputs are refused and boundary inputs work.

use crate::quant::QuantGranularity::{PerChannel as PerCh, PerTensor as PerT};
use crate::quant::QuantMode::{Asymmetric as Asym, Symmetric as Sym};
use crate::quant::{
    calibrate_min_max, calibrate_percentile, dequantize_with_params, quantize_tensor,
    quantize_with_params, Calibrator, QuantMode, QuantParams,
};

const NAN: f32 = f32::NAN;

fn approx(a: f32, b: f32) {
    assert!((a - b).abs() < 1e-6, "{a} != {b}");
}

fn qp(bits: u8, mode: QuantMode) -> QuantParams {
    let zero_points = if mode == Asym { vec![0] } else { vec![] };
    QuantParams { scales: vec![1.0], zero_points, granularity: PerT, mode, bits }
}

macro_rules! refuse {
    ($name:ident, $msg:literal, $e:expr) => {
        #[test]
        #[should_panic(expected = $msg)]
        fn $name() {
            $e;
        }
    };
}

refuse!(quant_input_pct_neg, "percentile bounds", Calibrator::percentile(8, true, -0.1, 99.0, 8));
refuse!(quant_input_pct_high, "percentile bounds", Calibrator::percentile(8, true, 0.0, 100.1, 8));
refuse!(quant_input_pct_inv, "percentile bounds", Calibrator::percentile(8, true, 60.0, 40.0, 8));
refuse!(quant_input_pct_nan_lo, "percentile bounds", Calibrator::percentile(8, true, NAN, 99.0, 8));
refuse!(quant_input_pct_nan_hi, "percentile bounds", Calibrator::percentile(8, true, 1.0, NAN, 8));
refuse!(quant_input_cal_0_asym, "Calibrator bits", calibrate_min_max(&[1.0], 0, false));
refuse!(quant_input_cal_1_sym, "Calibrator bits", Calibrator::min_max(1, true));
refuse!(quant_input_cal_31_asym, "Calibrator bits", calibrate_min_max(&[1.0], 31, false));
refuse!(quant_input_cal_pct_31, "Calibrator bits", Calibrator::percentile(31, true, 0.0, 100.0, 8));
refuse!(quant_input_cal_ma_0, "Calibrator bits", Calibrator::moving_average(0, true, 0.5));
refuse!(quant_input_ma_neg, "moving_average momentum", Calibrator::moving_average(8, true, -0.01));
refuse!(quant_input_ma_high, "moving_average momentum", Calibrator::moving_average(8, true, 1.01));
refuse!(quant_input_ma_nan, "moving_average momentum", Calibrator::moving_average(8, true, NAN));
refuse!(quant_input_qp_0_asym, "quantize bits", quantize_with_params(&[1.0], &qp(0, Asym)));
refuse!(quant_input_qp_1_sym, "quantize bits", quantize_with_params(&[1.0], &qp(1, Sym)));
refuse!(quant_input_qp_9_sym, "quantize bits", quantize_with_params(&[1.0], &qp(9, Sym)));
refuse!(quant_input_qp_9_asym, "quantize bits", quantize_with_params(&[1.0], &qp(9, Asym)));
refuse!(quant_input_qt_0_sym, "quantize bits", quantize_tensor(&[1.0], &[1], PerT, Sym, 0));
refuse!(quant_input_qt_1_sym, "quantize bits", quantize_tensor(&[1.0], &[1], PerT, Sym, 1));
refuse!(quant_input_qt_9_asym, "quantize bits", quantize_tensor(&[1.0], &[1], PerT, Asym, 9));
refuse!(quant_input_qt_pre_cal, "quantize bits", quantize_tensor(&[1.0; 3], &[2], PerCh, Sym, 9));

#[test]
fn quant_input_percentile_boundaries() {
    for (lo, hi, exp_lo, exp_hi) in [
        (0.0, 0.0, 10.0, 10.0),
        (100.0, 100.0, 40.0, 40.0),
        (0.0, 100.0, 10.0, 40.0),
        (50.0, 50.0, 30.0, 30.0),
    ] {
        let r = calibrate_percentile(&[10.0, 40.0, 20.0, 30.0], 8, true, lo, hi);
        approx(r.observed_min, exp_lo);
        approx(r.observed_max, exp_hi);
        approx(r.scale, exp_hi / 127.0);
        assert_eq!(r.zero_point, 0);
    }
}

#[test]
fn quant_input_calibrator_boundaries() {
    for (data, bits, sym, scale, zp) in [
        ([-3.0, 1.0], 2, true, 3.0, 0),
        ([0.0, 4.0], 1, false, 4.0, 0),
        ([-4.0, 0.0], 1, false, 4.0, 1),
        ([-32_767.0, 32_767.0], 16, true, 1.0, 0),
        ([0.0, 65_535.0], 16, false, 1.0, 0),
        ([-536_870_912.0, 536_870_912.0], 30, true, 1.0, 0),
        ([0.0, 1_073_741_824.0], 30, false, 1.0, 0),
    ] {
        let r = calibrate_min_max(&data, bits, sym);
        approx(r.scale, scale);
        assert_eq!(r.zero_point, zp);
    }
}

#[test]
fn quant_input_moving_average_boundaries() {
    for (mom, exp) in [(0.0, 2.0), (1.0, 10.0)] {
        let mut c = Calibrator::moving_average(8, true, mom);
        c.observe(&[-2.0, 2.0]);
        c.observe(&[-10.0, 10.0]);
        let r = c.compute();
        approx(r.observed_min, -exp);
        approx(r.observed_max, exp);
        approx(r.scale, exp / 127.0);
    }
}

#[test]
fn quant_input_quantize_boundaries() {
    let q2 = quantize_tensor(&[-3.0, 0.0, 3.0], &[3], PerT, Sym, 2);
    approx(q2.params.scales[0], 3.0);
    assert_eq!(q2.data, [-1, 0, 1]);
    assert_eq!(quantize_with_params(&[-6.0, 6.0], &q2.params), [-2, 1]);
    for (vals, bits, mode, scale, zp, exp_q) in [
        ([-4.0, 0.0], 1, Asym, 4.0, vec![1], [-128, -127]),
        ([-127.0, 127.0], 8, Sym, 1.0, vec![], [-127, 127]),
        ([0.0, 255.0], 8, Asym, 1.0, vec![0], [-128, 127]),
    ] {
        let qt = quantize_tensor(&vals, &[2], PerT, mode, bits);
        approx(qt.params.scales[0], scale);
        assert_eq!(qt.params.zero_points, zp);
        assert_eq!(qt.data, exp_q);
        let deq = dequantize_with_params(&qt.data, &qt.params);
        approx(deq[0], vals[0]);
        approx(deq[1], vals[1]);
    }
}

use crate::quant::QuantGranularity::PerGroup as PerG;
use crate::quant::{
    calibrate_per_channel, calibrate_per_group, calibrate_per_tensor, FakeQuantConfig,
    QuantGranularity,
};

fn q_g(v: &[f32], s: &[f32], z: &[i32], g: QuantGranularity, m: QuantMode) -> Vec<i8> {
    let (scales, zero_points) = (s.to_vec(), z.to_vec());
    quantize_with_params(v, &QuantParams { scales, zero_points, granularity: g, mode: m, bits: 8 })
}

fn q_s(s: f32) -> Vec<i8> {
    q_g(&[1.0], &[s], &[], PerT, Sym)
}

fn obs_nan(mut c: Calibrator) {
    c.observe(&[1.0, NAN]);
}

refuse!(quant_input_cpt_0_asym, "quantize bits", calibrate_per_tensor(&[1.0], 0, Asym));
refuse!(quant_input_cpt_1_sym, "quantize bits", calibrate_per_tensor(&[1.0], 1, Sym));
refuse!(quant_input_cpt_9_sym, "quantize bits", calibrate_per_tensor(&[1.0], 9, Sym));
refuse!(quant_input_cpc_empty_9, "quantize bits", calibrate_per_channel(&[], 0, 9, Sym));
refuse!(quant_input_cpc_1_sym, "quantize bits", calibrate_per_channel(&[1.0, 2.0], 2, 1, Sym));
refuse!(quant_input_cpc_0_asym, "quantize bits", calibrate_per_channel(&[1.0], 1, 0, Asym));
refuse!(quant_input_cpc_pre_div, "quantize bits", calibrate_per_channel(&[1.0; 3], 2, 9, Asym));
refuse!(quant_input_cpg_0_asym, "quantize bits", calibrate_per_group(&[1.0], 2, 0, Asym));
refuse!(quant_input_cpg_1_sym, "quantize bits", calibrate_per_group(&[1.0], 2, 1, Sym));
refuse!(quant_input_cpg_9_asym, "quantize bits", calibrate_per_group(&[1.0], 2, 9, Asym));
refuse!(quant_input_fq_sym_0, "FakeQuantConfig bits", FakeQuantConfig::symmetric(0));
refuse!(quant_input_fq_sym_1, "FakeQuantConfig bits", FakeQuantConfig::symmetric(1));
refuse!(quant_input_fq_sym_31, "FakeQuantConfig bits", FakeQuantConfig::symmetric(31));
refuse!(quant_input_fq_asym_0, "FakeQuantConfig bits", FakeQuantConfig::asymmetric(0));
refuse!(quant_input_fq_asym_31, "FakeQuantConfig bits", FakeQuantConfig::asymmetric(31));
refuse!(quant_input_qp_scale_pt, "quantize scales len", q_g(&[1.0], &[], &[], PerT, Sym));
refuse!(quant_input_qp_scale_pg, "quantize scales len", q_g(&[1.0; 3], &[1.0], &[], PerG(2), Sym));
refuse!(quant_input_qp_scale_pc, "quantize scales len", q_g(&[1.0; 3], &[1.0; 2], &[], PerCh, Sym));
refuse!(quant_input_qp_zp_pt, "quantize zero_points len", q_g(&[1.0], &[1.0], &[], PerT, Asym));
refuse!(quant_input_qp_zp_pg, "zero_points len", q_g(&[1.0; 3], &[1.0; 2], &[0], PerG(2), Asym));
refuse!(quant_input_qp_s_zero, "quantize scale[", q_s(0.0));
refuse!(quant_input_qp_s_nzero, "quantize scale[", q_s(-0.0));
refuse!(quant_input_qp_s_neg, "quantize scale[", q_s(-1.0));
refuse!(quant_input_qp_s_nan, "quantize scale[", q_s(NAN));
refuse!(quant_input_qp_s_inf, "quantize scale[", q_s(f32::INFINITY));
refuse!(quant_input_qp_s_ninf, "quantize scale[", q_s(f32::NEG_INFINITY));
refuse!(quant_input_obs_nan_mm, "Calibrator::observe", obs_nan(Calibrator::min_max(8, true)));
refuse!(
    quant_input_obs_nan_pct,
    "Calibrator::observe",
    obs_nan(Calibrator::percentile(8, true, 1.0, 99.0, 8))
);
refuse!(
    quant_input_obs_nan_ma,
    "Calibrator::observe",
    obs_nan(Calibrator::moving_average(8, true, 0.5))
);

#[test]
fn quant_input_fq_boundaries() {
    let (s2, s30) = (FakeQuantConfig::symmetric(2), FakeQuantConfig::symmetric(30));
    let (a1, a30) = (FakeQuantConfig::asymmetric(1), FakeQuantConfig::asymmetric(30));
    assert_eq!((s2.qmin, s2.qmax, s30.qmin, s30.qmax), (-1, 1, -(1 << 29) + 1, (1 << 29) - 1));
    assert_eq!((a1.qmin, a1.qmax, a30.qmin, a30.qmax), (0, 1, 0, (1 << 30) - 1));
}

#[test]
fn quant_input_qp_extra_and_calibrate() {
    assert_eq!(q_g(&[1.0, 2.0], &[1.0, 2.0], &[], PerT, Sym), [1, 2]);
    assert_eq!(q_g(&[1.0, 2.0], &[1.0, 2.0], &[0], PerT, Asym).len(), 2);
    assert_eq!(q_g(&[1.0; 3], &[1.0; 3], &[0, 0], PerG(2), Asym).len(), 3);
    assert_eq!(q_g(&[1.0; 2], &[1.0; 3], &[0, 0], PerCh, Asym).len(), 2);
    for mode in [Sym, Asym] {
        for b in [if mode == Sym { 2 } else { 1 }, 8] {
            for vals in [&[][..], &[0.0; 4][..], &[-3.0, 0.0, 1.5, 4.0][..]] {
                for p in [
                    calibrate_per_tensor(vals, b, mode),
                    calibrate_per_channel(vals, 2, b, mode),
                    calibrate_per_channel(vals, 0, b, mode),
                    calibrate_per_group(vals, 3, b, mode),
                    calibrate_per_group(vals, 0, b, mode),
                ] {
                    assert_eq!(quantize_with_params(vals, &p).len(), vals.len());
                }
            }
        }
        let r = calibrate_percentile(&[], 8, mode == Sym, 1.0, 99.0);
        assert!(r.scale.is_finite() && r.scale > 0.0);
    }
}
