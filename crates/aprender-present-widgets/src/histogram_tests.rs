use super::*;
use presentar_core::draw::DrawCommand;
use presentar_core::{Point, RecordingCanvas};

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-9
}

// ===== Scale mapping =====

#[test]
fn test_linear_scale_maps_both_ways() {
    let domain = (0.0, 10.0);
    assert_eq!(Scale::Linear.to_fraction(5.0, domain), Some(0.5));
    assert_eq!(Scale::Linear.from_fraction(0.25, domain), Some(2.5));
}

#[test]
fn test_log_scale_maps_both_ways() {
    let domain = (1.0, 100.0);
    let t = Scale::Log.to_fraction(10.0, domain).expect("finite");
    assert!(close(t, 0.5));
    let v = Scale::Log.from_fraction(0.5, domain).expect("valid");
    assert!(close(v, 10.0));
}

#[test]
fn test_scale_rejects_non_finite_and_non_positive_inputs() {
    let domain = (1.0, 100.0);
    assert_eq!(Scale::Linear.to_fraction(f64::NAN, domain), None);
    assert_eq!(Scale::Linear.to_fraction(f64::INFINITY, domain), None);
    assert_eq!(Scale::Log.to_fraction(0.0, domain), None);
    assert_eq!(Scale::Log.to_fraction(-2.0, domain), None);
    assert_eq!(Scale::Linear.from_fraction(f64::NAN, domain), None);
}

#[test]
fn test_scale_rejects_invalid_domains() {
    assert_eq!(Scale::Linear.to_fraction(1.0, (2.0, 2.0)), None);
    assert_eq!(Scale::Linear.to_fraction(1.0, (3.0, 2.0)), None);
    assert_eq!(Scale::Linear.to_fraction(1.0, (f64::NAN, 2.0)), None);
    assert_eq!(Scale::Linear.from_fraction(0.5, (0.0, f64::INFINITY)), None);
    assert_eq!(Scale::Log.to_fraction(1.0, (0.0, 10.0)), None);
    assert_eq!(Scale::Log.from_fraction(0.5, (-1.0, 10.0)), None);
}

// ===== Construction =====

#[test]
fn test_zero_bins_rejected() {
    let r = Histogram::from_values(&[1.0], 0, Scale::Linear);
    assert!(matches!(r, Err(HistogramError::ZeroBins)));
}

#[test]
fn test_non_finite_value_rejected_with_index() {
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let r = Histogram::from_values(&[1.0, 2.0, bad], 4, Scale::Linear);
        assert!(matches!(
            r,
            Err(HistogramError::NonFiniteValue { index: 2 })
        ));
    }
}

#[test]
fn test_log_rejects_non_positive_with_index() {
    let r = Histogram::from_values(&[1.0, 0.0], 4, Scale::Log);
    assert!(matches!(
        r,
        Err(HistogramError::NonPositiveValue { index: 1 })
    ));
    let neg = Histogram::from_values(&[-3.0], 4, Scale::Log);
    assert!(matches!(
        neg,
        Err(HistogramError::NonPositiveValue { index: 0 })
    ));
}

#[test]
fn test_empty_data_is_defined() {
    let h = Histogram::from_values(&[], 5, Scale::Linear).expect("empty is valid");
    assert_eq!(h.counts(), &[0, 0, 0, 0, 0]);
    assert_eq!(h.total(), 0);
    assert_eq!(h.domain(), None);
    assert_eq!(h.bin_range(0), None);
    assert_eq!(h.scale(), Scale::Linear);
    assert_eq!(h.bin_count(), 5);
}

#[test]
fn test_linear_counts_and_domain() {
    let values = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let h = Histogram::from_values(&values, 4, Scale::Linear).expect("valid");
    assert_eq!(h.counts(), &[2, 2, 2, 3]);
    assert_eq!(h.total(), 9);
    assert_eq!(h.domain(), Some((0.0, 8.0)));
    assert_eq!(h.bin_range(0), Some((0.0, 2.0)));
    assert_eq!(h.bin_range(3), Some((6.0, 8.0)));
    assert_eq!(h.bin_range(4), None);
}

#[test]
fn test_all_equal_data_lands_in_centre_bin() {
    let h = Histogram::from_values(&[4.0, 4.0, 4.0], 5, Scale::Linear).expect("valid");
    assert_eq!(h.counts(), &[0, 0, 3, 0, 0]);
    let (lo, hi) = h.domain().expect("domain");
    assert!(lo < 4.0 && 4.0 < hi);
}

#[test]
fn test_all_equal_log_data_lands_in_centre_bin() {
    let h = Histogram::from_values(&[10.0, 10.0], 3, Scale::Log).expect("valid");
    assert_eq!(h.counts(), &[0, 2, 0]);
    let (lo, hi) = h.domain().expect("domain");
    assert!(lo < 10.0 && 10.0 < hi);
}

#[test]
fn test_log_bins_are_geometric() {
    let values = [1.0, 10.0, 100.0, 1000.0];
    let log = Histogram::from_values(&values, 2, Scale::Log).expect("valid");
    assert_eq!(log.counts(), &[2, 2]);
    let lin = Histogram::from_values(&values, 2, Scale::Linear).expect("valid");
    assert_eq!(lin.counts(), &[3, 1]);
    let (_, mid) = log.bin_range(0).expect("bin 0");
    assert!(close(mid, 10f64.powf(1.5)));
}

// ===== Brush =====

#[test]
fn test_brush_orders_bounds_and_rejects_non_finite() {
    let b = Brush::new(5.0, 2.0).expect("finite");
    assert_eq!((b.lo(), b.hi()), (2.0, 5.0));
    assert!(Brush::new(f64::NAN, 1.0).is_none());
    assert!(Brush::new(0.0, f64::INFINITY).is_none());
    assert!(b.contains(2.0) && b.contains(5.0) && b.contains(3.0));
    assert!(!b.contains(1.9));
    assert!(!b.contains(5.1));
}

#[test]
fn test_set_brush_rejects_non_finite() {
    let mut h = Histogram::from_values(&[0.0, 8.0], 4, Scale::Linear).expect("valid");
    assert_eq!(
        h.set_brush(f64::NAN, 1.0),
        Err(HistogramError::NonFiniteBrush)
    );
    assert_eq!(h.brush(), None);
}

#[test]
fn test_set_brush_rejects_non_positive_on_log_scale() {
    let mut h = Histogram::from_values(&[1.0, 10.0], 2, Scale::Log).expect("valid");
    assert_eq!(h.set_brush(0.0, 5.0), Err(HistogramError::NonPositiveBrush));
    assert_eq!(
        h.set_brush(-1.0, 5.0),
        Err(HistogramError::NonPositiveBrush)
    );
    assert_eq!(h.brush(), None);
    assert_eq!(h.set_brush(1.0, 5.0), Ok(()));
    assert_eq!(h.brush(), Brush::new(1.0, 5.0));
}

#[test]
fn test_clear_brush() {
    let mut h = Histogram::from_values(&[0.0, 8.0], 4, Scale::Linear).expect("valid");
    h.set_brush(1.0, 2.0).expect("finite");
    h.clear_brush();
    assert_eq!(h.brush(), None);
}

// ===== Pixel <-> value mapping =====

fn laid_out() -> Histogram {
    let values = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let mut h = Histogram::from_values(&values, 4, Scale::Linear).expect("valid");
    h.layout(Rect::new(10.0, 0.0, 80.0, 40.0));
    h
}

#[test]
fn test_value_to_pixel_maps_domain_edges_and_middle() {
    let h = laid_out();
    assert_eq!(h.value_to_pixel(0.0), Some(10.0));
    assert_eq!(h.value_to_pixel(4.0), Some(50.0));
    assert_eq!(h.value_to_pixel(8.0), Some(90.0));
}

#[test]
fn test_value_to_pixel_clamps_outside_domain() {
    let h = laid_out();
    assert_eq!(h.value_to_pixel(100.0), Some(90.0));
    assert_eq!(h.value_to_pixel(-100.0), Some(10.0));
}

#[test]
fn test_value_to_pixel_rejects_non_finite() {
    let h = laid_out();
    assert_eq!(h.value_to_pixel(f64::NAN), None);
}

#[test]
fn test_pixel_to_value_maps_and_clamps() {
    let h = laid_out();
    assert_eq!(h.pixel_to_value(50.0), Some(4.0));
    assert_eq!(h.pixel_to_value(-100.0), Some(0.0));
    assert_eq!(h.pixel_to_value(1000.0), Some(8.0));
    assert_eq!(h.pixel_to_value(f32::NAN), None);
}

#[test]
fn test_pixel_value_round_trip() {
    let h = laid_out();
    for v in [0.0, 2.5, 6.0, 8.0] {
        let px = h.value_to_pixel(v).expect("pixel");
        let back = h.pixel_to_value(px).expect("value");
        assert!(close(back, v));
    }
}

#[test]
fn test_mapping_unavailable_before_layout_or_without_data() {
    let h = Histogram::from_values(&[0.0, 8.0], 4, Scale::Linear).expect("valid");
    assert_eq!(h.value_to_pixel(4.0), None);
    assert_eq!(h.pixel_to_value(50.0), None);
    let empty = Histogram::from_values(&[], 4, Scale::Linear).expect("valid");
    assert_eq!(empty.value_to_pixel(4.0), None);
    assert_eq!(empty.pixel_to_value(50.0), None);
}

#[test]
fn test_brush_from_pixels_orders_and_maps() {
    let mut h = laid_out();
    let forward = h.brush_from_pixels(30.0, 70.0);
    assert_eq!(forward, Brush::new(2.0, 6.0));
    assert_eq!(h.brush(), Brush::new(2.0, 6.0));
    let reversed = h.brush_from_pixels(70.0, 30.0);
    assert_eq!(reversed, Brush::new(2.0, 6.0));
}

#[test]
fn test_brush_from_pixels_none_when_unmappable() {
    let mut h = laid_out();
    assert_eq!(h.brush_from_pixels(f32::NAN, 70.0), None);
    assert_eq!(h.brush(), None);
    let mut empty = Histogram::from_values(&[], 4, Scale::Linear).expect("valid");
    empty.layout(Rect::new(0.0, 0.0, 80.0, 40.0));
    assert_eq!(empty.brush_from_pixels(10.0, 20.0), None);
    assert_eq!(empty.brush(), None);
}

// ===== Widget trait =====

#[test]
fn test_type_id_is_histogram() {
    let h = laid_out();
    assert_eq!(Widget::type_id(&h), TypeId::of::<Histogram>());
}

#[test]
fn test_measure_and_layout() {
    let mut h = laid_out();
    let size = h.measure(Constraints::loose(Size::new(400.0, 300.0)));
    assert_eq!(size, Size::new(200.0, 100.0));
    let r = h.layout(Rect::new(0.0, 0.0, 160.0, 60.0));
    assert_eq!(r.size, Size::new(160.0, 60.0));
}

#[test]
fn test_paint_one_bar_per_non_empty_bin() {
    let h = laid_out();
    let mut canvas = RecordingCanvas::new();
    h.paint(&mut canvas);
    assert_eq!(canvas.command_count(), 4);
    match &canvas.commands()[0] {
        DrawCommand::Rect { bounds, .. } => {
            // bin 0 has 2 of max 3 counts over a 40 px plot height
            assert!((bounds.height - 40.0 * 2.0 / 3.0).abs() < 1e-4);
        }
        _ => panic!("Expected bar Rect"),
    }
}

#[test]
fn test_paint_empty_histogram_draws_nothing() {
    let mut h = Histogram::from_values(&[], 4, Scale::Linear).expect("valid");
    h.layout(Rect::new(0.0, 0.0, 80.0, 40.0));
    let mut canvas = RecordingCanvas::new();
    h.paint(&mut canvas);
    assert_eq!(canvas.command_count(), 0);
}

#[test]
fn test_paint_draws_brush_band() {
    let mut h = laid_out();
    h.set_brush(2.0, 6.0).expect("finite");
    let mut canvas = RecordingCanvas::new();
    h.paint(&mut canvas);
    assert_eq!(canvas.command_count(), 5);
    match canvas.commands().last() {
        Some(DrawCommand::Rect { bounds, .. }) => {
            assert!((bounds.x - 30.0).abs() < 1e-4);
            assert!((bounds.width - 40.0).abs() < 1e-4);
        }
        _ => panic!("Expected brush Rect last"),
    }
}

#[test]
fn test_paint_skips_brush_without_mapping() {
    let mut h = Histogram::from_values(&[], 4, Scale::Linear).expect("valid");
    h.layout(Rect::new(0.0, 0.0, 80.0, 40.0));
    h.set_brush(2.0, 6.0).expect("finite");
    let mut canvas = RecordingCanvas::new();
    h.paint(&mut canvas);
    assert_eq!(canvas.command_count(), 0);
}

#[test]
fn test_event_is_not_consumed_and_widget_is_static() {
    let mut h = laid_out();
    let event = Event::MouseMove {
        position: Point::new(1.0, 1.0),
    };
    assert!(h.event(&event).is_none());
    assert!(!h.is_interactive());
    assert!(!h.is_focusable());
    assert!(h.children().is_empty());
    assert!(h.children_mut().is_empty());
    assert_eq!(h.accessible_role(), AccessibleRole::Generic);
}

#[test]
fn test_accessible_name_and_test_id() {
    let h = Histogram::from_values(&[1.0], 2, Scale::Linear)
        .expect("valid")
        .accessible_name("Latency histogram")
        .test_id("latency-hist");
    assert_eq!(Widget::accessible_name(&h), Some("Latency histogram"));
    assert_eq!(Widget::test_id(&h), Some("latency-hist"));
}

#[test]
fn test_error_display_names_each_variant() {
    assert!(HistogramError::ZeroBins.to_string().contains("bin"));
    assert!(HistogramError::NonFiniteValue { index: 3 }
        .to_string()
        .contains('3'));
    assert!(HistogramError::NonPositiveValue { index: 1 }
        .to_string()
        .contains('1'));
    assert!(HistogramError::NonFiniteBrush.to_string().contains("brush"));
    assert!(HistogramError::NonPositiveBrush
        .to_string()
        .contains("brush"));
}

#[test]
fn test_paint_skips_empty_bins() {
    let mut h = Histogram::from_values(&[0.0, 8.0], 4, Scale::Linear).expect("valid");
    h.layout(Rect::new(0.0, 0.0, 80.0, 40.0));
    assert_eq!(h.counts(), &[1, 0, 0, 1]);
    let mut canvas = RecordingCanvas::new();
    h.paint(&mut canvas);
    assert_eq!(canvas.command_count(), 2);
}

// ===== Brick contract =====

#[test]
fn test_brick_contract() {
    let h = Histogram::from_values(&[1.0], 2, Scale::Linear)
        .expect("valid")
        .test_id("hist");
    assert_eq!(h.brick_name(), "Histogram");
    assert_eq!(h.assertions().len(), 1);
    assert_eq!(h.budget(), BrickBudget::uniform(16));
    assert!(h.verify().failed.is_empty());
    assert!(h.to_html().contains("brick-histogram"));
    assert!(h.to_css().contains(".brick-histogram"));
    assert_eq!(Brick::test_id(&h), Some("hist"));
}

// ===== Review FAIL b2b87ae2e: overflow and large magnitudes =====

fn assert_valid_domain(h: &Histogram) {
    let (lo, hi) = h.domain().expect("domain present");
    assert!(
        lo.is_finite() && hi.is_finite(),
        "domain ends must be finite"
    );
    assert!(hi > lo, "domain must be strictly increasing");
}

// F1: a span wider than f64::MAX must not overflow

#[test]
fn test_scale_fraction_handles_span_wider_than_f64_max() {
    let domain = (-1e308, 1e308);
    assert_eq!(Scale::Linear.to_fraction(1e308, domain), Some(1.0));
    assert_eq!(Scale::Linear.to_fraction(-1e308, domain), Some(0.0));
    assert_eq!(Scale::Linear.to_fraction(0.0, domain), Some(0.5));
    assert_eq!(Scale::Linear.from_fraction(0.5, domain), Some(0.0));
    assert_eq!(Scale::Linear.from_fraction(1.0, domain), Some(1e308));
}

#[test]
fn test_wide_linear_span_bins_both_ends() {
    let h = Histogram::from_values(&[-1e308, 1e308], 2, Scale::Linear).expect("valid");
    assert_eq!(h.counts(), &[1, 1]);
    assert_eq!(h.bin_range(0), Some((-1e308, 0.0)));
    assert_eq!(h.bin_range(1), Some((0.0, 1e308)));
}

#[test]
fn test_wide_linear_span_maps_without_nan() {
    let mut h = Histogram::from_values(&[-1e308, 1e308], 2, Scale::Linear).expect("valid");
    h.layout(Rect::new(10.0, 0.0, 80.0, 40.0));
    assert_eq!(h.value_to_pixel(-1e308), Some(10.0));
    assert_eq!(h.value_to_pixel(0.0), Some(50.0));
    assert_eq!(h.value_to_pixel(1e308), Some(90.0));
    assert_eq!(h.pixel_to_value(50.0), Some(0.0));
    assert_eq!(h.pixel_to_value(90.0), Some(1e308));
    let brush = h.brush_from_pixels(10.0, 90.0).expect("brush");
    assert_eq!((brush.lo(), brush.hi()), (-1e308, 1e308));
}

// F2: all-equal values at large magnitude must still give a valid domain

#[test]
fn test_all_equal_large_linear_value_gets_valid_domain() {
    let v = 1.7e18;
    let h = Histogram::from_values(&[v; 3], 4, Scale::Linear).expect("valid");
    assert_eq!(h.counts(), &[0, 0, 3, 0]);
    assert_valid_domain(&h);
    // With 4 bins the centre value sits on the low edge of bin 2 (fraction 0.5),
    // and bin_range is closed at both ends, so the bound is inclusive.
    let (lo, hi) = h.bin_range(2).expect("centre bin");
    assert!(lo <= v && v <= hi);
}

#[test]
fn test_all_equal_large_linear_value_maps_to_pixels() {
    let v = 1.7e18;
    let mut h = Histogram::from_values(&[v; 3], 4, Scale::Linear).expect("valid");
    h.layout(Rect::new(0.0, 0.0, 80.0, 40.0));
    let px = h.value_to_pixel(v).expect("pixel");
    assert!((0.0..=80.0).contains(&px));
    let back = h.pixel_to_value(px).expect("value");
    let (lo, hi) = h.bin_range(2).expect("centre bin");
    assert!(back >= lo && back <= hi);
    assert!(h.brush_from_pixels(0.0, 80.0).is_some());
}

#[test]
fn test_all_equal_f64_max_linear_gets_valid_domain() {
    let h = Histogram::from_values(&[f64::MAX; 2], 4, Scale::Linear).expect("valid");
    // The value is the top end of its own domain, so it counts in the last bin.
    assert_eq!(h.counts(), &[0, 0, 0, 2]);
    assert_valid_domain(&h);
}

#[test]
fn test_all_equal_f64_min_linear_gets_valid_domain() {
    let h = Histogram::from_values(&[f64::MIN; 2], 4, Scale::Linear).expect("valid");
    // The value is the low end of its own domain, so it counts in the first bin.
    assert_eq!(h.counts(), &[2, 0, 0, 0]);
    assert_valid_domain(&h);
}

#[test]
fn test_all_equal_f64_max_log_gets_valid_domain_and_maps() {
    let mut h = Histogram::from_values(&[f64::MAX], 4, Scale::Log).expect("valid");
    // f64::MAX is the high end of its log domain, so it counts in the last bin.
    assert_eq!(h.counts(), &[0, 0, 0, 1]);
    assert_valid_domain(&h);
    h.layout(Rect::new(0.0, 0.0, 80.0, 40.0));
    assert!(h.value_to_pixel(f64::MAX).is_some());
    assert!(h.pixel_to_value(40.0).is_some());
}

#[test]
fn test_all_equal_smallest_subnormal_log_gets_valid_domain() {
    let tiny = f64::from_bits(1);
    let h = Histogram::from_values(&[tiny], 4, Scale::Log).expect("valid");
    // The subnormal is the low end of its log domain, so it counts in the first bin.
    assert_eq!(h.counts(), &[1, 0, 0, 0]);
    assert_valid_domain(&h);
}

// F3: an infinite pixel is not a position

#[test]
fn test_pixel_to_value_rejects_infinite_pixels() {
    let h = laid_out();
    assert_eq!(h.pixel_to_value(f32::INFINITY), None);
    assert_eq!(h.pixel_to_value(f32::NEG_INFINITY), None);
}

#[test]
fn test_brush_from_pixels_rejects_infinite_pixels() {
    let mut h = laid_out();
    assert_eq!(h.brush_from_pixels(f32::NEG_INFINITY, f32::INFINITY), None);
    assert_eq!(h.brush(), None);
}

// F4: all-equal data is counted in the bin that holds the value

/// Assert that the one counted bin's range contains `value`, and that every
/// value was counted exactly once.
fn assert_counted_bin_holds(values: &[f64], scale: Scale) {
    let h = Histogram::from_values(values, 4, scale).expect("valid");
    assert_eq!(h.total(), values.len() as u64, "every value is counted");
    let index = h
        .counts()
        .iter()
        .position(|&c| c > 0)
        .expect("one counted bin");
    let value = values[0];
    let (lo, hi) = h.bin_range(index).expect("counted bin has a range");
    assert!(
        lo <= value && value <= hi,
        "bin {index} range [{lo}, {hi}] misses {value}"
    );
}

#[test]
fn test_all_equal_linear_1e308_counted_bin_holds_value() {
    assert_counted_bin_holds(&[1e308], Scale::Linear);
}

#[test]
fn test_all_equal_f64_max_log_counted_bin_holds_value() {
    assert_counted_bin_holds(&[f64::MAX], Scale::Log);
}

#[test]
fn test_all_equal_subnormal_log_counted_bin_holds_value() {
    assert_counted_bin_holds(&[f64::from_bits(1)], Scale::Log);
}

#[test]
fn test_all_equal_zero_linear_counted_bin_holds_value() {
    assert_counted_bin_holds(&[0.0], Scale::Linear);
}

#[test]
fn test_all_equal_f64_max_linear_counted_bin_holds_value() {
    assert_counted_bin_holds(&[f64::MAX], Scale::Linear);
}

#[test]
fn test_all_equal_f64_min_linear_counted_bin_holds_value() {
    assert_counted_bin_holds(&[f64::MIN], Scale::Linear);
}

#[test]
fn test_bin_range_endpoints_are_exact_domain_ends() {
    let h = Histogram::from_values(&[f64::MAX], 4, Scale::Log).expect("valid");
    let (lo, hi) = h.domain().expect("domain");
    assert_eq!(h.bin_range(0).expect("first").0, lo);
    assert_eq!(h.bin_range(3).expect("last").1, hi);
}

#[test]
fn test_all_equal_five_gets_half_unit_domain() {
    let h = Histogram::from_values(&[5.0; 3], 4, Scale::Linear).expect("valid");
    let (lo, hi) = h.domain().expect("domain");
    assert!(close(lo, 4.5) && close(hi, 5.5), "domain was ({lo}, {hi})");
    assert_eq!(h.counts(), &[0, 0, 3, 0]);
}

#[test]
fn test_to_fraction_huge_value_does_not_overflow_difference() {
    // x - lo overflows here; the halved form must give (MAX/2 + 1e308/2) / (1e308/2).
    let f = Scale::Linear
        .to_fraction(f64::MAX, (-1e308, 0.0))
        .expect("finite fraction");
    assert!(f.is_finite(), "fraction must be finite, got {f}");
    assert!((f - 2.797_693_134_862_315_8).abs() < 1e-9, "got {f}");
}

#[test]
fn test_brick_verify_measures_latency_and_fails_on_overrun() {
    let pass = verify_measured(&[BrickAssertion::MaxLatencyMs(1000)], || {});
    assert!(pass.failed.is_empty());
    assert_eq!(pass.passed.len(), 1);

    let slow = verify_measured(&[BrickAssertion::MaxLatencyMs(0)], || {
        std::thread::sleep(std::time::Duration::from_millis(5));
    });
    assert_eq!(
        slow.failed.len(),
        1,
        "a 5 ms render must fail a 0 ms budget"
    );
    assert!(slow.passed.is_empty());
}

#[test]
fn test_verify_measured_failed_entries_carry_a_reason() {
    // Each failed entry pairs the assertion with why it failed (review FAIL path).
    let v = verify_measured(
        &[
            BrickAssertion::MaxLatencyMs(0),
            BrickAssertion::Custom {
                name: "unmeasured".into(),
                validator_id: 0,
            },
        ],
        || std::thread::sleep(std::time::Duration::from_millis(5)),
    );
    assert_eq!(v.failed.len(), 2);
    let (over, over_reason) = &v.failed[0];
    assert!(matches!(over, BrickAssertion::MaxLatencyMs(0)));
    assert!(
        over_reason.contains("over the 0 ms budget"),
        "{over_reason}"
    );
    let (_, unmeasured_reason) = &v.failed[1];
    assert_eq!(unmeasured_reason, "no measurement here");
}

// ===== Review findings (lane 2, 2751c33) =====

#[test]
fn test_log_domain_whose_ends_collapse_in_log_space_is_invalid() {
    let hi: f64 = 1e100 + 1e86;
    assert!(hi > 1e100);
    assert_eq!(1e100f64.log10(), hi.log10());
    assert_eq!(Scale::Log.to_fraction(1e100, (1e100, hi)), None);
    assert_eq!(Scale::Log.from_fraction(0.5, (1e100, hi)), None);
}

#[test]
fn test_from_values_pads_a_log_domain_that_collapses() {
    let h = Histogram::from_values(&[1e100, 1e100 + 1e86], 4, Scale::Log).unwrap();
    assert_eq!(h.total(), 2);
    let (lo, hi) = h.domain().unwrap();
    assert!(Scale::Log.to_fraction(1e100, (lo, hi)).unwrap().is_finite());
    for i in 0..h.bin_count() {
        if h.counts()[i] > 0 {
            let (a, b) = h.bin_range(i).unwrap();
            assert!(a <= 1e100 && 1e100 + 1e86 <= b, "bin {i} = ({a}, {b})");
        }
    }
}

#[test]
fn test_total_saturates_on_deserialized_overflow() {
    let mut h = Histogram::from_values(&[0.0, 8.0], 2, Scale::Linear).unwrap();
    let mut json = serde_json::to_value(&h).unwrap();
    json["counts"] = serde_json::json!([u64::MAX, 1]);
    h = serde_json::from_value(json).unwrap();
    assert_eq!(h.total(), u64::MAX);
}

#[test]
fn test_value_to_pixel_refuses_infinite_width() {
    let mut h = Histogram::from_values(&[0.0, 8.0], 4, Scale::Linear).unwrap();
    h.layout(Rect::new(0.0, 0.0, f32::INFINITY, 40.0));
    assert_eq!(h.value_to_pixel(0.0), None);
    assert_eq!(h.pixel_to_value(1.0), None);
    h.layout(Rect::new(0.0, 0.0, 80.0, 40.0));
    assert_eq!(h.value_to_pixel(0.0), Some(0.0));
}

// ===== Log-scale overflow at the domain end =====

#[test]
fn test_log_from_fraction_at_full_f64_max_domain_stays_in_domain() {
    // f64::MAX.log10() rounds up, so 10^(log10(MAX)) overflows to infinity.
    // The end of the domain must still map back to a value inside it.
    let domain = (1.0, f64::MAX);
    let v = Scale::Log
        .from_fraction(1.0, domain)
        .expect("fraction 1.0 lies inside the domain");
    assert!(v.is_finite() && (1.0..=f64::MAX).contains(&v), "got {v}");
    assert_eq!(v, f64::MAX);
    let lo = Scale::Log
        .from_fraction(0.0, domain)
        .expect("fraction 0.0 lies inside the domain");
    assert_eq!(lo, 1.0);
}

#[test]
fn test_log_histogram_at_f64_max_pixel_to_value_is_some() {
    let mut h = Histogram::from_values(&[f64::MAX], 4, Scale::Log).unwrap();
    h.layout(Rect::new(0.0, 0.0, 80.0, 40.0));
    let (lo, hi) = h.domain().expect("domain set for data");
    for x in [0.0_f32, 80.0, 100.0] {
        let v = h
            .pixel_to_value(x)
            .unwrap_or_else(|| panic!("pixel {x} must map to a value"));
        assert!(
            (lo..=hi).contains(&v),
            "pixel {x} -> {v} outside ({lo}, {hi})"
        );
    }
}

#[test]
fn test_log_brush_from_pixels_at_f64_max_is_some() {
    let mut h = Histogram::from_values(&[f64::MAX], 4, Scale::Log).unwrap();
    h.layout(Rect::new(0.0, 0.0, 80.0, 40.0));
    let brush = h
        .brush_from_pixels(0.0, 80.0)
        .expect("a brush across the full width must be representable");
    let (lo, hi) = h.domain().expect("domain set for data");
    assert!(lo <= brush.lo() && brush.hi() <= hi);
}

#[test]
fn test_log_bin_range_interior_edges_near_f64_max_are_some() {
    let v_lo = f64::from_bits(f64::MAX.to_bits() - 528);
    let h = Histogram::from_values(&[v_lo, f64::MAX], 4, Scale::Log).unwrap();
    let (lo, hi) = h.domain().expect("domain set for data");
    for index in 0..4 {
        let (a, b) = h
            .bin_range(index)
            .unwrap_or_else(|| panic!("bin {index} edges must be representable"));
        assert!(
            lo <= a && a <= b && b <= hi,
            "bin {index} = ({a}, {b}) outside ({lo}, {hi})"
        );
    }
}
