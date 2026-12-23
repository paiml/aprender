//! Asymmetric quantization range helpers.

/// Compute `(scale, zero_point)` for asymmetric quantization over `[min, max]`.
///
/// Anchors the range to include zero (`min <= 0 <= max`) so zero is exactly
/// representable and every value in `[min, max]` maps inside `qmin..=qmax`.
/// Returns `(1.0, qmin)` when the anchored range is empty or all-zero.
pub(crate) fn asymmetric_params(min: f32, max: f32, qmin: i32, qmax: i32) -> (f32, i32) {
    let min = f64::from(min.min(0.0));
    let max = f64::from(max.max(0.0));
    let range = max - min;
    if range == 0.0 {
        return (1.0, qmin);
    }
    let qrange = f64::from(qmax) - f64::from(qmin);
    let scale = ((range / qrange) as f32).max(f32::MIN_POSITIVE);
    let zero_point = (f64::from(qmin) - min / f64::from(scale)).round() as i32;
    (scale, zero_point.clamp(qmin, qmax))
}
