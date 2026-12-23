//! Asymmetric quantization range helpers.

/// Compute `(scale, zero_point)` for asymmetric quantization over `[min, max]`.
///
/// Anchors the range to include zero (`min <= 0 <= max`) so zero is exactly
/// representable and every value in `[min, max]` maps inside `qmin..=qmax`.
/// Returns `(1.0, qmin)` when the anchored range is empty or all-zero.
pub(crate) fn asymmetric_params(min: f32, max: f32, qmin: i32, qmax: i32) -> (f32, i32) {
    let min = min.min(0.0);
    let max = max.max(0.0);
    let range = max - min;
    if range == 0.0 {
        return (1.0, qmin);
    }
    let scale = (range / (qmax - qmin) as f32).max(f32::MIN_POSITIVE);
    let zero_point = (qmin as f32 - min / scale).round() as i32;
    (scale, zero_point)
}
