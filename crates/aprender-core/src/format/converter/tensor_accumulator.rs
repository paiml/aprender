
/// Map tensor names to APR canonical format.
///
/// Postcondition: output tensor count equals input count (name mapping is bijective).
#[provable_contracts_macros::ensures(ret.len() == tensors.len())]
pub(crate) fn map_tensor_names(
    tensors: &BTreeMap<String, (Vec<f32>, Vec<usize>)>,
    architecture: Architecture,
) -> BTreeMap<String, (Vec<f32>, Vec<usize>)> {
    contract_pre_name_bijection!();
    let result: BTreeMap<String, (Vec<f32>, Vec<usize>)> = tensors
        .iter()
        .map(|(name, data)| {
            let mapped_name = architecture.map_name(name);
            (mapped_name, data.clone())
        })
        .collect();
    result
}

/// Check tensor expectations and return error message if failed.
fn check_tensor_expectation(
    name: &str,
    stats: &TensorStats,
    options: &ImportOptions,
) -> Option<String> {
    if options.validation == ValidationConfig::None {
        return None;
    }
    let expectation = TensorExpectation::for_tensor(name)?;
    let err = expectation.check(stats).err()?;
    if options.validation == ValidationConfig::Strict && options.strict {
        Some(format!("{name}: {err}"))
    } else {
        None
    }
}

/// Check for special values (NaN/Inf) and return error messages.
fn check_special_values(name: &str, stats: &TensorStats, options: &ImportOptions) -> Vec<String> {
    if options.validation == ValidationConfig::None {
        return Vec::new();
    }
    let mut errors = Vec::new();
    if stats.nan_count > 0 {
        errors.push(format!("{name}: contains {} NaN values", stats.nan_count));
    }
    if stats.inf_count > 0 {
        errors.push(format!("{name}: contains {} Inf values", stats.inf_count));
    }
    errors
}

/// Validate a single tensor and collect errors.
pub(crate) fn validate_single_tensor(
    name: &str,
    data: &[f32],
    options: &ImportOptions,
    validator: &mut AprValidator,
    errors: &mut Vec<String>,
) {
    if !data.is_empty() {
        record_tensor_stats(name, compute_tensor_stats(name, data), options, validator, errors);
    }
}

fn record_tensor_stats(
    name: &str,
    stats: TensorStats,
    options: &ImportOptions,
    validator: &mut AprValidator,
    errors: &mut Vec<String>,
) {
    if let Some(err) = check_tensor_expectation(name, &stats, options) {
        errors.push(err);
    }
    errors.extend(check_special_values(name, &stats, options));
    validator.add_tensor_stats(stats);
}

fn compute_f16_raw_tensor_stats(name: &str, raw_bytes: &[u8], is_bf16: bool) -> TensorStats {
    let (mut acc, mut w_mean, mut m2) = (TensorAccumulator::new(), 0.0f64, 0.0f64);
    for c in raw_bytes.chunks_exact(2) {
        let bits = u16::from_le_bytes([c[0], c[1]]);
        let v = if is_bf16 {
            f32::from_bits(u32::from(bits) << 16)
        } else {
            super::f16_to_f32(bits)
        };
        acc.accumulate(v);
        if v.is_finite() {
            let d = f64::from(v) - w_mean;
            w_mean += d / acc.valid_count as f64;
            m2 += d * (f64::from(v) - w_mean);
        }
    }
    let std = if acc.valid_count > 1 { (m2 / (acc.valid_count - 1) as f64).sqrt() as f32 } else { 0.0 };
    acc.into_stats(name, raw_bytes.len() / 2, std)
}

/// Required tensor alternatives for strict mode validation (DEFECT-001 fix)
/// At least one tensor from each group must be present for a model to be considered complete.
/// Each group represents equivalent tensors that may have different names across formats.
const STRICT_REQUIRED_TENSOR_GROUPS: &[&[&str]] = &[
    // Final layer norm - different formats use different names:
    // - SafeTensors (HuggingFace): model.norm.weight
    // - GGUF: output_norm.weight (mapped to model.norm.weight)
    // - Some models: norm.weight
    &["model.norm.weight", "norm.weight", "output_norm.weight"],
];

/// Check if any tensor from a group of alternatives is present
fn has_required_tensor(
    tensor_names: &std::collections::HashSet<&str>,
    alternatives: &[&str],
) -> bool {
    alternatives.iter().any(|&name| tensor_names.contains(name))
}

/// Validate tensors (F32 and F16/BF16 passthrough) according to architecture expectations.
pub(crate) fn validate_tensors(
    tensors: &BTreeMap<String, (Vec<f32>, Vec<usize>)>,
    f16_raw: &BTreeMap<String, (Vec<u8>, Vec<usize>, bool)>,
    options: &ImportOptions,
) -> Result<ValidationReport> {
    let mut validator = AprValidator::new();
    let mut validation_errors = Vec::new();

    // DEFECT-001 FIX: Check for required tensors in strict mode
    if options.strict {
        let tensor_names: std::collections::HashSet<&str> =
            tensors.keys().map(|s| s.as_str()).collect();

        for alternatives in STRICT_REQUIRED_TENSOR_GROUPS {
            if !has_required_tensor(&tensor_names, alternatives) {
                validation_errors.push(format!(
                    "Missing required tensor: {} (or equivalents: {})",
                    alternatives[0],
                    alternatives[1..].join(", ")
                ));
            }
        }
    }

    for (name, (data, _shape)) in tensors {
        if !data.is_empty() {
            validate_single_tensor(name, data, options, &mut validator, &mut validation_errors);
        } else if let Some((raw, shape, is_bf16)) = f16_raw.get(name) {
            // Corrupt payload (short, odd, or overflowing shape): fail regardless of strict.
            let expected = shape.iter().try_fold(2usize, |a, &d| a.checked_mul(d));
            if expected != Some(raw.len()) {
                return Err(AprenderError::FormatError {
                    message: format!(
                        "{name}: {} payload bytes, shape {shape:?} needs {expected:?}",
                        raw.len()
                    ),
                });
            }
            record_tensor_stats(
                name,
                compute_f16_raw_tensor_stats(name, raw, *is_bf16),
                options,
                &mut validator,
                &mut validation_errors,
            );
        }
    }

    let report = validator.validate();

    if !validation_errors.is_empty() && options.strict {
        return Err(AprenderError::FormatError {
            message: format!(
                "Validation failed ({} errors):\n  - {}",
                validation_errors.len(),
                validation_errors.join("\n  - ")
            ),
        });
    }

    Ok(report)
}

/// Accumulator for tensor statistics during first pass.
pub(crate) struct TensorAccumulator {
    pub(crate) sum: f64,
    pub(crate) min: f32,
    pub(crate) max: f32,
    pub(crate) nan_count: usize,
    pub(crate) inf_count: usize,
    pub(crate) zero_count: usize,
    pub(crate) valid_count: usize,
}

impl TensorAccumulator {
    pub(crate) fn new() -> Self {
        Self {
            sum: 0.0,
            min: f32::INFINITY,
            max: f32::NEG_INFINITY,
            nan_count: 0,
            inf_count: 0,
            zero_count: 0,
            valid_count: 0,
        }
    }

    pub(crate) fn accumulate(&mut self, v: f32) {
        if v.is_nan() {
            self.nan_count += 1;
        } else if v.is_infinite() {
            self.inf_count += 1;
        } else {
            self.sum += v as f64;
            self.min = self.min.min(v);
            self.max = self.max.max(v);
            self.valid_count += 1;
            if v == 0.0 {
                self.zero_count += 1;
            }
        }
    }

    pub(crate) fn mean(&self) -> f32 {
        if self.valid_count > 0 {
            (self.sum / self.valid_count as f64) as f32
        } else {
            0.0
        }
    }

    pub(crate) fn safe_min(&self) -> f32 {
        if self.min == f32::INFINITY {
            0.0
        } else {
            self.min
        }
    }

    pub(crate) fn safe_max(&self) -> f32 {
        if self.max == f32::NEG_INFINITY {
            0.0
        } else {
            self.max
        }
    }

    pub(crate) fn into_stats(self, name: &str, count: usize, std: f32) -> TensorStats {
        let (min, max, mean) = (self.safe_min(), self.safe_max(), self.mean());
        TensorStats {
            name: name.to_string(),
            count,
            min,
            max,
            mean,
            std,
            nan_count: self.nan_count,
            inf_count: self.inf_count,
            zero_count: self.zero_count,
        }
    }
}

/// Compute standard deviation from data.
pub(crate) fn compute_std(data: &[f32], mean: f32, valid_count: usize) -> f32 {
    if valid_count <= 1 {
        return 0.0;
    }
    let variance_sum: f64 = data
        .iter()
        .filter(|v| !v.is_nan() && !v.is_infinite())
        .map(|&v| {
            let diff = v as f64 - mean as f64;
            diff * diff
        })
        .sum();
    ((variance_sum / (valid_count - 1) as f64).sqrt()) as f32
}

/// Compute statistics for a tensor
pub(crate) fn compute_tensor_stats(name: &str, data: &[f32]) -> TensorStats {
    if data.is_empty() {
        return TensorAccumulator::new().into_stats(name, 0, 0.0);
    }

    let mut acc = TensorAccumulator::new();
    for &v in data {
        acc.accumulate(v);
    }

    let std = compute_std(data, acc.mean(), acc.valid_count);
    acc.into_stats(name, data.len(), std)
}

#[cfg(test)]
mod f16_payload_len_tests {
    use super::*;

    #[test]
    fn bf16_payload_must_match_declared_shape() {
        // Header shape [4] needs 8 bytes. 2 and 7 (odd) are corrupt; 8 is valid.
        for (len, ok) in [(2usize, false), (7, false), (8, true)] {
            let tensors = BTreeMap::from([("w".to_string(), (Vec::new(), vec![4]))]);
            let raw = BTreeMap::from([("w".to_string(), (vec![0u8; len], vec![4], true))]);
            let res = validate_tensors(&tensors, &raw, &ImportOptions::default());
            assert_eq!(res.is_ok(), ok, "payload {len} bytes, shape [4]");
        }
    }
}
