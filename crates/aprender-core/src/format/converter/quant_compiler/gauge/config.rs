//! Ecosystem-safe bilinear gauge bounds, configuration, and Cauchy-Schwarz scaling.

use crate::error::{AprenderError, Result};

/// Bounded diagonal gauge scaling interval `[s_min, s_max]`.
///
/// Default bounds `[0.75, 1.33]` satisfy Law #1 outlier-shield preservation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GaugeBounds {
    /// Minimum allowed diagonal scale (`0.0 < s_min <= 1.0`).
    pub s_min: f64,
    /// Maximum allowed diagonal scale (`1.0 <= s_max`).
    pub s_max: f64,
}

impl Default for GaugeBounds {
    fn default() -> Self {
        Self {
            s_min: 0.75,
            s_max: 1.33,
        }
    }
}

impl GaugeBounds {
    /// Validate that `0.0 < s_min <= 1.0 <= s_max` and both bounds are finite.
    ///
    /// # Errors
    /// Returns [`AprenderError::InvalidHyperparameter`] if the interval is invalid.
    pub fn validate(&self) -> Result<()> {
        if !self.s_min.is_finite()
            || !self.s_max.is_finite()
            || self.s_min <= 0.0
            || self.s_min > 1.0
            || self.s_max < 1.0
        {
            return Err(AprenderError::InvalidHyperparameter {
                param: "gauge_bounds".to_string(),
                value: format!("[{}, {}]", self.s_min, self.s_max),
                constraint: "finite with 0.0 < s_min <= 1.0 <= s_max".to_string(),
            });
        }
        Ok(())
    }

    /// Check that a scale slice contains only finite values within `[s_min, s_max]`.
    pub(super) fn check_scales(&self, scales: &[f64]) -> Result<()> {
        self.validate()?;
        for (idx, &s) in scales.iter().enumerate() {
            if !s.is_finite() || s < self.s_min || s > self.s_max {
                return Err(AprenderError::InvalidHyperparameter {
                    param: format!("scales[{idx}]"),
                    value: s.to_string(),
                    constraint: format!("finite within [{}, {}]", self.s_min, self.s_max),
                });
            }
        }
        Ok(())
    }
}

/// Configuration for ecosystem-safe bilinear gauges (`G_stock^eco`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GaugeConfig {
    /// Allowed diagonal scale bounds.
    pub bounds: GaugeBounds,
    /// Enable residual stream permutation (`P_res != I`). Breaks `--mmproj`/LoRAs/drafts.
    pub enable_residual_perm: bool,
    /// Explicit caller acknowledgment that `enable_residual_perm` breaks external adapters.
    pub ack_breaks_ecosystem: bool,
    /// Prohibited W2A16 RMSNorm-into-2-bit fold (Law #1).
    pub fold_rmsnorm_into_2bit: bool,
    /// Prohibited post-norm orthogonal rotation (Pillar XX `T20a`).
    pub post_norm_orthogonal_rot: bool,
}

impl Default for GaugeConfig {
    fn default() -> Self {
        Self {
            bounds: GaugeBounds::default(),
            enable_residual_perm: false,
            ack_breaks_ecosystem: false,
            fold_rmsnorm_into_2bit: false,
            post_norm_orthogonal_rot: false,
        }
    }
}

impl GaugeConfig {
    /// Fail-closed validation of gauge configuration.
    ///
    /// # Errors
    /// Returns [`AprenderError::ValidationError`] if any prohibited transform is enabled,
    /// or [`AprenderError::InvalidHyperparameter`] if [`GaugeBounds`] are invalid.
    pub fn validate(&self) -> Result<()> {
        self.bounds.validate()?;

        if self.fold_rmsnorm_into_2bit {
            return Err(AprenderError::ValidationError {
                message: "Law #1 refusal: fold_rmsnorm_into_2bit=true destroys the FP32 outlier \
                          shield and degrades 2-bit quantization by 3.3x-3.6x"
                    .to_string(),
            });
        }

        if self.post_norm_orthogonal_rot {
            return Err(AprenderError::ValidationError {
                message: "Pillar XX T20a refusal: post_norm_orthogonal_rot=true violates \
                          post-norm invariance obstruction"
                    .to_string(),
            });
        }

        if self.enable_residual_perm && !self.ack_breaks_ecosystem {
            return Err(AprenderError::ValidationError {
                message: "Ecosystem safety refusal: enable_residual_perm=true breaks stock \
                          mmproj, LoRAs, and speculative draft models; set \
                          ack_breaks_ecosystem=true to override"
                    .to_string(),
            });
        }

        Ok(())
    }
}

/// Fail closed if any element in `slice` is non-finite.
pub(super) fn check_finite_slice(name: &str, slice: &[f64]) -> Result<()> {
    if let Some((idx, &val)) = slice.iter().enumerate().find(|(_, v)| !v.is_finite()) {
        return Err(AprenderError::ValidationError {
            message: format!("non-finite entry in {name}[{idx}]: {val}"),
        });
    }
    Ok(())
}

/// Compute bounded Cauchy-Schwarz optimal diagonal gauge scales:
/// `s_j = clamp(sqrt(act_rms[j] / weight_col_rms[j]), s_min, s_max)`.
///
/// Channels with `act_rms[j] == 0.0` or `weight_col_rms[j] == 0.0` safely default to `1.0`.
///
/// # Errors
/// Returns [`AprenderError`] if lengths mismatch, inputs are empty, or any entry is
/// negative or non-finite.
pub fn compute_cauchy_schwarz_scale(
    act_rms: &[f64],
    weight_col_rms: &[f64],
    bounds: GaugeBounds,
) -> Result<Vec<f64>> {
    bounds.validate()?;

    if act_rms.len() != weight_col_rms.len() {
        return Err(AprenderError::DimensionMismatch {
            expected: format!("act_rms.len() == weight_col_rms.len() ({})", act_rms.len()),
            actual: format!("weight_col_rms.len() = {}", weight_col_rms.len()),
        });
    }
    if act_rms.is_empty() {
        return Err(AprenderError::ValidationError {
            message: "compute_cauchy_schwarz_scale requires non-empty slices".to_string(),
        });
    }

    let mut scales = Vec::with_capacity(act_rms.len());
    for (idx, (&a, &w)) in act_rms.iter().zip(weight_col_rms.iter()).enumerate() {
        if !a.is_finite() || !w.is_finite() || a < 0.0 || w < 0.0 {
            return Err(AprenderError::InvalidHyperparameter {
                param: format!("rms[{idx}]"),
                value: format!("act={a}, weight={w}"),
                constraint: "finite and >= 0.0".to_string(),
            });
        }
        let s = if a == 0.0 || w == 0.0 {
            1.0
        } else {
            (a / w).sqrt().clamp(bounds.s_min, bounds.s_max)
        };
        scales.push(s);
    }

    Ok(scales)
}
