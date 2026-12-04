//! Interaction to Next Paint (INP) over a scripted list of interactions (#7557).
//!
//! Sits next to the LCP / CLS metric types in [`crate::performance`].

use crate::performance::{Measurement, MetricType};
use crate::result::{ProbarError, ProbarResult};

/// Interaction durations (Event Timing `duration`, ms) from a scripted run.
#[derive(Debug, Clone, Default)]
pub struct InteractionTimings {
    interactions: Vec<(String, f64)>,
    /// Count of non-finite or negative durations refused by `record`.
    rejected: usize,
}

impl InteractionTimings {
    /// Empty run: no interactions, INP not measured.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Record one interaction's duration (input delay + handler + next paint).
    ///
    /// A non-finite or negative duration is not a measurement: it is not
    /// stored, and it makes [`Self::check_inp`] fail for the whole run.
    pub fn record(&mut self, name: &str, duration_ms: f64) {
        if duration_ms.is_finite() && duration_ms >= 0.0 {
            self.interactions.push((name.to_string(), duration_ms));
        } else {
            self.rejected += 1;
        }
    }

    /// INP in ms: worst duration, skipping one outlier per 50 interactions.
    /// `None` when nothing was recorded ("not measured", never zero) or when
    /// any duration was rejected (the run is not trusted).
    #[must_use]
    pub fn inp_ms(&self) -> Option<f64> {
        if self.rejected > 0 || self.interactions.is_empty() {
            return None;
        }
        let mut d: Vec<f64> = self.interactions.iter().map(|(_, v)| *v).collect();
        d.sort_by(|a, b| b.total_cmp(a));
        d.get((d.len() / 50).min(d.len() - 1)).copied()
    }

    /// INP as a [`Measurement`] named `inp`, if measured.
    #[must_use]
    pub fn measurement(&self) -> Option<Measurement> {
        self.inp_ms()
            .map(|v| Measurement::new(MetricType::Custom, "inp", v, "ms"))
    }

    /// Fail when INP exceeds `limit_ms`, or when INP was not measured.
    pub fn check_inp(&self, limit_ms: f64) -> ProbarResult<()> {
        if !limit_ms.is_finite() || limit_ms < 0.0 {
            return Err(ProbarError::AssertionError {
                message: "inp: limit must be finite and >= 0".to_string(),
            });
        }
        if self.rejected > 0 {
            return Err(ProbarError::AssertionError {
                message: format!(
                    "inp: {} invalid duration(s) (non-finite or negative); run not trusted",
                    self.rejected
                ),
            });
        }
        match self.inp_ms() {
            None => Err(ProbarError::AssertionError {
                message: "inp: not measured (no interactions recorded)".to_string(),
            }),
            Some(v) if v > limit_ms => Err(ProbarError::AssertionError {
                message: format!("inp: {v:.2} ms exceeds limit {limit_ms:.2} ms"),
            }),
            Some(_) => Ok(()),
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    /// Scripted interaction durations (ms): Event Timing `duration` per event.
    fn fixture(durations: &[f64]) -> InteractionTimings {
        let mut t = InteractionTimings::new();
        for (i, d) in durations.iter().enumerate() {
            t.record(&format!("click-{i}"), *d);
        }
        t
    }

    #[test]
    fn slow_handler_fails_200ms_limit() {
        let t = fixture(&[40.0, 450.0, 60.0]);
        // Mutation: check() ignoring the limit (always Ok) turns this red.
        assert!(t.check_inp(200.0).is_err());
    }

    #[test]
    fn fast_handler_passes_200ms_limit() {
        let t = fixture(&[16.0, 48.0, 32.0]);
        // Mutation: check() always Err, or comparing with `<` flipped, turns this red.
        assert!(t.check_inp(200.0).is_ok());
    }

    #[test]
    fn no_interactions_is_not_measured_not_zero() {
        let t = InteractionTimings::new();
        // Mutation: returning Some(0.0) for an empty run turns this red.
        assert_eq!(t.inp_ms(), None);
        // Mutation: empty run passing/failing the limit as a measured value turns this red.
        let err = t.check_inp(200.0).unwrap_err().to_string();
        assert!(err.contains("not measured"), "{err}");
    }

    #[test]
    fn inp_is_worst_interaction_under_50() {
        let t = fixture(&[10.0, 90.0, 30.0]);
        // Mutation: using mean (43.3) or last (30) instead of worst turns this red.
        assert_eq!(t.inp_ms(), Some(90.0));
    }

    #[test]
    fn inp_ignores_single_outlier_per_50_interactions() {
        let mut d = vec![20.0; 99];
        d.push(900.0);
        let t = fixture(&d);
        // 100 interactions: len/50 = 2, so the two worst are skipped (900 and one 20). Mutation: plain max (900) turns this red.
        assert_eq!(t.inp_ms(), Some(20.0));
    }

    #[test]
    fn rejected_run_has_no_measurement() {
        let t = fixture(&[f64::NAN, 10.0]);
        // Mutation: inp_ms/measurement ignoring `rejected` (returns 10.0) turns this red.
        assert_eq!(t.inp_ms(), None);
        assert!(t.measurement().is_none());
        let err = t.check_inp(200.0).unwrap_err().to_string();
        assert!(err.contains("invalid duration"), "{err}");
    }

    #[test]
    fn nan_duration_fails_the_limit() {
        // Mutation: record() accepting NaN (total_cmp sorts it first, `NaN > limit` is false) turns this red.
        assert!(fixture(&[450.0, f64::NAN]).check_inp(200.0).is_err());
    }

    #[test]
    fn negative_duration_fails_the_limit() {
        // Mutation: record() accepting a negative duration (a slow run reads green) turns this red.
        assert!(fixture(&[450.0, -1.0]).check_inp(200.0).is_err());
        assert!(fixture(&[10.0, -5.0]).check_inp(200.0).is_err());
    }

    #[test]
    fn nan_limit_fails_closed() {
        // Mutation: dropping the limit guard (`v > NaN` is false => Ok) turns this red.
        let err = fixture(&[450.0])
            .check_inp(f64::NAN)
            .unwrap_err()
            .to_string();
        assert!(err.contains("limit must be finite"), "{err}");
        assert!(fixture(&[10.0]).check_inp(f64::NAN).is_err());
    }

    #[test]
    fn infinite_limit_fails_closed() {
        // Mutation: accepting an infinite limit (everything passes) turns this red.
        assert!(fixture(&[450.0]).check_inp(f64::INFINITY).is_err());
        assert!(fixture(&[10.0]).check_inp(f64::NEG_INFINITY).is_err());
        assert!(fixture(&[10.0]).check_inp(-1.0).is_err());
    }

    #[test]
    fn metric_type_has_inp() {
        // Mutation: changing the metric type from Custom (performance.rs is gate-locked) turns this red.
        let m = InteractionTimings::new().measurement().is_none();
        assert!(m);
        let m = fixture(&[75.0]).measurement().unwrap();
        assert_eq!(m.metric_type, MetricType::Custom);
        // Mutation: renaming the measurement away from "inp" turns this red.
        assert_eq!(m.name, "inp");
        assert_eq!(m.unit, "ms");
    }
}
