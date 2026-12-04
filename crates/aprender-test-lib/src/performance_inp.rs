//! Interaction to Next Paint (INP) over a scripted list of interactions (#7557).
//!
//! Sits next to the LCP / CLS metric types in [`crate::performance`].

use crate::performance::{Measurement, MetricType};
use crate::result::{ProbarError, ProbarResult};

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
        // 100 interactions: p98 skips the single worst. Mutation: plain max (900) turns this red.
        assert_eq!(t.inp_ms(), Some(20.0));
    }

    #[test]
    fn metric_type_has_inp() {
        // Mutation: removing the variant is a compile error; wrong metric type turns this red.
        let m = InteractionTimings::new().measurement().is_none();
        assert!(m);
        let m = fixture(&[75.0]).measurement().unwrap();
        assert_eq!(m.metric_type, MetricType::InteractionToNextPaint);
        assert_eq!(m.unit, "ms");
    }
}
