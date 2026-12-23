//! Progressive Knowledge Distillation
//!
//! Matches student hidden states to teacher hidden states at selected layers.
//! Based on Sun et al. (2019).

use ndarray::Array2;

/// Progressive Knowledge Distillation
///
/// Matches student hidden states to teacher hidden states at selected layers.
/// Based on Sun et al. (2019).
#[derive(Debug, Clone)]
pub struct ProgressiveDistillation {
    /// Layer mapping: (student_layer, teacher_layer)
    pub layer_mapping: Vec<(usize, usize)>,
    /// Loss weight for hidden state matching
    pub hidden_weight: f32,
    /// Projection matrix for dimension alignment (student_dim x teacher_dim)
    /// Used when student hidden size differs from teacher hidden size.
    pub projection: Option<Array2<f32>>,
}

impl Default for ProgressiveDistillation {
    fn default() -> Self {
        Self {
            layer_mapping: vec![(0, 2), (1, 5), (2, 8), (3, 11)],
            hidden_weight: 1.0,
            projection: None,
        }
    }
}

impl ProgressiveDistillation {
    /// Create new progressive distillation config
    #[must_use]
    pub fn new(layer_mapping: Vec<(usize, usize)>) -> Self {
        Self { layer_mapping, hidden_weight: 1.0, projection: None }
    }

    /// Set projection layer for dimension alignment
    ///
    /// Creates a linear projection matrix to align student hidden states
    /// to teacher hidden size. Initialized with Xavier uniform.
    ///
    /// # Arguments
    ///
    /// * `student_dim` - Student model hidden dimension
    /// * `teacher_dim` - Teacher model hidden dimension
    #[must_use]
    pub fn with_projection(mut self, student_dim: usize, teacher_dim: usize) -> Self {
        use rand::Rng;

        // Xavier uniform initialization
        let scale = (6.0 / (student_dim + teacher_dim) as f32).sqrt();
        let mut rng = rand::rng();

        let projection =
            Array2::from_shape_fn((student_dim, teacher_dim), |_| rng.random_range(-scale..scale));

        self.projection = Some(projection);
        self
    }

    /// Set hidden state loss weight
    #[must_use]
    pub fn with_weight(mut self, weight: f32) -> Self {
        self.hidden_weight = weight;
        self
    }

    /// Compute hidden state matching loss
    ///
    /// Uses MSE loss between projected student and teacher hidden states.
    /// If projection layer is set and shapes differ, projects student to teacher dimension.
    ///
    /// # Panics
    ///
    /// Panics if inputs are empty or any pair `(s, t)` has out-of-range indices, empty arrays,
    /// differing shapes without projection, mismatched batch sizes, or wrong projection shape.
    pub fn hidden_state_loss(
        &self,
        student_hidden: &[Array2<f32>],
        teacher_hidden: &[Array2<f32>],
    ) -> f32 {
        assert!(
            !self.layer_mapping.is_empty()
                && !student_hidden.is_empty()
                && !teacher_hidden.is_empty(),
            "nothing to compare: got {} mapped layers, {} student and {} teacher",
            self.layer_mapping.len(),
            student_hidden.len(),
            teacher_hidden.len()
        );

        let mut total_loss = 0.0;

        for &(s, t) in &self.layer_mapping {
            let (sn, tn) = (student_hidden.len(), teacher_hidden.len());
            assert!(s < sn && t < tn, "pair ({s}, {t}) out of range: {sn} student, {tn} teacher");
            let (s_h, t_h) = (&student_hidden[s], &teacher_hidden[t]);
            let (ss, ts) = (s_h.shape(), t_h.shape());
            assert!(!s_h.is_empty() && !t_h.is_empty(), "pair ({s}, {t}) empty: {ss:?} vs {ts:?}");

            if s_h.dim() == t_h.dim() {
                total_loss += (s_h - t_h).mapv(|x| x * x).mean().unwrap_or(0.0);
            } else if let Some(proj) = self.projection.as_ref() {
                let (ps, exp) = (proj.shape(), [ss[1], ts[1]]);
                assert!(ss[0] == ts[0], "pair ({s}, {t}) batch mismatch: {ss:?} vs {ts:?}");
                assert!(ps == exp, "pair ({s}, {t}) proj {ps:?} != {exp:?} ({ss:?}, {ts:?})");
                total_loss += (&s_h.dot(proj) - t_h).mapv(|x| x * x).mean().unwrap_or(0.0);
            } else {
                assert!(self.projection.is_some(), "pair ({s}, {t}) no proj: {ss:?} vs {ts:?}");
            }
        }

        self.hidden_weight * total_loss / self.layer_mapping.len() as f32
    }
}
