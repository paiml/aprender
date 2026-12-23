#[allow(clippy::wildcard_imports)]
use super::*;

impl NLLLoss {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn forward(&self, log_probs: &Tensor, targets: &Tensor) -> Tensor {
        assert_eq!(log_probs.ndim(), 2);
        assert_eq!(targets.ndim(), 1);

        let batch_size = log_probs.shape()[0];
        let num_classes = log_probs.shape()[1];

        let mut losses = Vec::with_capacity(batch_size);
        let mut picked = Vec::with_capacity(batch_size);
        for b in 0..batch_size {
            let target = targets.data()[b] as usize;
            assert!(
                target < num_classes,
                "Target class {target} out of bounds for {num_classes} classes"
            );
            picked.push(b * num_classes + target);
            losses.push(-log_probs.data()[b * num_classes + target]);
        }

        let mut loss = Tensor::new(&losses, &[batch_size]);
        record(log_probs, &mut loss, |_| NllBackward {
            shape: log_probs.shape().to_vec(),
            picked,
        });

        match self.reduction {
            Reduction::None => loss,
            Reduction::Mean => loss.mean(),
            Reduction::Sum => loss.sum(),
        }
    }
}

// ============================================================================
// Helper Functions
// ============================================================================

/// Element-wise absolute value.
///
/// PMAT-896: delegates to the autograd-aware `Tensor::abs` so the
/// computation graph stays connected. The previous `Tensor::from_vec`
/// implementation severed autograd, which silently zeroed every
/// `L1Loss` gradient (`L1Loss = mean(|pred - target|)`).
pub(super) fn abs(x: &Tensor) -> Tensor {
    x.abs()
}

/// Softmax computation for gradient tracking.
///
/// ONE PATH: Delegates to `nn::functional::softmax` (UCBD §4).
pub(super) fn softmax_2d(x: &Tensor) -> Tensor {
    crate::nn::functional::softmax(x, -1)
}

/// Log-softmax for numerical stability.
///
/// ONE PATH: Delegates to `nn::functional::log_softmax` (UCBD §4).
pub(super) fn log_softmax(x: &Tensor) -> Tensor {
    crate::nn::functional::log_softmax(x, -1)
}
