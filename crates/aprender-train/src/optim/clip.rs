//! Gradient clipping utilities

use crate::Tensor;

/// Sum of the squares of a parameter's gradient, 0 without one. Reads the gradient in
/// place: `Tensor::grad` would copy it.
fn grad_norm_sq(param: &Tensor) -> f32 {
    let cell = param.grad_cell();
    let grad = cell.borrow();
    grad.as_ref().map_or(0.0, |g| g.iter().map(|&x| x * x).sum())
}

/// Clip gradients by global norm
///
/// Computes the global norm of all gradients and scales them down if the norm
/// exceeds max_norm. This prevents exploding gradients while preserving the
/// relative magnitudes of gradients across parameters.
///
/// Algorithm:
/// 1. global_norm = sqrt(sum of all gradient squared norms)
/// 2. If global_norm > max_norm:
///    - clip_coef = max_norm / global_norm
///    - For each gradient: grad *= clip_coef
///
/// # Arguments
/// * `params` - Mutable slice of parameters with gradients
/// * `max_norm` - Maximum allowed global norm
///
/// # Returns
/// The actual global norm before clipping
pub fn clip_grad_norm(params: &mut [Tensor], max_norm: f32) -> f32 {
    // Compute global norm: sqrt(sum of squared norms)
    let mut total_norm_sq = 0.0;

    for param in params.iter() {
        total_norm_sq += grad_norm_sq(param);
    }

    let global_norm = total_norm_sq.sqrt();

    // Only clip if global norm exceeds max_norm
    if global_norm > max_norm {
        let clip_coef = max_norm / global_norm;

        for param in params.iter() {
            param.scale_grad(clip_coef);
        }
    }

    global_norm
}

/// Clip gradients by global norm on borrowed parameter references.
///
/// Identical to [`clip_grad_norm`] but accepts `&mut [&mut Tensor]` instead of
/// `&mut [Tensor]`. This is useful when parameters are collected as mutable
/// references from a model (e.g., LoRA layers + classification head).
///
/// # Arguments
/// * `params` - Mutable slice of parameter references with gradients
/// * `max_norm` - Maximum allowed global norm
///
/// # Returns
/// The actual global norm before clipping
pub fn clip_grad_norm_refs(params: &mut [&mut Tensor], max_norm: f32) -> f32 {
    // Compute global norm: sqrt(sum of squared norms)
    let mut total_norm_sq = 0.0;

    for param in params.iter() {
        total_norm_sq += grad_norm_sq(param);
    }

    let global_norm = total_norm_sq.sqrt();

    // Only clip if global norm exceeds max_norm
    if global_norm > max_norm {
        let clip_coef = max_norm / global_norm;

        for param in params.iter() {
            param.scale_grad(clip_coef);
        }
    }

    global_norm
}

/// FND-20261224-gradient-clones-in-clip-adamw-accumulate: clipping reads and scales the
/// gradients in place. Norm and gradients must keep the bits of the copying version,
/// kept here verbatim, clipped or not.
#[cfg(test)]
mod tests_grad_in_place {
    use super::*;

    fn old_clip_grad_norm_refs(params: &mut [&mut Tensor], max_norm: f32) -> f32 {
        let mut total_norm_sq = 0.0;
        for param in params.iter() {
            if let Some(grad) = param.grad() {
                let grad_norm_sq: f32 = grad.iter().map(|&g| g * g).sum();
                total_norm_sq += grad_norm_sq;
            }
        }
        let global_norm = total_norm_sq.sqrt();
        if global_norm > max_norm {
            let clip_coef = max_norm / global_norm;
            for param in params.iter_mut() {
                if let Some(grad) = param.grad() {
                    let clipped_grad = grad * clip_coef;
                    param.set_grad(clipped_grad);
                }
            }
        }
        global_norm
    }

    fn params() -> Vec<Tensor> {
        (0..6)
            .map(|p| {
                let n = 1 + p * 7;
                let t = Tensor::from_vec(vec![0.0; n], true);
                if p != 3 {
                    let g: Vec<f32> = (0..n).map(|i| ((i * 5 + p) as f32 * 0.71).sin()).collect();
                    t.set_grad(ndarray::Array1::from(g));
                }
                t
            })
            .collect()
    }

    fn grad_bits(params: &[Tensor]) -> Vec<Option<Vec<u32>>> {
        params.iter().map(|t| t.grad().map(|g| g.iter().map(|x| x.to_bits()).collect())).collect()
    }

    #[test]
    fn clipping_matches_the_copying_version_bit_for_bit() {
        for max_norm in [0.01f32, 0.5, 1.7, 1e6] {
            let mut new = params();
            let mut old = params();
            let mut new_refs: Vec<&mut Tensor> = new.iter_mut().collect();
            let mut old_refs: Vec<&mut Tensor> = old.iter_mut().collect();
            let a = clip_grad_norm_refs(&mut new_refs, max_norm);
            let b = old_clip_grad_norm_refs(&mut old_refs, max_norm);
            assert_eq!(a.to_bits(), b.to_bits(), "max_norm {max_norm}");
            assert_eq!(grad_bits(&new), grad_bits(&old), "max_norm {max_norm}");

            let mut owned = params();
            let c = clip_grad_norm(&mut owned, max_norm);
            assert_eq!(c.to_bits(), b.to_bits(), "max_norm {max_norm}");
            assert_eq!(grad_bits(&owned), grad_bits(&old), "max_norm {max_norm}");
        }
    }

    #[test]
    fn accumulate_grad_matches_the_allocating_sum_bit_for_bit() {
        let t = Tensor::from_vec(vec![0.0; 5], true);
        let mut want = ndarray::Array1::from(vec![0.1f32, -2.0, 3.3, 1e-7, 7.0]);
        t.accumulate_grad(want.clone());
        for k in 0..4 {
            let g = ndarray::Array1::from_iter((0..5).map(|i| ((i + k) as f32 * 0.9).cos()));
            want = &want + &g;
            t.accumulate_grad(g);
        }
        let got = t.grad().expect("accumulated");
        let got_bits: Vec<u32> = got.iter().map(|x| x.to_bits()).collect();
        let want_bits: Vec<u32> = want.iter().map(|x| x.to_bits()).collect();
        assert_eq!(got_bits, want_bits);
        // A one-element gradient broadcast onto a longer one keeps the old result.
        let s = Tensor::from_vec(vec![0.0; 3], true);
        s.accumulate_grad(ndarray::Array1::from(vec![1.0f32]));
        s.accumulate_grad(ndarray::Array1::from(vec![1.0f32, 2.0, 3.0]));
        assert_eq!(s.grad().expect("sum").to_vec(), vec![2.0f32, 3.0, 4.0]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::autograd::*;
    use approx::assert_abs_diff_eq;

    #[test]
    fn test_clip_grad_norm_no_clipping() {
        // Gradients with norm below threshold shouldn't be clipped
        let mut params =
            vec![Tensor::from_vec(vec![1.0, 2.0], true), Tensor::from_vec(vec![3.0], true)];

        // Set small gradients
        params[0].set_grad(ndarray::arr1(&[0.1, 0.2]));
        params[1].set_grad(ndarray::arr1(&[0.1]));

        // Global norm = sqrt(0.1^2 + 0.2^2 + 0.1^2) = sqrt(0.06) ≈ 0.245
        let global_norm = clip_grad_norm(&mut params, 1.0);

        assert_abs_diff_eq!(global_norm, 0.245, epsilon = 1e-3);

        // Gradients should be unchanged
        assert_abs_diff_eq!(
            params[0].grad().expect("gradient should be available")[0],
            0.1,
            epsilon = 1e-6
        );
        assert_abs_diff_eq!(
            params[0].grad().expect("gradient should be available")[1],
            0.2,
            epsilon = 1e-6
        );
        assert_abs_diff_eq!(
            params[1].grad().expect("gradient should be available")[0],
            0.1,
            epsilon = 1e-6
        );
    }

    #[test]
    fn test_clip_grad_norm_with_clipping() {
        // Gradients with norm above threshold should be scaled
        let mut params =
            vec![Tensor::from_vec(vec![1.0, 2.0], true), Tensor::from_vec(vec![3.0], true)];

        // Set large gradients
        params[0].set_grad(ndarray::arr1(&[3.0, 4.0]));
        params[1].set_grad(ndarray::arr1(&[0.0]));

        // Global norm = sqrt(3^2 + 4^2 + 0^2) = sqrt(25) = 5.0
        let global_norm = clip_grad_norm(&mut params, 1.0);

        assert_abs_diff_eq!(global_norm, 5.0, epsilon = 1e-6);

        // Gradients should be scaled by clip_coef = 1.0 / 5.0 = 0.2
        assert_abs_diff_eq!(
            params[0].grad().expect("gradient should be available")[0],
            0.6,
            epsilon = 1e-6
        ); // 3.0 * 0.2
        assert_abs_diff_eq!(
            params[0].grad().expect("gradient should be available")[1],
            0.8,
            epsilon = 1e-6
        ); // 4.0 * 0.2
        assert_abs_diff_eq!(
            params[1].grad().expect("gradient should be available")[0],
            0.0,
            epsilon = 1e-6
        ); // 0.0 * 0.2
    }

    #[test]
    fn test_clip_grad_norm_exactly_at_threshold() {
        let mut params = vec![Tensor::from_vec(vec![3.0, 4.0], true)];

        // Set gradients with norm exactly equal to max_norm
        params[0].set_grad(ndarray::arr1(&[3.0, 4.0])); // norm = 5.0

        let global_norm = clip_grad_norm(&mut params, 5.0);

        assert_abs_diff_eq!(global_norm, 5.0, epsilon = 1e-6);

        // Should not be clipped (norm == max_norm, not >)
        assert_abs_diff_eq!(
            params[0].grad().expect("gradient should be available")[0],
            3.0,
            epsilon = 1e-6
        );
        assert_abs_diff_eq!(
            params[0].grad().expect("gradient should be available")[1],
            4.0,
            epsilon = 1e-6
        );
    }

    #[test]
    fn test_clip_grad_norm_preserves_relative_magnitudes() {
        let mut params = vec![Tensor::from_vec(vec![1.0], true), Tensor::from_vec(vec![1.0], true)];

        // Set gradients with different magnitudes
        params[0].set_grad(ndarray::arr1(&[10.0]));
        params[1].set_grad(ndarray::arr1(&[5.0]));

        // Global norm = sqrt(10^2 + 5^2) = sqrt(125) ≈ 11.18
        let _global_norm = clip_grad_norm(&mut params, 1.0);

        let grad0 = params[0].grad().expect("gradient should be available")[0];
        let grad1 = params[1].grad().expect("gradient should be available")[0];

        // Relative magnitude should be preserved: grad0 / grad1 ≈ 10 / 5 = 2
        assert_abs_diff_eq!(grad0 / grad1, 2.0, epsilon = 1e-4);
    }

    #[test]
    fn test_clip_grad_norm_no_gradients() {
        // Parameters without gradients
        let mut params = vec![
            Tensor::from_vec(vec![1.0, 2.0], false), // requires_grad = false
            Tensor::from_vec(vec![3.0], false),
        ];

        let global_norm = clip_grad_norm(&mut params, 1.0);

        // Global norm should be 0 (no gradients)
        assert_abs_diff_eq!(global_norm, 0.0, epsilon = 1e-6);
    }

    #[test]
    fn test_clip_grad_norm_mixed_gradients() {
        // Some params have gradients, others don't
        let mut params = vec![Tensor::from_vec(vec![1.0], true), Tensor::from_vec(vec![1.0], true)];

        params[0].set_grad(ndarray::arr1(&[3.0]));
        // params[1] has no gradient set

        // Global norm = sqrt(3^2) = 3.0
        let global_norm = clip_grad_norm(&mut params, 1.0);

        assert_abs_diff_eq!(global_norm, 3.0, epsilon = 1e-6);

        // Only params[0] should be clipped
        assert_abs_diff_eq!(
            params[0].grad().expect("gradient should be available")[0],
            1.0,
            epsilon = 1e-6
        ); // 3.0 * (1.0/3.0)
        assert!(params[1].grad().is_none()); // No gradient
    }

    #[test]
    fn test_clip_grad_norm_zero_max_norm() {
        let mut params = vec![Tensor::from_vec(vec![1.0], true)];
        params[0].set_grad(ndarray::arr1(&[5.0]));

        let global_norm = clip_grad_norm(&mut params, 0.0);

        assert_abs_diff_eq!(global_norm, 5.0, epsilon = 1e-6);

        // With max_norm = 0, gradients should be clipped to 0
        assert_abs_diff_eq!(
            params[0].grad().expect("gradient should be available")[0],
            0.0,
            epsilon = 1e-6
        );
    }

    // ── clip_grad_norm_refs tests (SSC-025) ──────────────────────────

    #[test]
    fn test_clip_grad_norm_refs_no_clipping() {
        let mut p0 = Tensor::from_vec(vec![1.0, 2.0], true);
        let mut p1 = Tensor::from_vec(vec![3.0], true);
        p0.set_grad(ndarray::arr1(&[0.1, 0.2]));
        p1.set_grad(ndarray::arr1(&[0.1]));

        let global_norm = clip_grad_norm_refs(&mut [&mut p0, &mut p1], 1.0);
        assert_abs_diff_eq!(global_norm, 0.245, epsilon = 1e-3);

        assert_abs_diff_eq!(
            p0.grad().expect("gradient should be available")[0],
            0.1,
            epsilon = 1e-6
        );
        assert_abs_diff_eq!(
            p0.grad().expect("gradient should be available")[1],
            0.2,
            epsilon = 1e-6
        );
        assert_abs_diff_eq!(
            p1.grad().expect("gradient should be available")[0],
            0.1,
            epsilon = 1e-6
        );
    }

    #[test]
    fn test_clip_grad_norm_refs_with_clipping() {
        let mut p0 = Tensor::from_vec(vec![1.0, 2.0], true);
        let mut p1 = Tensor::from_vec(vec![3.0], true);
        p0.set_grad(ndarray::arr1(&[3.0, 4.0]));
        p1.set_grad(ndarray::arr1(&[0.0]));

        let global_norm = clip_grad_norm_refs(&mut [&mut p0, &mut p1], 1.0);
        assert_abs_diff_eq!(global_norm, 5.0, epsilon = 1e-6);

        assert_abs_diff_eq!(
            p0.grad().expect("gradient should be available")[0],
            0.6,
            epsilon = 1e-6
        );
        assert_abs_diff_eq!(
            p0.grad().expect("gradient should be available")[1],
            0.8,
            epsilon = 1e-6
        );
        assert_abs_diff_eq!(
            p1.grad().expect("gradient should be available")[0],
            0.0,
            epsilon = 1e-6
        );
    }

    #[test]
    fn test_clip_grad_norm_refs_preserves_relative_magnitudes() {
        let mut p0 = Tensor::from_vec(vec![1.0], true);
        let mut p1 = Tensor::from_vec(vec![1.0], true);
        p0.set_grad(ndarray::arr1(&[10.0]));
        p1.set_grad(ndarray::arr1(&[5.0]));

        let _global_norm = clip_grad_norm_refs(&mut [&mut p0, &mut p1], 1.0);

        let grad0 = p0.grad().expect("gradient should be available")[0];
        let grad1 = p1.grad().expect("gradient should be available")[0];
        assert_abs_diff_eq!(grad0 / grad1, 2.0, epsilon = 1e-4);
    }

    #[test]
    fn test_clip_grad_norm_refs_no_gradients() {
        let mut p0 = Tensor::from_vec(vec![1.0, 2.0], false);
        let mut p1 = Tensor::from_vec(vec![3.0], false);

        let global_norm = clip_grad_norm_refs(&mut [&mut p0, &mut p1], 1.0);
        assert_abs_diff_eq!(global_norm, 0.0, epsilon = 1e-6);
    }

    /// `contracts/batch-training-v1.yaml`, against `Training/MicroBatchStep.lean`: the clipped gradient has
    /// the norm `min(norm, max_norm)` and the direction it had, for lengths far below and above the limit.
    #[test]
    fn falsify_batch_003_clipping_bounds_the_norm_and_keeps_the_direction() {
        let raw: Vec<f32> = (0..40).map(|i| ((i * 37 % 41) as f32 - 20.0) / 7.0).collect();
        for scale in [1e-6f32, 1e-2, 0.05, 1.0, 1e3, 1e12] {
            for max_norm in [1e-3f32, 1.0, 50.0] {
                let grads: Vec<f32> = raw.iter().map(|g| g * scale).collect();
                let mut params = [Tensor::zeros(15, true), Tensor::zeros(25, true)];
                params[0].set_grad(ndarray::Array1::from(grads[..15].to_vec()));
                params[1].set_grad(ndarray::Array1::from(grads[15..].to_vec()));
                let [a, b] = &mut params;
                let norm = clip_grad_norm_refs(&mut [a, b], max_norm);
                let clipped: Vec<f32> =
                    params.iter().flat_map(|p| p.grad().expect("gradient").to_vec()).collect();
                let len = |v: &[f32]| v.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>().sqrt();
                let (before, after) = (len(&grads), len(&clipped));
                let want = before.min(f64::from(max_norm));
                assert!((f64::from(norm) - before).abs() <= 1e-5 * before, "{scale} {max_norm}");
                assert!((after - want).abs() <= 1e-5 * want, "{scale} {max_norm}: {after} {want}");
                for (g, c) in grads.iter().zip(&clipped) {
                    let gap = f64::from(*g) / before - f64::from(*c) / after;
                    assert!(gap.abs() <= 1e-5, "{scale} {max_norm}: direction off by {gap}");
                }
            }
        }
    }
}
