//! The linear probe backward step against central differences.

use super::*;

#[test]
fn test_linear_probe_forward_backward_matches_central_diff() {
    use crate::autograd::{add, backward};
    use ndarray::Array1;

    let make_data = |n: usize, seed: f32| -> Vec<f32> {
        (0..n)
            .map(|i| {
                let v = 0.6 * (0.73 * i as f32 + seed).sin()
                    + 0.25 * (2.1 * i as f32 + 3.0 * seed).cos();
                if v.abs() < 0.08 {
                    v + 0.17
                } else {
                    v
                }
            })
            .collect()
    };
    let w_out: Vec<f32> =
        (0..3).map(|i| (1.7 * i as f32 + 0.3).sin() + 0.2 * (5.1 * i as f32).cos()).collect();

    let inputs: [(&str, Vec<f32>); 3] = [
        ("embedding", make_data(4, 1.0)),
        ("weight", make_data(12, 2.0)),
        ("bias", make_data(3, 3.0)),
    ];

    for twice in [false, true] {
        let run = |ts: &[Tensor]| -> Tensor {
            let mut probe = LinearProbe::new(4, 3);
            probe.weight = ts[1].clone();
            probe.bias = ts[2].clone();
            if twice {
                add(&probe.forward(&ts[0]), &probe.forward(&ts[0]))
            } else {
                probe.forward(&ts[0])
            }
        };

        let tensors: Vec<Tensor> =
            inputs.iter().map(|(_, vals)| Tensor::from_vec(vals.clone(), true)).collect();
        let mut out = run(&tensors);
        backward(&mut out, Some(Array1::from(w_out.clone())));

        let eval_loss = |raw: &[(&str, Vec<f32>)]| -> f64 {
            let ts: Vec<Tensor> =
                raw.iter().map(|(_, vals)| Tensor::from_vec(vals.clone(), false)).collect();
            let y = run(&ts);
            y.data().iter().zip(&w_out).map(|(&o, &wi)| f64::from(o) * f64::from(wi)).sum()
        };

        let h = 5e-3_f32;
        for (i, (input_name, vals)) in inputs.iter().enumerate() {
            let mut numeric = Vec::with_capacity(vals.len());
            for (j, &val) in vals.iter().enumerate() {
                let mut perturbed: Vec<(&str, Vec<f32>)> = inputs.to_vec();
                let xp = val + h;
                let xm = val - h;
                perturbed[i].1[j] = xp;
                let lp = eval_loss(&perturbed);
                perturbed[i].1[j] = xm;
                let lm = eval_loss(&perturbed);
                let step = f64::from(xp) - f64::from(xm);
                numeric.push(((lp - lm) / step) as f32);
            }

            let max_num = numeric.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
            assert!(
                max_num > 1e-3,
                "LinearProbe::forward (twice={twice}): expected nonzero numeric gradient for {input_name}"
            );

            let grad = tensors[i].grad().unwrap_or_else(|| {
                panic!(
                    "LinearProbe::forward (twice={twice}): missing gradient for {input_name} \
                     (central diff max |g| = {max_num:.4})"
                )
            });
            assert_eq!(
                grad.len(),
                numeric.len(),
                "LinearProbe::forward (twice={twice}): grad length mismatch for {input_name}"
            );

            let scale = grad.iter().fold(max_num, |m, v| m.max(v.abs())).max(5e-2);
            for (j, (&a, &n)) in grad.iter().zip(&numeric).enumerate() {
                let err = (a - n).abs();
                assert!(
                    a.is_finite() && err / scale <= 1e-2,
                    "LinearProbe::forward (twice={twice}) {input_name}[{j}]: \
                     autograd={a:.6} vs central_diff={n:.6} (err={err:.6}, scale={scale:.6})"
                );
            }
        }
    }
}
