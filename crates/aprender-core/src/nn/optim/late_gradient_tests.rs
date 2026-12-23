use super::*;

/// A parameter that gets its first gradient after a later parameter already had
/// one (unfreezing, an unused branch) must be updated, not panic.
#[test]
fn late_first_gradient_updates_the_parameter_in_every_optimizer() {
    fn run(step: &mut dyn FnMut(&mut [&mut Tensor]), a: &mut Tensor, b: &mut Tensor) {
        for both in [false, true] {
            clear_graph();
            if both {
                a.pow(2.0).sum().add(&b.pow(2.0).sum()).backward();
            } else {
                b.pow(2.0).sum().backward();
            }
            step(&mut [&mut *a, &mut *b]);
        }
        assert!(
            a.data()[0] < 1.0,
            "late parameter not updated: {}",
            a.data()[0]
        );
    }
    for kind in 0..4 {
        let mut a = Tensor::from_slice(&[1.0]).requires_grad();
        let mut b = Tensor::from_slice(&[1.0]).requires_grad();
        let mut sgd = SGD::with_momentum(vec![&mut a, &mut b], 0.01, 0.9);
        let mut adam = Adam::new(vec![&mut a, &mut b], 0.01);
        let mut adamw = AdamW::new(vec![&mut a, &mut b], 0.01);
        let mut rms = RMSprop::new(vec![&mut a, &mut b], 0.01);
        let mut step: Box<dyn FnMut(&mut [&mut Tensor]) + '_> = match kind {
            0 => Box::new(|p| sgd.step_with_params(p)),
            1 => Box::new(|p| adam.step_with_params(p)),
            2 => Box::new(|p| adamw.step_with_params(p)),
            _ => Box::new(|p| rms.step_with_params(p)),
        };
        run(&mut *step, &mut a, &mut b);
    }
}
