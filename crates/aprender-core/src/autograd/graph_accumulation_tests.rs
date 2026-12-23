use crate::autograd::{clear_grad, clear_graph, get_grad, Tensor};

/// Two backward calls without zero_grad add up, and a later forward that
/// uses the parameter keeps the gradient. Compared with a central difference.
#[test]
fn gradients_add_up_over_two_backward_calls_and_survive_a_forward() {
    clear_graph();
    let w = Tensor::from_slice(&[0.7]).requires_grad();
    let loss = |v: f32, x: f32| (v * x) * (v * x);
    let slope = |x: f32| (loss(0.7 + 1e-2, x) - loss(0.7 - 1e-2, x)) / 2e-2;
    for x in [2.0_f32, 5.0] {
        let y = w.mul(&Tensor::from_slice(&[x]));
        y.mul(&y).sum().backward();
    }
    let _validation = w.mul(&Tensor::from_slice(&[3.0]));
    let grad = get_grad(w.id())
        .expect("gradient after two backward calls")
        .data()[0];
    let want = slope(2.0) + slope(5.0);
    assert!((grad - want).abs() < 1e-2, "grad {grad}, want {want}");

    clear_grad(w.id());
    let y = w.mul(&Tensor::from_slice(&[2.0]));
    y.mul(&y).sum().backward();
    let grad = get_grad(w.id()).expect("gradient after clear_grad").data()[0];
    assert!(
        (grad - slope(2.0)).abs() < 1e-2,
        "grad {grad} after clear_grad"
    );
}

/// `Module::zero_grad` and `Tensor::zero_grad_` must reset what the optimizer reads.
#[test]
fn module_zero_grad_resets_the_gradient_the_optimizer_reads() {
    use crate::nn::{Linear, Module};
    clear_graph();
    let mut model = Linear::new(2, 1);
    let x = Tensor::from_slice(&[1.0, 2.0]).view(&[1, 2]);
    model.forward(&x).sum().backward();
    model.zero_grad();
    model.forward(&x).sum().backward();
    let id = model.parameters_mut()[0].id();
    let grad = get_grad(id).expect("weight gradient");
    assert_eq!(grad.data(), &[1.0, 2.0]);
}

/// The doc of `graph_tape_len`: what a loop that never clears gets.
#[test]
fn a_loop_without_clear_graph_or_zero_grad_adds_up_gradients() {
    clear_graph();
    let w = Tensor::from_slice(&[1.0]).requires_grad();
    let two = Tensor::from_slice(&[2.0]);
    let seen: Vec<f32> = (0..3)
        .map(|_| {
            w.mul(&two).sum().backward();
            get_grad(w.id()).expect("gradient").data()[0]
        })
        .collect();
    assert_eq!(seen, [2.0, 4.0, 6.0]);
}
