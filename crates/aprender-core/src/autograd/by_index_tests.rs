//! Unit and central-difference gradient checks for `autograd::by_index`.

use super::*;
use crate::autograd::{clear_graph, get_grad, graph_tape_len, no_grad};

fn seq(len: usize, seed: usize) -> Vec<f32> {
    (0..len)
        .map(|i| ((i * 29 + seed * 13 + 7) % 41) as f32 / 19.0 - 1.0)
        .collect()
}

fn check_input_grad(name: &str, x: &Tensor, f: impl Fn(&Tensor) -> Tensor) {
    let shape = no_grad(|| f(x)).shape().to_vec();
    let r = seq(shape.iter().product(), 5);
    let loss = |t: &Tensor| -> f64 {
        let out = no_grad(|| f(t));
        out.data()
            .iter()
            .zip(&r)
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum()
    };
    let h = 2e-3_f32;
    for times in [1.0_f64, 2.0] {
        clear_graph();
        let mut y = f(x);
        if times > 1.0 {
            y = y.add(&f(x));
        }
        y.backward_with_grad(Tensor::new(&r, &shape));
        let grad = get_grad(x.id()).unwrap_or_else(|| panic!("{name}: input has no gradient"));
        assert_eq!(grad.shape(), x.shape());
        for k in 0..x.numel() {
            let at = |d: f32| {
                let mut moved = x.clone();
                moved.data_mut()[k] += d;
                loss(&moved)
            };
            let numeric = times * (at(h) - at(-h)) / f64::from(2.0 * h);
            let got = f64::from(grad.data()[k]);
            assert!(
                (got - numeric).abs() <= 2e-3 * (1.0 + numeric.abs()),
                "{name}: input[{k}] gradient {got}, central difference {numeric}"
            );
        }
    }
}

#[test]
fn take_gradients_with_duplicates_none_and_unused_slots() {
    let x = Tensor::new(&seq(6, 1), &[2, 3]).requires_grad();
    let picks = vec![
        Some(1),
        None,
        Some(4),
        Some(1),
        Some(0),
        None,
        Some(4),
        Some(1),
    ];

    let out = no_grad(|| take(&x, picks.clone(), &[2, 4]));
    assert_eq!(out.shape(), &[2, 4]);
    assert_eq!(out.data()[1], 0.0);
    assert_eq!(out.data()[5], 0.0);
    assert_eq!(out.data()[0], x.data()[1]);
    assert_eq!(out.data()[2], x.data()[4]);

    check_input_grad("take", &x, |t| take(t, picks.clone(), &[2, 4]));

    clear_graph();
    let y = take(&x, picks, &[2, 4]);
    y.backward_with_grad(Tensor::ones(&[2, 4]));
    let grad = get_grad(x.id()).expect("take: input has no gradient");
    assert_eq!(grad.data(), &[1.0, 3.0, 0.0, 0.0, 2.0, 0.0]);
}

#[test]
fn gather_rows_and_scatter_add_rows_gradients_and_adjoint() {
    let x = Tensor::new(&seq(12, 2), &[4, 3]).requires_grad();
    let src_rows = [2, 0, 2, 2];
    check_input_grad("gather_rows", &x, |t| gather_rows(t, &src_rows));

    let dst_rows = [3, 1, 3, 0];
    check_input_grad("scatter_add_rows", &x, |t| {
        scatter_add_rows(t, &dst_rows, 5)
    });

    // Adjoint identity: <scatter_add_rows(u, dsts, n), v> == <u, gather_rows(v, dsts)>
    let u = Tensor::new(&seq(12, 3), &[4, 3]);
    let v = Tensor::new(&seq(15, 4), &[5, 3]);
    let lhs: f64 = no_grad(|| scatter_add_rows(&u, &dst_rows, 5))
        .data()
        .iter()
        .zip(v.data())
        .map(|(&a, &b)| f64::from(a) * f64::from(b))
        .sum();
    let rhs: f64 = u
        .data()
        .iter()
        .zip(no_grad(|| gather_rows(&v, &dst_rows)).data())
        .map(|(&a, &b)| f64::from(a) * f64::from(b))
        .sum();
    assert!((lhs - rhs).abs() < 1e-5, "adjoint mismatch: {lhs} vs {rhs}");
}

#[test]
fn empty_rows_preserve_zero_gradient_on_input() {
    clear_graph();
    let x = Tensor::new(&seq(6, 1), &[3, 2]).requires_grad();
    let y = scatter_add_rows(&gather_rows(&x, &[]), &[], 3);
    assert_eq!(y.shape(), &[3, 2]);
    assert_eq!(y.data(), &[0.0; 6]);
    y.backward_with_grad(Tensor::ones(&[3, 2]));
    let grad = get_grad(x.id()).expect("empty gather+scatter dropped input gradient");
    assert_eq!(grad.data(), &[0.0; 6]);
}

#[test]
fn no_grad_and_untracked_inputs_do_not_record() {
    clear_graph();
    let plain = Tensor::ones(&[2, 2]);
    let a = take(&plain, vec![Some(0), None], &[1, 2]);
    let b = gather_rows(&plain, &[0, 1]);
    let c = scatter_add_rows(&plain, &[1, 0], 2);
    assert!(!a.requires_grad_enabled());
    assert!(!b.requires_grad_enabled());
    assert!(!c.requires_grad_enabled());
    assert_eq!(graph_tape_len(), 0);

    let tracked = Tensor::ones(&[2, 2]).requires_grad();
    let d = no_grad(|| scatter_add_rows(&gather_rows(&tracked, &[0, 1]), &[1, 0], 2));
    assert!(!d.requires_grad_enabled());
    assert_eq!(graph_tape_len(), 0);

    let e = gather_rows(&tracked, &[0]);
    assert!(e.requires_grad_enabled());
    assert!(graph_tape_len() > 0);
    clear_graph();
}

#[test]
#[should_panic(expected = "out of bounds")]
fn scatter_add_rows_rejects_oob_even_for_zero_width() {
    let x = Tensor::zeros(&[1, 0]);
    let _ = scatter_add_rows(&x, &[2], 2);
}

#[test]
#[should_panic(expected = "does not match")]
fn scatter_add_rows_rejects_mismatched_rows() {
    let x = Tensor::zeros(&[2, 3]);
    let _ = scatter_add_rows(&x, &[0], 2);
}

#[test]
#[should_panic(expected = "out of bounds")]
fn gather_rows_rejects_oob_even_for_zero_width() {
    let x = Tensor::zeros(&[1, 0]);
    let _ = gather_rows(&x, &[1]);
}
