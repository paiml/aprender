//! GIN's epsilon is a trained parameter: listed, differentiated, serialized and updated.

use super::tests_gradient::{values, EDGES, NODES};
use super::*;
use crate::autograd::{clear_graph, get_grad, no_grad};
use crate::nn::optim::SGD;
use crate::nn::serialize::{load_state_dict_into, state_dict};

fn seeded_gin() -> GINConv {
    let mut gin = GINConv::new(3, 4, 2);
    for (i, p) in gin.parameters_mut().into_iter().enumerate() {
        let v = values(p.numel(), i + 2);
        p.data_mut().copy_from_slice(&v);
    }
    gin.set_eps(0.3);
    gin
}

#[test]
fn gin_epsilon_is_a_parameter_with_the_central_difference_gradient() {
    let mut gin = seeded_gin();
    assert!(gin.train_eps());
    let params = gin.parameters();
    assert_eq!(params.len(), 5);
    assert_eq!(params[4].shape(), &[1]);
    let eps_id = params[4].id();

    let x = Tensor::new(&values(NODES * 3, 1), &[NODES, 3]);
    let r = values(NODES * 2, 9);
    let loss = |gin: &GINConv| -> f64 {
        let out = no_grad(|| gin.forward_gnn(&x, &EDGES));
        out.data()
            .iter()
            .zip(&r)
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum()
    };

    let h = 2e-3_f32;
    for times in [1.0_f64, 2.0] {
        clear_graph();
        let mut out = gin.forward_gnn(&x, &EDGES);
        if times > 1.0 {
            out = out.add(&gin.forward_gnn(&x, &EDGES));
        }
        out.backward_with_grad(Tensor::new(&r, out.shape()));
        let got = f64::from(get_grad(eps_id).expect("epsilon has no gradient").data()[0]);

        gin.set_eps(0.3 + h);
        let up = loss(&gin);
        gin.set_eps(0.3 - h);
        let numeric = times * (up - loss(&gin)) / f64::from(2.0 * h);
        gin.set_eps(0.3);

        assert!(
            numeric.abs() > 1e-2,
            "the check needs a slope, got {numeric}"
        );
        assert!(
            (got - numeric).abs() <= 3e-3 * (1.0 + numeric.abs()),
            "epsilon gradient {got}, central difference {numeric}"
        );
    }
}

#[test]
fn gin_epsilon_is_updated_by_sgd() {
    let mut gin = seeded_gin();
    let eps_id = gin.parameters()[4].id();
    let mut opt = SGD::new(gin.parameters_mut(), 0.1);
    let x = Tensor::new(&values(NODES * 3, 1), &[NODES, 3]);
    let r = values(NODES * 2, 9);

    clear_graph();
    let out = gin.forward_gnn(&x, &EDGES);
    out.backward_with_grad(Tensor::new(&r, out.shape()));
    let grad = get_grad(eps_id).expect("epsilon has no gradient").data()[0];
    assert!(
        grad.abs() > 1e-2,
        "expected non-zero epsilon gradient, got {grad}"
    );

    let before = gin.eps();
    opt.step_with_params(&mut gin.parameters_mut());
    let expected = before - 0.1 * grad;
    assert!(
        (gin.eps() - expected).abs() < 1e-6,
        "eps {}, expected {expected}",
        gin.eps()
    );
}

#[test]
fn gin_state_dict_roundtrips_epsilon() {
    let mut src = seeded_gin();
    src.set_eps(0.75);
    let sd = state_dict(&src, "gin");
    assert_eq!(sd.len(), 5);

    let mut dst = GINConv::new(3, 4, 2);
    load_state_dict_into(&mut dst, &sd, "gin").expect("load gin state dict");
    assert!((dst.eps() - 0.75).abs() < 1e-6, "loaded eps {}", dst.eps());

    let x = Tensor::new(&values(NODES * 3, 1), &[NODES, 3]);
    let a = no_grad(|| src.forward_gnn(&x, &EDGES));
    let b = no_grad(|| dst.forward_gnn(&x, &EDGES));
    for (va, vb) in a.data().iter().zip(b.data()) {
        assert!((va - vb).abs() < 1e-6, "{va} vs {vb}");
    }
}

#[test]
fn gin_frozen_epsilon_reports_untrained_and_gets_no_gradient() {
    let mut gin = seeded_gin();
    gin.parameters_mut()[4].requires_grad_(false);
    assert!(!gin.train_eps());
    let eps_id = gin.parameters()[4].id();
    let w1_id = gin.parameters()[0].id();
    let x = Tensor::new(&values(NODES * 3, 1), &[NODES, 3]).requires_grad();

    clear_graph();
    let out = gin.forward_gnn(&x, &EDGES);
    out.backward_with_grad(Tensor::ones(out.shape()));
    assert!(
        get_grad(eps_id).is_none(),
        "frozen epsilon should not get a gradient"
    );
    assert!(
        get_grad(w1_id).is_some(),
        "linear weights should still get a gradient"
    );
    assert!(
        get_grad(x.id()).is_some(),
        "input should still get a gradient"
    );
}
