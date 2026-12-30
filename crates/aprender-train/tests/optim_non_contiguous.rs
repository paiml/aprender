//! Regression tests for non-contiguous small tensors (<16 elements) in Adam, AdamW, and SGD.

use entrenar::optim::{Adam, AdamW, Optimizer, SGD};
use entrenar::Tensor;
use ndarray::{Array1, Axis};

fn non_contiguous_pair(values: Vec<f32>) -> (Array1<f32>, Array1<f32>) {
    let mut nc = Array1::from(values);
    nc.invert_axis(Axis(0));
    assert!(nc.as_slice().is_none(), "array must be non-contiguous");
    let c = Array1::from_iter(nc.iter().copied());
    (nc, c)
}

fn bits(a: &Array1<f32>) -> Vec<u32> {
    a.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn test_adam_non_contiguous_small_tensor() {
    let (p_nc, p_c) = non_contiguous_pair(vec![1.0, 2.0, 3.0, 4.0]);
    let (g_nc, g_c) = non_contiguous_pair(vec![0.5, -1.0, 0.25, 2.0]);

    let mut nc_params = vec![Tensor::new(p_nc, true)];
    nc_params[0].set_grad(g_nc);
    let mut c_params = vec![Tensor::new(p_c, true)];
    c_params[0].set_grad(g_c);

    let mut opt_nc = Adam::default_params(0.1);
    let mut opt_c = Adam::default_params(0.1);
    opt_nc.step(&mut nc_params);
    opt_c.step(&mut c_params);

    assert_eq!(bits(nc_params[0].data()), bits(c_params[0].data()));
}

#[test]
fn test_adamw_non_contiguous_small_tensor() {
    for by_ref in [false, true] {
        let (p_nc, p_c) = non_contiguous_pair(vec![1.0, 2.0, 3.0, 4.0]);
        let (g_nc, g_c) = non_contiguous_pair(vec![0.5, -1.0, 0.25, 2.0]);
        let (m_nc, m_c) = non_contiguous_pair(vec![0.1, 0.2, 0.3, 0.4]);
        let (v_nc, v_c) = non_contiguous_pair(vec![0.01, 0.02, 0.03, 0.04]);

        let mut nc_params = vec![Tensor::new(p_nc, true)];
        nc_params[0].set_grad(g_nc);
        let mut c_params = vec![Tensor::new(p_c, true)];
        c_params[0].set_grad(g_c);

        let mut opt_nc = AdamW::default_params(0.1);
        opt_nc.set_first_moment(0, m_nc);
        opt_nc.set_second_moment(0, v_nc);

        let mut opt_c = AdamW::default_params(0.1);
        opt_c.set_first_moment(0, m_c);
        opt_c.set_second_moment(0, v_c);

        if by_ref {
            let mut refs_nc: Vec<&mut Tensor> = nc_params.iter_mut().collect();
            opt_nc.step_refs(&mut refs_nc);
            let mut refs_c: Vec<&mut Tensor> = c_params.iter_mut().collect();
            opt_c.step_refs(&mut refs_c);
        } else {
            opt_nc.step(&mut nc_params);
            opt_c.step(&mut c_params);
        }

        assert_eq!(bits(nc_params[0].data()), bits(c_params[0].data()), "by_ref={by_ref}");
    }
}

#[test]
fn test_sgd_non_contiguous_small_tensor() {
    for momentum in [0.0f32, 0.9f32] {
        let (p_nc, p_c) = non_contiguous_pair(vec![1.0, 2.0, 3.0, 4.0]);
        let (g_nc, g_c) = non_contiguous_pair(vec![0.5, -1.0, 0.25, 2.0]);

        let mut nc_params = vec![Tensor::new(p_nc, true)];
        nc_params[0].set_grad(g_nc);
        let mut c_params = vec![Tensor::new(p_c, true)];
        c_params[0].set_grad(g_c);

        let mut opt_nc = SGD::new(0.1, momentum);
        let mut opt_c = SGD::new(0.1, momentum);
        opt_nc.step(&mut nc_params);
        opt_c.step(&mut c_params);

        assert_eq!(bits(nc_params[0].data()), bits(c_params[0].data()), "momentum={momentum}");
    }
}
