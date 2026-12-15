use realizar::gpu::scheduler::moe_dispatch::moe_route;

#[test]
fn test_moe_route_nan_and_pos_inf_selects_pos_inf() {
    let hidden = [1.0f32];
    let gate = [f32::NAN, f32::INFINITY, 0.0f32];
    let res = moe_route(&hidden, &gate, 3, 2, 1);
    assert_eq!(res.indices[0], 1);
    assert!((res.weights[0] - 1.0).abs() < 1e-6);
    assert_eq!(res.weights[1], 0.0);
    assert_ne!(res.indices[1], 0);
}

#[test]
fn test_moe_route_nan_underflow_topk2_excludes_nan() {
    let hidden = [1.0f32];
    let gate = [f32::NAN, -200.0f32, 5.0f32];
    let res = moe_route(&hidden, &gate, 3, 2, 1);
    assert_eq!(res.indices, vec![2, 1]);
    assert!((res.weights[0] - 1.0).abs() < 1e-6);
    assert_eq!(res.weights[1], 0.0);
}

#[test]
fn test_moe_route_mixed_nan_and_neg_inf_gives_non_nan_full_mass() {
    let hidden = [1.0f32];
    let gate = [f32::NAN, f32::NEG_INFINITY, f32::NAN, f32::NAN];
    let res = moe_route(&hidden, &gate, 4, 2, 1);
    assert_eq!(res.indices[0], 1);
    assert!((res.weights[0] - 1.0).abs() < 1e-6);
    assert_eq!(res.weights[1], 0.0);
}

#[test]
fn test_moe_route_finite_row_unchanged() {
    let hidden = [1.0f32];
    let gate = [1.0f32, 3.0f32, 2.0f32, -1.0f32];
    let res = moe_route(&hidden, &gate, 4, 2, 1);
    assert_eq!(res.indices, vec![1, 2]);
    let w1 = 1.0f32 / (1.0f32 + (-1.0f32).exp());
    let w2 = (-1.0f32).exp() / (1.0f32 + (-1.0f32).exp());
    assert!((res.weights[0] - w1).abs() < 1e-6);
    assert!((res.weights[1] - w2).abs() < 1e-6);
}
