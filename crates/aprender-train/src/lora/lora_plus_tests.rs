use super::*;

#[test]
fn test_sgd_step_applies_exact_differential_ratio() {
    let cfg = LoRaPlusConfig::new(1e-3, 16.0);
    let sched = LoRaPlusScheduler::new(cfg).expect("valid config");

    let mut a = vec![1.0, -2.0, 0.5, 3.0];
    let mut b = vec![1.0, -2.0, 0.5, 3.0];
    let grad = vec![0.25, -0.5, 1.0, -0.125];
    let a_init = a.clone();
    let b_init = b.clone();

    sched.sgd_step(&mut a, &grad, &mut b, &grad).expect("sgd step");

    for i in 0..a.len() {
        let delta_a = a_init[i] - a[i];
        let delta_b = b_init[i] - b[i];
        assert!(
            (delta_b / delta_a - 16.0).abs() < 2e-2,
            "expected ratio 16.0 at {i}, got {}",
            delta_b / delta_a
        );
    }
}

#[test]
fn test_adamw_step_applies_exact_differential_ratio() {
    let cfg = LoRaPlusConfig::new(1e-3, 8.0);
    let sched = LoRaPlusScheduler::new(cfg).expect("valid config");

    let mut a = vec![0.5, -0.5, 1.0, -1.0];
    let mut b = a.clone();
    let grad = vec![0.2, -0.4, 0.8, -0.1];
    let mut state_a = LoRaPlusAdamWState::zeros(a.len());
    let mut state_b = LoRaPlusAdamWState::zeros(b.len());

    let a_init = a.clone();
    let b_init = b.clone();

    sched.adamw_step(&mut a, &grad, &mut state_a, &mut b, &grad, &mut state_b).expect("adamw step");

    assert_eq!(state_a.step, 1);
    assert_eq!(state_b.step, 1);

    for i in 0..a.len() {
        let delta_a = a_init[i] - a[i];
        let delta_b = b_init[i] - b[i];
        assert!(
            (delta_b / delta_a - 8.0).abs() < 1e-3,
            "expected AdamW ratio 8.0 at {i}, got {}",
            delta_b / delta_a
        );
    }
}

#[test]
fn test_set_base_lr_and_named_steps() {
    let mut sched = LoRaPlusScheduler::new(LoRaPlusConfig::new(1e-2, 10.0)).expect("valid");
    assert!(sched.set_base_lr(-1e-3).is_err());
    sched.set_base_lr(2e-2).expect("valid update");
    assert!((sched.config().base_lr - 2e-2).abs() < 1e-7);

    let mut w_a = vec![0.0];
    let mut w_b = vec![0.0];
    let mut w_base = vec![0.0];
    let g = [1.0];

    sched.sgd_step_named("layers.0.q_proj.lora_a.weight", &mut w_a, &g).expect("step a");
    sched.sgd_step_named("layers.0.q_proj.lora_b.weight", &mut w_b, &g).expect("step b");
    sched.sgd_step_named("layers.0.proj_b.weight", &mut w_base, &g).expect("step base");

    assert!((w_a[0] - (-2e-2)).abs() < 1e-7);
    assert!((w_b[0] - (-2e-1)).abs() < 1e-7);
    assert!((w_base[0] - w_a[0]).abs() < 1e-7);

    let mut st = LoRaPlusAdamWState::zeros(1);
    let mut wb2 = vec![0.0];
    sched
        .adamw_step_named("layers.0.q_proj.lora_b.weight", &mut wb2, &g, &mut st)
        .expect("adamw named");
    assert_eq!(st.step, 1);
    assert!(wb2[0].is_finite() && wb2[0] < 0.0);
}

#[test]
fn test_adamw_rejects_negative_v_overflow_grad_and_handles_large_step() {
    let sched = LoRaPlusScheduler::new(LoRaPlusConfig::default())
        .expect("valid")
        .with_adam_params(0.9, 0.0, 1e-8)
        .expect("beta2=0 valid");

    let mut w = vec![1.0, 2.0];
    let mut bad_state = LoRaPlusAdamWState { m: vec![0.0, 0.0], v: vec![0.1, -0.01], step: 1 };
    assert!(sched.adamw_step_named("lora_a", &mut w, &[0.1, 0.1], &mut bad_state).is_err());

    let mut ok_state =
        LoRaPlusAdamWState { m: vec![0.0, 0.0], v: vec![0.0, 0.0], step: usize::MAX };
    assert!(sched.adamw_step_named("lora_a", &mut w, &[1e20, 0.1], &mut ok_state).is_err());
    sched.adamw_step_named("lora_a", &mut w, &[0.1, 0.2], &mut ok_state).expect("large step ok");
    assert!(w.iter().all(|x| x.is_finite()));
}

#[test]
fn test_serde_deserialization_rejects_invalid_scheduler_and_state() {
    let bad_sched = r#"{"config":{"base_lr":0.001,"lr_ratio":16.0,"weight_decay":0.0},"beta1":1.0,"beta2":0.999,"eps":1e-8}"#;
    assert!(serde_json::from_str::<LoRaPlusScheduler>(bad_sched).is_err());

    let bad_state = r#"{"m":[0.0],"v":[-1.0],"step":0}"#;
    assert!(serde_json::from_str::<LoRaPlusAdamWState>(bad_state).is_err());
}
