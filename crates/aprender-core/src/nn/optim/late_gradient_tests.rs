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

fn assert_bits_eq(got: &[f32], want: &[f32], label: &str) {
    let got_bits: Vec<u32> = got.iter().map(|v| v.to_bits()).collect();
    let want_bits: Vec<u32> = want.iter().map(|v| v.to_bits()).collect();
    assert_eq!(got_bits, want_bits, "{label}: got {got:?}, want {want:?}");
}

fn step_quadratic(params: &mut [&mut Tensor], opt_step: &mut dyn FnMut(&mut [&mut Tensor])) {
    clear_graph();
    let mut loss = params[0].pow(2.0).sum();
    for p in params.iter().skip(1) {
        loss = loss.add(&p.pow(2.0).sum());
    }
    loss.backward();
    opt_step(params);
}

fn check_adam_late_step_and_resets() {
    let warmup = 500;
    let init_a = [1.0_f32, -2.0];
    let init_b = [3.0_f32, -4.0];
    let init_resized = [1.0_f32, -2.0, 3.0];

    let mut a = Tensor::from_slice(&init_a).requires_grad();
    let mut b = Tensor::from_slice(&init_b).requires_grad();
    let mut b_solo = Tensor::from_slice(&init_b).requires_grad();
    let mut adam = Adam::new(vec![&mut a, &mut b], 0.01);
    let mut adam_solo = Adam::new(vec![&mut b_solo], 0.01);
    for _ in 0..warmup {
        clear_graph();
        b.pow(2.0).sum().backward();
        adam.step_with_params(&mut [&mut a, &mut b]);
        clear_graph();
        b_solo.pow(2.0).sum().backward();
        adam_solo.step_with_params(&mut [&mut b_solo]);
        assert_bits_eq(b.data(), b_solo.data(), "Adam early weight during warmup");
    }
    step_quadratic(&mut [&mut a, &mut b], &mut |p| adam.step_with_params(p));
    step_quadratic(&mut [&mut b_solo], &mut |p| adam_solo.step_with_params(p));

    let mut a_fresh = Tensor::from_slice(&init_a).requires_grad();
    let mut adam_fresh = Adam::new(vec![&mut a_fresh], 0.01);
    step_quadratic(&mut [&mut a_fresh], &mut |p| adam_fresh.step_with_params(p));
    assert_bits_eq(
        a.data(),
        a_fresh.data(),
        "Adam late weight first step must match fresh optimizer",
    );
    assert_bits_eq(
        b.data(),
        b_solo.data(),
        "Adam early weight must stay bit-for-bit identical",
    );

    // Optimizer::step() advances t without distorting a weight's first real update.
    let mut a_trait = Tensor::from_slice(&init_a).requires_grad();
    let mut opt_t = Adam::new(vec![&mut a_trait], 0.01);
    for _ in 0..warmup {
        opt_t.step();
    }
    step_quadratic(&mut [&mut a_trait], &mut |p| opt_t.step_with_params(p));
    assert_bits_eq(
        a_trait.data(),
        a_fresh.data(),
        "Adam first update after Optimizer::step() must match fresh optimizer",
    );

    // Resizing slot 0 (which has step count 501) resets its step count to 1.
    let mut c = Tensor::from_slice(&init_resized).requires_grad();
    let mut c_ref = Tensor::from_slice(&init_resized).requires_grad();
    let mut opt_c = Adam::new(vec![&mut c_ref], 0.01);
    step_quadratic(&mut [&mut c_ref], &mut |p| opt_c.step_with_params(p));
    step_quadratic(&mut [&mut c], &mut |p| adam_solo.step_with_params(p));
    assert_bits_eq(
        c.data(),
        c_ref.data(),
        "Adam slot length change must reset per-parameter step count",
    );

    // Advancing slot 0 further and clearing `initialized` resets its step count too.
    for _ in 0..5 {
        step_quadratic(&mut [&mut c], &mut |p| adam_solo.step_with_params(p));
    }
    adam_solo.initialized = false;
    let mut d = Tensor::from_slice(&init_resized).requires_grad();
    step_quadratic(&mut [&mut d], &mut |p| adam_solo.step_with_params(p));
    assert_bits_eq(
        d.data(),
        c_ref.data(),
        "Adam initialized=false reset must reset per-parameter step count",
    );
}

fn check_adamw_late_step_and_resets() {
    let warmup = 500;
    let init_a = [1.0_f32, -2.0];
    let init_b = [3.0_f32, -4.0];
    let init_resized = [1.0_f32, -2.0, 3.0];

    let mut a = Tensor::from_slice(&init_a).requires_grad();
    let mut b = Tensor::from_slice(&init_b).requires_grad();
    let mut b_solo = Tensor::from_slice(&init_b).requires_grad();
    let mut adamw = AdamW::new(vec![&mut a, &mut b], 0.01);
    let mut adamw_solo = AdamW::new(vec![&mut b_solo], 0.01);
    for _ in 0..warmup {
        clear_graph();
        b.pow(2.0).sum().backward();
        adamw.step_with_params(&mut [&mut a, &mut b]);
        clear_graph();
        b_solo.pow(2.0).sum().backward();
        adamw_solo.step_with_params(&mut [&mut b_solo]);
        assert_bits_eq(b.data(), b_solo.data(), "AdamW early weight during warmup");
    }
    step_quadratic(&mut [&mut a, &mut b], &mut |p| adamw.step_with_params(p));
    step_quadratic(&mut [&mut b_solo], &mut |p| adamw_solo.step_with_params(p));

    let mut a_ref = Tensor::from_slice(&init_a).requires_grad();
    let mut opt_ref = AdamW::new(vec![&mut a_ref], 0.01);
    step_quadratic(&mut [&mut a_ref], &mut |p| opt_ref.step_with_params(p));
    assert_bits_eq(
        a.data(),
        a_ref.data(),
        "AdamW late weight first step must match fresh optimizer",
    );
    assert_bits_eq(
        b.data(),
        b_solo.data(),
        "AdamW early weight must stay bit-for-bit identical",
    );

    let mut a_trait = Tensor::from_slice(&init_a).requires_grad();
    let mut opt_t = AdamW::new(vec![&mut a_trait], 0.01);
    for _ in 0..warmup {
        opt_t.step();
    }
    step_quadratic(&mut [&mut a_trait], &mut |p| opt_t.step_with_params(p));
    assert_bits_eq(
        a_trait.data(),
        a_ref.data(),
        "AdamW first update after Optimizer::step() must match fresh optimizer",
    );

    let mut c = Tensor::from_slice(&init_resized).requires_grad();
    let mut c_ref = Tensor::from_slice(&init_resized).requires_grad();
    let mut opt_c = AdamW::new(vec![&mut c_ref], 0.01);
    step_quadratic(&mut [&mut c_ref], &mut |p| opt_c.step_with_params(p));
    step_quadratic(&mut [&mut c], &mut |p| adamw_solo.step_with_params(p));
    assert_bits_eq(
        c.data(),
        c_ref.data(),
        "AdamW slot length change must reset per-parameter step count",
    );

    for _ in 0..5 {
        step_quadratic(&mut [&mut c], &mut |p| adamw_solo.step_with_params(p));
    }
    adamw_solo.initialized = false;
    let mut d = Tensor::from_slice(&init_resized).requires_grad();
    step_quadratic(&mut [&mut d], &mut |p| adamw_solo.step_with_params(p));
    assert_bits_eq(
        d.data(),
        c_ref.data(),
        "AdamW initialized=false reset must reset per-parameter step count",
    );
}

#[test]
fn adam_and_adamw_use_per_parameter_step_count_for_late_weights() {
    check_adam_late_step_and_resets();
    check_adamw_late_step_and_resets();
}
