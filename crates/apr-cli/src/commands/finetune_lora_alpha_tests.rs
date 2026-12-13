use super::cli_lora_alpha_or;

#[test]
fn absent_flag_keeps_the_planned_alpha() {
    let got = cli_lora_alpha_or(64.0, None).expect("no flag must not fail");
    assert_eq!(got, 64.0);
}

#[test]
fn given_flag_value_replaces_the_planned_alpha() {
    // The value the user typed is the value the run trains with.
    let got = cli_lora_alpha_or(64.0, Some(8.0)).expect("positive alpha must be accepted");
    assert_eq!(got, 8.0);
}

#[test]
fn zero_negative_and_non_finite_alpha_are_refused() {
    for bad in [0.0_f32, -4.0, f32::NAN, f32::INFINITY] {
        assert!(
            cli_lora_alpha_or(64.0, Some(bad)).is_err(),
            "--lora-alpha {bad} must be refused"
        );
    }
}
