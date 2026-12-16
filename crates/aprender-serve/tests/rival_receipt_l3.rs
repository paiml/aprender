//! Falsification tests for CRUX Magnitude L-3 (#8150) rival cache-state receipt.

use realizar::rival_receipt::record_rival_run;

#[test]
fn l3_negative_control_repeated_prompt_without_reload_is_ineligible() {
    let cold = record_rival_run("ollama", "cuda-sm_89", true, true, 120.0);
    assert!(cold.eligible);
    assert!(cold.ineligibility_reason.is_none());

    // Repeated prompt without reload shows faster TTFT (12 ms) and MUST be marked ineligible.
    let warm = record_rival_run("ollama", "cuda-sm_89", false, false, 12.0);
    assert!(!warm.eligible);
    let reason = warm
        .ineligibility_reason
        .expect("ineligible row must explain why");
    assert!(reason.contains("warm prompt cache"));
}

#[test]
fn l3_missing_runner_name_or_bad_ttft_is_ineligible() {
    let no_runner = record_rival_run("ollama", "  ", true, true, 50.0);
    assert!(!no_runner.eligible);

    let bad_ttft = record_rival_run("llama.cpp", "cuda", true, true, f64::NAN);
    assert!(!bad_ttft.eligible);
}
