use super::{eval_session_force_cpu, eval_session_force_cpu_for, load_qwen35_session_with};

#[test]
fn eval_session_force_cpu_matches_build_features_and_truth_table() {
    // Pure boolean policy: GPU when compiled with cuda, CPU otherwise.
    assert!(!eval_session_force_cpu_for(true));
    assert!(eval_session_force_cpu_for(false));
    // Build-feature call site & loader wrapper: kills hardcoding `false` or `true`.
    assert_eq!(eval_session_force_cpu(), !cfg!(feature = "cuda"));
    let passed = load_qwen35_session_with(|force_cpu| force_cpu);
    assert_eq!(passed, !cfg!(feature = "cuda"));
}
