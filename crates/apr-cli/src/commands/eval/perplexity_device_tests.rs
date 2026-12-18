use super::{eval_session_force_cpu, eval_session_force_cpu_for};

#[test]
fn eval_session_force_cpu_matches_build_features_and_truth_table() {
    // Pure boolean policy: GPU when compiled with cuda, CPU otherwise.
    assert!(!eval_session_force_cpu_for(true));
    assert!(eval_session_force_cpu_for(false));
    // Build-feature call site: kills `cfg!(feature = "cuda") -> true` in default builds
    // and kills hardcoding `true` in CUDA builds.
    assert_eq!(eval_session_force_cpu(), !cfg!(feature = "cuda"));
}
