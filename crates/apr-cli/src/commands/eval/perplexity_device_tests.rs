use super::eval_session_force_cpu;

#[test]
fn eval_session_force_cpu_truth_table() {
    // CUDA compiled & user did not force CPU -> use GPU (force_cpu = false).
    assert!(!eval_session_force_cpu(true, false));
    // CUDA compiled & user forced CPU -> honor force_cpu = true.
    assert!(eval_session_force_cpu(true, true));
    // Built without CUDA -> must force CPU regardless of flag.
    assert!(eval_session_force_cpu(false, false));
    assert!(eval_session_force_cpu(false, true));
}
