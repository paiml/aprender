//! Default-build (no CUDA feature required) external crate wiring test for Q4-CUDA-08i (#8079).

use realizar::qwen4_b2_session_plan::{check_b2_session_layers, Qwen4B2RollbackPlan};
use realizar::qwen4_b2_step_plan::Qwen4MtpVerifyOutcome;

#[test]
fn test_qwen4_b2_session_plan_public_crate_wiring() {
    assert!(check_b2_session_layers(40, 30, 10).is_ok());
    let mut plan = Qwen4B2RollbackPlan::new(4096, true, true).expect("plan");
    assert_eq!(plan.begin_speculative_step().expect("begin"), 0);
    let (out, rb) = plan
        .commit_or_rollback(42, 42, 99, 248_320)
        .expect("commit");
    assert!(!rb);
    assert_eq!(
        out,
        Qwen4MtpVerifyOutcome::AcceptedBoth {
            tok0: 42,
            tok1: 99,
            next_pos: 2,
        }
    );
    assert_eq!(plan.cur_pos(), 2);
}
