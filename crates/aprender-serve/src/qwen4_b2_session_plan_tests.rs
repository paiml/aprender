use super::*;

#[test]
fn test_rollback_plan_accept_reject_and_reset() {
    assert_eq!(
        Qwen4B2RollbackPlan::new(0, true, true).unwrap_err(),
        "max_seq must be positive"
    );
    let mut plan = Qwen4B2RollbackPlan::new(5, true, true).expect("plan");
    assert_eq!(plan.max_seq(), 5);
    assert_eq!(plan.cur_pos(), 0);
    assert_eq!(plan.saved_pos(), 0);
    assert!(plan.telemetry().mtp_enabled);
    assert!(plan.telemetry().ple_layer_ran);

    // Step 1: accept both -> pos 0 -> 2, rollback=false
    assert_eq!(plan.begin_speculative_step().expect("begin 1"), 0);
    let (o1, rb1) = plan.commit_or_rollback(10, 10, 20, 100).expect("commit 1");
    assert!(!rb1);
    assert_eq!(
        o1,
        Qwen4MtpVerifyOutcome::AcceptedBoth {
            tok0: 10,
            tok1: 20,
            next_pos: 2,
        }
    );
    assert_eq!(plan.cur_pos(), 2);

    // Step 2: reject draft -> pos 2 -> 3, rollback=true
    assert_eq!(plan.begin_speculative_step().expect("begin 2"), 2);
    assert_eq!(plan.saved_pos(), 2);
    let (o2, rb2) = plan.commit_or_rollback(7, 15, 25, 100).expect("commit 2");
    assert!(rb2);
    assert_eq!(
        o2,
        Qwen4MtpVerifyOutcome::RejectedDraft {
            tok0: 15,
            next_pos: 3,
        }
    );
    assert_eq!(plan.cur_pos(), 3);
    assert_eq!(plan.telemetry().steps, 2);
    assert_eq!(plan.telemetry().accepted, 1);
    assert_eq!(plan.telemetry().rollbacks, 1);

    // Step 3: pos=3, max_seq=5 -> 3 + 2 == 5 ok; after accept pos=5 -> next begin fails
    assert_eq!(plan.begin_speculative_step().expect("begin 3"), 3);
    let (_, rb3) = plan.commit_or_rollback(9, 9, 11, 100).expect("commit 3");
    assert!(!rb3);
    assert_eq!(plan.cur_pos(), 5);
    assert_eq!(
        plan.begin_speculative_step().unwrap_err(),
        "sequence capacity exceeded for B=2 step"
    );

    plan.reset_cursor();
    assert_eq!(plan.cur_pos(), 0);
    assert_eq!(plan.saved_pos(), 0);
    assert_eq!(plan.telemetry().steps, 3);
}

#[test]
fn test_rollback_plan_nan_and_overflow_are_atomic() {
    let mut plan = Qwen4B2RollbackPlan::new(10, true, true).expect("plan");
    assert_eq!(plan.begin_speculative_step().expect("begin"), 0);
    assert_eq!(
        plan.commit_or_rollback(1, u32::MAX, 2, 100).unwrap_err(),
        "NaN sentinel in B=2 argmax logits"
    );
    assert_eq!(plan.cur_pos(), 0);
    assert_eq!(plan.telemetry().steps, 0);

    // Capacity exceeded on commit_or_rollback without begin_speculative_step
    let mut tight = Qwen4B2RollbackPlan::new(1, true, true).expect("tight");
    assert_eq!(
        tight.commit_or_rollback(5, 5, 6, 100).unwrap_err(),
        "sequence capacity exceeded for B=2 step"
    );
    assert_eq!(tight.cur_pos(), 0);
    assert_eq!(tight.telemetry().steps, 0);
}

#[test]
fn test_check_b2_session_layers() {
    assert!(check_b2_session_layers(40, 30, 10).is_ok());
    assert_eq!(
        check_b2_session_layers(0, 0, 0).unwrap_err(),
        "invalid hybrid layer partition"
    );
    assert_eq!(
        check_b2_session_layers(40, 30, 9).unwrap_err(),
        "invalid hybrid layer partition"
    );
    assert_eq!(
        check_b2_session_layers(10, usize::MAX, 1).unwrap_err(),
        "invalid hybrid layer partition"
    );
}
